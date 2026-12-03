"""Data-integrity checks for windowed output — single source of truth.

The same checks are used in two places:

* as a plain-Python CLI at the end of a windowing job (no pytest required)::

      python -m gridwaveforms.check_windows /path/to/windows/<dataset>
      python -m gridwaveforms.check_windows /path/to/windows        # a root of datasets

  exits non-zero if any completed window set violates an invariant, so the
  Slurm job fails loudly on bad data.

* wrapped by the cluster-only ``data_integrity`` pytest tests
  (tests/cluster/test_data_integrity.py).

Discovery keys off the atomic ``X_*.raw.manifest.done`` marker, so transient
per-batch files from an in-progress job are never inspected.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from gridwaveforms.io.feature_meta import load_feature_metadata

_DONE_SUFFIX = ".manifest.done"


@dataclass
class CheckResult:
    check: str
    ok: bool
    detail: str = ""

    @property
    def skipped(self) -> bool:
        return self.ok and self.detail.startswith("skipped")


# ----------------------------------------------------------------- discovery
def _final_paths_from_done(done_path: str) -> Tuple[str, str]:
    """(x_path, y_path) for a completion marker X_<...>.raw.manifest.done."""
    x_path = done_path[: -len(_DONE_SUFFIX)]  # -> X_<topo>_W*_S*.raw
    y_path = os.path.join(
        os.path.dirname(x_path),
        os.path.basename(x_path).replace("X_", "y_", 1).replace(".raw", ".parquet"),
    )
    return x_path, y_path


def discover_window_sets(windows_dirs: Sequence[str]) -> List[Tuple[str, str]]:
    """Find completed window sets under the given dirs.

    Each dir may itself be a dataset directory (markers directly inside) or a
    root containing dataset sub-directories. Returns sorted (x_path, y_path).
    """
    markers: set[str] = set()
    for d in windows_dirs:
        markers.update(glob.glob(os.path.join(d, "X_*.raw" + _DONE_SUFFIX)))
        markers.update(glob.glob(os.path.join(d, "*", "X_*.raw" + _DONE_SUFFIX)))
    return sorted(_final_paths_from_done(m) for m in markers)


# ------------------------------------------------------------------- checks
def check_window_set(y_path: str, x_path: str, *, sample_nonfinite: bool = True) -> List[CheckResult]:
    """Run all integrity invariants on one completed window set.

    Returns one CheckResult per invariant. ``ok=False`` marks a violation;
    ``ok=True`` with a ``skipped: ...`` detail marks a not-applicable check.
    """
    results: List[CheckResult] = []

    def add(check: str, ok: bool, detail: str = "") -> None:
        results.append(CheckResult(check, ok, detail))

    y = pd.read_parquet(y_path)

    # 1) non-empty
    if len(y) == 0:
        add("y_non_empty", False, "y has zero rows")
        return results  # nothing else is meaningful
    add("y_non_empty", True)

    # 2) no_event windows are clean negatives
    if "event_type" in y.columns:
        ne = y[y["event_type"].astype(str) == "no_event"]
        if len(ne) == 0:
            add("no_event_clean", True, "skipped: no no_event episodes")
        else:
            # y_event_present is optional here; without it only the status is checked
            bad_present = (
                int((ne["y_event_present"] != 0).sum())
                if "y_event_present" in ne.columns
                else 0
            )
            bad_status = int((ne["status"].astype(str) != "clean").sum())
            ok = bad_present == 0 and bad_status == 0
            add("no_event_clean", ok,
                "" if ok else f"{bad_present} no_event windows event_present!=0, "
                              f"{bad_status} status!=clean")
    else:
        add("no_event_clean", True, "skipped: no event_type column")

    # 3) y_event_present binary
    if "y_event_present" in y.columns:
        extra = set(pd.unique(y["y_event_present"])) - {0, 1}
        add("event_present_binary", not extra,
            "" if not extra else f"non-binary values: {sorted(extra)}")
    else:
        add("event_present_binary", True, "skipped: no y_event_present column")

    # 4) fault windows imply event present
    if {"y_fault_present", "y_event_present"} <= set(y.columns):
        faults = y[y["y_fault_present"] == 1]
        bad = int((faults["y_event_present"] != 1).sum())
        add("fault_implies_event", bad == 0,
            "" if bad == 0 else f"{bad} fault windows with y_event_present!=1")
    else:
        add("fault_implies_event", True, "skipped: missing fault/event columns")

    # 5) X metadata shape matches y + file size
    try:
        meta = load_feature_metadata(x_path)
    except FileNotFoundError:
        meta = None
        add("x_metadata_present", False, f"feature metadata missing for {x_path}")
    if meta is not None and not os.path.isfile(x_path):
        add("x_raw_present", False, f"X.raw missing: {x_path}")
    elif meta is not None:
        n, l, f = meta["shape"]
        shape_ok = n == len(y)
        expected = n * l * f * np.dtype(np.float32).itemsize
        size = os.path.getsize(x_path)
        size_ok = size == expected
        add("x_shape_matches_y", shape_ok,
            "" if shape_ok else f"X rows {n} != y rows {len(y)}")
        add("x_filesize_matches_shape", size_ok,
            "" if size_ok else f"X.raw size {size} != {expected}")

        # 6) sampled finiteness; a truncated X.raw cannot be mapped at the recorded
        #    shape and is already reported above
        if sample_nonfinite and n > 0 and size >= expected:
            x = np.memmap(x_path, dtype=np.float32, mode="r", shape=(n, l, f))
            idx = sorted(set(list(range(min(5, n))) + list(range(max(0, n - 5), n))))
            finite = bool(np.isfinite(np.asarray(x[idx])).all())
            add("x_sample_finite", finite,
                "" if finite else "non-finite values in sampled windows")

    # 7) contract conformance: schema (manifest/meta) + geometry (l=round(W*fs)) + the
    #    structured channels descriptor + feature_hash. Light (check_y=False); the full
    #    y-primitive/vocab conformance runs in tests/unit/test_contract_conformance.py.
    try:
        from gridwaveforms.contract_check import validate_window_set

        violations = validate_window_set(x_path, check_y=False)
        detail = "" if not violations else "; ".join(violations[:6]) + (
            f" (+{len(violations) - 6} more)" if len(violations) > 6 else ""
        )
        add("contract_conformance", not violations, detail)
    except ImportError as e:
        add("contract_conformance", True, f"skipped: contract deps unavailable ({e})")

    return results


def failures(results: Sequence[CheckResult]) -> List[CheckResult]:
    return [r for r in results if not r.ok]


# ---------------------------------------------------------------------- CLI
def _main(argv: List[str]) -> int:
    if not argv:
        print("usage: python -m gridwaveforms.check_windows <windows_dir> [<windows_dir> ...]",
              file=sys.stderr)
        return 2

    sets = discover_window_sets(argv)
    if not sets:
        print(f"ERROR: no completed window sets (X_*.raw{_DONE_SUFFIX}) found under: {argv}",
              file=sys.stderr)
        return 2

    total_fail = 0
    for x_path, y_path in sets:
        name = os.path.basename(os.path.dirname(x_path))
        results = check_window_set(y_path, x_path)
        fails = failures(results)
        n_skip = sum(1 for r in results if r.skipped)
        status = "FAIL" if fails else "OK"
        print(f"[{status}] {name}: {len(results)-len(fails)-n_skip} passed, "
              f"{n_skip} skipped, {len(fails)} failed")
        for r in fails:
            print(f"    - {r.check}: {r.detail}")
        total_fail += len(fails)

    print(f"\n{len(sets)} window set(s) checked, {total_fail} violation(s).")
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
