"""Coverage for ``gridwaveforms.check_windows`` -- the end-of-job integrity gate.

Every invariant is exercised in both directions: a synthetic, conformant window
set must pass cleanly, and each specific defect (empty y, dirty no_event
windows, non-binary flags, fault-without-event, X/y row mismatch, truncated or
oversized X.raw, NaNs, missing sidecars, contract violations) must be reported
by the check that owns it, with a message that names the defect.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gridwaveforms import check_windows as cw
from gridwaveforms import contract_check as cc
from gridwaveforms.io.feature_meta import save_feature_metadata

# --------------------------------------------------------------------------- #
# Synthetic window-set builder (mirrors test_contract_conformance._make_window_set,
# plus the ``.manifest.done`` marker check_windows discovers sets by).
# --------------------------------------------------------------------------- #

FS = 1000.0
W = 0.01
S = 0.005
L = round(W * FS)
FEATS = [
    f"Bus_1_Line_1-2A_{q}_L{p}_{u}"
    for q, u in (("Isec", "A"), ("Usec", "V"))
    for p in (1, 2, 3)
]
F = len(FEATS)


def _y_frame(n: int) -> pd.DataFrame:
    """Conformant labels: first half no_event/clean, second half an in-fault episode."""
    half = n // 2
    no_ev = np.arange(n) < half
    return pd.DataFrame(
        {
            "sample_id": np.arange(n) // 2,
            "window_idx": np.arange(n),
            "event_type": np.where(no_ev, "no_event", "flt_1phg_shc"),
            "event_family": np.where(no_ev, "normal", "fault"),
            "status": np.where(no_ev, "clean", "in_fault"),
            "overlap_ratio": np.where(no_ev, 0.0, 1.0),
            "y_event_present": np.where(no_ev, 0, 1).astype("int8"),
            "y_fault_present": np.where(no_ev, 0, 1).astype("int8"),
            "y_phase_A": np.where(no_ev, 0, 1).astype("int8"),
            "y_phase_B": np.zeros(n, dtype="int8"),
            "y_phase_C": np.zeros(n, dtype="int8"),
            "y_is_grounded": np.where(no_ev, 0, 1).astype("int8"),
            "y_fault_line": [None if e else "MainLn1-2A" for e in no_ev],
            "y_fault_location": np.where(no_ev, np.nan, 42.0).astype("float32"),
        }
    )


def _make_set(dirpath: Path, *, n: int = 8, x: np.ndarray | None = None,
              y: pd.DataFrame | None = None, done: bool = True) -> tuple[Path, Path]:
    dirpath.mkdir(parents=True, exist_ok=True)
    x_path = dirpath / f"X_test_topo_W{W}_S{S}.raw"
    y_path = dirpath / f"y_test_topo_W{W}_S{S}.parquet"

    arr = x if x is not None else np.arange(n * L * F, dtype=np.float32).reshape(n, L, F)
    arr.astype(np.float32).tofile(x_path)
    save_feature_metadata(
        x_path, shape=(n, L, F), dtype="float32", feature_names=FEATS,
        feature_groups={"currents": [0, 1, 2], "voltages": [3, 4, 5]},
    )

    h = hashlib.sha256()
    for nm in FEATS:
        h.update(nm.encode())
        h.update(b"\n")
    manifest = {
        "status": "complete",
        "x_path": str(x_path),
        "y_path": str(y_path),
        "shape": {"n": n, "l": L, "f": F},
        "feature_hash": h.hexdigest(),
        "config_fingerprint": {
            "topology": "test_topo", "window_length": W, "step_length_seconds": S,
            "sampling_frequency": FS, "contract_version": cc.contract_version(),
            "profile": "test",
        },
    }
    x_path.with_suffix(".raw.manifest.json").write_text(json.dumps(manifest))
    (y if y is not None else _y_frame(n)).to_parquet(y_path)
    if done:
        x_path.with_suffix(".raw.manifest.done").write_text("")
    return x_path, y_path


def _by_name(results):
    return {r.check: r for r in results}


def _edit_json(path: Path, fn) -> None:
    doc = json.loads(path.read_text())
    fn(doc)
    path.write_text(json.dumps(doc))


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def test_final_paths_from_done_maps_marker_to_x_and_y(tmp_path):
    marker = str(tmp_path / "X_topo_W0p050_S0p005.raw.manifest.done")
    x, y = cw._final_paths_from_done(marker)
    assert x == str(tmp_path / "X_topo_W0p050_S0p005.raw")
    assert y == str(tmp_path / "y_topo_W0p050_S0p005.parquet")


def test_discover_accepts_dataset_dir_and_root_and_ignores_in_progress(tmp_path):
    root = tmp_path / "windows"
    xa, ya = _make_set(root / "GridA")
    xb, yb = _make_set(root / "GridB")
    _make_set(root / "GridC", done=False)  # in-progress: no marker -> never inspected

    from_root = cw.discover_window_sets([str(root)])
    assert from_root == sorted([(str(xa), str(ya)), (str(xb), str(yb))])

    from_ds = cw.discover_window_sets([str(root / "GridA")])
    assert from_ds == [(str(xa), str(ya))]

    # Passing both the root and a dataset dir must not double-count a set.
    both = cw.discover_window_sets([str(root), str(root / "GridA")])
    assert both == from_root


def test_discover_returns_empty_for_dir_without_markers(tmp_path):
    assert cw.discover_window_sets([str(tmp_path)]) == []


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_valid_set_passes_every_check(tmp_path):
    x, y = _make_set(tmp_path)
    results = cw.check_window_set(str(y), str(x))
    assert cw.failures(results) == []
    names = [r.check for r in results]
    assert names == [
        "y_non_empty", "no_event_clean", "event_present_binary", "fault_implies_event",
        "x_shape_matches_y", "x_filesize_matches_shape", "x_sample_finite",
        "contract_conformance",
    ]
    assert not any(r.skipped for r in results)


def test_check_result_skipped_property():
    assert cw.CheckResult("c", True, "skipped: n/a").skipped
    assert not cw.CheckResult("c", True, "").skipped
    # A failure is never "skipped", even if its detail happens to start with it.
    assert not cw.CheckResult("c", False, "skipped: but failed").skipped


# --------------------------------------------------------------------------- #
# y-side invariants
# --------------------------------------------------------------------------- #


def test_empty_y_is_flagged_and_short_circuits(tmp_path):
    x, y = _make_set(tmp_path)
    _y_frame(4).iloc[0:0].to_parquet(y)
    results = cw.check_window_set(str(y), str(x))
    assert len(results) == 1
    assert results[0].check == "y_non_empty"
    assert not results[0].ok
    assert "zero rows" in results[0].detail


def test_no_event_window_with_event_present_is_flagged(tmp_path):
    yf = _y_frame(8)
    yf.loc[0, "y_event_present"] = 1
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["no_event_clean"]
    assert not r.ok
    assert "1 no_event windows event_present!=0" in r.detail
    assert "0 status!=clean" in r.detail


def test_no_event_window_with_non_clean_status_is_flagged(tmp_path):
    yf = _y_frame(8)
    yf.loc[[0, 1], "status"] = "pre_fault"
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["no_event_clean"]
    assert not r.ok
    assert "2 status!=clean" in r.detail


def test_no_event_check_skipped_without_no_event_rows(tmp_path):
    yf = _y_frame(8)
    yf["event_type"] = "flt_1phg_shc"
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["no_event_clean"]
    assert r.ok and r.skipped and "no no_event episodes" in r.detail


def test_checks_skipped_when_columns_absent(tmp_path):
    yf = _y_frame(8).drop(columns=["event_type", "y_event_present", "y_fault_present"])
    x, y = _make_set(tmp_path, y=yf)
    res = _by_name(cw.check_window_set(str(y), str(x)))
    assert res["no_event_clean"].skipped
    assert res["event_present_binary"].skipped
    assert res["fault_implies_event"].skipped
    assert "no event_type column" in res["no_event_clean"].detail


def test_no_event_check_tolerates_missing_event_present_column(tmp_path):
    # The ``.get(..., 0)`` default shows the column is meant to be optional here.
    yf = _y_frame(8).drop(columns=["y_event_present"])
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["no_event_clean"]
    assert r.ok


def test_non_binary_event_present_is_flagged(tmp_path):
    yf = _y_frame(8)
    yf.loc[5, "y_event_present"] = 2
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["event_present_binary"]
    assert not r.ok
    # numpy-2 reprs the value as np.int8(2); match on the value, not its repr.
    assert re.search(r"non-binary values: \[.*2\)?\]", r.detail)


def test_fault_window_without_event_present_is_flagged(tmp_path):
    yf = _y_frame(8)
    yf.loc[[6, 7], "y_event_present"] = 0
    x, y = _make_set(tmp_path, y=yf)
    r = _by_name(cw.check_window_set(str(y), str(x)))["fault_implies_event"]
    assert not r.ok
    assert "2 fault windows with y_event_present!=1" in r.detail


# --------------------------------------------------------------------------- #
# X-side invariants
# --------------------------------------------------------------------------- #


def test_y_row_count_mismatch_with_x_is_flagged(tmp_path):
    x, y = _make_set(tmp_path, n=8)
    _y_frame(10).to_parquet(y)  # 10 label rows for 8 windows
    r = _by_name(cw.check_window_set(str(y), str(x)))["x_shape_matches_y"]
    assert not r.ok
    assert r.detail == "X rows 8 != y rows 10"


def test_oversized_x_raw_is_flagged(tmp_path):
    x, y = _make_set(tmp_path, n=8)
    with open(x, "ab") as fh:
        fh.write(b"\0" * 4 * F)  # one stray extra row of float32
    r = _by_name(cw.check_window_set(str(y), str(x)))["x_filesize_matches_shape"]
    assert not r.ok
    assert f"!= {8 * L * F * 4}" in r.detail


def test_truncated_x_raw_is_flagged_without_sampling(tmp_path):
    x, y = _make_set(tmp_path, n=8)
    data = Path(x).read_bytes()
    Path(x).write_bytes(data[: len(data) // 2])
    res = _by_name(cw.check_window_set(str(y), str(x), sample_nonfinite=False))
    assert not res["x_filesize_matches_shape"].ok
    assert "x_sample_finite" not in res


def test_truncated_x_raw_is_reported_not_raised(tmp_path):
    x, y = _make_set(tmp_path, n=8)
    data = Path(x).read_bytes()
    Path(x).write_bytes(data[: len(data) // 2])
    res = _by_name(cw.check_window_set(str(y), str(x)))
    assert not res["x_filesize_matches_shape"].ok
    assert "x_sample_finite" not in res  # cannot be mapped at the recorded shape


def test_nan_in_sampled_window_is_flagged(tmp_path):
    arr = np.ones((8, L, F), dtype=np.float32)
    arr[-1, 3, 2] = np.nan  # the last window is always sampled
    x, y = _make_set(tmp_path, n=8, x=arr)
    r = _by_name(cw.check_window_set(str(y), str(x)))["x_sample_finite"]
    assert not r.ok
    assert "non-finite" in r.detail


def test_inf_in_first_window_is_flagged(tmp_path):
    arr = np.ones((8, L, F), dtype=np.float32)
    arr[0, 0, 0] = np.inf
    x, y = _make_set(tmp_path, n=8, x=arr)
    assert not _by_name(cw.check_window_set(str(y), str(x)))["x_sample_finite"].ok


def test_finiteness_check_can_be_disabled(tmp_path):
    arr = np.full((8, L, F), np.nan, dtype=np.float32)
    x, y = _make_set(tmp_path, n=8, x=arr)
    res = _by_name(cw.check_window_set(str(y), str(x), sample_nonfinite=False))
    assert "x_sample_finite" not in res
    assert cw.failures(res.values()) == []


def test_missing_feature_metadata_is_flagged(tmp_path):
    x, y = _make_set(tmp_path)
    Path(str(x) + ".meta.json").unlink()
    res = _by_name(cw.check_window_set(str(y), str(x)))
    assert not res["x_metadata_present"].ok
    assert "feature metadata missing" in res["x_metadata_present"].detail
    # The contract check independently reports the missing companion file.
    assert not res["contract_conformance"].ok
    assert "[C-FS-2]" in res["contract_conformance"].detail
    assert "meta.json" in res["contract_conformance"].detail


def test_missing_x_raw_is_flagged(tmp_path):
    x, y = _make_set(tmp_path)
    Path(x).unlink()
    assert cw.failures(cw.check_window_set(str(y), str(x)))


def test_missing_x_raw_is_not_misreported_as_missing_metadata(tmp_path):
    x, y = _make_set(tmp_path)
    Path(x).unlink()
    fails = cw.failures(cw.check_window_set(str(y), str(x)))
    assert not any("feature metadata missing" in r.detail for r in fails)
    assert any(r.check == "x_raw_present" and "X.raw missing" in r.detail for r in fails)


# --------------------------------------------------------------------------- #
# Contract conformance (delegated to contract_check)
# --------------------------------------------------------------------------- #


def test_non_float32_dtype_in_meta_is_flagged(tmp_path):
    x, y = _make_set(tmp_path)
    _edit_json(Path(str(x) + ".meta.json"), lambda m: m.update(dtype="float64"))
    r = _by_name(cw.check_window_set(str(y), str(x)))["contract_conformance"]
    assert not r.ok
    assert "[schema:meta] dtype" in r.detail


def test_wrong_channel_descriptor_is_flagged(tmp_path):
    x, y = _make_set(tmp_path)

    def corrupt(m):
        m["channels"][0]["quantity"] = "P"  # not a physical quantity the contract knows

    _edit_json(Path(str(x) + ".meta.json"), corrupt)
    r = _by_name(cw.check_window_set(str(y), str(x)))["contract_conformance"]
    assert not r.ok
    assert "channels[0].quantity='P'" in r.detail


def test_incomplete_manifest_is_flagged(tmp_path):
    x, y = _make_set(tmp_path)
    _edit_json(Path(str(x) + ".manifest.json"), lambda m: m.update(status="running"))
    r = _by_name(cw.check_window_set(str(y), str(x)))["contract_conformance"]
    assert not r.ok
    assert "[C-MAN-1]" in r.detail


def test_many_contract_violations_are_truncated_in_detail(tmp_path):
    x, y = _make_set(tmp_path)

    def corrupt(m):
        for ch in m["channels"]:
            ch["index"] = -1
            ch["phase"] = "LX"

    _edit_json(Path(str(x) + ".meta.json"), corrupt)
    r = _by_name(cw.check_window_set(str(y), str(x)))["contract_conformance"]
    assert not r.ok
    assert r.detail.count(";") == 5  # exactly six shown
    assert "more)" in r.detail


def test_contract_check_skipped_when_deps_unavailable(tmp_path, monkeypatch):
    x, y = _make_set(tmp_path)
    monkeypatch.setitem(sys.modules, "gridwaveforms.contract_check", None)
    r = _by_name(cw.check_window_set(str(y), str(x)))["contract_conformance"]
    assert r.ok and r.skipped
    assert "contract deps unavailable" in r.detail


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_without_args_prints_usage(capsys):
    assert cw._main([]) == 2
    assert "usage:" in capsys.readouterr().err


def test_cli_without_completed_sets_errors(tmp_path, capsys):
    _make_set(tmp_path / "Grid", done=False)
    assert cw._main([str(tmp_path)]) == 2
    assert "no completed window sets" in capsys.readouterr().err


def test_cli_reports_ok_for_clean_set(tmp_path, capsys):
    _make_set(tmp_path / "GridA")
    assert cw._main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "[OK] GridA: 8 passed, 0 skipped, 0 failed" in out
    assert "1 window set(s) checked, 0 violation(s)." in out


def test_cli_fails_and_lists_violations(tmp_path, capsys):
    _make_set(tmp_path / "GridA")
    yf = _y_frame(8)
    yf.loc[5, ["y_event_present", "y_fault_present"]] = [7, 0]  # exactly one defect
    _make_set(tmp_path / "GridB", y=yf)
    assert cw._main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "[OK] GridA" in out
    assert "[FAIL] GridB" in out
    assert re.search(r"    - event_present_binary: non-binary values: \[.*7\)?\]", out)
    assert "2 window set(s) checked, 1 violation(s)." in out
