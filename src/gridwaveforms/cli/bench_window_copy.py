# src/gridwaveforms/cli/bench_window_copy.py
"""
Micro-benchmark the per-window copy, isolated from I/O and the DataLoader.

Why this exists
---------------
End-to-end throughput showed ``channels_first`` 1.3-1.8x faster than
``as_stored`` on cold IEEE39 reads. That should not happen: both read the same
bytes, and the transposing variant does strictly more CPU work. The ordering
artifact was ruled out (running it first vs second made no difference), so the
effect looked real but unexplained -- and an unexplained number is not a
finding.

This times the copy alone, over a warm page cache, so the only variable is the
NumPy expression. It also compares the implementation that produced the
original measurement against the one that replaced it: fixing the read-only
aliasing bug changed ``channels_first`` from a single ``ascontiguousarray`` to
an explicit copy plus a transposed copy, so the earlier number does not describe
the current code.

Runs on numpy alone -- no torch, no hydra -- so it works in either environment.

Usage::

    python -m gridwaveforms.cli.bench_window_copy \
        --x /path/to/X_topo_W0p050_S0p005.raw --iters 400
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np


def _time(fn: Callable[[int], np.ndarray], rows: np.ndarray, repeats: int) -> float:
    """Median seconds per call over `repeats` passes of `rows`."""
    timings: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for j in rows:
            fn(int(j))
        timings.append((time.perf_counter() - t0) / len(rows))
    timings.sort()
    return timings[len(timings) // 2]


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", required=True, help="path to X_*.raw")
    ap.add_argument("--iters", type=int, default=400, help="windows per pass")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    meta = json.loads(Path(args.x + ".meta.json").read_text(encoding="utf-8"))
    n, length, nf = (int(v) for v in meta["shape"])
    dtype = np.dtype(meta.get("dtype", "float32"))
    X = np.memmap(args.x, dtype=dtype, mode="r", shape=(n, length, nf))

    rng = np.random.default_rng(args.seed)
    rows = rng.integers(0, n, size=args.iters)

    # Warm the pages these rows touch, so the measurement is CPU-bound and the
    # comparison is between NumPy expressions rather than between cache states.
    for j in rows:
        _ = np.asarray(X[int(j)])[0, 0]

    # Keep the rejected expressions in the table on purpose: each one looks
    # reasonable, and the numbers are why they are not used.
    variants: Dict[str, Callable[[int], np.ndarray]] = {
        # --- what WindowedMemmapDataset._window actually does ---
        "SHIPPED as_stored:      np.array(row, f32, copy=True)": lambda j: np.array(
            X[j], dtype=np.float32, copy=True
        ),
        "SHIPPED channels_first: np.array(row.T, f32, order=C)": lambda j: np.array(
            np.asarray(X[j]).T, dtype=np.float32, order="C"
        ),
        # --- rejected: does not always copy -------------------------------
        # ascontiguousarray returns its input unchanged when that input is
        # already C-contiguous in the target dtype, and a transposed view IS
        # flagged contiguous whenever a dimension is 1. It then hands back
        # read-only memmap pages.
        "rejected (aliases):     ascontiguousarray(row.T, f32)": lambda j: (
            np.ascontiguousarray(np.asarray(X[j]).T, dtype=np.float32)
        ),
        # --- rejected: correct but pathologically slow ---------------------
        # .copy() writes C-order from a transposed source: a strided gather.
        "rejected (22x slower):  np.array(row, f32).T.copy()": lambda j: (
            np.array(X[j], dtype=np.float32, copy=True).T.copy()
        ),
        # --- rejected: fast because it does not do the work ---------------
        # astype defaults to order="K", preserving layout, so this returns an
        # F-ordered array and never reorders memory.
        "rejected (F-ordered):   row.T.astype(f32)": lambda j: (
            np.asarray(X[j]).T.astype(np.float32)
        ),
        # floor: cost of merely touching the row
        "baseline (no copy):     np.asarray(row)": lambda j: np.asarray(X[j]),
    }

    print(f"=== bench_window_copy ===")
    print(f"  X            : {args.x}")
    print(f"  shape/dtype  : ({n}, {length}, {nf}) {dtype}")
    print(f"  window bytes : {length * nf * dtype.itemsize / 2**10:.1f} KiB")
    print(f"  {args.iters} windows/pass, median of {args.repeats} passes, page cache warm")
    print()

    results: Dict[str, float] = {}
    for name, fn in variants.items():
        per_call = _time(fn, rows, args.repeats)
        results[name] = per_call
        mib_s = (length * nf * 4) / per_call / 2**20
        print(f"  {name:<48} {per_call * 1e6:8.1f} us/window  {mib_s:8.1f} MiB/s")

    base = results["SHIPPED as_stored:      np.array(row, f32, copy=True)"]
    print()
    print("  relative to current as_stored:")
    for name, per_call in results.items():
        if "as_stored" in name or "baseline" in name:
            continue
        print(f"    {name:<48} {base / per_call:5.2f}x")

    print()
    print(
        "  Conclusion from the first run of this benchmark: the transposing copy\n"
        "  is 2-3x MORE expensive than the plain one, so the end-to-end\n"
        "  channels_first advantage measured earlier cannot have come from the\n"
        "  copy. channels_first is a convenience, not an optimization -- prefer\n"
        "  as_stored plus x.permute(0, 2, 1) on the GPU."
    )


if __name__ == "__main__":
    main()
