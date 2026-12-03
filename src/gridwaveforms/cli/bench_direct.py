# src/gridwaveforms/cli/bench_direct.py
"""
Throughput benchmark that takes explicit paths instead of a Hydra config.

Exists because no single environment on this cluster has both torch and hydra:
``pgai`` has the windowing stack but no torch, ``py_dl`` has torch but no
hydra/natsort. ``bench_loader`` covers the memory probe in ``pgai``; this covers
DataLoader throughput in ``py_dl``. It imports only numpy, pandas, pyarrow and
torch, and reads shape/dtype straight from the ``.meta.json`` next to the raw
file.

Usage::

    python -m gridwaveforms.cli.bench_direct \
        --x /path/to/X_topo_W0p050_S0p005.raw \
        --y /path/to/y_topo_W0p050_S0p005.parquet \
        --view local --workers 0,4,8
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from gridwaveforms.data.dataloader import make_dataloader
from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset
from gridwaveforms.windows.local_view import LocalViewArray

CHANNELS_PER_LOCAL = 6


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def _one_pass(loader, batches: int) -> tuple[int, float, int]:
    """Time one pass of `batches` batches. Returns (samples, seconds, bytes/sample)."""
    it = iter(loader)
    try:
        first = next(it)
    except StopIteration:
        return 0, 0.0, 0
    per_sample = int(np.prod(first[0].shape[1:])) * first[0].element_size()

    t0 = time.perf_counter()
    n = 0
    for _ in range(batches):
        try:
            xb, _ = next(it)
        except StopIteration:
            break
        n += xb.shape[0]
    return n, time.perf_counter() - t0, per_sample


def _bench(
    dataset: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    batches: int,
    repeats: int = 3,
) -> Optional[dict]:
    """
    Median of `repeats` timed passes, after a discarded warmup pass.

    The warmup matters: without it the first configuration measured pays the
    cold page-cache cost for the whole grid, which makes later configurations
    look faster than they are. An earlier run of this benchmark showed exactly
    that -- the layout compared second appeared to win at 0 workers and lose at
    8, which is a cache artifact, not a layout effect.
    """
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    _one_pass(loader, batches)  # warmup, discarded

    rates: list[float] = []
    per_sample = 0
    for _ in range(repeats):
        n, dt, per_sample = _one_pass(loader, batches)
        if dt > 0 and n > 0:
            rates.append(n / dt)

    if not rates:
        return None

    rates.sort()
    median = rates[len(rates) // 2]
    return {
        "num_workers": num_workers,
        "samples_per_s": median,
        "MiB_per_s": median * per_sample / 2**20,
        "spread_pct": (rates[-1] - rates[0]) / median * 100.0 if median else 0.0,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", help="path to X_*.raw (materialized windows)")
    ap.add_argument("--y", help="path to y_*.parquet (labels; row index if omitted)")
    ap.add_argument(
        "--target",
        default="y_fault_present",
        help="label column to read from --y when present",
    )
    ap.add_argument(
        "--episode-store",
        help="path to E_*.raw; benchmarks windows derived from an episode store "
        "instead of a materialized window file",
    )
    ap.add_argument("--window-length", type=float, default=0.05)
    ap.add_argument("--step-length", type=float, default=0.005)
    ap.add_argument("--fs", type=float, default=9600.0)
    ap.add_argument("--view", choices=("global", "local"), default="global")
    ap.add_argument("--workers", default="0,4,8")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--layouts",
        default="as_stored,channels_first",
        help="comma-separated layout order. Page cache accumulates ACROSS configs, "
        "so whichever layout runs first is measured coldest; run both orders to "
        "tell a real layout effect from an ordering artifact.",
    )
    args = ap.parse_args(argv)

    if not args.episode_store and not args.x:
        raise SystemExit("pass either --x or --episode-store")

    print(f"=== bench_direct: view={args.view} ===")
    rss0 = _rss_gib()

    if args.episode_store:
        from gridwaveforms.windows.episode_store import (
            EpisodeStore,
            EpisodeWindowArray,
            compute_grid_params,
        )

        base = args.episode_store[: -len(".raw")]
        store = EpisodeStore(
            args.episode_store, base + "_time.raw", base + "_episodes.parquet"
        )
        grid = compute_grid_params(
            window_length_seconds=args.window_length,
            step_length_seconds=args.step_length,
            sampling_frequency=args.fs,
        )
        X: Any = EpisodeWindowArray(store, grid)
        f = store.n_features
        l = grid.window_size
        print(f"  episode store: {args.episode_store}")
        print(f"  derived      : {X.shape} from {store.n_samples} samples")
    else:
        meta = json.loads(Path(args.x + ".meta.json").read_text(encoding="utf-8"))
        n, l, f = (int(v) for v in meta["shape"])
        dtype = np.dtype(meta.get("dtype", "float32"))
        print(f"  X            : {args.x}")
        print(f"  shape/dtype  : ({n}, {l}, {f}) {dtype}")
        X = np.memmap(args.x, dtype=dtype, mode="r", shape=(n, l, f))

    if args.view == "local":
        if f % CHANNELS_PER_LOCAL:
            raise SystemExit(
                f"F={f} is not divisible by {CHANNELS_PER_LOCAL}; no local view."
            )
        X = LocalViewArray(
            X, n_locals=f // CHANNELS_PER_LOCAL, channels_per_local=CHANNELS_PER_LOCAL
        )
        print(f"  local view   : {X.shape} (read amplification {X.read_amplification():.0f}x)")

    # int64, not float32: float32 cannot represent integers past 2**24, so the
    # 22.1M-row IEEE39 local view would silently collapse into duplicates.
    if args.y:
        import pandas as pd

        y_df = pd.read_parquet(args.y)
        target = args.target if args.target in y_df.columns else None
        if target:
            labels = y_df[target].to_numpy()
            print(f"  labels       : {args.y} [{target}]")
        else:
            labels = np.arange(len(y_df), dtype=np.int64)
            print(f"  labels       : {args.y} (no target column; using row index)")
        if len(labels) != X.shape[0]:
            # Expected for the local view: y has one row per global window.
            reps = X.shape[0] // len(labels)
            labels = np.repeat(labels, reps)[: X.shape[0]]
    else:
        labels = np.arange(X.shape[0], dtype=np.int64)

    print(f"  RSS delta    : {_rss_gib() - rss0:+.2f} GiB")
    print()

    workers = [int(w) for w in args.workers.split(",") if w]
    print(f"=== throughput (batch_size={args.batch_size}, {args.batches} batches) ===")
    for layout in [s for s in args.layouts.split(",") if s]:
        ds = WindowedMemmapDataset(X, labels, layout=layout)
        for w in workers:
            res = _bench(
                ds,
                batch_size=args.batch_size,
                num_workers=w,
                pin_memory=True,
                batches=args.batches,
                repeats=args.repeats,
            )
            if res is None:
                continue
            print(
                f"  layout={layout:<14} workers={res['num_workers']:<3}"
                f"{res['samples_per_s']:10.1f} samples/s {res['MiB_per_s']:9.1f} MiB/s"
                f"  (spread {res['spread_pct']:.0f}%)"
            )

    print()
    print(f"  peak RSS     : {_peak_rss_gib():.2f} GiB")


if __name__ == "__main__":
    main()
