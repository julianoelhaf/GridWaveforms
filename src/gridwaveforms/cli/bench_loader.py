# src/gridwaveforms/cli/bench_loader.py
"""
Throughput / memory probe for the windowed data loaders.

Verifies on real data the two things unit tests cannot show at test scale:

1. ``load_local_windowed_dataset`` no longer materializes the dataset. Peak RSS
   after ``load()`` should stay flat regardless of how large X is.
2. DataLoader throughput as a function of ``num_workers`` / ``pin_memory``, and
   the cost of the channels-last storage layout for the local view.

Usage (inside a SLURM job)::

    python -m gridwaveforms.cli.bench_loader dataset=ehv_ieee39_transmission_345kv
    python -m gridwaveforms.cli.bench_loader view=local batches=50
"""

from __future__ import annotations

import os
import resource
import time
from typing import Any, Optional

import hydra
import numpy as np

from gridwaveforms.api import load_local_windowed_dataset, load_windowed_dataset
from gridwaveforms.config import MainConfig
from gridwaveforms.utils.logging import get_logger

# torch is an optional extra. The memory probe -- the part that proves load()
# no longer materializes X -- needs only numpy, so it must keep working in a
# windowing-only environment. Throughput needs torch and is skipped without it.

logger = get_logger(__name__)


def _rss_gib() -> float:
    """Current resident set size in GiB."""
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _bench(
    dataset: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    batches: int,
) -> Optional[dict[str, Any]]:
    from gridwaveforms.data.dataloader import make_dataloader

    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    it = iter(loader)
    # Warm up one batch so worker startup is not counted.
    try:
        first = next(it)
    except StopIteration:
        logger.warning("Dataset yielded no batches; skipping.")
        return None

    bytes_per_sample = int(np.prod(first[0].shape[1:])) * first[0].element_size()

    t0 = time.perf_counter()
    n = 0
    for _ in range(batches):
        try:
            xb, _ = next(it)
        except StopIteration:
            break
        n += xb.shape[0]
    dt = time.perf_counter() - t0

    if dt <= 0 or n == 0:
        return None

    return {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "samples_per_s": n / dt,
        "MiB_per_s": (n * bytes_per_sample) / dt / 2**20,
        "batches": n // batch_size,
    }


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig) -> None:
    view = os.environ.get("BENCH_VIEW", "global")
    batches = int(os.environ.get("BENCH_BATCHES", "30"))
    batch_size = int(os.environ.get("BENCH_BATCH_SIZE", "128"))
    worker_grid = [
        int(w) for w in os.environ.get("BENCH_WORKERS", "0,4,8").split(",") if w
    ]

    print(f"=== bench_loader: view={view} topology={config.dataset.topology} ===")

    rss_before = _rss_gib()
    t0 = time.perf_counter()

    if view == "local":
        X, y, meta = load_local_windowed_dataset(config)
    else:
        X, y, meta = load_windowed_dataset(config)

    load_s = time.perf_counter() - t0
    rss_after = _rss_gib()

    logical_gib = (
        int(np.prod(X.shape)) * np.dtype(X.dtype).itemsize / 2**30
    )

    print(f"  X.shape           : {X.shape}")
    print(f"  X logical size    : {logical_gib:.1f} GiB")
    print(f"  load() wall time  : {load_s:.2f} s")
    print(f"  RSS before/after  : {rss_before:.2f} / {rss_after:.2f} GiB")
    print(f"  RSS delta         : {rss_after - rss_before:+.2f} GiB")
    print(f"  peak RSS          : {_peak_rss_gib():.2f} GiB")

    # The headline assertion: loading must not scale with dataset size.
    if rss_after - rss_before > 0.5 * logical_gib and logical_gib > 1.0:
        print(
            "  !! RSS grew with dataset size -- the loader is materializing X. "
            "This is the bug this benchmark exists to catch."
        )
    else:
        print("  OK: load() did not materialize X.")

    target = config.training.target_label
    if target not in y.columns:
        print(f"  (target_label {target!r} not in y; falling back to row index)")
        labels = np.arange(len(y), dtype=np.float32)
    else:
        labels = y[target].to_numpy()

    print()
    try:
        from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset
    except ImportError as exc:
        print(f"=== DataLoader throughput SKIPPED: {exc} ===")
        print('    (needs the ml extra: pip install -e ".[ml]")')
        print(f"  final peak RSS    : {_peak_rss_gib():.2f} GiB")
        print("bench_loader done (memory probe only).")
        return

    print(f"=== DataLoader throughput (batch_size={batch_size}, {batches} batches) ===")
    for layout in ("as_stored", "channels_first"):
        ds = WindowedMemmapDataset(X, labels, layout=layout)
        for workers in worker_grid:
            res = _bench(
                ds,
                batch_size=batch_size,
                num_workers=workers,
                pin_memory=True,
                batches=batches,
            )
            if res is None:
                continue
            print(
                f"  layout={layout:<14} workers={res['num_workers']:<3} "
                f"{res['samples_per_s']:9.1f} samples/s  {res['MiB_per_s']:8.1f} MiB/s"
            )

    print()
    print(f"  final peak RSS    : {_peak_rss_gib():.2f} GiB")
    print("bench_loader done.")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
