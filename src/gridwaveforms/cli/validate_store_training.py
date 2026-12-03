# src/gridwaveforms/cli/validate_store_training.py
"""
End-to-end check that an episode store is usable for training.

``check_episode_store`` proves the derived windows equal the materialized ones on
disk; the benchmarks measure read speed. Neither shows the format survives a
training loop -- that derived labels arrive where a model expects them, that the
Dataset and DataLoader compose over a lazy view, and that gradients flow.

This loads the SAME dataset both ways, asserts they agree, then runs optimizer
steps on each and compares. It is a smoke test, not a benchmark: the model is
deliberately trivial.

Determinism matters here. Without it, a float-level difference in the loss
trajectory cannot be attributed -- it may be cuDNN algorithm selection rather
than the storage format, and the tool would be unable to say which. So
deterministic algorithms are requested, every batch fed to the model is digested
and compared (not just the first), and the verdict distinguishes "bit-identical"
from "equal within tolerance" instead of reporting both as success.

Usage::

    sbatch hpc/validate_store_training_alex.sh <DATASET_CONFIG> <WINDOW_LENGTH> \
        <DATASET_TYPE>
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torch.nn as nn

from gridwaveforms.api import load_windowed_dataset
from gridwaveforms.config import MainConfig
from gridwaveforms.constants import FAULT_TARGET_TASK_TYPE
from gridwaveforms.data.dataloader import make_dataloader
from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset


def _p(*args: Any) -> None:
    """Print flushed: library logs go to stderr, so unflushed stdout interleaves."""
    print(*args, flush=True)


class TinyNet(nn.Module):
    """Minimal 1-D conv head. Only job is to consume (N, C, L) and emit n_out logits."""

    def __init__(self, in_channels: int, n_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _task_for(target: str) -> str:
    """Task type from the existing target map, rather than assuming binary."""
    if target in FAULT_TARGET_TASK_TYPE:
        return FAULT_TARGET_TASK_TYPE[target]
    _p(f"  ! target {target!r} not in FAULT_TARGET_TASK_TYPE; assuming 'binary'")
    return "binary"


def _load(config: MainConfig, source: str) -> Tuple[Any, np.ndarray, Dict[str, Any]]:
    t0 = time.perf_counter()
    X, y, meta = load_windowed_dataset(config, source=source)
    dt = time.perf_counter() - t0

    target = config.training.target_label
    if target not in y.columns:
        raise SystemExit(
            f"target_label {target!r} missing from labels loaded via {source!r}; "
            f"available: {sorted(y.columns)[:12]}"
        )

    _p(f"  [{source}] load() {dt:6.2f}s  X={X.shape}  y={y.shape}  "
       f"type={type(X).__name__}  meta.source={meta.get('source')!r}")
    return X, y[target].to_numpy(), meta


def _labels_agree(a: np.ndarray, b: np.ndarray) -> Optional[str]:
    """
    Compare two label arrays without forcing a dtype.

    Casting to int64 (as this originally did) raises on a string/categorical
    target and silently truncates a float one -- so a regression target differing
    by 0.02 would have compared equal, which is exactly the discrepancy this tool
    exists to catch.
    """
    if len(a) != len(b):
        return f"label count differs: {len(a)} vs {len(b)}"
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        af = a.astype(np.float64)
        bf = b.astype(np.float64)
        if not np.allclose(af, bf, rtol=0, atol=0, equal_nan=True):
            return f"float target differs (max delta {np.nanmax(np.abs(af - bf)):.3e})"
        return None
    if not np.array_equal(a.astype(str), b.astype(str)):
        n = int((a.astype(str) != b.astype(str)).sum())
        return f"target differs in {n}/{len(a)} rows"
    return None


def _train(
    X: Any,
    labels: np.ndarray,
    *,
    task_type: str,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """A few optimizer steps, deterministic and in fixed order so runs compare."""
    torch.manual_seed(0)

    ds = WindowedMemmapDataset(X, labels, task_type=task_type)
    # num_workers=None lets make_dataloader derive the count from
    # SLURM_CPUS_PER_TASK; hardcoding 4 left 12 of the job's 16 cores idle and
    # made the reported samples/s loader-bound.
    loader = make_dataloader(
        ds, batch_size=batch_size, shuffle=False, num_workers=None, drop_last=True
    )

    n_channels = int(X.shape[2])
    if task_type == "multiclass":
        n_out = int(ds.num_classes or 2)
        loss_fn: nn.Module = nn.CrossEntropyLoss()
    elif task_type == "regression":
        n_out, loss_fn = 1, nn.MSELoss()
    else:
        n_out, loss_fn = 1, nn.BCEWithLogitsLoss()

    model = TinyNet(n_channels, n_out).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    losses: List[float] = []
    digests: List[str] = []
    seen = 0
    t0 = time.perf_counter()

    for i, (xb, yb) in enumerate(loader):
        if i >= steps:
            break

        # Digest EVERY batch, not just the first: comparing one sample of ~1280
        # cannot tell a storage difference from a fluke elsewhere in the epoch.
        digests.append(hashlib.sha256(xb.numpy().tobytes()).hexdigest())

        # Storage is (L, C); Conv1d wants (C, L). Permuting on-device beats a
        # per-sample CPU transpose -- see the layout note on WindowedMemmapDataset.
        xb = xb.to(device, non_blocking=True).permute(0, 2, 1).contiguous()
        yb = yb.to(device, non_blocking=True)

        # Standardize per (sample, channel). These are raw EMT measurements --
        # volts and amps at 110 kV, order 1e5. Unscaled they drive
        # BCEWithLogitsLoss to ~195 at init (it should start near 0.69) and the
        # run reaches NaN in a few steps. A property of the measurements, not of
        # either storage format, but it makes the two sources incomparable.
        mu = xb.mean(dim=2, keepdim=True)
        sigma = xb.std(dim=2, keepdim=True).clamp_min(1e-6)
        xb = (xb - mu) / sigma

        out = model(xb)
        opt.zero_grad()
        if task_type == "multiclass":
            loss = loss_fn(out, yb.long())
        else:
            loss = loss_fn(out.squeeze(-1), yb.float())
        loss.backward()
        opt.step()

        losses.append(float(loss.detach().cpu()))
        seen += xb.shape[0]

    dt = time.perf_counter() - t0
    return {
        "losses": losses,
        "digests": digests,
        "samples_per_s": seen / dt if dt > 0 else float("nan"),
        "n_channels": n_channels,
        "n_batches": len(losses),
    }


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig) -> None:
    steps = int(os.environ.get("VALIDATE_STEPS", "20"))
    batch_size = int(os.environ.get("VALIDATE_BATCH", "64"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # warn_only: some ops have no deterministic CUDA implementation; a warning is
    # preferable to aborting, and the digest comparison below is the real check.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False

    target = config.training.target_label
    task_type = _task_for(target)

    _p("=== validate_store_training ===")
    _p(f"  topology : {config.dataset.topology}")
    _p(f"  W / S    : {config.window_extraction.window_length} / "
       f"{config.window_extraction.step_length_seconds}")
    _p(f"  device   : {device}   deterministic: requested")
    _p(f"  target   : {target}  (task_type={task_type})")
    _p("")

    _p("--- loading both ways ---")
    Xm, ym, meta_m = _load(config, "materialized")
    Xe, ye, meta_e = _load(config, "episode_store")

    _p("")
    _p("--- do the two sources agree? ---")
    problems: List[str] = []

    # Guard against comparing a source with itself and calling it a PASS.
    if meta_m.get("source") == meta_e.get("source"):
        problems.append(
            f"both loads resolved to source={meta_m.get('source')!r}; nothing was "
            "actually compared"
        )
    else:
        _p(f"  backends         : {meta_m.get('source')!r} vs {meta_e.get('source')!r}")

    fn_m = list(meta_m.get("feature_names") or [])
    fn_e = list(meta_e.get("feature_names") or [])
    if fn_m != fn_e:
        problems.append("feature_names differ between sources (channel semantics)")
    elif fn_m:
        _p(f"  feature_names    : identical ({len(fn_m)} channels)")

    if tuple(Xm.shape) != tuple(Xe.shape):
        problems.append(f"shape differs: {Xm.shape} vs {Xe.shape}")
    else:
        _p(f"  shape            : {tuple(Xm.shape)} (identical)")

    label_problem = _labels_agree(ym, ye)
    if label_problem:
        problems.append(label_problem)
    else:
        _p(f"  target values    : identical ({len(ym)} rows)")

    # Fail before training: with mismatched shapes the two runs can yield
    # different batch counts, and the comparison below would raise instead of
    # reporting the mismatch already in hand.
    if problems:
        _p("")
        _p("FAILED before training:")
        for p in problems:
            _p(f"  - {p}")
        raise SystemExit(1)

    _p("")
    _p(f"--- training up to {steps} steps from each source ---")
    res_m = _train(Xm, ym, task_type=task_type, steps=steps,
                   batch_size=batch_size, device=device)
    res_e = _train(Xe, ye, task_type=task_type, steps=steps,
                   batch_size=batch_size, device=device)

    if not res_m["losses"] or not res_e["losses"]:
        _p(f"  no optimizer steps ran (materialized={res_m['n_batches']} batches, "
           f"episode_store={res_e['n_batches']}). Reduce VALIDATE_BATCH or raise "
           "VALIDATE_STEPS; nothing was validated.")
        raise SystemExit(1)

    for tag, res in (("materialized ", res_m), ("episode_store", res_e)):
        _p(f"  [{tag}] loss {res['losses'][0]:.5f} -> {res['losses'][-1]:.5f}   "
           f"{res['samples_per_s']:8.1f} samples/s  ({res['n_batches']} batches)")

    _p("")
    _p("  NB: samples/s is NOT a controlled comparison -- the materialized source")
    _p("  is measured first on a cold page cache and the store is 7x smaller, so it")
    _p("  caches better. Use gridwaveforms.cli.bench_direct for throughput.")

    _p("")
    _p("--- equivalence in the training loop ---")
    if res_m["n_channels"] != res_e["n_channels"]:
        problems.append(
            f"channel count differs: {res_m['n_channels']} vs {res_e['n_channels']}"
        )

    if res_m["n_batches"] != res_e["n_batches"]:
        problems.append(
            f"batch count differs: {res_m['n_batches']} vs {res_e['n_batches']}"
        )
    elif res_m["digests"] == res_e["digests"]:
        _p(f"  data fed to model            : bit-identical across all "
           f"{res_m['n_batches']} batches")
    else:
        first = next(
            i for i, (a, b) in enumerate(zip(res_m["digests"], res_e["digests"]))
            if a != b
        )
        problems.append(f"data fed to the model differs, first at batch {first}")

    both_finite = all(np.isfinite(res_m["losses"])) and all(
        np.isfinite(res_e["losses"])
    )
    if both_finite:
        _p("  losses finite                : yes (gradients flowed)")
    else:
        problems.append(
            "the toy model diverged (non-finite loss) -- fix the training setup "
            "before drawing any conclusion about the storage formats"
        )

    # With different batch counts the loss lists differ in length; that is already
    # reported above, and comparing them element-wise would raise.
    same_length = len(res_m["losses"]) == len(res_e["losses"])
    exact = same_length and np.array_equal(res_m["losses"], res_e["losses"])
    if exact:
        _p("  loss trajectory              : identical step for step")
    elif not same_length:
        _p("  loss trajectory              : not comparable (batch counts differ, see above)")
    elif both_finite and np.allclose(
        res_m["losses"], res_e["losses"], rtol=1e-5, atol=1e-6
    ):
        worst = float(
            np.max(np.abs(np.array(res_m["losses"]) - np.array(res_e["losses"])))
        )
        _p(f"  loss trajectory              : equal within tolerance "
           f"(max delta {worst:.3e}, NOT bit-identical)")
    elif both_finite:
        worst = float(
            np.max(np.abs(np.array(res_m["losses"]) - np.array(res_e["losses"])))
        )
        problems.append(
            f"loss trajectories differ beyond tolerance (max delta {worst:.3e})"
        )
    else:
        _p("  loss trajectory              : not comparable (see divergence above)")

    _p("")
    if problems:
        _p("FAILED:")
        for p in problems:
            _p(f"  - {p}")
        raise SystemExit(1)

    # Say which it was. Reporting a tolerance-level match as "identically" is how
    # an earlier version of this tool overstated its own result.
    if exact:
        _p("PASS: identical data and an identical loss trajectory from both sources.")
    else:
        _p("PASS (with caveat): the data fed to the model was bit-identical, but the")
        _p("loss trajectories match only within float tolerance -- residual GPU")
        _p("nondeterminism, not a storage difference, since the inputs were equal.")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
