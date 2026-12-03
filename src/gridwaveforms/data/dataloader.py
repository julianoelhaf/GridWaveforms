# src/gridwaveforms/data/dataloader.py
"""
DataLoader construction for windowed datasets.

Exists because the raw combination of config fields is easy to get wrong in
ways that either crash or quietly starve the GPU:

* ``num_workers=0`` together with any ``prefetch_factor`` raises
  ``ValueError: prefetch_factor option could only be specified in
  multiprocessing`` on PyTorch >= 1.7.
* ``num_workers=0`` means every memmap page fault happens synchronously in the
  training process. Against a multi-hundred-GB file on a parallel filesystem
  the GPU idles through each one.
* ``persistent_workers=True`` with ``num_workers=0`` also raises.
* ``pin_memory=False`` makes every host-to-device copy pageable, so it cannot
  overlap with compute.

:func:`make_dataloader` resolves those interactions in one place.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


def default_num_workers(cap: int = 8) -> int:
    """
    Worker count from the CPUs actually allocated to this job.

    Prefers the SLURM allocation over the node's total core count -- on a shared
    GPU node ``os.cpu_count()`` reports the whole machine, which would
    oversubscribe a single-GPU allocation.
    """
    slurm = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get(
        "SLURM_JOB_CPUS_PER_NODE"
    )
    if slurm:
        try:
            avail = int(str(slurm).split("(")[0].split(",")[0])
        except ValueError:
            avail = 0
        if avail > 0:
            # Leave one core for the main process.
            return max(1, min(cap, avail - 1))

    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        avail = os.cpu_count() or 1
    return max(1, min(cap, avail - 1))


def make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: Optional[int] = None,
    prefetch_factor: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
    **kwargs: Any,
) -> DataLoader:
    """
    Build a DataLoader with the worker/prefetch/pin interactions resolved.

    Parameters
    ----------
    num_workers:
        ``None`` derives a sensible value from the SLURM allocation.
    prefetch_factor:
        Ignored (and forced to ``None``) when ``num_workers == 0``, which would
        otherwise raise.
    pin_memory:
        ``None`` enables pinning whenever CUDA is available.
    """
    if num_workers is None:
        num_workers = default_num_workers()
    num_workers = max(0, int(num_workers))

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory),
        "drop_last": drop_last,
        **kwargs,
    }

    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = (
            4 if prefetch_factor is None else int(prefetch_factor)
        )
        loader_kwargs.setdefault("persistent_workers", True)
    else:
        # Both of these raise when num_workers == 0.
        if prefetch_factor is not None:
            logger.warning(
                "prefetch_factor=%s ignored: it requires num_workers > 0.",
                prefetch_factor,
            )
        loader_kwargs.pop("persistent_workers", None)
        logger.warning(
            "num_workers=0: memmap page faults happen synchronously in the "
            "training process and the GPU will idle on I/O. Set "
            "training.num_workers > 0 for anything larger than a smoke test."
        )

    logger.info(
        "DataLoader: batch_size=%d, shuffle=%s, num_workers=%d, pin_memory=%s, "
        "prefetch_factor=%s, persistent_workers=%s",
        batch_size,
        shuffle,
        num_workers,
        loader_kwargs["pin_memory"],
        loader_kwargs.get("prefetch_factor"),
        loader_kwargs.get("persistent_workers", False),
    )

    return DataLoader(dataset, **loader_kwargs)


def make_dataloader_from_config(
    dataset: Dataset,
    config: Any,
    *,
    shuffle: bool,
    batch_size: Optional[int] = None,
    **kwargs: Any,
) -> DataLoader:
    """Convenience wrapper reading ``config.training.*``."""
    training = config.training
    return make_dataloader(
        dataset,
        batch_size=batch_size if batch_size is not None else training.batch_size,
        shuffle=shuffle,
        num_workers=getattr(training, "num_workers", None),
        prefetch_factor=getattr(training, "prefetch_factor", None),
        pin_memory=getattr(training, "pin_memory", None),
        **kwargs,
    )
