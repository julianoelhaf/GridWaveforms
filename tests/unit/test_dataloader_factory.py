"""Tests for the DataLoader factory."""

from __future__ import annotations

import numpy as np
import pytest

# gridwaveforms.data requires torch, which is an optional extra (pip install -e ".[ml]").
# Skip rather than error in envs built for the windowing pipeline only.
torch = pytest.importorskip("torch")

from gridwaveforms.data.dataloader import default_num_workers, make_dataloader
from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset


N, L, F = 8, 5, 12


@pytest.fixture
def dataset() -> WindowedMemmapDataset:
    X = np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)
    return WindowedMemmapDataset(X, np.arange(N, dtype=np.float32))


# --------------------------------------------------------------------------- #
# The crash this factory exists to prevent
# --------------------------------------------------------------------------- #


def test_zero_workers_drops_prefetch_factor(dataset):
    """
    num_workers=0 with any prefetch_factor raises in torch. The shipped config
    used to pair num_workers=0 with prefetch_factor=2.
    """
    loader = make_dataloader(
        dataset, batch_size=2, shuffle=False, num_workers=0, prefetch_factor=2
    )
    assert loader.num_workers == 0
    assert len(list(loader)) == 4


def test_zero_workers_drops_persistent_workers(dataset):
    loader = make_dataloader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        persistent_workers=True,
    )
    assert loader.num_workers == 0
    assert len(list(loader)) == 4


def test_zero_workers_warns(dataset, caplog):
    """
    Attach caplog's handler to the module logger directly.

    gridwaveforms.utils.logging.get_logger sets ``propagate = False``, so records
    never reach the root logger where caplog installs its handler by default.
    Relying on that would make the assertion depend on logging plumbing rather
    than on behaviour.
    """
    from gridwaveforms.data import dataloader as dl_mod

    dl_mod.logger.addHandler(caplog.handler)
    try:
        make_dataloader(dataset, batch_size=2, shuffle=False, num_workers=0)
    finally:
        dl_mod.logger.removeHandler(caplog.handler)

    assert any("GPU will idle on I/O" in r.message for r in caplog.records)


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #


def test_worker_defaults_applied(dataset):
    loader = make_dataloader(dataset, batch_size=2, shuffle=False, num_workers=2)
    assert loader.num_workers == 2
    assert loader.prefetch_factor == 4
    assert loader.persistent_workers is True


def test_explicit_prefetch_factor_respected(dataset):
    loader = make_dataloader(
        dataset, batch_size=2, shuffle=False, num_workers=2, prefetch_factor=7
    )
    assert loader.prefetch_factor == 7


def test_pin_memory_follows_cuda_when_unset(dataset):
    loader = make_dataloader(dataset, batch_size=2, shuffle=False, num_workers=0)
    assert loader.pin_memory is torch.cuda.is_available()


def test_pin_memory_explicit_overrides(dataset):
    loader = make_dataloader(
        dataset, batch_size=2, shuffle=False, num_workers=0, pin_memory=False
    )
    assert loader.pin_memory is False


def test_negative_workers_clamped(dataset):
    loader = make_dataloader(dataset, batch_size=2, shuffle=False, num_workers=-1)
    assert loader.num_workers == 0


# --------------------------------------------------------------------------- #
# Worker-count derivation
# --------------------------------------------------------------------------- #


def test_default_num_workers_uses_slurm_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    assert default_num_workers(cap=8) == 8
    assert default_num_workers(cap=32) == 15


def test_default_num_workers_handles_slurm_list_form(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "4(x2)")
    assert default_num_workers(cap=8) == 3


def test_default_num_workers_is_at_least_one(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    assert default_num_workers() >= 1


def test_default_num_workers_without_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE", raising=False)
    assert default_num_workers() >= 1


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #


def test_batches_have_expected_shape(dataset):
    loader = make_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0)
    xb, yb = next(iter(loader))
    assert xb.shape == (4, L, F)
    assert yb.shape == (4,)


def test_drop_last(dataset):
    loader = make_dataloader(
        dataset, batch_size=3, shuffle=False, num_workers=0, drop_last=True
    )
    assert len(list(loader)) == 2
