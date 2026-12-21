"""Additional tests for ``gridwaveforms.data`` (needs PyTorch).

Complements ``test_dataloader_factory.py`` and ``test_windowed_memmap_dataset.py``:
worker-count derivation from a malformed SLURM variable, the config-driven loader
factory, plain-sequence inputs and numeric binary targets.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gridwaveforms.data import dataloader as dl  # noqa: E402
from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset  # noqa: E402


@pytest.fixture
def dataset():
    X = np.arange(10 * 4 * 3, dtype=np.float32).reshape(10, 4, 3)
    return WindowedMemmapDataset(X, np.arange(10) % 2, task_type="binary")


@pytest.mark.parametrize("value", ["", "abc", "0"])
def test_unusable_slurm_value_falls_back_to_cpu_affinity(monkeypatch, value):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", value)
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE", raising=False)
    monkeypatch.setattr(dl.os, "sched_getaffinity", lambda pid: set(range(5)), raising=False)
    assert dl.default_num_workers() == 4  # one core left for the main process
    assert dl.default_num_workers(cap=2) == 2


def test_job_cpus_per_node_is_used_when_cpus_per_task_is_unset(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "6(x2)")
    assert dl.default_num_workers() == 5


def test_unset_num_workers_is_derived(monkeypatch, dataset):
    monkeypatch.setattr(dl, "default_num_workers", lambda: 1)
    loader = dl.make_dataloader(dataset, batch_size=2, shuffle=False, pin_memory=False)
    assert loader.num_workers == 1
    assert loader.prefetch_factor == 4
    assert loader.persistent_workers is True


def test_loader_from_config_reads_training_section(dataset):
    cfg = SimpleNamespace(
        training=SimpleNamespace(
            batch_size=4, num_workers=0, prefetch_factor=None, pin_memory=False
        )
    )
    loader = dl.make_dataloader_from_config(dataset, cfg, shuffle=False, drop_last=True)
    assert (loader.batch_size, loader.num_workers, loader.pin_memory) == (4, 0, False)
    assert len(loader) == 2  # 10 samples, drop_last
    xb, yb = next(iter(loader))
    assert xb.shape == (4, 4, 3) and yb.dtype == torch.float32

    override = dl.make_dataloader_from_config(dataset, cfg, shuffle=False, batch_size=5)
    assert override.batch_size == 5


def test_loader_from_config_tolerates_missing_optional_fields(monkeypatch, dataset):
    monkeypatch.setattr(dl, "default_num_workers", lambda: 0)
    cfg = SimpleNamespace(training=SimpleNamespace(batch_size=3))
    loader = dl.make_dataloader_from_config(dataset, cfg, shuffle=False)
    assert loader.batch_size == 3 and loader.num_workers == 0


def test_dataset_accepts_nested_lists():
    X = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    ds = WindowedMemmapDataset(X, [0.5, 1.5], task_type="regression")
    x, y = ds[1]
    assert x.dtype == torch.float32 and x.tolist() == [[5.0, 6.0], [7.0, 8.0]]
    assert y.item() == pytest.approx(1.5)


def test_numeric_binary_targets_keep_their_values(dataset):
    assert dataset.num_classes == 2
    assert dataset.class_to_idx == {0.0: 0, 1.0: 1}
    assert dataset.idx_to_class == {0: 0.0, 1: 1.0}
    assert [float(dataset[i][1]) for i in range(4)] == [0.0, 1.0, 0.0, 1.0]
    assert dataset[0][1].dtype == torch.float32
