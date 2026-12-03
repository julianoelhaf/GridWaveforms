"""Tests for WindowedMemmapDataset."""

from __future__ import annotations

import numpy as np
import pytest

# gridwaveforms.data requires torch, which is an optional extra (pip install -e ".[ml]").
# Skip rather than error in envs built for the windowing pipeline only.
torch = pytest.importorskip("torch")

from gridwaveforms.data.windowed_memmap_dataset import WindowedMemmapDataset
from gridwaveforms.windows.local_view import LocalViewArray


N, L, F = 8, 5, 12


@pytest.fixture
def X() -> np.ndarray:
    return np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)


@pytest.fixture
def X_memmap(tmp_path) -> np.memmap:
    path = tmp_path / "X.raw"
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=(N, L, F))
    arr[:] = np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)
    arr.flush()
    del arr
    return np.memmap(path, dtype=np.float32, mode="r", shape=(N, L, F))


@pytest.fixture
def y() -> np.ndarray:
    return np.arange(N, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Basics
# --------------------------------------------------------------------------- #


def test_getitem_shape_and_dtype(X, y):
    ds = WindowedMemmapDataset(X, y)
    x0, y0 = ds[0]
    assert x0.shape == (L, F)
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.float32
    assert len(ds) == N


def test_length_mismatch_raises(X):
    with pytest.raises(ValueError, match="Length mismatch"):
        WindowedMemmapDataset(X, np.zeros(N + 1))


def test_indices_select_subset(X, y):
    ds = WindowedMemmapDataset(X, y, indices=[5, 1])
    assert len(ds) == 2
    np.testing.assert_array_equal(ds[0][0].numpy(), X[5])
    np.testing.assert_array_equal(ds[1][0].numpy(), X[1])


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def test_channels_first_layout(X, y):
    ds = WindowedMemmapDataset(X, y, layout="channels_first")
    x0, _ = ds[0]
    assert x0.shape == (F, L)
    np.testing.assert_array_equal(x0.numpy(), X[0].T)
    assert x0.is_contiguous()


def test_invalid_layout_raises(X, y):
    with pytest.raises(ValueError, match="Unknown layout"):
        WindowedMemmapDataset(X, y, layout="NCHW")


# --------------------------------------------------------------------------- #
# Read-only memmap must not be aliased
# --------------------------------------------------------------------------- #


def test_tensor_from_readonly_memmap_is_writable(X_memmap, y):
    """
    torch.from_numpy on a read-only array yields a tensor that claims to be
    writable while aliasing read-only pages. The Dataset must copy.
    """
    ds = WindowedMemmapDataset(X_memmap, y)
    x0, _ = ds[0]
    original = x0.clone()
    x0 += 1.0  # must not raise, and must not touch the file
    assert torch.equal(x0, original + 1.0)
    np.testing.assert_array_equal(np.asarray(X_memmap[0]), original.numpy())


def test_no_warning_on_readonly_memmap(X_memmap, y, recwarn):
    ds = WindowedMemmapDataset(X_memmap, y)
    _ = ds[0]
    assert not [w for w in recwarn if "not writable" in str(w.message)]


# --------------------------------------------------------------------------- #
# Task types
# --------------------------------------------------------------------------- #


def test_invalid_task_type_raises(X, y):
    """'classification' used to fall through to regression semantics silently."""
    with pytest.raises(ValueError, match="Unknown task_type"):
        WindowedMemmapDataset(X, y, task_type="classification")


def test_multiclass_encoding(X):
    labels = np.array(["a", "b", "a", "c", "b", "c", "a", "b"])
    ds = WindowedMemmapDataset(X, labels, task_type="multiclass")
    assert ds.num_classes == 3
    assert ds.class_to_idx == {"a": 0, "b": 1, "c": 2}
    assert ds[0][1].dtype == torch.long
    assert ds[0][1].item() == 0
    assert ds[3][1].item() == 2


def test_multiclass_reuses_train_class_to_idx(X):
    labels = np.array(["a", "b", "a", "c", "b", "c", "a", "b"])
    train = WindowedMemmapDataset(X, labels, task_type="multiclass", indices=[0, 1])
    val = WindowedMemmapDataset(
        X, labels, task_type="multiclass", class_to_idx=train.class_to_idx, indices=[3]
    )
    assert val.class_to_idx == train.class_to_idx
    assert val[0][1].item() == 2


def test_multiclass_unknown_label_raises(X):
    labels = np.array(["a", "b", "a", "c", "b", "c", "a", "b"])
    with pytest.raises(KeyError, match="not in class_to_idx"):
        WindowedMemmapDataset(
            X, labels, task_type="multiclass", class_to_idx={"a": 0, "b": 1}
        )


def test_binary_string_labels(X):
    labels = np.array(["no", "yes", "no", "yes", "no", "yes", "no", "yes"])
    ds = WindowedMemmapDataset(X, labels, task_type="binary")
    assert ds.num_classes == 2
    assert ds[0][1].item() == 0.0
    assert ds[1][1].item() == 1.0
    assert ds[0][1].dtype == torch.float32


def test_binary_wrong_cardinality_raises(X):
    labels = np.array(["a", "b", "c", "a", "b", "c", "a", "b"])
    with pytest.raises(ValueError, match="requires 2 labels"):
        WindowedMemmapDataset(X, labels, task_type="binary")


def test_regression(X, y):
    ds = WindowedMemmapDataset(X, y, task_type="regression")
    assert ds.num_classes is None
    assert ds[2][1].item() == pytest.approx(2.0)


def test_squeezes_trailing_singleton_label_axis(X):
    ds = WindowedMemmapDataset(X, np.arange(N, dtype=np.float32).reshape(N, 1))
    assert ds[0][1].ndim == 0


# --------------------------------------------------------------------------- #
# Batched fetch
# --------------------------------------------------------------------------- #


def test_getitems_matches_getitem_and_preserves_order(X, y):
    ds = WindowedMemmapDataset(X, y)
    batch = [6, 0, 3]
    out = ds.__getitems__(batch)
    assert len(out) == len(batch)
    for k, i in enumerate(batch):
        expected_x, expected_y = ds[i]
        assert torch.equal(out[k][0], expected_x)
        assert torch.equal(out[k][1], expected_y)


def test_getitems_respects_indices_mapping(X, y):
    ds = WindowedMemmapDataset(X, y, indices=[7, 2, 5])
    out = ds.__getitems__([0, 1, 2])
    np.testing.assert_array_equal(out[0][0].numpy(), X[7])
    np.testing.assert_array_equal(out[1][0].numpy(), X[2])
    np.testing.assert_array_equal(out[2][0].numpy(), X[5])


# --------------------------------------------------------------------------- #
# Interop with the lazy local view
# --------------------------------------------------------------------------- #


def test_accepts_lazy_local_view_without_materializing(X_memmap):
    """
    The Dataset must not call np.asarray() on X: LocalViewArray raises there on
    purpose, because converting it reads the whole dataset into RAM.
    """
    R, C = 2, 6
    view = LocalViewArray(X_memmap, n_locals=R, channels_per_local=C)
    labels = np.zeros(len(view), dtype=np.float32)

    ds = WindowedMemmapDataset(view, labels)

    assert ds.X is view  # not copied, not converted
    assert len(ds) == N * R
    x0, _ = ds[0]
    assert x0.shape == (L, C)
    np.testing.assert_array_equal(x0.numpy(), np.asarray(X_memmap[0, :, 0:C]))


def test_lazy_local_view_channels_first(X_memmap):
    view = LocalViewArray(X_memmap, n_locals=2, channels_per_local=6)
    labels = np.zeros(len(view), dtype=np.float32)
    ds = WindowedMemmapDataset(view, labels, layout="channels_first")
    assert ds[0][0].shape == (6, L)




# --------------------------------------------------------------------------- #
# Interop with the episode store
# --------------------------------------------------------------------------- #


def test_dataset_over_episode_window_array(tmp_path):
    """
    The episode store must reach training without any Dataset changes -- that is
    why EpisodeWindowArray mimics the ndarray surface instead of introducing its
    own Dataset type.
    """
    from gridwaveforms.windows.episode_store import (
        EpisodeStore,
        EpisodeWindowArray,
        GridParams,
        write_episode_store,
    )

    feature_names = [
        f"End{end}_{qty}_L{phase}_{unit}"
        for end in ("A", "B")
        for qty, unit in (("Isec", "A"), ("Usec", "V"))
        for phase in (1, 2, 3)
    ]
    n_feat = len(feature_names)

    episodes = []
    for e in range(2):
        length = 30
        sig = np.arange(length * n_feat, dtype=np.float32).reshape(length, n_feat)
        tim = np.arange(length, dtype=np.float64) / 9600 + e
        episodes.append((sig, tim, {"sample_id": e}))

    sig_p, time_p, ep_p = (
        tmp_path / "E.raw",
        tmp_path / "E_time.raw",
        tmp_path / "E_episodes.parquet",
    )
    write_episode_store(
        signal_path=sig_p,
        time_path=time_p,
        episodes_path=ep_p,
        episodes=episodes,
        feature_names=feature_names,
    )

    store = EpisodeStore(sig_p, time_p, ep_p)
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    X = EpisodeWindowArray(store, grid)

    ds = WindowedMemmapDataset(X, np.zeros(len(X), dtype=np.float32))
    assert ds.X is X  # not copied, not converted
    assert len(ds) == len(X)

    x0, _ = ds[0]
    assert x0.shape == (10, n_feat)
    np.testing.assert_array_equal(x0.numpy(), X[0])

    ds_cf = WindowedMemmapDataset(
        X, np.zeros(len(X), dtype=np.float32), layout="channels_first"
    )
    assert ds_cf[0][0].shape == (n_feat, 10)


def test_channels_first_is_contiguous_and_decoupled(X_memmap, y):
    """
    The channels_first window must be C-contiguous AND a real copy.

    Guards the two wrong implementations measured in
    `gridwaveforms.cli.bench_window_copy`:
      * `ascontiguousarray(row.T)` can return the read-only memmap view when the
        transposed input is already flagged contiguous, so writes would fault.
      * `.T.astype(f32)` defaults to order="K" and returns an F-ordered array --
        fast only because it never reorders memory.
    """
    ds = WindowedMemmapDataset(X_memmap, y, layout="channels_first")
    x0, _ = ds[0]

    assert x0.shape == (F, L)
    assert x0.is_contiguous()  # not F-ordered
    np.testing.assert_array_equal(x0.numpy(), np.asarray(X_memmap[0]).T)

    before = np.array(X_memmap[0], copy=True)
    x0 += 1.0  # must not fault and must not touch the file
    np.testing.assert_array_equal(np.asarray(X_memmap[0]), before)


def test_channels_first_single_channel_still_copies(tmp_path):
    """
    C == 1 is the case where a transposed view IS flagged C_CONTIGUOUS, so a
    non-copying implementation would hand back read-only memmap pages.
    """
    path = tmp_path / "X1.raw"
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=(3, L, 1))
    arr[:] = np.arange(3 * L, dtype=np.float32).reshape(3, L, 1)
    arr.flush()
    del arr
    ro = np.memmap(path, dtype=np.float32, mode="r", shape=(3, L, 1))

    ds = WindowedMemmapDataset(ro, np.zeros(3, np.float32), layout="channels_first")
    x0, _ = ds[0]
    assert x0.shape == (1, L)
    assert x0.is_contiguous()
    x0 += 1.0  # must not fault
    np.testing.assert_array_equal(np.asarray(ro[0]).ravel(), np.arange(L))
