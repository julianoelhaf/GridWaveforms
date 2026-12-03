"""
Tests for LocalViewArray.

These deliberately assert *laziness*, not just correctness of values. The bug
this class replaces was invisible to the existing tests because they ran on
2x4x12 arrays, where a full copy is indistinguishable from a view. Every
assertion here holds at any size.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridwaveforms.windows.local_view import LocalViewArray


N, L, R, C = 3, 5, 4, 6
F = R * C


@pytest.fixture
def X_global() -> np.ndarray:
    return np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)


@pytest.fixture
def memmap_global(tmp_path) -> np.memmap:
    """A read-only memmap, matching how GlobalWindowLoader opens X."""
    path = tmp_path / "X.raw"
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=(N, L, F))
    arr[:] = np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)
    arr.flush()
    del arr
    return np.memmap(path, dtype=np.float32, mode="r", shape=(N, L, F))


# --------------------------------------------------------------------------- #
# Shape / metadata
# --------------------------------------------------------------------------- #


def test_shape_and_metadata(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)

    assert v.shape == (N * R, L, C)
    assert v.ndim == 3
    assert len(v) == N * R
    assert v.dtype == np.float32
    assert v.size == N * R * L * C
    assert v.nbytes == N * R * L * C * 4
    assert v.n_globals == N
    assert v.n_locals == R
    assert v.channels_per_local == C
    # Total element count is preserved by the view.
    assert v.size == X_global.size


def test_rejects_inconsistent_factorization(X_global):
    with pytest.raises(ValueError, match="does not match F"):
        LocalViewArray(X_global, n_locals=R + 1, channels_per_local=C)


def test_rejects_non_3d():
    with pytest.raises(ValueError, match="3 dims"):
        LocalViewArray(np.zeros((4, 4)), n_locals=2, channels_per_local=2)


# --------------------------------------------------------------------------- #
# Laziness -- the actual point of the class
# --------------------------------------------------------------------------- #


def test_does_not_copy_backing_array(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    assert v.base is X_global


def test_asarray_refuses_to_materialize(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    with pytest.raises(RuntimeError, match="Refusing to implicitly materialize"):
        np.asarray(v)


def test_materialize_requires_force_above_guard(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    with pytest.raises(MemoryError, match="above the"):
        v.materialize(max_gib=0.0)


def test_materialize_matches_reference_reshape(X_global):
    """The lazy view must agree element-for-element with the old expression."""
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    reference = (
        X_global.reshape(N, L, R, C).transpose(0, 2, 1, 3).reshape(N * R, L, C)
    )
    np.testing.assert_array_equal(v.materialize(force=True), reference)


def test_read_amplification_is_n_locals(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    assert v.read_amplification() == float(R)


# --------------------------------------------------------------------------- #
# Indexing contract
# --------------------------------------------------------------------------- #


def test_mapping_contract_exhaustive(X_global):
    """X_local[gw*R + li, t, ch] == X_global[gw, t, li*C + ch] for all indices."""
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    for gw in range(N):
        for li in range(R):
            for ch in range(C):
                np.testing.assert_array_equal(
                    v[gw * R + li, :, ch],
                    X_global[gw, :, li * C + ch],
                )


def test_scalar_index_shape(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    assert v[0].shape == (L, C)


def test_negative_index(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    np.testing.assert_array_equal(v[-1], v[N * R - 1])


def test_out_of_bounds_raises(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    with pytest.raises(IndexError):
        _ = v[N * R]


def test_slice_index(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    ref = v.materialize(force=True)
    np.testing.assert_array_equal(v[2:7], ref[2:7])
    np.testing.assert_array_equal(v[::3], ref[::3])


def test_fancy_index(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    ref = v.materialize(force=True)
    rows = np.array([5, 0, 11, 2])
    np.testing.assert_array_equal(v[rows], ref[rows])


def test_boolean_index(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    ref = v.materialize(force=True)
    mask = np.zeros(N * R, dtype=bool)
    mask[[1, 4, 9]] = True
    np.testing.assert_array_equal(v[mask], ref[mask])


def test_tuple_index_with_array_rows(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    ref = v.materialize(force=True)
    rows = np.array([3, 7])
    np.testing.assert_array_equal(v[rows, :, 2], ref[rows, :, 2])


def test_too_many_indices(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    with pytest.raises(IndexError, match="too many indices"):
        _ = v[0, 0, 0, 0]


# --------------------------------------------------------------------------- #
# Memmap backing
# --------------------------------------------------------------------------- #


def test_works_against_readonly_memmap(memmap_global):
    v = LocalViewArray(memmap_global, n_locals=R, channels_per_local=C)
    assert v.base is memmap_global
    for gw in range(N):
        for li in range(R):
            np.testing.assert_array_equal(
                v[gw * R + li],
                memmap_global[gw, :, li * C : (li + 1) * C],
            )


# --------------------------------------------------------------------------- #
# Batched-allocation guard
# --------------------------------------------------------------------------- #


def test_full_slice_is_guarded(X_global):
    """
    `view[:]` must not quietly allocate the whole dataset.

    __array__ refusing and materialize() demanding force=True are pointless if
    the slice path allocates the same bytes without a word.
    """
    from gridwaveforms.windows import local_view as lv

    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    original = lv.MAX_BATCH_GIB
    lv.MAX_BATCH_GIB = 1e-9
    try:
        with pytest.raises(MemoryError, match="batch guard"):
            _ = v[:]
    finally:
        lv.MAX_BATCH_GIB = original


def test_batch_guard_scales_with_request(monkeypatch, X_global):
    from gridwaveforms.windows import local_view as lv

    monkeypatch.setattr(lv, "MAX_BATCH_GIB", 1e-9)
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    with pytest.raises(MemoryError, match="above the"):
        _ = v[0:2]
    # Scalar access is never guarded -- it is the intended access pattern.
    assert v[0].shape == (L, C)


def test_batch_guard_allows_normal_batches(X_global):
    v = LocalViewArray(X_global, n_locals=R, channels_per_local=C)
    assert v[0:4].shape == (4, L, C)
    assert v[np.array([0, 1])].shape == (2, L, C)
