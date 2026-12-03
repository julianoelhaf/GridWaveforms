# src/gridwaveforms/windows/local_view.py
"""
Lazy per-sensor ("local") view over a global windowed array.

Why this exists
---------------
The global windowed dataset is stored as ``(N, L, F)`` with
``F = n_locals * channels_per_local``. The local view wants
``(N * n_locals, L, channels_per_local)``.

Expressing that as NumPy operations::

    X.reshape(N, L, R, C).transpose(0, 2, 1, 3).reshape(N * R, L, C)

*looks* like a view but is not. Merging axes 0 and 1 after the transpose
requires ``stride_0 == R * stride_1``, i.e. ``L*R*C == R*C``, which only
holds when ``L == 1``. NumPy therefore falls back to a full copy, reading
the entire memmap into anonymous memory. For the IEEE39 dataset that is a
237 GiB allocation triggered by a single ``.reshape()``.

``LocalViewArray`` presents the same logical shape and indexing semantics
without ever materializing: row ``i`` maps to ``divmod(i, n_locals)`` and
reads one contiguous channel slice out of the backing memmap.

Read amplification
------------------
The backing layout is channels-last, so one local window's ``C`` channels
are ``C * itemsize`` contiguous bytes repeated every ``F * itemsize`` bytes.
Reading a single local window therefore touches roughly
``L * F * itemsize`` bytes of file to deliver ``L * C * itemsize`` bytes of
data. :meth:`LocalViewArray.read_amplification` reports that ratio so
callers can see the cost; the structural fix is to store the local/line
view directly (see ``create_line_windows.py``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)

IndexLike = Union[int, np.integer, slice, Sequence[int], np.ndarray]


# --------------------------------------------------------------------------- #
# Shared allocation guard for the lazy views
# --------------------------------------------------------------------------- #

# Batched indexing (`view[a:b]`, `view[mask]`, `view[idx_array]`) has to allocate
# the block it returns. Without a ceiling, `view[:]` allocates the entire dataset
# -- 237 GiB for the IEEE39 local view -- which is precisely what `__array__`
# refusing to materialize and `materialize()` demanding force=True exist to
# prevent. Guarding only `__array__` left the front door locked and the window
# open.
MAX_BATCH_GIB = 8.0


def _check_batch_allocation(
    n_rows: int,
    row_shape: Tuple[int, ...],
    itemsize: int,
    *,
    cls_name: str,
    max_gib: Optional[float] = None,
) -> None:
    """
    Raise before allocating an oversized batch from a lazy view.

    ``max_gib`` defaults to the module-level :data:`MAX_BATCH_GIB` read at CALL
    time, not as a default argument value -- a default argument would bind the
    number at import and make the constant look adjustable while silently
    ignoring any change to it.
    """
    if max_gib is None:
        max_gib = MAX_BATCH_GIB
    gib = n_rows * int(np.prod(row_shape)) * itemsize / 2**30
    if gib > max_gib:
        raise MemoryError(
            f"Indexing {cls_name} with {n_rows} rows would allocate "
            f"{gib:.1f} GiB, above the {max_gib:.1f} GiB batch guard. This view "
            "is lazy on purpose: index it per sample, wrap it in a Dataset, or "
            "take a smaller slice. Use .materialize(force=True) if a full copy "
            "is genuinely intended."
        )


class LocalViewArray:
    """
    Lazy ``(N * R, L, C)`` view over a global ``(N, L, R * C)`` array.

    Parameters
    ----------
    X_global:
        Backing array of shape ``(N, L, R * C)``. Typically a ``np.memmap``.
    n_locals:
        Number of local sensors ``R``.
    channels_per_local:
        Channels per sensor ``C``.

    Notes
    -----
    Indexing follows the contract documented on ``LocalViewWindowLoader``::

        X_local[gw * R + li, t, ch] == X_global[gw, t, li * C + ch]

    ``np.asarray(...)`` on this object deliberately raises rather than
    silently allocating the whole dataset. Use :meth:`materialize` when a
    real ndarray is genuinely wanted and the size is known to fit.
    """

    __slots__ = ("_X", "_n", "_l", "_r", "_c")

    def __init__(self, X_global: Any, n_locals: int, channels_per_local: int) -> None:
        if getattr(X_global, "ndim", None) != 3:
            raise ValueError(
                "X_global must have 3 dims (N, L, F), got "
                f"shape={getattr(X_global, 'shape', None)!r}"
            )

        n, l, f = X_global.shape
        if n_locals <= 0 or channels_per_local <= 0:
            raise ValueError(
                f"n_locals and channels_per_local must be > 0, got "
                f"{n_locals} and {channels_per_local}"
            )
        if n_locals * channels_per_local != f:
            raise ValueError(
                f"n_locals * channels_per_local ({n_locals} * {channels_per_local} = "
                f"{n_locals * channels_per_local}) does not match F={f}"
            )

        self._X = X_global
        self._n = int(n)
        self._l = int(l)
        self._r = int(n_locals)
        self._c = int(channels_per_local)

    # ------------------------------------------------------------------ #
    # ndarray-like surface
    # ------------------------------------------------------------------ #

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self._n * self._r, self._l, self._c)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self) -> np.dtype:
        return self._X.dtype

    @property
    def size(self) -> int:
        return self._n * self._r * self._l * self._c

    @property
    def nbytes(self) -> int:
        return self.size * self._X.dtype.itemsize

    @property
    def n_globals(self) -> int:
        """Number of global windows ``N``."""
        return self._n

    @property
    def n_locals(self) -> int:
        """Number of local sensors ``R``."""
        return self._r

    @property
    def channels_per_local(self) -> int:
        """Channels per local sensor ``C``."""
        return self._c

    @property
    def base(self) -> Any:
        """The backing global array (memmap), unmodified."""
        return self._X

    def __len__(self) -> int:
        return self._n * self._r

    def __repr__(self) -> str:
        return (
            f"LocalViewArray(shape={self.shape}, dtype={self.dtype}, "
            f"n_globals={self._n}, n_locals={self._r}, lazy=True)"
        )

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise RuntimeError(
            "Refusing to implicitly materialize LocalViewArray "
            f"({self.nbytes / 2**30:.1f} GiB, shape={self.shape}). "
            "This view is lazy on purpose: converting it to an ndarray reads "
            "the whole backing memmap into RAM. Index it directly (it supports "
            "the same indexing as an ndarray), wrap it in a Dataset, or call "
            ".materialize(force=True) if you really want a copy."
        )

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, tuple):
            if len(key) > 3:
                raise IndexError(
                    f"too many indices for LocalViewArray: got {len(key)}, expected at most 3"
                )
            row_key: Any = key[0]
            rest: Tuple[Any, ...] = key[1:]
        else:
            row_key, rest = key, ()

        if isinstance(row_key, (int, np.integer)):
            out = self._read_row(int(row_key))
            return out[rest] if rest else out

        rows = self._normalize_rows(row_key)
        _check_batch_allocation(
            rows.shape[0],
            (self._l, self._c),
            self.dtype.itemsize,
            cls_name="LocalViewArray",
        )
        out = np.empty((rows.shape[0], self._l, self._c), dtype=self.dtype)
        for k, row in enumerate(rows):
            out[k] = self._read_row(int(row))
        return out[(slice(None),) + rest] if rest else out

    def _normalize_rows(self, row_key: IndexLike) -> np.ndarray:
        total = len(self)
        if isinstance(row_key, slice):
            return np.arange(*row_key.indices(total), dtype=np.int64)

        rows = np.asarray(row_key)
        if rows.dtype == bool:
            if rows.shape != (total,):
                raise IndexError(
                    f"boolean index shape {rows.shape} does not match axis 0 length {total}"
                )
            return np.flatnonzero(rows).astype(np.int64, copy=False)
        if rows.ndim != 1:
            raise IndexError(
                f"only 1-D integer indexing is supported on axis 0, got ndim={rows.ndim}"
            )
        return rows.astype(np.int64, copy=False)

    def _read_row(self, i: int) -> np.ndarray:
        total = len(self)
        if i < 0:
            i += total
        if not 0 <= i < total:
            raise IndexError(f"index {i} is out of bounds for axis 0 with size {total}")

        gw, li = divmod(i, self._r)
        start = li * self._c
        # np.asarray() on the *slice* is safe and cheap: it is already the
        # small (L, C) window, not the whole dataset.
        return np.asarray(self._X[gw, :, start : start + self._c])

    # ------------------------------------------------------------------ #
    # Diagnostics / explicit escape hatch
    # ------------------------------------------------------------------ #

    def read_amplification(self) -> float:
        """
        Bytes touched per byte delivered when reading one local window.

        The backing layout is channels-last, so a local window's channels are
        strided across the file. Returns ``F / C`` (``= n_locals``), the ratio
        of file span to useful payload.
        """
        return float(self._r)

    def materialize(self, force: bool = False, max_gib: float = 8.0) -> np.ndarray:
        """
        Copy the whole local view into a real ndarray.

        Guarded on purpose: this is the operation that used to happen
        implicitly and OOM the job.

        Parameters
        ----------
        force:
            Required to exceed ``max_gib``.
        max_gib:
            Size ceiling in GiB above which materializing requires ``force``.
        """
        gib = self.nbytes / 2**30
        if gib > max_gib and not force:
            raise MemoryError(
                f"materialize() would allocate {gib:.1f} GiB (shape={self.shape}), "
                f"above the {max_gib:.1f} GiB guard. Pass force=True if that is "
                "genuinely intended, or keep using the lazy view."
            )

        logger.warning(
            "Materializing LocalViewArray: allocating %.2f GiB (shape=%s). "
            "This defeats the memmap; prefer lazy indexing.",
            gib,
            self.shape,
        )
        out = np.empty(self.shape, dtype=self.dtype)
        for i in range(len(self)):
            out[i] = self._read_row(i)
        return out
