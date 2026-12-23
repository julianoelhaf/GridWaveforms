# src/gridwaveforms/windows/episode_store.py
"""
Episode-contiguous storage for windowed training data.

Why
---
The current format materializes every window to disk. With ``W=0.05 s`` and
``S=0.005 s`` at 9.6 kHz that is ``L=480`` samples advanced 48 at a time, so a
23-window episode stores ``23*480 = 11040`` samples of a ``22*48 + 480 = 1536``
sample span -- a **7.2x** redundancy. The IEEE39 partition is 237 GiB holding
about 33 GiB of distinct signal.

This module stores each episode's period-of-interest slice **once** and derives
windows at load time. Three consequences:

* disk and read bandwidth drop by the redundancy factor;
* ``window_length`` and ``step_length_seconds`` stop being baked into the
  artifact -- one store serves every ``(W, S)``. Template345kV currently keeps a
  43 GiB ``W0p020`` file and an 86 GiB ``W0p050`` file describing the same
  signal;
* windows stay contiguous reads, so per-sample I/O is unchanged.

Exact parity
------------
Window bounds and window labels are both pure functions of episode-level data:

* the extraction grid in ``create_sliding_windows`` is deterministic --
  ``offset_samples`` is ``0`` for the default stride and ``step_length // 2``
  otherwise, then windows advance by ``step_length`` while they fit;
* ``_assign_window_label`` depends only on ``EpisodeLabels``, the window start
  time, the window length, and the sampling frequency.

So this store reproduces the existing artifacts rather than approximating them.
The per-sample time vector is kept alongside the signal (0.34% overhead at
``F=594``) so window start times are the original float64 values rather than
values reconstructed from ``t0 + i*dt``; ``gridwaveforms.check_episode_store``
uses that to assert byte-level parity against an already-produced ``X_*.raw``.

Layout
------
``E_<topology>_P<poi>.raw``            float32 ``(T_total, F)``  -- signal
``E_<topology>_P<poi>_time.raw``       float64 ``(T_total,)``    -- sample times
``E_<topology>_P<poi>.raw.meta.json``  feature metadata (shared writer)
``E_<topology>_P<poi>_episodes.parquet``  one row per episode:
    ``episode_index, offset, length, t_first`` + every ``EpisodeLabels`` field
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from filelock import FileLock

from gridwaveforms.constants import DEFAULT_STRIDE
from gridwaveforms.timebase import crop_boundary_suffix
from gridwaveforms.timing import ONSET_ANCHORED, resolve_timing, timing_suffix, uses_timing_options
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows.local_view import _check_batch_allocation
from gridwaveforms.windows.manifest import WINDOWING_VERSION

logger = get_logger(__name__)

SIGNAL_SUFFIX = ".raw"
TIME_SUFFIX = "_time.raw"
EPISODES_SUFFIX = "_episodes.parquet"

def _wait_for_writer(signal_path: str) -> None:
    """
    Let a running replacement of this store finish.

    The metadata is missing while :meth:`EpisodeStoreWriter.close` swaps the files. The
    writer holds the lock for that time; a complete store is read without any lock.
    """
    if os.path.exists(signal_path) and not os.path.exists(signal_path + ".meta.json"):
        try:
            with FileLock(signal_path + ".lock", timeout=60):
                pass
        except OSError as exc:  # read-only folder, or the writer hangs
            logger.warning("Could not wait for a writer of %s: %s", signal_path, exc)


# Index columns the writer owns. Episode labels may not use these names.
RESERVED_EPISODE_FIELDS = frozenset({"episode_index", "offset", "length", "t_first"})


# --------------------------------------------------------------------------- #
# Extraction grid -- must match create_sliding_windows exactly
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GridParams:
    """Sample-space parameters of the extraction grid."""

    window_size: int
    step_length: int
    offset_samples: int

    def starts(self, n_samples: int) -> np.ndarray:
        """Window start indices within an episode of ``n_samples`` samples."""
        if n_samples < self.window_size + self.offset_samples:
            return np.empty(0, dtype=np.int64)
        last = n_samples - self.window_size
        return np.arange(
            self.offset_samples, last + 1, self.step_length, dtype=np.int64
        )


def compute_grid_params(
    *,
    window_length_seconds: float,
    step_length_seconds: float,
    sampling_frequency: float,
) -> GridParams:
    """
    Translate the time-domain window config into the sample-space grid.

    Mirrors ``create_sliding_windows``: the phase shift is ``0`` when the stride
    equals ``DEFAULT_STRIDE`` and ``step_length // 2`` otherwise, so that fault
    inception does not land deterministically on a window boundary.
    """
    if sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be greater than zero.")
    if window_length_seconds <= 0:
        raise ValueError("window_length_seconds must be greater than zero.")
    if step_length_seconds <= 0:
        raise ValueError("step_length_seconds must be greater than zero.")

    time_diff = 1.0 / float(sampling_frequency)
    window_size = int(round(window_length_seconds / time_diff))
    step_length = int(round(step_length_seconds / time_diff))

    if window_size <= 0:
        raise ValueError("window_size must be at least 1 sample.")
    if step_length <= 0:
        raise ValueError("step_length must be at least 1 sample.")
    if step_length > window_size:
        raise ValueError(
            f"step_length ({step_length} samples) must not exceed "
            f"window_size ({window_size} samples) if gaps are not allowed."
        )

    default_step_samples = int(round(DEFAULT_STRIDE / time_diff))
    offset_samples = 0 if step_length == default_step_samples else step_length // 2

    if offset_samples >= step_length:
        raise ValueError(
            f"offset_samples ({offset_samples}) must be smaller than "
            f"step_length ({step_length})."
        )

    return GridParams(
        window_size=window_size,
        step_length=step_length,
        offset_samples=offset_samples,
    )


def grid_params_from_config(config: Any) -> GridParams:
    timing = resolve_timing(config)
    if timing.mode == ONSET_ANCHORED:
        raise ValueError("onset_anchored windows require materialized output from create_windows.")
    return GridParams(timing.window_samples, timing.step_samples, timing.offset_samples)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def _fmt(x: float) -> str:
    return f"{x:.3f}".replace(".", "p")


def episode_store_paths(config: Any) -> Tuple[str, str, str]:
    """
    ``(signal_path, time_path, episodes_path)`` for this config.

    Note the stem carries ``period_of_interest`` but neither ``W`` nor ``S`` --
    that independence is the point of the format.
    """
    windows_directory = getattr(config.dataset, "windows_directory", "")
    raw_foldername = getattr(config.dataset, "raw_foldername", "")

    if windows_directory and raw_foldername:
        output_dir = os.path.join(windows_directory, raw_foldername)
    else:
        output_dir = os.path.join(
            config.dataset.dataset_directory,
            config.window_extraction.windows_local_dir,
        )

    poi = _fmt(config.window_extraction.period_of_interest)
    stem = f"E_{config.dataset.topology}_P{poi}{crop_boundary_suffix(config)}"
    base = os.path.join(output_dir, stem)
    return base + SIGNAL_SUFFIX, base + TIME_SUFFIX, base + EPISODES_SUFFIX


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #


class EpisodeStore:
    """
    Read-only handle on an episode-contiguous store.

    ``signal`` is a ``(T_total, F)`` float32 memmap; ``episodes`` is one row per
    episode with ``offset``/``length`` into it. Nothing is materialized.
    """

    def __init__(
        self,
        signal_path: str | Path,
        time_path: str | Path,
        episodes_path: str | Path,
    ) -> None:
        signal_path, time_path = str(signal_path), str(time_path)
        for p in (signal_path, time_path, str(episodes_path)):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Episode store component missing: {p}")

        self.episodes: pd.DataFrame = pd.read_parquet(episodes_path)
        if self.episodes.empty:
            raise ValueError(f"Episode table is empty: {episodes_path}")

        meta_path = Path(signal_path + ".meta.json")
        _wait_for_writer(signal_path)
        if not meta_path.exists():
            raise FileNotFoundError(f"Feature metadata missing: {meta_path}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_names: List[str] = self.meta["feature_names"]

        total, f_dim = (int(x) for x in self.meta["shape"])
        expected = int(self.episodes["offset"].iloc[-1]) + int(
            self.episodes["length"].iloc[-1]
        )
        if expected != total:
            raise ValueError(
                f"Episode table covers {expected} samples but signal declares {total}."
            )

        self.signal = np.memmap(
            signal_path, dtype=np.float32, mode="r", shape=(total, f_dim)
        )
        self.time = np.memmap(time_path, dtype=np.float64, mode="r", shape=(total,))
        self.n_features = f_dim
        self.n_samples = total
        self._window_index_cache: Dict[GridParams, pd.DataFrame] = {}
        self.store_extra: Dict[str, Any] = dict(self.meta.get("extra", {}) or {})
        self.signal_path = signal_path
        self.episodes_path = str(episodes_path)

        logger.info(
            "Opened episode store: %d episodes, %d samples, F=%d (%.2f GiB).",
            len(self.episodes),
            total,
            f_dim,
            self.signal.nbytes / 2**30,
        )

    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self.episodes)

    @classmethod
    def from_config(cls, config: Any) -> "EpisodeStore":
        store = cls(*episode_store_paths(config))
        store.validate_against_config(config)
        return store

    def validate_against_config(self, config: Any) -> None:
        """
        Refuse a store that was not written for this config.

        Window duration is derived from ``config.dataset.sampling_frequency``,
        not from the store, so opening a 6.4 kHz store with a 9.6 kHz config
        silently yields windows of the wrong physical length with entirely
        plausible shapes. ``_fmt`` also rounds the period of interest to three
        decimals, so 0.0801 and 0.0804 resolve to the same ``P0p080`` path.
        Neither is detectable from the shape, so the recorded values are checked.
        """
        checks = (
            ("topology", getattr(config.dataset, "topology", None)),
            (
                "sampling_frequency",
                getattr(config.dataset, "sampling_frequency", None),
            ),
            (
                "period_of_interest",
                getattr(config.window_extraction, "period_of_interest", None),
            ),
        )

        for key, expected in checks:
            if expected is None or key not in self.store_extra:
                continue
            recorded = self.store_extra[key]
            if isinstance(expected, (int, float)) and isinstance(
                recorded, (int, float)
            ):
                same = abs(float(recorded) - float(expected)) <= 1e-9
            else:
                same = recorded == expected
            if not same:
                raise ValueError(
                    f"Episode store was written with {key}={recorded!r} but this "
                    f"config says {expected!r}. Windows derived from it would not "
                    "describe this dataset. Refusing to load."
                )

    def episode_signal(self, episode_index: int) -> np.ndarray:
        row = self.episodes.iloc[episode_index]
        off, length = int(row["offset"]), int(row["length"])
        return self.signal[off : off + length]

    def window_index(self, grid: GridParams) -> pd.DataFrame:  # noqa: C901
        """
        Enumerate every window this store yields for ``grid``.

        Returns one row per window with ``episode_index``, ``start`` (absolute
        index into ``signal``), and ``window_start_time`` (the original float64
        sample time, not a reconstruction).
        """
        # Memoized: a single load calls this from EpisodeWindowArray.__init__,
        # from load_or_derive_window_labels (for the expected row count) and from
        # derive_window_labels -- and each call fancy-indexes the whole float64
        # time memmap, which is a random read over 1.6M rows for IEEE39.
        # GridParams is a frozen dataclass, so it is hashable and safe as a key.
        cached = self._window_index_cache.get(grid)
        if cached is not None:
            return cached

        offsets = self.episodes["offset"].to_numpy(dtype=np.int64)
        lengths = self.episodes["length"].to_numpy(dtype=np.int64)

        ep_idx: List[np.ndarray] = []
        starts: List[np.ndarray] = []
        for i, (off, length) in enumerate(zip(offsets, lengths)):
            local = grid.starts(int(length))
            if local.size == 0:
                continue
            ep_idx.append(np.full(local.shape, i, dtype=np.int64))
            starts.append(local + off)

        if not starts:
            empty = pd.DataFrame(
                {
                    "episode_index": np.empty(0, dtype=np.int64),
                    "start": np.empty(0, dtype=np.int64),
                    "window_start_time": np.empty(0, dtype=np.float64),
                }
            )
            self._window_index_cache[grid] = empty
            return empty

        ep_arr = np.concatenate(ep_idx)
        start_arr = np.concatenate(starts)
        index = pd.DataFrame(
            {
                "episode_index": ep_arr,
                "start": start_arr,
                "window_start_time": np.asarray(self.time)[start_arr],
            }
        )
        self._window_index_cache[grid] = index
        return index

    def iter_episode_labels(self) -> Iterator[Tuple[int, pd.Series]]:
        for i in range(len(self.episodes)):
            yield i, self.episodes.iloc[i]

    def redundancy_vs_materialized(self, grid: GridParams) -> Optional[float]:
        """
        How many times larger the equivalent materialized window file would be.

        This is the number the format exists to remove: ``n_windows * L / T``.
        """
        idx = self.window_index(grid)
        if idx.empty or self.n_samples == 0:
            return None
        return float(len(idx) * grid.window_size) / float(self.n_samples)


# --------------------------------------------------------------------------- #
# Derived window view
# --------------------------------------------------------------------------- #


class EpisodeWindowArray:
    """
    Lazy ``(n_windows, L, F)`` view over an :class:`EpisodeStore`.

    Deliberately the same shape of object as
    :class:`gridwaveforms.windows.local_view.LocalViewArray`: it exposes the
    ndarray surface ``WindowedMemmapDataset`` needs, so the episode store drops
    into the existing training path with no Dataset changes. Row ``i`` is one
    contiguous slice of the episode signal, so per-sample I/O matches the
    materialized format -- the saving is that overlapping windows share bytes on
    disk instead of duplicating them.
    """

    __slots__ = ("_store", "_grid", "_starts", "_l", "_f")

    def __init__(self, store: EpisodeStore, grid: GridParams) -> None:
        index = store.window_index(grid)
        self._store = store
        self._grid = grid
        self._starts = index["start"].to_numpy(dtype=np.int64)
        self._l = grid.window_size
        self._f = store.n_features

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self._starts.shape[0]), self._l, self._f)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self) -> np.dtype:
        return self._store.signal.dtype

    @property
    def size(self) -> int:
        return int(self._starts.shape[0]) * self._l * self._f

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    @property
    def starts(self) -> np.ndarray:
        """Absolute start index of each window in the episode signal."""
        return self._starts

    def __len__(self) -> int:
        return int(self._starts.shape[0])

    def __repr__(self) -> str:
        return (
            f"EpisodeWindowArray(shape={self.shape}, dtype={self.dtype}, "
            f"lazy=True, backing={self._store.n_samples} samples)"
        )

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise RuntimeError(
            "Refusing to implicitly materialize EpisodeWindowArray "
            f"({self.nbytes / 2**30:.1f} GiB, shape={self.shape}). Materializing "
            "recreates exactly the redundant window file this format replaces. "
            "Index it directly or wrap it in a Dataset."
        )

    def _read_row(self, i: int) -> np.ndarray:
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"index {i} is out of bounds for axis 0 with size {n}")
        start = int(self._starts[i])
        return np.asarray(self._store.signal[start : start + self._l])

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, tuple):
            if len(key) > 3:
                raise IndexError(
                    f"too many indices for EpisodeWindowArray: got {len(key)}, "
                    "expected at most 3"
                )
            row_key, rest = key[0], key[1:]
        else:
            row_key, rest = key, ()

        if isinstance(row_key, (int, np.integer)):
            out = self._read_row(int(row_key))
            return out[rest] if rest else out

        rows = self._normalize_rows(row_key)
        _check_batch_allocation(
            rows.shape[0],
            (self._l, self._f),
            self.dtype.itemsize,
            cls_name="EpisodeWindowArray",
        )
        out = np.empty((rows.shape[0], self._l, self._f), dtype=self.dtype)
        for k, row in enumerate(rows):
            out[k] = self._read_row(int(row))
        return out[(slice(None),) + rest] if rest else out

    def _normalize_rows(self, row_key: Any) -> np.ndarray:
        total = len(self)
        if isinstance(row_key, slice):
            return np.arange(*row_key.indices(total), dtype=np.int64)
        rows = np.asarray(row_key)
        if rows.dtype == bool:
            if rows.shape != (total,):
                raise IndexError(
                    f"boolean index shape {rows.shape} does not match axis 0 "
                    f"length {total}"
                )
            return np.flatnonzero(rows).astype(np.int64, copy=False)
        if rows.ndim != 1:
            raise IndexError(
                f"only 1-D integer indexing is supported on axis 0, got ndim={rows.ndim}"
            )
        return rows.astype(np.int64, copy=False)


# Writer
# --------------------------------------------------------------------------- #


class EpisodeStoreWriter:
    """
    Streaming writer for an episode store.

    Appends each episode's bytes straight to the signal and time files, so peak
    memory is one episode rather than the whole store. That matters: IEEE39 is
    9,708 episodes of 1,536 samples x 594 features, which is ~35 GiB if
    accumulated before writing.

    Files are written under ``.tmp`` names and renamed on :meth:`close`, so an
    interrupted run leaves no half-written store that a reader could mistake for
    a complete one.
    """

    def __init__(
        self,
        *,
        signal_path: str | Path,
        time_path: str | Path,
        episodes_path: str | Path,
        feature_names: List[str],
        feature_groups: Optional[Dict[str, List[int]]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.signal_path = str(signal_path)
        self.time_path = str(time_path)
        self.episodes_path = str(episodes_path)
        self.feature_names = list(feature_names)
        self.feature_groups = feature_groups
        self.extra = extra

        os.makedirs(os.path.dirname(self.signal_path) or ".", exist_ok=True)

        # Per-process temp suffix. The store is (W, S)-independent, so the two
        # windowing jobs a dataset normally gets (W=0.02 and W=0.05, submitted in
        # parallel by the watcher) would both build the SAME store and collide on
        # a shared ".tmp" name. Unique suffixes make concurrent builds safe: each
        # writes its own temporaries and the final os.replace is atomic, so the
        # last writer wins with byte-identical content.
        self._tmp = f".tmp.{os.getpid()}"
        self._sig_fh = open(self.signal_path + self._tmp, "wb")
        self._time_fh = open(self.time_path + self._tmp, "wb")

        self._rows: List[Dict[str, Any]] = []
        self._offset = 0
        self._f_dim: Optional[int] = None
        self._closed = False

    @property
    def n_episodes(self) -> int:
        return len(self._rows)

    @property
    def n_samples(self) -> int:
        return self._offset

    def add(
        self, signal: np.ndarray, times: np.ndarray, labels: Dict[str, Any]
    ) -> None:
        """Append one episode. ``signal`` is ``(T, F)``, ``times`` is ``(T,)``."""
        if self._closed:
            raise RuntimeError("Writer is closed.")
        if signal.ndim != 2:
            raise ValueError(f"Expected (T, F) signal, got shape {signal.shape}")
        if self._f_dim is None:
            self._f_dim = int(signal.shape[1])
            if len(self.feature_names) != self._f_dim:
                raise ValueError(
                    f"len(feature_names)={len(self.feature_names)} does not match "
                    f"F={self._f_dim}"
                )
        elif signal.shape[1] != self._f_dim:
            raise ValueError(
                f"Inconsistent feature count: expected {self._f_dim}, got {signal.shape[1]}"
            )
        if times.shape != (signal.shape[0],):
            raise ValueError(
                f"time shape {times.shape} does not match signal length {signal.shape[0]}"
            )

        length = int(signal.shape[0])
        if length == 0:
            logger.warning("Skipping zero-length episode.")
            return

        self._sig_fh.write(
            np.ascontiguousarray(signal, dtype=np.float32).tobytes(order="C")
        )
        self._time_fh.write(
            np.ascontiguousarray(times, dtype=np.float64).tobytes(order="C")
        )

        # ``**labels`` would win on collision, so a label field named e.g.
        # "length" would silently overwrite the episode byte length and corrupt
        # every offset the reader derives from it.
        clashing = RESERVED_EPISODE_FIELDS.intersection(labels)
        if clashing:
            raise ValueError(
                f"Episode label fields {sorted(clashing)} collide with the store's "
                f"own index columns {sorted(RESERVED_EPISODE_FIELDS)}. Rename them "
                "before writing."
            )

        self._rows.append(
            {
                "episode_index": len(self._rows),
                "offset": self._offset,
                "length": length,
                "t_first": float(times[0]),
                **labels,
            }
        )
        self._offset += length

    def close(self) -> Dict[str, Any]:
        """
        Finalize: write the sidecars, then promote the bulk files.

        Order matters. Everything that can still fail for lack of space -- the
        episode table and the feature metadata -- is written to temporary names
        first. A reader refuses a store without feature metadata, so the old
        metadata is removed before the first file is replaced and the new
        metadata is promoted last. An interrupted replacement therefore cannot
        be opened as a mix of old and new files. If the signal file itself cannot
        be replaced (on Windows, while a reader has it open), nothing has changed
        yet and the old store is restored. A lock keeps parallel builds of the same
        store from interleaving here, and readers wait for it.

        Writing the raw files first (the obvious order) meant an ENOSPC while
        writing the 33 GiB IEEE39 episode table left a full-size ``E_*.raw``
        with no index beside it -- indistinguishable from a complete store.
        """
        from gridwaveforms.io.feature_meta import save_feature_metadata

        if self._closed:
            raise RuntimeError("Writer is already closed.")
        self._sig_fh.close()
        self._time_fh.close()
        self._closed = True

        if not self._rows or self._f_dim is None:
            self.abort()
            raise ValueError("No episodes were written; refusing to create a store.")

        tmp_sig = self.signal_path + self._tmp
        tmp_time = self.time_path + self._tmp
        tmp_ep = self.episodes_path + self._tmp
        meta_path = self.signal_path + ".meta.json"
        tmp_meta = meta_path + self._tmp

        try:
            # 1. sidecars, under temporary names
            pd.DataFrame.from_records(self._rows).to_parquet(
                tmp_ep, index=False, compression="zstd"
            )

            save_feature_metadata(
                path=tmp_sig,  # writes tmp_sig + ".meta.json"
                # (T_total, F): 2-D by design -- an episode store is not windowed.
                shape=(self._offset, self._f_dim),
                dtype="float32",
                feature_names=self.feature_names,
                feature_groups=self.feature_groups,
                extra={
                    **(self.extra or {}),
                    "format": "episode_store",
                    "n_episodes": len(self._rows),
                },
            )
            os.replace(tmp_sig + ".meta.json", tmp_meta)

            # 2. promote everything, metadata last
            with FileLock(self.signal_path + ".lock"):
                old_meta = Path(meta_path).read_bytes() if os.path.exists(meta_path) else None
                Path(meta_path).unlink(missing_ok=True)
                try:
                    os.replace(tmp_sig, self.signal_path)
                except OSError:
                    if old_meta is not None:
                        Path(meta_path).write_bytes(old_meta)
                    raise
                os.replace(tmp_time, self.time_path)
                os.replace(tmp_ep, self.episodes_path)
                os.replace(tmp_meta, meta_path)
        except Exception:
            self.abort()
            raise

        logger.info(
            "Wrote episode store: %d episodes, %d samples, F=%d (%.2f GiB) -> %s",
            len(self._rows),
            self._offset,
            self._f_dim,
            self._offset * self._f_dim * 4 / 2**30,
            self.signal_path,
        )
        return {
            "n_episodes": len(self._rows),
            "n_samples": self._offset,
            "n_features": self._f_dim,
        }

    def abort(self) -> None:
        """Discard a partial store (used on failure paths)."""
        if not self._closed:
            self._sig_fh.close()
            self._time_fh.close()
            self._closed = True
        for p in (
            self.signal_path + self._tmp,
            self.time_path + self._tmp,
            self.signal_path + self._tmp + ".meta.json",
            self.signal_path + ".meta.json" + self._tmp,
            self.episodes_path + self._tmp,
        ):
            if os.path.exists(p):
                os.remove(p)


def write_episode_store(
    *,
    signal_path: str | Path,
    time_path: str | Path,
    episodes_path: str | Path,
    episodes: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]],
    feature_names: List[str],
    feature_groups: Optional[Dict[str, List[int]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience wrapper over :class:`EpisodeStoreWriter` for in-memory episodes."""
    if not episodes:
        raise ValueError("No episodes to write.")

    writer = EpisodeStoreWriter(
        signal_path=signal_path,
        time_path=time_path,
        episodes_path=episodes_path,
        feature_names=feature_names,
        feature_groups=feature_groups,
        extra=extra,
    )
    try:
        for sig, tim, labels in episodes:
            writer.add(sig, tim, labels)
    except Exception:
        writer.abort()
        raise
    return writer.close()


# --------------------------------------------------------------------------- #
# Label derivation
# --------------------------------------------------------------------------- #


def episode_labels_from_row(row: pd.Series) -> Any:
    """
    Rebuild an ``EpisodeLabels`` from one row of the episode table.

    The writer stores enum *values* as strings so the Parquet stays readable;
    this maps them back. Round-tripping is covered by
    ``test_episode_labels_row_roundtrip`` -- if it drifts, derived labels stop
    matching the materialized ones, which is the one thing this format must not
    get wrong.
    """
    from gridwaveforms.schemas.enums import (
        EventFamily,
        EventType,
        FaultCategory,
        PhaseTag,
        SwitchCategory,
    )
    from gridwaveforms.schemas.events import EpisodeLabels

    enum_fields = {
        "event_type": EventType,
        "event_family": EventFamily,
        "fault_category": FaultCategory,
        "phase_select": PhaseTag,
        "switch_category": SwitchCategory,
    }

    kwargs: Dict[str, Any] = {}
    for field in EpisodeLabels.__dataclass_fields__:  # type: ignore[attr-defined]
        value = row.get(field, None)
        if value is not None and pd.isna(value):
            value = None
        if value is not None and field in enum_fields:
            value = enum_fields[field](value)
        kwargs[field] = value

    return EpisodeLabels(**kwargs)


def derive_window_labels(
    store: "EpisodeStore", grid: GridParams, config: Any
) -> pd.DataFrame:
    """
    Per-window labels for ``grid``, derived rather than read from disk.

    Delegates to the same ``label_episode_windows_to_df`` the windowing pipeline
    uses, fed the same episode labels and the same window start times -- so the
    result is the pipeline's output, not a reimplementation of it.
    """
    from gridwaveforms.windows_helper import label_episode_windows_to_df

    index = store.window_index(grid)
    if index.empty:
        return pd.DataFrame()

    window_length = resolve_timing(config).label_seconds
    frames: List[pd.DataFrame] = []

    for episode_index, group in index.groupby("episode_index", sort=True):
        episode_labels = episode_labels_from_row(store.episodes.iloc[int(episode_index)])
        frames.append(
            label_episode_windows_to_df(
                episode_labels=episode_labels,
                window_starts=group["window_start_time"].to_numpy(dtype=np.float64),
                window_length=window_length,
                config=config,
            )
        )

    return pd.concat(frames, ignore_index=True)


def derived_labels_path(config: Any) -> str:
    """
    Sidecar path for cached derived labels, keyed by ``(W, S)``.

    The store itself is `(W, S)`-independent, but the labels derived from it are
    not — so the cache carries the window config in its name, mirroring the
    materialized `y_*.parquet` naming.
    """
    signal_path, _, _ = episode_store_paths(config)
    stem = signal_path[: -len(SIGNAL_SUFFIX)]
    if uses_timing_options(config):
        timing = resolve_timing(config)
        return stem + timing_suffix(timing) + "_labels.parquet"
    w = _fmt(config.window_extraction.window_length)
    s = _fmt(config.window_extraction.step_length_seconds)
    return stem + f"_W{w}_S{s}_labels.parquet"


def _label_cache_key(store: "EpisodeStore", grid: GridParams, config: Any) -> str:
    """
    Content key for the derived-label sidecar.

    A row-count check is not enough. The filename already carries topology, POI,
    W and S, so the ways a cache can go stale while the row count stays fixed are
    exactly the ones a count cannot see: rebuilding the store after a
    preprocessing fix that changes signal values or event times but not episode
    lengths, or editing an episode's ``t_event_start``. Sampling frequency
    matters too -- ``_assign_window_label`` picks EPSILON from it. So does the
    labelling code itself: a labeller fix changes the labels of an unchanged
    store, which only ``WINDOWING_VERSION`` (bumped with every such change) shows.

    So the key covers the store's bytes (size + mtime in ns of the signal and
    episode table), the label-relevant config and the windowing/labelling version.
    """
    parts: List[str] = []
    for path in (Path(store.signal_path), Path(store.episodes_path)):
        try:
            st = path.stat()
            # ns, not whole seconds: a store rebuilt within the same second with the
            # same size would otherwise keep its old key.
            parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{path.name}:missing")

    parts.append(f"fs={getattr(config.dataset, 'sampling_frequency', None)}")
    parts.append(f"W={config.window_extraction.window_length}")
    parts.append(f"S={config.window_extraction.step_length_seconds}")
    parts.append(f"poi={config.window_extraction.period_of_interest}")
    if uses_timing_options(config):
        parts.append(timing_suffix(resolve_timing(config)))
    parts.append(f"grid={grid.window_size}:{grid.step_length}:{grid.offset_samples}")
    parts.append(f"windowing_version={WINDOWING_VERSION}")

    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def load_or_derive_window_labels(
    store: "EpisodeStore",
    grid: GridParams,
    config: Any,
    *,
    cache: bool = True,
) -> pd.DataFrame:
    """
    Window labels for ``grid``, from a sidecar cache when it is still valid.

    Derivation calls ``label_episode_windows_to_df`` once per episode and
    concatenates — correct, but O(n_episodes) DataFrame construction, which is
    seconds for IEEE39's 9,708 episodes and is otherwise paid on every training
    run. The cache turns that into one Parquet read.

    A stale cache is worse than no cache, so it is only trusted when a content
    key over the store's bytes and the label-relevant config matches the one
    stamped into the sidecar. Pass ``cache=False`` to always derive.
    """
    path = Path(derived_labels_path(config))
    key_path = path.with_suffix(path.suffix + ".key")
    key = _label_cache_key(store, grid, config)
    expected = len(store.window_index(grid))

    if cache and path.exists() and key_path.exists():
        try:
            stored_key = key_path.read_text(encoding="utf-8").strip()
        except OSError:
            stored_key = ""
        if stored_key == key:
            try:
                cached = pd.read_parquet(path)
            except Exception as exc:  # pragma: no cover - unreadable sidecar
                logger.warning("Ignoring unreadable label cache %s: %s", path, exc)
            else:
                if len(cached) == expected:
                    logger.info(
                        "Loaded %d derived labels from cache %s", len(cached), path
                    )
                    return cached
                logger.warning(
                    "Label cache %s has %d rows but the grid yields %d; re-deriving.",
                    path,
                    len(cached),
                    expected,
                )
        else:
            logger.info(
                "Label cache %s is stale (store or config changed); re-deriving.",
                path,
            )

    labels = derive_window_labels(store, grid, config)

    if cache:
        try:
            # pid-unique, like EpisodeStoreWriter: two jobs reading the same store
            # concurrently would otherwise write one shared ".tmp" and could
            # publish a truncated parquet via replace().
            tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
            labels.to_parquet(tmp, index=False, compression="zstd")
            # Drop the old key before replacing the parquet, so a key never sits
            # next to a parquet it does not describe (e.g. after a crash here).
            key_path.unlink(missing_ok=True)
            tmp.replace(path)
            # Key last: a cache without a matching key is simply not trusted,
            # which is the safe direction to fail in.
            key_path.write_text(key + "\n", encoding="utf-8")
            logger.info("Cached %d derived labels -> %s", len(labels), path)
        except Exception as exc:  # pragma: no cover - read-only store dir
            logger.warning("Could not write label cache %s: %s", path, exc)

    return labels


def episode_store_exists(config: Any) -> bool:
    """True when a complete episode store is present for this config."""
    signal_path, time_path, episodes_path = episode_store_paths(config)
    _wait_for_writer(signal_path)
    paths = (signal_path, time_path, episodes_path, signal_path + ".meta.json")
    return all(Path(p).exists() for p in paths)
