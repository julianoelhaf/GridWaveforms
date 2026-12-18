"""Read an existing global window partition and select a single physical relay."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from math import isfinite, prod
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gridwaveforms.contract_check import contract_version, find_window_files, sidecars_for
from gridwaveforms.io.feature_meta import (
    BUNDLED_CHANNEL_PROFILES,
    build_channels_descriptor,
    load_feature_metadata,
)
from gridwaveforms.io.local_parquet import read_local_parquet
from gridwaveforms.local_view import build_local_view_layout
from gridwaveforms.io.window_timing import read_partition_timing
from gridwaveforms.windows import local_view
from gridwaveforms.windows.manifest import feature_hash_from_meta, load_manifest

Order = Literal["current-first", "voltage-first"]


class RelayArray:
    """A six-channel projection. Integer and slice indices address window, sample, channel."""

    def __init__(self, source: np.ndarray, indices: tuple[int, ...]):
        self._source = source
        self._indices = np.asarray(indices, dtype=np.intp)
        self.shape = (*source.shape[:2], len(indices))
        self.dtype = source.dtype

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise RuntimeError(
            "Read a window or slice of relay.x explicitly, for example relay.x[:16]."
        )

    def __getitem__(self, key):
        axes = key if isinstance(key, tuple) else (key,)
        if len(axes) > 3 or any(
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer, slice))
            for k in axes
        ):
            raise IndexError(
                "Use integer or slice indices on the window, sample and channel axes."
            )
        rows, samples, channels = axes + (slice(None),) * (3 - len(axes))
        # Basic indexing leaves the full-channel block on disk. Advanced indexing
        # only touches the requested columns, even for interleaved relay channels.
        block = self._source[rows, samples]
        indices = self._indices[channels]
        result_bytes = prod(block.shape[:-1]) * indices.size * self.dtype.itemsize
        if indices.ndim and result_bytes > local_view.MAX_BATCH_GIB * 2**30:
            raise MemoryError(
                "This relay slice exceeds the batch guard. Select fewer windows or samples."
            )
        return block[..., indices]


@dataclass
class RelayWindows:
    """One cubicle, with columns in the requested physical order and the source row order."""

    x: RelayArray
    channels: tuple[dict[str, Any], ...]
    cubicle: str
    order: Order
    _windows: WindowSet

    @property
    def labels(self) -> pd.DataFrame:
        return self._windows.labels

    @property
    def timing(self) -> Mapping[str, Any]:
        """The source partition's timing, shared by every physical projection."""
        return self._windows.timing


@dataclass
class WindowSet:
    """Global windows in stored channel order. Waveform and label row i describe the same window."""

    x: np.ndarray
    channels: tuple[dict[str, Any], ...]
    _labels_path: Path
    _profile: str | None
    timing: Mapping[str, Any]

    @property
    def cubicles(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c["cubicle"] for c in self.channels))

    @cached_property
    def labels(self) -> pd.DataFrame:
        """Read the Parquet labels once, preserving the stored row order."""
        return read_local_parquet(self._labels_path).reset_index(drop=True)

    def relay(self, cubicle: str, *, order: Order) -> RelayWindows:
        """Select exactly one cubicle. Each quantity uses phase order L1, L2, L3."""
        if order not in ("voltage-first", "current-first"):
            raise ValueError("order must be 'voltage-first' or 'current-first'.")
        if cubicle not in self.cubicles:
            raise KeyError(
                f"Unknown cubicle {cubicle!r}. Available cubicles: {self.cubicles}."
            )
        phases = [
            c
            for c in self.channels
            if c["cubicle"] == cubicle and c["quantity"] in ("I", "V")
        ]
        if not phases:
            raise ValueError(f"Cubicle {cubicle!r} has no phase currents or voltages.")
        # Validate the chosen terminal using the writer's phase and SI-unit checks.
        layout = build_local_view_layout(
            [c["name"] for c in phases],
            channels=[dict(c, index=i) for i, c in enumerate(phases)],
            profile=self._profile,
            expected_num_relays=1,
        )
        indices = tuple(
            phases[i]["index"] for i in layout.relay_groups[0].ordered_global_indices
        )
        if order == "current-first":
            indices = indices[3:] + indices[:3]
        descriptors = tuple(
            dict(
                self.channels[source],
                index=i,
                source_index=source,
                unit="A" if self.channels[source]["quantity"] == "I" else "V",
            )
            for i, source in enumerate(indices)
        )
        return RelayWindows(
            RelayArray(self.x, indices), descriptors, cubicle, order, self
        )


def _global_raw(path: Path) -> Path:
    if path.is_dir():
        try:
            return find_window_files(path)["x"]
        except FileNotFoundError as exc:
            raise ValueError(
                f"{exc}. Pass the path to the desired global X_*.raw file."
            ) from exc
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.match("X_*.raw") or path.name.endswith("_local.raw"):
        raise ValueError(
            f"Expected a global X_*.raw file or its directory, got {path}."
        )
    return path


def _shape(manifest: dict, meta: dict, raw: Path) -> tuple[int, int, int]:
    dims = manifest.get("shape")
    if not isinstance(dims, dict):
        raise ValueError(f"{raw.name}: manifest requires a shape with n, l and f.")
    shape = tuple(dims.get(axis) for axis in ("n", "l", "f"))
    if (
        any(type(val) is not int for val in shape)
        or min(shape) < 0
        or min(shape[1:]) < 1
    ):
        raise ValueError(f"{raw.name}: invalid manifest shape {shape!r}.")
    if meta.get("shape") != list(shape):
        raise ValueError(f"{raw.name}: metadata and manifest shape disagree.")
    if meta.get("dtype") != "float32":
        raise ValueError(
            f"{raw.name}: expected waveform dtype float32, got {meta.get('dtype')!r}."
        )
    if raw.stat().st_size != prod(shape) * np.dtype("float32").itemsize:
        raise ValueError(
            f"{raw.name}: file bytes do not match float32 shape {shape!r}."
        )
    fp = manifest.get("config_fingerprint", {})
    if not isinstance(fp, dict):
        raise ValueError(f"{raw.name}: invalid config_fingerprint.")
    if "contract_version" in fp:
        version = fp["contract_version"]
        supported = contract_version().split(".")[0]
        if (
            not isinstance(version, str)
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.]+)?", version)
            or version.split(".")[0] != supported
        ):
            raise ValueError(
                f"{raw.name}: unsupported contract_version {version!r}; expected major {supported}."
            )
    if "sampling_frequency" in fp:
        duration, hz = fp.get("window_length"), fp["sampling_frequency"]
        if any(
            type(v) not in (int, float) or not isfinite(v) or v <= 0
            for v in (duration, hz)
        ):
            raise ValueError(
                f"{raw.name}: invalid window_length or sampling_frequency."
            )
        if round(duration * hz) != shape[1]:
            raise ValueError(
                f"{raw.name}: sample axis disagrees with window_length × sampling_frequency."
            )
    return shape


def open_windows(path: str | Path) -> WindowSet:
    """Open a complete global X_*.raw or a directory containing exactly one global set.

    The waveform axes are (window, sample, channel). Read-only waveforms stay on
    disk. The Parquet row count is checked immediately and labels load on first
    access. To get one cubicle's six phase channels, call windows.relay(cubicle,
    order="current-first") or use "voltage-first". Global descriptors preserve
    native units. The relay requires three phase currents in A and voltages in V.
    The read-only timing mapping describes the requested and effective grid.
    Historical partitions can expose None for parameters they did not record.
    Onset-anchored windows record their anchor rule and have no stride.
    """
    raw = _global_raw(Path(path))
    files = sidecars_for(raw)
    for companion in files.values():
        if not companion.is_file():
            raise FileNotFoundError(f"Missing window-set file: {companion}")
    manifest = load_manifest(files["manifest"])
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError(f"{raw.name}: expected a complete window-set manifest.")
    meta = load_feature_metadata(raw)
    if not isinstance(meta, dict):
        raise ValueError(f"{raw.name}: expected a metadata object.")
    shape = _shape(manifest, meta, raw)
    names = meta.get("feature_names")
    if (
        not isinstance(names, list)
        or len(names) != shape[2]
        or not all(isinstance(n, str) for n in names)
    ):
        raise ValueError(f"{raw.name}: feature_names must have one string per channel.")
    if manifest.get("feature_hash") != feature_hash_from_meta(str(raw)):
        raise ValueError(
            f"{raw.name}: feature_hash disagrees with stored feature_names."
        )
    profile = manifest.get("config_fingerprint", {}).get("profile")
    channels = meta.get("channels")
    if channels is None:
        if profile is not None and profile not in BUNDLED_CHANNEL_PROFILES:
            raise ValueError(
                f"{raw.name}: {profile!r} requires structured channel descriptors."
            )
        channels = build_channels_descriptor(names)
    if not isinstance(channels, list) or len(channels) != shape[2]:
        raise ValueError(f"{raw.name}: expected one structured descriptor per channel.")
    descriptors = []
    for i, (name, ch) in enumerate(zip(names, channels)):
        if (
            not isinstance(ch, dict)
            or type(ch.get("index")) is not int
            or ch["index"] != i
        ):
            raise ValueError(
                f"{raw.name}: channel descriptor index disagrees at position {i}."
            )
        if not isinstance(ch.get("cubicle"), str) or not ch["cubicle"]:
            raise ValueError(f"{raw.name}: missing cubicle for channel {i}.")
        if ch.get("quantity") not in ("I", "V", "I0", "V0") or ch.get("phase") not in (
            "L0",
            "L1",
            "L2",
            "L3",
        ):
            raise ValueError(f"{raw.name}: unknown quantity or phase for channel {i}.")
        descriptors.append(dict(ch, name=name, unit=ch.get("unit")))
    row_count = pq.read_metadata(files["y"]).num_rows
    if row_count != shape[0]:
        raise ValueError(
            f"{files['y'].name}: {row_count} label rows for {shape[0]} waveform windows."
        )
    if shape[0]:
        x = np.memmap(raw, mode="r", dtype=np.float32, shape=shape)
    else:
        # mmap cannot map an empty file. Keep the same axes and read-only contract.
        x = np.empty(shape, dtype=np.float32)
        x.setflags(write=False)
    return WindowSet(x, tuple(descriptors), files["y"], profile, read_partition_timing(meta, manifest, shape[1]))
