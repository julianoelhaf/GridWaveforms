"""Experimental local field-record readers. One capture per object, native units."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FieldRecord:
    source: Path
    samples: pd.DataFrame
    units: dict[str, str]
    sampling_frequency: float
    annotation: str | None = None
    annotation_source: str | None = None

    def window(self, start: int, count: int) -> pd.DataFrame:
        """Select samples wholly inside one contiguous capture."""
        if count < 1 or start < 0 or start + count > len(self.samples):
            raise ValueError("Window extends outside the capture")
        selected = self.samples.iloc[start : start + count]
        delta = selected.index.to_series().diff().iloc[1:]
        if isinstance(selected.index, pd.DatetimeIndex):
            delta = delta.dt.total_seconds()
        if (delta > 1.5 / self.sampling_frequency).any():
            raise ValueError("Window crosses a timestamp gap")
        return selected


def _record(path, frame, units, frequency, annotation, annotation_source):
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Sampling frequency must be finite and positive")
    if (
        frame.empty
        or frame.index.hasnans
        or not frame.index.is_monotonic_increasing
        or not frame.index.is_unique
    ):
        raise ValueError(
            "Expected a nonempty capture with strictly increasing timestamps"
        )
    if set(frame.columns) != set(units) or not all(units.values()):
        raise ValueError("Supply one native unit per channel")
    if annotation is not None and not annotation_source:
        raise ValueError("Supply the source of the annotation")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("Expected numeric waveform channels")
    return FieldRecord(
        Path(path), frame, dict(units), frequency, annotation, annotation_source
    )


def read_rte_csv(
    path: Path,
    *,
    channels: dict[str, str],
    units: dict[str, str],
    sampling_frequency: float,
    time_column: str | None = None,
    annotation: str | None = None,
    annotation_source: str | None = None,
) -> FieldRecord:
    """Read one local study CSV. Map physical channel names to source columns."""
    table = pd.read_csv(path)
    if not channels or len(set(channels.values())) != len(channels):
        raise ValueError("Map distinct source columns to the recorded channels")
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("Sampling frequency must be finite and positive")
    frame = table.loc[:, list(channels.values())].copy()
    frame.columns = list(channels)
    times = (
        np.arange(len(frame)) / sampling_frequency
        if time_column is None
        else pd.to_numeric(table[time_column]).to_numpy()
    )
    if not np.isfinite(times).all():
        raise ValueError("Expected finite times in seconds")
    frame.index = pd.Index(times, name="time_s")
    return _record(
        path, frame, units, sampling_frequency, annotation, annotation_source
    )


def read_socal_capture(path: Path, *, channel: str, unit: str) -> FieldRecord:
    """Read one meter channel's t/v waveform Parquet file, preserving its clock."""
    table = pd.read_parquet(path, columns=["t", "v"])
    if not pd.api.types.is_datetime64_any_dtype(table["t"]):
        raise ValueError("Expected native timestamp column t")
    frame = table.set_index("t").rename(columns={"v": channel})
    return _record(path, frame, {channel: unit}, 2500.0, None, None)
