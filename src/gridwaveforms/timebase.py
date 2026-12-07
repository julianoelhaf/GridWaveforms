# src/gridwaveforms/timebase.py
"""Check an episode's actual sampling rate against the configured one.

Window, step and margin lengths are converted to samples with
``config.dataset.sampling_frequency``. If an episode is sampled at another rate, every
window silently covers the wrong time span (e.g. 6.4 kHz data with a 20 kHz config gives
windows 3.125x too long). These checks make that a hard error.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from gridwaveforms.errors import SamplingRateMismatchError

# Relative tolerance between the measured and the configured sampling interval; the same
# 0.5% the raw-file validator (preprocessing_helper.validate_timestamp_column) allows, so
# that files accepted there are accepted here (e.g. 156 us steps for 6.4 kHz).
FS_REL_TOL = 5e-3
# Largest allowed deviation of a single step from the mean step, as a fraction of it.
# Catches duplicated (step 0) and missing (step 2x) samples, which shift every later window.
STEP_REL_TOL = 0.5
# A period-of-interest edge closer than this many samples to a sample counts as on it.
# Above float noise and the fitted grid's error (at most 8e-4 samples in simulations of
# 1 us rounded stamps at 6.4 and 9.6 kHz), below the 1 us stamp resolution at 6.4 kHz.
GRID_EDGE_TOL = 2e-3


def _label(sample_id: Optional[Any]) -> str:
    return f"episode {sample_id}" if sample_id is not None else "episode"


def estimate_sampling_frequency(timestamps: Any, *, sample_id: Optional[Any] = None) -> float:
    """
    Sampling rate in Hz of a uniformly sampled time axis.

    The rate comes from the end points, (t[-1] - t[0]) / (n - 1), which stays exact when
    single time stamps are rounded (156.25 us steps stored as 156/157 us).

    Raises
    ------
    SamplingRateMismatchError
        If there are fewer than two samples, or the steps are not uniform.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise SamplingRateMismatchError(
            f"{_label(sample_id)}: a time axis needs at least two samples, got {t.size}."
        )
    if not np.all(np.isfinite(t)):
        raise SamplingRateMismatchError(f"{_label(sample_id)}: time stamps must be finite.")
    steps = np.diff(t)
    dt = float(t[-1] - t[0]) / (t.size - 1)
    if dt <= 0 or np.any(steps <= 0):
        raise SamplingRateMismatchError(
            f"{_label(sample_id)}: time stamps are not strictly increasing "
            "(duplicated or reversed samples)."
        )
    worst = int(np.argmax(np.abs(steps - dt)))
    if abs(steps[worst] - dt) > STEP_REL_TOL * dt:
        raise SamplingRateMismatchError(
            f"{_label(sample_id)}: time axis is not uniformly sampled; step {worst} is "
            f"{steps[worst]:.3e} s against a mean step of {dt:.3e} s "
            "(missing samples or irregular steps)."
        )
    return 1.0 / dt


def resolve_crop_boundary(config: Any) -> str:
    """Read the crop rule, including configs written before the option existed."""
    rule = getattr(config.window_extraction, "crop_boundary", "fitted_grid")
    if rule not in ("fitted_grid", "recorded_timestamps"):
        raise ValueError("crop_boundary must be 'fitted_grid' or 'recorded_timestamps'.")
    return rule


def crop_boundary_suffix(config: Any) -> str:
    return "_recorded_timestamps" if resolve_crop_boundary(config) == "recorded_timestamps" else ""


def period_of_interest_rows(
    timestamps: Any, t_event_start: float, period_of_interest: float, *,
    crop_boundary: str = "fitted_grid",
) -> slice:
    """
    Rows of the samples in ``[t_event_start - period_of_interest,
    t_event_start + period_of_interest]``, both edges inclusive.

    By default the edges are placed on the sampling grid fitted to the whole time axis (origin and
    step by least squares) instead of being compared with single stored time stamps. A
    float test like ``t >= t_event_start - period_of_interest`` drops a sample that lies
    exactly on an edge whenever the subtraction or the stored stamp rounds the wrong way
    (9 of 60 event times on the 6.4 kHz grid in a test), which shifts that episode's
    window grid by one sample against the event.

    With recorded_timestamps, both edges are compared directly against the stored
    timestamps, with no rounding or tolerance.

    The axis must already have passed :func:`check_sampling_frequency`.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    if crop_boundary == "recorded_timestamps":
        first = int(t.searchsorted(t_event_start - period_of_interest, side="left"))
        stop = int(t.searchsorted(t_event_start + period_of_interest, side="right"))
        return slice(first, stop)
    if crop_boundary != "fitted_grid":
        raise ValueError(f"Unknown crop_boundary: {crop_boundary!r}")
    n = t.size
    if n < 2:
        inside = n == 1 and abs(t[0] - t_event_start) <= period_of_interest
        return slice(0, 1) if inside else slice(0, 0)
    idx = np.arange(n, dtype=np.float64)
    idx_c = idx - idx.mean()
    step = float(idx_c @ (t - t.mean())) / float(idx_c @ idx_c)
    origin = float(t.mean()) - step * float(idx.mean())
    lo = (t_event_start - period_of_interest - origin) / step
    hi = (t_event_start + period_of_interest - origin) / step
    first = max(0, int(np.ceil(lo - GRID_EDGE_TOL)))
    stop = min(n, int(np.floor(hi + GRID_EDGE_TOL)) + 1)
    return slice(first, max(first, stop))


def check_sampling_frequency(
    timestamps: Any, expected_frequency: float, *, sample_id: Optional[Any] = None
) -> float:
    """
    Return the measured sampling rate, or raise if it differs from ``expected_frequency``.

    Raises
    ------
    SamplingRateMismatchError
        If the time axis is not uniform or its rate differs from the configured one by
        more than ``FS_REL_TOL``.
    """
    measured = estimate_sampling_frequency(timestamps, sample_id=sample_id)
    expected = float(expected_frequency)
    if expected <= 0 or abs(1.0 / measured - 1.0 / expected) > FS_REL_TOL / expected:
        raise SamplingRateMismatchError(
            f"{_label(sample_id)} is sampled at {measured:.1f} Hz, but "
            f"dataset.sampling_frequency is {expected_frequency}. Windows would cover the "
            "wrong time span; fix the dataset config or the data."
        )
    return measured


def onset_window_rows(timestamps: Any, event_start: float | None, window_samples: int) -> slice | None:
    """Select a complete window from the first recorded stamp at or after the annotation.

    The caller validates the recording's time axis and resolves a positive sample count.
    An annotation outside the recording or insufficient trailing samples makes the episode
    ineligible.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    if event_start is None or not np.isfinite(event_start) or not t.size:
        return None
    if not t[0] <= event_start <= t[-1]:
        return None
    start = int(t.searchsorted(event_start, side="left"))
    stop = start + window_samples
    return slice(start, stop) if stop <= t.size else None
