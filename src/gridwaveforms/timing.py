"""Resolve a protection study's time-domain requests on the recorder sample grid."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import Any

from gridwaveforms.constants import DEFAULT_STRIDE
from gridwaveforms.timebase import resolve_crop_boundary

ONSET_ANCHORED = "onset_anchored"
ONSET_CONTRACT_VERSION = "1.2.0"
ONSET_ANCHOR_RULE = "first_sample_at_or_after"


@dataclass(frozen=True)
class WindowTiming:
    """Requested time scales and their fixed, integer-sample realization."""

    window_request: float
    window_unit: str
    step_request: float | None
    step_unit: str | None
    sampling_frequency_hz: float
    nominal_frequency_hz: float | None
    window_samples: int
    step_samples: int | None
    alignment: str | None
    offset_samples: int | None
    mode: str = "sliding"

    @property
    def legacy(self) -> bool:
        return (
            self.window_unit == self.step_unit == "seconds"
            and self.alignment == "legacy"
        )

    @property
    def window_seconds(self) -> float:
        return self.window_samples / self.sampling_frequency_hz

    @property
    def step_seconds(self) -> float | None:
        if self.step_samples is None:
            return None
        return self.step_samples / self.sampling_frequency_hz

    @property
    def label_seconds(self) -> float:
        """Historical seconds-based labels retain the requested duration."""
        return self.window_request if self.legacy else self.window_seconds

    def metadata(self) -> dict[str, Any]:
        metadata = asdict(self)
        if self.mode == ONSET_ANCHORED:
            metadata["anchor_rule"] = ONSET_ANCHOR_RULE
        else:
            del metadata["mode"]
        metadata.update(window_seconds=self.window_seconds, step_seconds=self.step_seconds)
        return metadata


def window_mode(config: Any) -> str:
    """Read the extraction mode, including configs written before it existed."""
    mode = getattr(getattr(config, "window_extraction", None), "mode", "sliding")
    if mode not in ("sliding", ONSET_ANCHORED):
        raise ValueError("mode must be 'sliding' or 'onset_anchored'.")
    return mode


def uses_timing_options(config: Any) -> bool:
    """Legacy names, cache keys and fingerprints predate the optional settings."""
    cfg = config.window_extraction
    return (
        window_mode(config) == ONSET_ANCHORED
        or getattr(cfg, "window_cycles", None) is not None
        or getattr(cfg, "step_cycles", None) is not None
        or getattr(cfg, "alignment", None) not in (None, "legacy")
    )


def _positive(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be greater than zero and finite.")
    return float(value)


def _request(
    seconds: float | None, cycles: float | None, name: str
) -> tuple[float, str]:
    if (seconds is None) == (cycles is None):
        raise ValueError(f"Specify exactly one of {name} seconds and cycles.")
    if cycles is not None:
        return _positive(cycles, f"{name}_cycles"), "cycles"
    return _positive(
        seconds, "window_length_seconds" if name == "window" else "step_size"
    ), "seconds"


def resolve_timing(config: Any) -> WindowTiming:
    """Resolve both axes using nominal grid frequency and recording sample rate."""
    cfg = config.window_extraction
    fs = _positive(config.dataset.sampling_frequency, "sampling_frequency")
    window_request, window_unit = _request(
        cfg.window_length, getattr(cfg, "window_cycles", None), "window"
    )
    mode = window_mode(config)
    align = getattr(cfg, "alignment", None)
    if mode == ONSET_ANCHORED:
        for option in ("step_length_seconds", "step_cycles", "period_of_interest", "alignment"):
            if getattr(cfg, option, None) is not None:
                raise ValueError(f"{option} must be null in onset_anchored mode.")
        if getattr(cfg, "fault_start_only", False):
            raise ValueError("fault_start_only must be false in onset_anchored mode.")
        if resolve_crop_boundary(config) != "fitted_grid":
            raise ValueError("crop_boundary overrides apply only to sliding windows.")
        step_request = step_unit = None
    else:
        step_request, step_unit = _request(
            cfg.step_length_seconds, getattr(cfg, "step_cycles", None), "step"
        )
    use_cycles = "cycles" in (window_unit, step_unit)
    nominal = None
    if use_cycles:
        nominal = getattr(cfg, "nominal_frequency_hz", None)
        if nominal is None:
            nominal = getattr(config.dataset, "nominal_frequency_hz", None)
        if nominal is None:
            nominal = getattr(config.dataset, "frequency", None)
        if nominal is None:
            raise ValueError(
                "Cycle settings require nominal_frequency_hz or dataset.frequency (Hz)."
            )
        nominal = _positive(nominal, "nominal_frequency_hz")

    # Use division by the sample interval for compatibility with the original extractor.
    dt = 1.0 / fs
    width = round(
        (window_request / nominal if window_unit == "cycles" else window_request) / dt
    )
    if width < 1:
        raise ValueError("window_size must be at least 1 sample.")

    stride = offset = None
    if mode == "sliding":
        if align is None:
            align = "interval_start" if use_cycles else "legacy"
        if align not in ("legacy", "interval_start"):
            raise ValueError("alignment must be 'interval_start' or 'legacy'.")
        stride = round(
            (step_request / nominal if step_unit == "cycles" else step_request) / dt
        )
        if stride < 1:
            raise ValueError("step_length must be at least 1 sample.")
        if stride > width:
            raise ValueError(
                f"step_length ({stride} samples) must not exceed window_size ({width} samples)."
            )
        offset = stride // 2 if align == "legacy" and stride != round(DEFAULT_STRIDE / dt) else 0
    return WindowTiming(
        window_request=window_request,
        window_unit=window_unit,
        step_request=step_request,
        step_unit=step_unit,
        sampling_frequency_hz=fs,
        nominal_frequency_hz=nominal,
        window_samples=width,
        step_samples=stride,
        alignment=align,
        offset_samples=offset,
        mode=mode,
    )


def timing_suffix(timing: WindowTiming) -> str:
    """Distinguish requests even when their rounded geometry is identical."""
    payload = json.dumps(timing.metadata(), sort_keys=True).encode("utf-8")
    return "_T" + hashlib.sha256(payload).hexdigest()[:12]
