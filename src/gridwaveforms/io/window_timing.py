"""Read and validate optional partition timing without opening waveform or label files."""

from collections.abc import Mapping
from math import isfinite
from types import MappingProxyType, SimpleNamespace
from typing import Any

from gridwaveforms.timing import ONSET_ANCHORED, ONSET_CONTRACT_VERSION, resolve_timing


def read_partition_timing(meta: dict, manifest: dict, length: int) -> Mapping[str, Any]:
    """Read the recorded geometry, leaving unrecorded historical settings unknown."""
    fp = manifest.get("config_fingerprint", {})
    stored = meta.get("timing")
    if "timing" in fp and fp["timing"] != stored:
        raise ValueError(
            "Window timing metadata disagrees with the manifest fingerprint."
        )
    if "step_length_seconds" in fp and fp["step_length_seconds"] is None and (
        not isinstance(stored, dict) or stored.get("mode") != ONSET_ANCHORED
    ):
        raise ValueError("A null step in the manifest requires onset timing metadata.")
    if "timing" in meta:
        try:
            if not isinstance(stored, dict):
                raise ValueError("expected an object")
            mode = stored.get("mode", "sliding")
            onset = mode == ONSET_ANCHORED
            if onset:
                if "timing" not in fp:
                    raise ValueError("onset timing must also be present in the manifest fingerprint")
                if fp.get("contract_version") != ONSET_CONTRACT_VERSION:
                    raise ValueError(f"onset timing requires contract_version {ONSET_CONTRACT_VERSION}")
            cfg = SimpleNamespace(
                mode=mode,
                window_length=None,
                step_length_seconds=None,
                window_cycles=None,
                step_cycles=None,
                alignment=stored["alignment"],
                nominal_frequency_hz=stored["nominal_frequency_hz"],
            )
            axes = [("window", "window_length")]
            if not onset:
                axes.append(("step", "step_length_seconds"))
            for axis, seconds_key in axes:
                unit = stored[f"{axis}_unit"]
                if unit not in ("seconds", "cycles"):
                    raise ValueError(f"unknown {axis}_unit")
                setattr(
                    cfg,
                    seconds_key if unit == "seconds" else f"{axis}_cycles",
                    stored[f"{axis}_request"],
                )
            dataset = SimpleNamespace(
                sampling_frequency=stored["sampling_frequency_hz"]
            )
            timing = resolve_timing(
                SimpleNamespace(dataset=dataset, window_extraction=cfg)
            )
            expected = timing.metadata()
            if any(
                stored[key] != value or isinstance(stored[key], bool)
                for key, value in expected.items()
            ):
                raise ValueError(
                    "requested timing disagrees with effective sample geometry"
                )
            sample_keys = ("window_samples",) if onset else (
                "window_samples", "step_samples", "offset_samples"
            )
            if any(type(stored[key]) is not int for key in sample_keys):
                raise ValueError("sample counts must be integers")
            if length != timing.window_samples:
                raise ValueError("window_samples disagrees with waveform shape")
            for key, value in (
                ("sampling_frequency", timing.sampling_frequency_hz),
                ("window_length", timing.label_seconds),
                (
                    "step_length_seconds",
                    timing.step_request if timing.legacy else timing.step_seconds,
                ),
            ):
                if (onset or key in fp) and (key not in fp or fp[key] != value):
                    raise ValueError(f"{key} disagrees with manifest")
            return MappingProxyType(expected)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid window timing metadata: {exc}") from exc

    extra = meta.get("extra", {})
    if not isinstance(extra, dict):
        extra = {}
    fs = fp.get("sampling_frequency", extra.get("sampling_frequency"))
    window = fp.get("window_length", extra.get("window_length"))
    step = fp.get("step_length_seconds", extra.get("step_length_seconds"))
    valid_fs = type(fs) in (float, int) and isfinite(fs) and fs > 0
    return MappingProxyType(
        {
            "window_request": window,
            "window_unit": "seconds" if window is not None else None,
            "step_request": step,
            "step_unit": "seconds" if step is not None else None,
            "sampling_frequency_hz": fs if valid_fs else None,
            "nominal_frequency_hz": None,
            "window_samples": length,
            "window_seconds": length / fs if valid_fs else None,
            "step_samples": None,
            "step_seconds": None,
            "alignment": None,
            "offset_samples": None,
        }
    )
