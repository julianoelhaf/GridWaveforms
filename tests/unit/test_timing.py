"""Timing geometry, provenance and compatibility of opt-in recipes."""

from types import SimpleNamespace

import pytest

from gridwaveforms.create_windows import batch_cache_key
from gridwaveforms.timing import resolve_timing
from gridwaveforms.windows.manifest import (
    build_config_fingerprint,
    fingerprint_key,
    manifest_matches_config,
)
from gridwaveforms.windows_helper import generate_paths, get_window_file_paths


def config(tmp_path, **options):
    extraction = {
        "window_length": None,
        "window_cycles": 1.0,
        "step_length_seconds": 0.005,
        "period_of_interest": 0.08,
        "windows_local_dir": "windows",
    }
    extraction.update(options)
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology="example",
            dataset_directory=tmp_path,
            sampling_frequency=6400,
            frequency=60,
        ),
        window_extraction=SimpleNamespace(**extraction),
        batch_size=3,
    )


@pytest.mark.parametrize("nominal,w,s", [(50, 128, 16), (60, 107, 13)])
def test_resolve_nominal_cycles(tmp_path, nominal, w, s):
    cfg = config(tmp_path, step_length_seconds=None, step_cycles=0.125)
    cfg.dataset.frequency = nominal
    timing = resolve_timing(cfg)
    assert (timing.window_samples, timing.step_samples, timing.offset_samples) == (
        w,
        s,
        0,
    )
    assert timing.nominal_frequency_hz == nominal
    assert timing.alignment == "interval_start"
    assert timing.label_seconds == w / 6400
    assert timing.step_seconds == s / 6400


def test_nominal_frequency_precedence(tmp_path):
    cfg = config(tmp_path)
    cfg.dataset.nominal_frequency_hz = 50
    assert resolve_timing(cfg).window_samples == 128
    cfg.window_extraction.nominal_frequency_hz = 60
    assert resolve_timing(cfg).window_samples == 107
    del cfg.dataset.nominal_frequency_hz, cfg.dataset.frequency
    cfg.window_extraction.nominal_frequency_hz = None
    with pytest.raises(ValueError, match="nominal_frequency_hz"):
        resolve_timing(cfg)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"window_length": 0.01}, "exactly one"),
        ({"step_cycles": 0.125}, "exactly one"),
        ({"window_cycles": None}, "exactly one"),
        ({"window_cycles": float("inf")}, "finite"),
        ({"window_cycles": -0.5}, "greater than zero"),
        ({"step_length_seconds": None, "step_cycles": True}, "greater than zero"),
        ({"window_cycles": 0.00001}, "at least 1 sample"),
        ({"step_length_seconds": 0.1}, "must not exceed"),
        ({"alignment": "middle"}, "alignment"),
    ],
)
def test_invalid_requests(tmp_path, options, match):
    with pytest.raises(ValueError, match=match):
        resolve_timing(config(tmp_path, **options))


def test_distinct_requests_are_isolated_even_at_equal_sample_counts(tmp_path):
    cfg = config(tmp_path)
    same_grid = config(tmp_path, window_cycles=1.0001)
    shifted = config(tmp_path, alignment="legacy")
    changed_rate = config(tmp_path, nominal_frequency_hz=59.99)
    configs = (cfg, same_grid, shifted, changed_rate)
    assert {resolve_timing(c).window_samples for c in configs} == {107}
    assert len({generate_paths(c)[0] for c in configs}) == 4
    assert len({get_window_file_paths(c, 1)[1] for c in configs}) == 4
    assert len({batch_cache_key(c, input_fingerprint="input") for c in configs}) == 4
    manifest = {
        "status": "complete",
        "config_fingerprint": build_config_fingerprint(cfg),
    }
    assert manifest_matches_config(manifest, config=cfg)
    assert not any(manifest_matches_config(manifest, config=c) for c in configs[1:])


def test_legacy_fingerprint_resume_and_batch_key(tmp_path):
    cfg = config(tmp_path, window_length=0.02, window_cycles=None)
    old_fp = {
        "topology": "example",
        "window_length": 0.02,
        "step_length_seconds": 0.005,
        "period_of_interest": 0.08,
        "windowing_version": 3,
        "sampling_frequency": 6400,
        "contract_version": "1.0.0",
        "input_fingerprint": "input",
    }
    assert manifest_matches_config(
        {"status": "complete", "config_fingerprint": old_fp},
        config=cfg,
        input_fingerprint="input",
    )
    assert batch_cache_key(cfg, input_fingerprint="input") == fingerprint_key(
        {**old_fp, "batch_size": 3}
    )
    assert generate_paths(cfg)[0].endswith("X_example_W0p020_S0p005.raw")
