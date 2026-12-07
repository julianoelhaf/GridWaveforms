"""The data's real sampling rate must match dataset.sampling_frequency.

Window, step and margin lengths are converted to samples with the configured rate. These
tests pin that a mismatch stops the run instead of producing mis-sized windows or being
skipped per episode.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.create_episode_store import _period_of_interest_slice
from gridwaveforms.errors import SamplingRateMismatchError
from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.timebase import check_sampling_frequency, estimate_sampling_frequency
from gridwaveforms.windows_helper import _check_against_feature_metadata, create_sliding_windows


def _time_axis(fs, n=None, round_to_us=False):
    n = n or fs
    t = np.arange(1, n + 1) / fs
    return np.round(t, 6) if round_to_us else t


def _cfg(fs):
    return SimpleNamespace(
        dataset=SimpleNamespace(sampling_frequency=fs, event_start_column="events/event_start"),
        window_extraction=SimpleNamespace(
            window_length=0.02, step_length_seconds=0.005, period_of_interest=0.08
        ),
    )


def _episode(fs):
    t = _time_axis(fs)
    return pd.DataFrame({TIME_OUTPUT_NAME: t, "F0": np.arange(len(t), dtype=float)})


LABELS = pd.Series({"events/event_start": 0.5}, name=17)
FEATURE_NAMES = [
    f"Bus_1_Line_1-2A_{q}_L{p}_{u}" for q, u in (("Isec", "A"), ("Usec", "V")) for p in (1, 2, 3)
]


# --------------------------------------------------------------------------- #
# estimate / check
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fs", [6400, 9600, 20000])
def test_estimate_on_exact_grid(fs):
    assert estimate_sampling_frequency(_time_axis(fs)) == pytest.approx(fs)


def test_microsecond_rounded_protect90_axis_passes():
    # PROTECT-90 stores 156.25 us steps rounded to 1 us (156/157 us)
    assert check_sampling_frequency(_time_axis(6400, round_to_us=True), 6400) == pytest.approx(
        6400, rel=1e-3
    )


def test_6400_hz_data_with_20_khz_config_raises():
    with pytest.raises(SamplingRateMismatchError, match="episode 3 is sampled at 6400.0 Hz"):
        check_sampling_frequency(_time_axis(6400), 20000, sample_id=3)


def test_small_rate_difference_within_validator_tolerance_passes():
    # 0.3% off: inside the 0.5% the raw-file validator also accepts
    check_sampling_frequency(_time_axis(6419), 6400)


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: np.insert(t, 100, t[100]), "not strictly increasing"),  # duplicated sample
        (lambda t: np.delete(t, 100), "not uniformly sampled"),  # missing sample
        (lambda t: t[::-1], "not strictly increasing"),
        (lambda t: t[:1], "at least two samples"),
        (lambda t: np.where(t > 0.5, np.nan, t), "must be finite"),
    ],
    ids=["duplicate", "missing", "decreasing", "too-short", "non-finite"],
)
def test_broken_time_axes_raise(edit, match):
    with pytest.raises(SamplingRateMismatchError, match=match):
        estimate_sampling_frequency(edit(_time_axis(6400)))


def test_mismatch_error_is_not_a_value_error():
    # Per-episode loops skip KeyError/ValueError; a rate mismatch must abort instead.
    assert not issubclass(SamplingRateMismatchError, ValueError)
    assert issubclass(SamplingRateMismatchError, RuntimeError)


# --------------------------------------------------------------------------- #
# where the check runs
# --------------------------------------------------------------------------- #
def test_window_extraction_checks_the_rate():
    windows = create_sliding_windows(_episode(6400), LABELS, _cfg(6400))
    assert len(windows[0]) == 128  # 20 ms at 6.4 kHz
    with pytest.raises(SamplingRateMismatchError, match="episode 17"):
        create_sliding_windows(_episode(6400), LABELS, _cfg(20000))


def test_episode_store_slice_checks_the_rate():
    signal, _ = _period_of_interest_slice(_episode(6400), LABELS, _cfg(6400))
    assert signal.shape[1] == 1
    with pytest.raises(SamplingRateMismatchError):
        _period_of_interest_slice(_episode(6400), LABELS, _cfg(20000))


# --------------------------------------------------------------------------- #
# loading a window set with a config that reads it differently
# --------------------------------------------------------------------------- #
def _write_meta(tmp_path, shape):
    x_path = tmp_path / "X_topo_W0p020_S0p005.raw"
    x_path.write_bytes(b"")
    save_feature_metadata(
        x_path, shape=shape, dtype="float32", feature_names=FEATURE_NAMES[: shape[2]]
    )
    return str(x_path)


def test_loading_with_the_recorded_shape_passes(tmp_path):
    _check_against_feature_metadata(_write_meta(tmp_path, (10, 128, 6)), (10, 128, 6))


def test_loading_with_another_window_length_raises(tmp_path):
    # Written at 6.4 kHz (128 samples per 20 ms); read with a 9.6 kHz config (192 samples)
    x_path = _write_meta(tmp_path, (10, 128, 6))
    with pytest.raises(SamplingRateMismatchError, match=r"written with shape \(10, 128, 6\)"):
        _check_against_feature_metadata(x_path, (10, 192, 4))


def test_missing_metadata_only_warns(tmp_path, caplog):
    _check_against_feature_metadata(str(tmp_path / "X_none.raw"), (1, 2, 3))
    assert "shape cannot be checked" in caplog.text


@pytest.mark.parametrize("event", [0.5, np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0)])
def test_recorded_crop_uses_exact_inclusive_edges(event):
    from gridwaveforms.timebase import period_of_interest_rows

    timestamps = np.arange(9) / 8
    rows = period_of_interest_rows(timestamps, event, 0.25, crop_boundary="recorded_timestamps")
    inclusive = (timestamps >= event - 0.25) & (timestamps <= event + 0.25)
    np.testing.assert_array_equal(timestamps[rows], timestamps[inclusive])


def test_recorded_crop_matches_episode_store_and_has_distinct_paths(tmp_path):
    from gridwaveforms.windows.episode_store import episode_store_paths
    from gridwaveforms.windows.manifest import build_config_fingerprint, manifest_matches_config
    from gridwaveforms.windows_helper import generate_paths, get_window_file_paths

    config = _cfg(6400)
    config.dataset.dataset_directory = str(tmp_path)
    config.dataset.topology = "test"
    config.window_extraction.windows_local_dir = "windows"
    config.window_extraction.alignment = "interval_start"
    episode = _episode(6400)
    episode[TIME_OUTPUT_NAME] = episode[TIME_OUTPUT_NAME].round(6)
    labels = pd.Series({"events/event_start": 0.316250002340377}, name=5309)

    default_paths = (
        generate_paths(config, create_directory=False),
        get_window_file_paths(config, 0),
        episode_store_paths(config),
    )
    fingerprint = build_config_fingerprint(config)
    config.window_extraction.crop_boundary = "fitted_grid"
    assert fingerprint == build_config_fingerprint(config)
    default = create_sliding_windows(episode, labels, config)
    assert default[0][TIME_OUTPUT_NAME].iat[0] == 0.23625

    config.window_extraction.crop_boundary = "recorded_timestamps"
    assert not manifest_matches_config(
        {"status": "complete", "config_fingerprint": fingerprint}, config=config
    )
    assert build_config_fingerprint(config)["crop_boundary"] == "recorded_timestamps"
    new_paths = (
        generate_paths(config, create_directory=False),
        get_window_file_paths(config, 0),
        episode_store_paths(config),
    )
    assert all(recorded != default for recorded, default in zip(new_paths, default_paths))
    recorded = create_sliding_windows(episode, labels, config)
    signal, times = _period_of_interest_slice(episode, labels, config)
    assert recorded[0][TIME_OUTPUT_NAME].iat[0] == 0.236406
    for i, window in enumerate(recorded):
        start = i * 32
        np.testing.assert_array_equal(window[TIME_OUTPUT_NAME], times[start:start + 128])
        np.testing.assert_array_equal(window["F0"], signal[start:start + 128, 0])

    config.window_extraction.crop_boundary = "typo"
    with pytest.raises(ValueError, match="crop_boundary must be"):
        create_sliding_windows(episode, labels, config)


@pytest.mark.parametrize(
    "onset, expected",
    [
        (0.25, slice(2, 5)),
        (np.nextafter(0.25, 1.0), slice(3, 6)),
        (0.75, slice(6, 9)),
        (0.875, None),
        (0.0, slice(0, 3)),
        (-0.001, None),
        (1.001, None),
        (None, None),
        (np.nan, None),
        (np.inf, None),
    ],
)
def test_onset_rows_include_exact_recorded_sample(onset, expected):
    from gridwaveforms.timebase import onset_window_rows

    timestamps = np.arange(9) / 8
    rows = onset_window_rows(timestamps, onset, 3)
    assert rows == expected
