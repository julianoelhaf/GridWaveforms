"""The period of interest is cut on the sampling grid.

The previous cut, ``t >= t_event_start - poi`` and ``t <= t_event_start + poi`` on single
time stamps, dropped an edge sample for some event times that fall on a sample (at
6.4 kHz with poi = 80 ms, e.g. t_event_start = 0.1 s), which shifted that episode's window
grid by one sample against the event.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.create_episode_store import _period_of_interest_slice
from gridwaveforms.timebase import period_of_interest_rows
from gridwaveforms.windows_helper import create_sliding_windows

POI = 0.08


def _axis(fs, n, t0=0.0, round_to_us=False):
    t = t0 + np.arange(n) / fs
    return np.round(t, 6) if round_to_us else t


def _cfg(fs):
    return SimpleNamespace(
        dataset=SimpleNamespace(sampling_frequency=fs, event_start_column="events/event_start"),
        window_extraction=SimpleNamespace(
            window_length=0.02, step_length_seconds=0.005, period_of_interest=POI
        ),
    )


def test_float_cut_drops_an_edge_sample():
    # Why the grid cut exists: the old test on the same exact axis loses a sample at 0.1 s.
    t = _axis(6400, 6400)
    kept = (t >= 0.1 - POI) & (t <= 0.1 + POI)
    assert np.count_nonzero(kept) == 1024  # instead of 2 * 512 + 1
    assert np.flatnonzero(kept)[0] == 129  # instead of 128


@pytest.mark.parametrize("fs", [6400, 9600, 20000])
@pytest.mark.parametrize("t0", [0.0, -0.1])
@pytest.mark.parametrize("round_to_us", [False, True], ids=["exact", "us-rounded"])
def test_event_on_a_sample_keeps_both_edge_samples(fs, t0, round_to_us):
    t = _axis(fs, fs, t0, round_to_us)
    p = round(POI * fs)
    for k in range(p, fs - p, 97):
        rows = period_of_interest_rows(t, t0 + k / fs, POI)
        assert (rows.start, rows.stop) == (k - p, k + p + 1), k


@pytest.mark.parametrize("frac", [0.25, 0.5, 0.9])
def test_event_between_samples_keeps_the_samples_inside(frac):
    t = _axis(6400, 6400, -0.1, round_to_us=True)
    k = 3000
    rows = period_of_interest_rows(t, -0.1 + (k + frac) / 6400, POI)
    assert (rows.start, rows.stop) == (k - 511, k + 513)  # 1024 samples, none on an edge


def test_cut_is_clipped_to_the_data():
    t = _axis(6400, 1000)
    rows = period_of_interest_rows(t, 100 / 6400, POI)
    assert (rows.start, rows.stop) == (0, 100 + 512 + 1)
    assert t[period_of_interest_rows(t, 5.0, POI)].size == 0  # event after the data
    assert t[period_of_interest_rows(t[:0], 0.1, POI)].size == 0


def test_windows_and_episode_store_start_one_poi_before_an_on_grid_event():
    t = _axis(6400, 6400, round_to_us=True)
    df = pd.DataFrame({TIME_OUTPUT_NAME: t, "row": np.arange(t.size, dtype=float)})
    labels = pd.Series({"events/event_start": 0.1}, name=3)  # sample 640

    windows = create_sliding_windows(df.copy(), labels, _cfg(6400))
    assert windows[0]["row"].iloc[0] == 640 - 512

    signal, stamps = _period_of_interest_slice(df.copy(), labels, _cfg(6400))
    assert stamps.size == 2 * 512 + 1
    assert signal[0, 0] == 640 - 512
