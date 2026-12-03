"""The materialized and episode-store paths must agree on the same recorded samples."""

from pathlib import Path

from hydra import compose, initialize_config_module
import numpy as np
import pandas as pd
import pytest

from gridwaveforms import load_windowed_dataset, open_windows
from gridwaveforms.create_episode_store import create_episode_store
from gridwaveforms.create_windows import create_windows
from gridwaveforms.example import write_example_episode
from gridwaveforms.windows.episode_store import derived_labels_path
from gridwaveforms.windows_helper import generate_paths


@pytest.mark.parametrize("onset", [0.125, 0.125 + 0.5 / 6400])
def test_cycle_geometry_and_labels_match_across_backends(tmp_path, onset):
    source = tmp_path / "input"
    write_example_episode(source)
    annotations = source / "hv_double_line_90kv_labels.csv"
    pd.read_csv(annotations).assign(t_evnt_start=onset).to_csv(annotations, index=False)
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(config_name="main-config", overrides=[
            "dataset=protect90",
            "window_extraction=half_cycle",
            "window_extraction.nominal_frequency_hz=60",
            "window_extraction.step_length_seconds=null",
            "window_extraction.step_cycles=0.125",
        ])
    cfg.paths.benchmark_root = str(tmp_path)
    cfg.dataset.tmp_data_directory = str(source)
    create_episode_store(cfg)
    create_windows(cfg)
    raw = Path(generate_paths(cfg)[0])
    windows = open_windows(raw)
    x, y, _ = load_windowed_dataset(cfg, source="episode_store")
    np.testing.assert_array_equal(x[:], windows.x)
    # Materialization downcasts label storage. Compare physical times to one
    # microsecond (far below a recording sample), and statuses exactly.
    np.testing.assert_allclose(y.window_start_time, windows.labels.window_start_time, atol=1e-6, rtol=0)
    np.testing.assert_allclose(y.window_duration, 53 / 6400, rtol=1e-6)
    np.testing.assert_allclose(windows.labels.window_duration, 53 / 6400, rtol=1e-6)
    assert y.status.tolist() == windows.labels.status.tolist()
    starts = np.rint(windows.labels.window_start_time.to_numpy() * 6400).astype(int)
    np.testing.assert_array_equal(np.diff(starts), 13)
    assert windows.x.shape[1] == 53
    # These windows are well outside the two-sample label margin. The first
    # contains only pre-fault samples, the second straddles the annotation,
    # and the last begins after inception.
    for mask, status in (
        (starts + 53 <= onset * 6400, "clean"),
        ((starts + 2 < onset * 6400) & (starts + 51 > onset * 6400), "fault_start"),
        (starts > onset * 6400 + 2, "in_fault"),
    ):
        assert mask.any()
        assert windows.labels.status[mask].eq(status).all()
    # Every sample of each row comes from the claimed timestamp of the input.
    record = pd.read_pickle(next((source / "preprocessed_data").glob("*.pkl")))
    samples = record[[channel["name"] for channel in windows.channels]].to_numpy()
    np.testing.assert_array_equal(windows.x, samples[starts[:, None] + np.arange(53)])
    first_cache = Path(derived_labels_path(cfg))
    assert first_cache.exists()
    # Two requests can round to identical sample geometry. Their provenance
    # and retry destinations must still be distinct.
    cfg.window_extraction.nominal_frequency_hz = 60.1
    assert Path(generate_paths(cfg)[0]) != raw
    assert Path(derived_labels_path(cfg)) != first_cache
