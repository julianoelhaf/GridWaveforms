"""A resumed producer must deliver the same waveforms and labels as a clean build."""

import json
from importlib import import_module
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_module

from gridwaveforms.contract_check import sidecars_for
from gridwaveforms.example import build_example

producer = import_module("gridwaveforms.create_windows")
LABELS = "hv_double_line_90kv_labels.csv"


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    build_example(directory)
    return directory


def config(source, output, batch_size):
    output.mkdir(exist_ok=True)
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(config_name="main-config", overrides=["dataset=protect90"])
    cfg.paths.benchmark_root = str(output)
    cfg.dataset.tmp_data_directory = str(source)
    cfg.window_extraction.window_length = 0.010
    cfg.batch_size = batch_size
    return cfg


def output_files(cfg):
    waveform, _ = producer.generate_paths(cfg)
    return sidecars_for(Path(waveform))


def assert_same_partition(actual_cfg, expected_cfg, expected_ids):
    actual, expected = output_files(actual_cfg), output_files(expected_cfg)
    assert actual["x"].read_bytes() == expected["x"].read_bytes()
    actual_labels = pd.read_parquet(actual["y"])
    pd.testing.assert_frame_equal(
        actual_labels, pd.read_parquet(expected["y"]), check_exact=True
    )
    assert set(actual_labels.sample_id) == expected_ids
    summaries = [
        json.loads(files["manifest"].read_text())["episodes"]
        for files in (actual, expected)
    ]
    assert summaries[0] == summaries[1]
    assert summaries[0]["skipped_sample_ids"] == []


def test_corrected_same_size_episode_replaces_cached_windows(
    source, tmp_path, monkeypatch
):
    (episode,) = (source / "preprocessed_data").glob("*.pkl")
    data = pd.read_pickle(episode)
    # Use a consistent pandas block layout so both serialized episodes have the same size.
    data = pd.DataFrame({name: data[name].to_numpy(copy=True) for name in data.columns})
    data.to_pickle(episode)
    original_size = episode.stat().st_size

    current = config(source, tmp_path / "current", 1)
    producer.create_windows(current)
    original = output_files(current)["x"].read_bytes()
    with monkeypatch.context() as patch:

        def reject_rebuild(*args, **kwargs):
            pytest.fail("Unchanged input must reuse the completed partition")

        patch.setattr(producer, "get_preprocessed_data", reject_rebuild)
        producer.create_windows(current)

    data.loc[800, "Bus_1_Line_01_02A_cur_L1_A"] += 7
    data.to_pickle(episode)
    assert episode.stat().st_size == original_size
    producer.create_windows(current)
    fresh = config(source, tmp_path / "fresh", 1)
    producer.create_windows(fresh)
    assert original != output_files(fresh)["x"].read_bytes()
    assert_same_partition(current, fresh, {1})


def test_interrupted_retry_with_new_batch_size_matches_fresh_build(
    source, tmp_path, monkeypatch
):
    (episode,) = (source / "preprocessed_data").glob("*.pkl")
    data = pd.read_pickle(episode)
    data.loc[800, "Bus_1_Line_01_02A_cur_L1_A"] += 7
    data.to_pickle(episode.with_name("2_sample_hv_double_line_90kv.pkl"))
    labels = pd.read_csv(source / LABELS)
    pd.concat([labels, labels.assign(sample_id=2)], ignore_index=True).to_csv(
        source / LABELS, index=False
    )

    current = config(source, tmp_path / "current", 1)
    save = producer.save_windows_and_labels

    def stop_before_second_save(*args, **kwargs):
        if kwargs["batch_id"] == 1:
            raise InterruptedError("injected interruption")
        return save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(producer, "save_windows_and_labels", stop_before_second_save)
        with pytest.raises(InterruptedError, match="injected"):
            producer.create_windows(current)

    current.batch_size = 2
    producer.create_windows(current)
    fresh = config(source, tmp_path / "fresh", 2)
    producer.create_windows(fresh)
    assert_same_partition(current, fresh, {1, 2})
