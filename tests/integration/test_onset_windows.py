"""Exercise onset windows through the real writer, batch resume, and public reader."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_module

from gridwaveforms import open_windows
from gridwaveforms import create_windows as writer
from gridwaveforms._relay_export import create_local_windows, export_local_windows
from gridwaveforms.api import load_windowed_dataset
from gridwaveforms.contract_check import sidecars_for, validate_window_set
from gridwaveforms.example import write_example_episode
from gridwaveforms.timing import resolve_timing
from gridwaveforms.windows.episode_store import grid_params_from_config
from gridwaveforms.windows_helper import generate_paths


def _config(directory, *overrides):
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        return compose(config_name="main-config", overrides=[
            "dataset=protect90",
            f"paths.benchmark_root={directory}",
            f"dataset.tmp_data_directory={directory}",
            *overrides,
        ])


def _paths(cfg):
    raw, _ = generate_paths(cfg, create_directory=False)
    return sidecars_for(raw)


@pytest.mark.parametrize(("cycles", "samples"), [(0.25, 32), (0.5, 64), (1, 128), (2, 256)])
def test_resolve_onset_cycle_lengths(tmp_path, cycles, samples):
    timing = resolve_timing(_config(
        tmp_path, "window_extraction=onset_anchored", f"window_extraction.window_cycles={cycles}"
    ))
    assert timing.window_samples == samples
    assert timing.step_seconds is None


@pytest.mark.parametrize("setting", [
    "mode=unknown", "step_length_seconds=0.005", "step_cycles=0.25",
    "period_of_interest=0.08", "alignment=interval_start",
    "crop_boundary=recorded_timestamps", "fault_start_only=true", "window_length=0.02",
])
def test_bad_onset_config_fails_before_writing(tmp_path, setting):
    cfg = _config(tmp_path, "window_extraction=onset_anchored", f"window_extraction.{setting}")
    with pytest.raises(ValueError):
        writer.create_windows(cfg)
    assert list(tmp_path.iterdir()) == []


def test_onset_materialized_reader_and_contract(tmp_path):
    root = tmp_path / "demo"
    write_example_episode(root)
    sliding = _config(root)
    explicit_sliding = _config(root, "window_extraction.mode=sliding")
    onset = _config(root, "window_extraction=onset_anchored")
    writer.create_windows(sliding)
    writer.create_windows(onset)
    legacy_paths = _paths(sliding)
    paths = _paths(onset)
    assert paths["x"] != legacy_paths["x"]
    assert _paths(explicit_sliding) == legacy_paths
    assert writer.build_config_fingerprint(explicit_sliding) == writer.build_config_fingerprint(sliding)
    legacy = open_windows(legacy_paths["x"])
    assert legacy.timing["step_seconds"] == 0.005
    assert json.loads(legacy_paths["manifest"].read_text())["config_fingerprint"]["contract_version"] == "1.1.0"
    assert "_Sonset_T" in paths["x"].name
    assert validate_window_set(paths["x"]) == []
    result = open_windows(paths["x"])
    assert result.timing["anchor_rule"] == "first_sample_at_or_after"
    assert result.timing["step_seconds"] is None
    assert result.labels["annotated_onset_time"].tolist() == [0.125]
    assert result.labels["window_start_time"].tolist() == [0.125]
    assert result.labels["window_start_sample"].tolist() == [800]
    assert result.labels["window_idx"].tolist() == [0]
    assert result.labels["status"].tolist() == ["in_fault"]
    source = pd.read_pickle(next((root / "preprocessed_data").glob("*.pkl")))
    expected = source.loc[:, [channel["name"] for channel in result.channels]].to_numpy(dtype=np.float32)[800:928]
    np.testing.assert_array_equal(result.x[0], expected)
    relay = result.relay(result.cubicles[1], order="current-first")
    assert [channel["unit"] for channel in relay.channels] == ["A"] * 3 + ["V"] * 3
    np.testing.assert_array_equal(relay.x[0], expected[:, [c["source_index"] for c in relay.channels]])
    x, _, _ = load_windowed_dataset(onset, source="auto")
    np.testing.assert_array_equal(x[0], expected)
    with pytest.raises(ValueError, match="materialized output"):
        load_windowed_dataset(onset, source="episode_store")
    with pytest.raises(ValueError, match="materialized output"):
        grid_params_from_config(onset)
    with pytest.raises(ValueError, match="relay export"):
        create_local_windows(onset)
    with pytest.raises(ValueError, match="relay export"):
        export_local_windows(onset, output_dir=tmp_path / "export")
    assert not (tmp_path / "export").exists()

    meta = json.loads(paths["meta"].read_text())
    original_meta = paths["meta"].read_bytes()
    meta["timing"]["anchor_rule"] = "nearest"
    paths["meta"].write_text(json.dumps(meta))
    assert any("anchor_rule" in error for error in validate_window_set(paths["x"]))
    with pytest.raises(ValueError, match="disagrees with"):
        open_windows(paths["x"])
    paths["meta"].write_bytes(original_meta)

    original_manifest = paths["manifest"].read_bytes()
    manifest = json.loads(original_manifest)
    manifest["config_fingerprint"]["contract_version"] = "1.1.0"
    paths["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract_version 1.2.0"):
        open_windows(paths["x"])
    del manifest["config_fingerprint"]["timing"]
    paths["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest fingerprint"):
        open_windows(paths["x"])
    paths["manifest"].write_bytes(original_manifest)

    labels = result.labels
    labels.assign(window_start_sample=-1, window_start_time=0.124).to_parquet(paths["y"])
    violations = validate_window_set(paths["x"])
    assert any("nonnegative integer" in error for error in violations)
    assert any("precedes annotated" in error for error in violations)
    labels.drop(columns="annotated_onset_time").to_parquet(paths["y"])
    assert any("missing required columns" in error for error in validate_window_set(paths["x"]))
    pd.concat([labels, labels], ignore_index=True).to_parquet(paths["y"])
    violations = validate_window_set(paths["x"])
    assert any("y rows=" in error for error in violations)
    assert any("one row per sample_id" in error for error in violations)


def _write_resume_fixture(root):
    write_example_episode(root)
    labels_path = root / "hv_double_line_90kv_labels.csv"
    labels = pd.read_csv(labels_path)
    episode_dir = root / "preprocessed_data"
    source = pd.read_pickle(next(episode_dir.glob("*.pkl")))
    rows = [labels]
    for episode, time in ((2, None), (3, 0.316250002340377)):
        source.to_pickle(episode_dir / f"{episode}_sample_hv_double_line_90kv.pkl")
        rows.append(labels.assign(sample_id=episode, t_evnt_start=time))
    pd.concat(rows, ignore_index=True).to_csv(labels_path, index=False)


@pytest.mark.parametrize("interrupt_at", ["batch", "combine"])
def test_onset_resume_preserves_skips_indices_and_timestamps(tmp_path, monkeypatch, interrupt_at):
    cfg = _config(tmp_path / "resumed", "window_extraction=onset_anchored", "batch_size=2")
    _write_resume_fixture(Path(cfg.dataset.dataset_directory))
    save = writer.save_windows_and_labels

    def stop_after_first_batch(*args, **kwargs):
        if kwargs["batch_id"] > 0:
            raise RuntimeError("interrupted")
        return save(*args, **kwargs)

    def stop_before_combine(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        if interrupt_at == "batch":
            patch.setattr(writer, "save_windows_and_labels", stop_after_first_batch)
        else:
            patch.setattr(writer, "combine_windows_and_labels", stop_before_combine)
        with pytest.raises(RuntimeError, match="interrupted"):
            writer.create_windows(cfg)
    paths = _paths(cfg)
    assert not paths["manifest"].exists()

    seen = []
    extract = writer.extract_windows_from_dataframe

    def track_episode(*args, **kwargs):
        seen.append(kwargs["sample_id"])
        return extract(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "extract_windows_from_dataframe", track_episode)
        writer.create_windows(cfg)
    assert seen == ([3] if interrupt_at == "batch" else [])
    assert json.loads(paths["manifest"].read_text())["episodes"]["skipped_sample_ids"] == [2]
    resumed = open_windows(paths["x"])
    assert resumed.labels["sample_id"].tolist() == [1, 3]
    assert resumed.labels["annotated_onset_time"].tolist() == [0.125, 0.316250002340377]
    assert resumed.labels["window_start_sample"].tolist() == [800, 2025]
    assert validate_window_set(paths["x"]) == []

    clean = _config(tmp_path / "clean", "window_extraction=onset_anchored", "batch_size=2")
    _write_resume_fixture(Path(clean.dataset.dataset_directory))
    writer.create_windows(clean)
    rebuilt = open_windows(_paths(clean)["x"])
    np.testing.assert_array_equal(resumed.x, rebuilt.x)
    pd.testing.assert_frame_equal(resumed.labels, rebuilt.labels)


def test_no_complete_manifest_if_no_episode_is_eligible(tmp_path):
    root = tmp_path / "demo"
    write_example_episode(root)
    label_file = root / "hv_double_line_90kv_labels.csv"
    pd.read_csv(label_file).assign(t_evnt_start=0.999).to_csv(label_file, index=False)
    cfg = _config(root, "window_extraction=onset_anchored")
    with pytest.raises(ValueError, match="No valid batches to combine"):
        writer.create_windows(cfg)
    raw = _paths(cfg)["x"]
    assert not any(path.exists() for path in writer.get_manifest_paths(raw))


def test_onset_csv_preserves_annotation_just_after_a_timestamp(tmp_path):
    root = tmp_path / "demo"
    write_example_episode(root)
    label_file = root / "hv_double_line_90kv_labels.csv"
    annotated = np.nextafter(0.125, 1)
    pd.read_csv(label_file).assign(t_evnt_start=annotated).to_csv(label_file, index=False)
    cfg = _config(root, "window_extraction=onset_anchored")
    writer.create_windows(cfg)
    result = open_windows(_paths(cfg)["x"])
    assert result.labels["annotated_onset_time"].tolist() == [annotated]
    assert result.labels["window_start_time"].tolist() == [801 / 6400]
    assert result.labels["window_start_sample"].tolist() == [801]


def test_onset_rejects_duplicate_episode_files_across_batches(tmp_path):
    root = tmp_path / "demo"
    write_example_episode(root)
    directory = root / "preprocessed_data"
    source, = directory.glob("*.pkl")
    (directory / "1_backup.pkl").write_bytes(source.read_bytes())
    cfg = _config(root, "window_extraction=onset_anchored", "batch_size=1")
    with pytest.raises(ValueError, match="Duplicate sample_id 1"):
        writer.create_windows(cfg)
    assert not _paths(cfg)["manifest"].exists()
