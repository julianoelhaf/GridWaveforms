from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import create_windows


# ---------------------------------------------------------------------
# Minimal config objects (only fields used by create_windows)
# ---------------------------------------------------------------------
@dataclass
class _WindowExtractionCfg:
    window_length: float = 0.02
    step_length_seconds: float = 0.005
    windows_local_dir: str = "windows_local"


@dataclass
class _DatasetCfg:
    topology: str = "hv_double_line_90kv"
    dataset_directory: str = "/tmp/dataset"
    data_directory: str = "data"
    sampling_frequency: int = 1000
    duration: float = 1.0


@dataclass
class _Cfg:
    dataset: _DatasetCfg
    window_extraction: _WindowExtractionCfg
    batch_size: int = 2


def _make_config(tmp_path: Path) -> Any:
    return _Cfg(
        dataset=_DatasetCfg(
            topology="hv_double_line_90kv",
            dataset_directory=str(tmp_path / "dataset"),
            data_directory="data",
        ),
        window_extraction=_WindowExtractionCfg(
            window_length=0.02,
            step_length_seconds=0.005,
            windows_local_dir="windows_local",
        ),
        batch_size=2,
    )


def _call_create_windows(config: Any) -> None:
    # create_windows.create_windows is a Hydra entrypoint; __wrapped__ calls the underlying function.
    create_windows.create_windows.__wrapped__(config)  # type: ignore[attr-defined]


def _fake_save_feature_metadata(
    *, path, shape, dtype, feature_names, feature_groups, extra, timing
):
    meta_path = Path(path).with_suffix(Path(path).suffix + ".meta.json")
    meta = {
        "shape": list(shape),
        "dtype": dtype,
        "feature_names": feature_names,
        "feature_groups": feature_groups,
        "timing": timing,
        "extra": extra,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


FAKE_INPUT_FINGERPRINT = "fake-input-fingerprint"


@pytest.fixture(autouse=True)
def _fixed_input_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests replace the episode source, so there are no files to fingerprint."""
    monkeypatch.setattr(
        create_windows, "compute_input_fingerprint", lambda *_a, **_k: FAKE_INPUT_FINGERPRINT
    )


def _metadata_path(tmp_path: Path, cfg: Any, x_combined: Path) -> Path:
    local_dir = (
        tmp_path / cfg.dataset.data_directory / cfg.window_extraction.windows_local_dir
    )
    local_dir.mkdir(parents=True, exist_ok=True)
    # Use production-style naming (tied to X filename and the run key)
    run_key = create_windows.batch_cache_key(cfg, input_fingerprint=FAKE_INPUT_FINGERPRINT)
    return local_dir / f"batch_metadata_{x_combined.name}_{run_key}.csv"


def _write_metadata_row(
    metadata_path: Path, *, batch_id: int, x_path: Path, y_path: Path, valid: bool
) -> None:
    df = pd.DataFrame(
        [
            {
                "batch_id": batch_id,
                "X_path": str(x_path),
                "y_path": str(y_path),
                "num_windows": 3,
                "window_length": 128,
                "num_features": 1,
                "valid": bool(valid),
                "created_ts": 0.0,
            }
        ]
    )
    df.to_csv(metadata_path, index=False)


@pytest.fixture()
def cfg(tmp_path: Path) -> Any:
    return _make_config(tmp_path)


@pytest.fixture()
def common_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: Any
) -> dict[str, Any]:
    """
    Integration-style harness: creates filesystem state + patches external dependencies
    so we can exercise resume logic end-to-end (metadata -> skip/recompute -> batch files written).
    """
    Path(cfg.dataset.dataset_directory).mkdir(parents=True, exist_ok=True)

    # stable cwd for hydra paths
    monkeypatch.setattr(
        create_windows.hydra.utils, "get_original_cwd", lambda: str(tmp_path)
    )

    # combined outputs (disable early resume by ensuring they don't exist)
    x_combined = tmp_path / "X_combined.raw"
    y_combined = tmp_path / "y_combined.parquet"
    monkeypatch.setattr(
        create_windows,
        "generate_paths",
        lambda _cfg: (str(x_combined), str(y_combined)),
    )

    if x_combined.exists():
        x_combined.unlink()
    if y_combined.exists():
        y_combined.unlink()

    # manifest writing no-op
    monkeypatch.setattr(
        create_windows,
        "build_windows_manifest",
        lambda **kwargs: {"status": "complete"},
    )
    monkeypatch.setattr(create_windows, "write_manifest_atomic", lambda *_a, **_k: None)
    monkeypatch.setattr(create_windows, "mark_done_atomic", lambda *_a, **_k: None)

    # feature metadata writer (simple)
    monkeypatch.setattr(
        create_windows, "save_feature_metadata", _fake_save_feature_metadata
    )

    # loader labels: just for tqdm length
    class _FakeLoader:
        def load_labels(self) -> list[int]:
            return [1, 2, 3, 4]

    monkeypatch.setattr(
        create_windows, "get_loader_for_config", lambda _cfg: _FakeLoader()
    )

    # batches: two batches, ids distinguish which batch we're in
    df = pd.DataFrame({create_windows.TIME_OUTPUT_NAME: [0.0, 0.1], "f1": [1.0, 2.0]})

    def _fake_get_preprocessed_data(_cfg: Any, _batch_size: int):
        yield [df], ["id0"]  # batch_id=0
        yield [df], ["id1"]  # batch_id=1

    monkeypatch.setattr(
        create_windows, "get_preprocessed_data", _fake_get_preprocessed_data
    )

    out_dir = tmp_path / "batches"
    out_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        create_windows,
        "get_window_file_paths",
        lambda _cfg, batch_id, **_kw: (
            str(out_dir),
            f"X_{batch_id}.npy",
            f"y_{batch_id}.parquet",
        ),
    )

    def _fake_save_windows_and_labels(
        window_data, window_labels, config, batch_id: int, **_kw
    ):
        np.save(out_dir / f"X_{batch_id}.npy", window_data)
        window_labels.to_parquet(out_dir / f"y_{batch_id}.parquet")

    monkeypatch.setattr(
        create_windows, "save_windows_and_labels", _fake_save_windows_and_labels
    )

    # combine no-op (not under test here)
    monkeypatch.setattr(
        create_windows, "combine_windows_and_labels", lambda _cfg, _md: None
    )
    monkeypatch.setattr(
        create_windows, "generate_window_report", lambda *_a, **_k: "/fake/report.md"
    )

    return {
        "x_combined": x_combined,
        "y_combined": y_combined,
        "out_dir": out_dir,
        "metadata_path": _metadata_path(tmp_path, cfg, x_combined),
    }


@pytest.mark.integration
def test_resume_reprocesses_stale_metadata_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: Any,
    common_env: dict[str, Any],
) -> None:
    """
    Integration test (filesystem + metadata + create_windows control flow):
    If metadata marks batch 0 as valid BUT referenced batch files do not exist,
    create_windows MUST re-extract batch 0 (must not skip).
    """
    out_dir: Path = common_env["out_dir"]
    metadata_path: Path = common_env["metadata_path"]

    # Stale metadata: points to non-existent files
    _write_metadata_row(
        metadata_path,
        batch_id=0,
        x_path=out_dir / "X_0.npy",
        y_path=out_dir / "y_0.parquet",
        valid=True,
    )

    called = {"id0": 0, "id1": 0}

    def _fake_extract(batch_dfs, batch_ids, labels, config):
        if batch_ids == ["id0"]:
            called["id0"] += 1
        elif batch_ids == ["id1"]:
            called["id1"] += 1
        return np.zeros((3, 128, 1), np.float32), pd.DataFrame({"x": [0, 1, 2]})

    monkeypatch.setattr(create_windows, "extract_and_label_windows", _fake_extract)

    _call_create_windows(cfg)

    assert called["id0"] == 1
    assert called["id1"] == 1

    assert (out_dir / "X_0.npy").exists()
    assert (out_dir / "y_0.parquet").exists()
    assert (out_dir / "X_1.npy").exists()
    assert (out_dir / "y_1.parquet").exists()


@pytest.mark.integration
def test_full_resume_all_batches_valid_still_writes_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: Any,
    common_env: dict[str, Any],
) -> None:
    """
    Regression: on a FULL resume (metadata marks *every* batch valid AND all batch files exist),
    zero windowing runs — yet feature_names must still be detected from the yielded batch data so
    the manifest/meta get written. Previously feature-name detection sat *after* the resume-skip,
    so a full resume left feature_names=None and raised
    'Feature names were never detected; refusing to write manifest' *after* re-combining X/y.
    """
    out_dir: Path = common_env["out_dir"]
    metadata_path: Path = common_env["metadata_path"]
    x_combined: Path = common_env["x_combined"]

    # Both batch outputs already exist on disk...
    for b in (0, 1):
        np.save(out_dir / f"X_{b}.npy", np.zeros((3, 128, 1), np.float32))
        pd.DataFrame({"x": [0, 1, 2]}).to_parquet(out_dir / f"y_{b}.parquet")

    # ...and both are marked valid in the metadata → every batch is skipped (full resume).
    pd.DataFrame(
        [
            {
                "batch_id": b,
                "X_path": str(out_dir / f"X_{b}.npy"),
                "y_path": str(out_dir / f"y_{b}.parquet"),
                "num_windows": 3,
                "window_length": 128,
                "num_features": 1,
                "valid": True,
                "created_ts": 0.0,
            }
            for b in (0, 1)
        ]
    ).to_csv(metadata_path, index=False)

    # No batch may be re-windowed on a full resume.
    def _fake_extract(*_a: Any, **_k: Any):
        raise AssertionError("extract_and_label_windows must not run on a full resume")

    monkeypatch.setattr(create_windows, "extract_and_label_windows", _fake_extract)

    # Must NOT raise "Feature names were never detected".
    _call_create_windows(cfg)

    # Feature metadata was written, with feature_names recovered from the (skipped) batch data.
    meta_path = Path(str(x_combined) + ".meta.json")
    assert meta_path.exists(), "manifest/meta not written on full resume"
    assert json.loads(meta_path.read_text())["feature_names"] == ["f1"]


@pytest.mark.integration
def test_resume_skips_valid_batch_when_files_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: Any,
    common_env: dict[str, Any],
) -> None:
    """
    Integration test (filesystem + metadata + create_windows control flow):
    If metadata marks batch 0 as valid AND referenced batch files exist,
    create_windows MUST skip batch 0 and only process batch 1.
    """
    out_dir: Path = common_env["out_dir"]
    metadata_path: Path = common_env["metadata_path"]

    # Create batch0 outputs up front
    np.save(out_dir / "X_0.npy", np.zeros((3, 128, 1), np.float32))
    pd.DataFrame({"x": [0, 1, 2]}).to_parquet(out_dir / "y_0.parquet")

    # Resumable metadata row
    _write_metadata_row(
        metadata_path,
        batch_id=0,
        x_path=out_dir / "X_0.npy",
        y_path=out_dir / "y_0.parquet",
        valid=True,
    )

    called = {"id0": 0, "id1": 0}

    def _fake_extract(batch_dfs, batch_ids, labels, config):
        if batch_ids == ["id0"]:
            called["id0"] += 1
        elif batch_ids == ["id1"]:
            called["id1"] += 1
        return np.zeros((3, 128, 1), np.float32), pd.DataFrame({"x": [0, 1, 2]})

    monkeypatch.setattr(create_windows, "extract_and_label_windows", _fake_extract)

    _call_create_windows(cfg)

    assert called["id0"] == 0
    assert called["id1"] == 1

    assert (out_dir / "X_1.npy").exists()
    assert (out_dir / "y_1.parquet").exists()


@pytest.mark.integration
@pytest.mark.parametrize("damage", ["missing", "different"])
def test_resume_repairs_inconsistent_cycle_timing(tmp_path, damage):
    """A valid waveform hash also needs a sidecar describing its decision grid."""
    from hydra import compose, initialize_config_module
    from gridwaveforms import open_windows
    from gridwaveforms.example import write_example_episode
    from gridwaveforms.windows_helper import generate_paths

    source = tmp_path / "input"
    write_example_episode(source)
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        config = compose(config_name="main-config", overrides=[
            "dataset=protect90", "window_extraction=half_cycle",
        ])
    config.dataset.tmp_data_directory = str(source)
    config.paths.benchmark_root = str(tmp_path)
    _call_create_windows(config)
    raw = Path(generate_paths(config)[0])
    meta_path = raw.with_suffix(raw.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text())
    expected = dict(meta["timing"])
    if damage == "missing":
        del meta["timing"]
    else:
        meta["timing"]["alignment"] = "legacy"
    meta_path.write_text(json.dumps(meta))
    _call_create_windows(config)
    assert open_windows(raw).timing == expected
