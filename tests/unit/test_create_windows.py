# tests/test_create_windows.py
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import create_windows
from gridwaveforms.constants import TIME_OUTPUT_NAME


@pytest.fixture
def mock_config():
    config = SimpleNamespace()
    config.window_extraction = SimpleNamespace()
    config.window_extraction.window_length = 100
    config.dataset = SimpleNamespace()
    config.dataset.topology = "test_topology"
    return config



@pytest.fixture(autouse=True)
def _fixed_input_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests replace the episode source, so there are no files to fingerprint."""
    monkeypatch.setattr(
        create_windows, "compute_input_fingerprint", lambda *_a, **_k: "fake-input-fingerprint"
    )

def test_extract_windows_from_dataframe_missing_time_column_raises(mock_config):
    df = pd.DataFrame({"feature": [0.0, 1.0, 2.0]})
    labels_series = pd.Series({"sample_id": 1})

    with pytest.raises(KeyError):
        create_windows.extract_windows_from_dataframe(
            dataframe=df,
            labels_series=labels_series,
            sample_id=1,
            config=mock_config,
        )


def test_extract_windows_from_dataframe_no_windows(mock_config):
    """
    If create_sliding_windows returns no windows, the function should
    return an empty (0, 0, 0) array and an empty DataFrame.
    """
    # Mock create_sliding_windows to return an empty list
    with patch(
        "gridwaveforms.create_windows.create_sliding_windows",
        return_value=[],
    ):
        # DataFrame MUST contain the time column so we don't trigger the KeyError
        df = pd.DataFrame(
            {
                TIME_OUTPUT_NAME: [0.0, 1.0, 2.0],
                "feature": [0.0, 0.0, 0.0],
            }
        )

        # Minimal labels_series is fine because create_episode_labels
        # is never called when windows == []
        labels_series = pd.Series({"sample_id": 1})

        print(df)

        X, y = create_windows.extract_windows_from_dataframe(
            dataframe=df,
            labels_series=labels_series,
            sample_id=1,
            config=mock_config,
        )

        assert isinstance(X, np.ndarray)
        assert X.shape == (0, 0, 0)
        assert y.empty


def test_extract_windows_from_dataframe_success(mock_config):
    # Create mock windows
    w1 = pd.DataFrame({TIME_OUTPUT_NAME: [0.0, 0.1], "F1": [1.0, 2.0]})
    w2 = pd.DataFrame({TIME_OUTPUT_NAME: [0.2, 0.3], "F1": [3.0, 4.0]})

    mock_windows = [w1, w2]

    # Mock everything
    with (
        patch(
            "gridwaveforms.create_windows.create_sliding_windows",
            return_value=mock_windows,
        ),
        patch(
            "gridwaveforms.create_windows.create_episode_labels",
            return_value={"mock_ep": 1},
        ),
        patch(
            "gridwaveforms.create_windows.label_episode_windows_to_df"
        ) as mock_label_func,
    ):

        # Make label_episode_windows_to_df return a dataframe of correct length
        mock_label_func.return_value = pd.DataFrame(
            {"sample_id": [1, 1], "window_idx": [0, 1]}
        )

        # MUST contain TIME_OUTPUT_NAME so the KeyError is not raised
        df = pd.DataFrame(
            {
                TIME_OUTPUT_NAME: [0.0, 0.1],  # dummy values, not actually used
                "F1": [0.0, 0.0],
            }
        )

        labels_series = pd.Series({"sample_id": 1})

        X, y = create_windows.extract_windows_from_dataframe(
            dataframe=df, labels_series=labels_series, sample_id=1, config=mock_config
        )

        # Check X shape: (2 windows, 2 samples long, 1 feature)
        # Note: TIME_OUTPUT_NAME is dropped
        assert X.shape == (2, 2, 1)  # 2 windows, 2 rows each, 1 feature (F1)
        assert len(y) == 2


def test_extract_and_label_windows_batch(mock_config):
    # Test aggregation across a batch
    with patch(
        "gridwaveforms.create_windows.extract_windows_from_dataframe"
    ) as mock_extract:
        # returns (X_batch, y_batch)
        X1 = np.zeros((2, 10, 1))
        y1 = pd.DataFrame({"id": [1, 1]})

        X2 = np.zeros((3, 10, 1))
        y2 = pd.DataFrame({"id": [2, 2, 2]})

        # Side effect iterates through return values
        mock_extract.side_effect = [(X1, y1), (X2, y2)]

        list_of_dfs = [pd.DataFrame(), pd.DataFrame()]
        batch_ids = [1, 2]
        labels_df = pd.DataFrame({"sample_id": [1, 2], "val": [0, 0]}).set_index(
            "sample_id"
        )

        X_out, y_out = create_windows.extract_and_label_windows(
            list_of_dfs=list_of_dfs,
            batch_sample_ids=batch_ids,
            labels_df=labels_df,
            config=mock_config,
        )

        assert X_out.shape[0] == 5  # 2 + 3
        assert len(y_out) == 5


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
    # Use tmp_path as dataset_directory so os.path.exists checks pass.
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
    """
    create_windows is hydra-decorated. In tests, call the original function
    through __wrapped__ (works if hydra.main uses functools.wraps, which it does).
    """
    create_windows.create_windows.__wrapped__(config)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------
def test_create_windows_resumes_early_with_manifest_and_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)

    # Ensure dataset_dir exists
    Path(cfg.dataset.dataset_directory).mkdir(parents=True, exist_ok=True)

    # Fake combined outputs
    x_combined = tmp_path / "X_combined.raw"
    y_combined = tmp_path / "y_combined.parquet"
    x_combined.write_bytes(b"dummy")
    y_combined.write_bytes(b"dummy")

    manifest_path = tmp_path / "X_combined.raw.manifest.json"
    done_path = tmp_path / "X_combined.raw.manifest.done"
    manifest_path.write_text(
        '{"status":"complete","config_fingerprint":{}}', encoding="utf-8"
    )
    done_path.write_text("ok\n", encoding="utf-8")

    # Labels are loaded before the resume check (they feed the input fingerprint)
    class _FakeLoader:
        def load_labels(self) -> pd.DataFrame:
            return pd.DataFrame({"x": [1]})

    monkeypatch.setattr(create_windows, "get_loader_for_config", lambda _cfg: _FakeLoader())

    # Patch path resolution and manifest logic
    monkeypatch.setattr(
        create_windows,
        "generate_paths",
        lambda _cfg: (str(x_combined), str(y_combined)),
    )
    monkeypatch.setattr(
        create_windows,
        "get_manifest_paths",
        lambda x_path: (Path(manifest_path), Path(done_path)),
    )
    monkeypatch.setattr(
        create_windows,
        "load_manifest",
        lambda p: {"status": "complete", "config_fingerprint": {}},
    )
    monkeypatch.setattr(
        create_windows, "manifest_matches_config", lambda manifest, config, **_kw: True
    )

    # If resume is correct, load_windows_and_labels is called and we return early.
    called = {"load": 0, "combine": 0}

    def _fake_load(_cfg: Any, **_kw: Any) -> tuple[np.ndarray, pd.DataFrame, None]:
        called["load"] += 1
        X = np.zeros((10, 128, 3), dtype=np.float32)
        y = pd.DataFrame({"a": range(10)})
        return X, y, None

    monkeypatch.setattr(create_windows, "load_windows_and_labels", _fake_load)

    def _fake_combine(_cfg: Any, _md: pd.DataFrame) -> None:
        called["combine"] += 1

    monkeypatch.setattr(create_windows, "combine_windows_and_labels", _fake_combine)
    monkeypatch.setattr(
        create_windows, "generate_window_report", lambda *_a, **_k: "/fake/report.md"
    )

    # Avoid hydra cwd dependence
    monkeypatch.setattr(
        create_windows.hydra.utils, "get_original_cwd", lambda: str(tmp_path)
    )

    _call_create_windows(cfg)

    assert called["load"] == 1
    assert called["combine"] == 0


def test_create_windows_does_not_resume_if_done_marker_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    Path(cfg.dataset.dataset_directory).mkdir(parents=True, exist_ok=True)

    x_combined = tmp_path / "X_combined.raw"
    y_combined = tmp_path / "y_combined.parquet"
    x_combined.write_bytes(b"dummy")
    y_combined.write_bytes(b"dummy")

    manifest_path = tmp_path / "X_combined.raw.manifest.json"
    done_path = tmp_path / "X_combined.raw.manifest.done"
    manifest_path.write_text(
        '{"status":"complete","config_fingerprint":{}}', encoding="utf-8"
    )
    # NOTE: done marker intentionally NOT created

    monkeypatch.setattr(
        create_windows,
        "generate_paths",
        lambda _cfg: (str(x_combined), str(y_combined)),
    )
    monkeypatch.setattr(
        create_windows,
        "get_manifest_paths",
        lambda _x_path: (Path(manifest_path), Path(done_path)),
    )
    monkeypatch.setattr(
        create_windows.hydra.utils, "get_original_cwd", lambda: str(tmp_path)
    )

    # If no resume, pipeline should proceed to loader/load_labels + batching.
    class _FakeLoader:
        def load_labels(self) -> list[int]:
            return [1, 2]  # total_files = 2

    monkeypatch.setattr(
        create_windows, "get_loader_for_config", lambda _cfg: _FakeLoader()
    )

    # Make batching yield one batch and then stop
    def _fake_get_preprocessed_data(_cfg: Any, _batch_size: int):
        df = pd.DataFrame(
            {create_windows.TIME_OUTPUT_NAME: [0.0, 0.1], "f1": [1.0, 2.0]}
        )
        yield [df], ["id0"]

    monkeypatch.setattr(
        create_windows, "get_preprocessed_data", _fake_get_preprocessed_data
    )

    # Per-batch file paths
    out_dir = tmp_path / "batches"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fake_get_window_file_paths(_cfg: Any, batch_id: int, **_kw: Any):
        return str(out_dir), f"X_{batch_id}.npy", f"y_{batch_id}.parquet"

    monkeypatch.setattr(
        create_windows, "get_window_file_paths", _fake_get_window_file_paths
    )

    # Extraction + saving
    monkeypatch.setattr(
        create_windows,
        "extract_and_label_windows",
        lambda batch_dfs, batch_ids, labels, config: (
            np.zeros((3, 128, 1), np.float32),
            pd.DataFrame({"x": [0, 1, 2]}),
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

    # Combine should be reached in this test
    called = {"combine": 0}
    monkeypatch.setattr(
        create_windows,
        "combine_windows_and_labels",
        lambda _cfg, _md: called.__setitem__("combine", called["combine"] + 1),
    )

    # IMPORTANT: must write X_combined.raw.meta.json so manifest builder can compute feature_hash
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

    monkeypatch.setattr(
        create_windows, "save_feature_metadata", _fake_save_feature_metadata
    )
    monkeypatch.setattr(
        create_windows, "generate_window_report", lambda *_a, **_k: "/fake/report.md"
    )

    _call_create_windows(cfg)

    assert called["combine"] == 1


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_filter_resumable_metadata_keeps_only_valid_and_existing(tmp_path) -> None:
    # create files for batch 0 only
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    y0.write_bytes(b"y")

    x1 = tmp_path / "X_1.npy"  # not created
    y1 = tmp_path / "y_1.parquet"  # not created

    prev_df = _df(
        [
            {
                "batch_id": 0,
                "X_path": str(x0),
                "y_path": str(y0),
                "valid": True,
                "num_windows": 3,
            },
            {
                "batch_id": 1,
                "X_path": str(x1),
                "y_path": str(y1),
                "valid": True,
                "num_windows": 7,
            },
        ]
    )

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert processed == {0}
    assert len(rows) == 1
    assert rows[0]["batch_id"] == 0
    assert rows[0]["X_path"] == str(x0)
    assert rows[0]["y_path"] == str(y0)


@pytest.mark.parametrize("valid_value", [True, "True", "true", 1, "1", "yes", "YES"])
def test_filter_resumable_metadata_valid_parsing_accepts_truthy_strings_and_ints(
    tmp_path, valid_value
) -> None:
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    y0.write_bytes(b"y")

    prev_df = _df(
        [{"batch_id": 0, "X_path": str(x0), "y_path": str(y0), "valid": valid_value}]
    )

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert processed == {0}
    assert len(rows) == 1
    assert rows[0]["batch_id"] == 0


@pytest.mark.parametrize(
    "valid_value", [False, "False", "false", 0, "0", "no", "NO", None, ""]
)
def test_filter_resumable_metadata_valid_parsing_rejects_falsey_values(
    tmp_path, valid_value
) -> None:
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    y0.write_bytes(b"y")

    prev_df = _df(
        [{"batch_id": 0, "X_path": str(x0), "y_path": str(y0), "valid": valid_value}]
    )

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert processed == set()
    assert rows == []


def test_filter_resumable_metadata_drops_if_only_one_of_x_y_exists(tmp_path) -> None:
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    # y0 not created

    prev_df = _df(
        [{"batch_id": 0, "X_path": str(x0), "y_path": str(y0), "valid": True}]
    )

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert processed == set()
    assert rows == []


@pytest.mark.parametrize(
    "drop_col",
    ["batch_id", "X_path", "y_path", "valid"],
)
def test_filter_resumable_metadata_missing_required_columns_ignores_metadata(
    tmp_path, drop_col: str
) -> None:
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    y0.write_bytes(b"y")

    row = {"batch_id": 0, "X_path": str(x0), "y_path": str(y0), "valid": True}
    row.pop(drop_col)

    prev_df = _df([row])

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert rows == []
    assert processed == set()


def test_filter_resumable_metadata_empty_df_returns_empty() -> None:
    prev_df = pd.DataFrame(columns=["batch_id", "X_path", "y_path", "valid"])
    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert rows == []
    assert processed == set()


def test_filter_resumable_metadata_processed_ids_are_ints(tmp_path) -> None:
    x0 = tmp_path / "X_0.npy"
    y0 = tmp_path / "y_0.parquet"
    x0.write_bytes(b"x")
    y0.write_bytes(b"y")

    prev_df = _df(
        [{"batch_id": "0", "X_path": str(x0), "y_path": str(y0), "valid": True}]
    )

    rows, processed = create_windows._filter_resumable_metadata(prev_df)

    assert processed == {0}
    assert isinstance(next(iter(processed)), int)
    assert rows[0]["batch_id"] in (
        "0",
        0,
    )  # record keeps original value, ids set is int
