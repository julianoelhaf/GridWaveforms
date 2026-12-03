# tests/test_manifest.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from gridwaveforms.windows.manifest import (
    build_windows_manifest,
    get_manifest_paths,
    load_manifest,
    manifest_matches_config,
    mark_done_atomic,
    write_manifest_atomic,
)


@dataclass
class _WindowExtractionCfg:
    window_length: float
    step_length_seconds: float
    windows_local_dir: str = "windows_local"


@dataclass
class _DatasetCfg:
    topology: str
    dataset_directory: str = "/tmp/dataset"
    data_directory: str = "data"


@dataclass
class _Cfg:
    dataset: _DatasetCfg
    window_extraction: _WindowExtractionCfg


@pytest.fixture()
def cfg() -> Any:
    return _Cfg(
        dataset=_DatasetCfg(topology="hv_double_line_90kv"),
        window_extraction=_WindowExtractionCfg(
            window_length=0.02, step_length_seconds=0.005
        ),
    )


def _write_feature_meta(x_path: str, *, feature_names: list[str]) -> Path:
    x = Path(x_path)
    meta_path = x.with_suffix(x.suffix + ".meta.json")
    meta = {
        "feature_names": feature_names,
        "shape": [1, 128, len(feature_names)],
        "dtype": "float32",
        "feature_groups": {},
        "extra": {},
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta_path


@pytest.mark.parametrize("x_name", ["X_test.raw", "X_test.bin", "X_test.raw.gz"])
def test_get_manifest_paths_suffix_rules(tmp_path: Path, x_name: str) -> None:
    x_path = str(tmp_path / x_name)
    manifest_path, done_path = get_manifest_paths(x_path)

    assert manifest_path.parent == tmp_path
    assert done_path.parent == tmp_path
    assert manifest_path.name == f"{x_name}.manifest.json"
    assert done_path.name == f"{x_name}.manifest.done"


def test_build_windows_manifest_requires_feature_meta(cfg: Any, tmp_path: Path) -> None:
    x_path = str(tmp_path / "X.raw")
    y_path = str(tmp_path / "y.parquet")

    with pytest.raises(FileNotFoundError):
        _ = build_windows_manifest(
            config=cfg,
            x_path=x_path,
            y_path=y_path,
            feature_names=["f1", "f2"],
            n=10,
            l=128,
            f=2,
        )


def test_build_windows_manifest_contains_required_keys(
    cfg: Any, tmp_path: Path
) -> None:
    x_path = str(tmp_path / "X.raw")
    y_path = str(tmp_path / "y.parquet")
    _write_feature_meta(x_path, feature_names=["f1", "f2"])

    manifest = build_windows_manifest(
        config=cfg,
        x_path=x_path,
        y_path=y_path,
        feature_names=["f1", "f2"],
        n=10,
        l=128,
        f=2,
    )

    # REQUIRED keys (match current implementation)
    assert manifest["status"] == "complete"
    assert manifest["x_path"] == x_path
    assert manifest["y_path"] == y_path
    assert manifest["shape"] == {"n": 10, "l": 128, "f": 2}

    assert "config_fingerprint" in manifest
    fp = manifest["config_fingerprint"]
    assert fp["topology"] == cfg.dataset.topology
    assert fp["window_length"] == cfg.window_extraction.window_length
    assert fp["step_length_seconds"] == cfg.window_extraction.step_length_seconds

    assert "feature_hash" in manifest
    assert isinstance(manifest["feature_hash"], str)
    assert len(manifest["feature_hash"]) >= 32  # sha256 hex is 64


def test_write_and_load_manifest_roundtrip(cfg: Any, tmp_path: Path) -> None:
    x_path = str(tmp_path / "X_test.raw")
    y_path = str(tmp_path / "y_test.parquet")
    _write_feature_meta(x_path, feature_names=["f1", "f2", "f3"])

    manifest = build_windows_manifest(
        config=cfg,
        x_path=x_path,
        y_path=y_path,
        feature_names=["f1", "f2", "f3"],
        n=10,
        l=128,
        f=3,
    )

    manifest_path, done_path = get_manifest_paths(x_path)
    assert not manifest_path.exists()
    assert not done_path.exists()

    write_manifest_atomic(manifest_path, manifest)
    assert manifest_path.exists()
    assert not manifest_path.with_suffix(manifest_path.suffix + ".tmp").exists()

    loaded = load_manifest(manifest_path)
    assert loaded == manifest


def test_load_manifest_raises_on_invalid_json(tmp_path: Path) -> None:
    p = tmp_path / "bad.manifest.json"
    p.write_text("{not-json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _ = load_manifest(p)


def test_mark_done_atomic(tmp_path: Path) -> None:
    x_path = str(tmp_path / "X_test.raw")
    _, done_path = get_manifest_paths(x_path)

    mark_done_atomic(done_path)
    assert done_path.exists()
    assert done_path.read_text(encoding="utf-8").strip() == "ok"
    assert not done_path.with_suffix(done_path.suffix + ".tmp").exists()


def test_manifest_matches_config_true(cfg: Any, tmp_path: Path) -> None:
    x_path = str(tmp_path / "X.raw")
    y_path = str(tmp_path / "y.parquet")
    _write_feature_meta(x_path, feature_names=["a", "b"])

    manifest = build_windows_manifest(
        config=cfg,
        x_path=x_path,
        y_path=y_path,
        feature_names=["a", "b"],
        n=5,
        l=128,
        f=2,
    )

    assert manifest_matches_config(manifest, config=cfg) is True


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"topology": "mv_hybrid_22kv"},
        {"window_length": 0.03},
        {"step_length_seconds": 0.01},
    ],
)
def test_manifest_matches_config_false_on_fingerprint_change(
    tmp_path: Path, cfg_kwargs: dict
) -> None:
    cfg_ref = _Cfg(
        dataset=_DatasetCfg(topology="hv_double_line_90kv"),
        window_extraction=_WindowExtractionCfg(
            window_length=0.02, step_length_seconds=0.005
        ),
    )
    cfg_other = _Cfg(
        dataset=_DatasetCfg(
            topology=cfg_kwargs.get("topology", cfg_ref.dataset.topology)
        ),
        window_extraction=_WindowExtractionCfg(
            window_length=cfg_kwargs.get(
                "window_length", cfg_ref.window_extraction.window_length
            ),
            step_length_seconds=cfg_kwargs.get(
                "step_length_seconds", cfg_ref.window_extraction.step_length_seconds
            ),
        ),
    )

    x_path = str(tmp_path / "X.raw")
    y_path = str(tmp_path / "y.parquet")
    _write_feature_meta(x_path, feature_names=["a", "b"])

    manifest = build_windows_manifest(
        config=cfg_ref,
        x_path=x_path,
        y_path=y_path,
        feature_names=["a", "b"],
        n=5,
        l=128,
        f=2,
    )

    assert manifest_matches_config(manifest, config=cfg_other) is False


def test_feature_hash_changes_when_meta_changes(cfg: Any, tmp_path: Path) -> None:
    x_path = str(tmp_path / "X.raw")
    y_path = str(tmp_path / "y.parquet")

    _write_feature_meta(x_path, feature_names=["a", "b", "c"])
    m1 = build_windows_manifest(
        config=cfg,
        x_path=x_path,
        y_path=y_path,
        feature_names=["a", "b", "c"],
        n=1,
        l=128,
        f=3,
    )

    # overwrite meta with different features
    _write_feature_meta(x_path, feature_names=["a", "b", "c", "d"])
    m2 = build_windows_manifest(
        config=cfg,
        x_path=x_path,
        y_path=y_path,
        feature_names=["a", "b", "c", "d"],
        n=1,
        l=128,
        f=4,
    )

    assert m1["feature_hash"] != m2["feature_hash"]
