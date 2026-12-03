"""Tests for gridwaveforms.provenance and the ``producer`` block of window manifests."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import gridwaveforms
from gridwaveforms import provenance
from gridwaveforms.windows.manifest import build_windows_manifest, manifest_matches_config

_HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not _HAS_GIT, reason="git not installed")

PRODUCER_KEYS = {
    "package",
    "package_version",
    "module_file",
    "git_commit",
    "git_commit_short",
    "git_branch",
    "git_dirty",
    "git_diff_sha256",
    "dataset_config_name",
    "dataset_config_path",
    "dataset_config_sha256",
}


def _run_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-q", "-b", "main")
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _run_git(repo, "add", "mod.py")
    _run_git(repo, "commit", "-q", "-m", "init")
    return repo


@needs_git
def test_git_provenance_clean_repo(git_repo: Path) -> None:
    info = provenance.git_provenance(git_repo / "mod.py")
    head = _run_git(git_repo, "rev-parse", "HEAD")
    assert info["commit"] == head
    assert head.startswith(info["commit_short"])
    assert info["branch"] == "main"
    assert info["dirty"] is False
    assert info["diff_sha256"] is None


@needs_git
def test_git_provenance_dirty_repo(git_repo: Path) -> None:
    (git_repo / "mod.py").write_text("x = 2\n", encoding="utf-8")
    info = provenance.git_provenance(git_repo / "mod.py")
    diff = subprocess.run(
        ["git", "-C", str(git_repo), "diff", "HEAD"], check=True, capture_output=True
    ).stdout
    assert info["dirty"] is True
    assert info["diff_sha256"] == hashlib.sha256(diff).hexdigest()


@needs_git
def test_git_provenance_untracked_file_is_not_attributed(git_repo: Path) -> None:
    stray = git_repo / "stray.py"
    stray.write_text("y = 1\n", encoding="utf-8")
    info = provenance.git_provenance(stray)
    assert info["commit"] is None
    assert info["dirty"] is None


@needs_git
def test_git_provenance_detached_head(git_repo: Path) -> None:
    _run_git(git_repo, "checkout", "-q", "--detach")
    info = provenance.git_provenance(git_repo / "mod.py")
    assert info["commit"] is not None
    assert info["branch"] is None


def test_git_provenance_outside_repo(tmp_path: Path) -> None:
    f = tmp_path / "plain.py"
    f.write_text("", encoding="utf-8")
    # tmp_path may itself sit below a work tree on some machines; the file is untracked
    # there either way, so nothing must be attributed to it.
    info = provenance.git_provenance(f)
    assert all(v is None for v in info.values())


def test_git_provenance_without_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_git(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", _no_git)
    info = provenance.git_provenance(tmp_path)
    assert all(v is None for v in info.values())

    block = provenance.producer_block()
    assert set(block) == PRODUCER_KEYS
    assert block["git_commit"] is None and block["git_dirty"] is None
    json.dumps(block)  # serialisable


def test_producer_block_resolves_imported_module_not_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    block = provenance.producer_block()
    assert set(block) == PRODUCER_KEYS
    assert block["package"] == "gridwaveforms"
    assert block["module_file"] == str(Path(gridwaveforms.__file__).resolve())
    expected = provenance.git_provenance(Path(gridwaveforms.__file__).resolve())
    assert block["git_commit"] == expected["commit"]
    # outside a Hydra app no dataset config is known
    assert block["dataset_config_name"] is None
    assert block["dataset_config_sha256"] is None


def test_dataset_config_provenance_from_hydra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hydra.core import hydra_config

    cfg_dir = tmp_path / "config"
    (cfg_dir / "dataset").mkdir(parents=True)
    yaml = cfg_dir / "dataset" / "toy_grid.yaml"
    yaml.write_text("topology: toy\n", encoding="utf-8")

    fake = SimpleNamespace(
        runtime=SimpleNamespace(
            choices={"dataset": "toy_grid"},
            config_sources=[
                {"provider": "hydra", "schema": "pkg", "path": "hydra.conf"},
                {"provider": "main", "schema": "file", "path": str(cfg_dir)},
            ],
        )
    )
    monkeypatch.setattr(hydra_config.HydraConfig, "initialized", staticmethod(lambda: True))
    monkeypatch.setattr(hydra_config.HydraConfig, "get", staticmethod(lambda: fake))

    info = provenance.dataset_config_provenance()
    assert info["name"] == "toy_grid"
    assert info["path"] == str(yaml)
    assert info["sha256"] == hashlib.sha256(yaml.read_bytes()).hexdigest()

    block = provenance.producer_block()
    assert block["dataset_config_name"] == "toy_grid"
    assert block["dataset_config_sha256"] == info["sha256"]


# --- manifest writer -------------------------------------------------------------------


@dataclass
class _WE:
    window_length: float = 0.02
    step_length_seconds: float = 0.005


@dataclass
class _DS:
    topology: str = "toy"


@dataclass
class _Cfg:
    dataset: _DS
    window_extraction: _WE


def _manifest(tmp_path: Path, **kw: Any) -> dict[str, Any]:
    x_path = tmp_path / "X.raw"
    x_path.with_suffix(".raw.meta.json").write_text(
        json.dumps({"feature_names": ["f1"]}), encoding="utf-8"
    )
    return build_windows_manifest(
        config=_Cfg(_DS(), _WE()),
        x_path=str(x_path),
        y_path=str(tmp_path / "y.parquet"),
        feature_names=["f1"],
        n=1,
        l=2,
        f=1,
        **kw,
    )


def test_manifest_contains_producer_block(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert set(manifest["producer"]) == PRODUCER_KEYS
    assert "producer" not in manifest["config_fingerprint"]
    json.dumps(manifest, sort_keys=True)


def test_manifest_producer_does_not_affect_resume(tmp_path: Path) -> None:
    cfg = _Cfg(_DS(), _WE())
    manifest = _manifest(tmp_path)
    assert manifest_matches_config(manifest, config=cfg)
    # a window set written by other code (or before this block existed) still resumes
    manifest["producer"] = {"git_commit": "0" * 40}
    assert manifest_matches_config(manifest, config=cfg)
    del manifest["producer"]
    assert manifest_matches_config(manifest, config=cfg)


def test_manifest_existing_fields_unchanged(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, extra={"view": "double_line"})
    without = {k: v for k, v in manifest.items() if k != "producer"}
    assert set(without) == {
        "status",
        "x_path",
        "y_path",
        "shape",
        "feature_hash",
        "config_fingerprint",
        "view",
    }
