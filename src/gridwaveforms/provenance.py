"""Record which code (and which dataset config) produced an artifact.

``producer_block()`` returns a JSON-serialisable dict that the window writers store as
the ``producer`` block of every window manifest. It is informational only: it is not
part of ``config_fingerprint``, so resume decisions never depend on it.

Every probe is best-effort. Without git, outside a repository, or without Hydra the
corresponding fields are ``None``; collecting provenance never raises.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Optional

_GIT_TIMEOUT_S = 20


def _sha256_file(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git(repo: Path, *args: str) -> Optional[bytes]:
    """stdout of ``git -C repo <args>``, or None on any failure (no git, not a repo, ...)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_provenance(path: Path) -> dict[str, Any]:
    """Git state of the repository that contains ``path`` (a file or directory).

    Keys: ``commit``, ``commit_short``, ``branch`` (None when detached), ``dirty``
    (tracked changes vs. HEAD) and ``diff_sha256`` (sha256 of ``git diff HEAD``, only when
    dirty). All values are None when ``path`` is not inside a git work tree or git is
    unavailable.
    """
    out: dict[str, Any] = {
        "commit": None,
        "commit_short": None,
        "branch": None,
        "dirty": None,
        "diff_sha256": None,
    }
    path = Path(path)
    repo = path if path.is_dir() else path.parent
    top = _git(repo, "rev-parse", "--show-toplevel")
    if top is None:
        return out
    # The file must be tracked by that repository; otherwise (e.g. an installed copy that
    # merely sits below some unrelated work tree) its HEAD says nothing about this code.
    if path.is_file() and _git(repo, "ls-files", "--error-unmatch", path.name) is None:
        return out

    commit = _git(repo, "rev-parse", "HEAD")
    if commit is None:
        return out
    out["commit"] = commit.decode().strip()
    short = _git(repo, "rev-parse", "--short", "HEAD")
    out["commit_short"] = short.decode().strip() if short is not None else None
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if branch is not None:
        name = branch.decode().strip()
        out["branch"] = None if name == "HEAD" else name

    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if status is not None:
        out["dirty"] = bool(status.strip())
        if out["dirty"]:
            diff = _git(repo, "diff", "HEAD")
            if diff is not None:
                out["diff_sha256"] = hashlib.sha256(diff).hexdigest()
    return out


def _package_version() -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python < 3.8
        return None
    try:
        return version("gridwaveforms")
    except PackageNotFoundError:
        return None


def dataset_config_provenance(
    config_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Name and sha256 of the Hydra ``dataset`` config group choice.

    Read from the running Hydra app (``HydraConfig.runtime.choices['dataset']``); the file
    is looked up in Hydra's file config sources, falling back to ``config_dir`` (default:
    the repository ``config/`` directory next to ``src/``). Outside Hydra both are None.
    """
    out: dict[str, Any] = {"name": None, "path": None, "sha256": None}
    candidates: list[Path] = []
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            hcfg = HydraConfig.get()
            name = hcfg.runtime.choices.get("dataset")
            out["name"] = str(name) if name is not None else None
            for src in hcfg.runtime.config_sources:
                if str(src.get("schema", "")) == "file" and src.get("path"):
                    candidates.append(Path(str(src["path"])))
    except Exception:  # noqa: BLE001 - provenance must never break windowing
        pass

    if out["name"] is None:
        return out

    if config_dir is not None:
        candidates.append(Path(config_dir))
    candidates.append(Path(__file__).resolve().parent / "conf")
    for base in candidates:
        cand = base / "dataset" / f"{out['name']}.yaml"
        if cand.is_file():
            out["path"] = str(cand)
            out["sha256"] = _sha256_file(cand)
            break
    return out


def producer_block() -> dict[str, Any]:
    """Provenance of the code actually imported (``gridwaveforms.__file__``), not the cwd."""
    try:
        import gridwaveforms

        module_file = Path(gridwaveforms.__file__).resolve()
    except Exception:  # noqa: BLE001
        module_file = Path(__file__).resolve().parent / "__init__.py"

    try:
        git = git_provenance(module_file)
    except Exception:  # noqa: BLE001
        git = {}
    try:
        dataset = dataset_config_provenance()
    except Exception:  # noqa: BLE001
        dataset = {"name": None, "path": None, "sha256": None}

    return {
        "package": "gridwaveforms",
        "package_version": _package_version(),
        "module_file": str(module_file),
        "git_commit": git.get("commit"),
        "git_commit_short": git.get("commit_short"),
        "git_branch": git.get("branch"),
        "git_dirty": git.get("dirty"),
        "git_diff_sha256": git.get("diff_sha256"),
        "dataset_config_name": dataset.get("name"),
        "dataset_config_path": dataset.get("path"),
        "dataset_config_sha256": dataset.get("sha256"),
    }
