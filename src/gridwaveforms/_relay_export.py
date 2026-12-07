"""Write per-relay observations from an existing global window set.

Run `python -m gridwaveforms.create_local_windows dataset=protect90 +local_view=default`.
Each output row contains one relay's phase voltages and currents. The source
windows keep their original timestamps and labels. Readers should require the
local manifest's .done marker before opening any of the derived files.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

import hydra
import numpy as np
import pandas as pd
from filelock import FileLock

from gridwaveforms.config import MainConfig
from gridwaveforms.timing import ONSET_ANCHORED, resolve_timing, window_mode
from gridwaveforms.contract_check import load_contract
from gridwaveforms.io.feature_meta import load_feature_metadata, profile_name_descriptors, save_feature_metadata
from gridwaveforms.local_view import (
    DEFAULT_CHANNEL_ORDER,
    build_local_view_layout,
    convert_block_to_local,
    expand_labels_to_local,
    local_channels_descriptor,
    source_label_renames,
)
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.provenance import producer_block
from gridwaveforms.windows.manifest import get_manifest_paths, load_manifest, mark_done_atomic, write_manifest_atomic
from gridwaveforms.windows_helper import generate_paths, open_raw_memmap

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Config access (defensive: local_view group may not exist)
# --------------------------------------------------------------------------- #
def _get_local_view_cfg(config: MainConfig) -> Dict[str, Any]:
    if window_mode(config) == ONSET_ANCHORED:
        raise ValueError("For onset_anchored windows, use open_windows(...).relay(...) instead of relay export.")
    lv = getattr(config, "local_view", None)
    enabled = True
    channel_order = tuple(DEFAULT_CHANNEL_ORDER)
    expected_num_relays = 8
    chunk_size = 4096
    if lv is not None:
        enabled = bool(getattr(lv, "enabled", enabled))
        channel_order = tuple(getattr(lv, "channel_order", channel_order))
        count = getattr(lv, "expected_num_relays", expected_num_relays)
        expected_num_relays = int(count) if count is not None else None
        chunk_size = int(getattr(lv, "chunk_size", chunk_size))
    return {
        "enabled": enabled,
        "channel_order": channel_order,
        "expected_num_relays": expected_num_relays,
        "chunk_size": chunk_size,
    }


def _paths(x_global: str, y_global: str, directory: Path) -> Dict[str, str]:
    stem = Path(x_global).stem
    manifest = directory / (stem.replace("X_", "local_view_manifest_", 1) + ".json")
    return {
        "x_global": x_global,
        "y_global": y_global,
        "x_local": str(directory / (stem + "_local.raw")),
        "y_local": str(directory / (Path(y_global).stem + "_local.parquet")),
        "manifest": str(manifest),
        "done": str(manifest) + ".done",
    }


def _configured_output_dir(config: MainConfig) -> str | None:
    return getattr(getattr(config, "local_view", None), "output_dir", None)


def export_local_paths(config: MainConfig, *, output_dir: str | Path | None = None) -> Dict[str, str]:
    """Resolve public export paths without creating or altering the source partition."""
    x, y = generate_paths(config, create_directory=False)
    source = Path(x).absolute()
    partition = source.parent
    destination = output_dir if output_dir is not None else _configured_output_dir(config)
    if destination is None:
        destination = partition.with_name(partition.name + "-relays") / source.stem.removeprefix("X_")
    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    if destination.resolve().is_relative_to(partition.resolve()):
        raise ValueError("Relay export directory must be outside the source partition.")
    return _paths(str(source), str(Path(y).absolute()), destination)


def generate_local_paths(config: MainConfig) -> Dict[str, str]:
    """Return historical in-place paths unless an export directory was supplied."""
    if _configured_output_dir(config) is not None:
        return export_local_paths(config)
    x, y = generate_paths(config)
    return _paths(x, y, Path(x).parent)


def _tmp(path: str) -> str:
    return path + ".tmp"


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def create_local_windows(config: MainConfig) -> Dict[str, Any]:
    if _configured_output_dir(config) is not None:
        return export_local_windows(config)
    lv = _get_local_view_cfg(config)
    if not lv["enabled"]:
        logger.info("local_view.enabled is false; not writing local-view windows.")
        return {}
    paths = generate_local_paths(config)
    # A competing writer must not invalidate the current writer's completion
    # marker or share its temporary files. The OS releases the lock after a crash.
    with FileLock(paths["manifest"] + ".lock", timeout=0):
        Path(paths["done"]).unlink(missing_ok=True)
        return _write_local_windows(config, lv, paths)


def export_local_windows(config: MainConfig, *, output_dir: str | Path | None = None) -> Dict[str, Any]:
    """Publish a validated relay export in a new directory outside the global partition."""
    lv = _get_local_view_cfg(config)
    if not lv["enabled"]:
        return {}
    published = export_local_paths(config, output_dir=output_dir)
    destination = Path(published["manifest"]).parent
    if os.path.lexists(destination):
        raise FileExistsError(f"Relay export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".relay-export-", dir=destination.parent) as workspace:
        stage = Path(workspace) / "partition"
        staged = _paths(published["x_global"], published["y_global"], stage)
        manifest = _write_local_windows(config, lv, staged, published_paths=published)
        # Windows rename never replaces an existing destination. POSIX rename
        # can replace an empty directory: reserve the name exclusively first.
        if os.name != "nt":
            destination.mkdir(mode=0o700)
        try:
            stage.rename(destination)
        except OSError:
            if os.name != "nt":
                destination.rmdir()
            raise
    logger.info("Published relay manifest: %s", published["manifest"])
    return manifest


def _write_local_windows(
    config: MainConfig, lv: Dict[str, Any], paths: Dict[str, str],
    published_paths: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    source_manifest_path, source_done = get_manifest_paths(paths["x_global"])
    source_manifest = {}
    if source_manifest_path.exists() or source_done.exists():
        if not source_manifest_path.is_file() or not source_done.is_file():
            raise ValueError("Source global window set is incomplete.")
        source_manifest = load_manifest(source_manifest_path)
        if source_manifest.get("status") != "complete":
            raise ValueError("Source global window manifest is incomplete.")

    # ---- Load global outputs -------------------------------------------------
    y_global = pd.read_parquet(paths["y_global"])
    y_global.reset_index(drop=True, inplace=True)
    n_windows = len(y_global)
    if n_windows == 0:
        raise ValueError("Global labels parquet has zero rows.")

    resolved = resolve_timing(config)
    window_length_s = resolved.label_seconds
    fs = resolved.sampling_frequency_hz
    step_length_s = resolved.step_request if resolved.legacy else resolved.step_seconds
    fingerprint = source_manifest.get("config_fingerprint", {})
    timing = {
        "window_length": window_length_s,
        "step_length_seconds": step_length_s,
        "sampling_frequency": fs,
    }
    for field, value in timing.items():
        parent_value = fingerprint.get(field)
        if parent_value is not None and float(parent_value) != value:
            raise ValueError(f"Configured {field}={value} disagrees with source manifest {parent_value}.")
    l_window = resolved.window_samples

    x_global = open_raw_memmap(paths["x_global"], N=n_windows, L=l_window, mode="r")
    logger.info("Loaded global X shape: %s", (x_global.shape))
    logger.info("Loaded global y shape: %s", (y_global.shape,))

    meta = load_feature_metadata(paths["x_global"])
    source_timing = meta.get("timing")
    if source_timing is not None and source_timing != resolved.metadata():
        raise ValueError("Configured timing disagrees with source timing metadata.")
    if "timing" in fingerprint and fingerprint["timing"] != source_timing:
        raise ValueError("Source timing metadata disagrees with the manifest fingerprint.")
    if not resolved.legacy and source_timing is None:
        raise ValueError("Cycle-based relay export requires timing metadata from the source.")
    if meta.get("dtype") != "float32" or meta.get("shape") != list(x_global.shape):
        raise ValueError("Global metadata dtype or shape disagrees with the configured windows.")
    feature_names: List[str] = meta["feature_names"]
    if len(feature_names) != x_global.shape[2]:
        raise ValueError(
            f"feature_names length {len(feature_names)} != global F "
            f"{x_global.shape[2]}."
        )

    # An undeclared profile is inferred only for a known topology when every
    # name follows its grammar, matching the Core validator. Unmanifested
    # historical inputs can supply both the layout and units through names.
    profile = None
    if source_manifest:
        profile = fingerprint.get("profile")
        if profile_name_descriptors(feature_names, fingerprint, load_contract()) is None:
            profile = "Core"
            if meta.get("channels") is None:
                raise ValueError("Core relay inputs require structured channel descriptors.")

    # ---- Build layout (parse + validate relays/channels) --------------------
    layout = build_local_view_layout(
        feature_names=feature_names,
        channel_order=lv["channel_order"],
        expected_num_relays=lv["expected_num_relays"],
        channels=meta.get("channels"),
        profile=profile,
    )
    r = layout.n_relays
    c = layout.channels_per_local
    n_local = n_windows * r

    logger.info(
        "Converting %d global windows -> %d local samples (R=%d, C=%d).",
        n_windows,
        n_local,
        r,
        c,
    )

    # ---- Write local X as a chunked memmap ----------------------------------
    os.makedirs(os.path.dirname(paths["x_local"]), exist_ok=True)
    x_tmp = _tmp(paths["x_local"])
    x_local = np.memmap(x_tmp, dtype=np.float32, mode="w+", shape=(n_local, l_window, c))

    chunk = max(1, int(lv["chunk_size"]))
    for a in range(0, n_windows, chunk):
        b = min(a + chunk, n_windows)
        block = np.asarray(x_global[a:b])  # (g, L, F) into RAM
        local_block = convert_block_to_local(block, layout)  # (g*R, L, C)
        x_local[a * r : b * r] = local_block
    x_local.flush()
    del x_local
    os.replace(x_tmp, paths["x_local"])
    logger.info("Saved local X shape: %s -> %s", (n_local, l_window, c), paths["x_local"])

    # Local feature meta (F == C), so downstream open_raw_memmap can infer shape.
    save_feature_metadata(
        path=x_tmp,
        shape=(n_local, l_window, c),
        dtype="float32",
        feature_names=list(layout.channel_order),
        channels=local_channels_descriptor(layout.channel_order),
        timing=source_timing,
        feature_groups={
            "voltages": [i for i, k in enumerate(layout.channel_order) if k.startswith("vol")],
            "currents": [i for i, k in enumerate(layout.channel_order) if k.startswith("cur")],
        },
        extra={
            "view": "local",
            "topology": config.dataset.topology,
            "n_relays": r,
            "window_length": window_length_s,
            "step_length_seconds": step_length_s,
        },
    )

    os.replace(x_tmp + ".meta.json", paths["x_local"] + ".meta.json")

    # ---- Expand + save labels -----------------------------------------------
    y_local = expand_labels_to_local(
        y_global=y_global,
        layout=layout,
        window_length_seconds=window_length_s,
    )
    y_local.to_parquet(_tmp(paths["y_local"]), index=False)
    os.replace(_tmp(paths["y_local"]), paths["y_local"])
    logger.info("Saved local y shape: %s -> %s", y_local.shape, paths["y_local"])

    # ---- Manifest ------------------------------------------------------------
    published = paths if published_paths is None else published_paths
    manifest = {
        "source_global_X_path": paths["x_global"],
        "source_global_y_path": paths["y_global"],
        "output_local_X_path": published["x_local"],
        "output_local_y_path": published["y_local"],
        "num_global_windows": int(n_windows),
        "num_relays": int(r),
        "num_local_samples": int(n_local),
        "channels_per_local": int(c),
        "window_timesteps": int(l_window),
        "local_channel_order": list(layout.channel_order),
        "relay_ids": [g.relay_id for g in layout.relay_groups],
        "relay_bus_ids": [g.bus_id for g in layout.relay_groups],
        "relay_line_ids": [g.line_id for g in layout.relay_groups],
        "gather_index": layout.gather_index.tolist(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "topology": config.dataset.topology,
        "window_length": window_length_s,
        "step_length": step_length_s,
        "sampling_frequency": fs,
    }
    manifest["producer"] = producer_block()
    if source_timing is not None:
        manifest["timing"] = source_timing
    renamed = source_label_renames(y_global.columns)
    if renamed:
        manifest["source_label_renames"] = renamed
    if "parent_episode_columns" in source_manifest:
        manifest["parent_episode_columns"] = [
            renamed.get(key, key) for key in source_manifest["parent_episode_columns"]
        ]
    write_manifest_atomic(Path(paths["manifest"]), manifest)
    logger.info("Wrote manifest -> %s", paths["manifest"])

    # ---- Post-write validation, then mark complete --------------------------
    validate_local_outputs(paths, expected_num_relays=r, l_window=l_window, channels=c)
    mark_done_atomic(Path(paths["done"]))
    logger.info("Marked complete -> %s", paths["done"])

    return manifest


# --------------------------------------------------------------------------- #
# Validation (also usable standalone)
# --------------------------------------------------------------------------- #
def validate_local_outputs(
    paths: Dict[str, str],
    expected_num_relays: int,
    l_window: int,
    channels: int,
) -> None:
    """Re-open the written files and assert the invariants from the spec."""
    y_local = pd.read_parquet(paths["y_local"])
    n_local = len(y_local)

    x_local = open_raw_memmap(paths["x_local"], N=n_local, L=l_window, mode="r")

    y_global = pd.read_parquet(paths["y_global"])
    n_global = len(y_global)

    checks: List[str] = []

    def _check(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        checks.append(f"[{status}] {name} {detail}".rstrip())
        if not ok:
            raise AssertionError(f"Local-view validation failed: {name} {detail}")

    _check("len(y_local) == X_local.shape[0]", n_local == x_local.shape[0],
           f"({n_local} vs {x_local.shape[0]})")
    _check(
        "X_local.shape[0] == X_global.shape[0] * R",
        n_local == n_global * expected_num_relays,
        f"({n_local} vs {n_global}*{expected_num_relays})",
    )
    _check("X_local.shape[1] == window_timesteps", x_local.shape[1] == l_window,
           f"({x_local.shape[1]} vs {l_window})")
    _check("X_local.shape[2] == channels", x_local.shape[2] == channels,
           f"({x_local.shape[2]} vs {channels})")

    counts = y_local["relay_id"].value_counts()
    _check("each relay_id appears the same number of times",
           int(counts.nunique()) == 1,
           f"(counts={counts.to_dict()})")
    _check("number of distinct relays matches expected",
           int(counts.shape[0]) == expected_num_relays,
           f"({counts.shape[0]} vs {expected_num_relays})")

    for line in checks:
        logger.info("validate: %s", line)


@hydra.main(version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml")
def main(config: MainConfig) -> None:
    create_local_windows(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
