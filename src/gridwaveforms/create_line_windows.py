# src/gridwaveforms/create_line_windows.py
"""
Windowing for the multi_grid **double-ended line view** (12 channels/sample).

Consumes the per-result line pickles produced by
:mod:`gridwaveforms.preprocessing_sim_data_multigrid` and produces one contract-conformant
windowed partition (``X_*.raw`` + ``.meta.json`` + ``.manifest.json`` + ``y_*.parquet``).

Per line-episode:
  * ``X`` is ``(n_i, L, 12)`` — the two end-cubicles of the line, generic channel order
    :data:`GENERIC_LINE_CHANNELS`.
  * labels reuse the standard window labeler (``extract_windows_from_dataframe``). Fault
    presence is **per line**: a line is labeled with the event only when it is the event's
    target line; every other line of the same simulation is labeled ``no_event`` (clean).
  * extra label columns pin the identity that the fixed 12-channel layout deliberately drops:
    ``graph_id``, ``grid_graph``, ``result_id``, ``line_id``, ``bus_a``, ``bus_b``,
    ``is_target_line``.

``sample_id`` identifies an individual line view via ``result_id * LINE_STRIDE + line_ordinal``.
Within one source dataset, keep every line and window with the same ``(graph_id, result_id)``
together when splitting by simulation. Use the dataset's published split when available.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from time import time
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
from tqdm import tqdm

from gridwaveforms.config import MainConfig
from gridwaveforms.timing import ONSET_ANCHORED, resolve_timing
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.preprocessing_sim_data_multigrid import (
    GENERIC_LINE_CHANNELS,
    split_line_columns,
)
from gridwaveforms.schemas.enums import EventFamily
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.create_windows import extract_windows_from_dataframe
from gridwaveforms.windows_helper import (
    build_feature_groups,
    combine_windows_and_labels,
    create_episode_labels,
    generate_paths,
    get_preprocessed_data,
    get_window_file_paths,
    save_windows_and_labels,
)
from gridwaveforms.window_report import generate_window_report
from gridwaveforms.windows.manifest import (
    build_windows_manifest,
    get_manifest_paths,
    mark_done_atomic,
    write_manifest_atomic,
)

logger = get_logger(__name__)

# High multiplier so (result_id, line_ordinal) maps to a unique int64 episode id.
# Template20kV grids have ~25-30 lines; 10000 leaves ample headroom.
LINE_STRIDE = 10_000

_TARGET_UNDERSCORE = re.compile(r"MainLn_(\d+)_(\d+)_(\d+)")
_TARGET_DASH = re.compile(r"MainLn_?(\d+)-(\d+)([A-Za-z]?)")

FEATURE_GROUP_PATTERNS = {
    "voltages": ["Usec"],
    "currents": ["Isec"],
    "end_a": ["EndA"],
    "end_b": ["EndB"],
}


# ------------------------------------------------------------------ #
# Labels
# ------------------------------------------------------------------ #

def _find_labels_file(config: MainConfig) -> str:
    """Locate the settings/labels CSV for this dataset (settings_clean.csv | settings.csv | settings*.csv)."""
    import glob as _glob

    raw_foldername = config.dataset.raw_foldername
    names = [config.dataset.labels_filename, "settings_clean.csv", "settings.csv"]
    roots = [
        os.path.join(config.dataset.preprocessed_directory, raw_foldername),
        os.path.join(config.dataset.raw_directory, raw_foldername, config.dataset.labels_foldername),
        os.path.join(config.dataset.raw_directory, raw_foldername),
        os.path.join(config.dataset.tmp_data_directory, raw_foldername, config.dataset.labels_foldername),
    ]
    for root in roots:
        for name in names:
            cand = os.path.join(root, name)
            if os.path.isfile(cand):
                return cand
    # Fallback: any settings*.csv in the labels roots (warn if the name is unexpected).
    for root in roots:
        hits = sorted(_glob.glob(os.path.join(root, "settings*.csv")))
        if hits:
            if len(hits) > 1:
                logger.warning("Multiple settings files in %s; using %s", root, hits[0])
            logger.warning("Using labels file by glob fallback: %s", hits[0])
            return hits[0]
    raise FileNotFoundError(
        f"Labels file not found for {raw_foldername}. Looked for {names} (and settings*.csv) in {roots}."
    )


def load_labels_indexed(config: MainConfig) -> pd.DataFrame:
    """Load the labels CSV indexed by integer result id (general/sim_idx or result_file_path)."""
    path = _find_labels_file(config)
    df = pd.read_csv(path)
    logger.info("Loaded labels: %s (%d rows, %d cols)", path, len(df), df.shape[1])

    if "general/sim_idx" in df.columns:
        idx = pd.to_numeric(df["general/sim_idx"], errors="coerce")
    elif "general/result_file_path" in df.columns:
        idx = (
            df["general/result_file_path"]
            .astype(str)
            .str.extract(r"result(\d+)\.csv", expand=False)
            .astype("float")
        )
    else:
        raise KeyError(
            "Labels file has neither 'general/sim_idx' nor 'general/result_file_path'; "
            f"columns: {list(df.columns)[:12]}"
        )
    df = df.assign(_result_id=idx).dropna(subset=["_result_id"])
    df["_result_id"] = df["_result_id"].astype(int)
    return df.set_index("_result_id", drop=True)


def _graph_id(row: pd.Series, config: MainConfig) -> Tuple[str, str]:
    """(graph_id, raw grid_graph). graph_id is namespaced by the grid family (raw_foldername)."""
    value = row.get("general/grid_graph", "")
    # A missing grid_graph read from CSV is NaN, and str(NaN) == "nan" is truthy.
    raw = "" if pd.isna(value) else str(value).strip()
    stem = Path(raw).stem if raw else "unknown"
    return f"{config.dataset.raw_foldername}__{stem}", raw


def _target_line_id(row: pd.Series) -> Optional[str]:
    """Normalize events/event_target (a line) to the 'min-max-circuit' line_id, else None."""
    tgt = str(row.get("events/event_target", "")).strip()
    if not tgt or tgt.lower() in {"nan", "none"}:
        return None
    m = _TARGET_UNDERSCORE.search(tgt)
    if m:
        a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{min(a, b)}-{max(a, b)}-{c}"
    m = _TARGET_DASH.search(tgt)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        circ = m.group(3)
        # dash form has no numeric circuit; default to 0 (matches single-circuit grids)
        return f"{min(a, b)}-{max(a, b)}-0" if not circ else f"{min(a, b)}-{max(a, b)}-{ord(circ.lower()) - 97}"
    logger.debug("Could not parse event_target=%r into a line id.", tgt)
    return None


def _line_label_row(base_row: pd.Series, is_target: bool) -> pd.Series:
    """Label row for one line-episode: keep the event only on the target line, else no_event."""
    if is_target:
        return base_row
    row = base_row.copy()
    row["events/event_type"] = "no_event"
    return row


# ------------------------------------------------------------------ #
# Per-result -> per-line episodes
# ------------------------------------------------------------------ #

def _line_key_parts(line_id: str) -> Tuple[int, int, int]:
    a, b, c = line_id.split("-")
    return int(a), int(b), int(c)


def extract_result_line_windows(
    result_df: pd.DataFrame,
    result_id: int,
    labels_row: pd.Series,
    config: MainConfig,
    skipped: Optional[List[str]] = None,
) -> Tuple[List[np.ndarray], List[pd.DataFrame]]:
    """
    Window every line of one simulation result; return per-line (X, y) with identity columns.

    A busbar fault (``MainBus<n>``) lies on no line, so every line is labelled fault-free.
    Any other fault target that is not a line of this recording raises ``ValueError``,
    because the fault would silently disappear. Lines that fail are appended to
    ``skipped`` as ``"<result_id>:<line_id>"``.
    """
    by_line = split_line_columns(result_df)
    graph_id, grid_graph = _graph_id(labels_row, config)
    target_line = _target_line_id(labels_row)
    on_busbar = str(labels_row.get("events/event_target")).strip().startswith("MainBus")
    if target_line not in by_line and not on_busbar:
        event = create_episode_labels(label_row=labels_row, sample_id=result_id, config=config)
        if event.event_family == EventFamily.FAULT:
            raise ValueError(
                f"Fault target {labels_row.get('events/event_target')!r} of result_id={result_id} "
                f"matches none of the recorded lines {sorted(by_line)}."
            )

    xs: List[np.ndarray] = []
    ys: List[pd.DataFrame] = []
    for ordinal, line_id in enumerate(sorted(by_line, key=_line_key_parts)):
        cols = by_line[line_id]
        # rename this line's 12 columns to the generic (position-only) layout
        rename = {c: c.split("__", 1)[1] for c in cols}
        line_df = result_df[[TIME_OUTPUT_NAME, *cols]].rename(columns=rename)
        line_df = line_df[[TIME_OUTPUT_NAME, *GENERIC_LINE_CHANNELS]]

        is_target = target_line is not None and line_id == target_line
        episode_id = result_id * LINE_STRIDE + ordinal
        bus_a, bus_b, _circuit = _line_key_parts(line_id)

        try:
            x_i, y_i = extract_windows_from_dataframe(
                dataframe=line_df,
                labels_series=_line_label_row(labels_row, is_target),
                sample_id=episode_id,
                config=config,
            )
        except (KeyError, ValueError):
            logger.exception(
                "Windowing failed for result_id=%s line_id=%s (is_target=%s); skipping.",
                result_id, line_id, is_target,
            )
            if skipped is not None:
                skipped.append(f"{result_id}:{line_id}")
            continue
        if x_i.size == 0 or y_i.empty:
            continue

        y_i = y_i.copy()
        y_i["graph_id"] = graph_id
        y_i["grid_graph"] = grid_graph
        y_i["result_id"] = int(result_id)
        y_i["line_id"] = line_id
        y_i["bus_a"] = int(bus_a)
        y_i["bus_b"] = int(bus_b)
        y_i["is_target_line"] = np.int8(1 if is_target else 0)

        xs.append(x_i.astype(np.float32, copy=False))
        ys.append(y_i)

    return xs, ys


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

@hydra.main(version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml")
def create_line_windows(config: MainConfig) -> None:
    start = time()
    if config.dataset.sampling_frequency <= 0 or config.dataset.duration <= 0:
        raise ValueError("dataset.sampling_frequency and dataset.duration must be > 0.")

    timing = resolve_timing(config)
    if timing.mode == ONSET_ANCHORED:
        raise ValueError("Use create_windows to extract onset_anchored windows.")
    X_path, y_path = generate_paths(config)
    manifest_path, done_path = get_manifest_paths(X_path)
    metadata_dir = os.path.dirname(X_path)
    os.makedirs(metadata_dir, exist_ok=True)

    labels = load_labels_indexed(config)

    metadata_rows: List[dict] = []
    n_episodes = 0
    skipped_results: List[int] = []
    skipped_lines: List[str] = []

    for batch_id, (batch_dfs, batch_result_ids) in enumerate(
        get_preprocessed_data(config, config.batch_size)
    ):
        batch_x: List[np.ndarray] = []
        batch_y: List[pd.DataFrame] = []

        for result_df, result_id in zip(batch_dfs, batch_result_ids):
            if result_df is None or result_df.empty:
                skipped_results.append(int(result_id))
                continue
            if result_id not in labels.index:
                skipped_results.append(int(result_id))
                logger.warning("No label row for result_id=%s; skipping.", result_id)
                continue
            labels_row = labels.loc[result_id]
            if isinstance(labels_row, pd.DataFrame):
                labels_row = labels_row.iloc[0]

            try:
                xs, ys = extract_result_line_windows(
                    result_df, result_id, labels_row, config, skipped_lines
                )
            except (KeyError, ValueError):
                logger.exception("Skipping result_id=%s.", result_id)
                skipped_results.append(int(result_id))
                continue
            batch_x.extend(xs)
            batch_y.extend(ys)

        if not batch_x:
            logger.warning("Batch %d produced no line windows.", batch_id)
            continue

        window_data = np.concatenate(batch_x, axis=0).astype(np.float32, copy=False)
        window_labels = pd.concat(batch_y, ignore_index=True)
        n_episodes += len(batch_y)

        save_windows_and_labels(window_data, window_labels, config, batch_id=batch_id)
        output_dir, X_filename, y_filename = get_window_file_paths(config, batch_id)
        n, L, F = window_data.shape
        metadata_rows.append(
            {
                "batch_id": batch_id,
                "X_path": os.path.join(output_dir, X_filename),
                "y_path": os.path.join(output_dir, y_filename),
                "num_windows": int(n),
                "window_length": int(L),
                "num_features": int(F),
                "valid": True,
                "created_ts": time(),
            }
        )
        logger.info("Batch %d: %d windows, F=%d (line-episodes so far: %d)", batch_id, n, F, n_episodes)

    if not metadata_rows:
        raise RuntimeError("No windows produced; check preprocessing output and labels.")

    metadata_df = pd.DataFrame(metadata_rows).sort_values("batch_id").reset_index(drop=True)
    stem = Path(X_path).name
    metadata_df.to_csv(os.path.join(metadata_dir, f"batch_metadata_{stem}.csv"), index=False)

    # A failed rewrite cannot leave a previous generation marked complete.
    # Each batch above was rebuilt for this request, including after an interruption.
    done_path.unlink(missing_ok=True)
    manifest_path.unlink(missing_ok=True)
    combine_windows_and_labels(config, metadata_df)

    # ---- feature metadata (generic 12-channel layout) + manifest ----
    feature_names = list(GENERIC_LINE_CHANNELS)
    F = len(feature_names)
    total_windows = int(metadata_df["num_windows"].sum())
    window_length = int(metadata_df["window_length"].iloc[0])
    if window_length != timing.window_samples:
        raise ValueError(f"Line window has {window_length} samples, expected {timing.window_samples}.")

    save_feature_metadata(
        path=X_path,
        shape=(total_windows, window_length, F),
        dtype="float32",
        feature_names=feature_names,
        feature_groups=build_feature_groups(feature_names, FEATURE_GROUP_PATTERNS),
        channels=build_channels_descriptor(feature_names),
        timing=timing.metadata(),
        extra={
            "topology": config.dataset.topology,
            "view": "double_line",
            "channels_per_line": F,
            "window_length": timing.label_seconds,
            "step_length_seconds": timing.step_request if timing.legacy else timing.step_seconds,
            "note": (
                "Portable double-ended line view. Line/graph identity is in y "
                "(graph_id, line_id, bus_a, bus_b), not in the fixed channel layout."
            ),
        },
    )

    manifest = build_windows_manifest(
        config=config,
        x_path=X_path,
        y_path=y_path,
        feature_names=feature_names,
        n=total_windows,
        l=window_length,
        f=F,
        extra={
            "view": "double_line",
            "line_episodes": n_episodes,
            "parent_episode_columns": ["graph_id", "result_id"],
            "skipped_result_ids": skipped_results,
            "skipped_lines": skipped_lines,
        },
    )
    write_manifest_atomic(manifest_path, manifest)
    mark_done_atomic(done_path)

    logger.info(
        "Done: %d windows, %d line-episodes, F=%d; skipped %d results and %d lines. X=%s",
        total_windows, n_episodes, F, len(skipped_results), len(skipped_lines), X_path,
    )
    try:
        report = generate_window_report(config)
        logger.info("Window QA report: %s", report)
    except Exception:
        logger.exception("Window report generation failed (non-fatal).")
    logger.info("create_line_windows finished in %.1fs", time() - start)


if __name__ == "__main__":
    create_line_windows()
