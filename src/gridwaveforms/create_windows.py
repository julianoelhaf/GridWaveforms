import hashlib
import os
import sys
from pathlib import Path
from time import time
from typing import List, Optional, Tuple

import hydra
from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from gridwaveforms.config import MainConfig
from gridwaveforms.direct_waveforms import DirectWaveforms
from gridwaveforms.timebase import check_sampling_frequency, onset_window_rows
from gridwaveforms.timing import ONSET_ANCHORED, WindowTiming, resolve_timing, uses_timing_options, window_mode
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.families import dataset_family
from gridwaveforms.io.feature_meta import load_feature_metadata, save_feature_metadata
from gridwaveforms.io.registry import get_loader_for_config
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows_helper import (
    combine_windows_and_labels,
    create_episode_labels,
    create_sliding_windows,
    generate_paths,
    get_preprocessed_data,
    get_window_file_paths,
    label_episode_windows_to_df,
    list_preprocessed_files,
    load_windows_and_labels,
    resolve_preprocessed_data_directory,
    save_windows_and_labels,
    build_feature_groups,
)
from gridwaveforms.window_report import generate_window_report
from gridwaveforms.windows.manifest import (
    build_config_fingerprint,
    fingerprint_key,
    build_windows_manifest,
    mark_done_atomic,
    write_manifest_atomic,
    get_manifest_paths,
    load_manifest,
    manifest_matches_config,
    feature_hash_from_meta,
)

__all__ = ["create_windows"]

logger = get_logger(__name__)


# Substring patterns used to group feature (channel) indices for the X metadata.
# "Usec"/"Isec" are the EvEMTBench naming; "vol"/"cur" are the PROTECT-90 naming.
FEATURE_GROUP_PATTERNS: dict[str, list[str]] = {
    "voltages": ["Usec", "vol"],
    "currents": ["Isec", "cur"],
    # DoubleLine/EVENTBENCH exports may use names such as MainLn1-2A,
    # which represent line measurements but do not contain the old
    # substring "Line".
    "lines": ["Line", "MainLn"],
    "transformers": ["Transformer", "Trafo", "Trf"],
    "loads": ["Load"],
    "generators": ["Generator"],
    "capbanks": ["CapBank"],
    "ibr": ["IBR"],
    "ext_grid": ["ExtGrid"],
    "winds": ["Wind"],
}


def compute_input_fingerprint(config: MainConfig, labels: pd.DataFrame) -> str:
    """Hash the ordered episode names and bytes, and the label table."""
    # Domain-separate this format from historical fingerprints that used only file sizes.
    h = hashlib.sha256(b"gridwaveforms-input-v2\0")
    directory = resolve_preprocessed_data_directory(config)
    for name in list_preprocessed_files(directory):
        with open(os.path.join(directory, name), "rb") as episode:
            h.update(os.fsencode(name) + b"\0")
            h.update(os.fstat(episode.fileno()).st_size.to_bytes(8, "big"))
            while chunk := episode.read(1024 * 1024):
                h.update(chunk)
    try:
        label_hash = pd.util.hash_pandas_object(labels, index=True).to_numpy().tobytes()
    except TypeError:  # unhashable cells (e.g. lists): fall back to the CSV text
        label_hash = labels.to_csv().encode("utf-8")
    h.update(label_hash)
    return h.hexdigest()


def batch_cache_key(config: MainConfig, *, input_fingerprint: str) -> str:
    """Scope intermediates to the ordered inputs and their batch boundaries."""
    fingerprint = build_config_fingerprint(config, input_fingerprint=input_fingerprint)
    # The optional timing contract adds no change to legacy batch contents.
    if fingerprint.get("contract_version") == "1.1.0" and not uses_timing_options(config):
        fingerprint["contract_version"] = "1.0.0"
    fingerprint["batch_size"] = config.batch_size
    if getattr(config, "direct_waveform_write", False):
        fingerprint["direct_waveform_write"] = True
    return fingerprint_key(fingerprint)


def _batch_row(
    *,
    batch_id: int,
    X_path: str,
    y_path: str,
    shape: Optional[Tuple[int, int, int]],
    batch_ids: List[int],
    windowed_ids: Optional[set],
) -> dict:
    """One batch-metadata row, including which of the batch's episodes produced no windows."""
    n, L, F = shape if shape is not None else (0, None, None)
    skipped = [] if windowed_ids is None else [sid for sid in batch_ids if sid not in windowed_ids]
    return {
        "batch_id": batch_id,
        "X_path": X_path,
        "y_path": y_path,
        "num_windows": int(n),
        "window_length": None if L is None else int(L),
        "num_features": None if F is None else int(F),
        "valid": shape is not None,
        "n_episodes": len(batch_ids),
        "skipped_sample_ids": ";".join(str(sid) for sid in skipped),
        "created_ts": time(),
    }


def _window_label_ids(window_labels: pd.DataFrame, batch_ids: List[int]) -> set:
    """Episodes that produced windows; all of the batch if labels carry no sample_id."""
    if "sample_id" not in window_labels.columns:
        return set(batch_ids)
    return set(window_labels["sample_id"].tolist())


def _read_batch_label_ids(y_path: str) -> Tuple[int, Optional[set]]:
    """Row count of a batch's label file and, when recorded, its episode ids."""
    parquet = pq.ParquetFile(y_path)
    n_rows = parquet.metadata.num_rows
    if "sample_id" not in parquet.schema_arrow.names:
        return n_rows, None
    ids = parquet.read(columns=["sample_id"]).column("sample_id").to_pylist()
    return n_rows, set(ids)


def _episode_summary(metadata_df: pd.DataFrame) -> dict:
    """Episodes listed vs. windowed across all batches, for the manifest."""
    if "n_episodes" not in metadata_df.columns:
        return {}
    skipped: List[int] = []
    for cell in metadata_df.get("skipped_sample_ids", pd.Series(dtype=str)).fillna(""):
        skipped.extend(int(x) for x in str(cell).split(";") if x.strip())
    n_listed = int(metadata_df["n_episodes"].fillna(0).sum())
    return {
        "n_episodes_listed": n_listed,
        "n_episodes_windowed": n_listed - len(skipped),
        "skipped_sample_ids": sorted(skipped),
    }


def _filter_resumable_metadata(prev_df: pd.DataFrame) -> tuple[list[dict], set[int]]:
    """
    Keep only metadata rows that are truly resumable:
      - valid == True
      - X_path exists
      - y_path exists
    Returns:
      metadata_rows (records to carry forward)
      processed_batch_ids (batch_ids safe to skip)
    """
    required = {"batch_id", "X_path", "y_path", "valid"}
    missing = required - set(prev_df.columns)
    if missing:
        logger.warning(
            "Batch metadata missing columns %s; ignoring metadata.", sorted(missing)
        )
        return [], set()

    if prev_df.empty:
        return [], set()

    # bool-safe parsing (pandas may load True as bool or as string)
    valid_mask = prev_df["valid"].astype(str).str.lower().isin({"true", "1", "yes"})

    # existence check
    x_exists = prev_df["X_path"].astype(str).map(os.path.exists)
    y_exists = prev_df["y_path"].astype(str).map(os.path.exists)

    resumable = prev_df[valid_mask & x_exists & y_exists].copy()
    dropped = prev_df[~(valid_mask & x_exists & y_exists)]

    if not dropped.empty:
        logger.warning(
            "Dropping %d stale/invalid metadata rows (missing files or not valid). "
            "Example dropped batch_ids: %s",
            len(dropped),
            dropped["batch_id"].head(10).tolist(),
        )

    processed_batch_ids = set(resumable["batch_id"].astype(int).tolist())
    metadata_rows = resumable.to_dict("records")
    return metadata_rows, processed_batch_ids


def extract_windows_from_dataframe(
    dataframe: pd.DataFrame,
    labels_series: pd.Series,
    sample_id: int,
    config: MainConfig,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Segment a per-episode time series into overlapping windows and derive window-level labels.

    Pipeline:
      1) Segment `dataframe` into windows using `config.window_extraction`.
      2) Extract window start timestamps from the time column (`TIME_OUTPUT_NAME`).
      3) Build an `EpisodeLabels` object from `labels_series`.
      4) Convert episode metadata into per-window labels via `label_episode_windows_to_df`.

    Args:
        dataframe:
            Episode time series with a monotonically increasing time column named
            `TIME_OUTPUT_NAME` and one column per feature. The time column is preserved
            until conversion to a NumPy array.
        labels_series:
            Row from the global labels table for this `sample_id`. Must contain all fields
            expected by `create_episode_labels`.
        sample_id:
            Unique episode identifier.
        config:
            Global configuration. Uses `config.window_extraction.window_length`
            and related settings.

    Returns:
        (window_data, windows_labels_df)
            window_data: np.ndarray, shape (N, L, F), dtype inferred then cast to float32 by caller.
                N = number of windows, L = window length (samples), F = number of features.
                The time column is excluded from this array.
            windows_labels_df: pd.DataFrame, length N, containing at least:
                - 'sample_id', 'window_idx', 'window_start_time'
                - event descriptors (e.g., family/type)
                - derived labels (e.g., status, overlap_ratio, detection flags)

    Raises:
        AssertionError:
            If the number of generated windows and label rows diverge.
        KeyError:
            If required columns are missing (e.g., `TIME_OUTPUT_NAME`).
        ValueError:
            If `dataframe` is empty or time is not numeric.

    Notes:
        - Returns (empty array, empty DataFrame) if `create_sliding_windows` yields no windows.
        - The function logs a compact summary of the `EpisodeLabels` for traceability.
    """

    if TIME_OUTPUT_NAME not in dataframe.columns:
        raise KeyError(
            f"Expected time column '{TIME_OUTPUT_NAME}' not found in episode DataFrame "
            f"(sample_id={sample_id}). Columns: {list(dataframe.columns)}"
        )

    onset = rows = None
    if window_mode(config) == ONSET_ANCHORED:
        annotated = labels_series.get(config.dataset.event_start_column)
        onset = None if pd.isna(annotated) else float(annotated)
        timestamps = dataframe[TIME_OUTPUT_NAME].to_numpy(dtype=np.float64)
        check_sampling_frequency(timestamps, config.dataset.sampling_frequency, sample_id=sample_id)
        rows = onset_window_rows(timestamps, onset, resolve_timing(config).window_samples)
        windows = [] if rows is None else [dataframe.iloc[rows]]
    else:
        windows = create_sliding_windows(
            dataframe=dataframe, labels_series=labels_series, config=config
        )
    logger.debug("Extracted %d windows from DataFrame.", len(windows))

    if not windows:
        logger.warning(
            "No windows extracted for sample_id=%s.",
            sample_id,
        )
        return np.empty((0, 0, 0)), pd.DataFrame()

    # --- Step 2: Convert to NumPy array ---
    window_data = np.stack(
        [wdf.drop(columns=[TIME_OUTPUT_NAME]).values for wdf in windows],
        axis=0,
    )

    logger.debug("Window data shape: %s", window_data.shape)

    # --- Step 3: Extract start times ---
    window_start_times = np.array(
        [np.float64(wdf[TIME_OUTPUT_NAME].iloc[0]) for wdf in windows],
        dtype=np.float64,
    )
    logger.debug("First 10 window start times: %s", window_start_times[:10])

    # --- Step 4: Create episode-level labels ---
    episode_labels = create_episode_labels(
        label_row=labels_series,
        sample_id=sample_id,
        config=config,
    )
    logger.debug("Extracting windows for: %s", episode_labels)

    # --- Step 5: Assign per-window labels ---
    # New recipes label the actual sampled interval. Legacy partitions used the
    # requested seconds, even when those rounded to a fractional-sample boundary.
    window_length = config.window_extraction.window_length
    if uses_timing_options(config):
        window_length = window_data.shape[1] / config.dataset.sampling_frequency
    windows_labels_df = label_episode_windows_to_df(
        episode_labels=episode_labels,
        window_starts=window_start_times,
        window_length=window_length,
        config=config,
    )
    if rows is not None:
        windows_labels_df["annotated_onset_time"] = onset
        windows_labels_df["window_start_sample"] = rows.start
    logger.debug("Shape of label DataFrame:  %s", windows_labels_df.shape)
    logger.debug("Window label DataFrame:\n %s", windows_labels_df)

    # --- Final sanity check ---
    assert len(window_data) == len(windows_labels_df), (
        f"Mismatch between data ({len(window_data)}) "
        f"and label count ({len(windows_labels_df)})."
    )

    # # Reset index for the labels DataFrame
    windows_labels_df.reset_index(drop=True, inplace=True)

    return window_data, windows_labels_df


def extract_and_label_windows(
    list_of_dfs: List[pd.DataFrame],
    batch_sample_ids: List[int],
    labels_df: pd.DataFrame,
    config: MainConfig,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Batch wrapper: extract sliding windows + window-level labels for multiple episodes.

    For each (df, sample_id):
      - Lookup the corresponding `labels_series = labels_df.loc[sample_id]` (first row if duplicated).
      - Call `extract_windows_from_dataframe`.
      - Accumulate results and concatenate across the batch.

    Args:
        list_of_dfs:
            List of per-episode DataFrames. Each must contain `TIME_OUTPUT_NAME` and feature columns.
        batch_sample_ids:
            List of sample IDs matching `list_of_dfs` 1:1.
        labels_df:
            Global labels DataFrame that supports `.loc[sample_id]`.
        config:
            Global configuration for window extraction.

    Returns:
        (window_data, window_labels)
            window_data: np.ndarray, shape (N, L, F), dtype float32
            window_labels: pd.DataFrame, length N, concatenation of per-episode label frames.

    Error handling:
        - Missing label rows → logs an error and skips that sample_id.
        - KeyError/ValueError while extracting one sample (bad data in that episode)
          → logs the exception and skips it; the skipped ids go into the manifest.
        - Any other error (RuntimeError, including CorruptEpisodeError and
          SamplingRateMismatchError) propagates and aborts the batch, so a problem that
          affects every episode cannot shrink the window set without notice.
        - If nothing valid remains → returns (empty (0,0,0) float32 array, empty DataFrame).

    Notes:
        - If counts diverge after concatenation, a RuntimeError is raised (this should never happen).
        - Per-sample arrays are cast to float32 before concatenation to reduce memory.
    """

    if len(batch_sample_ids) != len(list_of_dfs):
        raise ValueError(
            f"batch_sample_ids (len={len(batch_sample_ids)}) and "
            f"list_of_dfs (len={len(list_of_dfs)}) must have the same length."
        )

    list_of_window_data: List[np.ndarray] = []
    list_of_window_labels: List[pd.DataFrame] = []
    n_episodes = len(batch_sample_ids)
    n_skipped = 0

    for sample_id, df in zip(batch_sample_ids, list_of_dfs):
        try:
            labels_row = labels_df.loc[sample_id]
            if isinstance(labels_row, pd.DataFrame):
                logger.warning(
                    "[extract_and_label_windows] Multiple label rows found for sample_id=%s; using the first row.",
                    sample_id,
                )
                labels_row = labels_row.iloc[0]
        except KeyError:
            logger.exception(
                "[extract_and_label_windows] Missing labels for sample_id=%s",
                sample_id,
            )
            n_skipped += 1
            continue

        try:
            batch_window_data, batch_window_labels = extract_windows_from_dataframe(
                dataframe=df,
                labels_series=labels_row,
                sample_id=sample_id,
                config=config,
            )
        except (KeyError, ValueError):
            logger.exception(
                "[extract_and_label_windows] Failed for sample_id=%s",
                sample_id,
            )
            n_skipped += 1
            continue

        if batch_window_data.size == 0 or batch_window_labels.empty:
            logger.warning(
                "[extract_and_label_windows] No windows extracted for sample_id=%s; skipping.",
                sample_id,
            )
            n_skipped += 1
            continue

        batch_window_data = batch_window_data.astype(np.float32, copy=False)
        logger.debug(
            "[extract_and_label_windows] Converted window_data to float32 with shape %s.",
            batch_window_data.shape,
        )

        list_of_window_data.append(batch_window_data)
        list_of_window_labels.append(batch_window_labels)

    if not list_of_window_data:
        logger.error(
            "[extract_and_label_windows] No valid windows extracted across the batch "
            "(0/%d episodes windowed, %d skipped).",
            n_episodes,
            n_skipped,
        )
        return np.empty((0, 0, 0), dtype=np.float32), pd.DataFrame()

    total_windows = sum(arr.shape[0] for arr in list_of_window_data)
    logger.info(
        "[extract_and_label_windows] Batch summary: windowed %d/%d episodes "
        "(%d skipped) → %d windows",
        n_episodes - n_skipped,
        n_episodes,
        n_skipped,
        total_windows,
    )
    logger.debug(
        "[extract_and_label_windows] Concatenating %d arrays with total %d windows.",
        len(list_of_window_data),
        total_windows,
    )

    window_data = np.concatenate(list_of_window_data, axis=0)
    window_labels = pd.concat(list_of_window_labels, ignore_index=True)

    if window_labels.shape[0] != window_data.shape[0]:
        msg = (
            "[extract_and_label_windows] Count mismatch after concatenation: "
            "%d windows vs %d label rows."
        )
        logger.error(
            msg,
            window_data.shape[0],
            window_labels.shape[0],
        )
        raise RuntimeError(msg % (window_data.shape[0], window_labels.shape[0]))

    logger.debug(
        "[extract_and_label_windows] Batch shapes → X: %s, y: %s",
        window_data.shape,
        window_labels.shape,
    )

    return window_data, window_labels


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def _validate_config(config: MainConfig) -> None:
    if config.dataset.sampling_frequency <= 0:
        raise ValueError(
            f"dataset.sampling_frequency must be > 0, got "
            f"{config.dataset.sampling_frequency!r}. Check your dataset YAML."
        )
    if config.dataset.duration <= 0:
        raise ValueError(
            f"dataset.duration must be > 0, got {config.dataset.duration!r}. "
            "Check your dataset YAML."
        )

# ==============================
#  PUBLIC HYDRA ENTRYPOINT
# ==============================
@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def create_windows(config: MainConfig) -> None:
    """
    End-to-end window generation pipeline (manifest-safe resume).

    Resume rule:
      - Only exit early if combined X/y exist AND manifest+done marker exist AND
        manifest matches the current config fingerprint.
      - Existence alone is never trusted (prevents partial/failed combine reuse).
    """
    _validate_config(config)
    timing = resolve_timing(config)
    dataset_dir = config.dataset.dataset_directory
    if not dataset_dir or not os.path.exists(dataset_dir):
        logger.error("Dataset directory does not exist: %s", dataset_dir)
        return
    if getattr(config, "direct_waveform_write", False) and not getattr(config, "cleanup_batches", True):
        raise ValueError("direct_waveform_write requires cleanup_batches because it writes no waveform batch files.")
    x_path, y_path = generate_paths(config)
    with FileLock(f"{x_path}.writer.lock", timeout=0):
        _create_windows(config, x_path, y_path, timing)


def _create_windows(
    config: MainConfig, X_combined_path: str, y_combined_path: str, timing: WindowTiming
) -> None:
    start_time = time()
    feature_names: list[str] | None = None

    topology = config.dataset.topology
    family = dataset_family(topology)
    win_len = timing.label_seconds
    step_len = timing.step_request if timing.legacy else timing.step_seconds

    logger.info(
        "Creating %s windows for family=%s topology=%s, width=%s s, step=%s",
        timing.mode,
        family.value,
        topology,
        win_len,
        step_len,
    )

    # ----------------------------
    # Combined output paths
    # ----------------------------
    manifest_path, done_path = get_manifest_paths(X_combined_path)

    # Labels and the input fingerprint decide whether an existing window set is reusable.
    loader = get_loader_for_config(config)
    labels = loader.load_labels()
    input_fp = compute_input_fingerprint(config, labels)
    run_key = batch_cache_key(config, input_fingerprint=input_fp)

    combined_exists = os.path.exists(X_combined_path) and os.path.exists(
        y_combined_path
    )

    # --------------------------
    # SAFE RESUME via manifest
    # --------------------------
    if combined_exists:
        if not (manifest_path.exists() and done_path.exists()):
            logger.info(
                "Combined outputs exist but manifest/done marker missing. Recomputing.\n"
                "X=%s\nY=%s\nManifest=%s\nDone=%s",
                X_combined_path,
                y_combined_path,
                manifest_path,
                done_path,
            )
        else:
            try:
                manifest = load_manifest(manifest_path)

                # A stale timing sidecar can describe a different decision grid
                # even when the waveform shape and channel hash still agree.
                if uses_timing_options(config):
                    stored_timing = load_feature_metadata(X_combined_path).get("timing")
                    if stored_timing != timing.metadata():
                        raise ValueError("Stored timing disagrees with the requested extraction grid.")

                if not manifest_matches_config(
                    manifest, config=config, input_fingerprint=input_fp
                ):
                    logger.warning(
                        "Combined dataset exists but manifest is incompatible with current config. Recomputing.\n"
                        "Manifest fingerprint: %s",
                        manifest.get("config_fingerprint", {}),
                    )
                else:
                    # Optional: strongest guard (requires you store feature_hash in manifest
                    # and write X.raw.meta.json via save_feature_metadata)
                    if "feature_hash" in manifest:
                        current_feature_hash = feature_hash_from_meta(X_combined_path)
                        if manifest["feature_hash"] != current_feature_hash:
                            logger.warning(
                                "Combined dataset exists but feature layout changed (hash mismatch). Recomputing.\n"
                                "manifest=%s current=%s",
                                manifest["feature_hash"],
                                current_feature_hash,
                            )
                        else:
                            logger.info(
                                "Found COMPLETE combined dataset + compatible manifest. Loading and exiting early.\n"
                                "X=%s\nY=%s\nManifest=%s",
                                X_combined_path,
                                y_combined_path,
                                manifest_path,
                            )
                            X, labels_df, _ = load_windows_and_labels(config)
                            logger.info("Loaded X=%s, y=%s", X.shape, labels_df.shape)

                            report_path = generate_window_report(config, y=labels_df)
                            logger.info(
                                "Window QA report available at: %s", report_path
                            )

                            return
                    else:
                        logger.info(
                            "Found COMPLETE combined dataset + compatible manifest. Loading and exiting early.\n"
                            "X=%s\nY=%s\nManifest=%s",
                            X_combined_path,
                            y_combined_path,
                            manifest_path,
                        )
                        X, labels_df, _ = load_windows_and_labels(config)
                        logger.info("Loaded X=%s, y=%s", X.shape, labels_df.shape)

                        report_path = generate_window_report(config, y=labels_df)
                        logger.info("Window QA report available at: %s", report_path)

                        return

            except Exception:
                logger.exception(
                    "Failed to validate/load manifest for existing combined dataset. Recomputing."
                )

    logger.info(
        "No valid manifest-resumable combined dataset found. Starting full window creation process."
    )

    # A recompute invalidates the old window set: remove its done marker and manifest
    # first, so a crash below can never pair new X/y with the old metadata.
    for stale in (done_path, manifest_path):
        if stale.exists():
            stale.unlink()

    # ----------------------------
    # Labels + batching
    # ----------------------------
    total_files = len(labels)
    logger.info("Total files to process: %d", total_files)

    batch_size = config.batch_size

    # ----------------------------
    # Resume per-batch metadata if present
    # ----------------------------
    stem = Path(X_combined_path).name  # e.g., X_topo_W..._S....raw

    # Store batch metadata next to the final combined window files.
    # This keeps all window-related artifacts in:
    #   dataset.windows_directory / dataset.raw_foldername
    metadata_dir = os.path.dirname(X_combined_path)
    os.makedirs(metadata_dir, exist_ok=True)

    metadata_path = os.path.join(metadata_dir, f"batch_metadata_{stem}_{run_key}.csv")

    metadata_rows: list[dict] = []
    processed_batch_ids: set[int] = set()

    direct = None
    if getattr(config, "direct_waveform_write", False):
        direct = DirectWaveforms(Path(X_combined_path), config, run_key)
        metadata_rows = direct.resume_rows()
        processed_batch_ids = {row["batch_id"] for row in metadata_rows}
    elif os.path.exists(metadata_path):
        try:
            prev_df = pd.read_csv(metadata_path, dtype={"skipped_sample_ids": str})
            metadata_rows, processed_batch_ids = _filter_resumable_metadata(prev_df)
            logger.info(
                "Loaded existing batch metadata (%d rows). Resuming; already-valid batches: %d",
                len(prev_df),
                len(processed_batch_ids),
            )
        except Exception:
            logger.exception(
                "Failed to read existing batch metadata. Will rebuild it from scratch."
            )
            metadata_rows = []
            processed_batch_ids = set()

    with tqdm(
        total=total_files,
        desc="Processing files",
        unit="file",
        disable=not sys.stdout.isatty(),
    ) as pbar:
        for batch_id, (batch_dfs, batch_ids) in enumerate(
            get_preprocessed_data(config, batch_size)
        ):
            # -----------------------------------------
            # Detect canonical feature names (once) — MUST run BEFORE the resume-skip below.
            # get_preprocessed_data yields batch_dfs even for already-valid batches, so detecting
            # here means a *full* resume (every batch already windowed) still recovers
            # feature_names and can write the manifest/meta. (Previously this sat after the skip,
            # so a full resume left feature_names=None and raised "Feature names were never
            # detected; refusing to write manifest" after re-combining X/y.)
            # -----------------------------------------
            if feature_names is None:
                first_df = next((df for df in batch_dfs if not df.empty), None)
                if first_df is None:
                    logger.warning(
                        "Batch %d contains only empty DataFrames; cannot infer feature_names yet.",
                        batch_id,
                    )
                else:
                    if TIME_OUTPUT_NAME not in first_df.columns:
                        raise KeyError(
                            f"Expected time column '{TIME_OUTPUT_NAME}' not found in first DataFrame "
                            f"of batch {batch_id}. Columns: {list(first_df.columns)}"
                        )
                    feature_names = [
                        c for c in first_df.columns if c != TIME_OUTPUT_NAME
                    ]
                    logger.info(
                        "Detected %d features. First 5: %s",
                        len(feature_names),
                        feature_names[:5],
                    )

            # If metadata says this batch is already valid, skip quickly
            # (still update progress, since the iterator already yielded the batch)
            if batch_id in processed_batch_ids:
                pbar.update(len(batch_dfs))
                continue

            # Optional consistency check for later batches
            if feature_names is not None:
                for df in batch_dfs:
                    if df.empty:
                        continue
                    cols = [c for c in df.columns if c != TIME_OUTPUT_NAME]
                    if cols != feature_names:
                        logger.error(
                            "Inconsistent feature layout in batch %s for sample(s) %s. "
                            "Expected first 5: %s, got: %s",
                            batch_id,
                            batch_ids,
                            feature_names[:5],
                            cols[:5],
                        )
                        raise RuntimeError(
                            "Feature column mismatch across episodes. Aborting window creation."
                        )

            # -----------------------------------------
            # Per-batch paths (do NOT shadow combined)
            # -----------------------------------------
            output_dir, X_filename, y_filename = get_window_file_paths(
                config, batch_id, run_key=run_key
            )
            X_batch_path = os.path.join(output_dir, X_filename)
            y_batch_path = os.path.join(output_dir, y_filename)

            if direct is None and os.path.exists(X_batch_path) and os.path.exists(y_batch_path):
                try:
                    X_batch = np.load(X_batch_path, mmap_mode="r")
                    y_rows, y_ids = _read_batch_label_ids(y_batch_path)
                    if X_batch.ndim != 3 or y_rows != X_batch.shape[0]:
                        raise ValueError(
                            f"X has shape {X_batch.shape} but y has {y_rows} rows"
                        )
                except Exception:
                    # A batch left behind by a killed job: rebuild it rather than
                    # silently dropping its episodes from the combined set.
                    logger.warning(
                        "Batch %s on disk is unreadable; deleting and recomputing it.",
                        batch_id,
                        exc_info=True,
                    )
                    for path in (X_batch_path, y_batch_path):
                        if os.path.exists(path):
                            os.remove(path)
                else:
                    metadata_rows.append(
                        _batch_row(
                            batch_id=batch_id,
                            X_path=X_batch_path,
                            y_path=y_batch_path,
                            shape=tuple(X_batch.shape),
                            batch_ids=batch_ids,
                            windowed_ids=y_ids,
                        )
                    )
                    processed_batch_ids.add(batch_id)
                    logger.info(
                        "Batch %s already processed. Recorded metadata and skipping.",
                        batch_id,
                    )
                    pbar.update(len(batch_dfs))
                    continue

            # --- Normal processing path ---
            window_data, window_labels = extract_and_label_windows(
                batch_dfs, batch_ids, labels, config
            )

            if window_data.size == 0 or len(window_labels) == 0:
                logger.warning(
                    "Batch %d: empty extraction; recording as invalid.", batch_id
                )
                metadata_rows.append(
                    _batch_row(
                        batch_id=batch_id,
                        X_path=X_batch_path,
                        y_path=y_batch_path,
                        shape=None,
                        batch_ids=batch_ids,
                        windowed_ids=set(),
                    )
                )
                pbar.update(len(batch_dfs))
                continue

            row = _batch_row(
                batch_id=batch_id,
                X_path=X_batch_path if direct is None else str(direct.stage),
                y_path=y_batch_path,
                shape=tuple(window_data.shape),
                batch_ids=batch_ids,
                windowed_ids=_window_label_ids(window_labels, batch_ids),
            )
            if direct is None:
                save_windows_and_labels(
                    window_data, window_labels, config, batch_id=batch_id, run_key=run_key
                )
            else:
                direct.append(window_data, window_labels, row)
            metadata_rows.append(row)
            processed_batch_ids.add(batch_id)
            pbar.update(len(batch_dfs))

    # ----------------------------
    # Persist metadata
    # ----------------------------
    metadata_df = (
        pd.DataFrame(metadata_rows).sort_values("batch_id").reset_index(drop=True)
    )
    metadata_df.to_csv(metadata_path, index=False)
    logger.info("Wrote batch metadata → %s", metadata_path)

    # ----------------------------
    # Combine
    # ----------------------------
    if direct is None:
        combine_windows_and_labels(config, metadata_df)
    else:
        combine_windows_and_labels(config, metadata_df, staged_waveforms=direct.stage)
        direct.clear_checkpoint()

    # ----------------------------
    # Feature metadata + manifest commit
    # ----------------------------
    if feature_names is None:
        raise RuntimeError(
            "Feature names were never detected; refusing to write manifest."
        )

    valid_batches = metadata_df[metadata_df["valid"]]
    if valid_batches.empty:
        raise RuntimeError(
            "No valid batches found; refusing to write a 'complete' manifest."
        )

    total_windows = int(valid_batches["num_windows"].sum())
    window_length = int(valid_batches["window_length"].iloc[0])
    num_features = int(valid_batches["num_features"].iloc[0])

    shape = (total_windows, window_length, num_features)
    dtype = "float32"

    episodes = _episode_summary(metadata_df)
    if episodes.get("skipped_sample_ids"):
        logger.warning(
            "%d of %d episodes produced no windows and are not in the dataset: %s",
            len(episodes["skipped_sample_ids"]),
            episodes["n_episodes_listed"],
            episodes["skipped_sample_ids"][:20],
        )

    # Identify feature groups by name patterns
    feature_groups = build_feature_groups(feature_names, FEATURE_GROUP_PATTERNS)

    save_feature_metadata(
        path=X_combined_path,
        shape=shape,
        dtype=dtype,
        feature_names=feature_names,
        feature_groups=feature_groups,
        timing=timing.metadata(),
        extra={
            "topology": config.dataset.topology,
            "window_length": win_len,
            "step_length_seconds": step_len,
        },
    )

    manifest = build_windows_manifest(
        config=config,
        x_path=X_combined_path,
        y_path=y_combined_path,
        feature_names=feature_names,
        n=total_windows,
        l=window_length,
        f=num_features,
        extra={"batch_metadata_csv": metadata_path, "episodes": episodes},
        input_fingerprint=input_fp,
    )
    write_manifest_atomic(manifest_path, manifest)
    mark_done_atomic(done_path)

    logger.info("Wrote manifest + done marker → %s , %s", manifest_path, done_path)

    report_path = generate_window_report(config)
    logger.info("Window QA report available at: %s", report_path)

    logger.info("Process completed in %.2f seconds.", time() - start_time)


if __name__ == "__main__":
    create_windows()
