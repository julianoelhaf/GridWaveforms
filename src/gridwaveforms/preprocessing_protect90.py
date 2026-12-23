# gridwaveforms/preprocessing_protect90.py
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from gridwaveforms.config import MainConfig
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.preprocessing_helper import (
    atomic_to_pickle,
    create_tar_archive,
    make_output_name,
    record_skipped_files,
    require_readable,
    skipped_files_changed,
    validate_dataframe,
)

from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


def parse_feeder_pf(top_label: str, regex: re.Pattern[str]) -> Optional[Dict[str, str]]:
    """
    Parse DIgSILENT PODES feeder labels of the form:
        Cub_1\\Bus2Ext_Grid_1_ai_exp_ct_vt
        Feld_3\\Bus4Load_2_ai_exp_ct_vt
        Cub_1\\Bus2Line_3_4_a_ai_exp_ct_vt.1

    Returns a dict with semantic fields:
        cub_type, cub_id, bus_id,
        ftype, fid,
        dup (optional)

    Returns None if the regex does not match.
    """

    m = regex.match(top_label)
    if not m:
        return None

    g = m.groupdict()

    bus_id = str(g.get("bus_id"))

    # --- Determine component type and ID ---
    elem_type = g.get("elem_type")  # Ext_Grid | Load | None
    elem_idx = str(g.get("elem_idx"))
    line_from = g.get("line_from")
    line_to = g.get("line_to")
    line_suf = str(g.get("line_suffix")).upper()

    # Normalize ftype / fid
    if elem_type in {"Ext_Grid", "Load"}:
        ftype = str(elem_type)
        fid = elem_idx

    elif line_from and line_to:
        ftype = "Line"
        try:
            lf = int(line_from)
            lt = int(line_to)
            if lf > lt:
                lf, lt = lt, lf
            fid = f"{lf:02d}_{lt:02d}{line_suf}"
        except ValueError:
            # Fallback to raw strings if something unexpected happens
            fid = f"{line_from}_{line_to}{line_suf}"

    else:
        # fallback for unexpected or unclassified element blocks
        ftype = "Other"
        fid = g.get("elem_block") or "unknown"

    return {
        "bus_id": bus_id,
        "ftype": ftype,
        "fid": fid,
    }


def parse_sub_pf(sub_label: str, regex: re.Pattern[str]) -> Optional[Dict[str, str]]:
    """
    Parse German-style sublabels like:
        'Sekundärstrom L1 in A'
        'Sekundärspannung L3 in V'

    Returns:
        qty   ∈ {'cur','vol'}
        phase ∈ {'L1','L2','L3'}
        unit  ∈ {'A','V'}

    Returns None if no match.
    """

    m = regex.match(sub_label)
    if not m:
        return None

    g = m.groupdict()

    qty_type = g["quantity_type"]  # 'strom' or 'spannung'
    qty = "cur" if qty_type == "strom" else "vol"

    phase_num = g["phase"]
    phase = f"L{phase_num}"

    unit = g["unit"]

    return {
        "qty": qty,
        "phase": phase,
        "unit": unit,
    }


def transform_headers(df: pd.DataFrame, config: MainConfig) -> pd.DataFrame:
    """
    Transform PODES-style MultiIndex headers into flat, standardized names.

    - Time column (top == time_top_label) -> TIME_OUTPUT_NAME
    - Feeder columns:
        top label parsed via config.dataset.feeder_regex  -> (ftype, fid, bus_id, ...)
        sub label parsed via config.dataset.sub_regex     -> (qty, phase, unit)
      Final name via make_output_name(ftype, fid, bus, qty, phase, unit).

    If a column cannot be parsed, it is preserved as "Top__Sub".
    """
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        logger.debug(
            "[transform_headers] Non-MultiIndex columns; returning copy unchanged."
        )
        return df.copy()

    time_top_label = config.dataset.time_top_label

    # Compile regexes from config
    try:
        feeder_regex = re.compile(config.dataset.feeder_regex)
    except Exception as e:
        msg = f"Invalid feeder_regex in dataset config: {e}"
        logger.error("[transform_headers] %s", msg)
        raise ValueError(msg) from e

    try:
        sub_regex = re.compile(config.dataset.sub_regex)
    except Exception as e:
        msg = f"Invalid sub_regex in dataset config: {e}"
        logger.error("[transform_headers] %s", msg)
        raise ValueError(msg) from e

    new_cols: List[str] = []

    for top, sub in df.columns:
        top_str = str(top)
        sub_str = str(sub)

        # --- 1) Time column ---
        if top_str == time_top_label:
            new_cols.append(TIME_OUTPUT_NAME)
            logger.debug(
                "[transform_headers] Time column (%r, %r) -> %s",
                top,
                sub,
                TIME_OUTPUT_NAME,
            )
            continue

        # --- 2) Feeder top parsing ---
        feeder_info = parse_feeder_pf(top_str, feeder_regex)
        if feeder_info is None:
            fallback = f"{top}__{sub}"
            logger.error(
                "[transform_headers] Could not parse feeder top label %r; keeping as %s",
                top_str,
                fallback,
            )
            new_cols.append(fallback)
            continue

        # --- 3) Subheader parsing (qty, phase, unit) ---
        sub_info = parse_sub_pf(sub_str, sub_regex)
        if sub_info is None:
            fallback = f"{top}__{sub}"
            logger.error(
                "[transform_headers] Could not parse sub label %r; keeping as %s",
                sub_str,
                fallback,
            )
            new_cols.append(fallback)
            continue

        # --- 4) Build final output column name ---
        ftype = feeder_info["ftype"]
        fid = feeder_info["fid"]
        bus_id = feeder_info["bus_id"]
        # choose whether to expose bus in the name; here we keep it explicit

        col_name = make_output_name(
            ftype=ftype,
            fid=fid,
            bus=bus_id,
            qty=sub_info["qty"],
            phase=sub_info["phase"],
            unit=sub_info["unit"],
        )

        logger.debug(
            "[transform_headers] Mapped (%r, %r) -> %s",
            top,
            sub,
            col_name,
        )
        new_cols.append(col_name)

    out = df.copy()
    out.columns = pd.Index(new_cols, dtype=str)
    return out


def standardize_columns(df: pd.DataFrame, config: MainConfig) -> pd.DataFrame:
    """
    Transform dataframe:
      - Apply header transformation
      - Convert to numeric
      - Keep only positive timestamps
      - Keep only columns containing keyword ('Line') + timestamp
      - Log column counts before/after
    """

    keyword = "Line"

    # --- Logging: before header transform ---
    logger.debug(f"[transform_dataframe] Initial columns: {len(df.columns)}")
    # print(df)

    # --- Header transform ---
    df_transformed = transform_headers(df, config)

    # Convert data and remove first row
    df_numeric = df_transformed.reset_index(drop=True).apply(
        pd.to_numeric, errors="coerce"
    )

    # Filter for positive timestamps
    df_filtered = df_numeric[df_numeric[TIME_OUTPUT_NAME] > 0.0].reset_index(drop=True)

    # Select keyword columns
    cols_keyword = df_filtered.columns[
        df_filtered.columns.str.contains(keyword)
    ].tolist()

    # Ensure timestamp column stays in
    final_cols = cols_keyword + [TIME_OUTPUT_NAME]

    # --- Logging: after filtering ---
    logger.debug(
        f"[transform_dataframe] Columns after filtering for keyword '{keyword}': "
        f"{len(cols_keyword)} keyword columns, {len(final_cols)} total (with timestamp)."
    )

    # Return only filtered columns
    df_new = df_filtered.loc[:, final_cols].copy()

    logger.debug(
        f"[transform_dataframe] Final dataframe shape: {df_new.shape[0]} rows, {df_new.shape[1]} columns."
    )

    return df_new


def get_output_file_name(file: str, topology: str) -> str:
    base_name = file.split("_")[1].replace(".txt", "")
    return f"{base_name}_sample_{topology}.pkl"


def process_file(
    input_file_path: str, output_file_path: str, config: MainConfig
) -> str:
    """Return ``"written"``, ``"invalid"`` or ``"read_error"``."""
    try:
        df = pd.read_csv(
            input_file_path,
            sep=config.dataset.seperator,  # kept as-is to match config naming
            encoding=config.dataset.encoding,
            decimal=config.dataset.decimal,
            header=[0, 1],
        )
    except Exception as exc:
        logger.error("Failed to read CSV %s: %s", input_file_path, exc)
        return "read_error"

    validation_result = validate_dataframe(df, config)
    if validation_result.ok:

        standardized_df = standardize_columns(df, config)
        atomic_to_pickle(standardized_df, output_file_path)
        return "written"
    logger.warning(
        "Validation failed for file %s: structure_ok=%s, timestamp_ok=%s, "
        "measurements_ok=%s. Skipping this file.",
        input_file_path,
        validation_result.structure_ok,
        validation_result.timestamp_ok,
        validation_result.measurements_ok,
    )
    return "invalid"


def prepare_preprocessed_dir(
    config: MainConfig, temp_data_dir: Optional[str] = None
) -> Tuple[str, str]:
    """
    Prepares the preprocessed root directory structure and copies labels.csv into it.
    Returns the paths to the root and preprocessed_data directory.

    ``temp_data_dir`` is the staging directory the caller resolved (e.g. the $TMPDIR
    fallback); it defaults to ``config.dataset.tmp_data_directory``.
    """
    topology = config.dataset.topology
    if temp_data_dir is None:
        temp_data_dir = config.dataset.tmp_data_directory
    topology_dir = os.path.join(temp_data_dir, topology)

    # Define new root preprocessed directory
    preprocessed_root_dir = os.path.join(temp_data_dir, f"{topology}_preprocessed")
    os.makedirs(preprocessed_root_dir, exist_ok=True)

    # Copy labels_filename.csv
    src_labels_file = os.path.join(topology_dir, config.dataset.labels_filename)
    if not os.path.exists(src_labels_file):
        logger.error(
            f"{config.dataset.labels_filename} file not found at: {src_labels_file}"
        )
        raise FileNotFoundError(
            f"{config.dataset.labels_filename} file not found at: {src_labels_file}"
        )

    dst_labels_file = os.path.join(
        preprocessed_root_dir, config.dataset.labels_filename
    )
    shutil.copy2(src_labels_file, dst_labels_file)
    logger.info(f"Copied {config.dataset.labels_filename}.csv to {dst_labels_file}")

    # Create preprocessed_data subdir
    preprocessed_data_dir = os.path.join(preprocessed_root_dir, "preprocessed_data")
    os.makedirs(preprocessed_data_dir, exist_ok=True)

    return preprocessed_root_dir, preprocessed_data_dir


def process_files_sequentially(config: MainConfig) -> None:
    """
    Process all raw CSV measurement files for the configured topology.

    For each file:
    - Read the CSV with MultiIndex headers.
    - Validate structure, timestamps, and measurement column patterns.
    - Standardize column names and persist as a pickled DataFrame.

    After all files are processed, create a tar archive containing
    the preprocessed data and associated settings file.
    """
    topology = config.dataset.topology

    logger.info(f"Processing files for dataset based on topology: {topology}")

    dataset_directory = config.dataset.dataset_directory
    logger.debug(f"Data directory: {dataset_directory}")

    preprocessed_tar_file_path = os.path.join(
        dataset_directory, f"{topology}_preprocessed.tar"
    )
    # Get TMPDIR from environment
    temp_data_dir = config.dataset.tmp_data_directory
    if temp_data_dir == "":
        temp_data_dir = os.environ.get("TMPDIR", "/tmp")
        if not temp_data_dir:
            logger.error(
                "No TMPDIR environment variable set. Please set it or provide a valid tmp_data_directory in the config."
            )
            raise EnvironmentError("No TMPDIR environment variable set.")
    logger.info(f"Using TMPDIR: {temp_data_dir}")

    temp_topology_dir = os.path.join(temp_data_dir, topology)
    if os.path.exists(preprocessed_tar_file_path):
        raw_dir = os.path.join(temp_topology_dir, config.dataset.data_samples_foldername)
        if not skipped_files_changed(preprocessed_tar_file_path, raw_dir):
            logger.info(
                f"Preprocessed tar file {preprocessed_tar_file_path} already exists. Skipping preprocessing."
            )
            return
        logger.warning(
            "Raw files left out of %s have changed. Reprocessing.", preprocessed_tar_file_path
        )

    # Check if the temp_data_dir exists, else raise an error
    if not os.path.exists(temp_topology_dir):
        logger.error(f"Temporary data directory {temp_topology_dir} does not exist.")
        raise FileNotFoundError(
            f"Temporary data directory {temp_topology_dir} does not exist."
        )

    topology_files_dir = os.path.join(
        temp_topology_dir, config.dataset.data_samples_foldername
    )
    logger.info(f"Looking for files in {topology_files_dir}")
    files = [
        f
        for f in os.listdir(topology_files_dir)
        if os.path.isfile(os.path.join(topology_files_dir, f))
        and f.lower().endswith(config.dataset.file_ending)
    ]
    if not files:
        raise FileNotFoundError(
            f"No input {config.dataset.file_ending} files found in directory: {topology_files_dir}"
        )

    logger.info(f"Found {len(files)} input files to process.")

    preprocessed_root_dir, temp_preprocessed_data_dir = prepare_preprocessed_dir(
        config, temp_data_dir
    )
    logger.info(f"Preprocessed data will be stored in: {temp_preprocessed_data_dir}")

    skipped: dict[str, list[str]] = {"invalid": [], "read_error": []}
    for file in tqdm(files, desc="Processing files", disable=not sys.stdout.isatty()):
        input_file_path = os.path.join(topology_files_dir, file)

        if os.path.isdir(input_file_path):
            continue

        output_file_path = os.path.join(
            temp_preprocessed_data_dir, get_output_file_name(file, topology)
        )

        if os.path.exists(output_file_path):
            logger.debug(f"Skipping already processed file: {output_file_path}")
            continue

        outcome = process_file(input_file_path, output_file_path, config)
        if outcome in skipped:
            skipped[outcome].append(input_file_path)

    require_readable(skipped["read_error"])

    logger.info(
        "All files processed. Preprocessed data stored at: %s",
        temp_preprocessed_data_dir,
    )

    logger.info("Creating tar archive of preprocessed data...")
    logger.debug("Preprocessed root directory: %s", preprocessed_root_dir)
    logger.debug("Tar file path: %s", preprocessed_tar_file_path)

    root_dir = Path(preprocessed_root_dir)

    labels_path = root_dir / config.dataset.labels_filename
    data_dir = root_dir / "preprocessed_data"

    content_paths: list[str] = []

    if labels_path.is_file():
        content_paths.append(str(labels_path))
    else:
        logger.warning(
            "%s not found at: %s", config.dataset.labels_filename, labels_path
        )

    if data_dir.is_dir():
        content_paths.append(str(data_dir))
    else:
        logger.warning("preprocessed_data directory not found at: %s", data_dir)

    if not content_paths:
        logger.warning("No paths collected for tar archive from root: %s", root_dir)
    else:
        logger.debug("Collected paths for tar archive: %s", content_paths)

    create_tar_archive(content_paths, preprocessed_tar_file_path)
    record_skipped_files(preprocessed_tar_file_path, skipped["invalid"])
    logger.info("Tar archive created at: %s", preprocessed_tar_file_path)


def run_preprocessing_protect90(config: MainConfig) -> None:
    """
    Entry point for v1 preprocessing pipeline.

    Used for legacy/negative-start datasets.
    """
    logger.info("[protect90] Starting preprocessing for topology=%s", config.dataset.topology)
    process_files_sequentially(config)
