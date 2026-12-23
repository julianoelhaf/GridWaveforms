from __future__ import annotations

import os
import re
import shutil
import sys
from functools import lru_cache, partial
from pathlib import Path
from typing import List, Tuple

import natsort
import pandas as pd
from tqdm import tqdm

from gridwaveforms.config import MainConfig
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.preprocessing_helper import (
    ColumnNameLookup,
    RawHeader,
    atomic_to_pickle,
    create_tar_archive,
    make_output_name,
    record_skipped_files,
    require_readable,
    to_str_clean,
    validate_dataframe,
)


from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


_MAIN_LINE_RE = re.compile(r"^MainLn(?P<from_bus>\d+)-(?P<to_bus>\d+)$")
_LOAD_RE = re.compile(r"^Ld(?P<load_id>\d+)$")
_TRANSFORMER_RE = re.compile(r"^Trf(?P<from_bus>\d+)-(?P<to_bus>\d+)$")
_IBR_RE = re.compile(r"^Ind(?P<from_bus>\d+)-(?P<to_bus>\d+IBR)$")


def get_raw_dataset_dir(config: MainConfig) -> Path:
    tmp = getattr(config.dataset, "tmp_data_directory", "")
    if tmp:
        return Path(tmp) / config.dataset.topology
    return Path(config.dataset.raw_directory) / config.dataset.raw_foldername


def get_raw_data_dir(config: MainConfig) -> Path:
    return get_raw_dataset_dir(config) / config.dataset.data_samples_foldername


def get_raw_labels_dir(config: MainConfig) -> Path:
    return get_raw_dataset_dir(config) / config.dataset.labels_foldername


def get_preprocessed_root_dir(config: MainConfig) -> Path:
    tmp = getattr(config.dataset, "tmp_data_directory", "")
    if tmp:
        return Path(tmp) / f"{config.dataset.topology}_preprocessed"
    return Path(config.dataset.preprocessed_directory) / config.dataset.raw_foldername


def get_preprocessed_data_dir(config: MainConfig) -> Path:
    return get_preprocessed_root_dir(config) / "preprocessed_data"


def get_output_file_name(file: str, topology: str) -> str:
    base_name = file.replace(".csv", "")
    base_name = base_name.replace("result", "")
    return f"{base_name}_sample_{topology}.pkl"


def parse_cigre_top_label(
    top_label: str,
    feeder_regex: re.Pattern[str],
) -> Tuple[str, str, str]:
    """
    Parse CigreMVGrid top headers.

    Examples
    --------
    Cub_2\\pex_MainBus10_MainLn10-11 -> bus=MainBus10, type=Line, fid=10-11
    Cub_3\\pex_MainBus11_Ld11        -> bus=MainBus11, type=Load, fid=11
    Cub_2\\pex_MainBus12_Trf0-12     -> bus=MainBus12, type=Transformer, fid=0-12
    Cubicle\\pex_MainBus14_Ind14-14IBR -> bus=MainBus14, type=IBR, fid=14-14IBR
    """
    m = feeder_regex.fullmatch(top_label)
    if not m:
        raise ValueError(
            f"[parse_cigre_top_label] Header did not match feeder_regex: {top_label!r}"
        )

    groups = m.groupdict()
    bus = groups.get("mainbus")
    element = groups.get("element")

    if not bus or not element:
        raise ValueError(
            f"[parse_cigre_top_label] Missing bus/element in top_label={top_label!r}. "
            f"Groups={groups}"
        )

    line_match = _MAIN_LINE_RE.fullmatch(element)
    if line_match:
        from_bus = line_match.group("from_bus")
        to_bus = line_match.group("to_bus")
        return bus, "Line", f"{from_bus}-{to_bus}"

    load_match = _LOAD_RE.fullmatch(element)
    if load_match:
        return bus, "Load", load_match.group("load_id")

    transformer_match = _TRANSFORMER_RE.fullmatch(element)
    if transformer_match:
        from_bus = transformer_match.group("from_bus")
        to_bus = transformer_match.group("to_bus")
        return bus, "Transformer", f"{from_bus}-{to_bus}"

    ibr_match = _IBR_RE.fullmatch(element)
    if ibr_match:
        from_bus = ibr_match.group("from_bus")
        to_bus = ibr_match.group("to_bus")
        return bus, "IBR", f"{from_bus}-{to_bus}"

    logger.warning(
        "[parse_cigre_top_label] Unknown CigreMVGrid element=%r at bus=%r. "
        "Keeping it as Other.",
        element,
        bus,
    )
    return bus, "Other", element


def parse_cigre_sub_label(
    sub_label: str,
    sub_regex: re.Pattern[str],
    config: MainConfig,
) -> Tuple[str, str, str]:
    """
    Parse CigreMVGrid subheaders.

    Example
    -------
    c:Isec:A in A -> qty=Isec, phase=L1, unit=A
    c:Usec:B in V -> qty=Usec, phase=L2, unit=V
    """
    m = sub_regex.fullmatch(sub_label)
    if not m:
        raise ValueError(
            f"[parse_cigre_sub_label] Subheader did not match sub_regex: {sub_label!r}"
        )

    groups = m.groupdict()
    quantity_raw = groups.get("quantity")
    phase_raw = groups.get("phase")
    unit = groups.get("unit")

    if not quantity_raw or not phase_raw or not unit:
        raise ValueError(
            f"[parse_cigre_sub_label] Missing quantity/phase/unit in {sub_label!r}. "
            f"Groups={groups}"
        )

    if quantity_raw not in config.dataset.quantity_map:
        raise ValueError(
            f"Unknown quantity={quantity_raw!r}. "
            f"Allowed: {sorted(config.dataset.quantity_map)}"
        )

    if phase_raw not in config.dataset.phase_map:
        raise ValueError(
            f"Unknown phase={phase_raw!r}. "
            f"Allowed: {sorted(config.dataset.phase_map)}"
        )

    if unit not in config.dataset.units_allowed:
        raise ValueError(
            f"Unknown unit={unit!r}. "
            f"Allowed: {sorted(config.dataset.units_allowed)}"
        )

    qty = config.dataset.quantity_map[quantity_raw]
    phase = config.dataset.phase_map[phase_raw]

    return qty, phase, unit


def _standardized_column_names(header: RawHeader, config: MainConfig) -> tuple[str, ...]:
    time_top_clean = to_str_clean(config.dataset.time_top_label)
    time_sub_clean = to_str_clean(config.dataset.expected_name)

    feeder_regex = re.compile(config.dataset.feeder_regex)
    sub_regex = re.compile(config.dataset.sub_regex)

    new_cols: List[str] = []

    for top, sub in header:
        top_clean = to_str_clean(top)
        sub_clean = to_str_clean(sub)

        if top_clean == time_top_clean and sub_clean == time_sub_clean:
            new_cols.append(TIME_OUTPUT_NAME)
            continue

        bus, ftype, fid = parse_cigre_top_label(
            top_label=top_clean,
            feeder_regex=feeder_regex,
        )
        # The contract's EvEMTBench profile names the bus by its number ("Bus_10_...",
        # as for the other grids), not by the raw export label "MainBus10".
        if bus.startswith("MainBus"):
            bus = bus[len("MainBus"):]

        qty, phase, unit = parse_cigre_sub_label(
            sub_label=sub_clean,
            sub_regex=sub_regex,
            config=config,
        )

        out_name = make_output_name(
            ftype=ftype,
            fid=fid,
            bus=bus,
            qty=qty,
            phase=phase,
            unit=unit,
        )

        new_cols.append(out_name)
    return tuple(new_cols)


def standardize_columns(
    df: pd.DataFrame, config: MainConfig, *, column_names: ColumnNameLookup | None = None
) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        raise ValueError("[standardize_columns] Expected a 2-level MultiIndex header.")

    header = tuple(df.columns)
    names = _standardized_column_names(header, config) if column_names is None else column_names(header)
    out = df.copy()
    out.columns = pd.Index(names, dtype=str)

    out = out.apply(pd.to_numeric, errors="coerce")

    if TIME_OUTPUT_NAME not in out.columns:
        raise KeyError(
            f"[standardize_columns] Time column {TIME_OUTPUT_NAME!r} not found after "
            "standardization."
        )

    return out


def process_file(
    input_file_path: Path,
    output_file_path: Path,
    config: MainConfig,
    *,
    column_names: ColumnNameLookup | None = None,
) -> str:
    """Return ``"written"``, ``"invalid"`` or ``"read_error"``."""
    try:
        df = pd.read_csv(
            input_file_path,
            sep=config.dataset.seperator,
            encoding=config.dataset.encoding,
            decimal=config.dataset.decimal,
            header=[0, 1],
        )
    except Exception as exc:
        logger.error("Failed to read CSV %s: %s", input_file_path, exc)
        return "read_error"

    validation_result = validate_dataframe(df, config)
    if not validation_result.ok:
        logger.warning(
            "Validation failed for file %s: structure_ok=%s, timestamp_ok=%s, "
            "measurements_ok=%s. Skipping.",
            input_file_path,
            validation_result.structure_ok,
            validation_result.timestamp_ok,
            validation_result.measurements_ok,
        )
        return "invalid"

    standardized_df = standardize_columns(df, config, column_names=column_names)
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_to_pickle(standardized_df, output_file_path)

    logger.info(
        "Saved preprocessed file: %s shape=%s",
        output_file_path,
        standardized_df.shape,
    )
    return "written"


def prepare_preprocessed_dir(config: MainConfig) -> Tuple[Path, Path]:
    preprocessed_root = get_preprocessed_root_dir(config)
    preprocessed_data = get_preprocessed_data_dir(config)

    preprocessed_root.mkdir(parents=True, exist_ok=True)
    preprocessed_data.mkdir(parents=True, exist_ok=True)

    src_labels = get_raw_labels_dir(config) / config.dataset.labels_filename
    if not src_labels.exists():
        raise FileNotFoundError(f"Labels file not found: {src_labels}")

    dst_labels = preprocessed_root / config.dataset.labels_filename
    shutil.copy2(src_labels, dst_labels)

    logger.info("Copied labels: %s -> %s", src_labels, dst_labels)

    return preprocessed_root, preprocessed_data


def process_files_sequentially(config: MainConfig) -> None:
    topology = config.dataset.topology

    logger.info("[evemtbench_cigre_mv] Starting preprocessing for topology=%s", topology)

    raw_data_dir = get_raw_data_dir(config)
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")

    preprocessed_root, preprocessed_data = prepare_preprocessed_dir(config)

    preprocessed_tar_file_path = (
        Path(config.dataset.preprocessed_directory)
        / f"{config.dataset.raw_foldername}_preprocessed.tar"
    )

    files = [
        f
        for f in os.listdir(raw_data_dir)
        if (raw_data_dir / f).is_file()
        and f.lower().endswith(config.dataset.file_ending)
    ]

    if not files:
        raise FileNotFoundError(
            f"No input {config.dataset.file_ending} files found in {raw_data_dir}"
        )

    files = natsort.natsorted(files)

    logger.info("Found %d input files in %s", len(files), raw_data_dir)
    logger.info("Preprocessed data directory: %s", preprocessed_data)
    column_names = lru_cache(maxsize=32)(partial(_standardized_column_names, config=config))

    skipped: dict[str, list[Path]] = {"invalid": [], "read_error": []}
    for file in tqdm(files, desc="Processing CigreMVGrid", disable=not sys.stdout.isatty()):
        input_file_path = raw_data_dir / file
        output_file_path = preprocessed_data / get_output_file_name(file, topology)

        if output_file_path.exists():
            logger.info("Skipping existing file: %s", output_file_path)
            continue

        outcome = process_file(input_file_path, output_file_path, config, column_names=column_names)
        if outcome in skipped:
            skipped[outcome].append(input_file_path)

    require_readable(skipped["read_error"])

    content_paths: list[str] = []

    labels_path = preprocessed_root / config.dataset.labels_filename
    if labels_path.is_file():
        content_paths.append(str(labels_path))

    if preprocessed_data.is_dir():
        content_paths.append(str(preprocessed_data))

    if content_paths:
        create_tar_archive(
            files=content_paths,
            tar_path=str(preprocessed_tar_file_path),
            compress=False,
        )
        record_skipped_files(preprocessed_tar_file_path, skipped["invalid"])
        logger.info("Created preprocessed tar: %s", preprocessed_tar_file_path)

        # Keep only the tar on persistent storage: drop the now-redundant
        # extracted directory (preprocessed_data/ + labels) once it is written.
        if preprocessed_tar_file_path.is_file() and preprocessed_tar_file_path.stat().st_size > 0:
            shutil.rmtree(preprocessed_root, ignore_errors=True)
            logger.info("Removed redundant preprocessed directory: %s", preprocessed_root)
        else:
            logger.warning(
                "Tar %s missing or empty; keeping preprocessed directory %s",
                preprocessed_tar_file_path,
                preprocessed_root,
            )
    else:
        logger.warning("No content paths found. Tar archive was not created.")


def run_preprocessing_evemtbench_cigre_mv(config: MainConfig) -> None:
    process_files_sequentially(config)
