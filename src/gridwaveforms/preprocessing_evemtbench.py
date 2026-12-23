"""EvEMTBench preprocessing pipeline (PowerFactory/PODES format).

This is the shared EvEMTBench raw-preprocessing pipeline. It understands the raw
PowerFactory/PODES header format (Isec/Usec, English) common to several
EvEMTBench topologies and translates it to the canonical column naming used by
the rest of the project. Dispatched for: IEEE39 (ehv_ieee39_transmission_345kv),
DoubleLine 110 kV (hv_double_line_110kv) and TestGrid110kV (hv_testgrid_110kv).
The CigreMV 20 kV variant has its own module (preprocessing_evemtbench_cigre_mv).

Design policy
-------------
- Keep dataset-specific raw-name parsing here.
- Emit canonical feature types such as Line, Transformer, Load, Generator,
  CapBank, and Other.
- Do not hard-code graph node/edge lists here. Graph-derived mappings belong in
  graph/windowing utilities that read ``graph_benchmark.pickle``.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tarfile
from functools import lru_cache, partial
from pathlib import Path
from typing import Iterable, List, Tuple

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
    skipped_files_changed,
    to_str_clean,
    validate_dataframe,
)

from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Raw EvEMTBench element-name patterns -> canonical project feature types
# ---------------------------------------------------------------------------

# Raw examples: MainLn1-2, MainLn9-39A, MainLn9-39B.
# Keep the optional ``Main`` prefix so the parser also works if a future export
# uses Ln1-2 rather than MainLn1-2.
_LINE_RE = re.compile(
    r"^(?:Main)?Ln(?P<from_bus>\d+)-(?P<to_bus>\d+)(?P<circuit>[A-Za-z])?$"
)

# Raw examples: Trf10-32, Trf20-20LV, TrfLoadSwitch.
_TRF_RE = re.compile(r"^Trf(?P<trf_id>.+)$")

# Raw examples: Ld29, Ld3, Ld39.
_LOAD_RE = re.compile(r"^Ld(?P<load_id>\d+)$")

# Raw examples: G1.
_GEN_RE = re.compile(r"^G(?P<gen_id>\d+)$")

# Raw examples: CapBank24.
_CAPBANK_RE = re.compile(r"^CapBank(?P<cap_id>\d+)$")

# Kept for compatibility with similar PowerFactory exports.
_EXTGRID_RE = re.compile(r"^ExtGrid(?P<extgrid_id>\d+)$")
_WIND_RE = re.compile(r"^Wind(?P<wind_id>\d+)$")
_IBR_RE = re.compile(r"^Ind(?P<ibr_id>\d+-\d+IBR)$")

# ---------------------------------------------------------------------------
# Small path helpers
# ---------------------------------------------------------------------------


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _dataset_raw_root(config: MainConfig) -> Path:
    """Return the raw dataset root, preferring the new layout fields."""
    raw_dir = Path(str(getattr(config.dataset, "raw_directory", "") or ""))
    raw_name = str(getattr(config.dataset, "raw_foldername", "") or "")

    if raw_dir and raw_name:
        candidate = raw_dir / raw_name
        if candidate.exists():
            return candidate

    # Backward-compatible fallback used by older preprocessing scripts, where
    # data was staged under tmp_data_directory/topology.
    tmp_dir = Path(str(getattr(config.dataset, "tmp_data_directory", "") or ""))
    topology = str(config.dataset.topology)
    candidate = tmp_dir / topology
    if candidate.exists():
        return candidate

    # Last fallback: infer from data_directory if it points to .../<raw>/data.
    data_dir = Path(str(getattr(config.dataset, "data_directory", "") or ""))
    if data_dir.name == str(getattr(config.dataset, "data_samples_foldername", "data")):
        return data_dir.parent

    raise FileNotFoundError(
        "Could not resolve EvEMTBench raw dataset root. Checked new layout "
        "raw_directory/raw_foldername, legacy tmp_data_directory/topology, "
        "and data_directory parent."
    )


def _raw_data_dir(config: MainConfig) -> Path:
    root = _dataset_raw_root(config)
    data_folder = str(getattr(config.dataset, "data_samples_foldername", "data"))
    candidate = root / data_folder
    if candidate.is_dir():
        return candidate

    # An empty setting must not become Path("") == the current directory, which
    # always exists and would silently stand in for a missing data folder.
    data_dir = str(getattr(config.dataset, "data_directory", "") or "")
    if data_dir and Path(data_dir).is_dir():
        return Path(data_dir)

    raise FileNotFoundError(f"EvEMTBench data folder not found: {candidate}")


def _raw_labels_file(config: MainConfig) -> Path:
    root = _dataset_raw_root(config)
    labels_folder = str(getattr(config.dataset, "labels_foldername", "labels"))
    labels_filename = str(config.dataset.labels_filename)

    candidates = [
        root / labels_folder / labels_filename,
        root / labels_filename,
        Path(str(getattr(config.dataset, "tmp_data_directory", "") or ""))
        / str(config.dataset.topology)
        / labels_folder
        / labels_filename,
        Path(str(getattr(config.dataset, "tmp_data_directory", "") or ""))
        / str(config.dataset.topology)
        / labels_filename,
    ]
    found = _first_existing(candidates)
    if found is None:
        raise FileNotFoundError(
            "EvEMTBench labels file not found. Checked: "
            + ", ".join(str(p) for p in candidates)
        )
    return found


def _preprocessed_root_dir(config: MainConfig) -> Path:
    """Return/create the output root for preprocessed EvEMTBench artifacts."""
    # Test the string, not the Path: Path("") is truthy, so an empty setting would
    # never reach the legacy fallback below.
    preprocessed_dir = str(getattr(config.dataset, "preprocessed_directory", "") or "")
    raw_name = str(getattr(config.dataset, "raw_foldername", "") or "")

    if preprocessed_dir and raw_name:
        out = Path(preprocessed_dir) / raw_name
    else:
        # Legacy fallback mirrors older scripts.
        tmp_dir = Path(str(getattr(config.dataset, "tmp_data_directory", "") or ""))
        out = tmp_dir / f"{config.dataset.topology}_preprocessed"

    out.mkdir(parents=True, exist_ok=True)
    return out


def _preprocessed_tar_path(config: MainConfig) -> Path:
    preprocessed_dir = str(getattr(config.dataset, "preprocessed_directory", "") or "")
    raw_name = str(getattr(config.dataset, "raw_foldername", "") or "")

    if preprocessed_dir and raw_name:
        Path(preprocessed_dir).mkdir(parents=True, exist_ok=True)
        return Path(preprocessed_dir) / f"{raw_name}_preprocessed.tar"

    return Path(str(config.dataset.dataset_directory)) / f"{config.dataset.topology}_preprocessed.tar"


# ---------------------------------------------------------------------------
# Header parsing and standardization
# ---------------------------------------------------------------------------


def get_output_file_name(file: str, topology: str) -> str:
    """Map ``result123.csv`` to ``123_sample_<topology>.pkl``."""
    base_name = Path(file).name.replace(".csv", "")
    base_name = base_name.replace("result", "")
    return f"{base_name}_sample_{topology}.pkl"


def _bus_to_id(raw_bus: str) -> str:
    """Normalize measured-at bus for the shared output column template.

    Examples
    --------
    MainBus10 -> 10
    Bus20     -> 20
    Bus20LV   -> 20LV

    If a future export has a non-standard bus name, return it unchanged so the
    pipeline remains traceable instead of silently dropping information.
    """
    bus = str(raw_bus)
    m = re.match(r"^MainBus(?P<id>.+)$", bus)
    if m:
        return m.group("id")
    m = re.match(r"^Bus(?P<id>.+)$", bus)
    if m:
        return m.group("id")
    return bus


def _require_configured_type(ftype: str, config: MainConfig) -> None:
    """Warn if the emitted canonical type is not listed in feeder_types."""
    configured = set(getattr(config.dataset, "feeder_types", []) or [])
    if configured and ftype not in configured:
        logger.warning(
            "Canonical feature type %r is not listed in config.dataset.feeder_types=%s. "
            "The column will still be emitted, but the config should be updated.",
            ftype,
            sorted(configured),
        )


def _parse_feeder_ieee39(
    top_label: str,
    regex: re.Pattern[str],
    config: MainConfig,
) -> Tuple[str, str, str, str]:
    """Parse the top-level EvEMTBench CSV header.

    Parameters
    ----------
    top_label:
        Top-level header string, e.g. ``Cub_4\\pex_MainBus10_MainLn10-11``.
    regex:
        Dataset-configured regex with named groups ``mainbus`` and ``element``.
    config:
        Full Hydra/dataclass config.

    Returns
    -------
    tuple
        ``(bus, canonical_type, canonical_id, raw_element)``.
    """
    m = regex.fullmatch(top_label)
    if not m:
        raise ValueError(
            f"EvEMTBench top header {top_label!r} did not match feeder_regex={regex.pattern!r}"
        )

    if top_label == "PodesResult":
        return "global", "PodesResult", "PodesResult", "PodesResult"

    groups = m.groupdict()
    raw_bus = str(groups.get("mainbus") or "")
    raw_element = str(groups.get("element") or "")
    bus = _bus_to_id(raw_bus)

    line_match = _LINE_RE.match(raw_element)
    if line_match:
        frm = line_match.group("from_bus")
        to = line_match.group("to_bus")
        circuit = line_match.group("circuit") or ""
        ftype = "Line"
        fid = f"{frm}-{to}{circuit}"
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    trf_match = _TRF_RE.match(raw_element)
    if trf_match:
        ftype = "Transformer"
        fid = trf_match.group("trf_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    load_match = _LOAD_RE.match(raw_element)
    if load_match:
        ftype = "Load"
        fid = load_match.group("load_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    gen_match = _GEN_RE.match(raw_element)
    if gen_match:
        ftype = "Generator"
        fid = gen_match.group("gen_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    cap_match = _CAPBANK_RE.match(raw_element)
    if cap_match:
        ftype = "CapBank"
        fid = cap_match.group("cap_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    ext_match = _EXTGRID_RE.match(raw_element)
    if ext_match:
        # "ExtGrid" is the element type the channel descriptor (C-META-2) and the
        # "ext_grid" feature group recognise; "ExternalGrid" matched neither.
        ftype = "ExtGrid"
        fid = ext_match.group("extgrid_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    wind_match = _WIND_RE.match(raw_element)
    if wind_match:
        ftype = "Wind"
        fid = wind_match.group("wind_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element
    
    ibr_match = _IBR_RE.match(raw_element)
    if ibr_match:
        ftype = "IBR"
        fid = ibr_match.group("ibr_id")
        _require_configured_type(ftype, config)
        return bus, ftype, fid, raw_element

    ftype = "Other"
    fid = raw_element
    _require_configured_type(ftype, config)
    logger.debug(
        "EvEMTBench element %r at bus %r was not recognized; emitting Other_%s.",
        raw_element,
        raw_bus,
        fid,
    )
    return bus, ftype, fid, raw_element


def _parse_pf_subheader(
    sub_label: str,
    sub_regex: re.Pattern[str],
    config: MainConfig,
) -> Tuple[str, str, str]:
    """Parse EvEMTBench subheaders such as ``c:Isec:A in A``.

    Returns ``(quantity, phase, unit)`` where quantity and phase are mapped via
    the dataset config, e.g. ``Isec -> Isec`` or ``Isec -> cur`` depending on
    ``quantity_map``.
    """
    s = re.sub(r"\s+", " ", str(sub_label).strip())
    m = sub_regex.fullmatch(s)
    if not m:
        raise ValueError(
            f"EvEMTBench subheader {sub_label!r} did not match sub_regex={sub_regex.pattern!r}"
        )

    groups = m.groupdict()
    qty_raw = groups.get("quantity")
    phase_raw = groups.get("phase")
    unit = groups.get("unit")

    if not qty_raw or not phase_raw or not unit:
        raise ValueError(
            f"EvEMTBench subheader {sub_label!r} is missing quantity/phase/unit. "
            f"Captured groups: {groups}"
        )

    units_allowed = set(config.dataset.units_allowed)
    quantity_map = dict(config.dataset.quantity_map)
    phase_map = dict(config.dataset.phase_map)

    if unit not in units_allowed:
        raise ValueError(
            f"Invalid EvEMTBench unit {unit!r} in subheader {sub_label!r}. "
            f"Allowed units: {sorted(units_allowed)}"
        )

    if qty_raw not in quantity_map:
        raise ValueError(
            f"Invalid EvEMTBench quantity {qty_raw!r} in subheader {sub_label!r}. "
            f"Allowed quantities: {sorted(quantity_map)}"
        )

    if phase_raw not in phase_map:
        raise ValueError(
            f"Invalid EvEMTBench phase {phase_raw!r} in subheader {sub_label!r}. "
            f"Allowed phases: {sorted(phase_map)}"
        )

    return quantity_map[qty_raw], phase_map[phase_raw], str(unit)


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

        bus, ftype, fid, _ = _parse_feeder_ieee39(
            top_label=top_clean,
            regex=feeder_regex,
            config=config,
        )
        qty, phase, unit = _parse_pf_subheader(
            sub_label=sub_clean,
            sub_regex=sub_regex,
            config=config,
        )
        out_name = make_output_name(ftype, fid, bus, qty, phase, unit)
        new_cols.append(out_name)

    if len(new_cols) != len(set(new_cols)):
        duplicates = sorted({c for c in new_cols if new_cols.count(c) > 1})
        raise ValueError(
            "Standardized EvEMTBench column names are not unique. First duplicates: "
            f"{duplicates[:20]}"
        )
    return tuple(new_cols)


def standardize_columns(
    df: pd.DataFrame, config: MainConfig, *, column_names: ColumnNameLookup | None = None
) -> pd.DataFrame:
    """Convert two-row EvEMTBench headers to the shared flat column convention."""
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        raise ValueError("EvEMTBench preprocessing expects a 2-level MultiIndex header.")

    header = tuple(df.columns)
    names = _standardized_column_names(header, config) if column_names is None else column_names(header)
    out = df.copy()
    out.columns = pd.Index(names, dtype=str)
    logger.debug("Standardized %d EvEMTBench columns.", len(names))
    return out


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------


def process_file(
    input_file_path: str | Path,
    output_file_path: str | Path,
    config: MainConfig,
    *,
    column_names: ColumnNameLookup | None = None,
) -> str:
    """Preprocess a single EvEMTBench CSV file.

    Returns a status string for caller-side tallying:
    ``"written"`` (pickle written), ``"invalid"`` (validation failed, skipped),
    or ``"read_error"`` (CSV could not be read).
    """
    input_file_path = str(input_file_path)
    output_file_path = str(output_file_path)

    try:
        df = pd.read_csv(
            input_file_path,
            sep=config.dataset.seperator,  # kept as-is to match existing config spelling
            encoding=config.dataset.encoding,
            decimal=config.dataset.decimal,
            header=[0, 1],
        )
    except Exception as exc:
        logger.error("Failed to read EvEMTBench CSV %s: %s", input_file_path, exc)
        return "read_error"

    validation_result = validate_dataframe(df, config)
    if not validation_result.ok:
        logger.warning(
            "Validation failed for EvEMTBench file %s: structure_ok=%s, "
            "timestamp_ok=%s, measurements_ok=%s. Skipping this file.",
            input_file_path,
            validation_result.structure_ok,
            validation_result.timestamp_ok,
            validation_result.measurements_ok,
        )
        return "invalid"

    standardized_df = standardize_columns(df, config, column_names=column_names)
    atomic_to_pickle(standardized_df, output_file_path)
    logger.debug("Wrote preprocessed EvEMTBench pickle: %s", output_file_path)
    return "written"


def prepare_preprocessed_dir(config: MainConfig, copy_labels: bool = True) -> Tuple[Path, Path]:
    """Create output directory and (optionally) copy labels next to preprocessed data.

    copy_labels=False is used by sharded array workers to avoid concurrent
    label copies racing on the same destination; the finalize stage copies them.
    """
    preprocessed_root = _preprocessed_root_dir(config)
    preprocessed_data_dir = preprocessed_root / "preprocessed_data"
    preprocessed_data_dir.mkdir(parents=True, exist_ok=True)

    if copy_labels:
        src_labels_file = _raw_labels_file(config)
        dst_labels_file = preprocessed_root / config.dataset.labels_filename
        shutil.copy2(src_labels_file, dst_labels_file)
        logger.info("Copied EvEMTBench labels %s -> %s", src_labels_file, dst_labels_file)

    return preprocessed_root, preprocessed_data_dir


def _skipped_inputs_changed(config: MainConfig) -> bool:
    """True if a raw file left out of the tar has changed; False when no raw data is staged."""
    try:
        return skipped_files_changed(_preprocessed_tar_path(config), _raw_data_dir(config))
    except FileNotFoundError:
        return False


def process_files_sequentially(config: MainConfig) -> None:
    """Preprocess all EvEMTBench raw CSV files and create a tar archive."""
    topology = config.dataset.topology
    logger.info("[evemtbench] Processing topology=%s", topology)

    # Shard mode: a Slurm-array worker processes only files[PP_FILE_START:PP_FILE_END].
    # It must NOT short-circuit on an existing tar and must NOT tar/cleanup at the
    # end — the finalize (non-shard) run does that once all shards are done.
    pp_start_env = os.environ.get("PP_FILE_START")
    pp_end_env = os.environ.get("PP_FILE_END")
    # An empty string (e.g. the finalize stage exporting PP_FILE_START="") means
    # "not set" — treat only non-empty values as a real shard request, else the
    # finalize run wrongly enters shard mode and skips tar creation.
    shard_mode = bool(pp_start_env) or bool(pp_end_env)

    preprocessed_tar_file_path = _preprocessed_tar_path(config)
    if not shard_mode and preprocessed_tar_file_path.exists():
        try:
            # Full member read raises on a truncated/corrupt archive (hardened).
            with tarfile.open(preprocessed_tar_file_path) as tf:
                pkl_members = [m for m in tf.getmembers() if m.name.endswith(".pkl")]
            if pkl_members and _skipped_inputs_changed(config):
                logger.warning(
                    "Raw files left out of %s have changed. Reprocessing.",
                    preprocessed_tar_file_path,
                )
            elif pkl_members:
                logger.info(
                    "Preprocessed tar %s already exists (valid, %d pkl files). Skipping.",
                    preprocessed_tar_file_path,
                    len(pkl_members),
                )
                return
            else:
                logger.warning(
                    "Preprocessed tar %s exists but contains no pkl files. Reprocessing.",
                    preprocessed_tar_file_path,
                )
        except Exception as exc:
            logger.warning(
                "Tar %s failed integrity check (%s). Removing and reprocessing.",
                preprocessed_tar_file_path,
                exc,
            )
            try:
                preprocessed_tar_file_path.unlink()
            except Exception:
                pass

    raw_data_dir = _raw_data_dir(config)
    files = sorted(
        f
        for f in raw_data_dir.iterdir()
        if f.is_file() and f.name.lower().endswith(config.dataset.file_ending)
    )
    if not files:
        raise FileNotFoundError(
            f"No EvEMTBench input {config.dataset.file_ending} files found in {raw_data_dir}"
        )
    n_total = len(files)

    shard_start = 0
    if shard_mode:
        shard_start = int(pp_start_env) if pp_start_env else 0
        shard_end = int(pp_end_env) if pp_end_env else n_total
        files = files[shard_start:shard_end]
        logger.info(
            "[evemtbench] SHARD mode: processing files[%d:%d] of %d (%d files this shard)",
            shard_start, shard_end, n_total, len(files),
        )
    else:
        logger.info("Found %d EvEMTBench CSV files in %s", n_total, raw_data_dir)

    # In shard mode only shard 0 copies labels (avoid concurrent-copy races);
    # the finalize run copies them anyway before tarring.
    preprocessed_root_dir, preprocessed_data_dir = prepare_preprocessed_dir(
        config, copy_labels=(not shard_mode or shard_start == 0)
    )
    logger.info("EvEMTBench preprocessed data directory: %s", preprocessed_data_dir)

    # Per-file outcome tally so the run asserts (rather than infers) what happened;
    # tqdm is disabled in batch logs, so log periodic progress at INFO too.
    n_files = len(files)
    progress_every = 200
    counts = {"written": 0, "skipped_existing": 0, "invalid": 0, "read_error": 0}
    skipped: dict[str, list[Path]] = {"invalid": [], "read_error": []}
    # A run uses one dataset configuration. Cache only the ordered header and names.
    column_names = lru_cache(maxsize=32)(partial(_standardized_column_names, config=config))
    for i, input_path in enumerate(
        tqdm(files, desc="Preprocessing EvEMTBench", disable=not sys.stdout.isatty()), start=1
    ):
        output_path = preprocessed_data_dir / get_output_file_name(input_path.name, topology)
        if output_path.exists():
            logger.debug("Skipping already processed EvEMTBench file: %s", output_path)
            counts["skipped_existing"] += 1
        else:
            outcome = process_file(input_path, output_path, config, column_names=column_names)
            counts[outcome] += 1
            if outcome in skipped:
                skipped[outcome].append(input_path)
        if i % progress_every == 0 or i == n_files:
            logger.info("[evemtbench] Progress: %d/%d files processed", i, n_files)

    logger.info(
        "[evemtbench] Preprocessing summary: written=%d skipped_existing=%d "
        "skipped_invalid=%d read_failed=%d (of %d total)",
        counts["written"],
        counts["skipped_existing"],
        counts["invalid"],
        counts["read_error"],
        n_files,
    )

    if shard_mode:
        # The finalize run sees every file without an output again and records it.
        if skipped["read_error"]:
            record_skipped_files(preprocessed_tar_file_path, skipped["read_error"], [])
        logger.info(
            "[evemtbench] shard [%d:%d] complete; skipping tar/cleanup (finalize stage handles it).",
            shard_start, shard_start + len(files),
        )
        return

    record_skipped_files(preprocessed_tar_file_path, skipped["read_error"], skipped["invalid"])

    labels_path = preprocessed_root_dir / config.dataset.labels_filename
    content_paths: list[str] = []
    if labels_path.is_file():
        content_paths.append(str(labels_path))
    else:
        logger.warning("EvEMTBench labels file missing from preprocessed output: %s", labels_path)

    if preprocessed_data_dir.is_dir():
        content_paths.append(str(preprocessed_data_dir))
    else:
        logger.warning("EvEMTBench preprocessed_data directory missing: %s", preprocessed_data_dir)

    if not content_paths:
        logger.warning("No EvEMTBench paths collected for tar archive from %s", preprocessed_root_dir)
        return

    preprocessed_tar_file_path.parent.mkdir(parents=True, exist_ok=True)
    create_tar_archive(content_paths, str(preprocessed_tar_file_path), compress=False)
    logger.info("EvEMTBench tar archive created at: %s", preprocessed_tar_file_path)

    # Keep only the tar on persistent storage: drop the now-redundant extracted
    # directory (preprocessed_data/ + labels) once the archive is written.
    if preprocessed_tar_file_path.is_file() and preprocessed_tar_file_path.stat().st_size > 0:
        shutil.rmtree(preprocessed_root_dir, ignore_errors=True)
        logger.info("Removed redundant preprocessed directory: %s", preprocessed_root_dir)
    else:
        logger.warning(
            "Tar %s missing or empty; keeping preprocessed directory %s",
            preprocessed_tar_file_path,
            preprocessed_root_dir,
        )


def run_preprocessing_evemtbench(config: MainConfig) -> None:
    """Entry point used by ``preprocessing.py`` for the EvEMTBench PowerFactory topologies."""
    logger.info("[evemtbench] Starting preprocessing for topology=%s", config.dataset.topology)
    process_files_sequentially(config)
    logger.info("[evemtbench] Completed preprocessing for topology=%s", config.dataset.topology)
