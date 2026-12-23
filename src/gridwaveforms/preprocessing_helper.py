# file: gridwaveforms/preprocessing_helper.py
import json
import re
import os
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Union

import pandas as pd

from gridwaveforms.config import MainConfig
from gridwaveforms.constants import OUTPUT_NAME_TEMPLATE
from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)

RawHeader = tuple[tuple[str, str], ...]
ColumnNameLookup = Callable[[RawHeader], tuple[str, ...]]

@dataclass
class ValidationResult:
    """
    Structured result of DataFrame validation.

    Attributes
    ----------
    ok : bool
        True if all validation checks passed.
    structure_ok : bool
        Result of `validate_dataframe_structure`.
    timestamp_ok : bool
        Result of `validate_timestamp_column`.
    measurements_ok : bool
        Result of `validate_measurement_columns`.
    """

    ok: bool
    structure_ok: bool
    timestamp_ok: bool
    measurements_ok: bool


def validate_dataframe_structure(df: pd.DataFrame, config: MainConfig) -> bool:
    """
    Validate that the number of DataFrame columns (including MultiIndex pairs)
    matches the expected pattern: (n_columns - n_non_measurement) is divisible
    by the configured `multiple_of`.

    Parameters
    ----------
    df : pd.DataFrame
        Input measurement DataFrame.
    config : MainConfig
        Global configuration (expects dataset.multiple_of and dataset.additional).

    Returns
    -------
    bool
        True if the structure is valid, False otherwise.
    """
    multiple_of = config.dataset.multiple_of
    n_non_measurement = config.dataset.additional

    n_cols = len(df.columns)
    if (n_cols - n_non_measurement) % multiple_of != 0:
        logger.debug(
            "[validate_dataframe_structure] Column count mismatch: "
            f"{n_cols} columns found, not conforming to "
            f"(cols - {n_non_measurement}) % {multiple_of} == 0"
        )
        return False
    return True


# ============================================
#  PUBLIC INTERFACE
# ============================================


def validate_timestamp_column(df: pd.DataFrame, config: MainConfig) -> bool:
    """
    Validate timestamp column for PowerFactory exports.

    Uses config.dataset.expected_start_time to handle both:
    - negative start time (e.g. -0.1 s, PowerFactory default pre-fault window)
    - zero start time (0.0 s, newer datasets)

    Checks:
    - finds the timestamp column via (time_top_label, expected_name / candidates)
    - numeric + strictly increasing
    - sampling interval ~ 1 / sampling_frequency
    - start time ~ expected_start_time
    - end time ~ expected_start_time + duration
    - sample count ~ duration / dt + 1
    """
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        logger.debug(
            "[validate_timestamp_column] Columns are not a 2-level MultiIndex."
        )
        return False

    fs = float(config.dataset.sampling_frequency)
    dur_exp = float(config.dataset.duration)
    t_start_exp = float(config.dataset.expected_start_time)
    t_end_exp = t_start_exp + dur_exp

    if fs <= 0 or dur_exp <= 0:
        logger.debug(
            "[validate_timestamp_column] Invalid config: sampling_frequency=%s, duration=%s",
            fs,
            dur_exp,
        )
        return False

    dt_exp = 1.0 / fs

    def clean(x: object) -> str:
        """Normalize header text (spaces, trailing .1/.2)."""
        s = re.sub(r"\s+", " ", str(x)).strip()
        return re.sub(r"\.(\d+)$", "", s)

    top_target = clean(config.dataset.time_top_label)
    primary_sub = clean(getattr(config.dataset, "expected_name", ""))

    sub_candidates = [primary_sub, "b:tnow in s", "time", "time_s", "t"]

    # --- 1) Find timestamp column ---
    ts = None
    for top, sub in df.columns:
        top_c, sub_c = clean(top), clean(sub)
        if top_c == top_target and any(
            sub_c.startswith(c) for c in sub_candidates if c
        ):
            ts = df[(top, sub)]
            logger.debug(
                "[validate_timestamp_column] Using timestamp column (%r, %r)", top, sub
            )
            break

    if ts is None:
        logger.debug("[validate_timestamp_column] No matching timestamp column found.")
        return False

    # --- 2) Numeric conversion & minimal length ---
    s = pd.to_numeric(ts, errors="coerce").dropna()
    if len(s) < 3:
        logger.debug(
            "[validate_timestamp_column] Too few valid timestamp entries: %d", len(s)
        )
        return False

    # --- 3) Monotonicity & dt check ---
    if not s.is_monotonic_increasing:
        logger.debug(
            "[validate_timestamp_column] Timestamp series is not monotonically increasing."
        )
        return False

    diff_series = s.diff().iloc[1:].astype(float)
    if (diff_series <= 0).any():
        logger.debug(
            "[validate_timestamp_column] Timestamp differences are non-positive."
        )
        return False

    dt = float(diff_series.median())
    # allow ~0.5% deviation (covers 0.000156 vs 0.00015625 etc.)
    tol_dt = max(1e-9, 5e-3 * dt_exp)
    if abs(dt - dt_exp) > tol_dt:
        logger.debug(
            "[validate_timestamp_column] Sampling interval mismatch: dt=%s, expected=%s (tol=%s)",
            dt,
            dt_exp,
            tol_dt,
        )
        return False

    # --- 4) Start / end time checks ---
    t0 = float(s.iloc[0])
    t_end = float(s.iloc[-1])

    tol_start = 2 * dt_exp
    if abs(t0 - t_start_exp) > tol_start:
        logger.debug(
            "[validate_timestamp_column] Start time mismatch: got=%.6f, expected=%.6f (tol=%.6f)",
            t0,
            t_start_exp,
            tol_start,
        )
        return False

    tol_end = 2 * dt_exp
    if abs(t_end - t_end_exp) > tol_end:
        logger.debug(
            "[validate_timestamp_column] End time mismatch: got=%.6f, expected=%.6f (tol=%.6f)",
            t_end,
            t_end_exp,
            tol_end,
        )
        return False

    # --- 5) Sample count check (handles negative start via total span) ---
    n = len(s)
    total_time = t_end_exp - t_start_exp  # if t_start_exp < 0, this adds its magnitude
    n_exp = int(round(total_time / dt_exp)) + 1

    if abs(n - n_exp) > 1:
        logger.debug(
            "[validate_timestamp_column] Sample count mismatch: n=%d, expected≈%d",
            n,
            n_exp,
        )
        return False

    return True


def validate_dataframe(df: pd.DataFrame, config: MainConfig) -> ValidationResult:
    """
    Run all DataFrame validation checks and return a structured result.

    Parameters
    ----------
    df : pd.DataFrame
        Input measurement DataFrame.
    config : MainConfig
        Global configuration used by the individual validation functions.

    Returns
    -------
    ValidationResult
        Structured result with per-check booleans and an overall flag.
    """
    structure_ok = validate_dataframe_structure(df, config)
    timestamp_ok = validate_timestamp_column(df, config)
    measurements_ok = validate_measurement_columns(df, config)

    ok = structure_ok and timestamp_ok and measurements_ok
    return ValidationResult(
        ok=ok,
        structure_ok=structure_ok,
        timestamp_ok=timestamp_ok,
        measurements_ok=measurements_ok,
    )


def clean(s: str) -> str:
    """
    Normalize column header text by collapsing whitespace and stripping
    leading/trailing spaces. Does not remove any suffixes such as ``.1``.
    """
    return re.sub(r"\s+", " ", str(s)).strip()


def validate_measurement_columns(df: pd.DataFrame, config: MainConfig) -> bool:
    """
    Validate measurement column headers using patterns from the configuration.

    This function assumes:
    - A 2-level column MultiIndex: (top_label, sub_label).
    - Exactly one time column: ``(time_top_label, expected_name)``.
    - All other columns represent measurements and must match the configured
      feeder and sublabel regex patterns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 2-level column MultiIndex.
    config : MainConfig
        Global configuration. Must provide:

        - ``dataset.time_top_label`` : str
        - ``dataset.expected_name`` : str
        - ``dataset.feeder_regex`` : str (regex used with ``re.fullmatch``)
        - ``dataset.sub_regex`` : str (regex used with ``re.fullmatch``)


    Returns
    -------
    bool
        True if all time and measurement columns match the expected patterns,
        False otherwise.
    """

    # Require 2-level MultiIndex
    if not (isinstance(df.columns, pd.MultiIndex) and df.columns.nlevels == 2):
        logger.debug(
            "[validate_measurement_columns] Columns are not a 2-level MultiIndex."
        )
        return False

    # --- read ALL strings/patterns from config (no defaults) ---
    time_top = clean(config.dataset.time_top_label)
    time_sub = clean(config.dataset.expected_name)
    feeder_pat = config.dataset.feeder_regex  # e.g., r"^(OHL|Cable)(\d+[ab])$"
    sub_pat = config.dataset.sub_regex  # e.g., r"^[nm]:...(kV|kA)$"

    try:
        feeder_re = re.compile(feeder_pat)
        sub_re = re.compile(sub_pat)
    except re.error as e:
        logger.error("[validate_measurement_columns] Invalid regex in config: %s", e)
        return False

    bad = 0
    for top, sub in df.columns:
        top_c, sub_c = clean(top), clean(sub)

        if top_c == time_top:
            # Only ONE valid sub label; must match exactly
            if sub_c != time_sub:
                bad += 1
                if bad <= 10:
                    logger.debug(
                        "[validate_measurement_columns] Invalid time sublabel: (%r, %r) != %r",
                        top,
                        sub,
                        time_sub,
                    )
            continue

        # Non-time: must match feeder pattern + measurement sub pattern
        if not feeder_re.fullmatch(top_c):
            bad += 1
            if bad <= 10:
                logger.debug(
                    f"[validate_measurement_columns] Top not matching feeder_regex: {(top, sub)}\n Feeder regex: {feeder_pat}\n Cleaned top: {top_c}"
                )

            continue

        if not sub_re.fullmatch(sub_c):
            bad += 1
            if bad <= 10:
                logger.debug(
                    f"[validate_measurement_columns] Sub not matching sub_regex: {(top, sub)}"
                )

    if bad:
        logger.debug(f"[validate_measurement_columns] Total invalid columns: {bad}")
        return False
    return True


# ---- internal utils ----


def to_str_clean(value: object) -> str:
    """
    Normalize any value to a single-spaced, stripped string (case-sensitive).
    PowerFactory exports sometimes contain odd whitespace; this ensures stable matching
    without altering letter case.
    """
    if value is None:
        return ""
    s = str(value)
    return " ".join(s.split()).strip()


def make_output_name(
    ftype: str, fid: str, bus: str, qty: str, phase: str, unit: str
) -> str:
    """
    Compose a standardized output column name.

    Parameters
    ----------
    ftype : str
        Feeder type or element type (e.g., ``"Line"`` or ``"Trafo"``).
    fid : str
        Element identifier, e.g. ``"01_02"``.
    bus : str
        Bus identifier string.
    qty : str
        Quantity code (e.g., ``"cur"`` for current, ``"vol"`` for voltage).
    phase : str
        Phase label (e.g., ``"L1"``, ``"L2"``, ``"L3"``, or ``"0"``).
    unit : str
        Engineering unit (e.g., ``"A"``, ``"V"``).

    Returns
    -------
    str
        Formatted column name according to ``OUTPUT_NAME_TEMPLATE``.
    """
    return OUTPUT_NAME_TEMPLATE.format(
        type=ftype, id=fid, bus=bus, qty=qty, phase=phase, unit=unit
    )


# ---- public API ----


def atomic_to_pickle(df: pd.DataFrame, path: Union[str, os.PathLike]) -> None:
    """
    Pickle ``df`` to ``path`` so that ``path`` only ever holds a complete file.

    The frame is written to ``<path>.tmp.<pid>`` and renamed into place. A job killed
    mid-write leaves only the temp file, which does not end in ``.pkl`` and is therefore
    neither skipped as "already processed" nor read as an episode.
    """
    path = str(path)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        df.to_pickle(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def skipped_files_path(output_path: Union[str, os.PathLike]) -> Path:
    """Where the raw files left out of ``output_path`` are listed."""
    return Path(f"{output_path}.skipped.json")


def require_readable(unreadable: Iterable[Union[str, os.PathLike]]) -> None:
    """
    Raise if raw files could not be read. Call this before the output is written.

    An unreadable file is usually an interrupted copy, so the run fails and can be
    repeated once the file is repaired; episodes already written are kept.
    """
    unreadable = [Path(p) for p in unreadable]
    if unreadable:
        raise RuntimeError(
            f"{len(unreadable)} raw file(s) could not be read: "
            f"{[p.name for p in unreadable[:10]]}. Repair or remove them and run again."
        )


def record_skipped_files(
    output_path: Union[str, os.PathLike], invalid: Iterable[Union[str, os.PathLike]]
) -> None:
    """
    List the raw files that failed validation, with their size, next to ``output_path``.

    :func:`skipped_files_changed` compares the sizes later. Call this only once the
    output is in place: until then the previous record still describes it.
    """
    record = skipped_files_path(output_path)
    sizes = {Path(p).name: os.path.getsize(p) for p in invalid}
    if not sizes:
        record.unlink(missing_ok=True)
        return
    logger.warning("%d raw file(s) failed validation; listed in %s", len(sizes), record)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(sizes, indent=2), encoding="utf-8")


def skipped_files_changed(
    output_path: Union[str, os.PathLike], raw_dir: Union[str, os.PathLike]
) -> bool:
    """True if a raw file left out of ``output_path`` has changed size since then."""
    record = skipped_files_path(output_path)
    if not record.exists():
        return False
    sizes = json.loads(record.read_text(encoding="utf-8"))
    paths = {Path(raw_dir) / name: size for name, size in sizes.items()}
    return any(p.is_file() and p.stat().st_size != size for p, size in paths.items())


def create_tar_archive(
    files: List[str],
    tar_path: str,
    compress: bool = False,
    follow_symlinks: bool = False,
) -> None:
    """
    Create a tar (or tar.gz) archive containing specified files and directories.

    Parameters
    ----------
    files : list of str
        Paths to files or directories to include in the archive. Individual files
        are filtered by extension (``.csv``, ``.pkl``, ``.npz``). Directories are
        added recursively as-is.
    tar_path : str
        Output tar archive path.
    compress : bool, optional
        If True, creates a gzip-compressed ``.tar.gz`` archive. Default is False.
    follow_symlinks : bool, optional
        If True, follows symlinks and stores the target files/directories.
        If False, symlinks are skipped. Default is False.

    Raises
    ------
    OSError
        If writing the tar file fails. In this case, any partially-created
        archive is removed if possible.
    ValueError
        If an archive already at ``tar_path`` holds episodes the new one lacks.
    """
    if not files:
        logger.warning(
            "No input files provided. Tar archive '%s' will NOT be created.",
            tar_path,
        )
        return

    tar_mode = "w:gz" if compress else "w"
    allowed_suffixes = {".csv", ".pkl"}

    # Write to a temp file and atomically rename only after a full integrity
    # read succeeds. A crash/timeout mid-tar then leaves only an untrusted
    # ".tmp" — never a truncated archive at the real path, and never deletes a
    # pre-existing good tar.
    tmp_path = f"{tar_path}.tmp.{os.getpid()}"

    logger.info(
        "Creating tar archive at '%s' (via %s) compression=%s, follow_symlinks=%s",
        tar_path,
        tmp_path,
        compress,
        follow_symlinks,
    )

    any_pkl_added = False
    try:
        with tarfile.open(tmp_path, tar_mode, dereference=follow_symlinks) as tar:
            for f in files:
                file_path = Path(f)

                # Skip symlinks if follow_symlinks is False
                if file_path.is_symlink() and not follow_symlinks:
                    logger.warning("Skipping symlink: %s", file_path)
                    continue

                if file_path.is_dir():
                    # Mark that we have .pkl if any .pkl appears under this directory
                    if any(file_path.rglob("*.pkl")):
                        any_pkl_added = True

                    logger.info("Added directory: %s", file_path)
                    tar.add(file_path, arcname=file_path.name)

                elif file_path.is_file() and file_path.suffix in allowed_suffixes:
                    logger.info("Added file: %s", file_path)
                    tar.add(file_path, arcname=file_path.name)
                    if file_path.suffix == ".pkl":
                        any_pkl_added = True

                else:
                    logger.warning(
                        "Skipping unsupported or non-existent path: %s", file_path
                    )

        if not any_pkl_added:
            logger.warning(
                "No '.pkl' files were added. Tar archive '%s' will NOT be created.",
                tar_path,
            )
            Path(tmp_path).unlink(missing_ok=True)
            return

        # Integrity check: a full member read raises on a truncated archive.
        with tarfile.open(tmp_path) as verify:
            new_episodes = {n for n in verify.getnames() if n.endswith(".pkl")}
        n_pkl = len(new_episodes)
        if n_pkl == 0:
            raise OSError(f"validation found no .pkl members in {tmp_path}")

        # Raw files may be only partly staged; never drop episodes that are already archived.
        try:
            with tarfile.open(tar_path) as old:
                old_episodes = {n for n in old.getnames() if n.endswith(".pkl")}
        except (FileNotFoundError, tarfile.TarError):
            old_episodes = set()
        lost = sorted(old_episodes - new_episodes)
        if lost:
            raise ValueError(
                f"{tar_path} holds {len(lost)} episode(s) missing from this run, "
                f"e.g. {lost[:5]}. Stage all raw files and run again, or delete the archive first."
            )

        os.replace(tmp_path, tar_path)  # atomic
        logger.info("Tar archive created successfully at '%s' (%d pkl members)",
                    tar_path, n_pkl)

    except Exception as e:
        logger.error("Failed to create tar archive '%s': %s", tar_path, e)
        # Only ever remove our temp file; never touch a pre-existing real tar.
        Path(tmp_path).unlink(missing_ok=True)
        raise
