# src/gridwaveforms/preprocessing_sim_data_multigrid.py
"""
Preprocessing for the EvEMTBench **multi_grid** family (e.g. ``Template20kV``).

Unlike the single-grid benchmark datasets, one multi_grid tarball contains MANY distinct grid
topologies ("graphs"). We do NOT build the (per-graph, variable-size) GLOBAL view. Instead we
produce the portable **double-ended LINE view**: each physical line contributes its two
end-cubicles concatenated to exactly 12 channels (3 currents + 3 voltages per end, current-first).

Raw header grammar (two-row PowerFactory EMT header):
    top:  Cubicle(k)\\pex_MainBus{bus}_MainLn_{from}_{to}_{circuit}   (a line appears at BOTH ends)
    sub:  c:Isec:{A,B,C} in A / c:Usec:{A,B,C} in V

This module reads one ``result{N}.csv`` and returns a single DataFrame holding, per detected
line, 12 channel columns named ``Line{a}-{b}-{c}__{generic}`` (see :data:`GENERIC_LINE_CHANNELS`)
plus the time column. The per-line/per-graph identity is resolved to labels later by
``create_line_windows`` (which knows each result's ``general/grid_graph``). Keeping this module
label-agnostic means it depends only on the raw signal files.

Output layout (matches the existing per-episode convention consumed by ``get_preprocessed_data``):
    <preprocessed_directory>/<raw_foldername>/preprocessed_data/{result_idx}_sample_<topology>.pkl
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import natsort
import numpy as np
import pandas as pd

from gridwaveforms.config import MainConfig
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.preprocessing_helper import (
    atomic_to_pickle,
    record_skipped_files,
    require_readable,
    to_str_clean,
)

logger = logging.getLogger(__name__)

# Canonical per-end channel names (current-first, matching the raw c:Isec/c:Usec order).
# The physical line/bus identity is intentionally NOT encoded here — it lives in the labels —
# so the 12-channel layout is identical for every line across every graph (a portable line view).
_ENDS: Tuple[str, str] = ("EndA", "EndB")
_QTYS: Tuple[Tuple[str, str], ...] = (("Isec", "A"), ("Usec", "V"))
_PHASES: Tuple[str, str, str] = ("L1", "L2", "L3")

GENERIC_LINE_CHANNELS: List[str] = [
    f"{end}_{qty}_{phase}_{unit}"
    for end in _ENDS
    for (qty, unit) in _QTYS
    for phase in _PHASES
]
# -> EndA_Isec_L1_A, EndA_Isec_L2_A, EndA_Isec_L3_A, EndA_Usec_L1_V, EndA_Usec_L2_V,
#    EndA_Usec_L3_V, EndB_Isec_L1_A, ... EndB_Usec_L3_V   (12 total = 2 cubicles x 6)

CHANNELS_PER_END = 6
CHANNELS_PER_LINE = 12
_LINE_COL_SEP = "__"  # separates the line id prefix from the generic channel name


@dataclass(frozen=True)
class LineKey:
    """A physical line identified by its two bus endpoints and circuit index."""

    bus_a: int  # lower bus index (End A)
    bus_b: int  # higher bus index (End B)
    circuit: int

    @property
    def line_id(self) -> str:
        return f"{self.bus_a}-{self.bus_b}-{self.circuit}"

    def col_prefix(self) -> str:
        return f"Line{self.line_id}"


def _bus_index(mainbus: str) -> Optional[int]:
    """'MainBus10' / 'Bus10IBR' -> 10; None if no integer present."""
    m = re.search(r"(\d+)", str(mainbus))
    return int(m.group(1)) if m else None


def _compile(config: MainConfig) -> Tuple[re.Pattern, re.Pattern, re.Pattern, Dict[str, str]]:
    feeder_re = re.compile(config.dataset.feeder_regex)
    line_re = re.compile(config.dataset.line_regex)
    sub_re = re.compile(config.dataset.sub_regex)
    phase_map = dict(config.dataset.phase_map)
    return feeder_re, line_re, sub_re, phase_map


def _parse_top(top: str, feeder_re: re.Pattern) -> Optional[Tuple[str, str, str]]:
    """Return (cubicle, mainbus, element) for a measurement top-label, or None (e.g. time col)."""
    m = feeder_re.match(to_str_clean(top))
    if not m:
        return None
    gd = m.groupdict()
    mainbus, element = gd.get("mainbus"), gd.get("element")
    if not mainbus or not element:
        return None  # PodesResult / EvemtResult (the time column)
    return gd.get("cubicle") or "", mainbus, element


def _parse_sub(
    sub: str, sub_re: re.Pattern, phase_map: Dict[str, str]
) -> Optional[Tuple[str, str, str]]:
    """Return (quantity, phase_tag, unit) e.g. ('Isec','L1','A'); None for the time sub-label."""
    m = sub_re.match(to_str_clean(sub))
    if not m:
        return None
    gd = m.groupdict()
    qty, phase, unit = gd.get("quantity"), gd.get("phase"), gd.get("unit")
    if not (qty and phase and unit):
        return None
    if phase not in phase_map:
        raise ValueError(f"Phase {phase!r} not in phase_map for sub-label {sub!r}")
    return qty, phase_map[phase], unit


def _find_time_column(df: pd.DataFrame, config: MainConfig):
    """Locate the (top, sub) time column in a two-row MultiIndex header."""
    top_target = to_str_clean(config.dataset.time_top_label)
    sub_target = to_str_clean(config.dataset.expected_name)
    for col in df.columns:
        top, sub = col
        if to_str_clean(top) == top_target and to_str_clean(sub).startswith(sub_target):
            return col
    raise KeyError(
        f"Time column ({top_target!r}, {sub_target!r}) not found in header. "
        f"First columns: {list(df.columns)[:3]}"
    )


def detect_sampling_frequency(df: pd.DataFrame, config: MainConfig) -> float:
    """Median 1/dt of the time column (Hz). Robust to occasional duplicate timestamps."""
    time_col = _find_time_column(df, config)
    t = pd.to_numeric(df[time_col], errors="coerce").dropna().to_numpy(dtype=float)
    if t.size < 3:
        raise ValueError("Too few time samples to detect sampling frequency.")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError(f"Non-positive median dt={dt!r}; time column not increasing.")
    return 1.0 / dt


def _collect_line_channels(
    df: pd.DataFrame, config: MainConfig
) -> Tuple[Dict[LineKey, Dict[str, pd.Series]], List[str]]:
    """
    Group measurement columns into per-line channel maps.

    Returns
    -------
    lines : dict[LineKey, dict[generic_channel_name, Series]]
        Only lines observed at both endpoints with a full 6-channel cubicle per end are kept.
    skipped : list[str]
        Human-readable reasons for lines that were dropped (wrong endpoint count, etc.).
    """
    feeder_re, line_re, sub_re, phase_map = _compile(config)

    # raw[line_key][end]["<qty>_<phase>_<unit>"] = Series
    raw: Dict[LineKey, Dict[str, Dict[str, pd.Series]]] = {}
    # remember the raw endpoint buses seen per (from,to,circuit) to validate the pair
    seen_ends: Dict[Tuple[int, int, int], set] = {}

    for col in df.columns:
        top, sub = col
        parsed_top = _parse_top(top, feeder_re)
        if parsed_top is None:
            continue  # time column
        _, mainbus, element = parsed_top

        lm = line_re.match(element)
        if lm is None:
            continue  # non-line element (Transformer / Load / IBR / ExtGrid / NeutralPoint)

        frm = int(lm.group("from_bus"))
        to = int(lm.group("to_bus"))
        circuit = int(lm.group("circuit"))
        meas_bus = _bus_index(mainbus)
        if meas_bus is None:
            continue

        key = LineKey(bus_a=min(frm, to), bus_b=max(frm, to), circuit=circuit)
        seen_ends.setdefault((key.bus_a, key.bus_b, key.circuit), set()).add(meas_bus)

        if meas_bus == key.bus_a:
            end = "EndA"
        elif meas_bus == key.bus_b:
            end = "EndB"
        else:
            # cubicle measured at a bus that is not one of the line's endpoints
            continue

        parsed_sub = _parse_sub(sub, sub_re, phase_map)
        if parsed_sub is None:
            continue
        qty, phase, unit = parsed_sub
        chan = f"{qty}_{phase}_{unit}"  # e.g. Isec_L1_A
        raw.setdefault(key, {}).setdefault(end, {})[chan] = df[col]

    lines: Dict[LineKey, Dict[str, pd.Series]] = {}
    skipped: List[str] = []
    for key, ends in raw.items():
        if set(ends) != {"EndA", "EndB"}:
            skipped.append(
                f"{key.line_id}: endpoints present={sorted(ends)} "
                f"(measured buses={sorted(seen_ends.get((key.bus_a, key.bus_b, key.circuit), []))})"
            )
            continue
        generic: Dict[str, pd.Series] = {}
        ok = True
        for end in ("EndA", "EndB"):
            for (qty, unit) in _QTYS:
                for phase in _PHASES:
                    chan = f"{qty}_{phase}_{unit}"
                    if chan not in ends[end]:
                        ok = False
                        skipped.append(f"{key.line_id}: {end} missing channel {chan}")
                        break
                    generic[f"{end}_{chan}"] = ends[end][chan]
                if not ok:
                    break
            if not ok:
                break
        if ok:
            lines[key] = generic

    return lines, skipped


def process_result_csv(csv_path: str, config: MainConfig) -> pd.DataFrame:
    """
    Read one raw ``result{N}.csv`` and return a per-line DataFrame.

    Columns: ``time_s`` + for each detected double-ended line, 12 columns named
    ``Line{a}-{b}-{c}__{generic}`` where ``generic`` iterates :data:`GENERIC_LINE_CHANNELS`.
    Returns an empty DataFrame if no complete double-ended line is found.
    """
    df = pd.read_csv(
        csv_path,
        sep=config.dataset.seperator,
        decimal=config.dataset.decimal,
        encoding=config.dataset.encoding,
        header=[0, 1],
    )

    time_col = _find_time_column(df, config)
    time_series = pd.to_numeric(df[time_col], errors="coerce")

    lines, skipped = _collect_line_channels(df, config)
    if skipped:
        logger.debug("[%s] skipped %d line(s): %s", os.path.basename(csv_path), len(skipped), skipped)
    if not lines:
        logger.warning("[%s] no complete double-ended line found.", os.path.basename(csv_path))
        return pd.DataFrame()

    out: Dict[str, pd.Series] = {TIME_OUTPUT_NAME: time_series.astype(np.float64)}
    for key in sorted(lines, key=lambda k: (k.bus_a, k.bus_b, k.circuit)):
        prefix = key.col_prefix()
        generic = lines[key]
        for gen_name in GENERIC_LINE_CHANNELS:
            out[f"{prefix}{_LINE_COL_SEP}{gen_name}"] = pd.to_numeric(
                generic[gen_name], errors="coerce"
            ).astype(np.float32)

    result = pd.DataFrame(out)
    logger.info(
        "[%s] extracted %d line(s) -> %d channel columns (+time).",
        os.path.basename(csv_path),
        len(lines),
        result.shape[1] - 1,
    )
    return result


def split_line_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Map ``line_id`` -> ordered list of its 12 columns in a per-result preprocessed DataFrame."""
    by_line: Dict[str, List[str]] = {}
    for col in df.columns:
        if col == TIME_OUTPUT_NAME or _LINE_COL_SEP not in col:
            continue
        prefix, _ = col.split(_LINE_COL_SEP, 1)
        line_id = prefix[len("Line"):] if prefix.startswith("Line") else prefix
        by_line.setdefault(line_id, []).append(col)
    return by_line


# ------------------------------------------------------------------ #
# Directory-level driver (used by the CLI, the SLURM job, and tests)
# ------------------------------------------------------------------ #

def _result_index(filename: str) -> int:
    m = re.match(r"result(\d+)\.csv$", os.path.basename(filename))
    if not m:
        raise ValueError(f"Cannot parse result index from {filename!r}")
    return int(m.group(1))


def output_pkl_name(result_idx: int, topology: str) -> str:
    return f"{result_idx}_sample_{topology}.pkl"


def preprocess_directory(
    data_dir: str,
    out_dir: str,
    config: MainConfig,
    result_ids: Optional[List[int]] = None,
    overwrite: bool = False,
) -> List[int]:
    """
    Preprocess raw ``result{N}.csv`` files in ``data_dir`` into per-result line pickles in
    ``out_dir``. If ``result_ids`` is given, only those indices are processed (subset runs).
    Returns the list of successfully written result indices. Files that cannot be processed
    raise after the remaining ones are written. A full run lists files without a complete
    line in ``<out_dir>.skipped.json``.
    """
    os.makedirs(out_dir, exist_ok=True)
    files = natsort.natsorted(
        f for f in os.listdir(data_dir)
        if re.match(r"result\d+\.csv$", f) and os.path.isfile(os.path.join(data_dir, f))
    )
    if result_ids is not None:
        wanted = set(result_ids)
        files = [f for f in files if _result_index(f) in wanted]
    if not files:
        raise FileNotFoundError(f"No matching result*.csv in {data_dir}")

    logger.info("Preprocessing %d result file(s) from %s -> %s", len(files), data_dir, out_dir)
    written: List[int] = []
    failed: List[str] = []
    without_lines: List[str] = []
    for f in files:
        idx = _result_index(f)
        out_path = os.path.join(out_dir, output_pkl_name(idx, config.dataset.topology))
        if os.path.exists(out_path) and not overwrite:
            logger.debug("Skipping existing %s", out_path)
            written.append(idx)
            continue
        try:
            df = process_result_csv(os.path.join(data_dir, f), config)
        except Exception:
            logger.exception("Failed to process %s", f)
            failed.append(os.path.join(data_dir, f))
            continue
        if df.empty:
            logger.warning("No lines extracted from %s; skipping.", f)
            without_lines.append(os.path.join(data_dir, f))
            continue
        atomic_to_pickle(df, out_path)
        written.append(idx)
    logger.info("Wrote %d per-result line pickle(s).", len(written))
    require_readable(failed)
    # A subset run does not know about the other files, so it leaves their record alone.
    if result_ids is None:
        record_skipped_files(out_dir, without_lines)
    return written


def _resolve_dirs(config: MainConfig) -> Tuple[str, str]:
    """Resolve (raw data dir, preprocessed-data output dir) for the configured dataset."""
    raw_foldername = config.dataset.raw_foldername
    # Prefer an already-extracted raw tree; fall back to tmp/<raw_foldername>.
    candidates = [
        os.path.join(config.dataset.raw_directory, raw_foldername, config.dataset.data_samples_foldername),
        os.path.join(config.dataset.tmp_data_directory, raw_foldername, config.dataset.data_samples_foldername),
        config.dataset.data_directory,
    ]
    data_dir = next((c for c in candidates if c and os.path.isdir(c)), candidates[0])
    out_dir = os.path.join(
        config.dataset.preprocessed_directory, raw_foldername, "preprocessed_data"
    )
    return data_dir, out_dir


def run_preprocessing_multigrid(config: MainConfig) -> None:
    """Entry point used by the shared dispatcher / CLI."""
    data_dir, out_dir = _resolve_dirs(config)
    logger.info("[multigrid] data_dir=%s out_dir=%s", data_dir, out_dir)
    preprocess_directory(data_dir, out_dir, config)


try:
    import hydra

    @hydra.main(version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml")
    def _main(config: MainConfig) -> None:  # pragma: no cover - CLI wrapper
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        run_preprocessing_multigrid(config)

    if __name__ == "__main__":
        _main()
except ImportError:  # pragma: no cover - hydra always present in the runtime env
    pass
