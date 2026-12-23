"""Standalone window QA report generation.

This module owns the Markdown QA report for windowed datasets. It provides two
entry points:

* :func:`generate_window_report` — per-config report for a single windowed
  dataset. It is called automatically at the end of the window-creation
  pipeline (``create_windows.py``) and can be regenerated standalone via the
  Hydra CLI::

      python -m gridwaveforms.window_report dataset=hv_double_line_110kv

* :func:`generate_overall_report` — scans a windows root directory for every
  ``y_*.parquet`` window set it can find and emits one combined Markdown
  report. Run it standalone with::

      python -m gridwaveforms.window_report --overall --windows-dir /path/to/windows

"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Optional

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gridwaveforms.config import MainConfig
from gridwaveforms.timing import resolve_timing
from gridwaveforms.families import dataset_family
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows_helper import generate_paths

logger = get_logger(__name__)


# Columns the report cares about (loaded selectively from the parquet).
_REPORT_COLUMNS = [
    "sample_id",
    "status",
    "event_family",
    "event_type",
    "y_event_present",
    "y_fault_present",
    "y_fault_category",
    "y_fault_line",
    "y_fault_location",
    "y_is_grounded",
    "y_phase_A",
    "y_phase_B",
    "y_phase_C",
    "y_switch_present",
    "y_switch_category",
    "y_switch_action",
    "y_switch_target_bus",
]


def generate_window_report(
    config: MainConfig,
    y: Optional[pd.DataFrame] = None,
    report_path: Optional[str] = None,
) -> str:
    """
    Generate a Markdown QA report for a completed window extraction run.

    Pass ``y`` when the caller already holds the labels DataFrame to avoid
    reading the parquet file a second time.  When ``y`` is ``None`` the
    parquet is loaded with a column filter (only the columns needed for the
    report are read).
    """
    X_path, y_path = generate_paths(config)

    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Cannot generate window report; y file not found: {y_path}")

    if y is None:
        parquet_cols = _parquet_columns(y_path)
        cols_to_load = [c for c in _REPORT_COLUMNS if c in parquet_cols] or None
        y = pd.read_parquet(y_path, columns=cols_to_load)
        y.reset_index(drop=True, inplace=True)

    if len(y) == 0:
        raise ValueError("Cannot generate window report; y contains zero rows.")

    timing = resolve_timing(config)
    window_length_samples = timing.window_samples
    step_info = (
        f"- mode: `{timing.mode}` (one window per eligible episode)"
        if timing.step_seconds is None else f"- step length: `{timing.step_seconds}` seconds"
    )

    # Derive X shape from the metadata file (written by save_feature_metadata)
    # without mapping the raw data into memory.  Fall back to arithmetic from
    # the file size when the metadata file is absent (e.g. old runs).
    x_shape: tuple[int, int, int]
    x_matches_y: bool
    try:
        meta = load_feature_metadata(X_path)
        N_meta, L_meta, F_meta = meta["shape"]
        x_shape = (len(y), window_length_samples, F_meta)
        x_matches_y = (N_meta == len(y)) and (L_meta == window_length_samples)
    except Exception:
        size_bytes = os.path.getsize(X_path)
        itemsize = np.dtype(np.float32).itemsize
        denom = len(y) * window_length_samples * itemsize
        F_meta = size_bytes // denom if denom else 0
        x_shape = (len(y), window_length_samples, F_meta)
        x_matches_y = denom > 0 and (size_bytes % denom) == 0

    if report_path is None:
        directory, name = os.path.split(X_path)
        name = name.replace("X_", "window_report_", 1).replace(".raw", ".md")
        report_path = os.path.join(directory, name)

    output_dir = os.path.dirname(report_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Build report as section strings, joined by double newlines.
    # ------------------------------------------------------------------
    sections: list[str] = []

    sections.append("# Window Extraction QA Report")

    sections.append(
        "## 1. Basic run information\n"
        "\n"
        f"- dataset family: `{dataset_family(config.dataset.topology).value}`\n"
        f"- topology: `{config.dataset.topology}`\n"
        f"- raw folder: `{getattr(config.dataset, 'raw_foldername', '')}`\n"
        f"- dataset directory: `{config.dataset.dataset_directory}`\n"
        f"- windows directory: `{os.path.dirname(X_path)}`\n"
        f"- window length: `{timing.window_seconds}` seconds\n"
        f"{step_info}\n"
        f"- X path: `{X_path}`\n"
        f"- y path: `{y_path}`\n"
        f"- report path: `{report_path}`"
    )

    sections.append(
        "## 2. Final dataset size\n"
        "\n"
        f"- X shape: `{x_shape}`\n"
        f"- number of rows in y: `{len(y)}`\n"
        f"- X shape consistent with y: `{x_matches_y}`"
    )

    if "sample_id" in y.columns:
        wpe = y.groupby("sample_id").size()
        stats = (
            f"- number of episodes: `{wpe.shape[0]}`\n"
            f"- min windows per episode: `{int(wpe.min())}`\n"
            f"- max windows per episode: `{int(wpe.max())}`\n"
            f"- mean windows per episode: `{wpe.mean():.2f}`"
        )
    else:
        stats = (
            "- number of episodes: `not available (missing sample_id column)`\n"
            "- min / max / mean windows per episode: `not available`"
        )

    sections.append(
        "## 3. Window statistics\n"
        "\n"
        f"- total windows: `{len(y)}`\n"
        f"{stats}"
    )

    label_cols = [c for c in _REPORT_COLUMNS if c in y.columns and c != "sample_id"]
    if not label_cols:
        sections.append("## 4. Label distribution\n\nNo known label columns found in y.")
    else:
        dist_parts = ["## 4. Label distribution"]
        for col in label_cols:
            counts = y[col].value_counts(dropna=False).head(50)
            if counts.empty:
                dist_parts.append(f"### `{col}`\n\n_No values found._")
                continue
            rows = "\n".join(f"| `{v}` | {int(c)} |" for v, c in counts.items())
            dist_parts.append(f"### `{col}`\n\n| value | count |\n| --- | ---: |\n{rows}")
        sections.append("\n\n".join(dist_parts))

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(sections) + "\n")

    logger.info("Wrote window QA report → %s", report_path)

    return report_path


# ======================================================================
#  Overall report — aggregate across all discovered window sets
# ======================================================================
def _parquet_columns(y_path: str) -> list:
    """
    Column names of a parquet file, read from its schema without loading data.

    ``pd.read_parquet(path, columns=[]).columns`` is always empty, so the selective
    loads below used to fall back to reading every column.
    """
    return list(pq.read_schema(y_path).names)


def _summarize_window_set(y_path: str) -> dict:
    """Read one ``y_*.parquet`` and return a one-row summary dict."""
    parquet_cols = _parquet_columns(y_path)
    cols = [c for c in _REPORT_COLUMNS if c in parquet_cols] or None
    y = pd.read_parquet(y_path, columns=cols)

    folder = os.path.basename(os.path.dirname(y_path))
    # filename layout: y_<topology>_W<...>_S<...>.parquet
    fname = os.path.basename(y_path)
    topology = fname[2:].rsplit("_W", 1)[0] if fname.startswith("y_") else fname

    def _sum(col: str) -> Optional[int]:
        return int(y[col].sum()) if col in y.columns else None

    n_episodes = int(y["sample_id"].nunique()) if "sample_id" in y.columns else None
    n_no_event = (
        int((y["event_type"].astype(str) == "no_event").sum())
        if "event_type" in y.columns
        else None
    )

    return {
        "dataset": folder,
        "topology": topology,
        "total_windows": len(y),
        "episodes": n_episodes,
        "no_event_windows": n_no_event,
        "event_present": _sum("y_event_present"),
        "fault_present": _sum("y_fault_present"),
        "switch_present": _sum("y_switch_present"),
        "y_path": y_path,
    }


def generate_overall_report(
    windows_dir: str,
    output_path: Optional[str] = None,
) -> str:
    """
    Summarize global window sets under ``windows_dir`` in one Markdown report.
    Derived relay labels repeat each source window once per relay.

    Returns the path to the written report.
    """
    if not os.path.isdir(windows_dir):
        raise FileNotFoundError(f"windows directory not found: {windows_dir}")

    y_paths = sorted(
        path
        for path in glob.glob(os.path.join(windows_dir, "*", "y_*.parquet"))
        if not path.endswith("_local.parquet")
    )
    if not y_paths:
        raise FileNotFoundError(f"No 'y_*.parquet' window sets found under {windows_dir}")

    rows = [_summarize_window_set(p) for p in y_paths]

    if output_path is None:
        output_path = os.path.join(windows_dir, "overall_window_report.md")

    def _cell(v) -> str:
        return "—" if v is None else str(v)

    header = (
        "| dataset | topology | total windows | episodes | no_event | "
        "event_present | fault_present | switch_present |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    body = "\n".join(
        f"| `{r['dataset']}` | `{r['topology']}` | {r['total_windows']} | "
        f"{_cell(r['episodes'])} | {_cell(r['no_event_windows'])} | "
        f"{_cell(r['event_present'])} | {_cell(r['fault_present'])} | "
        f"{_cell(r['switch_present'])} |"
        for r in rows
    )

    def _total(key: str) -> int:
        return sum(r[key] for r in rows if r[key] is not None)

    totals = (
        f"| **TOTAL ({len(rows)} sets)** |  | **{_total('total_windows')}** | "
        f"**{_total('episodes')}** | **{_total('no_event_windows')}** | "
        f"**{_total('event_present')}** | **{_total('fault_present')}** | "
        f"**{_total('switch_present')}** |"
    )

    report = (
        "# Overall Window Report\n\n"
        f"Scanned: `{windows_dir}`\n\n"
        f"Window sets found: {len(rows)}\n\n"
        "## Per-dataset summary\n\n"
        f"{header}\n{body}\n{totals}\n"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Wrote overall window report → %s (%d window sets)", output_path, len(rows))
    return output_path


# ======================================================================
#  CLI
# ======================================================================
@hydra.main(version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml")
def _main_single(config: MainConfig) -> None:
    """Regenerate the per-config window report from existing windowed output."""
    path = generate_window_report(config)
    logger.info("Window report written: %s", path)


def _main_overall(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m gridwaveforms.window_report",
        description="Generate a combined report across all found window sets.",
    )
    parser.add_argument("--overall", action="store_true", help="run in overall mode")
    parser.add_argument(
        "--windows-dir",
        required=True,
        help="root directory containing <dataset>/y_*.parquet window sets",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output path (default: <windows-dir>/overall_window_report.md)",
    )
    args = parser.parse_args(argv)
    path = generate_overall_report(args.windows_dir, args.out)
    print(path)


if __name__ == "__main__":
    # Branch before Hydra consumes argv: "--overall" selects the cross-dataset
    # report (argparse), otherwise run the Hydra single-config entrypoint.
    if "--overall" in sys.argv[1:]:
        _main_overall(sys.argv[1:])
    else:
        _main_single()
