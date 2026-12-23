"""Unit tests for the standalone window-report module (gridwaveforms.window_report).

Covers both entry points:
  * generate_window_report  — per-config report (y=None reads parquet; y passed
    in; missing-y and empty-y error paths)
  * generate_overall_report — combined report across discovered window sets
"""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.window_report import generate_overall_report, generate_window_report
from gridwaveforms.windows_helper import generate_paths


def _make_config(windows_dir, raw_folder, topo="hv_double_line_110kv",
                 sf=9600, wl=0.02, sl=0.005):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            windows_directory=str(windows_dir),
            raw_foldername=raw_folder,
            topology=topo,
            dataset_directory=str(windows_dir),
            sampling_frequency=sf,
        ),
        window_extraction=SimpleNamespace(
            window_length=wl,
            step_length_seconds=sl,
            windows_local_dir="wl",
        ),
    )


def _build_window_set(windows_dir, raw_folder, topo, n_no_event=4, n_fault=4, F=5):
    """Create a minimal but valid X.raw + y.parquet pair via generate_paths."""
    cfg = _make_config(windows_dir, raw_folder, topo=topo)
    x_path, y_path = generate_paths(cfg)
    L = round(cfg.window_extraction.window_length * cfg.dataset.sampling_frequency)
    n = n_no_event + n_fault
    np.memmap(x_path, dtype=np.float32, mode="w+", shape=(n, L, F)).flush()
    y = pd.DataFrame(
        {
            "sample_id": list(range(n)),
            "status": ["clean"] * n_no_event + ["in_fault"] * n_fault,
            "event_type": ["no_event"] * n_no_event + ["flt_3ph_shc"] * n_fault,
            "y_event_present": [0] * n_no_event + [1] * n_fault,
            "y_fault_present": [0] * n_no_event + [1] * n_fault,
            "y_switch_present": [0] * n,
        }
    )
    y.to_parquet(y_path, index=False)
    return cfg, x_path, y_path


# ---------------------------------------------------------------- per-config
def test_window_report_reads_parquet_when_y_is_none(tmp_path):
    cfg, _x, _y = _build_window_set(tmp_path / "windows", "DoubleLine",
                                    "hv_double_line_110kv")
    rp = generate_window_report(cfg)
    assert os.path.exists(rp)
    txt = open(rp, encoding="utf-8").read()
    assert "# Window Extraction QA Report" in txt
    assert "Label distribution" in txt
    assert "no_event" in txt
    # File-size fallback should still find X consistent with y.
    assert "X shape consistent with y: `True`" in txt


def test_window_report_accepts_supplied_y(tmp_path):
    cfg, _x, y_path = _build_window_set(tmp_path / "windows", "TestGrid110kV",
                                        "hv_testgrid_110kv")
    rp = generate_window_report(cfg, y=pd.read_parquet(y_path))
    assert os.path.exists(rp)
    assert "hv_testgrid_110kv" in open(rp, encoding="utf-8").read()


def test_window_report_custom_report_path(tmp_path):
    cfg, _x, _y = _build_window_set(tmp_path / "windows", "DoubleLine",
                                    "hv_double_line_110kv")
    out = tmp_path / "custom_report.md"
    rp = generate_window_report(cfg, report_path=str(out))
    assert rp == str(out) and out.exists()


def test_window_report_missing_y_raises(tmp_path):
    cfg = _make_config(tmp_path / "windows", "Missing", "hv_double_line_110kv")
    with pytest.raises(FileNotFoundError):
        generate_window_report(cfg)


def test_window_report_empty_y_raises(tmp_path):
    cfg = _make_config(tmp_path / "windows", "Empty", "hv_double_line_110kv")
    _x, y_path = generate_paths(cfg)
    pd.DataFrame({"sample_id": [], "event_type": []}).to_parquet(y_path, index=False)
    with pytest.raises(ValueError):
        generate_window_report(cfg)


# ---------------------------------------------------------------- overall
def test_overall_report_aggregates_all_sets(tmp_path):
    wd = tmp_path / "windows"
    _build_window_set(wd, "DoubleLine", "hv_double_line_110kv", n_no_event=4, n_fault=4)
    _build_window_set(wd, "TestGrid110kV", "hv_testgrid_110kv", n_no_event=2, n_fault=6)
    op = generate_overall_report(str(wd))
    assert os.path.exists(op)
    txt = open(op, encoding="utf-8").read()
    assert "# Overall Window Report" in txt
    assert "DoubleLine" in txt and "hv_double_line_110kv" in txt
    assert "TestGrid110kV" in txt and "hv_testgrid_110kv" in txt
    assert "TOTAL (2 sets)" in txt
    # totals: 8 + 8 windows, 4 + 2 no_event
    assert "**16**" in txt


def test_overall_report_custom_output_path(tmp_path):
    wd = tmp_path / "windows"
    _build_window_set(wd, "DoubleLine", "hv_double_line_110kv")
    out = tmp_path / "combined.md"
    op = generate_overall_report(str(wd), str(out))
    assert op == str(out) and out.exists()


def test_overall_report_no_sets_raises(tmp_path):
    empty = tmp_path / "empty_windows"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        generate_overall_report(str(empty))


def test_overall_report_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_overall_report(str(tmp_path / "does_not_exist"))


def test_overall_report_excludes_derived_relay_labels(tmp_path):
    _, _, global_labels = _build_window_set(
        tmp_path, "DoubleLine", "hv_double_line_90kv", n_no_event=1, n_fault=2
    )
    labels = pd.read_parquet(global_labels)
    per_relay = labels.loc[labels.index.repeat(8)]
    local_labels = global_labels.removesuffix(".parquet") + "_local.parquet"
    per_relay.to_parquet(local_labels, index=False)

    report = tmp_path / "overall.md"
    generate_overall_report(str(tmp_path), str(report))

    text = report.read_text(encoding="utf-8")
    assert "Window sets found: 1\n" in text
    assert "**3** | **3** | **1** | **2** | **2** | **0** |" in text


def test_window_report_stays_next_to_the_windows(tmp_path):
    windows = tmp_path / "PHOENIX_runs" / "a.raw"
    cfg, x_path, _y = _build_window_set(windows, "DoubleLine", "hv_double_line_110kv")
    assert os.path.dirname(generate_window_report(cfg)) == os.path.dirname(str(x_path))
