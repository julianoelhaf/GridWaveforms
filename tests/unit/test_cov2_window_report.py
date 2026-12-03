"""Additional tests for ``gridwaveforms.window_report``.

Complements ``test_window_report.py``: the shape taken from the feature metadata
(rather than the file-size fallback), inconsistency reporting, label tables that lack
the optional columns, and both command-line entry points.
"""

from __future__ import annotations

import os
import runpy
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import window_report as wr
from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.windows_helper import generate_paths

FS = 9600
WL = 0.02
L = round(WL * FS)
FEATURE_NAMES = [
    f"End{end}_{qty}_L{phase}_{unit}"
    for end in ("A", "B")
    for qty, unit in (("Isec", "A"), ("Usec", "V"))
    for phase in (1, 2, 3)
]
F = len(FEATURE_NAMES)


def _config(windows_dir, raw_folder="DoubleLine", topo="hv_double_line_110kv"):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            windows_directory=str(windows_dir),
            raw_foldername=raw_folder,
            topology=topo,
            dataset_directory=str(windows_dir),
            sampling_frequency=FS,
        ),
        window_extraction=SimpleNamespace(
            window_length=WL, step_length_seconds=0.005, windows_local_dir="wl"
        ),
    )


def _write_set(cfg, y: pd.DataFrame, *, n_x=None, l_x=L, meta=True):
    """Write X (+ optional feature metadata) and y for ``cfg``; X holds ``n_x`` windows."""
    x_path, y_path = generate_paths(cfg)
    n_x = len(y) if n_x is None else n_x
    np.memmap(x_path, dtype=np.float32, mode="w+", shape=(n_x, l_x, F)).flush()
    if meta:
        save_feature_metadata(
            x_path, shape=(n_x, l_x, F), dtype="float32", feature_names=FEATURE_NAMES
        )
    y.to_parquet(y_path, index=False)
    return x_path, y_path


def _labels(n=6):
    return pd.DataFrame(
        {
            "sample_id": [0, 0, 0, 1, 1, 2][:n],
            "status": ["clean", "fault_start", "in_fault", "clean", "clean", "clean"][:n],
            "y_event_present": [0, 1, 1, 0, 0, 0][:n],
            "extra_column": np.arange(n),
        }
    )


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


# --------------------------------------------------------------------------- #
# per-config report
# --------------------------------------------------------------------------- #


def test_shape_and_stats_come_from_metadata(tmp_path):
    cfg = _config(tmp_path)
    x_path, _ = _write_set(cfg, _labels())
    rp = wr.generate_window_report(cfg)
    assert rp == x_path.replace("X_", "window_report_", 1).replace(".raw", ".md")
    txt = _read(rp)
    assert f"- X shape: `(6, {L}, {F})`" in txt
    assert "- X shape consistent with y: `True`" in txt
    assert "- number of episodes: `3`" in txt
    assert "- min windows per episode: `1`" in txt
    assert "- max windows per episode: `3`" in txt
    assert "- mean windows per episode: `2.00`" in txt
    assert "- dataset family: `evemtbench`" in txt
    assert "### `status`" in txt and "| `clean` | 4 |" in txt
    assert "### `y_event_present`" in txt
    assert "extra_column" not in txt  # only known label columns are tabulated


@pytest.mark.parametrize("n_x, l_x", [(5, L), (6, L - 1)])
def test_metadata_that_disagrees_with_y_is_reported(tmp_path, n_x, l_x):
    cfg = _config(tmp_path)
    _write_set(cfg, _labels(), n_x=n_x, l_x=l_x)
    assert "- X shape consistent with y: `False`" in _read(wr.generate_window_report(cfg))


def test_file_size_fallback_detects_a_truncated_x(tmp_path):
    cfg = _config(tmp_path)
    x_path, _ = _write_set(cfg, _labels(), meta=False)
    with open(x_path, "r+b") as fh:
        fh.truncate(os.path.getsize(x_path) - 4)
    txt = _read(wr.generate_window_report(cfg))
    assert "- X shape consistent with y: `False`" in txt


def test_report_without_sample_id_or_known_labels(tmp_path):
    cfg = _config(tmp_path)
    _write_set(cfg, pd.DataFrame({"something_else": [1, 2, 3]}))
    txt = _read(wr.generate_window_report(cfg))
    assert "- number of episodes: `not available (missing sample_id column)`" in txt
    assert "No known label columns found in y." in txt
    assert "- total windows: `3`" in txt


def test_only_report_columns_are_read_from_parquet(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    _write_set(cfg, _labels())
    calls = []
    real = pd.read_parquet

    def spy(path, *args, **kwargs):
        calls.append(kwargs.get("columns"))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(wr.pd, "read_parquet", spy)
    wr.generate_window_report(cfg)
    assert calls[-1] is not None and "extra_column" not in calls[-1]


# --------------------------------------------------------------------------- #
# overall report
# --------------------------------------------------------------------------- #


def test_overall_report_marks_missing_columns(tmp_path):
    full = _config(tmp_path, "Full", "hv_double_line_110kv")
    sparse = _config(tmp_path, "Sparse", "hv_testgrid_110kv")
    y_full = _labels().assign(
        event_type=["no_event", "flt", "flt", "no_event", "no_event", "no_event"],
        y_fault_present=[0, 1, 1, 0, 0, 0],
        y_switch_present=[0] * 6,
    )
    _write_set(full, y_full)
    _write_set(sparse, pd.DataFrame({"status": ["clean", "clean"]}))

    txt = _read(wr.generate_overall_report(str(tmp_path)))
    assert "| `Full` | `hv_double_line_110kv` | 6 | 3 | 4 | 2 | 2 | 0 |" in txt
    assert "| `Sparse` | `hv_testgrid_110kv` | 2 | — | — | — | — | — |" in txt
    # totals skip the unknown cells instead of failing on None
    assert "| **TOTAL (2 sets)** |  | **8** | **3** | **4** | **2** | **2** | **0** |" in txt


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #


def test_main_overall_prints_the_report_path(tmp_path, capsys):
    _write_set(_config(tmp_path), _labels())
    out = tmp_path / "all.md"
    wr._main_overall(["--overall", "--windows-dir", str(tmp_path), "--out", str(out)])
    assert capsys.readouterr().out.strip() == str(out)
    assert "TOTAL (1 sets)" in _read(out)


def test_main_overall_requires_a_windows_dir(capsys):
    with pytest.raises(SystemExit) as exc:
        wr._main_overall(["--overall"])
    assert exc.value.code == 2
    assert "--windows-dir" in capsys.readouterr().err


def test_main_single_writes_the_per_config_report(tmp_path):
    cfg = _config(tmp_path)
    x_path, _ = _write_set(cfg, _labels())
    wr._main_single.__wrapped__(cfg)  # the function under the Hydra decorator
    assert os.path.exists(x_path.replace("X_", "window_report_", 1).replace(".raw", ".md"))


def test_module_entry_point_dispatches_overall_mode(tmp_path, monkeypatch, capsys):
    _write_set(_config(tmp_path), _labels())
    monkeypatch.setattr(sys, "argv", ["window_report", "--overall", "--windows-dir", str(tmp_path)])
    with warnings.catch_warnings():
        # runpy warns that the module is already imported; that is expected here
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("gridwaveforms.window_report", run_name="__main__")
    assert capsys.readouterr().out.strip() == str(tmp_path / "overall_window_report.md")
