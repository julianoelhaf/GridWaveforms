"""Unit tests for the multi_grid double-ended line-view preprocessor.

Covers ``gridwaveforms.preprocessing_sim_data_multigrid``:
  * header parsing with the real regexes from ``config/dataset/mv_template_20kv.yaml``,
  * grouping of cubicle columns into complete double-ended lines (End A = lower bus),
    and every reason a line is dropped (single-ended, missing channel, foreign bus),
  * the per-result DataFrame layout (12 float32 channels per line + float64 time),
  * sampling-frequency detection, the directory driver and directory resolution.

All raw CSVs are synthetic and written to ``tmp_path``.
"""

import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from gridwaveforms import preprocessing_sim_data_multigrid as mg
from gridwaveforms.constants import TIME_OUTPUT_NAME

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_20KV = OmegaConf.load(os.path.join(REPO_ROOT, "src", "gridwaveforms", "conf", "dataset", "mv_template_20kv.yaml"))

TIME_TOP = "EvemtResult"
TIME_SUB = "b:tnow in s"
N = 6
FS = 9600.0
# Per-end sub-labels in the raw (current-first) order.
END_SUBS = [f"c:{q}:{p} in {u}" for q, u in (("Isec", "A"), ("Usec", "V")) for p in "ABC"]


def _cfg(tmp_path=None, **overrides):
    """A dataset config carrying the real 20 kV header grammar and tmp_path directories."""
    root = str(tmp_path) if tmp_path is not None else "/nonexistent"
    ds = dict(
        topology=str(CFG_20KV.topology),
        raw_foldername=str(CFG_20KV.raw_foldername),
        feeder_regex=str(CFG_20KV.feeder_regex),
        line_regex=str(CFG_20KV.line_regex),
        sub_regex=str(CFG_20KV.sub_regex),
        phase_map=dict(CFG_20KV.phase_map),
        time_top_label=str(CFG_20KV.time_top_label),
        expected_name=str(CFG_20KV.expected_name),
        seperator=",",
        decimal=".",
        encoding="utf-8",
        data_samples_foldername="data",
        raw_directory=os.path.join(root, "raw"),
        tmp_data_directory=os.path.join(root, "tmp"),
        data_directory=os.path.join(root, "flat"),
        preprocessed_directory=os.path.join(root, "pre"),
    )
    ds.update(overrides)
    return SimpleNamespace(dataset=SimpleNamespace(**ds))


def _cub(k, bus, element, subs=END_SUBS):
    top = f"Cubicle({k})\\pex_{bus}_{element}"
    return [(top, s) for s in subs]


def _write_csv(path, columns, n=N, fs=FS):
    """Write a two-row-header CSV; column j holds ``1000*j + sample index``."""
    t = np.arange(n) / fs
    header_top = [TIME_TOP] + [c[0] for c in columns]
    header_sub = [TIME_SUB] + [c[1] for c in columns]
    rows = [header_top, header_sub]
    for i in range(n):
        rows.append([repr(float(t[i]))] + [str(1000 * (j + 1) + i) for j in range(len(columns))])
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(",".join(f'"{v}"' for v in r) + "\n")
    return path


def _full_line(frm, to, circuit, k0=1, bus_a=None, bus_b=None):
    el = f"MainLn_{frm}_{to}_{circuit}"
    a = bus_a if bus_a is not None else f"MainBus{frm}"
    b = bus_b if bus_b is not None else f"MainBus{to}"
    return _cub(k0, a, el) + _cub(k0 + 1, b, el)


# --------------------------------------------------------------------------- #
# layout / small helpers
# --------------------------------------------------------------------------- #


def test_generic_channel_layout_is_current_first_end_a_first():
    assert len(mg.GENERIC_LINE_CHANNELS) == mg.CHANNELS_PER_LINE == 2 * mg.CHANNELS_PER_END
    assert mg.GENERIC_LINE_CHANNELS[:3] == ["EndA_Isec_L1_A", "EndA_Isec_L2_A", "EndA_Isec_L3_A"]
    assert mg.GENERIC_LINE_CHANNELS[3] == "EndA_Usec_L1_V"
    assert mg.GENERIC_LINE_CHANNELS[6] == "EndB_Isec_L1_A"
    assert mg.GENERIC_LINE_CHANNELS[-1] == "EndB_Usec_L3_V"


def test_line_key_identity():
    key = mg.LineKey(bus_a=3, bus_b=10, circuit=1)
    assert key.line_id == "3-10-1"
    assert key.col_prefix() == "Line3-10-1"


@pytest.mark.parametrize(
    "label, expected", [("MainBus10", 10), ("Bus7IBR", 7), ("Bus", None), ("", None)]
)
def test_bus_index(label, expected):
    assert mg._bus_index(label) == expected


def test_parse_top_variants():
    feeder_re = mg._compile(_cfg())[0]
    assert mg._parse_top("Cubicle(5)\\pex_MainBus0_MainLn_0_10_0", feeder_re) == (
        "Cubicle(5)",
        "MainBus0",
        "MainLn_0_10_0",
    )
    # the time column matches the regex but carries no bus/element
    assert mg._parse_top("EvemtResult", feeder_re) is None
    # a label outside the grammar is ignored, not an error
    assert mg._parse_top("garbage label", feeder_re) is None


def test_parse_sub_variants():
    _, _, sub_re, phase_map = mg._compile(_cfg())
    assert mg._parse_sub("c:Isec:A in A", sub_re, phase_map) == ("Isec", "L1", "A")
    assert mg._parse_sub("c:Usec:C in V", sub_re, phase_map) == ("Usec", "L3", "V")
    assert mg._parse_sub(TIME_SUB, sub_re, phase_map) is None  # matches, no groups
    assert mg._parse_sub("m:P in W", sub_re, phase_map) is None  # no match


def test_parse_sub_unknown_phase_is_an_error():
    _, _, sub_re, _ = mg._compile(_cfg())
    with pytest.raises(ValueError, match="not in phase_map"):
        mg._parse_sub("c:Isec:C in A", sub_re, {"A": "L1", "B": "L2"})


@pytest.mark.parametrize("name, idx", [("result0.csv", 0), ("/x/y/result123.csv", 123)])
def test_result_index(name, idx):
    assert mg._result_index(name) == idx


@pytest.mark.parametrize("name", ["result.csv", "result1.txt", "res1.csv"])
def test_result_index_rejects_other_names(name):
    with pytest.raises(ValueError, match="Cannot parse result index"):
        mg._result_index(name)


def test_output_pkl_name():
    assert mg.output_pkl_name(7, "mv_template_20kv") == "7_sample_mv_template_20kv.pkl"


def test_split_line_columns_groups_by_line_and_ignores_others():
    df = pd.DataFrame(
        columns=[
            TIME_OUTPUT_NAME,
            "Line0-1-0__EndA_Isec_L1_A",
            "Line0-1-0__EndB_Usec_L3_V",
            "Line1-2-0__EndA_Isec_L1_A",
            "stray",
            "X__y",
        ]
    )
    assert mg.split_line_columns(df) == {
        "0-1-0": ["Line0-1-0__EndA_Isec_L1_A", "Line0-1-0__EndB_Usec_L3_V"],
        "1-2-0": ["Line1-2-0__EndA_Isec_L1_A"],
        "X": ["X__y"],
    }


# --------------------------------------------------------------------------- #
# time column / sampling frequency
# --------------------------------------------------------------------------- #


def _frame(times):
    cols = pd.MultiIndex.from_tuples([(TIME_TOP, TIME_SUB), ("a", "b")])
    return pd.DataFrame({cols[0]: times, cols[1]: np.zeros(len(times))})


def test_detect_sampling_frequency_uses_median_dt():
    t = np.arange(10) / 6400.0
    t = np.insert(t, 5, t[5])  # one duplicated timestamp does not move the median
    assert mg.detect_sampling_frequency(_frame(t), _cfg()) == pytest.approx(6400.0)


def test_detect_sampling_frequency_too_few_samples():
    with pytest.raises(ValueError, match="Too few time samples"):
        mg.detect_sampling_frequency(_frame([0.0, 1.0]), _cfg())


def test_detect_sampling_frequency_non_increasing_time():
    with pytest.raises(ValueError, match="Non-positive median dt"):
        mg.detect_sampling_frequency(_frame([3.0, 2.0, 1.0, 0.0]), _cfg())


def test_missing_time_column_is_reported():
    df = pd.DataFrame({("PodesResult", "b:tnow in s"): [0.0, 1.0]})
    with pytest.raises(KeyError, match="Time column"):
        mg.detect_sampling_frequency(df, _cfg())


# --------------------------------------------------------------------------- #
# process_result_csv
# --------------------------------------------------------------------------- #


def test_process_result_csv_builds_double_ended_lines(tmp_path):
    columns = (
        # complete line, written high bus -> low bus: End A must still be the lower bus (0)
        _cub(1, "MainBus1", "MainLn_1_0_0")
        + _cub(2, "MainBus0", "MainLn_1_0_0")
        # second complete line on a parallel circuit, measured via IBR-style bus labels
        + _full_line(0, 1, 1, k0=3, bus_a="Bus0IBR", bus_b="Bus1IBR")
        # non-line element at a line bus: ignored
        + _cub(9, "MainBus0", "Trf0-0ExtGrid")
    )
    path = _write_csv(tmp_path / "result3.csv", columns)

    df = mg.process_result_csv(str(path), _cfg())

    expected_cols = [TIME_OUTPUT_NAME] + [
        f"Line{lid}__{g}" for lid in ("0-1-0", "0-1-1") for g in mg.GENERIC_LINE_CHANNELS
    ]
    assert list(df.columns) == expected_cols
    assert df[TIME_OUTPUT_NAME].dtype == np.float64
    assert all(df[c].dtype == np.float32 for c in expected_cols[1:])
    np.testing.assert_allclose(df[TIME_OUTPUT_NAME].to_numpy(), np.arange(N) / FS)
    # raw column j (1-based after time) holds 1000*j + i; MainBus0 is raw columns 7..12
    np.testing.assert_array_equal(df["Line0-1-0__EndA_Isec_L1_A"].to_numpy(), 7000 + np.arange(N))
    np.testing.assert_array_equal(df["Line0-1-0__EndA_Usec_L3_V"].to_numpy(), 12000 + np.arange(N))
    np.testing.assert_array_equal(df["Line0-1-0__EndB_Isec_L1_A"].to_numpy(), 1000 + np.arange(N))
    np.testing.assert_array_equal(df["Line0-1-1__EndA_Isec_L1_A"].to_numpy(), 13000 + np.arange(N))
    assert set(mg.split_line_columns(df)) == {"0-1-0", "0-1-1"}


def test_incomplete_lines_are_dropped_with_reasons(tmp_path, caplog):
    columns = (
        _full_line(0, 1, 0, k0=1)
        # single-ended: only bus 1 (the lower bus, End A) measured
        + _cub(3, "MainBus1", "MainLn_1_2_0")
        # both ends but End B lacks the C-phase voltage
        + _cub(4, "MainBus2", "MainLn_2_3_0")
        + _cub(5, "MainBus3", "MainLn_2_3_0", subs=END_SUBS[:-1])
        # cubicle at a bus that is not an endpoint of its line
        + _cub(6, "MainBus5", "MainLn_0_1_0")
        # bus label without an index
        + _cub(7, "Busbar", "MainLn_0_1_0")
        # an unrelated sub-label on a line cubicle
        + [("Cubicle(1)\\pex_MainBus0_MainLn_0_1_0", "m:P in W")]
    )
    path = _write_csv(tmp_path / "result0.csv", columns)

    lines, skipped = mg._collect_line_channels(pd.read_csv(path, header=[0, 1]), _cfg())
    assert [k.line_id for k in lines] == ["0-1-0"]
    assert sorted(lines[mg.LineKey(0, 1, 0)]) == sorted(mg.GENERIC_LINE_CHANNELS)
    assert len(skipped) == 2
    assert any(s.startswith("1-2-0: endpoints present=['EndA']") for s in skipped)
    assert "2-3-0: EndB missing channel Usec_L3_V" in skipped

    with caplog.at_level(logging.DEBUG, logger=mg.logger.name):
        df = mg.process_result_csv(str(path), _cfg())
    assert [c for c in df.columns if c != TIME_OUTPUT_NAME][0].startswith("Line0-1-0__")
    assert df.shape[1] == 1 + mg.CHANNELS_PER_LINE
    assert "skipped 2 line(s)" in caplog.text


def test_missing_channel_on_end_a_is_reported(tmp_path):
    columns = _cub(1, "MainBus0", "MainLn_0_1_0", subs=END_SUBS[1:]) + _cub(
        2, "MainBus1", "MainLn_0_1_0"
    )
    path = _write_csv(tmp_path / "result0.csv", columns)
    lines, skipped = mg._collect_line_channels(pd.read_csv(path, header=[0, 1]), _cfg())
    assert lines == {}
    assert skipped == ["0-1-0: EndA missing channel Isec_L1_A"]


def test_no_complete_line_returns_empty_frame(tmp_path, caplog):
    path = _write_csv(tmp_path / "result0.csv", _cub(1, "MainBus1", "MainLn_1_2_0"))
    with caplog.at_level(logging.WARNING, logger=mg.logger.name):
        df = mg.process_result_csv(str(path), _cfg())
    assert df.empty
    assert "no complete double-ended line" in caplog.text


# --------------------------------------------------------------------------- #
# directory driver
# --------------------------------------------------------------------------- #


def _good(path):
    return _write_csv(path, _full_line(0, 1, 0))


def test_preprocess_directory_writes_pickles_and_skips_bad_inputs(tmp_path, caplog):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    _good(data / "result2.csv")
    _good(data / "result10.csv")
    _write_csv(data / "result3.csv", _cub(1, "MainBus1", "MainLn_1_2_0"))  # no line
    (data / "result4.csv").write_text("not,a\ntwo-row,header\n")  # no time column -> error
    _good(data / "notes.csv")  # not a result file
    (data / "result5.csv").mkdir()  # a directory with a matching name is ignored
    cfg = _cfg()

    with caplog.at_level(logging.INFO, logger=mg.logger.name):
        with pytest.raises(RuntimeError, match="result4.csv"):
            mg.preprocess_directory(str(data), str(out), cfg)
    # the other files are written before the run fails
    assert sorted(os.listdir(out)) == [mg.output_pkl_name(i, cfg.dataset.topology) for i in (10, 2)]
    df = pd.read_pickle(out / mg.output_pkl_name(2, cfg.dataset.topology))
    assert df.shape == (N, 1 + mg.CHANNELS_PER_LINE)
    assert "Failed to process result4.csv" in caplog.text
    assert "No lines extracted from result3.csv" in caplog.text

    _good(data / "result4.csv")  # repaired
    # natural order; a result without lines is not reported as written but is listed
    assert mg.preprocess_directory(str(data), str(out), cfg) == [2, 4, 10]
    assert list(json.loads((tmp_path / "out.skipped.json").read_text())) == ["result3.csv"]


def test_preprocess_directory_subset_and_resume(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    for i in (0, 1, 2):
        _good(data / f"result{i}.csv")
    cfg = _cfg()

    assert mg.preprocess_directory(str(data), str(out), cfg, result_ids=[2, 0]) == [0, 2]
    assert len(os.listdir(out)) == 2

    # an existing output is kept (and reported as written) unless overwrite=True
    target = out / mg.output_pkl_name(0, cfg.dataset.topology)
    sentinel = pd.DataFrame({"sentinel": [1]})
    sentinel.to_pickle(target)
    assert mg.preprocess_directory(str(data), str(out), cfg) == [0, 1, 2]
    assert list(pd.read_pickle(target).columns) == ["sentinel"]

    assert mg.preprocess_directory(str(data), str(out), cfg, result_ids=[0], overwrite=True) == [0]
    assert TIME_OUTPUT_NAME in pd.read_pickle(target).columns


def test_preprocess_directory_without_matching_files(tmp_path):
    (tmp_path / "data").mkdir()
    _good(tmp_path / "data" / "result1.csv")
    with pytest.raises(FileNotFoundError, match="No matching result"):
        mg.preprocess_directory(str(tmp_path / "data"), str(tmp_path / "o"), _cfg(), result_ids=[9])


@pytest.mark.parametrize(
    "existing, pick",
    [
        (("raw", "tmp", "flat"), "raw"),
        (("tmp", "flat"), "tmp"),
        (("flat",), "flat"),
        ((), "raw"),  # nothing exists: fall back to the first candidate
    ],
)
def test_resolve_dirs_priority(tmp_path, existing, pick):
    cfg = _cfg(tmp_path)
    candidates = {
        "raw": tmp_path / "raw" / "Template20kV" / "data",
        "tmp": tmp_path / "tmp" / "Template20kV" / "data",
        "flat": tmp_path / "flat",
    }
    for name in existing:
        candidates[name].mkdir(parents=True)
    data_dir, out_dir = mg._resolve_dirs(cfg)
    assert data_dir == str(candidates[pick])
    assert out_dir == str(tmp_path / "pre" / "Template20kV" / "preprocessed_data")


def test_run_preprocessing_multigrid_end_to_end(tmp_path):
    cfg = _cfg(tmp_path)
    data = tmp_path / "tmp" / "Template20kV" / "data"
    data.mkdir(parents=True)
    _good(data / "result1.csv")
    mg.run_preprocessing_multigrid(cfg)
    out = tmp_path / "pre" / "Template20kV" / "preprocessed_data"
    assert os.listdir(out) == [mg.output_pkl_name(1, cfg.dataset.topology)]
