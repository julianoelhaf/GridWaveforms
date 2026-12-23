"""Unit tests for the shared EvEMTBench (PowerFactory/PODES, Isec/Usec) pipeline.

Covers ``gridwaveforms.preprocessing_evemtbench``: raw-layout path resolution,
element-name -> canonical-type parsing, subheader parsing, column
standardization, single-file processing and the sequential/shard driver.

Header regexes and maps are read from ``config/dataset/ehv_ieee39_transmission_345kv.yaml``
so the tests track the shipped config. All data is synthetic (``tmp_path``).
"""

import json
import logging
import os
import re
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import OmegaConf

from gridwaveforms import preprocessing_evemtbench as ev
from gridwaveforms.constants import TIME_OUTPUT_NAME

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_IEEE39 = OmegaConf.load(
    os.path.join(REPO_ROOT, "src", "gridwaveforms", "conf", "dataset", "ehv_ieee39_transmission_345kv.yaml")
)
FEEDER_RE = re.compile(str(CFG_IEEE39.feeder_regex))
SUB_RE = re.compile(str(CFG_IEEE39.sub_regex))

TOPO = "ehv_ieee39_transmission_345kv"
SUBS = [
    "c:Isec:A in A",
    "c:Isec:B in A",
    "c:Isec:C in A",
    "c:Usec:A in V",
    "c:Usec:B in V",
    "c:Usec:C in V",
]
# 10 Hz, start 1.0 s, span 0.5 s -> 6 samples
TIMES = ["1.0", "1.1", "1.2", "1.3", "1.4", "1.5"]
LINE_TOP = "Cub_4\\pex_MainBus10_MainLn10-11"
LINE_NAMES = [
    "Bus_10_Line_10-11_Isec_L1_A",
    "Bus_10_Line_10-11_Isec_L2_A",
    "Bus_10_Line_10-11_Isec_L3_A",
    "Bus_10_Line_10-11_Usec_L1_V",
    "Bus_10_Line_10-11_Usec_L2_V",
    "Bus_10_Line_10-11_Usec_L3_V",
]


def make_cfg(tmp_path=None, **overrides):
    ds = dict(
        topology=TOPO,
        time_top_label=str(CFG_IEEE39.time_top_label),
        expected_name=str(CFG_IEEE39.expected_name),
        feeder_regex=str(CFG_IEEE39.feeder_regex),
        sub_regex=str(CFG_IEEE39.sub_regex),
        feeder_types=list(CFG_IEEE39.feeder_types),
        units_allowed=list(CFG_IEEE39.units_allowed),
        quantity_map=dict(CFG_IEEE39.quantity_map),
        phase_map=dict(CFG_IEEE39.phase_map),
        seperator=",",
        decimal=".",
        encoding="utf-8",
        file_ending=".csv",
        multiple_of=6,
        additional=1,
        sampling_frequency=10,
        duration=0.5,
        expected_start_time=1.0,
        labels_filename="labels.csv",
        labels_foldername="labels",
        data_samples_foldername="data",
        raw_foldername="IEEE39BusSystem",
        raw_directory=str(tmp_path / "raw") if tmp_path else "",
        preprocessed_directory=str(tmp_path / "pre") if tmp_path else "",
        tmp_data_directory=str(tmp_path / "tmp") if tmp_path else "",
        dataset_directory=str(tmp_path / "ds") if tmp_path else "",
        data_directory="",
    )
    ds.update(overrides)
    return SimpleNamespace(dataset=SimpleNamespace(**ds))


def csv_text(times=TIMES, tops=(LINE_TOP,)):
    top_row = ["EvemtResult"] + [t for t in tops for _ in SUBS]
    sub_row = ["b:tnow in s"] + SUBS * len(tops)
    lines = [",".join(top_row), ",".join(sub_row)]
    for i, t in enumerate(times):
        lines.append(",".join([t] + [str(100 * c + i) for c in range(len(sub_row) - 1)]))
    return "\n".join(lines) + "\n"


def mi_df(cols, rows):
    return pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(cols))


@pytest.fixture
def warnings_caplog(caplog, monkeypatch):
    # gridwaveforms loggers do not propagate; let caplog see them for this test
    monkeypatch.setattr(ev.logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=ev.logger.name)
    return caplog


# ------------------------------------------------------------- path helpers
def test_first_existing(tmp_path):
    (tmp_path / "b").mkdir()
    assert ev._first_existing([tmp_path / "a", tmp_path / "b", tmp_path]) == tmp_path / "b"
    assert ev._first_existing([tmp_path / "a"]) is None


def test_dataset_raw_root_prefers_new_layout(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "raw" / "IEEE39BusSystem").mkdir(parents=True)
    (tmp_path / "tmp" / TOPO).mkdir(parents=True)
    assert ev._dataset_raw_root(cfg) == tmp_path / "raw" / "IEEE39BusSystem"


def test_dataset_raw_root_falls_back_to_tmp_topology(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "tmp" / TOPO).mkdir(parents=True)
    assert ev._dataset_raw_root(cfg) == tmp_path / "tmp" / TOPO


def test_dataset_raw_root_falls_back_to_data_directory_parent(tmp_path):
    cfg = make_cfg(tmp_path, data_directory=str(tmp_path / "x" / "data"))
    assert ev._dataset_raw_root(cfg) == tmp_path / "x"


def test_dataset_raw_root_unresolvable_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Could not resolve EvEMTBench raw dataset root"):
        ev._dataset_raw_root(make_cfg(tmp_path))


def test_raw_data_dir_and_fallback(tmp_path):
    root = tmp_path / "raw" / "IEEE39BusSystem"
    (root / "data").mkdir(parents=True)
    assert ev._raw_data_dir(make_cfg(tmp_path)) == root / "data"

    # root exists but has no data/ -> fall back to data_directory
    (root / "data").rmdir()
    alt = tmp_path / "alt"
    alt.mkdir()
    assert ev._raw_data_dir(make_cfg(tmp_path, data_directory=str(alt))) == alt

    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="EvEMTBench data folder not found"):
        ev._raw_data_dir(make_cfg(tmp_path, data_directory=str(missing)))


def test_raw_data_dir_missing_with_empty_data_directory_raises(tmp_path, monkeypatch):
    (tmp_path / "raw" / "IEEE39BusSystem").mkdir(parents=True)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    with pytest.raises(FileNotFoundError, match="EvEMTBench data folder not found"):
        ev._raw_data_dir(make_cfg(tmp_path, data_directory=""))


def test_raw_labels_file_candidate_order(tmp_path):
    cfg = make_cfg(tmp_path)
    root = tmp_path / "raw" / "IEEE39BusSystem"
    root.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="labels file not found"):
        ev._raw_labels_file(cfg)

    (root / "labels.csv").write_text("flat")
    assert ev._raw_labels_file(cfg) == root / "labels.csv"

    (root / "labels").mkdir()
    (root / "labels" / "labels.csv").write_text("nested")
    assert ev._raw_labels_file(cfg) == root / "labels" / "labels.csv"


def test_preprocessed_root_and_tar_new_layout(tmp_path):
    cfg = make_cfg(tmp_path)
    assert ev._preprocessed_root_dir(cfg) == tmp_path / "pre" / "IEEE39BusSystem"
    assert (tmp_path / "pre" / "IEEE39BusSystem").is_dir()
    assert ev._preprocessed_tar_path(cfg) == tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"


def test_preprocessed_root_and_tar_legacy_layout(tmp_path):
    cfg = make_cfg(tmp_path, preprocessed_directory="", raw_foldername="")
    assert ev._preprocessed_root_dir(cfg) == tmp_path / "tmp" / f"{TOPO}_preprocessed"
    assert ev._preprocessed_tar_path(cfg) == tmp_path / "ds" / f"{TOPO}_preprocessed.tar"


def test_preprocessed_root_legacy_fallback_when_preprocessed_directory_empty(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    cfg = make_cfg(tmp_path, preprocessed_directory="")
    assert ev._preprocessed_root_dir(cfg) == tmp_path / "tmp" / f"{TOPO}_preprocessed"
    assert ev._preprocessed_tar_path(cfg) == tmp_path / "ds" / f"{TOPO}_preprocessed.tar"


# ------------------------------------------------------------ naming helpers
@pytest.mark.parametrize(
    "fname, expected",
    [
        ("result123.csv", f"123_sample_{TOPO}.pkl"),
        ("/some/dir/result7.csv", f"7_sample_{TOPO}.pkl"),
    ],
)
def test_get_output_file_name(fname, expected):
    assert ev.get_output_file_name(fname, TOPO) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("MainBus10", "10"), ("Bus20", "20"), ("Bus20LV", "20LV"), ("Bus30IBR", "30IBR"), ("Node7", "Node7")],
)
def test_bus_to_id(raw, expected):
    assert ev._bus_to_id(raw) == expected


# ------------------------------------------------------- _parse_feeder_ieee39
@pytest.mark.parametrize(
    "top, expected",
    [
        (LINE_TOP, ("10", "Line", "10-11", "MainLn10-11")),
        ("Cub_1\\pex_MainBus9_MainLn9-39A", ("9", "Line", "9-39A", "MainLn9-39A")),
        ("Cub_2\\pex_MainBus39_MainLn9-39B", ("39", "Line", "9-39B", "MainLn9-39B")),
        ("Cub_1\\pex_Bus3_Ln3-4", ("3", "Line", "3-4", "Ln3-4")),
        ("Cub_1\\pex_MainBus10_Trf10-32", ("10", "Transformer", "10-32", "Trf10-32")),
        ("Cub_1\\pex_MainBus1_Trf1-ExtGrid1", ("1", "Transformer", "1-ExtGrid1", "Trf1-ExtGrid1")),
        ("Cub_3\\pex_MainBus29_Ld29", ("29", "Load", "29", "Ld29")),
        ("Cub_1\\pex_MainBus30_G1", ("30", "Generator", "1", "G1")),
        ("Cub_1\\pex_MainBus24_CapBank24", ("24", "CapBank", "24", "CapBank24")),
        ("Cub_1\\pex_MainBus1_ExtGrid1", ("1", "ExtGrid", "1", "ExtGrid1")),
        ("Cub_1\\pex_MainBus5_Wind2", ("5", "Wind", "2", "Wind2")),
        ("Cub_1\\pex_Bus14IBR_Ind14-14IBR", ("14IBR", "IBR", "14-14IBR", "Ind14-14IBR")),
        ("Cub_1\\pex_MainBus5_Shunt5", ("5", "Other", "Shunt5", "Shunt5")),
        ("PodesResult", ("global", "PodesResult", "PodesResult", "PodesResult")),
    ],
)
def test_parse_feeder_ieee39(top, expected):
    cfg = make_cfg(feeder_types=[])  # no type whitelist -> no warnings
    assert ev._parse_feeder_ieee39(top, FEEDER_RE, cfg) == expected


def test_parse_feeder_ieee39_no_match_raises():
    with pytest.raises(ValueError, match="did not match feeder_regex"):
        ev._parse_feeder_ieee39("Cub_1/pex_MainBus1_Ld1", FEEDER_RE, make_cfg())


def test_parse_feeder_warns_for_type_missing_from_feeder_types(warnings_caplog):
    # IEEE39 config does not list Wind
    ev._parse_feeder_ieee39("Cub_1\\pex_MainBus5_Wind2", FEEDER_RE, make_cfg())
    assert "'Wind' is not listed" in warnings_caplog.text


def test_parse_feeder_no_warning_for_configured_type(warnings_caplog):
    ev._parse_feeder_ieee39(LINE_TOP, FEEDER_RE, make_cfg())
    assert warnings_caplog.records == []


# ------------------------------------------------------- _parse_pf_subheader
@pytest.mark.parametrize(
    "sub, expected",
    [
        ("c:Isec:A in A", ("Isec", "L1", "A")),
        ("c:Usec:C in V", ("Usec", "L3", "V")),
        ("  c:Isec:B   in A ", ("Isec", "L2", "A")),  # whitespace collapsed
    ],
)
def test_parse_pf_subheader(sub, expected):
    assert ev._parse_pf_subheader(sub, SUB_RE, make_cfg()) == expected


def test_parse_pf_subheader_applies_quantity_map():
    cfg = make_cfg(quantity_map={"Isec": "cur", "Usec": "vol"})
    assert ev._parse_pf_subheader("c:Usec:A in V", SUB_RE, cfg) == ("vol", "L1", "V")


def test_parse_pf_subheader_errors():
    cfg = make_cfg()
    with pytest.raises(ValueError, match="did not match sub_regex"):
        ev._parse_pf_subheader("c:Isec:D in A", SUB_RE, cfg)
    # time label matches the regex but has no quantity/phase/unit
    with pytest.raises(ValueError, match="missing quantity/phase/unit"):
        ev._parse_pf_subheader("b:tnow in s", SUB_RE, cfg)
    with pytest.raises(ValueError, match="Invalid EvEMTBench unit 'V'"):
        ev._parse_pf_subheader("c:Usec:A in V", SUB_RE, make_cfg(units_allowed=["A"]))
    with pytest.raises(ValueError, match="Invalid EvEMTBench quantity 'Usec'"):
        ev._parse_pf_subheader("c:Usec:A in V", SUB_RE, make_cfg(quantity_map={"Isec": "Isec"}))
    with pytest.raises(ValueError, match="Invalid EvEMTBench phase 'C'"):
        ev._parse_pf_subheader("c:Usec:C in V", SUB_RE, make_cfg(phase_map={"A": "L1"}))


# ------------------------------------------------------- standardize_columns
def test_standardize_columns_maps_all_headers():
    cols = [("EvemtResult", "b:tnow in s")] + [(LINE_TOP, s) for s in SUBS] + [
        ("Cub_3\\pex_MainBus29_Ld29", "c:Isec:A in A")
    ]
    df = mi_df(cols, [[1.0] + list(range(7))])
    out = ev.standardize_columns(df, make_cfg())
    assert list(out.columns) == [TIME_OUTPUT_NAME] + LINE_NAMES + ["Bus_29_Load_29_Isec_L1_A"]
    assert out.iloc[0].tolist() == [1.0, 0, 1, 2, 3, 4, 5, 6]


def test_standardize_columns_rejects_duplicate_names():
    # Two cubicles at the same bus/element produce identical canonical names
    cols = [
        ("EvemtResult", "b:tnow in s"),
        ("Cub_4\\pex_MainBus10_MainLn10-11", "c:Isec:A in A"),
        ("Cub_5\\pex_MainBus10_MainLn10-11", "c:Isec:A in A"),
    ]
    with pytest.raises(ValueError, match="not unique.*Bus_10_Line_10-11_Isec_L1_A"):
        ev.standardize_columns(mi_df(cols, [[1.0, 0, 0]]), make_cfg())


def test_standardize_columns_requires_multiindex():
    with pytest.raises(ValueError, match="2-level MultiIndex"):
        ev.standardize_columns(pd.DataFrame({"a": [1]}), make_cfg())


# ------------------------------------------------------------- process_file
def test_process_file_statuses(tmp_path):
    good = tmp_path / "result1.csv"
    good.write_text(csv_text())
    bad = tmp_path / "result2.csv"
    bad.write_text(csv_text(times=["1.0", "1.1", "1.2"]))  # too short
    cfg = make_cfg()

    assert ev.process_file(good, tmp_path / "1.pkl", cfg) == "written"
    assert ev.process_file(bad, tmp_path / "2.pkl", cfg) == "invalid"
    assert ev.process_file(tmp_path / "nope.csv", tmp_path / "3.pkl", cfg) == "read_error"
    assert not (tmp_path / "2.pkl").exists()
    assert not (tmp_path / "3.pkl").exists()

    df = pd.read_pickle(tmp_path / "1.pkl")
    assert list(df.columns) == [TIME_OUTPUT_NAME] + LINE_NAMES
    assert df.shape == (6, 7)
    assert df[TIME_OUTPUT_NAME].tolist() == pytest.approx([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    assert df["Bus_10_Line_10-11_Usec_L3_V"].tolist() == [500, 501, 502, 503, 504, 505]


# --------------------------------------------------- prepare_preprocessed_dir
def test_prepare_preprocessed_dir(tmp_path):
    raw = tmp_path / "raw" / "IEEE39BusSystem"
    (raw / "labels").mkdir(parents=True)
    (raw / "labels" / "labels.csv").write_text("id\n1\n")
    cfg = make_cfg(tmp_path)

    root, data = ev.prepare_preprocessed_dir(cfg, copy_labels=False)
    assert root == tmp_path / "pre" / "IEEE39BusSystem"
    assert data == root / "preprocessed_data" and data.is_dir()
    assert not (root / "labels.csv").exists()

    ev.prepare_preprocessed_dir(cfg)
    assert (root / "labels.csv").read_text() == "id\n1\n"


# ------------------------------------------------- process_files_sequentially
def _stage(tmp_path, n_good=2, extra=None):
    raw = tmp_path / "raw" / "IEEE39BusSystem"
    (raw / "data").mkdir(parents=True)
    (raw / "labels").mkdir()
    (raw / "labels" / "labels.csv").write_text("id\n1\n")
    for i in range(1, n_good + 1):
        (raw / "data" / f"result{i}.csv").write_text(csv_text())
    for name, text in (extra or {}).items():
        (raw / "data" / name).write_text(text)
    return raw


def _tar_names(path):
    with tarfile.open(path) as tf:
        return sorted(m.name for m in tf.getmembers())


@pytest.fixture
def no_shard_env(monkeypatch):
    monkeypatch.delenv("PP_FILE_START", raising=False)
    monkeypatch.delenv("PP_FILE_END", raising=False)


def test_process_files_sequentially_full_run(tmp_path, no_shard_env):
    _stage(tmp_path, extra={"result3.csv": csv_text(times=["1.0", "1.1", "1.2"]), "x.txt": "-"})
    cfg = make_cfg(tmp_path)

    ev.run_preprocessing_evemtbench(cfg)

    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    assert _tar_names(tar) == [
        "labels.csv",
        "preprocessed_data",
        f"preprocessed_data/1_sample_{TOPO}.pkl",
        f"preprocessed_data/2_sample_{TOPO}.pkl",
    ]
    # extracted directory removed once the tar exists
    assert not (tmp_path / "pre" / "IEEE39BusSystem").exists()


def test_sequential_header_cache_preserves_pickle_bytes(tmp_path, no_shard_env, monkeypatch):
    second_line = "Cub_5\\pex_MainBus11_MainLn11-12"
    original = csv_text(tops=(LINE_TOP, second_line))
    changed_values = original.replace("1.0,0,", "1.0,900,", 1)
    reordered = csv_text(tops=(second_line, LINE_TOP))
    data = _stage(
        tmp_path, n_good=0, extra={
            "result1.csv": original,
            "result2.csv": changed_values,
            "result3.csv": reordered,
            "result4.csv": original,
        },
    ) / "data"
    cfg = make_cfg(tmp_path)
    expected = {}
    for source in sorted(data.glob("*.csv")):
        name = ev.get_output_file_name(source.name, TOPO)
        destination = tmp_path / name
        assert ev.process_file(source, destination, cfg) == "written"
        expected[name] = destination.read_bytes()
    assert expected[f"1_sample_{TOPO}.pkl"] != expected[f"2_sample_{TOPO}.pkl"]
    assert pd.read_pickle(tmp_path / f"3_sample_{TOPO}.pkl").columns[1] == "Bus_11_Line_11-12_Isec_L1_A"

    resolve = Mock(wraps=ev._standardized_column_names)
    monkeypatch.setattr(ev, "_standardized_column_names", resolve)
    ev.process_files_sequentially(cfg)

    assert resolve.call_count == 2
    with tarfile.open(tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar") as archive:
        for name, payload in expected.items():
            with archive.extractfile(f"preprocessed_data/{name}") as member:
                assert member.read() == payload


def test_process_files_sequentially_valid_tar_short_circuits(tmp_path, no_shard_env):
    _stage(tmp_path)
    cfg = make_cfg(tmp_path)
    ev.process_files_sequentially(cfg)
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    mtime = tar.stat().st_mtime_ns

    # remove raw data: a second run must not need it
    import shutil

    shutil.rmtree(tmp_path / "raw")
    ev.process_files_sequentially(cfg)
    assert tar.stat().st_mtime_ns == mtime


def test_process_files_sequentially_rebuilds_corrupt_tar(tmp_path, no_shard_env):
    _stage(tmp_path, n_good=1)
    (tmp_path / "pre").mkdir()
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    tar.write_bytes(b"not a tar file at all" * 50)

    ev.process_files_sequentially(make_cfg(tmp_path))

    assert f"preprocessed_data/1_sample_{TOPO}.pkl" in _tar_names(tar)


def test_process_files_sequentially_rebuilds_tar_without_pkl(tmp_path, no_shard_env):
    _stage(tmp_path, n_good=1)
    (tmp_path / "pre").mkdir()
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    lbl = tmp_path / "only_labels.csv"
    lbl.write_text("x")
    with tarfile.open(tar, "w") as tf:
        tf.add(lbl, arcname="labels.csv")

    ev.process_files_sequentially(make_cfg(tmp_path))

    assert f"preprocessed_data/1_sample_{TOPO}.pkl" in _tar_names(tar)


def test_process_files_sequentially_no_input_files_raises(tmp_path, no_shard_env):
    _stage(tmp_path, n_good=0, extra={"notes.txt": "x"})
    with pytest.raises(FileNotFoundError, match=r"No EvEMTBench input \.csv files"):
        ev.process_files_sequentially(make_cfg(tmp_path))


def test_process_files_sequentially_shard_mode(tmp_path, monkeypatch):
    _stage(tmp_path, n_good=3)
    # pre-existing tar must be ignored in shard mode
    (tmp_path / "pre").mkdir()
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    tar.write_bytes(b"old")
    monkeypatch.setenv("PP_FILE_START", "1")
    monkeypatch.setenv("PP_FILE_END", "2")

    ev.process_files_sequentially(make_cfg(tmp_path))

    out = tmp_path / "pre" / "IEEE39BusSystem"
    # sorted files: result1, result2, result3 -> only index 1 (result2)
    assert sorted(p.name for p in (out / "preprocessed_data").iterdir()) == [
        f"2_sample_{TOPO}.pkl"
    ]
    assert not (out / "labels.csv").exists()  # only shard 0 copies labels
    assert tar.read_bytes() == b"old"          # no tar step in shard mode


def test_process_files_sequentially_shard_zero_copies_labels(tmp_path, monkeypatch):
    _stage(tmp_path, n_good=2)
    monkeypatch.setenv("PP_FILE_START", "0")
    monkeypatch.delenv("PP_FILE_END", raising=False)

    ev.process_files_sequentially(make_cfg(tmp_path))

    out = tmp_path / "pre" / "IEEE39BusSystem"
    assert (out / "labels.csv").read_text() == "id\n1\n"
    assert len(list((out / "preprocessed_data").iterdir())) == 2
    assert not (tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar").exists()


def test_process_files_sequentially_empty_shard_env_means_finalize(tmp_path, monkeypatch):
    _stage(tmp_path, n_good=1)
    monkeypatch.setenv("PP_FILE_START", "")
    monkeypatch.setenv("PP_FILE_END", "")

    ev.process_files_sequentially(make_cfg(tmp_path))

    assert (tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar").is_file()


def test_process_files_sequentially_keeps_dir_when_no_valid_files(tmp_path, no_shard_env):
    _stage(tmp_path, n_good=0, extra={"result1.csv": csv_text(times=["1.0", "1.1", "1.2"])})
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert not (tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar").exists()
    # nothing to archive -> extracted directory (with labels) is kept
    assert (tmp_path / "pre" / "IEEE39BusSystem" / "labels.csv").is_file()


def test_process_files_sequentially_skips_existing_outputs(tmp_path, monkeypatch):
    _stage(tmp_path, n_good=2)
    out = tmp_path / "pre" / "IEEE39BusSystem" / "preprocessed_data"
    out.mkdir(parents=True)
    sentinel = pd.DataFrame({"sentinel": [1]})
    sentinel.to_pickle(out / f"1_sample_{TOPO}.pkl")
    monkeypatch.setenv("PP_FILE_START", "0")  # shard mode keeps the directory
    monkeypatch.delenv("PP_FILE_END", raising=False)

    ev.process_files_sequentially(make_cfg(tmp_path))

    pd.testing.assert_frame_equal(pd.read_pickle(out / f"1_sample_{TOPO}.pkl"), sentinel)
    assert list(pd.read_pickle(out / f"2_sample_{TOPO}.pkl").columns) == [TIME_OUTPUT_NAME] + LINE_NAMES


# ------------------------------------------- downstream naming compatibility
def test_external_grid_columns_are_recognised_downstream():
    from gridwaveforms.create_windows import FEATURE_GROUP_PATTERNS
    from gridwaveforms.io.feature_meta import build_channels_descriptor
    from gridwaveforms.windows_helper import build_feature_groups

    cols = [("EvemtResult", "b:tnow in s")] + [
        ("Cub_1\\pex_MainBus1_ExtGrid1", s) for s in SUBS
    ]
    out = ev.standardize_columns(mi_df(cols, [[1.0] + [0] * 6]), make_cfg(feeder_types=[]))
    names = [c for c in out.columns if c != TIME_OUTPUT_NAME]

    channels = build_channels_descriptor(names)
    assert {ch["element_type"] for ch in channels} == {"ExtGrid"}
    assert build_feature_groups(names, FEATURE_GROUP_PATTERNS)["ext_grid"] == list(range(6))


def test_unreadable_file_stops_before_the_tar_and_can_be_repaired(tmp_path, no_shard_env):
    raw = _stage(tmp_path, n_good=2, extra={"result3.csv": ""})
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    with pytest.raises(RuntimeError, match="result3.csv"):
        ev.process_files_sequentially(make_cfg(tmp_path))
    assert not tar.exists()

    (raw / "data" / "result3.csv").write_text(csv_text())
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert f"preprocessed_data/3_sample_{TOPO}.pkl" in _tar_names(tar)


def test_unreadable_file_fails_its_shard(tmp_path, monkeypatch):
    _stage(tmp_path, n_good=0, extra={"result1.csv": ""})
    monkeypatch.setenv("PP_FILE_START", "0")
    monkeypatch.setenv("PP_FILE_END", "1")
    with pytest.raises(RuntimeError, match="result1.csv"):
        ev.process_files_sequentially(make_cfg(tmp_path))


def test_invalid_file_is_listed_and_picked_up_after_repair(tmp_path, no_shard_env):
    raw = _stage(tmp_path, n_good=1, extra={"result2.csv": csv_text(times=["1.0", "1.1", "1.2"])})
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    record = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar.skipped.json"
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert list(json.loads(record.read_text())) == ["result2.csv"]

    before = tar.stat().st_mtime_ns
    ev.process_files_sequentially(make_cfg(tmp_path))  # unchanged: still skipped
    assert tar.stat().st_mtime_ns == before

    (raw / "data" / "result2.csv").write_text(csv_text())
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert f"preprocessed_data/2_sample_{TOPO}.pkl" in _tar_names(tar)
    assert not record.exists()


def test_existing_tar_is_kept_when_raw_data_is_gone(tmp_path, no_shard_env):
    raw = _stage(tmp_path, n_good=1, extra={"result2.csv": csv_text(times=["1.0", "1.1", "1.2"])})
    ev.process_files_sequentially(make_cfg(tmp_path))
    raw.rename(tmp_path / "moved")
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert (tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar").is_file()


def test_failed_archive_step_keeps_the_record_of_skipped_files(tmp_path, no_shard_env, monkeypatch):
    raw = _stage(tmp_path, n_good=1, extra={"result2.csv": csv_text(times=["1.0", "1.1", "1.2"])})
    ev.process_files_sequentially(make_cfg(tmp_path))
    (raw / "data" / "result2.csv").write_text(csv_text())

    def disk_full(*_a, **_k):
        raise OSError("No space left on device")

    with monkeypatch.context() as mp:
        mp.setattr(ev, "create_tar_archive", disk_full)
        with pytest.raises(OSError, match="No space left"):
            ev.process_files_sequentially(make_cfg(tmp_path))

    ev.process_files_sequentially(make_cfg(tmp_path))
    names = _tar_names(tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar")
    assert f"preprocessed_data/2_sample_{TOPO}.pkl" in names


def test_rebuild_from_partial_raw_data_keeps_the_archive(tmp_path, no_shard_env):
    raw = _stage(tmp_path, n_good=2, extra={"result9.csv": csv_text(times=["1.0", "1.1", "1.2"])})
    tar = tmp_path / "pre" / "IEEE39BusSystem_preprocessed.tar"
    ev.process_files_sequentially(make_cfg(tmp_path))
    before = tar.read_bytes()
    good = {p.name: p.read_text() for p in (raw / "data").iterdir() if p.name != "result9.csv"}
    for name in good:
        (raw / "data" / name).unlink()
    (raw / "data" / "result9.csv").write_text(csv_text())

    with pytest.raises(ValueError, match="holds 2 episode"):
        ev.process_files_sequentially(make_cfg(tmp_path))
    assert tar.read_bytes() == before

    for name, text in good.items():  # everything staged again
        (raw / "data" / name).write_text(text)
    ev.process_files_sequentially(make_cfg(tmp_path))
    assert sum(name.endswith(".pkl") for name in _tar_names(tar)) == 3
