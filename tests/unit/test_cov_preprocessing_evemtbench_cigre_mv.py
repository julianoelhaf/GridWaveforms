"""Unit tests for the EvEMTBench CigreMV (20 kV) preprocessing variant.

Covers ``gridwaveforms.preprocessing_evemtbench_cigre_mv``: path helpers, file
naming, top/sub header parsing, standardization (with numeric coercion),
single-file processing and the sequential driver + tar.

Header regexes and maps come from ``config/dataset/mv_cigre_distribution_20kv.yaml``.
All data is synthetic (``tmp_path``).
"""

import os
import re
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import OmegaConf

from gridwaveforms import preprocessing_evemtbench_cigre_mv as cg
from gridwaveforms.constants import TIME_OUTPUT_NAME

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_CIGRE = OmegaConf.load(
    os.path.join(REPO_ROOT, "src", "gridwaveforms", "conf", "dataset", "mv_cigre_distribution_20kv.yaml")
)
FEEDER_RE = re.compile(str(CFG_CIGRE.feeder_regex))
SUB_RE = re.compile(str(CFG_CIGRE.sub_regex))

TOPO = "mv_cigre_distribution_20kv"
RAW = "CigreMVGrid"
SUBS = [
    "c:Isec:A in A",
    "c:Isec:B in A",
    "c:Isec:C in A",
    "c:Usec:A in V",
    "c:Usec:B in V",
    "c:Usec:C in V",
]
TIMES = ["1.0", "1.1", "1.2", "1.3", "1.4", "1.5"]  # 10 Hz, start 1.0, span 0.5
LINE_TOP = "Cub_2\\pex_MainBus10_MainLn10-11"


def make_cfg(tmp_path=None, use_tmp=False, **overrides):
    ds = dict(
        topology=TOPO,
        raw_foldername=RAW,
        time_top_label=str(CFG_CIGRE.time_top_label),
        expected_name=str(CFG_CIGRE.expected_name),
        feeder_regex=str(CFG_CIGRE.feeder_regex),
        sub_regex=str(CFG_CIGRE.sub_regex),
        units_allowed=list(CFG_CIGRE.units_allowed),
        quantity_map=dict(CFG_CIGRE.quantity_map),
        phase_map=dict(CFG_CIGRE.phase_map),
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
        raw_directory=str(tmp_path / "raw") if tmp_path else "raw",
        preprocessed_directory=str(tmp_path / "pre") if tmp_path else "pre",
        tmp_data_directory=str(tmp_path / "tmp") if (tmp_path and use_tmp) else "",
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


def _strip_bus(name):
    """Drop the leading ``Bus_<bus>_`` token of a canonical column name."""
    m = re.fullmatch(r"Bus_[^_]+_(.+)", name)
    assert m, name
    return m.group(1)


def mi_df(cols, rows):
    return pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(cols))


# ------------------------------------------------------------- path helpers
def test_paths_new_layout(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cg.get_raw_dataset_dir(cfg) == tmp_path / "raw" / RAW
    assert cg.get_raw_data_dir(cfg) == tmp_path / "raw" / RAW / "data"
    assert cg.get_raw_labels_dir(cfg) == tmp_path / "raw" / RAW / "labels"
    assert cg.get_preprocessed_root_dir(cfg) == tmp_path / "pre" / RAW
    assert cg.get_preprocessed_data_dir(cfg) == tmp_path / "pre" / RAW / "preprocessed_data"


def test_paths_tmp_staging_takes_precedence(tmp_path):
    cfg = make_cfg(tmp_path, use_tmp=True)
    assert cg.get_raw_dataset_dir(cfg) == tmp_path / "tmp" / TOPO
    assert cg.get_raw_data_dir(cfg) == tmp_path / "tmp" / TOPO / "data"
    assert cg.get_preprocessed_root_dir(cfg) == tmp_path / "tmp" / f"{TOPO}_preprocessed"


@pytest.mark.parametrize(
    "fname, expected",
    [("result12.csv", f"12_sample_{TOPO}.pkl"), ("result0.csv", f"0_sample_{TOPO}.pkl")],
)
def test_get_output_file_name(fname, expected):
    assert cg.get_output_file_name(fname, TOPO) == expected


# ---------------------------------------------------------- top-label parsing
@pytest.mark.parametrize(
    "top, expected",
    [
        (LINE_TOP, ("MainBus10", "Line", "10-11")),
        ("Cub_3\\pex_MainBus11_Ld11", ("MainBus11", "Load", "11")),
        ("Cub_2\\pex_MainBus12_Trf0-12", ("MainBus12", "Transformer", "0-12")),
        ("Cubicle\\pex_MainBus14_Ind14-14IBR", ("MainBus14", "IBR", "14-14IBR")),
        ("Cub_1\\pex_MainBus3_Sw3", ("MainBus3", "Other", "Sw3")),
    ],
)
def test_parse_cigre_top_label(top, expected):
    assert cg.parse_cigre_top_label(top, FEEDER_RE) == expected


def test_parse_cigre_top_label_errors():
    with pytest.raises(ValueError, match="did not match feeder_regex"):
        cg.parse_cigre_top_label("Cub_1/pex_MainBus1_Ld1", FEEDER_RE)
    # matches the regex alternation but carries no bus/element groups
    with pytest.raises(ValueError, match="Missing bus/element"):
        cg.parse_cigre_top_label("PodesResult", FEEDER_RE)


# ------------------------------------------------------------ sub-label parsing
@pytest.mark.parametrize(
    "sub, expected",
    [("c:Isec:A in A", ("Isec", "L1", "A")), ("c:Usec:B in V", ("Usec", "L2", "V"))],
)
def test_parse_cigre_sub_label(sub, expected):
    assert cg.parse_cigre_sub_label(sub, SUB_RE, make_cfg()) == expected


def test_parse_cigre_sub_label_errors():
    with pytest.raises(ValueError, match="did not match sub_regex"):
        cg.parse_cigre_sub_label("c:Isec:A in kA", SUB_RE, make_cfg())
    with pytest.raises(ValueError, match="Missing quantity/phase/unit"):
        cg.parse_cigre_sub_label("b:tnow in s", SUB_RE, make_cfg())
    with pytest.raises(ValueError, match="Unknown quantity='Usec'"):
        cg.parse_cigre_sub_label("c:Usec:A in V", SUB_RE, make_cfg(quantity_map={"Isec": "Isec"}))
    with pytest.raises(ValueError, match="Unknown phase='B'"):
        cg.parse_cigre_sub_label("c:Isec:B in A", SUB_RE, make_cfg(phase_map={"A": "L1"}))
    with pytest.raises(ValueError, match="Unknown unit='V'"):
        cg.parse_cigre_sub_label("c:Usec:A in V", SUB_RE, make_cfg(units_allowed=["A"]))


# ------------------------------------------------------------ standardize
def test_standardize_columns_names_order_and_numeric():
    cols = [("EvemtResult", "b:tnow in s")] + [(LINE_TOP, s) for s in SUBS[:2]]
    df = mi_df(cols, [["1.0", "5", "x"], ["1.1", "6", "7"]])
    out = cg.standardize_columns(df, make_cfg())
    # bus token checked separately (test_standardize_columns_bus_is_normalized_...); here: type/id/qty/phase/unit
    assert out.columns[0] == TIME_OUTPUT_NAME
    assert [_strip_bus(c) for c in out.columns[1:]] == [
        "Line_10-11_Isec_L1_A",
        "Line_10-11_Isec_L2_A",
    ]
    assert out[TIME_OUTPUT_NAME].tolist() == [1.0, 1.1]
    assert out.iloc[:, 1].tolist() == [5, 6]
    assert pd.isna(out.iloc[0, 2]) and out.iloc[1, 2] == 7


def test_standardize_columns_bus_is_normalized_like_other_evemtbench_grids():
    cols = [("EvemtResult", "b:tnow in s"), (LINE_TOP, "c:Isec:A in A")]
    out = cg.standardize_columns(mi_df(cols, [[1.0, 1.0]]), make_cfg())
    assert list(out.columns) == [TIME_OUTPUT_NAME, "Bus_10_Line_10-11_Isec_L1_A"]


def test_standardize_columns_requires_multiindex():
    with pytest.raises(ValueError, match="2-level MultiIndex"):
        cg.standardize_columns(pd.DataFrame({"a": [1]}), make_cfg())


def test_standardize_columns_missing_time_column_raises():
    cols = [(LINE_TOP, "c:Isec:A in A")]
    with pytest.raises(KeyError, match="time_s"):
        cg.standardize_columns(mi_df(cols, [[1.0]]), make_cfg())


# ------------------------------------------------------------- process_file
def test_process_file_writes_pickle_and_creates_parent(tmp_path):
    src = tmp_path / "result1.csv"
    src.write_text(csv_text())
    dst = tmp_path / "nested" / "out" / "1.pkl"

    cg.process_file(src, dst, make_cfg())

    df = pd.read_pickle(dst)
    assert df.shape == (6, 7)
    assert df.columns[0] == TIME_OUTPUT_NAME
    assert [_strip_bus(c) for c in df.columns[1:]] == [
        "Line_10-11_Isec_L1_A",
        "Line_10-11_Isec_L2_A",
        "Line_10-11_Isec_L3_A",
        "Line_10-11_Usec_L1_V",
        "Line_10-11_Usec_L2_V",
        "Line_10-11_Usec_L3_V",
    ]
    assert df.iloc[:, 6].tolist() == [500, 501, 502, 503, 504, 505]


def test_process_file_invalid_or_unreadable_writes_nothing(tmp_path):
    bad = tmp_path / "result2.csv"
    bad.write_text(csv_text(times=TIMES[:3]))
    cg.process_file(bad, tmp_path / "2.pkl", make_cfg())
    cg.process_file(tmp_path / "missing.csv", tmp_path / "3.pkl", make_cfg())
    assert not (tmp_path / "2.pkl").exists()
    assert not (tmp_path / "3.pkl").exists()


# ------------------------------------------------- prepare / sequential driver
def _stage(tmp_path, files):
    raw = tmp_path / "raw" / RAW
    (raw / "data").mkdir(parents=True)
    (raw / "labels").mkdir()
    (raw / "labels" / "labels.csv").write_text("id\n1\n")
    for name, text in files.items():
        (raw / "data" / name).write_text(text)
    return raw


def test_prepare_preprocessed_dir(tmp_path):
    _stage(tmp_path, {})
    root, data = cg.prepare_preprocessed_dir(make_cfg(tmp_path))
    assert root == tmp_path / "pre" / RAW
    assert data.is_dir()
    assert (root / "labels.csv").read_text() == "id\n1\n"


def test_prepare_preprocessed_dir_missing_labels_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Labels file not found"):
        cg.prepare_preprocessed_dir(make_cfg(tmp_path))


def test_process_files_sequentially_builds_tar_and_cleans_up(tmp_path):
    _stage(
        tmp_path,
        {
            "result10.csv": csv_text(),
            "result2.csv": csv_text(),
            "result3.csv": csv_text(times=TIMES[:3]),  # invalid -> skipped
            "readme.txt": "ignored",
        },
    )
    cg.run_preprocessing_evemtbench_cigre_mv(make_cfg(tmp_path))

    tar = tmp_path / "pre" / f"{RAW}_preprocessed.tar"
    with tarfile.open(tar) as tf:
        names = sorted(m.name for m in tf.getmembers())
    assert names == [
        "labels.csv",
        "preprocessed_data",
        f"preprocessed_data/10_sample_{TOPO}.pkl",
        f"preprocessed_data/2_sample_{TOPO}.pkl",
    ]
    assert not (tmp_path / "pre" / RAW).exists()


def test_sequential_header_cache_preserves_pickle_bytes(tmp_path, monkeypatch):
    second_line = "Cub_5\\pex_MainBus11_MainLn11-12"
    original = csv_text(tops=(LINE_TOP, second_line))
    changed_values = original.replace("1.0,0,", "1.0,900,", 1)
    reordered = csv_text(tops=(second_line, LINE_TOP))
    data = _stage(
        tmp_path, {
            "result1.csv": original,
            "result2.csv": changed_values,
            "result3.csv": reordered,
            "result4.csv": original,
        },
    ) / "data"
    cfg = make_cfg(tmp_path)
    expected = {}
    for source in sorted(data.glob("*.csv")):
        name = cg.get_output_file_name(source.name, TOPO)
        destination = tmp_path / name
        cg.process_file(source, destination, cfg)
        expected[name] = destination.read_bytes()
    assert expected[f"1_sample_{TOPO}.pkl"] != expected[f"2_sample_{TOPO}.pkl"]
    assert pd.read_pickle(tmp_path / f"3_sample_{TOPO}.pkl").columns[1] == "Bus_11_Line_11-12_Isec_L1_A"

    resolve = Mock(wraps=cg._standardized_column_names)
    monkeypatch.setattr(cg, "_standardized_column_names", resolve)
    cg.process_files_sequentially(cfg)

    assert resolve.call_count == 2
    with tarfile.open(tmp_path / "pre" / f"{RAW}_preprocessed.tar") as archive:
        for name, payload in expected.items():
            with archive.extractfile(f"preprocessed_data/{name}") as member:
                assert member.read() == payload


def test_process_files_sequentially_skips_existing_and_keeps_dir_without_tar(tmp_path):
    _stage(tmp_path, {"result1.csv": csv_text()})
    out = tmp_path / "pre" / RAW / "preprocessed_data"
    out.mkdir(parents=True)
    # a pre-existing output must be kept as-is (not recomputed) and still be tarred
    sentinel = pd.DataFrame({"s": [1]})
    sentinel.to_pickle(out / f"1_sample_{TOPO}.pkl")

    cg.process_files_sequentially(make_cfg(tmp_path))

    tar = tmp_path / "pre" / f"{RAW}_preprocessed.tar"
    with tarfile.open(tar) as tf:
        member = tf.extractfile(f"preprocessed_data/1_sample_{TOPO}.pkl")
        pd.testing.assert_frame_equal(pd.read_pickle(member), sentinel)


def test_process_files_sequentially_all_invalid_keeps_directory(tmp_path):
    _stage(tmp_path, {"result1.csv": csv_text(times=TIMES[:3])})
    cg.process_files_sequentially(make_cfg(tmp_path))
    assert not (tmp_path / "pre" / f"{RAW}_preprocessed.tar").exists()
    assert (tmp_path / "pre" / RAW / "labels.csv").is_file()


def test_process_files_sequentially_missing_raw_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Raw data directory not found"):
        cg.process_files_sequentially(make_cfg(tmp_path))


def test_process_files_sequentially_no_input_files_raises(tmp_path):
    _stage(tmp_path, {"notes.txt": "x"})
    with pytest.raises(FileNotFoundError, match=r"No input \.csv files"):
        cg.process_files_sequentially(make_cfg(tmp_path))


def test_unreadable_file_stops_before_the_tar(tmp_path):
    _stage(tmp_path, {"result1.csv": csv_text(), "result2.csv": ""})
    with pytest.raises(RuntimeError, match="result2.csv"):
        cg.process_files_sequentially(make_cfg(tmp_path))
    assert not (tmp_path / "pre" / f"{RAW}_preprocessed.tar").exists()
