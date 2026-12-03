"""Unit tests for the shared validation / naming / tar helpers.

Covers the parts of ``gridwaveforms.preprocessing_helper`` not exercised by
``test_preprocessing_helper.py``: timestamp validation, measurement-header
validation, the combined ``validate_dataframe``, string cleaners,
``make_output_name`` and the remaining ``create_tar_archive`` branches.
"""

import pickle
import tarfile
from types import SimpleNamespace

import pandas as pd
import pytest

from gridwaveforms.preprocessing_helper import (
    ValidationResult,
    clean,
    create_tar_archive,
    make_output_name,
    to_str_clean,
    validate_dataframe,
    validate_measurement_columns,
    validate_timestamp_column,
)

TIME_TOP = "EvemtResult"
TIME_SUB = "b:tnow in s"
FEEDER_RE = r"^Cub_\d+\\pex_MainBus\d+_MainLn\d+-\d+$"
SUB_RE = r"^c:(Isec|Usec):[ABC] in (A|V)$"
TOP = "Cub_1\\pex_MainBus1_MainLn1-2"
SUBS = [
    "c:Isec:A in A",
    "c:Isec:B in A",
    "c:Isec:C in A",
    "c:Usec:A in V",
    "c:Usec:B in V",
    "c:Usec:C in V",
]


def make_cfg(**overrides):
    ds = dict(
        sampling_frequency=10,
        duration=0.5,
        expected_start_time=0.0,
        time_top_label=TIME_TOP,
        expected_name=TIME_SUB,
        feeder_regex=FEEDER_RE,
        sub_regex=SUB_RE,
        multiple_of=6,
        additional=1,
    )
    ds.update(overrides)
    return SimpleNamespace(dataset=SimpleNamespace(**ds))


def time_df(times, top=TIME_TOP, sub=TIME_SUB):
    return pd.DataFrame({(top, sub): times})


def full_df(times, subs=SUBS, top=TOP, time_sub=TIME_SUB):
    cols = [(TIME_TOP, time_sub)] + [(top, s) for s in subs]
    rows = [[t] + [0.0] * len(subs) for t in times]
    return pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(cols))


# 10 Hz, start 0.0, span 0.5 s -> 6 samples
GOOD = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


# ----------------------------------------------------- validate_timestamp_column
def test_timestamp_valid_zero_start():
    assert validate_timestamp_column(time_df(GOOD), make_cfg()) is True


def test_timestamp_valid_positive_start_uses_start_plus_duration():
    # EvEMTBench style: expected_start_time=1.0, duration=0.5 -> 1.0 .. 1.5
    times = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    assert validate_timestamp_column(time_df(times), make_cfg(expected_start_time=1.0)) is True


def test_timestamp_valid_negative_start():
    # start -0.1, span 0.5 -> -0.1 .. 0.4
    times = [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
    assert validate_timestamp_column(time_df(times), make_cfg(expected_start_time=-0.1)) is True


def test_timestamp_tolerates_one_missing_sample_and_small_jitter():
    # last sample missing (|n - n_exp| == 1) and 0.1% jitter on dt
    times = [0.0, 0.1001, 0.2, 0.3, 0.4]
    assert validate_timestamp_column(time_df(times), make_cfg()) is True


@pytest.mark.parametrize(
    "sub",
    ["b:tnow in s.1", "  b:tnow   in s ", "time", "time_s", "t"],
)
def test_timestamp_column_found_via_cleaning_and_fallback_candidates(sub):
    assert validate_timestamp_column(time_df(GOOD, sub=sub), make_cfg()) is True


@pytest.mark.parametrize(
    "times, cfg_over",
    [
        (GOOD, dict(sampling_frequency=0)),           # invalid config
        (GOOD, dict(duration=-1)),                    # invalid config
        ([0.0, 0.1], {}),                             # < 3 samples
        ([0.0, "x", 0.1], {}),                        # only 2 numeric samples
        ([0.0, 0.2, 0.1, 0.3, 0.4, 0.5], {}),         # not monotonic
        ([0.0, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5], {}),    # repeated timestamp
        ([0.0, 0.05, 0.1, 0.15, 0.2, 0.25], {}),      # dt = 0.05 != 0.1
        ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], {}),         # start 0.5 != 0.0
        ([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], {}),  # end 0.7 != 0.5
        ([0.0, 0.1, 0.2, 0.5], {}),                   # gap: n=4 vs n_exp=6
    ],
)
def test_timestamp_invalid_cases(times, cfg_over):
    assert validate_timestamp_column(time_df(times), make_cfg(**cfg_over)) is False


def test_timestamp_rejects_flat_columns():
    assert validate_timestamp_column(pd.DataFrame({"t": GOOD}), make_cfg()) is False


def test_timestamp_rejects_missing_time_column():
    assert validate_timestamp_column(time_df(GOOD, top="Other"), make_cfg()) is False
    assert validate_timestamp_column(time_df(GOOD, sub="voltage"), make_cfg()) is False


# --------------------------------------------------- validate_measurement_columns
def test_measurement_columns_valid():
    assert validate_measurement_columns(full_df(GOOD), make_cfg()) is True


def test_measurement_columns_whitespace_is_normalized():
    df = full_df(GOOD, subs=["c:Isec:A  in A"], top=" Cub_1\\pex_MainBus1_MainLn1-2 ")
    assert validate_measurement_columns(df, make_cfg()) is True


@pytest.mark.parametrize(
    "df",
    [
        full_df(GOOD, time_sub="time"),                     # wrong time sub-label
        full_df(GOOD, top="Cub_1\\pex_MainBus1_Ld3"),       # top not matching feeder_regex
        full_df(GOOD, subs=["c:Isec:D in A"]),              # sub not matching sub_regex
        full_df(GOOD, subs=["c:Isec:A in A", "c:Isec:A in kA"]),
    ],
)
def test_measurement_columns_invalid(df):
    assert validate_measurement_columns(df, make_cfg()) is False


def test_measurement_columns_many_bad_columns_still_false():
    df = full_df(GOOD, subs=[f"bad{i}" for i in range(15)])
    assert validate_measurement_columns(df, make_cfg()) is False


def test_measurement_columns_rejects_flat_columns():
    assert validate_measurement_columns(pd.DataFrame({"a": [1]}), make_cfg()) is False


def test_measurement_columns_invalid_regex_returns_false():
    assert validate_measurement_columns(full_df(GOOD), make_cfg(sub_regex="(")) is False


# ----------------------------------------------------------- validate_dataframe
def test_validate_dataframe_all_ok():
    assert validate_dataframe(full_df(GOOD), make_cfg()) == ValidationResult(
        ok=True, structure_ok=True, timestamp_ok=True, measurements_ok=True
    )


def test_validate_dataframe_reports_each_failure():
    # 5 measurement columns -> structure fails; bad sub -> measurements fail;
    # timestamps fine
    df = full_df(GOOD, subs=SUBS[:4] + ["nonsense"])
    assert validate_dataframe(df, make_cfg()) == ValidationResult(
        ok=False, structure_ok=False, timestamp_ok=True, measurements_ok=False
    )


def test_validate_dataframe_timestamp_only_failure():
    df = full_df([0.0, 0.1, 0.2])
    assert validate_dataframe(df, make_cfg()) == ValidationResult(
        ok=False, structure_ok=True, timestamp_ok=False, measurements_ok=True
    )


# ---------------------------------------------------------- cleaners / naming
@pytest.mark.parametrize(
    "raw, expected",
    [("  a \t b\n c  ", "a b c"), ("x.1", "x.1"), (12, "12"), ("", "")],
)
def test_clean(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [(None, ""), ("  Isec\t A  ", "Isec A"), ("MiXeD", "MiXeD"), (3.5, "3.5")],
)
def test_to_str_clean(raw, expected):
    assert to_str_clean(raw) == expected


def test_make_output_name():
    assert (
        make_output_name(ftype="Line", fid="01_02A", bus="1", qty="cur", phase="L1", unit="A")
        == "Bus_1_Line_01_02A_cur_L1_A"
    )
    assert (
        make_output_name("Transformer", "1-ExtGrid1", "1", "Isec", "L3", "A")
        == "Bus_1_Transformer_1-ExtGrid1_Isec_L3_A"
    )


# ----------------------------------------------------- create_tar_archive extras
def _pkl(path, payload=1):
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def test_create_tar_archive_empty_input_creates_nothing(tmp_path):
    tar_path = tmp_path / "x.tar"
    create_tar_archive([], str(tar_path))
    assert not tar_path.exists()


def test_create_tar_archive_directory_and_filtering(tmp_path):
    data = tmp_path / "preprocessed_data"
    (data / "sub").mkdir(parents=True)
    _pkl(data / "sub" / "1_sample.pkl")
    labels = tmp_path / "labels.csv"
    labels.write_text("a\n1\n")
    notes = tmp_path / "notes.txt"
    notes.write_text("skip me")
    tar_path = tmp_path / "out.tar"

    create_tar_archive(
        [str(labels), str(data), str(notes), str(tmp_path / "missing.pkl")], str(tar_path)
    )

    with tarfile.open(tar_path) as tf:
        names = sorted(m.name for m in tf.getmembers())
    assert names == [
        "labels.csv",
        "preprocessed_data",
        "preprocessed_data/sub",
        "preprocessed_data/sub/1_sample.pkl",
    ]


def test_create_tar_archive_directory_without_pkl_creates_nothing(tmp_path):
    data = tmp_path / "preprocessed_data"
    data.mkdir()
    (data / "a.csv").write_text("x")
    tar_path = tmp_path / "out.tar"
    create_tar_archive([str(data)], str(tar_path))
    assert not tar_path.exists()
    assert not list(tmp_path.glob("*.tmp*"))


def test_create_tar_archive_compressed(tmp_path):
    p = _pkl(tmp_path / "0.pkl", {"v": 42})
    tar_path = tmp_path / "out.tar.gz"
    create_tar_archive([str(p)], str(tar_path), compress=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        member = tf.extractfile("0.pkl")
        assert pickle.loads(member.read()) == {"v": 42}


def test_create_tar_archive_skips_symlinks_by_default(tmp_path):
    real = _pkl(tmp_path / "real.pkl")
    link = tmp_path / "link.pkl"
    link.symlink_to(real)
    tar_path = tmp_path / "out.tar"

    create_tar_archive([str(link)], str(tar_path))
    assert not tar_path.exists()  # only input was a skipped symlink


def test_create_tar_archive_follow_symlinks_stores_target_content(tmp_path):
    real = _pkl(tmp_path / "real.pkl", "payload")
    link = tmp_path / "link.pkl"
    link.symlink_to(real)
    tar_path = tmp_path / "out.tar"

    create_tar_archive([str(link)], str(tar_path), follow_symlinks=True)
    with tarfile.open(tar_path) as tf:
        m = tf.getmember("link.pkl")
        assert m.isfile()
        assert pickle.loads(tf.extractfile(m).read()) == "payload"
