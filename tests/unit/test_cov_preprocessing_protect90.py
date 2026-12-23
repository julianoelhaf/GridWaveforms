"""Unit tests for the PROTECT-90 (legacy 90 kV PODES .txt) preprocessing pipeline.

Covers ``gridwaveforms.preprocessing_protect90``:
  * feeder / sub-label parsing with the real regexes from
    ``config/dataset/hv_double_line_90kv.yaml``,
  * header transformation to ``Bus_{bus}_{type}_{id}_{qty}_{phase}_{unit}``,
  * ``standardize_columns`` (numeric coercion, positive-time filter, Line-only),
  * file naming, single-file processing and the sequential driver + tar.

All data is synthetic and written to ``tmp_path``.
"""

import os
import re
import tarfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from gridwaveforms import preprocessing_protect90 as p90
from gridwaveforms.constants import TIME_OUTPUT_NAME

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_90KV = OmegaConf.load(
    os.path.join(REPO_ROOT, "src", "gridwaveforms", "conf", "dataset", "hv_double_line_90kv.yaml")
)
FEEDER_RE = re.compile(str(CFG_90KV.feeder_regex))
SUB_RE = re.compile(str(CFG_90KV.sub_regex))

TOPO = "hv_double_line_90kv"
LINE_TOP = "Cub_1\\Bus1Line_1_2_a_ai_exp_ct_vt"
EXT_TOP = "Cub_3\\Bus2Ext_Grid_1_ai_exp_ct_vt"
SUBS = [
    "Sekundärstrom L1 in A",
    "Sekundärstrom L2 in A",
    "Sekundärstrom L3 in A",
    "Sekundärspannung L1 in V",
    "Sekundärspannung L2 in V",
    "Sekundärspannung L3 in V",
]
LINE_NAMES = [
    "Bus_1_Line_01_02A_cur_L1_A",
    "Bus_1_Line_01_02A_cur_L2_A",
    "Bus_1_Line_01_02A_cur_L3_A",
    "Bus_1_Line_01_02A_vol_L1_V",
    "Bus_1_Line_01_02A_vol_L2_V",
    "Bus_1_Line_01_02A_vol_L3_V",
]
# 10 Hz, 0.5 s span starting at -0.1 s -> -0.1 .. 0.4 (6 samples)
TIMES = ["-0.1", "0.0", "0.1", "0.2", "0.3", "0.4"]


def make_cfg(tmp_path=None, **overrides):
    ds = dict(
        topology=TOPO,
        time_top_label=str(CFG_90KV.time_top_label),
        expected_name=str(CFG_90KV.expected_name),
        feeder_regex=str(CFG_90KV.feeder_regex),
        sub_regex=str(CFG_90KV.sub_regex),
        seperator=";",
        decimal=".",
        encoding="latin-1",
        file_ending=".txt",
        multiple_of=6,
        additional=1,
        sampling_frequency=10,
        duration=0.5,
        expected_start_time=-0.1,
        labels_filename="labels.csv",
        data_samples_foldername="all",
        tmp_data_directory=str(tmp_path / "tmpdir") if tmp_path else "",
        dataset_directory=str(tmp_path / "ds") if tmp_path else "",
    )
    ds.update(overrides)
    return SimpleNamespace(dataset=SimpleNamespace(**ds))


def multiindex_df(columns, rows):
    return pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(columns))


def podes_csv_text(times=TIMES, feeders=(LINE_TOP, EXT_TOP)):
    tops = ["ResultsRepl"] + [f for f in feeders for _ in SUBS]
    subs = ["Zeitpunkt in s"] + SUBS * len(feeders)
    lines = [";".join(tops), ";".join(subs)]
    for i, t in enumerate(times):
        vals = [str(10 * c + i) for c in range(len(subs) - 1)]
        lines.append(";".join([t] + vals))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------- parse_feeder_pf
@pytest.mark.parametrize(
    "top, expected",
    [
        (LINE_TOP, {"bus_id": "1", "ftype": "Line", "fid": "01_02A"}),
        # from/to are ordered ascending and zero-padded; suffix upper-cased
        ("Feld_3\\Bus4Line_4_3_b_ai_exp_ct_vt", {"bus_id": "4", "ftype": "Line", "fid": "03_04B"}),
        ("Cub_2\\Bus12Line_12_10_a_ai_exp_ct_vt", {"bus_id": "12", "ftype": "Line", "fid": "10_12A"}),
        # duplicate marker .1 is accepted but does not change the identity
        ("Cub_1\\Bus2Line_3_4_a_ai_exp_ct_vt.1", {"bus_id": "2", "ftype": "Line", "fid": "03_04A"}),
        (EXT_TOP, {"bus_id": "2", "ftype": "Ext_Grid", "fid": "1"}),
        ("Feld_3\\Bus4Load_2_ai_exp_ct_vt", {"bus_id": "4", "ftype": "Load", "fid": "2"}),
        # element block without a type -> "Other" with the raw block as id
        ("Cub_5\\Bus7_9_ai_exp_ct_vt", {"bus_id": "7", "ftype": "Other", "fid": "_9"}),
    ],
)
def test_parse_feeder_pf_real_regex(top, expected):
    assert p90.parse_feeder_pf(top, FEEDER_RE) == expected


def test_parse_feeder_pf_non_numeric_line_ends_fall_back_to_raw():
    rx = re.compile(r"^Bus(?P<bus_id>\d+)Line_(?P<line_from>\w+)-(?P<line_to>\w+)_(?P<line_suffix>[a-z])$")
    out = p90.parse_feeder_pf("Bus3Line_X-Y_c", rx)
    assert out == {"bus_id": "3", "ftype": "Line", "fid": "X_YC"}


def test_parse_feeder_pf_no_match_returns_none():
    # As documented: transform_headers then keeps the column as "Top__Sub".
    assert p90.parse_feeder_pf("not a feeder", FEEDER_RE) is None


# --------------------------------------------------------------- parse_sub_pf
@pytest.mark.parametrize(
    "sub, expected",
    [
        ("Sekundärstrom L1 in A", {"qty": "cur", "phase": "L1", "unit": "A"}),
        ("Sekundärstrom L3 in A", {"qty": "cur", "phase": "L3", "unit": "A"}),
        ("Sekundärspannung L2 in V", {"qty": "vol", "phase": "L2", "unit": "V"}),
    ],
)
def test_parse_sub_pf(sub, expected):
    assert p90.parse_sub_pf(sub, SUB_RE) == expected


@pytest.mark.parametrize(
    "sub", ["Sekundärstrom L4 in A", "Primärstrom L1 in A", "Sekundärstrom L1 in kA", ""]
)
def test_parse_sub_pf_returns_none_on_mismatch(sub):
    assert p90.parse_sub_pf(sub, SUB_RE) is None


# ----------------------------------------------------------- transform_headers
def test_transform_headers_maps_time_and_feeders():
    cols = [("ResultsRepl", "Zeitpunkt in s")] + [(LINE_TOP, s) for s in SUBS]
    df = multiindex_df(cols, [[0.1] + list(range(6))])
    out = p90.transform_headers(df, make_cfg())
    assert list(out.columns) == [TIME_OUTPUT_NAME] + LINE_NAMES
    assert out.iloc[0].tolist() == [0.1, 0, 1, 2, 3, 4, 5]
    # input untouched
    assert isinstance(df.columns, pd.MultiIndex)


def test_transform_headers_keeps_unparseable_sub_as_top_sub():
    cols = [("ResultsRepl", "Zeitpunkt in s"), (LINE_TOP, "Wirkleistung in MW")]
    out = p90.transform_headers(multiindex_df(cols, [[0.1, 1.0]]), make_cfg())
    assert list(out.columns) == [TIME_OUTPUT_NAME, f"{LINE_TOP}__Wirkleistung in MW"]


def test_transform_headers_keeps_unparseable_top_as_top_sub():
    cols = [("ResultsRepl", "Zeitpunkt in s"), ("Mystery", "Sekundärstrom L1 in A")]
    out = p90.transform_headers(multiindex_df(cols, [[0.1, 1.0]]), make_cfg())
    assert list(out.columns) == [TIME_OUTPUT_NAME, "Mystery__Sekundärstrom L1 in A"]


def test_transform_headers_flat_columns_returned_unchanged_copy():
    df = pd.DataFrame({"a": [1], "b": [2]})
    out = p90.transform_headers(df, make_cfg())
    assert list(out.columns) == ["a", "b"]
    assert out is not df


@pytest.mark.parametrize("field", ["feeder_regex", "sub_regex"])
def test_transform_headers_invalid_regex_raises(field):
    df = multiindex_df([("ResultsRepl", "Zeitpunkt in s")], [[0.1]])
    with pytest.raises(ValueError, match=f"Invalid {field}"):
        p90.transform_headers(df, make_cfg(**{field: "(unclosed"}))


# --------------------------------------------------------- standardize_columns
def test_standardize_columns_filters_time_and_keeps_only_lines():
    cols = (
        [("ResultsRepl", "Zeitpunkt in s")]
        + [(LINE_TOP, s) for s in SUBS]
        + [(EXT_TOP, s) for s in SUBS]
    )
    rows = [
        [-0.1] + [1] * 12,
        [0.0] + [2] * 12,
        [0.1] + ["3"] * 6 + [3] * 6,  # strings are coerced to numbers
        [0.2] + ["bad"] + [4] * 11,   # unparseable -> NaN
    ]
    out = p90.standardize_columns(multiindex_df(cols, rows), make_cfg())

    # Ext_Grid columns dropped, time appended last
    assert list(out.columns) == LINE_NAMES + [TIME_OUTPUT_NAME]
    # only strictly positive timestamps survive, index reset
    assert out[TIME_OUTPUT_NAME].tolist() == [0.1, 0.2]
    assert list(out.index) == [0, 1]
    assert out[LINE_NAMES[1]].tolist() == [3.0, 4.0]
    assert pd.isna(out.loc[1, LINE_NAMES[0]])
    assert out.loc[0, LINE_NAMES[0]] == 3.0


# --------------------------------------------------------- get_output_file_name
@pytest.mark.parametrize(
    "fname, expected",
    [
        ("Results_17.txt", f"17_sample_{TOPO}.pkl"),
        ("ResultsRepl_0003.txt", f"0003_sample_{TOPO}.pkl"),
    ],
)
def test_get_output_file_name(fname, expected):
    assert p90.get_output_file_name(fname, TOPO) == expected


# ------------------------------------------------------------- process_file
def test_process_file_writes_standardized_pickle(tmp_path):
    src = tmp_path / "Results_1.txt"
    src.write_text(podes_csv_text(), encoding="latin-1")
    dst = tmp_path / "out.pkl"

    p90.process_file(str(src), str(dst), make_cfg())

    df = pd.read_pickle(dst)
    assert list(df.columns) == LINE_NAMES + [TIME_OUTPUT_NAME]
    assert df.shape == (4, 7)  # t = 0.1, 0.2, 0.3, 0.4
    assert df[TIME_OUTPUT_NAME].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    # first line column holds 10*0 + row index (rows 2..5 survive)
    assert df[LINE_NAMES[0]].tolist() == [2, 3, 4, 5]
    assert df[LINE_NAMES[5]].tolist() == [52, 53, 54, 55]


def test_process_file_invalid_timestamps_writes_nothing(tmp_path):
    src = tmp_path / "Results_1.txt"
    src.write_text(podes_csv_text(), encoding="latin-1")
    dst = tmp_path / "out.pkl"
    # 20 Hz expected but the file is sampled at 10 Hz
    p90.process_file(str(src), str(dst), make_cfg(sampling_frequency=20))
    assert not dst.exists()


def test_process_file_unreadable_input_writes_nothing(tmp_path):
    dst = tmp_path / "out.pkl"
    p90.process_file(str(tmp_path / "missing.txt"), str(dst), make_cfg())
    assert not dst.exists()


# ---------------------------------------------------- prepare_preprocessed_dir
def test_prepare_preprocessed_dir_copies_labels(tmp_path):
    cfg = make_cfg(tmp_path)
    topo_dir = tmp_path / "tmpdir" / TOPO
    topo_dir.mkdir(parents=True)
    (topo_dir / "labels.csv").write_text("rep_id;x\n1;2\n")

    root, data = p90.prepare_preprocessed_dir(cfg)

    assert root == str(tmp_path / "tmpdir" / f"{TOPO}_preprocessed")
    assert data == os.path.join(root, "preprocessed_data")
    assert os.path.isdir(data)
    with open(os.path.join(root, "labels.csv")) as f:
        assert f.read() == "rep_id;x\n1;2\n"


def test_prepare_preprocessed_dir_missing_labels_raises(tmp_path):
    (tmp_path / "tmpdir" / TOPO).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="labels.csv file not found"):
        p90.prepare_preprocessed_dir(make_cfg(tmp_path))


# ------------------------------------------------- process_files_sequentially
def _stage_raw(tmp_path, base, files):
    data_dir = base / TOPO / "all"
    data_dir.mkdir(parents=True)
    (base / TOPO / "labels.csv").write_text("rep_id;x\n1;2\n")
    for name, text in files.items():
        (data_dir / name).write_text(text, encoding="latin-1")
    (tmp_path / "ds").mkdir(exist_ok=True)
    return data_dir


def test_process_files_sequentially_builds_tar(tmp_path):
    _stage_raw(
        tmp_path,
        tmp_path / "tmpdir",
        {
            "Results_1.txt": podes_csv_text(),
            "Results_2.txt": podes_csv_text(times=TIMES[:4]),  # too short -> skipped
            "notes.md": "ignored",
        },
    )
    cfg = make_cfg(tmp_path)

    p90.run_preprocessing_protect90(cfg)

    tar_path = tmp_path / "ds" / f"{TOPO}_preprocessed.tar"
    with tarfile.open(tar_path) as tf:
        names = sorted(m.name for m in tf.getmembers())
    assert names == [
        "labels.csv",
        "preprocessed_data",
        f"preprocessed_data/1_sample_{TOPO}.pkl",
    ]


def test_process_files_sequentially_skips_already_processed_outputs(tmp_path):
    _stage_raw(tmp_path, tmp_path / "tmpdir", {"Results_1.txt": podes_csv_text()})
    out_dir = tmp_path / "tmpdir" / f"{TOPO}_preprocessed" / "preprocessed_data"
    out_dir.mkdir(parents=True)
    sentinel = pd.DataFrame({"sentinel": [1]})
    sentinel.to_pickle(out_dir / f"1_sample_{TOPO}.pkl")

    p90.process_files_sequentially(make_cfg(tmp_path))

    pd.testing.assert_frame_equal(
        pd.read_pickle(out_dir / f"1_sample_{TOPO}.pkl"), sentinel
    )


def test_process_files_sequentially_existing_tar_short_circuits(tmp_path):
    (tmp_path / "ds").mkdir()
    tar_path = tmp_path / "ds" / f"{TOPO}_preprocessed.tar"
    tar_path.write_bytes(b"existing")
    # no raw data at all: would raise if it did not short-circuit
    p90.process_files_sequentially(make_cfg(tmp_path))
    assert tar_path.read_bytes() == b"existing"


def test_process_files_sequentially_missing_topology_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Temporary data directory"):
        p90.process_files_sequentially(make_cfg(tmp_path))


def test_process_files_sequentially_no_input_files_raises(tmp_path):
    _stage_raw(tmp_path, tmp_path / "tmpdir", {"readme.csv": "x"})
    with pytest.raises(FileNotFoundError, match=r"No input \.txt files"):
        p90.process_files_sequentially(make_cfg(tmp_path))


def test_process_files_sequentially_empty_tmpdir_env_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", "")
    cfg = make_cfg(tmp_path, tmp_data_directory="")
    with pytest.raises(EnvironmentError, match="No TMPDIR"):
        p90.process_files_sequentially(cfg)


def test_process_files_sequentially_uses_tmpdir_fallback_for_labels(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    _stage_raw(tmp_path, staging, {"Results_1.txt": podes_csv_text()})
    monkeypatch.setenv("TMPDIR", str(staging))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    p90.process_files_sequentially(make_cfg(tmp_path, tmp_data_directory=""))

    assert (tmp_path / "ds" / f"{TOPO}_preprocessed.tar").is_file()


def test_unreadable_file_stops_before_the_tar(tmp_path):
    _stage_raw(tmp_path, tmp_path / "tmpdir", {"Results_1.txt": podes_csv_text(), "Results_2.txt": ""})
    with pytest.raises(RuntimeError, match="Results_2.txt"):
        p90.process_files_sequentially(make_cfg(tmp_path))
    assert not (tmp_path / "ds" / f"{TOPO}_preprocessed.tar").exists()


def test_invalid_file_is_picked_up_after_repair(tmp_path):
    data = _stage_raw(tmp_path, tmp_path / "tmpdir", {
        "Results_1.txt": podes_csv_text(), "Results_2.txt": podes_csv_text(times=TIMES[:4]),
    })
    p90.process_files_sequentially(make_cfg(tmp_path))
    (data / "Results_2.txt").write_text(podes_csv_text(), encoding="latin-1")
    p90.process_files_sequentially(make_cfg(tmp_path))
    with tarfile.open(tmp_path / "ds" / f"{TOPO}_preprocessed.tar") as tf:
        assert f"preprocessed_data/2_sample_{TOPO}.pkl" in tf.getnames()


def test_shipped_90kv_config_accepts_a_recording_until_one_second():
    from hydra import compose, initialize_config_module

    from gridwaveforms.preprocessing_helper import validate_timestamp_column

    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose("main-config", overrides=["dataset=hv_double_line_90kv"])
    column = pd.MultiIndex.from_tuples([(cfg.dataset.time_top_label, cfg.dataset.expected_name)])
    times = np.arange(-640, 6401) / 6400
    assert validate_timestamp_column(pd.DataFrame(times, columns=column), cfg)
    assert not validate_timestamp_column(pd.DataFrame(times[:-640], columns=column), cfg)


def test_failed_archive_step_keeps_the_record_of_skipped_files(tmp_path, monkeypatch):
    data = _stage_raw(tmp_path, tmp_path / "tmpdir", {
        "Results_1.txt": podes_csv_text(), "Results_2.txt": podes_csv_text(times=TIMES[:4]),
    })
    p90.process_files_sequentially(make_cfg(tmp_path))
    (data / "Results_2.txt").write_text(podes_csv_text(), encoding="latin-1")

    def disk_full(*_a, **_k):
        raise OSError("No space left on device")

    with monkeypatch.context() as mp:
        mp.setattr(p90, "create_tar_archive", disk_full)
        with pytest.raises(OSError, match="No space left"):
            p90.process_files_sequentially(make_cfg(tmp_path))

    p90.process_files_sequentially(make_cfg(tmp_path))
    with tarfile.open(tmp_path / "ds" / f"{TOPO}_preprocessed.tar") as tf:
        assert f"preprocessed_data/2_sample_{TOPO}.pkl" in tf.getnames()
