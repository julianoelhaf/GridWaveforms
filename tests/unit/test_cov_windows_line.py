"""Coverage tests for the multi_grid double-ended line view: create_line_windows (label lookup,
target-line parsing, per-line episodes, full pipeline) and check_line_windows (every
validator branch + CLI). Synthetic 6.4 kHz results with two lines; all files in tmp_path.

Per line-episode geometry (onset half a sample after k=3200, +/-80 ms, 20 ms / 5 ms):
29 windows of 128 samples x 12 channels; on the target line 3 windows are fault_start and
13 in_fault, the non-target line is all clean.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import check_line_windows as clw
from gridwaveforms import create_line_windows as clwin
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.preprocessing_sim_data_multigrid import GENERIC_LINE_CHANNELS
from gridwaveforms.windows_helper import generate_paths

FS = 6400
T_ONSET = (3200 + 0.5) / FS
N_WIN = 29
L = 128
LINES = ("0-1-0", "1-2-0")


def _cfg(tmp_path: Path):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology="mv_template_20kv",
            raw_foldername="Template20kV",
            sampling_frequency=FS,
            duration=1.0,
            expected_start_time=0.0,
            event_start_column="events/event_start",
            labels_filename="settings_clean.csv",
            labels_foldername="labels",
            dataset_directory=str(tmp_path / "ds"),
            raw_directory=str(tmp_path / "raw"),
            preprocessed_directory=str(tmp_path / "pre"),
            windows_directory=str(tmp_path / "win"),
            tmp_data_directory=str(tmp_path / "tmp"),
        ),
        window_extraction=SimpleNamespace(
            window_length=0.02, step_length_seconds=0.005, period_of_interest=0.08, windows_local_dir="w",
        ),
        training=SimpleNamespace(target_label="y_event_present"),
        batch_size=2,
    )


def _result_df(result_id: int, lines=LINES) -> pd.DataFrame:
    k = np.arange(FS)
    data = {TIME_OUTPUT_NAME: k / FS}
    for li, lid in enumerate(lines):
        for ci, ch in enumerate(GENERIC_LINE_CHANNELS):
            data[f"Line{lid}__{ch}"] = (k + 10_000 * ci + 200_000 * li + 1_000_000 * result_id).astype(np.float32)
    return pd.DataFrame(data)


def _label_row(sim_idx: int, **overrides) -> dict:
    row = {
        "general/sim_idx": sim_idx,
        "general/grid_graph": f"graphs/graph_grid{sim_idx}.pickle",
        "events/event_type": "flt_1phg_shc",
        "events/event_start": T_ONSET,
        "events/event_target": "MainLn_1_0_0",  # reversed bus order -> line 0-1-0
        "events/event_flt_target_line_location": 30.0,
        "events/event_flt_shc_resistance": 1.0,
        "events/event_flt_hif_resistance": np.nan,
        "events/event_phase_select_1ph": "C",
        "events/event_phase_select_2ph": np.nan,
        "events/event_iflt_arc_on": np.nan,
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------- #
# Target line / graph id parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "target, expected",
    [
        ("MainLn_0_1_0", "0-1-0"),
        ("MainLn_12_3_1", "3-12-1"),
        ("MainLn1-2", "1-2-0"),
        ("MainLn2-1A", "1-2-0"),
        ("MainLn_4-3b", "3-4-1"),
        ("Cubicle\\pex_MainLn7-8C", "7-8-2"),
        ("", None),
        ("nan", None),
        ("None", None),
        ("Bus7", None),
    ],
)
def test_target_line_id(target, expected):
    assert clwin._target_line_id(pd.Series({"events/event_target": target})) == expected


def test_target_line_id_missing_column():
    assert clwin._target_line_id(pd.Series({"x": 1})) is None


def test_graph_id_is_namespaced_by_grid_family(tmp_path):
    cfg = _cfg(tmp_path)
    assert clwin._graph_id(pd.Series({"general/grid_graph": " graphs/graph_grid7.pickle "}), cfg) == (
        "Template20kV__graph_grid7", "graphs/graph_grid7.pickle",
    )
    assert clwin._graph_id(pd.Series(dtype=object), cfg) == ("Template20kV__unknown", "")


def test_graph_id_nan_is_unknown(tmp_path):
    gid, _ = clwin._graph_id(pd.Series({"general/grid_graph": np.nan}), _cfg(tmp_path))
    assert gid == "Template20kV__unknown"


def test_line_label_row_only_rewrites_non_target():
    base = pd.Series(_label_row(0))
    assert clwin._line_label_row(base, True) is base
    other = clwin._line_label_row(base, False)
    assert other["events/event_type"] == "no_event"
    assert base["events/event_type"] == "flt_1phg_shc"  # original untouched


def test_line_key_parts():
    assert clwin._line_key_parts("3-12-1") == (3, 12, 1)


# --------------------------------------------------------------------------- #
# Labels file discovery + indexing
# --------------------------------------------------------------------------- #


def test_find_labels_file_priority_and_fallbacks(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="Labels file not found for Template20kV"):
        clwin._find_labels_file(cfg)

    raw_labels = tmp_path / "raw" / "Template20kV" / "labels"
    raw_labels.mkdir(parents=True)
    (raw_labels / "settings_v2.csv").write_text("a\n")
    (raw_labels / "settings_v3.csv").write_text("a\n")
    assert clwin._find_labels_file(cfg) == str(raw_labels / "settings_v2.csv")  # glob fallback, sorted

    (raw_labels / "settings.csv").write_text("a\n")
    assert clwin._find_labels_file(cfg) == str(raw_labels / "settings.csv")

    pre = tmp_path / "pre" / "Template20kV"
    pre.mkdir(parents=True)
    (pre / "settings_clean.csv").write_text("a\n")
    assert clwin._find_labels_file(cfg) == str(pre / "settings_clean.csv")  # preprocessed root first


def _write_labels(cfg, rows):
    d = Path(cfg.dataset.preprocessed_directory) / cfg.dataset.raw_foldername
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "settings_clean.csv", index=False)


def test_load_labels_indexed_by_sim_idx(tmp_path):
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [_label_row(3), _label_row(1), {**_label_row(0), "general/sim_idx": "bad"}])
    df = clwin.load_labels_indexed(cfg)
    assert list(df.index) == [3, 1]
    assert df.index.dtype == np.int64


def test_load_labels_indexed_by_result_file_path(tmp_path):
    cfg = _cfg(tmp_path)
    rows = []
    for i, p in ((0, "out/result12.csv"), (1, "out/result4.csv"), (2, "out/other.csv")):
        r = _label_row(i)
        del r["general/sim_idx"]
        r["general/result_file_path"] = p
        rows.append(r)
    _write_labels(cfg, rows)
    assert list(clwin.load_labels_indexed(cfg).index) == [12, 4]


def test_load_labels_indexed_without_id_column_raises(tmp_path):
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [{"events/event_type": "no_event"}])
    with pytest.raises(KeyError, match="neither 'general/sim_idx' nor 'general/result_file_path'"):
        clwin.load_labels_indexed(cfg)


# --------------------------------------------------------------------------- #
# extract_result_line_windows
# --------------------------------------------------------------------------- #


def test_extract_result_line_windows_identity_and_per_line_labels(tmp_path):
    cfg = _cfg(tmp_path)
    xs, ys = clwin.extract_result_line_windows(_result_df(3), 3, pd.Series(_label_row(3)), cfg)
    assert len(xs) == len(ys) == 2
    for li, (x, y) in enumerate(zip(xs, ys)):
        assert x.shape == (N_WIN, L, 12) and x.dtype == np.float32
        # generic channel order kept; X content belongs to this line
        assert x[0, 0, 0] == 2689 + 200_000 * li + 3_000_000
        assert x[0, 0, 11] == 2689 + 110_000 + 200_000 * li + 3_000_000
        assert set(y["sample_id"]) == {3 * clwin.LINE_STRIDE + li}
        assert set(y["line_id"]) == {LINES[li]}
        assert set(y["graph_id"]) == {"Template20kV__graph_grid3"}
        assert set(y["result_id"]) == {3}
    tgt, non = ys
    assert set(tgt["is_target_line"]) == {1} and set(non["is_target_line"]) == {0}
    assert (tgt["bus_a"].iloc[0], tgt["bus_b"].iloc[0]) == (0, 1)
    assert (non["bus_a"].iloc[0], non["bus_b"].iloc[0]) == (1, 2)
    assert list(tgt["status"]) == ["clean"] * 13 + ["fault_start"] * 3 + ["in_fault"] * 13
    assert set(tgt["y_phase_C"]) == {1}
    assert set(non["status"]) == {"clean"} and int(non["y_event_present"].sum()) == 0


def test_extract_result_line_windows_failing_line_is_skipped(tmp_path):
    """An unparseable event on the target line fails only that line; the others become
    no_event episodes and are still produced."""
    cfg = _cfg(tmp_path)
    row = pd.Series(_label_row(0, **{"events/event_type": "flt_bogus"}))
    xs, ys = clwin.extract_result_line_windows(_result_df(0), 0, row, cfg)
    assert len(ys) == 1
    assert set(ys[0]["line_id"]) == {"1-2-0"}


def test_extract_result_line_windows_no_windows(tmp_path):
    cfg = _cfg(tmp_path)
    row = pd.Series(_label_row(0, **{"events/event_start": 9.0}))  # outside the data
    assert clwin.extract_result_line_windows(_result_df(0), 0, row, cfg) == ([], [])


# --------------------------------------------------------------------------- #
# create_line_windows pipeline
# --------------------------------------------------------------------------- #


def _write_results(cfg, result_ids):
    d = Path(cfg.dataset.preprocessed_directory) / cfg.dataset.raw_foldername / "preprocessed_data"
    d.mkdir(parents=True, exist_ok=True)
    for r in result_ids:
        _result_df(r).to_pickle(d / f"{r}_sample_mv_template_20kv.pkl")
    return d


def test_create_line_windows_end_to_end_passes_line_checker(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [_label_row(0), _label_row(1, **{"events/event_target": "MainLn1-2"}),
                        _label_row(2, **{"events/event_type": "NoEvent", "events/event_target": np.nan})])
    d = _write_results(cfg, [0, 1, 2, 5])  # 5 has no label row -> skipped
    pd.DataFrame().to_pickle(d / "6_sample_mv_template_20kv.pkl")  # empty result -> skipped

    def boom(*_a, **_k):
        raise RuntimeError("report failed")

    monkeypatch.setattr(clwin, "generate_window_report", boom)  # non-fatal
    clwin.create_line_windows.__wrapped__(cfg)

    x_path, y_path = generate_paths(cfg)
    N = 3 * 2 * N_WIN
    assert os.path.getsize(x_path) == N * L * 12 * 4
    y = pd.read_parquet(y_path)
    assert len(y) == N
    # result 0 faults line 0-1-0, result 1 faults line 1-2-0, result 2 has no event
    tgt = y[y["is_target_line"] == 1].groupby("result_id")["line_id"].first().to_dict()
    assert tgt == {0: "0-1-0", 1: "1-2-0"}
    assert int(y.loc[y["result_id"] == 2, "y_event_present"].sum()) == 0
    assert int(y["y_fault_present"].sum()) == 2 * 16

    meta = json.loads(Path(x_path + ".meta.json").read_text())
    assert meta["shape"] == [N, L, 12]
    assert meta["feature_names"] == list(GENERIC_LINE_CHANNELS)
    assert meta["feature_groups"]["currents"] == [0, 1, 2, 6, 7, 8]
    assert meta["feature_groups"]["voltages"] == [3, 4, 5, 9, 10, 11]
    assert meta["feature_groups"]["end_a"] == list(range(6))
    assert meta["extra"]["view"] == "double_line" and meta["extra"]["channels_per_line"] == 12

    manifest = json.loads(Path(x_path + ".manifest.json").read_text())
    assert manifest["shape"] == {"n": N, "l": L, "f": 12}
    assert Path(x_path + ".manifest.done").exists()

    assert clw.check_line_window_set(x_path) == []


def test_create_line_windows_no_output_raises(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [_label_row(0)])
    _write_results(cfg, [3])  # no label for result 3
    with pytest.raises(RuntimeError, match="No windows produced"):
        clwin.create_line_windows.__wrapped__(cfg)


def test_create_line_windows_rejects_bad_sampling_frequency(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.dataset.sampling_frequency = 0
    with pytest.raises(ValueError, match="sampling_frequency and dataset.duration must be > 0"):
        clwin.create_line_windows.__wrapped__(cfg)


# --------------------------------------------------------------------------- #
# check_line_windows
# --------------------------------------------------------------------------- #


@pytest.fixture
def produced_set(tmp_path, monkeypatch):
    """A real line-view set produced by create_line_windows (2 results x 2 lines)."""
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [_label_row(0), _label_row(1, **{"events/event_type": "NoEvent", "events/event_target": np.nan})])
    _write_results(cfg, [0, 1])
    monkeypatch.setattr(clwin, "generate_window_report", lambda *_a, **_k: "r.md")
    clwin.create_line_windows.__wrapped__(cfg)
    x_path, y_path = generate_paths(cfg)
    assert clw.check_line_window_set(x_path) == []
    return x_path, y_path


def _mutate_y(y_path, fn):
    y = pd.read_parquet(y_path)
    y = fn(y)
    y.to_parquet(y_path)


def test_sibling_y():
    assert Path(clw._sibling_y("/a/X_topo_W0p020.raw")) == Path("/a/y_topo_W0p020.parquet")
    assert Path(clw._sibling_y("/a/other.raw")) == Path("/a/y_other.raw.parquet")


@pytest.mark.parametrize(
    "mutate, tag",
    [
        (lambda y: y.assign(graph_id=y["graph_id"].where(y.index != 0, None)), "[line-graph]"),
        (lambda y: y.assign(is_target_line=y["is_target_line"].where(y.index != 0, 2)), "[line-target]"),
        (lambda y: y.assign(bus_a=5), "[line-bus]"),
        (lambda y: y.assign(line_id="0-1"), "line_id not in '<a>-<b>-<circuit>' form"),
        (lambda y: y.assign(line_id="a-b-0"), "non-integer bus fields"),
        (lambda y: y.assign(result_id=y["result_id"] + 1), "sample_id//10000 != result_id"),
        (lambda y: y.assign(line_id=y["line_id"].where(y.index % 2 == 0, "0-1-9")), "line_id varies within"),
        (lambda y: y.assign(y_event_present=1), "non-target-line windows have y_event_present != 0"),
    ],
)
def test_check_line_windows_flags_each_violation(produced_set, mutate, tag):
    x_path, y_path = produced_set
    _mutate_y(y_path, mutate)
    problems = clw.check_line_window_set(x_path)
    assert any(tag in p for p in problems), problems


def test_check_line_windows_missing_identity_columns(produced_set):
    x_path, y_path = produced_set
    _mutate_y(y_path, lambda y: y.drop(columns=["line_id", "bus_b"]))
    problems = clw.check_line_window_set(x_path)
    assert problems[-1] == "[line-y] missing identity columns: ['line_id', 'bus_b']"


def test_check_line_windows_wrong_feature_layout(produced_set):
    x_path, _ = produced_set
    mp = Path(x_path + ".meta.json")
    meta = json.loads(mp.read_text())
    meta["feature_names"] = list(reversed(meta["feature_names"]))
    mp.write_text(json.dumps(meta))
    assert any(p.startswith("[line-feats]") for p in clw.check_line_window_set(x_path))


def test_check_line_windows_missing_meta_and_y(produced_set):
    x_path, y_path = produced_set
    os.remove(y_path)
    problems = clw.check_line_window_set(x_path)
    assert any(p.startswith("[contract]") for p in problems)
    assert problems[-1].startswith("[line-y] missing labels parquet")
    os.remove(x_path + ".meta.json")
    assert clw.check_line_window_set(x_path)[-1].startswith("[line-meta]")


def test_summary_and_discover(produced_set, tmp_path):
    x_path, y_path = produced_set
    s = clw._summary(x_path)
    assert f"rows={4 * N_WIN}" in s and "graphs=2" in s and "episodes=4" in s
    assert "target_episodes=1" in s and "fault_windows=16" in s
    assert clw._summary(str(tmp_path / "X_none.raw")) == ""
    raw = Path(x_path)
    raw.with_name(f"{raw.stem}_local.raw").touch()
    root = Path(x_path).parent.parent  # windows/<family>/X_*.raw is found one level down
    assert clw._discover([str(root)]) == [x_path]
    assert clw._discover([x_path, str(Path(x_path).parent)]) == [x_path]


def test_main_cli_exit_codes(produced_set, tmp_path, capsys):
    x_path, y_path = produced_set
    assert clw._main([]) == 2
    assert clw._main([str(tmp_path / "empty_dir_that_does_not_exist")]) == 2
    assert clw._main([x_path]) == 0
    assert "[OK]" in capsys.readouterr().out
    _mutate_y(y_path, lambda y: y.assign(bus_a=5))
    assert clw._main([x_path]) == 1
    out = capsys.readouterr().out
    assert "[FAIL]" in out and "[line-bus]" in out


def test_cycle_line_partition_and_relay_export_keep_source_timing(tmp_path):
    from gridwaveforms import open_windows
    from gridwaveforms.create_local_windows import create_local_windows as export

    cfg = _cfg(tmp_path)
    cfg.dataset.frequency = 60
    cfg.window_extraction.window_length = None
    cfg.window_extraction.window_cycles = 0.5
    cfg.window_extraction.step_length_seconds = None
    cfg.window_extraction.step_cycles = 0.125
    cfg.local_view = SimpleNamespace(expected_num_relays=2)
    _write_labels(cfg, [_label_row(0)])
    _write_results(cfg, [0])
    clwin.create_line_windows.__wrapped__(cfg)
    x_path, _ = generate_paths(cfg)
    assert clw.check_line_window_set(x_path) == []
    source = open_windows(x_path)
    assert source.timing["window_samples"] == 53
    assert source.timing["step_samples"] == 13
    assert source.timing["offset_samples"] == 0
    manifest = export(cfg, output_dir=tmp_path / "relay")
    assert manifest["timing"] == source.timing
    raw = Path(manifest["output_local_X_path"])
    assert json.loads(Path(str(raw) + ".meta.json").read_text())["timing"] == source.timing
    local_start = pd.read_parquet(manifest["output_local_y_path"]).window_start_time
    np.testing.assert_array_equal(local_start[::2], source.labels.window_start_time)


def test_fault_without_a_matching_line_is_skipped_and_recorded(tmp_path):
    cfg = _cfg(tmp_path)
    _write_labels(cfg, [
        _label_row(0),
        _label_row(1, **{"events/event_target": "Line 0-1"}),   # cannot be parsed
        _label_row(2, **{"events/event_target": "MainLn_7_8_0"}),  # not in the recording
        _label_row(3, **{"events/event_target": "MainBus2"}),  # busbar fault: kept, no line is faulted
    ])
    _write_results(cfg, [0, 1, 2, 3])
    clwin.create_line_windows.__wrapped__(cfg)
    x_path, y_path = generate_paths(cfg)
    y = pd.read_parquet(y_path)
    assert set(y["result_id"]) == {0, 3}
    assert y.loc[y["result_id"] == 3, ["is_target_line", "y_fault_present"]].to_numpy().sum() == 0
    manifest = json.loads(Path(x_path + ".manifest.json").read_text())
    assert manifest["skipped_result_ids"] == [1, 2] and manifest["skipped_lines"] == []


def test_wrong_sampling_rate_aborts_the_line_export(tmp_path):
    from gridwaveforms.errors import SamplingRateMismatchError

    cfg = _cfg(tmp_path)
    _write_labels(cfg, [_label_row(0), _label_row(1)])
    d = _write_results(cfg, [0])
    _result_df(1).iloc[::2].reset_index(drop=True).to_pickle(d / "1_sample_mv_template_20kv.pkl")
    with pytest.raises(SamplingRateMismatchError):
        clwin.create_line_windows.__wrapped__(cfg)
    assert not Path(generate_paths(cfg)[0] + ".manifest.done").exists()


def test_skipped_line_is_reported(tmp_path):
    row = pd.Series(_label_row(4, **{"events/event_type": "flt_bogus"}))
    skipped = []
    clwin.extract_result_line_windows(_result_df(4), 4, row, _cfg(tmp_path), skipped)
    assert skipped == ["4:0-1-0"]
