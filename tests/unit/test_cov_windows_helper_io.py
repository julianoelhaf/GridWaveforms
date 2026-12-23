"""Coverage tests for the window-set I/O half of windows_helper.

Paths (generate_paths / get_window_file_paths), per-batch save, streaming combine into one
memmap + Parquet (row alignment across batches, schema stability, cleanup, error paths),
memmap opening, meta.json loading, preprocessed-pickle batching, and the fault-only
filters of load_windows_and_labels. Everything lives in ``tmp_path``.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.errors import CorruptEpisodeError

from gridwaveforms.schemas.enums import EventType
from gridwaveforms.schemas.events import EpisodeLabels
from gridwaveforms.windows_helper import (
    _event_family_from_type,
    _fault_category_from_event,
    _get_switch_action_from_event,
    _is_grounded_from_event_type,
    _optimize_labels_df,
    _switch_category_from_event,
    combine_windows_and_labels,
    generate_paths,
    get_fault_present_window_indices,
    get_fault_start_window_indices,
    get_preprocessed_data,
    get_window_file_paths,
    label_episode_windows_to_df,
    load_meta_data,
    load_windows_and_labels,
    open_raw_memmap,
    save_windows_and_labels,
)

FS = 6400
W = 0.005  # 32 samples at 6.4 kHz
L = 32
F = 2


def _cfg(tmp_path, *, layout: str = "new", target_label: str = "y_event_present", fault_start_only=False):
    ds = SimpleNamespace(
        topology="hv_testgrid_110kv",
        sampling_frequency=FS,
        dataset_directory=str(tmp_path / "dataset"),
        tmp_data_directory=str(tmp_path / "tmp"),
    )
    if layout == "new":
        ds.windows_directory = str(tmp_path / "windows")
        ds.raw_foldername = "TestGrid"
        ds.preprocessed_directory = str(tmp_path / "pre")
    return SimpleNamespace(
        dataset=ds,
        window_extraction=SimpleNamespace(
            window_length=W,
            step_length_seconds=0.0025,
            windows_local_dir="win_local",
            fault_start_only=fault_start_only,
        ),
        training=SimpleNamespace(target_label=target_label),
    )


def _episode(event_type: EventType, sample_id: int, *, fault_line=None, fault_location=float("nan"), bus=None):
    """Mirrors create_episode_labels: non-fault episodes carry NaN (not None) fault_location."""
    return EpisodeLabels(
        sample_id=sample_id,
        event_type=event_type,
        event_family=_event_family_from_type(event_type),
        t_event_start=0.5,
        t_event_end=1.0 if event_type.value.startswith("flt") else 0.5 + 1 / FS,
        fault_category=_fault_category_from_event(event_type),
        is_grounded=_is_grounded_from_event_type(event_type),
        phase_select=None,
        phase_A=1 if event_type.value.startswith("flt") else 0,
        phase_B=0,
        phase_C=0,
        fault_line=fault_line,
        fault_location=fault_location,
        r_fault_shc=None,
        r_fault_hif=None,
        is_arc=None,
        iflt_duration=None,
        switch_category=_switch_category_from_event(event_type),
        switch_target_bus=bus,
        switch_action=_get_switch_action_from_event(event_type),
    )


# 4 windows per episode: clean, fault_start/switch_event, in_fault/transient, in_fault/transient
STARTS = [0.40, 0.498, 0.51, 0.52]


def _labels(ep, cfg):
    return label_episode_windows_to_df(ep, STARTS, W, cfg)


def _x(n: int, first: int) -> np.ndarray:
    """X[i] is filled with its global row number so alignment can be checked after combine."""
    vals = np.arange(first, first + n, dtype=np.float32)
    return np.broadcast_to(vals[:, None, None], (n, L, F)).copy()


def _write_batches(cfg):
    """Batch 0: fault episode (sid 0) + no-event episode (sid 1); batch 1: switching (sid 2).
    Returns the metadata DataFrame expected by combine_windows_and_labels."""
    y0 = pd.concat(
        [
            _labels(_episode(EventType.flt_1phg_shc, 0, fault_line="1-2-0", fault_location=40.0), cfg),
            _labels(_episode(EventType.no_event, 1), cfg),
        ],
        ignore_index=True,
    )
    y1 = _labels(_episode(EventType.switch_load_on, 2, bus="Bus9"), cfg)
    save_windows_and_labels(_x(8, 0), y0, cfg, batch_id=0)
    save_windows_and_labels(_x(4, 8), y1, cfg, batch_id=1)
    rows = []
    for bid, n in ((0, 8), (1, 4)):
        out_dir, xf, yf = get_window_file_paths(cfg, bid)
        rows.append(
            dict(batch_id=bid, X_path=os.path.join(out_dir, xf), y_path=os.path.join(out_dir, yf),
                 num_windows=n, window_length=L, num_features=F, valid=True)
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def test_generate_paths_new_layout(tmp_path):
    x, y = generate_paths(_cfg(tmp_path))
    out = tmp_path / "windows" / "TestGrid"
    assert x == str(out / "X_hv_testgrid_110kv_W0p005_S0p0025.raw")
    assert y == str(out / "y_hv_testgrid_110kv_W0p005_S0p0025.parquet")
    assert out.is_dir()


@pytest.mark.parametrize("step, name", [(0.005, "0p005"), (0.003, "0p003"), (0.0025, "0p0025"), (0.0204, "0p0204")])
def test_generate_paths_keeps_distinct_steps_apart(tmp_path, step, name):
    cfg = _cfg(tmp_path)
    cfg.window_extraction.step_length_seconds = step
    assert generate_paths(cfg)[0].endswith(f"_S{name}.raw")


def test_generate_paths_fallback_layout_and_string_lengths(tmp_path):
    cfg = _cfg(tmp_path, layout="old")
    cfg.window_extraction.window_length = "0.020"
    cfg.window_extraction.step_length_seconds = 0.005
    x, y = generate_paths(cfg, data_file_ext="npy", labels_file_ext="csv")
    out = tmp_path / "dataset" / "win_local"
    assert x == str(out / "X_hv_testgrid_110kv_W0p020_S0p005.npy")
    assert y == str(out / "y_hv_testgrid_110kv_W0p020_S0p005.csv")


def test_get_window_file_paths_both_layouts(tmp_path):
    out, xf, yf = get_window_file_paths(_cfg(tmp_path), batch_id=3)
    assert out == str(tmp_path / "windows" / "TestGrid")
    assert xf == "X_hv_testgrid_110kv_batch3_0.005_0.0025.npy"
    assert yf == "y_hv_testgrid_110kv_batch3_0.005_0.0025.parquet"
    out_old, _, _ = get_window_file_paths(_cfg(tmp_path, layout="old"))
    assert out_old == str(tmp_path / "dataset" / "win_local")


# --------------------------------------------------------------------------- #
# save_windows_and_labels
# --------------------------------------------------------------------------- #


def test_save_windows_and_labels_roundtrip(tmp_path):
    cfg = _cfg(tmp_path)
    y = _labels(_episode(EventType.flt_3ph_shc, 5), cfg)
    save_windows_and_labels(_x(4, 0), y, cfg, batch_id=2)
    out, xf, yf = get_window_file_paths(cfg, 2)
    X = np.load(os.path.join(out, xf))
    assert X.shape == (4, L, F) and X.dtype == np.float32
    y_back = pd.read_parquet(os.path.join(out, yf))
    assert list(y_back["status"]) == ["clean", "fault_start", "in_fault", "in_fault"]


def test_save_windows_and_labels_empty_is_noop(tmp_path):
    cfg = _cfg(tmp_path)
    save_windows_and_labels(np.empty((0, 0, 0)), pd.DataFrame(), cfg, batch_id=0)
    out, xf, _ = get_window_file_paths(cfg, 0)
    assert not os.path.exists(os.path.join(out, xf))


def test_save_windows_and_labels_raises_and_leaves_no_partial_batch(tmp_path):
    cfg = _cfg(tmp_path)
    bad = pd.DataFrame({"a": [object()]})  # not serialisable to parquet
    with pytest.raises(Exception):
        save_windows_and_labels(_x(1, 0), bad, cfg, batch_id=0)
    out, xf, yf = get_window_file_paths(cfg, 0)
    # Neither file may exist, or a later resume would treat the batch as done
    assert sorted(os.listdir(out)) == []


# --------------------------------------------------------------------------- #
# Combine
# --------------------------------------------------------------------------- #


def test_combine_keeps_rows_aligned_across_batches_and_cleans_up(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    meta = _write_batches(cfg)
    # metadata out of order + an invalid batch that must be ignored
    meta = pd.concat(
        [meta.iloc[::-1], pd.DataFrame([dict(batch_id=7, X_path="nope", y_path="nope",
                                             num_windows=99, window_length=L, num_features=F, valid=False)])],
        ignore_index=True,
    )
    x_path, y_path = generate_paths(cfg)
    memmap = np.memmap
    replace = os.replace
    mappings = {}

    def track_mapping(filename, *args, **kwargs):
        mapping = memmap(filename, *args, **kwargs)
        mappings[os.fspath(filename)] = ref(mapping)
        return mapping

    def replace_unmapped_waveforms(source, destination):
        if destination == x_path:
            assert set(mappings) == {x_path + ".tmp", *meta.loc[meta["valid"], "X_path"]}
            assert all(mapping() is None for mapping in mappings.values())
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(np, "memmap", track_mapping)
        patch.setattr(os, "replace", replace_unmapped_waveforms)
        combine_windows_and_labels(cfg, meta)

    X = np.memmap(x_path, dtype=np.float32, mode="r", shape=(12, L, F))
    assert os.path.getsize(x_path) == 12 * L * F * 4
    assert list(X[:, 0, 0]) == list(range(12))  # batch 0 rows then batch 1 rows
    y = pd.read_parquet(y_path)
    assert len(y) == 12
    assert list(y["sample_id"]) == [0] * 4 + [1] * 4 + [2] * 4
    assert list(y.columns) == sorted(y.columns)
    assert list(y["status"]) == (
        ["clean", "fault_start", "in_fault", "in_fault"]
        + ["clean"] * 4
        + ["clean", "switch_event", "transient_state", "transient_state"]
    )
    assert y["y_fault_present"].dtype == np.int8
    assert y["sample_id"].dtype == np.int64
    assert list(y["y_switch_present"]) == [0] * 9 + [1, 0, 0]
    assert y.loc[0, "y_fault_line"] == "1-2-0"
    assert pd.isna(y.loc[4, "y_fault_line"])

    # batch files removed, no tmp leftovers
    for bid in (0, 1):
        out, xf, yf = get_window_file_paths(cfg, bid)
        assert not os.path.exists(os.path.join(out, xf))
        assert not os.path.exists(os.path.join(out, yf))
    assert not os.path.exists(x_path + ".tmp") and not os.path.exists(y_path + ".tmp")


def test_combine_keeps_batches_when_cleanup_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.cleanup_batches = False
    meta = _write_batches(cfg)
    combine_windows_and_labels(cfg, meta)
    for p in meta["X_path"]:
        assert os.path.exists(p)


def test_combine_missing_columns_raises(tmp_path):
    with pytest.raises(ValueError, match=r"Metadata missing required columns: \['num_features', 'valid'\]"):
        combine_windows_and_labels(_cfg(tmp_path), pd.DataFrame(columns=[
            "batch_id", "X_path", "y_path", "num_windows", "window_length"]))


def test_combine_no_valid_batches_raises(tmp_path):
    meta = pd.DataFrame([dict(batch_id=0, X_path="a", y_path="b", num_windows=1,
                              window_length=L, num_features=F, valid=False)])
    with pytest.raises(ValueError, match="No valid batches to combine"):
        combine_windows_and_labels(_cfg(tmp_path), meta)


def test_combine_inconsistent_shapes_raises(tmp_path):
    meta = pd.DataFrame([
        dict(batch_id=0, X_path="a", y_path="b", num_windows=1, window_length=32, num_features=F, valid=True),
        dict(batch_id=1, X_path="a", y_path="b", num_windows=1, window_length=128, num_features=F, valid=True),
    ])
    with pytest.raises(ValueError, match="Inconsistent window shape across batches"):
        combine_windows_and_labels(_cfg(tmp_path), meta)


def test_combine_missing_batch_file_raises_and_leaves_no_partial_output(tmp_path):
    cfg = _cfg(tmp_path)
    meta = _write_batches(cfg)
    os.remove(meta.loc[1, "y_path"])
    with pytest.raises(FileNotFoundError, match="Missing batch files for batch_id=1"):
        combine_windows_and_labels(cfg, meta)
    x_path, y_path = generate_paths(cfg)
    for p in (x_path, y_path, x_path + ".tmp", y_path + ".tmp"):
        assert not os.path.exists(p)
    # batch 0 was not deleted on failure
    assert os.path.exists(meta.loc[0, "X_path"])


def test_combine_shape_mismatch_raises(tmp_path):
    cfg = _cfg(tmp_path)
    meta = _write_batches(cfg)
    meta.loc[0, "num_windows"] = 7  # file holds 8
    with pytest.raises(ValueError, match=r"Shape mismatch for batch_id=0: expected \(7, 32, 2\)"):
        combine_windows_and_labels(cfg, meta)


def test_combine_label_count_mismatch_raises(tmp_path):
    cfg = _cfg(tmp_path)
    meta = _write_batches(cfg)
    pd.read_parquet(meta.loc[0, "y_path"]).iloc[:5].to_parquet(meta.loc[0, "y_path"])
    with pytest.raises(ValueError, match="Count mismatch for batch_id=0: X=8, y=5"):
        combine_windows_and_labels(cfg, meta)


def test_combine_schema_drift_raises(tmp_path):
    cfg = _cfg(tmp_path)
    meta = _write_batches(cfg)
    y1 = pd.read_parquet(meta.loc[1, "y_path"])
    y1["extra_col"] = 1.0
    y1.to_parquet(meta.loc[1, "y_path"])
    with pytest.raises(ValueError, match="Parquet schema drift in batch_id=1"):
        combine_windows_and_labels(cfg, meta)


# --------------------------------------------------------------------------- #
# _optimize_labels_df
# --------------------------------------------------------------------------- #


def test_optimize_labels_df_fixed_schema_independent_of_values():
    small = pd.DataFrame({
        "sample_id": [1, 2], "window_idx": [0, 1], "y_is_grounded": [None, 1],
        "y_fault_present": [0.0, 1.0], "status": ["clean", "in_fault"],
        "y_switch_action": [None, None], "overlap_ratio": [0.0, 0.5], "flag": [True, False],
        "note": pd.Series(["a", "a"], dtype=object),
    })
    big = small.copy()
    big["sample_id"] = [10_000_000, 20_000_000]
    a, b = _optimize_labels_df(small.copy()), _optimize_labels_df(big.copy())
    for df in (a, b):
        assert df["sample_id"].dtype == np.int64
        assert df["window_idx"].dtype == np.int64
        assert df["y_is_grounded"].dtype == np.int8
        assert list(df["y_is_grounded"]) == [0, 1]
        assert df["y_fault_present"].dtype == np.int8
        assert df["status"].dtype == "string"
        assert df["y_switch_action"].dtype == "string"
        assert df["overlap_ratio"].dtype == np.float32
        assert df["flag"].dtype == bool
        assert df["note"].dtype == "category"  # object column, 1 unique / 2 rows < 0.7


# --------------------------------------------------------------------------- #
# open_raw_memmap / load_meta_data
# --------------------------------------------------------------------------- #


def test_open_raw_memmap_infers_feature_count(tmp_path):
    p = tmp_path / "X.raw"
    arr = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    arr.tofile(p)
    X = open_raw_memmap(str(p), N=3, L=4)
    assert X.shape == (3, 4, 5)
    assert np.array_equal(np.asarray(X), arr)


def test_open_raw_memmap_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Raw memmap file not found"):
        open_raw_memmap(str(tmp_path / "missing.raw"), N=1, L=1)
    p = tmp_path / "X.raw"
    np.zeros(10, dtype=np.float32).tofile(p)
    with pytest.raises(ValueError, match="N and L must be positive"):
        open_raw_memmap(str(p), N=0, L=4)
    with pytest.raises(ValueError, match="Inconsistent memmap size: file has 40 bytes"):
        open_raw_memmap(str(p), N=3, L=1)
    empty = tmp_path / "empty.raw"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="Inferred F=0 invalid"):
        open_raw_memmap(str(empty), N=1, L=1)


def test_load_meta_data(tmp_path):
    cfg = _cfg(tmp_path)
    x_path, _ = generate_paths(cfg)
    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        load_meta_data(cfg)
    with open(x_path + ".meta.json", "w") as f:
        json.dump({"shape": [1, L, F], "feature_names": ["a", "b"]}, f)
    assert load_meta_data(cfg)["feature_names"] == ["a", "b"]


# --------------------------------------------------------------------------- #
# get_preprocessed_data
# --------------------------------------------------------------------------- #


def _write_pickles(d, ids):
    d.mkdir(parents=True, exist_ok=True)
    for i in ids:
        pd.DataFrame({"time_s": [0.0, 1.0], "v": [float(i), float(i)]}).to_pickle(d / f"{i}_sample_topo.pkl")


def test_get_preprocessed_data_batches_in_natural_order(tmp_path):
    cfg = _cfg(tmp_path)
    d = tmp_path / "pre" / "TestGrid" / "preprocessed_data"
    _write_pickles(d, [10, 2, 1, 3, 0])
    (d / "notes.txt").write_text("ignored")
    (d / "4_sample_topo.pkl.tmp.123").write_bytes(b"")  # half-written temp file -> ignored
    batches = list(get_preprocessed_data(cfg, batch_size=2))
    ids = [b[1] for b in batches]
    assert ids == [[0, 1], [2, 3], [10]]  # natural sort, not lexical
    assert [df["v"].iloc[0] for df in batches[1][0]] == [2.0, 3.0]


@pytest.mark.parametrize("content", [b"\x80", b""], ids=["corrupt", "truncated"])
def test_get_preprocessed_data_stops_on_unreadable_episode(tmp_path, content):
    cfg = _cfg(tmp_path)
    d = tmp_path / "pre" / "TestGrid" / "preprocessed_data"
    _write_pickles(d, [0, 1])
    (d / "4_sample_topo.pkl").write_bytes(content)
    with pytest.raises(CorruptEpisodeError, match="4_sample_topo.pkl.*re-run preprocessing"):
        list(get_preprocessed_data(cfg, batch_size=2))


def test_get_preprocessed_data_falls_back_to_tmp_dir(tmp_path):
    cfg = _cfg(tmp_path)
    _write_pickles(tmp_path / "tmp" / "preprocessed_data", [5])
    (batch,) = list(get_preprocessed_data(cfg))
    assert batch[1] == [5]


def test_get_preprocessed_data_old_layout_and_missing_dir(tmp_path):
    cfg = _cfg(tmp_path, layout="old")
    with pytest.raises(FileNotFoundError, match="Preprocessed data directory not found"):
        list(get_preprocessed_data(cfg))
    _write_pickles(tmp_path / "tmp" / "preprocessed_data", [0])
    assert [b[1] for b in get_preprocessed_data(cfg)] == [[0]]


def test_get_preprocessed_data_bad_filename_raises(tmp_path):
    cfg = _cfg(tmp_path)
    d = tmp_path / "pre" / "TestGrid" / "preprocessed_data"
    d.mkdir(parents=True)
    pd.DataFrame().to_pickle(d / "sample_x.pkl")
    with pytest.raises(ValueError, match="Could not infer sample_id"):
        list(get_preprocessed_data(cfg))


# --------------------------------------------------------------------------- #
# Fault-window index helpers
# --------------------------------------------------------------------------- #


def test_fault_window_index_helpers():
    y = pd.DataFrame({"status": ["clean", "FAULT_START", "in_fault", "fault_end", "cleared_fault", "post_fault"]})
    assert list(get_fault_start_window_indices(y)) == [1]
    assert list(get_fault_present_window_indices(y)) == [1, 2, 3, 4]
    y["y_fault_present"] = [0, 1, 1, 0, 0, 0]  # explicit flag wins over status
    assert list(get_fault_present_window_indices(y)) == [1, 2]
    with pytest.raises(ValueError, match="missing required column 'status'"):
        get_fault_start_window_indices(pd.DataFrame({"x": [1]}))


# --------------------------------------------------------------------------- #
# load_windows_and_labels
# --------------------------------------------------------------------------- #


def _combined(tmp_path, **cfg_kwargs):
    cfg = _cfg(tmp_path, **cfg_kwargs)
    combine_windows_and_labels(cfg, _write_batches(cfg))
    return cfg


def test_load_windows_and_labels_all_rows(tmp_path):
    cfg = _combined(tmp_path)
    X, y, idx = load_windows_and_labels(cfg)
    assert X.shape == (12, L, F)  # L = round(0.005 s * 6400 Hz) = 32
    assert idx is None
    assert len(y) == 12
    assert y["y_fault_location"].dtype == np.float32
    assert y["y_event_present"].dtype == np.int8


def test_load_windows_and_labels_fault_present_filter_for_location(tmp_path):
    cfg = _combined(tmp_path, target_label="y_fault_location")
    X, y, idx = load_windows_and_labels(cfg)
    # only the fault episode's fault_start + 2 in_fault windows (rows 1..3) carry a fault
    assert list(idx) == [1, 2, 3]
    assert list(np.asarray(X)[idx, 0, 0]) == [1.0, 2.0, 3.0]  # X rows match y rows
    assert list(y["status"]) == ["fault_start", "in_fault", "in_fault"]
    assert list(y["y_fault_location"]) == [40.0, 40.0, 40.0]


def test_load_windows_and_labels_fault_start_only(tmp_path):
    cfg = _combined(tmp_path, target_label="y_fault_line", fault_start_only=True)
    _, y, idx = load_windows_and_labels(cfg)
    assert list(idx) == [1]
    assert list(y["y_fault_line"].astype(str)) == ["1-2-0"]


def test_load_windows_and_labels_location_all_nan_raises(tmp_path):
    cfg = _cfg(tmp_path, target_label="y_fault_location")
    y = _labels(_episode(EventType.flt_3ph_shc, 0, fault_line="x", fault_location=float("nan")), cfg)
    save_windows_and_labels(_x(4, 0), y, cfg, batch_id=0)
    out, xf, yf = get_window_file_paths(cfg, 0)
    combine_windows_and_labels(cfg, pd.DataFrame([dict(
        batch_id=0, X_path=os.path.join(out, xf), y_path=os.path.join(out, yf),
        num_windows=4, window_length=L, num_features=F, valid=True)]))
    with pytest.raises(ValueError, match="No samples left after filtering out NaN fault locations"):
        load_windows_and_labels(cfg)


def test_load_windows_and_labels_no_fault_windows_raises(tmp_path):
    cfg = _cfg(tmp_path, target_label="y_fault_line")
    y = _labels(_episode(EventType.no_event, 0), cfg)
    save_windows_and_labels(_x(4, 0), y, cfg, batch_id=0)
    out, xf, yf = get_window_file_paths(cfg, 0)
    combine_windows_and_labels(cfg, pd.DataFrame([dict(
        batch_id=0, X_path=os.path.join(out, xf), y_path=os.path.join(out, yf),
        num_windows=4, window_length=L, num_features=F, valid=True)]))
    with pytest.raises(ValueError, match="No samples left after fault-only filtering"):
        load_windows_and_labels(cfg)


def test_load_windows_and_labels_empty_parquet_raises(tmp_path):
    cfg = _cfg(tmp_path)
    _, y_path = generate_paths(cfg)
    pd.DataFrame({"status": pd.Series([], dtype=str)}).to_parquet(y_path)
    with pytest.raises(ValueError, match="zero rows"):
        load_windows_and_labels(cfg)
