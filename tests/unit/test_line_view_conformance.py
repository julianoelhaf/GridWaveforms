"""Conformance + behavior tests for the multi_grid double-ended LINE view (12 channels).

Covers what the generic contract test does not:
  (1) the generic 12-channel layout (EndA/EndB x Isec/Usec x L1-3) parses via
      ``build_channels_descriptor`` into exactly 2 cubicles and passes the contract;
  (2) ``process_result_csv`` pairs a line's two bus-ends into 12 channels and drops
      non-line / half-observed cubicles;
  (3) per-line labeling: only the event's target line is labeled with the fault; every
      other line of the same simulation is ``no_event`` (clean);
  (4) a synthetic line-view window set (generic names + graph_id/line_id/... extras)
      conforms to the Core contract.

These are offline unit tests (no cluster artifacts); the full grid was validated end-to-end
on Alex separately.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import contract_check as cc
from gridwaveforms.check_line_windows import check_line_window_set
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.preprocessing_sim_data_multigrid import (
    GENERIC_LINE_CHANNELS,
    process_result_csv,
    split_line_columns,
)
from gridwaveforms.create_line_windows import LINE_STRIDE, create_line_windows, extract_result_line_windows
from gridwaveforms.windows_helper import generate_paths

_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    """Compose the mv_template_20kv config (tiny geometry for fast windowing)."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_REPO / "src" / "gridwaveforms" / "conf"), version_base=None):
        c = compose(
            config_name="main-config.yaml",
            overrides=[
                "dataset=mv_template_20kv",
                "dataset.sampling_frequency=1000",
                "dataset.duration=0.5",
                "dataset.expected_start_time=1.0",
                "window_extraction.window_length=0.01",
                "window_extraction.step_length_seconds=0.005",
                "window_extraction.period_of_interest=0.08",
            ],
        )
    GlobalHydra.instance().clear()
    return c


# --------------------------------------------------------------------------- #
# (1) Generic 12-channel descriptor
# --------------------------------------------------------------------------- #

def test_generic_layout_is_12_and_two_cubicles():
    assert len(GENERIC_LINE_CHANNELS) == 12
    chans = build_channels_descriptor(GENERIC_LINE_CHANNELS)
    assert [c["quantity"] for c in chans] == ["I", "I", "I", "V", "V", "V"] * 2
    assert [c["phase"] for c in chans] == ["L1", "L2", "L3"] * 4
    cubs = [c["cubicle"] for c in chans]
    assert cubs[:6] == ["EndA"] * 6 and cubs[6:] == ["EndB"] * 6  # 2 contiguous cubicles


# --------------------------------------------------------------------------- #
# (2) Raw CSV -> paired 12-channel line view
# --------------------------------------------------------------------------- #

def _write_raw_csv(path: Path, n_rows: int = 6) -> None:
    """Synthesize a two-row-header PowerFactory CSV with:
      - one complete line MainLn_0_1_0 observed at MainBus0 and MainBus1 (-> 12 ch)
      - one non-line cubicle (Trf) that must be ignored
      - one half-observed line MainLn_1_2_0 (only at MainBus1) that must be dropped
    """
    subs = ["c:Isec:A in A", "c:Isec:B in A", "c:Isec:C in A",
            "c:Usec:A in V", "c:Usec:B in V", "c:Usec:C in V"]
    cubicles = [
        (r"Cubicle(1)\pex_MainBus0_MainLn_0_1_0", subs),   # line end A
        (r"Cubicle(2)\pex_MainBus1_MainLn_0_1_0", subs),   # line end B
        (r"Cubicle\pex_MainBus0_Trf0-0Ld", subs),          # non-line -> ignored
        (r"Cubicle(3)\pex_MainBus1_MainLn_1_2_0", subs),   # half-observed line -> dropped
    ]
    top = ["EvemtResult"] + [c for c, ss in cubicles for _ in ss]
    sub = ["b:tnow in s"] + [s for c, ss in cubicles for s in ss]
    lines = [",".join(top), ",".join(sub)]
    for i in range(n_rows):
        vals = [f"{1.0 + i / 1000.0:.6f}"] + [f"{(i + 1) * 0.1:.4f}"] * (len(top) - 1)
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")


def test_process_result_csv_pairs_ends(tmp_path, cfg):
    csv = tmp_path / "result0.csv"
    _write_raw_csv(csv)
    df = process_result_csv(csv, cfg)
    by_line = split_line_columns(df)
    assert list(by_line) == ["0-1-0"], by_line          # only the complete line survives
    cols = by_line["0-1-0"]
    assert len(cols) == 12
    # columns are Line0-1-0__<generic>, in canonical generic order
    assert [c.split("__", 1)[1] for c in cols] == GENERIC_LINE_CHANNELS


# --------------------------------------------------------------------------- #
# (3) Per-line labeling: target line faulted, others clean
# --------------------------------------------------------------------------- #

def _make_result_df(n_rows: int = 700) -> pd.DataFrame:
    """A per-result preprocessed frame with two lines (0-1-0 and 1-2-0)."""
    t = 1.0 + np.arange(n_rows) / 1000.0  # fs=1000 -> matches cfg
    data = {"time_s": t}
    for lid in ("0-1-0", "1-2-0"):
        for ch in GENERIC_LINE_CHANNELS:
            data[f"Line{lid}__{ch}"] = np.random.default_rng(0).standard_normal(n_rows).astype("float32")
    return pd.DataFrame(data)


def _fault_settings(result_id=0):
    return pd.Series({
        "general/sim_idx": result_id,
        "general/grid_graph": "graph_grid0.pickle",
        "events/event_type": "flt_1phg_shc",
        "events/event_start": 1.2,
        "events/event_target": "MainLn_0_1_0",        # -> line_id 0-1-0 is the faulted line
        "events/event_flt_target_line_location": 50.0,
        "events/event_flt_shc_resistance": 1.0,
        "events/event_flt_hif_resistance": np.nan,
        "events/event_phase_select_1ph": "A",
        "events/event_phase_select_2ph": np.nan,
        "events/event_iflt_arc_on": np.nan,
    })


def test_per_line_labels_target_vs_clean(cfg):
    xs, ys = extract_result_line_windows(_make_result_df(), result_id=0, labels_row=_fault_settings(), config=cfg)
    assert xs and ys
    y = pd.concat(ys, ignore_index=True)

    # identity columns present
    for col in ("graph_id", "line_id", "bus_a", "bus_b", "is_target_line"):
        assert col in y.columns
    assert set(y["graph_id"].unique()) == {"Template20kV__graph_grid0"}

    # every X is 12-channel
    assert all(x.shape[2] == 12 for x in xs)

    # target line (0-1-0) carries the fault; the other line is clean/no_event
    tgt = y[y["is_target_line"] == 1]
    non = y[y["is_target_line"] == 0]
    assert tgt["line_id"].unique().tolist() == ["0-1-0"]
    assert tgt["y_fault_present"].sum() > 0
    assert int(non["y_fault_present"].sum()) == 0
    assert set(non["event_type"].astype(str).unique()) == {"no_event"}


# --------------------------------------------------------------------------- #
# (4) A synthetic line-view window set conforms to the contract
# --------------------------------------------------------------------------- #

def _make_line_view_set(dirpath: Path, *, n=6, fs=1000.0, W=0.01, S=0.005) -> Path:
    feats = list(GENERIC_LINE_CHANNELS)
    f, l = len(feats), round(W * fs)
    x_path = dirpath / f"X_mv_template_20kv_W{W}_S{S}.raw"
    np.zeros((n, l, f), dtype=np.float32).tofile(x_path)
    save_feature_metadata(
        x_path, shape=(n, l, f), dtype="float32", feature_names=feats,
        feature_groups={"currents": [0, 1, 2, 6, 7, 8], "voltages": [3, 4, 5, 9, 10, 11],
                        "end_a": list(range(6)), "end_b": list(range(6, 12))},
        channels=build_channels_descriptor(feats),
    )
    h = hashlib.sha256()
    for nm in feats:
        h.update(nm.encode()); h.update(b"\n")
    manifest = {
        "status": "complete",
        "x_path": str(x_path),
        "y_path": str(dirpath / f"y_mv_template_20kv_W{W}_S{S}.parquet"),
        "shape": {"n": n, "l": l, "f": f},
        "feature_hash": h.hexdigest(),
        "config_fingerprint": {
            "topology": "mv_template_20kv", "window_length": W, "step_length_seconds": S,
            "sampling_frequency": fs, "contract_version": cc.contract_version(),
            "profile": "EvEMTBench-multigrid",
        },
    }
    x_path.with_suffix(".raw.manifest.json").write_text(json.dumps(manifest))

    # half target-line fault windows, half clean non-target — mirrors real per-line labels
    is_tgt = (np.arange(n) % 2).astype("int8")
    y = pd.DataFrame({
        "sample_id": np.arange(n),
        "window_idx": np.zeros(n, dtype="int64"),
        "event_type": np.where(is_tgt == 1, "flt_1phg_shc", "no_event"),
        "event_family": np.where(is_tgt == 1, "fault", "normal"),
        "status": np.where(is_tgt == 1, "in_fault", "clean"),
        "overlap_ratio": np.ones(n, dtype="float64"),
        "y_event_present": is_tgt,
        "y_fault_present": is_tgt,
        "y_phase_A": is_tgt,
        "y_phase_B": np.zeros(n, dtype="int8"),
        "y_phase_C": np.zeros(n, dtype="int8"),
        "y_is_grounded": is_tgt,
        "y_fault_line": np.where(is_tgt == 1, "0-1-0", None),
        "y_fault_location": np.where(is_tgt == 1, 50.0, np.nan).astype("float32"),
        # line-view identity extras (reserved/optional per C-Y-5)
        "graph_id": ["Template20kV__graph_grid0"] * n,
        "grid_graph": ["graph_grid0.pickle"] * n,
        "result_id": (np.arange(n) // LINE_STRIDE).astype("int64"),  # all 0 here
        "line_id": ["0-1-0"] * n,
        "bus_a": np.zeros(n, dtype="int64"),
        "bus_b": np.ones(n, dtype="int64"),
        "is_target_line": is_tgt,
    })
    y.to_parquet(dirpath / f"y_mv_template_20kv_W{W}_S{S}.parquet")
    return x_path


def test_line_view_partition_splits_by_parent_simulation(tmp_path, cfg):
    from copy import deepcopy
    from sklearn.model_selection import GroupKFold

    cfg = deepcopy(cfg)
    cfg.paths.multi_grid_root = str(tmp_path)
    inputs = Path(cfg.dataset.preprocessed_directory) / cfg.dataset.raw_foldername
    episodes = inputs / "preprocessed_data"
    episodes.mkdir(parents=True)
    for result_id in (0, 1):
        frame = _make_result_df()
        if result_id == 1:
            frame.iloc[:, 1:] *= 2
        frame.to_pickle(episodes / f"{result_id}_sample_{cfg.dataset.topology}.pkl")
    pd.DataFrame([_fault_settings(0), _fault_settings(1)]).to_csv(
        inputs / "settings_clean.csv", index=False
    )

    create_line_windows(cfg)
    x_path, y_path = generate_paths(cfg)
    assert cc.validate_window_set(x_path) == []
    manifest = json.loads(cc.sidecars_for(x_path)["manifest"].read_text())
    labels = pd.read_parquet(y_path)
    parent = manifest["parent_episode_columns"]
    assert parent == ["graph_id", "result_id"]
    groups = labels.groupby(parent, sort=False).ngroup()
    train, val = next(GroupKFold(n_splits=2).split(labels, groups=groups))

    assert set(labels.sample_id.unique()) == {0, 1, LINE_STRIDE, LINE_STRIDE + 1}
    np.testing.assert_array_equal(np.sort(np.concatenate([train, val])), np.arange(len(labels)))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[val])
    for fold in (train, val):
        rows = labels.iloc[fold]
        assert rows.result_id.nunique() == 1
        assert rows.groupby("line_id").size().to_dict() == {"0-1-0": 31, "1-2-0": 31}


def test_line_view_set_conforms(tmp_path):
    x = _make_line_view_set(tmp_path)
    assert cc.validate_window_set(x) == []


def test_check_line_windows_passes_on_valid_set(tmp_path):
    x = _make_line_view_set(tmp_path)
    assert check_line_window_set(str(x)) == []


def test_check_line_windows_flags_bad_localization(tmp_path):
    """A non-target line marked fault-present must be caught (contract check alone would not)."""
    x = _make_line_view_set(tmp_path)
    yp = x.parent / x.name.replace("X_", "y_").replace(".raw", ".parquet")
    y = pd.read_parquet(yp)
    idx = y.index[y["is_target_line"] == 0][0]
    y.loc[idx, "y_fault_present"] = 1
    y.to_parquet(yp)
    problems = check_line_window_set(str(x))
    assert any("line-loc" in p for p in problems), problems


def test_check_line_windows_flags_line_id_bus_mismatch(tmp_path):
    x = _make_line_view_set(tmp_path)
    yp = x.parent / x.name.replace("X_", "y_").replace(".raw", ".parquet")
    y = pd.read_parquet(yp)
    y["bus_b"] = 9  # line_id "0-1-0" no longer matches bus_a-bus_b
    y.to_parquet(yp)
    problems = check_line_window_set(str(x))
    assert any("line-id" in p for p in problems), problems
