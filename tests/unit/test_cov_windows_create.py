"""Coverage tests for gridwaveforms.create_windows using the real windowing + labelling path.

Synthetic 6.4 kHz episodes (1 s, t_k = k/6400) go through extract_windows_from_dataframe,
extract_and_label_windows and the full create_windows pipeline (pickles -> batches ->
combined memmap + parquet + meta.json + manifest), with only the label loader and the QA
report replaced. Hand-derived geometry (see test_cov_windows_helper):

    +/-80 ms around an onset half a sample after k=3200 -> rows 2689..3712 (1024 rows)
    20 ms window = 128 samples, 5 ms stride = 32 samples -> 29 windows per episode
    status: 13 clean, 3 fault_start, 13 in_fault for a fault episode
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import create_windows as cw
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.windows_helper import generate_paths, get_window_file_paths

FS = 6400
T_ONSET = (3200 + 0.5) / FS
N_WIN = 29
L = 128

# Contract-grammar names, current-first (Isec before Usec) like the real EvEMTBench export.
FEATURES = [f"Bus_1_Line_1-2A_{q}_L{p}_{u}" for q, u in (("Isec", "A"), ("Usec", "V")) for p in (1, 2, 3)]


def _cfg(tmp_path: Path, **we):
    window_extraction = dict(window_length=0.02, step_length_seconds=0.005, period_of_interest=0.08,
                             windows_local_dir="win_local", fault_start_only=False)
    window_extraction.update(we)
    (tmp_path / "dataset").mkdir(exist_ok=True)
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology="hv_testgrid_110kv",
            sampling_frequency=FS,
            duration=1.0,
            expected_start_time=0.0,
            event_start_column="events/event_start",
            dataset_directory=str(tmp_path / "dataset"),
            windows_directory=str(tmp_path / "windows"),
            raw_foldername="TestGrid",
            preprocessed_directory=str(tmp_path / "pre"),
            tmp_data_directory=str(tmp_path / "tmp"),
        ),
        window_extraction=SimpleNamespace(**window_extraction),
        training=SimpleNamespace(target_label="y_event_present"),
        batch_size=2,
    )


def _episode_df(n_features: int = len(FEATURES), sample_id: int = 0) -> pd.DataFrame:
    k = np.arange(FS)
    data = {TIME_OUTPUT_NAME: k / FS}
    for f in range(n_features):
        # channel f of sample s holds k + 10000*f + 100000*s -> row/feature/episode identifiable
        data[FEATURES[f] if f < len(FEATURES) else f"extra_{f}"] = (k + 10_000 * f + 100_000 * sample_id).astype(
            np.float64
        )
    return pd.DataFrame(data)


def _label_rows() -> pd.DataFrame:
    rows = {
        0: {"events/event_type": "flt_2ph_shc", "events/event_start": T_ONSET,
            "events/event_phase_select_2ph": "BC", "events/event_target": "MainLn1-2",
            "events/event_flt_target_line_location": 25.0, "events/event_flt_shc_resistance": 0.1},
        1: {"events/event_type": "NoEvent", "events/event_start": T_ONSET},
        2: {"events/event_type": "switch_cap_off", "events/event_start": T_ONSET,
            "events/event_target": "Bus4"},
    }
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------- #
# extract_windows_from_dataframe (no mocks)
# --------------------------------------------------------------------------- #


def test_extract_windows_from_dataframe_real_geometry_and_labels(tmp_path):
    cfg = _cfg(tmp_path)
    X, y = cw.extract_windows_from_dataframe(_episode_df(), _label_rows().loc[0], sample_id=0, config=cfg)

    assert X.shape == (N_WIN, L, len(FEATURES))  # time column dropped
    # row alignment: X[j] starts at sample 2689 + 32 j and y says the same start time
    assert list(X[:, 0, 0]) == [2689 + 32 * j for j in range(N_WIN)]
    assert np.allclose(y["window_start_time"].to_numpy() * FS, X[:, 0, 0])
    # feature order preserved (current channels first)
    assert X[0, 0, 3] == 2689 + 30_000
    assert list(y["window_idx"]) == list(range(N_WIN))
    assert list(y["status"]) == ["clean"] * 13 + ["fault_start"] * 3 + ["in_fault"] * 13
    assert set(y["y_fault_line"].dropna()) == {"MainLn1-2"}
    assert (y["y_phase_A"].tolist(), y["y_phase_B"].iloc[0], y["y_phase_C"].iloc[0]) == ([0] * N_WIN, 1, 1)
    assert list(y.index) == list(range(N_WIN))


def test_extract_windows_switching_episode(tmp_path):
    X, y = cw.extract_windows_from_dataframe(_episode_df(), _label_rows().loc[2], sample_id=2, config=_cfg(tmp_path))
    assert X.shape == (N_WIN, L, len(FEATURES))
    assert list(y["status"]) == ["clean"] * 13 + ["switch_event"] * 3 + ["transient_state"] * 13
    assert int(y["y_switch_present"].sum()) == 3
    assert set(y["y_switch_target_bus"]) == {"Bus4"}


# --------------------------------------------------------------------------- #
# extract_and_label_windows (no mocks)
# --------------------------------------------------------------------------- #


def test_extract_and_label_windows_concatenates_in_input_order(tmp_path):
    cfg = _cfg(tmp_path)
    labels = _label_rows()
    X, y = cw.extract_and_label_windows(
        [_episode_df(sample_id=2), _episode_df(sample_id=0)], [2, 0], labels, cfg
    )
    assert X.dtype == np.float32
    assert X.shape == (2 * N_WIN, L, len(FEATURES))
    assert list(y["sample_id"]) == [2] * N_WIN + [0] * N_WIN
    # X block of each episode comes from that episode's own frame
    assert X[0, 0, 0] == 200_000 + 2689 and X[N_WIN, 0, 0] == 2689


def test_extract_and_label_windows_skips_bad_samples(tmp_path):
    cfg = _cfg(tmp_path)
    labels = _label_rows()
    labels.loc[5] = {"events/event_type": "flt_bogus", "events/event_start": T_ONSET}
    labels.loc[6] = {"events/event_type": "NoEvent", "events/event_start": 5.0}  # outside data -> no windows
    dfs = [_episode_df(sample_id=s) for s in (1, 99, 5, 6)]
    X, y = cw.extract_and_label_windows(dfs, [1, 99, 5, 6], labels, cfg)
    # 99: no label row; 5: unknown event type (ValueError); 6: no windows
    assert X.shape[0] == N_WIN
    assert set(y["sample_id"]) == {1}


def test_extract_and_label_windows_duplicate_label_rows_use_first(tmp_path):
    cfg = _cfg(tmp_path)
    labels = pd.concat([_label_rows().loc[[0]], _label_rows().loc[[2]].rename(index={2: 0})])
    _, y = cw.extract_and_label_windows([_episode_df()], [0], labels, cfg)
    assert set(y["event_type"]) == {"flt_2ph_shc"}


def test_extract_and_label_windows_all_skipped_returns_empty(tmp_path):
    X, y = cw.extract_and_label_windows([_episode_df()], [42], _label_rows(), _cfg(tmp_path))
    assert X.shape == (0, 0, 0) and X.dtype == np.float32
    assert y.empty


def test_extract_and_label_windows_length_mismatch_raises(tmp_path):
    with pytest.raises(ValueError, match=r"batch_sample_ids \(len=2\) and list_of_dfs \(len=1\)"):
        cw.extract_and_label_windows([_episode_df()], [0, 1], _label_rows(), _cfg(tmp_path))


def test_extract_and_label_windows_aborts_on_runtime_error(tmp_path, monkeypatch):
    # Only KeyError/ValueError (bad data in one episode) are skipped. A RuntimeError such as
    # CorruptEpisodeError or SamplingRateMismatchError must stop the batch, not shrink it.
    real = cw.extract_windows_from_dataframe

    def flaky(dataframe, labels_series, sample_id, config):
        if sample_id == 0:
            raise RuntimeError("Unreachable fault event labeling case.")
        return real(dataframe=dataframe, labels_series=labels_series, sample_id=sample_id, config=config)

    monkeypatch.setattr(cw, "extract_windows_from_dataframe", flaky)
    with pytest.raises(RuntimeError, match="Unreachable"):
        cw.extract_and_label_windows([_episode_df(), _episode_df()], [0, 1], _label_rows(), _cfg(tmp_path))


# --------------------------------------------------------------------------- #
# create_windows pipeline
# --------------------------------------------------------------------------- #


def _write_pickles(cfg, sample_ids=(0, 1, 2), n_features=len(FEATURES)):
    d = Path(cfg.dataset.preprocessed_directory) / cfg.dataset.raw_foldername / "preprocessed_data"
    d.mkdir(parents=True, exist_ok=True)
    for s in sample_ids:
        _episode_df(n_features=n_features, sample_id=s).to_pickle(d / f"{s}_sample_hv_testgrid_110kv.pkl")
    return d


class _Loader:
    def load_labels(self):
        return _label_rows()


@pytest.fixture
def pipeline(monkeypatch):
    """Replace only the label loader and the QA report; count combine/load calls."""
    calls = {"combine": 0, "load": 0}
    real_combine, real_load = cw.combine_windows_and_labels, cw.load_windows_and_labels

    def combine(cfg, md):
        calls["combine"] += 1
        return real_combine(cfg, md)

    def load(cfg, **kwargs):
        calls["load"] += 1
        return real_load(cfg, **kwargs)

    monkeypatch.setattr(cw, "get_loader_for_config", lambda _cfg: _Loader())
    monkeypatch.setattr(cw, "generate_window_report", lambda *_a, **_k: "/fake/report.md")
    monkeypatch.setattr(cw, "combine_windows_and_labels", combine)
    monkeypatch.setattr(cw, "load_windows_and_labels", load)
    return calls


def _run_key(cfg):
    """Run key create_windows derives for this config and its current input files."""
    input_fp = cw.compute_input_fingerprint(cfg, _Loader().load_labels())
    return cw.batch_cache_key(cfg, input_fingerprint=input_fp)


def _run(cfg):
    cw.create_windows.__wrapped__(cfg)  # bypass hydra


def test_create_windows_end_to_end_writes_meta_and_manifest(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)

    x_path, y_path = generate_paths(cfg)
    N = 3 * N_WIN
    assert os.path.getsize(x_path) == N * L * len(FEATURES) * 4
    X = np.memmap(x_path, dtype=np.float32, mode="r", shape=(N, L, len(FEATURES)))
    y = pd.read_parquet(y_path)
    assert list(y["sample_id"]) == [0] * N_WIN + [1] * N_WIN + [2] * N_WIN
    # X/y alignment survives batching (batch 0 = samples 0,1; batch 1 = sample 2)
    assert np.allclose(X[:, 0, 0] - 100_000 * y["sample_id"].to_numpy(), y["window_start_time"].to_numpy() * FS)
    assert int(y["y_fault_present"].sum()) == 16
    assert int(y["y_switch_present"].sum()) == 3
    assert int(y.loc[y["sample_id"] == 1, "y_event_present"].sum()) == 0

    meta = json.loads(Path(x_path + ".meta.json").read_text())
    assert meta["shape"] == [N, L, len(FEATURES)]
    assert meta["dtype"] == "float32"
    assert meta["feature_names"] == FEATURES
    assert meta["feature_groups"]["currents"] == [0, 1, 2]
    assert meta["feature_groups"]["voltages"] == [3, 4, 5]
    assert meta["feature_groups"]["lines"] == list(range(6))
    assert meta["feature_groups"]["loads"] == []
    assert [c["quantity"] for c in meta["channels"]] == ["I"] * 3 + ["V"] * 3
    assert meta["extra"] == {"topology": "hv_testgrid_110kv", "window_length": 0.02, "step_length_seconds": 0.005}

    manifest = json.loads(Path(x_path + ".manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["shape"] == {"n": N, "l": L, "f": len(FEATURES)}
    assert manifest["config_fingerprint"]["sampling_frequency"] == FS
    assert Path(x_path + ".manifest.done").exists()

    md = pd.read_csv(Path(x_path).parent / f"batch_metadata_{Path(x_path).name}_{_run_key(cfg)}.csv")
    assert list(md["batch_id"]) == [0, 1]
    assert list(md["num_windows"]) == [2 * N_WIN, N_WIN]
    assert set(md["window_length"]) == {L}
    assert pipeline["combine"] == 1


def test_create_windows_second_run_resumes_from_manifest(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    _run(cfg)
    assert pipeline["combine"] == 1
    assert pipeline["load"] == 1


def test_create_windows_recomputes_when_feature_hash_changes(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    x_path, _ = generate_paths(cfg)
    meta_p = Path(x_path + ".meta.json")
    meta = json.loads(meta_p.read_text())
    meta["feature_names"] = list(reversed(meta["feature_names"]))
    meta_p.write_text(json.dumps(meta))
    _run(cfg)
    assert pipeline["combine"] == 2
    assert json.loads(meta_p.read_text())["feature_names"] == FEATURES  # rewritten


def test_create_windows_recomputes_when_manifest_config_differs(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    x_path, _ = generate_paths(cfg)
    mp = Path(x_path + ".manifest.json")
    m = json.loads(mp.read_text())
    m["config_fingerprint"]["window_length"] = 0.04
    mp.write_text(json.dumps(m))
    _run(cfg)
    assert pipeline["combine"] == 2


def test_create_windows_recomputes_when_manifest_unreadable(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    x_path, _ = generate_paths(cfg)
    Path(x_path + ".manifest.json").write_text("{not json")
    _run(cfg)
    assert pipeline["combine"] == 2


def test_create_windows_full_resume_from_batch_metadata(tmp_path, pipeline):
    """Batch files + metadata CSV kept, combined X removed: every batch is skipped via the
    metadata, yet feature names are still recovered and the manifest is written."""
    cfg = _cfg(tmp_path)
    cfg.cleanup_batches = False
    _write_pickles(cfg)
    _run(cfg)
    x_path, y_path = generate_paths(cfg)
    y_first = pd.read_parquet(y_path)
    os.remove(x_path)
    _run(cfg)
    assert pipeline["combine"] == 2
    pd.testing.assert_frame_equal(pd.read_parquet(y_path), y_first)
    assert json.loads(Path(x_path + ".meta.json").read_text())["feature_names"] == FEATURES


def test_create_windows_reuses_existing_batch_files_without_metadata(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    cfg.cleanup_batches = False
    _write_pickles(cfg)
    _run(cfg)
    x_path, y_path = generate_paths(cfg)
    md_path = Path(x_path).parent / f"batch_metadata_{Path(x_path).name}_{_run_key(cfg)}.csv"
    os.remove(md_path)
    os.remove(x_path)
    _run(cfg)
    md = pd.read_csv(md_path)
    assert list(md["valid"]) == [True, True]
    assert list(md["num_windows"]) == [2 * N_WIN, N_WIN]
    assert len(pd.read_parquet(y_path)) == 3 * N_WIN


def test_create_windows_recomputes_corrupt_existing_batch(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    out_dir, xf, yf = get_window_file_paths(cfg, 0, run_key=_run_key(cfg))
    os.makedirs(out_dir, exist_ok=True)
    Path(out_dir, xf).write_bytes(b"not an npy file")
    Path(out_dir, yf).write_bytes(b"not parquet")
    _run(cfg)
    _, y_path = generate_paths(cfg)
    assert sorted(set(pd.read_parquet(y_path)["sample_id"])) == [0, 1, 2]


def test_create_windows_empty_batch_is_recorded_invalid(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg, sample_ids=(0, 1, 7))  # 7 has no label -> batch 1 is empty
    _run(cfg)
    x_path, y_path = generate_paths(cfg)
    md = pd.read_csv(Path(x_path).parent / f"batch_metadata_{Path(x_path).name}_{_run_key(cfg)}.csv")
    assert list(md["valid"]) == [True, False]
    assert len(pd.read_parquet(y_path)) == 2 * N_WIN
    manifest = json.loads(Path(x_path + ".manifest.json").read_text())
    assert manifest["shape"]["n"] == 2 * N_WIN
    # The missing episode is recorded, not just dropped
    assert manifest["episodes"] == {
        "n_episodes_listed": 3,
        "n_episodes_windowed": 2,
        "skipped_sample_ids": [7],
    }


def test_create_windows_feature_mismatch_aborts(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    d = _write_pickles(cfg, sample_ids=(0, 1))
    _episode_df(n_features=5, sample_id=2).to_pickle(d / "2_sample_hv_testgrid_110kv.pkl")
    with pytest.raises(RuntimeError, match="Feature column mismatch across episodes"):
        _run(cfg)


def test_create_windows_missing_time_column_in_first_df_raises(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    d = Path(cfg.dataset.preprocessed_directory) / "TestGrid" / "preprocessed_data"
    d.mkdir(parents=True)
    _episode_df().drop(columns=[TIME_OUTPUT_NAME]).to_pickle(d / "0_sample_x.pkl")
    with pytest.raises(KeyError, match="Expected time column"):
        _run(cfg)


def test_create_windows_no_valid_batches_raises(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg, sample_ids=(8, 9))  # no labels for either
    with pytest.raises(ValueError, match="No valid batches to combine"):
        _run(cfg)


def test_create_windows_missing_dataset_dir_raises(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    cfg.dataset.dataset_directory = str(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        _run(cfg)
    x_path, _ = generate_paths(cfg)
    assert not os.path.exists(x_path)
    assert pipeline["combine"] == 0


@pytest.mark.parametrize(
    "field, value, match",
    [("sampling_frequency", 0, "sampling_frequency must be > 0"), ("duration", -1.0, "duration must be > 0")],
)
def test_create_windows_validates_dataset_config(tmp_path, pipeline, field, value, match):
    cfg = _cfg(tmp_path)
    setattr(cfg.dataset, field, value)
    with pytest.raises(ValueError, match=match):
        _run(cfg)


def test_create_windows_unreadable_batch_metadata_is_rebuilt(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    x_path, y_path = generate_paths(cfg)
    md_path = Path(x_path).parent / f"batch_metadata_{Path(x_path).name}_{_run_key(cfg)}.csv"
    md_path.write_text("")  # empty CSV -> read error -> start from scratch
    _run(cfg)
    assert list(pd.read_csv(md_path)["batch_id"]) == [0, 1]
    assert len(pd.read_parquet(y_path)) == 3 * N_WIN


def test_create_windows_tolerates_empty_episode_frames(tmp_path, pipeline):
    """Batch 0 holds only empty frames (feature names cannot be inferred yet); batch 1 mixes a
    real episode with an empty one. Only episode 2 ends up in the window set."""
    cfg = _cfg(tmp_path)
    d = _write_pickles(cfg, sample_ids=(2,))
    for s in (0, 1, 3):
        pd.DataFrame().to_pickle(d / f"{s}_sample_hv_testgrid_110kv.pkl")
    _run(cfg)
    x_path, y_path = generate_paths(cfg)
    assert set(pd.read_parquet(y_path)["sample_id"]) == {2}
    assert json.loads(Path(x_path + ".meta.json").read_text())["feature_names"] == FEATURES


# --------------------------------------------------------------------------- #
# Resume must never reuse outputs built from other settings or inputs
# --------------------------------------------------------------------------- #
def _manifest(cfg):
    x_path, _ = generate_paths(cfg)
    return json.loads(Path(x_path + ".manifest.json").read_text())


def test_unchanged_rerun_reuses_the_window_set(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    _run(cfg)
    assert pipeline["combine"] == 1  # second run exits early
    assert pipeline["load"] == 1


def test_changed_period_of_interest_recomputes(tmp_path, pipeline):
    _write_pickles(_cfg(tmp_path))
    _run(_cfg(tmp_path))
    n_before = _manifest(_cfg(tmp_path))["shape"]["n"]

    cfg = _cfg(tmp_path, period_of_interest=0.04)
    _run(cfg)
    assert pipeline["combine"] == 2
    manifest = _manifest(cfg)
    assert manifest["config_fingerprint"]["period_of_interest"] == 0.04
    assert manifest["shape"]["n"] < n_before  # fewer windows in a shorter period


def test_windowing_version_bump_recomputes(tmp_path, pipeline, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    monkeypatch.setattr("gridwaveforms.windows.manifest.WINDOWING_VERSION", 99)
    _run(cfg)
    assert pipeline["combine"] == 2
    assert _manifest(cfg)["config_fingerprint"]["windowing_version"] == 99


def test_added_episode_file_recomputes(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    fp_before = _manifest(cfg)["config_fingerprint"]["input_fingerprint"]

    _write_pickles(cfg, sample_ids=(7,))  # a new episode file (it has no label row)
    _run(cfg)
    assert pipeline["combine"] == 2
    manifest = _manifest(cfg)
    assert manifest["config_fingerprint"]["input_fingerprint"] != fp_before
    assert manifest["episodes"]["skipped_sample_ids"] == [7]


def test_batches_from_other_settings_are_never_reused(tmp_path, pipeline):
    cfg_a = _cfg(tmp_path)
    cfg_a.cleanup_batches = False
    _write_pickles(cfg_a)
    _run(cfg_a)
    out_dir, _, _ = get_window_file_paths(cfg_a, 0)
    batches_a = set(os.listdir(out_dir))

    cfg_b = _cfg(tmp_path, period_of_interest=0.04)
    cfg_b.cleanup_batches = False
    _run(cfg_b)
    _, y_path = generate_paths(cfg_b)
    y = pd.read_parquet(y_path)
    # Every episode was re-windowed with the shorter period: none kept the old 29 windows
    assert y.groupby("sample_id").size().max() < N_WIN
    new_batches = set(os.listdir(out_dir)) - batches_a
    assert any(_run_key(cfg_b) in name for name in new_batches)


def test_failed_recompute_leaves_no_stale_done_marker(tmp_path, pipeline, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    x_path, _ = generate_paths(cfg)

    def crash(*_a, **_k):
        raise RuntimeError("killed during combine")

    monkeypatch.setattr(cw, "combine_windows_and_labels", crash)
    with pytest.raises(RuntimeError, match="killed during combine"):
        _run(_cfg(tmp_path, period_of_interest=0.04))
    # The old manifest/done marker must not vouch for whatever X/y are on disk now
    assert not Path(x_path + ".manifest.done").exists()
    assert not Path(x_path + ".manifest.json").exists()


def test_resume_ignores_the_training_target(tmp_path, pipeline):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)
    cfg.training = SimpleNamespace(target_label="y_fault_line")
    seen = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cw, "generate_window_report", lambda *a, **k: seen.append((len(a), k)))
        _run(cfg)
    assert seen == [(1, {})]  # the report reads all labels itself
    assert pipeline["combine"] == 1


def test_failing_report_does_not_recompute_a_finished_set(tmp_path, pipeline, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_pickles(cfg)
    _run(cfg)

    def boom(*_a, **_k):
        raise PermissionError("read-only")

    monkeypatch.setattr(cw, "generate_window_report", boom)
    _run(cfg)
    assert pipeline["combine"] == 1
