"""Coverage for ``gridwaveforms.check_episode_store`` -- the store-vs-materialized gate.

A tiny episode store is written in ``tmp_path`` and a materialized artifact is
produced from it, so the pair is a faithful "same dataset, two encodings" by
construction. The checker must PASS that pair, and each single defect --
flipped signal value, dropped window, wrong window length, shifted start
times, changed label, missing label columns -- must make it exit non-zero with
a message naming the defect.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import check_episode_store as ces
from gridwaveforms.create_episode_store import _flatten_labels
from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.schemas.enums import EventFamily, EventType, FaultCategory, PhaseTag
from gridwaveforms.schemas.events import EpisodeLabels, WindowLabels
from gridwaveforms.windows.episode_store import (
    EpisodeStore,
    EpisodeWindowArray,
    derive_window_labels,
    episode_store_paths,
    grid_params_from_config,
    write_episode_store,
)
from gridwaveforms.windows_helper import generate_paths

FS = 1000
W = 0.01
S = 0.005
POI = 0.03
FEATURE_NAMES = [
    f"Bus_1_Line_1-2A_{q}_L{p}_{u}"
    for q, u in (("Isec", "A"), ("Usec", "V"))
    for p in (1, 2, 3)
]
F = len(FEATURE_NAMES)

run_check = ces.main.__wrapped__  # bypass Hydra; same body the CLI runs


def _config(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=SimpleNamespace(
            sampling_frequency=FS,
            event_start_column="events/event_start",
            topology="test_topo",
            windows_directory=str(root / "windows"),
            raw_foldername="T",
            dataset_directory=str(root),
        ),
        window_extraction=SimpleNamespace(
            window_length=W,
            step_length_seconds=S,
            period_of_interest=POI,
            windows_local_dir="windows_local",
        ),
    )


def _episode(sample_id: int, event_type: EventType, t0: float) -> EpisodeLabels:
    fault = event_type.value.startswith("flt_")
    return EpisodeLabels(
        sample_id=sample_id,
        event_type=event_type,
        event_family=EventFamily.FAULT if fault else EventFamily.NORMAL,
        t_event_start=t0,
        t_event_end=t0 + 0.01 if fault else t0,
        fault_category=FaultCategory.SHORT_CIRCUIT if fault else None,
        is_grounded=1 if fault else None,
        phase_select=PhaseTag.A if fault else None,
        phase_A=int(fault),
        phase_B=0,
        phase_C=0,
        fault_line="MainLn1-2A" if fault else None,
        fault_location=42.0 if fault else None,
        r_fault_shc=0.5 if fault else None,
        r_fault_hif=None,
        is_arc=0 if fault else None,
        iflt_duration=None,
        switch_category=None,
        switch_target_bus=None,
        switch_action=None,
    )


def _write_store(cfg, out_dir: str | None = None) -> EpisodeStore:
    sig_p, time_p, ep_p = episode_store_paths(cfg)
    if out_dir is not None:
        sig_p, time_p, ep_p = (str(Path(out_dir) / Path(p).name) for p in (sig_p, time_p, ep_p))
    rng = np.random.default_rng(0)
    episodes = []
    for sid, (et, t0) in enumerate(
        [(EventType.flt_1phg_shc, 1.0), (EventType.no_event, 2.0), (EventType.flt_1phg_shc, 3.0)]
    ):
        n = int(round(2 * POI * FS)) + 1
        times = t0 - POI + np.arange(n, dtype=np.float64) / FS
        sig = rng.standard_normal((n, F)).astype(np.float32)
        episodes.append((sig, times, _flatten_labels(_episode(sid, et, t0))))
    write_episode_store(
        signal_path=sig_p, time_path=time_p, episodes_path=ep_p,
        episodes=episodes, feature_names=FEATURE_NAMES,
        extra={"topology": "test_topo", "sampling_frequency": FS, "period_of_interest": POI},
    )
    return EpisodeStore(sig_p, time_p, ep_p)


def _materialize(store: EpisodeStore, cfg, out_dir: str | None = None,
                 *, l_override: int | None = None) -> tuple[Path, Path]:
    """Write X/y exactly as the windowing pipeline would for this store."""
    x_path, y_path = (Path(p) for p in generate_paths(cfg))
    if out_dir is not None:
        x_path, y_path = Path(out_dir) / x_path.name, Path(out_dir) / y_path.name
    grid = grid_params_from_config(cfg)
    arr = EpisodeWindowArray(store, grid)
    X = np.stack([arr[i] for i in range(len(arr))]).astype(np.float32)
    if l_override is not None:
        X = np.zeros((X.shape[0], l_override, F), dtype=np.float32)
    X.tofile(x_path)
    save_feature_metadata(x_path, shape=X.shape, dtype="float32", feature_names=FEATURE_NAMES)
    derive_window_labels(store, grid, cfg).to_parquet(y_path, index=False)
    return x_path, y_path


@pytest.fixture
def pair(tmp_path, monkeypatch):
    for var in ("EPISODE_STORE_DIR", "MATERIALIZED_DIR", "CHECK_MAX_WINDOWS"):
        monkeypatch.delenv(var, raising=False)
    cfg = _config(tmp_path)
    store = _write_store(cfg)
    x_path, y_path = _materialize(store, cfg)
    return cfg, store, x_path, y_path


def _expect_fail(cfg, capsys) -> str:
    with pytest.raises(SystemExit) as exc:
        run_check(cfg)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "VIOLATIONS:" in out
    return out


def _n_windows(x_path: Path) -> int:
    return len(pd.read_parquet(str(x_path).replace("X_", "y_").replace(".raw", ".parquet")))


# --------------------------------------------------------------------------- #
# Static guards
# --------------------------------------------------------------------------- #


def test_label_columns_are_real_window_label_fields():
    """'y_det' once sat here, matched nothing, and made the check vacuous."""
    fields = {f.name for f in dataclasses.fields(WindowLabels)}
    assert set(ces.LABEL_COLUMNS) <= fields
    assert "status" in ces.LABEL_COLUMNS


def test_redirect_only_replaces_directory(tmp_path):
    p = str(tmp_path / "a" / "X_t.raw")
    assert ces._redirect(p, None) == p
    assert Path(ces._redirect(p, "/elsewhere")) == Path("/elsewhere/X_t.raw")


# --------------------------------------------------------------------------- #
# Positive direction
# --------------------------------------------------------------------------- #


def test_identical_pair_passes(pair, capsys):
    cfg, _, x_path, _ = pair
    run_check(cfg)  # must not raise SystemExit
    out = capsys.readouterr().out
    assert "PASS: episode store reproduces the materialized artifact exactly." in out
    assert f"signal: all {_n_windows(x_path)} windows identical" in out
    for col in ces.LABEL_COLUMNS:
        assert f"label {col!r}: identical" in out


def test_float32_start_times_compare_at_stored_precision(pair, capsys):
    """The parquet downcasts window_start_time to float32; that rounding is not a diff."""
    cfg, _, _, y_path = pair
    y = pd.read_parquet(y_path)
    y["window_start_time"] = y["window_start_time"].astype("float32")
    y.to_parquet(y_path, index=False)
    run_check(cfg)
    out = capsys.readouterr().out
    assert "identical at stored precision (float32)" in out
    assert "residual" in out
    assert "PASS" in out


def test_env_vars_redirect_both_sides(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    store_dir, mat_dir = tmp_path / "store_elsewhere", tmp_path / "mat_elsewhere"
    store_dir.mkdir()
    mat_dir.mkdir()
    store = _write_store(cfg, out_dir=str(store_dir))
    _materialize(store, cfg, out_dir=str(mat_dir))
    monkeypatch.setenv("EPISODE_STORE_DIR", str(store_dir))
    monkeypatch.setenv("MATERIALIZED_DIR", str(mat_dir))
    monkeypatch.delenv("CHECK_MAX_WINDOWS", raising=False)
    run_check(cfg)
    out = capsys.readouterr().out
    assert str(store_dir) in out and str(mat_dir) in out
    assert "PASS" in out


# --------------------------------------------------------------------------- #
# Negative direction -- one defect at a time
# --------------------------------------------------------------------------- #


def test_flipped_signal_value_is_flagged(pair, capsys):
    cfg, _, x_path, _ = pair
    n = _n_windows(x_path)
    X = np.fromfile(x_path, dtype=np.float32).reshape(n, -1, F)
    X[3, 2, 1] += 1.0
    X.tofile(x_path)
    out = _expect_fail(cfg, capsys)
    assert f"1/{n} windows differ (first at index 3)" in out


def test_max_windows_limits_the_comparison(pair, capsys, monkeypatch):
    cfg, _, x_path, _ = pair
    n = _n_windows(x_path)
    X = np.fromfile(x_path, dtype=np.float32).reshape(n, -1, F)
    X[n - 1, 0, 0] += 1.0  # beyond the first two windows
    X.tofile(x_path)
    monkeypatch.setenv("CHECK_MAX_WINDOWS", "2")
    run_check(cfg)
    assert "comparing 2 windows" in capsys.readouterr().out


def test_dropped_window_is_flagged(pair, capsys):
    cfg, _, x_path, y_path = pair
    n = _n_windows(x_path)
    X = np.fromfile(x_path, dtype=np.float32).reshape(n, -1, F)[:-1]
    X.tofile(x_path)
    save_feature_metadata(x_path, shape=X.shape, dtype="float32", feature_names=FEATURE_NAMES)
    pd.read_parquet(y_path).iloc[:-1].to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert f"window count differs: derived {n} vs materialized {n - 1}" in out
    assert f"derived label rows {n} != materialized {n - 1}" in out


def test_window_length_mismatch_is_flagged(tmp_path, monkeypatch, capsys):
    for var in ("EPISODE_STORE_DIR", "MATERIALIZED_DIR", "CHECK_MAX_WINDOWS"):
        monkeypatch.delenv(var, raising=False)
    cfg = _config(tmp_path)
    store = _write_store(cfg)
    _materialize(store, cfg, l_override=int(round(W * FS)) + 1)
    out = _expect_fail(cfg, capsys)
    assert f"window shape differs: derived ({int(round(W * FS))}, {F}) vs materialized" in out


def test_shifted_start_times_are_flagged(pair, capsys):
    cfg, _, _, y_path = pair
    y = pd.read_parquet(y_path)
    y["window_start_time"] = y["window_start_time"] + 1e-3
    y.to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert "window start times differ at stored precision (float64)" in out


def test_changed_status_label_is_flagged(pair, capsys):
    cfg, _, x_path, y_path = pair
    y = pd.read_parquet(y_path)
    y.loc[0, "status"] = "post_fault" if y.loc[0, "status"] != "post_fault" else "clean"
    y.to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert f"label column 'status' differs in 1/{_n_windows(x_path)} rows" in out


def test_changed_float_label_is_flagged(pair, capsys):
    """Float-typed flag columns take the allclose branch; still exact (atol=0)."""
    cfg, _, x_path, y_path = pair
    y = pd.read_parquet(y_path)
    y["y_fault_present"] = y["y_fault_present"].astype("float64")
    idx = int(np.flatnonzero(y["y_fault_present"].to_numpy() == 1)[0])
    y.loc[idx, "y_fault_present"] = 0.5
    y.to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert "label column 'y_fault_present' differs in" in out


def test_float_label_diff_count_is_exact(pair, capsys):
    cfg, _, x_path, y_path = pair
    y = pd.read_parquet(y_path)
    y["y_fault_present"] = y["y_fault_present"].astype("float64")
    idx = int(np.flatnonzero(y["y_fault_present"].to_numpy() == 1)[0])
    y.loc[idx, "y_fault_present"] = 0.5
    y.to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert f"label column 'y_fault_present' differs in 1/{_n_windows(x_path)} rows" in out


def test_float_typed_but_equal_label_passes(pair, capsys):
    """A downcast/float flag column with equal values is not a difference."""
    cfg, _, _, y_path = pair
    y = pd.read_parquet(y_path)
    y["y_fault_present"] = y["y_fault_present"].astype("float32")
    y.to_parquet(y_path, index=False)
    run_check(cfg)
    assert "label 'y_fault_present': identical" in capsys.readouterr().out


def test_no_comparable_label_column_is_a_failure(pair, capsys):
    """A checker that compared nothing must not report PASS."""
    cfg, _, _, y_path = pair
    y = pd.read_parquet(y_path).drop(columns=list(ces.LABEL_COLUMNS))
    y.to_parquet(y_path, index=False)
    out = _expect_fail(cfg, capsys)
    assert "no label column was compared" in out
