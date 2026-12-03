"""Coverage for the public API (``gridwaveforms.api``).

Source resolution is tested as a decision table (explicit argument, config
default, ``auto`` with and without a store, unknown value). The loaders are
exercised for real against a tiny episode store and the materialized artifact
derived from it, which also pins the documented claim that the two sources are
interchangeable: same windows, same labels, same feature names.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import api
from gridwaveforms.create_episode_store import _flatten_labels
from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.schemas.enums import EventFamily, EventType, FaultCategory, PhaseTag
from gridwaveforms.schemas.events import EpisodeLabels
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
L = int(round(W * FS))
# Two cubicles, current-first, as in the real EvEMTBench / PROTECT-90 exports.
FEATURE_NAMES = [
    f"Bus_{bus}_Line_{lid}_{q}_L{p}_{u}"
    for bus, lid in (("1", "1-2A"), ("2", "1-2B"))
    for q, u in (("Isec", "A"), ("Usec", "V"))
    for p in (1, 2, 3)
]
F = len(FEATURE_NAMES)
LABEL_COLS = ["sample_id", "status", "y_event_present", "y_fault_present", "event_type"]


def _config(root: Path, window_source=None) -> SimpleNamespace:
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
        training=SimpleNamespace(window_source=window_source),
    )


def _episode(sample_id: int, fault: bool, t0: float) -> EpisodeLabels:
    return EpisodeLabels(
        sample_id=sample_id,
        event_type=EventType.flt_1phg_shc if fault else EventType.no_event,
        event_family=EventFamily.FAULT if fault else EventFamily.NORMAL,
        t_event_start=t0,
        t_event_end=t0 + 0.01 if fault else t0,
        fault_category=FaultCategory.SHORT_CIRCUIT if fault else None,
        is_grounded=1 if fault else None,
        phase_select=PhaseTag.A if fault else None,
        phase_A=int(fault), phase_B=0, phase_C=0,
        fault_line="MainLn1-2A" if fault else None,
        fault_location=42.0 if fault else None,
        r_fault_shc=None, r_fault_hif=None, is_arc=None, iflt_duration=None,
        switch_category=None, switch_target_bus=None, switch_action=None,
    )


def _write_store(cfg) -> EpisodeStore:
    sig_p, time_p, ep_p = episode_store_paths(cfg)
    rng = np.random.default_rng(0)
    episodes = []
    for sid, (fault, t0) in enumerate([(True, 1.0), (False, 2.0)]):
        n = int(round(2 * POI * FS)) + 1
        times = t0 - POI + np.arange(n, dtype=np.float64) / FS
        episodes.append(
            (rng.standard_normal((n, F)).astype(np.float32), times,
             _flatten_labels(_episode(sid, fault, t0)))
        )
    write_episode_store(
        signal_path=sig_p, time_path=time_p, episodes_path=ep_p,
        episodes=episodes, feature_names=FEATURE_NAMES,
        feature_groups={"currents": [0, 1, 2, 6, 7, 8], "voltages": [3, 4, 5, 9, 10, 11]},
        extra={"topology": "test_topo", "sampling_frequency": FS, "period_of_interest": POI},
    )
    return EpisodeStore(sig_p, time_p, ep_p)


def _materialize(store: EpisodeStore, cfg) -> None:
    x_path, y_path = generate_paths(cfg)
    grid = grid_params_from_config(cfg)
    arr = EpisodeWindowArray(store, grid)
    X = np.stack([arr[i] for i in range(len(arr))]).astype(np.float32)
    X.tofile(x_path)
    save_feature_metadata(
        x_path, shape=X.shape, dtype="float32", feature_names=FEATURE_NAMES,
        feature_groups={"currents": [0, 1, 2, 6, 7, 8], "voltages": [3, 4, 5, 9, 10, 11]},
    )
    derive_window_labels(store, grid, cfg).to_parquet(y_path, index=False)


@pytest.fixture
def both(tmp_path):
    cfg = _config(tmp_path)
    store = _write_store(cfg)
    _materialize(store, cfg)
    return cfg


# --------------------------------------------------------------------------- #
# Source resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "arg, cfg_default, store_exists, expected",
    [
        (None, None, False, "materialized"),
        (None, None, True, "materialized"),       # a store appearing must not switch callers
        (None, "episode_store", False, "episode_store"),
        (None, "auto", True, "episode_store"),
        ("auto", None, True, "episode_store"),
        ("auto", None, False, "materialized"),
        ("materialized", "episode_store", True, "materialized"),  # explicit arg wins
        ("episode_store", None, False, "episode_store"),
    ],
)
def test_resolve_source_decision_table(tmp_path, monkeypatch, arg, cfg_default,
                                       store_exists, expected):
    import gridwaveforms.windows.episode_store as es

    monkeypatch.setattr(es, "episode_store_exists", lambda cfg: store_exists)
    cfg = _config(tmp_path, window_source=cfg_default)
    assert api._resolve_source(cfg, arg) == expected


def test_resolve_source_rejects_unknown_value(tmp_path):
    with pytest.raises(ValueError, match="Unknown source 'parquet'"):
        api._resolve_source(_config(tmp_path), "parquet")


def test_explicit_materialized_reads_without_episode_store_configuration(both):
    del both.window_extraction.period_of_interest
    del both.training
    windows, labels, _ = api.load_windowed_dataset(both, source="materialized")
    assert isinstance(windows, np.memmap)
    assert len(windows) == len(labels) > 0


def test_unused_store_is_announced(both, caplog):
    with caplog.at_level(logging.INFO, logger="gridwaveforms.api"):
        assert api._resolve_source(both, None) == "materialized"
    assert "episode store exists for this config but is not being used" in caplog.text


# --------------------------------------------------------------------------- #
# Global view
# --------------------------------------------------------------------------- #


def test_load_materialized_global(both):
    X, y, meta = api.load_windowed_dataset(both)
    assert X.shape == (len(y), L, F)
    assert meta["source"] == "materialized"
    assert meta["view"] == "global"
    assert meta["n_samples"] == len(y)
    assert meta["topology"] == "test_topo"
    assert meta["sampling_frequency"] == FS
    assert meta["window_length"] == W
    assert meta["feature_names"] == FEATURE_NAMES
    assert meta["feature_meta"]["feature_groups"]["currents"] == [0, 1, 2, 6, 7, 8]


def test_load_episode_store_global(both):
    X, y, meta = api.load_windowed_dataset(both, source="episode_store")
    assert isinstance(X, EpisodeWindowArray)
    assert X.shape == (len(y), L, F)
    assert meta["source"] == "episode_store"
    assert meta["feature_names"] == FEATURE_NAMES
    assert meta["feature_meta"]["feature_groups"]["voltages"] == [3, 4, 5, 9, 10, 11]


def test_sources_are_interchangeable(both):
    """The documented contract: same windows and same labels from either source."""
    Xm, ym, mm = api.load_windowed_dataset(both, source="materialized")
    Xe, ye, me = api.load_windowed_dataset(both, source="episode_store")
    assert Xm.shape == Xe.shape
    for i in range(len(ym)):
        np.testing.assert_array_equal(np.asarray(Xm[i]), Xe[i])
    pd.testing.assert_frame_equal(
        ym[LABEL_COLS].reset_index(drop=True), ye[LABEL_COLS].reset_index(drop=True),
        check_dtype=False, check_categorical=False,
    )
    assert mm["feature_names"] == me["feature_names"]


def test_episode_store_refuses_mismatched_config(both):
    both.dataset.sampling_frequency = 2 * FS
    with pytest.raises(ValueError, match="sampling_frequency"):
        api.load_windowed_dataset(both, source="episode_store")


def test_missing_store_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        api.load_windowed_dataset(_config(tmp_path), source="episode_store")


def test_main_loads_global_view(both, monkeypatch):
    calls = {}

    def spy(config, source=None):
        calls["config"] = config
        return None

    monkeypatch.setattr(api, "load_windowed_dataset", spy)
    api.main.__wrapped__(both)
    assert calls["config"] is both


# --------------------------------------------------------------------------- #
# Local view
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("source", ["materialized", "episode_store"])
def test_load_local_view(both, source):
    Xg, yg, _ = api.load_windowed_dataset(both, source=source)
    X, y, meta = api.load_local_windowed_dataset(both, source=source)

    n_locals = F // 6
    assert meta["source"] == source
    assert meta["view"] == "local"
    assert meta["channels_per_local"] == 6
    assert X.shape == (len(yg) * n_locals, L, 6)
    assert meta["n_samples"] == len(y) == len(yg) * n_locals
    assert meta["n_global_windows"] == len(yg)
    assert meta["feature_names"] == FEATURE_NAMES
    assert len(meta["sensor_meta"]) == n_locals

    # Local window (gw, li) is global window gw restricted to cubicle li's channels.
    gw, li = len(yg) - 1, 1
    np.testing.assert_array_equal(
        X[gw * n_locals + li], np.asarray(Xg[gw])[:, li * 6 : (li + 1) * 6]
    )
