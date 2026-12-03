"""Coverage for ``gridwaveforms.create_episode_store``.

The entry point is driven end to end against synthetic preprocessed episodes
(the loader, the batch generator and label construction are monkeypatched).
Checks: the store holds exactly the period-of-interest slice
``create_sliding_windows`` windows over, bad episodes are skipped rather than
written, a reordered feature layout aborts without leaving a store behind, and
the resulting store opens and validates against the same config.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import create_episode_store as ces
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.schemas.enums import EventFamily, EventType, FaultCategory, PhaseTag
from gridwaveforms.schemas.events import EpisodeLabels
from gridwaveforms.windows.episode_store import (
    EpisodeStore,
    EpisodeWindowArray,
    episode_store_paths,
    grid_params_from_config,
)
from gridwaveforms.windows_helper import create_sliding_windows

FS = 1000
POI = 0.03
EVENT_COL = "events/event_start"
FEATURE_NAMES = [
    f"Bus_1_Line_1-2A_{q}_L{p}_{u}"
    for q, u in (("Isec", "A"), ("Usec", "V"))
    for p in (1, 2, 3)
]
F = len(FEATURE_NAMES)

build_store = ces.create_episode_store.__wrapped__  # bypass Hydra


def _config(root: Path, poi: float = POI) -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=2,
        dataset=SimpleNamespace(
            sampling_frequency=FS,
            event_start_column=EVENT_COL,
            topology="test_topo",
            windows_directory=str(root / "windows"),
            raw_foldername="T",
            dataset_directory=str(root),
        ),
        window_extraction=SimpleNamespace(
            window_length=0.01,
            step_length_seconds=0.005,
            period_of_interest=poi,
            windows_local_dir="windows_local",
        ),
    )


def _episode_df(t_event: float, seed: int, cols=FEATURE_NAMES, span: float = 0.2) -> pd.DataFrame:
    n = int(round(span * FS))
    times = t_event - span / 2 + np.arange(n, dtype=np.float64) / FS
    rng = np.random.default_rng(seed)
    data = {TIME_OUTPUT_NAME: times}
    data.update({c: rng.standard_normal(n) for c in cols})
    return pd.DataFrame(data)


def _labels(sample_id: int) -> EpisodeLabels:
    return EpisodeLabels(
        sample_id=sample_id,
        event_type=EventType.flt_2phg_shc,
        event_family=EventFamily.FAULT,
        t_event_start=1.0,
        t_event_end=1.02,
        fault_category=FaultCategory.SHORT_CIRCUIT,
        is_grounded=1,
        phase_select=PhaseTag.AB,
        phase_A=1,
        phase_B=1,
        phase_C=0,
        fault_line="MainLn1-2A",
        fault_location=12.5,
        r_fault_shc=0.1,
        r_fault_hif=None,
        is_arc=0,
        iflt_duration=None,
        switch_category=None,
        switch_target_bus=None,
        switch_action=None,
    )


def _patch_pipeline(monkeypatch, labels: pd.DataFrame, batches, *, bad_label_ids=()):
    class FakeLoader:
        def load_labels(self):
            return labels

    def fake_create_episode_labels(label_row, sample_id, config):
        if sample_id in bad_label_ids:
            raise ValueError("incipient fault without duration")
        return _labels(sample_id)

    monkeypatch.setattr(ces, "get_loader_for_config", lambda cfg: FakeLoader())
    monkeypatch.setattr(ces, "get_preprocessed_data", lambda cfg, bs: iter(batches))
    monkeypatch.setattr(ces, "create_episode_labels", fake_create_episode_labels)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def test_flatten_labels_stringifies_enums_only():
    flat = ces._flatten_labels(_labels(3))
    assert flat["event_type"] == "flt_2phg_shc"
    assert flat["event_family"] == "fault"
    assert flat["fault_category"] == "shc"
    assert flat["phase_select"] == "AB"
    assert flat["sample_id"] == 3 and flat["fault_location"] == 12.5
    assert flat["switch_category"] is None
    assert all(not hasattr(v, "value") for v in flat.values())


def test_poi_slice_is_inclusive_and_drops_time(tmp_path):
    cfg = _config(tmp_path)
    df = _episode_df(1.0, seed=0)
    sig, stamps = ces._period_of_interest_slice(df, pd.Series({EVENT_COL: 1.0}), cfg)
    assert sig.dtype == np.float32 and stamps.dtype == np.float64
    assert sig.shape == (len(stamps), F)
    assert stamps.min() >= 1.0 - POI - 1e-12 and stamps.max() <= 1.0 + POI + 1e-12
    mask = (df[TIME_OUTPUT_NAME] >= 1.0 - POI) & (df[TIME_OUTPUT_NAME] <= 1.0 + POI)
    np.testing.assert_array_equal(stamps, df.loc[mask, TIME_OUTPUT_NAME].to_numpy())
    np.testing.assert_array_equal(
        sig, df.loc[mask, FEATURE_NAMES].to_numpy(dtype=np.float32)
    )


def test_poi_slice_requires_time_column(tmp_path):
    df = _episode_df(1.0, seed=0).drop(columns=[TIME_OUTPUT_NAME])
    with pytest.raises(KeyError, match=TIME_OUTPUT_NAME):
        ces._period_of_interest_slice(df, pd.Series({EVENT_COL: 1.0}), _config(tmp_path))


def test_poi_slice_rejects_non_positive_poi(tmp_path):
    with pytest.raises(ValueError, match="period_of_interest"):
        ces._period_of_interest_slice(
            _episode_df(1.0, seed=0), pd.Series({EVENT_COL: 1.0}), _config(tmp_path, poi=0.0)
        )


def test_poi_slice_matches_create_sliding_windows(tmp_path):
    """Derived windows must equal the materialized pipeline's windows, value for value."""
    cfg = _config(tmp_path)
    df = _episode_df(1.0, seed=1)
    row = pd.Series({EVENT_COL: 1.0})
    reference = create_sliding_windows(df, row, cfg)

    sig, _ = ces._period_of_interest_slice(df, row, cfg)
    grid = grid_params_from_config(cfg)
    starts = grid.starts(len(sig))
    assert len(starts) == len(reference)
    for s, ref in zip(starts, reference):
        np.testing.assert_array_equal(
            sig[s : s + grid.window_size],
            ref.drop(columns=[TIME_OUTPUT_NAME]).to_numpy(dtype=np.float32),
        )


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #


def test_builds_store_and_skips_bad_episodes(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    labels = pd.DataFrame(
        {EVENT_COL: [1.0, 1.0, 1.0, 1.0, 5.0, 1.0]}, index=[0, 1, 2, 4, 5, 6]
    )
    good = {i: _episode_df(1.0, seed=i) for i in (0, 1, 2)}
    batches = [
        ([good[0], None], [0, 1]),                      # None -> skipped
        ([pd.DataFrame(), good[1]], [2, 1]),            # empty df -> skipped; 1 is good
        ([_episode_df(1.0, seed=9)], [3]),              # no label row -> skipped
        ([_episode_df(1.0, seed=9)], [5]),              # event at 5 s: empty POI slice
        ([_episode_df(1.0, seed=9)], [6]),              # label construction raises
        ([good[2]], [4]),
    ]
    _patch_pipeline(monkeypatch, labels, batches, bad_label_ids={6})

    build_store(cfg)

    store = EpisodeStore.from_config(cfg)  # also validates topology/fs/poi
    assert len(store) == 3
    assert list(store.episodes["sample_id"]) == [0, 1, 4]
    assert store.feature_names == FEATURE_NAMES
    assert set(store.episodes["event_type"]) == {"flt_2phg_shc"}

    row = pd.Series({EVENT_COL: 1.0})
    for ep, df in enumerate([good[0], good[1], good[2]]):
        sig, stamps = ces._period_of_interest_slice(df, row, cfg)
        np.testing.assert_array_equal(np.asarray(store.episode_signal(ep)), sig)
        off = int(store.episodes["offset"].iloc[ep])
        np.testing.assert_array_equal(np.asarray(store.time[off : off + len(stamps)]), stamps)


def test_store_metadata_records_channels_and_config(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    labels = pd.DataFrame({EVENT_COL: [1.0]}, index=[0])
    _patch_pipeline(monkeypatch, labels, [([_episode_df(1.0, seed=0)], [0])])
    build_store(cfg)

    store = EpisodeStore.from_config(cfg)
    groups = store.meta["feature_groups"]
    # Groups come from the names, not from a fixed index assumption.
    assert groups["currents"] == [0, 1, 2]
    assert groups["voltages"] == [3, 4, 5]
    assert [c["quantity"] for c in store.meta["channels"]] == ["I"] * 3 + ["V"] * 3
    extra = store.store_extra
    assert extra["topology"] == "test_topo"
    assert extra["sampling_frequency"] == FS
    assert extra["period_of_interest"] == POI
    assert extra["format"] == "episode_store"
    assert len(EpisodeWindowArray(store, grid_params_from_config(cfg))) > 0


def test_voltage_first_layout_is_recorded_as_such(tmp_path, monkeypatch):
    """Channel order comes from the export; a voltage-first set must not be relabelled."""
    cfg = _config(tmp_path)
    vfirst = FEATURE_NAMES[3:] + FEATURE_NAMES[:3]
    labels = pd.DataFrame({EVENT_COL: [1.0]}, index=[0])
    _patch_pipeline(monkeypatch, labels, [([_episode_df(1.0, seed=0, cols=vfirst)], [0])])
    build_store(cfg)
    store = EpisodeStore.from_config(cfg)
    assert store.meta["feature_groups"]["voltages"] == [0, 1, 2]
    assert store.meta["feature_groups"]["currents"] == [3, 4, 5]
    assert [c["quantity"] for c in store.meta["channels"]] == ["V"] * 3 + ["I"] * 3


def test_duplicate_label_rows_use_the_first(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    labels = pd.DataFrame({EVENT_COL: [1.0, 9.0]}, index=[0, 0])
    _patch_pipeline(monkeypatch, labels, [([_episode_df(1.0, seed=0)], [0])])
    build_store(cfg)
    assert len(EpisodeStore.from_config(cfg)) == 1  # 9.0 would have yielded an empty slice


def test_reordered_feature_columns_abort_without_a_store(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    labels = pd.DataFrame({EVENT_COL: [1.0, 1.0]}, index=[0, 1])
    swapped = FEATURE_NAMES[3:] + FEATURE_NAMES[:3]  # same names, transposed channels
    batches = [([_episode_df(1.0, seed=0), _episode_df(1.0, seed=1, cols=swapped)], [0, 1])]
    _patch_pipeline(monkeypatch, labels, batches)

    with pytest.raises(RuntimeError, match="Feature column mismatch"):
        build_store(cfg)

    out_dir = Path(episode_store_paths(cfg)[0]).parent
    assert not any(Path(p).exists() for p in episode_store_paths(cfg))
    assert not list(out_dir.glob("*.tmp.*"))


def test_no_usable_episodes_raises(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    labels = pd.DataFrame({EVENT_COL: [1.0]}, index=[0])
    _patch_pipeline(monkeypatch, labels, [([None, pd.DataFrame()], [0, 0])])
    with pytest.raises(RuntimeError, match="No episodes were written"):
        build_store(cfg)
    assert not any(Path(p).exists() for p in episode_store_paths(cfg))
