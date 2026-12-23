"""
Tests for the episode-contiguous store.

The load-bearing test is `test_grid_matches_create_sliding_windows`: the whole
premise of the format is that windows can be derived at load time *identically*
to how the current pipeline bakes them onto disk. If that parity does not hold,
the format is a different dataset, not a cheaper encoding of the same one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.constants import DEFAULT_STRIDE, TIME_OUTPUT_NAME
from gridwaveforms.windows.episode_store import (
    EpisodeStore,
    EpisodeWindowArray,
    GridParams,
    compute_grid_params,
    episode_store_paths,
    write_episode_store,
)
from gridwaveforms.windows_helper import create_sliding_windows


FS = 9600

# Feature names must satisfy the contract grammar enforced by
# build_channels_descriptor (C-META-1/2); placeholder names like "c0" are
# rejected at save_feature_metadata time.
FEATURE_NAMES = [
    f"End{end}_{qty}_L{phase}_{unit}"
    for end in ("A", "B")
    for qty, unit in (("Isec", "A"), ("Usec", "V"))
    for phase in (1, 2, 3)
]
F = len(FEATURE_NAMES)


def _config(window_length: float, step: float, poi: float = 0.080) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=SimpleNamespace(
            sampling_frequency=FS,
            event_start_column="events/event_start",
            topology="test_topo",
            windows_directory="",
            raw_foldername="",
            dataset_directory="/tmp",
        ),
        window_extraction=SimpleNamespace(
            window_length=window_length,
            step_length_seconds=step,
            period_of_interest=poi,
            windows_local_dir="windows",
        ),
    )


# --------------------------------------------------------------------------- #
# Grid parity with the existing pipeline
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "window_length,step",
    [
        (0.05, DEFAULT_STRIDE),  # default stride -> no phase shift
        (0.02, DEFAULT_STRIDE),
        (0.05, 0.010),           # non-default stride -> phase-shifted grid
        (0.02, 0.002),
        (0.05, 0.05),            # step == window (no overlap)
    ],
)
def test_grid_matches_create_sliding_windows(window_length, step):
    """
    Derived window starts must equal what create_sliding_windows produces,
    including the phase-shift rule for non-default strides.
    """
    cfg = _config(window_length, step)
    t_event = 1.0
    poi = cfg.window_extraction.period_of_interest

    # Episode spanning well beyond the period of interest on both sides.
    n = int(round(0.5 * FS))
    times = np.arange(n, dtype=np.float64) / FS + (t_event - 0.25)
    df = pd.DataFrame(
        {TIME_OUTPUT_NAME: times, **{f"c{i}": np.arange(n) * 1.0 for i in range(F)}}
    )
    labels = pd.Series({cfg.dataset.event_start_column: t_event})

    reference = create_sliding_windows(df, labels, cfg)
    ref_start_times = [float(w[TIME_OUTPUT_NAME].iloc[0]) for w in reference]

    # The store holds exactly the filtered period-of-interest slice.
    mask = (times >= t_event - poi) & (times <= t_event + poi)
    stored_times = times[mask]

    grid = compute_grid_params(
        window_length_seconds=window_length,
        step_length_seconds=step,
        sampling_frequency=FS,
    )
    starts = grid.starts(len(stored_times))

    assert len(starts) == len(reference), (
        f"window count differs: derived {len(starts)} vs pipeline {len(reference)}"
    )
    np.testing.assert_allclose(stored_times[starts], ref_start_times, rtol=0, atol=0)


def test_default_stride_has_no_phase_shift():
    grid = compute_grid_params(
        window_length_seconds=0.05,
        step_length_seconds=DEFAULT_STRIDE,
        sampling_frequency=FS,
    )
    assert grid.offset_samples == 0


def test_non_default_stride_is_phase_shifted():
    grid = compute_grid_params(
        window_length_seconds=0.05, step_length_seconds=0.010, sampling_frequency=FS
    )
    assert grid.offset_samples == grid.step_length // 2


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(window_length_seconds=0.0, step_length_seconds=0.005), "window_length"),
        (dict(window_length_seconds=0.05, step_length_seconds=0.0), "step_length"),
        (dict(window_length_seconds=0.005, step_length_seconds=0.05), "must not exceed"),
    ],
)
def test_grid_param_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_grid_params(sampling_frequency=FS, **kwargs)


def test_grid_starts_empty_when_episode_too_short():
    grid = GridParams(window_size=10, step_length=5, offset_samples=2)
    assert grid.starts(5).size == 0
    np.testing.assert_array_equal(grid.starts(12), [2])
    np.testing.assert_array_equal(grid.starts(17), [2, 7])


# --------------------------------------------------------------------------- #
# Store round-trip
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path) -> EpisodeStore:
    episodes = []
    for e in range(3):
        length = 40 + e
        sig = (np.arange(length * F, dtype=np.float32).reshape(length, F) + e * 1000)
        tim = np.arange(length, dtype=np.float64) / FS + e
        episodes.append((sig, tim, {"sample_id": e, "status": "clean"}))

    sig_p = tmp_path / "E_test.raw"
    time_p = tmp_path / "E_test_time.raw"
    ep_p = tmp_path / "E_test_episodes.parquet"
    write_episode_store(
        signal_path=sig_p,
        time_path=time_p,
        episodes_path=ep_p,
        episodes=episodes,
        feature_names=FEATURE_NAMES,
    )
    return EpisodeStore(sig_p, time_p, ep_p)


def test_store_roundtrip(store):
    assert len(store) == 3
    assert store.n_features == F
    assert store.n_samples == 40 + 41 + 42
    np.testing.assert_array_equal(
        store.episode_signal(1)[0], np.arange(F, dtype=np.float32) + 1000
    )


def test_store_offsets_are_contiguous(store):
    off = store.episodes["offset"].to_numpy()
    ln = store.episodes["length"].to_numpy()
    np.testing.assert_array_equal(off[1:], (off + ln)[:-1])


def test_store_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        EpisodeStore(tmp_path / "nope.raw", tmp_path / "nope_time.raw", tmp_path / "x.parquet")


def test_write_rejects_mismatched_time_length(tmp_path):
    with pytest.raises(ValueError, match="time shape"):
        write_episode_store(
            signal_path=tmp_path / "a.raw",
            time_path=tmp_path / "a_time.raw",
            episodes_path=tmp_path / "a.parquet",
            episodes=[(np.zeros((5, F), np.float32), np.zeros(4), {})],
            feature_names=FEATURE_NAMES,
        )


def test_episode_store_paths_exclude_W_and_S():
    """One store must serve every (W, S) -- that independence is the point."""
    p1 = episode_store_paths(_config(0.05, 0.005))
    p2 = episode_store_paths(_config(0.02, 0.002))
    assert p1 == p2
    assert "P0p080" in p1[0]


# --------------------------------------------------------------------------- #
# Derived window view
# --------------------------------------------------------------------------- #


def test_window_array_matches_manual_slicing(store):
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    arr = EpisodeWindowArray(store, grid)
    idx = store.window_index(grid)

    assert arr.shape == (len(idx), 10, F)
    for i in range(len(arr)):
        start = int(idx["start"].iloc[i])
        np.testing.assert_array_equal(
            arr[i], np.asarray(store.signal[start : start + 10])
        )


def test_window_array_never_crosses_episode_boundary(store):
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    idx = store.window_index(grid)
    off = store.episodes["offset"].to_numpy()
    ln = store.episodes["length"].to_numpy()

    for _, row in idx.iterrows():
        e = int(row["episode_index"])
        assert row["start"] >= off[e]
        assert row["start"] + grid.window_size <= off[e] + ln[e]


def test_window_array_refuses_materialization(store):
    arr = EpisodeWindowArray(store, GridParams(10, 5, 0))
    with pytest.raises(RuntimeError, match="Refusing to implicitly materialize"):
        np.asarray(arr)


def test_window_array_indexing_forms(store):
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    arr = EpisodeWindowArray(store, grid)

    assert arr[0].shape == (10, F)
    assert arr[0:3].shape == (3, 10, F)
    assert arr[np.array([2, 0])].shape == (2, 10, F)
    np.testing.assert_array_equal(arr[-1], arr[len(arr) - 1])
    np.testing.assert_array_equal(arr[1, :, 3], arr[1][:, 3])
    with pytest.raises(IndexError):
        _ = arr[len(arr)]


def test_redundancy_metric_reports_the_saving(store):
    """n_windows * L / T -- the factor this format removes."""
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    r = store.redundancy_vs_materialized(grid)

    n_windows = sum(len(grid.starts(int(n))) for n in store.episodes["length"])
    assert r == pytest.approx(n_windows * grid.window_size / store.n_samples)

    # 50%% overlap tends to 2x only asymptotically; short episodes lose the tail
    # because the last window cannot extend past the end: 21 * 10 / 123.
    assert r == pytest.approx(1.7073, abs=1e-4)
    assert r > 1.0


# --------------------------------------------------------------------------- #
# Episode-label round-trip
# --------------------------------------------------------------------------- #


def test_episode_labels_row_roundtrip():
    """
    Enum values survive the flatten/reconstruct cycle.

    If this drifts, derived window labels stop matching the materialized ones --
    the one thing this format must not get wrong.
    """
    from dataclasses import asdict
    from enum import Enum

    from gridwaveforms.schemas.enums import EventFamily, EventType, FaultCategory, PhaseTag
    from gridwaveforms.schemas.events import EpisodeLabels
    from gridwaveforms.windows.episode_store import episode_labels_from_row

    original = EpisodeLabels(
        sample_id=7,
        event_type=EventType.flt_2phg_shc,
        event_family=EventFamily.FAULT,
        t_event_start=1.0,
        t_event_end=1.12,
        fault_category=FaultCategory.SHORT_CIRCUIT,
        is_grounded=1,
        phase_select=PhaseTag.AB,
        phase_A=1,
        phase_B=1,
        phase_C=0,
        fault_line="MainLn1-2",
        fault_location=42.5,
        r_fault_shc=0.5,
        r_fault_hif=None,
        is_arc=0,
        iflt_duration=None,
        switch_category=None,
        switch_target_bus=None,
        switch_action=None,
    )

    # Flatten exactly as create_episode_store does.
    flat = {
        k: (str(v.value) if isinstance(v, Enum) else v)
        for k, v in asdict(original).items()
    }
    restored = episode_labels_from_row(pd.Series(flat))

    assert restored == original


def test_episode_labels_from_row_handles_missing_optionals():
    from gridwaveforms.schemas.enums import EventFamily, EventType
    from gridwaveforms.windows.episode_store import episode_labels_from_row

    row = pd.Series(
        {
            "sample_id": 1,
            "event_type": EventType.unknown.value,
            "event_family": EventFamily.UNKNOWN.value,
            "t_event_start": 1.0,
            "t_event_end": 1.0,
            "fault_category": np.nan,
            "phase_select": None,
            "phase_A": 0,
            "phase_B": 0,
            "phase_C": 0,
        }
    )
    restored = episode_labels_from_row(row)
    assert restored.fault_category is None
    assert restored.phase_select is None
    assert restored.switch_category is None


# --------------------------------------------------------------------------- #
# Composition with the local view
# --------------------------------------------------------------------------- #


def test_local_view_composes_over_episode_store(store):
    """
    LocalViewArray should wrap EpisodeWindowArray directly.

    Both are lazy ndarray-surface views, so the per-sensor view of an episode
    store costs no extra machinery: the local view's index arithmetic runs on
    top of the episode store's, and nothing is materialized at either level.
    """
    from gridwaveforms.windows.local_view import LocalViewArray

    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    windows = EpisodeWindowArray(store, grid)

    cpl = 6
    n_locals = F // cpl
    local = LocalViewArray(windows, n_locals=n_locals, channels_per_local=cpl)

    assert local.shape == (len(windows) * n_locals, 10, cpl)
    assert local.base is windows

    # The mapping contract must still hold through both layers.
    for gw in range(min(len(windows), 4)):
        for li in range(n_locals):
            for ch in range(cpl):
                np.testing.assert_array_equal(
                    local[gw * n_locals + li, :, ch],
                    windows[gw][:, li * cpl + ch],
                )


def test_local_view_over_episode_store_stays_lazy(store):
    from gridwaveforms.windows.local_view import LocalViewArray

    windows = EpisodeWindowArray(store, GridParams(10, 5, 0))
    local = LocalViewArray(windows, n_locals=F // 6, channels_per_local=6)
    with pytest.raises(RuntimeError, match="Refusing to implicitly materialize"):
        np.asarray(local)


# --------------------------------------------------------------------------- #
# Label cache
# --------------------------------------------------------------------------- #


def test_derived_labels_path_varies_with_W_and_S(tmp_path):
    """
    The store is (W, S)-independent but its derived labels are not, so the cache
    filename must carry them or one config would serve another's labels.
    """
    from gridwaveforms.windows.episode_store import derived_labels_path

    cfg_a = _config(0.05, 0.005)
    cfg_b = _config(0.02, 0.005)
    for c in (cfg_a, cfg_b):
        c.dataset.windows_directory = str(tmp_path)
        c.dataset.raw_foldername = "T"

    assert derived_labels_path(cfg_a) != derived_labels_path(cfg_b)
    assert "W0p050_S0p005" in derived_labels_path(cfg_a)


def _fake_store_for_cache(tmp_path, n_windows: int = 3):
    class FakeStore:
        # _label_cache_key stats these, so the fake must carry them.
        signal_path = str(tmp_path / "T" / "absent.raw")
        episodes_path = str(tmp_path / "T" / "absent_episodes.parquet")

        def window_index(self, grid):
            return pd.DataFrame({"start": list(range(n_windows))})

    return FakeStore()


def test_label_cache_hit_when_key_and_row_count_agree(tmp_path, monkeypatch):
    from gridwaveforms.windows import episode_store as es

    cfg = _config(0.05, 0.005)
    cfg.dataset.windows_directory = str(tmp_path)
    cfg.dataset.raw_foldername = "T"
    (tmp_path / "T").mkdir(parents=True, exist_ok=True)

    store = _fake_store_for_cache(tmp_path)
    grid = GridParams(10, 5, 0)
    path = Path(es.derived_labels_path(cfg))

    pd.DataFrame({"status": ["clean"] * 3}).to_parquet(path, index=False)
    path.with_suffix(path.suffix + ".key").write_text(
        es._label_cache_key(store, grid, cfg), encoding="utf-8"
    )

    def boom(*a, **k):  # must not be called
        raise AssertionError("derive_window_labels should not run on a cache hit")

    monkeypatch.setattr(es, "derive_window_labels", boom)
    assert len(es.load_or_derive_window_labels(store, grid, cfg)) == 3


def test_label_cache_ignored_when_row_count_disagrees(tmp_path, monkeypatch):
    """
    Belt and braces: even with a matching content key, a row count that
    disagrees with the grid must force re-derivation.
    """
    from gridwaveforms.windows import episode_store as es

    cfg = _config(0.05, 0.005)
    cfg.dataset.windows_directory = str(tmp_path)
    cfg.dataset.raw_foldername = "T"
    (tmp_path / "T").mkdir(parents=True, exist_ok=True)

    store = _fake_store_for_cache(tmp_path)
    grid = GridParams(10, 5, 0)
    path = Path(es.derived_labels_path(cfg))

    # Correct key, WRONG row count.
    pd.DataFrame({"status": ["clean"]}).to_parquet(path, index=False)
    path.with_suffix(path.suffix + ".key").write_text(
        es._label_cache_key(store, grid, cfg), encoding="utf-8"
    )

    calls = {"n": 0}

    def fake_derive(store_, grid_, config_):
        calls["n"] += 1
        return pd.DataFrame({"status": ["clean"] * 3})

    monkeypatch.setattr(es, "derive_window_labels", fake_derive)
    out = es.load_or_derive_window_labels(store, grid, cfg)
    assert calls["n"] == 1
    assert len(out) == 3


def test_label_cache_ignored_when_key_is_stale(tmp_path, monkeypatch):
    """A cache whose content key no longer matches must not be trusted."""
    from gridwaveforms.windows import episode_store as es

    cfg = _config(0.05, 0.005)
    cfg.dataset.windows_directory = str(tmp_path)
    cfg.dataset.raw_foldername = "T"
    (tmp_path / "T").mkdir(parents=True, exist_ok=True)

    store = _fake_store_for_cache(tmp_path)
    grid = GridParams(10, 5, 0)
    path = Path(es.derived_labels_path(cfg))

    # Right row count, stale key -- the case a row-count check cannot see.
    pd.DataFrame({"status": ["clean"] * 3}).to_parquet(path, index=False)
    path.with_suffix(path.suffix + ".key").write_text("stale", encoding="utf-8")

    calls = {"n": 0}

    def fake_derive(store_, grid_, config_):
        calls["n"] += 1
        return pd.DataFrame({"status": ["fault_start"] * 3})

    monkeypatch.setattr(es, "derive_window_labels", fake_derive)
    out = es.load_or_derive_window_labels(store, grid, cfg)
    assert calls["n"] == 1
    assert list(out["status"]) == ["fault_start"] * 3


def test_episode_store_exists(tmp_path, store):
    from gridwaveforms.windows.episode_store import episode_store_exists

    cfg = _config(0.05, 0.005)
    cfg.dataset.windows_directory = str(tmp_path / "nothing")
    cfg.dataset.raw_foldername = "T"
    assert episode_store_exists(cfg) is False

    from gridwaveforms.windows.episode_store import episode_store_paths

    (tmp_path / "nothing" / "T").mkdir(parents=True)
    for path in episode_store_paths(cfg):
        open(path, "wb").close()
    assert episode_store_exists(cfg) is False  # no metadata: interrupted store


# --------------------------------------------------------------------------- #
# Guards added after review
# --------------------------------------------------------------------------- #


def test_writer_rejects_reserved_label_keys(tmp_path):
    """
    `**labels` wins on collision, so a label named 'length' would overwrite the
    episode byte length and corrupt every offset derived from it.
    """
    from gridwaveforms.windows.episode_store import RESERVED_EPISODE_FIELDS

    assert "length" in RESERVED_EPISODE_FIELDS
    with pytest.raises(ValueError, match="collide with the store"):
        write_episode_store(
            signal_path=tmp_path / "a.raw",
            time_path=tmp_path / "a_time.raw",
            episodes_path=tmp_path / "a.parquet",
            episodes=[
                (
                    np.zeros((5, F), np.float32),
                    np.zeros(5),
                    {"sample_id": 0, "length": 999},
                )
            ],
            feature_names=FEATURE_NAMES,
        )


def test_window_array_full_slice_is_guarded(store):
    from gridwaveforms.windows import local_view as lv

    arr = EpisodeWindowArray(store, GridParams(10, 5, 0))
    original = lv.MAX_BATCH_GIB
    lv.MAX_BATCH_GIB = 1e-9
    try:
        with pytest.raises(MemoryError, match="batch guard"):
            _ = arr[:]
    finally:
        lv.MAX_BATCH_GIB = original


def test_store_rejects_mismatched_sampling_frequency(tmp_path):
    """
    Window duration comes from the config, not the store, so a frequency
    mismatch yields wrong-duration windows with plausible shapes.
    """
    episodes = [
        (
            np.zeros((40, F), np.float32),
            np.arange(40, dtype=np.float64) / FS,
            {"sample_id": 0},
        )
    ]
    sig_p = tmp_path / "E_t.raw"
    write_episode_store(
        signal_path=sig_p,
        time_path=tmp_path / "E_t_time.raw",
        episodes_path=tmp_path / "E_t_episodes.parquet",
        episodes=episodes,
        feature_names=FEATURE_NAMES,
        extra={"topology": "test_topo", "sampling_frequency": 6400,
               "period_of_interest": 0.080},
    )
    st = EpisodeStore(
        sig_p, tmp_path / "E_t_time.raw", tmp_path / "E_t_episodes.parquet"
    )

    cfg = _config(0.05, 0.005)  # sampling_frequency = 9600
    with pytest.raises(ValueError, match="sampling_frequency"):
        st.validate_against_config(cfg)

    cfg.dataset.sampling_frequency = 6400
    st.validate_against_config(cfg)  # must not raise


def test_window_index_is_memoized(store):
    grid = GridParams(window_size=10, step_length=5, offset_samples=0)
    first = store.window_index(grid)
    second = store.window_index(grid)
    assert first is second


def test_label_cache_key_changes_with_store_and_config(tmp_path, store):
    from gridwaveforms.windows.episode_store import _label_cache_key

    cfg = _config(0.05, 0.005)
    grid = GridParams(10, 5, 0)
    base = _label_cache_key(store, grid, cfg)

    cfg2 = _config(0.05, 0.005)
    cfg2.dataset.sampling_frequency = 6400
    assert _label_cache_key(store, grid, cfg2) != base

    assert _label_cache_key(store, GridParams(10, 5, 1), cfg) != base


def test_label_cache_key_changes_with_the_labelling_version(store, monkeypatch):
    # A labeller fix changes the labels of an unchanged store; only the version shows it.
    from gridwaveforms.windows import episode_store as es

    cfg = _config(0.05, 0.005)
    grid = GridParams(10, 5, 0)
    base = es._label_cache_key(store, grid, cfg)
    monkeypatch.setattr(es, "WINDOWING_VERSION", es.WINDOWING_VERSION + 1)
    assert es._label_cache_key(store, grid, cfg) != base


def test_label_cache_key_sees_a_same_second_rebuild(store):
    # Same size, mtime moved by less than a second: a whole-second mtime missed this.
    import os

    from gridwaveforms.windows.episode_store import _label_cache_key

    cfg = _config(0.05, 0.005)
    grid = GridParams(10, 5, 0)
    base = _label_cache_key(store, grid, cfg)
    st = os.stat(store.signal_path)
    os.utime(store.signal_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000))
    assert _label_cache_key(store, grid, cfg) != base


# --------------------------------------------------------------------------- #
# Concurrent writers (the parallel W=0.02 / W=0.05 windowing jobs)
# --------------------------------------------------------------------------- #


def test_writer_temp_names_are_per_process(tmp_path):
    """
    Two writers aimed at the SAME store must not share temp filenames.

    A dataset normally gets two windowing jobs (W=0.02 and W=0.05) submitted in
    parallel, and the store is (W, S)-independent -- so both target one store.
    With a shared ".tmp" name they would write into the same files at the same
    time and corrupt each other.
    """
    from gridwaveforms.windows.episode_store import EpisodeStoreWriter

    paths = dict(
        signal_path=tmp_path / "E.raw",
        time_path=tmp_path / "E_time.raw",
        episodes_path=tmp_path / "E_episodes.parquet",
        feature_names=FEATURE_NAMES,
    )
    import os

    # Reopen sequentially. Windows cannot unlink a file held by a second
    # writer with the same PID. Distinct PIDs are exercised in the next test.
    def suffix():
        writer = EpisodeStoreWriter(**paths)
        try:
            return writer._tmp
        finally:
            writer.abort()

    first = suffix()
    assert first != ".tmp"
    assert str(os.getpid()) in first
    assert first == suffix()


def test_two_writers_to_same_target_both_commit(tmp_path, monkeypatch):
    """
    Simulate the parallel jobs: distinct temp suffixes, sequential commits, and
    the final store must be valid rather than a mix of the two.
    """
    from gridwaveforms.windows import episode_store as es

    sig_p = tmp_path / "E.raw"
    time_p = tmp_path / "E_time.raw"
    ep_p = tmp_path / "E_episodes.parquet"

    def make(fake_pid: int):
        # Patch getpid BEFORE constructing, so _tmp is right from the start.
        # Reassigning _tmp afterwards would orphan the temps the constructor
        # already opened -- which is exactly how this test first failed.
        monkeypatch.setattr(es.os, "getpid", lambda: fake_pid)
        return es.EpisodeStoreWriter(
            signal_path=sig_p,
            time_path=time_p,
            episodes_path=ep_p,
            feature_names=FEATURE_NAMES,
        )

    a, b = make(111111), make(222222)
    assert a._tmp != b._tmp
    for w in (a, b):
        sig = np.arange(20 * F, dtype=np.float32).reshape(20, F)
        w.add(sig, np.arange(20, dtype=np.float64) / FS, {"sample_id": 0})

    a.close()
    b.close()  # last writer wins, atomically

    store = es.EpisodeStore(sig_p, time_p, ep_p)
    assert len(store) == 1
    assert store.n_samples == 20
    np.testing.assert_array_equal(
        store.episode_signal(0)[0], np.arange(F, dtype=np.float32)
    )
    # No temp files left behind by either writer.
    assert not list(tmp_path.glob("*.tmp.*"))
