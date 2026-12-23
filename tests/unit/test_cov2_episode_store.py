"""Edge-case tests for the episode-contiguous store (``gridwaveforms.windows.episode_store``).

Complements ``test_episode_store.py`` (grid parity, round-trip, label cache) with the
refusal paths a damaged or mismatched store must hit, the writer's invariants (no
half-written store survives a failure) and the less common indexing forms of the lazy
window view. All stores are tiny and written to ``tmp_path``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.windows import episode_store as es
from gridwaveforms.windows.episode_store import (
    EpisodeStore,
    EpisodeStoreWriter,
    EpisodeWindowArray,
    GridParams,
    compute_grid_params,
    write_episode_store,
)

FS = 1000
FEATURE_NAMES = [
    f"End{end}_{qty}_L{phase}_{unit}"
    for end in ("A", "B")
    for qty, unit in (("Isec", "A"), ("Usec", "V"))
    for phase in (1, 2, 3)
]
F = len(FEATURE_NAMES)
LENGTHS = (20, 25, 30)


def _paths(root: Path, stem: str = "E_t"):
    return dict(
        signal_path=root / f"{stem}.raw",
        time_path=root / f"{stem}_time.raw",
        episodes_path=root / f"{stem}_episodes.parquet",
    )


def _episodes(lengths=LENGTHS):
    out = []
    for e, n in enumerate(lengths):
        sig = np.arange(n * F, dtype=np.float32).reshape(n, F) + 1000 * e
        tim = np.arange(n, dtype=np.float64) / FS + 10 * e
        out.append((sig, tim, {"sample_id": e}))
    return out


def _write(root: Path, lengths=LENGTHS, extra=None, stem="E_t") -> EpisodeStore:
    p = _paths(root, stem)
    write_episode_store(**p, episodes=_episodes(lengths), feature_names=FEATURE_NAMES, extra=extra)
    return EpisodeStore(p["signal_path"], p["time_path"], p["episodes_path"])


def _config(root: Path, *, topology="test_topo", fs=FS, poi=0.08) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology=topology,
            sampling_frequency=fs,
            windows_directory=str(root / "windows"),
            raw_foldername="T",
            dataset_directory=str(root),
        ),
        window_extraction=SimpleNamespace(
            window_length=0.01,
            step_length_seconds=0.005,
            period_of_interest=poi,
            windows_local_dir="w",
        ),
    )


def _leftovers(root: Path):
    # the lock file may stay behind, depending on the platform
    return sorted(p.name for p in root.iterdir() if p.suffix != ".lock")


# --------------------------------------------------------------------------- #
# Grid parameter validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            dict(sampling_frequency=0, window_length_seconds=0.01, step_length_seconds=0.005),
            "sampling_frequency",
        ),
        (
            dict(sampling_frequency=-FS, window_length_seconds=0.01, step_length_seconds=0.005),
            "sampling_frequency",
        ),
        # positive durations that round to zero samples
        (
            dict(sampling_frequency=FS, window_length_seconds=0.0004, step_length_seconds=0.0004),
            "window_size must be at least 1 sample",
        ),
        (
            dict(sampling_frequency=FS, window_length_seconds=0.01, step_length_seconds=0.0004),
            "step_length must be at least 1 sample",
        ),
    ],
)
def test_grid_params_reject_degenerate_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_grid_params(**kwargs)


def test_grid_params_from_config(tmp_path):
    cfg = _config(tmp_path)
    # W=10 ms, S=5 ms (the default stride) at 1 kHz -> 10 / 5 samples, no phase shift
    assert es.grid_params_from_config(cfg) == GridParams(10, 5, 0)
    cfg.window_extraction.step_length_seconds = 0.004  # non-default -> shift by step // 2
    assert es.grid_params_from_config(cfg) == GridParams(10, 4, 2)


# --------------------------------------------------------------------------- #
# Opening a store: every refusal path
# --------------------------------------------------------------------------- #


def test_store_refuses_empty_episode_table(tmp_path):
    store = _write(tmp_path)
    pd.DataFrame(columns=["episode_index", "offset", "length", "t_first"]).to_parquet(
        store.episodes_path, index=False
    )
    p = _paths(tmp_path)
    with pytest.raises(ValueError, match="Episode table is empty"):
        EpisodeStore(p["signal_path"], p["time_path"], p["episodes_path"])


def test_store_refuses_missing_feature_metadata(tmp_path):
    _write(tmp_path)
    p = _paths(tmp_path)
    os.remove(str(p["signal_path"]) + ".meta.json")
    with pytest.raises(FileNotFoundError, match="Feature metadata missing"):
        EpisodeStore(p["signal_path"], p["time_path"], p["episodes_path"])


def test_store_refuses_table_that_disagrees_with_signal_shape(tmp_path):
    _write(tmp_path)
    p = _paths(tmp_path)
    meta_path = Path(str(p["signal_path"]) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["shape"] = [sum(LENGTHS) - 1, F]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=f"covers {sum(LENGTHS)} samples but signal declares"):
        EpisodeStore(p["signal_path"], p["time_path"], p["episodes_path"])


def test_validate_against_config_checks_recorded_values_only(tmp_path):
    store = _write(tmp_path, extra={"topology": "test_topo", "period_of_interest": 0.08})
    cfg = _config(tmp_path)
    store.validate_against_config(cfg)  # sampling_frequency not recorded -> not checked

    cfg.window_extraction.period_of_interest = 0.08 + 1e-12  # float noise is tolerated
    store.validate_against_config(cfg)

    cfg.dataset.topology = None  # unknown on the config side -> skipped
    store.validate_against_config(cfg)

    with pytest.raises(ValueError, match="topology='test_topo'"):
        store.validate_against_config(_config(tmp_path, topology="other_topo"))
    with pytest.raises(ValueError, match="period_of_interest"):
        store.validate_against_config(_config(tmp_path, poi=0.0804))


def test_from_config_opens_and_validates(tmp_path):
    cfg = _config(tmp_path)
    sig, tim, eps = es.episode_store_paths(cfg)
    extra = {"topology": "test_topo", "sampling_frequency": FS, "period_of_interest": 0.08}
    write_episode_store(
        signal_path=sig,
        time_path=tim,
        episodes_path=eps,
        episodes=_episodes(),
        feature_names=FEATURE_NAMES,
        extra=extra,
    )
    store = EpisodeStore.from_config(cfg)
    assert len(store) == 3
    assert store.store_extra["format"] == "episode_store"
    assert store.store_extra["n_episodes"] == 3

    with pytest.raises(ValueError, match="sampling_frequency"):
        EpisodeStore.from_config(_config(tmp_path, fs=2 * FS))


def test_iter_episode_labels_yields_every_row_in_order(tmp_path):
    store = _write(tmp_path)
    rows = list(store.iter_episode_labels())
    assert [i for i, _ in rows] == [0, 1, 2]
    assert [int(r["sample_id"]) for _, r in rows] == [0, 1, 2]
    assert [int(r["length"]) for _, r in rows] == list(LENGTHS)
    assert [float(r["t_first"]) for _, r in rows] == [0.0, 10.0, 20.0]


def test_grid_longer_than_every_episode_yields_nothing(tmp_path):
    store = _write(tmp_path)
    grid = GridParams(window_size=max(LENGTHS) + 1, step_length=1, offset_samples=0)
    index = store.window_index(grid)
    assert index.empty
    assert list(index.columns) == ["episode_index", "start", "window_start_time"]
    assert index["start"].dtype == np.int64
    assert index["window_start_time"].dtype == np.float64
    assert store.window_index(grid) is index  # memoized like the non-empty case
    assert store.redundancy_vs_materialized(grid) is None
    assert es.derive_window_labels(store, grid, _config(tmp_path)).empty
    assert EpisodeWindowArray(store, grid).shape == (0, max(LENGTHS) + 1, F)


def test_short_episodes_are_skipped_not_truncated(tmp_path):
    store = _write(tmp_path, lengths=(5, 20))
    index = store.window_index(GridParams(10, 5, 0))
    # only the second episode (offset 5) is long enough: starts 0, 5, 10 within it
    assert index["episode_index"].tolist() == [1, 1, 1]
    assert index["start"].tolist() == [5, 10, 15]
    np.testing.assert_allclose(index["window_start_time"], 10 + np.array([0, 5, 10]) / FS)


# --------------------------------------------------------------------------- #
# Lazy window view
# --------------------------------------------------------------------------- #


@pytest.fixture
def arr(tmp_path):
    return EpisodeWindowArray(_write(tmp_path), GridParams(10, 5, 0))


def test_window_view_surface(arr):
    # episodes of 20/25/30 samples -> 3/4/5 windows of 10 samples
    assert arr.shape == (12, 10, F)
    assert arr.ndim == 3 and len(arr) == 12
    assert arr.dtype == np.float32
    assert arr.size == 12 * 10 * F and arr.nbytes == arr.size * 4
    np.testing.assert_array_equal(arr.starts[:4], [0, 5, 10, 20])
    assert repr(arr) == (
        f"EpisodeWindowArray(shape=(12, 10, {F}), dtype=float32, lazy=True, "
        f"backing={sum(LENGTHS)} samples)"
    )


def test_window_view_row_forms_agree(arr):
    full = arr[np.arange(len(arr))]
    np.testing.assert_array_equal(arr[-1], full[-1])
    np.testing.assert_array_equal(arr[np.int64(3)], full[3])
    np.testing.assert_array_equal(arr[2, 4], full[2, 4])
    np.testing.assert_array_equal(arr[1, :, 0], full[1, :, 0])
    np.testing.assert_array_equal(arr[[4, 0], 2:5, 1:3], full[[4, 0], 2:5, 1:3])
    mask = np.zeros(len(arr), dtype=bool)
    mask[[1, 7]] = True
    np.testing.assert_array_equal(arr[mask], full[[1, 7]])
    np.testing.assert_array_equal(arr[::5], full[::5])
    # window 3 is the first window of episode 1, whose first value is 1000
    assert arr[3][0, 0] == 1000.0


@pytest.mark.parametrize(
    "key, exc, match",
    [
        (12, IndexError, "out of bounds"),
        (-13, IndexError, "out of bounds"),
        ((0, 0, 0, 0), IndexError, "too many indices"),
        (np.zeros(3, dtype=bool), IndexError, "boolean index shape"),
        (np.zeros((2, 2), dtype=np.int64), IndexError, "only 1-D integer indexing"),
    ],
)
def test_window_view_rejects_bad_keys(arr, key, exc, match):
    with pytest.raises(exc, match=match):
        _ = arr[key]


# --------------------------------------------------------------------------- #
# Writer invariants
# --------------------------------------------------------------------------- #


def _writer(root: Path, **kw) -> EpisodeStoreWriter:
    return EpisodeStoreWriter(**_paths(root), feature_names=FEATURE_NAMES, **kw)


def test_writer_counts_and_skips_zero_length_episodes(tmp_path, caplog):
    w = _writer(tmp_path)
    w.add(np.ones((7, F), np.float32), np.arange(7.0), {"sample_id": 0})
    with caplog.at_level(logging.WARNING, logger=es.logger.name):
        w.add(np.ones((0, F), np.float32), np.arange(0.0), {"sample_id": 1})
    w.add(np.ones((3, F), np.float32), np.arange(3.0), {"sample_id": 2})
    assert "Skipping zero-length episode" in caplog.text
    assert (w.n_episodes, w.n_samples) == (2, 10)
    assert w.close() == {"n_episodes": 2, "n_samples": 10, "n_features": F}

    p = _paths(tmp_path)
    store = EpisodeStore(p["signal_path"], p["time_path"], p["episodes_path"])
    assert store.episodes["sample_id"].tolist() == [0, 2]
    assert store.episodes["offset"].tolist() == [0, 7]


@pytest.mark.parametrize(
    "first, second, match",
    [
        (np.ones(F, np.float32), None, r"Expected \(T, F\) signal"),
        (np.ones((4, F - 1), np.float32), None, "does not match F="),
        (
            np.ones((4, F), np.float32),
            np.ones((4, F + 6), np.float32),
            "Inconsistent feature count",
        ),
    ],
)
def test_writer_rejects_malformed_episodes(tmp_path, first, second, match):
    w = _writer(tmp_path)
    try:
        with pytest.raises(ValueError, match=match):
            w.add(first, np.arange(float(first.shape[0])), {})
            w.add(second, np.arange(float(second.shape[0])), {})
    finally:
        w.abort()
    assert _leftovers(tmp_path) == []


def test_writer_is_single_use(tmp_path):
    w = _writer(tmp_path)
    w.add(np.ones((4, F), np.float32), np.arange(4.0), {})
    w.close()
    with pytest.raises(RuntimeError, match="Writer is closed"):
        w.add(np.ones((4, F), np.float32), np.arange(4.0), {})
    with pytest.raises(RuntimeError, match="already closed"):
        w.close()
    w.abort()  # harmless after a successful close: the committed store stays
    assert len(_leftovers(tmp_path)) == 4


def test_closing_an_empty_writer_leaves_nothing(tmp_path):
    w = _writer(tmp_path)
    with pytest.raises(ValueError, match="No episodes were written"):
        w.close()
    assert _leftovers(tmp_path) == []


def test_failure_while_finalizing_leaves_no_store(tmp_path, monkeypatch):
    import gridwaveforms.io.feature_meta as fm

    def disk_full(**kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(fm, "save_feature_metadata", disk_full)
    w = _writer(tmp_path)
    w.add(np.ones((4, F), np.float32), np.arange(4.0), {})
    with pytest.raises(OSError, match="No space left"):
        w.close()
    # neither the bulk files nor any temporary survive: nothing looks complete
    assert _leftovers(tmp_path) == []
    assert not es.episode_store_exists(_config(tmp_path))


def test_write_episode_store_requires_episodes(tmp_path):
    with pytest.raises(ValueError, match="No episodes to write"):
        write_episode_store(**_paths(tmp_path), episodes=[], feature_names=FEATURE_NAMES)


def test_write_episode_store_aborts_on_a_bad_episode(tmp_path):
    good, bad = _episodes((10, 10))
    bad = (bad[0], bad[1], {"length": 99})  # reserved field
    with pytest.raises(ValueError, match="collide"):
        write_episode_store(**_paths(tmp_path), episodes=[good, bad], feature_names=FEATURE_NAMES)
    assert _leftovers(tmp_path) == []


# --------------------------------------------------------------------------- #
# Label cache: an unreadable key is never trusted
# --------------------------------------------------------------------------- #


def test_unreadable_cache_key_forces_rederivation(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    (tmp_path / "windows" / "T").mkdir(parents=True)
    path = Path(es.derived_labels_path(cfg))
    key_path = path.with_suffix(path.suffix + ".key")

    class FakeStore:
        signal_path = str(tmp_path / "absent.raw")
        episodes_path = str(tmp_path / "absent_episodes.parquet")

        def window_index(self, grid):
            return pd.DataFrame({"start": [0, 1]})

    pd.DataFrame({"status": ["stale", "stale"]}).to_parquet(path, index=False)
    key_path.mkdir()  # reading it raises IsADirectoryError (an OSError)

    derived = pd.DataFrame({"status": ["clean", "in_fault"]})
    monkeypatch.setattr(es, "derive_window_labels", lambda *a, **k: derived)
    out = es.load_or_derive_window_labels(FakeStore(), GridParams(2, 1, 0), cfg)
    assert out["status"].tolist() == ["clean", "in_fault"]


@pytest.mark.parametrize("failing, opens", [("signal_path", True), ("time_path", False), ("episodes_path", False)])
def test_interrupted_rebuild_never_mixes_old_and_new(tmp_path, monkeypatch, failing, opens):
    first = _write(tmp_path)
    old_meta = first.meta
    del first
    paths = _paths(tmp_path)
    real = os.replace

    def replace(src, dst):
        if str(dst) == str(paths[failing]):
            raise PermissionError("in use")
        return real(src, dst)

    writer = _writer(tmp_path, extra={"generation": 2})
    for signal, times, labels in _episodes():
        writer.add(signal, times, {**labels, "generation": 2})
    monkeypatch.setattr(es.os, "replace", replace)
    with pytest.raises(PermissionError):
        writer.close()
    monkeypatch.undo()

    arguments = (paths["signal_path"], paths["time_path"], paths["episodes_path"])
    if opens:  # nothing was replaced: the old store is intact
        store = EpisodeStore(*arguments)
        assert store.meta == old_meta and "generation" not in store.episodes
    else:
        with pytest.raises(FileNotFoundError, match="Feature metadata missing"):
            EpisodeStore(*arguments)


@pytest.mark.parametrize("other", ["reader", "exists", "writer"])
def test_others_wait_while_a_store_is_replaced(tmp_path, monkeypatch, other):
    cfg = _config(tmp_path)
    paths = dict(zip(("signal_path", "time_path", "episodes_path"), es.episode_store_paths(cfg)))

    def filled_writer(pid):
        monkeypatch.setattr(es.os, "getpid", lambda: pid)  # one temporary name per process
        writer = EpisodeStoreWriter(**paths, feature_names=FEATURE_NAMES)
        for episode in _episodes():
            writer.add(*episode)
        return writer

    filled_writer(1).close()
    first, second = filled_writer(2), filled_writer(3)
    action = {
        "reader": lambda: len(EpisodeStore(*paths.values())) == len(LENGTHS),
        "exists": lambda: es.episode_store_exists(cfg),
        "writer": lambda: second.close()["n_episodes"] == len(LENGTHS),
    }[other]

    halfway, go_on = threading.Event(), threading.Event()
    real = os.replace

    def replace(src, dst):
        if str(src).endswith("_time.raw.tmp.2"):
            halfway.set()
            assert go_on.wait(30)
        return real(src, dst)

    monkeypatch.setattr(es.os, "replace", replace)
    with ThreadPoolExecutor(2) as pool:
        writing = pool.submit(first.close)
        try:
            assert halfway.wait(30)
            waiting = pool.submit(action)
            with pytest.raises(FutureTimeout):
                waiting.result(timeout=0.5)
        finally:
            go_on.set()
        writing.result(30)
        assert waiting.result(30)
    second.abort()
    assert len(EpisodeStore(*paths.values())) == len(LENGTHS)
