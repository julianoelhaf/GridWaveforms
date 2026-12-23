"""Coverage tests for gridwaveforms.windows.global_loader.GlobalWindowLoader.

A tiny window set (X raw memmap + meta.json + y parquet) is written to the location that
generate_paths() resolves for the config. Window length L is derived from W * fs
(20 ms at 6.4 kHz = 128 samples), never from a fixed rate.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.windows.global_loader import GlobalWindowLoader
from gridwaveforms.windows_helper import generate_paths

FEATURES = [f"Bus_1_Line_1-2A_{q}_L{p}_{u}" for q, u in (("Isec", "A"), ("Usec", "V")) for p in (1, 2, 3)]


def _cfg(tmp_path, *, fs=6400, W=0.02):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology="hv_double_line_90kv",
            sampling_frequency=fs,
            windows_directory=str(tmp_path / "win"),
            raw_foldername="PROTECT90",
            dataset_directory=str(tmp_path),
        ),
        window_extraction=SimpleNamespace(window_length=W, step_length_seconds=0.005, windows_local_dir="w"),
    )


def _write_set(cfg, *, n=3, L=128, features=FEATURES, n_y=None, groups=True):
    x_path, y_path = generate_paths(cfg)
    F = len(features)
    X = np.arange(n * L * F, dtype=np.float32).reshape(n, L, F)
    X.tofile(x_path)
    save_feature_metadata(
        x_path, shape=(n, L, F), dtype="float32", feature_names=features,
        feature_groups={"currents": [0, 1, 2], "voltages": [3, 4, 5]} if groups else None,
    )
    pd.DataFrame({"sample_id": np.arange(n if n_y is None else n_y)}).to_parquet(y_path)
    return X, x_path, y_path


def test_load_returns_memmap_labels_and_meta(tmp_path):
    cfg = _cfg(tmp_path)
    X_ref, _, _ = _write_set(cfg)
    X, y, meta = GlobalWindowLoader(cfg).load()
    assert isinstance(X, np.memmap)
    assert X.shape == (3, 128, 6)
    assert np.array_equal(np.asarray(X), X_ref)
    assert list(y["sample_id"]) == [0, 1, 2]
    assert meta["feature_names"] == FEATURES
    assert meta["feature_groups"] == {"currents": [0, 1, 2], "voltages": [3, 4, 5]}
    # channel descriptor is current-first; the loader passes it through untouched
    assert [c["quantity"] for c in meta["feature_meta"]["channels"]] == ["I"] * 3 + ["V"] * 3


def test_load_without_feature_groups(tmp_path):
    cfg = _cfg(tmp_path)
    _write_set(cfg, groups=False)
    _, _, meta = GlobalWindowLoader(cfg).load()
    assert meta["feature_groups"] == {}


def test_window_length_from_sampling_rate(tmp_path):
    assert GlobalWindowLoader(_cfg(tmp_path, fs=6400, W=0.02))._compute_window_length() == 128
    assert GlobalWindowLoader(_cfg(tmp_path, fs=9600, W=0.02))._compute_window_length() == 192
    with pytest.raises(ValueError, match="Computed window length L=0"):
        GlobalWindowLoader(_cfg(tmp_path, fs=6400, W=1e-5))._compute_window_length()


def test_load_wrong_rate_in_config_is_detected(tmp_path):
    """X written with 6.4 kHz geometry (L=128) but config says 20 kHz (L=400): the file size is
    not a multiple of N*400*4 bytes, so opening must fail rather than silently reshape."""
    _write_set(_cfg(tmp_path, fs=6400))
    with pytest.raises(RuntimeError, match="Failed to open raw memmap"):
        GlobalWindowLoader(_cfg(tmp_path, fs=20000)).load()


def test_load_zero_rows_raises(tmp_path):
    cfg = _cfg(tmp_path)
    _write_set(cfg, n_y=0)
    with pytest.raises(ValueError, match="zero rows"):
        GlobalWindowLoader(cfg).load()


def test_load_missing_x_raises(tmp_path):
    cfg = _cfg(tmp_path)
    _, x_path, _ = _write_set(cfg)
    import os

    os.remove(x_path)
    with pytest.raises(FileNotFoundError, match="Raw memmap file not found"):
        GlobalWindowLoader(cfg).load()


def test_load_missing_labels_raises(tmp_path):
    cfg = _cfg(tmp_path)
    _, _, y_path = _write_set(cfg)
    import os

    os.remove(y_path)
    with pytest.raises(Exception):
        GlobalWindowLoader(cfg).load()


def test_load_feature_name_count_mismatch_raises(tmp_path):
    """y has half the rows of X -> inferred F doubles (12) and no longer matches 6 names."""
    cfg = _cfg(tmp_path)
    _write_set(cfg, n=4, n_y=2)
    with pytest.raises(ValueError, match=r"F=12, len\(feature_names\)=6"):
        GlobalWindowLoader(cfg).load()


def test_load_rejects_non_3d_x(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_set(cfg)
    loader = GlobalWindowLoader(cfg)
    monkeypatch.setattr(loader, "_load_X", lambda *_a, **_k: np.zeros((3, 128)))
    with pytest.raises(ValueError, match="Expected X with 3 dims"):
        loader.load()


def test_load_rejects_row_count_mismatch(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_set(cfg)
    loader = GlobalWindowLoader(cfg)
    monkeypatch.setattr(loader, "_load_X", lambda *_a, **_k: np.zeros((2, 128, 6), dtype=np.float32))
    with pytest.raises(ValueError, match=r"Number of samples in X \(2\) and y \(3\)"):
        loader.load()


@pytest.mark.parametrize("field, stored", [
    ("window_length", 0.0201), ("step_length_seconds", 0.0025), ("period_of_interest", 0.08),
    ("sampling_frequency", 6401),
])
def test_load_rejects_a_set_recorded_with_other_settings(tmp_path, field, stored):
    from gridwaveforms.windows.manifest import get_manifest_paths, write_manifest_atomic

    cfg = _cfg(tmp_path)
    cfg.window_extraction.period_of_interest = 0.04
    _, x_path, _ = _write_set(cfg)
    fingerprint = {"window_length": 0.02, "step_length_seconds": 0.005, "period_of_interest": None}
    manifest_path, _ = get_manifest_paths(x_path)
    write_manifest_atomic(manifest_path, {"config_fingerprint": fingerprint})
    GlobalWindowLoader(cfg).load()  # an unrecorded setting is not checked

    write_manifest_atomic(manifest_path, {"config_fingerprint": {**fingerprint, field: stored}})
    with pytest.raises(ValueError, match=field):
        GlobalWindowLoader(cfg).load()
