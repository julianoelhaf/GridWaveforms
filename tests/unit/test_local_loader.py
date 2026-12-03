# tests/windows/test_local_loader.py
"""
Unit and integration tests for LocalViewWindowLoader.

Goals:
- Make the global→local reshape fully transparent and verified.
- Check consistency between feature_names, sensor_meta and X_global/X_local.
- Verify label expansion (global windows → per-(window, sensor) rows).
- Validate that failures on bad config/data are explicit and well-defined.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

import gridwaveforms.windows.local_loader as ll_module
from gridwaveforms.windows.local_loader import LocalViewWindowLoader
from gridwaveforms.windows.local_view import LocalViewArray


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_config() -> SimpleNamespace:
    """
    Minimal config object that behaves like MainConfig for the loaders.

    We intentionally use a SimpleNamespace instead of the full MainConfig to:
      - keep tests independent from Hydra/Pydantic wiring,
      - only expose attributes actually used by LocalViewWindowLoader
        (and by our mocked GlobalWindowLoader / generate_paths).
    """
    dataset = SimpleNamespace(
        topology="test_hv_double_line_90kv",
        dataset_directory="/tmp",
        loader_name=None,
        sampling_frequency=6400,
    )
    window_extraction = SimpleNamespace(
        window_length=0.02,
        step_length_seconds=0.005,
    )

    return SimpleNamespace(
        dataset=dataset,
        window_extraction=window_extraction,
    )


@pytest.fixture
def synthetic_global_data() -> Dict[str, object]:
    """
    Small synthetic global dataset with known dimensions and patterns.

    N = 2 global windows
    L = 4 time steps
    R = 2 local sensors
    C = 6 channels per sensor
    F = R * C = 12 features

    X_global is filled with a simple increasing pattern so that any
    misalignment shows up clearly.
    """
    N, L, R, C = 2, 4, 2, 6
    F = R * C

    X_global = np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)
    y_global = pd.DataFrame({"dummy_label": [0, 1]})

    feature_names: List[str] = [
        # sensor 0 → Bus_1_Line_01_02A
        "Bus_1_Line_01_02A_cur_L1_A",
        "Bus_1_Line_01_02A_cur_L2_A",
        "Bus_1_Line_01_02A_cur_L3_A",
        "Bus_1_Line_01_02A_vol_L1_V",
        "Bus_1_Line_01_02A_vol_L2_V",
        "Bus_1_Line_01_02A_vol_L3_V",
        # sensor 1 → Bus_2_Line_02_03A
        "Bus_2_Line_02_03A_cur_L1_A",
        "Bus_2_Line_02_03A_cur_L2_A",
        "Bus_2_Line_02_03A_cur_L3_A",
        "Bus_2_Line_02_03A_vol_L1_V",
        "Bus_2_Line_02_03A_vol_L2_V",
        "Bus_2_Line_02_03A_vol_L3_V",
    ]

    return {
        "N": N,
        "L": L,
        "R": R,
        "C": C,
        "F": F,
        "X_global": X_global,
        "y_global": y_global,
        "feature_names": feature_names,
    }


# ---------------------------------------------------------------------------
# Unit tests for internal helpers
# ---------------------------------------------------------------------------


def test_build_sensor_meta_from_feature_names_basic(
    minimal_config, synthetic_global_data
):
    """Basic parsing sanity for _build_sensor_meta_from_feature_names."""
    loader = LocalViewWindowLoader(minimal_config)
    feature_names = synthetic_global_data["feature_names"]

    sensor_meta = loader._build_sensor_meta_from_feature_names(
        feature_names=feature_names,
        channels_per_local=6,
    )

    # Expect exactly R=2 rows (2 sensors)
    assert sensor_meta.shape[0] == 2

    # Required columns present
    assert set(sensor_meta.columns) >= {
        "local_index",
        "sensor_name",
        "bus_name",
        "component_category",
        "component_id",
    }

    # Sensor 0
    row0 = sensor_meta.loc[sensor_meta["local_index"] == 0].iloc[0]
    assert row0["bus_name"] == "Bus_1"
    assert row0["component_category"] == "Line"
    assert row0["component_id"] == "01_02A"
    assert row0["sensor_name"] == "Bus_1_Line_01_02A"

    # Sensor 1
    row1 = sensor_meta.loc[sensor_meta["local_index"] == 1].iloc[0]
    assert row1["bus_name"] == "Bus_2"
    assert row1["component_id"] == "02_03A"
    assert row1["sensor_name"] == "Bus_2_Line_02_03A"


def test_build_sensor_meta_group_prefix_consistency(
    minimal_config, synthetic_global_data
):
    """
    Verify: for each local_index, the 6 feature names share a common
    prefix (sensor_name) and this matches sensor_meta.sensor_name.
    """
    loader = LocalViewWindowLoader(minimal_config)
    feature_names = synthetic_global_data["feature_names"]
    C = loader.CHANNELS_PER_LOCAL

    sensor_meta = loader._build_sensor_meta_from_feature_names(
        feature_names=feature_names,
        channels_per_local=C,
    )

    R = sensor_meta["local_index"].nunique()
    assert len(feature_names) == R * C

    for li in range(R):
        start = li * C
        group = feature_names[start : start + C]

        prefixes = {"_".join(name.split("_")[:-3]) for name in group}
        assert len(prefixes) == 1, f"Inconsistent prefix for local_index={li}"

        sensor_name_from_fn = prefixes.pop()
        sensor_name_from_meta = sensor_meta.loc[
            sensor_meta["local_index"] == li, "sensor_name"
        ].iloc[0]

        assert sensor_name_from_fn == sensor_name_from_meta


def test_build_sensor_meta_raises_on_length_mismatch(minimal_config):
    """
    If len(feature_names) is not divisible by channels_per_local,
    _build_sensor_meta_from_feature_names must raise.
    """
    loader = LocalViewWindowLoader(minimal_config)
    feature_names = [
        "Bus_1_Line_01_02A_cur_L1_A",
        "Bus_1_Line_01_02A_cur_L2_A",  # only 2 features → not multiple of 6
    ]

    with pytest.raises(ValueError, match="Number of feature names is not divisible"):
        loader._build_sensor_meta_from_feature_names(
            feature_names=feature_names,
            channels_per_local=6,
        )


def test_expand_labels_repeats_rows_and_merges_sensor_meta(minimal_config):
    """Check that _expand_labels does proper repetition and meta merge."""
    loader = LocalViewWindowLoader(minimal_config)

    # N = 3 global windows
    y_global = pd.DataFrame(
        {
            "some_label": [10, 20, 30],
            "other": ["a", "b", "c"],
        }
    )
    n_locals = 2

    sensor_meta = pd.DataFrame(
        {
            "local_index": [0, 1],
            "sensor_name": ["S0", "S1"],
        }
    )

    y_local = loader._expand_labels(
        y_global=y_global,
        n_locals=n_locals,
        sensor_meta=sensor_meta,
    )

    # Expect N * n_locals rows
    assert len(y_local) == 3 * 2

    # Each global window index appears exactly n_locals times
    counts = y_local["global_window_index"].value_counts().sort_index()
    assert (counts == n_locals).all()

    # local_index covers both sensors
    assert set(y_local["local_index"].unique()) == {0, 1}

    # Original labels repeated correctly
    first_rows = y_local[y_local["global_window_index"] == 0]
    assert len(first_rows) == n_locals
    assert (first_rows["some_label"] == 10).all()

    # sensor_name merged correctly
    assert set(y_local["sensor_name"].unique()) == {"S0", "S1"}


def test_expand_labels_raises_on_empty_y_global(minimal_config):
    """_expand_labels should fail clearly on empty y_global."""
    loader = LocalViewWindowLoader(minimal_config)
    y_global = pd.DataFrame(columns=["dummy"])
    sensor_meta = pd.DataFrame({"local_index": [0], "sensor_name": ["S0"]})

    with pytest.raises(ValueError, match="Global labels DataFrame is empty"):
        loader._expand_labels(
            y_global=y_global,
            n_locals=1,
            sensor_meta=sensor_meta,
        )


def test_expand_labels_raises_on_missing_local_index(minimal_config):
    """_expand_labels must fail if sensor_meta does not contain 'local_index'."""
    loader = LocalViewWindowLoader(minimal_config)
    y_global = pd.DataFrame({"dummy": [1, 2]})
    sensor_meta = pd.DataFrame({"sensor_name": ["S0", "S1"]})  # missing local_index

    with pytest.raises(ValueError, match="must contain a 'local_index' column"):
        loader._expand_labels(
            y_global=y_global,
            n_locals=2,
            sensor_meta=sensor_meta,
        )


# ---------------------------------------------------------------------------
# Integration tests for LocalViewWindowLoader.load
# (with all I/O mocked out)
# ---------------------------------------------------------------------------


def test_local_loader_load_shape_and_mapping(
    minimal_config,
    synthetic_global_data,
    monkeypatch,
):
    """
    Full-path test of LocalViewWindowLoader.load() with:
      - mocked GlobalWindowLoader
      - mocked generate_paths
      - mocked load_feature_metadata

    Verifies:
      - X_local shape and reshape invariants
      - explicit index mapping (gw, li, ch)
      - y_local expansion (R rows per global window)
      - returned meta["feature_names"] / meta["sensor_meta"]
    """
    cfg = minimal_config
    data = synthetic_global_data

    N = data["N"]
    L = data["L"]
    R = data["R"]
    C = data["C"]
    F = data["F"]
    X_global = data["X_global"]
    y_global = data["y_global"]
    feature_names = data["feature_names"]

    # 1) Mock GlobalWindowLoader to return synthetic data
    class DummyGlobalLoader:
        def __init__(self, cfg_ignored):
            pass

        def load(self) -> Tuple[np.ndarray, pd.DataFrame, dict]:
            # emulate (X, y, meta) signature
            return X_global, y_global, {"dummy_meta": True}

    monkeypatch.setattr(ll_module, "GlobalWindowLoader", DummyGlobalLoader)

    # 2) Mock generate_paths + load_feature_metadata
    def dummy_generate_paths(cfg_ignored):
        return "/tmp/dummy.raw", "/tmp/dummy.parquet"

    def dummy_load_feature_metadata(path_ignored):
        return {"feature_names": feature_names}

    monkeypatch.setattr(ll_module, "generate_paths", dummy_generate_paths)
    monkeypatch.setattr(ll_module, "load_feature_metadata", dummy_load_feature_metadata)

    # 3) Run loader
    loader = LocalViewWindowLoader(cfg)
    X_local, y_local, meta = loader.load()

    # --- Shapes ---
    assert X_local.shape == (N * R, L, C)
    assert len(y_local) == N * R

    # --- Reshape equivalence (global → local) ---
    X_local_expected = (
        X_global.reshape(N, L, R, C)
        .transpose(0, 2, 1, 3)  # (N, R, L, C) with axes (gw, li, t, ch)
        .reshape(N * R, L, C)
    )
    # The loader must hand back the lazy view rather than a copy. At test scale
    # a copy and a view are numerically identical, which is exactly why the old
    # full-materialization bug survived here -- so assert the type and backing
    # explicitly, not just the values.
    assert isinstance(X_local, LocalViewArray)
    assert X_local.base is X_global

    assert np.allclose(
        X_local.materialize(force=True), X_local_expected
    ), "X_local is not equal to the expected reshape(X_global)."

    # --- Explicit index mapping check (gw, li, ch) ---
    rng = np.random.default_rng(42)
    for _ in range(5):
        gw = int(rng.integers(0, N))
        li = int(rng.integers(0, R))
        for ch in range(C):
            g_idx = li * C + ch  # feature index in global view
            l_idx = gw * R + li  # row index in local view
            assert np.allclose(
                X_global[gw, :, g_idx],
                X_local[l_idx, :, ch],
            ), f"Mismatch at gw={gw}, li={li}, ch={ch}"

    # --- Label expansion correctness ---
    counts = y_local["global_window_index"].value_counts().sort_index()
    assert (counts == R).all()

    # --- Meta correctness ---
    assert "feature_names" in meta
    assert "sensor_meta" in meta
    assert meta["feature_names"] == feature_names
    assert isinstance(meta["sensor_meta"], pd.DataFrame)

    sensor_meta = meta["sensor_meta"]
    assert sensor_meta.shape[0] == R
    assert set(sensor_meta["local_index"].unique()) == set(range(R))


def test_local_loader_raises_on_feature_length_mismatch(
    minimal_config,
    synthetic_global_data,
    monkeypatch,
):
    """
    If len(feature_names) != F, LocalViewWindowLoader.load() must raise
    a clear ValueError.
    """
    cfg = minimal_config
    data = synthetic_global_data

    X_global = data["X_global"]
    y_global = data["y_global"]
    F = data["F"]

    # Provide fewer feature names than F
    bad_feature_names = ["Bus_1_Line_01_02A_cur_L1_A"] * (F - 1)

    class DummyGlobalLoader:
        def __init__(self, cfg_ignored):
            pass

        def load(self) -> Tuple[np.ndarray, pd.DataFrame, dict]:
            return X_global, y_global, {}

    monkeypatch.setattr(ll_module, "GlobalWindowLoader", DummyGlobalLoader)

    def dummy_generate_paths(cfg_ignored):
        return "/tmp/dummy.raw", "/tmp/dummy.parquet"

    def dummy_load_feature_metadata(path_ignored):
        return {"feature_names": bad_feature_names}

    monkeypatch.setattr(ll_module, "generate_paths", dummy_generate_paths)
    monkeypatch.setattr(ll_module, "load_feature_metadata", dummy_load_feature_metadata)

    loader = LocalViewWindowLoader(cfg)

    with pytest.raises(ValueError, match="Mismatch between feature dimension"):
        loader.load()


def test_local_loader_raises_when_F_not_divisible_by_channels(
    minimal_config,
    monkeypatch,
):
    """
    If F is not divisible by CHANNELS_PER_LOCAL,
    LocalViewWindowLoader.load() must raise a clear ValueError.
    """
    cfg = minimal_config

    N, L, F = 2, 4, 10  # F=10, not divisible by 6
    X_global = np.arange(N * L * F, dtype=np.float32).reshape(N, L, F)
    y_global = pd.DataFrame({"dummy_label": [0, 1]})

    class DummyGlobalLoader:
        def __init__(self, cfg_ignored):
            pass

        def load(self) -> Tuple[np.ndarray, pd.DataFrame, dict]:
            return X_global, y_global, {}

    monkeypatch.setattr(ll_module, "GlobalWindowLoader", DummyGlobalLoader)

    def dummy_generate_paths(cfg_ignored):
        return "/tmp/dummy.raw", "/tmp/dummy.parquet"

    def dummy_load_feature_metadata(path_ignored):
        # still returns F names so the mismatch only hits the divisibility check
        return {"feature_names": [f"feat_{i}" for i in range(F)]}

    monkeypatch.setattr(ll_module, "generate_paths", dummy_generate_paths)
    monkeypatch.setattr(ll_module, "load_feature_metadata", dummy_load_feature_metadata)

    loader = LocalViewWindowLoader(cfg)

    with pytest.raises(ValueError, match="is not divisible by channels_per_local"):
        loader.load()


# ---------------------------------------------------------------------------
# Label-expansion memory optimization
# ---------------------------------------------------------------------------


def test_categorize_low_cardinality_converts_repeated_text():
    df = pd.DataFrame(
        {
            "status": ["clean", "in_fault", "clean", "clean"],
            "note": ["a", "b", "c", "d"],  # unique per row -> not worth it
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = ll_module._categorize_low_cardinality(df)

    assert isinstance(out["status"].dtype, pd.CategoricalDtype)
    assert not isinstance(out["note"].dtype, pd.CategoricalDtype)
    assert out["value"].dtype == df["value"].dtype
    # Values must be untouched.
    pd.testing.assert_series_equal(
        out["status"].astype(object), df["status"].astype(object)
    )


def test_categorize_low_cardinality_force_ignores_cardinality():
    df = pd.DataFrame({"sensor_name": ["s0", "s1", "s2", "s3"]})
    out = ll_module._categorize_low_cardinality(df, force=True)
    assert isinstance(out["sensor_name"].dtype, pd.CategoricalDtype)


def test_categorize_low_cardinality_does_not_mutate_input():
    df = pd.DataFrame({"status": ["clean", "clean", "in_fault", "clean"]})
    original_dtype = df["status"].dtype
    ll_module._categorize_low_cardinality(df)
    assert df["status"].dtype == original_dtype


def test_expand_labels_values_survive_categorization(minimal_config):
    """Categorizing is a memory optimization; the expanded values must match."""
    loader = LocalViewWindowLoader(minimal_config)
    y_global = pd.DataFrame(
        {
            "status": ["clean", "in_fault"],
            "y_fault_present": [0, 1],
        }
    )
    sensor_meta = pd.DataFrame(
        {
            "local_index": [0, 1],
            "sensor_name": ["s0", "s1"],
            "bus_name": ["Bus_1", "Bus_2"],
        }
    )

    out = loader._expand_labels(
        y_global=y_global, n_locals=2, sensor_meta=sensor_meta
    )

    assert len(out) == 4
    assert list(out["status"].astype(object)) == [
        "clean",
        "clean",
        "in_fault",
        "in_fault",
    ]
    assert list(out["global_window_index"]) == [0, 0, 1, 1]
    assert list(out["local_index"]) == [0, 1, 0, 1]
    assert list(out["sensor_name"].astype(object)) == ["s0", "s1", "s0", "s1"]
    assert list(out["y_fault_present"]) == [0, 0, 1, 1]


def test_local_loader_refuses_blocks_that_are_not_relays(
    minimal_config, synthetic_global_data, monkeypatch
):
    """All currents first, then all voltages: F is a multiple of 6, but a block of six
    consecutive features would mix two relays, so the local view must not be built."""
    data = synthetic_global_data
    names = data["feature_names"]
    currents_first = [n for n in names if "_cur_" in n] + [n for n in names if "_vol_" in n]
    global_data = (data["X_global"], data["y_global"], {"feature_names": currents_first})
    with pytest.raises(ValueError, match="Cannot build the local view: .*span several relays"):
        LocalViewWindowLoader(minimal_config).load(global_data=global_data)
