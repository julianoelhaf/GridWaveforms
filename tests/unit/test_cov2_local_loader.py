"""Additional tests for ``LocalViewWindowLoader`` (``gridwaveforms.windows.local_loader``).

Complements ``test_local_loader.py``: the loader's input validation on the injected
global view, the feature-name source it falls back to, the DEBUG-only mapping
spot-check, and the sensor-metadata fallback for names outside the usual grammar.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import gridwaveforms.windows.local_loader as ll_module
from gridwaveforms.windows.local_loader import LocalViewWindowLoader

N, L, R, C = 3, 4, 2, 6
FEATURE_NAMES = [
    f"Bus_{bus}_Line_{lid}_{q}_L{p}_{u}"
    for bus, lid in (("1", "1_2"), ("2", "2_3"))
    for q, u in (("Isec", "A"), ("Usec", "V"))
    for p in (1, 2, 3)
]


@pytest.fixture
def loader():
    return LocalViewWindowLoader(SimpleNamespace(dataset=SimpleNamespace(), window_extraction=None))


@pytest.fixture
def x_global():
    return np.arange(N * L * R * C, dtype=np.float32).reshape(N, L, R * C)


def _y():
    return pd.DataFrame({"status": ["clean", "in_fault", "clean"]})


def test_rejects_non_3d_global_view(loader):
    with pytest.raises(ValueError, match=r"Expected X_global with 3 dims"):
        loader.load(global_data=(np.zeros((N, L)), _y(), {"feature_names": FEATURE_NAMES}))


def test_feature_names_fall_back_to_metadata_next_to_x(loader, x_global, monkeypatch):
    seen = {}

    def fake_paths(cfg):
        return "/data/X_t.raw", "/data/y_t.parquet"

    def fake_meta(path):
        seen["path"] = path
        return {"feature_names": FEATURE_NAMES}

    monkeypatch.setattr(ll_module, "generate_paths", fake_paths)
    monkeypatch.setattr(ll_module, "load_feature_metadata", fake_meta)

    X_local, y_local, meta = loader.load(global_data=(x_global, _y(), {"feature_names": []}))
    assert seen["path"] == "/data/X_t.raw"
    assert meta["feature_names"] == FEATURE_NAMES
    assert X_local.shape == (N * R, L, C)
    assert meta["sensor_meta"]["sensor_name"].tolist() == ["Bus_1_Line_1_2", "Bus_2_Line_2_3"]
    assert meta["sensor_meta"]["component_id"].tolist() == ["1_2", "2_3"]


def test_debug_spot_check_confirms_the_mapping(loader, x_global, caplog):
    with caplog.at_level(logging.DEBUG, logger=ll_module.logger.name):
        X_local, _, _ = loader.load(global_data=(x_global, _y(), {"feature_names": FEATURE_NAMES}))
    checks = [r.getMessage() for r in caplog.records if "Mapping check" in r.getMessage()]
    assert len(checks) == 3
    assert all(c.endswith("max_diff=0.000e+00") for c in checks)
    # and the documented contract itself, for every element
    for gw in range(N):
        for li in range(R):
            np.testing.assert_array_equal(
                X_local[gw * R + li], x_global[gw, :, li * C : (li + 1) * C]
            )


def test_spot_check_is_skipped_unless_debug(loader, x_global, caplog):
    with caplog.at_level(logging.INFO, logger=ll_module.logger.name):
        loader.load(global_data=(x_global, _y(), {"feature_names": FEATURE_NAMES}))
    assert "Mapping check" not in caplog.text
    assert "LOCAL view loaded" in caplog.text


def test_sensor_meta_for_names_outside_the_bus_grammar(loader):
    names = (
        # too short to carry a quantity/phase/unit suffix: the name itself is used
        ["a_b"] * C
        # five tokens without a "Bus" prefix: no bus name; category is positional
        # (third token), there is no component id
        + ["Feeder_X_Isec_L1_A"] * C
        + ["Cub_Line_Isec_L1_A"] * C
    )
    meta = loader._build_sensor_meta_from_feature_names(names, channels_per_local=C)
    # pandas 3 stores a missing string as NaN, pandas 2 as None: compare via isna
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in meta.to_dict("records")]
    assert rows == [
        {
            "local_index": 0,
            "sensor_name": "a_b",
            "bus_name": None,
            "component_category": None,
            "component_id": None,
        },
        {
            "local_index": 1,
            "sensor_name": "Feeder_X",
            "bus_name": None,
            "component_category": "Isec",
            "component_id": None,
        },
        {
            "local_index": 2,
            "sensor_name": "Cub_Line",
            "bus_name": None,
            "component_category": "Isec",
            "component_id": None,
        },
    ]
