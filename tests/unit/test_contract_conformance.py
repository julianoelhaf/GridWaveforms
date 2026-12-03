"""Contract conformance + source-of-truth sync tests (Deliverable B).

Covers: (1) ``contract.json`` event vocab stays in sync with ``schemas/enums.py`` (the SoT);
(2) the JSON Schemas are well-formed; (3) the channel descriptor is derived correctly for BOTH
feature-name grammars in the wild (EvEMTBench ``Isec/Usec`` and PROTECT-90 ``cur/vol``);
(4) a synthetic-but-valid window set conforms, and tampered ones fail loud.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import contract_check as cc
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.schemas.enums import (
    EventFamily,
    EventType,
    FaultCategory,
    PhaseTag,
    WindowStatus,
)

CONTRACT = cc.load_contract()


def _enum_vocab() -> dict[str, set[str]]:
    """Regenerate the event vocab from the enums (the source of truth)."""
    ets = [e.value for e in EventType]
    return {
        "event_family": {e.value for e in EventFamily},
        "event_type_fault": {v for v in ets if v.startswith("flt_")},
        "event_type_switching": {v for v in ets if v.startswith("switch_")},
        "event_type_fallback": {v for v in ets if not v.startswith(("flt_", "switch_"))},
        "fault_category": {e.value for e in FaultCategory},
        "window_status": {e.value for e in WindowStatus},
        "phase_tag": {e.value for e in PhaseTag},
    }


def test_contract_vocab_matches_enums_sot():
    gen = _enum_vocab()
    cj = CONTRACT["event_vocab"]
    for key, values in gen.items():
        assert set(cj[key]) == values, (
            f"contract.json event_vocab.{key} is out of sync with schemas/enums.py; "
            f"regenerate. contract={sorted(cj[key])} enums={sorted(values)}"
        )


def test_schemas_are_wellformed():
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(cc._load_schema("manifest.schema.json"))
    Draft202012Validator.check_schema(cc._load_schema("meta.schema.json"))


@pytest.mark.parametrize(
    "qtok, lid, exp_bus, exp_type, exp_id",
    [
        ("Isec", "1-2A", "1", "Line", "1-2A"),        # EvEMTBench grammar
        ("cur", "01_02A", "1", "Line", "01_02A"),     # PROTECT-90 grammar
    ],
)
def test_descriptor_handles_both_grammars(qtok, lid, exp_bus, exp_type, exp_id):
    vtok = {"Isec": "Usec", "cur": "vol"}[qtok]
    names = [f"Bus_1_Line_{lid}_{q}_L{p}_{u}"
             for q, u in ((qtok, "A"), (vtok, "V")) for p in (1, 2, 3)]
    chans = build_channels_descriptor(names)
    assert [c["quantity"] for c in chans] == ["I", "I", "I", "V", "V", "V"]
    assert all(c["cubicle"] == f"Bus_1_Line_{lid}" for c in chans)
    assert chans[0]["bus"] == exp_bus and chans[0]["element_type"] == exp_type
    assert chans[0]["element_id"] == exp_id


# --- synthetic window-set builder (tiny geometry to stay fast) --------------------------------

def _make_window_set(dirpath, *, qtok="Isec", n=4, fs=1000.0, W=0.01, S=0.005, profile="test"):
    vtok = {"Isec": "Usec", "cur": "vol"}[qtok]
    feats = [f"Bus_1_Line_1-2A_{q}_L{p}_{u}"
             for q, u in ((qtok, "A"), (vtok, "V")) for p in (1, 2, 3)]
    f = len(feats)
    l = round(W * fs)
    x_path = dirpath / f"X_test_topo_W{W}_S{S}.raw"
    np.zeros((n, l, f), dtype=np.float32).tofile(x_path)

    save_feature_metadata(
        x_path, shape=(n, l, f), dtype="float32", feature_names=feats,
        feature_groups={"currents": [0, 1, 2], "voltages": [3, 4, 5]},
    )

    h = hashlib.sha256()
    for nm in feats:
        h.update(nm.encode()); h.update(b"\n")
    manifest = {
        "status": "complete",
        "x_path": str(x_path),
        "y_path": str(dirpath / f"y_test_topo_W{W}_S{S}.parquet"),
        "shape": {"n": n, "l": l, "f": f},
        "feature_hash": h.hexdigest(),
        "config_fingerprint": {
            "topology": "test_topo", "window_length": W, "step_length_seconds": S,
            "sampling_frequency": fs, "contract_version": cc.contract_version(),
            "profile": profile,
        },
    }
    (x_path.with_suffix(".raw.manifest.json")).write_text(json.dumps(manifest))

    y = pd.DataFrame({
        "sample_id": np.arange(n) // 2,
        "window_idx": np.arange(n),
        "event_type": ["flt_1phg_shc"] * n,
        "event_family": ["fault"] * n,
        "status": ["in_fault"] * n,
        "overlap_ratio": np.ones(n, dtype="float64"),
        "y_event_present": np.ones(n, dtype="int8"),
        "y_fault_present": np.ones(n, dtype="int8"),
        "y_phase_A": np.ones(n, dtype="int8"),
        "y_phase_B": np.zeros(n, dtype="int8"),
        "y_phase_C": np.zeros(n, dtype="int8"),
        "y_is_grounded": np.ones(n, dtype="int8"),
        "y_fault_line": ["MainLn1-2A"] * n,
        "y_fault_location": np.full(n, 42.0, dtype="float32"),
    })
    y.to_parquet(dirpath / f"y_test_topo_W{W}_S{S}.parquet")
    return x_path


@pytest.mark.parametrize("qtok", ["Isec", "cur"])
def test_valid_set_conforms(tmp_path, qtok):
    x = _make_window_set(tmp_path, qtok=qtok)
    assert cc.validate_window_set(x) == []


def test_missing_channels_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    meta_path = x.with_suffix(".raw.meta.json")
    meta = json.loads(meta_path.read_text())
    del meta["channels"]
    meta_path.write_text(json.dumps(meta))
    violations = cc.validate_window_set(x, check_y=False)
    assert any("channels" in v for v in violations)


def test_geometry_mismatch_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    man_path = x.with_suffix(".raw.manifest.json")
    man = json.loads(man_path.read_text())
    man["config_fingerprint"]["sampling_frequency"] = 999999  # breaks l==round(W*fs)
    man_path.write_text(json.dumps(man))
    violations = cc.validate_window_set(x, check_y=False)
    assert any("C-X-2" in v for v in violations)


def test_unknown_event_type_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    y_path = x.parent / x.name.replace("X_", "y_").replace(".raw", ".parquet")
    y = pd.read_parquet(y_path)
    y["event_type"] = "flt_not_a_real_class"
    y.to_parquet(y_path)
    violations = cc.validate_window_set(x, check_y=True)
    assert any("C-Y-2" in v for v in violations)
