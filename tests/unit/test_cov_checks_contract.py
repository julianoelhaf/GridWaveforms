"""Coverage for ``gridwaveforms.contract_check`` beyond test_contract_conformance.py.

One test per numbered clause the validator enforces: a conformant set passes
(for both current-first and voltage-first channel orders -- the Core must not
assume either), and each tampered sidecar is flagged with its clause id.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridwaveforms import find_window_files
from gridwaveforms import contract_check as cc
from gridwaveforms.channel_layout import channel_indices
from gridwaveforms.io.feature_meta import save_feature_metadata

FS = 1000.0
W = 0.01
S = 0.005


def _feats(order: str = "IV", lines: tuple[str, ...] = ("1-2A",)) -> list[str]:
    qty = {"I": ("Isec", "A"), "V": ("Usec", "V")}
    return [
        f"Bus_1_Line_{lid}_{qty[q][0]}_L{p}_{qty[q][1]}"
        for lid in lines
        for q in order
        for p in (1, 2, 3)
    ]


def _hash(names) -> str:
    h = hashlib.sha256()
    for nm in names:
        h.update(nm.encode())
        h.update(b"\n")
    return h.hexdigest()


def _make_window_set(
    dirpath: Path, *, feats=None, n: int = 4, y: pd.DataFrame | None = None,
    topology="test_topo", profile=None,
):
    feats = feats if feats is not None else _feats()
    f = len(feats)
    length = round(W * FS)
    x_path = dirpath / f"X_{topology}_W{W}_S{S}.raw"
    np.zeros((n, length, f), dtype=np.float32).tofile(x_path)
    save_feature_metadata(x_path, shape=(n, length, f), dtype="float32", feature_names=feats)
    manifest = {
        "status": "complete",
        "shape": {"n": n, "l": length, "f": f},
        "feature_hash": _hash(feats),
        "config_fingerprint": {
            "topology": topology, "window_length": W, "step_length_seconds": S,
            "sampling_frequency": FS, "contract_version": cc.contract_version(),
        },
    }
    if profile is not None:
        manifest["config_fingerprint"]["profile"] = profile
    x_path.with_suffix(".raw.manifest.json").write_text(json.dumps(manifest))
    if y is None:
        y = pd.DataFrame({
            "sample_id": np.arange(n) // 2,
            "window_idx": np.arange(n),
            "event_type": ["flt_1phg_shc"] * n,
            "event_family": ["fault"] * n,
            "status": ["in_fault"] * n,
            "overlap_ratio": np.ones(n),
            "y_event_present": np.ones(n, dtype="int8"),
            "y_fault_present": np.ones(n, dtype="int8"),
            "y_phase_A": np.ones(n, dtype="int8"),
            "y_phase_B": np.zeros(n, dtype="int8"),
            "y_phase_C": np.zeros(n, dtype="int8"),
            "y_is_grounded": np.ones(n, dtype="int8"),
            "y_fault_line": ["MainLn1-2A"] * n,
            "y_fault_location": np.full(n, 42.0, dtype="float32"),
        })
    y.to_parquet(dirpath / f"y_{topology}_W{W}_S{S}.parquet")
    return x_path


def _meta(x: Path) -> Path:
    return x.with_suffix(".raw.meta.json")


def _manifest(x: Path) -> Path:
    return x.with_suffix(".raw.manifest.json")


def _y(x: Path) -> Path:
    return x.parent / x.name.replace("X_", "y_").replace(".raw", ".parquet")


def _edit(path: Path, fn) -> None:
    doc = json.loads(path.read_text())
    fn(doc)
    path.write_text(json.dumps(doc))


def _has(violations, *needles) -> bool:
    return any(all(n in v for n in needles) for v in violations)


# --------------------------------------------------------------------------- #
# Contract artifacts + file discovery
# --------------------------------------------------------------------------- #


def test_contract_dir_raises_when_artifacts_absent(tmp_path, monkeypatch):
    fake = tmp_path / "a" / "b" / "c" / "contract_check.py"
    fake.parent.mkdir(parents=True)
    monkeypatch.setattr(cc, "__file__", str(fake))
    cc.contract_dir.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="contract artifacts not found"):
            cc.contract_dir()
    finally:
        monkeypatch.undo()
        cc.contract_dir.cache_clear()
    assert (cc.contract_dir() / "contract.json").is_file()


def test_contract_version_is_semver():
    assert len(cc.contract_version().split(".")) == 3


def test_sidecars_for_derives_all_siblings(tmp_path):
    side = cc.sidecars_for(tmp_path / "X_topo_W0p050_S0p005.raw")
    assert side["manifest"].name == "X_topo_W0p050_S0p005.raw.manifest.json"
    assert side["meta"].name == "X_topo_W0p050_S0p005.raw.meta.json"
    assert side["y"].name == "y_topo_W0p050_S0p005.parquet"


def test_find_window_files_requires_exactly_one_x(tmp_path):
    with pytest.raises(FileNotFoundError, match="expected exactly one X_"):
        cc.find_window_files(tmp_path)
    x = _make_window_set(tmp_path)
    x.with_name(f"{x.stem}_local.raw").touch()
    assert find_window_files(tmp_path)["x"] == x
    (tmp_path / "X_test_topo_W0.02_S0.005.raw").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="found"):
        cc.find_window_files(tmp_path)


def test_validate_windows_dir_valid_and_empty(tmp_path):
    assert cc.validate_windows_dir(tmp_path)[0].startswith("expected exactly one X_")
    _make_window_set(tmp_path)
    assert cc.validate_windows_dir(tmp_path) == []


# --------------------------------------------------------------------------- #
# Conformant inputs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("order", ["IV", "VI"])
def test_channel_order_is_recorded_not_assumed(tmp_path, order):
    """Current-first and voltage-first datasets both conform (SPEC C-X-3)."""
    x = _make_window_set(tmp_path, feats=_feats(order))
    assert cc.validate_window_set(x) == []
    quantities = [c["quantity"] for c in json.loads(_meta(x).read_text())["channels"]]
    assert quantities == list(order[0] * 3 + order[1] * 3)


def test_multi_cubicle_set_conforms(tmp_path):
    x = _make_window_set(tmp_path, feats=_feats(lines=("1-2A", "1-2B", "2-3A")))
    assert cc.validate_window_set(x) == []


# --------------------------------------------------------------------------- #
# Filesystem + manifest
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("victim", ["manifest", "meta", "y"])
def test_missing_companion_file_short_circuits(tmp_path, victim):
    x = _make_window_set(tmp_path)
    {"manifest": _manifest, "meta": _meta, "y": _y}[victim](x).unlink()
    v = cc.validate_window_set(x)
    assert len(v) == 1
    assert v[0].startswith("[C-FS-2] missing companion file")


def test_incomplete_status_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_manifest(x), lambda m: m.update(status="partial"))
    v = cc.validate_window_set(x, check_y=False)
    assert _has(v, "[C-MAN-1]", "'partial'")
    assert _has(v, "[schema:manifest] status")


def test_missing_required_manifest_key_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_manifest(x), lambda m: m.pop("feature_hash"))
    v = cc.validate_window_set(x, check_y=False)
    assert _has(v, "[schema:manifest] <root>", "feature_hash")


def test_feature_hash_mismatch_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_manifest(x), lambda m: m.update(feature_hash="0" * 64))
    assert _has(cc.validate_window_set(x, check_y=False), "[C-MAN-3]")


def test_reordered_feature_names_break_the_hash(tmp_path):
    """A transposed channel layout with the same names must not pass as identical."""
    x = _make_window_set(tmp_path)

    def swap(m):
        m["feature_names"] = m["feature_names"][3:] + m["feature_names"][:3]

    _edit(_meta(x), swap)
    assert _has(cc.validate_window_set(x, check_y=False), "[C-MAN-3]")


# --------------------------------------------------------------------------- #
# Geometry + meta
# --------------------------------------------------------------------------- #


def test_feature_names_length_mismatch_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_manifest(x), lambda m: m["shape"].update(f=12))
    assert _has(cc.validate_window_set(x, check_y=False), "[C-META-1]", "shape.f=12")


def test_feature_count_not_multiple_of_cubicle_is_flagged(tmp_path):
    feats = _feats()[:5]
    x = _make_window_set(tmp_path, feats=feats)
    v = cc.validate_window_set(x, check_y=False)
    assert _has(v, "[C-X-3]", "not a multiple of 6")


def test_geometry_rule_skipped_without_sampling_frequency(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_manifest(x), lambda m: m["config_fingerprint"].pop("sampling_frequency"))
    assert not _has(cc.validate_window_set(x, check_y=False), "[C-X-2]")


def test_channels_length_mismatch_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_meta(x), lambda m: m.update(channels=m["channels"][:3]))
    assert _has(cc.validate_window_set(x, check_y=False), "[C-META-2] len(channels)=3")


def test_channel_index_misalignment_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)

    def shift(m):
        m["channels"][2]["index"] = 5

    _edit(_meta(x), shift)
    assert _has(cc.validate_window_set(x, check_y=False), "channels[2].index=5 not index-aligned")


def test_channel_bad_phase_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)

    def bad(m):
        m["channels"][4]["phase"] = "L7"

    _edit(_meta(x), bad)
    assert _has(cc.validate_window_set(x, check_y=False), "[C-META-2] channels[4].phase='L7'")


def test_cubicle_spanning_blocks_is_flagged(tmp_path):
    x = _make_window_set(tmp_path, feats=_feats(lines=("1-2A", "1-2B")))

    def split(m):
        m["channels"][2]["cubicle"] = "Bus_1_Line_1-2B"

    _edit(_meta(x), split)
    assert _has(cc.validate_window_set(x, check_y=False), "[C-X-3] channels[0:6] span multiple cubicles")


def test_cubicle_without_three_currents_and_three_voltages_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)

    def all_currents(m):
        for ch in m["channels"]:
            ch["quantity"] = "I"

    _edit(_meta(x), all_currents)
    assert _has(cc.validate_window_set(x, check_y=False), "[C-X-3]")


def test_meta_shape_disagreeing_with_manifest_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _edit(_meta(x), lambda m: m.update(shape=[99, m["shape"][1], m["shape"][2]]))
    v = cc.validate_window_set(x, check_y=False)
    assert any("shape" in s for s in v)


# --------------------------------------------------------------------------- #
# y.parquet primitives
# --------------------------------------------------------------------------- #


def _y_df(x: Path) -> pd.DataFrame:
    return pd.read_parquet(_y(x))


def test_missing_required_y_column_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    _y_df(x).drop(columns=["status", "y_is_grounded"]).to_parquet(_y(x))
    v = cc.validate_window_set(x)
    assert _has(v, "[C-Y-1] y.parquet missing required columns", "status", "y_is_grounded")


def test_y_row_count_mismatch_is_flagged(tmp_path):
    x = _make_window_set(tmp_path, n=4)
    _y_df(x).iloc[:3].to_parquet(_y(x))
    assert _has(cc.validate_window_set(x), "[C-Y-1] y rows=3 != shape.n=4")


def test_null_flag_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    y = _y_df(x)
    y["y_phase_B"] = pd.Series([0, np.nan, 0, 0], dtype="float32")
    y.to_parquet(_y(x))
    assert _has(cc.validate_window_set(x), "[C-Y-3] flag column 'y_phase_B' contains nulls")


def test_non_binary_flag_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    y = _y_df(x)
    y.loc[1, "y_fault_present"] = 3
    y.to_parquet(_y(x))
    assert _has(cc.validate_window_set(x), "[C-Y-3] flag column 'y_fault_present' has non-binary")


def test_unknown_event_family_is_flagged(tmp_path):
    x = _make_window_set(tmp_path)
    y = _y_df(x)
    y["event_family"] = "weather"
    y.to_parquet(_y(x))
    assert _has(cc.validate_window_set(x), "[C-Y-2] event_family values outside vocab", "weather")


def test_check_y_false_skips_label_inspection(tmp_path):
    x = _make_window_set(tmp_path)
    y = _y_df(x)
    y["event_family"] = "weather"
    y.to_parquet(_y(x))
    assert cc.validate_window_set(x, check_y=False) == []


# --------------------------------------------------------------------------- #
# Descriptor must agree with the feature names; X.raw with the manifest
# --------------------------------------------------------------------------- #
def test_descriptor_with_swapped_voltage_and_current_is_flagged(tmp_path):
    """A historic first-party topology also receives the check without a profile field."""
    x = _make_window_set(tmp_path, topology="hv_double_line_110kv")

    def swap_quantities(m):
        for ch in m["channels"]:
            ch["quantity"] = {"I": "V", "V": "I"}[ch["quantity"]]

    _edit(_meta(x), swap_quantities)
    v = cc.validate_window_set(x, check_y=False)
    assert _has(v, "[C-META-2] channels[0].quantity='V'", "is 'I'")
    # A cubicle still holds 3 I + 3 V, so only the name cross-check can catch this
    assert not any(s.startswith("[C-X-3]") for s in v)


def test_descriptor_with_wrong_phase_is_flagged(tmp_path):
    x = _make_window_set(tmp_path, profile="EvEMTBench-v0.2")
    _edit(_meta(x), lambda m: m["channels"][1].update(phase="L3"))
    assert _has(cc.validate_window_set(x, check_y=False), "[C-META-2] channels[1].phase='L3'")


def test_many_descriptor_mismatches_are_summarised(tmp_path):
    x = _make_window_set(tmp_path, profile="EvEMTBench-v0.2")

    def wrong_cubicle(m):
        for ch in m["channels"]:
            ch["cubicle"] = "somewhere_else"

    _edit(_meta(x), wrong_cubicle)
    v = [s for s in cc.validate_window_set(x, check_y=False) if s.startswith("[C-META-2]")]
    assert len(v) == 6  # five listed, then a count of the rest
    assert "more descriptor/name mismatches" in v[-1]


@pytest.mark.parametrize("check_y", [True, False])
def test_truncated_x_raw_is_flagged(tmp_path, check_y):
    x = _make_window_set(tmp_path)
    data = x.read_bytes()
    x.write_bytes(data[: len(data) // 2])
    assert _has(cc.validate_window_set(x, check_y=check_y), "[C-X-1]", "expected n*l*f*4")


@pytest.mark.parametrize("check_y", [True, False])
def test_missing_waveform_is_flagged_even_with_valid_sidecars(tmp_path, check_y):
    x = _make_window_set(tmp_path)
    assert cc.validate_window_set(x, check_y=check_y) == []
    x.unlink()
    assert _has(cc.validate_window_set(x, check_y=check_y), "[C-FS-2]", x.name)


def test_core_opaque_names_and_authoritative_descriptor(tmp_path):
    x = _make_window_set(tmp_path, topology="hv_double_line_110kv")
    names = [f"meter{i:02d}" for i in range(6)]
    _edit(_meta(x), lambda m: m.update(feature_names=names))
    _edit(_manifest(x), lambda m: m.update(feature_hash=_hash(names)))

    meta = json.loads(_meta(x).read_text())
    assert cc.validate_window_set(x) == []
    assert channel_indices(channels=meta["channels"], bus="1", quantity="I") == [0, 1, 2]

    # Named legacy profiles still require alignment with their interpretable names.
    _edit(_manifest(x), lambda m: m["config_fingerprint"].update(profile="EvEMTBench-v0.2"))
    assert _has(cc.validate_window_set(x), "[C-META-2]", "cannot be parsed")
    _edit(_manifest(x), lambda m: m["config_fingerprint"].pop("profile"))
    _edit(_meta(x), lambda m: m["channels"][0].update(index=1))
    assert _has(cc.validate_window_set(x), "[C-META-2]", "not index-aligned")


@pytest.mark.parametrize("topology,profile", [("test_topo", None), ("hv_double_line_110kv", "external")])
def test_external_profile_can_use_recognizable_names_as_display_labels(tmp_path, topology, profile):
    x = _make_window_set(tmp_path, topology=topology, profile=profile)
    meta = json.loads(_meta(x).read_text())
    for channel in meta["channels"]:
        channel["quantity"] = {"I": "V", "V": "I"}[channel["quantity"]]
        channel["unit"] = {"I": "A", "V": "V"}[channel["quantity"]]
    _meta(x).write_text(json.dumps(meta))
    assert cc.validate_window_set(x) == []
    assert channel_indices(channels=meta["channels"], quantity="I") == [3, 4, 5]


def test_valid_set_has_no_new_violations(tmp_path):
    x = _make_window_set(tmp_path)
    assert cc.validate_window_set(x, check_y=False) == []
