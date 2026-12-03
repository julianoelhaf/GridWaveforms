"""Tests for the name-based relay split (gridwaveforms.local_view + create_local_windows).

Ported from the synthetic self-test in sim2real-dfr-fault-analysis
(tests/test_local_view_synthetic.py), plus an end-to-end run of
create_local_windows on files written to tmp_path.
"""

from __future__ import annotations

import json
import os
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from gridwaveforms._relay_export import (
    create_local_windows,
    generate_local_paths,
    validate_local_outputs,
)
from gridwaveforms.io.feature_meta import load_feature_metadata, save_feature_metadata
from gridwaveforms.local_view import (
    DEFAULT_CHANNEL_ORDER,
    build_local_view_layout,
    convert_block_to_local,
    expand_labels_to_local,
    local_channels_descriptor,
    parse_channel_name,
)




def make_feature_names(n_relays: int):
    """PROTECT-90-style names, currents before voltages and relays interleaved,
    so only a name-based gather gives the right result."""
    relays = [f"Bus_{i + 1}_Line_0{i + 1}_0{i + 2}A" for i in range(n_relays)]
    names = [f"{r}_cur_{p}_A" for r in relays for p in ("L1", "L2", "L3")]
    names += [f"{r}_vol_{p}_V" for r in relays for p in ("L1", "L2", "L3")]
    return names, relays


def _index_valued_windows(n: int, l: int, f: int) -> np.ndarray:
    """X where every channel holds its own global feature index."""
    x = np.zeros((n, l, f), dtype=np.float32)
    x[:] = np.arange(f, dtype=np.float32)
    return x


def test_parse_channel_name_protect90():
    pc = parse_channel_name("Bus_1_Line_01_02A_cur_L1_A", 7)
    assert (pc.relay_id, pc.quantity, pc.phase, pc.channel_key) == (
        "Bus_1_Line_01_02A",
        "cur",
        "L1",
        "cur_L1",
    )
    assert parse_channel_name("Bus_2_Line_9_Usec_L3_V", 0).channel_key == "vol_L3"


@pytest.mark.parametrize("name", ["cur_L1_A", "Bus_1_xyz_L1_A"])
def test_parse_channel_name_rejects(name):
    with pytest.raises(ValueError):
        parse_channel_name(name, 0)


@pytest.mark.parametrize("suffix", ["cur_L1_kA", "vol_L2_kV", "cur_L1_V", "vol_L3_A"])
def test_parse_channel_name_rejects_unsupported_units(suffix):
    name = f"Bus_1_Line_A_{suffix}"
    with pytest.raises(ValueError, match="unit"):
        parse_channel_name(name, 0)


def test_gather_reorders_to_canonical_relay_major():
    n_relays = 2
    names, relays = make_feature_names(n_relays)
    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, n_relays)

    assert [g.relay_id for g in layout.relay_groups] == relays
    assert (layout.relay_groups[0].bus_id, layout.relay_groups[0].line_id) == ("1", "01_02A")

    n, l = 3, 4
    x_local = convert_block_to_local(_index_valued_windows(n, l, len(names)), layout)
    assert x_local.shape == (n * n_relays, l, 6)
    assert x_local.dtype == np.float32 and x_local.flags["C_CONTIGUOUS"]

    name_to_idx = {name: i for i, name in enumerate(names)}
    for gw in range(n):
        for ri, relay in enumerate(relays):
            for ci, key in enumerate(DEFAULT_CHANNEL_ORDER):
                q, p = key.split("_")
                want = name_to_idx[f"{relay}_{q}_{p}_{'A' if q == 'cur' else 'V'}"]
                assert x_local[gw * n_relays + ri, 0, ci] == want


def test_label_expansion_matches_x_rows():
    n_relays = 2
    names, relays = make_feature_names(n_relays)
    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, n_relays)
    y_global = pd.DataFrame(
        {
            "sample_id": [10, 11, 12],
            "y_fault_present": [0, 1, 1],
            "window_start_time": [0.0, 0.005, 0.010],
        }
    )
    y_local = expand_labels_to_local(y_global, layout, window_length_seconds=0.02)

    assert len(y_local) == 6
    np.testing.assert_array_equal(y_local["original_global_index"], np.repeat(np.arange(3), 2))
    np.testing.assert_array_equal(y_local["local_index"], np.tile(np.arange(2), 3))
    assert y_local.loc[2, "sample_id"] == 11 and y_local.loc[2, "relay_id"] == relays[0]
    assert y_local.loc[1, "window_end_time"] == pytest.approx(0.02)
    assert set(y_local["local_channel_order"]) == {",".join(DEFAULT_CHANNEL_ORDER)}


def test_layout_rejects_bad_channel_sets():
    names, _ = make_feature_names(2)
    with pytest.raises(ValueError, match="invalid channel set"):
        build_local_view_layout(names[:-1], DEFAULT_CHANNEL_ORDER, expected_num_relays=None)
    with pytest.raises(ValueError, match="Duplicate channel"):
        build_local_view_layout(names + [names[0]], DEFAULT_CHANNEL_ORDER, None)
    with pytest.raises(ValueError, match="expected 8"):
        build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, expected_num_relays=8)


def test_empty_labels_rejected():
    names, _ = make_feature_names(2)
    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, 2)
    with pytest.raises(ValueError):
        expand_labels_to_local(pd.DataFrame({"a": []}), layout)


def test_local_channels_descriptor():
    desc = local_channels_descriptor(DEFAULT_CHANNEL_ORDER)
    assert [d["quantity"] for d in desc] == ["V", "V", "V", "I", "I", "I"]
    assert [d["unit"] for d in desc] == ["V", "V", "V", "A", "A", "A"]
    assert [d["phase"] for d in desc] == ["L1", "L2", "L3"] * 2
    assert [d["index"] for d in desc] == list(range(6))
    with pytest.raises(ValueError):
        local_channels_descriptor(["Isec_L1"])


def test_config_default_matches_module_default():
    with files("gridwaveforms.conf").joinpath("local_view", "default.yaml").open() as stream:
        cfg = OmegaConf.load(stream)
    assert tuple(cfg.channel_order) == DEFAULT_CHANNEL_ORDER
    assert cfg.expected_num_relays == 8


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def _write_global_set(tmp_path: Path, n_relays: int, n: int, l: int, topology="hv_double_line_90kv"):
    names, relays = make_feature_names(n_relays)
    cfg = OmegaConf.create(
        {
            "dataset": {
                "topology": topology,
                "sampling_frequency": l / 0.02,
                "windows_directory": str(tmp_path / "windows"),
                "raw_foldername": "PROTECT-90",
                "dataset_directory": str(tmp_path),
            },
            "window_extraction": {
                "window_length": 0.02,
                "step_length_seconds": 0.005,
                "windows_local_dir": "windows_tmp",
            },
            "local_view": {
                "channel_order": list(DEFAULT_CHANNEL_ORDER),
                "expected_num_relays": n_relays,
                "chunk_size": 2,  # forces several chunks, the last one partial
            },
        }
    )
    paths = generate_local_paths(cfg)
    rng = np.random.default_rng(0)
    x_global = rng.standard_normal((n, l, len(names))).astype(np.float32)
    x_global.tofile(paths["x_global"])
    save_feature_metadata(
        path=paths["x_global"], shape=x_global.shape, dtype="float32", feature_names=names
    )
    y_global = pd.DataFrame(
        {
            "sample_id": np.arange(n) // 2,
            "y_fault_present": np.arange(n) % 2,
            "window_start_time": np.arange(n) * 0.005,
        }
    )
    y_global.to_parquet(paths["y_global"], index=False)
    return cfg, paths, names, relays, x_global, y_global


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unit", "kA"),
        ("unit", "V"),
        ("quantity", "V"),
        ("index", 1),
        ("cubicle", "Bus_3_Line_other"),
        ("phase", "L3"),
    ],
)
def test_create_local_windows_rejects_contradictory_descriptor(tmp_path, field, value):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    source = Path(paths["x_global"] + ".meta.json")
    meta = json.loads(source.read_text())
    meta["channels"][0][field] = value
    source.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="descriptor"):
        create_local_windows(cfg)

    assert not Path(paths["x_local"]).exists()
    assert not Path(paths["done"]).exists()


def test_create_local_windows_rejects_one_kilovolt_channel(tmp_path):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    source = Path(paths["x_global"] + ".meta.json")
    meta = json.loads(source.read_text())
    meta["feature_names"][-1] = meta["feature_names"][-1].replace("_V", "_kV")
    meta["channels"][-1]["unit"] = "kV"
    source.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="unit"):
        create_local_windows(cfg)

    assert not Path(paths["x_local"]).exists()
    assert not Path(paths["done"]).exists()


@pytest.mark.parametrize("missing", ["channels", "unit", "null_unit"])
def test_legacy_names_supply_unspecified_units(tmp_path, missing):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    source = Path(paths["x_global"] + ".meta.json")
    meta = json.loads(source.read_text())
    if missing == "channels":
        del meta["channels"]
    elif missing == "unit":
        del meta["channels"][0]["unit"]
    else:
        meta["channels"][0]["unit"] = None
    source.write_text(json.dumps(meta))
    create_local_windows(cfg)
    result = load_feature_metadata(paths["x_local"])
    assert result["channels"] == local_channels_descriptor(DEFAULT_CHANNEL_ORDER)


def test_create_local_windows_end_to_end(tmp_path):
    n_relays, n, l = 2, 5, 8
    cfg, paths, names, relays, x_global, y_global = _write_global_set(tmp_path, n_relays, n, l)

    manifest = create_local_windows(cfg)

    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, n_relays)
    expected_x = convert_block_to_local(x_global, layout)
    got_x = np.fromfile(paths["x_local"], dtype=np.float32).reshape(n * n_relays, l, 6)
    np.testing.assert_array_equal(got_x, expected_x)

    pd.testing.assert_frame_equal(
        pd.read_parquet(paths["y_local"]),
        expand_labels_to_local(y_global, layout, window_length_seconds=0.02),
    )

    assert Path(paths["x_local"]).name == "X_hv_double_line_90kv_W0p020_S0p005_local.raw"
    assert Path(paths["manifest"]).name == (
        "local_view_manifest_hv_double_line_90kv_W0p020_S0p005.json"
    )
    on_disk = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert manifest["relay_ids"] == relays
    assert manifest["num_local_samples"] == n * n_relays
    assert manifest["gather_index"] == layout.gather_index.tolist()

    meta = load_feature_metadata(paths["x_local"])
    assert meta["feature_names"] == list(DEFAULT_CHANNEL_ORDER)
    assert meta["shape"] == [n * n_relays, l, 6]
    assert meta["channels"] == local_channels_descriptor(DEFAULT_CHANNEL_ORDER)
    assert meta["extra"]["view"] == "local"


def test_local_meta_conforms_to_contract_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    from gridwaveforms.contract_check import contract_dir

    schema = json.loads((contract_dir() / "meta.schema.json").read_text())
    jsonschema.validate(load_feature_metadata(paths["x_local"]), schema)


def test_validate_local_outputs_detects_wrong_relay_count(tmp_path):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    with pytest.raises(AssertionError, match="X_global.shape"):
        validate_local_outputs(paths, expected_num_relays=3, l_window=4, channels=6)


# --------------------------------------------------------------------------- #
# Review fixes
# --------------------------------------------------------------------------- #
def test_label_expansion_ignores_duplicate_index():
    names, _ = make_feature_names(2)
    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, 2)
    y = pd.DataFrame({"sample_id": [10, 11, 12]}, index=[0, 0, 1])
    y_local = expand_labels_to_local(y, layout)
    assert len(y_local) == 6
    assert y_local["sample_id"].tolist() == [10, 10, 11, 11, 12, 12]


def test_done_marker_written_last_and_no_tmp_left(tmp_path):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    assert Path(paths["done"]).is_file()
    assert Path(paths["done"]).name == (
        "local_view_manifest_hv_double_line_90kv_W0p020_S0p005.json.done"
    )
    assert not list(Path(paths["x_local"]).parent.glob("*.tmp"))


def test_failed_rerun_removes_stale_done_marker(tmp_path):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    cfg.local_view.expected_num_relays = 3  # layout check now fails
    with pytest.raises(ValueError, match="expected 3"):
        create_local_windows(cfg)
    assert not Path(paths["done"]).exists()


def test_disabled_writes_nothing(tmp_path):
    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    cfg.local_view.enabled = False
    assert create_local_windows(cfg) == {}
    assert not Path(paths["x_local"]).exists()
    assert not Path(paths["manifest"]).exists()


def test_window_set_discovery_ignores_local_sets(tmp_path):
    from gridwaveforms import check_line_windows, contract_check

    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    windows_dir = Path(paths["x_global"]).parent
    assert contract_check.find_window_files(windows_dir)["x"] == Path(paths["x_global"])
    assert check_line_windows._discover([str(windows_dir)]) == [paths["x_global"]]


def test_opaque_relay_descriptors_drive_tensor_and_labels(tmp_path):
    from gridwaveforms.create_local_windows import create_local_windows as write
    from gridwaveforms.windows.manifest import get_manifest_paths, mark_done_atomic, write_manifest_atomic

    cfg, paths, _, relays, X, y = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    cfg.local_view.expected_num_relays = None
    meta_path = Path(paths["x_global"] + ".meta.json")
    meta = json.loads(meta_path.read_text())
    for i, desc in enumerate(meta["channels"]):
        relay = relays.index(desc["cubicle"])
        desc.update(cubicle=f"meter-{relay}", bus=str(100 + relay), element_type="Line", element_id=f"line-{relay}")
        meta["feature_names"][i] = f"signal {i}"
    meta_path.write_text(json.dumps(meta))
    y["line_id"] = ["parent-line", "parent-line", "another-line"]
    y["graph_id"] = [1, 1, 2]
    y["result_id"] = [100, 100, 101]
    y["fold"] = ["train", "train", "val"]
    y.to_parquet(paths["y_global"], index=False)
    manifest_path, source_done = get_manifest_paths(paths["x_global"])
    write_manifest_atomic(manifest_path, {
        "status": "complete", "config_fingerprint": {"profile": "External"},
        "parent_episode_columns": ["graph_id", "result_id"],
    })
    mark_done_atomic(source_done)
    manifest = write(cfg)
    from gridwaveforms.create_local_windows import generate_local_paths as public_paths
    paths = public_paths(cfg)
    assert manifest["relay_ids"] == ["meter-0", "meter-1"]
    assert manifest["parent_episode_columns"] == ["graph_id", "result_id"]
    assert manifest["source_label_renames"] == {"line_id": "source_line_id"}
    assert manifest["producer"]["package"] == "gridwaveforms"
    actual = np.fromfile(paths["x_local"], dtype=np.float32).reshape(6, 4, 6)
    for relay_index in range(2):
        cubicle = f"meter-{relay_index}"
        expected_columns = [
            next(c["index"] for c in meta["channels"] if (c["cubicle"], c["quantity"], c["phase"]) == (cubicle, quantity, phase))
            for quantity in ["V", "I"] for phase in ["L1", "L2", "L3"]
        ]
        np.testing.assert_array_equal(actual[relay_index::2], X[:, :, expected_columns])
    result_y = pd.read_parquet(paths["y_local"])
    assert result_y["source_line_id"].tolist() == y["line_id"].repeat(2).tolist()
    for key in ["sample_id", "graph_id", "result_id", "fold"]:
        assert result_y[key].tolist() == y[key].repeat(2).tolist()
    assert result_y["line_id"].tolist() == ["line-0", "line-1"] * 3
    assert result_y["bus_id"].tolist() == ["100", "101"] * 3


def test_external_profile_display_names_are_free_text():
    from gridwaveforms.local_view import build_local_view_layout as layout
    from gridwaveforms.io.feature_meta import build_channels_descriptor

    names, relays = make_feature_names(2)
    channels = build_channels_descriptor(names)
    # These display names look like the legacy convention but describe different relays.
    misleading = names[::-1]
    mapped = layout(misleading, expected_num_relays=None, channels=channels, profile="external")
    assert [g.relay_id for g in mapped.relay_groups] == relays
    with pytest.raises(ValueError, match="descriptor"):
        layout(misleading, expected_num_relays=None, channels=channels, profile="PROTECT-90")
    channels[0]["unit"] = None
    with pytest.raises(ValueError, match="unit"):
        layout(["opaque"] * len(names), expected_num_relays=None, channels=channels, profile="external")


def test_relay_writer_requires_complete_marked_source(tmp_path):
    from gridwaveforms.windows.manifest import get_manifest_paths, write_manifest_atomic

    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    source_manifest, _ = get_manifest_paths(paths["x_global"])
    write_manifest_atomic(source_manifest, {"status": "complete"})
    with pytest.raises(ValueError, match="source|Source"):
        create_local_windows(cfg)
    assert not Path(paths["done"]).exists()


def test_concurrent_relay_writer_cannot_invalidate_completed_set(tmp_path):
    from filelock import FileLock, Timeout

    cfg, paths, *_ = _write_global_set(tmp_path, n_relays=2, n=3, l=4)
    create_local_windows(cfg)
    local = Path(paths["x_local"])
    original = local.read_bytes()
    with FileLock(paths["manifest"] + ".lock", timeout=0):
        with pytest.raises(Timeout):
            create_local_windows(cfg)
    assert Path(paths["done"]).is_file()
    assert local.read_bytes() == original
    create_local_windows(cfg)
    assert local.read_bytes() == original


def test_source_and_reserved_label_names_can_never_be_overwritten():
    names, _ = make_feature_names(2)
    layout = build_local_view_layout(names, expected_num_relays=2)
    with pytest.raises(ValueError, match="source_line_id"):
        expand_labels_to_local(pd.DataFrame({"line_id": ["A"], "source_line_id": ["B"]}), layout)


def test_undeclared_profile_on_unknown_topology_preserves_descriptor_authority(tmp_path):
    from gridwaveforms.windows.manifest import get_manifest_paths, mark_done_atomic, write_manifest_atomic

    cfg, paths, names, relays, X, _ = _write_global_set(tmp_path, 2, 3, 4, topology="external-feeder")
    meta_path = Path(paths["x_global"] + ".meta.json")
    meta = json.loads(meta_path.read_text())
    meta["feature_names"].reverse()
    meta_path.write_text(json.dumps(meta))
    source_manifest, done = get_manifest_paths(paths["x_global"])
    write_manifest_atomic(source_manifest, {"status": "complete", "config_fingerprint": {"topology": cfg.dataset.topology}})
    mark_done_atomic(done)
    result = create_local_windows(cfg)
    assert result["relay_ids"] == relays
    actual = np.fromfile(paths["x_local"], dtype=np.float32).reshape(6, 4, 6)
    np.testing.assert_array_equal(actual[0::2, :, 0], X[:, :, names.index(f"{relays[0]}_vol_L1_V")])
    del meta["channels"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="structured channel descriptors"):
        create_local_windows(cfg)


@pytest.mark.parametrize("field,new_value", [
    ("window_length", 0.02001),
    ("step_length_seconds", 0.0054),
    ("sampling_frequency", 200.01),
])
def test_timing_must_match_the_source_even_when_filename_and_shape_agree(tmp_path, field, new_value):
    from gridwaveforms.windows.manifest import get_manifest_paths, mark_done_atomic, write_manifest_atomic

    cfg, paths, *_ = _write_global_set(tmp_path, 2, 3, 4)
    source_manifest, done = get_manifest_paths(paths["x_global"])
    write_manifest_atomic(source_manifest, {
        "status": "complete", "config_fingerprint": {
            "window_length": 0.02, "step_length_seconds": 0.005,
            "sampling_frequency": 200, "topology": cfg.dataset.topology,
        },
    })
    mark_done_atomic(done)
    section = cfg.dataset if field == "sampling_frequency" else cfg.window_extraction
    section[field] = new_value
    with pytest.raises(ValueError, match=field):
        create_local_windows(cfg)
    assert not Path(paths["done"]).exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_public_export_leaves_read_only_global_partition_intact(tmp_path, explicit):
    from gridwaveforms.create_local_windows import create_local_windows as export
    from gridwaveforms.create_local_windows import generate_local_paths as public_paths

    cfg, source_paths, names, _, x_global, _ = _write_global_set(tmp_path, 2, 3, 4)
    directory = Path(source_paths["x_global"]).parent
    original = {p.name: p.read_bytes() for p in directory.iterdir()}
    if explicit:
        cfg.local_view.output_dir = str(tmp_path / "student" / "relay-run")
    paths = public_paths(cfg)
    dest = Path(paths["manifest"]).parent
    expected = (
        Path(cfg.local_view.output_dir) if explicit
        else directory.with_name("PROTECT-90-relays") / Path(paths["x_global"]).stem.removeprefix("X_")
    )
    assert dest == expected
    directory.chmod(0o555)
    try:
        manifest = export(cfg)
    finally:
        directory.chmod(0o755)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == original
    assert list(directory.glob("X_*.raw")) == [Path(source_paths["x_global"])]
    assert Path(paths["done"]).is_file()
    assert json.loads(Path(paths["manifest"]).read_text()) == manifest
    assert Path(manifest["output_local_X_path"]).parent == dest
    assert Path(manifest["output_local_y_path"]).parent == dest
    actual = np.fromfile(paths["x_local"], dtype=np.float32).reshape(6, 4, 6)
    layout = build_local_view_layout(names, DEFAULT_CHANNEL_ORDER, 2)
    np.testing.assert_array_equal(actual, convert_block_to_local(x_global, layout))

    snapshot = {p.name: p.read_bytes() for p in dest.iterdir()}
    with pytest.raises(FileExistsError):
        export(cfg)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == snapshot


def test_public_export_rejects_destination_aliases_and_unrelated_files(tmp_path):
    from gridwaveforms.create_local_windows import create_local_windows as export

    cfg, paths, *_ = _write_global_set(tmp_path, 2, 3, 4)
    source = Path(paths["x_global"]).parent
    alias = tmp_path / "source-alias"
    alias.symlink_to(source, target_is_directory=True)
    for target in (source, alias / "derived"):
        with pytest.raises(ValueError, match="outside the source partition"):
            export(cfg, output_dir=target)
    target = tmp_path / "unrelated"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        export(cfg, output_dir=target)
    assert sentinel.read_text() == "keep"
    assert not (source / "derived").exists()


def test_public_export_validation_failure_has_no_visible_partition_and_can_retry(tmp_path, monkeypatch):
    from gridwaveforms.create_local_windows import create_local_windows as export
    import gridwaveforms._relay_export as writer

    cfg, paths, *_ = _write_global_set(tmp_path, 2, 3, 4)
    source = Path(paths["x_global"]).parent
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    target = tmp_path / "exports" / "trial"

    def fail_after_writes(staged, **kwargs):
        assert Path(staged["x_local"]).is_file()
        assert Path(staged["y_local"]).is_file()
        assert Path(staged["manifest"]).exists()
        assert not target.exists()
        raise ValueError("injected validation failure")

    with monkeypatch.context() as patch:
        patch.setattr(writer, "validate_local_outputs", fail_after_writes)
        with pytest.raises(ValueError, match="injected validation failure"):
            export(cfg, output_dir=target)
    assert not target.exists()
    assert not list(target.parent.iterdir())
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    export(cfg, output_dir=target)
    assert len(list(target.glob("local_view_manifest_*.json.done"))) == 1


def test_public_paths_and_failed_export_do_not_create_missing_source_directory(tmp_path):
    from gridwaveforms.create_local_windows import create_local_windows as export
    from gridwaveforms.create_local_windows import generate_local_paths as public_paths

    cfg, _, *_ = _write_global_set(tmp_path, 2, 3, 4)
    missing = tmp_path / "absent-source"
    cfg.dataset.windows_directory = str(missing)
    dest = tmp_path / "new-export"
    paths = public_paths(cfg, output_dir=dest)
    assert Path(paths["x_global"]).is_relative_to(missing)
    with pytest.raises(FileNotFoundError):
        export(cfg, output_dir=dest)
    assert not missing.exists()
    assert not dest.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permits renaming over an empty directory")
@pytest.mark.parametrize("populated", [False, True])
def test_concurrent_publication_preserves_winner(tmp_path, monkeypatch, populated):
    from gridwaveforms.create_local_windows import create_local_windows as export

    cfg, source, *_ = _write_global_set(tmp_path, 2, 3, 4)
    target = tmp_path / "exports" / "trial"
    mkdir = Path.mkdir

    def reserve_competing_destination(path, *args, **kwargs):
        if path == target:
            mkdir(target)
            if populated:
                (target / "other-run").write_text("already complete")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", reserve_competing_destination)
    with pytest.raises(FileExistsError):
        export(cfg, output_dir=target)
    assert target.is_dir()
    assert [p.name for p in target.iterdir()] == (["other-run"] if populated else [])
    assert list(target.parent.iterdir()) == [target]
    assert not Path(source["x_local"]).exists()


def test_relay_publication_error_cleans_reserved_destination(tmp_path, monkeypatch):
    from gridwaveforms.create_local_windows import create_local_windows as export

    cfg, _, *_ = _write_global_set(tmp_path, 2, 3, 4)
    target = tmp_path / "exports" / "trial"

    def failed_rename(stage, destination):
        assert destination == target
        assert len(list(stage.glob("*.json.done"))) == 1
        raise OSError("simulated directory publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", failed_rename)
        with pytest.raises(OSError, match="simulated directory publication"):
            export(cfg, output_dir=target)
    assert not list(target.parent.iterdir())
    export(cfg, output_dir=target)
    assert len(list(target.glob("*.json.done"))) == 1
