"""Public partition-reader regressions for physical channel order and row alignment."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pyarrow import OSFile

from gridwaveforms import open_windows, sidecars_for
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.io.local_parquet import read_local_parquet
from gridwaveforms.windows.manifest import feature_hash_from_meta


@pytest.fixture
def partition(tmp_path):
    raw = tmp_path / "X_test.raw"
    waveforms = np.arange(4 * 3 * 12, dtype="float32").reshape(4, 3, 12)
    waveforms.tofile(raw)
    physical = [
        f"Bus_1_Line_{c}_{q}_L{p}_{u}"
        for q, u in [("cur", "A"), ("vol", "V")]
        for p in [3, 1, 2]
        for c in ["a", "b"]
    ]
    save_feature_metadata(
        raw,
        shape=waveforms.shape,
        dtype="float32",
        feature_names=[f"sensor {i}" for i in range(12)],
        channels=build_channels_descriptor(physical),
    )
    files = sidecars_for(raw)
    files["manifest"].write_text(
        json.dumps(
            {
                "status": "complete",
                "shape": dict(n=4, l=3, f=12),
                "config_fingerprint": {
                    "profile": "Core",
                    "topology": "test",
                    "sampling_frequency": 100,
                    "window_length": 0.03,
                },
                "feature_hash": feature_hash_from_meta(str(raw)),
            }
        )
    )
    pd.DataFrame(
        {"sample_id": [8, 8, 5, 5], "window_idx": [0, 1, 0, 1]}, index=[11, 12, 2, 3]
    ).to_parquet(files["y"])
    return raw, waveforms


@pytest.mark.parametrize(
    "order, indices",
    [
        ("current-first", [2, 4, 0, 8, 10, 6]),
        ("voltage-first", [8, 10, 6, 2, 4, 0]),
    ],
)
def test_open_windows_explicit_order_and_rows(partition, order, indices):
    raw, expected = partition
    windows = open_windows(raw.parent)
    assert isinstance(windows.x, np.memmap) and not windows.x.flags.writeable
    assert windows.cubicles == ("Bus_1_Line_a", "Bus_1_Line_b")
    np.testing.assert_array_equal(windows.x, expected)
    assert list(windows.labels.sample_id) == [8, 8, 5, 5]
    assert list(windows.labels.index) == list(range(4))
    relay = windows.relay("Bus_1_Line_a", order=order)
    assert relay.labels is windows.labels
    assert relay.x.shape == (4, 3, 6)
    assert [c["index"] for c in relay.channels] == list(range(6))
    assert [c["source_index"] for c in relay.channels] == indices
    assert [c["phase"] for c in relay.channels] == ["L1", "L2", "L3"] * 2
    assert [c["unit"] for c in relay.channels] == [
        windows.channels[i]["unit"] for i in indices
    ]
    np.testing.assert_array_equal(relay.x[-1], expected[-1][:, indices])
    np.testing.assert_array_equal(relay.x[1:3], expected[1:3][:, :, indices])
    with pytest.raises(TypeError, match="order"):
        windows.relay(windows.cubicles[0])
    with pytest.raises(ValueError, match="order"):
        windows.relay(windows.cubicles[0], order="guess")
    with pytest.raises(KeyError, match="Bus_1_Line_a"):
        windows.relay("1", order=order)
    with pytest.raises(RuntimeError, match="slice"):
        np.asarray(relay.x)


def test_read_labels_uses_native_arrow_file_and_preserves_metadata(partition, monkeypatch):
    raw, _ = partition
    labels = pd.DataFrame(
        {"sample_id": pd.array([8, 8, 5, None], dtype="Int64")}, index=[11, 12, 2, 3]
    )
    labels.attrs["source"] = "fixture"
    labels.to_parquet(sidecars_for(raw)["y"])
    read_table = pq.read_table
    sources = []

    def check_native_source(source, *args, **kwargs):
        assert isinstance(source, OSFile)
        sources.append(source)
        return read_table(source, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", check_native_source)
    observed = open_windows(raw).labels
    pd.testing.assert_frame_equal(observed, labels.reset_index(drop=True))
    assert observed.attrs == labels.attrs
    assert len(sources) == 1 and sources[0].closed


def test_discovery_and_explicit_raw(partition):
    raw, _ = partition
    raw.with_name("X_other_local.raw").touch()
    assert open_windows(raw.parent).x.shape == (4, 3, 12)
    raw.with_name("X_other.raw").touch()
    with pytest.raises(ValueError, match="X_test.raw"):
        open_windows(raw.parent)
    assert open_windows(raw).x.shape == (4, 3, 12)
    with pytest.raises(ValueError, match="global"):
        open_windows(raw.with_name("X_other_local.raw"))


def test_historical_timing_keeps_unknown_fields_unknown(partition):
    raw, _ = partition
    windows = open_windows(raw)
    assert windows.timing["window_samples"] == 3
    assert windows.timing["window_seconds"] == 0.03
    assert windows.timing["sampling_frequency_hz"] == 100
    assert windows.timing["nominal_frequency_hz"] is None
    assert windows.timing["step_seconds"] is None
    assert windows.timing["alignment"] is None
    assert windows.timing["offset_samples"] is None
    assert windows.relay(windows.cubicles[0], order="current-first").timing is windows.timing
    with pytest.raises(TypeError):
        windows.timing["step_seconds"] = 0.005


def test_timing_descriptor_must_agree_with_the_recording(partition):
    from types import SimpleNamespace

    from gridwaveforms.timing import resolve_timing

    raw, _ = partition
    cfg = SimpleNamespace(
        window_extraction=SimpleNamespace(window_length=None, window_cycles=1.5, step_length_seconds=0.01),
        dataset=SimpleNamespace(sampling_frequency=100, frequency=50),
    )
    timing = resolve_timing(cfg).metadata()
    files = sidecars_for(raw)
    meta = json.loads(files["meta"].read_text())
    meta["timing"] = timing
    files["meta"].write_text(json.dumps(meta))
    assert dict(open_windows(raw).timing) == timing
    timing["step_samples"] = 2
    files["meta"].write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="effective sample geometry"):
        open_windows(raw)


@pytest.mark.parametrize(
    "bad, message",
    [
        ("manifest", "complete"),
        ("shape", "shape"),
        ("dtype", "dtype"),
        ("raw", "bytes"),
        ("labels", "rows"),
        ("hash", "hash"),
        ("version", "contract_version"),
        ("absent", "parquet"),
        ("clock", "sampling"),
        ("index", "index"),
    ],
)
def test_invalid_partition(partition, bad, message):
    raw, _ = partition
    files = sidecars_for(raw)
    manifest = json.loads(files["manifest"].read_text())
    meta = json.loads(files["meta"].read_text())
    if bad == "manifest":
        manifest["status"] = "building"
    elif bad == "shape":
        meta["shape"] = [2, 6, 12]
    elif bad == "dtype":
        meta["dtype"] = "int32"
    elif bad == "raw":
        raw.write_bytes(b"")
    elif bad == "labels":
        pd.DataFrame({"sample_id": [1]}).to_parquet(files["y"])
    elif bad == "hash":
        meta["feature_names"].reverse()
    elif bad == "version":
        manifest["config_fingerprint"]["contract_version"] = "2.0.0"
    elif bad == "absent":
        files["y"].unlink()
    elif bad == "clock":
        manifest["config_fingerprint"]["sampling_frequency"] = 200
    else:
        meta["channels"][0]["index"] = 1
    files["manifest"].write_text(json.dumps(manifest))
    files["meta"].write_text(json.dumps(meta))
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        open_windows(raw)


def test_labels_load_on_first_access_and_relay_reads_bounded_regions(
    partition, monkeypatch
):
    raw, expected = partition
    reads = []

    def counted_read(path):
        reads.append(path)
        return read_local_parquet(path)

    monkeypatch.setattr("gridwaveforms.reader.read_local_parquet", counted_read)
    windows = open_windows(raw)
    relay = windows.relay(windows.cubicles[1], order="current-first")
    assert reads == []
    idx = [3, 5, 1, 9, 11, 7]
    np.testing.assert_array_equal(
        relay.x[::-1, ::-1, 1:4], expected[::-1, ::-1][:, :, idx[1:4]]
    )
    np.testing.assert_array_equal(relay.x[2, 0, -1], expected[2, 0, idx[-1]])
    monkeypatch.setattr("gridwaveforms.windows.local_view.MAX_BATCH_GIB", 0)
    with pytest.raises(MemoryError, match="fewer windows"):
        relay.x[:]
    assert np.shares_memory(relay.x[:, :, 0], windows.x)
    assert relay.labels is windows.labels
    assert reads == [sidecars_for(raw)["y"]]


@pytest.mark.parametrize("missing", ["channels", "unit"])
def test_historical_physical_descriptors(partition, missing):
    raw, _ = partition
    files = sidecars_for(raw)
    meta = json.loads(files["meta"].read_text())
    names = [
        f"{d['cubicle']}_{'cur' if d['quantity'] == 'I' else 'vol'}_{d['phase']}_{d['unit']}"
        for d in meta["channels"]
    ]
    meta["feature_names"] = names
    if missing == "channels":
        del meta["channels"]
    else:
        for descriptor in meta["channels"]:
            descriptor.pop("unit")
    files["meta"].write_text(json.dumps(meta))
    manifest = json.loads(files["manifest"].read_text())
    del manifest["config_fingerprint"]["profile"]
    manifest["feature_hash"] = feature_hash_from_meta(str(raw))
    files["manifest"].write_text(json.dumps(manifest))
    relay = open_windows(raw).relay("Bus_1_Line_a", order="voltage-first")
    assert [d["unit"] for d in relay.channels] == ["V"] * 3 + ["A"] * 3


def test_empty_complete_set_preserves_axes(partition):
    raw, _ = partition
    files = sidecars_for(raw)
    raw.write_bytes(b"")
    meta = json.loads(files["meta"].read_text())
    meta["shape"][0] = 0
    files["meta"].write_text(json.dumps(meta))
    manifest = json.loads(files["manifest"].read_text())
    manifest["shape"]["n"] = 0
    files["manifest"].write_text(json.dumps(manifest))
    pd.read_parquet(files["y"]).iloc[:0].to_parquet(files["y"])
    windows = open_windows(raw)
    assert windows.x.shape == (0, 3, 12) and not windows.x.flags.writeable
    assert windows.relay(windows.cubicles[0], order="current-first").x[:].shape == (
        0,
        3,
        6,
    )
    assert windows.labels.empty


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("unit", "kA", "unit"),
        ("unit", None, "unit"),
        ("phase", "L1", "Duplicate"),
        ("quantity", "I0", "missing"),
    ],
)
def test_global_preserves_native_descriptors_and_checks_only_selected_relay(
    partition, field, value, error
):
    raw, _ = partition
    path = sidecars_for(raw)["meta"]
    meta = json.loads(path.read_text())
    meta["channels"][0][field] = value
    if field == "quantity":
        meta["channels"][0]["phase"] = "L0"
    path.write_text(json.dumps(meta))
    windows = open_windows(raw)
    assert windows.channels[0][field] == value
    assert windows.relay("Bus_1_Line_b", order="voltage-first").x.shape == (4, 3, 6)
    with pytest.raises(ValueError, match=error):
        windows.relay("Bus_1_Line_a", order="voltage-first")
