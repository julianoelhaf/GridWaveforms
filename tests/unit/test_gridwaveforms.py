"""The public and historical imports share object identity and data semantics."""

import pytest

import gridwaveforms as gw
from gridwaveforms.create_windows import create_windows
from gridwaveforms.example import build_example
from psp_helper import api, channel_layout, contract_check, example, field
from psp_helper.create_windows import create_windows as original_create_windows
from psp_helper.io import feature_meta


def test_public_api_exposes_the_original_readers_and_producer():
    assert gw.channel_indices is channel_layout.channel_indices
    assert gw.contract_version is contract_check.contract_version
    assert gw.load_feature_metadata is feature_meta.load_feature_metadata
    assert gw.load_local_windowed_dataset is api.load_local_windowed_dataset
    assert gw.load_windowed_dataset is api.load_windowed_dataset
    assert gw.read_rte_csv is field.read_rte_csv
    assert gw.read_socal_capture is field.read_socal_capture
    assert gw.sidecars_for is contract_check.sidecars_for
    assert gw.validate_window_set is contract_check.validate_window_set
    assert gw.validate_windows_dir is contract_check.validate_windows_dir
    assert build_example is example.build_example
    assert create_windows is original_create_windows


def test_field_reader_returns_a_record_usable_through_both_imports(tmp_path):
    path = tmp_path / "capture.csv"
    path.write_text("ia\n5\n9\n")
    record = gw.read_rte_csv(
        path, channels={"I_A": "ia"}, units={"I_A": "counts"}, sampling_frequency=6400
    )
    assert type(record) is gw.FieldRecord is field.FieldRecord
    assert record.window(0, 2)["I_A"].tolist() == [5, 9]


def test_optional_ml_entry_points_share_classes_and_factories():
    pytest.importorskip("torch")
    from gridwaveforms import data
    from psp_helper.data import dataloader, windowed_memmap_dataset

    assert data.WindowedMemmapDataset is windowed_memmap_dataset.WindowedMemmapDataset
    assert data.make_dataloader is dataloader.make_dataloader
    assert data.make_dataloader_from_config is dataloader.make_dataloader_from_config
