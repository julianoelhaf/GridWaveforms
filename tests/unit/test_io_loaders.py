import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pandas as pd
import os

from gridwaveforms.io.pf_loader_protect90 import PFLoaderProtect90


@pytest.fixture
def mock_config(tmp_path):
    config = SimpleNamespace()
    config.dataset = SimpleNamespace()

    config.dataset.topology = "test_topology"

    # OS-independent path using tmp_path fixture
    config.dataset.dataset_directory = tmp_path / "test_dir"
    config.dataset.tmp_data_directory = tmp_path / "test_stub"

    config.dataset.labels_filename = "labels.csv"
    config.dataset.seperator = ","
    config.dataset.encoding = "utf-8"
    config.dataset.decimal = "."
    config.dataset.index_col = "sample_id"
    config.dataset.sampling_frequency = 1000

    return config


def test_loader_90kv_metadata(mock_config):
    loader = PFLoaderProtect90(mock_config)
    meta = loader.load_metadata()
    assert meta["topology"] == "test_topology"
    assert meta["sampling_frequency"] == 1000


@patch("pandas.read_csv")
@patch("os.path.join")
def test_loader_90kv_load_labels(mock_join, mock_read_csv, mock_config):
    mock_join.return_value = "/tmp/test_stub/labels.csv"

    mock_read_csv.return_value = pd.DataFrame({"sample_id": [1, 2], "label": [0, 1]})

    loader = PFLoaderProtect90(mock_config)
    labels = loader.load_labels()

    mock_read_csv.assert_called_once()
    assert isinstance(labels, pd.DataFrame)


def test_loader_90kv_load_labels_filenotfound(mock_config):
    loader = PFLoaderProtect90(mock_config)
    with patch("pandas.read_csv", side_effect=FileNotFoundError):
        with pytest.raises(FileNotFoundError):
            loader.load_labels()
