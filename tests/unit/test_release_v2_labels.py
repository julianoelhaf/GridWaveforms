"""The windowing tool reads the EvEMTBench 2.0 label file as published (DATA-02).

The 2.0 release ships ``labels/labels.csv`` whose FIRST column is
``general/result_file_path`` (a string), not the integer simulation id. With the 1.x
``index_col: ""`` the loaders index by that first column, so windowing matched 0 of 24
labels in smoke job 4991584. The ``*_v2`` dataset configs set
``index_col: general/sim_idx`` and ``labels_filename: labels.csv``; these tests pin that
through the real Hydra configs and the loaders ``create_windows`` / ``create_line_windows``
use.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from gridwaveforms.create_line_windows import load_labels_indexed
from gridwaveforms.io.registry import get_loader_for_config

_REPO = Path(__file__).resolve().parents[2]

# sim_idx deliberately differs from the row order and from the 0..n-1 range, so an
# index built from the row position or the first column cannot pass by accident.
_SIM_IDX = [7, 3, 12]


def _write_release_labels(path: Path) -> None:
    """Write a labels.csv shaped like the 2.0 release (result_file_path first)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "general/result_file_path": [f"data/result{i}.csv" for i in _SIM_IDX],
            "general/sim_idx": _SIM_IDX,
            "events/event_type": ["fault", "no_event", "fault"],
        }
    ).to_csv(path, index=False)


def _compose(dataset: str, root: Path, extra: tuple[str, ...] = ()):
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(_REPO / "src" / "gridwaveforms" / "conf"), version_base=None):
            return compose(
                config_name="main-config.yaml",
                overrides=[
                    f"dataset={dataset}",
                    f"paths.benchmark_root={root}",
                    f"paths.multi_grid_root={root}",
                    *extra,
                ],
            )
    finally:
        GlobalHydra.instance().clear()


# Datasets windowed by create_windows (global view) -> loader from the registry.
_GLOBAL_V2 = [
    "hv_double_line_110kv_v2",
    "hv_testgrid_110kv_v2",
    "ehv_ieee39_transmission_345kv_v2",
    "mv_cigre_distribution_20kv_v2",
]
# multi_grid templates windowed by create_line_windows (line view).
_MULTI_GRID_V2 = [
    "mv_template_20kv_v2",
    "hv_template_110kv_v2",
    "ehv_template_345kv_v2",
]


@pytest.mark.parametrize("dataset", _GLOBAL_V2 + _MULTI_GRID_V2)
def test_v2_config_points_at_release_labels(dataset, tmp_path):
    cfg = _compose(dataset, tmp_path)
    assert cfg.dataset.labels_filename == "labels.csv"
    assert cfg.dataset.index_col == "general/sim_idx"


@pytest.mark.parametrize("dataset", _GLOBAL_V2)
def test_create_windows_loader_indexes_release_labels_by_sim_idx(dataset, tmp_path):
    cfg = _compose(dataset, tmp_path)
    ds = cfg.dataset
    _write_release_labels(
        Path(ds.raw_directory) / ds.raw_foldername / ds.labels_foldername / "labels.csv"
    )

    labels = get_loader_for_config(cfg).load_labels()

    assert labels.index.name == "general/sim_idx"
    assert list(labels.index) == _SIM_IDX
    assert pd.api.types.is_integer_dtype(labels.index)
    assert labels.loc[3, "general/result_file_path"] == "data/result3.csv"
    assert labels.loc[3, "events/event_type"] == "no_event"


def test_v1_index_col_on_release_labels_is_the_path_column(tmp_path):
    """Regression witness: the 1.x ``index_col: ""`` indexes by the path string (0 matches)."""
    cfg = _compose("hv_double_line_110kv_v2", tmp_path, extra=("dataset.index_col=''",))
    ds = cfg.dataset
    _write_release_labels(
        Path(ds.raw_directory) / ds.raw_foldername / ds.labels_foldername / "labels.csv"
    )

    labels = get_loader_for_config(cfg).load_labels()

    assert labels.index.name == "general/result_file_path"
    assert not set(_SIM_IDX) & set(labels.index)


@pytest.mark.parametrize("dataset", _MULTI_GRID_V2)
def test_line_view_finds_release_labels_csv(dataset, tmp_path):
    cfg = _compose(dataset, tmp_path)
    ds = cfg.dataset
    _write_release_labels(
        Path(ds.raw_directory) / ds.raw_foldername / ds.labels_foldername / "labels.csv"
    )

    labels = load_labels_indexed(cfg)

    assert list(labels.index) == _SIM_IDX
    assert labels.loc[12, "general/result_file_path"] == "data/result12.csv"
