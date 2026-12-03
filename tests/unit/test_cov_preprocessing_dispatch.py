"""Dispatch table checks for ``gridwaveforms.preprocessing`` (topology -> pipeline)."""

import pytest

from gridwaveforms import preprocessing
from gridwaveforms.families import DatasetFamily, dataset_family


@pytest.mark.parametrize(
    "topology, expected_fn, expected_family",
    [
        ("hv_double_line_90kv", "run_preprocessing_protect90", DatasetFamily.PROTECT90),
        ("ehv_ieee39_transmission_345kv", "run_preprocessing_evemtbench", DatasetFamily.EVEMTBENCH),
        ("hv_double_line_110kv", "run_preprocessing_evemtbench", DatasetFamily.EVEMTBENCH),
        ("hv_testgrid_110kv", "run_preprocessing_evemtbench", DatasetFamily.EVEMTBENCH),
        (
            "mv_cigre_distribution_20kv",
            "run_preprocessing_evemtbench_cigre_mv",
            DatasetFamily.EVEMTBENCH,
        ),
        ("mini_mv_cigre_distribution_20kv_debug", "run_preprocessing_evemtbench_cigre_mv",
         DatasetFamily.EVEMTBENCH),
    ],
)
def test_every_topology_dispatches_to_its_family_pipeline(topology, expected_fn, expected_family):
    assert preprocessing.get_preprocessor(topology).__name__ == expected_fn
    assert dataset_family(topology) is expected_family


def test_base_table_covers_exactly_the_shipped_topologies():
    assert set(preprocessing._BASE_PREPROCESSORS) == {
        "hv_double_line_90kv",
        "ehv_ieee39_transmission_345kv",
        "hv_double_line_110kv",
        "hv_testgrid_110kv",
        "mv_cigre_distribution_20kv",
    }
