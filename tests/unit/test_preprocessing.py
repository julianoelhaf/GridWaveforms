# tests/test_preprocessing.py

import logging
from types import SimpleNamespace

import pytest

from gridwaveforms import preprocessing


def test_get_preprocessor_exact_match_protect90():
    fn = preprocessing.get_preprocessor("hv_double_line_90kv")
    assert fn is preprocessing.run_preprocessing_protect90


def test_get_preprocessor_exact_match_evemtbench():
    fn = preprocessing.get_preprocessor("ehv_ieee39_transmission_345kv")
    assert fn is preprocessing.run_preprocessing_evemtbench


def test_get_preprocessor_variant_match_substring():
    # Variant name that contains the base topology string
    topo = "test_hv_double_line_90kv_debug"
    fn = preprocessing.get_preprocessor(topo)
    assert fn is preprocessing.run_preprocessing_protect90


def test_get_preprocessor_unknown_topology_raises():
    with pytest.raises(ValueError) as excinfo:
        preprocessing.get_preprocessor("completely_unknown_topology")

    msg = str(excinfo.value)
    # Check that it mentions the unknown topology and known base names
    assert "completely_unknown_topology" in msg
    for base in preprocessing._BASE_PREPROCESSORS.keys():
        assert base in msg


def test_main_dispatches_to_selected_preprocessor(monkeypatch, caplog):
    """
    Test the main() logic without invoking Hydra.

    We use main.__wrapped__ to call the original function body directly and
    monkeypatch get_preprocessor so we don't run the heavy real pipelines.
    """
    called = {}

    def fake_preproc(config):
        called["config"] = config

    # Ensure our fake preprocessor is used
    monkeypatch.setattr(preprocessing, "get_preprocessor", lambda topo: fake_preproc)

    # Minimal config-like object: just needs .dataset.topology
    cfg = SimpleNamespace(dataset=SimpleNamespace(topology="hv_double_line_90kv"))

    caplog.set_level(logging.INFO)

    # hydra.main wraps the original function; __wrapped__ is the real body
    preprocessing.main.__wrapped__(cfg)

    # Our fake preprocessor should have been called with the same config
    assert called["config"] is cfg

    # Logging should indicate the pipeline ran to completion
    assert "Completed preprocessing" in caplog.text
