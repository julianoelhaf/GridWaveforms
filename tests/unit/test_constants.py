import pytest
import re
from gridwaveforms import constants


def test_indices_are_integers():
    assert isinstance(constants.FAULT, int)
    assert isinstance(constants.FAULT_TARGET, int)
    assert isinstance(constants.FAULT_LOCATION, int)
    assert isinstance(constants.PHASE_SELECT, int)
    assert isinstance(constants.SAMPLE_ID, int)
    assert isinstance(constants.SC_TYPE, int)


def test_channel_lists():
    assert isinstance(constants.VOLTAGE_CHANNELS, list)
    assert isinstance(constants.CURRENT_CHANNELS, list)
    assert all(isinstance(x, int) for x in constants.VOLTAGE_CHANNELS)
    assert all(isinstance(x, int) for x in constants.CURRENT_CHANNELS)
    assert len(constants.VOLTAGE_CHANNELS) == 3
    assert len(constants.CURRENT_CHANNELS) == 3


def test_label_mappings():
    mappings = constants.LABEL_MAPPINGS
    assert "FAULT" in mappings
    assert "FAULT_TARGET" in mappings
    # Check structure: (index, type)
    index, dtype = mappings["FAULT"]
    assert index == constants.FAULT
    assert dtype == int


def test_fault_classes_mapping():
    fc = constants.FAULT_CLASSES
    # Check a few known mappings
    # (SC_TYPE=0 (3-ph), PHASE_SELECT=0) -> 1
    assert fc[(0, 0)] == 1
    # Check types
    assert all(isinstance(k, tuple) for k in fc.keys())
    assert all(isinstance(v, int) for v in fc.values())


def test_fault_id_to_label():
    labels = constants.FAULT_ID_TO_LABEL
    assert 0 in labels
    assert labels[0] == "no_fault"
    assert 1 in labels
    assert labels[1] == "flt_1phg_shc_AG"
    assert 10 in labels


def test_pf_subcol_regex():
    regex = constants.PF_SUBCOL_REGEX

    # Valid examples
    match1 = regex.match("n:U:bus1:A in kV")
    assert match1 is not None
    assert match1.group("prefix") == "n"
    assert match1.group("quantity") == "U"
    assert match1.group("bus") == "bus1"
    assert match1.group("phase") == "A"
    assert match1.group("unit") == "kV"

    match2 = regex.match("m:I0:bus2 in kA")
    assert match2 is not None
    assert match2.group("quantity") == "I0"

    # Invalid examples
    assert regex.match("x:U:bus1:A in kV") is None  # invalid prefix
    assert regex.match("n:Z:bus1:A in kV") is None  # invalid quantity
    assert regex.match("n:U:bus3:A in kV") is None  # invalid bus


def test_basic_maps():
    assert constants.QUANTITY_MAP["U"] == "Usec"
    assert constants.PHASE_MAP["A"] == "L1"
    assert constants.BUS_IDS == {"bus1", "bus2"}
    assert constants.UNIT_ALLOWED == {"kV", "kA"}
