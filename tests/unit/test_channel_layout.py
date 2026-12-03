"""Channel selection by physical quantity and the positional channel constants.

Expected indices are written out from the PROTECT-90 documentation (per relay: three phase
currents, then three phase voltages), so these tests share no index arithmetic with the
code under test.
"""
import pytest

from gridwaveforms import constants
from gridwaveforms.channel_layout import (
    channel_indices,
    check_relay_block_layout,
    relay_block_cubicles,
)
from gridwaveforms.create_windows import FEATURE_GROUP_PATTERNS
from gridwaveforms.windows_helper import build_feature_groups

PROTECT90_RELAYS = [
    "Bus_1_Line_01_02A",
    "Bus_1_Line_01_02B",
    "Bus_2_Line_01_02A",
    "Bus_2_Line_01_02B",
    "Bus_2_Line_02_03A",
    "Bus_2_Line_02_03B",
    "Bus_3_Line_02_03A",
    "Bus_3_Line_02_03B",
]
SUFFIXES = ["cur_L1_A", "cur_L2_A", "cur_L3_A", "vol_L1_V", "vol_L2_V", "vol_L3_V"]
PROTECT90_NAMES = [f"{relay}_{suffix}" for relay in PROTECT90_RELAYS for suffix in SUFFIXES]
EVEMTBENCH_NAMES = [
    f"Bus_1_Line_1-2A_{q}_L{p}_{u}" for q, u in (("Isec", "A"), ("Usec", "V")) for p in (1, 2, 3)
]

# fmt: off
CURRENT_IDX = [0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20,
               24, 25, 26, 30, 31, 32, 36, 37, 38, 42, 43, 44]
VOLTAGE_IDX = [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23,
               27, 28, 29, 33, 34, 35, 39, 40, 41, 45, 46, 47]
# fmt: on


def test_positional_constants_are_current_first():
    assert constants.CURRENT_CHANNELS == [0, 1, 2]
    assert constants.VOLTAGE_CHANNELS == [3, 4, 5]


def test_positional_constants_agree_with_name_based_feature_groups():
    # The window metadata's own "currents"/"voltages" groups must sit where the constants say
    groups = build_feature_groups(PROTECT90_NAMES, FEATURE_GROUP_PATTERNS)
    assert sorted({i % 6 for i in groups["currents"]}) == constants.CURRENT_CHANNELS
    assert sorted({i % 6 for i in groups["voltages"]}) == constants.VOLTAGE_CHANNELS


def test_channel_indices_by_quantity():
    assert channel_indices(PROTECT90_NAMES, quantity="I") == CURRENT_IDX
    assert channel_indices(PROTECT90_NAMES, quantity="V") == VOLTAGE_IDX
    assert channel_indices(EVEMTBENCH_NAMES, quantity="V") == [3, 4, 5]


def test_descriptor_selection_uses_stored_bus_and_quantity():
    channels = [
        {"index": 0, "quantity": "V", "phase": "L1", "bus": 2},
        {"index": 1, "quantity": "I", "phase": "L1", "bus": 2},
        {"index": 2, "quantity": "I", "phase": "L1"},
    ]
    assert channel_indices(channels=channels, phase="L1", bus="2", quantity="I") == [1]
    assert channel_indices(feature_names=EVEMTBENCH_NAMES, quantity="V") == [3, 4, 5]


def test_channel_indices_by_phase_and_bus():
    assert channel_indices(PROTECT90_NAMES, phase="L1") == [
        0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45
    ]
    assert channel_indices(PROTECT90_NAMES, bus="2") == list(range(12, 36))
    assert channel_indices(PROTECT90_NAMES, quantity="V", bus="3") == [39, 40, 41, 45, 46, 47]


def test_channel_indices_follow_names_not_positions():
    voltages_first = [n for n in PROTECT90_NAMES if "_vol_" in n] + [
        n for n in PROTECT90_NAMES if "_cur_" in n
    ]
    assert channel_indices(voltages_first, quantity="V") == list(range(24))


@pytest.mark.parametrize("names", [PROTECT90_NAMES, EVEMTBENCH_NAMES])
def test_layout_check_accepts_current_first_relay_blocks(names):
    check_relay_block_layout(names)


def test_layout_check_rejects_voltage_first_blocks():
    names = [f"Bus_1_Line_01_02A_{s}" for s in SUFFIXES[3:] + SUFFIXES[:3]]
    with pytest.raises(ValueError, match="position 0 of a relay block is I L1"):
        check_relay_block_layout(names)


def test_layout_check_rejects_blocks_spanning_relays():
    names = PROTECT90_NAMES[3:9]
    with pytest.raises(ValueError, match="span several relays"):
        check_relay_block_layout(names)


def test_layout_check_rejects_sequence_channels():
    names = EVEMTBENCH_NAMES + ["Bus_1_Line_1-2A_I0_L0_A", "Bus_1_Line_1-2A_U0_L0_V"]
    with pytest.raises(ValueError, match="do not split into blocks"):
        check_relay_block_layout(names)


# --------------------------------------------------------------------------- #
# relay_block_cubicles: per-relay blocks for the local view, order within a relay free
# --------------------------------------------------------------------------- #
def test_relay_blocks_are_the_relays():
    assert relay_block_cubicles(PROTECT90_NAMES) == PROTECT90_RELAYS
    assert relay_block_cubicles(EVEMTBENCH_NAMES) == ["Bus_1_Line_1-2A"]


def test_relay_blocks_allow_voltages_first_within_a_relay():
    voltages_first = [
        f"{relay}_{suffix}" for relay in PROTECT90_RELAYS for suffix in SUFFIXES[3:] + SUFFIXES[:3]
    ]
    assert relay_block_cubicles(voltages_first) == PROTECT90_RELAYS


def test_relay_blocks_reject_all_currents_before_all_voltages():
    # 48 features, so the count alone looks fine; the first block holds two relays' currents
    names = [n for n in PROTECT90_NAMES if "_cur_" in n] + [n for n in PROTECT90_NAMES if "_vol_" in n]
    with pytest.raises(ValueError, match="span several relays"):
        relay_block_cubicles(names)


def test_relay_blocks_reject_zero_sequence_layout():
    # 3 cubicles x 8 channels = 24 features, a multiple of six
    names = [
        f"Bus_1_Line_1-{k}A_{suffix}"
        for k in (2, 3, 4)
        for suffix in [s.replace("cur", "Isec").replace("vol", "Usec") for s in SUFFIXES]
        + ["I0_L0_A", "U0_L0_V"]
    ]
    with pytest.raises(ValueError, match="span several relays"):
        relay_block_cubicles(names)


def test_relay_blocks_reject_a_block_without_three_phase_voltages():
    names = EVEMTBENCH_NAMES[:5] + ["Bus_1_Line_1-2A_Isec_L1_A"]  # I L1 twice, no V L3
    with pytest.raises(ValueError, match="not the three phase currents and three phase voltages"):
        relay_block_cubicles(names)
