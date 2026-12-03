"""Unit tests for event-type / family / window-label logic in windows_helper.

These tests pin the behavior of "No Event" episodes: they must resolve to
EventType.no_event, map to EventFamily.NORMAL, and produce CLEAN windows with
y_event_present == 0. Tests #2 and #3 fail against the previous
EventType.noEvent -> EventFamily.UNKNOWN mapping (which mislabeled every
no-event window as event-present) and pass after the fix.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from gridwaveforms.schemas.enums import EventFamily, EventType, PhaseTag, WindowStatus
from gridwaveforms.schemas.events import EpisodeLabels
from gridwaveforms.windows_helper import (
    _assign_window_label,
    _event_family_from_type,
    _event_type_from_str,
    _phases_from_select,
)


@pytest.fixture
def mock_config():
    """Minimal config: topology drives label-column lookup; sampling_frequency
    drives the EPSILON used in window labeling."""
    config = SimpleNamespace()
    config.dataset = SimpleNamespace()
    config.dataset.topology = "hv_testgrid_110kv"
    config.dataset.sampling_frequency = 9600
    return config


def _make_episode(event_type: EventType, t_event_start: float, t_event_end: float) -> EpisodeLabels:
    """Build an EpisodeLabels with the family derived the same way production does."""
    return EpisodeLabels(
        sample_id=0,
        event_type=event_type,
        event_family=_event_family_from_type(event_type),
        t_event_start=t_event_start,
        t_event_end=t_event_end,
        fault_category=None,
        is_grounded=None,
        phase_select=None,
        phase_A=0,
        phase_B=0,
        phase_C=0,
        fault_line=None,
        fault_location=None,
        r_fault_shc=None,
        r_fault_hif=None,
        is_arc=None,
        iflt_duration=None,
        switch_category=None,
        switch_target_bus=None,
        switch_action=None,
    )


def test_noevent_string_parses_to_no_event(mock_config):
    """The raw "NoEvent" label must resolve to EventType.no_event."""
    label_row = {"events/event_type": "NoEvent"}
    assert _event_type_from_str(label_row, mock_config) is EventType.no_event


def test_no_event_family_is_normal():
    """Core regression: no_event must map to NORMAL, not UNKNOWN."""
    assert _event_family_from_type(EventType.no_event) is EventFamily.NORMAL


def test_no_event_windows_are_clean(mock_config):
    """Every window of a no-event episode is CLEAN with y_event_present == 0,
    regardless of where the window falls relative to the (meaningless) interval."""
    # Episode spans [1.0, 1.5]; "event" interval [1.16, 1.5] mimics real data.
    ep = _make_episode(EventType.no_event, t_event_start=1.16, t_event_end=1.5)
    window_length = 0.02

    # windows before, overlapping, and after the nominal interval
    for window_idx, t_window_start in enumerate([1.0, 1.16, 1.3, 1.49]):
        wl = _assign_window_label(ep, window_idx, t_window_start, window_length, mock_config)
        assert wl.status is WindowStatus.CLEAN, f"window @ {t_window_start} not CLEAN"
        assert wl.y_event_present == 0, f"window @ {t_window_start} flagged as event"
        assert wl.y_fault_present == 0
        assert wl.y_switch_present == 0


def test_fault_and_switching_families_unchanged(mock_config):
    """Guard: the family-map edit must not disturb fault/switching behavior."""
    assert _event_family_from_type(EventType.flt_3ph_shc) is EventFamily.FAULT
    assert _event_family_from_type(EventType.switch_gen_trip) is EventFamily.SWITCHING

    # A window sitting fully inside an active fault must be flagged as an event.
    ep = _make_episode(EventType.flt_3ph_shc, t_event_start=1.1, t_event_end=1.5)
    wl = _assign_window_label(ep, 0, 1.3, 0.02, mock_config)
    assert wl.status is not WindowStatus.CLEAN
    assert wl.y_event_present == 1
    assert wl.y_fault_present == 1


# --- Regression + guard for the flt_1phg_hif_w_arc mislabeling -----------------------------
# flt_1phg_hif_w_arc was missing from _FAMILY_MAP / _fault_category_from_event /
# _is_grounded_from_event_type, so it resolved to family "other", category None, and
# (because status keys off family) y_fault_present == 0. These tests pin the fix and a
# general guard so no flt_* event can ever silently fall through again.

from gridwaveforms.windows_helper import (  # noqa: E402
    _fault_category_from_event,
    _is_grounded_from_event_type,
)


def test_hif_with_arc_is_a_grounded_high_impedance_fault():
    et = EventType.flt_1phg_hif_w_arc
    assert _event_family_from_type(et) is EventFamily.FAULT
    assert _fault_category_from_event(et) is not None
    assert _is_grounded_from_event_type(et) == 1


def test_hif_with_arc_window_is_fault_present(mock_config):
    ep = _make_episode(EventType.flt_1phg_hif_w_arc, t_event_start=1.1, t_event_end=1.5)
    wl = _assign_window_label(ep, 0, 1.3, 0.02, mock_config)
    assert wl.y_event_present == 1
    assert wl.y_fault_present == 1  # was 0 before the fix (family UNKNOWN -> status UNKNOWN)


@pytest.mark.parametrize("et", [e for e in EventType if e.value.startswith("flt_")])
def test_every_fault_type_maps_to_fault_family(et):
    """Guard: NO flt_* event may resolve to UNKNOWN/other, and each keeps a category+grounding."""
    assert _event_family_from_type(et) is EventFamily.FAULT
    assert _fault_category_from_event(et) is not None
    assert _is_grounded_from_event_type(et) in (0, 1)


@pytest.mark.parametrize("et", [e for e in EventType if e.value.startswith("switch_")])
def test_every_switch_type_maps_to_switching_family(et):
    assert _event_family_from_type(et) is EventFamily.SWITCHING


# Phase selection guard (2.0 / DATA-04): flt_1phg_hif_w_arc was missing from the
# one-phase set in _phases_from_select and silently got phase bits (0, 0, 0).

# Every fault event_type that occurs in the EvEMTBench 2.0 release labels
# (all 11 subsets; CIGRE MV and Template20kV carry the HIF types).
RELEASE_V2_FAULT_TYPES = {
    "flt_1phg_hif",
    "flt_1phg_hif_w_arc",
    "flt_1phg_incipient",
    "flt_1phg_incipient_w_arc",
    "flt_1phg_shc",
    "flt_1phg_shc_w_arc",
    "flt_2ph_shc",
    "flt_2phg_shc",
    "flt_3ph_shc",
}


def _expected_phase_count(value: str) -> int:
    if value.startswith("flt_1phg"):
        return 1
    if value.startswith("flt_2ph"):
        return 2
    if value.startswith("flt_3ph"):
        return 3
    raise AssertionError(f"no expected phase count for {value}")


def test_release_v2_fault_types_are_known_event_types():
    assert RELEASE_V2_FAULT_TYPES <= {e.value for e in EventType}


@pytest.mark.parametrize("et", [e for e in EventType if e.value.startswith("flt_")])
def test_every_fault_type_gets_phase_bits(et, mock_config):
    """Guard: every flt_* type yields 1 (flt_1phg*), 2 (flt_2ph*) or 3 (flt_3ph*) phase bits."""
    row = pd.Series(
        {"events/event_phase_select_1ph": "B", "events/event_phase_select_2ph": "BC"}
    )
    a, b, c, tag = _phases_from_select(_fault_category_from_event(et), et, row, mock_config)
    assert a + b + c == _expected_phase_count(et.value)
    assert isinstance(tag, PhaseTag)


def test_unknown_fault_type_raises_instead_of_zero_phases(mock_config):
    row = pd.Series(
        {"events/event_phase_select_1ph": "A", "events/event_phase_select_2ph": "AB"}
    )
    with pytest.raises(ValueError, match="no phase rule"):
        _phases_from_select(
            _fault_category_from_event("flt_new_type"), "flt_new_type", row, mock_config
        )
