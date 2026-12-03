"""Coverage for ``gridwaveforms.schemas.events`` -- the label records the store persists.

Pins the human-readable renderings (used in logs and reports) and the
immutability of episode labels, which the episode store relies on when it
flattens and rebuilds them.
"""

from __future__ import annotations

import dataclasses

import pytest

from gridwaveforms.schemas.enums import (
    EventFamily,
    EventType,
    FaultCategory,
    PhaseTag,
    SwitchCategory,
    WindowStatus,
)
from gridwaveforms.schemas.events import EpisodeLabels, WindowLabels, _format_label


def _episode(**overrides) -> EpisodeLabels:
    base = dict(
        sample_id=12,
        event_type=EventType.flt_2phg_shc,
        event_family=EventFamily.FAULT,
        t_event_start=1.23456,
        t_event_end=1.3,
        fault_category=FaultCategory.SHORT_CIRCUIT,
        is_grounded=1,
        phase_select=PhaseTag.AB,
        phase_A=1, phase_B=1, phase_C=0,
        fault_line="MainLn1-2A",
        fault_location=37.4,
        r_fault_shc=0.5, r_fault_hif=None,
        is_arc=1, iflt_duration=None,
        switch_category=None, switch_target_bus=None, switch_action=None,
    )
    base.update(overrides)
    return EpisodeLabels(**base)


def _window(**overrides) -> WindowLabels:
    base = dict(
        sample_id=12, window_idx=4, window_start_time=1.2, window_duration=0.05,
        event_type=EventType.flt_2phg_shc, event_family=EventFamily.FAULT,
        status=WindowStatus.IN_FAULT, dt_start=-0.0346, overlap_ratio=0.75,
        y_event_present=1, y_fault_present=1,
        y_fault_category=FaultCategory.SHORT_CIRCUIT, y_is_grounded=1,
        y_phase_A=1, y_phase_B=0, y_phase_C=1,
        y_fault_line="MainLn1-2A", y_fault_location=37.4,
        y_switch_present=0, y_switch_category=None,
        y_switch_target_bus=None, y_switch_action=None,
    )
    base.update(overrides)
    return WindowLabels(**base)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("flt_2phg_shc", "Flt 2Phg Shc"),
        (WindowStatus.IN_FAULT, "In Fault"),
        (EventFamily.UNKNOWN, "Other"),
        (None, "-"),
        ("", ""),
    ],
)
def test_format_label(value, expected):
    assert _format_label(value) == expected


def test_episode_labels_are_frozen():
    ep = _episode()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ep.sample_id = 99  # type: ignore[misc]


def test_episode_str_for_fault():
    s = str(_episode())
    assert s.startswith(f"Episode 12: {EventType.flt_2phg_shc.label} (Family: fault)")
    assert "Start 1.2346s" in s
    assert "Phase AB" in s
    assert "Grounded: Yes, Arc: Yes" in s
    assert s.endswith("Line: MainLn1-2A @ 37.4%")


@pytest.mark.parametrize(
    "is_grounded, is_arc, expected",
    [(0, 0, "Grounded: No, Arc: No"), (None, None, "Grounded: -, Arc: -")],
)
def test_episode_str_tristate_flags(is_grounded, is_arc, expected):
    assert expected in str(_episode(is_grounded=is_grounded, is_arc=is_arc))


def test_episode_str_for_non_fault():
    s = str(_episode(
        event_type=EventType.no_event, event_family=EventFamily.NORMAL,
        fault_category=None, is_grounded=None, phase_select=None,
        phase_A=0, phase_B=0, phase_C=0, fault_line=None, fault_location=None,
        is_arc=None,
    ))
    assert "(Family: normal)" in s
    assert "Phase n/a" in s
    assert "Line: - @ -" in s


def test_window_str_for_fault_window():
    s = str(_window())
    assert s.startswith("Window 4 (Sample 12) | Detected | ")
    assert "(Fault)" in s
    assert "Status: In Fault" in s
    assert "Δt=-0.0346s, Overlap=0.75" in s
    assert "Fault: yes [Shc], Phases: AC, Loc: 37.4%" in s
    assert s.endswith("Switch: none")


def test_window_str_for_clean_window():
    s = str(_window(
        event_type=EventType.no_event, event_family=EventFamily.NORMAL,
        status=WindowStatus.CLEAN, y_event_present=0, y_fault_present=0,
        y_fault_category=None, y_is_grounded=None,
        y_phase_A=None, y_phase_B=None, y_phase_C=None,
        y_fault_line=None, y_fault_location=None,
    ))
    assert "| Clean |" in s
    assert "Status: Clean" in s
    assert "Fault: no [-], Phases: –, Loc: –" in s


def test_window_str_for_switch_window():
    s = str(_window(
        event_type=EventType.switch_cap_on, event_family=EventFamily.SWITCHING,
        status=WindowStatus.SWITCH_EVENT, y_fault_present=0, y_fault_category=None,
        y_phase_A=0, y_phase_B=0, y_phase_C=0, y_fault_location=None,
        y_switch_present=1, y_switch_category=SwitchCategory.CAPACITOR,
        y_switch_target_bus="Bus_7", y_switch_action="on",
    ))
    assert "Switch: capacitor (on) @ Bus_7" in s
    assert "Status: Switch Event" in s


def test_window_str_for_switch_without_details():
    s = str(_window(y_switch_present=1, y_switch_category=None,
                    y_switch_target_bus=None, y_switch_action=None))
    assert s.endswith("Switch: unknown (-) @ -")
