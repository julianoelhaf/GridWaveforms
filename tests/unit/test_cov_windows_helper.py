"""Coverage tests for the label-derivation and window-geometry logic in windows_helper.

Focus: what a window *is* (start, length in samples, stride, extraction-grid offset) and
what label it gets (status relative to the event onset, fault-line / location / phase
targets). Expected values are written out by hand from the sampling rate, e.g.

    6.4 kHz -> one sample = 156.25 us
    20 ms window  -> 128 samples
    5 ms stride   ->  32 samples (DEFAULT_STRIDE -> no grid offset)
    labelling margin EPSILON at 6.4 kHz = 2 samples = 0.3125 ms

All data is synthetic and tiny.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.constants import DEFAULT_STRIDE, TIME_OUTPUT_NAME
from gridwaveforms.errors import SamplingRateMismatchError
from gridwaveforms.schemas.enums import (
    EventFamily,
    EventType,
    FaultCategory,
    PhaseTag,
    SwitchCategory,
    WindowStatus,
)
from gridwaveforms.schemas.events import EpisodeLabels
from gridwaveforms.windows_helper import (
    EPSILON_FROM_SAMPLING_FREQ,
    LABEL_COLS_BY_TOPOLOGY,
    LabelColumns,
    _assign_window_label,
    _derive_timing_simple,
    _event_family_from_type,
    _event_type_from_str,
    _fault_category_from_event,
    _get_label_cols,
    _get_switch_action_from_event,
    _is_grounded_from_event_type,
    _overlap_length,
    _overlap_ratio,
    _phases_from_select,
    _switch_category_from_event,
    build_feature_groups,
    create_episode_labels,
    create_sliding_windows,
    label_episode_windows_to_df,
    label_margin_s,
)

FS = 6400
DT = 1.0 / FS


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def _cfg(
    *,
    topology: str = "hv_testgrid_110kv",
    fs: int = FS,
    window_length: float = 0.02,
    step: float = 0.005,
    poi: float = 0.08,
    expected_start_time: float = 0.0,
    duration: float = 1.0,
    event_start_column: str = "events/event_start",
):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            topology=topology,
            sampling_frequency=fs,
            expected_start_time=expected_start_time,
            duration=duration,
            event_start_column=event_start_column,
        ),
        window_extraction=SimpleNamespace(
            window_length=window_length,
            step_length_seconds=step,
            period_of_interest=poi,
        ),
    )


def _episode(
    event_type: EventType,
    t_event_start: float,
    t_event_end: float,
    **overrides,
) -> EpisodeLabels:
    fields = dict(
        sample_id=7,
        event_type=event_type,
        event_family=_event_family_from_type(event_type),
        t_event_start=t_event_start,
        t_event_end=t_event_end,
        fault_category=_fault_category_from_event(event_type),
        is_grounded=_is_grounded_from_event_type(event_type),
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
        switch_category=_switch_category_from_event(event_type),
        switch_target_bus=None,
        switch_action=_get_switch_action_from_event(event_type),
    )
    fields.update(overrides)
    return EpisodeLabels(**fields)


def _episode_df(fs: int = FS, n: int = FS, n_features: int = 2) -> pd.DataFrame:
    """One second of synthetic data on the exact grid t_k = k / fs; feature f holds k + 1000*f."""
    k = np.arange(n)
    data = {TIME_OUTPUT_NAME: k / fs}
    for f in range(n_features):
        data[f"F{f}"] = (k + 1000 * f).astype(np.float64)
    return pd.DataFrame(data)


def _evemt_fault_row(**overrides) -> pd.Series:
    row = {
        "events/event_type": "flt_1phg_shc",
        "events/event_start": 0.5,
        "events/event_phase_select_1ph": "B",
        "events/event_phase_select_2ph": np.nan,
        "events/event_target": "MainLn1-2",
        "events/event_flt_target_line_location": 37.5,
        "events/event_flt_shc_resistance": 2.0,
        "events/event_flt_hif_resistance": np.nan,
        "events/event_iflt_arc_on": np.nan,
    }
    row.update(overrides)
    return pd.Series(row)


# --------------------------------------------------------------------------- #
# Label-column lookup and event parsing
# --------------------------------------------------------------------------- #


def test_label_cols_exact_fuzzy_and_default():
    assert _get_label_cols(_cfg(topology="hv_double_line_90kv")).fault_line == "fault_target"
    # substring (variant topology names) resolves to the base schema
    fuzzy = _get_label_cols(_cfg(topology="test_hv_double_line_90kv"))
    assert fuzzy is LABEL_COLS_BY_TOPOLOGY["hv_double_line_90kv"]
    assert fuzzy.fault_location == "sc_location"
    # unknown topology -> default schema
    assert _get_label_cols(_cfg(topology="something_else")) == LabelColumns()


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("switch_inrushLV", EventType.switch_inrush_lv),
        ("switch_inrushHV", EventType.switch_inrush_hv),
        ("NoEvent", EventType.no_event),
        ("flt_2phg_shc", EventType.flt_2phg_shc),
        ("switch_cap_off", EventType.switch_cap_off),
    ],
)
def test_event_type_from_str_evemtbench(raw, expected):
    row = pd.Series({"events/event_type": raw})
    assert _event_type_from_str(row, _cfg()) is expected


def test_event_type_from_str_unknown_raises():
    with pytest.raises(ValueError, match="Unknown EventType: 'flt_bogus'"):
        _event_type_from_str(pd.Series({"events/event_type": "flt_bogus"}), _cfg())


def test_event_type_from_str_protect90_ignores_string_column():
    """PROTECT-90 derives the type from integer sc_type, not from an events/ column."""
    cfg = _cfg(topology="hv_double_line_90kv")
    row = pd.Series({"sc_type": 3.0, "events/event_type": "switch_load_on"})
    assert _event_type_from_str(row, cfg) is EventType.flt_2phg_shc


# --------------------------------------------------------------------------- #
# Family / category / grounding / switching helpers
# --------------------------------------------------------------------------- #


def test_family_and_category_fallbacks_for_plain_strings():
    """The prefix fallback must work for values not in the explicit maps."""
    assert _event_family_from_type("flt_future_type") is EventFamily.FAULT
    assert _event_family_from_type("switch_future_type") is EventFamily.SWITCHING
    assert _event_family_from_type(EventType.unknown) is EventFamily.UNKNOWN

    assert _fault_category_from_event("flt_3ph_hif_new") is FaultCategory.HIGH_IMPEDANCE
    assert _fault_category_from_event("flt_2ph_incipient_new") is FaultCategory.INCIPIENT
    assert _fault_category_from_event("flt_4ph_shc_new") is FaultCategory.SHORT_CIRCUIT
    assert _fault_category_from_event(EventType.switch_load_on) is None

    assert _is_grounded_from_event_type("flt_2phg_new") == 1
    assert _is_grounded_from_event_type("flt_2ph_new") == 0
    assert _is_grounded_from_event_type(EventType.no_event) is None


@pytest.mark.parametrize(
    "et, category, action",
    [
        (EventType.switch_inrush_hv, SwitchCategory.INRUSH, "on"),
        (EventType.switch_cable_off, SwitchCategory.CABLE, "off"),
        (EventType.switch_cap_on, SwitchCategory.CAPACITOR, "on"),
        (EventType.switch_ohl_off, SwitchCategory.OHL, "off"),
        (EventType.switch_motor_start, SwitchCategory.MOTOR_START, "start"),
        (EventType.switch_gen_trip, SwitchCategory.GENERATOR, "trip"),
        (EventType.switch_ibr_trip, SwitchCategory.IBR, "trip"),
        (EventType.flt_3ph_shc, None, None),
    ],
)
def test_switch_category_and_action(et, category, action):
    assert _switch_category_from_event(et) is category
    assert _get_switch_action_from_event(et) == action


def test_derive_timing_simple_per_family():
    cfg = _cfg(fs=6400)
    # fault: lasts until the episode end
    assert _derive_timing_simple(EventFamily.FAULT, 0.5, 1.0, cfg) == 1.0
    # switching: instantaneous, one sample (156.25 us at 6.4 kHz) long
    assert _derive_timing_simple(EventFamily.SWITCHING, 0.5, 1.0, cfg) == pytest.approx(0.5 + 0.00015625)
    # normal/unknown default to the episode end
    assert _derive_timing_simple(EventFamily.NORMAL, 0.5, 1.0, cfg) == 1.0
    assert _derive_timing_simple(EventFamily.UNKNOWN, 0.5, 1.0, cfg) == 1.0


def test_epsilon_table_is_two_samples_for_every_listed_rate():
    for fs, eps in EPSILON_FROM_SAMPLING_FREQ.items():
        assert eps == pytest.approx(2.0 / fs, rel=1e-3), fs


# --------------------------------------------------------------------------- #
# Phase selection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "event_type, sel, expected",
    [
        (EventType.flt_2phg_shc, 0, (1, 1, 0, PhaseTag.AB)),
        (EventType.flt_2phg_shc, 1, (0, 1, 1, PhaseTag.BC)),
        (EventType.flt_2phg_shc, 2, (1, 0, 1, PhaseTag.CA)),
    ],
)
def test_protect90_two_phase_ground_selection(event_type, sel, expected):
    cfg = _cfg(topology="hv_double_line_90kv")
    out = _phases_from_select(FaultCategory.SHORT_CIRCUIT, event_type, pd.Series({"phase_select": sel}), cfg)
    assert out == expected


@pytest.mark.parametrize(
    "event_type, match",
    [
        (EventType.flt_2ph_shc, "2-phase short circuit"),
        (EventType.flt_1phg_shc, "1-phase ground short circuit"),
        (EventType.flt_2phg_shc, "2-phase-to-ground"),
    ],
)
def test_protect90_out_of_range_phase_select_raises(event_type, match):
    cfg = _cfg(topology="hv_double_line_90kv")
    with pytest.raises(ValueError, match=match):
        _phases_from_select(FaultCategory.SHORT_CIRCUIT, event_type, pd.Series({"phase_select": 3}), cfg)


def test_protect90_unsupported_event_for_integer_phase_select_raises():
    cfg = _cfg(topology="hv_double_line_90kv")
    with pytest.raises(ValueError, match="Unsupported event_type"):
        _phases_from_select(
            FaultCategory.HIGH_IMPEDANCE, EventType.flt_1phg_hif, pd.Series({"phase_select": 0}), cfg
        )


@pytest.mark.parametrize(
    "event_type, one, two, expected",
    [
        (EventType.flt_1phg_shc, " a ", None, (1, 0, 0, PhaseTag.A)),
        (EventType.flt_1phg_hif, "B", None, (0, 1, 0, PhaseTag.B)),
        (EventType.flt_1phg_incipient, "c", None, (0, 0, 1, PhaseTag.C)),
        (EventType.flt_1phg_hif_w_arc, "a", None, (1, 0, 0, PhaseTag.A)),
        (EventType.flt_1phg_shc_w_arc, "B", None, (0, 1, 0, PhaseTag.B)),
        (EventType.flt_1phg_incipient_w_arc, "C", None, (0, 0, 1, PhaseTag.C)),
        (EventType.flt_2ph_shc, None, "ab", (1, 1, 0, PhaseTag.AB)),
        (EventType.flt_2ph_shc, None, "BA", (1, 1, 0, PhaseTag.AB)),
        (EventType.flt_2phg_shc, None, "CB", (0, 1, 1, PhaseTag.BC)),
        (EventType.flt_2phg_shc, None, "AC", (1, 0, 1, PhaseTag.CA)),
        (EventType.flt_2ph_shc, None, "CA", (1, 0, 1, PhaseTag.CA)),
    ],
)
def test_string_phase_selectors(event_type, one, two, expected):
    row = pd.Series(
        {"events/event_phase_select_1ph": one, "events/event_phase_select_2ph": two}
    )
    out = _phases_from_select(_fault_category_from_event(event_type), event_type, row, _cfg())
    assert out == expected


def test_string_phase_selector_invalid_raises():
    row = pd.Series({"events/event_phase_select_1ph": "D", "events/event_phase_select_2ph": "AA"})
    with pytest.raises(ValueError, match="Invalid phase_1ph='D'"):
        _phases_from_select(FaultCategory.SHORT_CIRCUIT, EventType.flt_1phg_shc, row, _cfg())
    with pytest.raises(ValueError, match="Invalid phase_2ph='AA'"):
        _phases_from_select(FaultCategory.SHORT_CIRCUIT, EventType.flt_2ph_shc, row, _cfg())


def test_three_phase_and_non_fault_phase_selection():
    row = pd.Series(dtype=object)
    assert _phases_from_select(FaultCategory.SHORT_CIRCUIT, EventType.flt_3ph_shc, row, _cfg()) == (
        1, 1, 1, PhaseTag.ABC,
    )
    assert _phases_from_select(None, EventType.switch_load_on, row, _cfg()) == (0, 0, 0, None)
    # a fault type with no selector rule must fail loudly, not ship zero phase labels
    with pytest.raises(ValueError, match="no phase rule for fault event_type='flt_new_type'"):
        _phases_from_select(FaultCategory.SHORT_CIRCUIT, "flt_new_type", row, _cfg())


# --------------------------------------------------------------------------- #
# Episode labels
# --------------------------------------------------------------------------- #


def test_create_episode_labels_evemtbench_fault():
    cfg = _cfg(expected_start_time=1.0, duration=0.5)
    ep = create_episode_labels(_evemt_fault_row(**{"events/event_start": 1.2}), sample_id=3, config=cfg)
    assert ep.sample_id == 3
    assert ep.event_type is EventType.flt_1phg_shc
    assert ep.event_family is EventFamily.FAULT
    assert ep.fault_category is FaultCategory.SHORT_CIRCUIT
    assert ep.t_event_start == 1.2
    assert ep.t_event_end == pytest.approx(1.5)  # episode end = 1.0 + 0.5
    assert (ep.phase_A, ep.phase_B, ep.phase_C, ep.phase_select) == (0, 1, 0, PhaseTag.B)
    assert ep.is_grounded == 1
    assert ep.fault_line == "MainLn1-2"
    assert ep.fault_location == 37.5
    assert ep.r_fault_shc == 2.0
    assert math.isnan(ep.r_fault_hif)
    assert ep.is_arc == 0  # NaN arc flag -> 0
    assert ep.switch_target_bus is None and ep.switch_action is None


def test_create_episode_labels_arc_flag_is_read():
    ep = create_episode_labels(
        _evemt_fault_row(**{"events/event_type": "flt_1phg_shc_w_arc", "events/event_iflt_arc_on": 1.0}),
        sample_id=0,
        config=_cfg(),
    )
    assert ep.is_arc == 1


def test_create_episode_labels_incipient_duration_clipped_to_episode_end():
    cfg = _cfg(expected_start_time=0.0, duration=1.0)
    row = _evemt_fault_row(
        **{"events/event_type": "flt_1phg_incipient", "events/event_start": 0.5, "events/event_iflt_duration": 0.1}
    )
    ep = create_episode_labels(row, sample_id=0, config=cfg)
    assert ep.t_event_end == pytest.approx(0.6)
    assert ep.iflt_duration == pytest.approx(0.1)

    long_row = row.copy()
    long_row["events/event_iflt_duration"] = 5.0
    assert create_episode_labels(long_row, 0, cfg).t_event_end == pytest.approx(1.0)


def test_create_episode_labels_incipient_without_duration_raises():
    row = _evemt_fault_row(**{"events/event_type": "flt_1phg_incipient"})
    with pytest.raises(ValueError, match="Incipient fault missing required duration"):
        create_episode_labels(row, sample_id=0, config=_cfg())


def test_create_episode_labels_switching_event():
    row = pd.Series(
        {
            "events/event_type": "switch_load_off",
            "events/event_start": 0.25,
            "events/event_target": "Bus7",
        }
    )
    ep = create_episode_labels(row, sample_id=1, config=_cfg(fs=6400))
    assert ep.event_family is EventFamily.SWITCHING
    assert ep.t_event_end == pytest.approx(0.25 + 1 / 6400)
    assert ep.switch_category is SwitchCategory.LOAD
    assert ep.switch_action == "off"
    assert ep.switch_target_bus == "Bus7"
    assert ep.fault_line is None and math.isnan(ep.fault_location)
    assert (ep.phase_A, ep.phase_B, ep.phase_C) == (0, 0, 0)


def test_create_episode_labels_protect90_uses_legacy_columns():
    cfg = _cfg(topology="hv_double_line_90kv", event_start_column="t_evnt_start", expected_start_time=-0.1)
    row = pd.Series(
        {
            "sc_type": 1,
            "phase_select": 2,
            "t_evnt_start": 0.3,
            "fault_target": "Line_1_2_a",
            "sc_location": 80.0,
            "fault_resistance": 0.5,
        }
    )
    ep = create_episode_labels(row, sample_id=11, config=cfg)
    assert ep.event_type is EventType.flt_2ph_shc
    assert ep.phase_select is PhaseTag.CA
    assert ep.is_grounded == 0
    assert ep.fault_line == "Line_1_2_a"
    assert ep.fault_location == 80.0
    assert ep.t_event_end == pytest.approx(0.9)  # -0.1 + 1.0


# --------------------------------------------------------------------------- #
# Overlap helpers
# --------------------------------------------------------------------------- #


def test_overlap_length_and_ratio():
    assert _overlap_length(0.0, 0.02, 0.01, 1.0) == pytest.approx(0.01)
    assert _overlap_length(0.0, 0.02, 0.05, 1.0) == 0.0
    assert _overlap_ratio(0.0, 0.02, 0.015, 1.0) == pytest.approx(0.25)
    assert _overlap_ratio(0.0, 0.02, -1.0, 1.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Window status assignment (6.4 kHz -> EPSILON = 2 samples = 0.3125 ms)
# --------------------------------------------------------------------------- #

W = 0.02  # 128 samples


@pytest.mark.parametrize(
    "t_ws, expected",
    [
        (0.40, WindowStatus.CLEAN),            # ends 80 ms before onset
        (0.4795, WindowStatus.CLEAN),          # ends 0.5 ms before onset
        (0.4900, WindowStatus.FAULT_START),    # onset 10 ms into the window
        (0.4996, WindowStatus.FAULT_START),    # onset 0.4 ms (> 2 samples) into the window
        (0.4999, WindowStatus.IN_FAULT),       # onset only 0.1 ms in -> within the margin
        (0.5100, WindowStatus.IN_FAULT),
        (0.7900, WindowStatus.FAULT_END),      # fault clears 10 ms into the window
        (0.8100, WindowStatus.POST_FAULT),
    ],
)
def test_fault_window_status_sequence(t_ws, expected):
    ep = _episode(EventType.flt_2ph_shc, 0.5, 0.8, fault_line="L1", fault_location=12.0, phase_A=1, phase_B=1)
    wl = _assign_window_label(ep, 0, t_ws, W, _cfg())
    assert wl.status is expected
    fault_present = expected in {
        WindowStatus.FAULT_START,
        WindowStatus.IN_FAULT,
        WindowStatus.FAULT_END,
        WindowStatus.CLEARED_FAULT,
    }
    assert wl.y_fault_present == int(fault_present)
    assert wl.y_event_present == int(expected is not WindowStatus.CLEAN)
    assert wl.y_switch_present == 0
    assert wl.dt_start == pytest.approx(t_ws - 0.5)


def test_fault_shorter_than_window_is_cleared_fault():
    # 5 ms fault fully inside a 20 ms window
    ep = _episode(EventType.flt_1phg_incipient, 0.505, 0.510)
    wl = _assign_window_label(ep, 3, 0.500, W, _cfg())
    assert wl.status is WindowStatus.CLEARED_FAULT
    assert wl.y_fault_present == 1
    assert wl.overlap_ratio == pytest.approx(0.25)
    assert wl.y_fault_category is FaultCategory.INCIPIENT
    assert wl.window_idx == 3 and wl.sample_id == 7


def test_fault_window_targets_carry_line_location_and_phase():
    ep = _episode(
        EventType.flt_1phg_shc, 0.5, 1.0, fault_line="2-5-0", fault_location=63.0, phase_C=1,
    )
    wl = _assign_window_label(ep, 0, 0.51, W, _cfg())
    assert wl.status is WindowStatus.IN_FAULT
    assert wl.y_fault_line == "2-5-0"
    assert wl.y_fault_location == 63.0
    assert (wl.y_phase_A, wl.y_phase_B, wl.y_phase_C) == (0, 0, 1)
    assert wl.y_is_grounded == 1
    assert wl.window_duration == W
    assert wl.window_start_time == 0.51


@pytest.mark.parametrize(
    "t_ws, expected, switch_present",
    [
        (0.40, WindowStatus.CLEAN, 0),
        (0.49, WindowStatus.SWITCH_EVENT, 1),
        (0.4999, WindowStatus.TRANSIENT_STATE, 0),  # onset within the start margin
        (0.55, WindowStatus.TRANSIENT_STATE, 0),
    ],
)
def test_switching_window_status(t_ws, expected, switch_present):
    ep = _episode(EventType.switch_cap_on, 0.5, 0.5 + DT, switch_target_bus="Bus3")
    wl = _assign_window_label(ep, 0, t_ws, W, _cfg())
    assert wl.status is expected
    assert wl.y_switch_present == switch_present
    assert wl.y_fault_present == 0
    assert wl.y_event_present == int(expected is not WindowStatus.CLEAN)
    assert wl.y_switch_category is SwitchCategory.CAPACITOR
    assert wl.y_switch_action == "on"
    assert wl.y_switch_target_bus == "Bus3"


def test_unknown_family_window_is_unknown_event():
    ep = _episode(EventType.unknown, 0.5, 1.0)
    wl = _assign_window_label(ep, 0, 0.1, W, _cfg())
    assert wl.status is WindowStatus.UNKNOWN
    assert wl.y_event_present == 1
    assert wl.y_fault_present == 0


def test_unsupported_family_raises():
    ep = _episode(EventType.flt_3ph_shc, 0.5, 1.0, event_family="martian")
    with pytest.raises(ValueError, match="Unsupported event family"):
        _assign_window_label(ep, 0, 0.1, W, _cfg())


def test_epsilon_follows_9600_hz_rate():
    """At 9.6 kHz the margin is 2 samples = 0.2083 ms: onset 0.25 ms in -> FAULT_START,
    whereas the 6.4 kHz margin (0.3125 ms) would call the same window IN_FAULT."""
    ep = _episode(EventType.flt_3ph_shc, 0.5, 1.0)
    t_ws = 0.5 - 0.00025
    assert _assign_window_label(ep, 0, t_ws, W, _cfg(fs=9600)).status is WindowStatus.FAULT_START
    assert _assign_window_label(ep, 0, t_ws, W, _cfg(fs=6400)).status is WindowStatus.IN_FAULT


def test_epsilon_for_unlisted_rate_is_two_samples():
    # fs = 1 kHz -> 2 samples = 2 ms. Onset 1 ms (one sample) after the window start is inside
    # the inception margin, so the window must be IN_FAULT (as it is at every listed rate).
    ep = _episode(EventType.flt_3ph_shc, 0.5, 1.0)
    wl = _assign_window_label(ep, 0, 0.499, W, _cfg(fs=1000))
    assert wl.status is WindowStatus.IN_FAULT


@pytest.mark.parametrize("fs", sorted(EPSILON_FROM_SAMPLING_FREQ))
def test_label_margin_keeps_the_table_value_of_listed_rates(fs):
    # existing window sets at 6.4/9.6/20 kHz must keep their labels
    assert label_margin_s(fs) == EPSILON_FROM_SAMPLING_FREQ[fs]
    assert label_margin_s(float(fs)) == EPSILON_FROM_SAMPLING_FREQ[fs]


@pytest.mark.parametrize("fs", [1000, 10_000, 12_800])
def test_label_margin_of_unlisted_rate_is_two_samples(fs):
    assert label_margin_s(fs) == pytest.approx(2.0 / fs)


@pytest.mark.parametrize("fs", [0, -6400])
def test_label_margin_needs_a_positive_rate(fs):
    # not a ValueError: per-episode loops would skip every episode instead of stopping
    with pytest.raises(SamplingRateMismatchError, match="must be positive"):
        label_margin_s(fs)


EPS_64 = EPSILON_FROM_SAMPLING_FREQ[6400]


@pytest.mark.parametrize(
    "event_type, t_es, t_ee, expected",
    [
        # onset exactly EPSILON after the window start: not seen in the window
        (EventType.flt_3ph_shc, 0.0 + EPS_64, 1.0, WindowStatus.IN_FAULT),
        (EventType.switch_load_on, 0.0 + EPS_64, 0.0 + EPS_64 + DT, WindowStatus.TRANSIENT_STATE),
        # onset exactly EPSILON before the window end: not seen either
        (EventType.flt_3ph_shc, (0.0 + W) - EPS_64, 1.0, WindowStatus.CLEAN),
        (EventType.switch_load_on, (0.0 + W) - EPS_64, 1.0, WindowStatus.CLEAN),
        # clearing exactly EPSILON before the window end: not seen
        (EventType.flt_3ph_shc, 0.01, (0.0 + W) - EPS_64, WindowStatus.FAULT_START),
        (EventType.flt_3ph_shc, -0.01, (0.0 + W) - EPS_64, WindowStatus.IN_FAULT),
        # clearing exactly EPSILON after the window start: not seen
        (EventType.flt_3ph_shc, -0.01, 0.0 + EPS_64, WindowStatus.POST_FAULT),
        # onset on the margin, clearing inside the window
        (EventType.flt_3ph_shc, 0.0 + EPS_64, 0.01, WindowStatus.FAULT_END),
    ],
)
def test_event_time_exactly_on_margin_counts_as_outside(event_type, t_es, t_ee, expected):
    # Used to match no branch (all comparisons strict) and raise 'Unreachable', which
    # aborted the whole run. The boundaries are built with the labeller's own arithmetic.
    ep = _episode(event_type, t_es, t_ee)
    assert _assign_window_label(ep, 0, 0.0, W, _cfg(fs=6400)).status is expected


@pytest.mark.parametrize("fs", [6400, 9600, 20_000, 1000])
@pytest.mark.parametrize(
    "event_type", [EventType.flt_3ph_shc, EventType.switch_load_on], ids=["fault", "switch"]
)
def test_every_event_position_gets_a_label(fs, event_type):
    # All orderings of onset/clearing against the window edges and margins, including
    # every equality, built with the same float arithmetic as the labeller.
    t_ws = 0.25
    eps = label_margin_s(fs)
    t_we = t_ws + W
    edges = [t_ws, t_ws + eps, t_we - eps, t_we]
    points = sorted(set(edges + [t_ws - 1 / fs, t_we + 1 / fs, (t_ws + t_we) / 2]
                        + [e + d for e in edges for d in (-1e-9, 1e-9)]))
    for t_es in points:
        for t_ee in [p for p in points if p >= t_es]:
            ep = _episode(event_type, t_es, t_ee)
            assert _assign_window_label(ep, 0, t_ws, W, _cfg(fs=fs)).status in set(WindowStatus)


# --------------------------------------------------------------------------- #
# label_episode_windows_to_df
# --------------------------------------------------------------------------- #


def test_label_episode_windows_to_df_dtypes_and_strings():
    ep = _episode(EventType.flt_1phg_shc, 0.5, 1.0, phase_A=1, fault_line="L7", fault_location=50.0)
    starts = [0.40, 0.49, 0.51]
    df = label_episode_windows_to_df(ep, starts, W, _cfg())
    assert list(df["window_idx"]) == [0, 1, 2]
    assert df["window_idx"].dtype == np.int64 and df["sample_id"].dtype == np.int64
    assert df["y_phase_A"].dtype == np.int8
    assert df["window_start_time"].dtype == np.float64
    assert list(df["status"]) == ["clean", "fault_start", "in_fault"]
    assert set(df["event_type"]) == {"flt_1phg_shc"}
    assert set(df["event_family"]) == {"fault"}
    assert list(df["y_fault_present"]) == [0, 1, 1]
    assert list(df["overlap_ratio"]) == pytest.approx([0.0, 0.5, 1.0])
    assert list(df["window_start_time"]) == starts


def test_label_episode_windows_to_df_empty_starts():
    ep = _episode(EventType.no_event, 0.5, 1.0)
    df = label_episode_windows_to_df(ep, [], W, _cfg())
    assert df.empty


# --------------------------------------------------------------------------- #
# create_sliding_windows: geometry at 6.4 kHz
# --------------------------------------------------------------------------- #

# Onset half a sample after k=3200 so no filter boundary or label margin sits exactly on a sample.
T_ONSET = (3200 + 0.5) / FS


def test_default_stride_geometry_6k4():
    """+/-80 ms around the onset = rows k = 2689..3712 (1024 rows). 20 ms = 128 samples, 5 ms =
    32 samples (DEFAULT_STRIDE -> no offset): starts 0, 32, ..., 896 -> 29 windows."""
    df = _episode_df()
    labels = pd.Series({"events/event_start": T_ONSET})
    wins = create_sliding_windows(df, labels, _cfg())

    assert len(wins) == 29
    assert all(len(w) == 128 for w in wins)
    first_k = [int(round(w[TIME_OUTPUT_NAME].iloc[0] * FS)) for w in wins]
    assert first_k == [2689 + 32 * j for j in range(29)]
    # each window is a contiguous run of samples, index reset
    assert list(wins[0]["F0"]) == list(np.arange(2689, 2689 + 128, dtype=float))
    assert list(wins[-1]["F1"]) == list(np.arange(1000 + 3585, 1000 + 3585 + 128, dtype=float))
    assert list(wins[5].index) == list(range(128))


def test_default_stride_windows_label_around_onset():
    """With onset at local sample 511.5 and margin 2 samples: windows 0..12 end before the
    onset (CLEAN), 13..15 contain it (FAULT_START), 16..28 start after it (IN_FAULT)."""
    cfg = _cfg()
    df = _episode_df()
    labels = pd.Series({"events/event_start": T_ONSET})
    wins = create_sliding_windows(df, labels, cfg)
    starts = [w[TIME_OUTPUT_NAME].iloc[0] for w in wins]
    ep = _episode(EventType.flt_3ph_shc, T_ONSET, 1.0)
    y = label_episode_windows_to_df(ep, starts, cfg.window_extraction.window_length, cfg)

    assert list(y["status"]) == ["clean"] * 13 + ["fault_start"] * 3 + ["in_fault"] * 13
    assert int(y["y_fault_present"].sum()) == 16
    # The FAULT_START windows really do contain the onset sample (k=3200/3201) in their rows
    for j in (13, 14, 15):
        k = (wins[j][TIME_OUTPUT_NAME] * FS).round().astype(int)
        assert k.min() <= 3200 and k.max() >= 3201


def test_non_default_stride_uses_half_step_grid_offset():
    """2.5 ms stride = 16 samples != DEFAULT_STRIDE -> grid offset 8 samples.
    Starts 8 + 16j <= 1024 - 128 -> 56 windows; 8 of them (j = 24..31) contain the onset."""
    cfg = _cfg(step=0.0025)
    df = _episode_df()
    labels = pd.Series({"events/event_start": T_ONSET})
    wins = create_sliding_windows(df, labels, cfg)

    assert len(wins) == 56
    first_k = [int(round(w[TIME_OUTPUT_NAME].iloc[0] * FS)) for w in wins]
    assert first_k[:3] == [2697, 2713, 2729]
    assert first_k[-1] == 2697 + 16 * 55

    ep = _episode(EventType.flt_3ph_shc, T_ONSET, 1.0)
    y = label_episode_windows_to_df(ep, [w[TIME_OUTPUT_NAME].iloc[0] for w in wins], 0.02, cfg)
    assert list(y.index[y["status"] == "fault_start"]) == list(range(24, 32))


def test_window_length_follows_sampling_rate_not_a_fixed_rate():
    """20 ms is 192 samples at 9.6 kHz and 128 at 6.4 kHz (a hard-coded 20 kHz would give 400)."""
    df96 = _episode_df(fs=9600, n=9600)
    labels = pd.Series({"events/event_start": (4800 + 0.5) / 9600})
    wins = create_sliding_windows(df96, labels, _cfg(fs=9600))
    assert {len(w) for w in wins} == {192}
    # 5 ms stride = 48 samples (the default stride -> no offset); 1536 rows in +/-80 ms
    k0 = [int(round(w[TIME_OUTPUT_NAME].iloc[0] * 9600)) for w in wins]
    assert np.all(np.diff(k0) == 48)
    assert len(wins) == (1536 - 192) // 48 + 1


def test_default_stride_constant_is_5ms():
    assert DEFAULT_STRIDE == pytest.approx(0.005)


def test_sliding_windows_short_episode_returns_empty_list():
    df = _episode_df(n=200)  # only 31 ms of data
    labels = pd.Series({"events/event_start": 0.5})  # interval of interest has no rows
    assert create_sliding_windows(df, labels, _cfg()) == []


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(fs=-1), "sampling_frequency must be greater than zero"),
        (dict(window_length=0.0), "window_length_seconds must be greater than zero"),
        (dict(step=0.0), "step_size must be greater than zero"),
        (dict(poi=0.0), "period_of_interest must be greater than zero"),
        (dict(window_length=1e-5), "window_size must be at least 1 sample"),
        (dict(step=1e-5), "step_length must be at least 1 sample"),
        (dict(window_length=0.005, step=0.01), r"step_length \(64 samples\) must not exceed"),
    ],
)
def test_sliding_windows_parameter_validation(kwargs, match):
    df = _episode_df(n=1000)
    labels = pd.Series({"events/event_start": 0.05})
    with pytest.raises(ValueError, match=match):
        create_sliding_windows(df, labels, _cfg(**kwargs))


def test_sliding_windows_missing_time_column_raises_keyerror():
    df = pd.DataFrame({"F0": np.zeros(10)})
    with pytest.raises(KeyError):
        create_sliding_windows(df, pd.Series({"events/event_start": 0.0}), _cfg())


# --------------------------------------------------------------------------- #
# build_feature_groups
# --------------------------------------------------------------------------- #


def test_build_feature_groups_current_first_layout():
    names = [
        "Bus_1_Line_1-2A_Isec_L1_A",
        "Bus_1_Line_1-2A_Isec_L2_A",
        "Bus_1_Line_1-2A_Usec_L1_V",
        "Bus_2_Load_3_cur_L1_A",
        "Bus_2_Load_3_vol_L1_V",
    ]
    groups = build_feature_groups(
        names, {"currents": ["Isec", "cur"], "voltages": ["Usec", "vol"], "loads": ["Load"], "wind": ["Wind"]}
    )
    assert groups == {
        "currents": [0, 1, 3],
        "voltages": [2, 4],
        "loads": [3, 4],
        "wind": [],
    }


def test_build_feature_groups_is_case_sensitive():
    assert build_feature_groups(["line_isec"], {"lines": ["Line"], "i": ["Isec"]}) == {"lines": [], "i": []}


def test_empty_incipient_duration_is_reported_as_missing():
    row = _evemt_fault_row(**{"events/event_type": "flt_1phg_incipient", "events/event_iflt_duration": np.nan})
    with pytest.raises(ValueError, match="Incipient fault missing required duration"):
        create_episode_labels(row, sample_id=0, config=_cfg())


@pytest.mark.parametrize("topology", [
    "mv_cigre_distribution_20kv", "mv_template_20kv", "hv_template_110kv", "ehv_template_345kv",
])
def test_switching_target_is_read_from_event_target(topology):
    row = pd.Series({"events/event_type": "switch_load_on", "events/event_start": 0.25, "events/event_target": "Ld11"})
    assert create_episode_labels(row, sample_id=1, config=_cfg(topology=topology)).switch_target_bus == "Ld11"
