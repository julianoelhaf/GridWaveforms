# src/gridwaveforms/windows_helper.py
import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time
from typing import (
    Dict,
    Generator,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Any,
)

import natsort
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json

from gridwaveforms.config import MainConfig
from gridwaveforms.errors import CorruptEpisodeError, SamplingRateMismatchError
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.families import dataset_family
from gridwaveforms.schemas.enums import (
    DatasetFamily,
    EventFamily,
    EventType,
    FaultCategory,
    PhaseTag,
    SwitchCategory,
    WindowStatus,
)
from gridwaveforms.schemas.events import EpisodeLabels, WindowLabels
from gridwaveforms.timebase import (
    check_sampling_frequency,
    crop_boundary_suffix,
    period_of_interest_rows,
    resolve_crop_boundary,
)
from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)

# =========================
# --- Constants
# =========================

# EPSILON = 0.0001  # [s]; 0.1ms or 100 µs margin for inception containment. Is equal to two time steps at 20kHz
# EPSILON = 0.00021  # [s]; 0.21ms or 210 µs margin for inception containment. Is equal to two time steps at 9.6kHz

EPSILON_FROM_SAMPLING_FREQ = {
    9600: 0.0002083,  # 0.2083ms or 208.3 µs margin for inception containment. Is equal to two time steps at 9.6kHz
    20000: 0.0001000,  # 0.1ms or 100 µs margin for inception containment. Is equal to two time steps at 20kHz
    6400: 0.0003125,  # 0.3125ms or 312.5 µs margin for inception containment. Is equal to two time steps at 6.4kHz*2
}

# Backwards compatibility for older code using the misspelled name.
# Prefer using EPSILON_FROM_SAMPLING_FREQ going forward.
EPSILION_FROM_SAMPLING_FREQ = EPSILON_FROM_SAMPLING_FREQ


def label_margin_s(sampling_frequency: float) -> float:
    """
    Inception/clearing margin of the window labels in seconds: two samples.

    The listed rates keep their table values, so existing window sets keep their labels
    (9.6 kHz uses 0.2083 ms, 2/9600 rounded). Any other rate gets exactly 2/fs; it used
    to fall back to the 20 kHz value (0.1 ms) whatever the rate.
    """
    if sampling_frequency in EPSILON_FROM_SAMPLING_FREQ:
        return EPSILON_FROM_SAMPLING_FREQ[sampling_frequency]
    fs = float(sampling_frequency)
    if not fs > 0:
        raise SamplingRateMismatchError(
            f"dataset.sampling_frequency must be positive to label windows, got "
            f"{sampling_frequency!r}."
        )
    return 2.0 / fs
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.timing import ONSET_ANCHORED, resolve_timing, timing_suffix, uses_timing_options, window_mode
from gridwaveforms.windows.manifest import check_window_settings

# ======================================
# --- Helpers: family, fault type, phases
# ======================================


_FAMILY_MAP = {
    # Faults
    EventType.flt_1phg_shc: EventFamily.FAULT,
    EventType.flt_2ph_shc: EventFamily.FAULT,
    EventType.flt_2phg_shc: EventFamily.FAULT,
    EventType.flt_3ph_shc: EventFamily.FAULT,
    EventType.flt_1phg_hif: EventFamily.FAULT,
    EventType.flt_1phg_hif_w_arc: EventFamily.FAULT,
    EventType.flt_1phg_incipient: EventFamily.FAULT,
    EventType.flt_1phg_shc_w_arc: EventFamily.FAULT,
    EventType.flt_1phg_incipient_w_arc: EventFamily.FAULT,
    # Switching
    EventType.switch_inrush_hv: EventFamily.SWITCHING,
    EventType.switch_inrush_lv: EventFamily.SWITCHING,
    EventType.switch_cable_on: EventFamily.SWITCHING,
    EventType.switch_cable_off: EventFamily.SWITCHING,
    EventType.switch_load_on: EventFamily.SWITCHING,
    EventType.switch_load_off: EventFamily.SWITCHING,
    EventType.switch_cap_on: EventFamily.SWITCHING,
    EventType.switch_cap_off: EventFamily.SWITCHING,
    EventType.switch_ohl_on: EventFamily.SWITCHING,
    EventType.switch_ohl_off: EventFamily.SWITCHING,
    EventType.switch_motor_start: EventFamily.SWITCHING,
    EventType.switch_gen_trip: EventFamily.SWITCHING,
    EventType.switch_ibr_trip: EventFamily.SWITCHING,
    # No-event / clean background (must be explicit: _event_family_from_type
    # defaults missing keys to UNKNOWN, so NORMAL cannot come from the default)
    EventType.no_event: EventFamily.NORMAL,
}


@dataclass(frozen=True)
class LabelColumns:
    event_type: str = "events/event_type"
    event_start: str = "events/event_start"
    phase_1ph: str = "events/event_phase_select_1ph"
    phase_2ph: str = "events/event_phase_select_2ph"
    iflt_duration: str = "events/event_iflt_duration"
    fault_line: str = "events/event_flt_target"
    fault_location: str = "events/event_flt_target_line_location"
    r_fault_shc: str = "events/event_flt_shc_resistance"
    r_fault_hif: str = "events/event_flt_hif_resistance"
    is_arc: str = "events/event_iflt_arc_on"
    switch_target_bus: str = "events/event_switch_target"
    # you can add more keys later if needed


LABEL_COLS_BY_TOPOLOGY: dict[str, LabelColumns] = {
    # Legacy 90 kV DoubleLine dataset
    "hv_double_line_90kv": LabelColumns(
        fault_line="fault_target",
        fault_location="sc_location",
        r_fault_shc="fault_resistance",
    ),

    # Newer PowerFactory/EventBench-style datasets
    "hv_double_line_110kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    "mv_cigre_distribution_20kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    # multi_grid family (many graphs per tarball); same PowerFactory/EventBench label schema.
    "mv_template_20kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    "hv_template_110kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    "ehv_template_345kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    "ehv_ieee39_transmission_345kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),

    "hv_testgrid_110kv": LabelColumns(
        fault_line="events/event_target",
        fault_location="events/event_flt_target_line_location",
        r_fault_shc="events/event_flt_shc_resistance",
        r_fault_hif="events/event_flt_hif_resistance",
        is_arc="events/event_iflt_arc_on",
        switch_target_bus="events/event_target",
    ),
}


def _get_label_cols(config: MainConfig) -> LabelColumns:
    topo = config.dataset.topology

    # 1) Exact match
    if topo in LABEL_COLS_BY_TOPOLOGY:
        return LABEL_COLS_BY_TOPOLOGY[topo]

    # 2) Fuzzy match (substring)
    for key, cols in LABEL_COLS_BY_TOPOLOGY.items():
        if key in topo:
            return cols

    # 3) Fallback → default schema
    return LabelColumns()


def _event_type_from_str(label_row: pd.Series, config: MainConfig) -> EventType:
    if dataset_family(config.dataset.topology) == DatasetFamily.PROTECT90:
        # Possible events: 1phg_shc, 2ph_shc, 2phg_shc, 3ph_shc (short-circuit faults only)
        raw = label_row.get("sc_type")
        assert raw is not None, "sc_type is missing"
        event_type = int(raw)

        # 3-phase short circuit (SC_TYPE = 0), phase selection ignored
        if event_type == 0:
            return EventType.flt_3ph_shc

        # 2-phase short circuit (SC_TYPE = 1)
        elif event_type == 1:
            return EventType.flt_2ph_shc

        # 1-phase ground short circuit (SC_TYPE = 2)
        elif event_type == 2:
            return EventType.flt_1phg_shc
        # 2-phase-to-ground short circuit (SC_TYPE = 3)
        elif event_type == 3:
            return EventType.flt_2phg_shc
        else:
            raise ValueError(f"Unknown event_type for sc_type={event_type}")

    cols = _get_label_cols(config)
    event_type = str(label_row.get(cols.event_type))
    """Parse event type from arbitrary input; warn and return unknown on failure."""
    try:
        # Special cases: "switch_inrushLV" and "switch_inrushHV"; convert to snake case
        if event_type == "switch_inrushLV":
            event_type = "switch_inrush_lv"
        elif event_type == "switch_inrushHV":
            event_type = "switch_inrush_hv"
        # Map raw "NoEvent" label to the no_event enum value
        elif event_type == "NoEvent":
            event_type = "no_event"
        return EventType(str(event_type))
    except Exception:
        raise ValueError(f"Unknown EventType: {event_type!r}")


def _event_family_from_type(event_type: EventType) -> EventFamily:
    """Return the EventFamily for an EventType.

    Explicit map first; then a prefix fallback so a fault/switch type can never silently fall
    through to UNKNOWN if it is omitted from _FAMILY_MAP (this is what caused
    flt_1phg_hif_w_arc to be mislabeled as 'other').
    """
    if event_type in _FAMILY_MAP:
        return _FAMILY_MAP[event_type]
    value = str(getattr(event_type, "value", event_type))
    if value.startswith("flt_"):
        return EventFamily.FAULT
    if value.startswith("switch_"):
        return EventFamily.SWITCHING
    return EventFamily.UNKNOWN


def _fault_category_from_event(event_type: EventType) -> Optional[FaultCategory]:
    """
    Maps a fine-grained EventType to its corresponding FaultType,
    or returns None if the event is not a fault.
    """
    mapping = {
        # --- Short-circuit faults ---
        EventType.flt_1phg_shc: FaultCategory.SHORT_CIRCUIT,
        EventType.flt_2ph_shc: FaultCategory.SHORT_CIRCUIT,
        EventType.flt_2phg_shc: FaultCategory.SHORT_CIRCUIT,
        EventType.flt_3ph_shc: FaultCategory.SHORT_CIRCUIT,
        EventType.flt_1phg_shc_w_arc: FaultCategory.SHORT_CIRCUIT,
        EventType.flt_1phg_incipient_w_arc: FaultCategory.INCIPIENT,
        # --- High-impedance faults ---
        EventType.flt_1phg_hif: FaultCategory.HIGH_IMPEDANCE,
        EventType.flt_1phg_hif_w_arc: FaultCategory.HIGH_IMPEDANCE,
        # --- Incipient faults ---
        EventType.flt_1phg_incipient: FaultCategory.INCIPIENT,
    }
    if event_type in mapping:
        return mapping[event_type]
    # Prefix/substring fallback: any fault keeps a category even if not enumerated above.
    value = str(getattr(event_type, "value", event_type))
    if not value.startswith("flt_"):
        return None
    if "hif" in value:
        return FaultCategory.HIGH_IMPEDANCE
    if "incipient" in value:
        return FaultCategory.INCIPIENT
    return FaultCategory.SHORT_CIRCUIT


def _is_grounded_from_event_type(et: EventType) -> Optional[int]:
    """Return 1 if grounded fault, 0 if ungrounded, None if not a fault."""
    explicit = {
        EventType.flt_1phg_shc: 1,
        EventType.flt_2phg_shc: 1,
        EventType.flt_1phg_hif: 1,
        EventType.flt_1phg_hif_w_arc: 1,
        EventType.flt_1phg_incipient: 1,
        EventType.flt_2ph_shc: 0,
        EventType.flt_3ph_shc: 0,
        EventType.flt_1phg_shc_w_arc: 1,
        EventType.flt_1phg_incipient_w_arc: 1,
    }
    if et in explicit:
        return explicit[et]
    # Fallback for any other fault: 1PHG/2PHG involve ground; 2PH/3PH do not.
    value = str(getattr(et, "value", et))
    if not value.startswith("flt_"):
        return None
    return 1 if ("1phg" in value or "2phg" in value) else 0


def _phases_from_select(
    fault_category: Optional[FaultCategory],
    event_type: EventType,
    label_row: pd.Series,
    config: MainConfig,
) -> Tuple[int, int, int, Optional[PhaseTag]]:
    """
    Return (A, B, C, PhaseTag) from fault_type and phase selectors.

    There are two modes:
      • Default: use string-based phase selectors (e.g. "A", "BC").
      • Special 90 kV datasets: use integer `phase_select` (0, 1, 2).
    Non-fault events → (0, 0, 0, None). A fault type without a phase rule
    raises ValueError instead of silently returning no affected phases.
    """
    if fault_category is None:
        return 0, 0, 0, None

    # Route by the event-type prefix (flt_1phg* / flt_2ph* / flt_3ph*), so a new
    # variant of a known fault shape (e.g. flt_1phg_hif_w_arc) cannot silently fall
    # through to "no affected phases". Any other fault type raises below.
    et_name = event_type.value if isinstance(event_type, EventType) else str(event_type)

    # 3-phase fault: always ABC, independent of topology
    if et_name.startswith("flt_3ph"):
        return 1, 1, 1, PhaseTag.ABC

    topo = config.dataset.topology

    # --- Special case: PROTECT-90 / 90 kV datasets with integer phase_select ---
    if dataset_family(topo) == DatasetFamily.PROTECT90:
        raw = label_row.get("phase_select")
        assert raw is not None, "phase_select is missing"
        phase_select = int(raw)

        logger.debug(
            f"Using integer phase_select={phase_select} (event_type={event_type}) for topology={topo!r}"
        )

        if event_type == EventType.flt_2ph_shc:
            if phase_select == 0:
                return 1, 1, 0, PhaseTag.AB
            elif phase_select == 1:
                return 0, 1, 1, PhaseTag.BC
            elif phase_select == 2:
                return 1, 0, 1, PhaseTag.CA
            else:
                raise ValueError(
                    f"Invalid phase_select={phase_select} for 2-phase short circuit"
                )

        if event_type == EventType.flt_1phg_shc:
            if phase_select == 0:
                return 1, 0, 0, PhaseTag.A
            elif phase_select == 1:
                return 0, 1, 0, PhaseTag.B
            elif phase_select == 2:
                return 0, 0, 1, PhaseTag.C
            else:
                raise ValueError(
                    f"Invalid phase_select={phase_select} for 1-phase ground short circuit"
                )

        if event_type == EventType.flt_2phg_shc:
            if phase_select == 0:
                return 1, 1, 0, PhaseTag.AB
            elif phase_select == 1:
                return 0, 1, 1, PhaseTag.BC
            elif phase_select == 2:
                return 1, 0, 1, PhaseTag.CA
            else:
                raise ValueError(
                    f"Invalid phase_select={phase_select} for 2-phase-to-ground short circuit"
                )

        # Any other event_type should not use integer phase_select
        raise ValueError(
            f"Unsupported event_type={event_type} for integer phase_select in topology={topo!r}"
        )

    # --- Default mode: string-based selectors via LabelColumns mapping ---
    cols = _get_label_cols(config)
    phase_1ph = label_row.get(cols.phase_1ph)
    phase_2ph = label_row.get(cols.phase_2ph)

    # 1-phase-to-ground (incl. HIF / incipient, with or without arc)
    if et_name.startswith("flt_1phg"):
        # Get the one-phase selector, normalize to uppercase and strip whitespace
        one = (phase_1ph or "").strip().upper()
        if one == "A":
            return 1, 0, 0, PhaseTag.A
        if one == "B":
            return 0, 1, 0, PhaseTag.B
        if one == "C":
            return 0, 0, 1, PhaseTag.C
        raise ValueError(f"Invalid phase_1ph={phase_1ph!r} for event_type={event_type}")

    # 2-phase or 2-phase-to-ground (flt_2ph* also matches flt_2phg*)
    if et_name.startswith("flt_2ph"):
        # Get the two-phase selector, normalize to uppercase and strip whitespace
        two = (phase_2ph or "").strip().upper()
        # normalize order to AB/BC/CA
        two_norm = two.replace("BA", "AB").replace("CB", "BC").replace("AC", "CA")
        if two_norm == "AB":
            return 1, 1, 0, PhaseTag.AB
        if two_norm == "BC":
            return 0, 1, 1, PhaseTag.BC
        if two_norm == "CA":
            return 1, 0, 1, PhaseTag.CA
        raise ValueError(f"Invalid phase_2ph={phase_2ph!r} for event_type={event_type}")

    # A fault without a phase rule must fail the windowing run, not ship zero phase labels.
    raise ValueError(f"no phase rule for fault event_type={et_name!r}")


def _derive_timing_simple(
    event_fam: EventFamily,
    t_event_start: float,
    t_episode_end: float,
    config: MainConfig,
) -> float:

    if event_fam == EventFamily.FAULT:
        t_event_end = t_episode_end

    elif event_fam == EventFamily.SWITCHING:
        single_time_step = 1.0 / config.dataset.sampling_frequency
        t_event_end = (
            t_event_start + single_time_step
        )  # Switching events are instantaneous; set end time to one time step after start

    else:
        # For NORMAL / UNKNOWN / other event families, default to episode end
        t_event_end = t_episode_end

    return t_event_end


def _switch_category_from_event(event_type: EventType) -> Optional[SwitchCategory]:
    mapping = {
        EventType.switch_inrush_hv: SwitchCategory.INRUSH,
        EventType.switch_inrush_lv: SwitchCategory.INRUSH,
        EventType.switch_cable_on: SwitchCategory.CABLE,
        EventType.switch_cable_off: SwitchCategory.CABLE,
        EventType.switch_load_on: SwitchCategory.LOAD,
        EventType.switch_load_off: SwitchCategory.LOAD,
        EventType.switch_cap_on: SwitchCategory.CAPACITOR,
        EventType.switch_cap_off: SwitchCategory.CAPACITOR,
        EventType.switch_ohl_on: SwitchCategory.OHL,
        EventType.switch_ohl_off: SwitchCategory.OHL,
        EventType.switch_motor_start: SwitchCategory.MOTOR_START,
        EventType.switch_gen_trip: SwitchCategory.GENERATOR,
        EventType.switch_ibr_trip: SwitchCategory.IBR,
    }

    return mapping.get(event_type, None)


def _get_switch_action_from_event(event_type: EventType) -> Optional[str]:
    mapping = {
        EventType.switch_inrush_hv: "on",
        EventType.switch_inrush_lv: "on",
        EventType.switch_cable_on: "on",
        EventType.switch_cable_off: "off",
        EventType.switch_load_on: "on",
        EventType.switch_load_off: "off",
        EventType.switch_cap_on: "on",
        EventType.switch_cap_off: "off",
        EventType.switch_ohl_on: "on",
        EventType.switch_ohl_off: "off",
        EventType.switch_motor_start: "start",
        EventType.switch_gen_trip: "trip",
        EventType.switch_ibr_trip: "trip",
    }

    return mapping.get(event_type, None)


def build_feature_groups(
    feature_names: Sequence[str],
    patterns: Mapping[str, Sequence[str]],
) -> Dict[str, List[int]]:
    """
    Group feature indices by case-sensitive name patterns.

    Parameters
    ----------
    feature_names : Sequence[str]
        List of feature names (length = num_features).
    patterns : Mapping[str, Sequence[str]]
        Mapping {group_name: [substring_pattern, ...]}.
        Patterns are matched case-sensitively.

    Returns
    -------
    Dict[str, List[int]]
        Mapping {group_name: list_of_feature_indices}.
        Lists may be empty.
    """
    groups: Dict[str, List[int]] = {k: [] for k in patterns}

    for i, name in enumerate(feature_names):
        for group, pats in patterns.items():
            if any(p in name for p in pats):
                groups[group].append(i)

    return groups


def create_episode_labels(
    label_row: pd.Series,
    sample_id: int,
    config: MainConfig,
) -> EpisodeLabels:
    """
    Construct EpisodeLabels from a single label_row.

    Assumes required columns for the given event_type are present.
    For non-fault events, fault-specific fields are set to neutral values.

    Raises
    ------
    ValueError
        If an incipient fault event is missing its required duration column.
    """

    cols = _get_label_cols(config)

    # --- Event type / family / fault / switch meta ---
    event_type = _event_type_from_str(label_row, config)
    event_family = _event_family_from_type(event_type)
    fault_category = _fault_category_from_event(event_type)
    switch_category = _switch_category_from_event(event_type)

    # --- Phases ---
    phase_A, phase_B, phase_C, phase_tag = _phases_from_select(
        fault_category=fault_category,
        event_type=event_type,
        label_row=label_row,
        config=config,
    )

    t_episode_start = float(getattr(config.dataset, "expected_start_time", 0.0))
    t_episode_end = t_episode_start + float(config.dataset.duration)
    t_event_start = float(label_row[config.dataset.event_start_column])

    # --- Incipient duration  ---
    if event_type in {EventType.flt_1phg_incipient, EventType.flt_1phg_incipient_w_arc}:
        raw = label_row.get(cols.iflt_duration, None)
        if pd.notna(raw):
            incipient_duration_s = float(raw)
            t_event_end = min(t_event_start + incipient_duration_s, t_episode_end)
        else:
            raise ValueError(
                f"Incipient fault missing required duration in column {cols.iflt_duration!r}"
            )
    else:
        t_event_end = _derive_timing_simple(
            event_fam=event_family,
            t_event_start=t_event_start,
            t_episode_end=t_episode_end,
            config=config,
        )
        incipient_duration_s = None

    is_grounded = _is_grounded_from_event_type(event_type)

    # --- Fault-specific fields ---
    if event_family == EventFamily.FAULT:
        fault_line = str(label_row[cols.fault_line])
        fault_location = float(label_row[cols.fault_location])
        r_fault_shc = float(label_row[cols.r_fault_shc])
        r_fault_hif = float(label_row.get(cols.r_fault_hif, math.nan))
        is_arc = (
            int(label_row.get(cols.is_arc, 0))
            if label_row.get(cols.is_arc, 0) is not None
            and not (
                isinstance(label_row.get(cols.is_arc, 0), float)
                and math.isnan(label_row.get(cols.is_arc, 0))
            )
            else 0
        )
    else:
        fault_line = None
        fault_location = math.nan
        r_fault_shc = math.nan
        r_fault_hif = math.nan
        is_arc = 0

    # --- Switching events specific fields ---
    if event_family == EventFamily.SWITCHING:
        switch_target_bus = label_row.get(cols.switch_target_bus, None)
        switch_action = _get_switch_action_from_event(event_type)
    else:
        switch_target_bus = None
        switch_action = None

    ep = EpisodeLabels(
        sample_id=int(sample_id),
        event_type=event_type,
        event_family=event_family,
        t_event_start=t_event_start,
        t_event_end=t_event_end,
        fault_category=fault_category,
        is_grounded=is_grounded,
        phase_select=phase_tag,
        phase_A=int(phase_A),
        phase_B=int(phase_B),
        phase_C=int(phase_C),
        fault_line=fault_line,
        fault_location=fault_location,
        r_fault_shc=r_fault_shc,
        r_fault_hif=r_fault_hif,
        iflt_duration=incipient_duration_s,
        is_arc=is_arc,
        switch_category=switch_category,
        switch_target_bus=switch_target_bus,
        switch_action=switch_action,
    )
    return ep


def _overlap_length(w0: float, w1: float, e0: float, e1: float) -> float:
    """
    Overlap duration between window [w0, w1] and event [e0, e1].
    Instantaneous events (e1 == e0) have zero duration -> 0.0.
    """
    ol = max(0.0, min(w1, e1) - max(w0, e0))
    return ol


def _overlap_ratio(w0: float, w1: float, e0: float, e1: float) -> float:
    """
    Overlap ratio for labeling:
      • Instantaneous faults (e1 == e0): 1.0 if window covers t_event_start ± margins.
      • Durational events: overlap_length / (w1 - w0).
    """
    win_len = w1 - w0

    # --- Durational event rule ---
    ol = _overlap_length(w0, w1, e0, e1)
    r = ol / win_len
    return r


def _assign_window_label(
    ep: EpisodeLabels,
    window_idx: int,
    t_window_start: float,
    window_length: float,
    config: MainConfig,
) -> WindowLabels:
    """
    Labels a single window according to the current phase-two logic.

    Notes
    -----
    - y_event_present: any non-normal event present in the window
      (fault OR switching; UNKNOWN also counted as event).j
    - y_fault_present: only for windows overlapping a fault
      (start / in-fault / end / cleared).
    """
    t_window_end = t_window_start + window_length

    # Overlap metrics (for logging / analysis)
    ov_len = _overlap_length(
        t_window_start, t_window_end, ep.t_event_start, ep.t_event_end
    )
    ov = ov_len > 0.0
    ov_ratio = _overlap_ratio(
        t_window_start, t_window_end, ep.t_event_start, ep.t_event_end
    )

    EPSILON = label_margin_s(config.dataset.sampling_frequency)

    # =========================
    # --- Status assignment ---
    # =========================
    # An event time counts as inside the window only if it is more than EPSILON from both
    # window edges; a time exactly EPSILON from an edge counts as outside (onset not seen
    # in the window). The non-strict comparisons below cover that equality; with strict
    # ones on both sides it matched no branch and aborted the run.
    if ep.event_family == EventFamily.SWITCHING:
        # Clean (Pre-Switch): window end strictly before event start
        # In practice we cannot distingush a Pre-Switch Condition from a clean (normal) one
        if t_window_end - EPSILON <= ep.t_event_start:
            status = WindowStatus.CLEAN

        # Switch event: window covers event inception ± margin
        elif t_window_start + EPSILON < ep.t_event_start < t_window_end - EPSILON:
            status = WindowStatus.SWITCH_EVENT

        # Transient state: window starts after event inception + margin
        # Post switch: does not exist in practice (don't have an "end" time of transient state)
        elif ep.t_event_start <= t_window_start + EPSILON:
            status = WindowStatus.TRANSIENT_STATE

        else:
            raise RuntimeError(
                "Unreachable switching event labeling case.\n"
                f"t_window_start={t_window_start:.6f}, t_window_end={t_window_end:.6f}, "
                f"t_event_start={ep.t_event_start:.6f}, t_event_end={ep.t_event_end:.6f}"
            )

    elif ep.event_family == EventFamily.FAULT:
        # CLEARED_FAULT (window fully contains [t_event_start, t_event_end])
        if (
            t_window_start + EPSILON < ep.t_event_start
            and ep.t_event_end < t_window_end - EPSILON
        ):
            status = WindowStatus.CLEARED_FAULT

        # Clean (Pre-Fault): window end strictly before fault start
        # In practice we canno't distingush a Pre-Fault Condition from a clean (normal) one
        elif t_window_end - EPSILON <= ep.t_event_start:
            status = WindowStatus.CLEAN

        # Fault Start: window covers fault inception ± margin, ends before fault end
        elif (
            t_window_start + EPSILON
            < ep.t_event_start
            < t_window_end - EPSILON
            <= ep.t_event_end
        ):
            status = WindowStatus.FAULT_START

        # In-Fault: window starts after fault inception + margin and ends before fault end
        elif (
            ep.t_event_start <= t_window_start + EPSILON
            and t_window_end - EPSILON <= ep.t_event_end
        ):
            status = WindowStatus.IN_FAULT

        # Fault End: window covers fault clearing ± margin
        elif (
            ep.t_event_start <= t_window_start + EPSILON < ep.t_event_end
            and ep.t_event_end < t_window_end - EPSILON
        ):
            status = WindowStatus.FAULT_END

        # Clean (Post-Fault): window starts after fault end + margin
        elif ep.t_event_end <= t_window_start + EPSILON:
            status = WindowStatus.POST_FAULT

        else:
            raise RuntimeError(
                "Unreachable fault event labeling case.\n"
                f"t_window_start={t_window_start:.6f}, t_window_end={t_window_end:.6f}, "
                f"t_fault_event_start={ep.t_event_start:.6f}, t_fault_event_end={ep.t_event_end:.6f}"
            )

    elif ep.event_family == EventFamily.UNKNOWN:
        status = WindowStatus.UNKNOWN

    elif ep.event_family == EventFamily.NORMAL:
        status = WindowStatus.CLEAN

    else:
        raise ValueError(f"Unsupported event family: {ep.event_family}")

    y_event_present = int(status != WindowStatus.CLEAN)

    # --- Fault-related targets ---
    y_is_grounded = ep.is_grounded
    y_phase_A, y_phase_B, y_phase_C = ep.phase_A, ep.phase_B, ep.phase_C
    y_loc = ep.fault_location

    y_fault_present = int(
        status
        in {
            WindowStatus.FAULT_START,
            WindowStatus.IN_FAULT,
            WindowStatus.FAULT_END,
            WindowStatus.CLEARED_FAULT,
        }
    )

    y_fault_line = ep.fault_line
    y_switch_present = int(
        ep.event_family == EventFamily.SWITCHING and status == WindowStatus.SWITCH_EVENT
    )
    y_switch_category = ep.switch_category
    y_switch_target_bus = ep.switch_target_bus
    y_switch_action = ep.switch_action

    dt_start = float(t_window_start - ep.t_event_start)

    return WindowLabels(
        sample_id=ep.sample_id,
        window_idx=window_idx,
        window_start_time=t_window_start,
        window_duration=window_length,
        event_type=ep.event_type,
        event_family=ep.event_family,
        status=status,
        dt_start=dt_start,
        overlap_ratio=ov_ratio,
        y_event_present=y_event_present,
        y_fault_present=y_fault_present,
        y_is_grounded=y_is_grounded,
        y_phase_A=y_phase_A,
        y_phase_B=y_phase_B,
        y_phase_C=y_phase_C,
        y_fault_location=y_loc,
        y_fault_category=ep.fault_category,
        y_fault_line=y_fault_line,
        y_switch_present=y_switch_present,
        y_switch_category=y_switch_category,
        y_switch_target_bus=y_switch_target_bus,
        y_switch_action=y_switch_action,
    )


def label_episode_windows_to_df(
    episode_labels: EpisodeLabels,
    window_starts: Iterable[float],
    window_length: float,
    config: MainConfig,
) -> pd.DataFrame:

    ws = np.asarray(list(window_starts), dtype=float)

    rows: List[dict] = []
    for i, t0 in enumerate(ws):
        rec = asdict(
            _assign_window_label(
                episode_labels,
                window_idx=i,
                t_window_start=float(t0),
                window_length=float(window_length),
                config=config,
            )
        )

        # stringify enums (safe for CSV/Parquet)
        for k in ("event_type", "event_family", "status", "y_scr", "y_fault_type"):
            if k in rec and rec[k] is not None:
                v = rec[k]
                rec[k] = str(getattr(v, "value", getattr(v, "name", v)))

        # clamp overlap_ratio to [0,1]
        r = rec.get("overlap_ratio", None)
        if r is not None:
            try:
                r = float(r)
                rec["overlap_ratio"] = 0.0 if r < 0.0 else 1.0 if r > 1.0 else r
            except (TypeError, ValueError):
                rec["overlap_ratio"] = np.nan

        rows.append(rec)

    df = pd.DataFrame.from_records(rows)

    # light dtype casting (only if present)
    for c in ("sample_id", "window_idx"):
        if c in df:
            df[c] = df[c].astype("int64")
    for c in (
        "y_det",
        "y_phase_A",
        "y_phase_B",
        "y_phase_C",
        "is_inrush_event",
        "is_switch_event",
    ):
        if c in df:
            df[c] = df[c].astype("int8")
    for c in ("window_start_time", "dt_event_start", "overlap_ratio", "y_loc"):
        if c in df:
            df[c] = df[c].astype("float64")

    # stable order & index
    sort_cols = [c for c in ("sample_id", "window_idx") if c in df]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)

    # --- Debug summary line ---
    if "status" in df.columns:
        counts = df["status"].value_counts(normalize=True) * 100
        parts = [f"{fam}={counts[fam]:.1f}%" for fam in counts.index]
        msg = f"Label summary: {', '.join(parts)} (n={len(df)})"
        logger.debug(msg)

    return df


def generate_paths(
    config: MainConfig,
    data_file_ext: str = "raw",
    labels_file_ext: str = "parquet",
    *,
    create_directory: bool = True,
) -> Tuple[str, str]:
    """
    Generate output file paths for windowed X (raw memmap) and y (Parquet).

    New multi-dataset layout:
        dataset.windows_directory / dataset.raw_foldername /
            X_<topology>_Wxx_Sxx.raw
            y_<topology>_Wxx_Sxx.parquet

    Backward-compatible fallback:
        dataset.dataset_directory / window_extraction.windows_local_dir
    """
    windows_directory = getattr(config.dataset, "windows_directory", "")
    raw_foldername = getattr(config.dataset, "raw_foldername", "")

    if windows_directory and raw_foldername:
        output_dir = os.path.join(windows_directory, raw_foldername)
    else:
        output_dir = os.path.join(
            config.dataset.dataset_directory,
            config.window_extraction.windows_local_dir,
        )

    if create_directory:
        os.makedirs(output_dir, exist_ok=True)

    def fmt(x):
        """Format float OR keep preformatted 'p' strings."""
        if isinstance(x, str):
            return x.replace(".", "p")
        text = f"{x:.3f}"
        # Three decimals name every millisecond setting. Finer settings need more digits,
        # or two different window sets would share one file. The timing suffix below
        # already separates the opt-in timing recipes.
        if not uses_timing_options(config) and abs(float(text) - x) > 1e-9:
            text = f"{x:.9f}".rstrip("0")
        return text.replace(".", "p")

    if uses_timing_options(config):
        timing = resolve_timing(config)
        W = fmt(timing.window_seconds)
        step = "onset" if timing.mode == ONSET_ANCHORED else fmt(timing.step_seconds)
        S = step + timing_suffix(timing)
    else:
        W = fmt(config.window_extraction.window_length)
        S = fmt(config.window_extraction.step_length_seconds)
    S += crop_boundary_suffix(config)
    topo = config.dataset.topology

    logger.info("Generating output paths for topology=%s, W=%s, S=%s", topo, W, S)

    X_path = os.path.join(
        output_dir,
        f"X_{topo}_W{W}_S{S}.{data_file_ext}",
    )
    y_path = os.path.join(
        output_dir,
        f"y_{topo}_W{W}_S{S}.{labels_file_ext}",
    )

    return X_path, y_path

def _optimize_labels_df(df: pd.DataFrame) -> pd.DataFrame:
    # Preserve the precision of recorded timestamps and annotations in onset windows.
    keep_precision = {"annotated_onset_time", "window_start_time"} if "annotated_onset_time" in df else ()
    # Downcast to keep memory/file size small
    for col in df.columns:
        if col in keep_precision or pd.api.types.is_bool_dtype(df[col]):
            continue
        if pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif pd.api.types.is_object_dtype(df[col]):
            # heuristic: many obj cols are categorical
            nunique = df[col].nunique(dropna=True)
            if nunique / max(1, len(df[col])) < 0.7:
                df[col] = df[col].astype("category")

    # -------------------------------
    # Enforce stable label schema
    # -------------------------------

    # 1) Flags: must always be int8 (avoid float due to NaNs)
    int8_flags = [
        "y_event_present",
        "y_fault_present",
        "y_phase_A",
        "y_phase_B",
        "y_phase_C",
        "y_switch_present",
        "y_is_grounded",
    ]
    for col in int8_flags:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int8")

    # 1b) Identity / index integer columns: force a FIXED width so per-batch value ranges
    # don't yield int8-in-one-batch vs int16-in-another schema drift during combine
    # (the generic downcast above is value-range-dependent and therefore batch-dependent).
    for col in ["sample_id", "window_idx", "window_start_sample", "result_id", "bus_a", "bus_b"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("int64")

    # 2) Switch columns: must always be string-like, even if all values are NA
    # Using pandas 'string' dtype prevents Arrow inferring a null-only type in some batches.
    for col in ["y_switch_action", "y_switch_category", "y_switch_target_bus"]:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # (optional but usually good) keep other label/category cols stable too.
    # Note: force string (not category) dtype so pyarrow writes a plain string column with a
    # stable schema across batches — category columns serialize as dictionary arrays whose
    # per-batch dictionaries can trip ParquetWriter's strict schema check during combine.
    for col in [
        "status",
        "event_family",
        "event_type",
        "y_fault_category",
        "y_fault_line",
        # multi_grid line-view identity columns (added by create_line_windows)
        "graph_id",
        "grid_graph",
        "line_id",
    ]:
        if col in df.columns:
            df[col] = df[col].astype("string")

    return df


def combine_windows_and_labels(
    config: MainConfig, metadata_df: pd.DataFrame, *, staged_waveforms: Path | None = None
) -> None:
    """
    Stream-combine batches into one memmap (X) and Parquet (y), using pre-collected metadata.

    If staged_waveforms is supplied, merge only labels and promote the prepared raw file.

    Expects metadata_df columns:
      ['batch_id','X_path','y_path','num_windows','window_length','num_features','valid']
    """
    required_cols = {
        "batch_id",
        "X_path",
        "y_path",
        "num_windows",
        "window_length",
        "num_features",
        "valid",
    }
    missing = required_cols - set(metadata_df.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")

    valid_meta = (
        metadata_df.loc[metadata_df["valid"]]
        .copy()
        .sort_values("batch_id")
        .reset_index(drop=True)
    )
    if valid_meta.empty:
        raise ValueError("No valid batches to combine.")

    # infer shapes
    N = int(valid_meta["num_windows"].sum())
    L = int(valid_meta["window_length"].iloc[0])
    F = int(valid_meta["num_features"].iloc[0])

    if (valid_meta["window_length"] != L).any() or (
        valid_meta["num_features"] != F
    ).any():
        bad = valid_meta[
            (valid_meta["window_length"] != L) | (valid_meta["num_features"] != F)
        ]
        raise ValueError(
            "Inconsistent window shape across batches. Offenders:\n"
            f"{bad[['batch_id','window_length','num_features']]}"
        )

    final_X_path, final_y_path = generate_paths(config)
    os.makedirs(os.path.dirname(final_X_path), exist_ok=True)

    tmp_X_path = final_X_path + ".tmp" if staged_waveforms is None else staged_waveforms
    tmp_y_path = final_y_path + ".tmp"

    # Start clean, but keep the existing final X/y: they are only replaced by the atomic
    # os.replace below once the new ones are complete.
    temporary_paths = (tmp_X_path, tmp_y_path) if staged_waveforms is None else (tmp_y_path,)
    for p in temporary_paths:
        if os.path.exists(p):
            os.remove(p)

    logger.info(f"Final X shape → (N={N}, L={L}, F={F})")

    X_final = None
    if staged_waveforms is None:
        X_final = np.memmap(tmp_X_path, dtype=np.float32, mode="w+", shape=(N, L, F))
    elif staged_waveforms.stat().st_size != N * L * F * np.dtype(np.float32).itemsize:
        raise ValueError("Staged waveform length disagrees with batch metadata.")

    parquet_writer: pq.ParquetWriter | None = None
    expected_schema: pa.Schema | None = None
    cursor = 0

    # keep track for optional cleanup
    written_batches: list[tuple[str, str]] = []

    try:
        for _, row in valid_meta.iterrows():
            x_path = str(row["X_path"])
            y_path = str(row["y_path"])
            n = int(row["num_windows"])

            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                raise FileNotFoundError(
                    f"Missing batch files for batch_id={row['batch_id']}: {x_path}, {y_path}"
                )

            if X_final is not None:
                # X: mmap read
                X_batch = np.load(x_path, mmap_mode="r")
                try:
                    if X_batch.shape != (n, L, F):
                        raise ValueError(
                            f"Shape mismatch for batch_id={row['batch_id']}: expected {(n, L, F)}, got {X_batch.shape}"
                        )
                    X_final[cursor : cursor + n, :, :] = X_batch.astype(np.float32, copy=False)
                finally:
                    # Windows cannot delete a batch file while it is mapped.
                    del X_batch

            # y: read + normalize schema
            y_chunk = pd.read_parquet(y_path)
            if len(y_chunk) != n:
                raise ValueError(
                    f"Count mismatch for batch_id={row['batch_id']}: X={n}, y={len(y_chunk)}"
                )

            y_chunk = _optimize_labels_df(y_chunk).reset_index(drop=True)

            # optional: enforce deterministic column order
            y_chunk = y_chunk.reindex(sorted(y_chunk.columns), axis=1)

            table = pa.Table.from_pandas(y_chunk, preserve_index=False)

            if parquet_writer is None:
                expected_schema = table.schema
                parquet_writer = pq.ParquetWriter(
                    tmp_y_path,
                    expected_schema,
                    compression="zstd",
                    use_dictionary=True,
                )
            else:
                # strict schema check
                if table.schema != expected_schema:
                    raise ValueError(
                        f"Parquet schema drift in batch_id={row['batch_id']}.\n"
                        f"Expected: {expected_schema}\nGot: {table.schema}"
                    )

            parquet_writer.write_table(table)

            written_batches.append((x_path, y_path))
            cursor += n

        # hard guarantee (recommended for paper reproducibility)
        if cursor != N:
            raise RuntimeError(f"Incomplete combine: wrote {cursor}/{N} windows.")

        # Windows requires the mapping to be released before renaming the file.
        if X_final is not None:
            X_final.flush()
            X_final = None
        if parquet_writer is not None:
            parquet_writer.close()
            parquet_writer = None

        # atomic commit
        os.replace(tmp_X_path, final_X_path)
        os.replace(tmp_y_path, final_y_path)

        # optional cleanup only after success
        if getattr(config, "cleanup_batches", True):
            for x_path, y_path in written_batches:
                for p in (x_path, y_path):
                    try:
                        os.remove(p)
                    except Exception as e:
                        logger.debug(f"Could not remove {p}: {e}")

    finally:
        try:
            if parquet_writer is not None:
                parquet_writer.close()
        except Exception:
            pass
        del X_final

        # best-effort cleanup of tmp files on failure (after a successful commit they
        # have been renamed away; an older final X/y is left untouched)
        for tmp in temporary_paths:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass

    logger.info(f"Combined X memmap → {final_X_path} (shape: ({N}, {L}, {F}))")
    logger.info(f"Combined y Parquet → {final_y_path} (rows: {N})")


def create_sliding_windows(
    dataframe: pd.DataFrame,
    labels_series: pd.Series,
    config: MainConfig,
) -> List[pd.DataFrame]:
    """
    Creates sliding windows from a DataFrame based on the specified
    window length and step length.

    With legacy alignment, a non-default stride shifts the extraction grid
    by half a stride. Cycle recipes start at the first included sample of the
    extraction interval.
    """
    timing = resolve_timing(config)
    if timing.mode == ONSET_ANCHORED:
        raise ValueError("Use create_windows to extract onset_anchored windows.")
    period_of_interest = config.window_extraction.period_of_interest
    if period_of_interest <= 0:
        raise ValueError("period_of_interest must be greater than zero.")

    # Extract event start and end times from labels
    t_evnt_start = float(labels_series[config.dataset.event_start_column])

    # Define the time interval of interest
    start_time = t_evnt_start - period_of_interest
    end_time = t_evnt_start + period_of_interest

    logger.debug(f"Event start: {t_evnt_start:.4f}.")
    logger.debug(f"Interval start: {start_time:.4f} to {end_time:.4f}")

    # Filter the dataframe based on the event's time window
    logger.debug(f"Dataframe size before filtering: {len(dataframe)} rows")
    try:
        dataframe[TIME_OUTPUT_NAME] = dataframe[TIME_OUTPUT_NAME].astype(np.float64)
    except KeyError:
        raise KeyError(
            f"TIME_OUTPUT_NAME '{TIME_OUTPUT_NAME}' not found in dataframe columns.\n",
            f"Available columns: {dataframe.columns.tolist()}",
        )
    # Window and step lengths below are converted with the configured rate, so the data
    # must actually be sampled at that rate.
    check_sampling_frequency(
        dataframe[TIME_OUTPUT_NAME].to_numpy(),
        config.dataset.sampling_frequency,
        sample_id=getattr(labels_series, "name", None),
    )

    logger.debug(f"Dataframe size before filtering: {len(dataframe)} rows")
    rows = period_of_interest_rows(
        dataframe[TIME_OUTPUT_NAME].to_numpy(), t_evnt_start, period_of_interest,
        crop_boundary=resolve_crop_boundary(config),
    )
    dataframe_filtered = dataframe.iloc[rows].reset_index(drop=True)

    logger.debug(f"Filtered dataframe size: {len(dataframe_filtered)} rows")

    window_size = timing.window_samples
    step_length = timing.step_samples
    offset_samples = timing.offset_samples

    windows = []
    # The origin is relative to the first sample in the extraction interval.
    current_index = offset_samples
    window_count = 0
    num_rows = len(dataframe_filtered)

    while current_index + window_size <= num_rows:
        window = dataframe_filtered.iloc[current_index : current_index + window_size]

        if not window.empty:
            windows.append(window.reset_index(drop=True))
            window_count += 1
            logger.debug(
                f"Window {window_count}: Start index = {current_index}, "
                f"End index = {current_index + window_size - 1}, Rows = {len(window)}"
            )
        else:
            logger.warning(
                f"Window {window_count + 1}: No data found between index "
                f"{current_index} and {current_index + window_size - 1}"
            )

        current_index += step_length

    return windows


def resolve_preprocessed_data_directory(config: MainConfig) -> str:
    """
    Directory holding the per-episode ``*.pkl`` files.

    New multi-dataset layout:
        dataset.preprocessed_directory / dataset.raw_foldername / preprocessed_data

    Backward-compatible fallback:
        dataset.tmp_data_directory / preprocessed_data
    """
    raw_foldername = getattr(config.dataset, "raw_foldername", "")
    preprocessed_root = getattr(config.dataset, "preprocessed_directory", "")

    if preprocessed_root and raw_foldername:
        preprocessed_data_directory = os.path.join(
            preprocessed_root,
            raw_foldername,
            "preprocessed_data",
        )
    else:
        preprocessed_data_directory = os.path.join(
            config.dataset.tmp_data_directory,
            "preprocessed_data",
        )

    if not os.path.isdir(preprocessed_data_directory):
        fallback = os.path.join(config.dataset.tmp_data_directory, "preprocessed_data")
        if os.path.isdir(fallback):
            logger.info(
                "[get_preprocessed_data] Persistent preprocessed dir %s not present; "
                "using node-local extracted data %s",
                preprocessed_data_directory,
                fallback,
            )
            preprocessed_data_directory = fallback
        else:
            raise FileNotFoundError(
                "Preprocessed data directory not found.\n"
                f"New layout path: {preprocessed_data_directory}\n"
                f"Fallback path: {fallback}"
            )
    return preprocessed_data_directory


def list_preprocessed_files(preprocessed_data_directory: str) -> List[str]:
    """Episode files (``*.pkl``) in natural order; temp files never match."""
    return natsort.natsorted(
        f
        for f in os.listdir(preprocessed_data_directory)
        if os.path.isfile(os.path.join(preprocessed_data_directory, f))
        and f.endswith(".pkl")
    )


# TODO: move somewhere else
def get_preprocessed_data(
    config: MainConfig, batch_size: int = 500
) -> Generator[Tuple[List[pd.DataFrame], List[int]], None, None]:
    """
    Load preprocessed data files in batches (see ``resolve_preprocessed_data_directory``).
    """
    preprocessed_data_directory = resolve_preprocessed_data_directory(config)

    logger.info(
        "Loading preprocessed data from %s with batch size %s",
        preprocessed_data_directory,
        batch_size,
    )

    list_of_files = list_preprocessed_files(preprocessed_data_directory)

    logger.info(
        "Found %d preprocessed files in %s",
        len(list_of_files),
        preprocessed_data_directory,
    )

    list_of_sample_ids = []
    seen_ids = set()
    one_window_per_episode = window_mode(config) == ONSET_ANCHORED
    for file in list_of_files:
        try:
            sample_id = int(file.split("_")[0])
        except ValueError as exc:
            raise ValueError(
                f"Could not infer sample_id from preprocessed filename: {file!r}. "
                "Expected format like '0_sample_<topology>.pkl'."
            ) from exc
        if one_window_per_episode:
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id {sample_id} in preprocessed file {file!r}.")
            seen_ids.add(sample_id)
        list_of_sample_ids.append(sample_id)

    for i in range(0, len(list_of_files), batch_size):
        batch_files = list_of_files[i : i + batch_size]
        batch_sample_ids = list_of_sample_ids[i : i + batch_size]

        batch_dfs = []
        valid_sample_ids = []

        for file, sample_id in zip(batch_files, batch_sample_ids):
            fpath = os.path.join(preprocessed_data_directory, file)

            try:
                df = pd.read_pickle(fpath)
            except Exception as exc:
                # Skipping would drop the episode from every dataset built from this
                # directory without anyone noticing, so stop instead.
                raise CorruptEpisodeError(
                    f"Cannot read preprocessed episode {fpath} ({type(exc).__name__}: {exc}). "
                    "Delete the file and re-run preprocessing for this episode."
                ) from exc
            batch_dfs.append(df)
            valid_sample_ids.append(sample_id)

        logger.debug(
            "Loaded batch of %d files: %s",
            len(batch_dfs),
            valid_sample_ids,
        )

        yield batch_dfs, valid_sample_ids

def get_window_file_paths(
    config: MainConfig,
    batch_id: int = 0,
    data_file_ext: str = "npy",
    labels_file_ext: str = "parquet",
    run_key: str = "",
) -> Tuple[str, str, str]:
    """
    Generate file paths for saving per-batch window data and labels.

    New multi-dataset layout:
        dataset.windows_directory / dataset.raw_foldername /
            X_<topology>_batch...
            y_<topology>_batch...

    Backward-compatible fallback:
        dataset.dataset_directory / window_extraction.windows_local_dir
    """
    windows_directory = getattr(config.dataset, "windows_directory", "")
    raw_foldername = getattr(config.dataset, "raw_foldername", "")

    if windows_directory and raw_foldername:
        output_dir = os.path.join(windows_directory, raw_foldername)
    else:
        output_dir = os.path.join(
            config.dataset.dataset_directory,
            config.window_extraction.windows_local_dir,
        )

    base_name = (
        f"{config.dataset.topology}_batch{batch_id}_"
        f"{config.window_extraction.window_length}_"
        f"{config.window_extraction.step_length_seconds}"
    )
    if uses_timing_options(config):
        base_name += timing_suffix(resolve_timing(config))
    base_name += crop_boundary_suffix(config)
    # run_key (a digest of the full config + input fingerprint) keeps batches written
    # under other settings or inputs from ever being picked up by a resume.
    if run_key:
        base_name += f"_{run_key}"

    window_data_filename = f"X_{base_name}.{data_file_ext}"
    window_labels_filename = f"y_{base_name}.{labels_file_ext}"

    return output_dir, window_data_filename, window_labels_filename

def save_windows_and_labels(
    window_data: np.ndarray,
    window_labels: pd.DataFrame,
    config: MainConfig,
    batch_id: int = 0,
    run_key: str = "",
) -> None:
    """
    Save the preprocessed window data (.npy) and labels (.parquet).

    Args:
        window_data: 3D NumPy array of extracted windows.
        window_labels: List of DataFrames containing window-level labels.
        config: Main configuration object.
        batch_id: Optional batch identifier for filenames.
    """
    logger.info(f"Saving batch {batch_id} windows and labels...")

    if window_data.size == 0 or len(window_labels) == 0:
        logger.error("No data to save. Exiting save function.")
        return

    output_dir, window_data_filename, window_labels_filename = get_window_file_paths(
        config, batch_id, run_key=run_key
    )

    os.makedirs(output_dir, exist_ok=True)
    logger.debug(f"Saving batch {batch_id} to {output_dir}")

    # --- Save data ---
    # Both files are written under temporary names and renamed only when complete, so a
    # killed job never leaves a batch that looks finished. A failure propagates: a batch
    # that is not on disk must not be recorded as valid by the caller.
    X_path = os.path.join(output_dir, window_data_filename)
    y_path = os.path.join(output_dir, window_labels_filename)
    tmp_X_path = f"{X_path}.tmp.{os.getpid()}"
    tmp_y_path = f"{y_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_X_path, "wb") as fh:
            np.save(fh, window_data)
        window_labels.to_parquet(tmp_y_path, index=False)
        os.replace(tmp_y_path, y_path)
        os.replace(tmp_X_path, X_path)
    finally:
        for tmp in (tmp_X_path, tmp_y_path):
            if os.path.exists(tmp):
                os.remove(tmp)

    logger.info(f"Batch {batch_id} saved successfully to {output_dir}")


def open_raw_memmap(
    path: str, N: int, L: int, dtype=np.float32, mode: str = "r"
) -> np.memmap:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw memmap file not found: {path}")
    if N <= 0 or L <= 0:
        raise ValueError(f"N and L must be positive, got N={N}, L={L}")

    size_bytes = os.path.getsize(path)
    itemsize = np.dtype(dtype).itemsize
    denom = N * L * itemsize

    if size_bytes % denom != 0:
        raise ValueError(
            f"Inconsistent memmap size: file has {size_bytes} bytes, "
            f"expected multiple of {denom} (N={N}, L={L}, dtype={dtype})"
        )

    F = size_bytes // denom
    if F <= 0:
        raise ValueError(f"Inferred F={F} invalid for memmap {path}")

    logger.info(
        f"[memmap-open] shape=({N}, {L}, {F}), dtype={dtype}, mode={mode}, path={path}"
    )

    return np.memmap(
        path,
        dtype=dtype,
        mode=mode,  # type: ignore[misc]
        shape=(N, L, F),
        order="C",
    )  # type: ignore[misc]


def load_meta_data(config: MainConfig) -> Dict[str, Any]:
    X_path, _ = generate_paths(config, data_file_ext="raw", labels_file_ext="parquet")
    meta_path = X_path + ".meta.json"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    return metadata


def _normalise_status_series(y: pd.DataFrame) -> pd.Series:
    """Return normalized lowercase status strings from a labels DataFrame."""
    if "status" not in y.columns:
        raise ValueError("Labels missing required column 'status'.")

    return y["status"].astype(str).str.lower()


def get_fault_start_window_indices(y: pd.DataFrame) -> np.ndarray:
    """
    Return row indices for windows that specifically contain the fault inception.

    This is intentionally narrow: it keeps only windows labeled as ``fault_start``.
    Use this when the task explicitly needs the beginning of the fault.
    """
    status_norm = _normalise_status_series(y)
    return y.index[status_norm == "fault_start"].to_numpy(dtype=np.int64)


def get_fault_present_window_indices(y: pd.DataFrame) -> np.ndarray:
    """
    Return row indices for all windows where a fault is present.

    Prefer the explicit ``y_fault_present`` flag when available. Fall back to the
    status labels for older label files that do not contain this flag.
    """
    if "y_fault_present" in y.columns:
        return y.index[y["y_fault_present"].astype(int) == 1].to_numpy(dtype=np.int64)

    status_norm = _normalise_status_series(y)
    return y.index[
        status_norm.isin({"fault_start", "in_fault", "fault_end", "cleared_fault"})
    ].to_numpy(dtype=np.int64)

def _check_against_feature_metadata(X_path: str, shape: Tuple[int, int, int]) -> None:
    """
    Refuse to use X if its meta.json records another shape.

    ``open_raw_memmap`` infers the feature count from the file size and the configured
    window length, so a window set written at another sampling rate would otherwise be
    reshaped into plausible-looking but wrong windows.
    """
    try:
        meta = load_feature_metadata(X_path)
    except FileNotFoundError:
        logger.warning("No feature metadata next to %s; shape cannot be checked.", X_path)
        return
    recorded = tuple(int(v) for v in meta.get("shape", ()))
    if recorded != tuple(shape):
        raise SamplingRateMismatchError(
            f"{X_path} was written with shape {recorded}, but the current config reads it "
            f"as {tuple(shape)}. Check dataset.sampling_frequency and "
            "window_extraction.window_length against the window set."
        )
    n_names = len(meta.get("feature_names", []))
    if n_names and n_names != shape[2]:
        raise SamplingRateMismatchError(
            f"{X_path} has {shape[2]} features but its metadata names {n_names}."
        )


def load_windows_and_labels(
    config: MainConfig,
    *,
    filter_target: bool = True,
) -> Tuple[np.memmap, pd.DataFrame, Optional[np.ndarray]]:
    """
    Load the combined window set of ``config``.

    With ``filter_target`` the labels keep only the rows usable for
    ``training.target_label``; the third value holds their indices into X.
    """
    load_time = time()
    logger.info("Loading windows and labels...")

    X_path, y_path = generate_paths(config)
    logger.info(f"Loading X from {X_path} and y from {y_path}")
    check_window_settings(X_path, config)

    y = pd.read_parquet(y_path)

    # dtype enforcement (only if present)
    if "y_fault_line" in y.columns:
        y["y_fault_line"] = y["y_fault_line"].astype("category")
    if "y_fault_location" in y.columns:
        y["y_fault_location"] = y["y_fault_location"].astype(np.float32)
    for c in ["y_event_present", "y_fault_present", "y_switch_present"]:
        if c in y.columns:
            y[c] = y[c].astype(np.int8)

    y.reset_index(drop=True, inplace=True)
    N = len(y)
    if N == 0:
        raise ValueError("Labels Parquet contains zero rows; cannot load X.")

    L = resolve_timing(config).window_samples

    X = open_raw_memmap(X_path, N=N, L=L, dtype=np.float32, mode="r")
    _check_against_feature_metadata(X_path, X.shape)

    logger.info(f"Loaded X memmap: {X.shape}, y: {y.shape}")

    row_indices = None

    if filter_target and config.training.target_label in {"y_fault_line", "y_fault_location"}:
        # indices relative to original y / X.
        # fault_start_only=True: keep only the fault inception window (narrow).
        # fault_start_only=False (default): keep all fault-present windows.
        if getattr(config.window_extraction, "fault_start_only", False):
            row_indices = get_fault_start_window_indices(y)
            filter_desc = "non-fault-start"
        else:
            row_indices = get_fault_present_window_indices(y)
            filter_desc = "non-fault-present"

        if row_indices.size == 0:
            raise ValueError("No samples left after fault-only filtering.")

        n_removed = len(y) - len(row_indices)
        logger.info(
            f"Filtered out {n_removed} {filter_desc} windows. Remaining: {len(row_indices)}"
        )

        # filtered y only
        y = y.iloc[row_indices].reset_index(drop=True)

        # additional filter for fault location only
        if config.training.target_label == "y_fault_location":
            valid_mask = y["y_fault_location"].notna().to_numpy()
            n_removed = (~valid_mask).sum()

            logger.info(
                f"Filtered out {n_removed} rows with NaN fault location. "
                f"Remaining rows: {valid_mask.sum()}"
            )

            # update original row indices so caller can subset X later
            row_indices = row_indices[valid_mask]
            if row_indices.size == 0:
                raise ValueError(
                    "No samples left after filtering out NaN fault locations."
                )

            # apply same mask to already-filtered y
            y = y.loc[valid_mask].reset_index(drop=True)

    logger.info(f"Final y: {y.shape}. Time taken: {time() - load_time:.2f} s")
    return X, y, row_indices
