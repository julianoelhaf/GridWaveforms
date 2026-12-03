# # gridwaveforms/schemas/events.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from gridwaveforms.schemas.enums import (EventFamily, EventType, FaultCategory,
                                      PhaseTag, WindowStatus, SwitchCategory)

# =========================
# --- Helpers
# =========================

def _format_label(value: Optional[Union[str, Enum]]) -> str:
    """
    Convert underscore names or enum values to Title Case strings.

    Examples
    --------
    'flt_2phg_shc'       -> 'Flt 2Phg Shc'
    Status.IN_FAULT      -> 'In Fault'
    None                 -> '-'
    """
    if value is None:
        return "-"
    if isinstance(value, Enum):
        value = value.value
    return str(value).replace("_", " ").title()

# =========================
# --- Episode-level labels
# =========================


@dataclass(frozen=True)
class EpisodeLabels:
    """
    Episode-level metadata and labels describing a single simulated or observed event.

    This structure is intended to be:
    - fully deterministic (derived from the raw event table),
    - stable across preprocessing versions,
    - and independent of window-level labeling.
    """

    # Primary identifiers
    sample_id: int
    event_type: EventType              # e.g., EventType.flt_2phg_shc
    event_family: EventFamily          # normal | fault | switching | other

    # Timing (seconds)
    t_event_start: float                     # events/event_start
    t_event_end: float                       # derived (event-specific)

    # Fault meta (may be N/A for non-fault)
    fault_category: Optional[FaultCategory]  # categorical; None for non-fault (derived from event_type)
    is_grounded: Optional[int]               # 1/0 or None (derived from event_type)
    phase_select: Optional[PhaseTag]         # 'A','B','C','AB','BC','CA','ABC' or None
    phase_A: int                             # 0/1
    phase_B: int                             # 0/1
    phase_C: int                             # 0/1
    fault_line: Optional[str]                # events/event_flt_target_line
    fault_location: Optional[float]          # % along line (1–99) or None (events/event_flt_target_line_location)
    r_fault_shc: Optional[float]             # Ohm or None (events/event_flt_shc_resistance)
    r_fault_hif: Optional[float]             # Ohm or None (events/event_flt_hif_resistance)
    is_arc: Optional[int]                    # 1/0 or None (events/event_iflt_arc_on)
    iflt_duration: Optional[float]           # seconds or None (events/event_iflt_duration)

    # Switching meta (may be N/A for non-switching)
    switch_category: Optional[SwitchCategory]  # derived from event_type; None for non-switching
    switch_target_bus: Optional[str]           # events/event_switch_target_bus or None
    switch_action: Optional[str]               # "on"/"off", derived from event_type; None for non-switching

    def __str__(self) -> str:
        loc_str = f"{self.fault_location:.1f}%" if self.fault_location is not None else "-"
        grounded_str = "Yes" if self.is_grounded else "No" if self.is_grounded == 0 else "-"
        arc_str = "Yes" if self.is_arc else "No" if self.is_arc == 0 else "-"
        phase_str = self.phase_select.value if self.phase_select is not None else "n/a"

        # Human-friendly event label (uses EventType.label)
        event_label = self.event_type.label

        return (
            f"Episode {self.sample_id}: {event_label} "
            f"(Family: {self.event_family.value}) | "
            f"Start {self.t_event_start:.4f}s | "
            f"Phase {phase_str} | "
            f"Grounded: {grounded_str}, Arc: {arc_str} | "
            f"Line: {self.fault_line or '-'} @ {loc_str}"
        )



# =========================
# --- Window-level labels
# =========================

@dataclass
class WindowLabels:
    """
    Window-level labels and targets for detection, classification, and localization.

    All flags are 0/1 integers; categorical fields are None for windows
    where they are not applicable (e.g., non-fault / non-switch windows).
    """

    # Keys
    sample_id: int
    window_idx: int
    window_start_time: float
    window_duration: float

    # Derived timing/meta (copied from episode for convenience)
    event_type: EventType
    event_family: EventFamily
    status: WindowStatus
    dt_start: float                       # t_w - t_start
    overlap_ratio: float                  # |Iw ∩ [t_start, t_end]| / W

    # Primary detection target (any non-normal event present in window)
    y_event_present: int                  # 0/1 (fault or switching)

    # Fault classification targets 
    y_fault_present: int                          # 0/1
    y_fault_category: Optional[FaultCategory]     # shc | hif | incipient; None if no fault
    y_is_grounded: Optional[int]                  # 1/0 for fault windows, None otherwise
    y_phase_A: Optional[int]                      # 0/1 for fault windows, None otherwise
    y_phase_B: Optional[int]                      # 0/1 for fault windows, None otherwise
    y_phase_C: Optional[int]                      # 0/1 for fault windows, None otherwise

    # Fault localization
    y_fault_line: Optional[str]                   # Categorical; only for fault windows
    y_fault_location: Optional[float]             # % along line (1–99); only for fault windows

    # Switching-related targets / flags
    y_switch_present: int                         # 0/1
    y_switch_category: Optional[SwitchCategory]   # cable | load | capacitor | ohl | motor_start | inrush
    y_switch_target_bus: Optional[str]            # Categorical; only for switch windows
    y_switch_action: Optional[str]                # Categorical ("on"/"off"); only for switch windows

    def __str__(self) -> str:
        det_str = "Detected" if self.y_event_present else "Clean"
        status_str = _format_label(self.status)
        family_str = _format_label(self.event_family)
        fault_cat_str = _format_label(self.y_fault_category) if self.y_fault_category else "-"

        # Phases: handle None as 0/False
        phase_flags = [
            bool(self.y_phase_A) if self.y_phase_A is not None else False,
            bool(self.y_phase_B) if self.y_phase_B is not None else False,
            bool(self.y_phase_C) if self.y_phase_C is not None else False,
        ]
        ph_str = "".join(p for p, on in zip("ABC", phase_flags) if on) or "–"

        # Fault location
        loc_str = f"{self.y_fault_location:.1f}%" if self.y_fault_location is not None else "–"

        # Switch summary
        if self.y_switch_present:
            switch_cat = self.y_switch_category.value if self.y_switch_category else "unknown"
            switch_bus = self.y_switch_target_bus or "-"
            switch_action = self.y_switch_action or "-"
            switch_str = f"{switch_cat} ({switch_action}) @ {switch_bus}"
        else:
            switch_str = "none"

        return (
            f"Window {self.window_idx} (Sample {self.sample_id}) | "
            f"{det_str} | {self.event_type.label} "
            f"({family_str}) | "
            f"Status: {status_str}, Δt={self.dt_start:.4f}s, Overlap={self.overlap_ratio:.2f} | "
            f"Fault: {'yes' if self.y_fault_present else 'no'} "
            f"[{fault_cat_str}], Phases: {ph_str}, Loc: {loc_str} | "
            f"Switch: {switch_str}"
        )

