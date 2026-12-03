# gridwaveforms/schemas/enums.py
from enum import Enum

# ======================================================
# --- Event categories and subtypes
# ======================================================


class EventFamily(str, Enum):
    """
    Coarse-grained grouping of event types used for high-level logic.

    NORMAL    = clean background behavior; no disturbance of any kind.
    FAULT     = electrical fault events (SHC, HIF, incipient, etc.).
    SWITCHING = intentional operational events (breaker, cable, load, etc.).
    OTHER     = disturbances that are not faults or switching
                (noise tests, stabilization periods, synthetic anomalies).
    """

    NORMAL = "normal"
    FAULT = "fault"
    SWITCHING = "switching"
    UNKNOWN = "other"


# Human-readable names for each EventType (used for plotting / reports)
_DESCRIPTIONS = {
    # Switching
    "switch_cable_on": "Cable On Switching",
    "switch_cable_off": "Cable Off Switching",
    "switch_load_on": "Load Connection",
    "switch_load_off": "Load Disconnection",
    "switch_cap_on": "Capacitor Connection",
    "switch_cap_off": "Capacitor Disconnection",
    "switch_ohl_on": "Overhead Line Connection",
    "switch_ohl_off": "Overhead Line Disconnection",
    "switch_motor_start": "Motor Start",
    "switch_inrush_lv": "LV Transformer Inrush",
    "switch_inrush_hv": "HV Transformer Inrush",
    "switch_gen_trip": "Generator Trip",
    "switch_ibr_trip": "IBR Trip",
    # Faults
    "flt_1phg_shc": "Single Line-to-Ground Fault (SHC)",
    "flt_2ph_shc": "Line-to-Line Fault (SHC)",
    "flt_2phg_shc": "Double Line-to-Ground Fault (SHC)",
    "flt_3ph_shc": "Three-Phase Short-Circuit (SHC)",
    "flt_1phg_hif": "High-Impedance Single Line-to-Ground Fault",
    "flt_1phg_hif_w_arc": "High-Impedance Single Line-to-Ground Fault (with Arc)",
    "flt_1phg_incipient": "Incipient Ground Fault",
    "flt_1phg_shc_w_arc": "Single Line-to-Ground Fault (SHC) with Arc",
    "flt_1phg_incipient_w_arc": "Incipient Ground Fault (with Arc)",
    # Fallback
    "no_event": "No Event",
    "unknown": "Unknown Event",
}


class EventType(str, Enum):
    """
    Enumeration of all concrete event types occurring in the dataset.
    Covers both switching operations and fault scenarios, plus a generic
    'unknown' catch-all for unlabeled or out-of-distribution events.
    """

    # --- Switching events ---
    switch_cable_on = "switch_cable_on"
    switch_cable_off = "switch_cable_off"
    switch_load_on = "switch_load_on"
    switch_load_off = "switch_load_off"
    switch_cap_on = "switch_cap_on"
    switch_cap_off = "switch_cap_off"
    switch_ohl_on = "switch_ohl_on"
    switch_ohl_off = "switch_ohl_off"
    switch_motor_start = "switch_motor_start"
    switch_inrush_lv = "switch_inrush_lv"
    switch_inrush_hv = "switch_inrush_hv"
    switch_gen_trip = "switch_gen_trip"
    switch_ibr_trip = "switch_ibr_trip"

    # --- Fault events ---
    flt_1phg_shc = "flt_1phg_shc"
    flt_2ph_shc = "flt_2ph_shc"
    flt_2phg_shc = "flt_2phg_shc"
    flt_3ph_shc = "flt_3ph_shc"
    flt_1phg_hif = "flt_1phg_hif"
    flt_1phg_hif_w_arc = "flt_1phg_hif_w_arc"
    flt_1phg_incipient = "flt_1phg_incipient"
    flt_1phg_shc_w_arc = "flt_1phg_shc_w_arc"
    flt_1phg_incipient_w_arc = "flt_1phg_incipient_w_arc"

    # --- Fallback ---
    no_event = "no_event"
    unknown = "unknown"

    @property
    def label(self) -> str:
        """
        Human-readable label for visualization or reporting.

        Falls back to the raw value if no description is defined in
        _DESCRIPTIONS.
        """
        return _DESCRIPTIONS.get(self.value, self.value)


class FaultCategory(str, Enum):
    """
    High-level physical category of a fault event.

    SHORT_CIRCUIT  = conventional short-circuit (low impedance).
    HIGH_IMPEDANCE = high-impedance fault with reduced current levels.
    INCIPIENT      = slowly developing fault with weak early signatures.
    """

    SHORT_CIRCUIT = "shc"
    HIGH_IMPEDANCE = "hif"
    INCIPIENT = "incipient"


class SwitchCategory(str, Enum):
    """
    High-level category of switching events, independent of the
    specific device instance in the grid model.
    """

    CABLE = "cable"
    LOAD = "load"
    CAPACITOR = "capacitor"
    OHL = "ohl"
    MOTOR_START = "motor_start"
    INRUSH = "inrush"
    GENERATOR = "generator"
    IBR = "ibr"


# ======================================================
# --- Window-level status labels
# ======================================================


class WindowStatus(str, Enum):
    """
    Unified window-level label used for ML tasks and analysis.

    CLEAN           = no disturbance in the window.
    PRE_FAULT       = window directly before fault inception.
    FAULT_START     = window containing the fault inception instant.
    IN_FAULT        = fault is fully established within the window.
    FAULT_END       = window containing the fault clearing instant.
    POST_FAULT      = window after fault clearing (system recovering).
    PRE_SWITCH      = window directly before a switching action.
    SWITCH_EVENT    = window containing the switching operation itself.
    TRANSIENT_STATE = non-fault transient following switching.
    POST_SWITCH     = window after transients have decayed.
    UNKNOWN         = undefined or unclassified window status.
    """

    CLEAN = "clean"
    PRE_FAULT = "pre_fault"
    FAULT_START = "fault_start"
    IN_FAULT = "in_fault"
    FAULT_END = "fault_end"
    POST_FAULT = "post_fault"
    CLEARED_FAULT = "cleared_fault"

    PRE_SWITCH = "pre_switch"
    SWITCH_EVENT = "switch_event"
    TRANSIENT_STATE = "transient_state"
    POST_SWITCH = "post_switch"

    UNKNOWN = "unknown"


# ======================================================
# --- Phase selections
# ======================================================


class PhaseTag(str, Enum):
    """
    Phase or phase combination affected by an event.

    Single phases: A, B, C
    Phase-to-phase: AB, BC, CA
    Three-phase: ABC
    UNKNOWN: phase involvement not specified or not applicable.
    """

    A = "A"
    B = "B"
    C = "C"
    AB = "AB"
    BC = "BC"
    CA = "CA"
    ABC = "ABC"
    UNKNOWN = "UNKNOWN"


# ======================================================
# --- Dataset families
# ======================================================


class DatasetFamily(str, Enum):
    """The two dataset families this toolkit preprocesses.

    PROTECT90   = the single double-line 90 kV dataset (the PROTECT-90 public
                  release and its legacy raw form). German PODES headers,
                  vol/cur channels, numeric sc_type/phase_select labels.
    EVEMTBENCH  = the EvEMTBench benchmark (DoubleLine 110 kV, TestGrid110kV,
                  CigreMVGrid 20 kV, IEEE39 345 kV). PowerFactory/PODES headers
                  (Isec/Usec).
    """

    PROTECT90 = "protect90"
    EVEMTBENCH = "evemtbench"
