# constants.py
from __future__ import annotations

from typing import Final, Dict, Set, Pattern
import re
from typing import Literal


# ---------------------------------------------------------------------
# Global / topology-agnostic constants
# ---------------------------------------------------------------------

# Index positions
FAULT = 0
FAULT_TARGET = 1
FAULT_LOCATION = 2
PHASE_SELECT = 3
SAMPLE_ID = 4
SC_TYPE = 5

# NOTE (contract C-META-2/C-X-3): channel ORDER is dataset-specific and is NOT globally fixed.
# The authoritative per-dataset order is the structured `channels` descriptor in each meta.json;
# select channels with gridwaveforms.channel_layout.channel_indices, not with these positions.
# They give the positions within a relay's 6-channel block for the current-first layout that
# every known dataset uses (EvEMTBench 'Isec' then 'Usec', PROTECT-90 'cur' then 'vol', and the
# legacy 90 kV EMT export). They used to be swapped, so code that zeroed VOLTAGE_CHANNELS
# removed the currents. Code that still masks by position must first call
# gridwaveforms.channel_layout.check_relay_block_layout.
CURRENT_CHANNELS = [0, 1, 2]
VOLTAGE_CHANNELS = [3, 4, 5]

# FAULT LABEL VALUES
LABEL_NO_FAULT_CLASS = 0
LABEL_FAULT_CLASS = 1

# Default stride settings for window extraction (in seconds)
DEFAULT_STRIDE = 0.005  # 5 ms stride for 6.4 kHz

TIME_OUTPUT_NAME: Final[str] = "time_s"

LABEL_MAPPINGS = {
    "FAULT": (FAULT, int),
    "FAULT_TARGET": (FAULT_TARGET, object),
    "FAULT_LOCATION": (FAULT_LOCATION, float),
    "PHASE_SELECT": (PHASE_SELECT, int),
    "SC_TYPE": (SC_TYPE, int),
    "SAMPLE_ID": (SAMPLE_ID, int),
}

TaskType = Literal["binary", "multiclass", "regression"]

FAULT_TARGET_TASK_TYPE: Dict[str, TaskType] = {
    "fault": "binary",
    "fault_line": "multiclass",
    "fault_class": "multiclass",
    "fault_location": "regression",
    "y_fault_present": "binary",
    "y_fault_location": "regression",
    "event_type": "multiclass",
    "y_fault_line": "multiclass",
}

# Mapping from (SC_TYPE, PHASE_SELECT) to a topology-independent fault class ID.
# SC_TYPE is the short-circuit type index and PHASE_SELECT is the phase-selection index;
# together they define a unique fault mode that is encoded as a compact integer label.
# For example, (SC_TYPE=1, PHASE_SELECT=2) corresponds to fault class ID 4.
FAULT_CLASSES = {
    (0, 0): 1,
    (0, 1): 1,
    (0, 2): 1,
    (1, 0): 2,
    (1, 1): 3,
    (1, 2): 4,
    (2, 0): 5,
    (2, 1): 6,
    (2, 2): 7,
    (3, 0): 8,
    (3, 1): 9,
    (3, 2): 10,
}


# ------------------------------------------------------------------
# Fault label ↔ ID — the PHASE-RESOLVED (19-class) DERIVED taxonomy.
# ------------------------------------------------------------------
# This is ONE of several derived fault-class taxonomies (see contract.json
# `derived_taxonomies`): it is consumed by the downstream deep-learning /
# fault-classification-localization projects, which build a phase-resolved label from the
# stored primitives (event_type + y_phase_* + y_is_grounded) and map it to an id here.
# It is NOT the single source of truth for the *stored* event vocabulary — that is
# `gridwaveforms.schemas.enums.EventType` (the coarse `event_type` written to y.parquet).
# EvEMTBench instead uses a collapsed-9 taxonomy and PROTECT-90 a 4-class sc_type taxonomy.
FAULT_LABEL_TO_ID = {
    "no_fault": 0,
    # ---- 1-phase-to-ground ----
    "flt_1phg_shc_AG": 1,
    "flt_1phg_shc_BG": 2,
    "flt_1phg_shc_CG": 3,
    # ---- 2-phase (no ground) ----
    "flt_2ph_shc_AB": 4,
    "flt_2ph_shc_AC": 5,
    "flt_2ph_shc_BC": 6,
    # ---- 2-phase-to-ground ----
    "flt_2phg_shc_ABG": 7,
    "flt_2phg_shc_ACG": 8,
    "flt_2phg_shc_BCG": 9,
    # ---- 3-phase ----
    "flt_3ph_shc_ABC": 10,
    # Faults with Arc
    "flt_1phg_shc_w_arc_AG": 11,
    "flt_1phg_shc_w_arc_BG": 12,
    "flt_1phg_shc_w_arc_CG": 13,
    # Incipient faults
    "flt_1phg_incipient_AG": 14,
    "flt_1phg_incipient_BG": 15,
    "flt_1phg_incipient_CG": 16,
    # Incipient faults with Arc
    "flt_1phg_incipient_w_arc_AG": 17,
    "flt_1phg_incipient_w_arc_BG": 18,
    "flt_1phg_incipient_w_arc_CG": 19,
}

FAULT_ID_TO_LABEL = {v: k for k, v in FAULT_LABEL_TO_ID.items()}


MIN_DELTA = 0.001  # window inclusion tolerance

# Example sub-header: "n:U:bus1:A in kV" or "m:I0:bus2 in kA"
PF_SUBCOL_REGEX = re.compile(
    r"^(?P<prefix>[nm])\s*:\s*(?P<quantity>U0|U|I0|I)\s*:\s*(?P<bus>bus[12])(?:\s*:\s*(?P<phase>[ABC]))?\s+in\s+(?P<unit>kV|kA)(?:\.(?P<dup>\d+))?$"
)

QUANTITY_MAP: Final[Dict[str, str]] = {  # PF -> our tag
    "U": "Usec",  # phase voltage
    "U0": "U0",  # zero-sequence voltage (phase will be L0)
    "I": "Isec",  # phase current
    "I0": "I0",  # zero-sequence current (phase will be L0)
}
PHASE_MAP: Final[Dict[str, str]] = {  # PF -> our tag
    "A": "L1",
    "B": "L2",
    "C": "L3",
}


###
BUS_IDS: Final[Set[str]] = {"bus1", "bus2"}

UNIT_ALLOWED: Final[Set[str]] = {"kV", "kA"}

# Output name template (stable, parseable) # Example: "Cable_1a_bus1_vol_L1_kV"
OUTPUT_NAME_TEMPLATE: Final[str] = "Bus_{bus}_{type}_{id}_{qty}_{phase}_{unit}"

FAULT_TARGET_TO_OUTPUT_DIM = {
    "y_fault_present": 1,  # Binary classification: fault / no fault
    "y_event_present": 1,  # Binary classification: event / no event
    "y_fault_location": 1,  # Regression: fault location (in percentage of line length)
    "y_fault_line": 4,  # Multi-class classification: fault on which line
}

# Topology-specific observability structure (bus -> relay indices), used downstream for
# relay/bus/grid observability levels and sparse-sensor masking. This is Double-Line-specific
# and conceptually belongs in that topology's *profile metadata* rather than a global constant;
# kept here for backward compatibility with existing consumers. Derive per-dataset equivalents
# from the `channels` descriptor (bus/cubicle fields) instead of hardcoding for new topologies.
BUS_TO_RELAY_MAPPING = {1: [0, 1], 2: [2, 3, 4, 5], 3: [6, 7]}
