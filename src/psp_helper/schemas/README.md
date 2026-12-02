# Canonical schemas

This directory defines the **stable enums and dataclasses** used for event metadata, episode information, and sliding-window labels throughout the protection ML pipeline.  
All enums are **string-valued** to guarantee reproducibility across exports (CSV/Parquet), ML models, and long-term dataset versions.

---

## 1. Event-Level Enums

### **EventFamily**

Coarse grouping used for top-level logic:

- `normal` - steady-state
- `fault` - SHC, HIF, incipient
- `switching` - load/cable/line operations, inrush
- `other` - anomalies, noise, stabilization

### **EventType**

Fine-grained identifiers for specific events (e.g., `switch_load_on`, `flt_2phg_shc`).  
Each provides `.label` for human-readable names in plots/reports.

Fallback members: `no_event` (a clean, no-fault episode → family `normal`) and
`unknown` (unrecognized / out-of-distribution → family `other`).

### **FaultCategory**

Physical class of a fault:

- `shc`
- `hif`
- `incipient`

### **SwitchCategory**

Normalized switching types:
`cable`, `load`, `capacitor`, `ohl`, `motor_start`, `inrush`

---

## 2. Episode-Level Schema (`EpisodeLabels`)

Deterministic metadata for **one disturbance**.  
Derived directly from the raw event table and **independent of windowing**.

Includes:

- identifiers: `sample_id`, `event_type`, `event_family`
- timing: `t_event_start`, `t_event_end`
- fault meta: category, phases, grounding, arc, location, resistances
- switching meta: category, target bus, action

Used as the *source of truth* for window labeling.

---

## 3. Window-Level Schema (`WindowLabels`)

Contains all **per-window learning targets** and derived timing features.

### Core fields

- window info: `window_idx`, `window_start_time`, `window_duration`
- event metadata copied from episode
- timing features: `dt_start`, `overlap_ratio`

### Detection targets

- `y_event_present` - any disturbance in the window (0/1)

### Fault targets

- `y_fault_present`  
- category: `y_fault_category`  
- per-phase flags: `y_phase_A/B/C`  
- grounding: `y_is_grounded`  
- localization: `y_fault_line`, `y_fault_location`

### Switching targets

- `y_switch_present`  
- `y_switch_category`, `y_switch_target_bus`, `y_switch_action`

---

## 4. WindowStatus

Unified label for each window:

**Fault-related**
`pre_fault`, `fault_start`, `in_fault`, `fault_end`, `post_fault`, `cleared_fault`

**Switch-related**
`pre_switch`, `switch_event`, `transient_state`, `post_switch`

**Neutral**
`clean`, `unknown`

This provides *one consistent status column* for all ML datasets.

---

## 5. PhaseTag

Represents which phases are involved in a fault:
`A`, `B`, `C`, `AB`, `BC`, `CA`, `ABC`, `UNKNOWN`

---

## Summary

These schemas define the **canonical vocabulary** used across:

- event parsing  
- episode metadata  
- sliding-window labeling  
- dataset generation  
- ML training and evaluation  

By enforcing consistent enums and structured labels, the entire pipeline remains clear, stable, and reproducible across experiments and dataset versions.
