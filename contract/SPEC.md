# GridWaveforms Windowed-Dataset Format — Specification

**CONTRACT_VERSION: `1.2.0`** · Status: **release candidate**. The Core (§1–6) and **both**
profiles (§7) are confirmed against real on-disk data; the producer conformance validator +
SoT-sync test are green; and the real windowing pipeline emits conformant data. Machine-readable
companions: [`manifest.schema.json`](manifest.schema.json), [`meta.schema.json`](meta.schema.json),
[`contract.json`](contract.json).

This document is **normative**. Clauses are numbered (e.g. `C-Y-003`) so conformance failures can
cite them. Keywords **MUST**, **SHOULD**, **MAY** follow RFC 2119.

## 1. Scope & philosophy

GridWaveforms produces **windowed datasets** for supervised power-grid ML (fault detection,
classification, localization). This spec defines that on-disk format so any producer or consumer
can interoperate without shared code. It is **dataset-agnostic** (the "Core") with **named
profiles** that pin per-instance parameters. Two conformant instances today: **PROTECT-90**
(published, Zenodo `10.5281/zenodo.18418330`) and **EvEMTBench-v0.2**.

Governing principles, derived from how real consumers use the data:

- **`C-PHIL-1` — Episode is the atomic unit.** Splits **MUST** keep all windows and measurement
  views of one source episode together. Use the dataset's published split when supplied.
  For ordinary episode partitions the grouping key is `sample_id`. For multi_grid double-ended
  line views, `sample_id` identifies one line in a simulation. Within the source dataset the
  parent episode is identified by `(graph_id, result_id)`.
- **`C-PHIL-2` — Store primitives, derive taxonomies.** The format stores label *primitives*
  (`event_type`, phase flags, ground, location, …). Consumers **derive** their own class sets
  (collapsed-9, phase-resolved-19, `sc_type`-4). The Core does **not** mandate a fault-class set.
- **`C-PHIL-3` — Channel selection is metadata-driven.** Consumers **MUST** select channels via
  the structured `channels` descriptor (§4), **not** by positional index or by re-parsing
  `feature_names`. Channel order and naming vary across datasets and are recorded, never assumed.

## 2. Directory layout & filenames

- `C-FS-1` A windowed partition lives at `<{family}_root>/windows/<raw_foldername>/`.
- `C-FS-2` Each partition has exactly four files for a topology `<topo>` and geometry `W`,`S`:
  `X_<topo>_W<W>_S<S>.raw`, `<X>.raw.manifest.json`, `<X>.raw.meta.json`,
  `y_<topo>_W<W>_S<S>.parquet`. A `<X>.raw.manifest.done` sentinel **MAY** also be written.
  Configurations with explicit grid alignment or cycle-based timing add a timing digest
  (`_T<digest>`) after the step in both filenames. The onset-anchored profile uses the stem
  suffix `_W<W>_Sonset_T<digest>` in place of a numeric stride.
- `C-FS-3` A consumer **MUST** locate files by the `X_<topo>_*.raw` glob and derive the siblings
  by suffix; exactly one `X` file per partition.

## 3. `X.raw` binary + geometry

- `C-X-1` `X.raw` is a raw **float32**, **C-order** memmap of shape `(n, l, f)` from `shape` in
  the manifest/meta.
- `C-X-2` **Geometry is a recorded parameter, not a constant.** `l` **MUST** equal
  `round(window_length * sampling_frequency)`. `window_length` and `step_length_seconds` are
  recorded in `manifest.config_fingerprint`; `sampling_frequency` **SHOULD** be too so the
  identity is checkable from the manifest alone.
- `C-X-3` Channels are grouped into **cubicles of 6** contiguous channels (3 currents + 3
  voltages). The **order within a cubicle is recorded** in the `channels` descriptor (§4) and is
  **not** fixed by the Core — both voltage-first and current-first datasets exist.

## 4. `meta.json` & the channel descriptor (load-bearing)

Validated by [`meta.schema.json`](meta.schema.json).

- `C-META-1` `meta.json` **MUST** contain `shape`, `dtype` (`float32`), `feature_names` (length
  `f`), and `channels`.
- `C-META-2` `channels` is an array index-aligned with the `f` axis. Each entry **MUST** give
  `index`, `cubicle` (stable key shared by the cubicle's 6 channels), `quantity`
  (`I`|`V`|`I0`|`V0`), and `phase` (`L1`|`L2`|`L3`|`L0`); and **SHOULD** give `bus`,
  `element_type` (`Line`|`Transformer`|`Load`|`ExtGrid`|`Wind`|`Other`), `element_id`, `unit`.
- `C-META-3` `feature_groups` **SHOULD** provide at least `currents` and `voltages`, and **MAY**
  add per-cubicle/-bus/-line groups. Consumers doing feature-subset selection, relay ablation,
  sparse-sensor masking, or observability views (relay/bus/grid; LOCAL/LINE/GLOBAL) **MUST**
  drive them from `channels`/`feature_groups` — never from hardcoded indices or name regexes.

- `C-META-4` A partition **MAY** include `timing`. Each axis records its request and unit
  (`seconds` or nominal power-system `cycles`), its count in samples and its effective duration
  in seconds. A cycle request requires `nominal_frequency_hz`; `sampling_frequency_hz` is the
  recording rate. Counts are rounded to the nearest sample, ties to even. The first window
  starts `offset_samples` from the first retained sample of the extraction interval.
  `interval_start` gives zero offset. The legacy grid uses zero for a step matching the
  rounded 5 ms stride and otherwise half the step, rounded down to whole samples.
  Each subsequent window advances by exactly `step_samples`. A window at time `t` spans
  sample times from `t` to `t + (window_samples - 1) / sampling_frequency_hz`.
  The exclusive geometric end is `t + window_seconds`. Historical seconds-based labels
  retain their requested duration when it differs from this effective duration.
  Relay exports **MUST** preserve the recorded timing of the source.
  If a manifest fingerprints the timing block, it **MUST** agree with the metadata.
  The onset-anchored profile **MUST** record identical `timing` blocks in both sidecars,
  with `mode: onset_anchored` and `anchor_rule: first_sample_at_or_after`. It records the
  window geometry and uses `null` for stride, alignment, and offset fields.

## 5. `manifest.json`

Validated by [`manifest.schema.json`](manifest.schema.json).

- `C-MAN-1` `status` **MUST** be `"complete"` to be consumable.
- `C-MAN-2` `config_fingerprint` **MUST** carry `topology`, `window_length`,
  `step_length_seconds`, and (Core 1.0) `contract_version`; and **SHOULD** carry
  `sampling_frequency` and `profile`. For the onset-anchored profile (1.2.0),
  `step_length_seconds` **MUST** be `null` and `sampling_frequency` is required.
- `C-MAN-3` `feature_hash` is the sha256 hex of the newline-joined `feature_names`. Consumers
  **MAY** pin it per `(topology, profile)` to detect channel-layout drift.

## 6. `y.parquet` — label primitives

Column table in [`contract.json`](contract.json) `y_columns`. Types are **logical**; physical
dtypes are unstable (the serializer downcasts) so conformance checks **MUST NOT** assert
numpy-dtype equality.

- `C-Y-4` An onset-anchored partition has at most one row per `sample_id`, with
  `window_idx=0`. Each row **MUST** record `annotated_onset_time` in seconds and a
  nonnegative `window_start_sample` (a zero-based index into the full preprocessed
  episode). `window_start_time` stores the first recorded timestamp at or after the
  annotation. Both times **MUST** be finite and retain their original precision.

- `C-Y-1` Required columns: `sample_id`, `window_idx`, `event_type`, `event_family`, `status`,
  `overlap_ratio`, `y_event_present`, `y_fault_present`, `y_phase_A/B/C`, `y_is_grounded`,
  `y_fault_line`, `y_fault_location`. Row count **MUST** equal `n`.
- `C-Y-2` `event_type` ∈ the event vocab (§ vocab in `contract.json`, derived from the producer enums). `event_family` ∈ {`normal`,`fault`,`switching`,`other`}.
- `C-Y-3` **Flag columns are non-null**: `y_*_present`, `y_phase_*`, `y_is_grounded` are `int8` in
  `{0,1}` (0 for non-fault windows). `y_fault_line` (str) and `y_fault_location` (float) are
  **nullable** and are episode-constant on line faults.
- `C-Y-4` `sample_id` identifies the windowed episode or its individual line view. Use the source
  episode grouping described in `C-PHIL-1` for splitting.
- `C-Y-5` Profiles **MAY** add columns (e.g. PROTECT-90 `sc_type`, `phase_select`, `fault_target`,
  `sc_location`; switching columns). Unknown columns are permitted (reserved-keys policy).

## 7. Profiles

> Both profiles are **confirmed against real on-disk `meta.json`/`manifest.json`**. The Core
> (§1–6) does not depend on either. **Key evidence:** the two profiles use *different*
> feature-name grammars (`Isec/Usec`+`1-2A` vs `cur/vol`+`01_02A`) — so the Core mandates the
> structured `channels` descriptor as the machine interface and treats the per-profile regex as
> documentation only.

### 7.1 Profile `PROTECT-90` — **confirmed**
`topology hv_double_line_90kv`, `raw_foldername PROTECT-90`, `sampling_frequency 6400`,
48 channels (8 cubicles × 6); `W` recorded (`0.05`→`l=320`, `0.02` both on disk). Confirmed name
form (real `meta.json`): `Bus_{bus}_Line_{from}_{to}{A|B}_{cur|vol}_L{p}_{A|V}`, e.g.
`Bus_1_Line_01_02A_cur_L1_A` — `bus` integer, **zero-padded** `from`/`to`, quantity token
`cur`/`vol`, **current-first**. The windower **preserves** the published Zenodo naming (it does
*not* rename to `Isec/Usec`). `feature_groups` ships `currents`/`voltages` + element-type groups.
Derived taxonomy: `sc_type`(4: LLL/LL/SLG/LLG) + `phase_select`.

### 7.2 Profile `EvEMTBench-v0.2` — **confirmed**
Topologies DoubleLine-110 / CigreMV-20 / TestGrid-110 / IEEE39-345; families
`benchmark`/`adapt_grid`/`train`; `sampling_frequency 9600`; `S=0.005`; `W` is a **recorded
choice** — both `0.05` (`l=480`) and `0.02` (`l=192`) exist on disk. Confirmed name form (real
`meta.json`): `Bus_{bus}_{type}_{id}_{qty}_{phase}_{unit}`, e.g. `Bus_1_Line_1-2A_Isec_L1_A`,
`Bus_1_Transformer_1-ExtGrid1_Isec_L1_A` — **`bus` is normalized to an integer** (not `MainBus1`),
`qty ∈ {Isec,Usec,I0,U0}`, **current-first**. Line-bay `id = <from>-<to><circuit>` (e.g. `1-2A`);
the observability oracle uses only `type=Line` cubicles. `feature_groups` already ships
`currents`/`voltages` + element-type groups, so the `channels` descriptor is directly derivable.
Derived taxonomy: collapsed-9 (`event_type` restricted to the 9 fault strings), with a
benchmark-owned frozen index order and the LOCAL/LINE/GLOBAL oracle implemented in `evemtbench`.

## 8. Versioning

- `C-VER-1` `CONTRACT_VERSION` is semver. **MAJOR**: any change that can break a conformant
  reader (remove/rename a required column, change a vocab value, change the geometry rule,
  change the descriptor schema). **MINOR**: additive (new optional column, new profile, new
  reserved key). Support for an added profile requires a reader for that profile.
  **PATCH**: clarifications with no wire effect.
- `C-VER-2` A dataset records the `contract_version` it was written against. A published dataset
  (e.g. PROTECT-90 on Zenodo) is **pinned** to its `contract_version` and **MUST NOT** be
  regenerated under a later version without a new dataset release.
- `C-VER-3` Each event vocabulary in `contract.json` **MUST** contain exactly the values of the corresponding producer enums. From the source checkout, verify the vocabulary with
  `pytest tests/unit/test_contract_conformance.py::test_contract_vocab_matches_enums_sot`.
