# Contract changelog

All notable changes to the GridWaveforms windowed-dataset format. Versioning: semver per SPEC §8
(`C-VER-1`).

## 1.2.0 — unreleased

- Add an onset-anchored profile for materialized windows. It records the annotated onset,
  the first retained sample and its timestamp, and a null stride. Sliding partitions
  continue to be written against 1.1.0.

## 1.1.0 — unreleased

Partitions can record the requested lookback, step and units along with the actual sample
grid in the optional `meta.timing` object. The manifest fingerprints non-default timing
requests. Published partitions using contract 1.0 remain readable.

`contract_check.validate_window_set` now enforces rules the spec already states:

- `C-META-2`: each `channels` entry must agree with its `feature_names` entry (quantity, phase,
  cubicle). A descriptor written for another channel order, e.g. with voltages and currents
  swapped, used to pass.
- `C-X-3`: each cubicle holds the three phase currents and three phase voltages (L1-L3); the
  order within the cubicle stays free.
- `C-X-1`: `meta.shape` must equal the manifest's `(n, l, f)`, and `X.raw` must be exactly
  `n·l·f·4` bytes.

## 1.0.0 — 2026-07-01

Initial released specification of the existing on-disk format (retro-documented; no wire change).

- **Core** — directory/filename layout; `X.raw` float32 C-order `(n,l,f)` with `l=round(W·fs)`;
  `manifest.json` + `meta.json` JSON Schemas; `y.parquet` **label primitives** table with logical
  types + nullability; event vocabulary derived from the producer enums (SPEC §8, C-VER-3).
- **New, load-bearing:** the `channels` structured per-channel descriptor in `meta.json`
  (relay/cubicle, bus, line, phase, quantity) — the primary channel-selection interface; channel
  order becomes recorded, not assumed.
- **New:** `contract_version` (+ recommended `profile`) recorded in `manifest.config_fingerprint`.
- **Profiles:** `PROTECT-90` and `EvEMTBench-v0.2` — **both confirmed against real on-disk
  `meta.json`/`manifest.json`**. Confirmed that the two use *different* feature-name grammars
  (EvEMTBench `Bus_1_Line_1-2A_Isec_L1_A`; PROTECT-90 `Bus_1_Line_01_02A_cur_L1_A`), which is why
  the Core mandates the structured `channels` descriptor rather than one grammar.

### Release checklist (all satisfied)
1. ~~Confirm each profile's real `feature_names` + `config_fingerprint`.~~ **Done** (both profiles).
2. ~~Fill the profile `feature_name_regex` blocks.~~ **Done.**
3. ~~Producer conformance validator + SoT-sync test green on both profiles.~~ **Done.**
4. ~~Real windowing pipeline emits conformant data.~~ **Done** — DoubleLine adapt_grid W=0.05
   regenerated with the `channels` descriptor; `check_windows` conformance green.
