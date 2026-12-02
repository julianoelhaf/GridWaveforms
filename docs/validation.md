# Scientific compatibility and research use cases

## Compatibility promise

For a new study, start with Python 3.12 and pin the GridWaveforms release used to prepare your data. The package installation floor is Python 3.10. The table gives the environments selected for release checks.

| Environment | Role | Release check |
| --- | --- | --- |
| Linux, Python 3.10 | Legacy paper environments | Install both verified archives separately and run the tutorial and relay smoke test. |
| Linux, Python 3.12 | Reference environment | Run the full source and shipped-source suites, the pinned downstream reader, and both archive smoke tests. |
| Linux, Python 3.15 | Current-Python target | Run the same two archive smoke tests. |
| macOS, Python 3.12 | Laptop target | Run both archive smoke tests on the GitHub-hosted `macos-latest` runner. |

Each smoke test installs the `contract` extra, checks dependency consistency, creates a synthetic episode, exports relay windows, reads a current-first terminal with explicit units and checks the historical CLI configuration. Linux archive rehearsals have exercised Python 3.10, 3.12 and 3.15. For native macOS results, consult the installed-archive job in the hosted Verify run for the release commit. The Linux 3.12 test suites exercise optional PyTorch functionality.

| Interface | Commitment |
| --- | --- |
| Documented `gridwaveforms` Python API and module commands | Preserve documented calls and scientific defaults through compatible updates. `open_windows` exposes stored global channel order and aligned labels. Selecting a relay requires an explicit order. |
| Window contract 1.x | The package and file format have independent versions. Breaking a conformant reader requires a new contract major. Optional additions are minor changes. Cite the exact contract, dataset release and split used. [Contract versioning](../contract/SPEC.md#8-versioning) |
| RTE and SoCal field previews | The documented RTE study CSV and single-meter SoCal capture readers preserve declared units and timestamps or the supplied sample clock. These preview interfaces may evolve as additional recording formats are validated. |

Use the changelog to track API deprecations and migrations. Before changing a documented channel order, unit convention, label meaning or decision-time rule, record the old and new behavior, the first affected version, the migration and a regression example. Apply the contract version rules to on-disk changes. Published partitions keep their recorded contract and dataset version.

## Candidate scope

The GridWaveforms package version is 0.3.0rc5. The timing extension targets window contract 1.1.0 and adds optional metadata for new partitions. Readers accept existing 1.0 partitions. The contract names the original PROTECT-90 and EvEMTBench-v0.2 window profiles. A profile name identifies a representation. Raw dataset releases and evaluation split releases have their own versions.

| Source and user need | Public promise | Verification performed |
|---|---|---|
| [IJEPES framework](https://github.com/julianoelhaf/protection-eval-framework/blob/3fb82c9/runs/harnesses/build_windows_10ms.py), 10 ms decision windows | Preserve waveform, channel order, episode identity, window timing and labels of a reference episode. | Ran the framework harness with the historical helper `f2713ce` and the candidate on train-eligible PROTECT-90 episode 3 from the local preprocessed reference cache. The 31 × 64 × 48 arrays and compared label columns agree exactly. Waveform SHA-256 is `338516ed28aea8856d8933fc414b161439257aeb855e66d185278c588651b312`. The synthetic onset test additionally checks clean, onset, and in-fault rows. |
| [EvEMTBench public reader](https://github.com/EvEMTBench/evemtbench-benchmark/blob/8ab5cf1/src/evemtbench/data/windows.py), episode reconstruction | An independently written reader can consume the regenerated windows and reproduce the observed episode without changing the overlap. | DoubleLine `adapt_grid` training episode 0, split `v1.0/held_out/double_line/train.txt`. Rewindowed a permitted capture reconstructed from the existing partition at 9.6 kHz. All 23 × 480 × 66 window values match. The check compares channel names, target and status fields, and timestamps to one float32 clock increment (about 0.12 µs on this episode) and fractional overlap to that increment divided by 50 ms. Joining the 5 ms steps recovers the same 1,536 × 66 samples. |
| Sim-to-real DFR study, persisted terminal inputs | Expand each global window to one six-channel row per relay and retain its source label. | The study converter at `0b15228` supplies the reference for PROTECT-90 training episode 3. Its 31 global windows yield 248 relay rows of 64 × 6 samples. Compatibility checks compare the waveform and Parquet bytes, the V/A channel order, and the global count after conversion. |
| RTE study reader (`491784a`), local CSV preview | Retain the supplied channel mapping, sample rate, and native units. | Compared a local CSV export of RTE DATA_S row 0 against the study reader. All six channels × 21,000 samples agree at 6.4 kHz. The preview leaves an unreviewed episode unlabelled. |
| [SoCal 28-bus data description](https://arxiv.org/abs/2504.06588), local waveform preview | Retain a channel's native clock and avoid windows crossing captures. | Compared timestamps and values against the original 2,483-row egauge_17-L1 capture from 13 November 2024. The synthetic gap fixture exercises the rejection path. |

The public EPSR reader at `f10b067` also opened the rebuilt PROTECT-90 partition, matched all 48 channel names and recovered the reference waveform exactly. The research deep-learning loader read 31 global windows. The zero-shot RTE study loader expanded those windows to 248 six-channel relay views. The controlled-comparison model utilities imported the shared task vocabulary and its loader read the same 31 rows. The known-operator relay adapters passed seven downstream tests. These checks exercise data preparation and access. Model fitting and reported paper scores require their own study environments.

These are one-episode or one-capture checks. The EvEMTBench check starts from a materialized partition and does not establish byte-level reproduction from the raw simulation archive. The public benchmark reports results on raw dataset v0.1; the local mirror used here identifies itself as v1.0. Keep these provenance statements distinct. The complete PROTECT-90 v1.0.0 collection, released windows for all durations, and historical benchmark result digests are outside these single-episode comparisons.

## Public downstream regression

From a GridWaveforms checkout in a fresh Python 3.12 environment with Git installed, run the same commands as pull-request CI:

```sh
python -m pip install ".[contract]" "git+https://github.com/EvEMTBench/evemtbench-benchmark.git@8ab5cf16ba3ca5f5821a0d16d9b85d31ba7dd2ec"
python tools/check_synthetic_doubleline.py
```

The check generates two synthetic terminals in a temporary directory, exports relay windows, then reopens the original DoubleLine partition through the pinned public benchmark reader. For each terminal it checks that the benchmark reader’s `local_view(i)` returns currents L1–L3 followed by voltages L1–L3. It builds the reference by physical channel name, checks both GridWaveforms relay orders, and compares the voltage-first export and its inherited labels to the source windows. It only needs network access for installation.

## Repeat the checks

* The [offline tutorial](guide.md) and `tests/integration/test_decision_window_example.py` exercise a fixed window length on both sides of inception.
* Build 10 ms partitions with the same preprocessed episode and metadata under both study revisions. Run `python tools/compare_partitions.py REFERENCE.raw CANDIDATE.raw`. It compares the entire one-episode array, physical channel names, row order, target, and timing columns. The historical harness accommodates a missing optional report field after a committed write. The candidate resolves legacy paths when producing the report.
* With the producer and public EvEMTBench reader installed, run `python tools/check_benchmark_episode.py WINDOWS_DIR SETTINGS_CLEAN.csv TRAIN.txt NEW_OUTPUT --episode 0`. Use the matching DoubleLine adapt_grid directory, settings and reference training split. Work on an authorized training episode. The command reconstructs and rewindows the record, exports relay files, and reopens the global partition through the benchmark. It compares each saved terminal waveform against the explicitly voltage-first Python view.
* Run the [relay tutorial](guide.md#write-one-waveform-per-relay) and `pytest tests/unit/test_relay_local_view.py` for terminal ordering, label expansion and writer completion checks.
* Run `pytest tests/unit/test_field_readers.py` for the field previews. Access to external recordings is local and subject to their dataset terms.

## Publication relationships

The [EPSR companion](https://github.com/julianoelhaf/dl-fault-analysis/blob/f10b067/docs/PROVENANCE.md) incorporated a trimmed window reader and label vocabulary. The [IJEPES companion](https://github.com/julianoelhaf/protection-eval-framework) uses the software directly. The [EvEMTBench benchmark](https://github.com/EvEMTBench/evemtbench-benchmark) reads the on-disk format. The [PROTECT-90 dataset](https://doi.org/10.5281/zenodo.21109169) supplies episodes for protection tasks. Citation of a dataset credits its creators; the software version and experiment protocol identify the processing steps.
