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

The GridWaveforms package version is 0.3.0rc6. The timing extension targets window contract 1.1.0 and adds optional metadata for new partitions. Readers accept existing 1.0 partitions. The contract names the original PROTECT-90 and EvEMTBench-v0.2 window profiles. A profile name identifies a representation. Raw dataset releases and evaluation split releases have their own versions.

| Source and user need | Public promise | Verification performed |
|---|---|---|
| [IJEPES framework](https://github.com/julianoelhaf/protection-eval-framework/blob/3fb82c9/runs/harnesses/build_windows_10ms.py), 10 ms decision windows | Preserve waveform, channel order, episode identity, window timing and labels of a reference episode. | Reference comparison on train-eligible PROTECT-90 episode 3 using historical producer `f2713ce`. Running the harness with rc6 required a local import migration and a local config path. The 31 × 64 × 48 arrays and compared label columns agree exactly. Waveform SHA-256 is `338516ed28aea8856d8933fc414b161439257aeb855e66d185278c588651b312`. The synthetic onset test additionally checks clean, onset, and in-fault rows. |
| [EvEMTBench public reader](https://github.com/EvEMTBench/evemtbench-benchmark/blob/8ab5cf1/src/evemtbench/data/windows.py), episode reconstruction | An independently written reader can consume the regenerated windows and reproduce the observed episode without changing the overlap. | DoubleLine `adapt_grid` training episode 0, split `v1.0/held_out/double_line/train.txt`. Rewindowed a permitted capture reconstructed from the existing partition at 9.6 kHz. All 23 × 480 × 66 window values match. The check compares channel names, target and status fields, and timestamps to one float32 clock increment (about 0.12 µs on this episode) and fractional overlap to that increment divided by 50 ms. Joining the 5 ms steps recovers the same 1,536 × 66 samples. |
| Sim-to-real DFR study, persisted terminal inputs | Expand each global window to one six-channel row per relay and retain its source label. | The study converter at `0b15228` supplies the reference for PROTECT-90 training episode 3. Its 31 global windows yield 248 relay rows of 64 × 6 samples. Compatibility checks compare the waveform and Parquet bytes, the V/A channel order, and the global count after conversion. |
| RTE study reader (`491784a`), local CSV preview | Retain the supplied channel mapping, sample rate, and native units. | Compared a local CSV export of RTE DATA_S row 0 against an import-migrated copy of the study reader. All six channels × 21,000 samples agree at 6.4 kHz. The preview leaves an unreviewed episode unlabelled. |
| [SoCal 28-bus data description](https://arxiv.org/abs/2504.06588), local waveform preview | Retain a channel's native clock and avoid windows crossing captures. | Compared timestamps and values against the original 2,483-row egauge_17-L1 capture from 13 November 2024. The synthetic gap fixture exercises the rejection path. |

The following revisions distinguish installed-package compatibility from file-format and migration checks.

| Companion revision | Result and scope |
| --- | --- |
| EvEMTBench `8ab5cf16ba3ca5f5821a0d16d9b85d31ba7dd2ec` and EPSR `f10b067c7b1a27bb67a6e667dea8d55737b5aba6` | Independent, unmodified file readers. They reopen the DoubleLine and PROTECT-90 reference partitions respectively and match the waveform samples and physical channel names. |
| Deep-learning study `4c4bbce859add20d003cf415dc8a8cb35c6cb147` | Local migrated companion commit. Its package pins rc6. Validation covers its test suite, reading 31 reference windows and a two-fold synthetic training smoke test. |
| IJEPES `3fb82c9df8fac2e390c4a9f12610e472fb769b38` and zero-shot RTE `491784a03b5b571e16b34acabc80a73ef4a94a41` | The pinned harness and study loaders require import changes for rc6. Local adaptations reproduced the 10 ms framework partition and expanded 31 windows to 248 relay views. |
| Controlled comparison `f4fe97a7606c19e6210c00a283e3f4a717eb696a` and known-operator relays `2dbe613d41c440aee98e4f35991c28fa105bfac1` | The pinned model utilities and optional relay adapter require import changes for rc6. Locally adapted copies read the 31 reference rows and passed seven relay adapter tests, respectively. |
| Sim-to-real DFR `46a0b2d09fdbe613f2258365370aec591573c158` | The study carries its own implementation. The rc6 relay parity rehearsal used an adapted synthetic fixture. |

These checks cover specific readers and preparation paths. Reproducing paper scores requires each study’s data and training protocol.

These are one-episode or one-capture checks. The EvEMTBench check starts from a materialized partition and does not establish byte-level reproduction from the raw simulation archive. The public benchmark reports results on raw dataset v0.1; the local mirror used here identifies itself as v1.0. Keep these provenance statements distinct. The complete PROTECT-90 v1.0.0 collection, released windows for all durations, and historical benchmark result digests are outside these single-episode comparisons.

## Public downstream regression

From a GridWaveforms checkout in a fresh Python 3.12 environment with Git installed, run the same commands as pull-request CI:

```sh
python -m pip install ".[contract]" "git+https://github.com/EvEMTBench/evemtbench-benchmark.git@8ab5cf16ba3ca5f5821a0d16d9b85d31ba7dd2ec"
python tools/check_synthetic_doubleline.py
```

The check generates two synthetic terminals in a temporary directory, exports relay windows, then reopens the original DoubleLine partition through the pinned public benchmark reader. For each terminal it checks that the benchmark reader’s `local_view(i)` returns currents L1–L3 followed by voltages L1–L3. It builds the reference by physical channel name, checks both GridWaveforms relay orders, and compares the voltage-first export and its inherited labels to the source windows. It only needs network access for installation.

## EvEMTBench published partition validation

GridWaveforms `0.3.0rc6` at `c20d6a3` was evaluated with EvEMTBench revisions `8ab5cf16ba3ca5f5821a0d16d9b85d31ba7dd2ec` and `dd4ca215980f5fbca82e67b74f32e6abe86b38b2`. Both readers agreed on the array shape, channel order, and complete label table in each of the eight 50 ms partitions. The manifest, channel metadata, and label-file hashes matched the [published input digests](https://github.com/EvEMTBench/evemtbench-benchmark/blob/dd4ca215980f5fbca82e67b74f32e6abe86b38b2/src/evemtbench/data/input_digests.json) for all eight partitions. Full waveform hashes were verified for the DoubleLine and CigreMV `adapt_grid` partitions.

| Grid | Windows in `adapt_grid` / `benchmark` | `adapt_grid` training episode IDs |
| --- | ---: | --- |
| DoubleLine | 229,977 / 25,323 | 0, 3, 4 |
| CigreMV | 227,838 / 103,707 | 2, 3, 6 |
| TestGrid110kV | 223,997 / 56,005 | 0, 3, 4 |
| IEEE39 | 230,000 / 223,284 | 0, 1, 2 |

For the 12 selected training episodes, rewindowing preserved the waveform values, channel order, and non-timing labels. Both reader revisions produced identical waveform and label files, and the relay exports matched the corresponding GridWaveforms views. Compared with the published inputs, the maximum start-time difference was 0.1192 µs and the maximum overlap-ratio difference was 1.1763e-6. Window durations matched exactly.

A full raw rebuild of the DoubleLine `adapt_grid` partition with the default `fitted_grid` crop reproduced all 229,977 window keys in order, the channel order, and the non-timing labels. In 19 episodes, the default crop included a boundary sample whose recorded timestamp was just below the lower bound. This started 437 windows one sample earlier than the published inputs. Re-extracting those episodes with `window_extraction.crop_boundary=recorded_timestamps` and replacing only those windows in the hash calculation reproduced the published waveform SHA-256 exactly. All timing fields also matched after substitution. This check covers the DoubleLine partition and uses a targeted re-extraction of the affected episodes to verify the cause.

### Run the four-grid sweep

Use Python 3.12 with GridWaveforms and its `contract` extra installed. Place the two importable EvEMTBench packages, including their bundled splits and digest files, under `READER_ROOT/pinned` and `READER_ROOT/main`. Use the published window directories under `DATA_ROOT` and matching cleaned settings under `SETTINGS_ROOT/adapt_grid/<grid folder>/settings_clean.csv`. The output directory must be new.

```sh
python tools/check_benchmark_sweep.py DATA_ROOT SETTINGS_ROOT READER_ROOT NEW_OUTPUT
```

Add `--pilot` to check DoubleLine episode 0 and one CigreMV training episode. For a single episode use `tools/check_benchmark_episode.py` with `--grid` set to `double_line`, `cigre_mv`, `testgrid_110kv`, or `ieee39`. The sweep prints JSON results and stores separate logs for each reader.


## Crop rules for publication reproductions

GridWaveforms defaults to `fitted_grid` for new runs. The historical producers listed below compare stored timestamps directly with the inclusive crop bounds. When rebuilding those recipes with GridWaveforms, use `window_extraction.crop_boundary=recorded_timestamps` and retain the study's original inputs, duration, stride, and split.

| Publication or benchmark input | Crop rule and evidence |
| --- | --- |
| PROTECT-90 protection evaluation framework | **Verified for the 20 ms MLP reference.** The recorded-timestamp recipe reproduced the archived waveform, ordered labels, and fold assignments. All 207,506 stored 50 ms window starts also matched the corresponding 20 ms episode and window keys exactly. The 50 ms comparison verifies the common start grid. |
| EUSIPCO measurement sparsity | **Verified against published caches.** The original producer compares recorded timestamps to the crop bounds. The recorded-timestamp backend matched the caches for 10, 20, 30, 40, and 50 ms windows. |
| DPSP protection robustness | **Verified against archived inputs.** The original producer compares recorded timestamps to the crop bounds, and the GridWaveforms backend explicitly selects that rule. The baseline and 28 transformed conditions matched the archived waveform and label digests. |
| Sim-to-real DFR | **Established from the original code.** The producer compares recorded timestamps to the crop bounds. Parity for the full published study inputs remains unverified. |
| EPSR deep learning and other consumers of prepared windows | **Depends on the upstream partition.** The EPSR repository reads prepared windows. Use the archived partition and its producer revision to establish the crop rule for a particular result. |
| EvEMTBench | **Verified for the 50 ms DoubleLine `adapt_grid` waveform and timing.** Re-extracting the affected episodes with the recorded-timestamp rule accounts for the complete waveform mismatch described above. The other reference grids, the `benchmark` partitions, and the multi-grid partitions remain unverified for raw rebuilds. |

Some published window manifests predate the crop-rule field. For an unverified study, use the archived partition when available or compare a rebuild with the archived waveforms and timing before claiming exact reproduction.

For the verified DoubleLine `adapt_grid` raw rebuild, select `dataset=hv_double_line_110kv window_extraction=evemtbench_doubleline_50ms`. Use the original DoubleLine recordings and matching cleaned settings. The recipe pins the 50 ms window, 5 ms stride, 80 ms crop margin, and recorded-timestamp boundary. The PROTECT-90 20 ms MLP recipe and the EUSIPCO/DPSP GridWaveforms adapter pin the same crop rule in their respective reproduction code.

## Repeat the checks

* The [offline tutorial](guide.md) and `tests/integration/test_decision_window_example.py` exercise a fixed window length on both sides of inception.
* Build 10 ms partitions with the same preprocessed episode and metadata under both study revisions. Run `python tools/compare_partitions.py REFERENCE.raw CANDIDATE.raw`. It compares the entire one-episode array, physical channel names, row order, target, and timing columns. The historical harness accommodates a missing optional report field after a committed write. The candidate resolves legacy paths when producing the report.
* With the producer and public EvEMTBench reader installed, run `python tools/check_benchmark_episode.py WINDOWS_DIR SETTINGS_CLEAN.csv TRAIN.txt NEW_OUTPUT --episode 0`. Use the matching DoubleLine adapt_grid directory, settings and reference training split. Work on an authorized training episode. The command reconstructs and rewindows the record, exports relay files, and reopens the global partition through the benchmark. It compares each saved terminal waveform against the explicitly voltage-first Python view.
* Run the [relay tutorial](guide.md#write-one-waveform-per-relay) and `pytest tests/unit/test_relay_local_view.py` for terminal ordering, label expansion and writer completion checks.
* Run `pytest tests/unit/test_field_readers.py` for the field previews. Access to external recordings is local and subject to their dataset terms.

## Publication relationships

The [EPSR companion](https://github.com/julianoelhaf/dl-fault-analysis/blob/f10b067/docs/PROVENANCE.md) incorporated a trimmed window reader and label vocabulary. The [IJEPES companion](https://github.com/julianoelhaf/protection-eval-framework) uses the historical producer through a direct import. The [EvEMTBench benchmark](https://github.com/EvEMTBench/evemtbench-benchmark) reads the on-disk format. The [PROTECT-90 dataset](https://doi.org/10.5281/zenodo.21109169) supplies episodes for protection tasks. Citation of a dataset credits its creators; the software version and experiment protocol identify the processing steps.
