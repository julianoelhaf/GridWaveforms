# Software changes

## 0.3.0rc9

* Fail preprocessing on unreadable raw files and list files that fail validation in `<output>.skipped.json`. A listed file is picked up once its size changes.
* Keep an existing archive when a rebuild lacks episodes it already holds.
* Skip and record line-view faults whose target line is missing from the recording instead of labelling them fault-free. Busbar faults are kept. A wrong sampling rate stops the export.
* Read switching targets of the CIGRE and template grids from `events/event_target`. `y_switch_target_bus` was empty for these grids before. `create_windows` recomputes their existing window sets. Rebuild their episode stores with `create_episode_store`.
* Give sub-millisecond window settings distinct file names, for example `S0p0025` instead of `S0p003`. Window sets with such settings must be created again. Millisecond settings keep their names.
* Reject a window set on loading if its recorded window length, step, period of interest or sampling frequency differs from the configuration.
* Resume a finished window set regardless of the training target, and raise an error for a missing dataset directory.
* Prevent an interrupted episode store rebuild from being opened, and let parallel builds of one store take turns.
* Accept raw 90 kV recordings from -0.1 s to 1.0 s.

## 0.3.0rc8

* Bundle the optional PROTECT-90 v1 reference split for 9,022 episodes.
* Load train, validation and test roles offline through
  `gridwaveforms.splits.load_reference_split`. Verify an external manifest
  or regenerate the assignments from the original episode metadata.
* Preserve the window extraction settings and historical study protocols.

## 0.3.0rc7

* Fix Windows window generation by releasing the temporary waveform memory map before renaming the file and releasing input batch mappings before cleanup.
* Build one materialized window per annotated event with `window_extraction=onset_anchored`. The output records the annotation, first retained sample, timestamp, and effective duration.
* Write sliding partitions with window contract 1.1.0 and onset-anchored partitions with contract 1.2.0. Existing contract 1.0 partitions remain readable.
* Add EvEMTBench validation tools and document independent reader checks across eight published partitions. The validation covers full waveform hashes for two partitions and confirms the published DoubleLine `adapt_grid` waveform hash and timing after re-extracting the affected episodes from raw data.
* Pin `recorded_timestamps` in the DoubleLine reproduction preset to match the published crop boundaries. New runs continue to default to `fitted_grid`.

## 0.3.0rc6

* The implementation, Hydra configurations and installed contract now live under the public `gridwaveforms` namespace.

* Choose waveform lookback and decision cadence independently in nominal cycles or seconds. New partitions record the requested timing, sample counts, and extraction-grid alignment for inspection with `open_windows`.

## 0.3.0rc5

* Open a global partition with `gridwaveforms.open_windows(path)`. Read samples and aligned labels, inspect channel units, and select one cubicle with an explicit current-first or voltage-first order.
* Export relay windows to a separate destination by default. The original global partition stays readable by existing benchmark loaders.

## 0.3.0rc4

* Write six-channel, per-relay waveforms and labels from an existing global partition with `python -m gridwaveforms.create_local_windows`. Source episodes and window indices travel with the relay rows.
* Select terminal measurements from structured channel descriptors or legacy PROTECT-90 names. Validate the voltage and current units before copying sample values.
* Keep derived relay files alongside their source while global discovery and reports count each source window once.

## 0.3.0rc3

* Detect corrected episode content during resume and rebuild partial batches when their membership changes. The producer reads episode bytes sequentially when checking for reuse. Older caches are rebuilt on first use.
* Detect a missing waveform during per-file validation. Use stored channel descriptors to select physical channels across datasets.
* Document parent-simulation grouping for multi-grid line views and record the grouping columns in new line-view manifests.
* Require Python 3.10 or later. CI exercises the distributions on the minimum supported interpreter.

## 0.3.0rc2

* Adopt GridWaveforms as the project name and `gridwaveforms` as the distribution and public Python import.
* Record the GridWaveforms distribution and version in new manifests. Keep the window contract at 1.0.0.

## 0.3.0rc1

* Public candidate based on the 0.2 development line, preserving window contract 1.0.0.
* Package the normative contract and Hydra configurations in distributions. Resolve portable dataset roots and run the two-terminal example from an installed package.
* Support the paper harness's legacy output directory when producing its QA report.
* Add traceability from research use cases to compatibility checks, citation metadata and human release review.
