# Software changes

## Unreleased

* Build one materialized window per annotated event with `window_extraction=onset_anchored`. The output records the annotation, first retained sample, timestamp, and effective duration.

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
