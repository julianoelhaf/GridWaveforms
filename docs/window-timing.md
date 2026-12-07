# Choosing a lookback and a decision cadence

Run the comparison in an environment installed with the contract extra. Choose a new directory. The example creates the same synthetic 50 Hz fault recording as the README, builds three labelled partitions, and opens each through the public reader. Each recipe and step has its own output directory. For example, open `timing-study/one_cycle/5ms-step/windows/PROTECT-90` with `open_windows` to inspect the full-cycle comparison.

```sh
python -m gridwaveforms.timing_example timing-study
```

## What can one terminal see 10 ms after inception?

In this recording, sample 800 marks fault inception at 125 ms. At 6,400 samples/s, sample 864 is the decision boundary at 135 ms. The newest sample available to that decision is 863, at 134.84375 ms. The example prints the first and last phase A current values and their sample indices at exactly the same terminal.

| Lookback | Samples included | Before inception | From inception onward | Stored label |
| --- | --- | ---: | ---: | --- |
| Half cycle | 800–863 | 0 | 64 | `in_fault` |
| One cycle | 736–863 | 64 | 64 | `fault_start` |

Both decisions see the same post-fault measurements. The longer window also contains pre-fault current and the transition between regimes. Moving the start of the window changes its target even when the decision time stays fixed. The extractor's existing label margin applies near event boundaries.

Holding the one-cycle lookback fixed, the 5 ms step gives decision opportunities at 0, 5 and 10 ms relative to onset. A one-eighth-cycle step gives opportunities at 0, 2.5, 5, 7.5 and 10 ms. At +10 ms the two partitions contain the same 128 samples. The recording alone tells us when a model *could* issue scores. Detection latency requires scores, an alarm rule and an event reference time.

## Run on your episodes

Start with the input and output paths in the [partition guide](guide.md#prepare-a-protect-90-partition). Select `window_extraction=half_cycle` or `window_extraction=one_cycle` and use the dataset's declared nominal frequency (the bundled PROTECT-90 profile uses `dataset.frequency=50`). Supply `window_extraction.nominal_frequency_hz` when the dataset lacks a grid frequency or a study requires an explicit override. To change only the step, clear its seconds value when selecting cycles.

```sh
python -m gridwaveforms.create_windows dataset=protect90 \
  paths.benchmark_root=/absolute/workspace \
  dataset.tmp_data_directory=/absolute/episode-folder \
  window_extraction=one_cycle window_extraction.nominal_frequency_hz=50 \
  window_extraction.step_length_seconds=null window_extraction.step_cycles=0.125
```

For parameter sweeps, override `window_extraction.window_cycles` on a cycle recipe. A 20 ms window always spans 20 ms. One nominal cycle spans 20 ms at 50 Hz and approximately 16.67 ms at 60 Hz. The recording sample rate determines how many samples fit. Each partition advances by a fixed integer number of samples. Inspect `open_windows(path).timing` for the requested and effective values. Cycle recipes anchor the first window at the first sample in the extraction interval. For comparison with a published benchmark, use its released geometry, alignment and split.

## Extract one window from an annotated onset

Use the onset-anchored preset for studies that classify a fixed slice after a known event. A
sliding recipe produces a sequence of decision windows at a fixed stride. The onset-anchored
recipe produces at most one window per episode and uses the annotation supplied with the
recording.

First prepare the data using the [PROTECT-90 partition guide](guide.md#prepare-a-protect-90-partition),
then run:

```sh
python -m gridwaveforms.create_windows dataset=protect90 \
  paths.benchmark_root=/absolute/workspace \
  dataset.tmp_data_directory=/absolute/episode-folder \
  window_extraction=onset_anchored
```

The preset uses one nominal cycle. At 50 Hz and 6,400 samples/s, that is 128 samples.
Set `window_extraction.window_cycles=0.25`, `0.5`, or `2` for 32, 64, or 256 samples.
To request seconds, set `window_extraction.window_cycles=null window_extraction.window_length=0.02`.
The onset preset takes no stride or sliding crop.

If an annotation is at 316.250002 ms and the adjacent recorded timestamps are 316.250 ms and
316.406 ms, the window starts at 316.406 ms. If the annotation equals a recorded timestamp,
that sample starts the window. An episode is skipped when its annotation is missing, falls
outside the recording, or leaves too few samples. The manifest lists skipped episode IDs.

```python
from pathlib import Path
from gridwaveforms import open_windows

partition = Path("/absolute/workspace/windows/PROTECT-90")
raw, = partition.glob("X_*_W0p020_Sonset_T*.raw")
windows = open_windows(raw)
relay = windows.relay(windows.cubicles[0], order="current-first")
print(relay.x[0].shape)  # (128, 6)
print(windows.labels[["sample_id", "annotated_onset_time", "window_start_time", "window_start_sample"]])
```

Pass the exact `X_*.raw` path if the directory contains multiple recipes with the same width.
`window_start_sample` is zero-based in the full episode. The extractor uses the existing
per-window label rules and recording coverage, so a window can extend beyond fault clearing.
For ordinary PROTECT-90 faults the built-in labels use the configured episode end as
their fallback. Use the annotated clearing time from the dataset metadata to enforce
a study's requirement that the fault stays active throughout the window. Reproducing a published score also requires
the study's cohort, splits, feature processing, and training procedure.

## Where the time scales come from

The SEL‑421‑7 documents half-cycle filtering for its optional high-speed distance elements. It updates protection and control processing eight times per power-system cycle and can capture up to three seconds of 8 kHz event data. The filter history, update interval and recorder duration each describe a different operation. A raw-waveform model still needs evaluation to establish its operating time. [SEL‑421‑7 data sheet, pp. 7, 17 and 27](https://selinc.com/api/download/120794/?lang=en)

The GE Vernova D60 uses full-cycle Fourier filtering for current phasors and half-cycle filtering for voltage phasors, in combination with other filters. A GridWaveforms lookback selects a common raw sample interval across the requested channels. The recipes borrow documented time scales for experiments. [GE Vernova D60 technical manual, phasor estimation](https://www.gevernova.com/electrification/sites/default/files/resources/products/manuals/ur/D60-1601-0089-87x-2.pdf#page=33)

## Compare trained models

1. Assign each disturbance to a split before extracting overlapping windows. Preserve published split assignments. Report independent event counts as well as window counts.
2. Vary lookback at matched decision instants. Keep terminal, channels, training events, cadence and grid origin fixed. Inspect labels at matched times because lookback can change whether an interval contains inception.
3. Vary evaluation cadence with the fitted model and threshold fixed. Apply the same persistence requirement in elapsed time. Changing the training cadence also changes the number and weighting of overlapping training examples.
4. Report missed events, delay from onset to the first qualifying alarm on detected events, and false alarms per unit of monitored pre-fault time. Document how alarms are counted and how timestamps, margins and sample rounding were handled.
