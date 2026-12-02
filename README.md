<h1><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/gridwaveforms-lockup-dark-300px-outlined.svg"><img src="docs/images/gridwaveforms-lockup-light-300px-outlined.svg" width="300" height="64" alt="GridWaveforms"></picture></h1>

[![Verify preview](https://img.shields.io/badge/Verify-preview-687581)](docs/validation.md) [![License BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-0969a0)](LICENSE)

GridWaveforms is a Python library for preparing voltage and current recordings for power-system protection studies. Its window builder turns a recording into a sequence of **decision windows**. Each window contains the samples available to a relay at one decision instant, the identities and units of its channels, and a label describing the event during that interval.

[Run the example](#a-first-fault-recording) · [Bring your data](#working-with-research-data) · [Compare window lengths and decision times](docs/window-timing.md)

The library grew out of studies comparing how early a model can detect a fault and which measurements it needs. Our data sparsity study asked whether a model could still detect a fault and identify the faulted line when voltage measurements were missing. The example below selects one relay’s three phase currents and retrieves the label for the same decision window. That gives you a current-only input for a comparison with the full voltage and current measurements. [Data sparsity study (EUSIPCO 2025)](https://cris.fau.de/publications/344222192/)

The framework paper explains how to specify a protection task and evaluate it. The companion studies document the measurement views and protocols used in individual experiments. [Standardized framework for power-system protection](https://cris.fau.de/publications/369511919/) · [Papers and experiment protocols](docs/research.md)

## A first fault recording

From the checkout root in a fresh Python 3.12 environment, install the library and generate a synthetic fault on a line with a relay at each end. Choose a new output directory. The example runs on a laptop and includes its own data.

```sh
python -m pip install ".[contract]"
python -m gridwaveforms.example first-episode
```

The synthetic fault starts at 125 ms. The example reports each decision relative to that instant. To inspect what a model at one end of the line would receive, open the generated partition in Python.

```python
from gridwaveforms import open_windows

windows = open_windows("first-episode/windows/PROTECT-90")
relay = windows.relay("Bus_1_Line_01_02A", order="current-first")

print([(ch["phase"], ch["unit"]) for ch in relay.channels[:3]])
# [('L1', 'A'), ('L2', 'A'), ('L3', 'A')]

onset = windows.labels.index[windows.labels["status"] == "fault_start"][0]
currents = relay.x[onset][:, :3]
print(currents.shape)  # (64, 3): time samples × phase currents
```

The waveform is read on demand. `windows.labels.iloc[onset]` gives the matching label row. In this example all 31 global windows, including measurements from both terminals, belong to one disturbance. Keep them together when assigning folds. [Grouping rules for episodes and line views](docs/research.md#keeping-related-measurements-in-one-fold)

## Working with research data

| Starting point | What GridWaveforms provides |
| --- | --- |
| PROTECT-90 episodes | Build a partition from preprocessed episodes, or export a six-channel waveform for each relay. [Prepare a partition](docs/guide.md#prepare-a-protect-90-partition) · [Export relay windows](docs/guide.md#write-one-waveform-per-relay) |
| EvEMTBench windows | Open an existing global partition and select a terminal. GridWaveforms checks compatibility against the public benchmark reader. [Format specification](contract/SPEC.md) · [Validation evidence](docs/validation.md) |
| Waveform CSV in the RTE study format | Map physical channels to CSV columns, provide their native units, and give the sampling rate. If the CSV contains timestamps in seconds, also specify their column. `read_rte_csv` returns one recording you can inspect by sample range. [CSV example](docs/guide.md#field-waveform-previews) |
| SoCal field recording | Preview one meter’s waveform capture with its native timestamps. [SoCal example](docs/guide.md#field-waveform-previews) |

The synthetic example and the PROTECT-90 workflow use the window builder to combine preprocessed episodes with event annotations and produce labelled windows. For your own CSV, you supply the event annotations and a dataset-specific preparation step that maps the recording and annotations into the builder’s input format.

## Citation and development

For a publication, cite the GridWaveforms version, the dataset release and the study protocol. Record the measurement view, channel order, window duration, stride and split so another researcher can reconstruct the inputs. [Software citation](CITATION.cff) · [How to cite a result](docs/research.md#how-to-cite-a-result)

GridWaveforms uses the BSD 3-Clause license. [License](LICENSE) · [Supported environments](docs/validation.md#compatibility-promise) · [Contributing](CONTRIBUTING.md)

For a reproducible bug, use the public bug report template. For a security or conduct concern, contact the maintainer privately. [Reporting guidance](CONTRIBUTING.md#report-a-problem)
