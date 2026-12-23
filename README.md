<h1><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/gridwaveforms-lockup-dark-300px-outlined.svg"><img src="docs/images/gridwaveforms-lockup-light-300px-outlined.svg" width="300" height="64" alt="GridWaveforms"></picture></h1>

[![Verify on main](https://github.com/julianoelhaf/GridWaveforms/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/julianoelhaf/GridWaveforms/actions/workflows/verify.yml) [![License BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-0969a0)](LICENSE)

GridWaveforms turns voltage and current recordings into labelled decision windows for power-system protection research. Each window contains the samples available to a relay at a decision instant, the names and units of its channels, and a label describing the event during that interval.

[Quickstart](#quickstart) · [Bring your data](#bring-your-data) · [Window timing](docs/window-timing.md)

## Quickstart

With Git and Python 3.12 installed, clone the repository and create a virtual environment. Run these commands on macOS or Linux:

```sh
git clone https://github.com/julianoelhaf/GridWaveforms.git
cd GridWaveforms
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the last two commands.

Install from the checkout and generate a synthetic fault on a line with a relay at each end. The example includes its own data. Use a fresh output directory each time.

```sh
python -m pip install ".[contract]"
python -m gridwaveforms.example first-episode
```

The example prints a decision table and writes 31 windows under `first-episode/windows/PROTECT-90`. For the optional PNG, see [Plot the example](docs/guide.md#plot-the-example). In a Python session from the checkout root, open the partition and read the first window that includes the fault onset.

```python
from gridwaveforms import open_windows

windows = open_windows("first-episode/windows/PROTECT-90")
relay = windows.relay("Bus_1_Line_01_02A", order="current-first")

position = windows.labels["status"].to_numpy().tolist().index("fault_start")
currents = relay.x[position][:, :3]
label = windows.labels.iloc[position]

print(currents.shape)
print([(channel["phase"], channel["unit"]) for channel in relay.channels[:3]])
print((int(label["sample_id"]), int(label["window_idx"]), label["status"]))
```

```text
(64, 3)
[('L1', 'A'), ('L2', 'A'), ('L3', 'A')]
(1, 15, 'fault_start')
```

The waveform is read on demand. The 64 rows cover a 10 ms window sampled at 6.4 kHz. The label is for episode 1, window 15, with a decision 5 ms after fault inception. Keep all 31 overlapping windows and both terminals from this disturbance in the same evaluation fold. [Grouping rules for episodes and line views](docs/research.md#keeping-related-measurements-in-one-fold)

## Bring your data

| I want to… | Start here |
| --- | --- |
| Build labelled windows from PROTECT-90 episodes | [Prepare a partition](docs/guide.md#prepare-a-protect-90-partition) or [export six-channel relay windows](docs/guide.md#write-one-waveform-per-relay). |
| Build one window from each annotated fault onset | [Onset-anchored windows](docs/window-timing.md#extract-one-window-from-an-annotated-onset). |
| Open existing EvEMTBench windows | Use `open_windows` on a global partition and select a terminal. See the [format specification](contract/SPEC.md) and [reader compatibility checks](docs/validation.md). |
| Inspect an RTE-format waveform CSV | Supply a physical channel map, native units, and sample rate. Specify the timestamp column if the CSV includes timestamps in seconds. [Field reader examples](docs/guide.md#field-waveform-previews) |
| Inspect a SoCal field recording | Open one meter’s waveform capture with its native timestamps. [Field reader examples](docs/guide.md#field-waveform-previews) |

To build labelled windows from your own CSV, supply event annotations and prepare the recording and annotations in the window builder’s input format.

## Research use

The quickstart selects a current-only view at one relay. Comparing it with the full voltage and current view reproduces the measurement choice in our data sparsity study, which asked whether a model could detect a fault and identify the faulted line when voltage measurements were missing. The standardized framework paper describes how to specify protection tasks and evaluate them. [Data sparsity study](https://cris.fau.de/publications/344222192/) · [Standardized framework](https://cris.fau.de/publications/369511919/) · [Papers and experiment protocols](docs/research.md)

### Optional PROTECT-90 reference split

This API requires GridWaveforms 0.3.0rc8 or later. From the root of this source tree,
install with `python -m pip install ".[contract]"` in a fresh Python 3.12
environment. The split is independent of the window contract version.


For [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169), the bundled
[reference assignment](https://github.com/julianoelhaf/protect90-dataset/tree/main/splits/v1)
uses the same episodes across tasks and window lengths. Choose a fold from 0 to 4.
Given a window label DataFrame `labels`, retain its original integer sample IDs.

```python
from gridwaveforms.splits import load_reference_split

split = load_reference_split(dataset="PROTECT-90", version="v1", fold=0)
masks = split.masks(labels["sample_id"])
test_labels = labels.loc[masks["test"]]
```

Loading works offline. Pass `directory="path/to/protect90-dataset/splits/v1"` to
check an external manifest and assignment against the pinned checksums. Pass
`labels_path` with the original episode metadata CSV to regenerate and compare
the assignment. Window generation and existing experiment protocols are unchanged.
Credit the source dataset (CC BY 4.0) when using the derived assignment.

## Citation and development

For a publication, cite the GridWaveforms version, the dataset release, and the study protocol. Record the measurement view, channel order, window duration, stride, and split so another researcher can reconstruct the inputs. [Software citation](CITATION.cff) · [How to cite a result](docs/research.md#how-to-cite-a-result)

GridWaveforms uses the BSD 3-Clause license. [License](LICENSE) · [Supported environments](docs/validation.md#compatibility-promise) · [Contributing](CONTRIBUTING.md)

For a reproducible bug, use the public bug report template. For a security or conduct concern, contact the maintainer privately. [Reporting guidance](CONTRIBUTING.md#report-a-problem)
