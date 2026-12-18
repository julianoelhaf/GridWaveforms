# Choosing a waveform representation for a protection study

A relay sees the samples available at its terminals up to the instant it must decide. Two papers can report the same classification task and give their models different evidence. A label derived from the future, a channel from the far end of a line, or overlapping windows of the same fault in two folds can change the interpretation of a score. This software grew out of the need to specify those choices across experiments.

The common unit is a window with an episode identity, an ordered physical view, a time interval relative to an event, and the targets valid for that interval. The software prepares and reads those inputs. Each study owns its protection objective, permitted measurement view, split, model, metric and interpretation. See the [seven-step evaluation framework](https://cris.fau.de/publications/369511919/).

| Research question | What to record or vary | Starting point |
|---|---|---|
| How soon can a model distinguish or locate a fault? | Window duration, stride, right-edge decision time, task-specific validity and episode grouping. Compare predictions at the same decision time. | [Controlled comparison](https://cris.fau.de/publications/366719926/) and [deep learning architectures](https://cris.fau.de/publications/369510331/) |
| Which electrical measurements does a task need? | Select channels by quantity, phase and terminal. Preserve their order and compare matched episode splits as the available view changes. | [Measurement sparsity](https://cris.fau.de/publications/344222192/) and [robustness evaluation](https://cris.fau.de/publications/366244070/) |
| Which conclusions transfer between simulated grids? | Keep topology and episode identity, record sampling frequency, check the measurement view and use the benchmark's versioned split. | [EvEMTBench evaluation](https://github.com/EvEMTBench/evemtbench-benchmark) |
| What can be evaluated on a field capture? | Preserve the native clock and units. Record the source of any reviewed annotation. A record-level fault flag alone gives no reviewed inception time. | [Field inception study](https://cris.fau.de/publications/366356832/) and [experimental local readers](guide.md#field-waveform-previews) |

## Keeping related measurements in one fold

Use the benchmark's versioned split when one exists. EvEMTBench multi_grid evaluation uses topology-level assignments. All the line views and windows from a graph inherit that assignment.

For a new study on one double-ended line-view partition, group the label rows by the parent simulation. Each `sample_id` identifies a particular line within the result. New line-view manifests identify the grouping columns in `parent_episode_columns`. Older line-view partitions already carry `graph_id` and `result_id` in their Parquet labels. With at least two simulations in the study, the following example assigns whole simulations to folds.

Install the `research` extra from the GridWaveforms checkout to use `GroupKFold` in this example.

```sh
python -m pip install ".[research]"
```

```python
import json
import pandas as pd
from sklearn.model_selection import GroupKFold
from gridwaveforms import sidecars_for

files = sidecars_for(x_path)  # path to the line-view X_*.raw
labels = pd.read_parquet(files["y"])
manifest = json.loads(files["manifest"].read_text())
parent = manifest.get("parent_episode_columns", ["graph_id", "result_id"])
groups = labels.groupby(parent, sort=False).ngroup()
train_idx, val_idx = next(GroupKFold(n_splits=2).split(labels, groups=groups))
assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[val_idx])
```

When pooling independent source datasets, include their source identifier in the parent key before grouping. Multiple exports of the same physical simulation must share its source identity. For an ordinary partition with one `sample_id` per source episode, group on that column instead.

A persisted relay view expands each source window into one row per terminal. Those rows share the source label, even when a particular relay sees weak evidence of the fault. Assign the source episode or simulation to a fold before expanding, and retain that assignment for every terminal and overlapping window. `original_global_index` addresses one window within its partition. `relay_id` identifies a measurement location that may recur across episodes. Neither identifies an independent disturbance.

## How to cite a result

Cite the software revision for the transformation, the dataset release for the observations, and the relevant methods paper for the experimental protocol. Include window duration and stride, sample rate, decision reference, channel selection, target validity, split version and the grouping unit with the result. A dataset citation alone cannot recover these choices. For examples where the same scientific representation has different software lineages, see the [verification record](validation.md).

## Where to extend the package

* Add input-specific channel and timestamp mapping at the reader boundary. A two-terminal simulation and a single intermittent meter can both expose native measurements. A common representation requires explicit units, timing and an appropriate view.
* Keep window construction and target validity in the producer, and the portable layout in the [format specification](../contract/SPEC.md). Give third-party readers an independently verifiable fixture whenever the format changes.
* Import the dataset loaders from `gridwaveforms`. Install the `ml` extra to use `gridwaveforms.data` with PyTorch. Keep model training, competition splits and publication-specific scoring in their companion repositories.
* A new field profile needs an independently checked recording, verified time and unit conventions, provenance for any onset or target, and a defined rule for missing data. Add a small redistributable fixture or documented synthetic equivalent with reader tests before advertising support.
