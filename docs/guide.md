<h1><picture><source media="(prefers-color-scheme: dark)" srcset="images/gridwaveforms-symbol-dark-24px.svg"><img src="images/gridwaveforms-symbol-light-24px.svg" width="24" height="24" alt=""></picture> Working with power-system waveforms</h1>

## Inspect one sample

Install the contract extra and run `python -m gridwaveforms.example first-episode` in an empty workspace. The example writes a two-terminal episode and uses the production window builder. In the console table, the decision at +5 ms uses the interval starting at −5 ms. Inspect the neighboring rows to see how the same window length produces different targets.

```python
from gridwaveforms import open_windows

windows = open_windows("first-episode/windows/PROTECT-90")
relay = windows.relay(windows.cubicles[0], order="current-first")
print([(c["quantity"], c["phase"], c["unit"]) for c in relay.channels])
currents = relay.x[15][:, :3]  # 64 samples × three phase currents, in amperes
print(windows.labels.iloc[15][["sample_id", "dt_start", "status"]])
```

The global array has axes (window, time sample, source channel). Open a specific global `X_*.raw` file when a directory contains several window geometries. Inspect `windows.cubicles` and select the exact measurement terminal for your study. Multiple cubicles can share one bus. The relay view gathers the requested rows when you index `relay.x`. Choose `order="voltage-first"` for the persisted writer's default order. Preserve the order alongside the model checkpoint so its inputs have the same physical meaning at inference.

### Plot the example

Run the example with `--plot` and a fresh output directory to write the PNG.

```sh
python -m pip install ".[contract,plot]"
python -m gridwaveforms.example plotted-episode --plot
```

Open `plotted-episode/windows/PROTECT-90/decision-window.png`. The marker at zero is fault inception.

## Prepare a PROTECT-90 partition

Use preprocessed episodes from a trusted dataset release. Keep one input pickle per episode in `preprocessed_data/` and its comma-separated `hv_double_line_90kv_labels.csv` beside that folder. Use a separate output workspace and an absolute input path.

```sh
python -m gridwaveforms.create_windows dataset=protect90 \
  paths.benchmark_root=/absolute/workspace \
  dataset.tmp_data_directory=/absolute/episode-folder \
  window_extraction.window_length=0.010 window_extraction.step_length_seconds=0.005
```

Create the workspace directory before running. For the legacy semicolon replica, supply the two overrides `"dataset.seperator=';'"` and `dataset.index_col=rep_id`. The spelling `seperator` is part of the historical configuration interface. Keep dataset version, split, topology, measurement view, onset definition, duration and stride with each study. The [format specification](../contract/SPEC.md) defines the files. The [public dataset guide](https://github.com/julianoelhaf/protect90-dataset) documents acquisition and attribution.

### Reproduce a recorded-timestamp crop

The default `window_extraction.crop_boundary=fitted_grid` places the crop edges
on the fitted sampling grid. Set `window_extraction.crop_boundary=recorded_timestamps`
when reproducing a study that compared the original sample timestamps directly
against both inclusive crop edges. This comparison uses no tolerance. The option
applies to both materialized windows and episode stores. Their output filenames
include the selected rule when using recorded timestamps, so both versions can
be kept in the same workspace. Use the same setting when creating a relay export.

### Direct waveform writing

Add `direct_waveform_write=true` to a `python -m gridwaveforms.create_windows` command to use the direct writer. It stages the final raw waveform layout and checkpoints completed batches with their labels. The finished partition has the same layout as the default output.

Rerun the same command with the same inputs to resume a stopped process. The writer discards uncheckpointed waveform bytes. If the process stopped after the waveform file was promoted but before the partition was marked complete, the writer rebuilds the partition. Use a single GridWaveforms version for each destination and leave batch cleanup enabled.

## Write one waveform per relay

Run the two-terminal tutorial above first. Use the same workspace, window length and stride to select its global partition. The PROTECT-90 preset expects eight relays on a full recording. The tutorial contains two. For a partition with an unknown number of complete six-channel terminals, set `local_view.expected_num_relays=null` to infer the count.

```sh
python -m gridwaveforms.create_local_windows dataset=protect90 +local_view=default \
  "paths.benchmark_root=$PWD/first-episode" \
  window_extraction.window_length=0.010 window_extraction.step_length_seconds=0.005 \
  local_view.expected_num_relays=2
```

The command prints the manifest path. By default each geometry gets its own directory under `first-episode/windows/PROTECT-90-relays/`. To choose the final directory yourself, add `local_view.output_dir=/absolute/new-directory`. Use a fresh destination outside the global partition. A completed conversion has a `local_view_manifest_*.json.done` marker beside its manifest. If an interrupted export leaves an empty destination, retry in a fresh directory. Read the manifest's `output_local_X_path` and `output_local_y_path` to find the raw waveform array and Parquet labels. With two terminals, each global window produces two local rows. The default channel order is three phase voltages in volts followed by three phase currents in amperes. The writer gathers the named phases even if the source columns are interleaved. Supply V/A measurements for all three phases at each selected relay.

Keep relay exports in a separate directory when sharing a partition with EvEMTBench readers, which expect a single matching global array in the input directory.

The local labels retain the source episode and add `original_global_index`, `local_index` and `relay_id`. If a source label has the same name as a derived relay column, its original value is preserved under a `source_` prefix and the local manifest records the mapping. The global index addresses the source window within this partition. Use the source episode or upstream split assignment when making folds. The existing `load_local_windowed_dataset` provides a lazy view over compatible global arrays. Use the writer when a study needs saved, explicitly ordered relay files.

## Field waveform previews

GridWaveforms reads local files and preserves their native units. It returns one capture with a timestamp index, physical channel names, source path and optional annotation provenance. Window indices refer to that record only. The RTE preview accepts study CSV exports. Supply physical channel names mapped to actual CSV columns and the native units. Without a time column it builds a relative clock from the supplied sampling frequency. SoCal reads one waveform Parquet with native `t` timestamps and `v` measurements. Select the correct unit and meter channel from your acquisition metadata.

```python
from pathlib import Path
from gridwaveforms import read_rte_csv, read_socal_capture

rte = read_rte_csv(Path("episode.csv"), channels={"I_A": "i1"}, units={"I_A": "counts"},
                   sampling_frequency=6400)
capture = read_socal_capture(Path("channel-capture.parquet"), channel="meter17-L1", unit="V")
samples = capture.window(0, 25)
```

The SoCal preview rejects windows crossing a gap larger than 1.5 nominal sample intervals. It performs no cross-meter synchronization. A missing event annotation remains unknown. These previews represent partial or intermittent recordings independently of the six-channel cubicle contract.
