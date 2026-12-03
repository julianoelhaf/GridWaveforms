"""Compare lookbacks and decision cadences on one synthetic fault recording."""

import argparse
from pathlib import Path

from hydra import compose, initialize_config_module
import numpy as np
import pandas as pd

from gridwaveforms import open_windows
from gridwaveforms.create_windows import create_windows
from gridwaveforms.example import write_example_episode
from gridwaveforms.windows_helper import generate_paths


def compare(directory: Path) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Build three partitions and read their samples and labels at terminal 1."""
    directory = directory.resolve()
    write_example_episode(directory)
    annotations = pd.read_csv(directory / "hv_double_line_90kv_labels.csv")
    onset = annotations["t_evnt_start"].item()
    comparisons = []
    opportunities = {}
    cases = (
        ("half_cycle", "5 ms", []),
        ("one_cycle", "5 ms", []),
        (
            "one_cycle",
            "1/8 cycle",
            ["window_extraction.step_length_seconds=null", "window_extraction.step_cycles=0.125"],
        ),
    )
    for recipe, cadence, step_overrides in cases:
        overrides = [
            "dataset=protect90",
            f"window_extraction={recipe}",
            "window_extraction.nominal_frequency_hz=50",
            *step_overrides,
        ]
        with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
            cfg = compose(config_name="main-config", overrides=overrides)
        # One global X per partition keeps all three outputs directly readable.
        workspace = directory / recipe / ("eighth-cycle-step" if step_overrides else "5ms-step")
        workspace.mkdir(parents=True)
        cfg.paths.benchmark_root = str(workspace)
        cfg.dataset.tmp_data_directory = str(directory)
        create_windows(cfg)
        waveforms, _ = generate_paths(cfg)
        windows = open_windows(waveforms)
        relay = windows.relay("Bus_1_Line_01_02A", order="current-first")
        fs = windows.timing["sampling_frequency_hz"]
        # The synthetic record starts at t=0. Work in integer sample indices
        # so a timestamp rounded in a label never moves a boundary by one row.
        starts = np.rint(relay.labels["window_start_time"].to_numpy() * fs).astype(int)
        onset_index = round(onset * fs)
        decision_offsets = starts + relay.x.shape[1] - onset_index
        row = np.flatnonzero(decision_offsets == round(0.010 * fs)).item()
        samples = relay.x[row]
        first = int(starts[row])
        stop = first + len(samples)
        pre = int(np.count_nonzero(np.arange(first, stop) < onset_index))
        comparisons.append(
            {
                "lookback": recipe,
                "step": cadence,
                "first_sample": first,
                "last_sample": stop - 1,
                "pre": pre,
                "post": len(samples) - pre,
                "first_Ia_A": float(samples[0, 0]),
                "last_Ia_A": float(samples[-1, 0]),
                "label": relay.labels.iloc[row]["status"],
            }
        )
        if recipe == "one_cycle":
            nearby = decision_offsets[
                (decision_offsets >= 0) & (decision_offsets <= round(0.010 * fs))
            ]
            opportunities[cadence] = (nearby * 1000 / fs).tolist()
    return pd.DataFrame(comparisons), opportunities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for the recording and partitions")
    rows, opportunities = compare(parser.parse_args().directory)
    print("Terminal 1 at inception +10 ms. Sample indices count from the start of the recording.")
    print(rows.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("One-cycle decision times relative to inception (ms), through +10 ms:")
    for cadence, times in opportunities.items():
        print(f"  {cadence} step: " + ", ".join(f"{time:g}" for time in times))


if __name__ == "__main__":
    main()
