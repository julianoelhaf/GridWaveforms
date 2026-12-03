"""Compare a regenerated one-episode partition with its historical reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridwaveforms.contract_check import sidecars_for


def read(path):
    sides = sidecars_for(path)
    meta = json.loads(sides["meta"].read_text())
    waveform = np.memmap(
        path, mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"])
    )
    return waveform, meta["feature_names"], pd.read_parquet(sides["y"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline, channels, labels = read(args.reference)
    current, names, regenerated = read(args.candidate)
    np.testing.assert_array_equal(names, channels)
    np.testing.assert_array_equal(current, baseline)
    columns = [
        "sample_id",
        "window_idx",
        "window_start_time",
        "window_duration",
        "dt_start",
        "status",
        "event_type",
        "y_fault_present",
        "y_fault_line",
        "y_fault_location",
    ]
    pd.testing.assert_frame_equal(
        regenerated[columns], labels[columns], check_exact=True
    )
    print("Verified rows, samples, channels:", current.shape)
    print(regenerated["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
