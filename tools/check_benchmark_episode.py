"""Round-trip one EvEMTBench training episode through GridWaveforms."""

import argparse
import json
from pathlib import Path

from hydra import compose, initialize_config_module
import numpy as np
import pandas as pd

from evemtbench.data.windows import load_windows
from gridwaveforms import open_windows
from gridwaveforms.create_local_windows import create_local_windows
from gridwaveforms.contract_check import sidecars_for, validate_window_set
from gridwaveforms.create_windows import create_windows

GRIDS = {
    "double_line": "hv_double_line_110kv",
    "cigre_mv": "mv_cigre_distribution_20kv",
    "testgrid_110kv": "hv_testgrid_110kv",
    "ieee39": "ehv_ieee39_transmission_345kv",
}


def join(windows, step):
    for previous, following in zip(windows, windows[1:]):
        np.testing.assert_array_equal(previous[step:], following[:-step])
    return np.concatenate([windows[0], *[window[-step:] for window in windows[1:]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, help="adapt_grid window partition")
    parser.add_argument("settings", type=Path, help="matching settings_clean.csv")
    parser.add_argument(
        "train", type=Path, help="benchmark v1.0/held_out/<grid>/train.txt"
    )
    parser.add_argument("output", type=Path, help="new workspace")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--grid", choices=GRIDS, default="double_line")
    args = parser.parse_args()
    identifier = f"adapt_grid:{args.grid}:{args.episode}"
    if identifier not in args.train.read_text().splitlines():
        parser.error("Episode absent from supplied training split")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=False)
    reference = load_windows(args.grid, "adapt_grid", directory=args.windows)
    manifest = json.loads(sidecars_for(reference.x_path)["manifest"].read_text())
    geometry = manifest["config_fingerprint"]
    topo = GRIDS[args.grid]
    rate = geometry["sampling_frequency"]
    duration = geometry["window_length"]
    stride = geometry["step_length_seconds"]
    step = round(rate * stride)
    if not (
        geometry["topology"] == topo
        and rate > 0
        and round(rate * duration) == reference.X.shape[1]
        and 0 < step < reference.X.shape[1]
    ):
        raise ValueError(f"{reference.x_path}: unsupported sliding window geometry")
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(
            config_name="main-config",
            overrides=[f"dataset={topo}", "+local_view=default", "local_view.expected_num_relays=null"],
        )
    if cfg.dataset.sampling_frequency != rate:
        raise ValueError(f"{topo}: configured sample rate differs from source")
    cfg.paths.benchmark_root = str(base)
    cfg.window_extraction.window_length = duration
    cfg.window_extraction.step_length_seconds = stride
    selected = reference.y.loc[reference.y.sample_id == args.episode].sort_values(
        "window_idx"
    )
    if selected.empty:
        raise ValueError("Episode absent from source partition")
    np.testing.assert_array_equal(selected.window_idx, np.arange(len(selected)))
    original = reference.X[selected.index.to_numpy()]
    signal = join(original, step)
    record = pd.DataFrame(signal, columns=reference.feature_names)
    record.insert(
        0, "time_s", selected.window_start_time.iloc[0] + np.arange(len(signal)) / rate
    )
    folder = base / "preprocessed" / cfg.dataset.raw_foldername
    episodes = folder / "preprocessed_data"
    episodes.mkdir(parents=True)
    record.to_pickle(episodes / f"{args.episode}_sample_{topo}.pkl")
    settings = pd.read_csv(args.settings, index_col=0)
    settings.loc[[args.episode]].to_csv(folder / cfg.dataset.labels_filename)
    create_windows(cfg)
    result = load_windows(
        args.grid, "adapt_grid", directory=base / "windows" / cfg.dataset.raw_foldername
    )
    violations = validate_window_set(result.x_path)
    if violations:
        raise ValueError(violations)
    np.testing.assert_array_equal(result.feature_names, reference.feature_names)
    np.testing.assert_array_equal(result.X, original)
    np.testing.assert_array_equal(result.y.sample_id, args.episode)
    np.testing.assert_array_equal(result.y.window_idx, selected.window_idx)
    # The reconstructed clock starts from a stored float32 timestamp. Compare
    # endpoints to one unit in the last place of the reference clock.
    starts = selected.window_start_time.to_numpy()
    clock_atol = float(np.spacing(np.max(np.abs(starts))))
    timing = ["window_start_time", "dt_start", "window_duration"]
    np.testing.assert_allclose(
        result.y[timing], selected[timing], atol=clock_atol, rtol=0
    )
    np.testing.assert_allclose(
        result.y.overlap_ratio,
        selected.overlap_ratio,
        atol=clock_atol / cfg.window_extraction.window_length,
        rtol=0,
    )
    timing.append("overlap_ratio")
    pd.testing.assert_frame_equal(
        result.y.drop(columns=timing).reset_index(drop=True),
        selected.drop(columns=timing).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
        check_categorical=False,
    )
    np.testing.assert_array_equal(join(result.X, step), signal)
    export = create_local_windows(cfg)
    reopened = load_windows(args.grid, "adapt_grid", directory=result.x_path.parent)
    np.testing.assert_array_equal(reopened.X, original)
    pd.testing.assert_frame_equal(reopened.y, result.y)
    windows = open_windows(result.x_path)
    local = np.memmap(
        export["output_local_X_path"], mode="r", dtype="float32",
        shape=(len(windows.x), len(windows.cubicles), windows.x.shape[1], 6),
    )
    for terminal, cubicle in enumerate(windows.cubicles):
        relay = windows.relay(cubicle, order="voltage-first")
        np.testing.assert_array_equal(local[:, terminal], relay.x[:])
    print("Maximum timing differences:", json.dumps({
        key: float(np.max(np.abs(result.y[key].to_numpy() - selected[key].to_numpy())))
        for key in timing
    }))
    print(f"{identifier}: {result.X.shape} windows reconstruct {signal.shape}; "
          f"exported {export['num_local_samples']} relay rows and reopened the original partition.")


if __name__ == "__main__":
    main()
