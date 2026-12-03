"""Exercise the public DoubleLine reader before and after default relay export."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from evemtbench.data.windows import load_windows
from hydra import compose, initialize_config_module

import gridwaveforms
from gridwaveforms.create_local_windows import create_local_windows
from gridwaveforms.create_windows import create_windows


def check(root: Path) -> None:
    """Build one synthetic episode and verify the waveforms and labels a consumer sees."""
    topology = "hv_double_line_110kv"
    cubicles = ["Bus_1_Line_1-2A", "Bus_2_Line_1-2A"]
    ticks = np.arange(4801)
    signals = {"time_s": 1.0 + ticks / 9600}
    # Unique integer ramps make swaps in window, sample, terminal or phase observable.
    for cubicle in cubicles:
        for quantity, unit in [("Isec", "A"), ("Usec", "V")]:
            for phase in (1, 2, 3):
                signals[f"{cubicle}_{quantity}_L{phase}_{unit}"] = ticks + 5000 * len(
                    signals
                )
    folder = root / "preprocessed/DoubleLine"
    episodes = folder / "preprocessed_data"
    episodes.mkdir(parents=True)
    pd.DataFrame(signals).to_pickle(episodes / f"1_sample_{topology}.pkl")
    pd.DataFrame(
        [
            {
                "events/event_type": "flt_1phg_shc",
                "events/event_start": 1.25,
                "events/event_target": "MainLn1-2A",
                "events/event_phase_select_1ph": "A",
                "events/event_flt_target_line_location": 50,
                "events/event_flt_shc_resistance": 1.0,
            }
        ],
        index=[1],
    ).to_csv(folder / "settings_clean.csv")

    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(
            config_name="main-config",
            overrides=[
                f"dataset={topology}",
                "+local_view=default",
                "local_view.expected_num_relays=2",
                "window_extraction.window_length=0.05",
                "window_extraction.step_length_seconds=0.005",
            ],
        )
    cfg.paths.benchmark_root = str(root)
    create_windows(cfg)
    partition = root / "windows/DoubleLine"
    original = load_windows("double_line", "adapt_grid", directory=partition)
    expected = original.X.copy()
    assert expected.shape == (23, 480, 12)
    labels = original.y.copy(deep=True)
    names = list(original.feature_names)
    manifest = create_local_windows(cfg)
    # Reopen through the external reader before using any newer GridWaveforms APIs.
    reopened = load_windows("double_line", "adapt_grid", directory=partition)
    for key in ("output_local_X_path", "output_local_y_path"):
        assert not Path(manifest[key]).resolve().is_relative_to(partition.resolve())
    np.testing.assert_array_equal(reopened.X, expected)
    pd.testing.assert_frame_equal(reopened.y, labels, check_exact=True)
    assert reopened.feature_names == names
    windows = gridwaveforms.open_windows(partition)
    saved = np.memmap(
        manifest["output_local_X_path"],
        mode="r",
        dtype="float32",
        shape=(len(labels), len(cubicles), 480, 6),
    )
    saved_labels = pd.read_parquet(manifest["output_local_y_path"])
    source_labels = labels.rename(columns=manifest.get("source_label_renames", {}))
    expanded = source_labels.iloc[np.repeat(np.arange(len(labels)), len(cubicles))]
    pd.testing.assert_frame_equal(
        saved_labels[source_labels.columns],
        expanded.reset_index(drop=True),
        check_exact=True,
    )
    for terminal_index, cubicle in enumerate(cubicles):
        for order, quantities in [
            ("current-first", [("Isec", "A"), ("Usec", "V")]),
            ("voltage-first", [("Usec", "V"), ("Isec", "A")]),
        ]:
            indices = [
                names.index(f"{cubicle}_{q}_L{p}_{u}")
                for q, u in quantities
                for p in (1, 2, 3)
            ]
            reference = expected[:, :, indices]
            np.testing.assert_array_equal(
                windows.relay(cubicle, order=order).x[:], reference
            )
            if order == "current-first":
                # EvEMTBench takes six contiguous columns at this terminal position.
                # A reference assembled by name detects silent swaps of terminals or phases.
                np.testing.assert_array_equal(
                    reopened.local_view(terminal_index),
                    reference,
                    err_msg=f"EvEMTBench local_view({terminal_index}) for {cubicle}",
                )
            else:
                idx = manifest["relay_ids"].index(cubicle)
                np.testing.assert_array_equal(saved[:, idx], reference)
                rows = saved_labels.iloc[idx :: len(cubicles)]
                assert rows["relay_id"].eq(cubicle).all()
                np.testing.assert_array_equal(
                    rows["original_global_index"], np.arange(len(labels))
                )
    print(
        "PASS: external reader reopened 23 global windows; 46 relay rows and both channel orders agree."
    )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
