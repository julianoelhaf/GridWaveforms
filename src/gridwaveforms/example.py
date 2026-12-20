"""Build and inspect one synthetic, two-terminal fault episode on a laptop."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from hydra import compose, initialize_config_module
import numpy as np
import pandas as pd

from gridwaveforms.channel_layout import channel_indices
from gridwaveforms.contract_check import validate_window_set
from gridwaveforms.create_windows import create_windows
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.windows_helper import generate_paths


__all__ = ["build_example", "inspect", "main"]


def write_example_episode(directory: Path) -> None:
    """Write the sampled two-terminal recording and its onset annotation."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    episodes = directory / "preprocessed_data"
    episodes.mkdir()
    fs, onset = 6400, 0.125
    time = np.arange(fs) / fs
    signals = {"time_s": time}
    for bus in (1, 2):
        for quantity, unit in (("cur", "A"), ("vol", "V")):
            for phase in (1, 2, 3):
                amplitude = 1.0 + (time >= onset) * (1 if quantity == "cur" else -0.4)
                angle = 2 * np.pi * (50 * time - (phase - 1) / 3)
                name = f"Bus_{bus}_Line_01_02A_{quantity}_L{phase}_{unit}"
                signals[name] = (bus * amplitude * np.sin(angle)).astype("float32")
    pd.DataFrame(signals).to_pickle(episodes / "1_sample_hv_double_line_90kv.pkl")
    pd.DataFrame(
        [
            dict(
                sample_id=1,
                t_evnt_start=onset,
                sc_type=0,
                phase_select=0,
                fault_target="01_02A",
                sc_location=50.0,
                fault_resistance=1.0,
            )
        ]
    ).to_csv(directory / "hv_double_line_90kv_labels.csv", index=False)


def build_example(directory: Path) -> Path:
    """Create the example in a new directory and return the window array path."""
    directory = directory.resolve()
    write_example_episode(directory)
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(config_name="main-config", overrides=["dataset=protect90"])
    cfg.paths.benchmark_root = str(directory)
    cfg.dataset.tmp_data_directory = str(directory)
    cfg.window_extraction.window_length = 0.010
    create_windows(cfg)
    path, _ = generate_paths(cfg)
    violations = validate_window_set(path)
    if violations:
        raise ValueError(violations)
    return Path(path)


def inspect(path: Path, *, plot: bool = False) -> None:
    """Print the decision table and optionally save the waveform plot."""
    from gridwaveforms.contract_check import sidecars_for

    meta = load_feature_metadata(path)
    local = channel_indices(channels=meta["channels"], bus="1")
    y = pd.read_parquet(sidecars_for(path)["y"])
    x = np.memmap(path, dtype="float32", mode="r", shape=tuple(meta["shape"]))
    print(
        f"Episode 1: {len(x)} windows, {x.shape[1]} samples, "
        f"{len(local)} channels at terminal 1, {x.shape[2]} at both terminals."
    )
    near = y.loc[
        y["dt_start"].between(-0.011, 0.001),
        ["sample_id", "window_idx", "dt_start", "status"],
    ].copy()
    near["decision_ms_after_onset"] = (1000 * (near["dt_start"] + 0.010)).round(2)
    print(near.to_string(index=False))
    print(f"Window array: {path}")
    if not plot:
        return

    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    figure = Figure(figsize=(8, 3.9), facecolor="white")
    trace, spans = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [2.7, 1]}
    )
    figure.subplots_adjust(left=0.095, right=0.98, top=0.81, bottom=0.18, hspace=0.08)
    ink, muted, accent = "#183247", "#4b6272", "#a33a18"
    figure.text(0.095, 0.92, "One fault, two relay decisions", color=ink,
                fontsize=16, fontweight="bold", va="center")
    trace.set_title("Terminal 1   ·   Phase A current (A)", loc="left",
                    color=muted, fontsize=10, pad=8)
    channel = channel_indices(channels=meta["channels"], quantity="I", phase="L1", bus="1")[0]
    # Three adjacent 10 ms windows give context without duplicating overlapping samples.
    for start_ms in (-20, -10, 0):
        row = y.loc[np.isclose(y["dt_start"], start_ms / 1000)].iloc[0]
        times = 1000 * (float(row["dt_start"]) + np.arange(x.shape[1]) / 6400)
        trace.plot(times, x[int(row["window_idx"]), :, channel], color=ink, linewidth=2)
    trace.set(xlim=(-20, 10), ylim=(-2.3, 2.6), yticks=[-2, 0, 2])
    trace.set_axisbelow(True)
    trace.grid(axis="y", color="#dce4e8", linewidth=0.8)
    trace.axvline(0, color=accent, linestyle=":", linewidth=1.3)
    trace.annotate("Fault inception", (0, 2.2), xytext=(5, 0),
                   textcoords="offset points", color=accent, fontsize=10)
    trace.tick_params(axis="x", bottom=False, labelbottom=False)
    for level, status, color in [(1, "clean", "#266477"), (0, "fault_start", accent)]:
        row = near.loc[near["status"] == status].iloc[-1 if status == "clean" else 0]
        start = 1000 * float(row["dt_start"])
        end = float(row["decision_ms_after_onset"])
        spans.barh(level, end - start, left=start, height=0.80, color=color)
        spans.text((start + end) / 2, level, status, ha="center", va="center",
                   color="white", fontsize=10, fontfamily="monospace")
        spans.plot([end, end], [level - 0.48, level + 0.48], color=ink, linewidth=1.8)
    spans.set(ylim=(-0.65, 1.65), yticks=[], xticks=[-20, -15, -10, -5, 0, 5, 10],
              xlabel="Time relative to fault inception (ms)")
    spans.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}" if v > 0 else f"{v:g}"))
    spans.xaxis.label.set_color(ink)
    for axis in (trace, spans):
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=muted, length=0, pad=5)
    figure.savefig(path.parent / "decision-window.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for example files")
    parser.add_argument("--plot", action="store_true", help="save decision-window.png (requires the plot extra)")
    args = parser.parse_args()
    if args.plot and find_spec("matplotlib") is None:
        parser.error('Install the plot extra with python -m pip install ".[plot]" to use --plot.')
    inspect(build_example(args.directory), plot=args.plot)


if __name__ == "__main__":
    main()
