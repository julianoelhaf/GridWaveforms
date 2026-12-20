"""Exercise the window generator and its direct-write recovery in fresh processes."""

import json
import subprocess
import sys

import pandas as pd
import pytest

from gridwaveforms import open_windows
from gridwaveforms.contract_check import sidecars_for
from gridwaveforms.example import write_example_episode
from gridwaveforms.windows.manifest import get_manifest_paths


WORKER = """
import importlib
import os
import sys

from hydra import compose, initialize_config_module
from gridwaveforms import direct_waveforms
from gridwaveforms._relay_export import export_local_windows

writer = importlib.import_module("gridwaveforms.create_windows")
inputs, output, direct, fault = sys.argv[1:]
with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
    cfg = compose(config_name="main-config", overrides=[
        "dataset=protect90", "batch_size=1", "+local_view=default",
        "local_view.expected_num_relays=2", f"direct_waveform_write={direct}"
    ])
cfg.dataset.tmp_data_directory = inputs
cfg.paths.benchmark_root = output

extract = writer.extract_and_label_windows
def record_extract(batch_dfs, batch_ids, *args):
    print("EXTRACT", *batch_ids, flush=True)
    return extract(batch_dfs, batch_ids, *args)
writer.extract_and_label_windows = record_extract

if fault == "partial":
    original = direct_waveforms._write_waveforms
    def write(handle, payload):
        if handle.tell():
            handle.write(payload[:len(payload) // 2])
            direct_waveforms._sync(handle)
            os._exit(86)
        original(handle, payload)
    direct_waveforms._write_waveforms = write
elif fault == "promoted":
    replace = os.replace
    def crash_after_promotion(source, destination):
        replace(source, destination)
        if str(source).endswith(".part") and str(destination).endswith(".raw"):
            os._exit(87)
    os.replace = crash_after_promotion

writer.create_windows(cfg)
export_local_windows(cfg)
"""


@pytest.fixture
def episodes(tmp_path):
    source = tmp_path / "input"
    write_example_episode(source)
    first, = (source / "preprocessed_data").glob("*.pkl")
    second = pd.read_pickle(first)
    second.iloc[:, 1:] *= 2
    second.to_pickle(first.with_name(first.name.replace("1_sample", "2_sample", 1)))
    labels = source / "hv_double_line_90kv_labels.csv"
    first_label = pd.read_csv(labels)
    pd.concat([first_label, first_label.assign(sample_id=2)]).to_csv(labels, index=False)
    return source


def run_windows(inputs, output, *, direct, fault="", expected_code=0):
    output.mkdir(exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-c", WORKER, str(inputs), str(output), str(direct).lower(), fault],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == expected_code, result.stdout + result.stderr
    return [int(line.split()[1]) for line in result.stdout.splitlines() if line.startswith("EXTRACT ")]


def assert_matches(baseline, candidate):
    old, = baseline.glob("windows/PROTECT-90/X_*.raw")
    new, = candidate.glob("windows/PROTECT-90/X_*.raw")
    assert old.read_bytes() == new.read_bytes()
    assert sidecars_for(old)["y"].read_bytes() == sidecars_for(new)["y"].read_bytes()
    expected, actual = open_windows(old), open_windows(new)
    assert expected.channels == actual.channels
    assert dict(expected.timing) == dict(actual.timing)
    for pattern in ("X_*_local.raw", "y_*_local.parquet"):
        relay_before, = baseline.glob(f"windows/PROTECT-90-relays/**/{pattern}")
        relay_after, = candidate.glob(f"windows/PROTECT-90-relays/**/{pattern}")
        assert relay_before.read_bytes() == relay_after.read_bytes()
    assert actual.labels.sample_id.unique().tolist() == [1, 2]
    assert len(actual.x) == len(actual.labels)
    assert not list(candidate.glob("windows/**/*.part"))


def test_direct_waveforms_match_batch_writer(tmp_path, episodes):
    baseline, candidate = tmp_path / "baseline", tmp_path / "direct"
    run_windows(episodes, baseline, direct=False)
    assert run_windows(episodes, candidate, direct=True) == [1, 2]
    assert_matches(baseline, candidate)


@pytest.mark.parametrize(
    ("fault", "exit_code", "recomputed"),
    [("partial", 86, [2]), ("promoted", 87, [1, 2])],
)
def test_direct_waveforms_resume_after_process_exit(tmp_path, episodes, fault, exit_code, recomputed):
    baseline, candidate = tmp_path / "baseline", tmp_path / "direct"
    run_windows(episodes, baseline, direct=False)
    assert run_windows(episodes, candidate, direct=True, fault=fault, expected_code=exit_code) == [1, 2]
    old, = baseline.glob("windows/PROTECT-90/X_*.raw")
    final = candidate / "windows" / "PROTECT-90" / old.name
    manifest, done = get_manifest_paths(str(final))
    assert not manifest.exists() and not done.exists()
    if fault == "partial":
        stage, = final.parent.glob("*.raw.*.part")
        rows = json.loads(stage.with_suffix(".json").read_text())
        assert len(rows) == 1
        assert rows[0]["byte_end"] < stage.stat().st_size
        assert not final.exists()
    else:
        assert final.is_file()
        assert not list(final.parent.glob("*.raw.*.part"))
    assert run_windows(episodes, candidate, direct=True) == recomputed
    assert_matches(baseline, candidate)
