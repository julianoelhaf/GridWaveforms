import sys

import numpy as np
import pandas as pd
import pytest

from gridwaveforms.channel_layout import channel_indices
from gridwaveforms.contract_check import sidecars_for
from gridwaveforms import example
from gridwaveforms.io.feature_meta import load_feature_metadata


@pytest.mark.parametrize("plot", [False, True])
def test_decision_at_onset_and_after(tmp_path, monkeypatch, capsys, plot):
    if plot:
        pytest.importorskip("matplotlib")
    output = tmp_path / "first-episode"
    args = ["gridwaveforms.example", str(output)]
    if plot:
        args.append("--plot")
    monkeypatch.setattr(sys, "argv", args)
    example.main()
    path, = (output / "windows" / "PROTECT-90").glob("X_*.raw")
    meta = load_feature_metadata(path)
    assert meta["shape"] == [31, 64, 12]
    assert channel_indices(channels=meta["channels"], quantity="I", bus="1") == [0, 1, 2]
    labels = pd.read_parquet(sidecars_for(path)["y"])
    rows = labels.iloc[14:17]
    np.testing.assert_allclose(rows.dt_start, [-0.010, -0.005, 0.0], atol=1e-9)
    assert list(rows.status) == ["clean", "fault_start", "in_fault"]
    assert "decision_ms_after_onset" in capsys.readouterr().out
    assert (path.parent / "decision-window.png").is_file() == plot


def test_inspect_defaults_to_table_without_matplotlib(tmp_path, monkeypatch, capsys):
    path = example.build_example(tmp_path / "first-episode")
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    capsys.readouterr()

    example.inspect(path)

    assert "decision_ms_after_onset" in capsys.readouterr().out
    assert not (path.parent / "decision-window.png").exists()


def test_plot_requires_extra_before_writing_files(tmp_path, monkeypatch, capsys):
    output = tmp_path / "first-episode"
    monkeypatch.setattr(sys, "argv", ["gridwaveforms.example", str(output), "--plot"])
    monkeypatch.setattr(example, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="2"):
        example.main()
    assert 'pip install ".[plot]"' in capsys.readouterr().err
    assert not output.exists()
