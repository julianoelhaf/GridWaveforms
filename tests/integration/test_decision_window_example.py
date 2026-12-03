from pathlib import Path

import numpy as np
import pandas as pd

from gridwaveforms.channel_layout import channel_indices
from gridwaveforms.contract_check import sidecars_for
from gridwaveforms.example import build_example, inspect
from gridwaveforms.io.feature_meta import load_feature_metadata


def test_decision_at_onset_and_after(tmp_path):
    path = build_example(tmp_path / "first-episode")
    meta = load_feature_metadata(path)
    assert meta["shape"] == [31, 64, 12]
    assert channel_indices(channels=meta["channels"], quantity="I", bus="1") == [0, 1, 2]
    labels = pd.read_parquet(sidecars_for(path)["y"])
    rows = labels.iloc[14:17]
    np.testing.assert_allclose(rows.dt_start, [-0.010, -0.005, 0.0], atol=1e-9)
    assert list(rows.status) == ["clean", "fault_start", "in_fault"]
    inspect(path)
    assert (Path(path).parent / "decision-window.png").is_file()
