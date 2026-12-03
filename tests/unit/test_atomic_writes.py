"""Interrupted writes must never leave a file that later runs treat as complete."""
import os

import pandas as pd
import pytest

from gridwaveforms.preprocessing_helper import atomic_to_pickle


def test_atomic_to_pickle_writes_complete_file(tmp_path):
    df = pd.DataFrame({"time_s": [0.1, 0.2], "x": [1.0, 2.0]})
    target = tmp_path / "3_sample_topo.pkl"
    atomic_to_pickle(df, target)
    pd.testing.assert_frame_equal(pd.read_pickle(target), df)
    assert os.listdir(tmp_path) == ["3_sample_topo.pkl"]


def test_interrupted_atomic_to_pickle_leaves_nothing_behind(tmp_path, monkeypatch):
    def write_half_then_fail(self, path, *args, **kwargs):
        with open(path, "wb") as fh:
            fh.write(b"\x80\x05partial")
        raise OSError("killed mid-write")

    monkeypatch.setattr(pd.DataFrame, "to_pickle", write_half_then_fail)
    target = tmp_path / "3_sample_topo.pkl"
    with pytest.raises(OSError, match="killed mid-write"):
        atomic_to_pickle(pd.DataFrame({"x": [1.0]}), target)
    # No final file (so no "already processed" skip) and no leftover temp file
    assert os.listdir(tmp_path) == []


def test_atomic_to_pickle_replaces_existing_file(tmp_path):
    target = tmp_path / "3_sample_topo.pkl"
    atomic_to_pickle(pd.DataFrame({"x": [1.0]}), target)
    atomic_to_pickle(pd.DataFrame({"x": [2.0]}), target)
    assert pd.read_pickle(target)["x"].tolist() == [2.0]
