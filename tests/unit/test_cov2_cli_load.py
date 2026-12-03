"""Tests for the two loading CLIs, ``gridwaveforms.cli.load_windows`` and
``gridwaveforms.cli.load_local_windows``.

Both are thin Hydra wrappers around the public API; the API itself is covered in
``test_cov_api.py``. Here the API call is replaced by a stub so the tests check what
the CLIs add: they pass the composed config through unchanged and print the shapes.
The function under the Hydra decorator is called directly (``main.__wrapped__``).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from gridwaveforms.cli import load_local_windows, load_windows

CFG = SimpleNamespace(dataset=SimpleNamespace(topology="t"))


def test_load_windows_prints_shapes_and_meta(monkeypatch, capsys):
    seen = []

    def fake_load(config):
        seen.append(config)
        return np.zeros((4, 8, 6)), pd.DataFrame({"a": range(4)}), {"view": "global"}

    monkeypatch.setattr(load_windows, "load_windowed_dataset", fake_load)
    load_windows.main.__wrapped__(CFG)

    assert seen == [CFG]
    assert capsys.readouterr().out.splitlines() == [
        "Loaded: (4, 8, 6) (4, 1)",
        "Meta: {'view': 'global'}",
    ]


def test_load_local_windows_prints_shapes_and_meta(monkeypatch, capsys):
    seen = []

    def fake_load(config):
        seen.append(config)
        return np.zeros((8, 8, 6)), pd.DataFrame({"a": range(8), "b": 0}), {"view": "local"}

    monkeypatch.setattr(load_local_windows, "load_local_windowed_dataset", fake_load)
    load_local_windows.main.__wrapped__(CFG)

    assert seen == [CFG]
    assert capsys.readouterr().out.splitlines() == [
        "Loaded LOCAL view:",
        "  X_local.shape: (8, 8, 6)",
        "  y_local.shape: (8, 2)",
        "  Meta: {'view': 'local'}",
    ]
