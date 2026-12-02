import numpy as np

from gridwaveforms import open_windows
from gridwaveforms.timing_example import compare


def test_matched_decisions_and_independent_cadence(tmp_path):
    study = tmp_path / "comparison"
    windows, times = compare(study)
    partition = open_windows(study / "one_cycle" / "5ms-step" / "windows" / "PROTECT-90")
    assert partition.timing["step_samples"] == 32
    assert windows.first_sample.tolist() == [800, 736, 736]
    assert windows.last_sample.tolist() == [863] * 3
    assert windows.pre.tolist() == [0, 64, 64]
    assert windows.post.tolist() == [64] * 3
    assert windows.label.tolist() == ["in_fault", "fault_start", "fault_start"]
    # Independent check against the generated terminal-1 phase A recording.
    expected = 2 * np.sin(2 * np.pi * 50 * 863 / 6400)
    np.testing.assert_allclose(windows.last_Ia_A, expected, atol=1e-6)
    assert times == {"5 ms": [0, 5, 10], "1/8 cycle": [0, 2.5, 5, 7.5, 10]}
