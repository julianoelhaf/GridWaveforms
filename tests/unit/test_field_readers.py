import numpy as np
import pandas as pd
import pytest

from gridwaveforms.field import read_rte_csv, read_socal_capture


def test_rte_partial_record(tmp_path):
    path = tmp_path / "record.csv"
    path.write_text("t,ia\n0.1,5\n0.10015625,9\n")
    record = read_rte_csv(
        path,
        channels={"I_A": "ia"},
        units={"I_A": "counts"},
        sampling_frequency=6400,
        time_column="t",
    )
    assert record.annotation is None
    assert record.window(0, 2).I_A.tolist() == [5, 9]
    np.testing.assert_allclose(record.samples.index, [0.1, 0.10015625])


def test_socal_keeps_clock_and_blocks_gaps(tmp_path):
    stamps = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(
        [0, 400, 10000000], unit="us"
    )
    path = tmp_path / "capture.parquet"
    pd.DataFrame({"t": stamps, "v": [1.0, 2.0, 4.0]}).to_parquet(path)
    record = read_socal_capture(path, channel="meter17-L1", unit="V")
    assert record.window(0, 2).index.tolist() == stamps[:2].tolist()
    with pytest.raises(ValueError, match="gap"):
        record.window(1, 2)
    with pytest.raises(ValueError, match="outside"):
        record.window(0, 4)
