"""Read local Parquet files with Arrow-owned file handles."""

from pathlib import Path

import pandas as pd
from pyarrow import OSFile


def read_local_parquet(path: Path, *, columns: list[str] | None = None) -> pd.DataFrame:
    # A Python file handle can outlive the read on an Arrow worker during shutdown.
    # Keep the handle native while preserving pandas' dtype and metadata conversion.
    with OSFile(str(path), "rb") as source:
        return pd.read_parquet(source, engine="pyarrow", columns=columns)
