from __future__ import annotations

from typing import Any, Dict, Protocol

import numpy as np
import pandas as pd

from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


class DatasetLoader(Protocol):

    def load_raw(self) -> Any:
        """Return raw/preprocessed feature data."""
        ...

    def load_labels(self) -> pd.DataFrame: ...

    def load_metadata(self) -> Dict[str, Any]:
        """Return metadata dictionary."""
        ...


def integer_index_if_lossless(index: pd.Index, source: str) -> pd.Index:
    """
    The labels index as int sample ids, or unchanged when the cast would lose information.

    A plain ``astype(int)`` truncates float ids (1.5 -> 1), so two episodes would share
    one id and one of them would silently get the other's labels.
    """
    try:
        cast = index.astype(int)
    except Exception:
        logger.warning(
            "Could not cast %s labels index to int. Index dtype=%s", source, index.dtype
        )
        return index
    if index.dtype.kind == "f" and not np.array_equal(
        cast.to_numpy(dtype=np.float64), index.to_numpy(dtype=np.float64)
    ):
        logger.warning(
            "Could not cast %s labels index to int without truncating non-integral "
            "ids; keeping dtype=%s",
            source,
            index.dtype,
        )
        return index
    return cast
