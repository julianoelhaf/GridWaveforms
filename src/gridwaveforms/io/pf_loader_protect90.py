# src/gridwaveforms/io/pf_loader_protect90.py
from __future__ import annotations

from typing import Any, Dict

import os
import pandas as pd

from gridwaveforms.timing import ONSET_ANCHORED, window_mode

from gridwaveforms.config import MainConfig
from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


class PFLoaderProtect90:
    """
    Loader for the PROTECT-90 / 90 kV double-line dataset (PF-exported).

    - load_raw:  optional, here left as a parquet stub
    - load_labels: read labels CSV from TMP dir
    - load_metadata: basic config-derived metadata
    """

    def __init__(self, config: MainConfig) -> None:
        self.config = config

    # ------------ public API ------------

    def load_raw(self) -> pd.DataFrame:
        """Load raw/preprocessed feature data (stub: parquet)."""
        ...

    def load_labels(self) -> pd.DataFrame:
        """
        Load the labels from labels.csv in tmp_data_directory.
        """
        ds = self.config.dataset
        labels_path = os.path.join(ds.tmp_data_directory, ds.labels_filename)

        logger.info(f"Loading labels from {labels_path}")

        try:
            labels = pd.read_csv(
                labels_path,
                sep=ds.seperator,
                encoding=ds.encoding,
                decimal=ds.decimal,
                float_precision="round_trip" if window_mode(self.config) == ONSET_ANCHORED else None,
            ).set_index(ds.index_col)
        except FileNotFoundError:
            logger.error(
                f"Labels file not found at {labels_path}. Please ensure it exists. "
                f"$TMP_DIR: {ds.tmp_data_directory}, $TOPOLOGY: {ds.topology}"
            )
            raise

        logger.info(f"Loaded labels from {labels_path}")
        return labels

    def load_metadata(self) -> Dict[str, Any]:
        """Return simple metadata derived from config."""
        ds = self.config.dataset
        return {
            "topology": ds.topology,
            "sampling_frequency": getattr(ds, "sampling_frequency", None),
        }
