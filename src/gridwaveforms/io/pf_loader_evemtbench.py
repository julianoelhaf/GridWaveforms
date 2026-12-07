from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from gridwaveforms.timing import ONSET_ANCHORED, window_mode

from gridwaveforms.config import MainConfig
from gridwaveforms.io.base_loader import integer_index_if_lossless
from gridwaveforms.utils.logging import get_logger

logger = get_logger(__name__)


class PFLoaderEvEMTBench:
    """
    Loader for the EvEMTBench PowerFactory datasets
    (IEEE39 / DoubleLine 110 kV / TestGrid110kV).

    Expected layout:
        dataset.preprocessed_directory / dataset.raw_foldername / settings_clean.csv
        dataset.preprocessed_directory / dataset.raw_foldername / preprocessed_data

    Fallback:
        dataset.raw_directory / dataset.raw_foldername / labels / settings_clean.csv
    """

    def __init__(self, config: MainConfig) -> None:
        self.config = config

    def load_raw(self) -> pd.DataFrame:
        raise NotImplementedError(
            "Raw feature loading is handled by preprocessing and window extraction."
        )

    def _labels_path_candidates(self) -> list[Path]:
        ds = self.config.dataset

        candidates: list[Path] = []

        if getattr(ds, "preprocessed_directory", "") and getattr(ds, "raw_foldername", ""):
            candidates.append(
                Path(ds.preprocessed_directory)
                / ds.raw_foldername
                / ds.labels_filename
            )

        if getattr(ds, "raw_directory", "") and getattr(ds, "raw_foldername", ""):
            labels_folder = getattr(ds, "labels_foldername", "labels")
            candidates.append(
                Path(ds.raw_directory)
                / ds.raw_foldername
                / labels_folder
                / ds.labels_filename
            )

        if getattr(ds, "tmp_data_directory", ""):
            # Same defaults as the raw branch: both settings are optional.
            candidates.append(
                Path(ds.tmp_data_directory)
                / getattr(ds, "raw_foldername", "")
                / getattr(ds, "labels_foldername", "labels")
                / ds.labels_filename
            )
            candidates.append(
                Path(ds.tmp_data_directory)
                / ds.labels_filename
            )

        return candidates

    def load_labels(self) -> pd.DataFrame:
        ds = self.config.dataset

        labels_path = None
        for candidate in self._labels_path_candidates():
            if candidate.is_file():
                labels_path = candidate
                break

        if labels_path is None:
            searched = "\n".join(str(p) for p in self._labels_path_candidates())
            raise FileNotFoundError(
                "Labels file not found for IEEE39BusSystem. Searched:\n"
                f"{searched}"
            )

        labels = pd.read_csv(
            labels_path,
            sep=ds.seperator,
            encoding=ds.encoding,
            decimal=ds.decimal,
            float_precision="round_trip" if window_mode(self.config) == ONSET_ANCHORED else None,
        )

        idx = getattr(ds, "index_col", None)

        if idx is None or (isinstance(idx, str) and idx.strip() == ""):
            labels = labels.set_index(labels.columns[0])
        elif isinstance(idx, int):
            labels = labels.set_index(labels.columns[idx])
        else:
            if idx not in labels.columns:
                raise KeyError(
                    f"index_col={idx!r} not found in labels columns: "
                    f"{list(labels.columns)}"
                )
            labels = labels.set_index(idx)

        labels.index = integer_index_if_lossless(labels.index, "IEEE39BusSystem")

        logger.info(
            "Loaded IEEE39BusSystem labels from %s with shape=%s",
            labels_path,
            labels.shape,
        )

        return labels

    def load_metadata(self) -> Dict[str, Any]:
        ds = self.config.dataset
        return {
            "topology": ds.topology,
            "raw_foldername": getattr(ds, "raw_foldername", None),
            "sampling_frequency": getattr(ds, "sampling_frequency", None),
            "frequency": getattr(ds, "frequency", None),
            "duration": getattr(ds, "duration", None),
            "expected_start_time": getattr(ds, "expected_start_time", None),
            "samples": getattr(ds, "samples", None),
            "labels_filename": getattr(ds, "labels_filename", None),
            "graph_filename": getattr(ds, "graph_filename", None),
        }