# src/gridwaveforms/windows/global_loader.py

from __future__ import annotations

from pathlib import Path
from time import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from gridwaveforms.config import MainConfig
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows_helper import generate_paths, open_raw_memmap
from gridwaveforms.timing import resolve_timing, uses_timing_options
from gridwaveforms.windows.manifest import check_window_settings

logger = get_logger(__name__)


class GlobalWindowLoader:
    """
    Loader for precomputed, windowed data in the *global view*.

    - X: np.ndarray or np.memmap, shape (N, L, F)
    - y: pd.DataFrame, length N

    X is kept memmap-backed where possible; dtype casting is deferred to
    the model-facing Dataset (e.g., WindowedMemmapDataset).
    """

    def __init__(self, config: MainConfig) -> None:
        self._cfg = config

    def load(self) -> Tuple[np.memmap, pd.DataFrame, Dict[str, Any]]:
        load_time = time()
        logger.info("Loading windowed X and labels y (global view)...")

        X_path, y_path = generate_paths(self._cfg)
        check_window_settings(X_path, self._cfg)

        y = self._load_labels(y_path)
        N = len(y)
        if N == 0:
            raise ValueError("Labels Parquet contains zero rows; cannot load X.")

        L = self._compute_window_length()

        feature_meta = load_feature_metadata(X_path)
        feature_names = feature_meta["feature_names"]
        feature_groups = feature_meta.get("feature_groups", {})

        X = self._load_X(X_path, N=N, L=L)

        if X.ndim != 3:
            raise ValueError(f"Expected X with 3 dims (N, L, F), got shape={X.shape!r}")

        if len(X) != len(y):
            raise ValueError(
                f"Number of samples in X ({len(X)}) and y ({len(y)}) do not match."
            )

        _, _, F = X.shape
        if len(feature_names) != F:
            raise ValueError(
                f"Mismatch between feature dimension and feature_names length: F={F}, "
                f"len(feature_names)={len(feature_names)}"
            )

        logger.info(
            "Loaded X: %s, y: %s. Time taken: %.2f s.",
            X.shape,
            y.shape,
            time() - load_time,
        )

        loader_meta: Dict[str, Any] = {
            "feature_meta": feature_meta,
            "feature_names": feature_names,
            "feature_groups": feature_groups,
        }
        return X, y, loader_meta

    # ----------------- internal helpers -----------------

    def _load_labels(self, y_path: str | Path) -> pd.DataFrame:
        try:
            y = pd.read_parquet(y_path)
            logger.info(f"Loaded labels DataFrame with shape {y.shape}")
        except Exception as e:
            logger.error(f"Failed to read Parquet labels at {y_path}: {e}")
            raise

        return y

    def _compute_window_length(self) -> int:
        if uses_timing_options(self._cfg):
            return resolve_timing(self._cfg).window_samples
        W = float(self._cfg.window_extraction.window_length)
        fs = float(self._cfg.dataset.sampling_frequency)
        L = int(round(W * fs))
        if L <= 0:
            raise ValueError(
                f"Computed window length L={L} from window_length={W} and sampling_frequency={fs} is not positive."
            )
        return L

    def _load_X(self, X_path: str | Path, N: int, L: int) -> np.memmap:
        X_path = str(X_path)
        if not Path(X_path).exists():
            raise FileNotFoundError(f"Raw memmap file not found: {X_path}")
        try:
            return open_raw_memmap(X_path, N=N, L=L)
        except Exception as e:
            raise RuntimeError(f"Failed to open raw memmap {X_path}: {e}") from e
