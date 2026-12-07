# src/gridwaveforms/api.py
from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import hydra

from gridwaveforms.config import MainConfig
from gridwaveforms.timing import ONSET_ANCHORED, resolve_timing, uses_timing_options, window_mode
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows.global_loader import GlobalWindowLoader
from gridwaveforms.windows.local_loader import LocalViewWindowLoader

logger = get_logger(__name__)

Source = Literal["auto", "materialized", "episode_store"]


def _window_duration(config: MainConfig) -> float:
    if uses_timing_options(config):
        return resolve_timing(config).label_seconds
    return config.window_extraction.window_length


def _load_global_from_episode_store(
    config: MainConfig,
) -> Tuple[Any, pd.DataFrame, Dict[str, Any]]:
    """
    Global view backed by an episode store instead of a materialized window file.

    Returns the same ``(X, y, loader_meta)`` shape as ``GlobalWindowLoader`` --
    X is a lazy ``(n_windows, L, F)`` view, so callers and the Dataset layer do
    not care which format is underneath.
    """
    from gridwaveforms.io.feature_meta import load_feature_metadata
    from gridwaveforms.windows.episode_store import (
        EpisodeStore,
        EpisodeWindowArray,
        episode_store_paths,
        grid_params_from_config,
        load_or_derive_window_labels,
    )

    store = EpisodeStore.from_config(config)
    grid = grid_params_from_config(config)

    X = EpisodeWindowArray(store, grid)
    y = load_or_derive_window_labels(store, grid, config)

    signal_path, _, _ = episode_store_paths(config)
    feature_meta = load_feature_metadata(signal_path)

    logger.info(
        "Loaded from episode store: X=%s, y=%s (%.2f GiB on disk vs %.2f GiB "
        "materialized, %.1fx).",
        X.shape,
        y.shape,
        store.signal.nbytes / 2**30,
        X.nbytes / 2**30,
        X.nbytes / max(store.signal.nbytes, 1),
    )

    return X, y, {
        "feature_meta": feature_meta,
        "feature_names": feature_meta["feature_names"],
        "feature_groups": feature_meta.get("feature_groups", {}),
    }


def _resolve_source(config: MainConfig, source: Optional[Source]) -> str:
    """
    Decide which on-disk format to read.

    Default is ``"materialized"``, deliberately. Defaulting to ``"auto"`` would
    mean that building a store into the shared windows directory silently changes
    what every existing caller receives -- X becomes a lazy view whose
    ``np.asarray()`` raises, and y comes from ``derive_window_labels`` rather
    than through ``_optimize_labels_df``. Behaviour should not switch because a
    file appeared next to the data, so opting in is explicit: pass ``source=`` or
    set ``training.window_source``.
    """
    from gridwaveforms.windows.episode_store import episode_store_exists

    # Explicit file reads do not depend on the paths or geometry of an episode store.
    if source == "materialized":
        return source
    if source is None:
        source = getattr(config.training, "window_source", None) or "materialized"

    if window_mode(config) == ONSET_ANCHORED:
        if source == "episode_store":
            raise ValueError("onset_anchored windows require materialized output from create_windows.")
        if source in ("materialized", "auto"):
            return "materialized"

    if source == "materialized":
        if episode_store_exists(config):
            logger.info(
                "An episode store exists for this config but is not being used. "
                "Pass source='episode_store' (or set training.window_source) to "
                "read it."
            )
        return "materialized"
    if source == "episode_store":
        return "episode_store"
    if source == "auto":
        if episode_store_exists(config):
            logger.info("source='auto': episode store found, using it.")
            return "episode_store"
        return "materialized"

    raise ValueError(
        f"Unknown source {source!r}; expected 'auto', 'materialized', "
        "'episode_store' or None."
    )


def load_windowed_dataset(
    config: MainConfig,
    source: Optional[Source] = None,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """
    Load windowed X and y for ML training in the GLOBAL view.

    Parameters
    ----------
    source:
        The default reads materialized windows. ``"auto"`` uses an episode store when one exists for this
        config and falls back to the materialized ``X_*.raw``. ``"materialized"``
        and ``"episode_store"`` force one or the other. Onset-anchored recipes
        use materialized windows and reject ``"episode_store"``.

    The two sources are interchangeable: the episode store is verified to
    reproduce the materialized windows byte for byte, with identical labels
    (``gridwaveforms.check_episode_store``). X may be a lazy view rather than a
    memmap in either case, so do not call ``np.asarray()`` on it.
    """
    resolved = _resolve_source(config, source)

    if resolved == "episode_store":
        X, y, loader_meta = _load_global_from_episode_store(config)
    else:
        X, y, loader_meta = GlobalWindowLoader(config).load()

    meta: Dict[str, Any] = {
        "topology": config.dataset.topology,
        "sampling_frequency": config.dataset.sampling_frequency,
        "window_length": _window_duration(config),
        "view": "global",
        "source": resolved,
        "n_samples": len(y),
        "feature_names": loader_meta["feature_names"],
        "feature_meta": loader_meta["feature_meta"],
    }
    return X, y, meta


def load_local_windowed_dataset(
    config: MainConfig,
    source: Optional[Source] = None,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """
    Load windowed X (memmap/ndarray) and y (DataFrame) for ML training
    in the LOCAL view (per-sensor / per-relay).

    Returns
    -------
    X_local : np.ndarray
        Shape (N_local_samples, L, C_local),
        typically C_local = 6 (3U + 3I).
    y_local : pd.DataFrame
        One row per (global_window, local_index), including sensor metadata.
    meta : dict
        Small dictionary with basic metadata about the dataset.
    """
    resolved = _resolve_source(config, source)
    if resolved == "episode_store":
        global_data = _load_global_from_episode_store(config)
    else:
        global_data = GlobalWindowLoader(config).load()

    local_loader = LocalViewWindowLoader(config)
    X_local, y_local, loader_meta = local_loader.load(global_data=global_data)

    # Try to recover how many global windows there were, if available
    n_globals = (
        int(y_local["global_window_index"].nunique())
        if "global_window_index" in y_local.columns
        else None
    )

    meta: Dict[str, Any] = {
        "topology": config.dataset.topology,
        "sampling_frequency": config.dataset.sampling_frequency,
        "window_length": _window_duration(config),
        "view": "local",
        "source": resolved,
        "channels_per_local": local_loader.CHANNELS_PER_LOCAL,
        "n_samples": len(y_local),
        "n_global_windows": n_globals,
        "feature_names": loader_meta["feature_names"],
        "sensor_meta": loader_meta["sensor_meta"],
    }
    return X_local, y_local, meta


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig):
    load_windowed_dataset(config=config)


if __name__ == "__main__":
    main() # pylint: disable=no-value-for-parameter
