# src/gridwaveforms/create_episode_store.py
"""
Build an episode-contiguous store from preprocessed episodes.

The counterpart to ``create_windows``. Instead of materializing every sliding
window, this writes each episode's period-of-interest slice once; windows are
derived at load time by ``EpisodeWindowArray`` using the same deterministic grid
``create_sliding_windows`` uses, and labelled by the same
``label_episode_windows_to_df``.

The saving is the overlap factor: at ``W=0.05 s`` / ``S=0.005 s`` the current
IEEE39 artifact stores 11,040 samples per episode for a 1,536-sample span, i.e.
7.2x. The store also drops ``W`` and ``S`` from the artifact identity, so one
store serves every window configuration.

This is **additive**: it neither reads nor modifies existing ``X_*.raw`` files.

Usage::

    python -m gridwaveforms.create_episode_store dataset=hv_testgrid_110kv
"""

from __future__ import annotations

import os
from dataclasses import asdict
from enum import Enum
from time import time
from typing import Any, Dict

import hydra
import numpy as np
import pandas as pd
from tqdm import tqdm

from gridwaveforms.config import MainConfig
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.create_windows import FEATURE_GROUP_PATTERNS
from gridwaveforms.io.registry import get_loader_for_config
from gridwaveforms.provenance import producer_block
from gridwaveforms.timebase import (
    check_sampling_frequency,
    period_of_interest_rows,
    resolve_crop_boundary,
)
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows.episode_store import (
    EpisodeStoreWriter,
    episode_store_paths,
    grid_params_from_config,
)
from gridwaveforms.windows_helper import (
    build_feature_groups,
    create_episode_labels,
    get_preprocessed_data,
)

logger = get_logger(__name__)


def _flatten_labels(episode_labels: Any) -> Dict[str, Any]:
    """``EpisodeLabels`` -> a flat, Parquet-safe mapping (enums stringified)."""
    out: Dict[str, Any] = {}
    for key, value in asdict(episode_labels).items():
        if isinstance(value, Enum):
            out[key] = str(value.value)
        else:
            out[key] = value
    return out


def _period_of_interest_slice(
    dataframe: pd.DataFrame, labels_series: pd.Series, config: MainConfig
):
    """
    The exact rows ``create_sliding_windows`` would window over.

    Uses the same ``period_of_interest_rows`` cut as that function so the derived
    windows match the materialized ones row for row.
    """
    if TIME_OUTPUT_NAME not in dataframe.columns:
        raise KeyError(
            f"Expected time column '{TIME_OUTPUT_NAME}' not found. "
            f"Columns: {list(dataframe.columns)}"
        )

    t_event_start = float(labels_series[config.dataset.event_start_column])
    poi = config.window_extraction.period_of_interest
    if poi <= 0:
        raise ValueError("period_of_interest must be greater than zero.")

    times = dataframe[TIME_OUTPUT_NAME].astype(np.float64)
    check_sampling_frequency(
        times.to_numpy(),
        config.dataset.sampling_frequency,
        sample_id=getattr(labels_series, "name", None),
    )
    rows = period_of_interest_rows(
        times.to_numpy(), t_event_start, poi, crop_boundary=resolve_crop_boundary(config)
    )
    filtered = dataframe.iloc[rows].reset_index(drop=True)

    signal = filtered.drop(columns=[TIME_OUTPUT_NAME]).to_numpy(dtype=np.float32)
    stamps = filtered[TIME_OUTPUT_NAME].to_numpy(dtype=np.float64)
    return signal, stamps


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def create_episode_store(config: MainConfig) -> None:
    start = time()
    grid = grid_params_from_config(config)

    signal_path, time_path, episodes_path = episode_store_paths(config)
    loader = get_loader_for_config(config)
    labels = loader.load_labels()

    feature_names = None
    writer = None
    n_skipped = 0

    try:
        with tqdm(desc="episodes", unit="ep") as pbar:
            for batch_dfs, batch_ids in get_preprocessed_data(
                config, config.batch_size
            ):
                for sample_id, df in zip(batch_ids, batch_dfs):
                    if df is None or df.empty:
                        n_skipped += 1
                        continue
                    try:
                        labels_row = labels.loc[sample_id]
                        if isinstance(labels_row, pd.DataFrame):
                            labels_row = labels_row.iloc[0]
                    except KeyError:
                        logger.warning("No label row for sample_id=%s.", sample_id)
                        n_skipped += 1
                        continue

                    try:
                        signal, stamps = _period_of_interest_slice(
                            df, labels_row, config
                        )
                        episode_labels = create_episode_labels(
                            label_row=labels_row, sample_id=sample_id, config=config
                        )
                    except (KeyError, ValueError):
                        logger.exception("Failed for sample_id=%s.", sample_id)
                        n_skipped += 1
                        continue

                    if signal.shape[0] == 0:
                        logger.warning(
                            "Empty period-of-interest slice for sample_id=%s.",
                            sample_id,
                        )
                        n_skipped += 1
                        continue

                    cols = [c for c in df.columns if c != TIME_OUTPUT_NAME]

                    if writer is None:
                        feature_names = cols
                    elif cols != feature_names:
                        # Same guard create_windows enforces (create_windows.py,
                        # "Feature column mismatch across episodes"). The writer
                        # only checks the feature COUNT, so a reordered set of the
                        # same 594 columns would be written with transposed
                        # channels and a .meta.json describing the wrong ones --
                        # silently mislabelled channels, no error.
                        logger.error(
                            "Inconsistent feature layout at sample_id=%s. "
                            "Expected first 5: %s, got: %s",
                            sample_id,
                            feature_names[:5],
                            cols[:5],
                        )
                        raise RuntimeError(
                            "Feature column mismatch across episodes. "
                            "Aborting episode-store creation."
                        )

                    if writer is None:
                        writer = EpisodeStoreWriter(
                            signal_path=signal_path,
                            time_path=time_path,
                            episodes_path=episodes_path,
                            feature_names=feature_names,
                            feature_groups=build_feature_groups(
                                feature_names, FEATURE_GROUP_PATTERNS
                            ),
                            extra={
                                "topology": config.dataset.topology,
                                "period_of_interest": (
                                    config.window_extraction.period_of_interest
                                ),
                                "sampling_frequency": config.dataset.sampling_frequency,
                                # informational; validate_against_config ignores it
                                "producer": producer_block(),
                                "note": (
                                    "Episode-contiguous store. Windows are derived at "
                                    "load time; window_length and step_length_seconds "
                                    "are NOT baked into this artifact."
                                ),
                            },
                        )

                    writer.add(signal, stamps, _flatten_labels(episode_labels))
                    pbar.update(1)

        if writer is None:
            raise RuntimeError("No episodes were written; check preprocessed input.")

        summary = writer.close()
    except Exception:
        if writer is not None:
            writer.abort()
        raise

    n_windows = 0
    for length in pd.read_parquet(episodes_path)["length"]:
        n_windows += len(grid.starts(int(length)))

    materialized_bytes = n_windows * grid.window_size * summary["n_features"] * 4
    store_bytes = os.path.getsize(signal_path) + os.path.getsize(time_path)

    logger.info(
        "Episode store complete in %.1f s: %d episodes (%d skipped), %d samples, F=%d.",
        time() - start,
        summary["n_episodes"],
        n_skipped,
        summary["n_samples"],
        summary["n_features"],
    )
    logger.info(
        "At W=%.3f/S=%.3f this store yields %d windows. Materialized that would be "
        "%.2f GiB; the store is %.2f GiB (%.1fx smaller).",
        grid.window_size / config.dataset.sampling_frequency,
        grid.step_length / config.dataset.sampling_frequency,
        n_windows,
        materialized_bytes / 2**30,
        store_bytes / 2**30,
        materialized_bytes / store_bytes if store_bytes else float("nan"),
    )


if __name__ == "__main__":
    create_episode_store()  # pylint: disable=no-value-for-parameter
