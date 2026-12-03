# src/gridwaveforms/windows/local_loader.py

from __future__ import annotations

import logging
from time import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from gridwaveforms.channel_layout import relay_block_cubicles
from gridwaveforms.config import MainConfig
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows.global_loader import GlobalWindowLoader
from gridwaveforms.windows.local_view import LocalViewArray
from gridwaveforms.windows_helper import generate_paths

logger = get_logger(__name__)

# The local view is returned lazily (see local_view.LocalViewArray): it exposes
# the ndarray surface the Dataset layer needs without materializing a copy.
ArrayLike = Union[np.ndarray, LocalViewArray]


def _categorize_low_cardinality(
    df: pd.DataFrame, *, force: bool = False, max_ratio: float = 0.5
) -> pd.DataFrame:
    """
    Return ``df`` with text columns converted to ``category`` where it pays off.

    Used before the local-view row expansion, which repeats every row
    ``n_locals`` times. Converting first means the repeat duplicates int32 codes
    rather than string objects.

    ``force`` skips the cardinality test, for tables already known to be small
    and low-cardinality (the sensor metadata).
    """
    out = df
    copied = False
    for col in df.columns:
        if df[col].dtype.kind not in {"O", "U", "S"} and not isinstance(
            df[col].dtype, pd.StringDtype
        ):
            continue
        if not force and df[col].nunique(dropna=False) > max_ratio * max(len(df), 1):
            continue
        if not copied:
            out = df.copy(deep=False)
            copied = True
        out[col] = df[col].astype("category")
    return out


class LocalViewWindowLoader:
    """
    Loader for precomputed, windowed data in the *local view*.

    Global view
    -----------
    X_global : np.ndarray
        Shape (N_windows, L, F), where
          - N_windows = number of global windows
          - L         = window length (time steps)
          - F         = feature dimension

        We assume F can be factorized as:
            F = n_locals * CHANNELS_PER_LOCAL
        with CHANNELS_PER_LOCAL = 6 (3U + 3I).

    Local view
    ----------
    X_local : np.ndarray
        Shape (N_windows * n_locals, L, 6). Each row corresponds to a
        specific (global_window_index, local_index, channel).

        The mapping between global and local views is:

            let R = n_locals, C = CHANNELS_PER_LOCAL

            global indices:
                gw ∈ [0, N_windows)
                li ∈ [0, R)
                ch ∈ [0, C)
                g_idx = li * C + ch  # feature index in global view

            local index:
                l_idx = gw * R + li  # row index in local view

            Then for all gw, li, ch, t:

                X_local[l_idx, t, ch] == X_global[gw, t, g_idx]

    Labels
    ------
    y_local : pd.DataFrame
        One row per (global_window_index, local_index), i.e.
        length N_windows * n_locals. Contains:
          - all original global labels
          - 'global_window_index'
          - 'local_index'
          - sensor metadata columns (e.g. sensor_name, bus_name, ...)

    This loader:
      - wraps `GlobalWindowLoader`
      - uses feature meta-data to construct a sensor_meta table
      - wraps X in a lazy local view (no copy, no value change)
      - expands labels and decorates them with sensor metadata
    """

    CHANNELS_PER_LOCAL: int = 6  # 3 currents + 3 voltages of one relay, any order

    def __init__(self, config: MainConfig) -> None:
        self._cfg = config

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def load(
        self,
        global_data: Optional[Tuple[Any, pd.DataFrame, Dict[str, Any]]] = None,
    ) -> Tuple[ArrayLike, pd.DataFrame, Dict[str, Any]]:
        """
        Load the dataset in LOCAL view (per sensor / per relay).

        Returns
        -------
        X_local : np.ndarray
            Array of shape (N_local_samples, L, C_local),
            where N_local_samples = N_windows * n_locals
            and C_local = CHANNELS_PER_LOCAL (3U + 3I).
        y_local : pd.DataFrame
            One row per (global_window_index, local_index),
            including both original labels and sensor metadata.
        loader_meta : dict
            Contains at least:
              - "feature_names": full global feature list (length F)
              - "sensor_meta": DataFrame with one row per local_index
        """
        t0 = time()
        logger.info("Loading windowed dataset in LOCAL view...")

        # 1) Global view. Injectable so the caller can supply a view backed by an
        # episode store instead of a materialized window file; the local view is
        # pure index arithmetic and does not care which it is.
        if global_data is None:
            global_data = GlobalWindowLoader(self._cfg).load()
        X_global, y_global, global_meta = global_data

        if X_global.ndim != 3:
            raise ValueError(
                "Expected X_global with 3 dims (N, L, F), "
                f"got shape={X_global.shape!r}"
            )

        n_samples, l_window, f_global = X_global.shape
        cpl = self.CHANNELS_PER_LOCAL

        # 2) Feature metadata. Prefer what the global loader already resolved --
        # for an episode store the metadata sits next to the store, not at
        # generate_paths().
        feature_names: Optional[List[str]] = (global_meta or {}).get("feature_names")
        if not feature_names:
            X_final_path, _ = generate_paths(self._cfg)
            feature_names = load_feature_metadata(X_final_path)["feature_names"]

        if len(feature_names) != f_global:
            raise ValueError(
                "Mismatch between feature dimension and feature_names length: "
                f"F={f_global}, len(feature_names)={len(feature_names)}"
            )

        if f_global % cpl != 0:
            raise ValueError(
                f"Feature dimension F={f_global} is not divisible by "
                f"channels_per_local={cpl}. Cannot derive number of locals."
            )

        # The local view takes consecutive blocks of cpl features as one sensor; check
        # from the names that each block really is one relay's 3I + 3V.
        try:
            relay_block_cubicles(feature_names)
        except ValueError as e:
            raise ValueError(f"Cannot build the local view: {e}") from e

        n_locals = f_global // cpl
        logger.info(
            "Interpreting features as %d local sensors with %d channels each (3I + 3V).",
            n_locals,
            cpl,
        )

        sensor_meta = self._build_sensor_meta_from_feature_names(
            feature_names=feature_names,
            channels_per_local=cpl,
        )

        # 3) Wrap X in the lazy local view.
        #
        # NOTE: the obvious
        #     X.reshape(N, L, R, C).transpose(0, 2, 1, 3).reshape(N * R, L, C)
        # is NOT a view. Merging axes 0 and 1 after the transpose requires
        # stride_0 == R * stride_1, i.e. L == 1, so NumPy silently falls back to
        # a full copy -- 237 GiB for IEEE39, allocated inside load(). The lazy
        # view does the same index arithmetic against the backing memmap.
        X_local = LocalViewArray(
            X_global,
            n_locals=n_locals,
            channels_per_local=cpl,
        )

        logger.info(
            "[local-view] Lazy view: shape=%s, dtype=%s, %.2f GiB backing "
            "(no copy). Read amplification per local window: %.0fx.",
            X_local.shape,
            X_local.dtype,
            X_local.nbytes / 2**30,
            X_local.read_amplification(),
        )

        # Cheap spot-check of the mapping contract. The previous version built a
        # full reference copy and diffed it, allocating ~2x the dataset on top of
        # the copy it was checking; this samples a few elements instead.
        if logger.isEnabledFor(logging.DEBUG):
            rng = np.random.default_rng(123)
            for _ in range(3):
                gw = int(rng.integers(0, n_samples))
                li = int(rng.integers(0, n_locals))
                ch = int(rng.integers(0, cpl))

                g_idx = li * cpl + ch
                l_idx = gw * n_locals + li

                g_trace = np.asarray(X_global[gw, :, g_idx])
                l_trace = X_local[l_idx, :, ch]
                trace_diff = float(np.max(np.abs(g_trace - l_trace)))

                logger.debug(
                    "[local-view] Mapping check gw=%d, li=%d, ch=%d: "
                    "g_idx=%d, l_idx=%d, max_diff=%.3e",
                    gw,
                    li,
                    ch,
                    g_idx,
                    l_idx,
                    trace_diff,
                )

        # 4) Expand labels: repeat rows for each local index & attach sensor meta
        y_local = self._expand_labels(
            y_global=y_global,
            n_locals=n_locals,
            sensor_meta=sensor_meta,
        )

        logger.info(
            "LOCAL view loaded: X_local.shape=%s, y_local.shape=%s. Time: %.2f s.",
            X_local.shape,
            y_local.shape,
            time() - t0,
        )

        loader_meta: Dict[str, Any] = {
            "feature_names": feature_names,
            "sensor_meta": sensor_meta,
        }

        return X_local, y_local, loader_meta

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _build_sensor_meta_from_feature_names(
        self,
        feature_names: List[str],
        channels_per_local: int,
    ) -> pd.DataFrame:
        """
        Build a pure-topology sensor metadata table from the feature names.

        Assumptions (consistent with the meta JSON for IEEE39 etc.):
          - Features are ordered per local sensor:
                [sensor0_ch0, ..., sensor0_ch5,
                 sensor1_ch0, ..., sensor1_ch5, ...]
          - Each sensor has `channels_per_local` channels.
          - A feature name follows the pattern (example):

              'Bus_01_Line_01_02_Isec_L1_A'
              'Bus_01_Line_01_02_Usec_L1_V'
              ...

            We interpret:
              - bus_name              ~ 'Bus_01'
              - component_category    ~ 'Line' / 'Transformer' / 'Load' / 'Other'
              - component_identifier  ~ '01_02', '02_30', etc.
              - sensor_name           ~ everything up to the last 3 suffixes
                                        (Isec/Usec, phase, unit)

        The returned DataFrame has one row per local_index (sensor), with columns:
          ['local_index', 'sensor_name', 'bus_name',
           'component_category', 'component_id']
        """

        if len(feature_names) % channels_per_local != 0:
            raise ValueError(
                "Number of feature names is not divisible by channels_per_local: "
                f"len(feature_names)={len(feature_names)}, "
                f"channels_per_local={channels_per_local}"
            )

        n_locals = len(feature_names) // channels_per_local

        records: List[Dict[str, Any]] = []
        for local_index in range(n_locals):
            # Take the *first* channel of this local sensor as representative
            base_idx = local_index * channels_per_local
            fname = feature_names[base_idx]

            parts = fname.split("_")

            # defensive defaults
            bus_name = None
            component_category = None
            component_id = None

            # Example pattern: Bus_01_Line_01_02_Isec_L1_A
            # Last 3 entries: Isec/Usec, Lx, A/V
            if len(parts) >= 5:
                # bus_X
                if parts[0].lower() == "bus":
                    bus_name = f"{parts[0]}_{parts[1]}"

                # component category: Line / Transformer / Load / Other
                component_category = parts[2]

                # everything between component_category and (Isec/Usec, phase, unit)
                # becomes component_id
                if len(parts) > 5:
                    component_id = "_".join(parts[3:-3])

            # sensor_name: everything except last three tokens (Isec/Usec, phase, unit)
            if len(parts) > 3:
                sensor_name = "_".join(parts[:-3])
            else:
                sensor_name = fname  # fallback, should not really happen

            records.append(
                {
                    "local_index": local_index,
                    "sensor_name": sensor_name,
                    "bus_name": bus_name,
                    "component_category": component_category,
                    "component_id": component_id,
                }
            )

        sensor_meta = pd.DataFrame.from_records(records)
        logger.debug("Constructed sensor_meta with shape %s", sensor_meta.shape)
        return sensor_meta

    def _expand_labels(
        self,
        y_global: pd.DataFrame,
        n_locals: int,
        sensor_meta: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Protection-agnostic expansion of global window labels
        to per-(window, local_index) labels.
        """

        N = len(y_global)
        if N == 0:
            raise ValueError(
                "Global labels DataFrame is empty; cannot expand to local view."
            )

        if "local_index" not in sensor_meta.columns:
            raise ValueError(
                "sensor_meta must contain a 'local_index' column for merging."
            )

        # Expansion is N x R rows: 1.4M for TestGrid110kV, 22.1M for IEEE39.
        # Repeating string columns that many times dominates the memory, so
        # low-cardinality text is folded to categorical first -- 4 bytes/row of
        # codes instead of a per-row object. Values and comparisons are
        # unchanged; only the dtype differs.
        y_local = _categorize_low_cardinality(y_global).loc[
            y_global.index.repeat(n_locals)
        ].copy()

        window_indices = np.repeat(np.arange(N), n_locals)
        local_indices = np.tile(np.arange(n_locals), N)

        y_local["global_window_index"] = window_indices
        y_local["local_index"] = local_indices

        # Attach sensor metadata (pure topology). Its text columns have exactly
        # n_locals distinct values, so they categorize essentially for free.
        y_local = y_local.merge(
            _categorize_low_cardinality(sensor_meta, force=True),
            on="local_index",
            how="left",
        )

        # No protection logic here: just topology + labels
        return y_local
