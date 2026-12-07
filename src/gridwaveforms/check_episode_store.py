# src/gridwaveforms/check_episode_store.py
"""
Validate an episode store against an already-produced windowed artifact.

The episode store's entire claim is that it is a *cheaper encoding of the same
dataset*, not a different one. This asserts that directly: derive the windows
and labels from the store and compare them, element for element, against the
materialized ``X_*.raw`` / ``y_*.parquet`` produced by ``create_windows``.

Checks
------
1. window count
2. signal bytes -- every derived window equals the materialized one
3. window start times
4. label columns -- ``status`` and the ``y_*`` targets, row for row

Exits non-zero on any violation, so it can gate a job.

Usage::

    EPISODE_STORE_DIR=/tmp/store MATERIALIZED_DIR=/path/to/windows/TestGrid110kV \
        python -m gridwaveforms.check_episode_store dataset=hv_testgrid_110kv \
            window_extraction.window_length=0.05
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import hydra
import numpy as np
import pandas as pd

from gridwaveforms.config import MainConfig
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.windows.episode_store import (
    EpisodeStore,
    EpisodeWindowArray,
    derive_window_labels,
    episode_store_paths,
    grid_params_from_config,
)
from gridwaveforms.windows_helper import generate_paths, label_margin_s, open_raw_memmap

logger = get_logger(__name__)

# Compared row for row. Deliberately the label columns downstream training
# actually consumes, rather than bookkeeping columns like window_idx.
#
# These must be real WindowLabels fields (schemas/events.py). "y_det" was in
# this tuple and is NOT a field -- it silently matched nothing, which is exactly
# how a vacuous PASS hides. At least one must actually be compared; see the
# guard at the end of main().
LABEL_COLUMNS = ("status", "y_fault_present", "y_event_present")


def _redirect(path: str, override_dir: Optional[str]) -> str:
    return (
        os.path.join(override_dir, os.path.basename(path)) if override_dir else path
    )


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig) -> None:
    store_dir = os.environ.get("EPISODE_STORE_DIR") or None
    mat_dir = os.environ.get("MATERIALIZED_DIR") or None
    max_windows = int(os.environ.get("CHECK_MAX_WINDOWS", "0"))  # 0 = all

    grid = grid_params_from_config(config)
    sig_p, time_p, ep_p = (
        _redirect(p, store_dir) for p in episode_store_paths(config)
    )
    x_path, y_path = (_redirect(p, mat_dir) for p in generate_paths(config))

    print("=== check_episode_store ===")
    print(f"  store        : {sig_p}")
    print(f"  materialized : {x_path}")

    store = EpisodeStore(sig_p, time_p, ep_p)
    derived = EpisodeWindowArray(store, grid)

    y_mat = pd.read_parquet(y_path)
    meta = load_feature_metadata(x_path)
    _, l_mat, f_mat = (int(v) for v in meta["shape"])
    X_mat = open_raw_memmap(x_path, N=len(y_mat), L=l_mat)

    violations: List[str] = []

    # --- 1. counts ---
    print()
    print(f"  derived windows     : {len(derived)}")
    print(f"  materialized windows: {len(y_mat)}")
    if len(derived) != len(y_mat):
        violations.append(
            f"window count differs: derived {len(derived)} vs materialized {len(y_mat)}"
        )
    if derived.shape[1:] != (l_mat, f_mat):
        violations.append(
            f"window shape differs: derived {derived.shape[1:]} vs "
            f"materialized {(l_mat, f_mat)}"
        )

    n_check = min(len(derived), len(y_mat))
    if max_windows:
        n_check = min(n_check, max_windows)

    # --- 2. signal bytes ---
    if not violations:
        print(f"  comparing {n_check} windows byte for byte...")
        mismatched = 0
        first_bad = None
        for i in range(n_check):
            if not np.array_equal(derived[i], np.asarray(X_mat[i])):
                mismatched += 1
                if first_bad is None:
                    first_bad = i
        if mismatched:
            violations.append(
                f"{mismatched}/{n_check} windows differ (first at index {first_bad})"
            )
        else:
            print(f"  signal: all {n_check} windows identical")

    # --- 3. start times ---
    index = store.window_index(grid)
    if "window_start_time" in y_mat.columns and not violations:
        derived_t = index["window_start_time"].to_numpy()[:n_check]
        mat_t = y_mat["window_start_time"].to_numpy()[:n_check]

        # Compare at the precision the artifact actually stores. _optimize_labels_df
        # runs pd.to_numeric(downcast="float"), so window_start_time lands in the
        # parquet as float32 -- about 60 ns of resolution at t ~ 1 s. The store keeps
        # the original float64, so a raw comparison reports that rounding as a
        # difference when it is the materialized side that lost precision. Casting
        # down and requiring exact equality is the strict check, not a loosened one.
        stored_dtype = y_mat["window_start_time"].to_numpy().dtype
        if not np.array_equal(derived_t.astype(stored_dtype), mat_t):
            worst = float(np.max(np.abs(derived_t.astype(stored_dtype) - mat_t)))
            violations.append(
                f"window start times differ at stored precision ({stored_dtype}): "
                f"max abs diff {worst:.3e}"
            )
        else:
            print(
                f"  window start times: identical at stored precision ({stored_dtype})"
            )
            residual = float(np.max(np.abs(derived_t - mat_t.astype(np.float64))))
            if residual:
                print(
                    f"    (store keeps float64; materialized parquet is {stored_dtype}, "
                    f"residual {residual:.3e} s -- label margin "
                    f"{label_margin_s(config.dataset.sampling_frequency):.3e} s)"
                )

    # --- 4. labels ---
    y_derived = derive_window_labels(store, grid, config)
    print(f"  derived label rows  : {len(y_derived)}")
    if len(y_derived) != len(y_mat):
        violations.append(
            f"derived label rows {len(y_derived)} != materialized {len(y_mat)}"
        )

    compared: List[str] = []
    for col in LABEL_COLUMNS:
        if col not in y_mat.columns or col not in y_derived.columns:
            continue
        a = y_derived[col].to_numpy()[:n_check]
        b = y_mat[col].to_numpy()[:n_check]
        # One row-wise mask for both the verdict and the count: numeric columns compare
        # as numbers (a float32 '1.0' equals an int '1'), everything else as text.
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            differs = ~np.isclose(
                a.astype(float), b.astype(float), rtol=0, atol=0, equal_nan=True
            )
        else:
            differs = a.astype(str) != b.astype(str)
        n_diff = int(np.count_nonzero(differs))
        if n_diff == 0:
            compared.append(col)
            print(f"  label {col!r}: identical")
        else:
            violations.append(f"label column {col!r} differs in {n_diff}/{n_check} rows")

    # A checker that compares nothing must not report success.
    if not compared and not violations:
        violations.append(
            "no label column was compared -- expected at least one of "
            f"{LABEL_COLUMNS}; derived columns: {sorted(y_derived.columns)[:12]}"
        )

    print()
    if violations:
        print("VIOLATIONS:")
        for v in violations:
            print(f"  - {v}")
        sys.exit(1)

    store_bytes = os.path.getsize(sig_p) + os.path.getsize(time_p)
    mat_bytes = os.path.getsize(x_path)
    print("PASS: episode store reproduces the materialized artifact exactly.")
    print(
        f"  store {store_bytes / 2**30:.2f} GiB vs materialized "
        f"{mat_bytes / 2**30:.2f} GiB "
        f"({mat_bytes / store_bytes:.1f}x smaller)"
    )


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
