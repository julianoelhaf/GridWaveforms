"""Produced-data validator for the multi_grid double-ended **line view**.

Complements :mod:`gridwaveforms.check_windows` (generic Core-contract checks) with the line-view
invariants that live in the labels and channel layout — the things that are specific to the
12-channel double-ended line view and are *not* covered by the dataset-agnostic contract:

  * feature layout is exactly the generic 12-channel layout (2 cubicles: EndA/EndB);
  * the identity columns exist and are populated: ``graph_id``, ``grid_graph``, ``result_id``,
    ``line_id``, ``bus_a``, ``bus_b``, ``is_target_line``;
  * geometry of the identity: ``bus_a <= bus_b`` and ``line_id == f"{bus_a}-{bus_b}-{circuit}"``;
  * ``sample_id // LINE_STRIDE == result_id`` (the episode-id encoding);
  * identity columns are **episode-constant** (one value per ``sample_id``);
  * **per-line fault localization**: rows with ``is_target_line == 0`` have
    ``y_fault_present == 0`` (and ``y_event_present == 0``) — only the event's target line
    carries the fault.

CLI (exits non-zero on any violation)::

    python -m gridwaveforms.check_line_windows <windows_dir | X_*.raw> [more ...]

It runs the generic contract check first (``validate_window_set(check_y=True)``) so one command
fully validates a produced line-view partition.
"""
from __future__ import annotations

import glob
import os
import sys
from typing import List

import numpy as np
import pandas as pd

from gridwaveforms.contract_check import validate_window_set
from gridwaveforms.create_line_windows import LINE_STRIDE
from gridwaveforms.io.feature_meta import load_feature_metadata
from gridwaveforms.preprocessing_sim_data_multigrid import GENERIC_LINE_CHANNELS

_REQUIRED_ID_COLS = [
    "graph_id", "grid_graph", "result_id", "line_id", "bus_a", "bus_b", "is_target_line",
]


def _sibling_y(x_path: str) -> str:
    name = os.path.basename(x_path)
    stem = name[len("X_"):].removesuffix(".raw") if name.startswith("X_") else name
    return os.path.join(os.path.dirname(x_path), f"y_{stem}.parquet")


def check_line_window_set(x_path: str) -> List[str]:
    """Validate one produced line-view window set (its ``X_*.raw`` path). Empty == valid."""
    problems: List[str] = []

    # 0) Generic Core-contract conformance (schema/geometry/channels/y primitives/vocab).
    problems += [f"[contract] {v}" for v in validate_window_set(x_path, check_y=True)]

    # 1) Channel layout must be the generic 12-channel double-ended line layout.
    try:
        meta = load_feature_metadata(x_path)
    except FileNotFoundError as e:
        return problems + [f"[line-meta] {e}"]
    feats = list(meta.get("feature_names", []))
    if feats != list(GENERIC_LINE_CHANNELS):
        problems.append(
            f"[line-feats] feature_names is not the generic 12-channel layout; got {feats}"
        )

    y_path = _sibling_y(x_path)
    if not os.path.isfile(y_path):
        return problems + [f"[line-y] missing labels parquet: {y_path}"]
    y = pd.read_parquet(y_path)

    missing = [c for c in _REQUIRED_ID_COLS if c not in y.columns]
    if missing:
        return problems + [f"[line-y] missing identity columns: {missing}"]

    # 2) graph_id populated + is_target_line binary.
    if y["graph_id"].isna().any():
        problems.append("[line-graph] graph_id contains nulls")
    bad_t = set(pd.unique(y["is_target_line"])) - {0, 1}
    if bad_t:
        problems.append(f"[line-target] is_target_line has non-binary values: {sorted(bad_t)}")

    # 3) line_id / bus geometry.
    ba = y["bus_a"].astype("int64")
    bb = y["bus_b"].astype("int64")
    if (ba > bb).any():
        problems.append(f"[line-bus] {int((ba > bb).sum())} rows have bus_a > bus_b")
    parts = y["line_id"].astype(str).str.split("-", expand=True)
    if parts.shape[1] < 3:
        problems.append("[line-id] line_id not in '<a>-<b>-<circuit>' form")
    else:
        try:
            mism = (parts[0].astype("int64") != ba) | (parts[1].astype("int64") != bb)
            if mism.any():
                problems.append(
                    f"[line-id] {int(mism.sum())} rows where line_id != f'{{bus_a}}-{{bus_b}}-*'"
                )
        except ValueError:
            problems.append("[line-id] non-integer bus fields in line_id")

    # 4) sample_id encodes result_id: sample_id // LINE_STRIDE == result_id.
    enc = (y["sample_id"].astype("int64") // LINE_STRIDE)
    if (enc != y["result_id"].astype("int64")).any():
        n = int((enc != y["result_id"].astype("int64")).sum())
        problems.append(f"[line-episode] {n} rows where sample_id//{LINE_STRIDE} != result_id")

    # 5) Identity columns are episode-constant (one value per sample_id).
    g = y.groupby("sample_id")
    for col in ["graph_id", "line_id", "bus_a", "bus_b", "result_id", "is_target_line"]:
        if (g[col].nunique(dropna=False) > 1).any():
            n = int((g[col].nunique(dropna=False) > 1).sum())
            problems.append(f"[line-episode] {col} varies within {n} sample_id episode(s)")

    # 6) Per-line fault localization: non-target lines must be clean.
    non = y[y["is_target_line"] == 0]
    n_fp = int((non["y_fault_present"] != 0).sum())
    if n_fp:
        problems.append(f"[line-loc] {n_fp} non-target-line windows have y_fault_present != 0")
    if "y_event_present" in non.columns:
        n_ep = int((non["y_event_present"] != 0).sum())
        if n_ep:
            problems.append(f"[line-loc] {n_ep} non-target-line windows have y_event_present != 0")

    return problems


def _summary(x_path: str) -> str:
    try:
        y = pd.read_parquet(_sibling_y(x_path))
    except Exception:
        return ""
    n_graphs = y["graph_id"].nunique() if "graph_id" in y else "?"
    n_ep = y["sample_id"].nunique() if "sample_id" in y else "?"
    n_tgt_ep = (
        y.loc[y.get("is_target_line", 0) == 1, "sample_id"].nunique()
        if "is_target_line" in y else "?"
    )
    fp = int(y["y_fault_present"].sum()) if "y_fault_present" in y else "?"
    return (f"rows={len(y)} graphs={n_graphs} episodes={n_ep} "
            f"target_episodes={n_tgt_ep} fault_windows={fp}")


def _discover(paths: List[str]) -> List[str]:
    xs: List[str] = []
    for p in paths:
        if p.endswith(".raw"):
            xs.append(p)
        elif os.path.isdir(p):
            found = glob.glob(os.path.join(p, "X_*.raw"))
            found += glob.glob(os.path.join(p, "*", "X_*.raw"))
            # *_local.raw are per-relay sets from create_local_windows, not window sets.
            xs += [x for x in found if not x.endswith("_local.raw")]
    return sorted(set(xs))


def _main(argv: List[str]) -> int:
    if not argv:
        print("usage: python -m gridwaveforms.check_line_windows <windows_dir|X_*.raw> [...]",
              file=sys.stderr)
        return 2
    xs = _discover(argv)
    if not xs:
        print(f"ERROR: no X_*.raw found under: {argv}", file=sys.stderr)
        return 2

    total = 0
    for x in xs:
        probs = check_line_window_set(x)
        name = os.path.basename(x)
        if probs:
            print(f"[FAIL] {name}: {len(probs)} violation(s)  ({_summary(x)})")
            for p in probs:
                print(f"    - {p}")
        else:
            print(f"[OK]   {name}  ({_summary(x)})")
        total += len(probs)

    print(f"\n{len(xs)} line-view set(s) checked, {total} violation(s).")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
