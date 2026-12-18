"""Conformance validation of a windowed dataset against the gridwaveforms contract.

Validates a windows directory (``X_*.raw`` + ``.manifest.json`` + ``.meta.json`` +
``y_*.parquet``) against the **Core** contract defined in ``contract/`` (``SPEC.md`` +
``manifest.schema.json`` + ``meta.schema.json`` + ``contract.json``). The check is
dataset-agnostic: it never assumes a channel order or a feature-name grammar — it reads the
structured ``channels`` descriptor from ``meta.json`` (SPEC §4).

Used by :mod:`gridwaveforms.check_windows` so every build is conformance-gated, and by the
contract SoT-sync test. Returns a list of human-readable violation strings (empty == conform);
callers decide whether to warn or raise.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from gridwaveforms.io.feature_meta import profile_name_descriptors

# --- locate the committed contract artifacts (package-internal preferred, repo-root fallback) ---


@lru_cache(maxsize=1)
def contract_dir() -> Path:
    """Directory holding SPEC.md + the JSON artifacts.

    Prefers the packaged ``gridwaveforms/contract`` (works from an installed wheel via the source
    tree); falls back to the repo-root ``contract/`` used during development.
    """
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "contract",  # src/gridwaveforms/contract  (packaged)
        here.parents[2] / "contract",  # <repo root>/contract   (dev / editable)
    ]
    for c in candidates:
        if (c / "contract.json").is_file():
            return c
    raise FileNotFoundError(
        "contract artifacts not found; looked in: " + ", ".join(str(c) for c in candidates)
    )


@lru_cache(maxsize=1)
def load_contract() -> dict[str, Any]:
    """Parsed ``contract.json`` (label primitives, event vocab, geometry rule, profiles)."""
    return json.loads((contract_dir() / "contract.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def contract_version() -> str:
    return (contract_dir() / "CONTRACT_VERSION").read_text(encoding="utf-8").strip()


def _load_schema(name: str) -> dict[str, Any]:
    return json.loads((contract_dir() / name).read_text(encoding="utf-8"))


# --- file discovery (mirrors the consumer's convention; no config object required) ---


def sidecars_for(x_path: str | Path) -> dict[str, Path]:
    """Sidecar paths (manifest/meta/y) for a given ``X_*.raw`` file."""
    x = Path(x_path)
    stem = x.name[len("X_"):].removesuffix(".raw")
    return {
        "x": x,
        "manifest": x.with_suffix(x.suffix + ".manifest.json"),
        "meta": x.with_suffix(x.suffix + ".meta.json"),
        "y": x.parent / f"y_{stem}.parquet",
    }


def find_window_files(directory: str | Path) -> dict[str, Path]:
    """Locate the single X/manifest/meta/y quartet in a windows directory.

    Raises if the directory does not contain exactly one ``X_*.raw`` (a dir may hold several
    windowings, e.g. W0.02 and W0.05 — use :func:`validate_window_set` per X in that case).
    ``*_local.raw`` (per-relay sets written by ``create_local_windows``) are not window sets
    and are ignored.
    """
    directory = Path(directory)
    xs = sorted(
        p
        for p in directory.glob("X_*.raw")
        if p.suffix == ".raw" and not p.name.endswith("_local.raw")
    )
    if len(xs) != 1:
        raise FileNotFoundError(
            f"expected exactly one X_*.raw in {directory}, found {[p.name for p in xs]}"
        )
    return sidecars_for(xs[0])


# --- validation ---


def _event_type_vocab(contract: dict) -> set[str]:
    v = contract["event_vocab"]
    return set(v["event_type_fault"]) | set(v["event_type_switching"]) | set(v["event_type_fallback"])


def validate_windows_dir(
    directory: str | Path,
    *,
    check_y: bool = True,
    contract: dict[str, Any] | None = None,
) -> list[str]:
    """Validate the single window set in ``directory`` (convenience for fixture dirs)."""
    try:
        files = find_window_files(directory)
    except FileNotFoundError as e:
        return [str(e)]
    return validate_window_set(files["x"], check_y=check_y, contract=contract)


def validate_window_set(
    x_path: str | Path,
    *,
    check_y: bool = True,
    contract: dict[str, Any] | None = None,
) -> list[str]:
    """Validate one window set (given its ``X_*.raw`` path) against the Core contract.

    Returns a list of violation messages; empty means conformant. ``check_y=False`` skips the
    (heavier) ``y.parquet`` inspection so schema/geometry/descriptor checks stay cheap.
    """
    from jsonschema import Draft202012Validator

    contract = contract or load_contract()
    problems: list[str] = []
    files = sidecars_for(x_path)

    if not files["x"].is_file():
        problems.append(f"[C-FS-2] missing waveform file: {files['x'].name}")
    for key in ("manifest", "meta", "y"):
        if not files[key].is_file():
            problems.append(f"[C-FS-2] missing companion file: {files[key].name}")
    if problems:
        return problems

    manifest = json.loads(files["manifest"].read_text(encoding="utf-8"))
    meta = json.loads(files["meta"].read_text(encoding="utf-8"))

    # 1) JSON-Schema validation of the two sidecars.
    for label, doc, schema_name in (
        ("manifest", manifest, "manifest.schema.json"),
        ("meta", meta, "meta.schema.json"),
    ):
        for err in Draft202012Validator(_load_schema(schema_name)).iter_errors(doc):
            loc = "/".join(str(p) for p in err.absolute_path) or "<root>"
            problems.append(f"[schema:{label}] {loc}: {err.message}")

    # 2) status
    if manifest.get("status") != "complete":
        problems.append(f"[C-MAN-1] status is {manifest.get('status')!r}, expected 'complete'")

    fp = manifest.get("config_fingerprint", {})
    feature_names = meta.get("feature_names", [])
    shape = manifest.get("shape", {})
    n, length, f = shape.get("n"), shape.get("l"), shape.get("f")
    if "timing" in meta or "timing" in fp:
        from gridwaveforms.io.window_timing import read_partition_timing

        try:
            read_partition_timing(meta, manifest, length)
        except ValueError as exc:
            problems.append(f"[C-META-4] {exc}")

    # 3) geometry: l == round(W * fs)  (only if fs recorded)
    W = fp.get("window_length")
    fs = fp.get("sampling_frequency")
    if W and fs and length is not None:
        expected_l = round(float(W) * float(fs))
        if expected_l != length:
            problems.append(
                f"[C-X-2] l={length} != round(W*fs)=round({W}*{fs})={expected_l}"
            )

    # 3b) C-X-1: meta.json and X.raw must agree with the manifest shape
    meta_shape = meta.get("shape")
    if meta_shape is not None and None not in (n, length, f) and list(meta_shape) != [n, length, f]:
        problems.append(f"[C-X-1] meta.shape={list(meta_shape)} != manifest shape [n, l, f]={[n, length, f]}")
    x_file = files["x"]
    if None not in (n, length, f):
        expected_bytes = int(n) * int(length) * int(f) * 4  # float32
        actual_bytes = x_file.stat().st_size
        if actual_bytes != expected_bytes:
            problems.append(
                f"[C-X-1] {x_file.name} has {actual_bytes} bytes, expected n*l*f*4={expected_bytes}"
            )

    # 4) feature_names length + cubicle multiplicity
    if f is not None and len(feature_names) != f:
        problems.append(f"[C-META-1] len(feature_names)={len(feature_names)} != shape.f={f}")
    per_cub = int(contract["geometry"]["channels_per_cubicle"])
    if feature_names and len(feature_names) % per_cub != 0:
        problems.append(
            f"[C-X-3] feature count {len(feature_names)} not a multiple of {per_cub}"
        )

    # 5) feature_hash == sha256(newline-join(feature_names))
    if feature_names and manifest.get("feature_hash"):
        h = hashlib.sha256()
        for name in feature_names:
            h.update(name.encode("utf-8"))
            h.update(b"\n")
        if h.hexdigest() != manifest["feature_hash"]:
            problems.append("[C-MAN-3] feature_hash does not match sha256 of feature_names")

    # 6) structured channels descriptor (SPEC §4) — the primary machine interface.
    channels = meta.get("channels")
    if channels is None:
        problems.append("[C-META-2] meta.json is missing the required 'channels' descriptor")
    else:
        problems.extend(_check_channels(channels, feature_names, per_cub))
        problems.extend(_check_profile_names(channels, feature_names, fp, contract))

    # 7) y.parquet primitives
    if check_y and files["y"].is_file():
        problems.extend(_check_y(files["y"], n, contract))
        timing = meta.get("timing")
        if isinstance(timing, dict) and timing.get("mode") == "onset_anchored":
            problems.extend(_check_onset_labels(files["y"]))

    return problems


def _check_channels(channels: list[dict], feature_names: list[str], per_cub: int) -> list[str]:
    out: list[str] = []
    if feature_names and len(channels) != len(feature_names):
        out.append(
            f"[C-META-2] len(channels)={len(channels)} != len(feature_names)={len(feature_names)}"
        )
    q_ok = {"I", "V", "I0", "V0"}
    p_ok = {"L1", "L2", "L3", "L0"}
    for i, ch in enumerate(channels):
        if ch.get("index") != i:
            out.append(f"[C-META-2] channels[{i}].index={ch.get('index')} not index-aligned")
        if ch.get("quantity") not in q_ok:
            out.append(f"[C-META-2] channels[{i}].quantity={ch.get('quantity')!r} not in {sorted(q_ok)}")
        if ch.get("phase") not in p_ok:
            out.append(f"[C-META-2] channels[{i}].phase={ch.get('phase')!r} not in {sorted(p_ok)}")
    # contiguity: each block of per_cub channels shares one cubicle key
    for start in range(0, (len(channels) // per_cub) * per_cub, per_cub):
        block = channels[start : start + per_cub]
        keys = {ch.get("cubicle") for ch in block}
        if len(keys) != 1:
            out.append(f"[C-X-3] channels[{start}:{start+per_cub}] span multiple cubicles: {keys}")
        # SPEC C-X-3: a cubicle is 3 phase currents + 3 phase voltages (order is free)
        if per_cub == len(_CUBICLE_QUANTITIES):
            found = sorted((str(ch.get("quantity")), str(ch.get("phase"))) for ch in block)
            if found != _CUBICLE_QUANTITIES:
                out.append(
                    f"[C-X-3] channels[{start}:{start+per_cub}] are {found}, expected currents "
                    "and voltages L1-L3 (3 I + 3 V)"
                )
    return out


# One cubicle per SPEC C-X-3: the three phase currents and the three phase voltages.
_CUBICLE_QUANTITIES = sorted((q, f"L{p}") for q in ("I", "V") for p in (1, 2, 3))
_MAX_REPORTED = 5


def _check_profile_names(
    channels: list[dict], feature_names: list[str], fingerprint: dict, contract: dict
) -> list[str]:
    """Cross-check the two bundled profile grammars. Core display names are free text."""
    if not feature_names or len(channels) != len(feature_names):
        return []  # length mismatch is reported separately
    try:
        derived = profile_name_descriptors(feature_names, fingerprint, contract)
    except ValueError as exc:
        return [f"[C-META-2] feature_names cannot be parsed into channels: {exc}"]
    if derived is None:
        return []

    mismatches = [
        f"channels[{i}].{key}={ch.get(key)!r} but feature '{feature_names[i]}' is {ref[key]!r}"
        for i, (ch, ref) in enumerate(zip(channels, derived))
        for key in ("quantity", "phase", "cubicle")
        if ch.get(key) != ref[key]
    ]
    out = [f"[C-META-2] {m}" for m in mismatches[:_MAX_REPORTED]]
    if len(mismatches) > _MAX_REPORTED:
        out.append(
            f"[C-META-2] ... and {len(mismatches) - _MAX_REPORTED} more descriptor/name mismatches"
        )
    return out


def _check_y(y_path: Path, n: int | None, contract: dict) -> list[str]:
    from gridwaveforms.io.local_parquet import read_local_parquet

    out: list[str] = []
    cols = contract["y_columns"]
    required = [c["name"] for c in cols["required"]]
    try:
        import pyarrow.parquet as pq

        present = set(pq.read_schema(y_path).names)
    except Exception:  # pragma: no cover - fallback
        present = set(read_local_parquet(y_path).columns)
    missing = [c for c in required if c not in present]
    if missing:
        out.append(f"[C-Y-1] y.parquet missing required columns: {missing}")

    # value/nullability + vocab checks read only the needed columns.
    flag_cols = [c["name"] for c in cols["required"] if c.get("logical") == "int8"]
    need = [c for c in (flag_cols + ["event_type", "event_family"]) if c in present]
    if need:
        df = read_local_parquet(y_path, columns=need)
        if n is not None and len(df) != n:
            out.append(f"[C-Y-1] y rows={len(df)} != shape.n={n}")
        for c in flag_cols:
            if c in df.columns:
                if df[c].isna().any():
                    out.append(f"[C-Y-3] flag column {c!r} contains nulls (must be 0/1)")
                bad = set(df[c].dropna().unique()) - {0, 1}
                if bad:
                    out.append(f"[C-Y-3] flag column {c!r} has non-binary values {bad}")
        if "event_type" in df.columns:
            vocab = _event_type_vocab(contract)
            unknown = set(map(str, df["event_type"].dropna().unique())) - vocab
            if unknown:
                out.append(f"[C-Y-2] event_type values outside vocab: {sorted(unknown)}")
        if "event_family" in df.columns:
            fam_ok = set(contract["event_vocab"]["event_family"])
            unknown = set(map(str, df["event_family"].dropna().unique())) - fam_ok
            if unknown:
                out.append(f"[C-Y-2] event_family values outside vocab: {sorted(unknown)}")
    return out


def _check_onset_labels(y_path: Path) -> list[str]:
    """Check fields that are required only for onset-anchored partitions."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    from gridwaveforms.io.local_parquet import read_local_parquet

    columns = [
        "sample_id", "window_idx", "window_start_sample",
        "annotated_onset_time", "window_start_time",
    ]
    missing = set(columns) - set(pq.read_schema(y_path).names)
    if missing:
        return [f"[C-Y-4] onset labels missing required columns: {sorted(missing)}"]

    labels = read_local_parquet(y_path, columns=columns)
    problems = []
    ids = labels["sample_id"]
    indices = labels["window_idx"]
    if ids.isna().any() or ids.duplicated().any() or indices.isna().any() or not indices.eq(0).all():
        problems.append("[C-Y-4] onset labels require one row per sample_id with window_idx=0")

    samples = labels["window_start_sample"]
    if not pd.api.types.is_integer_dtype(samples) or samples.isna().any() or samples.lt(0).any():
        problems.append("[C-Y-4] window_start_sample must be a nonnegative integer")

    onset = labels["annotated_onset_time"]
    start = labels["window_start_time"]
    if any(
        not pd.api.types.is_float_dtype(times)
        or not np.isfinite(times.to_numpy(dtype=np.float64, na_value=np.nan)).all()
        for times in (onset, start)
    ):
        problems.append("[C-Y-4] onset and window start times must be finite floats")
    elif start.lt(onset).any():
        problems.append("[C-Y-4] window_start_time precedes annotated_onset_time")

    return problems
