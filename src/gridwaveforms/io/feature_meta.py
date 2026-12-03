# src/gridwaveforms/io/feature_meta.py
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Any

# --- structured channel descriptor (contract SPEC §4, C-META-2) ------------------------------
# The descriptor is the *primary machine interface* for channel selection (observability views,
# sparse masking, relay ablation) so consumers never assume channel order or re-parse names.
# It is dataset-agnostic: it tolerates the different feature-name grammars in the wild
# (EvEMTBench 'Isec/Usec' + id '1-2A'; PROTECT-90 'cur/vol' + id '01_02A') and normalizes the
# physical quantity to I/V/I0/V0.

_CHAN_SUFFIX = re.compile(
    r"^(?P<cubicle>.+)_(?P<qty>Isec|Usec|cur|vol|I0|U0|V0)_(?P<phase>L[0-3])_(?P<unit>[AV])$"
)
_CHAN_CUBICLE = re.compile(
    r"^Bus_(?P<bus>[^_]+)_(?P<type>Line|Transformer|Load|ExtGrid|Ibr|IBR|Wind|CapBank|Generator)_(?P<id>.+)$"
)
_QUANTITY_NORM = {
    "Isec": "I", "cur": "I", "I": "I",
    "Usec": "V", "vol": "V", "V": "V",
    "I0": "I0", "U0": "V0", "V0": "V0",
}
_ETYPE_NORM = {"IBR": "Ibr"}


def build_channels_descriptor(feature_names: Iterable[str]) -> list[dict[str, Any]]:
    """Derive the structured per-channel descriptor from ``feature_names``.

    Each entry carries ``index``, ``cubicle`` (stable key shared by a cubicle's channels),
    ``bus``, ``element_type``, ``element_id``, ``quantity`` (normalized I/V/I0/V0), ``phase``,
    ``unit``. Raises :class:`ValueError` if a name does not match the ``<qty>_<phase>_<unit>``
    grammar the contract requires (C-META-1/2).
    """
    channels: list[dict[str, Any]] = []
    for i, name in enumerate(feature_names):
        m = _CHAN_SUFFIX.match(name)
        if m is None:
            raise ValueError(
                f"feature name {name!r} does not match the contract grammar "
                "'<cubicle>_<qty>_<phase>_<unit>' (qty in Isec/Usec/cur/vol/I0/U0/V0)"
            )
        cubicle = m.group("cubicle")
        entry: dict[str, Any] = {
            "index": i,
            "cubicle": cubicle,
            "bus": None,
            "element_type": None,
            "element_id": None,
            "quantity": _QUANTITY_NORM[m.group("qty")],
            "phase": m.group("phase"),
            "unit": m.group("unit"),
        }
        cm = _CHAN_CUBICLE.match(cubicle)
        if cm is not None:
            etype = cm.group("type")
            entry["bus"] = cm.group("bus")
            entry["element_type"] = _ETYPE_NORM.get(etype, etype)
            entry["element_id"] = cm.group("id")
        channels.append(entry)
    return channels


BUNDLED_CHANNEL_PROFILES = ("PROTECT-90", "EvEMTBench-v0.2")


def profile_name_descriptors(
    feature_names: Iterable[str], fingerprint: Mapping[str, Any], contract: Mapping[str, Any]
) -> list[dict[str, Any]] | None:
    """Resolve a named profile's grammar, including pre-profile historical manifests.

    Core and external profiles do not constrain display names. A missing profile is
    inferred only when both the topology and the entire name list are recognizable.
    Explicit bundled profiles must parse successfully.
    """
    profile = fingerprint.get("profile")
    if profile is None:
        topology = fingerprint.get("topology")
        rules = contract.get("profiles", {})
        if not topology or not any(
            topology == rules.get(name, {}).get("topology")
            or topology in rules.get(name, {}).get("topologies", ())
            for name in BUNDLED_CHANNEL_PROFILES
        ):
            return None
    elif profile not in BUNDLED_CHANNEL_PROFILES:
        return None
    try:
        return build_channels_descriptor(feature_names)
    except ValueError:
        if profile is None:
            return None
        raise


def save_feature_metadata(
    path: str | Path,
    *,
    shape: tuple[int, int, int],
    dtype: str,
    feature_names: Iterable[str],
    feature_groups: Mapping[str, list[int]] | None = None,
    extra: Mapping[str, Any] | None = None,
    channels: Iterable[Mapping[str, Any]] | None = None,
    timing: Mapping[str, Any] | None = None,
) -> None:
    """
    Save metadata for a windowed dataset next to the raw file.

    Parameters
    ----------
    path:
        Path to the raw data file (e.g. 'X.raw' or 'X.npy'). The metadata
        will be written to the same directory with suffix '.meta.json'.
    shape:
        Tuple (N, L, F) → number of windows, window length, number of features.
    dtype:
        Numpy dtype name for the raw file, e.g. 'float32'.
    feature_names:
        Iterable of feature names; index i ↔ feature_names[i].
    feature_groups:
        Optional mapping from group name to list of feature indices.
        E.g. {'voltages': [...], 'currents': [...]}.
    extra:
        Optional dictionary of additional metadata to store (config, topology, etc.).
    channels:
        Optional explicit per-channel descriptor. If omitted it is derived from
        ``feature_names`` via :func:`build_channels_descriptor` (contract C-META-2).
    timing:
        Requested and effective window timing on the source recording's sample grid.
    """
    raw_path = Path(path)
    meta_path = raw_path.with_suffix(raw_path.suffix + ".meta.json")

    feature_names = list(feature_names)
    meta: dict[str, Any] = {
        "shape": list(shape),
        "dtype": dtype,
        "feature_names": feature_names,
    }

    # Structured channel descriptor (contract C-META-2): derived from feature_names unless the
    # caller supplies one explicitly. This is the primary channel-selection interface.
    meta["channels"] = (
        [dict(c) for c in channels]
        if channels is not None
        else build_channels_descriptor(feature_names)
    )

    if feature_groups:
        meta["feature_groups"] = {k: list(v) for k, v in feature_groups.items()}

    if extra:
        meta["extra"] = dict(extra)
    if timing is not None:
        meta["timing"] = dict(timing)

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_feature_metadata(path: str | Path) -> dict[str, Any]:
    """
    Load feature metadata for a windowed dataset.

    Parameters
    ----------
    path:
        Path to the raw data file or directly to the '.meta.json' file.

    Returns
    -------
    dict
        Parsed metadata dictionary.
    """
    p = Path(path)
    if p.suffix.endswith(".json"):
        meta_path = p
    else:
        meta_path = p.with_suffix(p.suffix + ".meta.json")

    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)
