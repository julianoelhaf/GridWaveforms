"""Group global three-phase waveform channels into per-relay observations.

The default order is phase voltages followed by phase currents, the local view
used in the PROTECT-90 simulation-to-real study. A stored gather index preserves
that order even when one relay's channels are interleaved with another's.
The cubicle identifies the relay. Structured channel metadata supplies its
physical quantities and units. Historical datasets encode them in feature names.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gridwaveforms.io.feature_meta import BUNDLED_CHANNEL_PROFILES
from gridwaveforms.utils.logging import get_logger

__all__ = [
    "DEFAULT_CHANNEL_ORDER",
    "LocalViewLayout",
    "build_local_view_layout",
    "convert_block_to_local",
    "expand_labels_to_local",
]

logger = get_logger(__name__)

# Default canonical local channel order (voltages first, then currents).
# Each entry is "<quantity>_<phase>" exactly as parsed from the feature names.
DEFAULT_CHANNEL_ORDER: Tuple[str, ...] = (
    "vol_L1",
    "vol_L2",
    "vol_L3",
    "cur_L1",
    "cur_L2",
    "cur_L3",
)

# Tokens that are treated as the "quantity" part of a channel name.
# Mapped to a stable short tag so we tolerate a few naming variants.
DEFAULT_QUANTITY_ALIASES: Dict[str, str] = {
    "vol": "vol",
    "u": "vol",
    "usec": "vol",
    "v": "vol",
    "voltage": "vol",
    "cur": "cur",
    "i": "cur",
    "isec": "cur",
    "current": "cur",
}

# This converter gathers values without rescaling. Input and output must use
# the same physical units.
_DESCRIPTOR_QUANTITY = {"vol": ("V", "V"), "cur": ("I", "A")}


@dataclass
class ParsedChannel:
    """One waveform channel decomposed into relay id + quantity + phase."""

    global_index: int
    feature_name: str
    relay_id: str
    quantity: str  # canonical short tag, e.g. "vol" / "cur"
    phase: str  # e.g. "L1"
    channel_key: str  # f"{quantity}_{phase}", e.g. "vol_L1"
    bus_id: Optional[str] = None
    line_id: Optional[str] = None


@dataclass
class RelayGroup:
    """A single relay/sensor: its id and the 6 ordered global feature indices."""

    relay_id: str
    bus_id: Optional[str]
    line_id: Optional[str]
    # global feature indices, already sorted into canonical channel order
    ordered_global_indices: List[int]
    ordered_channel_keys: List[str]


@dataclass
class LocalViewLayout:
    """
    The full mapping from global features to local samples.

    ``gather_index`` is the key object: a 1-D array of length
    n_relays * channels_per_local. Indexing the global feature axis with it
    yields the features reordered as
        [relay0_ch0, relay0_ch1, ..., relay0_ch5, relay1_ch0, ...]
    in canonical channel order, ready to reshape to (..., n_relays, 6).
    """

    relay_groups: List[RelayGroup]
    channel_order: Tuple[str, ...]
    gather_index: np.ndarray  # shape (n_relays * channels_per_local,)
    n_relays: int
    channels_per_local: int = field(default=6)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_channel_name(
    name: str,
    global_index: int,
    quantity_aliases: Optional[Dict[str, str]] = None,
) -> ParsedChannel:
    """
    Decompose a feature name into (relay_id, quantity, phase).

    Convention (PROTECT-90 90 kV), e.g.::

        Bus_1_Line_01_02A_cur_L1_A   -> relay='Bus_1_Line_01_02A', cur, L1
        Bus_1_Line_01_02A_vol_L3_V   -> relay='Bus_1_Line_01_02A', vol, L3

    The parser is deliberately generic: it takes the last three underscore
    tokens as (quantity, phase, unit) and treats everything before them as the
    relay id. That tolerates relay ids of varying token length.
    """
    aliases = quantity_aliases or DEFAULT_QUANTITY_ALIASES
    tokens = name.split("_")
    if len(tokens) < 4:
        raise ValueError(
            f"Cannot parse channel name {name!r} (global_index={global_index}): "
            "expected at least 4 underscore-separated tokens "
            "'<relay...>_<quantity>_<phase>_<unit>'."
        )

    unit = tokens[-1]
    phase = tokens[-2]
    raw_quantity = tokens[-3]
    relay_id = "_".join(tokens[:-3])

    quantity = aliases.get(raw_quantity.lower())
    if quantity not in _DESCRIPTOR_QUANTITY:
        raise ValueError(
            f"Unknown quantity token {raw_quantity!r} in channel {name!r}. "
            f"Known tokens: {sorted(aliases)}. "
            "Map current and voltage aliases to 'cur' and 'vol'."
        )
    expected_unit = _DESCRIPTOR_QUANTITY[quantity][1]
    if unit != expected_unit:
        raise ValueError(
            f"Unsupported unit {unit!r} in channel {name!r}: expected {expected_unit!r}. "
            "Local-view conversion copies values without rescaling."
        )

    bus_id, line_id = _split_bus_line(relay_id)
    return ParsedChannel(
        global_index=global_index,
        feature_name=name,
        relay_id=relay_id,
        quantity=quantity,
        phase=phase,
        channel_key=f"{quantity}_{phase}",
        bus_id=bus_id,
        line_id=line_id,
    )


def _split_bus_line(relay_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Best-effort extraction of bus id and line id from a relay id string."""
    tokens = relay_id.split("_")
    bus_id: Optional[str] = None
    line_id: Optional[str] = None
    # Pattern: Bus_<bus>_Line_<line tokens...>
    if len(tokens) >= 2 and tokens[0].lower() == "bus":
        bus_id = tokens[1]
    if "Line" in tokens:
        i = tokens.index("Line")
        line_tokens = tokens[i + 1 :]
        if line_tokens:
            line_id = "_".join(line_tokens)
    return bus_id, line_id


# --------------------------------------------------------------------------- #
# Layout construction + validation
# --------------------------------------------------------------------------- #
def _descriptor_channel(
    name: str,
    index: int,
    descriptor: Mapping[str, Any],
    legacy: ParsedChannel | None,
) -> ParsedChannel:
    """Decode one tensor position; a legacy name can supply a missing SI unit."""
    if not isinstance(descriptor, Mapping) or descriptor.get("index") != index:
        raise ValueError(f"Invalid channel descriptor index at position {index}.")
    cubicle = descriptor.get("cubicle")
    phase = descriptor.get("phase")
    quantity = {"I": "cur", "V": "vol"}.get(descriptor.get("quantity"))
    if not isinstance(cubicle, str) or not cubicle or not quantity or phase not in ("L1", "L2", "L3"):
        raise ValueError(f"Invalid relay, quantity or phase in channel descriptor at index {index}.")
    if legacy and (legacy.relay_id, legacy.quantity, legacy.phase) != (cubicle, quantity, phase):
        raise ValueError(f"Channel descriptor at index {index} disagrees with profile name {name!r}.")
    expected_unit = _DESCRIPTOR_QUANTITY[quantity][1]
    unit = descriptor.get("unit")
    if unit != expected_unit and not (unit is None and legacy):
        raise ValueError(f"Channel descriptor at index {index} requires unit {expected_unit!r}; got {unit!r}.")
    bus = descriptor.get("bus")
    bus_id = str(bus) if bus is not None else None
    line_id = descriptor.get("element_id") if descriptor.get("element_type") == "Line" else None
    if legacy:
        bus_id = bus_id if bus_id is not None else legacy.bus_id
        line_id = line_id if line_id is not None else legacy.line_id
    return ParsedChannel(index, name, cubicle, quantity, phase, f"{quantity}_{phase}", bus_id, line_id)


def build_local_view_layout(
    feature_names: Sequence[str],
    channel_order: Sequence[str] = DEFAULT_CHANNEL_ORDER,
    expected_num_relays: Optional[int] = 8,
    quantity_aliases: Optional[Dict[str, str]] = None,
    *,
    channels: Optional[Sequence[Mapping[str, Any]]] = None,
    profile: str | None = None,
) -> LocalViewLayout:
    """Group channels in first-seen relay order and build the six-phase gather index.

    Core or external profiles may use arbitrary display names. The bundled
    profiles also validate their feature-name grammar. Older writers omitted
    profile identifiers or descriptors and used names to record physical units.
    Set expected_num_relays to None to infer the number of complete relay groups.
    """
    channel_order = tuple(channel_order)
    channels_per_local = len(channel_order)
    if channels_per_local != 6 or set(channel_order) != set(DEFAULT_CHANNEL_ORDER):
        raise ValueError("channel_order must contain the three voltage and three current phases once each.")
    if not len(feature_names):
        raise ValueError("Cannot build a relay layout without waveform channels.")
    if channels is not None and len(channels) != len(feature_names):
        raise ValueError("Channel descriptor count does not match feature_names.")

    parsed = []
    aliases = quantity_aliases or DEFAULT_QUANTITY_ALIASES
    known_profile = profile in BUNDLED_CHANNEL_PROFILES
    for index, name in enumerate(feature_names):
        if channels is None:
            parsed.append(parse_channel_name(name, index, aliases))
            continue
        # A bare legacy sidecar has no profile declaration. Recognize its
        # quantity/phase suffix without imposing a grammar on Core display names.
        parts = name.rsplit("_", 3)
        legacy_name = len(parts) == 4 and parts[1].lower() in aliases and parts[2] in ("L1", "L2", "L3")
        legacy = None
        if known_profile or (profile is None and legacy_name):
            legacy = parse_channel_name(name, index, aliases)
        parsed.append(_descriptor_channel(name, index, channels[index], legacy))

    groups: dict[str, dict[str, ParsedChannel]] = {}
    for pc in parsed:
        bucket = groups.setdefault(pc.relay_id, {})
        if pc.channel_key in bucket:
            raise ValueError(
                f"Duplicate channel {pc.channel_key!r} for relay {pc.relay_id!r}: "
                f"features {bucket[pc.channel_key].feature_name!r} and "
                f"{pc.feature_name!r} map to the same (quantity, phase)."
            )
        bucket[pc.channel_key] = pc

    relay_groups: List[RelayGroup] = []
    expected_keys = set(channel_order)
    for relay_id, bucket in groups.items():
        present = set(bucket)
        missing = expected_keys - present
        extra = present - expected_keys
        if missing or extra:
            raise ValueError(
                f"Relay group {relay_id!r} has an invalid channel set. "
                f"missing={sorted(missing)}, extra={sorted(extra)}, "
                f"got={sorted(present)}, expected={list(channel_order)}."
            )
        ordered_indices = [bucket[k].global_index for k in channel_order]
        locations = {(channel.bus_id, channel.line_id) for channel in bucket.values()}
        if len(locations) != 1:
            raise ValueError(f"Inconsistent bus or line in descriptors for relay {relay_id!r}.")
        bus_id, line_id = locations.pop()
        relay_groups.append(
            RelayGroup(
                relay_id=relay_id,
                bus_id=bus_id,
                line_id=line_id,
                ordered_global_indices=ordered_indices,
                ordered_channel_keys=list(channel_order),
            )
        )

    n_relays = len(relay_groups)
    if expected_num_relays is not None and n_relays != expected_num_relays:
        raise ValueError(
            f"Discovered {n_relays} relay groups but expected "
            f"{expected_num_relays}. Discovered relay ids: "
            f"{[g.relay_id for g in relay_groups]}. "
            "Set local_view.expected_num_relays to override if intentional."
        )

    gather_index = np.asarray(
        [idx for g in relay_groups for idx in g.ordered_global_indices],
        dtype=np.int64,
    )
    if gather_index.shape[0] != n_relays * channels_per_local:
        raise ValueError(
            "Internal error building gather_index: length "
            f"{gather_index.shape[0]} != n_relays*channels "
            f"({n_relays}*{channels_per_local})."
        )

    logger.info(
        "Local-view layout: %d relays x %d channels = %d local feature slots.",
        n_relays,
        channels_per_local,
        gather_index.shape[0],
    )
    logger.info("Detected relay ids: %s", [g.relay_id for g in relay_groups])
    logger.info("Canonical channel order: %s", list(channel_order))

    return LocalViewLayout(
        relay_groups=relay_groups,
        channel_order=channel_order,
        gather_index=gather_index,
        n_relays=n_relays,
        channels_per_local=channels_per_local,
    )


# --------------------------------------------------------------------------- #
# Tensor conversion
# --------------------------------------------------------------------------- #
def convert_block_to_local(
    x_block_global: np.ndarray,
    layout: LocalViewLayout,
) -> np.ndarray:
    """
    Convert a block of global windows to local view.

    Parameters
    ----------
    x_block_global : np.ndarray
        Shape (G, L, F) where F == n_relays * channels_per_local.
    layout : LocalViewLayout

    Returns
    -------
    np.ndarray
        Shape (G * n_relays, L, channels_per_local). Local row order is
        ``local_row = global_window * n_relays + relay_index`` (relay-major
        within each window), matching the metadata expansion below.
    """
    if x_block_global.ndim != 3:
        raise ValueError(
            f"Expected (G, L, F) global block, got shape {x_block_global.shape!r}."
        )
    g, l_window, f = x_block_global.shape
    expected_f = layout.n_relays * layout.channels_per_local
    if f != expected_f:
        raise ValueError(
            f"Global feature dim F={f} does not match layout "
            f"n_relays*channels={expected_f}."
        )

    # 1) Reorder/gather columns so each consecutive block of 6 is one relay
    #    in canonical channel order. This is the step the blind reshape skips.
    reordered = x_block_global[:, :, layout.gather_index]  # (G, L, F)

    # 2) Regroup into per-relay local samples.
    #    (G, L, R, C) -> (G, R, L, C) -> (G*R, L, C)
    r, c = layout.n_relays, layout.channels_per_local
    reordered = reordered.reshape(g, l_window, r, c)
    reordered = reordered.transpose(0, 2, 1, 3)
    x_local = reordered.reshape(g * r, l_window, c)
    return np.ascontiguousarray(x_local, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Label expansion
# --------------------------------------------------------------------------- #
def source_label_renames(columns: Sequence[str]) -> dict[str, str]:
    """Keep source labels that share a name with one of the derived relay columns."""
    derived = ("original_global_index", "local_index", "relay_id", "bus_id", "line_id", "local_channel_order")
    renames = {name: f"source_{name}" for name in derived if name in columns}
    for name in renames.values():
        if name in columns:
            raise ValueError(f"Cannot preserve source label: {name!r} already exists.")
    return renames


def expand_labels_to_local(
    y_global: pd.DataFrame,
    layout: LocalViewLayout,
    window_length_seconds: Optional[float] = None,
) -> pd.DataFrame:
    """
    Expand the global label table to one row per (global_window, relay), keeping
    all original columns and adding relay metadata.

    Row order matches ``convert_block_to_local`` exactly: for global window g the
    rows are relays 0..R-1 in order, i.e. relay-major.
    """
    n = len(y_global)
    if n == 0:
        raise ValueError("Global label table is empty; cannot expand to local view.")

    y_global = y_global.rename(columns=source_label_renames(y_global.columns), copy=False)
    r = layout.n_relays
    # repeat each global row R times, relay-major
    # Positional: a label-based .loc lookup would multiply rows that share an
    # index label.
    y_local = y_global.iloc[np.repeat(np.arange(n), r)].reset_index(drop=True).copy()

    global_idx = np.repeat(np.arange(n, dtype=np.int64), r)
    relay_idx = np.tile(np.arange(r, dtype=np.int64), n)

    y_local["original_global_index"] = global_idx
    y_local["local_index"] = relay_idx

    relay_ids = [g.relay_id for g in layout.relay_groups]
    bus_ids = [g.bus_id for g in layout.relay_groups]
    line_ids = [g.line_id for g in layout.relay_groups]
    chan_order_str = ",".join(layout.channel_order)

    y_local["relay_id"] = [relay_ids[i] for i in relay_idx]
    y_local["bus_id"] = [bus_ids[i] for i in relay_idx]
    y_local["line_id"] = [line_ids[i] for i in relay_idx]
    y_local["local_channel_order"] = chan_order_str

    # Derive a window_end_time if we have a start and a duration but no end.
    if (
        window_length_seconds is not None
        and "window_start_time" in y_local.columns
        and "window_end_time" not in y_local.columns
    ):
        y_local["window_end_time"] = (
            pd.to_numeric(y_local["window_start_time"], errors="coerce")
            + float(window_length_seconds)
        )

    return y_local


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def local_channels_descriptor(channel_order: Sequence[str]) -> List[Dict[str, object]]:
    """
    Per-channel descriptor (window contract C-META-2) for local-view windows.

    Local channel names such as ``vol_L1`` carry no cubicle prefix, so
    ``feature_meta.build_channels_descriptor`` cannot parse them. Every local
    sample comes from one relay, which differs per row and is recorded in the
    label column ``relay_id``; the descriptor therefore uses the fixed cubicle
    key ``"local"``.
    """
    channels: List[Dict[str, object]] = []
    for index, key in enumerate(channel_order):
        quantity, _, phase = key.partition("_")
        if quantity not in _DESCRIPTOR_QUANTITY or not phase:
            raise ValueError(
                f"Local channel key {key!r} is not '<vol|cur>_<phase>'."
            )
        normalized, unit = _DESCRIPTOR_QUANTITY[quantity]
        channels.append(
            {
                "index": index,
                "cubicle": "local",
                "bus": None,
                "element_type": None,
                "element_id": None,
                "quantity": normalized,
                "phase": phase,
                "unit": unit,
            }
        )
    return channels
