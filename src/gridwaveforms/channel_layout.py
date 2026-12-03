# src/gridwaveforms/channel_layout.py
"""Select channels by physical quantity, and check the positional channel constants.

Masking code (voltage/current loss, phase loss) should select channels with
:func:`channel_indices` with the stored structured channel descriptor (contract C-META-2).
Pass feature names alone for legacy datasets that use a bundled profile grammar.

``constants.CURRENT_CHANNELS`` / ``constants.VOLTAGE_CHANNELS`` give positions within each
relay's block of six channels. Code that still masks by position should call
:func:`check_relay_block_layout` first.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from gridwaveforms.constants import CURRENT_CHANNELS, VOLTAGE_CHANNELS
from gridwaveforms.io.feature_meta import build_channels_descriptor

RELAY_BLOCK_SIZE = 6


def channel_indices(
    feature_names: Optional[Sequence[str]] = None,
    *,
    channels: Optional[Sequence[Mapping[str, Any]]] = None,
    quantity: Optional[str] = None,
    phase: Optional[str] = None,
    bus: str | int | None = None,
) -> List[int]:
    """
    Return indices of channels matching every supplied physical criterion.

    Parameters
    ----------
    feature_names : Sequence[str], optional
        Historical profile names, for callers without the structured descriptor.
    channels : sequence of mappings, optional
        The stored ``meta.json`` channel descriptors in tensor order. When supplied,
        they determine selection independently of display names.
    quantity : str, optional
        Normalized quantity: ``"I"`` (phase current), ``"V"`` (phase voltage), ``"I0"``, ``"V0"``.
    phase : str, optional
        ``"L1"``, ``"L2"`` or ``"L3"``.
    bus : str or int, optional
        Bus identifier. Integers and their string representation match.
    """
    if channels is None:
        if feature_names is None:
            raise TypeError("Supply channels or legacy feature_names")
        channels = build_channels_descriptor(feature_names)

    return [
        channel["index"]
        for channel in channels
        if (quantity is None or channel["quantity"] == quantity)
        and (phase is None or channel["phase"] == phase)
        and (bus is None or (channel.get("bus") is not None and str(channel["bus"]) == str(bus)))
    ]


def relay_block_cubicles(feature_names: Sequence[str]) -> List[str]:
    """
    The cubicle (relay) of each consecutive block of six features.

    For code that splits the features into per-relay blocks by position. Raises
    ``ValueError`` unless every block holds one cubicle's three phase currents and three
    phase voltages (L1-L3 each), in any order. A layout with zero-sequence channels (8 per
    cubicle) or with all currents before all voltages also has a multiple of six features,
    so the count alone does not show that the blocks are relays.
    """
    if len(feature_names) % RELAY_BLOCK_SIZE:
        raise ValueError(
            f"{len(feature_names)} features do not split into blocks of {RELAY_BLOCK_SIZE}."
        )
    wanted = sorted((quantity, f"L{phase}") for quantity in ("I", "V") for phase in (1, 2, 3))
    channels = build_channels_descriptor(feature_names)
    cubicles = []
    for start in range(0, len(channels), RELAY_BLOCK_SIZE):
        block = channels[start : start + RELAY_BLOCK_SIZE]
        in_block = sorted({channel["cubicle"] for channel in block})
        if len(in_block) != 1:
            raise ValueError(
                f"Features {start}-{start + RELAY_BLOCK_SIZE - 1} span several relays: "
                f"{in_block}."
            )
        found = sorted((channel["quantity"], channel["phase"]) for channel in block)
        if found != wanted:
            raise ValueError(
                f"Features {start}-{start + RELAY_BLOCK_SIZE - 1} ({in_block[0]}) hold "
                f"{found}, not the three phase currents and three phase voltages."
            )
        cubicles.append(in_block[0])
    return cubicles


def check_relay_block_layout(feature_names: Sequence[str]) -> None:
    """
    Raise ``ValueError`` unless the features match the positional channel constants.

    Every consecutive block of six features must belong to one cubicle (relay), with the
    phase currents L1-L3 at ``CURRENT_CHANNELS`` and the phase voltages L1-L3 at
    ``VOLTAGE_CHANNELS``.
    """
    if len(feature_names) % RELAY_BLOCK_SIZE:
        raise ValueError(
            f"{len(feature_names)} features do not split into blocks of {RELAY_BLOCK_SIZE}."
        )

    expected = {}
    for quantity, positions in (("I", CURRENT_CHANNELS), ("V", VOLTAGE_CHANNELS)):
        for phase, position in enumerate(positions, start=1):
            expected[position] = (quantity, f"L{phase}")

    channels = build_channels_descriptor(feature_names)
    for start in range(0, len(channels), RELAY_BLOCK_SIZE):
        block = channels[start : start + RELAY_BLOCK_SIZE]
        cubicles = {channel["cubicle"] for channel in block}
        if len(cubicles) != 1:
            raise ValueError(
                f"Features {start}-{start + RELAY_BLOCK_SIZE - 1} span several relays: "
                f"{sorted(cubicles)}."
            )
        for offset, channel in enumerate(block):
            found = (channel["quantity"], channel["phase"])
            if found != expected[offset]:
                raise ValueError(
                    f"Feature {channel['index']} '{feature_names[channel['index']]}' is "
                    f"{found[0]} {found[1]}, but position {offset} of a relay block is "
                    f"{expected[offset][0]} {expected[offset][1]} in the channel constants."
                )
