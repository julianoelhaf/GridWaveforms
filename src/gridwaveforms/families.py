# gridwaveforms/families.py
"""Map a topology name to its dataset family (PROTECT-90 vs EvEMTBench).

The two families differ in raw format, channel naming and label encoding, so
several pipeline + windowing branches need to know which one is in play. This is
the single source of truth for that classification; derive it once from the
config topology rather than re-checking topology strings ad hoc.
"""
from __future__ import annotations

from gridwaveforms.schemas.enums import DatasetFamily

# Base topology names per family. Matched as substrings so variant names
# (e.g. "test_hv_double_line_90kv") classify correctly — mirrors the
# substring dispatch in preprocessing.get_preprocessor.
_PROTECT90_BASE = ("hv_double_line_90kv",)
_EVEMTBENCH_BASE = (
    "ehv_ieee39_transmission_345kv",
    "ehv_template_345kv",
    "hv_double_line_110kv",
    "hv_template_110kv",
    "hv_testgrid_110kv",
    "mv_cigre_distribution_20kv",
    "mv_template_20kv",
)


def dataset_family(topology: str) -> DatasetFamily:
    """Return the :class:`DatasetFamily` for a topology string.

    Raises ``ValueError`` if the topology matches no known family.
    """
    topo = str(topology)
    # PROTECT-90 first: "hv_double_line_90kv" must not be shadowed by the
    # EvEMTBench "hv_double_line_110kv" entry (they are distinct substrings,
    # but ordering keeps intent explicit).
    for base in _PROTECT90_BASE:
        if base in topo:
            return DatasetFamily.PROTECT90
    for base in _EVEMTBENCH_BASE:
        if base in topo:
            return DatasetFamily.EVEMTBENCH
    raise ValueError(
        f"Cannot determine dataset family for topology '{topo}'. "
        f"Known PROTECT-90 bases: {_PROTECT90_BASE}; "
        f"EvEMTBench bases: {_EVEMTBENCH_BASE}."
    )
