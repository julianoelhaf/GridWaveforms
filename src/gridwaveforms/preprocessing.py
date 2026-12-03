# preprocessing.py

from __future__ import annotations

import logging
import os
from typing import Callable, Dict

import hydra

from gridwaveforms.config import MainConfig
from gridwaveforms.families import dataset_family
from gridwaveforms.preprocessing_protect90 import run_preprocessing_protect90
from gridwaveforms.preprocessing_evemtbench import run_preprocessing_evemtbench
from gridwaveforms.preprocessing_evemtbench_cigre_mv import (
    run_preprocessing_evemtbench_cigre_mv,
)

logger = logging.getLogger(__name__)

# ==============================
#  TOPOLOGY → PIPELINE MAPPING
# ==============================
#
# Handlers are named by dataset family / format, not by version:
#   run_preprocessing_protect90            -> PROTECT-90 (double-line 90 kV)
#   run_preprocessing_evemtbench           -> EvEMTBench PowerFactory pipeline
#   run_preprocessing_evemtbench_cigre_mv  -> EvEMTBench MV variant (CigreMV)
#
# How to add a new topology:
# --------------------------
# 1. Implement a preprocessing function, e.g.:
#       def run_preprocessing_evemtbench_newtopo(config: MainConfig) -> None:
#           ...
#
# 2. Import it at the top of this file, e.g.:
#       from gridwaveforms.preprocessing_evemtbench_newtopo import (
#           run_preprocessing_evemtbench_newtopo,
#       )
#
# 3. Register the base topology name here:
#       _BASE_PREPROCESSORS["my_new_topology_name"] = run_preprocessing_evemtbench_newtopo
#       (and add it to the matching family in gridwaveforms/families.py)
#
# 4. Any variant whose name *contains* this base string will use that pipeline, e.g.:
#       - "my_new_topology_name"
#       - "test_my_new_topology_name"
#       - "debug_my_new_topology_name_small"
#
# Only the base names appear here; all "test_*" / "mini_*" variants are
# supported automatically via substring matching in `get_preprocessor`.

_BASE_PREPROCESSORS: Dict[str, Callable[[MainConfig], None]] = {
    # PROTECT-90 family (double-line 90 kV).
    "hv_double_line_90kv": run_preprocessing_protect90,
    # EvEMTBench family — shared PowerFactory/PODES pipeline (Isec/Usec headers).
    "ehv_ieee39_transmission_345kv": run_preprocessing_evemtbench,
    "hv_double_line_110kv": run_preprocessing_evemtbench,
    "hv_testgrid_110kv": run_preprocessing_evemtbench,
    # EvEMTBench family — MV variant (CigreMV: HIF subtypes, MV specifics).
    "mv_cigre_distribution_20kv": run_preprocessing_evemtbench_cigre_mv,
}


def get_preprocessor(topology: str) -> Callable[[MainConfig], None]:
    """
    Return the preprocessing function for a given topology string.

    Matches if the base topology name appears as a substring, so that e.g.
    'test_hv_double_line_90kv' will map to 'hv_double_line_90kv'.
    """
    for base, fn in _BASE_PREPROCESSORS.items():
        if base in topology:
            return fn

    raise ValueError(
        f"No matching base topology found for '{topology}'. "
        f"Known base names: {', '.join(sorted(_BASE_PREPROCESSORS))}"
    )


# ==============================
#  PUBLIC HYDRA ENTRYPOINT
# ==============================
@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig) -> None:
    """
    Shared preprocessing interface.

    Always call this script; it dispatches to the appropriate
    preprocessing pipeline based on `config.dataset.topology`.
    """
    logger.info("CWD (Hydra run dir): %s", os.getcwd())

    topo = str(getattr(config.dataset, "topology", ""))
    family = dataset_family(topo)
    preproc = get_preprocessor(topo)

    logger.info(
        "[preprocessing] family=%s topology=%s pipeline=%s",
        family.value,
        topo,
        preproc.__name__,
    )
    preproc(config)
    logger.info(
        "[preprocessing] Completed preprocessing: family=%s topology=%s",
        family.value,
        topo,
    )


if __name__ == "__main__":
    logger.setLevel(logging.INFO)
    main()
