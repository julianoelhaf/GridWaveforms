# src/gridwaveforms/io/registry.py
from __future__ import annotations

from typing import Dict, Type, Any, cast

from gridwaveforms.config import MainConfig
from gridwaveforms.utils.logging import get_logger
from gridwaveforms.io.pf_loader_protect90 import PFLoaderProtect90
from gridwaveforms.io.base_loader import DatasetLoader
from gridwaveforms.io.pf_loader_cigre_mv import PFLoaderCigreMV
from gridwaveforms.io.pf_loader_evemtbench import PFLoaderEvEMTBench

logger = get_logger(__name__)

# ---- Registry ----

_LOADER_REGISTRY: Dict[str, Type[Any]] = {}


def register_loader(name: str, loader_cls: Type[Any]) -> None:
    """Register a dataset loader class by name."""
    if name in _LOADER_REGISTRY:
        logger.warning(
            "Overwriting existing loader registration: '%s' → %s",
            name,
            loader_cls.__name__,
        )
    else:
        logger.debug("Registering loader '%s' → %s", name, loader_cls.__name__)

    _LOADER_REGISTRY[name] = loader_cls


def get_loader_for_config(config: MainConfig) -> DatasetLoader:
    """Return an instantiated loader for the given config.

    Uses config.dataset.loader_name if present, else config.dataset.topology.
    """
    ds = config.dataset

    # Prefer explicit loader_name, fall back to topology
    loader_name = getattr(ds, "loader_name", None)
    if loader_name:
        key_src = "loader_name"
        key = str(loader_name)
    else:
        key_src = "topology"
        key = str(ds.topology)

    logger.info(
        "Selecting dataset loader using '%s'='%s'",
        key_src,
        key,
    )

    try:
        cls = _LOADER_REGISTRY[key]
    except KeyError:
        logger.error(
            "No loader registered under key '%s'. Registered loaders: %s",
            key,
            list(_LOADER_REGISTRY.keys()),
        )
        raise

    logger.info("Instantiating loader: %s for key '%s'", cls.__name__, key)
    loader = cls(config)  # type: ignore[call-arg]
    return cast(DatasetLoader, loader)


# ---- Built-in registrations ----

register_loader("hv_double_line_90kv", PFLoaderProtect90)
register_loader("test_hv_double_line_90kv", PFLoaderProtect90)

register_loader("hv_double_line_110kv", PFLoaderEvEMTBench)
register_loader("test_hv_double_line_110kv", PFLoaderEvEMTBench)

register_loader("hv_testgrid_110kv", PFLoaderEvEMTBench)
register_loader("test_hv_testgrid_110kv", PFLoaderEvEMTBench)

register_loader("ehv_ieee39_transmission_345kv", PFLoaderEvEMTBench)
register_loader("test_ehv_ieee39_transmission_345kv", PFLoaderEvEMTBench)

register_loader("mv_cigre_distribution_20kv", PFLoaderCigreMV)
register_loader("test_mv_cigre_distribution_20kv", PFLoaderCigreMV)

