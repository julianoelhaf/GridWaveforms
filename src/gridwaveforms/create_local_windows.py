"""Publish six-channel relay windows in a separate directory."""

import hydra

from gridwaveforms.config import MainConfig
from gridwaveforms._relay_export import (
    export_local_paths as generate_local_paths,
    export_local_windows as create_local_windows,
)

__all__ = ["create_local_windows", "generate_local_paths", "main"]


@hydra.main(version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml")
def main(config: MainConfig) -> None:
    create_local_windows(config)


if __name__ == "__main__":
    main()
