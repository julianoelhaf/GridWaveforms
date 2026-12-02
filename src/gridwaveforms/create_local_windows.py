"""Publish six-channel relay windows in a separate directory."""

import hydra

from psp_helper.config import MainConfig
from psp_helper.create_local_windows import (
    export_local_paths as generate_local_paths,
    export_local_windows as create_local_windows,
)

__all__ = ["create_local_windows", "generate_local_paths", "main"]


@hydra.main(version_base=None, config_path="pkg://psp_helper.conf", config_name="main-config.yaml")
def main(config: MainConfig) -> None:
    create_local_windows(config)


if __name__ == "__main__":
    main()
