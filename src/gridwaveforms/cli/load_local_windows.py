# src/gridwaveforms/cli/load_local_windows.py
from __future__ import annotations

import hydra

from gridwaveforms.config import MainConfig
from gridwaveforms.api import load_local_windowed_dataset


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig):
    X_local, y_local, meta = load_local_windowed_dataset(config)

    print("Loaded LOCAL view:")
    print("  X_local.shape:", X_local.shape)
    print("  y_local.shape:", y_local.shape)
    print("  Meta:", meta)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
