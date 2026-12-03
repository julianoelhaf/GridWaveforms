# src/gridwaveforms/cli/load_windows.py
from __future__ import annotations
import hydra
from gridwaveforms.config import MainConfig
from gridwaveforms.api import load_windowed_dataset


@hydra.main(
    version_base=None, config_path="pkg://gridwaveforms.conf", config_name="main-config.yaml"
)
def main(config: MainConfig):
    X, y, meta = load_windowed_dataset(config)

    print("Loaded:", X.shape, y.shape)
    print("Meta:", meta)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
