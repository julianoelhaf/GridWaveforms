# src/psp_helper/cli/load_windows.py
from __future__ import annotations
import hydra
from psp_helper.config import MainConfig
from psp_helper.api import load_windowed_dataset


@hydra.main(
    version_base=None, config_path="pkg://psp_helper.conf", config_name="main-config.yaml"
)
def main(config: MainConfig):
    X, y, meta = load_windowed_dataset(config)

    print("Loaded:", X.shape, y.shape)
    print("Meta:", meta)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
