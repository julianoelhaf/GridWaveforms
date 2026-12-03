"""Build support for the canonical contract resources kept in contract/."""

from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class ContractBuildPy(build_py):
    """Include the single authoritative contract in installed distributions."""

    def run(self):
        super().run()
        source = Path(__file__).resolve().parent / "contract"
        target = Path(self.build_lib) / "gridwaveforms" / "contract"
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.is_file() and (
                item.suffix in (".json", ".md") or item.name == "CONTRACT_VERSION"
            ):
                copy2(item, target / item.name)

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        target = Path(self.build_lib) / "gridwaveforms" / "contract"
        return outputs + [str(item) for item in target.glob("*") if item.is_file()]


setup(cmdclass={"build_py": ContractBuildPy})
