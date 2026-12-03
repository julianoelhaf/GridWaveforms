"""Build support for the canonical contract resources kept in contract/."""

from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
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


class IsolatedWheel(bdist_wheel):
    """Stage only files produced by this invocation, including after a package rename."""

    def run(self):
        with TemporaryDirectory(prefix="gridwaveforms-wheel-") as staging:
            build = self.reinitialize_command("build", reinit_subcommands=True)
            build.build_base = str(Path(staging) / "build")
            self.bdist_dir = str(Path(staging) / "wheel")
            super().run()


setup(cmdclass={"build_py": ContractBuildPy, "bdist_wheel": IsolatedWheel})
