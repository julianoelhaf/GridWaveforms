"""The installed wheel must carry the same contract as the source tree."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.integration
def test_wheel_contains_contract(tmp_path):
    root = Path(__file__).resolve().parents[2]
    wheels = tmp_path / "wheels"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheels),
            str(root),
        ],
        check=True,
    )
    target = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(target),
            str(next(wheels.glob("*.whl"))),
        ],
        check=True,
    )
    source_presets = root / "src" / "gridwaveforms" / "conf"
    packaged_presets = target / "gridwaveforms" / "conf"
    for preset in source_presets.rglob("*.yaml"):
        assert (packaged_presets / preset.relative_to(source_presets)).read_bytes() == preset.read_bytes()
    assert (packaged_presets / "local_view" / "default.yaml").is_file()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from importlib.metadata import version
from gridwaveforms.contract_check import contract_dir, load_contract, contract_version
from gridwaveforms.provenance import producer_block
producer = producer_block()
assert producer["package"] == "gridwaveforms"
assert producer["package_version"] == version("gridwaveforms")
actual = contract_dir()
assert actual.is_relative_to(Path(sys.argv[1]))
assert load_contract()
assert contract_version()
for source in Path(sys.argv[2]).iterdir():
    if source.is_file() and (source.suffix in ('.json', '.md') or source.name == 'CONTRACT_VERSION'):
        assert (actual / source.name).read_bytes() == source.read_bytes(), source.name
""",
            str(target),
            str(root / "contract"),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
