import os
import pickle
import tarfile
from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

from gridwaveforms.config import MainConfig
from gridwaveforms.preprocessing_helper import (
    ValidationResult,
    create_tar_archive,
    validate_dataframe_structure,
)


# -------------------------------------------------------------------
# create_tar_archive: atomic + integrity-validated (crash-safety)
# -------------------------------------------------------------------
def _make_pkls(d, n=3):
    paths = []
    for i in range(n):
        p = d / f"{i}_sample_x.pkl"
        with open(p, "wb") as f:
            pickle.dump({"i": i}, f)
        paths.append(str(p))
    return paths


def test_create_tar_archive_happy_path_and_no_tmp_left(tmp_path):
    pkls = _make_pkls(tmp_path)
    tar_path = tmp_path / "out_preprocessed.tar"
    create_tar_archive(pkls, str(tar_path), compress=False)
    assert tar_path.exists()
    with tarfile.open(tar_path) as tf:                       # valid, readable
        assert sum(1 for m in tf.getmembers() if m.name.endswith(".pkl")) == 3
    # no leftover temp file
    assert not list(tmp_path.glob("*.tmp*"))


def test_create_tar_archive_no_pkl_does_not_create(tmp_path):
    csv = tmp_path / "a.csv"
    csv.write_text("x\n")
    tar_path = tmp_path / "out.tar"
    create_tar_archive([str(csv)], str(tar_path), compress=False)
    assert not tar_path.exists()           # nothing written when no pkl members
    assert not list(tmp_path.glob("*.tmp*"))


def test_create_tar_archive_preserves_existing_tar_on_failure(tmp_path, monkeypatch):
    """A failure mid-build must NOT clobber a pre-existing good tar."""
    tar_path = tmp_path / "out.tar"
    tar_path.write_bytes(b"PRE-EXISTING GOOD TAR")
    pkls = _make_pkls(tmp_path)

    # Make the final atomic rename fail; the real tar must remain untouched.
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        create_tar_archive(pkls, str(tar_path), compress=False)
    assert tar_path.read_bytes() == b"PRE-EXISTING GOOD TAR"   # untouched
    assert not list(tmp_path.glob("*.tmp*"))                   # temp cleaned up


# -------------------------------------------------------------------
# ValidationResult tests
# -------------------------------------------------------------------
def test_validationresult_fields():
    vr = ValidationResult(
        ok=True,
        structure_ok=True,
        timestamp_ok=False,
        measurements_ok=True,
    )

    assert vr.ok is True
    assert vr.structure_ok is True
    assert vr.timestamp_ok is False
    assert vr.measurements_ok is True

    # dataclass should have repr
    text = repr(vr)
    assert "ValidationResult" in text
    assert "ok=True" in text


# -------------------------------------------------------------------
# validate_dataframe_structure tests
# -------------------------------------------------------------------


def make_fake_config(multiple_of: int, additional: int) -> MainConfig:
    """
    Creates a minimal config-like object without constructing a full MainConfig.
    We cast to MainConfig to satisfy the type checker.
    """
    fake = SimpleNamespace(
        dataset=SimpleNamespace(
            multiple_of=multiple_of,
            additional=additional,
        )
    )
    return cast(MainConfig, fake)


def test_validate_dataframe_structure_valid():
    """
    Example:
        multiple_of = 3
        additional = 2
        total columns must satisfy: (n_cols - 2) % 3 == 0

        e.g. n_cols = 5 → (5 - 2) = 3 → divisible by 3
    """
    df = pd.DataFrame(columns=["a", "b", "c", "d", "e"])
    config = make_fake_config(multiple_of=3, additional=2)

    assert validate_dataframe_structure(df, config) is True


def test_validate_dataframe_structure_invalid():
    """
    Example:
        multiple_of = 3
        additional = 1
        n_cols = 5 → (5 - 1) = 4 → NOT divisible by 3
    """
    df = pd.DataFrame(columns=["a", "b", "c", "d", "e"])
    config = make_fake_config(multiple_of=3, additional=1)

    assert validate_dataframe_structure(df, config) is False


@pytest.mark.parametrize(
    "n_cols,additional,multiple_of,expected",
    [
        (4, 1, 3, True),  # (4 − 1) = 3 → divisible by 3 → valid
        (7, 1, 3, True),  # (7 − 1) = 6 → divisible by 3 → valid
        (6, 2, 4, True),  # (6 − 2) = 4 → divisible by 4 → valid
        (9, 2, 4, False),  # (9 − 2) = 7 → NOT divisible by 4 → invalid
    ],
)
def test_validate_dataframe_structure_parametrized(
    n_cols, additional, multiple_of, expected
):
    df = pd.DataFrame(columns=[f"c{i}" for i in range(n_cols)])
    config = make_fake_config(multiple_of=multiple_of, additional=additional)

    assert validate_dataframe_structure(df, config) == expected
