import hashlib
import json
from importlib.resources import files

import numpy as np
import pytest

from gridwaveforms.splits import generate_reference_assignments, load_reference_split


def load(fold=0, **kwargs):
    return load_reference_split("PROTECT-90", "v1", fold, **kwargs)


def test_reference_partition():
    tested = set()
    for j in range(5):
        split = load(np.int64(j))
        train, val, test = map(set, (split.train, split.val, split.test))
        assert not (train & val or test & val or test & train or tested & test)
        assert len(train | val | test) == 9022
        assert len(test) == (1805 if j < 2 else 1804)
        assert len(val) == 1083
        tested.update(test)
        masks = split.masks([split.train[0], split.test[0], split.val[0], split.test[0]])
        assert masks["test"].tolist() == [False, True, False, True]
        assert masks["val"].tolist() == [False, False, True, False]
        assert masks["train"].tolist() == [True, False, False, False]
    assert (len(tested), min(tested), max(tested)) == (9022, 0, 9149)
    with pytest.raises(ValueError):
        split.masks([min(set(range(9150)) - tested)])


@pytest.mark.parametrize("fold", [-1, 5, True, 1.0, "0"])
def test_invalid_fold(fold):
    with pytest.raises(ValueError):
        load(fold)


def test_invalid_input(tmp_path):
    for dataset, version in [("other", "v1"), ("PROTECT-90", "v2")]:
        with pytest.raises(ValueError):
            load_reference_split(dataset, version, 0)
    split = load()
    for ids in [[-1], [1.2], ["1"], [[1]], [True]]:
        with pytest.raises(ValueError):
            split.masks(ids)
    path = tmp_path / "labels.csv"
    path.write_bytes(b"sample_id\n1\n")
    with pytest.raises(ValueError, match="metadata"):
        generate_reference_assignments(path)


def test_external_copy(tmp_path):
    csv = tmp_path / "assignments.csv"
    raw = files("gridwaveforms").joinpath("reference").joinpath("protect90_v1.csv")
    data = raw.read_bytes().replace(b"\r\n", b"\n")
    csv.write_bytes(data.replace(b"\n", b"\r\n"))
    metadata = dict(
        dataset="PROTECT-90", dataset_version="1.0.0", version="v1",
        labels_sha256="c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402",
        assignments_sha256=hashlib.sha256(data).hexdigest(),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(metadata))
    assert load(directory=tmp_path) == load()
    csv.write_bytes(data.replace(b"train", b"test", 1))
    with pytest.raises(ValueError, match="checksum"):
        load(directory=tmp_path)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        load(directory=tmp_path)
