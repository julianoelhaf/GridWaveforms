"""Versioned, episode-level reference partitions for PROTECT-90."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from importlib.resources import files
from numbers import Integral
from pathlib import Path

import numpy as np

_LABELS = "c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402"
_ASSIGNMENTS = "3823e67ca4727853ffd41c20bbf2d0470d006ae797fbdf4b926c6cf01e6127bc"
_N = 9022
_ROLES = ("train", "val", "test")
_HEADER = ["sample_id", *(f"fold_{j}" for j in range(5))]
# Physical phase rotation in the release metadata, in ISGT class order.
_TYPES = ((9, 9, 9), (3, 5, 4), (0, 1, 2), (6, 8, 7))
_LINES = ("Line_1_2_a", "Line_1_2_b", "Line_2_3_a", "Line_2_3_b")


@dataclass(frozen=True)
class ReferenceSplit:
    """Immutable sample IDs. The same role applies to every window of an episode."""

    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]

    def masks(self, sample_ids):
        """Return boolean train, val and test masks aligned with the supplied rows."""
        ids = np.asarray(sample_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("Expected known integer PROTECT-90 sample IDs")
        masks = {key: np.isin(ids, getattr(self, key)) for key in _ROLES}
        if not np.logical_or.reduce(list(masks.values())).all():
            raise ValueError("Unknown PROTECT-90 sample ID")
        return masks


def _metadata(labels_path):
    raw = Path(labels_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _LABELS:
        raise ValueError("Expected the original PROTECT-90 v1.0.0 metadata CSV")
    rows = sorted(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))),
                  key=lambda r: int(r["sample_id"]))
    sample_ids = np.array([int(r["sample_id"]) for r in rows])
    if len(sample_ids) != _N or np.any(np.diff(sample_ids) <= 0):
        raise ValueError("Missing or repeated episode IDs")
    fault = np.array([_TYPES[int(r["sc_type"])][int(r["phase_select"])] for r in rows])
    line = np.array([_LINES.index(r["fault_target"]) for r in rows])
    position = np.array([float(r["sc_location"]) for r in rows])
    return sample_ids, fault, line, position


def _validate(roles):
    if roles.shape != (_N, 5) or not np.isin(roles, _ROLES).all():
        raise ValueError("Invalid reference assignment table")
    if not np.all((roles == "test").sum(axis=1) == 1):
        raise ValueError("Expected one test assignment per episode")
    if not np.all((roles == "val").sum(axis=0) == 1083):
        raise ValueError("Unexpected validation sizes")
    if (roles == "test").sum(axis=0).tolist() != [1805, 1805, 1804, 1804, 1804]:
        raise ValueError("Unexpected test sizes")


def generate_reference_assignments(labels_path):
    """Reconstruct v1 from the unmodified metadata CSV and return canonical CSV bytes."""
    sample_ids, fault, line, position = _metadata(labels_path)
    strata = (4 * fault + line) * 10 + np.minimum(9, (position // 10).astype(int))
    rng = np.random.Generator(np.random.PCG64(42))

    def ordered(ids):
        shuffled = rng.permutation(ids)
        return shuffled[np.argsort(strata[shuffled], kind="stable")]

    ids = np.arange(_N)
    order = ordered(ids)
    roles = np.full((_N, 5), "train", dtype="U5")
    for j in range(5):
        test = order[j::5]
        pool = ordered(np.setdiff1d(ids, test))
        offset = rng.integers(len(pool))
        counts = (np.arange(len(pool) + 1) * 1083 + offset) // len(pool)
        roles[test, j] = "test"
        roles[pool[np.diff(counts).astype(bool)], j] = "val"
    _validate(roles)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_HEADER)
    writer.writerows((i, *row) for i, row in zip(sample_ids, roles))
    return output.getvalue().encode("ascii")


def load_reference_split(dataset, version, fold, *, labels_path=None, directory=None):
    """Load v1 offline, optionally verifying the source metadata or a dataset checkout.

    directory points directly at splits/v1. labels_path enables an independent
    regeneration check. Fold numbers are zero-based.
    """
    if dataset != "PROTECT-90" or version != "v1":
        raise ValueError("Expected dataset='PROTECT-90', version='v1'")
    if isinstance(fold, bool) or not isinstance(fold, Integral) or not 0 <= fold < 5:
        raise ValueError("Expected fold 0 through 4")
    if directory is None:
        source = files("gridwaveforms").joinpath("reference").joinpath("protect90_v1.csv")
    else:
        folder = Path(directory)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        expected = dict(dataset=dataset, version=version, dataset_version="1.0.0",
                        labels_sha256=_LABELS, assignments_sha256=_ASSIGNMENTS)
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Reference manifest mismatch")
        source = folder / "assignments.csv"
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _ASSIGNMENTS:
        raise ValueError("Reference assignment checksum mismatch")
    if labels_path is not None and generate_reference_assignments(labels_path) != raw:
        raise ValueError("The regenerated split differs from the frozen assignment")
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    if next(reader) != _HEADER:
        raise ValueError("Unexpected reference columns")
    table = np.array(list(reader))
    sample_ids = table[:, 0].astype(int)
    if np.any(np.diff(sample_ids) <= 0):
        raise ValueError("Expected unique sample IDs in ascending order")
    roles = table[:, 1:]
    _validate(roles)
    return ReferenceSplit(*(tuple(sample_ids[roles[:, fold] == r].tolist()) for r in _ROLES))
