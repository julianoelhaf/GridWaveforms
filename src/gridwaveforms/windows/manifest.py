import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

from gridwaveforms.provenance import producer_block
from gridwaveforms.timebase import resolve_crop_boundary
from gridwaveforms.timing import (
    ONSET_ANCHORED,
    ONSET_CONTRACT_VERSION,
    resolve_timing,
    uses_timing_options,
    window_mode,
)


def _sha256_list(items: list[str]) -> str:
    h = hashlib.sha256()
    for x in items:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def get_manifest_paths(x_path: str) -> tuple[Path, Path]:
    x = Path(x_path)
    manifest_path = x.with_suffix(x.suffix + ".manifest.json")
    done_path = x.with_suffix(x.suffix + ".manifest.done")
    return manifest_path, done_path


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest_atomic(path: Path, manifest: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def mark_done_atomic(path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("ok\n", encoding="utf-8")
    tmp.replace(path)


def feature_hash_from_meta(x_path: str) -> str:
    meta_path = Path(x_path).with_suffix(Path(x_path).suffix + ".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Feature metadata missing: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]

    h = hashlib.sha256()
    for name in feature_names:
        h.update(name.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# Bump whenever window extraction or labelling changes in a way that changes the content
# of a window set, so that existing window sets are recomputed instead of reused.
# 3: the period of interest is cut on the sampling grid (timebase.period_of_interest_rows).
WINDOWING_VERSION = 3
SLIDING_CONTRACT_VERSION = "1.1.0"
# Topologies whose y_switch_target_bus was read from a column their label files do not have.
# Marking only these recomputes their old sets and leaves all other window sets reusable.
_SWITCH_TARGET_FIXED = {
    "mv_cigre_distribution_20kv",
    "mv_template_20kv",
    "hv_template_110kv",
    "ehv_template_345kv",
}


def build_config_fingerprint(
    config: Any, *, input_fingerprint: Optional[str] = None
) -> dict[str, Any]:
    """
    Everything that determines the content of a window set.

    A stored window set is reused only if its fingerprint equals this one exactly, so any
    change in settings, inputs or windowing code triggers a recompute.
    """
    fingerprint: dict[str, Any] = {
        "topology": config.dataset.topology,
        "window_length": config.window_extraction.window_length,
        "step_length_seconds": config.window_extraction.step_length_seconds,
        "period_of_interest": getattr(config.window_extraction, "period_of_interest", None),
        "windowing_version": WINDOWING_VERSION,
    }
    if config.dataset.topology in _SWITCH_TARGET_FIXED:
        fingerprint["switch_target_column"] = "events/event_target"
    crop_boundary = resolve_crop_boundary(config)
    if crop_boundary != "fitted_grid":
        fingerprint["crop_boundary"] = crop_boundary
    if uses_timing_options(config):
        timing = resolve_timing(config)
        fingerprint.update(
            window_length=timing.window_seconds,
            step_length_seconds=timing.step_seconds,
            timing=timing.metadata(),
        )
    # sampling_frequency lets consumers verify l == round(W*fs) from the manifest alone
    # (contract C-X-2); it is recorded when the dataset config exposes it.
    fs = getattr(config.dataset, "sampling_frequency", None)
    if fs is not None:
        fingerprint["sampling_frequency"] = fs
    # Stamp the contract version this dataset was written against (contract C-MAN-2 / C-VER-2).
    fingerprint["contract_version"] = (
        ONSET_CONTRACT_VERSION if window_mode(config) == ONSET_ANCHORED else SLIDING_CONTRACT_VERSION
    )
    if input_fingerprint is not None:
        fingerprint["input_fingerprint"] = input_fingerprint
    return fingerprint


def check_window_settings(x_path: str, config: Any) -> None:
    """
    Raise ``ValueError`` if the window set at ``x_path`` records other settings than ``config``.

    The file name does not carry every setting (for example the period of interest), so
    another set can sit at the expected path. Settings a set does not record are not checked.
    """
    manifest_path, _ = get_manifest_paths(x_path)
    if not manifest_path.exists():
        return
    recorded = load_manifest(manifest_path).get("config_fingerprint") or {}
    if uses_timing_options(config):
        timing = resolve_timing(config)
        window, step = timing.window_seconds, timing.step_seconds
    else:
        window = config.window_extraction.window_length
        step = config.window_extraction.step_length_seconds
    expected = {
        "window_length": window,
        "step_length_seconds": step,
        "period_of_interest": getattr(config.window_extraction, "period_of_interest", None),
        "sampling_frequency": getattr(config.dataset, "sampling_frequency", None),
    }
    different = [
        f"{key}: stored {recorded[key]!r}, configured {value!r}"
        for key, value in expected.items()
        if value is not None
        and recorded.get(key) is not None
        and not math.isclose(float(recorded[key]), float(value), rel_tol=1e-9)
    ]
    if different:
        raise ValueError(
            f"{x_path} was created with other window settings ({'; '.join(different)}). "
            "Adjust the configuration or create the window set again."
        )


def fingerprint_key(fingerprint: dict[str, Any]) -> str:
    """Short, filename-safe digest of a fingerprint (12 hex digits)."""
    payload = json.dumps(fingerprint, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def build_windows_manifest(
    *,
    config: Any,  # MainConfig
    x_path: str,
    y_path: str,
    feature_names: list[str],
    n: int,
    l: int,
    f: int,
    extra: Optional[dict[str, Any]] = None,
    input_fingerprint: Optional[str] = None,
) -> dict[str, Any]:
    manifest = {
        "status": "complete",
        "x_path": x_path,
        "y_path": y_path,
        "shape": {"n": n, "l": l, "f": f},
        "feature_hash": feature_hash_from_meta(x_path),
        "config_fingerprint": build_config_fingerprint(
            config, input_fingerprint=input_fingerprint
        ),
    }
    if extra:
        manifest.update(extra)
    # Which code produced this window set. Informational only: it is deliberately NOT part
    # of config_fingerprint, so manifest_matches_config (resume) ignores it.
    if "producer" not in manifest:
        manifest["producer"] = producer_block()

    return manifest


def manifest_matches_config(
    manifest: dict[str, Any], *, config: Any, input_fingerprint: Optional[str] = None
) -> bool:
    """True only if the manifest is complete and its fingerprint equals the current one."""
    if manifest.get("status") != "complete":
        return False
    expected = build_config_fingerprint(config, input_fingerprint=input_fingerprint)
    actual = manifest.get("config_fingerprint", {})
    if (
        isinstance(actual, dict)
        and actual.get("contract_version") == "1.0.0"
        and expected.get("contract_version") == "1.1.0"
        and not uses_timing_options(config)
    ):
        expected["contract_version"] = "1.0.0"
    return actual == expected
