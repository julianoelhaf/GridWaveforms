"""Tests for ``gridwaveforms.cli.validate_store_training`` (needs PyTorch).

The tool loads one dataset from two storage formats, checks they agree, trains a toy
model on each and compares. Here the two loads are stubbed with small in-memory
arrays so every verdict can be provoked deliberately: a genuine PASS, the refusals
before training, and each failure of the training-loop comparison. Training runs for
real on the CPU with ``num_workers=0``.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gridwaveforms.cli import validate_store_training as vst  # noqa: E402

N, L, C = 32, 24, 3
TARGET = "y_fault_present"


@pytest.fixture(autouse=True)
def _cpu_no_workers_and_restore_torch(monkeypatch):
    """CPU only, in-process loading, and undo main()'s global determinism switch."""
    det = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    real_make_dataloader = vst.make_dataloader
    calls = []

    def in_process(*args, **kwargs):
        calls.append(kwargs.get("num_workers"))
        kwargs["num_workers"] = 0
        return real_make_dataloader(*args, **kwargs)

    monkeypatch.setattr(vst, "make_dataloader", in_process)
    monkeypatch.setenv("VALIDATE_STEPS", "3")
    monkeypatch.setenv("VALIDATE_BATCH", "8")
    yield calls
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    torch.backends.cudnn.benchmark = benchmark


def _x(seed=0):
    return np.random.default_rng(seed).normal(size=(N, L, C)).astype(np.float32)


def _y(n=N):
    return pd.DataFrame({TARGET: np.arange(n) % 2, "sample_id": np.arange(n) // 4})


def _cfg(target=TARGET):
    return SimpleNamespace(
        dataset=SimpleNamespace(topology="test_topo"),
        window_extraction=SimpleNamespace(window_length=0.02, step_length_seconds=0.005),
        training=SimpleNamespace(target_label=target),
    )


def _stub_loads(monkeypatch, materialized, episode_store):
    """Make load_windowed_dataset return the given (X, y, meta) per source."""
    by_source = {"materialized": materialized, "episode_store": episode_store}

    def fake(config, source):
        return by_source[source]

    monkeypatch.setattr(vst, "load_windowed_dataset", fake)


def _meta(source, names=("a", "b", "c")):
    return {"source": source, "feature_names": list(names)}


def _run_main(capsys):
    """Run main(); return (exit code or None, stdout)."""
    code = None
    try:
        vst.main.__wrapped__(_cfg())
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr().out


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def test_task_for_uses_the_target_map(capsys):
    assert vst._task_for("y_fault_present") == "binary"
    assert vst._task_for("y_fault_line") == "multiclass"
    assert vst._task_for("y_fault_location") == "regression"
    assert capsys.readouterr().out == ""
    assert vst._task_for("y_something_new") == "binary"
    assert "not in FAULT_TARGET_TASK_TYPE; assuming 'binary'" in capsys.readouterr().out


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (np.array([0, 1, 1]), np.array([0, 1, 1]), None),
        (np.array([0, 1]), np.array([0, 1, 1]), "label count differs: 2 vs 3"),
        (np.array(["x", "y", "z"]), np.array(["x", "q", "r"]), "target differs in 2/3 rows"),
        (np.array([0.5, np.nan]), np.array([0.5, np.nan]), None),  # NaN == NaN here
        # a 0.02 regression difference must not be truncated away by an int cast
        (
            np.array([1.00, 2.0]),
            np.array([1.02, 2.0]),
            "float target differs (max delta 2.000e-02)",
        ),
        (np.array([1, 2]), np.array([1.0, 2.0]), None),
    ],
)
def test_labels_agree(a, b, expected):
    assert vst._labels_agree(a, b) == expected


def test_load_returns_target_column_and_reports(monkeypatch, capsys):
    _stub_loads(monkeypatch, (_x(), _y(), _meta("materialized")), None)
    X, labels, meta = vst._load(_cfg(), "materialized")
    assert X.shape == (N, L, C)
    np.testing.assert_array_equal(labels, np.arange(N) % 2)
    assert meta["source"] == "materialized"
    assert "[materialized] load()" in capsys.readouterr().out


def test_load_refuses_a_missing_target(monkeypatch):
    _stub_loads(monkeypatch, (_x(), _y(), _meta("materialized")), None)
    with pytest.raises(SystemExit, match="target_label 'y_missing' missing"):
        vst._load(_cfg("y_missing"), "materialized")


@pytest.mark.parametrize(
    "task_type, labels",
    [
        ("binary", np.arange(N) % 2),
        ("multiclass", np.array(["a", "b", "c", "d"] * (N // 4))),
        ("regression", np.linspace(0.0, 1.0, N)),
    ],
)
def test_train_is_reproducible_and_bounded_by_steps(task_type, labels):
    run = functools.partial(
        vst._train,
        _x(),
        labels,
        task_type=task_type,
        steps=3,
        batch_size=8,
        device=torch.device("cpu"),
    )
    first, second = run(), run()
    assert first["n_batches"] == 3 and len(first["digests"]) == 3
    assert first["n_channels"] == C
    assert np.all(np.isfinite(first["losses"]))
    assert first["losses"] == second["losses"]
    assert first["digests"] == second["digests"]
    assert len(set(first["digests"])) == 3  # one digest per distinct batch


def test_train_lets_the_loader_derive_the_worker_count(_cpu_no_workers_and_restore_torch):
    vst._train(
        _x(),
        np.arange(N) % 2,
        task_type="binary",
        steps=1,
        batch_size=8,
        device=torch.device("cpu"),
    )
    assert _cpu_no_workers_and_restore_torch == [None]


def test_tiny_net_output_shape():
    net = vst.TinyNet(in_channels=C, n_out=4)
    assert net(torch.zeros(5, C, L)).shape == (5, 4)


# --------------------------------------------------------------------------- #
# main(): verdicts
# --------------------------------------------------------------------------- #


def test_identical_sources_pass(monkeypatch, capsys):
    X, y = _x(), _y()
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X.copy(), y, _meta("episode_store")))
    code, out = _run_main(capsys)
    assert code is None
    assert "feature_names    : identical (3 channels)" in out
    assert f"shape            : {(N, L, C)} (identical)" in out
    assert "data fed to model            : bit-identical across all 3 batches" in out
    assert "PASS: identical data and an identical loss trajectory" in out
    assert torch.are_deterministic_algorithms_enabled()  # requested by main()


def test_same_backend_twice_is_not_a_comparison(monkeypatch, capsys):
    X, y = _x(), _y()
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X, y, _meta("materialized")))
    code, out = _run_main(capsys)
    assert code == 1
    assert "FAILED before training:" in out
    assert "both loads resolved to source='materialized'" in out


def test_disagreeing_sources_fail_before_training(monkeypatch, capsys):
    trained = []
    monkeypatch.setattr(vst, "_train", lambda *a, **k: trained.append(1))
    y_e = _y()
    y_e.loc[0, TARGET] = 1
    _stub_loads(
        monkeypatch,
        (_x(), _y(), _meta("materialized")),
        (_x()[:, :, :2], y_e, _meta("episode_store", names=("a", "b"))),
    )
    code, out = _run_main(capsys)
    assert code == 1
    assert "feature_names differ between sources" in out
    assert f"shape differs: {(N, L, C)} vs {(N, L, 2)}" in out
    assert f"target differs in 1/{N} rows" in out
    assert trained == []


def test_no_training_step_is_a_failure(monkeypatch, capsys):
    monkeypatch.setenv("VALIDATE_BATCH", str(N + 1))  # drop_last leaves no batch
    X, y = _x(), _y()
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X, y, _meta("episode_store")))
    code, out = _run_main(capsys)
    assert code == 1
    assert "no optimizer steps ran (materialized=0 batches, episode_store=0)" in out


def test_different_data_is_caught_in_the_training_loop(monkeypatch, capsys):
    X, y = _x(), _y()
    X_e = X.copy()
    X_e[9] += 1.0  # second batch only
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X_e, y, _meta("episode_store")))
    code, out = _run_main(capsys)
    assert code == 1
    assert "data fed to the model differs, first at batch 1" in out


def _result(losses, digests=("d0", "d1"), n_channels=C):
    return {
        "losses": list(losses),
        "digests": list(digests),
        "samples_per_s": 100.0,
        "n_channels": n_channels,
        "n_batches": len(losses),
    }


@pytest.mark.parametrize(
    "res_m, res_e, code, expected",
    [
        (
            _result([0.7, 0.6]),
            _result([0.7, 0.6 + 1e-7]),
            None,
            [
                "equal within tolerance (max delta 1.000e-07, NOT bit-identical)",
                "PASS (with caveat)",
            ],
        ),
        (
            _result([0.7, 0.6]),
            _result([0.7, 0.5]),
            1,
            ["loss trajectories differ beyond tolerance (max delta 1.000e-01)", "FAILED:"],
        ),
        (
            _result([0.7, float("nan")]),
            _result([0.7, 0.6]),
            1,
            ["the toy model diverged", "not comparable (see divergence above)"],
        ),
        (
            _result([0.7, 0.6]),
            _result([0.7, 0.6], n_channels=C + 1),
            1,
            [f"channel count differs: {C} vs {C + 1}"],
        ),
    ],
)
def test_training_loop_verdicts(monkeypatch, capsys, res_m, res_e, code, expected):
    X, y = _x(), _y()
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X, y, _meta("episode_store")))
    results = iter([res_m, res_e])
    monkeypatch.setattr(vst, "_train", lambda *a, **k: next(results))
    got_code, out = _run_main(capsys)
    assert got_code == code
    for line in expected:
        assert line in out


def test_batch_count_mismatch_is_reported_not_raised(monkeypatch, capsys):
    X, y = _x(), _y()
    _stub_loads(monkeypatch, (X, y, _meta("materialized")), (X, y, _meta("episode_store")))
    results = iter([_result([0.7, 0.6]), _result([0.7, 0.6, 0.5], digests=("d0", "d1", "d2"))])
    monkeypatch.setattr(vst, "_train", lambda *a, **k: next(results))
    code, out = _run_main(capsys)
    assert code == 1
    assert "batch count differs: 2 vs 3" in out
