"""Data-integrity checks against the REAL windowed output on the cluster.

These wrap the shared gridwaveforms.check_windows logic (the same checks run at the
end of each windowing job). They require the cluster filesystem + real data and
are therefore marked ``data_integrity`` and EXCLUDED from CI/push/MR by the
pyproject ``addopts = -m "not data_integrity"`` setting.

Run on the cluster with::

    pytest -m data_integrity

Point at different windows roots via ``EVEMT_WINDOWS_DIR`` (colon-separated).
"""

import os

import pytest

from gridwaveforms.check_windows import check_window_set, discover_window_sets, failures

pytestmark = pytest.mark.data_integrity

WINDOWS_DIRS = list(filter(None, os.environ.get("EVEMT_WINDOWS_DIR", "").split(os.pathsep)))

_SETS = discover_window_sets(WINDOWS_DIRS)

if not _SETS:
    pytest.skip(
        f"No completed window sets found under {WINDOWS_DIRS}; set EVEMT_WINDOWS_DIR to run.",
        allow_module_level=True,
    )


@pytest.fixture(
    params=_SETS,
    ids=lambda s: os.path.basename(os.path.dirname(s[0])),
)
def window_set(request):
    """Yield (x_path, y_path) for each completed window set."""
    return request.param


def test_window_set_integrity(window_set):
    x_path, y_path = window_set
    results = check_window_set(y_path, x_path)
    bad = failures(results)
    assert not bad, "integrity violations: " + "; ".join(
        f"{r.check}: {r.detail}" for r in bad
    )
