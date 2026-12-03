"""Shared pytest fixtures for the gridwaveforms test suite."""

import logging

import pytest


@pytest.fixture(autouse=True)
def _psp_loggers_reach_caplog(monkeypatch):
    """Let ``caplog`` see records from the package's non-propagating loggers.

    ``gridwaveforms.utils.logging.get_logger`` sets ``propagate = False`` on every
    package logger (so applications do not get duplicate lines). ``caplog``
    installs its handler on the root logger, so whether it sees those records
    depends on the pytest version: pytest >= 9.1 additionally attaches the
    handler to every non-propagating logger that exists when a test phase
    starts, pytest <= 9.0 does not. Tests asserting on ``caplog.text`` therefore
    passed under pytest 9.1 and silently captured nothing under 9.0.

    Making the package loggers propagate for the duration of each test gives
    the same, version-independent path (logger -> root -> caplog handler)
    and, because pytest 9.1 then skips them as "propagating", every record is
    captured exactly once. ``monkeypatch`` restores the library setting
    afterwards, so tests of ``get_logger`` itself still see ``propagate=False``.
    """
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if (
            (name == "gridwaveforms" or name.startswith("gridwaveforms."))
            and isinstance(logger, logging.Logger)
            and not logger.propagate
        ):
            monkeypatch.setattr(logger, "propagate", True)
    yield
