import logging
import pytest
from gridwaveforms.utils import logging as psp_logging


def test_get_logger_returns_logger():
    logger = psp_logging.get_logger("test_logger")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test_logger"


def test_get_logger_configuration():
    # Reset logger handlers for testing properties
    logger_name = "test_config_logger"
    # Ensure fresh state if possible, though logging.getLogger caches
    logger = logging.getLogger(logger_name)
    logger.handlers = []

    logger = psp_logging.get_logger(logger_name)

    assert logger.level == logging.INFO
    assert logger.propagate is False
    assert len(logger.handlers) >= 1
    assert isinstance(logger.handlers[0], logging.StreamHandler)

    # Check formatter
    formatter = logger.handlers[0].formatter
    # We can't easily check the format string directly on some python versions/handlers easily,
    # but we can check it exists
    assert formatter is not None


def test_get_logger_idempotency():
    """Test that calling get_logger multiple times doesn't add multiple handlers"""
    logger_name = "test_idempotency"
    logger1 = psp_logging.get_logger(logger_name)
    initial_handlers = len(logger1.handlers)

    logger2 = psp_logging.get_logger(logger_name)
    assert logger1 is logger2
    assert len(logger2.handlers) == initial_handlers
