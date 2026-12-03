# src/gridwaveforms/errors.py
"""Errors that must abort a run instead of being skipped per episode.

The windowing and episode-store loops catch ``KeyError``/``ValueError`` per episode and
skip that episode. These derive from ``RuntimeError`` so they are never caught there:
they describe problems where continuing would silently produce an incomplete or wrong
dataset.
"""


class CorruptEpisodeError(RuntimeError):
    """A preprocessed episode file exists but cannot be read."""


class SamplingRateMismatchError(RuntimeError):
    """An episode's time axis is not uniform or does not match the configured rate."""
