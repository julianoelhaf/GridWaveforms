"""Public names retained by the original decision-window modules."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("module", "exports"),
    [
        ("create_windows", {"create_windows"}),
        ("example", {"build_example", "inspect", "main"}),
        ("local_view", {
            "DEFAULT_CHANNEL_ORDER", "LocalViewLayout", "build_local_view_layout",
            "convert_block_to_local", "expand_labels_to_local",
        }),
    ],
)
def test_public_exports(module, exports):
    api = import_module(f"gridwaveforms.{module}")
    assert set(api.__all__) == exports
    assert all(hasattr(api, name) for name in exports)
