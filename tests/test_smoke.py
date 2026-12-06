"""Minimal smoke test for the U0.1 project foundation."""

import brasswork


def test_package_imports() -> None:
    """Verify the brasswork package can be imported."""
    assert hasattr(brasswork, "__version__")
