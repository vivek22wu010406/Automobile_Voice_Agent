"""Shared pytest fixtures."""

import pytest

from backend.integrations.claude_client import ClaudeClient


@pytest.fixture(autouse=True)
def _state_note_off_by_default(request, monkeypatch):
    """Most scripted Claude fakes answer based on `messages[-1]` being the customer's text.

    The per-turn CONVERSATION STATE note is appended after that message as a `system` message when
    the configured model supports it (it does for the .env model). Tests that exercise that note
    opt in with `@pytest.mark.state_note`; all others see the previous message layout.
    """
    if request.node.get_closest_marker("state_note") is None:
        monkeypatch.setattr(ClaudeClient, "supports_system_messages", property(lambda self: False))


def pytest_configure(config):
    config.addinivalue_line("markers", "state_note: run with mid-conversation CONVERSATION STATE notes enabled")
