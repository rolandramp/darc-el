"""Tests for compose.yml, read as text: they need no Docker and no .env."""

import re
from pathlib import Path

_COMPOSE = Path(__file__).resolve().parents[2] / "compose.yml"


def test_the_ui_container_runs_with_debug_off_unless_env_turns_it_on():
    entries = re.findall(
        r"^\s*- DJANGO_DEBUG=(.*)$", _COMPOSE.read_text(encoding="utf-8"), re.MULTILINE
    )

    # compose always sets the variable, so the UI's own default does not count in the container.
    assert entries == ["${DJANGO_DEBUG:-false}"]
