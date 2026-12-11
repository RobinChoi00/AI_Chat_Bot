"""Preflight blocks a release whose Freshdesk handoff routing the worker would reject."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import freshdesk_handoff_settings as settings

ROOT = Path(__file__).resolve().parents[1]
READY = {
    "WARRANTY_HANDOFF_CHANNEL": "freshdesk",
    "WARRANTY_FRESHDESK_CREATE_CASE": "1",
    "FRESHDESK_DOMAIN": "synthetic-helpdesk.freshdesk.com",
    "FRESHDESK_API_KEY": "synthetic-api-secret",
    "FRESHDESK_HANDOFF_GROUP_ID": "321098765432",
    "FRESHDESK_HANDOFF_REQUESTER_ID": "123456789012",
    "FRESHDESK_HANDOFF_ADMIN_ORIGIN": "https://help.example.test",
}


@pytest.fixture
def ready(monkeypatch):
    for key, value in READY.items():
        monkeypatch.setenv(key, value)


def test_complete_routing_has_no_problems(ready):
    assert settings.routing_problems() == []
    routing = settings.load_routing()
    assert routing.api_url == "https://synthetic-helpdesk.freshdesk.com/api/v2/tickets"
    assert (routing.group_id, routing.requester_id) == (321098765432, 123456789012)


@pytest.mark.parametrize("key,value,named", [
    ("FRESHDESK_HANDOFF_GROUP_ID", "", "FRESHDESK_HANDOFF_GROUP_ID"),
    ("FRESHDESK_HANDOFF_REQUESTER_ID", "0", "FRESHDESK_HANDOFF_REQUESTER_ID"),
    ("FRESHDESK_HANDOFF_ADMIN_ORIGIN", "https://help.example.test@outside.test", "FRESHDESK_HANDOFF_ADMIN_ORIGIN"),
    ("FRESHDESK_DOMAIN", "https://evil.example.com", "FRESHDESK_DOMAIN"),
    ("FRESHDESK_API_KEY", " ", "FRESHDESK_API_KEY"),
])
def test_each_unusable_setting_is_named_and_blocks_routing(ready, monkeypatch, key, value, named):
    monkeypatch.setenv(key, value)
    problems = settings.routing_problems()
    assert len(problems) == 1 and named in problems[0]
    assert settings.load_routing() is None


def test_delivery_health_uses_the_same_checks(ready, monkeypatch):
    from warranty_handoff_delivery import freshdesk_handoff_health

    assert freshdesk_handoff_health()["settings_present"] is True
    monkeypatch.setenv("FRESHDESK_HANDOFF_GROUP_ID", "")
    assert freshdesk_handoff_health() == {
        "new_job_channel": "freshdesk", "settings_present": False, "acceptance_is_staff_confirmation": False,
    }


def _preflight_lines(**overrides: str) -> list[str]:
    # Every Freshdesk key is set explicitly, so a developer .env cannot fill one in.
    env = {**os.environ, **READY, **overrides}
    result = subprocess.run(
        [sys.executable, str(ROOT / "script" / "preflight.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    return [line for line in (result.stdout + result.stderr).splitlines() if "handoff" in line.lower()]


def test_preflight_fails_on_missing_handoff_routing():
    lines = _preflight_lines(FRESHDESK_HANDOFF_GROUP_ID="", FRESHDESK_HANDOFF_ADMIN_ORIGIN="")
    assert any(line.startswith("ERROR: Freshdesk handoff routing: FRESHDESK_HANDOFF_GROUP_ID") for line in lines), lines
    assert any("FRESHDESK_HANDOFF_ADMIN_ORIGIN" in line for line in lines), lines


def test_preflight_accepts_complete_routing_or_the_smtp_channel():
    assert _preflight_lines() == []
    assert _preflight_lines(WARRANTY_HANDOFF_CHANNEL="smtp", FRESHDESK_HANDOFF_GROUP_ID="") == []


def test_preflight_warns_when_the_emergency_stop_is_on():
    lines = _preflight_lines(WARRANTY_FRESHDESK_CREATE_CASE="0", FRESHDESK_HANDOFF_GROUP_ID="")
    assert len(lines) == 1 and lines[0].startswith("WARNING: WARRANTY_FRESHDESK_CREATE_CASE is not 1"), lines
