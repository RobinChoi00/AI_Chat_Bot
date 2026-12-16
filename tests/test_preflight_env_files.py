"""Preflight must read the same env files as the backend container."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("FRESHDESK_HANDOFF_GROUP_ID", "FRESHDESK_HANDOFF_REQUESTER_ID", "FRESHDESK_HANDOFF_ADMIN_ORIGIN")


def _effective_env(tmp_path: Path) -> dict:
    # Run in a child process: importing preflight loads the checkout's .env.
    code = (
        "import json, os, sys; from pathlib import Path;"
        f"[os.environ.pop(k, None) for k in {KEYS!r}];"
        "import script.preflight as p;"
        f"[os.environ.pop(k, None) for k in {KEYS!r}];"
        "p._load_runtime_env(Path(sys.argv[1]));"
        f"print(json.dumps({{k: os.environ.get(k) for k in {KEYS!r}}}))"
    )
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_handoff_routing_in_the_host_local_file_is_seen(tmp_path):
    (tmp_path / ".env").write_text("FRESHDESK_HANDOFF_GROUP_ID=1\n", encoding="utf-8")
    (tmp_path / ".env.warranty-handoff").write_text(
        "FRESHDESK_HANDOFF_GROUP_ID=42\n"
        "FRESHDESK_HANDOFF_REQUESTER_ID=7\n"
        "FRESHDESK_HANDOFF_ADMIN_ORIGIN=https://help.example.com\n",
        encoding="utf-8",
    )
    seen = _effective_env(tmp_path)
    # Like docker compose, the later .env.warranty-handoff wins over .env.
    assert seen == {
        "FRESHDESK_HANDOFF_GROUP_ID": "42",
        "FRESHDESK_HANDOFF_REQUESTER_ID": "7",
        "FRESHDESK_HANDOFF_ADMIN_ORIGIN": "https://help.example.com",
    }


def test_missing_host_local_file_falls_back_to_dot_env(tmp_path):
    (tmp_path / ".env").write_text("FRESHDESK_HANDOFF_GROUP_ID=5\n", encoding="utf-8")
    seen = _effective_env(tmp_path)
    assert seen["FRESHDESK_HANDOFF_GROUP_ID"] == "5"
    assert seen["FRESHDESK_HANDOFF_REQUESTER_ID"] is None
