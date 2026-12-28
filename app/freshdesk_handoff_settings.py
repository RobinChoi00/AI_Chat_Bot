"""Freshdesk human-handoff settings, read from the environment.

Standard library only: script/preflight.py runs this with the host's python3
before the release images exist, and warranty_handoff_delivery uses the same
checks at delivery time, so a release cannot pass preflight with settings the
worker would reject.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class HandoffRouting:
    api_url: str
    api_key: str
    requester_id: int
    group_id: int
    portal: str


def positive_id(value: object) -> int | None:
    if type(value) is int:
        return value if 0 < value < 2**63 else None
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value):
        return int(value) or None
    return None


def handoff_channel() -> str:
    """The channel new handoff jobs use: Freshdesk unless SMTP is chosen."""
    return "freshdesk" if os.getenv("WARRANTY_HANDOFF_CHANNEL", "freshdesk").strip().lower() == "freshdesk" else "smtp"


def create_switch_on() -> bool:
    # The legacy tenant-wide create switch is also the emergency stop for the
    # explicitly selected internal channel; do not silently reroute its jobs.
    return os.getenv("WARRANTY_FRESHDESK_CREATE_CASE", "1") == "1"


def _helpdesk_host() -> str | None:
    # Refuse arbitrary hosts, redirect forwarding, and customer-provided URLs.
    host_value = os.getenv("FRESHDESK_DOMAIN", "").strip()
    parsed = urlparse(host_value if "://" in host_value else f"https://{host_value}")
    host = (parsed.hostname or "").lower()
    if host and "." not in host:
        host += ".freshdesk.com"
    if not (
        parsed.scheme == "https"
        and not parsed.username and not parsed.password
        and not parsed.params and not parsed.query and not parsed.fragment
        and parsed.path in {"", "/"}
        and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.freshdesk\.com", host)
        and ":" not in parsed.netloc
    ):
        return None
    return host


def routing_problems() -> list[str]:
    """Each setting that keeps Freshdesk handoffs from being created; empty when ready."""
    if not create_switch_on():
        return ["WARRANTY_FRESHDESK_CREATE_CASE is not 1, so Freshdesk handoff creation is switched off"]
    problems = []
    if _helpdesk_host() is None:
        problems.append("FRESHDESK_DOMAIN must be a <name>.freshdesk.com host with no path, port or credentials")
    if not os.getenv("FRESHDESK_API_KEY", "").strip():
        problems.append("FRESHDESK_API_KEY is empty")
    for key in ("FRESHDESK_HANDOFF_GROUP_ID", "FRESHDESK_HANDOFF_REQUESTER_ID"):
        if positive_id(os.getenv(key, "").strip()) is None:
            problems.append(f"{key} must be a positive numeric Freshdesk id")
    portal = os.getenv("FRESHDESK_HANDOFF_ADMIN_ORIGIN", "").strip().rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+", portal):
        problems.append("FRESHDESK_HANDOFF_ADMIN_ORIGIN must be an https:// origin with no path or port")
    return problems


def load_routing() -> HandoffRouting | None:
    """The validated routing, or None when any setting is missing or unsafe."""
    if routing_problems():
        return None
    host = _helpdesk_host()
    requester_id = positive_id(os.getenv("FRESHDESK_HANDOFF_REQUESTER_ID", "").strip())
    group_id = positive_id(os.getenv("FRESHDESK_HANDOFF_GROUP_ID", "").strip())
    if host is None or requester_id is None or group_id is None:
        return None
    return HandoffRouting(
        api_url=f"https://{host}/api/v2/tickets",
        api_key=os.getenv("FRESHDESK_API_KEY", "").strip(),
        requester_id=requester_id,
        group_id=group_id,
        portal=os.getenv("FRESHDESK_HANDOFF_ADMIN_ORIGIN", "").strip().rstrip("/"),
    )
