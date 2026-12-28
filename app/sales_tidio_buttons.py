"""
sales_tidio_buttons.py
======================
Tidio Flow cannot invent Decision (quick reply) buttons from an API
response — those nodes are static in the Flow editor.

So we bridge the gap in three ways the Flow / visitor can use today:

1. Cap ``quick_replies`` to a Tidio-friendly size (default 5).
2. Flatten ``button_1_label`` … ``button_5_payload`` for Flow variable mapping
   and static Decision nodes that mirror the same labels.
3. Append a numbered menu to ``reply_plain`` and resolve the visitor's next
   message ("1", "Shop this chair", …) back to the stored payload.
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional
from urllib.parse import urlparse

_MAX_BUTTONS = max(1, min(8, int(os.getenv("TIDIO_MAX_QUICK_REPLIES", "5"))))

# Lower = keep first when capping.
# Recommend results: three tiers + compare + human fill the 5-slot Tidio cap;
# email is offered as typed text via ``dropped_action_hint`` when it does not fit.
# Rateable answers: keep CSAT chips ahead of generic menu leftovers.
_PREFIX_PRIORITY: list[tuple[str, int]] = [
    ("open:", 10),
    ("tier:", 10),
    ("list_more:", 10),
    ("resume:continue", 11),
    ("resume:picks", 11),
    ("resume:", 12),
    ("compare:pick:", 13),
    ("compare:tiers:", 13),
    ("compare:recommend", 13),
    ("lead:", 14),
    ("cta:financing", 20),
    ("cta:showroom:book", 9),
    ("cta:showroom:window", 9),
    ("feedback:", 22),
    ("cta:showroom", 30),
    ("recommend:height:", 50),
    ("recommend:weight:", 50),
    ("recommend:space:", 50),
    ("recommend:doorway_fit:", 51),
    ("recommend:doorway:", 50),
    ("recommend:goal:", 50),
    ("recommend:intensity:", 55),
    ("recommend:foot:", 55),
    ("recommend:", 70),
    ("specs:", 80),
    ("stock:", 85),
    ("menu", 140),
]

# Never lead with this. Tidio's numbered menu and button_1_label used to put
# "Talk to a human" first because it was ranked higher than Recommend.
_HUMAN_PAYLOADS = frozenset({"human", "human:confirm"})

# Typed CSAT still works when Tidio drops the chips under the 5-button cap.
_FEEDBACK_TEXT_ALIASES = {
    "helpful": "feedback:up",
    "that helped": "feedback:up",
    "not helpful": "feedback:down",
    "not what i needed": "feedback:down",
}


def _item_payload(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("payload") or "").strip()
    return str(getattr(item, "payload", "") or "").strip()


def tidio_max_buttons() -> int:
    return _MAX_BUTTONS


def _priority(payload: str) -> int:
    raw = (payload or "").strip().lower()
    for prefix, rank in _PREFIX_PRIORITY:
        if raw.startswith(prefix) or raw == prefix.rstrip(":"):
            return rank
    return 100


def _open_url(payload: str) -> Optional[str]:
    raw = (payload or "").strip()
    if raw.lower().startswith("open:"):
        url = raw.split(":", 1)[1].strip()
        if url.startswith("https://"):
            return url
    if raw.lower().startswith("cta:financing:"):
        url = raw.split(":", 2)[2].strip()
        if url.startswith("https://"):
            return url
    return None


def prioritize_quick_replies(
    quick_replies: list[Any],
    *,
    limit: Optional[int] = None,
) -> list[dict[str, str]]:
    """Dedupe + rank + cap for Tidio chat."""
    cap = limit if limit is not None else _MAX_BUTTONS
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in quick_replies or []:
        if isinstance(item, dict):
            label = str(item.get("label") or "").strip()
            payload = str(item.get("payload") or "").strip()
        else:
            label = str(getattr(item, "label", "") or "").strip()
            payload = str(getattr(item, "payload", "") or "").strip()
        if not label or not payload:
            continue
        key = payload.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"label": label[:80], "payload": payload[:200]})

    human = [q for q in cleaned if q["payload"].strip().lower() in _HUMAN_PAYLOADS]
    others = [q for q in cleaned if q["payload"].strip().lower() not in _HUMAN_PAYLOADS]
    ranked = sorted(
        enumerate(others),
        key=lambda pair: (_priority(pair[1]["payload"]), pair[0]),
    )
    kept = [q for _, q in ranked]
    if human:
        kept = kept[: max(0, cap - 1)]
        kept.append(human[0])
        return kept
    return kept[:cap]


def dropped_action_hint(original: list[Any], kept: list[dict[str, str]]) -> str:
    """Plain-text fallback when Tidio had to drop a useful action chip."""
    orig = {_item_payload(item).lower() for item in original or []}
    orig.discard("")
    kept_payloads = {(btn.get("payload") or "").strip().lower() for btn in kept or []}
    lines: list[str] = []
    if any(payload.startswith("lead:") for payload in orig) and not any(
        payload.startswith("lead:") for payload in kept_payloads
    ):
        lines.append("Want these emailed? Type your email address in the chat.")
    if any(payload.startswith("compare:tiers") for payload in orig) and not any(
        payload.startswith("compare:tiers") for payload in kept_payloads
    ):
        lines.append("Reply compare to see Value vs Mid side by side.")
    if any(payload.startswith("feedback:") for payload in orig) and not any(
        payload.startswith("feedback:") for payload in kept_payloads
    ):
        lines.append("Reply helpful or not helpful if this missed.")
    return " ".join(lines)


def flatten_buttons_for_flow(buttons: list[dict[str, str]]) -> dict[str, Any]:
    """
    Flat fields Tidio Flow API Call → session variables can map 1:1.

    button_1_label / button_1_payload / button_1_url …
    button_count
    """
    out: dict[str, Any] = {"button_count": len(buttons)}
    for idx in range(1, _MAX_BUTTONS + 1):
        out[f"button_{idx}_label"] = ""
        out[f"button_{idx}_payload"] = ""
        out[f"button_{idx}_url"] = ""
    for i, btn in enumerate(buttons, start=1):
        out[f"button_{i}_label"] = btn["label"]
        out[f"button_{i}_payload"] = btn["payload"]
        url = _open_url(btn["payload"]) or ""
        out[f"button_{i}_url"] = url
    return out


def format_numbered_menu(buttons: list[dict[str, str]]) -> str:
    if not buttons:
        return ""
    lines = ["", "—", "Tap a choice below, or reply with the number:"]
    for i, btn in enumerate(buttons, start=1):
        lines.append(f"{i}) {btn['label']}")
    return "\n".join(lines)


def append_numbered_menu(reply_plain: str, buttons: list[dict[str, str]]) -> str:
    menu = format_numbered_menu(buttons)
    if not menu:
        return (reply_plain or "").strip()
    base = (reply_plain or "").rstrip()
    # Avoid duplicating if we already appended once.
    if "reply with the number:" in base.lower():
        return base
    return f"{base}{menu}"


# Must match ``prioritize_quick_replies(_menu_quick_replies())`` numbering so
# visitors can type ``1`` even when session ``last_quick_replies`` was lost
# (common Tidio Flow bug when ``session_id`` is not passed between turns).
_DEFAULT_MENU_BUTTONS: list[dict[str, str]] = [
    {"label": "Recommend a chair", "payload": "recommend"},
    {"label": "Availability / stock", "payload": "stock"},
    {"label": "Check a price", "payload": "price"},
    {"label": "Compare two models", "payload": "compare"},
    {"label": "Talk to a human", "payload": "human"},
]


def resolve_button_choice(
    message: str,
    last_buttons: list[dict[str, str]] | None,
) -> Optional[str]:
    """
    Map a visitor tap/type back to a payload.

    Accepts:
      - exact / case-insensitive label match
      - bare number ``1`` … ``N``
      - ``1) Shop this chair`` style echoes

    If ``last_buttons`` is empty, falls back to the default main-menu order
    so ``1`` / ``1.`` still means Recommend a chair.
    """
    text = (message or "").strip()
    if not text:
        return None

    buttons = list(last_buttons or []) or list(_DEFAULT_MENU_BUTTONS)

    # Bare index: "1", "1)", "1.", "1:"
    bare = re.fullmatch(r"([1-9])[).:\s]*", text)
    if bare:
        idx = int(bare.group(1)) - 1
        if 0 <= idx < len(buttons):
            return buttons[idx]["payload"]

    # "1 and 4" on a one-answer interview step keeps the first choice instead
    # of reading the digits as a model name.
    multi = re.fullmatch(r"([1-9])\s*(?:,|&|\+|/|and|or)\s*([1-9])[.!\s]*", text, re.I)
    if multi:
        picks = [int(group) - 1 for group in multi.groups()]
        if all(0 <= idx < len(buttons) for idx in picks):
            first, second = (buttons[idx]["payload"] for idx in picks)
            if first.startswith("recommend:") and first.rsplit(":", 1)[0] == second.rsplit(":", 1)[0]:
                return first

    # "1) Shop this chair" / "1. Recommend a chair"
    numbered = re.match(r"^([1-9])[).:\-\s]+(.+)$", text)
    if numbered:
        idx = int(numbered.group(1)) - 1
        if 0 <= idx < len(buttons) and numbered.group(2).strip().casefold() == buttons[idx]['label'].casefold():
            return buttons[idx]["payload"]
        # A numbered sentence with extra requirements is customer input, not
        # a button echo whose text the router may safely discard.
        return None

    lowered = text.lower()
    for btn in buttons:
        if btn["label"].lower() == lowered:
            return btn["payload"]

    alias = _FEEDBACK_TEXT_ALIASES.get(lowered)
    if alias:
        return alias

    # Soft match: visitor typed a unique keyword from a label
    hits = [
        btn
        for btn in buttons
        if lowered in btn["label"].lower()
    ]
    if len(hits) == 1:
        return hits[0]["payload"]
    return None


def normalize_stored_buttons(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        payload = str(item.get("payload") or "").strip()
        if label and payload:
            out.append({"label": label, "payload": payload})
    return out


def is_probably_url_host(value: str) -> bool:
    try:
        parsed = urlparse(value)
        return bool(parsed.scheme and parsed.netloc)
    except Exception:
        return False
