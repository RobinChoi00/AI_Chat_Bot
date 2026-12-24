"""Second opinion on turns the rules sent toward a person (shadow mode).

The regex router is confident even when it is wrong: "your phone lines are not
working" once got a Warranty submit offer. This module asks the router model
which label it would pick for the same turn and records whether the two agree.

It changes nothing a customer sees. The check runs after the reply is sent, and
the row keeps labels and a pointer to the logged customer message, never the
message text, so the retention purge that removes sales_messages also removes
what a reviewer can read here.

``SALES_ROUTE_CHECK``: ``shadow`` (default) records; ``off`` disables.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Optional

from sqlalchemy import Boolean, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from warranty_models import Base, _engine, _now_cst, warranty_db_session

logger = logging.getLogger(__name__)

# Routes where a wrong rule costs the customer an answer: a Warranty or parts
# offer, an order change or cancellation, or a person instead of a reply.
CHECKED_INTENTS = frozenset({
    "warranty_redirect", "parts_technician", "cancel_refund", "order_change", "human",
})

# Labels in the same group lead to the same team, so they count as agreement.
_GROUPS = {
    "warranty_redirect": "service", "parts_technician": "service",
    "cancel_refund": "order", "order_change": "order", "order_status": "order",
    "human": "human",
}
LABELS = (
    "warranty_redirect", "parts_technician", "cancel_refund", "order_change", "order_status",
    "human", "contact", "policy", "price", "stock", "specs", "recommend", "compare",
    "discount", "eta_shipping", "greeting", "unclear",
)

_PROMPT = """You review routing in a massage-chair storefront sales chat.

Pick the single best label for the CUSTOMER MESSAGE. Use the BOT'S PREVIOUS
MESSAGE only to understand short replies.

- warranty_redirect: a chair the customer owns is broken, faulty, or needs service
- parts_technician: wants replacement parts or a technician visit for an owned chair
- cancel_refund: wants to cancel, return, or refund an order
- order_change: wants to change an existing order (address, color, model)
- order_status: asks where an existing order or delivery is
- human: explicitly asks for a person
- contact: wants our phone number or email, or cannot reach us by phone
- policy: asks about store policy before or without a problem (warranty terms,
  returns, delivery options, showroom, haul-away, financing)
- price, stock, specs, recommend, compare, discount, eta_shipping: shopping questions
- greeting: a greeting, thanks, or goodbye
- unclear: genuinely cannot tell

Reply with JSON only: {"label": "<label>", "confidence": "high"|"low"}
"""


class SalesRouteCheck(Base):
    """Labels only; the customer's words stay in sales_messages."""

    __tablename__ = "sales_route_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    user_message_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    routed_intent: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    handoff: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    model_label: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    model_confidence: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    agrees: Mapped[Optional[bool]] = mapped_column(Boolean, index=True, nullable=True)
    failed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)


Base.metadata.create_all(bind=_engine, tables=[SalesRouteCheck.__table__])


def enabled() -> bool:
    return (os.environ.get("SALES_ROUTE_CHECK", "shadow").strip().lower() == "shadow"
            and bool(os.environ.get("OPENAI_API_KEY")))


def should_check(reply: Any, message: str) -> bool:
    """A typed customer turn that the rules routed toward a person."""
    if not enabled() or not (message or "").strip():
        return False
    return reply.intent in CHECKED_INTENTS or bool(reply.handoff)


def same_route(routed: str, label: str) -> bool:
    return routed == label or (_GROUPS.get(routed) is not None and _GROUPS.get(routed) == _GROUPS.get(label))


def ask_model(message: str, previous_reply: str = "") -> Optional[tuple[str, str]]:
    """The router model's (label, confidence), or None when it cannot answer."""
    from sales_intent_fallback import _openai_client

    client = _openai_client()
    if client is None:
        return None
    try:
        from config import ROUTER_MODEL

        from app.model_runtime import create_completion
        response = create_completion(
            client, model=ROUTER_MODEL, role="router", temperature=0, json_mode=True,
            messages=[
                {"role": "system", "content": "You are a strict intent classifier. Never answer the customer."},
                {"role": "user", "content": (f"{_PROMPT}\nBOT'S PREVIOUS MESSAGE:\n{(previous_reply or '(none)')[:400]}\n\n"
                                             f"CUSTOMER MESSAGE:\n{message[:1000]}")},
            ],
        )
        parsed = json.loads((response.choices[0].message.content or "").strip())
    except Exception as exc:  # network, quota, or parse failure
        logger.warning("sales route check failed: %s", type(exc).__name__)
        return None
    if not isinstance(parsed, dict):
        return None
    label = str(parsed.get("label") or "").strip().lower()
    confidence = str(parsed.get("confidence") or "low").strip().lower()
    if label not in LABELS:
        return None
    return label, ("high" if confidence == "high" else "low")


def record_route_check(*, session_id: str, user_message_id: Optional[int], message: str,
                       routed_intent: str, handoff: bool, previous_reply: str = "") -> None:
    """Background task: ask the model and store the verdict. Never raises."""
    try:
        verdict = ask_model(message, previous_reply)
        row = SalesRouteCheck(session_id=session_id, user_message_id=user_message_id,
                              routed_intent=routed_intent, handoff=bool(handoff), failed=verdict is None)
        if verdict is not None:
            row.model_label, row.model_confidence = verdict
            row.agrees = same_route(routed_intent, verdict[0])
        with warranty_db_session() as db:
            db.add(row)
    except Exception as exc:  # shadow mode must never affect the chat
        logger.warning("sales route check not recorded: %s", type(exc).__name__)


def schedule_route_check(background_tasks: Any, *, reply: Any, message: str, session_id: str,
                         user_message_id: Optional[int], recent_turns: Any) -> None:
    """Queue the shadow check for a turn; every chat channel calls this one hook."""
    if not should_check(reply, message):
        return
    previous = next((turn.get("content", "") for turn in reversed(recent_turns or [])
                     if isinstance(turn, dict) and turn.get("role") == "assistant"), "")
    task = dict(session_id=session_id, user_message_id=user_message_id, message=message,
                routed_intent=reply.intent, handoff=reply.handoff, previous_reply=str(previous))
    if background_tasks is None:
        # Already running after the response (Tidio ticket events).
        record_route_check(**task)
    else:
        background_tasks.add_task(record_route_check, **task)


def summarize(*, days: int = 14, limit: int = 50) -> dict[str, Any]:
    """Agreement counts plus the latest confident disagreements, with the
    customer message while sales_messages still holds it."""
    from sales_models import SalesMessage, SalesSession

    since = _now_cst() - timedelta(days=days)
    with warranty_db_session() as db:
        rows = (db.query(SalesRouteCheck).filter(SalesRouteCheck.created_at >= since)
                .order_by(SalesRouteCheck.id.desc()).all())
        disagreements = [row for row in rows if row.agrees is False and row.model_confidence == "high"]
        ids = [row.user_message_id for row in disagreements[:limit] if row.user_message_id]
        texts = dict(db.query(SalesMessage.id, SalesMessage.content).filter(SalesMessage.id.in_(ids)).all()) if ids else {}
        sessions = {row.session_id for row in disagreements[:limit]}
        # The admin history page opens a Sales conversation by its sales_sessions row id.
        records = dict(db.query(SalesSession.session_id, SalesSession.id)
                       .filter(SalesSession.session_id.in_(sessions)).all()) if sessions else {}
        pairs = Counter(f"{row.routed_intent} -> {row.model_label}" for row in disagreements)
        return {
            "days": days,
            "checked": len(rows),
            "failed": sum(1 for row in rows if row.failed),
            "agreed": sum(1 for row in rows if row.agrees is True),
            "disagreed": sum(1 for row in rows if row.agrees is False),
            "disagreed_high_confidence": len(disagreements),
            "by_route": dict(Counter(row.routed_intent for row in rows)),
            "disagreement_pairs": dict(pairs.most_common()),
            "recent_disagreements": [
                {"created_at": row.created_at.isoformat() if row.created_at else None,
                 "session_id": row.session_id, "session_record_id": records.get(row.session_id),
                 "routed_intent": row.routed_intent,
                 "model_label": row.model_label, "handoff": row.handoff,
                 "customer_message": texts.get(row.user_message_id)}
                for row in disagreements[:limit]
            ],
        }
