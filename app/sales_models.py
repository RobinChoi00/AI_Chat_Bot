"""
sales_models.py
===============
SQLAlchemy tables backing the Sales AI (Tidio) chat.

Reuses the same SQLite file (``chat_history.db``) and the shared ``Base`` +
engine exported by ``warranty_models``, so migrations happen in one place and
we don't fork DB state between chat surfaces.

Tables
------
  sales_sessions  – one row per customer conversation (Tidio visitor)
  sales_messages  – append-only log of user + assistant turns
  sales_leads     – lead capture for human handoff / follow-up

Design notes
------------
- ``session_id`` is the primary identifier — it stays stable across page
  reloads and is the token Tidio can persist in the visitor's cookie/session.
- ``last_intent`` on the session table is a cache used by the admin dashboard;
  the authoritative per-message intent lives on ``sales_messages.intent``.
- Lead capture is *decoupled* from messages so we can list leads without
  scanning conversation history.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional, cast

from sqlalchemy import DateTime, Float, Integer, String, Text, inspect
from sqlalchemy.orm import Mapped, mapped_column

from warranty_models import Base, _engine, _now_cst, warranty_db_session


class SalesSession(Base):
    """One row per Tidio (or other channel) sales conversation."""

    __tablename__ = "sales_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    tidio_visitor_id: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)
    channel: Mapped[Optional[str]] = mapped_column(String, index=True, default="tidio")  # tidio | web | test
    domain: Mapped[Optional[str]] = mapped_column(String, index=True, default="unknown")

    # Convenience mirrors of the latest classifier / handoff state.
    last_intent: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)
    last_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[Optional[str]] = mapped_column(String, index=True, default="active")  # active | handoff | closed

    contact_email: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    contact_phone: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # Anything we want to persist without a schema migration (buttons chosen,
    # last recommendation set, remembered model, etc.).
    collected_data: Mapped[Optional[str]] = mapped_column(Text, default="{}")

    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, onupdate=_now_cst)

    def get_collected(self) -> dict:
        try:
            raw = cast(str, self.collected_data) or "{}"
            return json.loads(raw)
        except (TypeError, ValueError):
            return {}

    def set_collected(self, key: str, value) -> None:
        data = self.get_collected()
        data[key] = value
        self.collected_data = json.dumps(data)

    def to_dict(self) -> dict:
        return {
            "session_id":       self.session_id,
            "tidio_visitor_id": self.tidio_visitor_id,
            "channel":          self.channel,
            "domain":           self.domain,
            "last_intent":      self.last_intent,
            "last_message":     self.last_message,
            "status":           self.status,
            "contact_email":    self.contact_email,
            "contact_phone":    self.contact_phone,
            "collected_data":   self.get_collected(),
            "created_at":       self.created_at.isoformat() if self.created_at else None,
            "updated_at":       self.updated_at.isoformat() if self.updated_at else None,
        }


class SalesMessage(Base):
    """Append-only chat log — one row per user or assistant turn."""

    __tablename__ = "sales_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)
    handoff: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)  # None | intent label
    tools_used: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON list
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)

    def to_dict(self) -> dict:
        try:
            tools = json.loads(cast(str, self.tools_used)) if self.tools_used else []
        except (TypeError, ValueError):
            tools = []
        return {
            "id":         self.id,
            "session_id": self.session_id,
            "role":       self.role,
            "content":    self.content,
            "intent":     self.intent,
            "handoff":    self.handoff,
            "tools_used": tools,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SalesLead(Base):
    """Contact info captured for a human handoff or follow-up."""

    __tablename__ = "sales_leads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    domain: Mapped[Optional[str]] = mapped_column(String, index=True, default="unknown")
    interest_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reason: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)  # discount | eta | human | ...
    forwarded: Mapped[Optional[str]] = mapped_column(String, index=True, default="pending")  # pending | sent | failed
    forwarded_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, onupdate=_now_cst)

    def to_dict(self) -> dict:
        return {
            "id":               self.id,
            "session_id":       self.session_id,
            "email":            self.email,
            "phone":            self.phone,
            "domain":           self.domain,
            "interest_summary": self.interest_summary,
            "reason":           self.reason,
            "forwarded":        self.forwarded,
            "forwarded_error":  self.forwarded_error,
            "created_at":       self.created_at.isoformat() if self.created_at else None,
            "updated_at":       self.updated_at.isoformat() if self.updated_at else None,
        }


class SalesFeedback(Base):
    """Thumbs up/down a shopper gave on a specific answer.

    Without this the funnel could show that an answer was delivered but never
    whether it landed, which is the difference between activity and quality.
    """

    __tablename__ = "sales_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    rating: Mapped[str] = mapped_column(String, index=True, nullable=False)  # helpful | not_helpful
    intent: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)  # what was rated
    domain: Mapped[Optional[str]] = mapped_column(String, index=True, default="unknown")
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)

    def to_dict(self) -> dict:
        return {
            "id":         self.id,
            "session_id": self.session_id,
            "rating":     self.rating,
            "intent":     self.intent,
            "domain":     self.domain,
            "comment":    self.comment,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SalesConversion(Base):
    """A Shopify order associated with a prior same-store conversation.

    Payment/refund evidence is separate from attribution; an associated order
    does not establish that the conversation caused a purchase.
    """

    __tablename__ = "sales_conversions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    shopify_order_id: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    order_number: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)  # None = unattributed
    email: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)
    domain: Mapped[Optional[str]] = mapped_column(String, index=True, default="unknown")
    total_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # original order currency
    currency: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    financial_status: Mapped[str] = mapped_column(String, nullable=False, default="unknown", server_default="unknown")
    refunded_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True, default=0.0)
    net_paid_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cancelled_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    lifecycle_updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)  # naive UTC
    refund_events: Mapped[str] = mapped_column(Text, nullable=False, default="{}", server_default="{}")
    matched_by: Mapped[Optional[str]] = mapped_column(String, index=True, nullable=True)  # session_email | lead_email
    ordered_at: Mapped[Optional[datetime]] = mapped_column(DateTime, index=True, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_now_cst, index=True)

    def to_dict(self) -> dict:
        return {
            "id":               self.id,
            "shopify_order_id": self.shopify_order_id,
            "order_number":     self.order_number,
            "session_id":       self.session_id,
            "domain":           self.domain,
            "total_usd":        self.total_usd,
            "total_amount":     self.total_amount,
            "currency":         self.currency,
            "financial_status": self.financial_status,
            "refunded_amount":  self.refunded_amount,
            "net_paid_amount":  self.net_paid_amount,
            "cancelled_at":     self.cancelled_at.isoformat() if self.cancelled_at else None,
            "matched_by":       self.matched_by,
            "ordered_at":       self.ordered_at.isoformat() if self.ordered_at else None,
            "created_at":       self.created_at.isoformat() if self.created_at else None,
        }


Base.metadata.create_all(bind=_engine)


def ensure_sales_conversion_schema(engine) -> None:
    """Add lifecycle fields without treating historical orders as paid.

    Existing conversion rows remain financial_status=unknown. Their legacy
    total_usd values are retained for audit, and revenue reporting excludes
    them until an authenticated Shopify lifecycle update supplies evidence.
    """
    if engine.dialect.name != "sqlite":
        return
    additions = {
        "total_amount": "FLOAT",
        "financial_status": "VARCHAR NOT NULL DEFAULT 'unknown'",
        "refunded_amount": "FLOAT",
        "net_paid_amount": "FLOAT",
        "cancelled_at": "DATETIME",
        "lifecycle_updated_at": "DATETIME",
        "refund_events": "TEXT NOT NULL DEFAULT '{}'",
    }
    with engine.begin() as connection:
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        columns = {column["name"] for column in inspect(connection).get_columns("sales_conversions")}
        for name, sql_type in additions.items():
            if name not in columns:
                connection.exec_driver_sql(f"ALTER TABLE sales_conversions ADD COLUMN {name} {sql_type}")


ensure_sales_conversion_schema(_engine)


# ---------------------------------------------------------------------------
# Small helpers used by the router / agent
# ---------------------------------------------------------------------------


def get_or_create_session(
    session_id: str,
    *,
    domain: str = "unknown",
    channel: str = "tidio",
    tidio_visitor_id: Optional[str] = None,
) -> SalesSession:
    """Idempotent session upsert."""
    with warranty_db_session() as db:
        session = (
            db.query(SalesSession)
            .filter(SalesSession.session_id == session_id)
            .one_or_none()
        )
        if session is None:
            session = SalesSession(
                session_id=session_id,
                domain=domain,
                channel=channel,
                tidio_visitor_id=tidio_visitor_id,
            )
            db.add(session)
            db.flush()
            from customer_journey import register_conversation
            register_conversation(db, surface='sales', conversation_id=str(session.id),
                                  session_id=session_id, domain=domain, is_new=True)
        else:
            # Update mutable fields if the caller provided them.
            if domain and domain != "unknown":
                session.domain = domain
            if channel and channel != "tidio":
                session.channel = channel
            if tidio_visitor_id and session.tidio_visitor_id != tidio_visitor_id:
                session.tidio_visitor_id = tidio_visitor_id
        db.expunge(session)
        return session


def record_message(
    session_id: str,
    *,
    role: str,
    content: str,
    intent: Optional[str] = None,
    handoff: Optional[str] = None,
    tools_used: Optional[list[str]] = None,
) -> Optional[int]:
    """Append a message to the sales_messages log and return its row id."""
    with warranty_db_session() as db:
        row = SalesMessage(
            session_id=session_id,
            role=role,
            content=content,
            intent=intent,
            handoff=handoff,
            tools_used=json.dumps(tools_used or []),
        )
        db.add(row)
        db.flush()
        return row.id


def recent_messages(session_id: str, *, limit: int = 6) -> list[dict]:
    """Latest logged turns for this session, oldest first."""
    with warranty_db_session() as db:
        rows = (
            db.query(SalesMessage.role, SalesMessage.content)
            .filter(SalesMessage.session_id == session_id)
            .order_by(SalesMessage.id.desc())
            .limit(limit)
            .all()
        )
    return [{"role": role, "content": content} for role, content in reversed(rows)]


def record_feedback(
    session_id: str,
    *,
    rating: str,
    intent: Optional[str] = None,
    domain: str = "unknown",
    comment: Optional[str] = None,
) -> Optional[int]:
    """Store a thumbs up/down. Returns the row id, or None for a bad rating."""
    normalized = (rating or "").strip().lower()
    if normalized not in {"helpful", "not_helpful"}:
        return None
    with warranty_db_session() as db:
        row = SalesFeedback(
            session_id=session_id,
            rating=normalized,
            intent=(intent or None),
            domain=domain or "unknown",
            comment=(comment or None),
        )
        db.add(row)
        db.flush()
        return int(row.id)


def update_session_last_intent(
    session_id: str,
    *,
    intent: str,
    last_message: str,
    status: Optional[str] = None,
) -> None:
    with warranty_db_session() as db:
        row = (
            db.query(SalesSession)
            .filter(SalesSession.session_id == session_id)
            .one_or_none()
        )
        if row is None:
            return
        row.last_intent = intent
        row.last_message = last_message[:2000]
        if status:
            row.status = status


def get_session_collected(session_id: str) -> dict:
    with warranty_db_session() as db:
        row = (
            db.query(SalesSession)
            .filter(SalesSession.session_id == session_id)
            .one_or_none()
        )
        if row is None:
            return {}
        return row.get_collected()


def merge_session_collected(session_id: str, patch: dict) -> dict:
    """Shallow-merge ``patch`` into ``collected_data`` and return the new dict."""
    with warranty_db_session() as db:
        row = (
            db.query(SalesSession)
            .filter(SalesSession.session_id == session_id)
            .one_or_none()
        )
        if row is None:
            return dict(patch or {})
        data = row.get_collected()
        for key, value in (patch or {}).items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                merged = dict(data[key])
                merged.update(value)
                data[key] = merged
            else:
                data[key] = value
        row.collected_data = json.dumps(data)
        return data
