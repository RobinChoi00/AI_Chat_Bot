"""Durable delivery of warranty evidence and contact notifications.

Jobs contain database references, not copied customer messages, email addresses,
attachments, or credentials. A bounded lease recovers interrupted workers. SMTP
delivery is at least once: an interruption after SMTP accepts a message and
before the database commit can cause a retry. Only a confirmed send marks the
evidence as emailed.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint, and_, func, or_, text
from sqlalchemy.orm import Mapped, mapped_column

from warranty_models import Base, WarrantyEvidence, WarrantyTicket, WarrantyTurn, warranty_db_session

logger = logging.getLogger(__name__)

MAX_NOTIFICATION_ATTEMPTS = 8
NOTIFICATION_LEASE_SECONDS = 600
_RETRY_DELAYS = (10, 30, 60, 300, 900, 3600, 21600, 86400)
_KINDS = frozenset({"evidence", "contact", "resume", "handoff"})
_schema_lock = threading.Lock()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class WarrantyNotificationJob(Base):
    __tablename__ = "warranty_notification_jobs"
    __table_args__ = (UniqueConstraint("kind", "source_key", name="uq_warranty_notification_source"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    source_key: Mapped[str] = mapped_column(String(100), nullable=False)
    evidence_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    ticket_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_attempt_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    lease_token: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    last_error: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class WarrantyHandoffDispatch(Base):
    """Explicit Freshdesk routing for one new handoff; no copied case content.

    An absent row means legacy SMTP. The durable submitting marker prevents a
    second outbound create if the worker stops after the external submission.
    """

    __tablename__ = "warranty_handoff_dispatches"

    job_id: Mapped[int] = mapped_column(Integer, ForeignKey("warranty_notification_jobs.id", ondelete="CASCADE"), primary_key=True)
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    provider_ticket_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


def _ensure_schema(db) -> None:
    # This table is owned by this module; existing deployments need no destructive
    # migration. Resolve the active bind so isolated test databases work too.
    with _schema_lock:
        WarrantyNotificationJob.__table__.create(bind=db.get_bind(), checkfirst=True)
        WarrantyHandoffDispatch.__table__.create(bind=db.get_bind(), checkfirst=True)


def initialize_notification_storage() -> None:
    """Create additive queue storage before opening a shared writer transaction."""
    with warranty_db_session() as db:
        _ensure_schema(db)


def enqueue_notification(*, kind: str, ticket_id: str, evidence_id: int | None = None, source_key: str | None = None, db=None) -> int:
    """Persist a job, optionally in the caller's transaction with its source.

    Shared transactions must initialize storage before their first write and
    flush newly created source rows before passing their generated IDs. The
    caller owns commit/rollback; workers cannot see a job before that commit.
    """
    if kind not in _KINDS:
        raise ValueError("Unsupported warranty notification kind")
    key = source_key or (str(evidence_id) if evidence_id is not None else "")
    if not key or len(key) > 100 or (kind in {"evidence", "contact"} and evidence_id is None):
        raise ValueError("A notification source reference is required")

    def insert(session) -> int:
        evidence = session.get(WarrantyEvidence, evidence_id) if evidence_id is not None else None
        if kind in {"evidence", "contact"} and (evidence is None or evidence.ticket_id != ticket_id):
            raise ValueError("Notification evidence does not belong to the ticket")
        existing = session.query(WarrantyNotificationJob).filter_by(kind=kind, source_key=key).first()
        if existing is not None:
            if existing.ticket_id != ticket_id:
                raise ValueError("Notification source does not belong to the ticket")
            return int(existing.id)
        row = WarrantyNotificationJob(
            kind=kind,
            source_key=key,
            evidence_id=evidence_id,
            ticket_id=ticket_id,
            status="completed" if evidence is not None and evidence.emailed else "pending",
            completed_at=_utcnow() if evidence is not None and evidence.emailed else None,
        )
        session.add(row)
        session.flush()
        if kind == "handoff" and os.getenv("WARRANTY_HANDOFF_CHANNEL", "freshdesk").strip().lower() == "freshdesk":
            session.add(WarrantyHandoffDispatch(job_id=int(row.id), state="queued"))
        return int(row.id)

    if db is not None:
        job_id = insert(db)
    else:
        with warranty_db_session() as owned_db:
            _ensure_schema(owned_db)
            owned_db.execute(text("BEGIN IMMEDIATE"))
            job_id = insert(owned_db)
    _worker_wakeup.set()
    return job_id


@dataclass(frozen=True)
class _Claim:
    job_id: int
    kind: str
    evidence_id: int | None
    ticket_id: str
    source_key: str
    token: str


def _claim_notification(job_id: int) -> _Claim | None:
    now = _utcnow()
    with warranty_db_session() as db:
        db.execute(text("BEGIN IMMEDIATE"))
        row = db.get(WarrantyNotificationJob, job_id)
        if row is None or row.status not in {"pending", "failed", "processing"}:
            return None
        if row.status == "processing" and row.lease_expires_at and row.lease_expires_at > now:
            return None
        if row.next_attempt_at and row.next_attempt_at > now and row.status != "processing":
            return None
        if int(row.attempts or 0) >= MAX_NOTIFICATION_ATTEMPTS:
            row.status = "dead_letter"
            row.last_error = row.last_error or "attempts_exhausted"
            row.lease_token = None
            row.lease_expires_at = None
            row.next_attempt_at = None
            logger.warning("Warranty notification requires staff review job_id=%s kind=%s", row.id, row.kind)
            return None
        row.status = "processing"
        row.attempts = int(row.attempts or 0) + 1
        row.next_attempt_at = None
        row.lease_token = uuid.uuid4().hex
        row.lease_expires_at = now + timedelta(seconds=NOTIFICATION_LEASE_SECONDS)
        return _Claim(int(row.id), str(row.kind), int(row.evidence_id) if row.evidence_id is not None else None, str(row.ticket_id), str(row.source_key), str(row.lease_token))


class _PermanentDeliveryError(Exception):
    pass


def _deliver_notification(claim: _Claim) -> bool:
    if claim.kind == "handoff":
        from warranty_handoff_delivery import deliver_freshdesk_handoff
        from warranty_handoff_notifications import send_handoff_notification

        handled = deliver_freshdesk_handoff(claim)
        if handled is not None:
            return handled
        return bool(send_handoff_notification(claim.ticket_id))
    if claim.kind == "resume":
        from warranty_resume import deliver_resume_attempt

        deliver_resume_attempt(claim.source_key)
        return True
    # Load the authoritative records for each attempt instead of persisting
    # another copy of contact details, transcripts, or attachment bytes.
    with warranty_db_session() as db:
        evidence = db.get(WarrantyEvidence, claim.evidence_id)
        ticket = db.query(WarrantyTicket).filter_by(ticket_id=claim.ticket_id).first()
        if evidence is None or ticket is None or evidence.ticket_id != claim.ticket_id:
            raise _PermanentDeliveryError("source_unavailable")
        if evidence.emailed:
            return True
        turns = db.query(WarrantyTurn).filter_by(ticket_id=claim.ticket_id).order_by(WarrantyTurn.id).all()
        collected = ticket.get_collected()
        customer_email = str(evidence.customer_email or collected.get("customer_contact_email") or "")
        issue_type = str(ticket.issue_type or "")
        model_name = str(ticket.model_name or "")
        terminal_node_id = str(ticket.current_node_id or "")
        case_summary = str(collected.get("case_summary") or "")
        case_summary_source = str(collected.get("case_summary_source") or "")
        if not customer_email:
            raise _PermanentDeliveryError("contact_unavailable")
        if claim.kind == "evidence":
            from warranty_email import send_evidence_upload_notification

            sent = send_evidence_upload_notification(
                ticket_id=claim.ticket_id,
                customer_email=customer_email,
                evidence_type=str(evidence.evidence_type),
                original_filename=str(evidence.original_filename or "attachment"),
                file_path=str(evidence.file_path or ""),
                mime_type=str(evidence.mime_type or "application/octet-stream"),
                file_size_bytes=int(evidence.file_size_bytes or 0),
                issue_type=issue_type,
                model_name=model_name,
                turns=turns,
                terminal_node_id=terminal_node_id,
                case_summary=case_summary,
                case_summary_source=case_summary_source,
            )
        elif claim.kind == "contact":
            from warranty_email import send_email_only_contact_notification

            sent = send_email_only_contact_notification(
                ticket_id=claim.ticket_id,
                customer_email=customer_email,
                session_id=str(ticket.session_id),
                domain=str(ticket.domain or ""),
                ticket_status=str(ticket.status),
                issue_type=issue_type,
                model_name=model_name,
                turns=turns,
                terminal_node_id=terminal_node_id,
                case_summary=case_summary,
                case_summary_source=case_summary_source,
            )
        else:
            raise _PermanentDeliveryError("unsupported_kind")
    # Do not hold a database transaction open across SMTP/network work.
    return bool(sent)


def _finish_notification(claim: _Claim, *, sent: bool, error: str = "", permanent: bool = False) -> bool:
    with warranty_db_session() as db:
        db.execute(text("BEGIN IMMEDIATE"))
        row = db.get(WarrantyNotificationJob, claim.job_id)
        if row is None or row.status != "processing" or row.lease_token != claim.token:
            return False
        row.lease_token = None
        row.lease_expires_at = None
        if sent:
            evidence = db.get(WarrantyEvidence, claim.evidence_id) if claim.evidence_id is not None else None
            if evidence is not None and evidence.ticket_id == claim.ticket_id:
                evidence.emailed = 1
            row.status = "completed"
            row.completed_at = _utcnow()
            row.last_error = None
            return True
        row.last_error = error[:100] or "send_not_confirmed"
        if permanent or int(row.attempts) >= MAX_NOTIFICATION_ATTEMPTS:
            row.status = "dead_letter"
            row.next_attempt_at = None
            # Log references and state only. Alerting must not depend on the
            # same email transport that just failed.
            logger.warning("Warranty notification requires staff review job_id=%s kind=%s", row.id, row.kind)
        else:
            row.status = "failed"
            row.next_attempt_at = _utcnow() + timedelta(seconds=_RETRY_DELAYS[min(int(row.attempts) - 1, len(_RETRY_DELAYS) - 1)])
        return False


def process_notification(job_id: int) -> bool:
    claim = _claim_notification(job_id)
    if claim is None:
        return False
    try:
        sent = _deliver_notification(claim)
    except Exception as exc:
        from sales_email_transport import SalesEmailError, safe_failure_code

        # Exception strings can contain recipients or provider credentials.
        if isinstance(exc, SalesEmailError):
            code = safe_failure_code(exc)
        elif isinstance(exc, _PermanentDeliveryError):
            code = str(exc)
        else:
            code = type(exc).__name__
        logger.warning("Warranty notification failed job_id=%s kind=%s failure_code=%s", claim.job_id, claim.kind, code)
        return _finish_notification(claim, sent=False, error=code, permanent=isinstance(exc, _PermanentDeliveryError))
    return _finish_notification(claim, sent=sent)


def process_pending_notifications(*, limit: int = 25) -> int:
    now = _utcnow()
    with warranty_db_session() as db:
        _ensure_schema(db)
        rows = db.query(WarrantyNotificationJob.id).filter(or_(
            and_(WarrantyNotificationJob.status.in_(("pending", "failed")), or_(WarrantyNotificationJob.next_attempt_at.is_(None), WarrantyNotificationJob.next_attempt_at <= now)),
            and_(WarrantyNotificationJob.status == "processing", or_(WarrantyNotificationJob.lease_expires_at.is_(None), WarrantyNotificationJob.lease_expires_at <= now)),
        )).order_by(WarrantyNotificationJob.id).limit(max(1, min(limit, 100))).all()
        job_ids = [int(row[0]) for row in rows]
    return sum(process_notification(job_id) for job_id in job_ids)


def notification_worker_health() -> dict[str, bool]:
    """Expose process state independently from persisted delivery counts."""
    enabled = os.getenv("WARRANTY_NOTIFICATION_WORKER_ENABLED", "true").strip().lower() not in {"0", "false", "off", "no"}
    return {"enabled": enabled, "alive": bool(_worker_thread is not None and _worker_thread.is_alive())}


def retry_notification(job_id: int) -> bool:
    """Explicit operator retry; never steal an active lease or resend completion."""
    with warranty_db_session() as db:
        _ensure_schema(db)
        db.execute(text("BEGIN IMMEDIATE"))
        row = db.get(WarrantyNotificationJob, job_id)
        if row is None or row.status not in {"failed", "dead_letter"}:
            return False
        dispatch = db.get(WarrantyHandoffDispatch, job_id)
        if dispatch is not None and dispatch.state != "queued":
            return False  # Reconcile an external attempt first; never blind-replay.
        row.status = "pending"
        row.attempts = 0
        row.next_attempt_at = None
        row.lease_token = None
        row.lease_expires_at = None
        row.last_error = None
    _worker_wakeup.set()
    return True


_LEGACY_SMTP_FAILURE_CODES = frozenset({
    "SalesEmailError",
    "smtp_authentication_failed",
    "smtp_connection_failed",
    "smtp_not_configured",
    "smtp_invalid_configuration",
    "smtp_invalid_recipient",
    "smtp_recipient_rejected",
    "sales_inbox_unconfigured",
    "smtp_tls_unavailable",
    "smtp_submission_failed",
    "smtp_transport_error",
    "send_not_confirmed",
    "attempts_exhausted",
})


def _is_legacy_smtp_dead_letter(row: WarrantyNotificationJob, dispatch: WarrantyHandoffDispatch | None) -> bool:
    """True for exhausted SMTP-only jobs that must not be bulk-retried."""
    if str(row.status) != "dead_letter":
        return False
    if dispatch is not None:
        return False
    code = str(row.last_error or "").split(":", 1)[0].strip()
    return code in _LEGACY_SMTP_FAILURE_CODES


def dismiss_legacy_smtp_dead_letters(*, limit: int = 500) -> dict[str, int]:
    """Close historical SMTP dead-letters without sending or Freshdesk replay.

    Only SMTP-era jobs with known permanent mail failures are closed. Jobs with
    a Freshdesk dispatch row are left alone so operators can reconcile them.
    """
    closed = 0
    with warranty_db_session() as db:
        _ensure_schema(db)
        db.execute(text("BEGIN IMMEDIATE"))
        rows = (
            db.query(WarrantyNotificationJob, WarrantyHandoffDispatch)
            .outerjoin(WarrantyHandoffDispatch, WarrantyHandoffDispatch.job_id == WarrantyNotificationJob.id)
            .filter(WarrantyNotificationJob.status == "dead_letter")
            .order_by(WarrantyNotificationJob.id.asc())
            .limit(max(1, min(int(limit), 1000)))
            .all()
        )
        for row, dispatch in rows:
            if not _is_legacy_smtp_dead_letter(row, dispatch):
                continue
            prior = str(row.last_error or "SalesEmailError")[:80]
            row.status = "dismissed"
            row.next_attempt_at = None
            row.lease_token = None
            row.lease_expires_at = None
            row.last_error = f"closed_no_send:{prior}"[:100]
            row.updated_at = _utcnow()
            closed += 1
    return {"dismissed": closed, "scanned": len(rows)}


def notification_job_stats(*, kind: str | None = None) -> dict[str, int]:
    counts = {"pending": 0, "processing": 0, "failed": 0, "dead_letter": 0, "completed": 0, "dismissed": 0}
    with warranty_db_session() as db:
        _ensure_schema(db)
        query = db.query(WarrantyNotificationJob.status, func.count(WarrantyNotificationJob.id))
        if kind is not None:
            query = query.filter_by(kind=kind)
        for status, count in query.group_by(WarrantyNotificationJob.status):
            key = str(status)
            if key in counts:
                counts[key] = int(count)
            else:
                counts[key] = int(count)
    return counts


_worker_stop = threading.Event()
_worker_wakeup = threading.Event()
_worker_lock = threading.Lock()
_worker_thread: threading.Thread | None = None


def _worker_loop() -> None:
    while not _worker_stop.is_set():
        try:
            process_pending_notifications()
        except Exception as exc:
            logger.warning("Warranty notification worker failed error_type=%s", type(exc).__name__)
        _worker_wakeup.wait(2.0)
        _worker_wakeup.clear()


def start_notification_worker() -> None:
    """Start the single-host worker and recover jobs accepted before a restart."""
    global _worker_thread
    if os.getenv("WARRANTY_NOTIFICATION_WORKER_ENABLED", "true").strip().lower() in {"0", "false", "off", "no"}:
        return
    with _worker_lock:
        if _worker_thread is not None and _worker_thread.is_alive():
            return
        with warranty_db_session() as db:
            _ensure_schema(db)
        _worker_stop.clear()
        _worker_thread = threading.Thread(target=_worker_loop, name="warranty-notification-worker", daemon=True)
        _worker_thread.start()


def stop_notification_worker() -> None:
    _worker_stop.set()
    _worker_wakeup.set()
    worker = _worker_thread
    if worker is not None:
        worker.join(timeout=5.0)
