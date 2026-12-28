"""
warranty_router.py
==================
FastAPI router for warranty-specific HTTP endpoints.

Phase D-lite  — Evidence upload
    POST   /api/v1/warranty/{ticket_id}/evidence
    GET    /api/v1/warranty/{ticket_id}/evidence

Phase E-lite  — Admin management
    GET    /admin/warranty/tickets
    GET    /admin/warranty/tickets/{ticket_id}
    POST   /admin/warranty/{ticket_id}/decision
    POST   /admin/warranty/{ticket_id}/note
    POST   /admin/warranty/sync-freshdesk

Authentication
--------------
Admin endpoints check the `X-Admin-Key` request header against the
`ADMIN_API_KEY` environment variable. The public Next.js admin application
adds this server-side only after validating its signed, HTTP-only session.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, cast

import pytz
import requests
from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from warranty_defaults import DEFAULT_WARRANTY_DOMAIN, normalize_warranty_domain
from warranty_transcript import WarrantyConversationRoute

try:
    from app.admin_auth import require_admin_key
except ImportError:  # pragma: no cover - direct module execution in tests
    from admin_auth import require_admin_key  # type: ignore


def _now_cst_iso() -> str:
    return datetime.now(pytz.timezone("America/Chicago")).isoformat()

logger = logging.getLogger(__name__)


def _chat_privacy_enforced() -> bool:
    from warranty_consent import chat_privacy_enforced

    return chat_privacy_enforced()


def _chat_email_required() -> bool:
    from warranty_consent import chat_email_required

    return chat_email_required()


def _session_email_gate_state(row) -> tuple[str, bool]:
    """Recognize saved email, including consent rows from before gate status existed."""
    from warranty_email import extract_email  # noqa: WPS433

    email = str(getattr(row, "contact_email", "") or "").strip().lower()
    status = str(getattr(row, "email_gate_status", "") or "").strip().lower()
    email_available = bool(email and extract_email(email) == email)
    if email_available and status in {"", "provided"}:
        status = "provided"
    elif status != "skipped":
        status = "pending"
    return status, email_available


def _require_web_chat_privacy(session_id: str) -> None:
    """Require recording consent and a saved contact email before browser chat."""
    if not _chat_privacy_enforced():
        return
    from warranty_consent import (  # noqa: WPS433
        get_chat_consent,
    )

    row = get_chat_consent(session_id)
    if row is None:
        raise HTTPException(
            status_code=403,
            detail="Please agree to the privacy notice before continuing.",
        )
    if _chat_email_required() and _session_email_gate_state(row)[0] != "provided":
        raise HTTPException(
            status_code=403,
            detail="Please enter your email address before starting the chat.",
        )


def _public_privacy_state(session_id: str) -> dict:
    from warranty_consent import get_chat_consent

    row = get_chat_consent(session_id)
    status, email_available = _session_email_gate_state(row)
    return {
        "consent_required": _chat_privacy_enforced(),
        "email_required_before_help": _chat_email_required(),
        "consent_recorded": row is not None,
        "email_gate_status": status,
        "contact_email_available": email_available,
    }


def _require_web_chat_privacy_for_ticket(ticket) -> None:
    collected = ticket.get_collected() if hasattr(ticket, "get_collected") else {}
    if str(collected.get("channel") or "").strip().lower() == "phone":
        return
    _require_web_chat_privacy(str(getattr(ticket, "session_id", "") or ""))


def _masked_public_email(value: str | None) -> Optional[str]:
    from pii_redact import mask_email  # noqa: WPS433

    text = (value or "").strip()
    if not text:
        return None
    return mask_email(text)

# ---------------------------------------------------------------------------
# Router — all endpoints registered here are included by main.py
# ---------------------------------------------------------------------------
router = APIRouter(route_class=WarrantyConversationRoute)

try:
    from cost_guard import limiter  # noqa: WPS433
except ImportError:  # pragma: no cover — tests without full deps
    class _NoopLimiter:  # noqa: WPS441
        def limit(self, *_args, **_kwargs):
            def decorator(fn):
                return fn

            return decorator

    limiter = _NoopLimiter()

_WARRANTY_LLM_RATE = os.getenv("WARRANTY_LLM_RATE_LIMIT", "20/minute")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
_UPLOAD_ROOT = Path(__file__).resolve().parent.parent / "uploaded_evidence"
_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

_ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".pdf", ".mp4", ".mov", ".avi", ".webm"
}
_ALLOWED_MIME_PREFIXES = {
    "image/jpeg", "image/png", "image/webp", "application/pdf",
    "video/mp4", "video/quicktime", "video/x-msvideo", "video/avi", "video/webm",
}
_MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_UPLOAD_RATE = os.getenv("WARRANTY_UPLOAD_RATE_LIMIT", "10/hour")
_STATUS_LOOKUP_RATE = os.getenv("WARRANTY_STATUS_LOOKUP_RATE_LIMIT", "20/hour")

# Backend-to-backend admin credential. Browser clients never receive this key.
_ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lazy_engine():
    """
    Import WarrantyEngine lazily to avoid circular imports at module load.

    Always imports from the same module instance as warranty_workflow.py itself
    (no 'app.' prefix) so that monkeypatching warranty_models in tests works
    correctly — avoids the "split module" problem where app.warranty_models and
    warranty_models would be two different module objects.
    """
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent))
    from warranty_workflow import WarrantyEngine  # type: ignore
    return WarrantyEngine


def _require_admin(x_admin_key: Optional[str]) -> None:
    """
    Verify the X-Admin-Key header.

    Raises HTTP 401 if the key is missing or wrong.
    If ADMIN_API_KEY is not set in the environment, the endpoint is still
    protected — a missing key always fails, preventing accidental exposure.
    """
    require_admin_key(x_admin_key, _ADMIN_API_KEY)


def _safe_filename(original: str) -> str:
    """Sanitise a user-supplied filename to prevent path traversal."""
    name = Path(original).name  # strip any directory components
    # Keep only safe characters
    name = re.sub(r"[^\w.\-]", "_", name)
    return name or "upload"


def _matches_file_signature(suffix: str, header: bytes) -> bool:
    """Validate actual file bytes instead of trusting extension/MIME headers."""
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if suffix == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix == ".webp":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    if suffix == ".pdf":
        return header.startswith(b"%PDF-")
    if suffix in {".mp4", ".mov"}:
        return len(header) >= 12 and header[4:8] == b"ftyp"
    if suffix == ".avi":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if suffix == ".webm":
        return header.startswith(b"\x1aE\xdf\xa3")
    return False


# ---------------------------------------------------------------------------
# Phase D-lite — Evidence endpoints
# ---------------------------------------------------------------------------

@router.post("/api/v1/warranty/{ticket_id}/evidence", tags=["warranty"])
@limiter.limit(_UPLOAD_RATE)
async def upload_evidence(
    request: Request,
    ticket_id: str,
    evidence_type: str = Form(...),
    customer_email: str = Form(...),
    file: UploadFile = File(...),
):
    """
    Upload an evidence file for a warranty ticket.

    Accepts: jpg, jpeg, png, webp, pdf, mp4, mov, avi, webm (max 20 MB).
    Saves to:  uploaded_evidence/warranty/{ticket_id}/{uuid}_{filename}
    Stores metadata in WarrantyEvidence table.
    Requires customer_email and notifies the warranty evidence distribution list.
    """
    from warranty_email import extract_email, notify_evidence_upload_async

    engine = _lazy_engine()

    # --- Ticket existence check ---
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)
    node = engine.get_current_node(ticket_id)
    if node and str(node.get("type") or "") == "terminal":
        _require_team_review_outcome(ticket)

    normalized_email = extract_email(customer_email.strip())
    if not normalized_email:
        raise HTTPException(
            status_code=422,
            detail="A valid customer email address is required to upload evidence.",
        )

    # --- File type validation ---
    original_filename = file.filename or "upload"
    suffix = Path(original_filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"File type {suffix!r} is not allowed. "
                f"Allowed: {sorted(_ALLOWED_EXTENSIONS)}"
            ),
        )

    # Reject obviously incompatible browser-reported types. Actual bytes are
    # validated below as the authoritative gate.
    content_type = file.content_type or ""
    if content_type and not any(
        content_type.startswith(p) for p in _ALLOWED_MIME_PREFIXES
    ):
        raise HTTPException(
            status_code=422,
            detail=f"File MIME type {content_type!r} is not allowed.",
        )

    # --- Stream to disk with bounded memory and path-traversal protection ---
    safe_name = _safe_filename(original_filename)
    dest_dir = _UPLOAD_ROOT / "warranty" / ticket_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Resolve the destination and verify it is still inside _UPLOAD_ROOT
    dest_path = (dest_dir / f"{uuid.uuid4().hex}_{safe_name}").resolve()
    if not dest_path.is_relative_to(_UPLOAD_ROOT.resolve()):
        raise HTTPException(status_code=400, detail="Path traversal detected — request rejected.")

    file_size = 0
    header = b""
    try:
        with dest_path.open("xb") as output:
            os.chmod(dest_path, 0o600)
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > _MAX_FILE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Max is {_MAX_FILE_BYTES:,} bytes (20 MB).",
                    )
                if len(header) < 32:
                    header += chunk[: 32 - len(header)]
                output.write(chunk)

        if file_size == 0 or not _matches_file_signature(suffix, header):
            raise HTTPException(
                status_code=422,
                detail="File contents do not match the declared file type.",
            )
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    logger.info(
        "evidence_saved ticket=%s type=%s size_bytes=%s",
        ticket_id,
        evidence_type,
        file_size,
    )

    # --- Persist metadata ---
    mime = content_type or (mimetypes.guess_type(safe_name)[0] or "application/octet-stream")
    ev = engine.record_evidence(
        ticket_id=ticket_id,
        evidence_type=evidence_type,
        file_path=str(dest_path),
        original_filename=original_filename,
        mime_type=mime,
        file_size_bytes=file_size,
        customer_email=normalized_email,
        notification_kind="evidence",
    )

    from warranty_models import WarrantyTicket, warranty_db_session

    with warranty_db_session() as db:
        row = db.query(WarrantyTicket).filter_by(ticket_id=ticket_id).first()
        if row is not None:
            row.set_collected("customer_contact_email", normalized_email)
            row.set_collected("contact_submitted_at", _now_cst_iso())

    turns = engine.get_turns(ticket_id)
    current_node = engine.get_current_node(ticket_id)
    terminal_node_id = str(current_node.get("node_id") or "") if current_node else ""

    notify_evidence_upload_async(
        evidence_id=cast(int, ev.id),
        ticket_id=ticket_id,
        customer_email=normalized_email,
        evidence_type=evidence_type,
        original_filename=original_filename,
        file_path=str(dest_path),
        mime_type=mime,
        file_size_bytes=file_size,
        issue_type=str(ticket.issue_type or ""),
        model_name=str(ticket.model_name or ""),
        turns=turns,
        terminal_node_id=terminal_node_id,
    )

    from warranty_freshdesk_case import (  # noqa: WPS433
        note_evidence_upload,
        schedule_freshdesk_case_creation,
    )

    schedule_freshdesk_case_creation(ticket_id, allow_any_status=True)
    note_evidence_upload(
        ticket_id,
        filename=original_filename,
        evidence_type=evidence_type,
    )

    receipt = _try_customer_receipt(ticket_id, force=True)

    return {
        "evidence_id":       ev.id,
        "ticket_id":         ticket_id,
        "ticket_status":     str(ticket.status),
        "evidence_type":     evidence_type,
        "original_filename": original_filename,
        "customer_email":    _masked_public_email(normalized_email),
        "email_saved":       True,
        "review_requested":  True,
        "contact_submitted": True,
        # Distribution runs asynchronously; this response cannot confirm delivery.
        "email_notified":    None,
        "mime_type":         mime,
        "file_size_bytes":   file_size,
        "case_reference":    receipt.get("case_reference"),
        "receipt_email_sent": receipt.get("sent"),
    }


class WarrantyContactRequest(BaseModel):
    """Final-step customer contact — email required; photos/videos optional (N/A)."""
    customer_email: str
    evidence_na: bool = True


@router.post("/api/v1/warranty/{ticket_id}/contact", tags=["warranty"])
async def submit_warranty_contact(ticket_id: str, body: WarrantyContactRequest):
    """
    Final step: customer leaves their email without uploading photo/video (N/A).

    Records a not_available evidence row, emails the warranty inbox transcript,
    and notifies the evidence distribution list (no attachment).
    """
    from warranty_email import (  # noqa: WPS433
        extract_email,
        notify_email_only_contact_async,
        send_warranty_transcript_email,
    )
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)

    node = engine.get_current_node(ticket_id)
    if not node or node.get("type") != "terminal":
        raise HTTPException(
            status_code=422,
            detail="Contact can only be submitted after the warranty workflow is complete.",
        )
    _require_team_review_outcome(ticket)

    normalized_email = extract_email(body.customer_email.strip())
    if not normalized_email:
        raise HTTPException(
            status_code=422,
            detail="A valid customer email address is required.",
        )

    turns = engine.get_turns(ticket_id)
    terminal_node_id = str(node.get("node_id") or "")
    from warranty_summary import summarize_warranty_case  # noqa: WPS433

    summary_payload = summarize_warranty_case(
        issue_type=str(ticket.issue_type or ""),
        model_name=str(ticket.model_name or ""),
        turns=turns,
        terminal_node_id=terminal_node_id,
    )
    case_summary = summary_payload["summary"]

    ev = engine.record_evidence(
        ticket_id=ticket_id,
        evidence_type="not_available",
        file_path="",
        original_filename="N/A",
        mime_type="",
        file_size_bytes=0,
        customer_email=normalized_email,
        notification_kind="contact",
    )

    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row:
            ticket_row.set_collected("customer_contact_email", normalized_email)
            ticket_row.set_collected("evidence_na", "1")
            ticket_row.set_collected("case_summary", case_summary)
            ticket_row.set_collected("case_summary_source", summary_payload.get("source", ""))
            ticket_row.set_collected("contact_submitted_at", _now_cst_iso())

    transcript_sent = bool(send_warranty_transcript_email(
        customer_email=normalized_email,
        session_id=str(ticket.session_id),
        ticket_id=ticket_id,
        domain=str(ticket.domain or "unknown"),
        ticket_status=str(ticket.status or ""),
        issue_type=str(ticket.issue_type or ""),
        model_name=str(ticket.model_name or ""),
        turns=turns,
        case_summary=case_summary,
        case_summary_source=summary_payload.get("source", ""),
        terminal_node_id=terminal_node_id,
    ))
    with warranty_db_session() as db:
        row = db.query(WarrantyTicket).filter_by(ticket_id=ticket_id).first()
        if row is not None:
            row.set_collected("contact_notification_sent", transcript_sent)

    notify_email_only_contact_async(
        evidence_id=cast(int, ev.id),
        ticket_id=ticket_id,
        customer_email=normalized_email,
        session_id=str(ticket.session_id),
        domain=str(ticket.domain or "unknown"),
        ticket_status=str(ticket.status or ""),
        issue_type=str(ticket.issue_type or ""),
        model_name=str(ticket.model_name or ""),
        turns=turns,
        terminal_node_id=terminal_node_id,
        case_summary=case_summary,
        case_summary_source=summary_payload.get("source", ""),
    )

    receipt = _try_customer_receipt(ticket_id, force=True)

    from warranty_freshdesk_case import schedule_freshdesk_case_creation  # noqa: WPS433

    freshdesk_result = schedule_freshdesk_case_creation(
        ticket_id, allow_any_status=True
    )

    payload = {
        "ticket_id": ticket_id,
        "customer_email": _masked_public_email(normalized_email),
        "email_saved": True,
        "evidence_type": "not_available",
        "evidence_na": True,
        "email_notified": transcript_sent,
        "review_requested": True,
        "contact_submitted": True,
        "case_summary": case_summary,
        "case_summary_source": summary_payload.get("source", ""),
        "case_reference": receipt.get("case_reference"),
        "receipt_email_sent": receipt.get("sent"),
    }
    if freshdesk_result.get("freshdesk_ticket_id"):
        payload["freshdesk"] = {
            "case_reference": freshdesk_result.get("case_reference"),
            "linked": True,
        }
    elif freshdesk_result.get("scheduled"):
        payload["freshdesk_scheduled"] = True
    return payload


class WarrantyCustomerNoteRequest(BaseModel):
    """Free-text follow-up note the customer types after reaching a terminal node."""
    note: str


_MAX_CUSTOMER_NOTE_LEN = 1000
_MAX_CUSTOMER_NOTES = 20


@router.post("/api/v1/warranty/{ticket_id}/customer-note", tags=["warranty"])
async def append_customer_note(ticket_id: str, body: WarrantyCustomerNoteRequest):
    """
    Append a customer-typed follow-up note to a ticket after the workflow ends.

    Notes land in ``collected_data["customer_notes"]`` as a list of
    ``{text, created_at}`` entries so the admin can see extra context the
    customer added while the contact form was hidden.
    """
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    note = (body.note or "").strip()
    if not note:
        raise HTTPException(status_code=422, detail="Note text must not be empty.")
    if len(note) > _MAX_CUSTOMER_NOTE_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"Note is too long (max {_MAX_CUSTOMER_NOTE_LEN} characters).",
        )

    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)
    from warranty_scope import human_support_reason  # noqa: WPS433

    human_reason = _support_interrupt_reason(note)
    if human_reason:
        return _request_human_handoff(engine, str(ticket.session_id), note, str(ticket.domain), reason=human_reason)

    now_iso = _now_cst_iso()

    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

        collected = ticket_row.get_collected()
        existing = collected.get("customer_notes")
        notes: List[Dict[str, str]] = list(existing) if isinstance(existing, list) else []
        notes.append({"text": note, "created_at": now_iso})
        if len(notes) > _MAX_CUSTOMER_NOTES:
            notes = notes[-_MAX_CUSTOMER_NOTES:]
        collected["customer_notes"] = notes
        import json as _json  # noqa: WPS433
        ticket_row.collected_data = _json.dumps(collected)
        stored = notes
        ticket_status = str(ticket_row.status)

    turns = engine.get_turns(ticket_id)
    ticket = engine.get_ticket(ticket_id)

    team_notified = False
    if ticket_status == "need_more_information" and ticket is not None:
        from warranty_email import send_customer_followup_notification  # noqa: WPS433
        from warranty_freshdesk_case import maybe_add_freshdesk_customer_reply  # noqa: WPS433

        team_notified = send_customer_followup_notification(
            ticket=ticket,
            note_text=note,
            turns=turns,
        )
        maybe_add_freshdesk_customer_reply(ticket_id, note, engine=engine)

    logger.info(
        "warranty customer note appended ticket=%s len=%d total=%d",
        ticket_id,
        len(note),
        len(stored),
    )

    return {
        "ticket_id": ticket_id,
        "customer_notes": stored,
        "team_notified": team_notified,
    }


class WarrantyTroubleshootingOutcomeRequest(BaseModel):
    """Customer progress through the resolution-first terminal experience."""

    outcome: str


_TROUBLESHOOTING_OUTCOMES = frozenset(
    {"steps_completed", "resolved", "unresolved", "unable_to_attempt", "deferred", "delivery_answered"}
)
# Contact/evidence is only for cases that still need the team after a real result.
_TEAM_REVIEW_OUTCOMES = frozenset({"unresolved", "unable_to_attempt"})


def _require_team_review_outcome(ticket) -> str:
    """Block contact/evidence until the customer records fixed / still broken / unable."""
    from warranty_quality import ticket_purpose

    purpose = ticket_purpose(ticket)
    if purpose == "delivery":
        # Delivery review can continue after an explicit unresolved/unable choice
        # or after confirming the lookup answered the question (no contact needed).
        outcome = str(ticket.get_collected().get("troubleshooting_outcome") or "").strip().lower()
        delivery_outcome = str(ticket.get_collected().get("delivery_service_outcome") or "").strip().lower()
        if outcome in _TEAM_REVIEW_OUTCOMES or delivery_outcome in {"needs_review", "unable_to_attempt"}:
            return outcome or delivery_outcome
        raise HTTPException(
            status_code=409,
            detail="Tell us whether the delivery update helped before sending this case for review.",
        )
    outcome = str(ticket.get_collected().get("troubleshooting_outcome") or "").strip().lower()
    if outcome in _TEAM_REVIEW_OUTCOMES:
        return outcome
    raise HTTPException(
        status_code=409,
        detail=(
            "Please confirm whether the steps fixed the issue, the issue remains, "
            "or you cannot safely try them — then continue to team review."
        ),
    )


def _followup_context(ticket, outcome: Optional[str] = None, session_id: Optional[str] = None) -> dict:
    from warranty_quality import issue_outcome_token, record_outcome_observation, ticket_purpose

    purpose = ticket_purpose(ticket)
    if outcome and purpose != "delivery":
        updated_at = ticket.get_collected().get("troubleshooting_updated_at")
        event_id = None
        if updated_at:
            event_id = "self-service:" + str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ticket.ticket_id}:{updated_at}:{outcome}"))
        record_outcome_observation(str(ticket.ticket_id), outcome, event_id=event_id)
    session_id = session_id or str(getattr(ticket, "session_id", "") or "")
    return {"followup_token": issue_outcome_token(str(ticket.ticket_id), session_id) if session_id and purpose != "delivery" else None}


@router.post(
    "/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
    tags=["warranty"],
)
async def record_troubleshooting_outcome(
    ticket_id: str,
    body: WarrantyTroubleshootingOutcomeRequest,
):
    """Persist self-service progress before exposing team-review options.

    A confirmed resolution closes the ticket as ``self_resolved`` so it cannot
    remain in an admin replacement/shipping queue. Other outcomes preserve the
    workflow status and allow the customer to continue to team review.
    """
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    outcome = (body.outcome or "").strip()
    from warranty_scope import human_support_reason  # noqa: WPS433

    human_reason = _support_interrupt_reason(outcome)
    if human_reason:
        engine = _lazy_engine()
        ticket = engine.get_ticket(ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail="Warranty session not found.")
        _require_web_chat_privacy_for_ticket(ticket)
        return _request_human_handoff(engine, str(ticket.session_id), outcome, str(ticket.domain), reason=human_reason)
    outcome_key = outcome.lower()
    if outcome_key not in _TROUBLESHOOTING_OUTCOMES:
        from warranty_nlp import interpret_troubleshooting_outcome  # noqa: WPS433

        engine = _lazy_engine()
        ticket = engine.get_ticket(ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
        previous_for_map = str(
            ticket.get_collected().get("troubleshooting_outcome") or ""
        ).strip().lower()
        mapped = interpret_troubleshooting_outcome(
            outcome,
            issue_type=str(ticket.issue_type or ""),
            previous_outcome=previous_for_map,
        )
        if not mapped:
            raise HTTPException(
                status_code=422,
                detail="Please tap one of the buttons below so we know how to help next.",
            )
        outcome_key = mapped

    outcome = outcome_key
    if outcome not in _TROUBLESHOOTING_OUTCOMES:
        raise HTTPException(
            status_code=422,
            detail="Unsupported troubleshooting outcome.",
        )

    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)
    from warranty_quality import ticket_purpose

    is_delivery = ticket_purpose(ticket) == "delivery"
    if is_delivery and outcome == "resolved":
        outcome = "delivery_answered"
    if outcome == "delivery_answered":
        snapshot = ticket.get_collected().get("tracking_snapshot")
        try:
            snapshot = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
        except (TypeError, ValueError):
            snapshot = None
        if not is_delivery or not isinstance(snapshot, dict) or snapshot.get("available") is not True:
            raise HTTPException(status_code=409, detail="A delivery answer can only be confirmed after a verified delivery lookup.")
    node = engine.get_current_node(ticket_id)
    if (not node or str(node.get("type") or "") != "terminal") and outcome not in {"deferred", "delivery_answered"}:
        raise HTTPException(
            status_code=409,
            detail="Troubleshooting outcome is only available after diagnosis.",
        )

    previous_outcome = str(
        ticket.get_collected().get("troubleshooting_outcome") or ""
    ).strip().lower()
    ticket_status = str(ticket.status or "")
    decision = str(ticket.admin_decision or "")
    if ticket_status == "resolved":
        if decision == "delivery_answered" and outcome == "delivery_answered":
            return {"ticket_id": ticket_id, "outcome": outcome, "status": ticket_status,
                    "service_result": True, "self_service_resolved": False, "deferred": False, "followup_token": None}
        if decision == "self_resolved" and outcome == "resolved":
            return {
                "ticket_id": ticket_id,
                "outcome": "resolved",
                "status": "resolved",
                "self_service_resolved": True,
                **_followup_context(ticket, outcome),
            }
        raise HTTPException(status_code=409, detail="This ticket is already resolved.")
    if not is_delivery and outcome in {"resolved", "unresolved"} and previous_outcome not in {
        "steps_completed",
        outcome,
    }:
        raise HTTPException(
            status_code=409,
            detail="Complete the recommended steps before recording the result.",
        )
    if previous_outcome in {"unresolved", "unable_to_attempt"} and outcome == "steps_completed":
        raise HTTPException(
            status_code=409,
            detail="This ticket has already continued to team review.",
        )
    if previous_outcome == outcome:
        return {
            "ticket_id": ticket_id,
            "outcome": outcome,
            "status": ticket_status,
            "self_service_resolved": outcome == "resolved",
            "service_result": outcome == "delivery_answered",
            "deferred": outcome == "deferred",
            **_followup_context(ticket, outcome),
        }

    now_iso = _now_cst_iso()
    terminal_node_id = str((node or {}).get("node_id") or "")
    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

        collected = ticket_row.get_collected()
        history_value = collected.get("troubleshooting_history")
        history: List[Dict[str, str]] = (
            list(history_value) if isinstance(history_value, list) else []
        )
        history.append(
            {
                "outcome": outcome,
                "created_at": now_iso,
                "terminal_node_id": terminal_node_id,
            }
        )
        collected["troubleshooting_outcome"] = outcome
        collected["troubleshooting_updated_at"] = now_iso
        collected["troubleshooting_history"] = history[-20:]
        if is_delivery:
            collected["delivery_service_outcome"] = {"unresolved": "needs_review", "unable_to_attempt": "unable_to_attempt"}.get(outcome, outcome)

        import json as _json  # noqa: WPS433

        ticket_row.collected_data = _json.dumps(collected)
        if outcome == "resolved":
            ticket_row.status = "resolved"
            ticket_row.admin_decision = "self_resolved"
            resolution_note = (
                f"[system] Customer confirmed the issue was resolved after "
                f"self-service steps at {now_iso}."
            )
            existing_note = str(ticket_row.admin_note or "").strip()
            ticket_row.admin_note = (
                f"{existing_note}\n{resolution_note}".strip()
            )
        elif outcome == "delivery_answered":
            ticket_row.status = "resolved"
            ticket_row.admin_decision = "delivery_answered"
        status = str(ticket_row.status)

    logger.info(
        "warranty troubleshooting outcome ticket=%s outcome=%s terminal=%s",
        ticket_id,
        outcome,
        terminal_node_id,
    )
    return {
        "ticket_id": ticket_id,
        "outcome": outcome,
        "status": status,
        "self_service_resolved": outcome == "resolved",
        "service_result": outcome == "delivery_answered",
        "deferred": outcome == "deferred",
        **_followup_context(engine.get_ticket(ticket_id) or ticket, outcome),
    }


@router.post(
    "/api/v1/warranty/{ticket_id}/troubleshooting-back",
    tags=["warranty"],
)
async def go_back_from_warranty_contact(ticket_id: str):
    """Return from the final contact form to the preceding resolution step.

    This is deliberately separate from workflow ``/back``: the workflow is
    already terminal here, so only the reversible troubleshooting outcome is
    changed. Submitted/resolved cases remain immutable.
    """
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)
    node = engine.get_current_node(ticket_id)
    if not node or str(node.get("type") or "") != "terminal":
        raise HTTPException(
            status_code=409,
            detail="The contact step is only available after diagnosis.",
        )
    if str(ticket.status or "") == "resolved":
        raise HTTPException(status_code=409, detail="This ticket is already resolved.")

    now_iso = _now_cst_iso()
    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

        collected = ticket_row.get_collected()
        if collected.get("contact_submitted_at") or str(collected.get("evidence_na") or "") == "1":
            raise HTTPException(
                status_code=409,
                detail="Contact information has already been submitted.",
            )

        previous_outcome = str(
            collected.get("troubleshooting_outcome") or ""
        ).strip().lower()
        if previous_outcome == "unresolved":
            restored_outcome: Optional[str] = "steps_completed"
            restored_stage = "outcome"
        elif previous_outcome == "unable_to_attempt":
            restored_outcome = None
            restored_stage = "review"
        else:
            raise HTTPException(
                status_code=409,
                detail="There is no contact-form step to go back from.",
            )

        history_value = collected.get("troubleshooting_history")
        history: List[Dict[str, str]] = (
            list(history_value) if isinstance(history_value, list) else []
        )
        history.append(
            {
                "outcome": restored_outcome or "review",
                "action": "back",
                "created_at": now_iso,
                "terminal_node_id": str(node.get("node_id") or ""),
            }
        )
        if restored_outcome:
            collected["troubleshooting_outcome"] = restored_outcome
        else:
            collected.pop("troubleshooting_outcome", None)
        collected["troubleshooting_updated_at"] = now_iso
        collected["troubleshooting_history"] = history[-20:]

        import json as _json  # noqa: WPS433

        ticket_row.collected_data = _json.dumps(collected)

    from warranty_quality import record_outcome_observation, ticket_purpose

    if ticket_purpose(ticket) == "repair":
        record_outcome_observation(ticket_id, "unknown", event_id=f"back:{uuid.uuid4()}")
    logger.info(
        "warranty contact back ticket=%s previous=%s restored=%s",
        ticket_id,
        previous_outcome,
        restored_outcome or "review",
    )
    return {
        "ticket_id": ticket_id,
        "stage": restored_stage,
        "outcome": restored_outcome,
    }


class WarrantyAnswerRequest(BaseModel):
    """Customer answer for the current workflow node (answer_key, label, or text)."""
    answer: str


class WarrantyQuickStartRequest(BaseModel):
    """Skip the root menu and jump straight to a top-level warranty issue type."""
    issue_type: str  # installation | delivery | defect
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyRegisterModelRequest(BaseModel):
    """Register chair model before issue-type selection."""
    model: str
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyConfirmModelRequest(BaseModel):
    """Confirm or correct inferred chair model after smart-start."""
    confirmed: bool = True
    model: Optional[str] = None
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyNaturalStartRequest(BaseModel):
    """Start warranty intake from free-text (LLM maps to issue type)."""
    message: str
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantySmartStartRequest(BaseModel):
    """
    Start warranty intake from free-text and fast-forward as many flowchart
    steps as the LLM can confidently extract.
    """
    message: str
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyEmailNotifyRequest(BaseModel):
    """Notify the warranty team when a customer leaves their email in chat."""
    message: str = ""
    chat_messages: Optional[List[Dict[str, str]]] = None


class WarrantyRestartRequest(BaseModel):
    """Abandon any in-progress ticket so the customer can start over."""
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyConsentRequest(BaseModel):
    """Record live-chat privacy / recording consent for a browser session."""
    domain: str = DEFAULT_WARRANTY_DOMAIN
    policy_store: str = ""


class WarrantySessionContactEmailRequest(BaseModel):
    """Save the contact email required after consent and before browser chat."""
    customer_email: str = Field(default="", max_length=254)
    skipped: bool = False


class ChatEmailPromptUpdate(BaseModel):
    """Admin switch for the customer email step. Consent stays on either way."""
    enabled: bool


class WarrantyDeliveryTrackingRequest(BaseModel):
    order_number: str = Field(min_length=1, max_length=40)
    email: str = Field(min_length=3, max_length=254)
    domain: str = DEFAULT_WARRANTY_DOMAIN


class WarrantyHandoffRequest(BaseModel):
    domain: str = DEFAULT_WARRANTY_DOMAIN
    message: str = Field(default="I'd like to speak to a person.", max_length=2000)
    reason: Literal["customer_request", "callback_request"] = "customer_request"


_QUICK_START_ISSUE_KEYS = frozenset({"installation", "delivery", "defect"})


def _require_registered_model(ticket) -> None:
    from warranty_intake_context import is_valid_model_input  # noqa: WPS433

    if not is_valid_model_input(str(getattr(ticket, "model_name", "") or "")):
        raise HTTPException(
            status_code=422,
            detail=(
                "Please tell us your chair model first (for example OS-4000T or Solo Flex), "
                "then choose the type of issue."
            ),
        )


def _maybe_skip_install_model(engine, ticket_id: str) -> None:
    """If model was registered upfront, skip the install_model question."""
    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    if ticket is None or node is None:
        return
    if node.get("node_id") != "install_model":
        return
    model = str(getattr(ticket, "model_name", "") or "").strip()
    if model:
        engine.submit_answer(ticket_id, model)


def _quick_start_ticket(
    engine,
    session_id: str,
    issue_type: str,
    domain: str,
) -> Dict[str, Any]:
    """Shared quick-start logic for button and natural-language entry."""
    issue_type = issue_type.strip().lower()
    if issue_type not in _QUICK_START_ISSUE_KEYS:
        raise HTTPException(
            status_code=422,
            detail=f"issue_type must be one of: {sorted(_QUICK_START_ISSUE_KEYS)}",
        )

    ticket = engine.get_active_session_ticket(session_id)
    ticket_id: str

    if ticket is None and issue_type == "delivery":
        ticket_id, _root = engine.start_session(session_id, domain)
        ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Please tell us your chair model first (for example OS-4000T or Solo Flex), "
                "then choose the type of issue."
            ),
        )

    if issue_type != "delivery":
        _require_registered_model(ticket)
    ticket_id = str(ticket.ticket_id)
    node = engine.get_current_node(ticket_id)
    node_id = node.get("node_id") if node else None
    if node_id == "root":
        engine.submit_answer(ticket_id, "warranty")
        engine.submit_answer(ticket_id, issue_type)
    elif node_id == "issue_type":
        engine.submit_answer(ticket_id, issue_type)

    if issue_type == "installation":
        _maybe_skip_install_model(engine, ticket_id)

    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    if issue_type == "delivery":
        payload["delivery_lookup_required"] = True
        payload["assistant_message"] = (
            "I can check your delivery using both your **order number** and the **email used at checkout**. "
            "Enter them in the delivery form below. You can also continue with a delivery damage or missing-item case."
        )
    return payload


def _answer_first_apply_component(
    engine,
    session_id: str,
    payload: Dict[str, Any],
    *,
    message: str,
    answer_keys: list[str],
) -> Dict[str, Any]:
    """Advance one clear component/symptom step after issue-type auto-enter."""
    ticket_id = str(((payload.get("ticket") or {}).get("ticket_id")) or "")
    if not ticket_id:
        return payload
    from warranty_nlp import interpret_warranty_answer  # noqa: WPS433

    # Prefer keys already extracted from intake, then NLP on the free text.
    component_keys = [
        k
        for k in answer_keys
        if k not in {"warranty", "installation", "delivery", "defect"}
    ]
    for _ in range(2):
        node = engine.get_current_node(ticket_id)
        if not node or not node.get("options"):
            break
        valid = {
            str(opt.get("answer_key") or "")
            for opt in node.get("options") or []
            if str(opt.get("answer_key") or "")
        }
        mapped = next((k for k in component_keys if k in valid), None)
        if not mapped:
            mapped = interpret_warranty_answer(node, message)
        if not mapped or mapped not in valid:
            break
        try:
            engine.submit_answer(ticket_id, mapped, customer_display=message)
        except ValueError:
            break
        component_keys = [k for k in component_keys if k != mapped]

    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    updated = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    for key in ("delivery_lookup_required", "assistant_message"):
        if key in payload:
            updated[key] = payload[key]
    return updated


def _natural_delivery_start(engine, session_id: str, message: str, domain: str) -> Dict[str, Any]:
    """Open a delivery case from free text, using whatever the first message already says."""
    from delivery_intake import delivery_identity_parts, map_delivery_free_text, tracking_number_in  # noqa: WPS433
    from delivery_lookup import (  # noqa: WPS433
        persist_snapshot,
        public_delivery_tracking_summary,
        safe_lookup_by_order_or_email,
        safe_lookup_by_tracking_number,
    )

    existing = engine.get_active_session_ticket(session_id)
    if existing is not None:
        retained_case = _answer_preserving_case(
            engine, existing, engine.get_current_node(str(existing.ticket_id)) or {}, message,
        )
        if retained_case is not None:
            return retained_case
    payload = _quick_start_ticket(engine, session_id, "delivery", domain)
    ticket_id = str(((payload.get("ticket") or {}).get("ticket_id")) or "")
    node = engine.get_current_node(ticket_id) if ticket_id else None
    if not node or str(node.get("node_id") or "") != "delivery_intent_q":
        return payload
    store = normalize_warranty_domain(str(getattr(engine.get_ticket(ticket_id), "domain", "") or domain))
    order, email = delivery_identity_parts(message)
    tracking = tracking_number_in(message)
    if map_delivery_free_text("delivery_intent_q", message) == "damage_issue":
        engine.submit_answer(ticket_id, "damage_issue", customer_display=message)
        saved = ""
        if tracking:
            engine.submit_answer(ticket_id, "has_tracking")
            engine.submit_answer(ticket_id, tracking)
            persist_snapshot(ticket_id, safe_lookup_by_tracking_number(tracking, store), raw_input=tracking, lookup_kind="tracking")
            saved = f"I saved tracking number **{tracking}**. "
        elif order and email:
            lookup = f"#{order} {email}"
            engine.submit_answer(ticket_id, "no_tracking")
            engine.submit_answer(ticket_id, lookup)
            persist_snapshot(ticket_id, safe_lookup_by_order_or_email(lookup, store), raw_input=lookup, lookup_kind="order")
            saved = f"I saved order number **{order}** with your checkout email. "
        ticket = engine.get_ticket(ticket_id)
        next_node = engine.get_current_node(ticket_id)
        payload = _serialize_ticket_state(session_id, ticket, next_node, engine=engine)
        lead = f"I'm sorry the delivery had a problem. I'll record it for our team. {saved}".rstrip()
        payload["assistant_message"] = f"{lead}\n\n{str((next_node or {}).get('prompt') or '').strip()}"
        return payload
    if order and email:
        lookup = f"#{order} {email}"
        snapshot = safe_lookup_by_order_or_email(lookup, store)
        engine.submit_answer(ticket_id, "status_check", customer_display=message)
        engine.submit_answer(ticket_id, "no_tracking")
        persist_snapshot(ticket_id, snapshot, raw_input=lookup, lookup_kind="order")
        engine.submit_answer(ticket_id, lookup)
        ticket = engine.get_ticket(ticket_id)
        payload = _serialize_ticket_state(session_id, ticket, engine.get_current_node(ticket_id), engine=engine)
        if snapshot.available:
            payload["tracking_summary"] = public_delivery_tracking_summary(snapshot, store)
        return payload
    if order and not email:
        ticket = engine.get_ticket(ticket_id)
        if ticket is not None:
            ticket.set_collected("pending_order_number", order)
            ticket.set_collected("order_number", order)
            _persist_ticket_row(ticket_id, ticket)
        payload["assistant_message"] = (
            f"I have order number **{order}**. To look it up, also enter the "
            "**email used at checkout** in the delivery form below."
        )
        payload["delivery_lookup_required"] = True
        return payload
    return payload


def _with_saved_symptom(payload: Dict[str, Any], symptom: str) -> Dict[str, Any]:
    """Keep the customer's own words in the next question."""
    text = " ".join((symptom or "").split())[:160]
    if not text:
        return payload
    existing = str(payload.get("assistant_message") or "").strip()
    if not existing:
        existing = str(
            (((payload.get("ticket") or {}).get("current_node") or {}).get("prompt")) or ""
        ).strip()
    if text.lower() in existing.lower():
        return payload
    payload["assistant_message"] = f'I saved this description: **"{text}"**.\n\n{existing}'.strip()
    return payload


def _enter_saved_issue(engine, session_id: str, domain: str) -> Optional[Dict[str, Any]]:
    """After a model arrives, continue the problem the customer already described."""
    ticket = engine.get_active_session_ticket(session_id)
    if ticket is None or str(getattr(ticket, "issue_type", "") or "").strip():
        return None
    if not str(getattr(ticket, "model_name", "") or "").strip():
        return None
    raw = str(ticket.get_collected().get("intake_raw_message") or "").strip()
    if not raw:
        return None
    from warranty_nlp import interpret_issue_type  # noqa: WPS433

    issue = interpret_issue_type(raw)
    if issue == "delivery" and _should_start_verified_delivery(raw):
        return _natural_delivery_start(engine, session_id, raw, domain)
    if issue not in {"installation", "defect"}:
        return None
    if issue == "defect":
        ticket.set_collected("reported_symptom", raw[:300])
        _persist_ticket_row(str(ticket.ticket_id), ticket)
    payload = _quick_start_ticket(engine, session_id, issue, domain)
    if issue == "defect":
        payload = _with_saved_symptom(payload, raw)
    return payload


def _require_single_model_name(model: str) -> None:
    """Keep a customer's alternative model guesses unconfirmed."""
    if re.search(r"\b(?:or|either|versus|vs)\b|또는|아니면", model, re.I):
        raise HTTPException(status_code=422, detail=(
            "Please enter one chair model from its product label. "
            "If you are unsure which model you have, ask for help identifying it before confirming."
        ))


def _model_identification_help_payload(engine, session_id: str, message: str) -> Optional[Dict[str, Any]]:
    """Answer a label-location question without storing it as a model name."""
    raw = message.replace("’", "'")
    model_label = r"(?:model\s+(?:number|name|label)|serial(?:[ -]number)?\s+(?:label|sticker|number)|serial\s+number|(?:model|serial)[ -]number\s+sticker)"
    if not re.search(
        rf"\b(?:where|how)\b[^.!?\n]{{0,40}}\b(?:find|locate|look|read)\b[^.!?\n]{{0,45}}\b{model_label}\b|"
        rf"\bwhere(?:'s|\s+is|\s+are)\s+(?:the\s+|my\s+)?{model_label}\b|"
        rf"\b(?:can't|cannot|couldn't|could not)\s+find\s+(?:the\s+|my\s+)?{model_label}\b",
        raw, re.I,
    ):
        return None
    ticket = engine.get_active_session_ticket(session_id)
    ticket_id = str(ticket.ticket_id) if ticket is not None else ""
    node = engine.get_current_node(ticket_id) if ticket_id else None
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    payload["assistant_message"] = (
        "Look for the model name on the serial-number sticker on the chair base, "
        "but check it only if it is visible and easy to reach. "
        "You can use **Snap a photo of the serial sticker** to help read a visible label. "
        "Do not lift, tip, or open the chair to find it. "
        "If the label is inaccessible or unreadable, ask for a person to help identify your chair."
    )
    payload["model_help"] = True
    return payload


def _register_model_ticket(
    engine,
    session_id: str,
    model: str,
    domain: str,
) -> Dict[str, Any]:
    from product_catalog import resolve_model_name  # noqa: WPS433
    from warranty_scope import human_support_reason, is_order_cancel_request  # noqa: WPS433

    raw = model.strip()
    if not raw:
        raise HTTPException(status_code=422, detail="model must not be empty")
    human_reason = _support_interrupt_reason(raw)
    if human_reason:
        return _request_human_handoff(engine, session_id, raw, domain, reason=human_reason)
    model_help = _model_identification_help_payload(engine, session_id, raw)
    if model_help is not None:
        return model_help

    if is_order_cancel_request(raw):
        return _escalate_order_cancel_to_warranty_team(
            engine,
            session_id,
            raw,
            domain,
        )

    from warranty_intake_context import is_valid_model_input, normalize_model_input  # noqa: WPS433

    raw = normalize_model_input(raw)
    _require_single_model_name(raw)
    if not is_valid_model_input(raw):
        raise HTTPException(
            status_code=422,
            detail=(
                "That sounds like a problem description, not a chair model. "
                "Try describing model and issue together (e.g. 'OS-4000T footrest air not inflating'), "
                "or enter just your model (e.g. OS-4000T)."
            ),
        )

    resolved = resolve_model_name(raw) or raw
    ticket = engine.get_active_session_ticket(session_id)
    ticket_id: str

    if ticket is None:
        ticket_id, _root = engine.start_session(session_id, domain)
        engine.submit_answer(ticket_id, "warranty")
    else:
        ticket_id = str(ticket.ticket_id)
        node = engine.get_current_node(ticket_id)
        node_id = node.get("node_id") if node else None
        if node_id == "root":
            engine.submit_answer(ticket_id, "warranty")

    engine.set_model_name(ticket_id, resolved)
    ticket = engine.get_ticket(ticket_id)
    from warranty_intake_context import mark_model_confirmed  # noqa: WPS433

    if ticket is not None:
        mark_model_confirmed(ticket)
        _persist_ticket_row(ticket_id, ticket)
    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    payload["model_registered"] = True
    payload["resolved_model"] = resolved
    return payload


def _escalate_order_cancel_to_warranty_team(
    engine,
    session_id: str,
    message: str,
    domain: str,
) -> Dict[str, Any]:
    """
    Cancel / refund / return: do not answer or enter defect flow.
    Queue for the warranty team and create Freshdesk when possible.
    """
    from warranty_intake_context import persist_intake_summary  # noqa: WPS433
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433
    from warranty_scope import (  # noqa: WPS433
        build_order_cancel_handoff_message,
        is_order_cancel_request,
    )

    existing = engine.get_active_session_ticket(session_id)
    if existing is None:
        ticket_id, _root = engine.start_session(session_id, domain)
        try:
            engine.submit_answer(ticket_id, "warranty")
        except ValueError:
            pass
    else:
        ticket_id = str(existing.ticket_id)

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Warranty session not found.")

    persist_intake_summary(
        ticket,
        summary="Order cancel / refund / return request",
        raw_message=message,
    )
    ticket.set_collected("escalation_reason", "order_cancel")
    ticket.set_collected("order_cancel_request", (message or "")[:500])

    # Never keep cancel text as the chair model name.
    clear_model = is_order_cancel_request(str(getattr(ticket, "model_name", "") or ""))

    with warranty_db_session() as db:
        row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Warranty session not found.")
        row.collected_data = ticket.collected_data
        row.status = "awaiting_admin_review"
        if clear_model:
            row.model_name = ""
        if not str(row.issue_type or "").strip():
            # Keep a visible label for admin / Freshdesk without entering defect tree.
            row.issue_type = "order_cancel"

    try:
        from warranty_freshdesk_case import schedule_freshdesk_case_creation  # noqa: WPS433

        schedule_freshdesk_case_creation(ticket_id)
    except Exception:
        pass

    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    # Stop the flowchart UI — case is with the team.
    if payload.get("ticket"):
        payload["ticket"]["ready_for_issue_type"] = False
        current = payload["ticket"].get("current_node") or {}
        current = dict(current)
        current["is_terminal"] = True
        current["options"] = []
        current["prompt"] = build_order_cancel_handoff_message()
        payload["ticket"]["current_node"] = current
    payload["assistant_message"] = build_order_cancel_handoff_message()
    payload["order_cancel_escalated"] = True
    payload["side_question"] = True
    return payload


_DEFECT_MODEL_REQUIRED_MSG = (
    "Please tell us your chair model first (for example OS-4000T or 3D LTX), "
    "then continue with warranty / defect."
)


def _handoff_message(reason: str, department: str = "warranty", *, notification_sent: bool = False, language: str = "en", notification_status: Optional[str] = None) -> str:
    from warranty_scope import support_contact  # noqa: WPS433
    from customer_safety import support_handoff_message

    phone = support_contact("warranty" if reason == "safety_hazard" else department)["phone"]
    return support_handoff_message(
        language, phone, reason, notification_sent, notification_status=notification_status,
    )


def _support_interrupt_reason(text: str) -> Optional[str]:
    from customer_safety import reported_safety_hazard  # noqa: WPS433
    from warranty_scope import human_support_reason, is_pre_purchase_sales  # noqa: WPS433

    # Pre-existing pain may be a shopping requirement, not an injury from a
    # chair. A physical incident (even with a shopping request) still wins.
    if reported_safety_hazard(text=text, physical_only=is_pre_purchase_sales(text)):
        return "safety_hazard"
    return human_support_reason(text)


def _message_has_warranty_substance(text: str) -> bool:
    """True when the customer described a setup/delivery/defect case beyond asking for a person."""
    from warranty_scope import _WARRANTY_TOPIC_RE  # noqa: WPS433

    cleaned = re.sub(
        r"\b(?:human|real\s+person|live\s+(?:agent|person)|representative|"
        r"customer\s+service|agent|specialist|someone|person|"
        r"call\s+me(?:\s+back)?|callback|phone\s+me|"
        r"speak|talk|connect|transfer|need|want|please|help|assist|review)\b",
        " ",
        text or "",
        flags=re.I,
    )
    return bool(_WARRANTY_TOPIC_RE.search(cleaned))


def _is_bare_opening_human_request(row, message: str, reason: str) -> bool:
    """Opening human taps with no issue path should get phone numbers, not a queue entry."""
    if (reason or "").strip() == "safety_hazard":
        return False
    issue = str(getattr(row, "issue_type", "") or "").strip().lower()
    if issue in ("installation", "delivery", "defect"):
        return False
    node_id = str(getattr(row, "current_node_id", "") or "").strip()
    if node_id and node_id not in ("root", "issue_type"):
        return False
    if _message_has_warranty_substance(message):
        return False
    return True


def _opening_human_contact_payload(engine, session_id: str, ticket_id: str, domain: str) -> Dict[str, Any]:
    from config import SUPPORT_BUSINESS_HOURS, WARRANTY_BUSINESS_HOURS  # noqa: WPS433
    from warranty_scope import department_phone_directory  # noqa: WPS433

    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    payload["side_question"] = True
    payload["assistant_message"] = (
        "I can share the support numbers here. This chat has not opened a warranty "
        "case or queued a callback.\n\n"
        f"{department_phone_directory()}\n\n"
        f"Phone hours: Sales {SUPPORT_BUSINESS_HOURS}; Warranty {WARRANTY_BUSINESS_HOURS}.\n\n"
        "If this is setup, delivery, or a chair malfunction, describe the issue here "
        "and we can continue — or call the number above."
    )
    payload.pop("handoff", None)
    return payload


_SALES_SUBMIT_YES_RE = re.compile(
    r"^\s*(yes|y|yeah|yep|sure|ok|okay|please|submit)(?:\s|,|\.|!|$)",
    re.I,
)
_SALES_SUBMIT_NO_RE = re.compile(
    r"^\s*(no|nope|nah|no\s+thanks)(?:\s|,|\.|!|$)|"
    r"\bi(?:'|’)?ll\s+contact\b|\bi\s+will\s+contact\b|\bi(?:'|’)?ll\s+call\b",
    re.I,
)


def _clear_sales_submit_consent(row_or_ticket) -> None:
    if row_or_ticket is None or not hasattr(row_or_ticket, "set_collected"):
        return
    row_or_ticket.set_collected("awaiting_sales_submit_consent", False)
    row_or_ticket.set_collected("sales_submit_pending_text", "")


def _maybe_handle_sales_submit_consent(engine, ticket, answer: str) -> Optional[Dict[str, Any]]:
    """Yes/no after a Sales-owned delivery side question (address change, etc.)."""
    if ticket is None:
        return None
    collected = ticket.get_collected()
    if not collected.get("awaiting_sales_submit_consent"):
        return None
    raw = (answer or "").strip()
    if not raw:
        return None
    ticket_id = str(ticket.ticket_id)
    session_id = str(ticket.session_id)
    domain = str(ticket.domain or DEFAULT_WARRANTY_DOMAIN)
    pending = str(collected.get("sales_submit_pending_text") or "").strip() or raw
    node = engine.get_current_node(ticket_id) or {}

    if _SALES_SUBMIT_YES_RE.match(raw) or re.search(r"\bsubmit\b.{0,20}\bsales\b", raw, re.I):
        _clear_sales_submit_consent(ticket)
        engine.persist_collected_data(ticket_id, str(ticket.collected_data or "{}"))
        return _request_human_handoff(
            engine,
            session_id,
            pending,
            domain,
            reason="sales_submit",
        )

    if _SALES_SUBMIT_NO_RE.search(raw):
        from warranty_scope import SALES_PHONE  # noqa: WPS433
        from warranty_side_questions import _reprompt_current  # noqa: WPS433

        _clear_sales_submit_consent(ticket)
        engine.persist_collected_data(ticket_id, str(ticket.collected_data or "{}"))
        message = (
            f"No problem. Sales handles that at **{SALES_PHONE}**, and I have not "
            f"changed anything on your order.\n\n{_reprompt_current(node)}"
        )
        return _build_side_question_response(
            engine, ticket_id, message, customer_text=raw
        )

    from warranty_side_questions import _reprompt_current  # noqa: WPS433

    clarify = (
        "Please reply **yes** to submit this to Sales for review, or **no** if you "
        "prefer to contact Sales yourself. Submitting does **not** change your order.\n\n"
        f"{_reprompt_current(node)}"
    )
    return _build_side_question_response(
        engine, ticket_id, clarify, customer_text=raw
    )


def _request_human_handoff(engine, session_id: str, message: str, domain: str, *, reason: str = "customer_request") -> Dict[str, Any]:
    """Persist a visible support request without claiming a live transfer/email."""
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433
    from warranty_notification_jobs import initialize_notification_storage, enqueue_notification
    from customer_safety import detect_customer_language, reported_safety_hazard, requested_customer_language
    from sqlalchemy import text as sql_text

    initialize_notification_storage()

    ticket = _get_open_session_ticket(engine, session_id)
    if ticket is None:
        ticket_id, _root = engine.start_session(session_id, domain)
    else:
        ticket_id = str(ticket.ticket_id)
    with warranty_db_session() as db:
        db.execute(sql_text("BEGIN IMMEDIATE"))
        row = db.query(WarrantyTicket).filter(WarrantyTicket.ticket_id == ticket_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Warranty session not found.")
        collected = row.get_collected()
        had_safety_report = collected.get("human_support_reason") == "safety_hazard"
        saved_safety_report = str(collected.get("human_support_safety_report") or "")
        if had_safety_report and not saved_safety_report:
            previous_request = str(collected.get("human_support_request") or "")
            if reported_safety_hazard(text=previous_request):
                saved_safety_report = previous_request
                row.set_collected("human_support_safety_report", previous_request[:2000])
        prior_language = str(collected.get("human_support_language") or detect_customer_language(str(collected.get("human_support_request") or "")))
        language = detect_customer_language(message, default=prior_language)
        current_hazard = reported_safety_hazard(text=message)
        if had_safety_report:
            reason = "safety_hazard"
            # A short English acknowledgement must not replace instructions
            # the customer has already received in their original language.
            if not current_hazard and not requested_customer_language(message):
                language = prior_language
        if _is_bare_opening_human_request(row, message, reason):
            # Contact-only: no Freshdesk queue and no awaiting_admin_review.
            return _opening_human_contact_payload(engine, session_id, ticket_id, domain)
        from warranty_scope import is_delivery_inquiry, wants_sales_contact  # noqa: WPS433

        department = str(row.get_collected().get("human_support_department") or "warranty")
        if str(row.issue_type or "") == "delivery" or is_delivery_inquiry(message):
            department = "sales"
        if wants_sales_contact(message) or reason == "sales_submit":
            department = "sales"
        if reason == "safety_hazard":
            department = "warranty"
        row.set_collected("human_support_requested", True)
        row.set_collected("human_support_reason", reason)
        row.set_collected("human_support_department", department)
        row.set_collected("human_support_requested_at", _now_cst_iso())
        row.set_collected("human_support_request", message[:2000])
        row.set_collected("human_support_language", language)
        _clear_sales_submit_consent(row)
        if reason == "safety_hazard" and current_hazard and not saved_safety_report:
            row.set_collected("human_support_safety_report", message[:2000])
        row.set_collected("human_support_previous_node", str(row.current_node_id or ""))
        source_key = f"{ticket_id}:{department}:{'safety' if reason == 'safety_hazard' else 'support'}"
        row.set_collected("human_support_notification_source", source_key)
        row.status = "awaiting_admin_review"
        enqueue_notification(kind="handoff", ticket_id=ticket_id, source_key=source_key, db=db)
    ticket = engine.get_ticket(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, engine.get_current_node(ticket_id), engine=engine)
    payload["side_question"] = True
    return payload


def _clarification_response(engine, ticket_id: str, answer: str, clarify: str) -> Dict[str, Any]:
    """Offer support after a repeat; stop an unresolved loop on its third turn."""
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    with warranty_db_session() as db:
        row = db.query(WarrantyTicket).filter(WarrantyTicket.ticket_id == ticket_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Warranty session not found.")
        collected = row.get_collected()
        node_id = str(row.current_node_id or "")
        same_node = collected.get("clarification_node") == node_id
        from warranty_nlp import is_symptom_description  # noqa: WPS433

        # A part, error, or symptom stays on the step. Only a real miss counts
        # toward the handoff, so "Sensor" after "trapping error" is kept.
        symptom = is_symptom_description(answer)
        count = int(collected.get("clarification_count") or 0)
        if not symptom:
            count = count + 1 if same_node else 1
            row.set_collected("clarification_count", count)
        if symptom:
            saved = [str(item) for item in (collected.get("reported_symptoms") or []) if str(item).strip()]
            trimmed = " ".join(answer.split())[:160]
            if trimmed and trimmed not in saved:
                saved.append(trimmed)
            row.set_collected("reported_symptoms", saved[-6:])
            row.set_collected("reported_symptom", trimmed)
        row.set_collected("clarification_node", node_id)
        session_id, domain = str(row.session_id), str(row.domain or DEFAULT_WARRANTY_DOMAIN)
    # Answer-first: one clarify is enough. A second miss on the same node
    # becomes an honest handoff instead of another option-mismatch loop.
    if not symptom and count >= 2:
        return _request_human_handoff(engine, session_id, answer, domain, reason="clarification_loop")
    if symptom:
        saved_text = " ".join(answer.split())[:160]
        clarify = f'I saved what you described: **"{saved_text}"**.\n\n{clarify}'
    payload = _build_side_question_response(engine, ticket_id, clarify, customer_text=answer)
    return payload


def _is_workflow_confusion(text: str) -> bool:
    """Recognize confusion about the choices, not genuine product questions."""
    return bool(re.search(
        r"\b(?:can(?:not|'t)|could(?:not|n't))\s+(?:tell|choose|understand)\b[^.!?\n]{0,60}\b(?:which|those|choices?|options?|labels?)\b|"
        r"\b(?:do\s+not|don't)\s+understand\s+(?:these|those|the)\s+(?:choices?|options?|labels?)\b|"
        r"\bnone\s+of\s+(?:these|those|the)\s+(?:choices?|options?|labels?)\b|"
        r"\b(?:choices?|options?|labels?)\s+(?:don't|do\s+not)\s+make\s+sense\b|"
        r"(?:어떤|어느)[^.!?\n]{0,20}(?:선택|항목)[^.!?\n]{0,20}모르|선택지[^.!?\n]{0,20}이해[^.!?\n]{0,10}안|"
        r"\bno\s+(?:entiendo|s[eé])\b[^.!?\n]{0,35}\b(?:opci[oó]n|opciones|elegir)\b",
        text.replace("’", "'"), re.I,
    ))


def _answer_selects_defect(node: Optional[dict], answer: str) -> bool:
    if not node or str(node.get("node_id") or "") != "issue_type":
        return False
    key = str(answer or "").strip().lower()
    if key in {"defect", "warranty / defect", "warranty/defect"}:
        return True
    for opt in node.get("options") or []:
        opt_key = str(opt.get("answer_key") or "").strip().lower()
        label = str(opt.get("label") or "").strip().lower()
        if opt_key != "defect":
            continue
        if key in {opt_key, label}:
            return True
        if key and (key in label or label in key):
            return True
    return False


def _guard_defect_requires_model(engine, ticket_id: str, answer: str) -> Optional[str]:
    node = engine.get_current_node(ticket_id)
    if not _answer_selects_defect(node, answer):
        return None
    ticket = engine.get_ticket(ticket_id)
    if ticket is not None and str(getattr(ticket, "model_name", "") or "").strip():
        return None
    return _DEFECT_MODEL_REQUIRED_MSG


def _validate_text_before_submit(engine, ticket_id: str, answer: str) -> None:
    node = engine.get_current_node(ticket_id)
    if not node or node.get("type") != "question_text":
        return

    node_id = str(node.get("node_id") or "")
    if node_id not in _DELIVERY_TEXT_NODES:
        return

    ticket = engine.get_ticket(ticket_id)
    model_name = str(getattr(ticket, "model_name", None) or "")

    from delivery_intake import validate_delivery_text_answer  # noqa: WPS433

    validate_delivery_text_answer(node_id, answer, model_name=model_name)


_DELIVERY_TEXT_NODES = frozenset(
    {
        "delivery_get_name",
        "delivery_get_tracking_number",
        "delivery_status_get_order_email",
        "delivery_status_get_tracking",
    }
)


def _persist_ticket_row(ticket_id: str, ticket) -> None:
    """Flush in-memory ticket field changes (e.g. collected_data) to SQLite."""
    if ticket is None:
        return
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    with warranty_db_session() as db:
        row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if row is None:
            return
        row.collected_data = ticket.collected_data
        if getattr(ticket, "model_name", None):
            row.model_name = ticket.model_name


def _maybe_side_question_message(engine, ticket_id: str, answer: str) -> Optional[str]:
    from warranty_error_code_gate import (  # noqa: WPS433
        format_midflow_error_code_help,
        is_gate_node,
    )
    from warranty_intake_context import try_side_question_for_ticket  # noqa: WPS433
    from warranty_scope import (  # noqa: WPS433
        build_warranty_scope_refusal,
        evaluate_warranty_scope,
        is_sales_workflow_answer,
    )

    if is_sales_workflow_answer(answer):
        return build_warranty_scope_refusal("sales")

    node = engine.get_current_node(ticket_id)
    node_id = str(node.get("node_id") or "") if node else ""
    ticket = engine.get_ticket(ticket_id)
    issue_type = str(getattr(ticket, "issue_type", "") or "") if ticket else ""

    from warranty_common_questions import looks_like_factual_common_question  # noqa: WPS433

    if looks_like_factual_common_question(answer):
        faq = try_side_question_for_ticket(engine, ticket_id, answer)
        if faq:
            return faq

    if node and not is_gate_node(node_id):
        from warranty_side_questions import _looks_like_valid_workflow_answer  # noqa: WPS433

        if ticket is not None and not _looks_like_valid_workflow_answer(node, answer):
            scope = evaluate_warranty_scope(
                answer,
                node_id=node_id,
                issue_type=issue_type or None,
            )
            if scope.is_blocked:
                return build_warranty_scope_refusal(scope.reason)

            prompt = str(node.get("prompt") or "").strip()
            mid = format_midflow_error_code_help(
                ticket,
                answer,
                reprompt=prompt or "Please choose one of the options above to continue.",
            )
            if mid:
                _persist_ticket_row(ticket_id, ticket)
                return mid

    if ticket is not None:
        scope = evaluate_warranty_scope(
            answer,
            node_id=node_id,
            issue_type=issue_type or None,
        )
        if scope.is_blocked:
            return build_warranty_scope_refusal(scope.reason)

    return try_side_question_for_ticket(engine, ticket_id, answer)


def _pending_suggestion_from_ticket(ticket) -> Optional[Dict[str, str]]:
    from warranty_nlp import PENDING_SUGGESTED_KEY, PENDING_SUGGESTED_LABEL  # noqa: WPS433

    if ticket is None:
        return None
    collected = ticket.get_collected() if hasattr(ticket, "get_collected") else {}
    key = str(collected.get(PENDING_SUGGESTED_KEY) or "").strip()
    if not key:
        return None
    label = str(collected.get(PENDING_SUGGESTED_LABEL) or key).strip() or key
    return {"answer_key": key, "label": label}


def _write_pending_suggestion(engine, ticket_id: str, option: Optional[dict]) -> None:
    import json as _json  # noqa: WPS433

    from warranty_nlp import PENDING_SUGGESTED_KEY, PENDING_SUGGESTED_LABEL  # noqa: WPS433

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        return
    collected = ticket.get_collected()
    if option and str(option.get("answer_key") or "").strip():
        collected[PENDING_SUGGESTED_KEY] = str(option.get("answer_key") or "").strip()
        collected[PENDING_SUGGESTED_LABEL] = str(
            option.get("label") or option.get("answer_key") or ""
        ).strip()
    else:
        collected.pop(PENDING_SUGGESTED_KEY, None)
        collected.pop(PENDING_SUGGESTED_LABEL, None)
    engine.persist_collected_data(ticket_id, _json.dumps(collected))


def _interpreted_option_payload(node: dict, mapped_key: str, fallback_label: str) -> Dict[str, str]:
    from warranty_nlp import option_label_for  # noqa: WPS433

    label = option_label_for(node, mapped_key) if node else ""
    if not label or label == mapped_key:
        label = (fallback_label or mapped_key).strip()[:80] or mapped_key
    return {"answer_key": mapped_key, "label": label}


def _record_unmapped_phrase(engine, ticket_id: str, node: dict, answer: str) -> None:
    from warranty_nlp import append_unmapped_phrase  # noqa: WPS433
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    node_id = str(node.get("node_id") or "")
    if not node_id:
        ticket = engine.get_ticket(ticket_id)
        node_id = str(getattr(ticket, "current_node_id", "") or "")
    with warranty_db_session() as db:
        row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if row is None:
            return
        updated = append_unmapped_phrase(
            row.get_collected().get("unmapped_phrases"),
            node_id=node_id,
            text=answer,
        )
        row.set_collected("unmapped_phrases", json.dumps(updated))


def _open_session_ticket(engine, session_id: str, domain: str) -> str:
    """Open a warranty session without advancing into the issue-type menu."""
    existing = engine.get_active_session_ticket(session_id)
    if existing is None:
        ticket_id, _root = engine.start_session(session_id, domain)
        return str(ticket_id)
    return str(existing.ticket_id)


def _open_warranty_menu_ticket(engine, session_id: str, domain: str) -> str:
    existing = engine.get_active_session_ticket(session_id)
    if existing is None:
        ticket_id, _root = engine.start_session(session_id, domain)
        try:
            engine.submit_answer(ticket_id, "warranty")
        except ValueError:
            pass
        return str(ticket_id)
    return str(existing.ticket_id)


def _refuse_warranty_scope_payload(
    engine,
    session_id: str,
    domain: str,
    reason: str,
    *,
    customer_text: str = "",
) -> Dict[str, Any]:
    from warranty_scope import build_warranty_scope_refusal  # noqa: WPS433

    ticket_id = _open_session_ticket(engine, session_id, domain)
    return _build_side_question_response(
        engine,
        ticket_id,
        build_warranty_scope_refusal(reason),
        hide_workflow_options=True,
        sales_offer_text=customer_text,
    )


def _should_start_verified_delivery(message: str) -> bool:
    from delivery_intake import is_plausible_order_id, looks_like_delivery_report  # noqa: WPS433
    from warranty_common_questions import looks_like_factual_common_question  # noqa: WPS433
    from warranty_intake import is_obvious_delivery_inquiry  # noqa: WPS433
    from warranty_scope import (  # noqa: WPS433
        is_delivery_inquiry,
        is_pre_purchase_sales,
        is_pre_purchase_shipping_policy,
    )

    if is_pre_purchase_sales(message) or is_pre_purchase_shipping_policy(message):
        return False
    if looks_like_factual_common_question(message):
        return False
    if is_plausible_order_id(message):
        return True
    from warranty_side_questions import mentioned_order_number  # noqa: WPS433

    if mentioned_order_number(message) and re.search(
        r"\border\b|#|status|track|where|ticket\s+number",
        message,
        re.I,
    ):
        return True
    return bool(
        is_delivery_inquiry(message)
        or is_obvious_delivery_inquiry(message)
        or looks_like_delivery_report(message)
    )


_OPENING_ISSUE_NODE = {
    "node_id": "issue_type",
    "type": "question",
    "prompt": "Which area do you need help with: setup, delivery, or a chair malfunction?",
    "options": [
        {"answer_key": "installation", "label": "Installation Issue"},
        {"answer_key": "delivery", "label": "Delivery Issue"},
        {"answer_key": "defect", "label": "Defect / Malfunction"},
    ],
}


def _answer_preserving_case(engine, ticket, node: dict, text: str) -> Optional[Dict[str, Any]]:
    """Handle a separate question without replacing the original support branch."""
    from delivery_intake import is_plausible_order_id, map_delivery_free_text
    from warranty_common_questions import _is_exact_option_text
    from warranty_scope import support_contact
    from warranty_side_questions import answer_ambiguous_remote_display, answer_pre_purchase_product_media

    if _is_exact_option_text(node, text):
        return None
    ticket_id = str(ticket.ticket_id)
    reply = answer_pre_purchase_product_media(text, ticket=ticket) or answer_ambiguous_remote_display(node, text)
    if reply:
        return _build_side_question_response(
            engine, ticket_id, reply, customer_text=text, offer_workflow_resolution=False,
        )

    # A short model/serial-looking number alone is insufficient to override
    # an existing setup or repair task. Explicit delivery language can offer
    # verification without reclassifying or closing that case.
    purpose = str(getattr(ticket, "issue_type", "") or "")
    if purpose not in {"installation", "defect"} or str(ticket.status) != "in_progress" or is_plausible_order_id(text):
        return None
    delivery_kind = map_delivery_free_text("delivery_intent_q", text)
    delivery_damage = delivery_kind == "damage_issue" and bool(re.search(
        r"\b(?:delivery|delivered|arrived|shipped|shipment|shipping\s+box)\b", text, re.I,
    )) and bool(re.search(r"\b(?:damag\w*|broken|cracked|crushed|dent\w*|wrong\s+item|missing)\b", text, re.I))
    if not delivery_damage and not _should_start_verified_delivery(text):
        return None
    sales = support_contact("sales", str(getattr(ticket, "domain", "") or ""))["phone"]
    if delivery_damage:
        reply = (
            "This sounds like a delivery damage or missing-item report. I haven't opened a new claim. "
            f"Contact **Sales at {sales}** with your order number and a description of what arrived. "
            "You can also verify the order in the delivery form below. Your current support case is unchanged."
        )
    else:
        reply = (
            "To verify your delivery, enter your **order number** and the **email used at checkout** "
            "in the secure delivery form below. I haven't looked up the order yet. "
            "Your current support case is unchanged."
        )
    payload = _build_side_question_response(
        engine, ticket_id, reply, customer_text=text, offer_workflow_resolution=False,
    )
    payload["delivery_lookup_required"] = True
    return payload


def _try_opening_question_payload(
    engine,
    session_id: str,
    message: str,
    domain: str,
) -> Optional[Dict[str, Any]]:
    """Answer a first-turn question instead of ignoring it for the issue menu."""
    from types import SimpleNamespace

    from warranty_common_questions import (  # noqa: WPS433
        is_sales_bound_opening_question,
        try_factual_common_question,
    )
    from warranty_intake_context import persist_intake_summary  # noqa: WPS433
    from warranty_scope import evaluate_warranty_scope  # noqa: WPS433
    from warranty_side_questions import answer_pre_purchase_product_media

    stub = SimpleNamespace(domain=domain)
    media = answer_pre_purchase_product_media(message, ticket=stub)
    if media:
        ticket_id = _open_session_ticket(engine, session_id, domain)
        return _build_side_question_response(
            engine, ticket_id, media, customer_text=message, hide_workflow_options=True, offer_workflow_resolution=False,
        )
    factual = try_factual_common_question(_OPENING_ISSUE_NODE, message, ticket=stub)
    policy_backed = False
    if factual is None:
        from sales_policy import (  # noqa: WPS433
            TOPIC_INTERNATIONAL,
            TOPIC_REMOTE_SHIPPING,
            TOPIC_RESTRICTED_REGION,
            TOPIC_SHIPPING,
            TOPIC_WHITE_GLOVE,
            detect_topic,
            policy_answer,
        )

        topic = detect_topic(message)
        if topic in {
            TOPIC_SHIPPING,
            TOPIC_WHITE_GLOVE,
            TOPIC_INTERNATIONAL,
            TOPIC_REMOTE_SHIPPING,
            TOPIC_RESTRICTED_REGION,
        }:
            factual = policy_answer(topic, domain, message)
            policy_backed = factual is not None
    if factual:
        hide_menu = policy_backed or is_sales_bound_opening_question(message)
        ticket_id = (
            _open_session_ticket(engine, session_id, domain)
            if hide_menu
            else _open_warranty_menu_ticket(engine, session_id, domain)
        )
        ticket = engine.get_ticket(ticket_id)
        persist_intake_summary(ticket, raw_message=message)
        if ticket is not None:
            _persist_ticket_row(ticket_id, ticket)
        node = engine.get_current_node(ticket_id) or (
            {"node_id": "root"} if hide_menu else _OPENING_ISSUE_NODE
        )
        reply = try_factual_common_question(node, message, ticket=ticket) or factual
        return _build_side_question_response(
            engine,
            ticket_id,
            reply,
            customer_text=message,
            hide_workflow_options=hide_menu,
        )
    scope = evaluate_warranty_scope(message)
    if scope.is_blocked and scope.reason != "order_cancel":
        return _refuse_warranty_scope_payload(
            engine, session_id, domain, scope.reason, customer_text=message
        )
    return None


def _build_side_question_response(
    engine,
    ticket_id: str,
    message: str,
    *,
    customer_text: str = "",
    suggested_option: Optional[Dict[str, str]] = None,
    hide_workflow_options: bool = False,
    offer_workflow_resolution: bool = True,
    sales_offer_text: str = "",
) -> Dict[str, Any]:
    """``sales_offer_text`` is the shopper's question when it is not logged here as ``customer_text``."""
    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    node_id = str((node or {}).get("node_id") or getattr(ticket, "current_node_id", "") or "")
    try:
        from warranty_chat_timeline import append_chat_event  # noqa: WPS433

        if customer_text.strip():
            append_chat_event(
                ticket,
                role="user",
                kind="side_question",
                text=customer_text,
                node_id=node_id,
            )
        if message.strip():
            append_chat_event(
                ticket,
                role="assistant",
                kind="side_question",
                text=message,
                node_id=node_id,
            )
            # Refresh after persist.
            ticket = engine.get_ticket(ticket_id) or ticket
    except Exception:
        pass
    session_id = str(getattr(ticket, "session_id", "") or "")
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    payload["side_question"] = True
    payload["assistant_message"] = message
    at_issue_menu = node_id in ("", "root", "issue_type")
    should_hide = hide_workflow_options
    if at_issue_menu and not should_hide and customer_text.strip():
        try:
            from warranty_common_questions import is_sales_bound_opening_question  # noqa: WPS433

            should_hide = is_sales_bound_opening_question(customer_text)
        except ImportError:
            should_hide = False
        if not should_hide:
            try:
                from warranty_scope import evaluate_warranty_scope  # noqa: WPS433

                scope = evaluate_warranty_scope(customer_text)
                should_hide = bool(
                    scope.is_blocked and scope.reason != "order_cancel"
                )
            except Exception:
                pass
    if at_issue_menu and should_hide:
        payload["hide_workflow_options"] = True
    try:
        from warranty_scope import should_offer_sales_chat  # noqa: WPS433

        if should_offer_sales_chat(customer_text or sales_offer_text, message):
            payload["sales_chat_offer"] = True
    except ImportError:
        pass
    suggestion = suggested_option or _pending_suggestion_from_ticket(ticket)
    if suggestion:
        payload["suggested_option"] = suggestion
    # After a published side answer, ask whether it resolved the question.
    clarify_markers = (
        "please tap",
        "which area",
        "i won't start",
        "sounds like",
        "pick a different",
        "tell us your chair model",
    )
    lowered = message.lower()
    if (
        offer_workflow_resolution
        and message.strip()
        and not any(marker in lowered for marker in clarify_markers)
        and not payload.get("help_offer_options")
    ):
        issue = str(getattr(ticket, "issue_type", "") or "").strip().lower()
        if issue == "delivery":
            payload["help_offer_options"] = [
                {"answer_key": "delivery_answered", "label": "Yes — that answered my question"},
                {"answer_key": "yes_team_help", "label": "No — I still need delivery help"},
            ]
        elif issue in {"installation", "defect"}:
            payload["help_offer_options"] = [
                {"answer_key": "no_self_help", "label": "Yes — that fixed / answered it"},
                {"answer_key": "yes_team_help", "label": "No — I still need help"},
            ]
        else:
            payload["help_offer_options"] = [
                {"answer_key": "delivery_answered", "label": "Yes — that answered my question"},
                {"answer_key": "yes_team_help", "label": "No — I still need help"},
            ]
        if "use the check below" not in lowered and "tell us whether" not in lowered:
            payload["assistant_message"] = (
                f"{message.rstrip()}\n\n"
                "**Did that answer your question?** Use the check below."
            )
    return payload


def _submit_mapped_answer(
    engine,
    ticket_id: str,
    mapped: str,
    answer: str,
    node: dict,
) -> tuple[dict, bool, None, Dict[str, str]]:
    _write_pending_suggestion(engine, ticket_id, None)
    result = engine.submit_answer(
        ticket_id,
        mapped,
        customer_display=answer,
    )
    return (
        result,
        True,
        None,
        _interpreted_option_payload(node, mapped, answer),
    )


def _clarify_menu_answer(
    engine,
    ticket_id: str,
    node: dict,
    answer: str,
) -> tuple[Optional[dict], bool, Optional[str], Optional[Dict[str, str]]]:
    from warranty_nlp import (  # noqa: WPS433
        build_clarifying_workflow_message,
        is_suggestion_confirmation,
        is_suggestion_rejection,
        node_has_yes_no_options,
        public_option,
        suggest_closest_option,
    )

    ticket = engine.get_ticket(ticket_id)
    pending = _pending_suggestion_from_ticket(ticket)
    valid = {
        str(opt.get("answer_key") or "")
        for opt in node.get("options") or []
        if str(opt.get("answer_key") or "")
    }
    pending_key = str((pending or {}).get("answer_key") or "")
    if pending_key and pending_key in valid and not node_has_yes_no_options(node):
        if is_suggestion_confirmation(answer):
            return _submit_mapped_answer(engine, ticket_id, pending_key, answer, node)
        if is_suggestion_rejection(answer):
            _write_pending_suggestion(engine, ticket_id, None)
            return (
                None,
                False,
                "No problem — please tap one of the options below, or rephrase.",
                None,
            )

    closest = suggest_closest_option(list(node.get("options") or []), answer)
    if closest and str(closest.get("answer_key") or "") in valid:
        suggestion = public_option(closest)
        _write_pending_suggestion(engine, ticket_id, suggestion)
        return (
            None,
            False,
            build_clarifying_workflow_message(node, answer, closest=closest),
            None,
        )

    _write_pending_suggestion(engine, ticket_id, None)
    _record_unmapped_phrase(engine, ticket_id, node, answer)
    return None, False, build_clarifying_workflow_message(node, answer), None


def _submit_answer_with_nlp(
    engine,
    ticket_id: str,
    answer: str,
) -> tuple[Optional[dict], bool, Optional[str], Optional[Dict[str, str]]]:
    """
    Submit a workflow answer.

    Exact answer_key / option label still advances immediately. Free text on
    menu nodes is mapped with heuristics + high-confidence NLP; a unique
    match advances, otherwise the customer is asked to tap or rephrase.
    A near-miss stores one suggested option so "yes" can confirm it.
    Text-capture nodes and error-code gates still accept typed answers.

    Returns (submit_result, nlp_interpreted, clarifying_message, interpreted_option).
    When clarifying_message is set, the workflow does not advance.
    """
    _validate_text_before_submit(engine, ticket_id, answer)

    node = engine.get_current_node(ticket_id)
    node_id = str(node.get("node_id") or "") if node else ""

    from warranty_error_code_gate import is_gate_node, map_gate_free_text  # noqa: WPS433
    from warranty_nlp import interpret_warranty_answer  # noqa: WPS433
    from warranty_side_questions import explicit_remote_display_answer_key

    if node:
        mapped_remote = explicit_remote_display_answer_key(node, answer)
        if mapped_remote and any(opt.get("answer_key") == mapped_remote for opt in node.get("options") or ()):
            return _submit_mapped_answer(engine, ticket_id, mapped_remote, answer, node)

    if node and is_gate_node(node_id):
        mapped = map_gate_free_text(node_id, answer)
        if mapped:
            return _submit_mapped_answer(engine, ticket_id, mapped, answer, node)
        try:
            return engine.submit_answer(ticket_id, answer), False, None, None
        except ValueError as exc:
            if "did not match any option" not in str(exc):
                raise
            return (
                None,
                False,
                (
                    "Please tap one of the buttons above, type **yes** or **no**, "
                    "or enter the error code exactly as shown (for example: C6, E5)."
                ),
                None,
            )

    try:
        result = engine.submit_answer(ticket_id, answer)
        _write_pending_suggestion(engine, ticket_id, None)
        return result, False, None, None
    except ValueError as exc:
        msg = str(exc)
        if "did not match any option" not in msg:
            raise

        node = engine.get_current_node(ticket_id)
        if not node:
            raise

        from delivery_intake import map_delivery_free_text  # noqa: WPS433

        current_id = str(node.get("node_id") or "")
        delivery_key = map_delivery_free_text(current_id, answer)
        if delivery_key and delivery_key in {str(o.get("answer_key") or "") for o in node.get("options") or []}:
            result, interpreted, clarify, option = _submit_mapped_answer(engine, ticket_id, delivery_key, answer, node)
            return _carry_delivery_detail(engine, ticket_id, current_id, delivery_key, answer, result), interpreted, clarify, option

        # Free-text capture nodes may normalize input; safe to store as typed.
        if node.get("type") == "question_text":
            mapped = interpret_warranty_answer(node, answer)
            if mapped and mapped != answer:
                return _submit_mapped_answer(engine, ticket_id, mapped, answer, node)
            return None, False, build_clarifying_workflow_message_safe(node, answer), None

        if node.get("options"):
            mapped = interpret_warranty_answer(node, answer)
            if not mapped and str(node.get("node_id") or "") == "issue_type":
                from warranty_nlp import interpret_issue_type  # noqa: WPS433

                guessed = interpret_issue_type(answer)
                valid = {
                    str(opt.get("answer_key") or "")
                    for opt in node.get("options") or []
                }
                if guessed in valid:
                    mapped = guessed
            if mapped:
                return _submit_mapped_answer(engine, ticket_id, mapped, answer, node)
            return _clarify_menu_answer(engine, ticket_id, node, answer)

        return None, False, build_clarifying_workflow_message_safe(node, answer), None


def _recover_explicit_component_correction(engine, ticket_id: str, answer: str) -> bool:
    """Replay a confirmed repair path when the customer clearly corrects its part.

    Only the existing component menu is eligible; ambiguous corrections and
    terminal/review cases never change a diagnostic branch automatically.
    The full conversation remains in its separate message log.
    """
    ticket = engine.get_ticket(ticket_id)
    if ticket is None or str(ticket.status) != "in_progress" or str(ticket.issue_type) != "defect":
        return False
    node = engine.get_current_node(ticket_id) or {}
    if str(node.get("node_id") or "") == "defect_problem_type" or node.get("type") == "terminal" or node.get("is_terminal"):
        return False
    if not re.search(r"^\s*no\b|\b(?:actually|instead|wrong|not\s+(?:an?\s+)?(?:airbag|inflation|power|remote|heating|recline|footrest|cosmetic)\s+(?:problem|issue))\b", answer, re.I):
        return False

    from warranty_nlp import _heuristic_option_match
    from warranty_workflow import _NODES

    choices = list((_NODES.get("defect_problem_type") or {}).get("options") or [])
    corrected = _heuristic_option_match(choices, answer)
    previous = str(ticket.defect_type or "")
    if not corrected or corrected == previous:
        return False
    turns = engine.get_turns(ticket_id)
    if not any(str(turn.node_id) == "defect_problem_type" for turn in turns):
        return False
    collected = ticket.get_collected()
    corrections = list(collected.get("workflow_corrections") or [])
    corrections.append({"previous_component": previous, "corrected_component": corrected,
                        "customer_text": answer[:1000], "created_at": _now_cst_iso(),
                        "previous_checks": [{"node_id": str(turn.node_id),
                                             "customer_answer": str(turn.customer_answer or "")[:1000]}
                                            for turn in turns if str(turn.node_id).startswith("defect_")][-20:]})
    for _ in turns:
        current = engine.get_current_node(ticket_id) or {}
        if str(current.get("node_id") or "") == "defect_problem_type":
            break
        if not engine.can_go_back(ticket_id):
            return False
        engine.go_back(ticket_id)
    current_ticket = engine.get_ticket(ticket_id)
    if current_ticket is not None:
        for key, value in collected.items():
            if key.startswith(("customer_", "privacy_", "intake_")):
                current_ticket.set_collected(key, value)
        current_ticket.set_collected("workflow_corrections", corrections[-10:])
        _persist_ticket_row(ticket_id, current_ticket)
    return str((engine.get_current_node(ticket_id) or {}).get("node_id") or "") == "defect_problem_type"


_NO_IDENTITY_PIECE_RE = re.compile(
    r"\b(don'?t|do not|dont)\s+(have|know|remember)\b|\b(can'?t|cannot|couldn'?t)\s+find\b|\bno order (number|#)\b|"
    r"\b(skip|not sure|lost)\b",
    re.I,
)


def _delivery_identity_reply(engine, ticket_id: str, node: Optional[dict], answer: str) -> tuple[Optional[str], str]:
    """Collect order number and checkout email across turns before a lookup.

    Returns (reply, answer): a reply keeps the question open; otherwise answer
    is the text to submit, combined from both pieces when available.
    """
    from delivery_intake import IDENTITY_NODES, delivery_identity_parts, detect_delivery_spec_question  # noqa: WPS433
    from warranty_common_questions import (  # noqa: WPS433
        looks_like_confusion,
        looks_like_factual_common_question,
    )

    node_id = str((node or {}).get("node_id") or "")
    if node_id not in IDENTITY_NODES:
        return None, answer
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        return None, answer
    from pii_redact import mask_email  # noqa: WPS433

    if (
        looks_like_factual_common_question(answer)
        or looks_like_confusion(answer)
        or detect_delivery_spec_question(answer)
        or re.search(r"[\uac00-\ud7a3]", answer)
    ):
        return None, answer

    collected = ticket.get_collected()
    order, email = delivery_identity_parts(answer)
    order = order or str(collected.get("pending_order_number") or collected.get("order_number") or "").lstrip("#")
    email = email or str(collected.get("pending_checkout_email") or "")
    declined = bool(_NO_IDENTITY_PIECE_RE.search(answer))
    if order and email:
        return None, f"#{order} {email}"
    if not order and not email:
        prompt = str((node or {}).get("prompt") or "").strip()
        if declined:
            return (
                "Your order number is in the order confirmation email (for example #12345). "
                "Please send it together with the email used at checkout. If you can't find it, "
                "send the checkout email and Sales can help locate the order.\n\n"
                f"{prompt}"
            ), answer
        return (
            "To look up your delivery, please send your **order number** and the "
            "**email address** used at checkout together — for example `#12345 buyer@example.com`.\n\n"
            f"{prompt}"
        ), answer
    if node_id != "delivery_status_get_order_email":
        # A damage report only needs something our team can match; the status lookup needs both.
        return None, answer
    if declined:
        return None, (f"#{order}" if order else email)
    if order:
        ticket.set_collected("pending_order_number", order)
        reply = (
            f"I have order number **{order}**. Please also send the email used at checkout — "
            "the lookup needs both."
        )
    else:
        ticket.set_collected("pending_checkout_email", email)
        reply = (
            f"I have the checkout email **{mask_email(email)}**. Please also send the order number from your "
            "order confirmation email (for example #12345) — the lookup needs both. "
            "If you can't find it, type *no order number*."
        )
    engine.persist_collected_data(ticket_id, str(ticket.collected_data or "{}"))
    return reply, answer


def _carry_delivery_detail(engine, ticket_id: str, node_id: str, mapped: str, answer: str, result: dict) -> dict:
    """A tracking number or order details typed at the 'do you have tracking' question go straight to lookup."""
    from delivery_intake import TRACKING_QUESTION_NODES, delivery_identity_parts, is_plausible_tracking_number  # noqa: WPS433

    if node_id not in TRACKING_QUESTION_NODES:
        return result
    if mapped == "has_tracking" and is_plausible_tracking_number(answer.strip()):
        return engine.submit_answer(ticket_id, answer.strip())
    if mapped == "no_tracking":
        order, email = delivery_identity_parts(answer)
        if order and email:
            return engine.submit_answer(ticket_id, f"#{order} {email}")
        if order or email:
            _delivery_identity_reply(engine, ticket_id, engine.get_current_node(ticket_id), answer)
    return result


def build_clarifying_workflow_message_safe(node: dict, answer: str) -> str:
    from warranty_nlp import build_clarifying_workflow_message  # noqa: WPS433

    return build_clarifying_workflow_message(node, answer)


def build_mapped_ack_safe(label: str) -> str:
    from warranty_nlp import build_mapped_ack  # noqa: WPS433

    return build_mapped_ack(label)


def _finalize_answer_response(
    engine,
    ticket_id: str,
    answer: str,
    result: dict,
    *,
    nlp_interpreted: bool = False,
    interpreted_option: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build the browser payload after a successful submit_answer."""
    # Reuse an explicit customer-completed heat run instead of asking the
    # same warm-up question again. Record its original evidence on the turn.
    next_node = engine.get_current_node(ticket_id)
    if (next_node or {}).get("node_id") == "defect_heating_warmup_q":
        from warranty_intake_context import completed_check_topics

        current_ticket = engine.get_ticket(ticket_id)
        if {"heat_warmup", "heat_on"} <= completed_check_topics(current_ticket, engine.get_turns(ticket_id)):
            collected = current_ticket.get_collected()
            evidence = str(collected.get("intake_raw_message") or collected.get("intake_summary") or "")
            engine.submit_answer(ticket_id, "still_no_heat", customer_display=evidence)
    tracking_summary: Optional[Dict[str, Any]] = None
    previous_node = result.get("previous_node_id")
    lookup_ran = previous_node in (
        "delivery_get_tracking_number",
        "delivery_get_name",
        "delivery_status_get_tracking",
        "delivery_status_get_order_email",
    )
    if lookup_ran:
        from delivery_lookup import (  # noqa: WPS433
            persist_snapshot,
            public_delivery_tracking_summary,
            safe_lookup_by_order_or_email,
            safe_lookup_by_tracking_number,
        )

        ticket_for_domain = engine.get_ticket(ticket_id)
        domain = normalize_warranty_domain(
            str(ticket_for_domain.domain if ticket_for_domain else "")
        )

        lookup_text = answer
        if previous_node in (
            "delivery_get_tracking_number",
            "delivery_status_get_tracking",
        ):
            lookup_kind = "tracking"
            snapshot = safe_lookup_by_tracking_number(lookup_text, domain)
        else:
            lookup_kind = "order"
            snapshot = safe_lookup_by_order_or_email(lookup_text, domain)

        persist_snapshot(
            ticket_id,
            snapshot,
            raw_input=lookup_text,
            lookup_kind=lookup_kind,
        )
        tracking_summary = public_delivery_tracking_summary(snapshot, domain, lookup_kind)
        if not snapshot.available and previous_node in ("delivery_get_name", "delivery_get_tracking_number"):
            # A problem report continues either way; a failed status line is noise there.
            tracking_summary = None

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

    from warranty_email import maybe_send_warranty_transcript  # noqa: WPS433
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    email_notified = False
    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row:
            ticket_row.set_collected("clarification_count", 0)
            turns = engine.get_turns(ticket_id)
            # A tracking lookup is not an instruction to send an email.
            if not lookup_ran:
                _detected, sent_now = maybe_send_warranty_transcript(
                    ticket=ticket_row,
                    answer_text=answer,
                    turns=turns,
                )
                email_notified = sent_now

    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(str(ticket.session_id), ticket, node, engine=engine)
    if tracking_summary is not None:
        payload["tracking_summary"] = tracking_summary
    if email_notified:
        payload["email_notified"] = True
    if nlp_interpreted:
        payload["nlp_interpreted"] = True
    if interpreted_option and interpreted_option.get("label"):
        payload["interpreted_option"] = interpreted_option
        ack = build_mapped_ack_safe(str(interpreted_option.get("label") or ""))
        existing = str(payload.get("assistant_message") or "").strip()
        if not existing and node:
            existing = str(node.get("prompt") or "").strip()
        payload["assistant_message"] = f"{ack}\n\n{existing}" if existing else ack
        if (
            str(interpreted_option.get("answer_key") or "") == "defect"
            and str((node or {}).get("node_id") or "") == "defect_problem_type"
        ):
            from warranty_nlp import is_symptom_description  # noqa: WPS433

            if is_symptom_description(answer):
                payload = _with_saved_symptom(payload, answer)

    if (result.get("is_terminal") or str(ticket.status) in (
        "awaiting_admin_review",
        "awaiting_evidence",
    )) and str(ticket.current_node_id or "") != "delivery_status_terminal":
        from warranty_freshdesk_case import schedule_freshdesk_case_creation  # noqa: WPS433

        freshdesk_result = schedule_freshdesk_case_creation(ticket_id)
        if freshdesk_result.get("freshdesk_ticket_id"):
            # Public clients only need the customer case reference — not agent portal URLs.
            payload["freshdesk"] = {
                "case_reference": freshdesk_result.get("case_reference"),
                "linked": True,
            }
        elif freshdesk_result.get("scheduled"):
            payload["freshdesk_scheduled"] = True
        elif freshdesk_result.get("error") and not freshdesk_result.get("skipped"):
            payload["freshdesk_error"] = {
                "linked": False,
                "case_reference": freshdesk_result.get("case_reference"),
            }

        receipt = _try_customer_receipt(
            ticket_id,
            case_reference=str((freshdesk_result or {}).get("case_reference") or ""),
            freshdesk_url=str((freshdesk_result or {}).get("freshdesk_url") or ""),
        )
        if receipt.get("sent"):
            payload["receipt_email_sent"] = True
        elif receipt.get("skip_reason"):
            payload["receipt_email_skip_reason"] = receipt.get("skip_reason")
        if receipt.get("case_reference"):
            payload.setdefault("ticket", {})
            if isinstance(payload.get("ticket"), dict):
                payload["ticket"]["case_reference"] = receipt["case_reference"]

    return payload


def _case_reference_for(ticket) -> str:
    from warranty_case_ref import case_reference_for_ticket  # noqa: WPS433

    collected = ticket.get_collected() if hasattr(ticket, "get_collected") else {}
    stored = str(collected.get("case_reference") or "").strip()
    if stored:
        return stored
    return case_reference_for_ticket(ticket)


def _try_customer_receipt(
    ticket_id: str,
    *,
    case_reference: str = "",
    freshdesk_url: str = "",
    force: bool = False,
) -> Dict[str, Any]:
    """Persist the shareable case reference and send a one-time customer receipt."""
    from warranty_case_ref import persist_case_reference  # noqa: WPS433
    from warranty_email import maybe_send_customer_receipt_email  # noqa: WPS433
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    engine = _lazy_engine()
    with warranty_db_session() as db:
        ticket_row = (
            db.query(WarrantyTicket)
            .filter(WarrantyTicket.ticket_id == ticket_id)
            .first()
        )
        if ticket_row is None:
            return {"sent": False, "skip_reason": "no_ticket", "case_reference": None}
        case_ref = persist_case_reference(ticket_row, case_reference)
        turns = engine.get_turns(ticket_id)
        sent, skip = maybe_send_customer_receipt_email(
            ticket=ticket_row,
            turns=turns,
            case_reference=case_ref,
            freshdesk_url=freshdesk_url,
            force=force,
        )
        return {
            "sent": bool(sent),
            "skip_reason": skip,
            "case_reference": case_ref,
        }


def _serialize_ticket_state(
    session_id: str,
    ticket,
    node,
    *,
    engine=None,
) -> Dict[str, Any]:
    """Build the browser-safe session payload shared by GET/POST warranty endpoints."""
    if ticket is None:
        return {"session_id": session_id, "ticket": None, "privacy": _public_privacy_state(session_id)}

    ticket_id = str(ticket.ticket_id)
    collected = ticket.get_collected()
    human_requested = bool(collected.get("human_support_requested"))
    notification_status = "not_scheduled"
    if human_requested:
        from warranty_handoff_notifications import handoff_notification_state

        notification_status = handoff_notification_state(ticket_id, str(collected.get("human_support_notification_source") or ""))
    notification_sent = notification_status == "completed"
    from customer_safety import detect_customer_language

    handoff_language = str(collected.get("human_support_language") or detect_customer_language(str(collected.get("human_support_request") or "")))
    if handoff_language not in {"en", "ko", "es"}:
        handoff_language = "en"
    if human_requested:
        node = {"node_id": str(ticket.current_node_id or ""), "type": "terminal",
                "prompt": _handoff_message(str(collected.get("human_support_reason") or "customer_request"), str(collected.get("human_support_department") or "warranty"), notification_sent=notification_sent, language=handoff_language, notification_status=notification_status),
                "options": [], "evidence_required": []}
    options: List[Dict[str, Any]] = []
    node_prompt: Optional[str] = None
    node_id: Optional[str] = None
    node_type: Optional[str] = None
    is_terminal = False
    evidence_required: List[str] = []
    evidence_email: Optional[str] = None

    if node:
        node_id = str(node.get("node_id", ""))
        node_type = str(node.get("type", ""))
        node_prompt = str(node.get("prompt", ""))
        is_terminal = node_type == "terminal"
        if is_terminal:
            evidence_required = list(node.get("evidence_required", []))
            evidence_email = node.get("evidence_email") or "service@osakititan.com"
        if node_id == "root":
            from warranty_scope import filter_warranty_menu_options  # noqa: WPS433

            menu_options = filter_warranty_menu_options(node)
        else:
            menu_options = list(node.get("options") or [])
        for opt in menu_options:
            options.append({
                "answer_key": opt.get("answer_key", ""),
                "label": opt.get("label", ""),
            })

    if engine is None:
        engine = _lazy_engine()

    from warranty_assistant_message import build_assistant_message_bundle  # noqa: WPS433
    from warranty_intake_context import (  # noqa: WPS433
        is_model_confirmed,
        needs_model_confirmation,
    )

    enrichment = {} if human_requested else build_assistant_message_bundle(
        engine=engine,
        ticket=ticket,
        node=node,
    )
    terminal_enrichment = enrichment.get("terminal_enrichment")
    assistant_message = enrichment.get("assistant_message")

    # Persist enriched assistant tips once per node (best-effort).
    try:
        base_prompt = (node_prompt or "").strip()
        enriched = (assistant_message or "").strip()
        if enriched and enriched != base_prompt and node_id:
            from warranty_chat_timeline import append_chat_event  # noqa: WPS433

            append_chat_event(
                ticket,
                role="assistant",
                kind="enrichment",
                text=enriched,
                node_id=str(node_id),
            )
    except Exception:
        pass

    collected = ticket.get_collected()
    troubleshooting_outcome = str(
        collected.get("troubleshooting_outcome") or ""
    ).strip() or None

    payload: Dict[str, Any] = {
        "session_id": session_id,
        "privacy": _public_privacy_state(session_id),
        "ticket": {
            "ticket_id":    ticket_id,
            "domain":       normalize_warranty_domain(str(getattr(ticket, "domain", "") or "")),
            "case_reference": _case_reference_for(ticket),
            "status":       str(ticket.status),
            "issue_type":   str(ticket.issue_type or ""),
            "model_name":   str(ticket.model_name or ""),
            "model_confirmed": is_model_confirmed(ticket),
            "needs_model_confirmation": needs_model_confirmation(ticket),
            "ready_for_issue_type": (
                node_id == "issue_type" and bool(str(ticket.model_name or "").strip())
            ),
            "needs_customer_reply": str(ticket.status) == "need_more_information",
            "can_go_back": engine.can_go_back(ticket_id),
            "customer_message": (
                str(ticket.customer_message or "").strip() or None
            ),
            "admin_decision": str(ticket.admin_decision or "").strip() or None,
            "troubleshooting_outcome": troubleshooting_outcome,
            "review_requested": bool(collected.get("human_support_requested") or collected.get("contact_submitted_at") or str(collected.get("evidence_na") or "") == "1"),
            "contact_submitted": bool(collected.get("contact_submitted_at") or str(collected.get("evidence_na") or "") == "1"),
            "notification_sent": collected.get("contact_notification_sent") if isinstance(collected.get("contact_notification_sent"), bool) else None,
            "receipt_email_sent": str(collected.get("receipt_email_sent") or "") == "1",
            **_followup_context(ticket, session_id=session_id),
            "current_node": {
                "node_id":            node_id,
                "node_type":          node_type,
                "prompt":             node_prompt,
                "options":            options,
                "is_terminal":        is_terminal,
                "evidence_required":  evidence_required,
                "evidence_email":     evidence_email,
            } if node else None,
        },
    }
    if terminal_enrichment:
        # Public responses need the customer message and step count, not the
        # internal source names, ticket titles, or match metadata.
        public_terminal_enrichment = dict(terminal_enrichment)
        diagnosis = public_terminal_enrichment.get("diagnosis")
        if isinstance(diagnosis, dict):
            public_terminal_enrichment["diagnosis"] = {
                key: diagnosis[key]
                for key in ("summary", "steps")
                if key in diagnosis
            }
        payload["terminal_enrichment"] = public_terminal_enrichment
    if assistant_message:
        payload["assistant_message"] = assistant_message
    suggestion = _pending_suggestion_from_ticket(ticket)
    if suggestion:
        payload["suggested_option"] = suggestion
    if str(ticket.issue_type or "") == "delivery":
        payload["delivery_lookup_required"] = True
    if human_requested:
        from warranty_scope import support_contact  # noqa: WPS433

        reason = str(collected.get("human_support_reason") or "customer_request")
        department = str(collected.get("human_support_department") or "warranty")
        message = _handoff_message(reason, department, notification_sent=notification_sent, language=handoff_language, notification_status=notification_status)
        payload["assistant_message"] = message
        payload["handoff"] = {"requested": True, "reason": reason, "notification_sent": notification_sent,
                              "submitted_via": "freshdesk" if notification_status == "freshdesk_submitted" else "smtp" if notification_sent else None,
                              "language": handoff_language,
                              "notification_status": notification_status,
                              **support_contact(department, str(getattr(ticket, "domain", "") or "")), "message": message}
        payload["ticket"]["ready_for_issue_type"] = False
        payload["ticket"]["needs_model_confirmation"] = False
        payload["ticket"]["can_go_back"] = False
        payload.pop("suggested_option", None)
    return payload


def _get_open_session_ticket(engine, session_id: str):
    """Return the latest non-resolved ticket for this chat session, if any."""
    ticket = engine.get_active_session_ticket(session_id)
    if ticket is not None:
        return ticket

    from warranty_models import warranty_db_session, WarrantyTicket  # type: ignore
    with warranty_db_session() as db:
        return (
            db.query(WarrantyTicket)
            .filter(
                WarrantyTicket.session_id == session_id,
                WarrantyTicket.status != "resolved",
            )
            .order_by(WarrantyTicket.created_at.desc())
            .first()
        )


class WarrantyStatusLookupRequest(BaseModel):
    """Public case-status lookup — case reference plus the email on the case."""

    case_reference: str
    email: str


def _get_display_session_ticket(engine, session_id: str):
    """Restore a completed conversation without reopening it for mutation."""
    ticket = _get_open_session_ticket(engine, session_id)
    if ticket is not None:
        return ticket
    from warranty_models import WarrantyTicket, warranty_db_session

    with warranty_db_session() as db:
        latest = db.query(WarrantyTicket).filter_by(session_id=session_id).order_by(WarrantyTicket.created_at.desc()).first()
        # Start over explicitly abandons the previous conversation. Do not
        # unexpectedly display an older completed case behind that reset.
        return latest if latest is not None and str(latest.admin_decision or "") != "abandoned" else None


@router.post("/api/v1/warranty/status", tags=["warranty"])
@limiter.limit(_STATUS_LOOKUP_RATE)
async def lookup_warranty_case_status(request: Request, body: WarrantyStatusLookupRequest):
    """
    Let a customer check a submitted case with WR- reference + email.

    Same 404 is returned for unknown references and email mismatches so the
    endpoint cannot be used to enumerate cases.
    """
    from warranty_case_ref import parse_case_reference  # noqa: WPS433
    from warranty_email import extract_email  # noqa: WPS433
    from warranty_status import LOOKUP_NOT_FOUND, lookup_public_case  # noqa: WPS433

    if parse_case_reference(body.case_reference) is None:
        raise HTTPException(
            status_code=422,
            detail="Enter a case reference like WR-20260904-ABCDEF.",
        )
    if not extract_email(body.email or ""):
        raise HTTPException(
            status_code=422,
            detail="Enter the email address you used when you submitted the case.",
        )

    payload = lookup_public_case(
        case_reference=body.case_reference,
        email=body.email,
        engine=_lazy_engine(),
    )
    if payload is None:
        raise HTTPException(status_code=404, detail=LOOKUP_NOT_FOUND)
    return payload


@router.get("/api/v1/warranty/session/{session_id}", tags=["warranty"])
async def get_warranty_session_state(session_id: str):
    """
    Return the current warranty session state for a given session_id.

    Called by the Next.js frontend after each chat turn to determine:
    - whether an active warranty ticket exists
    - the current node prompt and answer options (for rendering clickable buttons)
    - the current ticket status (for showing status badges)

    Returns the latest completed conversation when no open ticket exists.
    Returns ticket=null for a new or explicitly restarted session.
    This endpoint is SAFE to call from the browser — it exposes no admin data.
    """
    engine = _lazy_engine()
    ticket = _get_display_session_ticket(engine, session_id)
    if ticket is None:
        return _serialize_ticket_state(session_id, None, None, engine=engine)

    node = engine.get_current_node(str(ticket.ticket_id))
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    privacy = payload["privacy"]
    if privacy["consent_recorded"] and (
        not privacy["email_required_before_help"] or
        (privacy["email_gate_status"] == "provided" and privacy["contact_email_available"])
    ):
        from warranty_conversation import customer_conversation_page

        page = customer_conversation_page(ticket_id=str(ticket.ticket_id), session_id=session_id)
        payload["conversation_messages"] = page["messages"]
        payload["conversation_has_more"] = page["has_more"]
        payload["conversation_before_id"] = page["before_id"]
    return payload


@router.get("/api/v1/warranty/session/{session_id}/messages", tags=["warranty"])
async def get_warranty_conversation_messages(
    session_id: str,
    before_id: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=100, ge=1, le=100),
):
    """Load earlier customer exchanges using the session's existing capability."""
    _require_web_chat_privacy(session_id)
    ticket = _get_display_session_ticket(_lazy_engine(), session_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Warranty case not found.")
    from warranty_conversation import customer_conversation_page

    return customer_conversation_page(
        ticket_id=str(ticket.ticket_id), session_id=session_id, before_id=before_id, limit=limit,
    )


@router.post("/api/v1/warranty/session/{session_id}/restart", tags=["warranty"])
async def restart_warranty_session(session_id: str, body: WarrantyRestartRequest):
    """
    Close any open ticket on this chat session so the customer can start over.

    Behavior:
      - Marks every non-resolved ticket on this session as `resolved` with
        `admin_decision='abandoned'` so they drop out of the admin queue but
        remain queryable for audit.
      - Returns the same shape as `GET /session/{id}` (with ticket=null) so the
        frontend can refresh its state from one response.
    """
    engine = _lazy_engine()
    closed = engine.abandon_session_tickets(session_id)
    payload: Dict[str, Any] = {
        "session_id": session_id,
        "ticket": None,
        "restarted": True,
        "closed_ticket_count": closed,
        "domain": body.domain,
        "privacy": _public_privacy_state(session_id),
    }
    return payload


@router.post("/api/v1/warranty/session/{session_id}/consent", tags=["warranty"])
async def record_warranty_chat_consent(session_id: str, body: WarrantyConsentRequest):
    """
    Persist customer acceptance of the live-chat privacy / recording notice.

    Called when the customer taps **I Agree** in the widget, before any message
    is stored. The timestamp is copied onto the ticket when the workflow starts.
    """
    from warranty_consent import record_chat_consent  # noqa: WPS433

    try:
        accepted_at = record_chat_consent(
            session_id,
            domain=body.domain,
            policy_store=body.policy_store,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "session_id": session_id,
        "consent_recorded": True,
        "accepted_at": accepted_at.isoformat(),
        "policy_store": (body.policy_store or "").strip().lower() or None,
        "privacy": _public_privacy_state(session_id),
    }


@router.post("/api/v1/warranty/session/{session_id}/contact-email", tags=["warranty"])
async def record_warranty_session_contact_email(
    session_id: str,
    body: WarrantySessionContactEmailRequest,
):
    """
    Required email after I Agree when the admin email prompt is on.
    Skip is rejected only while that prompt is on.
    """
    from warranty_consent import (  # noqa: WPS433
        get_chat_consent,
        record_session_contact_email,
    )

    if get_chat_consent(session_id) is None:
        raise HTTPException(
            status_code=403,
            detail="Please agree to the privacy notice before providing your email.",
        )
    if body.skipped and _chat_email_required():
        raise HTTPException(
            status_code=422,
            detail="Please enter your email address before starting the chat.",
        )
    if not body.skipped:
        from warranty_email import extract_email  # noqa: WPS433

        email = body.customer_email.strip().lower()
        if not email or extract_email(email) != email:
            raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    try:
        result = record_session_contact_email(
            session_id,
            customer_email=body.customer_email,
            skipped=bool(body.skipped),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "session_id": session_id,
        "recorded": True,
        "email_saved": bool(result.get("customer_email")),
        "customer_email": _masked_public_email(
            str(result.get("customer_email") or "")
        ),
        "email_gate_status": result.get("email_gate_status"),
        "skipped": result.get("email_gate_status") == "skipped",
        "privacy": _public_privacy_state(session_id),
    }


@router.post("/api/v1/warranty/session/{session_id}/register-model", tags=["warranty"])
async def register_warranty_model(
    session_id: str,
    body: WarrantyRegisterModelRequest,
    background_tasks: BackgroundTasks,
):
    """
    Step 1 of warranty intake: confirm chair model, then show issue-type options.
    """
    _require_web_chat_privacy(session_id)
    engine = _lazy_engine()
    payload = _register_model_ticket(engine, session_id, body.model, body.domain)
    ticket = payload.get("ticket") or {}
    ticket_id = str(ticket.get("ticket_id") or "")
    resolved_model = str(payload.get("resolved_model") or body.model)
    from warranty_intake_context import is_valid_model_input  # noqa: WPS433

    if ticket_id and not payload.get("handoff") and not payload.get("order_cancel_escalated") and not payload.get("model_help") and is_valid_model_input(resolved_model):
        from warranty_order_verification import verify_ticket_purchase  # noqa: WPS433

        background_tasks.add_task(
            verify_ticket_purchase,
            ticket_id=ticket_id,
            session_id=session_id,
            domain=body.domain,
            expected_model=resolved_model,
        )
        payload["purchase_verification_scheduled"] = True
    return payload


@router.post("/api/v1/warranty/session/{session_id}/confirm-model", tags=["warranty"])
async def confirm_warranty_model(
    session_id: str,
    body: WarrantyConfirmModelRequest,
    background_tasks: BackgroundTasks,
):
    """
    Confirm or correct the chair model after smart-start inferred it from free text.
    """
    _require_web_chat_privacy(session_id)
    from product_catalog import resolve_model_name  # noqa: WPS433
    from warranty_intake_context import mark_model_confirmed  # noqa: WPS433

    engine = _lazy_engine()
    from warranty_scope import human_support_reason  # noqa: WPS433

    human_reason = _support_interrupt_reason(str(body.model or ""))
    if human_reason:
        return _request_human_handoff(engine, session_id, str(body.model), body.domain, reason=human_reason)
    ticket = engine.get_active_session_ticket(session_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="No active warranty session found.")

    ticket_id = str(ticket.ticket_id)
    from warranty_intake_context import is_valid_model_input, normalize_model_input  # noqa: WPS433

    corrected = normalize_model_input(str(body.model or ""))
    _require_single_model_name(corrected or str(ticket.model_name or ""))
    if corrected:
        if not is_valid_model_input(corrected):
            raise HTTPException(status_code=422, detail="Please enter only your chair model, such as OS-4000T.")
        resolved = resolve_model_name(corrected) or corrected
        engine.set_model_name(ticket_id, resolved)
    elif not body.confirmed or not is_valid_model_input(str(ticket.model_name or "")):
        raise HTTPException(
            status_code=422,
            detail="Set confirmed=true or provide a corrected model name.",
        )

    ticket = engine.get_ticket(ticket_id)
    if ticket is not None:
        mark_model_confirmed(ticket)
        _persist_ticket_row(ticket_id, ticket)

    ticket = engine.get_ticket(ticket_id)
    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
    model_display = str(getattr(ticket, "model_name", "") or "").strip() or "your model"
    node_id = str((node or {}).get("node_id") or "")
    if node_id == "issue_type" and not str(getattr(ticket, "issue_type", "") or "").strip():
        continued = _enter_saved_issue(engine, session_id, body.domain)
        if continued is not None:
            if ticket is not None and str(ticket.model_name or "").strip():
                from warranty_order_verification import verify_ticket_purchase  # noqa: WPS433

                background_tasks.add_task(
                    verify_ticket_purchase,
                    ticket_id=ticket_id,
                    session_id=session_id,
                    domain=body.domain,
                    expected_model=str(ticket.model_name),
                )
                continued["purchase_verification_scheduled"] = True
            return continued
        # One clear next step after confirm — avoid looking like a stuck re-ask.
        payload["assistant_message"] = (
            f"Great — we'll continue with **{model_display}**.\n\n"
            "Which area do you need help with: setup, delivery, or a chair malfunction? "
            "Please choose an option below."
        )
    elif model_display:
        payload["assistant_message"] = (
            f"Great — we'll continue with **{model_display}**.\n\n"
            f"{str((node or {}).get('prompt') or '').strip()}"
        ).strip()
    if ticket is not None and str(ticket.model_name or "").strip():
        from warranty_order_verification import verify_ticket_purchase  # noqa: WPS433

        background_tasks.add_task(
            verify_ticket_purchase,
            ticket_id=ticket_id,
            session_id=session_id,
            domain=body.domain,
            expected_model=str(ticket.model_name),
        )
        payload["purchase_verification_scheduled"] = True
    return payload


@router.post("/api/v1/warranty/session/{session_id}/quick-start", tags=["warranty"])
async def quick_start_warranty(session_id: str, body: WarrantyQuickStartRequest):
    """
    Start (or resume) a warranty ticket and jump to Installation / Delivery / Defect
    without any LLM call. Used by the frontend landing buttons on /warranty.
    """
    _require_web_chat_privacy(session_id)
    engine = _lazy_engine()
    return _quick_start_ticket(engine, session_id, body.issue_type, body.domain)


@router.post("/api/v1/warranty/session/{session_id}/handoff", tags=["warranty"])
async def request_warranty_handoff(session_id: str, body: WarrantyHandoffRequest):
    _require_web_chat_privacy(session_id)
    reason = "safety_hazard" if _support_interrupt_reason(body.message) == "safety_hazard" else body.reason
    return _request_human_handoff(_lazy_engine(), session_id, body.message, body.domain, reason=reason)


@router.post("/api/v1/warranty/session/{session_id}/delivery-tracking", tags=["warranty"])
@limiter.limit("12/minute")
async def lookup_delivery_tracking(request: Request, session_id: str, body: WarrantyDeliveryTrackingRequest):
    """Each request asks the provider again; identity is never inferred from email alone."""
    _require_web_chat_privacy(session_id)
    from delivery_intake import is_plausible_email, is_plausible_order_id  # noqa: WPS433
    from delivery_lookup import persist_snapshot, public_delivery_tracking_summary, safe_lookup_by_order_or_email  # noqa: WPS433
    from store_config import is_supported_storefront_domain  # noqa: WPS433

    order, email = body.order_number.strip(), body.email.strip()
    if not is_plausible_order_id(order) or not is_plausible_email(email):
        raise HTTPException(status_code=422, detail="Enter your order number and the email used at checkout.")
    engine = _lazy_engine()
    ticket = _get_open_session_ticket(engine, session_id)
    domain = normalize_warranty_domain(str(ticket.domain if ticket is not None else body.domain))
    if not is_supported_storefront_domain(domain):
        raise HTTPException(status_code=422, detail="Select a supported store before looking up delivery.")
    if ticket is None:
        _quick_start_ticket(engine, session_id, "delivery", domain)
        ticket = _get_open_session_ticket(engine, session_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Warranty session not found.")
    snapshot = safe_lookup_by_order_or_email(f"{order} {email}", domain)
    if str(ticket.issue_type or "") == "delivery":
        persist_snapshot(str(ticket.ticket_id), snapshot, raw_input=f"{order} {email}", lookup_kind="order")
        refreshed = engine.get_ticket(str(ticket.ticket_id))
        if refreshed is not None:
            ticket = refreshed
    payload = _serialize_ticket_state(session_id, ticket, engine.get_current_node(str(ticket.ticket_id)), engine=engine)
    summary = public_delivery_tracking_summary(snapshot, domain)
    payload["delivery_lookup_required"] = True
    payload["tracking_summary"] = summary
    payload["assistant_message"] = summary["message"]
    return payload


@router.post("/api/v1/warranty/session/{session_id}/natural-start", tags=["warranty"])
@limiter.limit(_WARRANTY_LLM_RATE)
async def natural_start_warranty(
    request: Request,
    session_id: str,
    body: WarrantyNaturalStartRequest,
):
    """
    Start warranty intake from free-text — LLM maps message to issue type, then
    runs the same deterministic flowchart as quick-start.
    """
    _require_web_chat_privacy(session_id)
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be empty")

    from warranty_scope import human_support_reason  # noqa: WPS433

    human_reason = _support_interrupt_reason(message)
    if human_reason:
        return _request_human_handoff(_lazy_engine(), session_id, message, body.domain, reason=human_reason)
    model_help = _model_identification_help_payload(_lazy_engine(), session_id, message)
    if model_help is not None:
        return model_help
    engine = _lazy_engine()
    if _should_start_verified_delivery(message):
        return _natural_delivery_start(engine, session_id, message, body.domain)

    from warranty_scope import evaluate_warranty_scope, is_order_cancel_request  # noqa: WPS433

    if is_order_cancel_request(message):
        return _escalate_order_cancel_to_warranty_team(
            engine,
            session_id,
            message,
            body.domain,
        )
    opening = _try_opening_question_payload(engine, session_id, message, body.domain)
    if opening is not None:
        return opening
    scope = evaluate_warranty_scope(message)
    if scope.is_blocked:
        return _refuse_warranty_scope_payload(
            engine, session_id, body.domain, scope.reason, customer_text=message
        )

    from warranty_nlp import (  # noqa: WPS433
        build_clarifying_issue_type_message,
        interpret_issue_type,
    )
    from warranty_intake_context import (  # noqa: WPS433
        mark_model_confirmed,
        needs_model_confirmation,
    )

    ticket = engine.get_active_session_ticket(session_id)
    if ticket is not None:
        _require_registered_model(ticket)

    if ticket is not None and needs_model_confirmation(ticket):
        from product_catalog import resolve_model_name  # noqa: WPS433
        from warranty_intake import _extract_model_from_intake

        issue_type = interpret_issue_type(message)
        model_candidate = _extract_model_from_intake(message)

        from warranty_intake_context import is_valid_model_input, normalize_model_input  # noqa: WPS433

        short_model_reply = not issue_type and len(message.split()) <= 6 and message.lower().strip() not in {"on", "off", "it", "sure", "yes please", "no thanks"}
        if (model_candidate or short_model_reply) and is_valid_model_input(model_candidate or message):
            ticket_id = str(ticket.ticket_id)
            resolved = model_candidate or resolve_model_name(message) or normalize_model_input(message)
            engine.set_model_name(ticket_id, resolved)
            ticket = engine.get_ticket(ticket_id)
            if ticket is not None:
                mark_model_confirmed(ticket)
                _persist_ticket_row(ticket_id, ticket)
            continued = _enter_saved_issue(engine, session_id, body.domain)
            if continued is not None:
                continued["model_corrected"] = True
                continued["resolved_model"] = resolved
                return continued
            node = engine.get_current_node(ticket_id)
            payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
            payload["model_corrected"] = True
            payload["resolved_model"] = resolved
            return payload

    issue_type = interpret_issue_type(message)
    if issue_type == "delivery":
        return _natural_delivery_start(engine, session_id, message, body.domain)
    if ticket is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Please tell us your chair model first (for example OS-4000T), "
                "then describe the type of issue."
            ),
        )

    ticket_id = str(ticket.ticket_id)
    node = engine.get_current_node(ticket_id)
    node_id = node.get("node_id") if node else None
    try:
        if node_id == "root":
            engine.submit_answer(ticket_id, "warranty")
        elif node_id != "issue_type":
            # Already past issue menu — do not re-route from free text.
            pass
        else:
            pass
    except ValueError:
        pass

    from warranty_intake_context import persist_intake_summary  # noqa: WPS433

    ticket = engine.get_ticket(ticket_id)
    persist_intake_summary(ticket, raw_message=message)
    if ticket is not None:
        _persist_ticket_row(ticket_id, ticket)

    node = engine.get_current_node(ticket_id)
    current_id = str((node or {}).get("node_id") or "")
    if current_id != "issue_type":
        # Mid-flow: never re-route issue type from free text.
        return _build_side_question_response(
            engine,
            ticket_id,
            "Please tap one of the choices below to continue.",
        )

    if not issue_type:
        side = _maybe_side_question_message(engine, ticket_id, message)
        if side:
            return _build_side_question_response(engine, ticket_id, side, customer_text=message)
        model_name = str(getattr(ticket, "model_name", "") or "")
        clarify = build_clarifying_issue_type_message(message, model_name=model_name)
        return _build_side_question_response(engine, ticket_id, clarify)

    # Clear words already named the path — enter it instead of asking for a tap.
    return _quick_start_ticket(engine, session_id, issue_type, body.domain)


@router.post("/api/v1/warranty/session/{session_id}/smart-start", tags=["warranty"])
@limiter.limit(_WARRANTY_LLM_RATE)
async def smart_start_warranty(
    request: Request,
    session_id: str,
    body: WarrantySmartStartRequest,
):
    """
    Multi-step free-text intake (answer-first).

    When keyword/fonz intake is high-confidence, auto-enter the issue branch
    and apply a clear component key so the customer is not re-asked the area
    menu. Low-confidence or ambiguous text still opens the issue-type menu.

    Behavior:
      - Clear defect/install/delivery text + registered model → auto_routed.
      - Delivery status language opens the order+email lookup panel first.
      - Returns the same ticket-state payload as other warranty endpoints, plus
        `smart_start` metadata explaining what was inferred.
    """
    _require_web_chat_privacy(session_id)
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be empty")

    from warranty_scope import human_support_reason, is_order_cancel_request  # noqa: WPS433

    human_reason = _support_interrupt_reason(message)
    if human_reason:
        return _request_human_handoff(_lazy_engine(), session_id, message, body.domain, reason=human_reason)
    model_help = _model_identification_help_payload(_lazy_engine(), session_id, message)
    if model_help is not None:
        return model_help
    engine = _lazy_engine()
    if _should_start_verified_delivery(message):
        return _natural_delivery_start(engine, session_id, message, body.domain)
    if is_order_cancel_request(message):
        return _escalate_order_cancel_to_warranty_team(
            engine,
            session_id,
            message,
            body.domain,
        )
    opening = _try_opening_question_payload(engine, session_id, message, body.domain)
    if opening is not None:
        return opening

    from warranty_intake import (  # noqa: WPS433
        apply_prefill_to_engine,
        extract_workflow_prefill,
    )
    from warranty_workflow import _NODES  # type: ignore  # noqa: WPS433

    existing = engine.get_active_session_ticket(session_id)
    if existing is not None:
        _require_registered_model(existing)
        ticket_id = str(existing.ticket_id)
    else:
        ticket_id, _root = engine.start_session(session_id, body.domain)

    extraction = extract_workflow_prefill(free_text=message, nodes=_NODES)
    answer_keys: list[str] = list(extraction.get("answer_keys") or [])

    # Answer-first: when free text clearly names the branch, prefer that over
    # parking on the issue-type menu. Deep keys still require high-confidence
    # keyword/fonz intake (not a low-confidence LLM guess).
    suggested_issue_type: Optional[str] = None
    for key in answer_keys:
        if key in ("installation", "delivery", "defect"):
            suggested_issue_type = key
            break
    if not suggested_issue_type:
        from warranty_nlp import interpret_issue_type  # noqa: WPS433

        guessed = interpret_issue_type(message)
        if guessed in ("installation", "delivery", "defect"):
            suggested_issue_type = guessed

    if (
        str(extraction.get("route") or "") == "sales_delivery"
        or suggested_issue_type == "delivery"
        or "delivery" in answer_keys
    ) and _should_start_verified_delivery(message):
        return _natural_delivery_start(engine, session_id, message, body.domain)

    confident_intake = (
        str(extraction.get("source") or "") in {"keyword", "fonz"}
        and str(extraction.get("confidence") or "") == "high"
        and bool(answer_keys)
    )
    safe_keys: list[str] = []
    if confident_intake:
        # Apply warranty → issue → clear component when keyword path is sure.
        safe_keys = [k for k in answer_keys if k]
    elif answer_keys:
        safe_keys = ["warranty"]

    apply_result: dict[str, Any] = {
        "applied": [],
        "skipped": [],
        "stopped_reason": "empty",
        "final_node": engine.get_current_node(ticket_id),
    }
    if safe_keys:
        apply_result = apply_prefill_to_engine(
            engine=engine,
            ticket_id=ticket_id,
            nodes=_NODES,
            answer_keys=safe_keys,
        )
        skipped_deep = [k for k in answer_keys if k not in (apply_result.get("applied") or [])]
        apply_result["skipped"] = list(apply_result.get("skipped") or []) + [
            k for k in skipped_deep if k not in (apply_result.get("skipped") or [])
        ]
        if skipped_deep and not confident_intake:
            apply_result["stopped_reason"] = "awaiting_intent_confirmation"

    from warranty_intake_context import is_valid_model_input, normalize_model_input  # noqa: WPS433

    model_hint = normalize_model_input(str(extraction.get("model_name") or ""))
    existing_model = str(getattr(existing, "model_name", "") or "").strip()
    if existing_model:
        # Updating a model uses register/confirm-model, never a fuzzy guess
        # from later symptom text. Preserve both identity and confirmation.
        model_hint = existing_model
        extraction = {**extraction, "model_name": existing_model}
    elif model_hint and is_valid_model_input(model_hint):
        from product_catalog import resolve_model_name  # noqa: WPS433
        from warranty_intake_context import mark_model_confirmed  # noqa: WPS433

        resolved_model = resolve_model_name(model_hint) or model_hint
        engine.set_model_name(ticket_id, resolved_model)
        # Same as register-model: a resolved/typed model does not need a
        # second "is that correct?" tap before the area menu.
        ticket_for_model = engine.get_ticket(ticket_id)
        if ticket_for_model is not None:
            mark_model_confirmed(ticket_for_model)
            _persist_ticket_row(ticket_id, ticket_for_model)

    applied_keys_list: list[str] = list(apply_result.get("applied") or [])
    if not applied_keys_list:
        # Nothing usable — open the warranty menu only; never guess defect.
        node = engine.get_current_node(ticket_id)
        node_id = node.get("node_id") if node else None
        try:
            if node_id == "root":
                engine.submit_answer(ticket_id, "warranty")
                applied_keys_list = ["warranty"]
                apply_result["applied"] = applied_keys_list
                apply_result["stopped_reason"] = "done"
        except ValueError:
            pass

    from warranty_intake_context import persist_intake_summary  # noqa: WPS433

    ticket = engine.get_ticket(ticket_id)
    persist_intake_summary(
        ticket,
        summary=str(extraction.get("summary") or "").strip(),
        raw_message=message,
    )
    if ticket is not None:
        _persist_ticket_row(ticket_id, ticket)

    from warranty_intake_context import (  # noqa: WPS433
        build_model_confirmation_message,
        is_valid_model_input,
        needs_model_confirmation,
    )

    ticket = engine.get_ticket(ticket_id)
    registered_model = str(getattr(ticket, "model_name", "") or "").strip() if ticket else ""
    # Delivery never needs a model. Defect/install auto-enter when the model is
    # already on the ticket — even before the customer taps "yes, that's my
    # model" — so a clear symptom does not get stuck on the area menu.
    if suggested_issue_type == "delivery" and not _should_start_verified_delivery(message):
        # "Shipped unassembled" is a product question, not an order lookup.
        suggested_issue_type = None
    can_auto_enter = suggested_issue_type == "delivery" or (
        bool(registered_model) and is_valid_model_input(registered_model)
    )
    already_past_issue = (
        ticket is not None
        and suggested_issue_type
        and str(getattr(ticket, "issue_type", "") or "") == suggested_issue_type
        and str((engine.get_current_node(ticket_id) or {}).get("node_id") or "") != "issue_type"
    )
    if (
        suggested_issue_type in ("installation", "delivery", "defect")
        and ticket is not None
        and can_auto_enter
        and not already_past_issue
    ):
        # Clear free-text already named the area — enter it without a second tap.
        if suggested_issue_type == "delivery":
            payload = _natural_delivery_start(engine, session_id, message, body.domain)
        else:
            payload = _quick_start_ticket(engine, session_id, suggested_issue_type, body.domain)
            if suggested_issue_type == "defect":
                payload = _with_saved_symptom(payload, message)
            payload = _answer_first_apply_component(
                engine,
                session_id,
                payload,
                message=message,
                answer_keys=answer_keys,
            )
        applied_now = list(applied_keys_list)
        if suggested_issue_type not in applied_now:
            applied_now.append(suggested_issue_type)
        ticket = engine.get_ticket(ticket_id)
        payload["smart_start"] = {
            "source": extraction.get("source", "empty"),
            "summary": extraction.get("summary", ""),
            "applied_keys": applied_now,
            "skipped_keys": [],
            "stopped_reason": "auto_routed",
            "model_name_hint": extraction.get("model_name", ""),
            "routing_confirmation": None,
            "suggested_issue_type": suggested_issue_type,
            "auto_entered": True,
        }
        if ticket and needs_model_confirmation(ticket):
            model_display = str(ticket.model_name or model_hint or "").strip()
            confirm_msg = build_model_confirmation_message(model_display)
            payload["model_confirmation"] = {
                "model_name": model_display,
                "message": confirm_msg,
            }
            # Record/show the confirm ask — not the issue_type prompt yet.
            payload["assistant_message"] = confirm_msg
        return payload

    if already_past_issue:
        ticket = engine.get_ticket(ticket_id)
        node = engine.get_current_node(ticket_id)
        payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)
        payload = _answer_first_apply_component(
            engine,
            session_id,
            payload,
            message=message,
            answer_keys=answer_keys,
        )
        payload["smart_start"] = {
            "source": extraction.get("source", "empty"),
            "summary": extraction.get("summary", ""),
            "applied_keys": list(applied_keys_list),
            "skipped_keys": [],
            "stopped_reason": "auto_routed",
            "model_name_hint": extraction.get("model_name", ""),
            "routing_confirmation": None,
            "suggested_issue_type": suggested_issue_type,
            "auto_entered": True,
        }
        if ticket and needs_model_confirmation(ticket):
            model_display = str(ticket.model_name or model_hint or "").strip()
            confirm_msg = build_model_confirmation_message(model_display)
            payload["model_confirmation"] = {
                "model_name": model_display,
                "message": confirm_msg,
            }
            payload["assistant_message"] = confirm_msg
        return payload

    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(session_id, ticket, node, engine=engine)

    from warranty_nlp import build_suggested_issue_type_message  # noqa: WPS433

    routing_confirmation: Optional[Dict[str, Any]] = None
    if suggested_issue_type:
        summary = str(extraction.get("summary") or "").strip()
        routing_confirmation = {
            "inferred_issue_type": suggested_issue_type,
            "applied_count": len(applied_keys_list),
            "summary": summary,
            "message": build_suggested_issue_type_message(
                suggested_issue_type,
                message,
            ),
            "requires_confirmation": True,
        }

    payload["smart_start"] = {
        "source": extraction.get("source", "empty"),
        "summary": extraction.get("summary", ""),
        "applied_keys": applied_keys_list,
        "skipped_keys": apply_result["skipped"],
        "stopped_reason": apply_result["stopped_reason"],
        "model_name_hint": extraction.get("model_name", ""),
        "routing_confirmation": routing_confirmation,
        "suggested_issue_type": suggested_issue_type,
    }
    if ticket and needs_model_confirmation(ticket):
        model_display = str(ticket.model_name or model_hint or "").strip()
        confirm_msg = build_model_confirmation_message(model_display)
        payload["model_confirmation"] = {
            "model_name": model_display,
            "message": confirm_msg,
        }
        payload["assistant_message"] = confirm_msg
    elif routing_confirmation:
        payload["assistant_message"] = str(routing_confirmation.get("message") or "")
    elif str((node or {}).get("node_id") or "") == "issue_type" and not payload.get("assistant_message"):
        # Nothing recognized the first message. Answer it instead of showing the
        # bare area menu, which customers read as being ignored and leave.
        from warranty_scope import build_unrouted_opening_reply  # noqa: WPS433

        reply, sends_to_sales = build_unrouted_opening_reply(message, model_name=registered_model)
        payload["assistant_message"] = reply
        if sends_to_sales:
            payload["sales_chat_offer"] = True
        try:
            from warranty_chat_timeline import append_chat_event  # noqa: WPS433

            append_chat_event(ticket, role="assistant", kind="side_question", text=reply, node_id="issue_type")
        except Exception:
            pass
    return payload


@router.post("/api/v1/warranty/{ticket_id}/answer", tags=["warranty"])
async def submit_warranty_answer(ticket_id: str, body: WarrantyAnswerRequest):
    """
    Advance the warranty workflow by one step.

    Accepts an answer_key, option label, free-text (question_text nodes), or
    natural language (mapped to the closest option via NLP when needed).
    """
    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")
    _require_web_chat_privacy_for_ticket(ticket)

    answer = body.answer.strip()
    if not answer:
        raise HTTPException(status_code=422, detail="answer must not be empty")

    from warranty_scope import human_support_reason, is_order_cancel_request  # noqa: WPS433
    from warranty_common_questions import _is_exact_option_text  # noqa: WPS433

    sales_consent = _maybe_handle_sales_submit_consent(engine, ticket, answer)
    if sales_consent is not None:
        return sales_consent

    node = engine.get_current_node(ticket_id)
    # Exact menu labels (e.g. "Heat feels too hot or uneven") are workflow
    # answers. Heuristic synonym hits must not skip a real safety report.
    human_reason = None if _is_exact_option_text(node or {}, answer) else _support_interrupt_reason(answer)
    if human_reason or ticket.get_collected().get("human_support_requested"):
        return _request_human_handoff(engine, str(ticket.session_id), answer, str(ticket.domain),
            reason=human_reason or str(ticket.get_collected().get("human_support_reason") or "customer_request"))

    if is_order_cancel_request(answer):
        domain = str(getattr(ticket, "domain", "") or "osaki.com")
        session_id = str(getattr(ticket, "session_id", "") or "")
        return _escalate_order_cancel_to_warranty_team(
            engine,
            session_id,
            answer,
            domain,
        )

    node_id = str((node or {}).get("node_id") or "")
    if node_id in {"", "root", "issue_type"} and _should_start_verified_delivery(answer):
        return _natural_delivery_start(
            engine,
            str(ticket.session_id),
            answer,
            str(ticket.domain or ""),
        )

    retained_case = _answer_preserving_case(engine, ticket, node or {}, answer)
    if retained_case is not None:
        return retained_case

    _recover_explicit_component_correction(engine, ticket_id, answer)
    node = engine.get_current_node(ticket_id)
    customer_text = answer
    identity_reply, answer = _delivery_identity_reply(engine, ticket_id, node, answer)
    if identity_reply:
        return _build_side_question_response(engine, ticket_id, identity_reply, customer_text=customer_text)
    if node and node.get("options") and _is_workflow_confusion(answer):
        from warranty_nlp import build_clarifying_workflow_message
        from warranty_side_questions import _looks_like_valid_workflow_answer

        if not _looks_like_valid_workflow_answer(node, answer):
            return _clarification_response(engine, ticket_id, answer, build_clarifying_workflow_message(node, answer))

    side_message = _maybe_side_question_message(engine, ticket_id, answer)
    if side_message:
        return _build_side_question_response(
            engine, ticket_id, side_message, customer_text=answer
        )

    defect_guard = _guard_defect_requires_model(engine, ticket_id, answer)
    if defect_guard:
        return _build_side_question_response(
            engine, ticket_id, defect_guard, customer_text=answer
        )

    try:
        result, nlp_interpreted, clarify, interpreted_option = _submit_answer_with_nlp(
            engine,
            ticket_id,
            answer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if clarify:
        return _clarification_response(engine, ticket_id, answer, clarify)

    if result is None:
        raise HTTPException(status_code=422, detail="Could not process answer.")

    return _finalize_answer_response(
        engine,
        ticket_id,
        answer,
        result,
        nlp_interpreted=nlp_interpreted,
        interpreted_option=interpreted_option,
    )


@router.post("/api/v1/warranty/{ticket_id}/back", tags=["warranty"])
async def go_back_warranty(ticket_id: str):
    """
    Undo the last workflow answer and restore the previous question.

    Only available while the ticket is ``in_progress`` and at least one turn
    exists. Returns the same session payload shape as ``/answer``.
    """
    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    _require_web_chat_privacy_for_ticket(ticket)
    try:
        rewind = engine.go_back(ticket_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    node = engine.get_current_node(ticket_id)
    payload = _serialize_ticket_state(str(ticket.session_id), ticket, node, engine=engine)
    payload["went_back"] = True
    payload["rewind"] = rewind
    return payload


@router.post("/api/v1/warranty/session/{session_id}/notify-email", tags=["warranty"])
@limiter.limit("3/hour")
async def notify_warranty_email(request: Request, session_id: str, body: WarrantyEmailNotifyRequest):
    """
    Send the warranty chat transcript to the warranty inbox when the customer
    leaves their email address in free-text chat.
    """
    from warranty_email import extract_email, maybe_send_warranty_transcript  # noqa: WPS433
    from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

    engine = _lazy_engine()
    _require_web_chat_privacy(session_id)
    ticket = _get_open_session_ticket(engine, session_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Warranty case not found.")

    email = extract_email(body.message)
    if not email and body.chat_messages:
        for msg in reversed(body.chat_messages):
            if msg.get("role") == "user":
                email = extract_email(msg.get("content", ""))
                if email:
                    break

    if not email:
        return {"sent": False, "reason": "no_email_found"}

    saved_email = str(ticket.get_collected().get("customer_contact_email") or "").strip().lower()
    if not saved_email or email != saved_email:
        raise HTTPException(status_code=422, detail="Please use the contact email saved for this case.")
    from warranty_conversation import customer_conversation_page

    history = customer_conversation_page(ticket_id=str(ticket.ticket_id), session_id=session_id)
    with warranty_db_session() as db:
        ticket_row = db.query(WarrantyTicket).filter(WarrantyTicket.ticket_id == ticket.ticket_id).first()
        if ticket_row is None:
            raise HTTPException(status_code=404, detail="Warranty case not found.")
        _detected, sent = maybe_send_warranty_transcript(
            ticket=ticket_row, answer_text=email, turns=engine.get_turns(str(ticket.ticket_id)),
            chat_messages=[{"role": message["role"], "content": message["content"]} for message in history["messages"]],
        )
    return {"sent": sent, "customer_email": _masked_public_email(email)}


@router.get("/api/v1/warranty/{ticket_id}/evidence", tags=["warranty"])
async def list_evidence(ticket_id: str):
    """List all evidence files attached to a warranty ticket."""
    engine = _lazy_engine()

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

    evidences = engine.get_evidences(ticket_id)
    return {
        "ticket_id":    ticket_id,
        "ticket_status": str(ticket.status),
        "evidence":     [e.to_dict_public() for e in evidences],
    }


# ---------------------------------------------------------------------------
# Phase E-lite — Admin endpoints
# ---------------------------------------------------------------------------

class AdminDecisionRequest(BaseModel):
    decision: str
    """
    Allowed values:
      admin_reviewing      – admin has picked up the ticket
      need_more_information – admin needs more info from the customer
      approved             – admin approves the warranty action
      rejected             – admin rejects the warranty claim
      closed               – case closed without further action
    """
    note: str = ""
    customer_message: str = ""
    decided_by: str = "admin"


class AdminNoteRequest(BaseModel):
    note: str
    added_by: str = "admin"


_ADMIN_ALLOWED_STATUSES = {
    "admin_reviewing", "need_more_information",
    "approved", "rejected", "closed",
}


def _serialize_admin_ticket(ticket, turns=None, evidences=None) -> dict:
    from warranty_email import resolve_customer_email  # noqa: WPS433
    from warranty_error_code_gate import build_admin_fonz_payload  # noqa: WPS433

    payload = ticket.to_dict()
    if getattr(ticket, "id", None) is not None:
        payload["history_record_id"] = str(ticket.id)
    payload["case_reference"] = _case_reference_for(ticket)
    collected = ticket.get_collected() if hasattr(ticket, "get_collected") else {}
    payload["freshdesk_ticket_id"] = collected.get("freshdesk_ticket_id")
    payload["freshdesk_url"] = collected.get("freshdesk_url")
    payload["freshdesk_create_error"] = collected.get("freshdesk_create_error") or None
    payload["freshdesk_create_error_detail"] = (
        collected.get("freshdesk_create_error_detail") or None
    )
    payload["freshdesk_create_failed_at"] = (
        collected.get("freshdesk_create_failed_at") or None
    )
    payload["freshdesk_create_attempt_count"] = collected.get(
        "freshdesk_create_attempt_count"
    )
    payload["channel"] = collected.get("channel")
    payload["caller_phone"] = collected.get("caller_phone")
    payload["customer_email"] = resolve_customer_email(ticket, turns=turns, evidences=evidences)
    payload["intake_email_gate_status"] = collected.get("intake_email_gate_status")
    payload["fonz_diagnostics"] = build_admin_fonz_payload(ticket)

    # Current node prompt so admins can see what the customer is looking at
    # even before that node is answered (no turn yet).
    current_prompt = None
    try:
        engine = _lazy_engine()
        ticket_id = str(getattr(ticket, "ticket_id", "") or "")
        node = engine.get_current_node(ticket_id) if ticket_id else None
        if isinstance(node, dict):
            current_prompt = str(node.get("prompt") or "").strip() or None
        if not current_prompt:
            node_id = str(getattr(ticket, "current_node_id", "") or "")
            nodes = engine.get_flowchart_nodes() if hasattr(engine, "get_flowchart_nodes") else {}
            raw = nodes.get(node_id) if isinstance(nodes, dict) and node_id else None
            if isinstance(raw, dict):
                current_prompt = str(raw.get("prompt") or "").strip() or None
    except Exception:
        current_prompt = None
    payload["current_node_prompt"] = current_prompt
    return payload


@router.get("/admin/warranty/chat-email-prompt", tags=["admin-warranty"])
async def get_chat_email_prompt(x_admin_key: Optional[str] = Header(default=None)):
    """Whether the customer chat currently asks for an email after I Agree."""
    _require_admin(x_admin_key)
    from warranty_consent import chat_email_prompt_status

    return chat_email_prompt_status()


@router.post("/admin/warranty/chat-email-prompt", tags=["admin-warranty"])
async def update_chat_email_prompt(
    body: ChatEmailPromptUpdate,
    x_admin_key: Optional[str] = Header(default=None),
):
    """Turn the customer email step on or off without a deploy."""
    _require_admin(x_admin_key)
    from warranty_consent import set_chat_email_required

    enabled = set_chat_email_required(body.enabled)
    return {"enabled": enabled, "source": "admin"}


@router.get("/admin/warranty/tickets", tags=["admin-warranty"])
async def list_warranty_tickets(
    status: Optional[str] = None,
    domain: Optional[str] = None,
    channel: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    x_admin_key: Optional[str] = Header(default=None),
):
    """
    List warranty tickets.  Admin-only.

    Optional query params: status, domain, channel, limit, offset.
    """
    _require_admin(x_admin_key)
    engine = _lazy_engine()
    tickets = engine.get_tickets(
        status=status,
        domain=domain,
        channel=channel,
        limit=min(limit, 200),
        offset=offset,
    )
    return {
        "total":   engine.count_tickets(status=status, domain=domain, channel=channel),
        "offset":  offset,
        "tickets": [_serialize_admin_ticket(t) for t in tickets],
    }


@router.get("/admin/warranty/tickets/{ticket_id}", tags=["admin-warranty"])
async def get_warranty_ticket_detail(
    ticket_id: str,
    x_admin_key: Optional[str] = Header(default=None),
):
    """Return full ticket detail including all turns and evidence.  Admin-only."""
    _require_admin(x_admin_key)
    engine = _lazy_engine()

    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

    turns = engine.get_turns(ticket_id)
    evidences = engine.get_evidences(ticket_id)

    return {
        "ticket":   _serialize_admin_ticket(ticket, turns=turns, evidences=evidences),
        "turns":    [t.to_dict() for t in turns],
        "evidence": [e.to_dict() for e in evidences],
    }


@router.post("/admin/warranty/{ticket_id}/decision", tags=["admin-warranty"])
async def admin_warranty_decision(
    ticket_id: str,
    body: AdminDecisionRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    """
    Record an admin decision on a warranty ticket.  Admin-only.

    This is the ONLY endpoint that may set status=approved or status=rejected.
    Customer-facing chat must never call this path.
    """
    _require_admin(x_admin_key)

    if body.decision not in _ADMIN_ALLOWED_STATUSES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Invalid decision {body.decision!r}. "
                f"Must be one of: {sorted(_ADMIN_ALLOWED_STATUSES)}"
            ),
        )

    engine = _lazy_engine()
    prior = engine.get_ticket(ticket_id)
    prior_collected = prior.get_collected() if prior is not None else {}
    try:
        ticket = engine.admin_decision(
            ticket_id=ticket_id,
            decision=body.decision,
            note=body.note,
            decided_by=body.decided_by,
            customer_message=body.customer_message,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Authenticated admin action on a human-support request is staff acceptance.
    if prior_collected.get("human_support_requested") and not prior_collected.get(
        "human_support_staff_accepted_at"
    ):
        from customer_journey import record_server_event, register_conversation  # noqa: WPS433
        from warranty_models import WarrantyTicket, warranty_db_session  # noqa: WPS433

        accepted_at = _now_cst_iso()
        with warranty_db_session() as db:
            row = db.query(WarrantyTicket).filter(WarrantyTicket.ticket_id == ticket_id).first()
            if row is not None:
                row.set_collected("human_support_staff_accepted_at", accepted_at)
                row.set_collected(
                    "human_support_staff_accepted_by",
                    str(body.decided_by or "admin")[:120],
                )
                register_conversation(
                    db,
                    surface="warranty",
                    conversation_id=str(ticket_id),
                    session_id=str(row.session_id or ""),
                    domain=str(row.domain or ""),
                    is_new=False,
                )
                record_server_event(
                    db,
                    surface="warranty",
                    conversation_id=str(ticket_id),
                    session_id=str(row.session_id or ""),
                    domain=str(row.domain or ""),
                    stage="handoff",
                    event="completed",
                    event_id=f"staff-accept:{ticket_id}:{body.decision}",
                )
        ticket = engine.get_ticket(ticket_id) or ticket

    turns = engine.get_turns(ticket_id)
    evidences = engine.get_evidences(ticket_id)

    from warranty_email import maybe_send_admin_decision_customer_email  # noqa: WPS433

    customer_email_sent, customer_email_skip_reason = maybe_send_admin_decision_customer_email(
        ticket=ticket,
        decision=body.decision,
        customer_message=body.customer_message or "",
        turns=turns,
        evidences=evidences,
    )

    from warranty_freshdesk_case import maybe_sync_admin_decision_to_freshdesk  # noqa: WPS433

    freshdesk_sync = maybe_sync_admin_decision_to_freshdesk(
        ticket_id,
        decision=body.decision,
        note=body.note or "",
        customer_message=body.customer_message or "",
        decided_by=body.decided_by or "",
        engine=engine,
    )
    if freshdesk_sync.get("synced"):
        ticket = engine.get_ticket(ticket_id) or ticket

    logger.info(
        f"⚖️  Admin decision — ticket={ticket_id} decision={body.decision} "
        f"decided_by={body.decided_by} customer_email_sent={customer_email_sent} "
        f"freshdesk_synced={freshdesk_sync.get('synced')}"
    )
    return {
        "ticket": _serialize_admin_ticket(ticket, turns=turns, evidences=evidences),
        "customer_email_sent": customer_email_sent,
        "customer_email_skip_reason": customer_email_skip_reason,
        "freshdesk_sync": freshdesk_sync,
        "staff_acceptance_recorded": bool(
            (ticket.get_collected() if ticket is not None else {}).get(
                "human_support_staff_accepted_at"
            )
        ),
    }


@router.post("/admin/warranty/{ticket_id}/note", tags=["admin-warranty"])
async def admin_warranty_note(
    ticket_id: str,
    body: AdminNoteRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    """
    Append a note to a warranty ticket without changing its status.  Admin-only.
    """
    _require_admin(x_admin_key)

    engine = _lazy_engine()
    try:
        ticket = engine.add_admin_note(
            ticket_id=ticket_id,
            note=body.note,
            added_by=body.added_by,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {"ticket": ticket.to_dict()}


@router.get("/admin/warranty/freshdesk-status", tags=["admin-warranty"])
async def admin_freshdesk_status(
    x_admin_key: Optional[str] = Header(default=None),
    probe: bool = True,
):
    """Freshdesk connection, sync history, and on-disk knowledge snapshot."""
    _require_admin(x_admin_key)

    try:
        from freshdesk_status import get_freshdesk_dashboard  # noqa: WPS433
    except ImportError:
        from app.freshdesk_status import get_freshdesk_dashboard  # type: ignore  # noqa: WPS433

    return get_freshdesk_dashboard(probe_connection=probe)


@router.get("/admin/warranty/freshdesk-field-catalog", tags=["admin-warranty"])
async def admin_freshdesk_field_catalog(
    x_admin_key: Optional[str] = Header(default=None),
    refresh: bool = False,
):
    """
    Official Freshdesk status + custom dropdown ID maps (for Ticket Queue labeling).

    Set ``refresh=1`` to pull live from ``/api/v2/admin/ticket_fields`` and update
    ``data/freshdesk_field_choices.json``.
    """
    _require_admin(x_admin_key)

    try:
        from freshdesk_field_catalog import get_field_catalog  # noqa: WPS433
    except ImportError:
        from app.freshdesk_field_catalog import get_field_catalog  # type: ignore  # noqa: WPS433

    try:
        catalog = get_field_catalog(refresh=refresh)
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not catalog.get("lookup"):
        raise HTTPException(
            status_code=503,
            detail="Freshdesk field catalog is empty. Set FRESHDESK credentials and refresh=1.",
        )
    return catalog


@router.post("/admin/warranty/{ticket_id}/freshdesk-link", tags=["admin-warranty"])
async def admin_freshdesk_link(
    ticket_id: str,
    x_admin_key: Optional[str] = Header(default=None),
):
    """Create or return the Freshdesk ticket linked to a warranty case."""
    _require_admin(x_admin_key)

    engine = _lazy_engine()
    ticket = engine.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id!r} not found.")

    try:
        from warranty_freshdesk_case import ensure_freshdesk_link  # noqa: WPS433
    except ImportError:
        from app.warranty_freshdesk_case import ensure_freshdesk_link  # type: ignore  # noqa: WPS433

    result = ensure_freshdesk_link(ticket_id, engine=engine)
    ticket = engine.get_ticket(ticket_id) or ticket
    turns = engine.get_turns(ticket_id)
    evidences = engine.get_evidences(ticket_id)

    if result.get("error") and not result.get("freshdesk_ticket_id"):
        raise HTTPException(
            status_code=502,
            detail=result.get("detail") or result.get("error") or "Freshdesk link failed.",
        )

    ok = bool(
        result.get("created")
        or result.get("reason") == "already_linked"
        or result.get("freshdesk_ticket_id")
    )
    return {
        "ok": ok,
        "freshdesk": result,
        "ticket": _serialize_admin_ticket(ticket, turns=turns, evidences=evidences),
    }


@router.post("/admin/warranty/sync-freshdesk", tags=["admin-warranty"])
async def admin_sync_freshdesk(
    background_tasks: BackgroundTasks,
    x_admin_key: Optional[str] = Header(default=None),
    max_pages: int = 30,
    months_back: int = 12,
    llm_rescue: bool = True,
    rebuild_faiss: bool = True,
):
    """
    Pull resolved Freshdesk tickets into data/freshdesk_tickets.json, then
    optionally run the LLM rescue pass so tickets whose agent replies don't
    yield extractable steps still land in the knowledge base. Admin-only.

    Query params
    ------------
    max_pages : total Freshdesk Search pages to fetch (1..60, default 30).
        Each page returns up to 30 Resolved/Closed tickets only.
    months_back : calendar months to scan, newest first (1..36, default 12).
    llm_rescue : run ``freshdesk_ticket_summarizer`` after sync when
        OPENAI_API_KEY is set (default True). Set false to skip the LLM cost.
    rebuild_faiss : rebuild the ``freshdesk_qa`` FAISS index after a successful
        sync (default True). Set false to skip the embedding cost.
    """
    _require_admin(x_admin_key)

    try:
        from freshdesk_sync import _OUTPUT_PATH, sync_freshdesk_knowledge  # noqa: WPS433
        from warranty_knowledge import clear_knowledge_cache, load_knowledge_entries  # noqa: WPS433
        from freshdesk_ticket_summarizer import (  # noqa: WPS433
            is_enabled as summarizer_enabled,
            summarize_missing_tickets,
        )
    except ImportError:
        from app.freshdesk_sync import (  # type: ignore  # noqa: WPS433
            _OUTPUT_PATH,
            sync_freshdesk_knowledge,
        )
        from app.warranty_knowledge import (  # type: ignore  # noqa: WPS433
            clear_knowledge_cache,
            load_knowledge_entries,
        )
        from app.freshdesk_ticket_summarizer import (  # type: ignore  # noqa: WPS433
            is_enabled as summarizer_enabled,
            summarize_missing_tickets,
        )

    pages = max(1, min(int(max_pages), 60))
    months = max(1, min(int(months_back), 36))
    try:
        result = sync_freshdesk_knowledge(max_pages=pages, months_back=months)
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Freshdesk API error: {exc}") from exc
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    summarize_stats: Optional[Dict[str, Any]] = None
    if llm_rescue and result.get("ok") and summarizer_enabled():
        try:
            with open(_OUTPUT_PATH, encoding="utf-8") as handle:
                import json as _json

                raw_tickets = _json.load(handle)
        except (OSError, ValueError):
            raw_tickets = []
        if raw_tickets:
            try:
                summarize_stats = summarize_missing_tickets(raw_tickets)
                logger.info(
                    "Freshdesk LLM rescue — %s",
                    summarize_stats,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Freshdesk LLM rescue failed: %s", exc)
                summarize_stats = {"error": str(exc)}

    from freshdesk_knowledge_refresh import (  # noqa: WPS433
        build_knowledge_yield_stats,
        invalidate_warranty_knowledge_caches,
        log_ticket_sync_yield,
        schedule_faiss_rebuild,
    )

    invalidate_warranty_knowledge_caches()
    yield_stats = build_knowledge_yield_stats(
        synced_ticket_rows=int(result.get("ticket_count") or 0),
        resolved_scanned=int(result.get("resolved_scanned") or 0),
    )
    log_ticket_sync_yield(
        ok=bool(result.get("ok")),
        ticket_count=int(result.get("ticket_count") or 0),
        resolved_scanned=int(result.get("resolved_scanned") or 0),
        stats=yield_stats,
    )

    response: Dict[str, Any] = {
        **result,
        **yield_stats,
        "llm_rescue_enabled": bool(llm_rescue and summarizer_enabled()),
    }
    if summarize_stats is not None:
        response["llm_rescue_stats"] = summarize_stats

    response.update(
        schedule_faiss_rebuild(
            background_tasks,
            enabled=rebuild_faiss,
            sync_ok=bool(result.get("ok")),
        )
    )

    return response


@router.get("/admin/warranty/freshdesk-solutions/probe", tags=["admin-warranty"])
async def admin_probe_freshdesk_solutions(
    x_admin_key: Optional[str] = Header(default=None),
):
    """
    Read-only probe of the Freshdesk Solutions/KB. Cheap enough to run
    interactively so admins can decide whether to invest in KB ingest.
    """
    _require_admin(x_admin_key)
    try:
        from freshdesk_sync import probe_freshdesk_solutions  # noqa: WPS433
    except ImportError:
        from app.freshdesk_sync import probe_freshdesk_solutions  # type: ignore  # noqa: WPS433

    try:
        return probe_freshdesk_solutions()
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Freshdesk API error: {exc}") from exc
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post(
    "/admin/warranty/sync-freshdesk-solutions",
    tags=["admin-warranty"],
)
async def admin_sync_freshdesk_solutions(
    background_tasks: BackgroundTasks,
    x_admin_key: Optional[str] = Header(default=None),
    max_articles: int = 500,
    rebuild_faiss: bool = True,
):
    """
    Ingest Freshdesk KB(Solutions) articles into
    ``data/freshdesk_solutions.json`` and refresh the warranty knowledge
    cache. Admin-only.
    """
    _require_admin(x_admin_key)

    try:
        from freshdesk_sync import sync_freshdesk_solutions  # noqa: WPS433
        from warranty_knowledge import clear_knowledge_cache, load_knowledge_entries  # noqa: WPS433
    except ImportError:
        from app.freshdesk_sync import sync_freshdesk_solutions  # type: ignore  # noqa: WPS433
        from app.warranty_knowledge import (  # type: ignore  # noqa: WPS433
            clear_knowledge_cache,
            load_knowledge_entries,
        )

    n = max(1, min(int(max_articles), 5000))
    try:
        result = sync_freshdesk_solutions(max_articles=n)
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Freshdesk API error: {exc}") from exc
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    from freshdesk_knowledge_refresh import (  # noqa: WPS433
        build_knowledge_yield_stats,
        invalidate_warranty_knowledge_caches,
        log_kb_sync_yield,
        schedule_faiss_rebuild,
    )

    invalidate_warranty_knowledge_caches()
    yield_stats = build_knowledge_yield_stats(
        synced_kb_articles=int(result.get("article_count") or 0),
    )
    log_kb_sync_yield(
        ok=bool(result.get("ok")),
        article_count=int(result.get("article_count") or 0),
        stats=yield_stats,
    )

    response: Dict[str, Any] = {
        **result,
        **yield_stats,
    }
    response.update(
        schedule_faiss_rebuild(
            background_tasks,
            enabled=rebuild_faiss,
            sync_ok=bool(result.get("ok")),
        )
    )
    return response


@router.get("/admin/warranty/faiss/status", tags=["admin-warranty"])
async def admin_faiss_status(
    x_admin_key: Optional[str] = Header(default=None),
):
    """Report the last freshdesk_qa FAISS rebuild status (admin-only)."""
    _require_admin(x_admin_key)
    try:
        from warranty_faiss_rebuilder import get_status  # noqa: WPS433
    except ImportError:
        from app.warranty_faiss_rebuilder import get_status  # type: ignore  # noqa: WPS433
    return get_status()


@router.post("/admin/warranty/rebuild-faiss", tags=["admin-warranty"])
async def admin_rebuild_faiss(
    background_tasks: BackgroundTasks,
    x_admin_key: Optional[str] = Header(default=None),
    wait: bool = False,
):
    """
    Rebuild the freshdesk_qa FAISS index used by the general-purpose
    ``/api/v1/chat`` endpoint. Admin-only.

    By default returns immediately (``202 Accepted``-style) and runs the
    rebuild in a BackgroundTask; poll ``/admin/warranty/faiss/status`` for
    progress. Set ``?wait=true`` to block until it finishes (mostly for the
    CLI + tests). Also refreshes the warranty semantic embedding index from
    published knowledge.
    """
    _require_admin(x_admin_key)
    try:
        from warranty_faiss_rebuilder import get_status, rebuild_freshdesk_qa_index  # noqa: WPS433
    except ImportError:
        from app.warranty_faiss_rebuilder import (  # type: ignore  # noqa: WPS433
            get_status,
            rebuild_freshdesk_qa_index,
        )

    from warranty_embeddings import clear_embedding_cache, ensure_index, warmup_semantic_index  # noqa: WPS433

    clear_embedding_cache()
    current = get_status()
    if current.get("running"):
        warmup_semantic_index()
        return {"scheduled": False, **current, "message": "Already running.", "semantic_index": "warmup_scheduled"}

    if wait:
        faiss_result = rebuild_freshdesk_qa_index()
        semantic_ready = bool(ensure_index())
        return {**faiss_result, "semantic_index_ready": semantic_ready}

    background_tasks.add_task(rebuild_freshdesk_qa_index)
    warmup_semantic_index()
    return {
        "scheduled": True,
        "message": "FAISS rebuild and semantic index warmup scheduled in background.",
        "semantic_index": "warmup_scheduled",
    }


@router.get(
    "/admin/warranty/{ticket_id}/evidence/{evidence_id}/download",
    tags=["admin-warranty"],
)
async def admin_download_evidence(
    ticket_id: str,
    evidence_id: int,
    x_admin_key: Optional[str] = Header(default=None),
):
    """
    Stream/download an uploaded evidence file.  Admin-only.

    Security guarantees
    -------------------
    * Requires a valid X-Admin-Key header.
    * Verifies the evidence row belongs to *ticket_id* — prevents cross-ticket
      access by guessing evidence IDs.
    * Resolves the stored path and confirms it remains inside _UPLOAD_ROOT —
      prevents path-traversal attacks introduced by a corrupted DB row.
    * Never returns the raw file-system path to the caller.
    * Returns HTTP 404 (not 403) for missing resources to avoid information
      leakage about the filesystem layout.
    """
    _require_admin(x_admin_key)

    engine = _lazy_engine()

    # --- Evidence existence and ownership check ---
    evidence = engine.get_evidence_by_id(evidence_id)
    if evidence is None:
        raise HTTPException(
            status_code=404,
            detail=f"Evidence {evidence_id!r} not found.",
        )

    if str(evidence.ticket_id) != ticket_id:
        # Return 404, not 403, to avoid revealing that the evidence_id is valid
        raise HTTPException(
            status_code=404,
            detail="Evidence does not belong to the specified ticket.",
        )

    # --- Path resolution and traversal guard ---
    raw_path = str(evidence.file_path or "")
    if not raw_path:
        raise HTTPException(status_code=404, detail="Evidence file path is not recorded.")

    try:
        resolved = Path(raw_path).resolve()
    except (OSError, ValueError) as exc:
        logger.warning(f"Evidence path resolution failed for id={evidence_id}: {exc}")
        raise HTTPException(status_code=404, detail="Evidence file not accessible.")

    upload_root_resolved = _UPLOAD_ROOT.resolve()
    if not str(resolved).startswith(str(upload_root_resolved)):
        logger.error(
            f"Path traversal rejected — evidence_id={evidence_id} "
            f"path={resolved!r} upload_root={upload_root_resolved!r}"
        )
        raise HTTPException(status_code=404, detail="Evidence file not accessible.")

    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(
            status_code=404,
            detail="Evidence file no longer exists on disk.",
        )

    # --- Determine MIME type ---
    original_filename = str(evidence.original_filename or "evidence_file")
    stored_mime = str(evidence.mime_type or "")
    mime_type = (
        stored_mime
        or mimetypes.guess_type(original_filename)[0]
        or "application/octet-stream"
    )

    logger.info(
        f"📥 Evidence download — ticket={ticket_id} evidence_id={evidence_id} "
        f"file={original_filename} mime={mime_type}"
    )

    return FileResponse(
        path=str(resolved),
        media_type=mime_type,
        filename=original_filename,
    )
