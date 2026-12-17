"""Admin-only Sales AI funnel and reliability metrics."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

import pytz
from fastapi import APIRouter, Header, Query
from sqlalchemy import func, or_
from sqlalchemy.orm import load_only

from admin_auth import require_admin_key

router = APIRouter(tags=["admin-sales-metrics"])

_CST = pytz.timezone("America/Chicago")
_ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
_MAX_DAYS = 180


def _require_admin(x_admin_key: Optional[str]) -> None:
    require_admin_key(x_admin_key, _ADMIN_API_KEY)


def _now_cst() -> datetime:
    return datetime.now(_CST)


def _to_cst(value: Any) -> Optional[datetime]:
    if not isinstance(value, datetime):
        return None
    try:
        if value.tzinfo is None:
            return _CST.localize(value)
        return value.astimezone(_CST)
    except (OverflowError, ValueError):
        # Legacy sentinel dates cannot always be represented in this timezone.
        return None


def _percent(part: int, whole: int) -> float:
    return round((part / whole) * 100.0, 1) if whole else 0.0


def _lazy_orm():
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).parent))
    from sales_models import (  # noqa: WPS433
        SalesConversion,
        SalesFeedback,
        SalesLead,
        SalesMessage,
        SalesSession,
    )
    from warranty_models import warranty_db_session  # noqa: WPS433

    return (
        SalesSession,
        SalesMessage,
        SalesLead,
        SalesFeedback,
        SalesConversion,
        warranty_db_session,
    )


#: The recommend interview in the order a shopper walks it. Drop-off between
#: consecutive stages tells us which question is losing people.
_FUNNEL_STAGES: tuple[tuple[str, str], ...] = (
    ("ask_height", "Height"),
    ("ask_goal", "Primary goal"),
    ("ask_doorway", "Doorway width"),
    ("ask_doorway_fit", "Assembled vs disassembled"),
    ("recommend", "Recommendation shown"),
)


def _stages(tools: set[str]) -> set[str]:
    return {t.split(":", 1)[1] for t in tools if t.startswith("stage:")}


def _tools(raw: Optional[str]) -> set[str]:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return set()
    return {str(item) for item in value} if isinstance(value, list) else set()


@router.get("/admin/sales/metrics")
async def sales_metrics(
    days: int = Query(30, ge=1, le=_MAX_DAYS),
    period: Literal["all", "range"] = Query("range"),
    domain: Optional[str] = None,
    cohort: str = Query('all', min_length=1, max_length=120),
    x_admin_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Aggregate recommendation, handoff, lead, and delivery-health metrics."""
    _require_admin(x_admin_key)
    (
        SalesSession,
        SalesMessage,
        SalesLead,
        SalesFeedback,
        SalesConversion,
        warranty_db_session,
    ) = _lazy_orm()

    end = _now_cst()
    start = None if period == "all" else (end - timedelta(days=days - 1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    with warranty_db_session() as db:
        from customer_journey import apply_cohort, cohort_metadata, journey_summary
        def dated_query(model):
            upper = model.created_at <= end
            if period == "all":
                upper = or_(upper, model.created_at.is_(None))
            return db.query(model).filter(upper)

        session_q = dated_query(SalesSession)
        session_q = apply_cohort(db, session_q, surface='sales', id_column=SalesSession.id, cohort=cohort)
        lead_q = dated_query(SalesLead)
        feedback_q = dated_query(SalesFeedback)
        conversion_q = dated_query(SalesConversion)
        if start is not None:
            session_q = session_q.filter(SalesSession.created_at >= start)
            lead_q = lead_q.filter(SalesLead.created_at >= start)
            feedback_q = feedback_q.filter(SalesFeedback.created_at >= start)
            conversion_q = conversion_q.filter(SalesConversion.created_at >= start)
        if domain:
            session_q = session_q.filter(SalesSession.domain.contains(domain))
            lead_q = lead_q.filter(SalesLead.domain.contains(domain))
            feedback_q = feedback_q.filter(SalesFeedback.domain.contains(domain))
            conversion_q = conversion_q.filter(SalesConversion.domain.contains(domain))
        # A subquery keeps lifetime cohorts independent of SQLite's host-parameter
        # limit, unlike expanding every historical session ID into an IN list.
        session_id_query = session_q.with_entities(SalesSession.session_id)
        if cohort != 'all':
            lead_q = lead_q.filter(SalesLead.session_id.in_(session_id_query))
            feedback_q = feedback_q.filter(SalesFeedback.session_id.in_(session_id_query))
            conversion_q = conversion_q.filter(SalesConversion.session_id.in_(session_id_query))
        message_q = db.query(SalesMessage).filter(SalesMessage.session_id.in_(session_id_query))
        message_q = message_q.filter(or_(SalesMessage.created_at <= end, SalesMessage.created_at.is_(None)))
        if period == "all":
            from sales_events import SalesEvent  # noqa: WPS433

            message_q = message_q.filter(or_(SalesMessage.created_at <= end, SalesMessage.created_at.is_(None)))
            event_q = db.query(SalesEvent).filter(
                SalesEvent.session_id.in_(session_id_query), SalesEvent.created_at <= end
            )
            if domain:
                from sales_events import _store  # noqa: WPS433

                store = _store(domain)
                event_q = event_q.filter(
                    SalesEvent.domain == store if store else SalesEvent.domain.contains(domain.strip().lower())
                )
            earliest = [
                _to_cst(query.with_entities(func.min(model.created_at)).scalar())
                for query, model in (
                    (session_q, SalesSession), (lead_q, SalesLead),
                    (feedback_q, SalesFeedback), (conversion_q, SalesConversion),
                    (message_q, SalesMessage), (event_q, SalesEvent),
                )
            ]
            start = min((value for value in earliest if value is not None), default=None)
        sessions = session_q.options(load_only(
            SalesSession.session_id, SalesSession.domain, SalesSession.channel,
            SalesSession.status, SalesSession.created_at, SalesSession.updated_at,
        )).all()
        leads = lead_q.options(load_only(SalesLead.session_id, SalesLead.forwarded, SalesLead.forwarded_error, SalesLead.created_at)).all()
        feedback = feedback_q.options(load_only(SalesFeedback.session_id, SalesFeedback.rating, SalesFeedback.intent)).all()
        conversions = conversion_q.options(load_only(
            SalesConversion.session_id, SalesConversion.financial_status, SalesConversion.cancelled_at,
            SalesConversion.net_paid_amount, SalesConversion.currency, SalesConversion.matched_by,
        )).all()

        session_ids = [str(row.session_id) for row in sessions]
        messages = message_q.options(load_only(
            SalesMessage.id, SalesMessage.created_at,
            SalesMessage.session_id, SalesMessage.role, SalesMessage.intent,
            SalesMessage.handoff, SalesMessage.tools_used,
        )).all()
        cohort_info = cohort_metadata(db, surface='sales', selected=cohort)
        journey = journey_summary(db, surface='sales', session_ids=session_ids,
                                  start=None if period == 'all' else start,
                                  end=end, domain=domain, cohort=cohort)

    user_turns: Counter[str] = Counter()
    assistant_turns: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    recommended_sessions: set[str] = set()
    nofit_sessions: set[str] = set()
    handoff_sessions: set[str] = set()
    stage_sessions: defaultdict[str, set[str]] = defaultdict(set)
    unclear_turns = 0
    assistant_total = 0

    for msg in messages:
        sid = str(msg.session_id)
        role = str(msg.role or "").lower()
        if role == "user":
            user_turns[sid] += 1
        elif role == "assistant":
            assistant_turns[sid] += 1
            assistant_total += 1
            tools = _tools(msg.tools_used)
            if tools & {"cases.lookup", "catalog.recommend"}:
                recommended_sessions.add(sid)
            if "cases.nofit" in tools:
                nofit_sessions.add(sid)
            for stage in _stages(tools):
                stage_sessions[stage].add(sid)
            if str(msg.intent or "").strip().lower() == "unclear":
                unclear_turns += 1
        intent = str(msg.intent or "").strip().lower()
        if role == "assistant" and intent:
            intent_counts[intent] += 1
        if msg.handoff:
            handoff_sessions.add(sid)

    status_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    daily: defaultdict[str, dict[str, int]] = defaultdict(
        lambda: {"started": 0, "recommended": 0, "leads": 0}
    )
    for session in sessions:
        sid = str(session.session_id)
        status = str(session.status or "active").lower()
        status_counts[status] += 1
        domain_counts[str(session.domain or "unknown").lower()] += 1
        channel_counts[str(session.channel or "unknown").lower()] += 1
        if status == "handoff":
            handoff_sessions.add(sid)
        created = _to_cst(session.created_at)
        if created is None and period == "range":
            created = end
        if created is not None:
            day = created.strftime("%Y-%m-%d")
            daily[day]["started"] += 1
            if sid in recommended_sessions:
                daily[day]["recommended"] += 1

    lead_status_counts: Counter[str] = Counter()
    for lead in leads:
        lead_status_counts[str(lead.forwarded or "pending").lower()] += 1
        created = _to_cst(lead.created_at)
        if created is None and period == "range":
            created = end
        if created is not None:
            daily[created.strftime("%Y-%m-%d")]["leads"] += 1

    started = len(sessions)
    engaged = sum(1 for s in sessions if user_turns[str(s.session_id)] >= 2)
    recommended = len(recommended_sessions)
    handoffs = len(handoff_sessions)
    nofit = len(nofit_sessions)
    lead_count = len(leads)
    failed_leads = lead_status_counts["failed"]

    from sales_outcomes import aggregate_outcomes
    outcomes, funnel_rows = aggregate_outcomes(sessions, messages, leads, feedback, end=end, to_datetime=_to_cst)
    if journey.get('measured'):
        staff = next((row.get('completed', 0) for row in journey.get('stages', []) if row.get('stage') == 'handoff'), 0)
        outcomes['human']['staff_confirmed_sessions'] = staff
        outcomes['human']['staff_confirmation_status'] = 'observed_authenticated_tidio_webhooks_only'
    from sales_email_transport import transport_health
    outcomes['follow_up']['transport'] = transport_health()
    allowed_codes = {'smtp_not_configured', 'smtp_invalid_configuration', 'smtp_authentication_failed',
                     'smtp_recipient_rejected', 'smtp_invalid_recipient', 'smtp_tls_unavailable',
                     'smtp_connection_failed', 'smtp_submission_failed', 'sales_inbox_unconfigured',
                     'transport_unavailable', 'transport_exception', 'smtp_returned_false'}
    failure_codes = Counter(
        row.forwarded_error if row.forwarded_error in allowed_codes else 'legacy_unspecified'
        for row in leads if row.forwarded == 'failed' and str(row.session_id) in set(session_ids)
    )
    outcomes['follow_up']['failure_codes'] = [{'code': key, 'count': count} for key, count in failure_codes.most_common()]

    rating_counts: Counter[str] = Counter()
    feedback_by_intent: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in feedback:
        rating = str(row.rating or "").lower()
        rating_counts[rating] += 1
        feedback_by_intent[str(row.intent or "unknown").lower()][rating] += 1

    helpful = rating_counts["helpful"]
    not_helpful = rating_counts["not_helpful"]
    rated = helpful + not_helpful

    # Revenue. Orders we could not tie to a session are still counted in
    # `orders_seen` so the attributed share stays honest.
    from sales_conversion import is_paid_conversion, conversion_revenue_summary
    from sales_events import aggregate_sales_events

    paid = [c for c in conversions if is_paid_conversion(c)]
    attributed = [c for c in paid if c.session_id]
    revenue = conversion_revenue_summary(conversions)
    paid_sessions = {str(c.session_id) for c in attributed}
    cohort_paid_sessions = paid_sessions & set(session_ids)
    lead_sessions = {str(lead.session_id) for lead in leads}
    funnel_events = aggregate_sales_events(session_ids, None if period == "all" else start, end, domain=domain)
    match_counts: Counter[str] = Counter(
        str(c.matched_by or "unattributed").lower() for c in conversions
    )

    from sales_spec_index import sales_artifact_health  # noqa: WPS433

    # Lifetime history is sparse: a legacy sentinel date must not allocate
    # millions of zero-activity days. Existing numbered-day ranges stay filled.
    daily_rows = []
    if period == "all":
        daily_rows = [{"day": day, **daily[day]} for day in sorted(daily)]
    else:
        cursor = start
        while cursor is not None and cursor.date() <= end.date():
            day = cursor.strftime("%Y-%m-%d")
            daily_rows.append({"day": day, **daily[day]})
            cursor += timedelta(days=1)

    return {
        'cohort': cohort_info,
        'cohort_metadata': cohort_info,
        'journey': journey,
        'outcomes': outcomes,
        "range": {
            "period": period,
            "days": None if period == "all" else days,
            "start": start.isoformat() if start is not None else None,
            "end": end.isoformat(),
            "start_date": start.date().isoformat() if start is not None else None,
            "end_date": end.date().isoformat(),
            "daily_mode": "observed" if period == "all" else "calendar",
        },
        "totals": {
            "started": started,
            "engaged": engaged,
            "engagement_rate_pct": _percent(engaged, started),
            "recommended": recommended,
            "recommend_rate_pct": _percent(recommended, started),
            "nofit": nofit,
            "nofit_rate_pct": _percent(nofit, recommended + nofit),
            "handoffs": handoffs,
            "handoff_rate_pct": _percent(handoffs, started),
            "leads": lead_count,
            "lead_rate_pct": _percent(lead_count, started),
            "lead_forward_failed": failed_leads,
            "lead_forward_failure_rate_pct": _percent(failed_leads, lead_count),
            "user_turns": sum(user_turns.values()),
            "assistant_turns": sum(assistant_turns.values()),
            # The share of answers where the bot admitted it didn't understand.
            "unclear_turns": unclear_turns,
            "unclear_rate_pct": _percent(unclear_turns, assistant_total),
            "csat_rated": rated,
            "csat_helpful": helpful,
            "csat_not_helpful": not_helpful,
            "csat_score_pct": _percent(helpful, rated),
            "orders_seen": len(conversions),
            "orders_attributed": len(attributed),
            "paid_orders_seen": len(paid),
            "payment_unknown_orders": revenue["payment_unknown_orders"],
            "attribution_rate_pct": _percent(len(attributed), len(paid)),
            "attributed_revenue_usd": revenue["attributed_revenue_usd"],
            "paid_sessions": len(cohort_paid_sessions),
            "session_to_order_rate_pct": _percent(len(cohort_paid_sessions), started),
            "lead_to_order_rate_pct": _percent(len(paid_sessions & lead_sessions), len(lead_sessions)),
        },
        "behavior_funnel": funnel_events,
        "attributed_revenue_by_currency": revenue["attributed_revenue_by_currency"],
        "measurement_notes": {
            'outcomes': 'Purpose-specific observed outcomes. Handoff requests, SMTP acceptance, answer display and inactivity do not establish staff receipt, customer resolution or abandonment.',
            'engagement': 'Legacy 2+ customer-turn count is conversational depth, not successful help; a correct one-turn answer can end normally.',
            "orders": "Authenticated paid orders only; cancelled, refunded, pending and legacy unknown orders are excluded from paid counts.",
            "attribution": "Same-store last touch within the configured window; association does not establish incremental sales caused by AI.",
            "session_rate": "Distinct paid session IDs within the selected conversation cohort / conversations started in that cohort.",
            "lead_rate": "Distinct paid lead session IDs / distinct sessions with leads in this window.",
            "behavior": "Accepted browser-reported events, distinct from offered links and authenticated purchase evidence.",
        },
        "conversion_match": [
            {"matched_by": key, "count": count}
            for key, count in match_counts.most_common()
        ],
        "question_funnel": funnel_rows,
        "feedback_by_intent": [
            {
                "intent": intent,
                "helpful": counts["helpful"],
                "not_helpful": counts["not_helpful"],
                "score_pct": _percent(
                    counts["helpful"], counts["helpful"] + counts["not_helpful"]
                ),
            }
            for intent, counts in sorted(
                feedback_by_intent.items(),
                key=lambda kv: -(kv[1]["helpful"] + kv[1]["not_helpful"]),
            )
        ],
        "by_status": [
            {"status": key, "count": count}
            for key, count in status_counts.most_common()
        ],
        "by_intent": [
            {"intent": key, "count": count}
            for key, count in intent_counts.most_common()
        ],
        "by_domain": [
            {"domain": key, "count": count}
            for key, count in domain_counts.most_common()
        ],
        "by_channel": [
            {"channel": key, "count": count}
            for key, count in channel_counts.most_common()
        ],
        "lead_delivery": [
            {"status": key, "count": count}
            for key, count in lead_status_counts.most_common()
        ],
        "daily": daily_rows,
        "artifacts": sales_artifact_health(),
    }


@router.get("/admin/sales/route-checks")
async def sales_route_checks(
    days: int = Query(14, ge=1, le=_MAX_DAYS),
    limit: int = Query(50, ge=1, le=200),
    x_admin_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Shadow-mode agreement between the routing rules and the router model."""
    _require_admin(x_admin_key)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).parent))
    from sales_route_check import summarize  # noqa: WPS433

    return summarize(days=days, limit=limit)
