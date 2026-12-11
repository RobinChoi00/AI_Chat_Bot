"""
tests/test_warranty_customer_api.py
====================================
Customer-facing warranty HTTP endpoints (no LLM, no admin key).

Covers:
  - POST /api/v1/warranty/session/{id}/quick-start
  - POST /api/v1/warranty/{ticket_id}/answer
  - GET  /api/v1/warranty/session/{id} after terminal transition
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import warranty_models as wm  # noqa: E402


@pytest.fixture(autouse=True)
def in_memory_db(monkeypatch):
    import warranty_workflow as wf

    monkeypatch.setenv("WARRANTY_REQUIRE_CHAT_PRIVACY", "0")

    mem_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    mem_session_factory = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=mem_engine,
        expire_on_commit=False,
    )
    wm.Base.metadata.create_all(bind=mem_engine)

    monkeypatch.setattr(wm, "_engine", mem_engine)
    monkeypatch.setattr(wm, "_SessionFactory", mem_session_factory)
    monkeypatch.setattr(wf, "_SessionFactory", mem_session_factory)

    yield


@pytest.fixture
def client():
    from fastapi import FastAPI
    from warranty_router import router  # noqa: WPS433

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _register_model(client, session_id: str, model: str = "OS-4000T"):
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/register-model",
        json={"model": model, "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    return resp.json()


def test_register_model_then_ready_for_issue_type(client):
    session_id = "cust-api-model"
    data = _register_model(client, session_id)
    ticket = data["ticket"]
    assert ticket["model_name"] == "OS-4000T"
    assert ticket["model_confirmed"] is True
    assert ticket.get("needs_model_confirmation") is not True
    assert ticket["ready_for_issue_type"] is True
    assert ticket["current_node"]["node_id"] == "issue_type"


def test_smart_start_auto_confirms_extracted_model(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_intake.extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["warranty"],
            "model_name": "3D LTX",
            "summary": "3D LTX chair",
            "source": "llm",
        },
    )

    session_id = "cust-api-confirm-model"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "3D LTX footrest air issue", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ticket"]["model_name"] == "3D LTX"
    assert data["ticket"]["model_confirmed"] is True
    assert data["ticket"]["needs_model_confirmation"] is False
    assert not data.get("model_confirmation")
    assert "Is that correct?" not in (data.get("assistant_message") or "")


def test_model_only_titan_pro_cura_skips_confirm_and_asks_area(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_intake.extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["warranty"],
            "model_name": "TITAN PRO CURA",
            "summary": "Titan Pro Cura",
            "source": "heuristic",
        },
    )
    session_id = "cust-api-cura-no-confirm"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "TITAN PRO CURA", "domain": "osakiusa.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "Cura" in data["ticket"]["model_name"]
    assert data["ticket"]["model_confirmed"] is True
    assert data["ticket"]["needs_model_confirmation"] is False
    assert data["ticket"]["current_node"]["node_id"] == "issue_type"
    assert data["ticket"]["ready_for_issue_type"] is True


def test_natural_start_can_correct_auto_confirmed_model(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_intake.extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["warranty"],
            "model_name": "3D LTX",
            "summary": "3D LTX chair",
            "source": "llm",
        },
    )

    session_id = "cust-api-natural-model-fix"
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "3D LTX footrest air issue", "domain": "osaki.com"},
    )
    assert start.status_code == 200, start.text
    assert start.json()["ticket"]["model_confirmed"] is True

    # Force pending confirmation so natural-start correction path still works.
    from warranty_workflow import WarrantyEngine  # noqa: WPS433

    ticket = WarrantyEngine.get_active_session_ticket(session_id)
    assert ticket is not None
    ticket.set_collected("model_confirmed", "")
    from warranty_router import _persist_ticket_row  # noqa: WPS433

    _persist_ticket_row(str(ticket.ticket_id), ticket)

    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/natural-start",
        json={"message": "Hypnos", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("model_corrected") is True
    assert data["ticket"]["model_confirmed"] is True
    assert data["ticket"]["needs_model_confirmation"] is False
    model_name = data["ticket"]["model_name"].lower()
    assert "hypnos" in model_name

    ticket = WarrantyEngine.get_active_session_ticket(session_id)
    assert ticket is not None
    collected = ticket.get_collected()
    assert "3d ltx" not in str(collected.get("intake_summary") or "").lower()
    assert "3d ltx" not in str(collected.get("intake_raw_message") or "").lower()
    assert "footrest air issue" in str(collected.get("intake_raw_message") or "").lower()


def test_quick_start_requires_model_first(client):
    session_id = "cust-api-no-model"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "installation", "domain": "osaki.com"},
    )
    assert resp.status_code == 422


def test_quick_start_installation_skips_model_question_when_registered(client):
    session_id = "cust-api-install"
    _register_model(client, session_id)
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "installation", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    ticket = data["ticket"]
    assert ticket["issue_type"] == "installation"
    assert ticket["current_node"]["node_id"] == "install_concern"
    assert ticket["current_node"]["is_terminal"] is False


def test_submit_answer_advances_without_llm(client):
    session_id = "cust-api-answer"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "air"},
    )
    assert resp.status_code == 200
    node = resp.json()["ticket"]["current_node"]
    assert node["node_id"] == "defect_air_location"
    assert len(node["options"]) >= 4


def test_submit_answer_side_questions_box_size_at_delivery_lookup(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_side_questions.fetch_delivery_spec_answer",
        lambda _model, spec: (
            f"For **Titan Nido 3D**, here is what we have on {spec.title}:\n"
            "- Carton Width: 34 inches"
        ),
    )
    session_id = "cust-api-box-size"
    _register_model(client, session_id, model="Titan Nido 3D")
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "no_tracking"},
    )
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "give me size of the box"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("side_question") is True
    assert "Carton Width" in data.get("assistant_message", "")
    assert "order number" in data.get("assistant_message", "").lower()

    session = client.get(f"/api/v1/warranty/session/{session_id}")
    assert session.json()["ticket"]["current_node"]["node_id"] == "delivery_get_name"


def test_submit_answer_side_questions_box_size_on_defect_node(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_side_questions.fetch_delivery_spec_answer",
        lambda _model, spec: (
            f"For **Titan Nido 3D**, here is what we have on {spec.title}:\n"
            "- Carton Width: 34 inches"
        ),
    )
    session_id = "cust-api-defect-box-size"
    _register_model(client, session_id, model="Titan Nido 3D")
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    before_node = start.json()["ticket"]["current_node"]["node_id"]

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "What are the shipping box dimensions?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("side_question") is True
    assert "Carton Width" in data.get("assistant_message", "")
    assert data["ticket"]["current_node"]["node_id"] == before_node


def test_submit_answer_returns_tracking_summary(client, monkeypatch):
    from delivery_lookup import TrackingSnapshot

    def fake_lookup_tracking(tn, domain):
        return TrackingSnapshot(
            source="track123",
            available=True,
            status="IN_TRANSIT",
            tracking_number=tn,
        )

    monkeypatch.setattr("delivery_lookup.lookup_by_tracking_number", fake_lookup_tracking)
    monkeypatch.setattr("delivery_lookup.lookup_by_order_or_email", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "delivery_lookup.format_warranty_tracking_message",
        lambda snap, **_k: f"Status: {snap.status}",
    )
    monkeypatch.setattr("delivery_lookup.persist_snapshot", lambda *_a, **_k: None)

    session_id = "cust-api-tracking"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "has_tracking"},
    )
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "1Z999AA10123456784"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["tracking_summary"]["available"] is True
    assert "IN_TRANSIT" in data["tracking_summary"]["message"]
    assert data["ticket"]["current_node"]["node_id"] == "delivery_problem_type_q"


def test_get_session_returns_ticket_after_admin_terminal(client, monkeypatch):
    from delivery_lookup import TrackingSnapshot

    unavailable = TrackingSnapshot(source="unavailable", available=False)

    monkeypatch.setenv("WARRANTY_FRESHDESK_CREATE_CASE", "0")
    monkeypatch.setattr("delivery_lookup.lookup_by_order_or_email", lambda *_a, **_k: unavailable)
    monkeypatch.setattr(
        "delivery_lookup.lookup_by_tracking_number",
        lambda *_a, **_k: unavailable,
    )
    monkeypatch.setattr(
        "delivery_lookup.format_warranty_tracking_message",
        lambda snap, **_k: "lookup pending",
    )
    monkeypatch.setattr("delivery_lookup.persist_snapshot", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "warranty_email.send_warranty_transcript_email",
        lambda **_k: True,
    )
    monkeypatch.setattr(
        "warranty_email.maybe_send_customer_receipt_email",
        lambda **_k: (False, "disabled_in_test"),
    )

    session_id = "cust-api-terminal"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "no_tracking"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "customer@example.com"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damaged_in_transit"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "yes_box_damage"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "signed_cleared"},
    )

    session = client.get(f"/api/v1/warranty/session/{session_id}")
    assert session.status_code == 200
    ticket = session.json()["ticket"]
    assert ticket is not None
    assert ticket["status"] == "awaiting_admin_review"
    assert ticket["current_node"]["is_terminal"] is True


def test_notify_email_cannot_send_for_a_nonexistent_session(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_email.send_warranty_transcript_email",
        lambda **_k: pytest.fail("An unknown session sent an email"),
    )

    resp = client.post(
        "/api/v1/warranty/session/sess-notify/notify-email",
        json={
            "message": "Please contact me at buyer@example.com",
            "chat_messages": [
                {"role": "user", "content": "My chair is broken"},
                {"role": "assistant", "content": "Sorry to hear that."},
            ],
        },
    )
    assert resp.status_code == 404


def test_delivery_email_lookup_does_not_send_unsolicited_transcript(client, monkeypatch):
    from delivery_lookup import TrackingSnapshot

    monkeypatch.setattr(
        "warranty_email.send_warranty_transcript_email",
        lambda **_k: True,
    )
    unavailable = TrackingSnapshot(source="unavailable", available=False)
    monkeypatch.setattr("delivery_lookup.lookup_by_order_or_email", lambda *_a, **_k: unavailable)
    monkeypatch.setattr(
        "delivery_lookup.format_warranty_tracking_message",
        lambda snap, **_k: "lookup pending",
    )
    monkeypatch.setattr("delivery_lookup.persist_snapshot", lambda *_a, **_k: None)

    session_id = "cust-api-email-notify"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "no_tracking"},
    )

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "follow up at buyer@example.com"},
    )
    assert resp.status_code == 200
    assert resp.json().get("email_notified") is not True


def test_natural_start_clarifying_when_unclear(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_nlp.interpret_issue_type",
        lambda _text: None,
    )

    session_id = "cust-api-natural-clarify"
    _register_model(client, session_id, model="3D LTX")
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/natural-start",
        json={"message": "hello there", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("side_question") is True
    assert "installation" in data["assistant_message"].lower()
    assert data["ticket"]["current_node"]["node_id"] == "issue_type"
    assert data["ticket"]["issue_type"] == ""


def test_model_then_tracking_opens_verified_delivery_lookup(client):
    session_id = "cust-api-model-then-issue"
    _register_model(client, session_id, model="3D LTX")
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/natural-start",
        json={"message": "Where is my tracking number?", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["delivery_lookup_required"] is True
    assert data["ticket"]["issue_type"] == "delivery"
    assert "order number" in data["assistant_message"].lower()


def test_submit_answer_button_key_still_advances(client):
    """Exact answer_key taps still advance — only free-text guesses need confirm."""
    session_id = "cust-api-button-advance"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "no_tracking"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("side_question") is not True
    assert data["ticket"]["current_node"]["node_id"] == "delivery_get_name"


def test_submit_answer_clarifying_on_ambiguous(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_nlp.interpret_warranty_answer",
        lambda _node, _text: None,
    )

    session_id = "cust-api-clarify-answer"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "maybe something vague xyz"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("side_question") is True
    assert "tap" in data["assistant_message"].lower() or "option" in data["assistant_message"].lower()
    assert data["ticket"]["current_node"]["node_id"] == "delivery_intent_q"


def test_natural_start_maps_issue_type(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_nlp.interpret_issue_type",
        lambda _text: "defect",
    )

    session_id = "cust-api-natural-start"
    _register_model(client, session_id)
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/natural-start",
        json={"message": "my massage chair won't turn on", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    # Clear free-text enters the defect path without a second confirmation tap.
    assert data["ticket"].get("issue_type") == "defect"
    assert data["ticket"]["current_node"]["node_id"] != "issue_type"
    assert data.get("intent_confirmation_required") is not True


def test_submit_answer_nlp_maps_natural_language(client):
    """Clear free text on a menu node maps to the matching option and advances."""
    session_id = "cust-api-nlp-answer"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "damage_issue"},
    )

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "I don't have a tracking number"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("side_question") is not True
    assert data.get("nlp_interpreted") is True
    assert data["ticket"]["current_node"]["node_id"] == "delivery_get_name"
    assert data.get("interpreted_option", {}).get("answer_key") == "no_tracking"
    assert "Got it" in (data.get("assistant_message") or "")
    assert "tracking" in (data.get("interpreted_option") or {}).get("label", "").lower()


def test_register_model_rejects_issue_description(client):
    session_id = "cust-api-symptom-as-model"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/register-model",
        json={"model": "footrest air not inflating", "domain": "osaki.com"},
    )
    assert resp.status_code == 422
    assert "problem description" in resp.json()["detail"].lower()


def test_cancel_purchase_escalates_to_warranty_team(client, monkeypatch):
    """Cancel/refund text must not become a model or enter defect — escalate."""
    scheduled = []

    monkeypatch.setattr(
        "warranty_freshdesk_case.schedule_freshdesk_case_creation",
        lambda ticket_id: scheduled.append(ticket_id) or {"scheduled": True},
    )

    session_id = "cust-api-cancel-purchase"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "Cancel my.purchase", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("order_cancel_escalated") is True
    assert "warranty team" in (data.get("assistant_message") or "").lower()
    ticket = data["ticket"]
    assert ticket["status"] == "awaiting_admin_review"
    assert ticket["issue_type"] == "order_cancel"
    assert "cancel" not in (ticket.get("model_name") or "").lower()
    assert ticket["current_node"]["is_terminal"] is True
    assert ticket["current_node"]["options"] == []
    assert scheduled == [ticket["ticket_id"]]


def test_register_model_cancel_text_escalates(client, monkeypatch):
    monkeypatch.setattr(
        "warranty_freshdesk_case.schedule_freshdesk_case_creation",
        lambda ticket_id: {"scheduled": True},
    )
    session_id = "cust-api-cancel-as-model"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/register-model",
        json={"model": "Cancel my purchase", "domain": "osaki.com"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("order_cancel_escalated") is True
    assert data["ticket"]["status"] == "awaiting_admin_review"
    assert not (data["ticket"].get("model_name") or "").strip()


def test_restart_session_abandons_active_ticket(client):
    """Restart should close the in-progress ticket so the next call sees no
    active session, allowing a clean restart without stale model/issue data."""
    session_id = "cust-api-restart"
    _register_model(client, session_id)

    # Before restart: an active in_progress ticket exists.
    status_before = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert status_before["ticket"] is not None
    assert status_before["ticket"]["status"] == "in_progress"

    restart = client.post(
        f"/api/v1/warranty/session/{session_id}/restart",
        json={"domain": "osaki.com"},
    )
    assert restart.status_code == 200
    body = restart.json()
    assert body["restarted"] is True
    assert body["ticket"] is None
    assert body["closed_ticket_count"] >= 1

    # After restart: GET session shows no active ticket.
    status_after = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert status_after["ticket"] is None


def test_restart_is_idempotent_when_no_active_ticket(client):
    """Calling restart with no open ticket should still succeed with count=0."""
    session_id = "cust-api-restart-empty"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/restart",
        json={"domain": "osaki.com"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["restarted"] is True
    assert body["ticket"] is None


def test_go_back_api_restores_issue_type(client):
    session_id = "cust-api-back"
    reg = _register_model(client, session_id)
    ticket_id = reg["ticket"]["ticket_id"]

    qs = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    assert qs.status_code == 200
    assert qs.json()["ticket"]["current_node"]["node_id"] == "defect_problem_type"

    back = client.post(f"/api/v1/warranty/{ticket_id}/back")
    assert back.status_code == 200
    body = back.json()
    assert body.get("went_back") is True
    ticket = body["ticket"]
    assert ticket["current_node"]["node_id"] == "issue_type"
    assert ticket["issue_type"] == ""
    assert ticket["model_name"] == "OS-4000T"
    assert ticket["can_go_back"] is True
    assert ticket["ready_for_issue_type"] is True


def test_go_back_api_rejects_terminal_ticket(client):
    session_id = "cust-api-back-terminal"
    reg = _register_model(client, session_id)
    ticket_id = reg["ticket"]["ticket_id"]

    client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "installation", "domain": "osaki.com"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "general_setup"},
    )
    status = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert status["ticket"]["current_node"]["is_terminal"] is True

    back = client.post(f"/api/v1/warranty/{ticket_id}/back")
    assert back.status_code == 422


def _start_installation_terminal(client, session_id: str) -> str:
    reg = _register_model(client, session_id)
    ticket_id = reg["ticket"]["ticket_id"]
    client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "installation", "domain": "osaki.com"},
    )
    terminal = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "general_setup"},
    )
    assert terminal.status_code == 200
    assert terminal.json()["ticket"]["current_node"]["is_terminal"] is True
    return ticket_id


def test_troubleshooting_progress_persists_before_team_review(client):
    session_id = "cust-api-troubleshooting-unresolved"
    ticket_id = _start_installation_terminal(client, session_id)

    completed = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "steps_completed"},
    )
    assert completed.status_code == 200
    assert completed.json()["self_service_resolved"] is False

    hydrated = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert hydrated["ticket"]["troubleshooting_outcome"] == "steps_completed"

    unresolved = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "unresolved"},
    )
    assert unresolved.status_code == 200

    hydrated = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert hydrated["ticket"]["troubleshooting_outcome"] == "unresolved"
    with wm.warranty_db_session() as db:
        ticket = db.query(wm.WarrantyTicket).filter_by(ticket_id=ticket_id).one()
        history = ticket.get_collected()["troubleshooting_history"]
        assert [entry["outcome"] for entry in history] == [
            "steps_completed",
            "unresolved",
        ]


def test_troubleshooting_outcome_maps_clear_free_text(client):
    session_id = "cust-api-troubleshooting-freetext"
    ticket_id = _start_installation_terminal(client, session_id)

    completed = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "I've tried all the steps"},
    )
    assert completed.status_code == 200, completed.text
    assert completed.json()["outcome"] == "steps_completed"

    still_need_help = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "I still need help"},
    )
    assert still_need_help.status_code == 200, still_need_help.text
    assert still_need_help.json()["outcome"] == "unresolved"

    unclear = client.post(
        f"/api/v1/warranty/{_start_installation_terminal(client, session_id + '-b')}/troubleshooting-outcome",
        json={"outcome": "yes"},
    )
    assert unclear.status_code == 422


def test_contact_step_back_restores_outcome_choice(client):
    session_id = "cust-api-contact-back-outcome"
    ticket_id = _start_installation_terminal(client, session_id)

    client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "steps_completed"},
    )
    client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "unresolved"},
    )

    back = client.post(f"/api/v1/warranty/{ticket_id}/troubleshooting-back")
    assert back.status_code == 200
    assert back.json()["stage"] == "outcome"
    assert back.json()["outcome"] == "steps_completed"

    hydrated = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert hydrated["ticket"]["troubleshooting_outcome"] == "steps_completed"

    changed_choice = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "resolved"},
    )
    assert changed_choice.status_code == 200
    assert changed_choice.json()["self_service_resolved"] is True


def test_contact_step_back_restores_review_after_unable_to_attempt(client):
    session_id = "cust-api-contact-back-review"
    ticket_id = _start_installation_terminal(client, session_id)

    unable = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "unable_to_attempt"},
    )
    assert unable.status_code == 200

    back = client.post(f"/api/v1/warranty/{ticket_id}/troubleshooting-back")
    assert back.status_code == 200
    assert back.json()["stage"] == "review"
    assert back.json()["outcome"] is None

    hydrated = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert hydrated["ticket"]["troubleshooting_outcome"] is None


def test_contact_step_back_requires_contact_stage(client):
    ticket_id = _start_installation_terminal(
        client,
        "cust-api-contact-back-too-early",
    )

    back = client.post(f"/api/v1/warranty/{ticket_id}/troubleshooting-back")
    assert back.status_code == 409


def test_resolved_troubleshooting_closes_shipping_review_ticket(client):
    session_id = "cust-api-troubleshooting-resolved"
    ticket_id = _start_installation_terminal(client, session_id)

    with wm.warranty_db_session() as db:
        ticket = db.query(wm.WarrantyTicket).filter_by(ticket_id=ticket_id).one()
        ticket.admin_note = "Existing admin context must be preserved."

    client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "steps_completed"},
    )
    resolved = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "resolved"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert resolved.json()["self_service_resolved"] is True
    duplicate = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "resolved"},
    )
    assert duplicate.status_code == 200

    hydrated = client.get(f"/api/v1/warranty/session/{session_id}").json()
    assert hydrated["ticket"]["ticket_id"] == ticket_id
    assert hydrated["ticket"]["status"] == "resolved"
    assert hydrated["ticket"]["troubleshooting_outcome"] == "resolved"
    with wm.warranty_db_session() as db:
        ticket = db.query(wm.WarrantyTicket).filter_by(ticket_id=ticket_id).one()
        assert ticket.status == "resolved"
        assert ticket.admin_decision == "self_resolved"
        assert "Existing admin context" in ticket.admin_note
        assert "[system] Customer confirmed" in ticket.admin_note


def test_troubleshooting_outcome_requires_terminal_and_valid_value(client):
    session_id = "cust-api-troubleshooting-invalid"
    reg = _register_model(client, session_id)
    ticket_id = reg["ticket"]["ticket_id"]

    too_early = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "resolved"},
    )
    assert too_early.status_code == 409

    invalid = client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "ship_replacement"},
    )
    assert invalid.status_code == 422

    terminal_ticket_id = _start_installation_terminal(
        client,
        "cust-api-troubleshooting-sequence",
    )
    skipped_steps = client.post(
        f"/api/v1/warranty/{terminal_ticket_id}/troubleshooting-outcome",
        json={"outcome": "resolved"},
    )
    assert skipped_steps.status_code == 409


def test_team_review_contact_requires_conclusive_outcome(client):
    """R4: contact/evidence stay locked until fixed / still broken / unable."""
    session_id = "cust-api-outcome-required-contact"
    ticket_id = _start_installation_terminal(client, session_id)
    body = {"customer_email": "customer@example.com", "evidence_na": True}

    blocked = client.post(f"/api/v1/warranty/{ticket_id}/contact", json=body)
    assert blocked.status_code == 409
    assert "confirm" in blocked.json()["detail"].lower() or "steps" in blocked.json()["detail"].lower()

    client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "steps_completed"},
    )
    still_blocked = client.post(f"/api/v1/warranty/{ticket_id}/contact", json=body)
    assert still_blocked.status_code == 409

    client.post(
        f"/api/v1/warranty/{ticket_id}/troubleshooting-outcome",
        json={"outcome": "unresolved"},
    )
    allowed = client.post(f"/api/v1/warranty/{ticket_id}/contact", json=body)
    assert allowed.status_code == 200
    assert allowed.json()["contact_submitted"] is True


def test_customer_note_appends_to_collected_data(client):
    """Customer follow-up notes should append to collected_data.customer_notes."""
    session_id = "cust-api-note"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    resp1 = client.post(
        f"/api/v1/warranty/{ticket_id}/customer-note",
        json={"note": "I also noticed a rattling sound."},
    )
    assert resp1.status_code == 200
    notes1 = resp1.json()["customer_notes"]
    assert len(notes1) == 1
    assert notes1[0]["text"] == "I also noticed a rattling sound."
    assert notes1[0]["created_at"]

    resp2 = client.post(
        f"/api/v1/warranty/{ticket_id}/customer-note",
        json={"note": "It happens only on recline."},
    )
    assert resp2.status_code == 200
    notes2 = resp2.json()["customer_notes"]
    assert len(notes2) == 2
    assert notes2[1]["text"] == "It happens only on recline."


def test_customer_note_rejects_empty_and_too_long(client):
    session_id = "cust-api-note-invalid"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]

    empty = client.post(
        f"/api/v1/warranty/{ticket_id}/customer-note",
        json={"note": "   "},
    )
    assert empty.status_code == 422

    long_text = "x" * 1500
    too_long = client.post(
        f"/api/v1/warranty/{ticket_id}/customer-note",
        json={"note": long_text},
    )
    assert too_long.status_code == 422


def test_customer_note_unknown_ticket_returns_404(client):
    resp = client.post(
        "/api/v1/warranty/does-not-exist/customer-note",
        json={"note": "hello"},
    )
    assert resp.status_code == 404


def test_smart_start_sets_model_from_hint(client, monkeypatch):
    import warranty_intake as wi  # noqa: WPS433

    monkeypatch.setattr(
        wi,
        "extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["warranty", "defect", "air", "footrest"],
            "model_name": "OS-4000T",
            "confidence": "high",
            "summary": "Footrest air not inflating on OS-4000T.",
            "source": "llm",
        },
    )

    session_id = "cust-api-smart-model-hint"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "OS-4000T footrest air not inflating", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ticket"]["model_name"] == "OS-4000T"
    assert data["smart_start"]["model_name_hint"] == "OS-4000T"
    # Answer-first: clear model + defect symptom auto-enters the branch.
    assert data["smart_start"]["suggested_issue_type"] == "defect"
    assert data["smart_start"].get("auto_entered") is True
    assert data["ticket"]["issue_type"] == "defect"
    assert data["ticket"]["current_node"]["node_id"] != "issue_type"
    assert "warranty" in data["smart_start"]["applied_keys"]
    assert "defect" in data["smart_start"]["applied_keys"]


def test_smart_start_model_only_stays_on_issue_type(client, monkeypatch):
    import warranty_intake as wi  # noqa: WPS433

    monkeypatch.setattr(
        wi,
        "extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["warranty"],
            "model_name": "Maestro",
            "confidence": "high",
            "summary": "Chair model: Maestro.",
            "source": "model_only",
        },
    )

    session_id = "cust-api-smart-model-only"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "Maestro", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "Maestro" in data["ticket"]["model_name"]
    assert data["ticket"]["current_node"]["node_id"] == "issue_type"
    assert not data["ticket"].get("issue_type")
    assert data["smart_start"]["applied_keys"] == ["warranty"]
    assert data.get("step_enrichment") is None


def test_smart_start_empty_prefill_does_not_default_to_defect(client, monkeypatch):
    import warranty_intake as wi  # noqa: WPS433

    monkeypatch.setattr(
        wi,
        "extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": [],
            "model_name": "",
            "confidence": "low",
            "summary": "",
            "source": "empty",
        },
    )

    session_id = "cust-api-smart-no-defect-fallback"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "My chair has a problem", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ticket"]["current_node"]["node_id"] == "issue_type"
    assert not data["ticket"].get("issue_type")
    assert "defect" not in data["smart_start"]["applied_keys"]


def test_smart_start_fedex_opens_verified_delivery_lookup(client):
    session_id = "cust-api-smart-routing-confirm"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "Where is my FedEx shipment?", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    msg = data["assistant_message"].lower()
    assert data["delivery_lookup_required"] is True
    assert data["ticket"]["issue_type"] == "delivery"
    assert "order number" in msg and "checkout" in msg


def test_smart_start_shipping_help_opens_verified_delivery_lookup(client):
    session_id = "cust-api-smart-shipping-help"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={"message": "need help with shipping the chair", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    data = resp.json()
    msg = data["assistant_message"].lower()
    assert data["delivery_lookup_required"] is True
    assert data["ticket"]["issue_type"] == "delivery"
    assert "order number" in msg and "checkout" in msg


def test_smart_start_answers_opening_questions_instead_of_the_issue_menu(client, monkeypatch):
    import warranty_intake as wi  # noqa: WPS433

    monkeypatch.setattr(
        wi,
        "extract_workflow_prefill",
        lambda **kwargs: {
            "answer_keys": ["delivery"],
            "model_name": "",
            "confidence": "high",
            "summary": "Delivery",
            "source": "llm",
        },
    )
    cases = (
        (
            "cust-open-glove",
            "Does the $275 White Glove Delivery include full assembly in my living room?",
            ("white glove", "$275", "ext. 2"),
            True,
        ),
        (
            "cust-open-bt",
            "How do I pair my chair with Bluetooth? My Bluetooth is set up on my ohone",
            ("bluetooth", "888-848-2630"),
            False,
        ),
        (
            "cust-open-fsa",
            "This purchse is FSA eligible. They need a receipt from. can you help",
            ("fsa", "ext. 2"),
            True,
        ),
        (
            "cust-open-hall",
            "again. havent bought anything yet. Want to make sure that the tight hallway I have is ok for delivery.",
            ("narrowest", "published doorway"),
            True,
        ),
        (
            "cust-open-hall-oasis",
            "Will the Osaki Oasis fit through a 32 inch hallway?",
            ("29", "assembled", "32"),
            True,
        ),
        (
            "cust-open-assemble",
            "How do you assemble a vera massage chair",
            ("otasupport.com",),
            True,
        ),
        (
            "cust-open-buy",
            "Looking for a 4d seat that will give me plenty room, 6ft 245",
            ("sales", "ext. 2"),
            True,
        ),
    )
    for session_id, message, needles, hide_menu in cases:
        resp = client.post(
            f"/api/v1/warranty/session/{session_id}/smart-start",
            json={"message": message, "domain": "osakiusa.com"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data.get("side_question") is True, message
        assert data["ticket"]["issue_type"] in ("", None)
        lower = data["assistant_message"].lower()
        for needle in needles:
            assert needle in lower, (message, needle)
        if hide_menu:
            assert data.get("hide_workflow_options") is True, message
            assert "which area do you need help with" not in lower, message
            node = (data.get("ticket") or {}).get("current_node") or {}
            assert node.get("node_id") != "issue_type", message
        else:
            assert "setup" in lower or "bluetooth" in lower


def test_white_glove_after_delivery_tap_is_not_hawaii_policy(client):
    session_id = "cust-wg-after-delivery"
    _register_model(client, session_id, model="Titan eCabin 3D")
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "titanchair.com"},
    )
    assert start.status_code == 200, start.text
    ticket_id = start.json()["ticket"]["ticket_id"]
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={
            "answer": (
                "Hi, I’m planning to purchase the Titan eCabin 3D massage chair.\n\n"
                "I live on the second floor with no elevator, and the staircase has a turn in the middle.\n\n"
                "Does the $275 White Glove Delivery include carrying the chair up the stairs, "
                "navigating the turn, unpacking, and installation?\n\n"
                "Are there any additional stair-carrying fees?"
            )
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    lower = (data.get("assistant_message") or "").lower()
    assert data.get("side_question") is True
    assert "white glove" in lower
    assert "$275" in data["assistant_message"]
    assert "hawaii" not in lower
    assert "guam" not in lower
    assert "you pay the freight" not in lower


def test_sales_representative_handoff_uses_sales_extension(client):
    session_id = "cust-sales-human"
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/smart-start",
        json={
            "message": "Could you please connect me with a sales representative?",
            "domain": "osakiusa.com",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    # A bare opening request for a person gets the phone numbers, not a queued case.
    assert not data.get("handoff", {}).get("requested")
    message = data["assistant_message"]
    assert "has not opened a warranty case or queued a callback" in message
    sales_line = next(line for line in message.splitlines() if line.startswith("**Sales"))
    assert sales_line.endswith("ext. 2")


def _start_defect_air_feet(client, session_id: str, model: str = "3D LTX") -> str:
    _register_model(client, session_id, model=model)
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    assert resp.status_code == 200
    ticket_id = resp.json()["ticket"]["ticket_id"]
    for answer in ("air", "feet_calves", "never_worked"):
        resp = client.post(
            f"/api/v1/warranty/{ticket_id}/answer",
            json={"answer": answer},
        )
        assert resp.status_code == 200, resp.text
    return ticket_id


def test_midflow_does_not_hijack_workflow_answer_keys(client):
    session_id = "cust-api-gate-no-hijack"
    _register_model(client, session_id, model="3D LTX")
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = resp.json()["ticket"]["ticket_id"]

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "air"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("side_question") is not True
    assert data["ticket"]["current_node"]["node_id"] == "defect_air_location"


def test_error_code_gate_intercepts_before_terminal(client):
    session_id = "cust-api-gate-intercept"
    ticket_id = _start_defect_air_feet(client, session_id)

    data = client.get(f"/api/v1/warranty/session/{session_id}").json()
    node = data["ticket"]["current_node"]
    assert node["node_id"] == "defect_error_code_visible_q"
    assert node["is_terminal"] is False
    assert "error code" in (data.get("assistant_message") or node["prompt"]).lower()


def test_error_code_gate_accepts_typed_c6(client):
    session_id = "cust-api-gate-type-c6"
    ticket_id = _start_defect_air_feet(client, session_id)

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "C6"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ticket"]["current_node"]["node_id"] == "defect_air_pump_terminal"
    assert data["ticket"]["current_node"]["is_terminal"] is True
    assert data.get("nlp_interpreted") is True
    assert "C6" in (data.get("assistant_message") or "")


def test_error_code_gate_midflow_side_question(client):
    session_id = "cust-api-gate-midflow"
    _register_model(client, session_id, model="3D LTX")
    resp = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = resp.json()["ticket"]["ticket_id"]

    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "My display shows error code C6"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("side_question") is True
    assert "C6" in data["assistant_message"]
    assert data["ticket"]["current_node"]["node_id"] == "defect_problem_type"


def test_heat_too_hot_label_is_not_swallowed_by_safety_handoff(client):
    session_id = "cust-api-heat-label"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    client.post(f"/api/v1/warranty/{ticket_id}/answer", json={"answer": "heat"})
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "Heat feels too hot or uneven"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    node = data["ticket"]["current_node"]
    assert node["node_id"] == "defect_heating_too_hot_terminal"
    assert "human_support_requested" not in (data["ticket"].get("collected") or {})
    assert "stop using" in (data.get("assistant_message") or "").lower() or "too hot" in (
        data.get("assistant_message") or ""
    ).lower()


def test_phone_question_at_delivery_intent_stays_on_the_menu(client):
    session_id = "cust-api-phone-q"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "delivery", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "what is your phone number?"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ticket"]["current_node"]["node_id"] == "delivery_intent_q"
    assert "888-848-2630" in (data.get("assistant_message") or "")
    assert "don't have a specific answer" not in (data.get("assistant_message") or "")


def test_instruction_option_label_advances(client):
    session_id = "cust-api-recline-label"
    _register_model(client, session_id)
    start = client.post(
        f"/api/v1/warranty/session/{session_id}/quick-start",
        json={"issue_type": "defect", "domain": "osaki.com"},
    )
    ticket_id = start.json()["ticket"]["ticket_id"]
    client.post(f"/api/v1/warranty/{ticket_id}/answer", json={"answer": "power"})
    client.post(f"/api/v1/warranty/{ticket_id}/answer", json={"answer": "remote_on"})
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "recline_not_working"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ticket"]["current_node"]["node_id"] == "defect_power_recline_move_q"
    resp = client.post(
        f"/api/v1/warranty/{ticket_id}/answer",
        json={"answer": "Yes, it moves back to its default position when powered off"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ticket"]["current_node"]["node_id"] == "defect_power_actuator_terminal"

# Privacy deploy gate lives in tests/test_warranty_privacy_smoke.py
