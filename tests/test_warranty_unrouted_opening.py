"""A first message no branch recognizes gets an answer, not a bare area menu."""
import uuid

import pytest

from tests.test_warranty_customer_api import client  # noqa: F401


def _start(client, message: str) -> dict:  # noqa: F811
    sid = "open-" + uuid.uuid4().hex[:8]
    response = client.post(
        f"/api/v1/warranty/session/{sid}/smart-start",
        json={"message": message, "domain": "osakiusa.com"},
    )
    assert response.status_code == 200
    return response.json()


def _node(payload: dict) -> str:
    return str(((payload.get("ticket") or {}).get("current_node") or {}).get("node_id") or "")


BARE_MENU = "Which area do you need help with: setup, delivery, or a chair malfunction?"


@pytest.mark.parametrize(
    "message",
    [
        "OP-Ai Xrest 4D+ vs OP-4D What are the differences?",
        "Osaki os-4000, when will the black be back in stock ?",
        "What is the seat depth and height for the bravo duo flex?",
        "Do you have to be lying down to get a massage",
    ],
)
def test_product_question_is_sent_to_sales_with_the_menu_still_available(client, message):  # noqa: F811
    payload = _start(client, message)
    assert payload["assistant_message"] != BARE_MENU
    assert "**Sales**" in payload["assistant_message"]
    assert payload.get("sales_chat_offer") is True
    assert _node(payload) == "issue_type"


def test_model_name_alone_is_acknowledged(client):  # noqa: F811
    payload = _start(client, "Titan TI Reflex 3D")
    assert payload["assistant_message"].startswith("Got it — **Titan TI Reflex 3D**")
    assert not payload.get("sales_chat_offer")


def test_greeting_offers_both_owner_help_and_sales(client):  # noqa: F811
    payload = _start(client, "Hello")
    assert payload["assistant_message"].startswith("Hi!")
    assert payload.get("sales_chat_offer") is True
    assert _node(payload) == "issue_type"


@pytest.mark.parametrize("message", ["Can you help me", "How do you tighten arm", "Head neck area"])
def test_owner_or_unclear_message_is_not_sent_to_sales(client, message):  # noqa: F811
    payload = _start(client, message)
    assert payload["assistant_message"] != BARE_MENU
    assert not payload.get("sales_chat_offer")


def test_track_package_opens_the_delivery_lookup(client):  # noqa: F811
    payload = _start(client, "Track package")
    assert "order number" in payload["assistant_message"]
    assert not payload.get("sales_chat_offer")


def test_clear_problem_still_enters_the_defect_flow(client):  # noqa: F811
    payload = _start(client, "My massage chair makes a loud noise")
    assert _node(payload).startswith("defect")
