"""Shoppers who land in the warranty chat are offered the storefront Sales chat."""
import uuid

import pytest

from tests.test_warranty_customer_api import client  # noqa: F401
from warranty_scope import should_offer_sales_chat


def _start(client, message: str) -> dict:  # noqa: F811
    sid = "offer-" + uuid.uuid4().hex[:8]
    response = client.post(
        f"/api/v1/warranty/session/{sid}/smart-start",
        json={"message": message, "domain": "osakiusa.com"},
    )
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    "message",
    [
        "Looking for the best chair to buy",
        "Do you price match?",
        "Where can I find a showroom with a Kairos in Los Angeles area?",
        "in costco i see 4999 but here is different",
        "Does this chair have wheels on the bottom?",
        "Why don't you accept PayPal?",
        "Sales",
    ],
)
def test_shopping_question_reply_offers_sales_chat(client, message):  # noqa: F811
    payload = _start(client, message)
    assert "sales" in payload["assistant_message"].lower()
    assert payload.get("sales_chat_offer") is True


@pytest.mark.parametrize(
    "message",
    [
        "Representative",
        "I want to cancel my order",
        "WHEN WILL MY CHAIR BE DELIVERED?",
        "My chair stopped working and the remote screen is blank",
        "4D Orion Duo PDF manual",
    ],
)
def test_owner_and_support_requests_get_no_sales_chat_offer(client, message):  # noqa: F811
    assert not _start(client, message).get("sales_chat_offer")


def test_offer_needs_a_reply_that_points_to_sales():
    assert not should_offer_sales_chat("Do you price match?", "")
    assert not should_offer_sales_chat("Do you price match?", "Here is the published policy.")
    assert should_offer_sales_chat("Do you price match?", "Please call **sales** at the number below.")
    assert not should_offer_sales_chat("I want to cancel my order", "Payment is handled by **Sales**.")


def test_sales_chat_journey_stage_is_recorded(client):  # noqa: F811
    from customer_journey import STAGES

    assert "sales_chat" in STAGES
