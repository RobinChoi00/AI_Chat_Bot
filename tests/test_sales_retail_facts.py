"""Owner-confirmed retail facts: Costco value models, no Costco price match, no PayPal."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import pytest  # noqa: E402

from sales_agent import respond  # noqa: E402


@pytest.mark.parametrize(
    "message",
    [
        "Do you do costco price match. Looking at Osaki AI Vera 4 D+ @ $2,999?",
        "in costco i see 4999 but here is different",
        "I'm looking at the 3D pro quest but I see Costco is selling is for 1299. You're selling it for triple that. Why?",
    ],
)
def test_costco_price_questions_get_the_value_model_and_no_price_match_facts(message):
    reply = respond(message, domain="osakiusa.com")
    assert "budget-friendly" in reply.reply
    assert "don't price match" in reply.reply
    assert "costco" not in reply.reply.lower()
    assert "policy.costco_price" in reply.tools_used
    assert not reply.handoff


def test_other_retailer_price_match_still_goes_to_a_specialist():
    reply = respond("Will you do a price match with Amazon?", domain="osakiusa.com")
    assert "warehouse-club" not in reply.reply
    assert "specialist reviews" in reply.reply


@pytest.mark.parametrize("message", ["Why don't you accept PayPal?", "Can I pay with PayPal?"])
def test_paypal_is_not_accepted(message):
    reply = respond(message, domain="osakiusa.com")
    assert "don't accept PayPal" in reply.reply
    assert "Affirm" in reply.reply


def test_finding_a_showroom_is_a_showroom_question_not_a_source_question():
    reply = respond("Where can I find a showroom with a Kairos in Los Angeles area?", domain="osakiusa.com")
    assert "policy.showroom" in reply.tools_used
    assert "catalog.source" not in reply.tools_used


def test_ai_fact_sheet_carries_the_retail_facts():
    from sales_ai_answer import _store_facts  # noqa: PLC0415

    facts = _store_facts("osakiusa.com")
    assert "don't price match" in facts and "Costco listings" in facts
    assert "back-in-stock alerts" in facts
    assert "don't accept PayPal" in facts


@pytest.mark.parametrize(
    "message",
    [
        "The item I want is out of stock. Can I get a raincheck or notification when it's available for purchaswe",
        "hi can you email me when this massage chair becomes available",
        "Is there a waitlist for the Kairos?",
        "Is the Osaki Bliss VL in stock? Can you notify me when it's back?",
    ],
)
def test_restock_alert_requests_are_told_there_are_none(message):
    reply = respond(message, domain="osakiusa.com")
    assert "don't offer back-in-stock alerts" in reply.reply
    assert not reply.handoff


def test_plain_stock_question_does_not_mention_alerts():
    reply = respond("Is the Maestro 4D in stock?", domain="osakiusa.com")
    assert "back-in-stock alerts" not in reply.reply
