"""
tests/test_sales_intent.py
==========================
Guardrails-first contract tests for the Sales AI intent classifier.

These tests are the *safety net*: if a warranty question or a cancel/refund
message ever gets classified as ``price`` or ``recommend`` again, the sales
AI could accidentally answer instead of handing off to the warranty team.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

from sales_intent import (  # noqa: E402
    HANDOFF_INTENTS,
    INTENT_CANCEL_REFUND,
    INTENT_COMPARE,
    INTENT_DISCOUNT,
    INTENT_ETA_SHIPPING,
    INTENT_GREETING,
    INTENT_HUMAN,
    INTENT_INTENSITY,
    INTENT_ORDER_STATUS,
    INTENT_PARTS_TECHNICIAN,
    INTENT_PREPURCHASE_POLICY,
    INTENT_PRICE,
    INTENT_RECOMMEND,
    INTENT_SPECS,
    INTENT_STOCK,
    INTENT_UNCLEAR,
    INTENT_WARRANTY_REDIRECT,
    classify,
    handoff_message,
)


# ---------------------------------------------------------------------------
# Guardrails — every message here MUST end up as a handoff.
# ---------------------------------------------------------------------------


def test_warranty_defect_language_redirects_to_warranty():
    for text in [
        "my chair won't power on",
        "footrest is stuck and airbag stopped inflating",
        "remote not working",
        "error code E1 on the display",
        "my chair is broken, please help",
        "installation help — the base wobbles",
        "delivered damaged yesterday",
        "보증 관련 질문이에요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_WARRANTY_REDIRECT, text
        assert intent.is_handoff, text


def test_cancel_and_refund_route_to_warranty_team():
    for text in [
        "I want to cancel my order",
        "please refund my purchase",
        "return my chair",
        "cancel my subscription",
        "can I switch my order?",
        "환불해주세요",
        "취소하고 싶어요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_CANCEL_REFUND, text
        assert intent.is_handoff, text


def test_parts_and_technician_route_to_warranty_team():
    for text in [
        "I need a replacement part for my footrest",
        "I need replacement parts for my chair",
        "can you send a technician to my house",
        "please dispatch a repair tech",
        "send someone to come fix it",
        "I need a spare part",
        "I need parts for my OS-Pro",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_PARTS_TECHNICIAN, text
        assert intent.is_handoff, text
        offer = (handoff_message(intent) or "").lower()
        assert "submit" in offer
        assert "warranty team" in offer


def test_discount_never_answered_directly():
    for text in [
        "any discount available?",
        "any discounts",
        "discounts?",
        "do you have a promo code",
        "can you do better on the price",
        "price match with amazon",
        "coupon code please",
        "할인 되나요",
        "Why is this chair $1000 more than on the Costco site",
        "why is this more expensive than Costco",
        "cheaper on Amazon",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_DISCOUNT, text
        assert intent.is_handoff, text


def test_eta_and_delivery_promise_route_to_human():
    """A specific calendar date or holiday promise is still a human question."""
    for text in [
        "when will it arrive",
        "can you guarantee it before Christmas",
        "lead time please",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_ETA_SHIPPING, text
        assert intent.is_handoff, text


def test_planning_questions_use_published_timing_and_existing_orders_do_not():
    planned = classify("wondering if i can get this chair by christmas?")
    assert planned.label == INTENT_PREPURCHASE_POLICY
    assert not planned.is_handoff
    owned = classify("Will I receive this order by Christmas?")
    assert owned.label == INTENT_ORDER_STATUS
    arrival = handoff_message(classify("when will it arrive"), customer_text="when will it arrive")
    assert "up to 2 weeks" in arrival
    assert "up to 3 weeks" in arrival
    assert "zip" not in arrival.lower()
    assert "ext. 2" in arrival


def test_shipping_policy_questions_are_answered_not_handed_off():
    """Published policy has an answer, so a shopper should get one."""
    for text in ["do you offer free shipping", "how much is shipping", "curbside?", "how long does shipping take"]:
        intent = classify(text)
        assert intent.label == INTENT_PREPURCHASE_POLICY, text
        assert not intent.is_handoff, text


def test_hawaii_alaska_are_quoted_freight_and_guam_is_not_served():
    from sales_policy import (
        TOPIC_REMOTE_SHIPPING,
        TOPIC_RESTRICTED_REGION,
        detect_topic,
    )

    assert detect_topic("can you ship to Hawaii") == TOPIC_REMOTE_SHIPPING
    assert detect_topic("do you deliver to Alaska") == TOPIC_REMOTE_SHIPPING
    assert detect_topic("shipping to Guam") == TOPIC_RESTRICTED_REGION
    for text in [
        "can you ship to Hawaii",
        "do you deliver to Alaska",
        "shipping to Guam",
    ]:
        assert classify(text).label == INTENT_PREPURCHASE_POLICY, text


def test_eta_and_order_status_handoff_to_sales_phone():
    from sales_intent import SalesIntent, handoff_message

    for label in (INTENT_ETA_SHIPPING, INTENT_ORDER_STATUS):
        msg = handoff_message(SalesIntent(label=label, confidence="high", handoff=True))
        assert msg
        assert "ext. 2" in msg
        assert "ext. 3" in msg
        assert "service@osakititan.com" not in msg.lower()
        assert "%" not in msg
        assert "business days" not in msg.lower()


def test_defect_handoffs_offer_warranty_submit_before_self_serve_contact():
    from sales_intent import (
        SalesIntent,
        handoff_message,
        warranty_self_serve_contact_message,
    )

    for label in (INTENT_WARRANTY_REDIRECT, INTENT_PARTS_TECHNICIAN):
        msg = handoff_message(SalesIntent(label=label, confidence="high", handoff=True))
        assert msg
        assert "submit" in msg.lower()
        assert "warranty team" in msg.lower()
        assert "does **not** approve" in msg.lower() or "does not approve" in msg.lower()
        assert "service@osakititan.com" not in msg.lower()
    contact = warranty_self_serve_contact_message()
    assert "service@osakititan.com" in contact.lower()
    assert "freshdesk.com" in contact.lower()
    assert "ext. 3" in contact


def test_cancel_handoff_connects_agent_not_warranty_email():
    from sales_intent import SalesIntent, handoff_message

    msg = handoff_message(
        SalesIntent(label=INTENT_CANCEL_REFUND, confidence="high", handoff=True)
    )
    assert msg
    assert "agent" in msg.lower()
    assert "service@osakititan.com" not in msg.lower()


def test_discount_handoff_does_not_explain_policy():
    from sales_intent import SalesIntent, handoff_message

    msg = handoff_message(
        SalesIntent(label=INTENT_DISCOUNT, confidence="high", handoff=True)
    )
    assert msg
    assert "email" in msg.lower()
    assert "%" not in msg
    assert "promo" not in msg.lower()
    assert "offer" not in msg.lower()
    assert "discount" not in msg.lower()  # don't talk about the policy topic


def test_human_request_is_recognized():
    for text in [
        "talk to a human",
        "connect me to a rep",
        "speak with sales",
        "call me please",
        "상담원 연결",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_HUMAN, text
        assert intent.is_handoff, text


def test_all_handoff_labels_produce_a_handoff_message():
    """Every guardrail intent must have a canned safe reply."""
    for label in HANDOFF_INTENTS:
        from sales_intent import SalesIntent

        intent = SalesIntent(label=label, confidence="high", handoff=True)
        assert handoff_message(intent), f"missing handoff copy for {label}"


# ---------------------------------------------------------------------------
# Priority: mixed messages fall to the *safer* intent.
# ---------------------------------------------------------------------------


def test_mixed_defect_plus_price_routes_to_warranty():
    """
    A message that includes both a warranty problem AND a price question
    must go to warranty — never answered as a price question.
    """
    intent = classify("my chair is broken and how much is the OS-Pro Maestro?")
    assert intent.label == INTENT_WARRANTY_REDIRECT
    assert intent.is_handoff


def test_mixed_cancel_plus_price_routes_to_cancel():
    intent = classify("I want to cancel my order but also how much is the Titan?")
    assert intent.label == INTENT_CANCEL_REFUND
    assert intent.is_handoff


# ---------------------------------------------------------------------------
# Happy-path sales sub-intents.
# ---------------------------------------------------------------------------


def test_price_intent():
    for text in [
        "how much is the Osaki OS-Pro Maestro LE",
        "price of the Titan Jupiter",
        "what's the cost of this chair",
        "what's the cheapest chair",
        "most expensive chair",
        "가격 알려주세요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_PRICE, text
        assert not intent.is_handoff


def test_stock_intent():
    for text in [
        "is the OS-Pro Maestro in stock",
        "do you have it available",
        "재고 있나요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_STOCK, text


def test_recommend_intent():
    for text in [
        "can you recommend a chair for a tall guy",
        "which chair should I buy",
        "best chair for back pain",
        "help me pick one",
        "best seller",
        "most popular",
        "for my office",
        "small apartment",
        "narrow hallway",
        "two chairs for a couple",
        "I am 6'2\" and 220 lb",
        "추천 부탁해요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_RECOMMEND, text


def test_budget_bands_still_recommend_not_price_gap():
    for text in ["under $5k", "under $7k", "around 6k", "budget 5000"]:
        assert classify(text).label == INTENT_RECOMMEND, text


def test_compare_intent():
    for text in [
        "compare OS-Pro Maestro vs Titan Jupiter",
        "which is better, Osaki or Titan",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_COMPARE, text


def test_specs_intent():
    for text in [
        "does it have zero gravity",
        "what's the weight capacity",
        "L-track or S-track?",
        "how much does it weigh",
        "how much does the Grande XL weigh",
        "does it recline",
        "max user weight",
        "bluetooth?",
        "features of this chair",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_SPECS, text


def test_intensity_intent():
    for text in [
        "is the massage strong enough",
        "how deep does it go",
        "massage intensity please",
        "세기가 얼마나 세나요",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_INTENSITY, text


def test_electrical_power_is_policy_not_intensity():
    from sales_intent import INTENT_PREPURCHASE_POLICY

    for text in [
        "I need to know if the chair supports 120 v and 240 V 50hz power",
        "I need to know power input",
        "what voltage outlet does it need",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_PREPURCHASE_POLICY, text


def test_auto_show_display_is_policy_not_recommend():
    from sales_intent import INTENT_PREPURCHASE_POLICY

    text = "Which listed product was displayed at the Charlotte Auto show this weekend?"
    assert classify(text).label == INTENT_PREPURCHASE_POLICY


def test_body_fit_hints_route_to_recommend_not_intensity():
    """Mixed body-fit + intensity language must go to recommend so the AI
    proposes an actual chair for the customer's body (regression: this
    used to be labelled intensity because ``strong`` matched first)."""
    for text in [
        "I'm 5'5\", 200 pounds and prefer strong massage",
        "I want strong hamstring and glute massage",
        "6'2 220 lb, back pain, need a firm massage",
        "my lower back hurts and I like deep massage",
        "petite wife with neck pain — which chair?",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_RECOMMEND, text


def test_defect_and_parts_share_warranty_submit_offer_copy():
    from sales_intent import SalesIntent

    a = handoff_message(
        SalesIntent(label=INTENT_WARRANTY_REDIRECT, confidence="high", handoff=True)
    )
    b = handoff_message(
        SalesIntent(label=INTENT_PARTS_TECHNICIAN, confidence="high", handoff=True)
    )
    assert a == b
    assert "submit" in (a or "").lower()
    assert "warranty team" in (a or "").lower()
    assert "service@osakititan.com" not in (a or "").lower()


def test_greeting_is_greeting():
    for text in ["hi", "hello!", "안녕하세요", "👍👍👍😱", "{{visitor_question}}"]:
        intent = classify(text)
        assert intent.label == INTENT_GREETING, text


def test_greeting_lists_sales_and_warranty_extensions():
    from sales_agent import respond

    reply = respond("hi", domain="osakiusa.com")
    assert "ext. 2" in reply.reply
    assert "ext. 3" in reply.reply


def test_empty_text_is_unclear():
    assert classify("").label == INTENT_UNCLEAR
    assert classify("   ").label == INTENT_UNCLEAR


def test_random_off_topic_is_unclear_not_answered():
    """A message we can't classify must NOT be answered — force the menu."""
    intent = classify("purple monkey dishwasher")
    assert intent.label == INTENT_UNCLEAR


def test_order_status_is_recognized():
    for text in [
        "where is my order",
        "tracking number for my chair",
        "FedEx delivery for my order",
        "tracking",
    ]:
        intent = classify(text)
        assert intent.label == INTENT_ORDER_STATUS, text
        assert intent.is_handoff, text


def test_tidio_short_triggers_are_classified():
    """Every short phrase we put in Tidio 'Visitor says' must resolve to a
    real intent — never fall through to unclear."""
    expected = {
        "hello": INTENT_GREETING,
        "hi": INTENT_GREETING,
        "hey": INTENT_GREETING,
        "hey there": INTENT_GREETING,
        "good morning": INTENT_GREETING,
        "good afternoon": INTENT_GREETING,
        "help": INTENT_GREETING,
        "price": INTENT_PRICE,
        "how much": INTENT_PRICE,
        "cost": INTENT_PRICE,
        "recommend": INTENT_RECOMMEND,
        "which chair": INTENT_RECOMMEND,
        "which model": INTENT_RECOMMEND,
        "best chair": INTENT_RECOMMEND,
        "budget": INTENT_RECOMMEND,
        "under 3000": INTENT_RECOMMEND,
        "under 6000": INTENT_RECOMMEND,
        "under $7k": INTENT_RECOMMEND,
        "under $ 7k": INTENT_RECOMMEND,
        "around 6k": INTENT_RECOMMEND,
        "tall": INTENT_RECOMMEND,
        "petite": INTENT_RECOMMEND,
        "back pain": INTENT_RECOMMEND,
        "neck pain": INTENT_RECOMMEND,
        "in stock": INTENT_STOCK,
        "available": INTENT_STOCK,
        "out of stock": INTENT_STOCK,
        "compare": INTENT_COMPARE,
        "vs": INTENT_COMPARE,
        "difference": INTENT_COMPARE,
        "specs": INTENT_SPECS,
        "features": INTENT_SPECS,
        "4D": INTENT_SPECS,
        "3D": INTENT_SPECS,
        "SL-Track": INTENT_SPECS,
        "zero gravity": INTENT_SPECS,
        "heating": INTENT_SPECS,
        "massage intensity": INTENT_INTENSITY,
        "discount": INTENT_DISCOUNT,
        "coupon": INTENT_DISCOUNT,
        "sale": INTENT_DISCOUNT,
        "deal": INTENT_DISCOUNT,
        "promo": INTENT_DISCOUNT,
        # Financing has a published answer (Affirm at checkout), so it is
        # answered rather than handed to a rep.
        "financing": INTENT_PREPURCHASE_POLICY,
        "shipping": INTENT_PREPURCHASE_POLICY,
        "delivery": INTENT_PREPURCHASE_POLICY,
        "arrive": INTENT_ETA_SHIPPING,
        "tracking": INTENT_ORDER_STATUS,
        "warranty": INTENT_WARRANTY_REDIRECT,
        "broken": INTENT_WARRANTY_REDIRECT,
        "not working": INTENT_WARRANTY_REDIRECT,
        "repair": INTENT_WARRANTY_REDIRECT,
        "need manual": INTENT_WARRANTY_REDIRECT,
        "how to connect osaki app to the chair": INTENT_WARRANTY_REDIRECT,
        "parts": INTENT_PARTS_TECHNICIAN,
        "replacement parts": INTENT_PARTS_TECHNICIAN,
        "technician": INTENT_PARTS_TECHNICIAN,
        "talk to a human": INTENT_HUMAN,
        "agent": INTENT_HUMAN,
        "representative": INTENT_HUMAN,
    }
    for phrase, label in expected.items():
        intent = classify(phrase)
        assert intent.label == label, f"{phrase!r} -> {intent.label}, want {label}"
