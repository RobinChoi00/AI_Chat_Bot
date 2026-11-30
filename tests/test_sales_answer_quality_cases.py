"""Production questions that got a generic menu, a policy dump, or the wrong chair."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import sales_agent as agent  # noqa: E402
from config import SUPPORT_BUSINESS_HOURS  # noqa: E402
from sales_agent import respond  # noqa: E402
from sales_catalog import roman_generation  # noqa: E402
from sales_compare import lookup_shop_models  # noqa: E402
from sales_constraints import extract_constraints  # noqa: E402
from sales_intent import INTENT_COMPARE, INTENT_DISCOUNT, classify  # noqa: E402
from sales_policy import TOPIC_LIMITS, TOPIC_SHIPPING, TOPIC_TRADE_IN, _limits_kind, detect_topic, policy_answer  # noqa: E402
from sales_tidio_buttons import resolve_button_choice  # noqa: E402
from warranty_intake_context import intake_aware_step_summary  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("SALES_INTENT_LLM", "0")
    monkeypatch.setattr(agent, "fetch_live_stock", lambda *a, **k: None)


def _chat(*messages, prefs=None):
    data = dict(prefs or {})
    reply = None
    for message in messages:
        reply = respond(message, prefs=data)
        data.update(reply.prefs_patch or {})
    return reply


def test_price_match_question_gets_a_short_answer_not_a_policy_dump():
    reply = respond("Do you guys match the price?")
    assert reply.intent == INTENT_DISCOUNT
    assert "price match" in reply.reply.lower()
    assert "listing link" in reply.reply.lower()
    assert "guam" not in reply.reply.lower()
    assert [q.payload for q in reply.quick_replies][-1] == "human:confirm"


def test_seen_price_for_the_focused_chair_is_a_price_review_request():
    reply = _chat("I am showing $2799", prefs={"pending_primary": "Titan Pro Cura 4D"})
    assert reply.intent == INTENT_DISCOUNT
    assert "$2,799" in reply.reply
    assert "Titan Pro Cura 4D" in reply.reply


def test_other_retailer_price_explains_listings_can_be_a_different_model():
    reply = _chat("On bed bag beyond is only $3075", prefs={"pending_primary": "Osaki Virtus Duo 4D"})
    assert reply.intent == INTENT_DISCOUNT
    assert "different chair model" in reply.reply


def test_discount_code_question_mentions_financing_without_shipping_dump():
    reply = respond("Do you offer discount codes?")
    assert "affirm" in reply.reply.lower()
    assert "guam" not in reply.reply.lower()
    assert "2 weeks" not in reply.reply


@pytest.mark.parametrize(("message", "needle"), [
    ("warranty on proquest 3d", "three (3) years"),
    ("how to register the product for warranty. I just bought it yesterday and set it up today", "proof of purchase"),
    ("I like to know all the details and most importantly the access to a technician. If it breaks down, "
     "I'm in the remote area called Moncks Corner, South Carolina.", "technical support"),
])
def test_prepurchase_warranty_questions_get_published_terms(message, needle):
    assert needle in respond(message).reply


def test_deciding_between_two_chairs_is_a_comparison():
    message = "I'm deciding between the titan ignite sync and the monarch. which is the better chair"
    assert classify(message).label == INTENT_COMPARE


def test_condition_question_about_a_named_chair_lists_specs_without_health_claims():
    reply = respond("Hi I am interested in the Kairos Duo.  For a person that has arthritis in the back, "
                    "what would be the feature that would make the most difference")
    assert reply.intent != INTENT_COMPARE
    assert "doctor" in reply.reply
    assert "Kairos Duo" in reply.reply
    assert "user height" not in reply.reply


@pytest.mark.parametrize(("message", "kind"), [
    ("Where is it made?", "origin"),
    ("how much electricity use for one hour?", "power_use"),
    ("Do i need to oil the chair or any other maintenance above cleaning", "maintenance"),
    ("Is this Family Inada's chair?", "maker"),
    ("do you offer practitioner pricing or medical practice pricing", "commercial"),
])
def test_unpublished_company_facts_get_an_honest_limits_answer(message, kind):
    assert detect_topic(message) == TOPIC_LIMITS
    assert _limits_kind(message) == kind


def test_made_in_japan_in_a_listing_title_is_not_an_origin_question():
    assert detect_topic("price of the JP-Nexus 4D Made in Japan") is None


def test_origin_question_does_not_ask_to_confirm_a_model_first():
    reply = _chat("The Orion duo 3d 4d", "Where is it made?")
    assert "country-of-origin" in reply.reply
    assert "did you mean" not in reply.reply.lower()


def test_trade_program_question_gets_the_trade_in_answer():
    message = ("I currently have Osaki Ai Vivo (DUO) 4D+2D massage chair since last year summer and I was "
               "wondering that if you have any promotion trade program")
    assert detect_topic(message) == TOPIC_TRADE_IN


@pytest.mark.parametrize(("message", "needle"), [
    ("What are the seat depth and seat height of the bravo duo flex?", "Seat depth / seat height"),
    ("is the pro vivant 5d footrest open or closed. all the pictures show it is open toe", "Footrest (open or closed toe)"),
    ("Do the arms come off to fit through door on the vibe 4 d", "Removable arms"),
])
def test_unpublished_attributes_for_a_named_chair_say_what_is_not_published(message, needle):
    assert needle in respond(message).reply


def test_material_question_without_a_model_is_answered():
    reply = respond("Are the chairs made with leather")
    assert "Upholstery material" in reply.reply


def test_cover_question_lists_store_covers_and_does_not_promise_fit():
    reply = respond("I want to buy cover for my Osaki 4d optim. Should I pick standard cover or titan cover?")
    assert "Massage Chair Cover" in reply.reply
    assert "can't confirm" in reply.reply
    assert reply.intent != INTENT_COMPARE


def test_height_question_is_answered_once_the_model_is_named():
    reply = _chat("What height can this chair accommodate", "Is champ 2")
    assert "Champ II" in reply.reply
    assert "standard-line chair" in reply.reply


def test_numbered_generation_resolves_to_the_listed_generation():
    assert roman_generation("champ 2") == "champ II"
    assert roman_generation("I need 2 chairs") == "I need 2 chairs"
    assert [p.display_name for p in lookup_shop_models("champ 2").matches] == ["Osaki OS-3D Champ II"]


def test_mechanism_word_missing_from_the_title_still_finds_the_chair():
    assert [p.display_name for p in lookup_shop_models("3d monarch Le").matches] == ["Osaki Ai Monarch LE Massage Chair"]
    assert not lookup_shop_models("4d monarch le").matches


@pytest.mark.parametrize("message", ["Help on existing order", "Who can I call about my order placed last night?"])
def test_existing_order_help_gives_the_sales_line(message):
    reply = respond(message)
    assert "ext. 2" in reply.reply
    assert "already placed" in reply.reply
    assert reply.handoff is True


def test_new_order_question_is_not_existing_order_help():
    reply = respond("Can I talk to someone before I place my order?")
    assert "already placed" not in reply.reply


@pytest.mark.parametrize("message", ["my chair arrived damaged", "Who do I call about my order? It arrived damaged"])
def test_damaged_arrival_goes_to_warranty_not_order_help(message):
    reply = respond(message)
    assert reply.intent == "warranty_redirect"
    assert "already placed" not in reply.reply


def test_contact_question_returns_sales_and_warranty_contacts():
    reply = respond("Hi, What is your email address")
    assert "service@osakititan.com" in reply.reply
    assert "ext. 2" in reply.reply and "ext. 3" in reply.reply


def test_storefront_identity_question():
    known = respond("Is www.osakimassagechair.com the same company?")
    assert known.reply.startswith("Yes")
    unknown = respond("Is cheapchairs.com the same company?")
    assert "can't verify" in unknown.reply


def test_cart_showing_fewer_colors_is_acknowledged():
    reply = respond("when I add this to card , it shows only Black and Brown color",
                    prefs={"pending_primary": "AmaMedic Q7", "last_shopper_question": "I want AmaMedic Q7 in Taupe color"})
    assert "Taupe** isn't available to order" in reply.reply


def test_restock_date_question_says_there_is_no_published_date():
    reply = respond("can you check a restock date for me?", prefs={"pending_primary": "AmaMedic Q7"})
    assert "restock date" in reply.reply


def test_bare_weight_at_the_height_step_is_kept():
    reply = respond("225", prefs={"awaiting_recommend": True, "recommend_prefs": {}})
    assert "225 lb" in reply.reply
    assert "user height" in reply.reply


def test_two_buttons_on_a_single_choice_step_take_the_first():
    buttons = [{"label": "Neck & shoulders", "payload": "recommend:goal:neck"},
               {"label": "Lower back", "payload": "recommend:goal:lower_back"},
               {"label": "Foot & calf", "payload": "recommend:goal:foot"},
               {"label": "Full-body relax", "payload": "recommend:goal:full_body"}]
    assert resolve_button_choice("1 and 4", buttons) == "recommend:goal:neck"


def test_household_heights_and_unitless_weight_are_answered():
    message = ("Hi.   I have a question about XL chairs.  I'm 5'11 285.   Can the chair also be used for my wife "
               "who is smaller.   She's 5'9 and 165.")
    assert extract_constraints(message)["weight_lb"] == "285"
    reply = respond(message)
    assert "Both users" in reply.reply
    assert "285 lb" in reply.reply


@pytest.mark.parametrize(("message", "lead"), [
    ("is shipping include?", "Shipping cost depends on the model"),
    ("What is the shipping estimate to zip code 37617", "I can't calculate a delivery date"),
    ("Ill.be outnof town, can we delay shipping a week", "I can't hold or reschedule a shipment"),
])
def test_specific_shipping_questions_lead_with_the_answer(message, lead):
    answer = policy_answer(TOPIC_SHIPPING, "osakiusa.com", message=message)
    assert answer.startswith(lead)
    assert "up to 2 weeks" in answer


def test_unanswerable_question_does_not_say_it_did_not_catch_it():
    prefs = {"pending_primary": "Osaki Vibe 4D"}
    asked = agent._unclear_reply(prefs, message="Does it come with a free pillow?").reply
    assert "published answer" in asked and "didn't catch" not in asked
    assert "didn't catch" in agent._unclear_reply(prefs, message="hmm ok").reply


def test_human_handoff_gives_phone_hours():
    reply = respond("I want to talk to a human")
    assert SUPPORT_BUSINESS_HOURS in reply.reply
    assert "has not yet confirmed" in reply.reply


def test_step_summary_does_not_echo_a_category_label():
    def ticket(summary):
        return SimpleNamespace(model_name="OS-4000T", get_collected=lambda: {"intake_summary": summary})

    assert "You mentioned" not in intake_aware_step_summary(ticket=ticket("Footrest issue."), turns=[1], summary="Note.")
    echoed = intake_aware_step_summary(ticket=ticket("Footrest air not inflating."), turns=[1], summary="Note.")
    assert "**Footrest air not inflating**. Note." in echoed
