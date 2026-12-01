"""Grounded Sales answers: gating, facts, validation and draft fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import sales_agent as agent  # noqa: E402
import sales_ai_answer as ai  # noqa: E402
from sales_agent import SalesReply, respond  # noqa: E402
from sales_spec_index import lookup_fit_spec, spec_details_for_model  # noqa: E402


class _FakeClient:
    """Chat Completions stand-in that returns one JSON decision per call."""

    def __init__(self, decision=None, error: Exception | None = None):
        self.decision = decision
        self.error = error
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        content = json.dumps(self.decision)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], model=kwargs["model"])


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("SALES_INTENT_LLM", "0")
    monkeypatch.setenv("SALES_AI_ANSWERS", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent, "fetch_live_stock", lambda *a, **k: None)


def _use_client(monkeypatch, client: _FakeClient) -> _FakeClient:
    monkeypatch.setattr(ai, "_openai_client", lambda: client)
    return client


def _user_prompt(client: _FakeClient) -> str:
    return client.calls[-1]["messages"][1]["content"]


KAIROS_QUESTION = "Does the Kairos have arm massage and a memory function?"


# ---------------------------------------------------------------------------
# Spec sheet details
# ---------------------------------------------------------------------------


def test_spec_details_are_customer_facing_only():
    details = dict(spec_details_for_model("Osaki 5D+4D Kairos Duo"))
    assert details["Air cells: arms and hands"] == "8"
    assert details["Memory function"] == "Yes"
    assert details["Seat width"] == "20.5 in"
    assert details["Maximum user weight"] == "280 lb"
    assert details["Roller balls"] == "4/4"
    raw = (APP_DIR.parent / "data" / "sales" / "spec_index.json").read_text(encoding="utf-8").lower()
    for internal in ("manufacturer", "design rep", "coder rep", "video rep", "update (yyyymm)", "easepal", "irest"):
        assert internal not in raw


@pytest.mark.parametrize(
    ("title", "sheet_name"),
    [
        ("Osaki Somnus 4D Duoflex Ai", "Osaki Platinum Somnus Duo Flex Ai"),
        ("Osaki 4D Emperor II", "Osaki Emperor II"),
        ("Titan Pro-3D Prestige LE", "Titan Prestige LE"),
        ("Osaki Atlas XL", "Osaki 4D Atlas XL"),
        ("AmaMedic Haven 4D", "Amamedic Pro 4D Haven"),
        ("Osaki OS-3D Champ II", "Osaki 3D Champ 2"),
        ("Osaki OS-Pro Maestro LE", "Osaki Pro Maestro LE"),
    ],
)
def test_shop_titles_match_their_own_spec_row(title, sheet_name):
    assert lookup_fit_spec(title).name == sheet_name


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


FACTS = (
    "### Osaki 5D+4D Kairos Duo\n"
    "- Product page: https://osakiusa.com/products/osaki-kairos-duo-massage-chair\n"
    "- Catalog price: $5,999\n"
    "- Spec sheet: Air cells: arms and hands: 8; Memory function: Yes; Seat width: 20.5 in; Chair weight: 284 lb\n"
    "Sales: +1-888-848-2630 ext. 2, Mon-Fri, 9:30 AM - 6:30 PM CST.\n"
    "Delivery: curbside up to 2 weeks."
)


def _check(answer: str, *, customer: str = "Does the Kairos have arm airbags?", language: str = "en"):
    return ai.validate_answer(answer, allowed_text=f"{FACTS}\n{customer}", customer_text=customer, language=language)


def test_grounded_answer_passes_validation():
    answer = (
        "Yes. The **Osaki 5D+4D Kairos Duo** has 8 arm and hand air cells and a memory function. "
        "It's $5,999: https://osakiusa.com/products/osaki-kairos-duo-massage-chair"
    )
    assert _check(answer) is None


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The Kairos is on sale for $5,499 this week.", "unsupported_number:usd"),
        ("It has 10 arm air cells.", "unsupported_number:any"),
        ("The seat is 22 inches wide.", "unsupported_number:inch"),
        ("See https://osakiusa.com/products/kairos-sale for details.", "unknown_link"),
        ("I can give you a discount on the Kairos today.", "discount_offer"),
        ("We offer a military discount on every chair.", "discount_claim"),
        ("Use promo code SAVE on checkout.", "discount_code"),
        ("We can price match that listing.", "price_match"),
        ("Your chair will arrive by Friday.", "delivery_promise"),
        ("Delivery is guaranteed in 2 weeks.", "guarantee"),
        ("Affirm offers 0% APR on this chair.", "financing_terms"),
        ("I'll reserve one for you.", "stock_hold"),
        ("That would be covered under warranty, and we'll replace it.", "warranty_decision"),
        ("The heat relieves sciatica.", "medical_claim"),
        ("A specialist will call you within the hour.", "person_action"),
        ("The Kairos is built by Easepal.", "internal_name"),
        ("The Maestro is a cheaper option.", "unknown_model"),
        ("### Kairos\nYes, it has 8 arm and hand air cells.", "format"),
    ],
)
def test_ungrounded_or_promising_answers_are_rejected(answer, reason):
    assert _check(answer) == reason


def test_negated_policy_statements_are_allowed():
    answer = (
        "I can't approve a price match or promise a delivery date, and I won't quote a rate. "
        "These chairs aren't medical devices. Curbside delivery takes up to 2 weeks."
    )
    assert _check(answer) is None
    assert _check("That is line-level guidance rather than a per-model fit guarantee.") is None
    assert _check("Rather than a discount, I can match the price.") == "discount_offer"
    assert _check("Rather than wait, we guarantee it arrives in 2 weeks.") == "guarantee"


def test_customer_numbers_may_be_repeated():
    customer = "I'm 6'4\" and 280 lbs, does the Kairos fit me?"
    assert _check("At 280 lbs and 6'4\", please confirm fit with Sales at +1-888-848-2630 ext. 2.",
                  customer=customer) is None


@pytest.mark.parametrize(
    ("answer", "customer"),
    [
        ("You're seeing $1,199 in the ad, while the Kairos is listed at $5,999.", "the ad say $1,199"),
        ("I don't see A801 in our published catalog.", "A801 model"),
        ("If your entrance is 33 in, please confirm the doorway with Sales before ordering.", "my door is 33"),
        ("I can't confirm the $1499 deal; Sales can review the ad and promo code.", "a deal for 1499 with a code"),
    ],
)
def test_customer_words_and_prepositions_are_not_invented_numbers_or_codes(answer, customer):
    assert _check(answer, customer=customer) is None


def test_inches_from_catalog_table_cells_are_known():
    table = "Model | seat width | link\nOsaki Atlas XL | 23 in | https://osakiusa.com/products/osaki-atlas-xl"
    assert ai.validate_answer("The **Osaki Atlas XL** has a 23 in seat width.", allowed_text=table,
                              customer_text="widest seat?", language="en") is None
    assert ai.validate_answer("The **Osaki Atlas XL** has a 24 in seat width.", allowed_text=table,
                              customer_text="widest seat?", language="en") == "unsupported_number:inch"


def test_policy_wording_and_program_names_copied_from_facts_are_allowed():
    facts = (FACTS + "\nA **Return Merchandise Authorization (RMA)** has to be approved first.\n"
             "Auto program names: Total Relax, Chinese Massage, Relieve Muscle, Body Balance")
    answer = ("Returns need an RMA, which has to be approved first. "
              "Programs include Chinese Massage, Relieve Muscle and Body Balance.")
    assert ai.validate_answer(answer, allowed_text=facts, customer_text="returns?", language="en") is None
    assert ai.validate_answer("I can approve a replacement for you.", allowed_text=facts,
                              customer_text="returns?", language="en") == "warranty_decision"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("highpoint", "Osaki OS-Highpointe 4D"),
        ("achilees", "Osaki OS-4D Achilles"),
        ("karios", "Osaki 5D+4D Kairos Duo"),
        ("matter", None),
        ("ultimate", None),
        ("mastero", None),
        ("anamedic", None),
    ],
)
def test_one_typo_chair_names_join_the_facts_but_common_or_ambiguous_words_do_not(word, expected):
    product = ai._near_miss_product(f"what about the {word}")
    assert (product.display_name if product else None) == expected


def test_answer_language_must_match_the_customer():
    assert _check("네, 팔 에어셀이 8개 있습니다.", language="en") == "language"
    assert _check("Yes, it has 8 arm and hand air cells.", language="ko") == "language"
    assert _check("네, **Osaki 5D+4D Kairos Duo**는 팔 에어셀이 8개입니다.", language="ko") is None


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------


def _draft(**overrides) -> SalesReply:
    base = dict(reply="draft", intent="specs", flow_stage="menu")
    base.update(overrides)
    return SalesReply(**base)


@pytest.mark.parametrize(
    ("message", "draft", "prefs"),
    [
        ("ok", _draft(), {}),
        ("Does it have heat?", _draft(handoff=True, intent="human"), {}),
        ("My chair stopped heating, why?", _draft(intent="warranty_redirect"), {}),
        ("Does it have heat?", _draft(tools_used=["policy.medical_scope"]), {}),
        ("Does it have heat?", _draft(), {"awaiting_email_for_pick": True}),
        ("Does it have heat?", _draft(), {"sales_support_topic": "order_status"}),
        ("6'1 and 230", _draft(intent="recommend", flow_stage="ask_weight"), {}),
        ("Which is best for my back?", _draft(intent="recommend", products=[{"model": "x"}]), {}),
        ("Does it have heat?", _draft(flow_stage="lead"), {}),
    ],
)
def test_flows_forms_and_handoffs_keep_the_deterministic_reply(message, draft, prefs):
    assert ai.should_answer(message, draft, prefs) is False


def test_free_text_questions_are_eligible():
    assert ai.should_answer(KAIROS_QUESTION, _draft(), {}) is True
    assert ai.should_answer("How do I log back in to the Orion app?", _draft(intent="recommend", flow_stage="ask_height"), {}) is True
    assert ai.should_answer("Can you help me find a chair?", _draft(intent="unclear"), {}) is True


# ---------------------------------------------------------------------------
# Orchestration through respond()
# ---------------------------------------------------------------------------


def test_respond_sends_a_validated_answer_with_feedback_buttons(monkeypatch):
    answer = "Yes. The **Osaki 5D+4D Kairos Duo** has 8 arm and hand air cells, and its memory function is listed as Yes."
    client = _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": answer, "topic": "specs"}))
    reply = respond(KAIROS_QUESTION, prefs={})
    assert reply.reply == answer
    assert "ai.grounded_answer" in reply.tools_used
    payloads = [quick.payload for quick in reply.quick_replies]
    assert "feedback:up" in payloads and "feedback:down" in payloads
    assert reply.prefs_patch["pending_primary"] == "Osaki 5D+4D Kairos Duo"
    prompt = _user_prompt(client)
    assert "Air cells: arms and hands: 8" in prompt and "Memory function: Yes" in prompt
    assert "CUSTOMER MESSAGE" in prompt and KAIROS_QUESTION in prompt


def test_rejected_answer_falls_back_to_the_draft(monkeypatch):
    _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": "The Kairos is $4,999 today only.", "topic": "price"}))
    monkeypatch.setenv("SALES_AI_ANSWERS", "0")
    draft = respond(KAIROS_QUESTION, prefs={})
    monkeypatch.setenv("SALES_AI_ANSWERS", "1")
    reply = respond(KAIROS_QUESTION, prefs={})
    assert reply.reply == draft.reply
    assert "ai.rejected:unsupported_number:usd" in reply.tools_used


def test_model_errors_and_kept_drafts_send_the_draft(monkeypatch):
    _use_client(monkeypatch, _FakeClient(error=TimeoutError("slow")))
    reply = respond(KAIROS_QUESTION, prefs={})
    assert "ai.error:TimeoutError" in reply.tools_used
    assert "ai.grounded_answer" not in reply.tools_used

    _use_client(monkeypatch, _FakeClient({"use": "draft", "answer": "", "topic": "specs"}))
    reply = respond(KAIROS_QUESTION, prefs={})
    assert "ai.kept_draft" in reply.tools_used


def test_interview_prompt_is_replaced_and_cleared_when_the_question_was_not_a_recommendation(monkeypatch):
    question = "How do I log back in to the app on my new Orion?"
    answer = "That isn't in our published information. Sales can help at +1-888-848-2630 ext. 2, or tap Talk to a human."
    _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": answer, "topic": "other"}))
    monkeypatch.setattr(ai, "should_answer", lambda *a, **k: True)
    draft = SalesReply(reply="How tall are you?", intent="recommend", flow_stage="ask_height",
                       tools_used=["stage:ask_height"], prefs_patch={"awaiting_recommend": True})
    reply = ai.answer_with_facts(question, draft, {}, domain="osakiusa.com")
    assert reply.reply == answer
    assert reply.flow_stage == "menu" and "stage:ask_height" not in reply.tools_used
    assert reply.prefs_patch["awaiting_recommend"] is False
    assert [quick.payload for quick in reply.quick_replies][-1] == "human"


def test_buttons_and_warranty_reports_never_call_the_model(monkeypatch):
    client = _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": "x", "topic": "other"}))
    respond("", payload="recommend", prefs={})
    respond("My chair is broken and the rollers stopped working", prefs={})
    assert client.calls == []


def test_catalog_wide_questions_get_the_catalog_table(monkeypatch):
    client = _use_client(monkeypatch, _FakeClient({"use": "draft", "answer": "", "topic": "specs"}))
    respond("Which chairs have the highest maximum user weight?", prefs={})
    prompt = _user_prompt(client)
    assert "CATALOG TABLE" in prompt and "Osaki 5D+4D Kairos Duo" in prompt


def test_every_chair_named_in_an_either_or_question_gets_a_fact_sheet(monkeypatch):
    client = _use_client(monkeypatch, _FakeClient({"use": "draft", "answer": "", "topic": "compare"}))
    respond("which one is newer or recommended the Osaki OS-4000LE 3D or Titan Ignite Sync 3D+2D", prefs={})
    prompt = _user_prompt(client)
    assert "### Osaki 3D 4000LE" in prompt and "### Titan Ignite Sync 3D+2D" in prompt
    assert "[Policy: hsa_fsa]" in prompt and "Medpaid" in prompt


def test_recent_turns_reach_the_prompt_and_are_not_persisted(monkeypatch):
    client = _use_client(monkeypatch, _FakeClient({"use": "draft", "answer": "", "topic": "specs"}))
    prefs = {
        "_recent_turns": [
            {"role": "user", "content": "Tell me about the Kairos"},
            {"role": "assistant", "content": "The Kairos is a 4D chair."},
            {"role": "user", "content": "[button:feedback:up]"},
        ],
        "_page_product_handle": "osaki-kairos-duo-massage-chair",
    }
    reply = respond("Does it have heat on the calves?", prefs=prefs)
    prompt = _user_prompt(client)
    assert "Customer: Tell me about the Kairos" in prompt
    assert "(tapped a button: feedback:up)" in prompt
    assert "### Osaki 5D+4D Kairos Duo" in prompt
    assert not any(key.startswith("_") for key in (reply.prefs_patch or {}))


def test_the_product_page_chair_leads_the_facts_for_this_one_questions(monkeypatch):
    client = _use_client(monkeypatch, _FakeClient({"use": "draft", "answer": "", "topic": "specs"}))
    prefs = {
        "pending_primary": "Osaki 5D+4D Kairos Duo",
        "_page_product_handle": "osaki-atlas-xl",
        "_recent_turns": [{"role": "user", "content": "Does the Kairos Duo have arm massage?"}],
    }
    respond("what is the seat width on this one?", prefs=prefs)
    prompt = _user_prompt(client)
    assert "The customer is viewing the product page of Osaki Atlas XL." in prompt
    assert prompt.index("### Osaki Atlas XL") < prompt.index("### Osaki 5D+4D Kairos Duo")


def test_this_one_on_a_product_page_moves_the_focus_to_that_chair():
    prefs = {"pending_primary": "Osaki 5D+4D Kairos Duo", "_page_product_handle": "osaki-atlas-xl"}
    reply = respond("what is the seat width on this one?", prefs=dict(prefs))
    assert "Atlas XL" in reply.reply and "Kairos" not in reply.reply
    assert reply.prefs_patch["pending_primary"] == "Osaki Atlas XL"

    named = respond("what is the seat width of the Kairos Duo?", prefs=dict(prefs))
    assert "Kairos" in named.reply and "Atlas" not in named.reply
    assert (named.prefs_patch or {}).get("pending_primary") != "Osaki Atlas XL"


def test_korean_answers_keep_their_text_and_localize_buttons(monkeypatch):
    answer = "네, **Osaki 5D+4D Kairos Duo**는 팔·손 에어셀이 8개이고 메모리 기능이 있습니다."
    client = _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": answer, "topic": "specs"}))
    reply = respond("카이로스 팔 마사지 되나요? 메모리 기능도 있어요?", prefs={})
    assert reply.reply == answer
    assert "상담원 연결" in client.calls[-1]["messages"][0]["content"]
    assert "상담원 연결" in [quick.label for quick in reply.quick_replies]


def test_owner_problem_answer_can_point_to_the_warranty_team(monkeypatch):
    from config import WARRANTY_BUSINESS_HOURS, WARRANTY_PHONE
    from sales_followups import WARRANTY_EMAIL, WARRANTY_PORTAL

    answer = (f"For a chair you already own, our Warranty team can help: {WARRANTY_PHONE} "
              f"({WARRANTY_BUSINESS_HOURS}), {WARRANTY_EMAIL}, or {WARRANTY_PORTAL}")
    client = _use_client(monkeypatch, _FakeClient({"use": "answer", "answer": answer, "topic": "other"}))
    reply = respond("Do both speakers work on this chair? I just purchased it and only the right speaker comes on.",
                    prefs={})
    assert reply.reply == answer
    assert "Dual(...)" in _user_prompt(client)


def test_page_product_handle_from_tidio_url():
    from sales_tidio_router import _page_product_handle

    assert _page_product_handle("https://osakiusa.com/products/osaki-kairos-duo-massage-chair?variant=1") == \
        "osaki-kairos-duo-massage-chair"
    assert _page_product_handle("https://osakiusa.com/collections/all") == ""
