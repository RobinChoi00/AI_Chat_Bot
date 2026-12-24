"""Height and health answers that were unsafe in real customer chats (found 2026-12-23)."""
from __future__ import annotations

import pytest

import sales_agent
import sales_ai_answer
from sales_agent import SalesReply, respond
from sales_constraints import extract_constraints, height_measurements
from sales_language import is_medical_scope_question


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)
    monkeypatch.setattr(sales_agent, 'fetch_stock_many', lambda *a, **k: {})


def _chat(*turns):
    data, reply = {}, None
    for turn in turns:
        message, payload = turn if isinstance(turn, tuple) else (turn, None)
        reply = respond(message, payload=payload, prefs=data)
        data.update(reply.prefs_patch or {})
    return reply, data


# --- Reading the height --------------------------------------------------------

@pytest.mark.parametrize(('text', 'inches'), [
    ('I am 4"11" . what models would work for me', [59]),
    ("WHICH PRODUCT WOULD FIT A 6''6 TALL PERSON?", [78]),
    ('I’m 5;7', [67]),
    ('4”10-5”4', [58, 64]),
    ('the height is 5ft. 3 inches 180 lbs', [63]),
    ('I am 4.9 feet and my husband 6 feet', [57, 72]),
    ('I am petite, just under 5ft tall', [59]),
    ('small fit for woman under 5ft', [59]),
    ('I am only 5ft tall', [60]),
    ("one user under 5'4, one above 6'2", [63, 75]),
    ("Under 5’4", [63]),
    ("nobody here is taller than that, I am not over 6'2", [74]),
    ('looking for a chair that fits someone who is 4\'9" in height', [57]),
    ('a chair that will fit up to 6\'4" and up to 350 pounds', [76]),
])
def test_heights_as_customers_type_them(text, inches):
    assert [value for *_, value in height_measurements(text)] == inches


@pytest.mark.parametrize('text', [
    'shows the doorway dimension of 33.5". Does it come assembled?',
    'My doorway is 6.5 feet tall',
    'the box is 5 ft tall and 300 lbs',
    'the best offer so far is 4.5 k with free delivery',
    'trade in My Osaki Premium 4.0 for a new one',
    'a 6 4D chairs order',
])
def test_other_numbers_are_not_a_body_height(text):
    assert 'height_in' not in extract_constraints(text)


# --- Weight beside a height, and "up to 6'4" is not a budget ----------------------

@pytest.mark.parametrize(('text', 'pounds'), [
    ('Seeking a massage chair to accommodate height to 6\'4" and up to 350 pounds', '350'),
    ('We need a massage chair that will fit up to 6\'4" and up to 350 pounds. Other than the Grande XL?', '350'),
    ('Is the massage chair is good for 5 foot & 110 lbs. user?', '110'),
    ('Which chair for 6 foot 5 inches tall man 165 lb', '165'),
    ('chair best for male 5\'5" 165lbs and female 5\'2" 90lbs', '165'),
    ('a chair for someone up to 320 lbs', '320'),
])
def test_a_weight_beside_a_height_is_read(text, pounds):
    limits = extract_constraints(text)
    assert limits['weight_lb'] == pounds
    assert 'budget_max_usd' not in limits


@pytest.mark.parametrize('text', [
    'the box is 5 ft tall and 300 lbs',
    'does the Hamilton hold up to 350 pounds',
    'shipping weight up to 350 pounds',
])
def test_other_weights_are_still_not_the_shopper(text):
    assert 'weight_lb' not in extract_constraints(text)


@pytest.mark.parametrize(('text', 'budget'), [
    ('up to $3,000', '3000'), ('under 2k', '2000'), ("under 4000 for a 6'2 man", '4000'), ('my budget is 5000', '5000'),
])
def test_real_budgets_are_still_read(text, budget):
    assert extract_constraints(text)['budget_max_usd'] == budget


def test_two_people_in_one_message_are_both_kept():
    limits = extract_constraints('chair best for male 5\'5" 165lbs and female 5\'2" 90lbs')
    assert limits['user_heights_in'] == '{"female":62,"male":65}'
    assert limits['user_weights_lb'] == '{"female":90.0,"male":165.0}'


def test_picks_for_a_height_and_weight_limit_all_clear_the_weight():
    from sales_catalog import resolve_product
    from sales_spec_index import lookup_fit_spec
    reply, data = _chat('Seeking a massage chair to accommodate height to 6\'4" and up to 350 pounds', 'feet')
    assert data['recommend_prefs']['weight_lb'] == '350'
    assert reply.products
    for product in reply.products:
        assert lookup_fit_spec(resolve_product(product['model']).display_name).max_user_lb >= 350


# --- A height outside the published range ---------------------------------------

@pytest.mark.parametrize('text', [
    "my wife is 4'10, will the Hamilton LE fit her",
    'will the AmaMedic Ai Revive 4D be a good fit for my wife that is 4\' 10" tall',
    'I am 5\'7" but my wife is 4\'10". Will the Emperor II work for her?',
    'can a person with 4\'11" height use this effectively?',
])
def test_a_height_below_the_range_is_said_plainly(text):
    reply, _ = _chat(text)
    assert "is below the 5'0\"–6'2\" design range" in reply.reply
    assert 'catalog.height_outside_range' in reply.tools_used


def test_a_user_above_the_standard_maximum_is_not_called_within_range():
    reply, _ = _chat(('', 'recommend'), "one user under 5'4, one above 6'2")
    assert 'XL line' in reply.reply and 'are within' not in reply.reply


def test_a_typed_under_five_four_is_petite_not_a_five_dollar_budget():
    _, data = _chat(('', 'recommend'), 'Under 5’4')
    assert data['recommend_prefs']['height'].startswith('Petite')
    assert not data['recommend_prefs'].get('budget_max_usd')


def test_a_height_in_range_is_answered_for_the_named_chair():
    reply, data = _chat("I want to know osaki ai vera 4d+ massage chair is suitable for 5' tall person")
    assert 'is within' in reply.reply and 'VERA' in reply.reply
    assert 'VERA' in data['pending_primary']


def test_weight_in_the_same_question_is_checked_too():
    reply, _ = _chat("AI 3D Envy for a 5'2 130 lb woman, will it work?")
    assert 'is within' in reply.reply and 'maximum user weight' in reply.reply


def test_the_model_named_next_gets_every_height_asked_about():
    reply, _ = _chat("will this chair fit me 6'1 and my wife 4'10?", 'Osaki OS-3D Hamilton LE')
    assert "6'1\" is within" in reply.reply and "4'10\" is below" in reply.reply


@pytest.mark.parametrize('typed', ["4'11", '4.11', '4 11'])
def test_a_short_height_typed_in_the_interview_is_flagged_on_the_picks(typed):
    reply, _ = _chat(('', 'recommend'), typed, 'back')
    assert reply.products and "4'11\" is below" in reply.reply


def test_a_budget_question_with_a_height_is_a_search_not_a_price_lookup():
    reply, data = _chat('I am 4"11" . what models in the under 2K price range would work for me.')
    assert reply.intent == 'recommend'
    assert data['recommend_prefs']['height_in'] == '59'


# --- Health conditions ----------------------------------------------------------

@pytest.mark.parametrize('text', [
    'Can use these chairs with defibrillator',
    'can someone with cervical fusion use this chair',
    'I have blood clots, is it safe',
    'is it ok for epilepsy',
    'I am on blood thinners, which chair is best?',
    'My dad had a stroke, recommend a chair',
    'wife is recovering from stomach cancer, need a chair for back',
    'I have Ehlers Danlos and joint issues and multiple nerve compressions and surgeries',
    'I had a knee replacement, can I use it',
    'necesito un sillon, tengo osteoporosis',
    '골다공증이 있는데 써도 되나요?',
])
def test_these_conditions_get_the_clinician_answer_first(text):
    reply, data = _chat(text)
    assert reply.tools_used[0] == 'policy.medical_scope'
    assert not reply.products
    assert data['recommend_prefs']['health_caution'] == '1'


@pytest.mark.parametrize('text', [
    'do you have a chair with long roller strokes',
    'I have back pain, recommend a chair',
    'is this chair good for the heart of my living room',
    'I had a stroke, can I use my HSA for this?',
    'does the back massage help after work',
    'Please use that height and the limits I already gave.',
])
def test_ordinary_shopping_is_not_stopped(text):
    assert not is_medical_scope_question(text)


def test_osteoporosis_shopper_gets_the_caution_then_gentler_picks_with_both_notes():
    first, data = _chat('I am petite older woman, just under 5ft tall, and I have osteoporosis. '
                        'I would like foot and calf massage')
    assert not first.products and 'clinician' in first.reply
    picks = respond('', payload='recommend', prefs=data)
    assert picks.products
    assert 'check with your clinician' in picks.reply
    assert "4'11\" is below" in picks.reply


def test_a_care_condition_keeps_shopping_with_a_note_on_the_picks():
    reply, _ = _chat("I'm 62 with sciatica. my height is 6'1, I weigh 185")
    assert reply.products and 'check with your clinician' in reply.reply
    assert 'adjustable intensity rather than strong' in reply.reply


def test_the_note_does_not_claim_gentle_picks_when_strong_was_asked():
    reply, _ = _chat("I have arthritis and want a strong massage, 5'8 180 lb, back")
    assert reply.products and 'check with your clinician' in reply.reply
    assert 'rather than strong pressure' not in reply.reply


def test_only_a_diagnosis_gets_the_clinician_answer_not_the_menu():
    reply, _ = _chat('I have fibromyalgia and a l5s1 hernia')
    assert reply.tools_used[0] == 'policy.medical_scope'


def test_the_ai_rewrite_cannot_drop_the_health_or_height_note(monkeypatch):
    monkeypatch.setattr(sales_ai_answer, 'answer_with_facts',
                        lambda message, result, prefs, **kw: SalesReply(reply='Here are three chairs.', intent='recommend',
                                                                        products=result.products))
    reply, _ = _chat("I have sciatica, I'm 4'10 and 120 lb, which chair for lower back?")
    assert reply.reply.startswith('Here are three chairs.')
    assert 'check with your clinician' in reply.reply
    assert "4'10\" is below" in reply.reply


def test_the_ai_rewrite_skips_an_out_of_range_height_answer(monkeypatch):
    monkeypatch.setattr(sales_ai_answer, 'enabled', lambda: True)
    reply, data = _chat("my wife is 4'10, will the Hamilton LE fit her")
    assert not sales_ai_answer.should_answer("will the Hamilton LE fit her?", reply, data)
