"""Wrong answers found in the 2026-12-24 to 12-28 customer chats."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import sales_agent
from sales_agent import product_by_handle, respond
from sales_catalog import list_active_products
from sales_catalog_gaps import FOOT_MASSAGERS, unlisted_model
from sales_constraints import extract_constraints
from sales_model_questions import SAME_PRICE_BAND
from sales_spec_index import lookup_fit_spec


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)


def _chat(*turns):
    data, reply = {}, None
    for turn in turns:
        reply = respond(turn, prefs=data)
        data.update(reply.prefs_patch or {})
    return reply, data


# --- A required capacity ---------------------------------------------------------

@pytest.mark.parametrize(('text', 'weight'), [
    ('I want to buy a chair.  Need the user weight capacity to be 300 pounds or so', '300'),
    ('looking for a 300 lb weight limit', '300'),
    ('weight capacity should be at least 350 lbs', '350'),
    ('The weight limit must be 300 lbs', '300'),
    ('I need something that holds 320 lbs', '320'),
    ('do you have anything with a 400 lb weight limit', '400'),
    ('I require a max user weight of 310 lbs', '310'),
    ('weight capacity of 300 lbs or more', '300'),
    ('capacity 300+ lbs please', '300'),
    ('need a weight capacity of 300', '300'),
])
def test_a_capacity_the_shopper_requires_is_a_limit(text, weight):
    assert extract_constraints(text).get('weight_lb') == weight


@pytest.mark.parametrize('text', [
    'Does the Hypnos support a 280 pound user?', 'The Maestro has a 260 lb weight limit',
    'Is the weight capacity 260 lbs on the Maestro?', 'I want the Maestro, is its capacity 260 lbs?',
    'The website says 285 lb max capacity', "I don't need a 400 lb capacity", 'my floor can hold 300 lbs',
    'Need delivery crew to carry 300 lb box upstairs',
])
def test_a_capacity_quoted_or_asked_about_is_not_the_shoppers_weight(text):
    assert 'weight_lb' not in extract_constraints(text)


def test_every_pick_meets_the_required_capacity():
    reply, _ = _chat('I want to buy a chair.  Need the user weight capacity to be 300 pounds or so', "6'1", 'lower back')
    names = {p.handle: p.display_name for p in list_active_products()}
    capacities = [lookup_fit_spec(names[card['catalog_handle']]).max_user_lb for card in reply.products]
    assert capacities and min(capacities) >= 300


# --- Budget and height wording -------------------------------------------------------

@pytest.mark.parametrize(('text', 'cap'), [
    ("I don't wanna spend more than 2500, but I want a good chair", '2500'),
    ("I don’t want to spend more than $2,500", '2500'), ('i dont want to spend over 3000 on a chair', '3000'),
])
def test_a_refusal_to_spend_more_is_the_budget(text, cap):
    assert extract_constraints(text)['budget_max_usd'] == cap
    assert respond(text).intent == 'recommend'


def test_picks_stay_inside_that_budget():
    reply, _ = _chat("I don't wanna spend more than 2500, but I want a good chair", "5'2", 'full body')
    assert reply.products and all(card['price_usd'] <= 2500 for card in reply.products)


@pytest.mark.parametrize('text', ["Im 5,'10", "Im 5',10", "5' ,10", "I'm 5,10 and 200 lbs"])
def test_a_stray_comma_in_a_height(text):
    assert extract_constraints(text)['height_in'] == '70'


# --- Chairs with specs but no listing ----------------------------------------------------

def test_owner_door_question_uses_the_published_width():
    reply = respond('I have model OS4000T and need help fitting it through my front door which is 35 inches wide')
    assert '35 in** assembled' in reply.reply and 'exactly that width' in reply.reply
    assert 'user height' not in reply.reply and not reply.handoff


@pytest.mark.parametrize(('text', 'name'), [
    ('Titan Jupiter LE Premium', 'Titan Jupiter LE Premium'), ('Do you have the Jupiter XL', 'Titan Pro Jupiter XL'),
    ('OS-4000T specs', 'Osaki 4000T'),
])
def test_an_unlisted_chair_is_not_read_as_another_one(text, name):
    reply = respond(text)
    assert name in reply.reply and "isn't listed" in reply.reply and 'did you mean' not in reply.reply


@pytest.mark.parametrize('text', [
    'OS-4000XT price', 'is it a premium chair', 'first class delivery', 'I want one', 'titan 4000 budget', 'osaki under 4000',
    'Osaki Vibe 4D', 'compare the Jupiter LE Premium and the Maestro',
])
def test_ordinary_words_and_listed_chairs_are_left_alone(text):
    assert unlisted_model(text) is None


def test_no_listed_chair_is_called_unlisted():
    assert [p.display_name for p in list_active_products() if unlisted_model(p.display_name)] == []


# --- Foot massagers -------------------------------------------------------------------------

def test_foot_massager_question_does_not_start_the_height_interview():
    reply, data = _chat('When will the foot massagers be replenished?', 'OS- xT5 Foot Massager')
    assert 'OS-XT5' in reply.reply and 'user height' not in reply.reply
    assert not data.get('awaiting_recommend')


def test_foot_massager_stock_and_price_come_from_the_store(monkeypatch):
    snap = SimpleNamespace(handle=FOOT_MASSAGERS[0][0], price_usd=399.0, in_stock=False)
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda handle, **k: snap if handle == snap.handle else None)
    reply = respond('is the xt5 foot massager back in stock', domain='titanchair.com').reply
    assert f'https://titanchair.com/products/{snap.handle}' in reply and '$399 · sold out' in reply and 'restock date' in reply


def test_feet_as_a_massage_focus_still_works():
    reply, _ = _chat('Recommend a chair', "5'10", 'foot massager')
    assert 'catalog.foot_massager' not in reply.tools_used
    assert 'catalog.foot_massager' not in respond('Which chairs have a foot massager?').tools_used


# --- Same price, line-up, sale, warranty transfer, fault ---------------------------------------

@pytest.mark.parametrize('text', ['what is a better chair for same price?', 'what else is around the same price'])
def test_same_price_question_gets_other_chairs(text):
    reply, _ = _chat('emperor II', text)
    price = product_by_handle('osaki-emperor-ii').price_usd
    assert reply.products and 'osaki-emperor-ii' not in {c['catalog_handle'] for c in reply.products}
    assert all(abs(c['price_usd'] - price) <= price * SAME_PRICE_BAND for c in reply.products)


def test_same_price_chairs_keep_the_stated_weight():
    reply, _ = _chat('I weigh 265 lbs', 'emperor II', 'what is a better chair for same price?')
    names = {p.handle: p.display_name for p in list_active_products()}
    assert reply.products and all(lookup_fit_spec(names[c['catalog_handle']]).max_user_lb >= 265 for c in reply.products)


def test_brand_lineup_is_a_list_and_continues():
    reply, data = _chat('I was looking at the titan aria. Can you list the titian model line in order by features?')
    assert 'catalog.feature_list' in reply.tools_used and '4D' in reply.reply.split('\n')[1]
    more = respond('show more', prefs=data)
    assert 'showing 7' in more.reply and 'Osaki' not in more.reply


@pytest.mark.parametrize('text', ['is there any sale right now', 'are you having any sales today', "any new year's sale?"])
def test_sale_question_points_to_the_sale_sections(text):
    reply = respond(text).reply
    assert 'Clearance' in reply and "can't quote" not in reply


@pytest.mark.parametrize('text', ['Hi is the warranty transferable', 'I bought a used chair, is the warranty transferable to me?'])
def test_warranty_transfer_has_the_published_answer(text):
    reply = respond(text)
    assert 'non-transferable' in reply.reply and not reply.handoff


def test_a_new_chair_that_does_not_adjust_is_a_fault():
    reply = respond('I just got my kairos duo chair today and it is not adjusting to my height')
    assert reply.intent == 'warranty_redirect'
    assert respond('does the chair adjust to my height?').intent != 'warranty_redirect'


# --- Several questions in one message ------------------------------------------------------------

LONG = ('Bravo Duo Flex (model 850074101611)\nWhat is the maximum user weight, and what height range does it fit?\n'
        'What does the 5-year warranty cover: parts, labor, in-home service, shipping? What is excluded in years 4 and 5?\n'
        'What is the return policy for a delivered chair, including any restocking fee and who pays return shipping?')


def test_every_question_in_a_long_message_is_answered():
    reply = respond(LONG)
    assert not reply.handoff and reply.tools_used[0] == 'support.multi_question'
    for fact in ('270 lb', "5'0\"–6'2\"", 'parts for all **5** years', "labor isn't covered in those years", '20% restocking fee', 'return shipping',
                 "don't cover shipping expenses"):
        assert fact in reply.reply


def test_unpublished_parts_are_named_not_skipped():
    reply = respond('How much is the vibe 4d? Do you deliver to Austin? Is my cousin allowed to paint it?').reply
    assert '$' in reply and 'up to 2 weeks' in reply and 'Is my cousin allowed to paint it?' in reply


@pytest.mark.parametrize('text', [
    'My chair is broken. What do I do? Who do I call? How long does it take?',
    'I ordered a chair on Dec 3. Where is it? When will it arrive? Can I change the color?',
])
def test_owners_keep_their_own_route(text):
    assert 'support.multi_question' not in respond(text).tools_used


def test_an_unlisted_name_does_not_leave_the_support_task_or_the_manual():
    reply, _ = _chat('Where can I get replacement upholstery for my red OS-3D Cyber Pro?', 'Osaki OS-3D Cyber Pro Massage Chair, Red')
    assert reply.intent == 'parts_technician'
    assert 'support.manual_library' in respond('where can I download the OS-4000T manual').tools_used
    assert 'catalog.unlisted_model' not in respond('my OS-4000T is not working').tools_used


def test_the_chair_named_in_the_message_beats_the_earlier_one():
    reply, _ = _chat('emperor II', LONG)
    assert 'Bravo Duo Flex' in reply.reply and 'Emperor' not in reply.reply


def test_two_named_chairs_both_get_an_answer():
    reply = respond('Does the Maestro or the Highpointe have a stretch function? Are they in stock? How long is delivery?').reply
    assert '**Osaki OS-Pro Maestro 4D**' in reply and '**Osaki OS-Highpointe 4D**' in reply and reply.count('**Availability**') == 2


def test_ekon_plus_is_not_the_older_3d_ekon():
    assert unlisted_model('os-4d pro ekon+ specs').name == 'Osaki Ekon Plus'
    assert unlisted_model('osaki 4d ekon specs') is None
    assert respond('I am looking for the ios app for my model OS-4D Pro Ekon+').tools_used[0] == 'support.app'


def test_year_three_is_parts_only_in_every_warranty_answer():
    from warranty_eligibility import WARRANTY_PLAN_REFERENCE

    for text in ('What does the warranty cover?', 'Is labor covered in year 3?', 'are parts covered in the third year'):
        reply = respond(text).reply
        assert "**Year 1** — parts *and* labor" in reply
        assert "**Year 2 and Year 3** — parts at no cost to you; labor isn't covered." in reply
    assert 'Standard (3 yr) = 1 yr labor+parts + 2 yr parts' in WARRANTY_PLAN_REFERENCE
    # A chair already owned with a problem still goes to Warranty.
    assert 'policy.warranty_terms' not in respond('my chair is broken, is labor covered in year 3?').tools_used
