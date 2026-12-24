"""Everyday questions real shoppers wrote that fell to the menu or were read by one stray word (2026-12-24)."""
from __future__ import annotations

import pytest

import sales_agent
from sales_agent import respond
from sales_intent import classify
from sales_model_questions import catalog_list_answer, mentioned_models
from sales_plain_questions import asks_for_part, limits_kind, policy_topic, reports_more_faults


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)
    monkeypatch.setattr(sales_agent, 'fetch_stock_many', lambda *a, **k: {})


def _ask(message, prefs=None):
    return respond(message, prefs=prefs or {})


# --- Parts, faults, orders, people ------------------------------------------------------

@pytest.mark.parametrize('text', [
    'Hello I need new foam rollers for my chair', 'Osaki 1st Class Roller Assembly', 'Looking for replacement motherboard',
    'Osaki OS-Pro Pinnacle foot actuator', 'How to replace fragrance pods', 'I need chair leather replacement',
    'Do you sell just the remote control for your chairs?', 'I need the replacement of chair cushion and cover',
    'Do you sell a replacement pillow pad for the Osaki TP 8500?',
])
def test_a_part_request_gets_the_parts_answer(text):
    reply = _ask(text)
    assert reply.intent == 'parts_technician'
    assert 'ext. 3' in reply.reply


def test_a_headrest_is_not_answered_with_a_remote():
    reply = _ask('Osaki OS 4000XT Massage Chair headrest replacement')
    assert reply.intent == 'parts_technician' and 'remote' not in reply.reply.lower()


@pytest.mark.parametrize('text', [
    'does it come with a remote', 'what if the remote breaks after 3 years?', 'is the leather real?',
    'I want a new massage chair with a tablet remote', 'does the warranty cover the remote?',
])
def test_a_question_about_a_part_is_not_an_order_for_one(text):
    assert not asks_for_part(text)


@pytest.mark.parametrize('text', [
    'I have a titan chair that does not function', 'My massage chair does not operate', 'we have an osaki from 2021 and it keeps on beeping',
    'I’m having issues with my Osaki.', 'I have a massage chair. It needs servicing', 'The chair is doa',
    'I had one massage chair at home, but the remote is broke',
    'Os4000 leans back and raises footrest minutes or hours after last use',
    'I have an Osaki 4D + 3D Orion Duo that has logged me out and will not let me log back in to get to my saved settings',
])
def test_a_plainly_worded_fault_goes_to_warranty(text):
    assert _ask(text).intent == 'warranty_redirect'


@pytest.mark.parametrize('text', [
    'does the chair turn on by itself?', 'the website logged me out', 'what if the chair does not turn on?', 'I have issues with my back',
])
def test_these_are_not_faults(text):
    assert not reports_more_faults(text)


@pytest.mark.parametrize('text,label', [
    ('My chair order seems to be missing', 'order_status'), ('I want to know the status of my osaki massage chair order', 'order_status'),
    ('I want to check the order', 'order_status'), ('When are you delivering my package', 'order_status'),
    ('Can I change my chair order?', 'order_change'), ('I placed the order but I choose the wrong deliver method', 'order_change'),
    ('Transfer me to a specialist', 'human'), ('is there a person I can speak with', 'human'), ('Sales rep please', 'human'),
    ('Do you have any promotions right now for a first time buyer', 'discount'), ('prioce match with costco?', 'discount'),
    ('Costco has it at 2999 , could you match it?', 'discount'), ('Why is your price for the ultima with white glove delivery more expensive than titans', 'discount'),
])
def test_orders_people_and_prices_reach_their_route(text, label):
    assert classify(text).label == label


# --- Published policies ---------------------------------------------------------------------

@pytest.mark.parametrize('text', [
    'Is there any stores in atlanta, ga', 'Central Florida dealer to see chair', 'Retailers', 'can i try this massage chair',
    'Are there any retailers of your chairs near Hanover Pennsylvania?', 'I am in ny you gave me Texas', 'Where can I test the chairs',
])
def test_a_nearby_store_question_gets_the_dealer_locator(text):
    reply = _ask(text)
    assert 'find-your-osaki-store' in reply.reply and 'Carrollton' in reply.reply


def test_a_city_after_the_store_answer_stays_on_stores():
    first = _ask('Please advise me where to go to test the machine?')
    reply = _ask('I am in southern California. My zip code 92637.', first.prefs_patch)
    assert 'find-your-osaki-store' in reply.reply


@pytest.mark.parametrize('text', ['do you take away old one', 'hawl away service', 'Hello, will u help us to pick up old massage chair'])
def test_old_chair_removal_is_answered(text):
    assert "don't haul away" in _ask(text).reply


@pytest.mark.parametrize('text,kind', [
    ('I’m looking for a commercial massage chair for my studio', 'commercial'), ('can the me used in gyms', 'commercial'),
    ('do you accept carecredit?', 'payments'), ('Will medicare pay for this?', 'benefit_payment'), ('is tax already included?', 'tax'),
])
def test_everyday_limits_are_recognised(text, kind):
    assert limits_kind(text) == kind


@pytest.mark.parametrize('text', [
    'Im lookin for my office a chair 2-3000 range', 'the exporter will need the IRS Tax Identification number', 'I sit in an office chair all day',
])
def test_a_home_office_and_a_tax_id_are_not_limits(text):
    assert limits_kind(text) is None


def test_medicare_is_not_promised():
    assert "don't have a published statement that Medicare" in _ask('Will medicare pay for this?').reply


def test_wall_distance_is_not_white_glove():
    assert policy_topic('How far away from the wall do I need to set up a chair') is None
    assert policy_topic('do you do installation?') == 'white_glove'


def test_help_with_a_chair_that_arrived_is_not_a_delivery_offer():
    reply = _ask('Can you help us install the legs on the Osaki ai solo 4d massage chair just arrived yesterday?')
    assert 'ext. 3' in reply.reply


def test_a_monthly_budget_gets_financing_not_a_comparison():
    reply = _ask('Im interested in getting 4d yoga flex and I would like a plan that doesn’t exceed $112 a month')
    assert 'Affirm' in reply.reply and reply.intent == 'prepurchase_policy'


# --- Short honest answers ----------------------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
    ("I'm looking at the Titan 3D Quantum. How long does the $1,799 price hold?", "don't have a published end date"),
    ('Why are their no reviews on this chair ???', "don't have customer reviews"),
    ('can you tell me the latest model osaki message chair', "doesn't publish release dates"),
    ('whatds your best model', "doesn't publish a ranking"),
    ('what does foot scraping mean', "don't publish a definition"),
    ('Will the Osaki Ai Apex 5D+4D Duo accomodate a man with a size 11 foot', "don't list a shoe or foot size"),
    ('Does the Duke available in sizes other than XL?', 'only Duke'),
    ('When are you fixing your app', "can't see or fix app problems"),
    ('Moving a chair to a new location', "don't have a published moving service"),
    ('where can i find a video showing how to use the chair', 'otasupport.com'),
    ('Titan Malibu Sync, assembly guides', 'otasupport.com'),
    ('How long does it take to put together the Titan Axiom LE (S50)?', "don't have a published assembly time"),
])
def test_a_simple_question_gets_a_short_honest_answer(text, expected):
    assert expected in _ask(text).reply


def test_an_exact_installation_video_is_linked():
    assert 'youtu.be' in _ask('Do you have an installation video for the Titan 3D Quantum?').reply
    assert 'youtu.be' not in _ask('Do you have an installation video for the Osaki Pro Quest 3D?').reply


@pytest.mark.parametrize('text', ['need help deciding', 'how do i pick a chair', 'Too many chairs to choose', 'What do you suggest'])
def test_asking_for_help_starts_the_recommendation(text):
    reply = _ask(text)
    assert reply.intent == 'recommend' and 'height' in reply.reply.lower()


def test_returns_and_door_questions_do_not_get_a_height_range():
    assert '30 days' in _ask("what is return policy? Costco has good return if it's not a fit...but I like this model").reply
    assert "5'0" not in _ask('Apartment door is 36 inches wide will it fit?').reply


# --- Naming and comparing chairs ------------------------------------------------------------------

@pytest.mark.parametrize('text,names', [
    ('Heating specifications of the Osaki Highpointe 4D versus the Amamedic Helux 4D', ['Osaki OS-Highpointe 4D', 'AmaMedic Hilux 4D']),
    ('Thinking about either the Ultima or the Emperor II, which is better', ['Osaki OP-4D Ultima Massage Chair', 'Osaki 4D Emperor II']),
])
def test_a_sentence_names_two_chairs(text, names):
    assert [m.product.display_name for m in mentioned_models(text)] == names
    assert _ask(text).intent == 'compare'


@pytest.mark.parametrize('text', [
    'is the pro vivant 5d footrest open or closed. all the pictures of this chair show it is open toe',
    'I am interested in the virtus duo chair. my biggest door is only 29.5 between the narrowest point of the jams. would the chair fit through my doorway?',
    "OS-Trion Flex Duo 4D+3D. I'm looking at this model but the price is a little steep. Do you have any refurbished, used, or floor models?",
])
def test_one_chair_and_another_question_is_not_a_comparison(text):
    assert _ask(text).intent != 'compare'


def test_two_names_for_one_chair_are_explained():
    assert 'point to one chair' in _ask('is Osaki 3D Quest and Osaki 3D Pro Quest the same chair').reply


def test_chairs_a_shopper_cannot_find_are_listed_with_links():
    reply = _ask("I don't see the Admiral ii or D Quest on this site? Are they available or are they just made for certain distributors?")
    assert 'Admiral II' in reply.reply and 'Pro Quest 3D' in reply.reply and '/products/' in reply.reply


def test_a_door_width_lists_chairs_that_publish_a_narrower_one():
    text, shown = catalog_list_answer('Are there any massage chairs that will fit through a 28" door opening?')
    assert shown and '28 in or less' in text and 'only a width check' in text


def test_height_for_two_chairs_mentions_the_one_not_found():
    reply = _ask('I would like to know the height compatibility of the Osaki Champ 2 and also the Titan Malibu Duo')
    assert 'Champ II' in reply.reply and "couldn't match the other name" in reply.reply


def test_a_list_can_be_narrowed_by_the_next_question():
    first = _ask('Are there any massage chairs that will fit through a 28" door opening?')
    reply = _ask('Are these models SL track?', first.prefs_patch)
    assert 'catalog.feature_list' in reply.tools_used and '28 in or less' in reply.reply and 'SL' in reply.reply


def test_height_range_and_track_length_are_both_answered():
    reply = _ask('height range and track length for the osaki pro vivant 5d?')
    assert 'track length' in reply.reply and "5'0" in reply.reply


def test_asking_for_a_human_is_still_negatable():
    assert classify("I don't want to talk to a specialist; compare these models").label != 'human'
