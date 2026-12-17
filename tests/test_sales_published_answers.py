"""Production questions that dead-ended, now answered from published pages."""
from __future__ import annotations

import pytest

from sales_agent import respond
from sales_catalog import list_home_chairs
from sales_intent import classify
from sales_policy import TOPIC_SHOWROOM, detect_topic as detect_policy_topic
from sales_published_answers import (asks_about_language, asks_for_coupon_code, asks_for_manual,
                                     asks_ship_out_time, coupon_lines, find_library_folder, legacy_model_match,
                                     manual_answer, support_library, support_search_name)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    import sales_agent
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)
    monkeypatch.setattr(sales_agent, 'fetch_stock_many', lambda *a, **k: {})


def _chat(*messages):
    data, reply = {}, None
    for message in messages:
        reply = respond(message, prefs=data)
        data.update(reply.prefs_patch or {})
    return reply, data


# --- Manuals -------------------------------------------------------------------

def test_manual_question_points_to_the_support_library_and_asks_which_chair():
    reply, data = _chat('How do I download the chairs manuals')
    assert 'support.manual_library' in reply.tools_used
    assert 'https://www.otasupport.com' in reply.reply
    assert 'Which chair is it?' in reply.reply
    assert data['awaiting_manual_model'] == 'How do I download the chairs manuals'


def test_naming_the_chair_after_a_manual_question_gives_its_folder():
    reply, _ = _chat('How do I download the chairs manuals', 'd solo flex')
    assert 'support.manual_library' in reply.tools_used
    assert '**Osaki → Solo Flex**' in reply.reply


def test_a_model_name_later_in_the_chat_is_not_read_as_a_manual_follow_up():
    reply, _ = _chat('How do I download the chairs manuals', 'how much is shipping', 'solo flex')
    assert 'support.manual_library' not in reply.tools_used


def test_manual_question_with_a_model_names_its_folder():
    reply = respond('Where can I find the user manual for the Osaki OS-3D Champ II?', prefs={})
    assert '**Osaki → Champ II**' in reply.reply


def test_manual_programs_are_not_a_manual_request():
    assert not asks_for_manual('Does it have manual programs?')
    assert not asks_for_manual('is there a manual mode')
    assert asks_for_manual("I lost the owner's manual")


@pytest.mark.parametrize(('display_name', 'search'), [
    ('Osaki OS-3D Champ II', 'Champ II'),
    ('Titan Ignite Sync 3D+2D', 'Ignite Sync'),
    ('Osaki 5D+4D Kairos Duo', 'Kairos Duo'),
    ('Ti-H7', 'H7'),
    ('Titan Pro-Acro 3D', 'Acro'),
    ('Grande XL- Big and Tall (Up to 375lbs, 6\'5")', 'Grande XL'),
])
def test_support_search_name_drops_brand_line_and_mechanism(display_name, search):
    assert support_search_name(display_name) == search


def test_folder_match_treats_roman_numerals_and_mechanisms_alike():
    assert find_library_folder('Champ 2', 'Osaki') == 'Champ II'
    assert find_library_folder('Aeris Duo', 'Osaki') == 'Aeris 4D Duo'
    assert find_library_folder('Telos', 'Titan') is None


def test_every_current_chair_gets_a_folder_or_a_search_term():
    for product in list_home_chairs():
        text = manual_answer(product.display_name, product.vendor or '')
        assert ('open **' in text) or ('into **Search files and folders**' in text), product.display_name


def test_support_library_leaves_manufacturer_names_out():
    names = [name for folders in support_library().values() for name in folders]
    assert len(names) > 200
    assert not any('(' in name for name in names)


# --- Older models ----------------------------------------------------------------

def test_older_model_question_is_answered_from_the_support_library():
    reply = respond('was there ever a model called the OS pro maxium', prefs={})
    assert 'support.legacy_model' in reply.tools_used
    assert '**Maxim** is an older **Osaki** model' in reply.reply
    assert "isn't in the current catalog" in reply.reply


def test_legacy_match_needs_a_cue_and_a_model_marker():
    assert legacy_model_match('do you still have anything for tall people with a prime budget') is None
    assert legacy_model_match('I like the elite feel') is None
    assert legacy_model_match('Is the Titan Elite discontinued?') == ('Titan', 'Elite')


def test_a_current_chair_is_not_called_an_older_model():
    reply = respond('do you still sell the Osaki Solo Flex?', prefs={})
    assert 'support.legacy_model' not in reply.tools_used


# --- Language settings --------------------------------------------------------------

def test_chinese_setting_question_says_languages_are_not_published():
    reply = respond('is Titan Ignite Sync 3D+2D support chinese setting?', prefs={})
    assert 'support.language_unpublished' in reply.tools_used
    assert "don't list the languages" in reply.reply
    assert '**Chinese Massage** program' in reply.reply
    assert '260 lb' not in reply.reply


def test_chinese_massage_program_is_not_a_language_question():
    assert not asks_about_language('does it have chinese massage?')
    assert asks_about_language('Can I change the language on the screen?')


# --- Cover fit ---------------------------------------------------------------------

def test_cover_fit_question_gives_the_published_size_examples():
    reply = respond('You chair cover will fit all Osaki model massage chair?', prefs={})
    assert 'catalog.accessory_fit' in reply.tools_used
    assert 'adapt to any size' in reply.reply
    assert 'Osaki Platinum Vera 4D+' in reply.reply and 'OS-Pro 4D DuoMax' in reply.reply
    assert "can't confirm a fit" in reply.reply


# --- Coupon codes ------------------------------------------------------------------

def test_coupon_code_question_points_to_deals_without_a_code():
    reply = respond('whats the coupon code?', prefs={})
    assert reply.intent == 'discount'
    assert "I don't have a coupon or promo code" in reply.reply
    assert '**Deals** and **Clearance**' in reply.reply


def test_email_signup_discount_is_only_claimed_for_osakiusa():
    assert any('email signup' in line for line in coupon_lines('osakiusa.com'))
    assert not any('email signup' in line for line in coupon_lines('titanchair.com'))
    assert asks_for_coupon_code('any promo code?')
    assert not asks_for_coupon_code('do you have a discount?')


# --- Receipts, nearby stores, ship-out time ----------------------------------------------

@pytest.mark.parametrize('message', ['I need a copy of my receipyt', 'can you resend my reciept', 'I need my invoice'])
def test_receipt_request_is_an_order_document_question(message):
    intent = classify(message)
    assert intent.label == 'order_status'
    assert 'order_document' in intent.matched_terms


def test_receipt_request_gets_the_order_document_answer():
    reply = respond('I need a copy of my receipyt', prefs={})
    assert 'invoice or receipt' in reply.reply
    assert '**order number**' in reply.reply


def test_locations_near_me_after_a_demo_question_gets_the_dealer_locator():
    reply, _ = _chat('Is there a way to test the Osaki 5D+4D Kairos Duo in person?',
                     "I am at California 92130. I can't visit Texas for this. Is there are locations available near me?")
    assert 'policy.showroom' in reply.tools_used
    assert 'find-your-osaki-store' in reply.reply


def test_locations_near_me_is_a_showroom_topic():
    assert detect_policy_topic('Are there any locations near me?') == TOPIC_SHOWROOM


def test_ship_out_question_says_no_separate_time_is_published():
    reply = respond('What are the estimated days for shipping a product out', prefs={})
    assert 'policy.shipping' in reply.tools_used
    assert reply.reply.startswith("A separate processing or ship-out time isn't published.")
    assert 'up to 2 weeks' in reply.reply


def test_delivery_time_and_hold_requests_keep_their_answers():
    assert not asks_ship_out_time('How long does shipping take')
    assert not asks_ship_out_time('can you ship it out later')


# --- The AI rewrite keeps these drafts ------------------------------------------------------

@pytest.mark.parametrize('message', [
    'How do I download the chairs manuals',
    'was there ever a model called the OS pro maxium',
    'is Titan Ignite Sync 3D+2D support chinese setting?',
    'You chair cover will fit all Osaki model massage chair?',
    'whats the coupon code?',
    'Is there a dealer near me where I can try your chairs?',
])
def test_published_source_drafts_are_not_rewritten_from_facts(message):
    from sales_ai_answer import should_answer

    reply = respond(message, prefs={})
    assert not should_answer(message, reply, {})


def test_an_ordinary_spec_question_can_still_be_rewritten():
    from sales_ai_answer import should_answer

    message = 'How many airbags does the Osaki Solo Flex 4D have?'
    assert should_answer(message, respond(message, prefs={}), {})
