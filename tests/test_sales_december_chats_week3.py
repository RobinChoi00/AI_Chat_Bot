"""Wrong answers found in the 2026-12-28 to 12-30 customer chats."""
from __future__ import annotations

import dataclasses

import pytest

import sales_agent
import sales_catalog
from sales_agent import product_by_handle, respond
from sales_constraints import extract_constraints
from sales_wanted_features import lists_feature, standing_width, wanted_features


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


# --- A chair of a given width ------------------------------------------------------

@pytest.mark.parametrize(('text', 'width'), [
    ('Looking for massage chair 29 inches wide', '29'), ('I need a chair no wider than 30"', '30'),
    ('do you have any chairs under 30 inches wide', '30'), ('I want a 31 inch wide massage chair', '31'),
])
def test_a_chair_width_is_a_limit(text, width):
    assert extract_constraints(text)['chair_width_in'] == width
    reply = respond(text)
    assert reply.intent == 'recommend' or 'catalog.standing_width' in reply.tools_used


@pytest.mark.parametrize('text', [
    'is the Maestro 29 inches wide?', 'my door is 29 inches wide', 'I need a chair that fits a 30 inch wide doorway',
    'I want a chair with a seat 22 inches wide', 'my hallway is 34 inches wide, which chair fits',
])
def test_a_door_seat_or_named_chair_is_not_a_chair_width(text):
    assert 'chair_width_in' not in extract_constraints(text)


def test_every_pick_is_within_the_width():
    reply, _ = _chat('Looking for massage chair 29 inches wide', "5'2", 'full body')
    assert reply.products and '29" wide or less' in reply.reply
    assert all(standing_width(product_by_handle(c['catalog_handle'])) <= 29 for c in reply.products)


def test_an_impossible_width_says_so_and_names_the_narrowest():
    reply = respond('I need a chair no wider than 24 inches').reply
    assert 'none clears' in reply and '24"' in reply and 'has no published width' not in reply


# --- Cleaning, manual, cover -------------------------------------------------------

@pytest.mark.parametrize('text', [
    'Can I use disinfectant wipes to clean the foot massage part of the Osaki Atlas XL 4D Massage Chair?',
    'how do I clean the leather on my titan chair?', 'what should I use to wipe down the chair',
])
def test_cleaning_question_is_not_a_repair(text):
    reply = respond(text)
    assert 'cleaning instructions' in reply.reply and 'otasupport.com' in reply.reply
    assert not reply.handoff and 'warranty.submit_offer' not in reply.tools_used


@pytest.mark.parametrize('text', ['the foot part of my chair stopped working after I cleaned it', 'my chair is broken, can I clean the rollers?'])
def test_a_fault_that_mentions_cleaning_stays_with_warranty(text):
    assert 'cleaning instructions' not in respond(text).reply


@pytest.mark.parametrize('text', [
    'i want the owners manual for the Osaki OS-Trion Flex Duo 4D+3D', "owner's manual for the Osaki OS-Trion Flex Duo 4D+3D",
])
def test_a_manual_request_gets_the_library_folder(text):
    reply = respond(text)
    assert 'support.manual_library' in reply.tools_used and 'Trion Flex Duo**' in reply.reply


def test_cleaner_and_cover_are_store_products():
    reply = respond('Cleaner plus massage chair cover from r the Osaki 4000xt zero gravity massage chair.').reply
    assert 'Package Deal (Cleaner + Massage Chair Cover)' in reply
    assert 'https://osakiusa.com/products/package-deal-cleaner-massage-chair-cover' in reply


# --- Several questions about getting a chair through a door --------------------------------

ORION = ('I am interested in purchasing the Osaki AI Orion Duo 4D+3D massage chair through Costco, but I have a narrow interior doorway.\n\n'
         'Could your technical installation department please confirm the following:\n\n'
         'Does the chair arrive with the armrest assemblies already attached?\n\n'
         'Can the armrests and exterior side panels be removed before moving the chair through a doorway?\n\n'
         'Can I arrange professional installation through Osaki if the chair is purchased through Costco?\n\n'
         'Could you provide the model-specific assembly or service manual?')


def test_the_doorway_comes_first_and_store_delivery_terms_stay_out():
    reply = respond(ORION).reply
    assert reply.startswith('**Osaki 4D + 3D Orion Duo Mech**') and '31 in assembled' in reply
    assert "Which parts come off for a doorway isn't published" in reply and 'Orion Duo**' in reply
    assert '$275' not in reply and 'confirm the following' not in reply


# --- Wanted features ---------------------------------------------------------------------------

WANTS = ("I am 6'2\" and my wife is 5'7\" and we are looking for a massage unit that has heat, body scan, works on shoulders, "
         'hip and legs and has bluetooth speaker and lighting would be a plus')


def test_wanted_features_are_shown_and_a_cheaper_pick_stays():
    reply, _ = _chat(WANTS)
    assert reply.reply.count('Lists ') == len(reply.products) >= 2
    assert reply.products[0]['price_usd'] < 3000
    best = product_by_handle(reply.products[-1]['catalog_handle'])
    assert all(lists_feature(best, k) for k in ('heat', 'body_scan', 'bluetooth'))


def test_refused_or_only_asked_features_are_not_wanted():
    assert wanted_features("I need a chair with no heat but with Bluetooth") == 'bluetooth'
    assert wanted_features('does the Maestro have heat?') == ''
    assert wanted_features('I do not need any of the extras such as blue tooth etc but would like calf massage') == ''
    assert wanted_features('I have no stairs, and I want a chair with heat') == 'heat'


def test_an_owner_who_wants_the_manual_emailed_stays_with_warranty():
    assert respond('I own a Hypnos. Can you email me the user manual?').intent == 'warranty_redirect'


# --- A misread name must not be asked twice ---------------------------------------------------------

def test_a_corrected_model_name_replaces_the_wrong_guess(monkeypatch):
    original = sales_catalog.load_product_index
    old = product_by_handle('titan-3d-quantum')
    new = dataclasses.replace(old, handle='osaki-3d-quantum-2-0', title='Osaki 3D Quantum 2.0', display_name='Osaki 3D Quantum 2.0', vendor='Osaki')
    monkeypatch.setattr(sales_catalog, 'load_product_index', lambda: (*original(), new))
    wrong = {'awaiting_model_confirm': True, 'pending_model_confirm_handle': 'osaki-platinum-horizon-4d-pro',
             'pending_model_confirm_question': 'horzon', 'pending_model_confirm_intent': 'unclear'}
    handle = next(p.handle for p in original() if 'Horizon' in p.display_name)
    reply = respond("I'm looking at the Quantum 2.0", prefs={**wrong, 'pending_model_confirm_handle': handle})
    assert 'Quantum 2.0' in reply.reply and 'Horizon' not in reply.reply


def test_two_letters_are_not_a_chair():
    assert 'did you mean' not in respond('zo').reply


# --- Foot massagers in the other stores ------------------------------------------------------

def test_a_foot_massager_the_store_does_not_publish_is_not_linked(monkeypatch):
    from types import SimpleNamespace

    def stock(handle, **_):
        return SimpleNamespace(handle=handle, price_usd=159.0, in_stock=True, published='50181' in handle)

    monkeypatch.setattr(sales_agent, 'fetch_live_stock', stock)
    text = respond('do you sell foot massagers?', domain='titanchair.com').reply
    assert 'am-50181' in text and 'am-919' not in text and 'xt5' not in text
    text = respond('OS-XT5 foot massager', domain='osakimassagechair.com').reply
    assert "isn't listed on this site" in text and '/products/' not in text


def test_an_unpublished_product_is_marked_in_the_stock_snapshot():
    from sales_shopify_stock import _snapshot_from_node

    node = {'handle': 'x', 'title': 'X', 'status': 'ACTIVE', 'totalInventory': 3, 'variants': {'edges': []}}
    assert _snapshot_from_node(node, fallback_handle='x').published is None
    assert _snapshot_from_node({**node, 'onlineStoreUrl': None}, fallback_handle='x').published is False
    assert _snapshot_from_node({**node, 'onlineStoreUrl': 'https://s/products/x'}, fallback_handle='x').published is True


def test_a_question_after_foot_massagers_does_not_start_the_height_interview():
    reply, _ = _chat('do you sell foot massagers?', 'What does the warranty cover?')
    assert 'Warranty' in reply.reply and 'user height' not in reply.reply
