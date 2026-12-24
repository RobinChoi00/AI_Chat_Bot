"""Wrong answers found in the 2026-12-18 to 12-23 customer chats."""
from __future__ import annotations

import pytest

import sales_route_check as check
from sales_agent import respond
from sales_constraints import extract_constraints
from sales_intent import classify
from sales_policy import local_dealer_requested
from sales_spec_index import lookup_fit_spec
from script.simulate_chatbot_quality import offline_api


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    import sales_agent
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)
    monkeypatch.setattr(sales_agent, 'fetch_stock_many', lambda *a, **k: {})


def _chat(*turns):
    data, reply = {}, None
    for turn in turns:
        message, payload = turn if isinstance(turn, tuple) else (turn, None)
        reply = respond(message, payload=payload, prefs=data)
        data.update(reply.prefs_patch or {})
    return reply, data


def _capacities(reply):
    from sales_catalog import list_active_products
    names = {p.handle: p.display_name for p in list_active_products()}
    return [lookup_fit_spec(names[card['catalog_handle']]).max_user_lb for card in reply.products]


# --- Stated weight -------------------------------------------------------------

@pytest.mark.parametrize(('text', 'weight'), [
    ('I need a chair rated for a 350 pound person,', '350'),
    ('Best chair for 5’5” with weight of260', '260'),
    ('chair for a 350-pound man', '350'),
    ('chair for someone who weighs 350', '350'),
    ('chair for my husband he weighs 310 lbs', '310'),
    ('I need a chair rated for 350 lbs', '350'),
    ('my weight is 280', '280'),
    ('Do you have a chair that supports a 350 lb person?', '350'),
    ('Can you recommend a chair rated for a 300 lb man?', '300'),
    ('Will the Maestro work for my husband, he weighs 310 lbs', '310'),
])
def test_a_stated_body_weight_is_read(text, weight):
    assert extract_constraints(text)['weight_lb'] == weight


def test_height_and_weight_are_both_read_from_one_message():
    limits = extract_constraints('Best chair for 5’5” with weight of260')
    assert (limits['height_in'], limits['weight_lb']) == ('65', '260')


@pytest.mark.parametrize('text', [
    'the chair weighs 260 lbs', 'chair weight 260', 'shipping weight 310 lbs', 'it weighs 300',
    'weight limit of 350 lbs', 'max weight 350 lb', 'the box has a weight of 290 lbs', 'weight capacity 330',
    'The package is 68 inches high and weighs 300 pounds.', 'The chair is 50 inches tall with a weight of 260',
    'My chair is rated for 350 lb. Is that right?',
    'Does the Hypnos support a 280 pound user?', 'Is the Maestro rated for a 300 lb person?',
])
def test_product_weights_are_not_the_customer(text):
    assert 'weight_lb' not in extract_constraints(text)


def test_350_lb_shopper_only_sees_chairs_that_hold_350_lb():
    first, _ = _chat('I need a chair rated for a 350 pound person,')
    assert first.reply.startswith('Noted: **350 lb user**.')
    reply, data = _chat('I need a chair rated for a 350 pound person,',
                        ('3', 'recommend:height:tall'), ('4', 'recommend:goal:full_body'))
    assert data['recommend_prefs']['weight_lb'] == '350'
    assert '181–220 lb' not in reply.reply
    capacities = _capacities(reply)
    assert capacities and min(capacities) >= 350


def test_260_lb_shopper_is_not_asked_height_again_and_gets_260_lb_chairs():
    first, _ = _chat('Best chair for 5’5” with weight of260')
    assert 'main focus' in first.reply
    reply, _ = _chat('Best chair for 5’5” with weight of260', 'back')
    capacities = _capacities(reply)
    assert capacities and min(capacities) >= 260


def test_heavy_shopper_without_a_number_is_asked_once_and_never_gets_the_average_guess():
    asked, _ = _chat('looking for a chair for a heavy person', "6'1")
    assert 'weight range' in asked.reply
    answered, data = _chat('looking for a chair for a heavy person', "6'1", '350', 'full body')
    assert data['recommend_prefs']['weight_lb'] == '350'
    assert min(_capacities(answered)) >= 350
    unsure, _ = _chat('looking for a chair for a heavy person', "6'1", 'not sure')
    assert '261–300 lb' in unsure.reply and 'weight range' not in unsure.reply


def test_tidio_weight_menu_keeps_the_heaviest_range():
    from sales_tidio_buttons import prioritize_quick_replies
    asked, _ = _chat('looking for a chair for a heavy person', "6'1")
    labels = [button['label'] for button in prioritize_quick_replies(asked.quick_replies)]
    assert '301+ lb' in labels and 'Talk to a human' in labels
    reply, _ = _chat('looking for a chair for a heavy person', "6'1", '320 lb', 'full body')
    assert min(_capacities(reply)) >= 320


def test_shoppers_who_do_not_mention_weight_still_get_two_questions():
    reply, _ = _chat('recommend a chair', "5'10", 'back')
    assert reply.products
    asked, _ = _chat('recommend a chair, I like a heavy massage', "5'10")
    assert 'weight range' not in asked.reply


# --- Other wrong answers ---------------------------------------------------------

def test_place_names_reach_the_dealer_locator():
    question = 'are there locations in the baltimore DC area where i could try out one of these chairs?'
    assert local_dealer_requested(question)
    assert 'find-your-osaki-store' in respond(question, prefs={}).reply
    assert 'Visit our showroom' in respond('do you have a store where I can try one in person', prefs={}).reply


def test_clearance_question_points_to_the_clearance_page():
    reply = respond('Any osaki brand on sale clearance', prefs={})
    assert 'policy.sale_sections' in reply.tools_used
    assert 'https://osakiusa.com/collections/osaki-clearance-sale' in reply.reply
    assert "I can't quote" not in reply.reply
    other = respond('Any chairs on clearance', prefs={}, domain='titanchair.com')
    assert 'Clearance' in other.reply and 'osakiusa.com' not in other.reply


@pytest.mark.parametrize('text', ['What wall clearance does the Maestro need?', 'how much clearance behind the chair'])
def test_wall_clearance_is_not_a_sale(text):
    assert classify(text).label != 'discount'
    assert classify('any clearance chairs').label == 'discount'


def test_stuck_touchscreen_goes_to_warranty_not_power_use():
    message = 'The Highpointed 4d touchscreen is stuck on... it is wasting electricity and I am afraid it will burn out.'
    assert classify(message).label == 'warranty_redirect'
    assert classify('How much electricity does it use?').label == 'prepurchase_policy'
    assert classify('Is the chair noisy?').label == 'prepurchase_policy'


def test_who_can_i_talk_to_about_a_noisy_chair_gives_the_warranty_contact():
    reply = respond('I bought a chair and its making a noise who can I talk to in customer services', prefs={})
    assert reply.intent == 'warranty_redirect'
    assert 'ext. 3' in reply.reply and 'service@osakititan.com' in reply.reply
    assert 'Would you like me to submit it?' in reply.reply


def test_parts_page_question_is_answered_before_the_offer():
    reply = respond('Do you have a parts page?', prefs={})
    assert "I don't have a parts page" in reply.reply and 'ext. 3' in reply.reply


def test_4000xt_upholstery_is_not_answered_as_a_remote():
    reply = respond('I own an Osaki 4000XT massage chair. The upholstery is torn. I would like to replace the upholstery.', prefs={})
    assert 'upholstery' in reply.reply and 'remote' not in reply.reply


def test_published_intensity_levels_are_quoted():
    reply = respond('How many levels of intensity?', prefs={'pending_primary': 'OS-3D Aspire'})
    assert '**5** massage intensity levels' in reply.reply
    assert 'not listed' not in reply.reply


# --- Route check on the channel customers use ------------------------------------

@pytest.fixture
def tidio(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    with offline_api():
        from sales_tidio_router import router
        app = FastAPI()
        app.include_router(router)
        api = TestClient(app)
        monkeypatch.setenv('TIDIO_ENABLED', '1')
        monkeypatch.delenv('TIDIO_TURN_SECRET', raising=False)
        monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
        monkeypatch.setenv('SALES_AI_ANSWERS', '0')
        monkeypatch.delenv('SALES_ROUTE_CHECK', raising=False)
        yield lambda message: api.post('/api/v1/sales/tidio/turn', json={
            'contact_id': 'route-check', 'domain': 'osakiusa.com', 'message': message})


def _rows():
    with check.warranty_db_session() as db:
        return [(row.session_id, row.routed_intent, row.model_label, row.agrees)
                for row in db.query(check.SalesRouteCheck).order_by(check.SalesRouteCheck.id)]


def test_tidio_turns_routed_toward_a_person_are_checked(tidio, monkeypatch):
    seen = []
    monkeypatch.setattr(check, 'ask_model', lambda message, previous='': seen.append(message) or ('warranty_redirect', 'high'))
    response = tidio('my chair is not working')
    assert response.status_code == 200 and response.json()['intent'] == 'warranty_redirect'
    assert seen == ['my chair is not working']
    assert _rows() == [('tidio:route-check', 'warranty_redirect', 'warranty_redirect', True)]


def test_tidio_menu_numbers_and_shopping_turns_are_not_checked(tidio, monkeypatch):
    monkeypatch.setattr(check, 'ask_model', lambda *a, **k: pytest.fail('turn should not be checked'))
    first = tidio('What is your return policy?').json()
    human = next(i for i, b in enumerate(first['quick_replies'], 1) if b['payload'].startswith('human'))
    assert tidio(str(human)).json()['handoff']
    assert _rows() == []
