"""Production recommendation chats that lost a limit the customer stated first."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sales_agent import respond
from sales_catalog import is_home_chair, is_public_browse_pick, list_active_products, list_home_chairs
from sales_constraints import extract_constraints, intensity_preference, product_constraint_issues, track_preference
from sales_language import is_medical_scope_question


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


def test_first_message_limits_are_confirmed_and_kept_through_the_interview():
    first = respond('I am looking for a chair with 3d or 4d rollers, an extended sl-track, but under $2000', prefs={})
    assert first.reply.startswith('Noted: **under $2,000, 3D or 4D, SL-Track**.')
    reply, data = _chat('I am looking for a chair with 3d or 4d rollers, an extended sl-track, but under $2000',
                        "5'4", 'full body')
    assert data['recommend_prefs']['track'] == 'SL-Track'
    assert 'and your limits (**under $2,000, 3D or 4D, SL-Track**)' in reply.reply
    assert reply.products
    for card in reply.products:
        product = next(p for p in list_active_products() if p.handle == card['catalog_handle'])
        assert product.track_type == 'SL-Track'
        assert product.massage_mechanism in {'3D', '4D'}
        assert product.price_usd <= 2000


def test_option_prices_above_the_budget_are_called_out():
    reply, _ = _chat('I am looking for a chair with 3d or 4d rollers, an extended sl-track, but under $2000',
                     "5'4", 'full body')
    if '–$2,' in reply.reply:
        assert 'The starting price fits your $2,000 budget; some options at checkout raise it above that.' in reply.reply


def test_repeated_prompt_does_not_restate_the_limits():
    reply, _ = _chat('I want an SL-track chair under $2000', 'full body')
    assert reply.reply.startswith("Got it, I've noted **Full-Body Relaxation**.")
    assert 'Noted: **' not in reply.reply


@pytest.mark.parametrize(('text', 'track'), [
    ('extended sl-track please', 'SL-Track'), ('I want an L track', 'L-Track'), ('L-shaped track', 'L-Track'),
    ('not an L-track', None), ('what is a track?', None),
])
def test_track_preference(text, track):
    assert track_preference(text) == track


def test_l_track_request_accepts_sl_track_but_sl_track_request_does_not_accept_l_track():
    sl = SimpleNamespace(track_type='SL-Track', massage_mechanism='3D', price_usd=1000, display_name='x', title='x')
    l_only = SimpleNamespace(track_type='L-Track', massage_mechanism='3D', price_usd=1000, display_name='x', title='x')
    assert 'track' not in product_constraint_issues(sl, {'track': 'L-Track'})
    assert 'track' in product_constraint_issues(l_only, {'track': 'SL-Track'})


def test_adjusting_the_intensity_is_an_adjustable_preference():
    assert intensity_preference('I want to be able to adjust the intensity of the massage') == 'Highly Adjustable'
    assert intensity_preference('can I adjust the recline?') is None
    assert extract_constraints('adjust the pressure').get('intensity') == 'Highly Adjustable'


def test_spinal_hardware_gets_the_clinician_caution_and_no_strong_default():
    message = ('I am looking for a massage chair.  I want to be able to adjust the intensity of the massage '
               'because I have hardware in my lower back')
    first = respond(message, prefs={})
    assert 'policy.medical_scope' in first.tools_used
    assert first.prefs_patch['recommend_prefs']['intensity'] == 'Highly Adjustable'
    reply, data = _chat(message, "5'9")
    assert reply.products
    assert data['recommend_prefs']['intensity'] != 'Strong'
    assert 'please check with your clinician before using any massage chair' in reply.reply


def test_health_caution_without_a_stated_intensity_defaults_to_adjustable():
    reply, data = _chat('I had spinal fusion surgery, I want a chair for my lower back', "5'9")
    assert data['recommend_prefs']['intensity'] == 'Highly Adjustable'
    assert 'strong pressure is only a starting guess' not in reply.reply


@pytest.mark.parametrize('message', ['I have hardware in my lower back', 'I had a spinal fusion', 'rods in my spine'])
def test_spinal_hardware_is_a_medical_scope_question(message):
    assert is_medical_scope_question(message)


def test_vending_units_and_accessories_are_not_home_chairs():
    names = {p.display_name for p in list_active_products() if not is_home_chair(p)}
    assert any('Nayax' in name for name in names)
    assert any('Cover' in name for name in names)
    assert all(is_home_chair(p) for p in list_home_chairs())
    assert not any(is_public_browse_pick(p) for p in list_active_products() if not is_home_chair(p))


def test_ai_facts_leave_out_vending_units_unless_asked():
    from sales_ai_answer import _catalog_table, _products_in_scope

    assert 'Nayax' not in _catalog_table('osakiusa.com')
    vending = next(p for p in list_active_products() if 'Nayax' in p.display_name)
    result = SimpleNamespace(products=[vending.as_public_dict()])
    assert _products_in_scope('free delivery and 0% financing?', result, {})[0] == []
    asked = _products_in_scope('do you sell a vending chair with a Nayax reader?', result, {})[0]
    assert vending in asked and all('Nayax' in p.display_name for p in asked)
