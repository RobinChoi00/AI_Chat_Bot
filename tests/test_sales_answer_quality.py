"""Offline regressions from deidentified customer conversation failures."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import sales_agent as agent
from sales_catalog import RecommendationRequest, recommend, resolve_product
from sales_constraints import extract_constraints, product_constraint_issues
from sales_spec_index import lookup_fit_spec


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(agent, 'fetch_live_stock', lambda *a, **k: None)


def merge(prefs, reply):
    result = dict(prefs)
    for key, value in (reply.prefs_patch or {}).items():
        result[key] = {**result.get(key, {}), **value} if key == 'recommend_prefs' else value
    return result


@pytest.mark.parametrize('question,label', [
    ('I need a replacement remote; the connector does not match.', 'parts_technician'),
    ('I need to replace the footrest on my chair', 'parts_technician'),
    ('I already purchased a chair and I love it!', 'greeting'),
    ('Can I use FSA?', 'prepurchase_policy'),
    ('I already ordered but forgot to upgrade White Glove delivery', 'order_change'),
    ('I want to upgrade my order to the OS-4D Pro Maestro', 'order_change'),
    ('Where can I go to demo your chairs?', 'prepurchase_policy'),
    ('Can you confirm the price and warranty for the OS-Pro 4D Maestro?', 'prepurchase_policy'),
    ('Does the Manhattan Duo have leather?', 'specs'),
    ('Will the Titan cover fit my Astoria?', 'specs'),
    ('AI HealthPro what model it has', 'specs'),
])
def test_real_failure_routes(question, label):
    reply = agent.respond(question)
    assert reply.intent == label
    if label not in {'prepurchase_policy', 'specs'}:
        assert not reply.products
    assert 'user height' not in reply.reply.lower()


def test_price_and_warranty_includes_published_price_and_terms():
    reply = agent.respond(
        'Can you confirm the price and warranty for the OS-Pro 4D Maestro?'
    )
    assert reply.intent == 'prepurchase_policy'
    lower = reply.reply.lower()
    assert 'maestro' in lower
    assert 'warranty' in lower
    assert '3 years' in lower or 'three' in lower
    assert '$' in reply.reply


def test_dealer_demo_uses_official_locator():
    reply = agent.respond('Where can I go to demo your chairs?')
    assert 'find-your-osaki-store' in reply.reply
    assert 'Dealer Locator' in reply.reply


def test_one_4d_and_bare_mechanism_do_not_become_manhattan():
    assert resolve_product('One 4D') is None
    assert resolve_product('4D') is None
    soho = resolve_product('Is the taupe chair soho 11 chair the one pictured')
    assert soho is not None
    assert 'Soho' in soho.display_name
    assert 'Manhattan' not in soho.display_name


def test_soho_taupe_stays_on_named_model():
    first = agent.respond('Is the taupe chair soho 11 chair the one pictured')
    # Fuzzy "soho 11" must confirm before answering as Soho II.
    assert first.intent == 'model_confirm'
    assert 'Soho' in first.reply
    assert 'Manhattan' not in first.reply
    assert first.prefs_patch.get('awaiting_model_confirm') is True
    reply = agent.respond('yes', prefs=merge({}, first))
    assert 'Soho' in reply.reply
    assert 'Manhattan' not in reply.reply
    assert 'Taupe' in reply.reply or 'taupe' in reply.reply.lower()


def test_low_confidence_model_asks_once_then_answers():
    first = agent.respond('price of the Duo chair')
    assert first.intent == 'model_confirm'
    assert 'did you mean' in first.reply.lower()
    assert first.prefs_patch.get('awaiting_model_confirm') is True
    confirmed = first.prefs_patch.get('pending_model_confirm_handle')
    assert confirmed
    yes = agent.respond('yes', prefs=merge({}, first))
    assert yes.intent == 'price'
    assert not yes.prefs_patch.get('awaiting_model_confirm')
    assert yes.prefs_patch.get('confirmed_model_handle') == confirmed
    assert '$' in yes.reply


def test_clear_model_name_skips_confirmation():
    reply = agent.respond('price of the OS-Pro Maestro')
    assert reply.intent == 'price'
    assert 'did you mean' not in reply.reply.lower()
    assert 'Maestro' in reply.reply


def test_model_confirm_no_asks_for_exact_name():
    first = agent.respond('price of the Duo chair')
    assert first.intent == 'model_confirm'
    no = agent.respond('no', prefs=merge({}, first))
    assert no.intent == 'unclear'
    assert 'exact name' in no.reply.lower()
    assert not no.prefs_patch.get('awaiting_model_confirm')

    bare = agent.respond('price of the Duo')
    assert bare.intent == 'model_confirm'
    assert 'did you mean' in bare.reply.lower()


def test_feature_answer_before_interview_even_with_pending_recommendation():
    prefs = merge({}, agent.respond('Recommend a chair'))
    reply = agent.respond('Does Titan TP-Epic 4D have foot rollers?', prefs=prefs)
    assert reply.intent == 'specs'
    assert '3 spinning reflexology massage rollers' in reply.reply
    assert reply.reply.index('Foot/calf roller') < reply.reply.index('Full quick specs')


def test_showroom_question_answers_location_for_saved_model():
    reply = agent.respond('Where to try this chair before buying', prefs={'pending_primary': 'Osaki Maestro LE 2.0'})
    assert 'Carrollton' in reply.reply
    assert reply.intent == 'prepurchase_policy'
    assert 'Full quick specs' not in reply.reply


def test_exact_constraints_retained_across_short_answers():
    first = agent.respond('I need 4D for 350 lb with deep tissue')
    prefs = merge({}, first)
    second = agent.respond('6 ft 2', prefs=prefs)
    prefs = merge(prefs, second)
    third = agent.respond('lower back', prefs=prefs)
    rec = third.prefs_patch['recommend_prefs']
    assert rec['weight_lb'] == '350'
    assert rec['mechanism'] == '4D'
    assert rec['intensity'] == 'Strong'
    assert rec['height_in'] == '74'
    assert third.products
    for product in third.products:
        assert product['specs']['massage_mechanism'] == '4D'
        assert product['fit']['maximum_user_weight_lb'] >= 350
    assert "6'2\" is within the 5'0\"–6'2\" design range of our standard chairs" in third.reply
    assert 'mechanism label alone' in third.reply


def test_budget_is_hard_cap_in_casebook_and_catalog():
    reply = agent.respond('I am 5 ft 10, 220 lb, need lower back relief; budget up to $3500')
    assert reply.products
    assert all(product['price_usd'] <= 3500 for product in reply.products)
    assert 'Value (under ~$3k)' not in reply.reply
    products = recommend(RecommendationRequest(height_in=70, budget_usd=3500, focus_areas=['back']))
    assert products and all(product.price_usd <= 3500 for product in products)


def test_explicit_corrections_replace_saved_fit_and_budget():
    first = agent.respond('I am 6 ft 2, 220 lb, need lower back massage with a $7000 budget')
    prefs = merge({}, first)
    corrected = agent.respond('Actually I am 5 ft 8, 350 lb, my budget is now $3500; require 4D', prefs=prefs)
    rec = corrected.prefs_patch['recommend_prefs']
    assert rec['height_in'] == '68'
    assert rec['weight_lb'] == '350'
    assert rec['budget_max_usd'] == '3500'
    assert rec['height'].startswith('Average')
    assert rec['weight'] == '301+ lb'
    assert all(p['price_usd'] <= 3500 and p['fit']['maximum_user_weight_lb'] >= 350 for p in corrected.products)


def test_live_price_recheck_rejects_over_budget_stock_fallback(monkeypatch):
    product = resolve_product('Titan TP-Epic 4D')
    monkeypatch.setattr(agent, 'fetch_stock_many', lambda *a, **k: {product.handle: SimpleNamespace(in_stock=True, price_usd=8000)})
    assert agent._choose_tier_pick([(product.display_name, '', 999)], domain='osakiusa.com', prefer_compact=False, prefs={'budget_max_usd': '4000'}) is None


def test_unknown_or_insufficient_capacity_is_not_a_safe_match():
    products = recommend(RecommendationRequest(weight_lb=700, free_text='4D'))
    assert products == []
    reply = agent.respond('I am 6 ft 2, 700 lb, need 4D and lower back massage')
    assert reply.products == []
    assert '700 lb' in reply.reply
    assert reply.flow_stage == 'recommend_nofit'


def test_catalog_fallback_keeps_saved_doorway_after_short_answer(monkeypatch):
    monkeypatch.setattr(agent, 'cases_available', lambda *a, **k: False)
    prefs = {'awaiting_recommend': True, 'recommend_prefs': {
        'height': 'Average (5\'4"–5\'11")', 'height_in': '70',
        'weight': '181–220 lb', 'space': 'Narrow Doorway',
        'doorway_in': '25', 'doorway_fit': 'assembled',
        'mechanism': '4D', 'budget_max_usd': '7000',
    }}
    reply = agent.respond('lower back', prefs=prefs)
    assert reply.prefs_patch['recommend_prefs']['doorway_in'] == '25'
    assert all(p['fit']['doorway_assembled_in'] is not None and p['fit']['doorway_assembled_in'] <= 25 for p in reply.products)
    if not reply.products:
        assert reply.flow_stage == 'recommend_nofit'
        assert '25' in reply.reply


def test_old_tier_selection_cannot_bypass_corrected_budget():
    first = agent.respond('I am 5 ft 10 and need lower back massage')
    prefs = merge({}, first)
    prefs['recommend_prefs']['budget_max_usd'] = '1000'
    reply = agent.respond('', payload='tier:1', prefs=prefs)
    assert not reply.products
    assert not reply.prefs_patch['pending_tier_picks']
    assert '1,000' in reply.reply


def test_compare_recommendation_rejects_both_over_budget():
    left = resolve_product('Titan TP-Epic 4D')
    right = resolve_product('Osaki Duke XL 4D')
    prefs = {'pending_compare_pair': [left.handle, right.handle], 'recommend_prefs': {
        'height': 'Average (5\'4"–5\'11")', 'goal': 'Lower Back', 'budget_max_usd': '1000',
    }}
    reply = agent._compare_recommend_reply('which is better for me?', prefs=prefs)
    assert not reply.products
    assert '1,000' in reply.reply


def test_typo_never_silently_switches_to_cheaper_mechanism():
    reply = agent.respond('why is Pinnacle 5d duffle so expensive?', prefs={'pending_primary': 'Osaki Pinnacle 5D DuoFlex'})
    assert not any('LE 2D' in p['model'] for p in reply.products)
    assert '3,999' not in reply.reply
    if not reply.products:
        assert 'which model' in reply.reply.lower()


def test_three_models_are_shown_side_by_side_instead_of_false_missing_catalog():
    reply = agent.respond('Compare Escape Duo, Pinnacle 5D and Vanguard')
    assert all(name in reply.reply for name in ('Escape Duo', 'Pinnacle 5D', 'Vanguard'))
    assert 'Pick any two' in reply.reply
    assert 'not on' not in reply.reply


@pytest.mark.parametrize('message', ['I need a human', 'My remote is not working', 'Where is my order?'])
def test_showroom_wait_cannot_consume_task_interrupt_as_time(message):
    reply = agent.respond(message, prefs={'awaiting_showroom_window': True})
    assert not reply.prefs_patch.get('awaiting_showroom_window')
    assert not reply.prefs_patch.get('awaiting_showroom_email')
    assert reply.prefs_patch.get('pending_showroom_window') == ''
    assert 'best email' not in reply.reply.lower()


def test_menu_and_cancel_clear_showroom_capture():
    prefs = {'awaiting_showroom_window': True, 'awaiting_showroom_email': True}
    reply = agent.respond('', payload='menu', prefs=prefs)
    assert not reply.prefs_patch['awaiting_showroom_window']
    assert not reply.prefs_patch['awaiting_showroom_email']
    reply = agent.respond('cancel that', prefs=prefs)
    assert not reply.prefs_patch['awaiting_showroom_window']


def test_actual_day_time_still_advances_showroom_request():
    reply = agent.respond('next Friday at 3 pm', prefs={'awaiting_showroom_window': True})
    assert reply.prefs_patch['awaiting_showroom_email'] is True
    assert reply.prefs_patch['pending_showroom_window'] == 'next Friday at 3 pm'


def test_repeated_unresolved_question_stops_interview_loop():
    first = agent.respond('recommend a chair')
    prefs = merge({}, first)
    second = agent.respond('recommend a chair', prefs=prefs)
    assert second.handoff
    assert second.handoff_reason == 'repeated_unresolved'
    assert 'user height' not in second.reply.lower()


def test_intensity_settings_are_not_invented():
    reply = agent.respond('How strong is Titan TP-Epic 4D?')
    assert '3 of 5' not in reply.reply
    assert 'typically 5' not in reply.reply
    assert 'push deeper' not in reply.reply


def test_constraint_parser_correction_negation_and_decimal_budget():
    parsed = extract_constraints('actually 5 ft 8, 350 lb, budget $3.5k, 4D, not strong', {'weight_lb': '220'})
    assert parsed['height_in'] == '68'
    assert parsed['weight_lb'] == '350'
    assert parsed['budget_max_usd'] == '3500'
    assert parsed['intensity'] == 'Gentle'
    assert not extract_constraints('I am 5 ft 18').get('height_in')
    assert extract_constraints('I have a 30 inch doorway')['doorway_in'] == '30'
    plural_doors = extract_constraints('My doors are 29" wide, what can I do')
    assert plural_doors['doorway_in'] == '29'
    assert plural_doors.get('space') == 'Narrow Doorway'
    assert extract_constraints('My budget is $3500, but this chair costs $8499')['budget_max_usd'] == '3500'
    assert extract_constraints('3D instead of 4D', {'mechanism': '4D'})['mechanism'] == '3D'
    assert not product_constraint_issues(resolve_product('Titan TP-Epic 4D'), {'doorway_in': 'skip'})
