"""Production Sales chats where a reply ignored the turn before it."""
from __future__ import annotations

import pytest

from script.quality_v4_product import SalesLog
from script.simulate_chatbot_quality import offline_api
from sales_turn_context import interview_note, is_closing, unknown_referent_question

_MENU = 'I can help with a recommendation, a price, specs, stock, or shipping'


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('WARRANTY_REQUIRE_CHAT_EMAIL', '0')
    with offline_api() as api:
        yield api
        assert not api.attempted_external_delivery


def _chat(client, name, *messages):
    log = SalesLog(client, f'turn-context-{name}')
    assert log.setup_ok
    return [log.say(message) for message in messages]


def test_thanks_after_contacts_closes_instead_of_reopening_the_menu(client):
    contacts, closing = _chat(client, 'thanks', 'What is your phone number?', 'THANK YOU! i will call')
    assert 'policy.contact' in contacts['tools_used']
    assert 'context.closing' in closing['tools_used']
    assert closing['reply'].startswith("You're welcome!")
    assert _MENU not in closing['reply']


@pytest.mark.parametrize('message', ['thanks', 'Thank you so much!', "ok thanks, I'll call them tomorrow"])
def test_goodbyes_close(client, message):
    (reply,) = _chat(client, 'bye', message)
    assert 'context.closing' in reply['tools_used']


def test_thanks_with_a_fault_still_goes_to_warranty(client):
    (reply,) = _chat(client, 'thanks-fault', 'thanks but the remote is not working')
    assert 'context.closing' not in reply['tools_used']
    assert reply['intent'] == 'warranty_redirect'


@pytest.mark.parametrize('message', [
    'thanks, how much is the Maestro?', 'no thanks', 'Thanks. Can you compare two chairs?',
    'thank you, but I want a refund',
])
def test_a_goodbye_with_a_request_or_decline_is_not_a_closing(message):
    assert not is_closing(message)


def test_where_can_i_call_after_haul_away_gets_the_contacts(client):
    policy, follow_up = _chat(client, 'haul-call', 'Do you take away my old chair when you deliver?', 'where can I call')
    assert 'policy.trade_in' in policy['tools_used']
    assert 'policy.contact' in follow_up['tools_used']
    assert 'ext. 2' in follow_up['reply'] and 'ext. 3' in follow_up['reply']


@pytest.mark.parametrize('message', ['what number should I call', 'Can I call you?', 'Who do I call about delivery?'])
def test_call_questions_get_the_contacts(client, message):
    (reply,) = _chat(client, 'call', message)
    assert 'policy.contact' in reply['tools_used']


def test_who_do_i_call_about_a_fault_stays_with_warranty(client):
    (reply,) = _chat(client, 'call-fault', 'Who do I call, my chair stopped working')
    assert reply['intent'] == 'warranty_redirect'
    assert 'policy.contact' not in reply['tools_used']


def test_fit_question_about_it_asks_the_model_then_answers_the_height(client):
    ask, answer = _chat(client, 'fit', 'Does it fit someone 6\'3"?', 'Osaki OS-Highpointe 4D')
    assert 'context.ask_model' in ask['tools_used']
    assert 'Which chair are you looking at?' in ask['reply']
    assert 'context.pending_answer' in answer['tools_used']
    assert 'for 6\'3", our XL line' in answer['reply']


@pytest.mark.parametrize('message', [
    'So is that appointment confirmed now?', 'Is it possible to pay with PayPal?',
    'Does it ship to Canada?', 'how much is it?', 'Is it open on Sunday?',
])
def test_pronoun_questions_that_are_not_about_chair_fit_keep_their_route(message):
    assert not unknown_referent_question(message, has_focus=False)


def test_pronoun_question_with_a_viewed_or_named_chair_is_answered_directly():
    assert not unknown_referent_question('Does it fit someone 6\'3"?', has_focus=True)
    assert not unknown_referent_question('Is it still under warranty? I bought my chair last year', has_focus=False)


def test_interview_says_what_a_different_answer_filled(client):
    _, second = _chat(client, 'interview', 'I want a chair under $2000 with SL-track', 'lower back pain')
    assert "Got it, I've noted **Lower Back**." in second['reply']
    assert 'context.interview_repeat' in second['tools_used']


def test_interview_says_when_an_answer_did_not_fit(client):
    _, second = _chat(client, 'interview-garbled', 'I want a chair under $2000 with SL-track', ',2,34,5')
    assert "Sorry, I couldn't read that as a height." in second['reply']


def test_interview_note_skips_numeric_fields():
    note = interview_note('height', {}, {'height_in': '73', 'goal': 'Neck', 'budget_max_usd': '2000'})
    assert note == "Got it, I've noted **Neck, under $2,000**."
