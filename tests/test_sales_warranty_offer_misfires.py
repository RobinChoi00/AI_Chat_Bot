"""Production Sales chats that got a Warranty submit offer for a non-repair question."""
from __future__ import annotations

import pytest

from script.quality_v4_product import SalesLog
from script.simulate_chatbot_quality import offline_api
from sales_intent import classify

_SUBMIT_OFFER = "Would you like me to submit it?"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('WARRANTY_REQUIRE_CHAT_EMAIL', '0')
    with offline_api() as api:
        yield api
        assert not api.attempted_external_delivery


def _chat(client, name, *messages):
    log = SalesLog(client, f'warranty-offer-misfire-{name}')
    assert log.setup_ok
    reply = None
    for message in messages:
        reply = log.say(message)
    return reply


@pytest.mark.parametrize('message', [
    'your phone lines are not working',
    'I called and nobody answers, is your phone down?',
    "I can't get through on the phone",
])
def test_unreachable_phone_line_gets_contacts_not_a_warranty_offer(client, message):
    reply = _chat(client, 'phone', message)
    assert _SUBMIT_OFFER not in reply['reply']
    assert 'contact.unreachable' in reply['tools_used']
    assert "couldn't get through" in reply['reply']
    assert 'ext. 2' in reply['reply'] and 'ext. 3' in reply['reply']


def test_app_availability_question_is_not_a_service_case(client):
    reply = _chat(client, 'app', 'Is there an osaki app?')
    assert _SUBMIT_OFFER not in reply['reply']
    assert reply['intent'] != 'warranty_redirect'
    assert 'routing.warranty' not in reply['tools_used']


def test_storefront_title_with_warranty_term_names_the_model(client):
    reply = _chat(client, 'title', 'IS THIS of for short height',
                  'Osaki OS-Highpointe 4D (Official 5 Yr Warranty)')
    assert _SUBMIT_OFFER not in reply['reply']
    assert reply['intent'] != 'warranty_redirect'
    assert 'OS-Highpointe 4D' in reply['reply']


@pytest.mark.parametrize('message', [
    'HOW DO I VERIFY WARRANTY HAS BEEN SUBMITTED FOR A PURCHASE FROM A DEALER?            1130126011',
    'Can I check my warranty status? I bought it from a dealer',
])
def test_warranty_on_file_question_gets_the_registration_answer(client, message):
    reply = _chat(client, 'registration', message)
    assert _SUBMIT_OFFER not in reply['reply']
    assert 'policy.warranty_registration' in reply['tools_used']
    assert "can't look up whether a warranty is on file" in reply['reply']


@pytest.mark.parametrize('message', [
    'My chair is not working',
    'My remote is not working and the screen is blank',
    'The Osaki app won\'t connect to my chair',
    'My Osaki app keeps disconnecting',
    'My chair is broken and nobody answers the warranty line',
])
def test_real_service_problems_still_offer_warranty_review(client, message):
    reply = _chat(client, 'fault', message)
    assert reply['intent'] == 'warranty_redirect', reply['reply']
    assert _SUBMIT_OFFER in reply['reply']


@pytest.mark.parametrize('message', [
    'Osaki OS-Highpointe 4D (Official 5 Yr Warranty)',
    'Osaki OS-Pro Maestro 4D - 3 Year Limited Warranty',
])
def test_title_warranty_term_alone_is_not_a_redirect(message):
    assert classify(message).label != 'warranty_redirect'


def test_warranty_question_without_a_title_term_still_redirects():
    assert classify('I need to use my warranty, the rollers are stuck').label == 'warranty_redirect'


@pytest.mark.parametrize('message', [
    'What does the 5 Yr Warranty cover?',
    'Is the 5 year warranty parts only?',
])
def test_extended_warranty_answer_matches_the_published_terms(client, message):
    reply = _chat(client, 'terms', message)
    assert 'policy.warranty_terms' in reply['tools_used']
    text = reply['reply']
    assert 'parts *and* labor for the first **3** years, parts for all **5** years' in text
    assert 'parts *and* labor for the first **2** years, parts for all **4** years' in text
    # The old line said extended plans add labor in the later years; they do not.
    assert 'later years' not in text


def test_warranty_answer_does_not_promise_frame_coverage(client):
    # The business does not offer a separate frame / structural framework warranty.
    reply = _chat(client, 'frame', 'How long is the warranty?')
    assert 'policy.warranty_terms' in reply['tools_used']
    assert 'framework' not in reply['reply'].lower()
    assert 'structural' not in reply['reply'].lower()
