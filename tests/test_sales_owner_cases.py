"""Faults and existing orders that real customers wrote and the bot answered as shopping (2026-12-23)."""
from __future__ import annotations

import pytest

import sales_agent
from sales_agent import respond
from sales_intent import classify
from sales_owner_cases import existing_order_case, reports_owner_fault


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('SALES_AI_ANSWERS', '0')
    monkeypatch.setenv('SALES_INTENT_LLM', '0')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    monkeypatch.setattr(sales_agent, 'fetch_live_stock', lambda *a, **k: None)
    monkeypatch.setattr(sales_agent, 'fetch_stock_many', lambda *a, **k: {})


def _ask(message, prefs=None):
    return respond(message, prefs=prefs or {})


@pytest.mark.parametrize('text', [
    'Chair making loud noise',
    'I have fault 06,24,27 on my chair',
    'Fault 33 error',
    'received pro-vivant 5D massage chair. after turning on the chair, an error message appears "Fault 24"',
    "My Osaki chair is beep showing an error 50 code on it's screen and no longer works.",
    'I have a chair that is stating Error 6 the chair is an Al 3D Envy? Any chance you know what is wrong?',
    'Grand duo 4d+4d leaking air on right side',
    'osaki pro admiral 2 but the feet toller wont working. How to fixed this?',
    'I am having some issues with my chair bought from Costco',
    'issue with purchased product',
    'my chair makes noise, who do I contact',
    "the armchair reclines and extends the feet but it doesn't massage, it doesn't heat up",
    'I bought my Ador Allure last Dec and I would like it to be serviced. It is making a weird loud sound',
    'my massage chair was scheduled to be serviced 10/29 and it was rescheduled 3 times now',
    'Rolling issue',
])
def test_a_fault_goes_to_warranty_not_to_specs_or_the_interview(text):
    reply = _ask(text)
    assert reply.intent == 'warranty_redirect'
    assert 'Warranty' in reply.reply


def test_a_broken_part_request_goes_to_parts():
    reply = _ask('I have an Osaki First Class LE. I broke the arm that holds the control tablet. How can I get a new arm?')
    assert reply.intent == 'parts_technician'


@pytest.mark.parametrize('text', [
    'does the chair make loud noise',
    'is the massage chair noisy',
    'what if the remote stops working after 3 years?',
    'does the heater turn on automatically',
    'I have problems with my back, which chair is best?',
    'have trouble with the rollers hurting my upper back. What is the best model to have a gentler massage?',
    'the checkout page shows an error message',
    'No that will not work.',
    'will the Hamilton work for me',
])
def test_shopping_questions_are_not_faults(text):
    assert not reports_owner_fault(text)
    assert classify(text).label != 'warranty_redirect'


@pytest.mark.parametrize('text', [
    'Just checking on my order from the 3rd',
    'i ordered a chair 11/27 but i have not received any updates on shippping',
    'ordered a chair on nov 20',
    'Hi. Ordered a chair Nov 24 , paid . Have not received a delivery date yet',
    'Hi, Could you give me an ETA for order number OSK1234',
    'I want to know about my order osaki 4d optim?',
    'I purchased a chair last week. How long does it usually take to ship?',
    'My chair says shipped. How long now before delivered ?',
    'Ordered a Osaki Pro OS-4D PARAGON chair about a month ago, and was wondering about when I could expect it.',
    'I have ordered one. Where is it? Thanks!',
    'I never received my email on the invoice.',
    'I just ordered i did kot receieve confirmation email',
    'The delivery men took it back and said it was not going to work. sales said he will expedite the shipping of a new one',
])
def test_an_existing_order_goes_to_sales_with_the_order_answer(text):
    reply = _ask(text)
    assert reply.intent == 'order_status' and reply.handoff
    assert '+1-888-848-2630 ext. 2' in reply.reply


@pytest.mark.parametrize(('text', 'intent'), [
    ('I needcancell my order', 'cancel_refund'),
    ('How do I cancel and order that was placed by mistake?', 'cancel_refund'),
    ('I just bought this Osaki yoga it arrived today can i change it for another chair', 'cancel_refund'),
    ('hi there i was wondering if you could help me in making changes to my order', 'order_change'),
    ('I accidentally ordered titan pro cura I want to order the right chair for me', 'order_change'),
])
def test_order_changes_and_cancellations(text, intent):
    reply = _ask(text)
    assert reply.intent == intent and reply.handoff


@pytest.mark.parametrize('text', [
    "Please don't cancel my order. Compare the Vito and Epic instead",
    'I do not want to cancel my order, just compare chairs',
    'Who do I call about my order? It arrived damaged',
    'I need a replacement remote for my order.',
])
def test_negated_cancellations_and_damage_are_not_order_status(text):
    assert existing_order_case(text) is None


def test_a_price_drop_after_delivery_is_not_a_showroom_question():
    reply = _ask('We just received our chair yesterday and now I see it is on sale. Can we get the difference refunded?')
    assert 'support.price_adjustment' in reply.tools_used
    assert "can't adjust or refund" in reply.reply


def test_a_receipt_request_keeps_the_receipt_answer():
    reply = _ask('I purchased on June 19, 2026. a DUKE XL Order #OSKMC1111. I need a receipt for my purchase.')
    assert 'invoice or receipt' in reply.reply


@pytest.mark.parametrize('text', [
    'if I ordered the Osaki vibe 4D today when can I expect delivery?',
    'If I purchase a chair today, would it be delivered before December 23rd',
    'I want to place my order today, when will it arrive',
    'Do you offer 10% off my first order',
    'can I order a chair and pick it up',
])
def test_a_purchase_not_made_yet_is_not_an_existing_order(text):
    assert existing_order_case(text) is None
    assert _ask(text).intent != 'order_status'


@pytest.mark.parametrize('text', [
    'I am looking for service in Brighton michigan',
    'Is there a service provider located in or near Columbia, Missouri 65203',
    'where do you get repairs made?',
    'how do I get a Osaki chair repaired?',
])
def test_repair_service_questions_get_the_service_answer(text):
    assert 'policy.technical_service' in _ask(text).tools_used


@pytest.mark.parametrize('text', ['Customer service phone number', 'Hi, can I request for customer service support?',
                                  'What time does customer support open'])
def test_customer_service_gets_the_published_contacts(text):
    reply = _ask(text)
    assert 'policy.contact' in reply.tools_used and 'ext. 3' in reply.reply


def test_a_failed_discount_code_is_acknowledged():
    reply = _ask("I SIGNED UP FOR THE 10% OFF FIRST ORDER AND THE CODE THEY SENT ME DOESN'T WORK")
    assert reply.intent == 'discount' and "code isn't working" in reply.reply


def test_an_emailed_discount_code_is_not_a_follow_up_status():
    assert _ask('Received email with promise of secret discount code.').intent == 'discount'


@pytest.mark.parametrize('text', [
    'osaki 3d pro quest warranty',
    'Osaki OS-Pro 4D Encore warranty',
    'what is limited warranty',
    "I'm thinking of buying this chair at Costco, what is the manufacturers warranty",
    'does your osaki duomax se offer a warranty extension',
])
def test_a_buyer_asking_about_coverage_gets_the_terms(text):
    assert 'policy.warranty_terms' in _ask(text).tools_used


@pytest.mark.parametrize('text', ['I want to make a claim for warranty', 'How to activate warranty',
                                  'My question is for a warranty issue with a chair', 'warranty question for a chair I have'])
def test_owner_warranty_requests_still_go_to_warranty(text):
    assert _ask(text).intent == 'warranty_redirect'
