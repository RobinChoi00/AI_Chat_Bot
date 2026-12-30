"""Deterministic warranty common-question answers."""

import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

from warranty_common_questions import (  # noqa: E402
    is_sales_bound_opening_question,
    looks_like_factual_common_question,
    try_answer_common_question,
    try_confusion_common_question,
    try_factual_common_question,
)
from warranty_side_questions import (  # noqa: E402
    _looks_like_valid_workflow_answer,
    try_answer_side_question,
)


_MENU = {
    "node_id": "issue_type",
    "type": "question",
    "prompt": "Which area do you need help with: setup, delivery, or a chair malfunction?",
    "options": [
        {"answer_key": "installation", "label": "Installation Issue"},
        {"answer_key": "delivery", "label": "Delivery Issue"},
        {"answer_key": "defect", "label": "Defect / Malfunction"},
    ],
}

_INTENT = {
    "node_id": "delivery_intent_q",
    "type": "question",
    "prompt": "How can we help with your delivery today?",
    "options": [
        {"answer_key": "status_check", "label": "Check delivery / tracking status"},
        {"answer_key": "damage_issue", "label": "Damage or a problem with the delivery"},
    ],
}

_INSTRUCTION = {
    "node_id": "defect_power_recline_move_q",
    "type": "instruction",
    "prompt": "When you turn the chair OFF, does the non-functioning recline part move back?",
    "options": [
        {
            "answer_key": "moves_on_off",
            "label": "Yes, it moves back to its default position when powered off",
        },
        {"answer_key": "stays_stuck", "label": "No, it stays stuck in its current position"},
    ],
}

_HEATING = {
    "node_id": "defect_heating_which",
    "type": "question",
    "prompt": "Which heating issue best describes your situation?",
    "options": [
        {"answer_key": "not_heating", "label": "Heating does not warm up at all"},
        {"answer_key": "too_hot", "label": "Heat feels too hot or uneven"},
    ],
}

_OTHER = {
    "node_id": "delivery_other_problem_q",
    "type": "question_text",
    "prompt": "Please briefly describe the delivery problem so our team can help.",
    "answer_key": "other_delivery_problem_description",
}


class _Ticket:
    domain = "osakiusa.com"

    def get_collected(self):
        return {}


@pytest.mark.parametrize("text", [
    "how long is the warranty?",
    "is this covered under warranty?",
    "will you replace my chair?",
    "I want a refund",
    "can I return it?",
    "how much does a repair cost?",
    "do I need to pay for shipping parts?",
    "when will a technician come?",
    "what is your phone number?",
    "where do I find the model number?",
    "can you just send me a new remote?",
    "how long will this take?",
    "what's the status of my case?",
])
def test_factual_questions_are_answered_without_generic_fallback(text):
    msg = try_answer_side_question(
        node=_INTENT,
        answer=text,
        model_name="OS-4000T",
        issue_type="delivery",
        turns=[],
        ticket=_Ticket(),
    )
    assert msg is not None
    assert "don't have a specific answer" not in msg
    assert "wasn't fully sure" not in msg
    assert "How can we help with your delivery today?" in msg


def test_opening_questions_answer_the_sentence():
    doorway = try_factual_common_question(
        _MENU,
        "Can I disassemble the arm panels of a Titan 4D Advent Chair in order to get it through a doorway?",
        ticket=_Ticket(),
    )
    assert doorway is not None
    assert "doorway" in doorway.lower()
    assert "installation video" not in doorway.lower()

    manual = try_factual_common_question(_MENU, "4D Orion Duo PDF manual", ticket=_Ticket())
    assert manual is not None
    assert "otasupport.com" in manual
    assert "can't attach a PDF" in manual

    tech = try_factual_common_question(
        _MENU,
        "If I have an issue do you have technicians that will come to the house",
        ticket=_Ticket(),
    )
    assert tech is not None
    assert "technician" in tech.lower()
    assert "can't promise a technician visit" in tech

    shipped = try_factual_common_question(
        _MENU,
        "Are any of the chairs shipped unassembled?",
        ticket=_Ticket(),
    )
    assert shipped is not None
    assert "assembly is not included" in shipped.lower()
    assert "order number" not in shipped.lower()

    height = try_factual_common_question(
        _MENU,
        "What's the minimum height for the Osaki Nova II 3D+ and Ventura 3D+?",
        ticket=_Ticket(),
    )
    assert height is not None
    assert "published" in height.lower()
    assert "installation video" not in height.lower()
    assert "won't invent a user-height limit" in height

    fast = try_factual_common_question(
        _MENU, "After placing order how fast will i get it?", ticket=_Ticket(),
    )
    assert fast is not None
    assert "up to 2 weeks" in fast.lower()
    assert "which area do you need help with" not in fast.lower()

    pieces = try_factual_common_question(
        _MENU,
        "Titan Pro 4D Astro is 30.5 inches wide assembled. What are the unassembled dimensions?",
        ticket=_Ticket(),
    )
    assert pieces is not None
    assert "don't have a published unassembled" in pieces.lower()
    assert "standing width" in pieces.lower()
    assert "not the size in pieces" in pieces.lower()

    part = try_factual_common_question(
        _MENU,
        "I am seeking a paid parts-only purchase of one footrest D-clip",
        ticket=_Ticket(),
    )
    assert part is not None
    assert "sales" in part.lower()
    assert "can't attach a pdf" not in part.lower()

    box = try_factual_common_question(_MENU, "what is in the box", ticket=_Ticket())
    assert box is not None
    assert "won't guess the pieces" in box.lower()

    mexico = try_factual_common_question(
        _MENU, "Costo ya en mexico con envio", ticket=_Ticket(),
    )
    assert mexico is not None
    assert "mexico" in mexico.lower()
    assert "don't have a published" in mexico.lower()


def test_warranty_length_cites_published_page_and_does_not_approve():
    msg = try_factual_common_question(
        _MENU, "how long is the warranty?", ticket=_Ticket(),
    )
    assert msg is not None
    assert "osakiusa.com/pages/warranty" in msg
    assert "cannot confirm or approve" in msg
    assert "888-848-2630" in msg
    assert "year 1 covering parts and labor, and years 2 and 3 covering parts only" in msg
    # Published extended terms: labor stops at year 2 (4-year) or year 3 (5-year).
    assert "4-year plan covers parts and labor for 2 years and parts for 4" in msg
    assert "5-year plan covers parts and labor for 3 years and parts for 5" in msg
    assert "structural" not in msg.lower()


def test_replace_and_send_part_are_not_approved():
    for text in ("will you replace my chair?", "can you just send me a new remote?"):
        msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
        assert msg is not None
        assert "cannot approve" in msg
        assert "888-848-2630" in msg


def test_refund_points_to_sales_and_published_return_policy():
    msg = try_factual_common_question(_MENU, "I want a refund", ticket=_Ticket())
    assert msg is not None
    assert "ext. 2" in msg
    assert "pages/sales-policy" in msg
    assert "cannot start a return" in msg


def test_technician_timing_does_not_schedule():
    msg = try_factual_common_question(_INTENT, "when will a technician come?", ticket=_Ticket())
    assert msg is not None
    assert "Nothing has been scheduled" in msg
    assert not looks_like_factual_common_question("when will my chair arrive")


def test_instruction_option_label_is_a_workflow_answer():
    label = "Yes, it moves back to its default position when powered off"
    assert _looks_like_valid_workflow_answer(_INSTRUCTION, label) is True
    assert try_answer_side_question(
        node=_INSTRUCTION,
        answer=label,
        model_name="OS-4000T",
        issue_type="defect",
        turns=[],
    ) is None


def test_heat_label_is_a_workflow_answer():
    label = "Heat feels too hot or uneven"
    assert _looks_like_valid_workflow_answer(_HEATING, label) is True
    assert try_answer_side_question(
        node=_HEATING,
        answer=label,
        model_name="OS-4000T",
        issue_type="defect",
        turns=[],
    ) is None


def test_confusion_at_free_text_node_does_not_look_like_an_answer():
    msg = try_confusion_common_question(_OTHER, "I don't understand")
    assert msg is not None
    assert "briefly describe the delivery problem" in msg
    assert try_answer_side_question(
        node=_OTHER,
        answer="I don't understand",
        issue_type="delivery",
        turns=[],
    ) is not None


def test_korean_at_menu_stays_on_the_question():
    msg = try_answer_common_question(_MENU, "의자가 안 켜져요")
    assert msg is not None
    assert "영어" in msg
    assert "888-848-2630" in msg


def test_korean_description_of_a_delivery_problem_is_left_to_submit():
    assert try_confusion_common_question(_OTHER, "의자가 안 켜져요") is None
    assert try_answer_side_question(
        node=_OTHER,
        answer="의자가 안 켜져요",
        issue_type="delivery",
        turns=[],
    ) is None


def test_already_tried_is_acknowledged():
    msg = try_answer_side_question(
        node=_MENU,
        answer="I already tried that",
        issue_type="defect",
        turns=[],
    )
    assert msg is not None
    assert "already tried" in msg.lower()
    assert "wasn't fully sure" not in msg


def test_opening_questions_from_real_customer_turns_are_answered():
    cases = {
        "I am considering to buy the 4D + 3D Virtus chair and am wondering about the extended warranty. What does it cover and how would the repair (scheduled by the seller or me)?": (
            "cannot confirm or approve",
            "pages/warranty",
        ),
        "Does the $275 White Glove Delivery include full assembly and installation in my living room? Will the delivery team set up the chair, test that it works properly, and remove all packaging?": (
            "White Glove",
            "$275",
            "extra charges",
            "ext. 2",
        ),
        "How do you assemble a vera massage chair": (
            "otasupport.com",
            "setup",
        ),
        "How do I pair my chair with Bluetooth? My Bluetooth is set up on my ohone": (
            "Bluetooth",
            "remote or tablet",
        ),
        "Hello i purchased a massage chair back inApril 2, 2026. This purchse is FSA eligible. They need a receipt from. can you help": (
            "FSA",
            "ext. 2",
        ),
        "again.  havent bought anything yet.  Want to make sure that the tight hallway I have is ok for delivery.": (
            "narrowest",
            "published doorway",
            "model",
        ),
        "Want to make sure that the tight hallway I have is ok for delivery.": (
            "narrowest",
            "published doorway",
            "model",
        ),
        "Will the Osaki Oasis fit through a 32 inch hallway?": (
            "29",
            "assembled",
            "32",
        ),
        "Airbags on the calfs and the arms are absolutely too intense. I cannot find any way to lower the intensity.": (
            "will not inflate",
            "otasupport.com",
        ),
        "They are OVER inflating. They are too intense and I need to know how to lower the intensity": (
            "will not inflate",
            "otasupport.com",
        ),
        "how can i pay": (
            "Sales",
            "ext. 2",
            "Affirm",
            "checkout",
        ),
        "What payment methods do you accept?": (
            "Sales",
            "ext. 2",
            "Affirm",
        ),
        "Can I use Affirm financing?": (
            "Sales",
            "Affirm",
            "checkout",
        ),
        "Do yall have anything for 400 pounds or above?": (
            "Sales",
            "ext. 2",
            "Weight capacity",
        ),
        "in costco i see 4999 but here is different": (
            "Sales",
            "Price comparisons",
        ),
        "How long is shipping": (
            "up to 2 weeks",
            "up to 3 weeks",
            "shipping-handling",
        ),
        "Estimate shipping if I buy today": (
            "up to 2 weeks",
            "up to 3 weeks",
            "can't promise a specific calendar date",
        ),
        "if I buy today when will it arrive": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "shipping eta": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "how fast is shipping": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "how long does it take to get delivered": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "when can I get the chair if I purchase today": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "how long until it arrives if I buy": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "how long to receive after order": (
            "up to 2 weeks",
            "up to 3 weeks",
        ),
        "AI HealthPro what model it has": (
            "Sales",
            "Model features",
        ),
        "Where can I go to demo your chairs?": (
            "Sales",
            "Showroom",
        ),
    }
    for text, needles in cases.items():
        msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
        assert msg is not None, text
        lower = msg.lower()
        for needle in needles:
            assert needle.lower() in lower, (text, needle)
        assert "don't have a specific answer" not in lower
        assert "wasn't fully sure" not in lower
        if "white glove" not in text.lower():
            assert "$275" not in msg
        if any(
            token in text.lower()
            for token in (
                "white glove",
                "fsa",
                "hallway",
                "assemble",
                "pay",
                "affirm",
                "payment",
                "400 pounds",
                "costco",
                "shipping",
                "healthpro",
                "demo",
            )
        ):
            assert "which area do you need help with" not in lower
            assert is_sales_bound_opening_question(text)


def test_hallway_fit_uses_published_doorway_width_from_the_ticket_model():
    ticket = _Ticket()
    ticket.model_name = "OS-4000T"
    msg = try_factual_common_question(
        _MENU,
        "Want to make sure that the tight hallway I have is ok for delivery.",
        ticket=ticket,
    )
    assert msg is not None
    lower = msg.lower()
    assert "35" in msg
    assert "assembled" in lower
    assert "narrowest" in lower
    too_narrow = try_factual_common_question(
        _MENU,
        "Will the Osaki Oasis fit through a 28 inch hallway?",
        ticket=_Ticket(),
    )
    assert too_narrow is not None
    assert "wider" in too_narrow.lower()
    assert "28" in too_narrow.lower()


def test_install_help_is_not_an_assembly_how_to():
    text = "I need help installing the side panels."
    assert is_sales_bound_opening_question(text) is False
    assert try_factual_common_question(_MENU, text, ticket=_Ticket()) is None


def test_warranty_registration_and_accessory_fit_skip_issue_menu():
    register = "Do I need to register my massage chair to have the warranty?"
    accessory = "Does the grand duo aromodule fit the osaki platinum escape duo"
    fit_feel = (
        "It isnt squeezing enough because im small in the arms and shoulders"
    )
    for text, needles in (
        (register, ("won't invent", "registration", "warranty")),
        (accessory, ("sales", "accessory", "defective")),
        (fit_feel, ("will not inflate", "smaller or larger body", "otasupport.com")),
    ):
        assert is_sales_bound_opening_question(text) is True, text
        msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
        assert msg is not None, text
        lower = msg.lower()
        for needle in needles:
            assert needle.lower() in lower, (text, needle)
        assert "which area do you need help with" not in lower


def test_watts_question_skips_issue_menu():
    text = "Only I needs know how many watts is it"
    msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
    assert msg is not None
    assert "wattage" in msg.lower() or "power-draw" in msg.lower()
    assert "which area do you need help with" not in msg.lower()


def test_bluetooth_pairing_failure_is_not_a_how_to_faq():
    failures = (
        "The chair's Bluetooth will not pair with my phone.",
        "My chair's Bluetooth cannot connect to my phone.",
        "I need help with a Bluetooth connection fault.",
    )
    for text in failures:
        assert looks_like_factual_common_question(text) is False, text
        assert try_factual_common_question(_MENU, text, ticket=_Ticket()) is None, text


def test_repair_payment_is_not_checkout_sales_faq():
    text = "How much will I pay for a repair?"
    assert is_sales_bound_opening_question(text) is False
    msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
    assert msg is not None
    lower = msg.lower()
    assert "won't quote a repair cost" in lower or "repair cost" in lower
    assert "affirm" not in lower


def test_send_part_at_problem_type_is_not_treated_as_remote_option():
    node = {
        "node_id": "defect_problem_type",
        "type": "question",
        "prompt": "What type of problem are you experiencing?",
        "options": [
            {"answer_key": "remote", "label": "Remote / controller issue"},
            {"answer_key": "power", "label": "Power issue"},
        ],
    }
    assert _looks_like_valid_workflow_answer(node, "can you just send me a new remote?") is False
    msg = try_answer_side_question(
        node=node,
        answer="can you just send me a new remote?",
        issue_type="defect",
        turns=[],
    )
    assert msg is not None
    assert "cannot approve" in msg
    assert "Remote / controller" not in msg or "cannot approve" in msg


_OWNED_FAULT_REPORT = (
    "Titan TI Reflex 3D massage chair. It worked properly on the first day. However, the following day, "
    "when we plugged it in and tried to use it, the chair started beeping repeatedly, and the Pulse and "
    "On/Off buttons on the remote control began flashing simultaneously. When we try to operate the chair, "
    'it responds with a voice message saying "Cannot operate." The chair does not move at all. Could you '
    "please help us troubleshoot and resolve this issue?"
)


@pytest.mark.parametrize("text", [
    _OWNED_FAULT_REPORT,
    "When I try to turn on the chair nothing happens.",
    "Every time we try to use the chair it shuts off.",
    "The chair keeps beeping and the remote is blinking.",
])
def test_owned_chair_fault_using_try_is_not_a_showroom_demo_question(text):
    assert not is_sales_bound_opening_question(text)
    msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
    assert msg is None or "showroom" not in msg.lower()


@pytest.mark.parametrize("text", [
    "Where can I go to demo your chairs?",
    "Can I try the chair before buying?",
    "Is there a showroom near me where I can test a model?",
    "Is there a local dealer?",
])
def test_real_demo_questions_still_go_to_sales(text):
    msg = try_factual_common_question(_MENU, text, ticket=_Ticket())
    assert msg is not None and "Showroom / dealer demos" in msg
