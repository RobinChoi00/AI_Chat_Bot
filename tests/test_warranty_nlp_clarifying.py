"""Tests for did-you-mean clarifying helpers."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import warranty_nlp as nlp  # noqa: E402


def test_power_on_does_not_suggest_a_dead_outlet():
    options = [
        {"answer_key": "outlet_no_power", "label": "The wall outlet has no power"},
        {"answer_key": "clicking_sound", "label": "Heard a clicking sound when toggling the back switch"},
    ]
    hit = nlp.suggest_closest_option(
        options,
        "chair has power but the remote control screen is blank",
    )
    assert hit is None or hit.get("answer_key") != "outlet_no_power"
    msg = nlp.build_clarifying_workflow_message(
        {"type": "question", "prompt": "Check the power steps.", "options": options},
        "chair has power but the remote control screen is blank",
    )
    assert "wall outlet has no power" not in msg.lower()


def test_trapping_error_is_a_defect_and_a_saved_symptom():
    assert nlp.interpret_issue_type("Keeps saying trapping error") == "defect"
    assert nlp.is_symptom_description("Sensor")
    assert nlp.is_symptom_description("Head neck area")
    assert not nlp.is_symptom_description("zzz totally unrelated phrase")


def test_disassemble_for_a_doorway_is_not_an_installation_guess(monkeypatch):
    monkeypatch.setattr(nlp, "_keyword_issue_type", lambda _text: None)
    monkeypatch.setattr(
        nlp,
        "_llm_json",
        lambda _prompt, **kwargs: {"issue_type": "installation", "confidence": "high"},
    )
    assert nlp.interpret_issue_type(
        "Can I disassemble the arm panels to get it through a doorway?"
    ) is None


def test_suggest_closest_option_by_label_fragment():
    options = [
        {"answer_key": "air", "label": "Air / Inflation not working"},
        {"answer_key": "power", "label": "Power issue"},
    ]
    hit = nlp.suggest_closest_option(options, "my chair has inflation problem")
    assert hit is not None
    assert hit.get("answer_key") == "air"


def test_clarifying_includes_did_you_mean():
    node = {
        "type": "question",
        "prompt": "What type of problem?",
        "options": [
            {"answer_key": "air", "label": "Air / Inflation not working"},
            {"answer_key": "power", "label": "Power issue"},
        ],
    }
    msg = nlp.build_clarifying_workflow_message(node, "inflation not working")
    assert "Did you mean" in msg
    assert "Air / Inflation" in msg
    assert "Yes — Air / Inflation" in msg
    assert "Power issue" not in msg


def test_suggestion_confirmation_phrases():
    assert nlp.is_suggestion_confirmation("yes")
    assert nlp.is_suggestion_confirmation("that's it")
    assert nlp.is_suggestion_rejection("nope")
    assert not nlp.is_suggestion_confirmation("yes the box was damaged")
