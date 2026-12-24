"""Turns the intent classifier cannot read one message at a time.

These cover a goodbye after an answer, a pronoun with nothing to point at, and
an interview answer that filled a different question than the one asked.
"""
from __future__ import annotations

import re
from typing import Optional

_CLOSING_TOKEN_RE = re.compile(
    r"\b(?:thanks?|thank\s*(?:you|u)|thx|ty|tysm|appreciate(?:\s+it)?|"
    r"i(?:'?ll|\s+will)\s+(?:call|phone|ring|email|e-mail|contact|reach\s+out|give\s+(?:them|you|it)\s+a\s+call)|"
    r"will\s+(?:call|email|contact)|that'?s\s+all|that\s+is\s+all|bye|goodbye|"
    r"have\s+a\s+(?:good|great|nice)\s+(?:day|night|evening|weekend))\b",
    re.I,
)
# A goodbye that also asks for something is a new request, not a goodbye.
_CLOSING_BLOCKER_RE = re.compile(
    r"\?|\b(?:but|however|also|although|how|what|when|where|which|who|why|"
    r"can\s+(?:you|i)|could\s+you|would\s+you|do\s+you|does|is\s+there|are\s+there|"
    r"price|cost|need|want|order|recommend|compare|broken|stopped|not\s+working|"
    r"problem|issue|error|refund|cancel|return|warranty|repair|help\s+me)\b",
    re.I,
)
_DECLINE_START_RE = re.compile(r"^\s*(?:no|nope|nah|not\s+now)\b", re.I)


def is_closing(message: str) -> bool:
    """True for "thanks, I'll call them" and the like, with no new request in it."""
    raw = (message or "").strip()
    if not raw or len(raw.split()) > 14:
        return False
    if _DECLINE_START_RE.match(raw) or _CLOSING_BLOCKER_RE.search(raw):
        return False
    return bool(_CLOSING_TOKEN_RE.search(raw))


def closing_reply(message: str):
    from sales_agent import INTENT_GREETING, SalesReply

    follow_up = re.search(r"\b(?:call|phone|ring|email|e-mail|contact|reach\s+out)\b", message or "", re.I)
    copy = ("You're welcome! If anything else comes up before or after you reach out, just type it here."
            if follow_up else "You're welcome! If anything else comes up, just type it here.")
    return SalesReply(reply=copy, intent=INTENT_GREETING, tools_used=["context.closing"],
                      prefs_patch={"awaiting_recommend": False}, flow_stage="menu")


# "Does it fit…?" with no chair named, viewed or recommended earlier.
# "this"/"that" must stand for the chair: "is that appointment confirmed?" is not about one.
_UNKNOWN_REFERENT_RE = re.compile(
    r"\b(?:does|is|will|would|can|could|did|has)\s+(?:it|(?:this|that)(?=\s*[?.!]|\s+(?:chair|model|one)\b))\b|"
    r"\b(?:use|using|sit\s+in)\s+(?:it|this|that)\b(?=\s*(?:[?.!,]|$)|\s+(?:chair|model|one|effectively|safely|comfortably|well|if|with)\b)|"
    r"\b(?:this|that)\s+(?:chair|model|one)\b|\bfor\s+(?:it|this|that)\s*[?.!]",
    re.I,
)
# Only body-fit and massage questions need the chair named; payment, hours or
# shipping questions about "it" are answered by their own routes.
_CHAIR_ATTRIBUTE_RE = re.compile(
    r"\b(?:fit|fits|tall|height|short|weigh\w*|heavy|lbs?|pounds|good\s+for|help\s+with|back|neck|shoulders?|"
    r"feet|foot|calf|legs?|massage|heat\w*|zero\s+gravity|track|airbags?|recline|size|dimensions?|wide|width|"
    r"strong|intensity|gentle|deep)\b|\d\s*'\s*\d",
    re.I,
)
# "My wife" is who the chair is for, not a sign that the shopper already owns one.
_OWNED_RE = re.compile(
    r"\b(?:my|our)\b(?!\s+(?:\w+\s+)?(?:wife|husband|spouse|partner|mom|mother|dad|father|parents?|son|daughter|"
    r"brother|sister|grand\w+|girlfriend|boyfriend|height)\b)|\bmine\b|\b(?:bought|purchased|received|delivered|own)\b", re.I)
_HEIGHT_MENTION_RE = re.compile(r"\b(?:fit|tall|height|short)\b|\d\s*'\s*\d|\b\d\s*(?:ft|feet|foot)\b", re.I)


def unknown_referent_question(message: str, *, has_focus: bool) -> bool:
    """A shopping question about "it" when no chair is in the conversation yet."""
    raw = (message or "").strip()
    if has_focus or not raw or _OWNED_RE.search(raw):
        return False
    return bool(_UNKNOWN_REFERENT_RE.search(raw) and _CHAIR_ATTRIBUTE_RE.search(raw))


def ask_which_model_reply(message: str):
    from sales_agent import INTENT_SPECS, QuickReply, SalesReply
    from sales_constraints import extract_constraints
    from sales_height import STANDARD_RANGE, XL_RANGE, height_guidance, outside_published_range, saved_heights

    copy = "Which chair are you looking at? Type its name and I'll answer for that model."
    heights = list(saved_heights(extract_constraints(message or "")).values())
    outside = bool(heights) and outside_published_range(heights)
    if heights:
        copy = " ".join(height_guidance(value) for value in heights) + "\n\n" + copy
    elif _HEIGHT_MENTION_RE.search(message or "") and not re.search(
            r"\b(?:door\w*|hall\w*|stairs?|room|space|wide|width|inches)\b", message or "", re.I):
        copy = (f"Our standard chairs are designed for users **{STANDARD_RANGE}** and our XL line for "
                f"**{XL_RANGE}**. {copy}")
    return SalesReply(
        reply=copy,
        intent=INTENT_SPECS,
        tools_used=["context.ask_model", *(["catalog.height_outside_range"] if outside else [])],
        quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"),
                       QuickReply(label="See all models", payload="list"),
                       QuickReply(label="Talk to a human", payload="human")],
        prefs_patch={"pending_attribute_question": (message or "").strip()[:500]},
    )


# Customer-readable answers saved by the interview; numeric twins are skipped.
_NOTED_KEYS = ("height", "weight", "goal", "intensity", "foot", "space")


def interview_note(asked: str, before: dict, after: dict) -> str:
    """Lead-in when the interview asks the same question again.

    Say what the answer did fill, or that it did not fit, so a repeated prompt
    never reads as if the customer was not heard.
    """
    before, after = before or {}, after or {}
    noted = [str(after[key]) for key in _NOTED_KEYS
             if after.get(key) and str(after[key]) != str(before.get(key) or "")]
    budget = str(after.get("budget_max_usd") or "")
    if budget.isdigit() and budget != str(before.get("budget_max_usd") or ""):
        noted.append(f"under ${int(budget):,}")
    if noted:
        return "Got it, I've noted **" + ", ".join(noted) + "**."
    label = {"height": "height", "weight": "weight range", "goal": "main focus",
             "intensity": "intensity", "foot": "foot and calf preference", "space": "space limit"}.get(asked, "answer")
    return f"Sorry, I couldn't read that as a {label}."
