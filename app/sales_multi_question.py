"""One message with several questions: "max weight? what does the warranty cover? what is the return policy?"

The readers each look for one topic, so the first match used to answer and the rest were dropped,
and "in-home service" beside a warranty question looked like a repair. Here every question is read
on its own and answered from the same published sources. What is not published is named, not skipped.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

_TOPICS = ("warranty_terms", "returns", "shipping", "white_glove", "financing", "trade_in", "refurbished", "lease", "showroom", "technical_service")
_SALES = "Sales at **1-888-848-2630 ext. 2**"
_QUESTION_START_RE = re.compile(
    r"^\W*(?:\d+[.)]\s*|and\s+|also,?\s+|hi\W+|hello\W+)*(?:what|which|how|who|when|where|why|is|are|does|do|can|could|will|would|any)\b", re.I)
MAX_SECTIONS = 5


def split_questions(message: str) -> list[str]:
    """The separate questions, in order. A statement stays out."""
    text = (message or "").replace("’", "'")
    pieces = [p.strip(" \t-•*") for p in re.split(r"(?<=[?])\s*|\n+|(?<=[.!;])\s+(?=[A-Z0-9])", text) if p and p.strip(" \t-•*")]
    return [p for p in pieces if p.endswith("?") or _QUESTION_START_RE.match(p) and not p.endswith(":") and len(p.split()) >= 3]


def _hypothetical(text: str) -> str:
    """"The return policy for a delivered chair" is a policy question, not a chair already bought."""
    return re.sub(r"\b(a|an|any|the)\s+(?:delivered|purchased|ordered)\s+chair\b", r"\1 chair", text, flags=re.I)


def _chair_answer(question: str, product, availability: Callable[[], str]) -> str:
    """Published facts of the named chair for one question, or an empty string."""
    from sales_height import STANDARD_RANGE, XL_RANGE, is_xl_line
    from sales_model_questions import _detail, _door_text, published_detail_answer
    from sales_spec_index import lookup_fit_spec

    fit = lookup_fit_spec(product.display_name)
    rows = []
    if re.search(r"\b(?:max\w*|user|person|support\w*|hold\w*)\b[^?]{0,30}\b(?:weight|lbs?|pounds?)\b|\bweight\s+(?:limit|capacity)|\bhow\s+(?:much|heavy)\b[^?]{0,20}\b(?:hold|support|person)", question, re.I):
        rows.append(f"- **Maximum user weight**: {fit.max_user_lb:g} lb" if fit and fit.max_user_lb else "- The maximum user weight isn't published for this chair.")
    if re.search(r"\bheight\b|\bhow\s+tall\b[^?]{0,25}\b(?:person|user|be|i)\b", question, re.I) and not re.search(r"\b(?:chair|seat|standing)\s+height\b", question, re.I):
        line, tall = ("XL", XL_RANGE) if is_xl_line(product) else ("standard", STANDARD_RANGE)
        rows.append(f"- **User height**: {tall}, the range published for the {line} chair line, not for this model alone")
    if re.search(r"\bdoor", question, re.I):
        rows.append(f"- **Minimum doorway**: {_door_text(product)}" if _door_text(product) else "- A doorway width isn't published for this chair.")
        if _TAKE_APART_RE.search(question):
            rows.append("- Which parts come off for a doorway isn't published" + ("." if fit and fit.door_dis_in else ", and neither is a width with parts removed."))
    if re.search(r"\b(?:price|cost|how\s+much\s+is)\b", question, re.I) and not re.search(r"\b(?:ship\w*|deliver\w*|return\w*|warrant\w*|install\w*|white)\b", question, re.I):
        rows.append(f"- **Price here**: ${product.price_usd:,.0f}" if product.price_usd else "- This store doesn't list a price for it.")
    if re.search(r"\bheat", question, re.I):
        heat = _detail(product, "Heating location")
        rows.append(f"- **Heating**: {heat}" if heat else "- The heating areas aren't published for this chair.")
    if re.search(r"\b(?:in\s+stock|available|availability|sold\s+out)\b", question, re.I):
        rows.append(f"- **Availability**: {availability()}")
    if re.search(r"\b(?:foot|feet)\s+rollers?\b", question, re.I):
        rollers = _detail(product, "Foot rollers (each side)") or str(product.foot_roller or "")
        rows.append(f"- **Foot rollers (each side)**: {rollers}" if rollers else "- The foot rollers aren't published for this chair.")
        if re.search(r"\badjust\w*|\bintensity\b|\bspeed\b|\bturn\w*\s+off\b", question, re.I):
            rows.append("- Whether the foot rollers adjust separately isn't published, so I won't guess.")
    if re.search(r"\bcal(?:f|ves)\b", question, re.I):
        for label in ("Calf roller or bumper", "Calf kneading", "Air cells: calf"):
            rows.append(f"- **{label}**: {_detail(product, label) or 'not listed'}")
    if re.search(r"\bair\s*(?:bags?|cells?|pressure)\b", question, re.I) and re.search(r"\b(?:lower|adjust\w*|reduce|pressure|intensity|strength|gentl\w*)\b", question, re.I):
        levels = _detail(product, "Air pressure intensity levels")
        rows.append(f"- **Air pressure intensity levels**: {levels}" if levels else "- Air pressure levels aren't published for this chair.")
    if re.search(r"\bcolou?rs?\b", question, re.I) and product.colors:
        rows.append(f"- **Colors listed**: {', '.join(product.colors)}")
    if not rows:
        detail = published_detail_answer(question, product)
        rows = detail.split("\n")[1:] if detail else []
    return "\n".join(rows)


def _short_white_glove(text: str) -> str:
    """The heading, the first three facts and the link; the rest is one click away beside other answers."""
    lines = text.split("\n")
    bullets = [line for line in lines if line.startswith("- ")][:3]
    return "\n".join([lines[0], *bullets, "", next((line for line in reversed(lines) if "http" in line), "")]).strip()


_TAKE_APART_RE = re.compile(r"\b(?:dis-?assembl\w*|re-?assembl\w*|detach\w*|remov(?:e|ed|al|able)|armrests?|side\s+panels?|technician)\b", re.I)


def _warranty_extras(question: str) -> str:
    notes = []
    if re.search(r"\byears?\s*(?:4|5|four|five)\b|\b(?:4th|5th|fourth|fifth)\s+year", question, re.I):
        notes.append("On the 5-year plan, years 4 and 5 cover parts only, so labor isn't covered in those years.")
    if re.search(r"\bshipping\b|\bfreight\b", question, re.I):
        notes.append("The published terms don't cover shipping expenses.")
    if re.search(r"\bin[\s-]?home\b|\btechnician\b", question, re.I):
        notes.append("I don't have a published line on in-home visits, so ask Warranty at **1-888-848-2630 ext. 3** before you buy.")
    return "\n\n".join(notes)


def multi_question_answer(message: str, products: list, *, domain: str, availability: Callable[..., str]) -> Optional[str]:
    """One section per question, or None when this isn't a pre-purchase message with several questions."""
    from sales_intent import _RETAILERS, classify, reports_product_fault
    from sales_owner_cases import existing_order_case, reports_owner_fault
    from sales_plain_questions import asks_for_part, asks_for_person
    from sales_published_answers import asks_for_manual, manual_answer
    from sales_policy import detect_topic, is_post_purchase, policy_answer, reports_owned_chair_problem

    message = _hypothetical((message or "").replace("’", "'"))
    questions = split_questions(message)
    if len(questions) < 3:
        return None
    if (is_post_purchase(message) or reports_owned_chair_problem(message) or reports_product_fault(message) or reports_owner_fault(message)
            or existing_order_case(message) or asks_for_part(message) or asks_for_person(message)):
        return None
    sections: dict[str, list[str]] = {}
    asked: dict[str, str] = {}
    missed: list[str] = []
    chairs: dict[str, list[str]] = {p.display_name: [] for p in products}
    topic = ""
    for question in questions:
        found = detect_topic(question)
        if asks_for_manual(question) and products:
            asked["manual"] = question
            sections.setdefault("manual", [])
            continue
        if found == "white_glove" and re.search(rf"\b(?:{_RETAILERS})\b", message, re.I):
            missed.append(question)  # Our delivery terms are for chairs bought from this store.
            continue
        if topic == "warranty_terms" and re.search(r"\b(?:excluded|covered|coverage|labor)\b", question, re.I) and found in {None, "technical_service"}:
            found = topic  # "What is excluded in years 4 and 5?" continues the warranty question.
        chair = {} if found in _TOPICS else {
            p.display_name: rows for p in products if (rows := _chair_answer(question, p, lambda p=p: availability(p)))}
        if found in _TOPICS or found == "limits" and not chair:
            topic = found
            asked[topic] = f"{asked.get(topic, '')} {question}".strip()
            sections.setdefault(topic, [])
        elif chair:
            topic = "chair"
            sections.setdefault("chair", [])
            for name, rows in chair.items():
                chairs[name].extend(row for row in rows.split("\n") if row not in chairs[name])
        else:
            coupon = classify(question).label == "discount"
            if coupon:
                asked["discount"] = f"{asked.get('discount', '')} {question}".strip()
                sections.setdefault("discount", [])
            else:
                missed.append(question)
    if "chair" not in sections and products and re.search(r"\bdoor(?:way)?s?\b", message, re.I):
        # The doorway is the point of the message even when no single question asks its width.
        sections["chair"] = []
        for p in products:
            chairs[p.display_name].append(_chair_answer("doorway", p, lambda p=p: availability(p)))
    if "chair" in sections:
        sections = {"chair": sections.pop("chair"), **sections}  # The chair's own facts come first.
    only_chair = set(sections) == {"chair"} and max(map(len, chairs.values())) >= 2
    if len(sections) < 2 and not only_chair or len(sections) > MAX_SECTIONS:
        return None
    out = []
    for name in sections:
        if name == "chair":
            out.extend(f"**{title}**\n" + "\n".join(facts) for title, facts in chairs.items() if facts)
        elif name == "manual":
            out.append("\n\n".join(["**Manual**", *(manual_answer(p.display_name, p.vendor or "") for p in products[:1])]))
        elif name == "discount":
            from sales_published_answers import coupon_lines

            out.append("**Discounts**\n\n" + "\n\n".join(coupon_lines(domain, asked[name])[:2]))
        else:
            # Beside other answers, delivery gets its short form: the windows and how the cost is quoted.
            text = policy_answer(name, domain, f"{asked[name]} How much is shipping?" if name == "shipping" else asked[name]) or ""
            if name == "shipping" and not text.startswith("**"):
                text = f"**Delivery**\n\n{text}"
            if name == "white_glove":
                text = _short_white_glove(text)
            extra = _warranty_extras(asked[name]) if name == "warranty_terms" else ""
            out.append(text + (f"\n\n{extra}" if extra else ""))
    if missed:
        listed = "\n".join(f"- {q[:160]}" for q in missed[:6])
        out.append(f"I don't have a published answer for {'this one' if len(missed) == 1 else 'these'}, and {_SALES} can check"
                   + (" (Warranty, **ext. 3**, for taking the chair apart)" if any(_TAKE_APART_RE.search(q) for q in missed) else "") + f":\n{listed}")
    return "\n\n---\n\n".join(part.strip() for part in out if part.strip())
