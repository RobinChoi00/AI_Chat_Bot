"""
sales_agent.py
==============
Sales AI orchestrator — takes a raw customer message, runs the intent
classifier, applies guardrails, calls deterministic catalog tools, and
returns a structured response (text + quick-reply buttons + optional
handoff signal).

No LLM calls happen here. Everything the customer sees is either:
  1. Hard-coded copy tied to a specific intent, or
  2. Deterministic facts from ``sales_catalog`` (price, specs) / Shopify stock, or
  3. A row from the practical-case workbook (``sales_cases``) for recommendations.

That's what lets us honestly aim for 100% customer satisfaction: the AI
never invents a price, promises a delivery date, or diagnoses a defect.
Anything it isn't sure about drops cleanly to a human handoff.
"""

from __future__ import annotations

import logging
import re
import hashlib
from dataclasses import dataclass, field
from typing import Optional

from sales_constraints import extract_constraints, mentions_heavy_user, product_constraint_issues, constraint_verification_notes, doorway_width_from_text

from sales_catalog import (
    ProductMatch,
    ProductSpecs,
    RecommendationRequest,
    color_is_listed,
    _PRICE_TIERS as PRICE_TIERS,
    compare_products,
    fit_score,
    is_public_browse_pick,
    list_home_chairs,
    list_active_products,
    looks_like_color_question,
    parse_asked_color,
    parse_recommendation_hints,
    price_tier_label,
    recommend,
    resolve_product,
    resolve_product_match,
)
from sales_compare import (
    is_which_of_pair,
    lookup_shop_models,
    looks_like_compare_pair,
    pair_fit_reasons,
    pair_fit_scores,
    product_by_handle,
    short_model_label,
    split_compare_terms,
)
from sales_cases import (
    TIER_BUDGETS,
    apply_payload_codes,
    brand_for_domain,
    cases_available,
    enrich_implied_prefs,
    height_from_shopper_answer,
    height_inches_from_answer,
    lookup_case,
    merge_prefs_from_hints,
    missing_ask,
    rank_case_models,
    secondary_defaults_applied,
    short_do_not_recommend,
)
from sales_cta import (
    after_hours_blurb,
    extract_email,
    financing_page_url,
    format_defaults_note,
    format_fit_guide_summary,
    is_sales_after_hours,
    is_strong_buy_path,
    product_page_url,
    showroom_address,
    showroom_blurb,
    showroom_hours,
    showroom_window_label,
)
from sales_storefronts import answers_for_storefront, not_listed_line, store_handle
from sales_shopify_stock import LiveStockSnapshot, fetch_live_stock, fetch_stock_many, stock_badge
from sales_height import (feet, height_guidance, height_note, is_xl_line, needs_xl_line, outside_published_range,
                          saved_heights)
from sales_wanted_features import feature_line, missing_features, standing_width
from sales_spec_index import (
    doorway_inches_for_model,
    doorway_ok,
    lookup_fit_spec,
    spec_details_for_model,
    wall_ok,
    weight_ok,
)
from sales_visitor_memory import has_resume_memory
from sales_intent import (
    INTENT_COMPARE,
    INTENT_DISCOUNT,
    INTENT_GREETING,
    INTENT_HUMAN,
    INTENT_INTENSITY,
    INTENT_ORDER_STATUS,
    INTENT_PREPURCHASE_POLICY,
    INTENT_PRICE,
    INTENT_RECOMMEND,
    INTENT_SPECS,
    INTENT_STOCK,
    INTENT_PARTS_TECHNICIAN,
    INTENT_UNCLEAR,
    INTENT_WARRANTY_REDIRECT,
    HANDOFF_INTENTS,
    SalesIntent,
    classify,
    handoff_message,
    warranty_self_serve_contact_message,
    warranty_submit_email_ask_message,
    warranty_submit_offer_message,
    warranty_submit_saved_message,
    looks_like_price_gap,
    _RETAILERS,
    looks_like_price_match,
    seen_price_mention,
)
from sales_intent_fallback import named_model_in_text, resolve_unclear, revise_recommend
from sales_policy import (
    COSTCO_PRICE_FACT,
    RESTOCK_ALERT_FACT,
    TOPIC_REMOTE_SHIPPING,
    TOPIC_SHIPPING,
    TOPIC_SHOWROOM,
    TOPIC_WHITE_GLOVE,
    asks_restock_alert,
    detect_topic as detect_policy_topic,
    mentions_costco,
    policy_answer,
    followup_topic as policy_followup_topic,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response DTO
# ---------------------------------------------------------------------------


@dataclass
class QuickReply:
    label: str
    payload: str


@dataclass
class SalesReply:
    reply: str
    intent: str
    handoff: bool = False
    handoff_reason: Optional[str] = None
    quick_replies: list[QuickReply] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    products: list[dict] = field(default_factory=list)  # public dicts, for UI cards
    # Merged into sales_sessions.collected_data by the router (recommend prefs, etc.).
    prefs_patch: Optional[dict] = None
    # Router creates a SalesLead when email is present (chat-native "Email me this pick").
    lead_capture: Optional[dict] = None
    # Router writes a SalesFeedback row when the shopper rates an answer.
    feedback: Optional[dict] = None
    # Tidio Flow stage for static Decision (quick reply) branching — free plan.
    # menu | ask_height | ask_weight | ask_space | ask_goal | recommend | lead | handoff | warranty
    flow_stage: str = "menu"

    def to_dict(self) -> dict:
        return {
            "reply": self.reply,
            "intent": self.intent,
            "handoff": self.handoff,
            "handoff_reason": self.handoff_reason,
            "quick_replies": [{"label": q.label, "payload": q.payload} for q in self.quick_replies],
            "tools_used": self.tools_used,
            "products": self.products,
            "flow_stage": self.flow_stage,
        }


# ---------------------------------------------------------------------------
# Copy helpers
# ---------------------------------------------------------------------------


def _fmt_price(price_usd: Optional[float]) -> str:
    if price_usd is None:
        return "price not published — a rep can confirm"
    return f"${price_usd:,.0f}"


def _fmt_live_price(
    snap: Optional[LiveStockSnapshot],
    fallback_price: Optional[float],
) -> str:
    """Format Shopify's current variant price or an honest catalog fallback."""
    live_low = getattr(snap, "price_usd", None) if snap is not None else None
    if live_low is None:
        return _fmt_price(fallback_price)
    low = live_low
    high = getattr(snap, "price_max_usd", None)
    if high is not None and high > low:
        return f"{_fmt_price(low)}–{_fmt_price(high)} depending on options"
    return _fmt_price(low)


_UNPUBLISHED_SPEC = frozenset(
    {"", "-", "—", "–", ".", "n/a", "na", "none", "null", "unknown", "no data"}
)
_UNPUBLISHED_FRAGMENTS = (
    "dont know",
    "don't know",
    "do not know",
    "unknown",
    "no data",
    "not listed",
    "tbd",
)
_TIER_ROLE_BITS = (
    "under ~$3k for this fit",
    "mid-range step-up",
    "top of the published range",
)


def _spec_is_published(value: object) -> bool:
    return _spec_customer_value(value) is not None


def _spec_customer_value(value: object) -> Optional[str]:
    """Catalog text the shopper can see — hide unpublished 'dont know' junk."""
    text = str(value or "").strip()
    if not text:
        return None
    low = text.lower()
    if low in _UNPUBLISHED_SPEC:
        return None
    messy = any(fragment in low for fragment in _UNPUBLISHED_FRAGMENTS)
    if low.startswith("yes"):
        yes_no = "Yes"
    elif re.match(r"^no\b", low) and not low.startswith("none"):
        yes_no = "No"
    else:
        yes_no = None
    if messy:
        return yes_no
    return text


def _auto_programs_bit(raw: str) -> Optional[str]:
    if not _spec_is_published(raw):
        return None
    match = re.match(r"^(\d+)", str(raw).strip())
    if not match:
        return None
    return f"{match.group(1)} auto programs"


def _airbag_bit(raw: str) -> Optional[str]:
    if not _spec_is_published(raw):
        return None
    match = re.match(r"^(\d+)", str(raw).strip())
    if not match:
        return None
    return f"{match.group(1)} airbags"


def _chair_highlight_bits(product: ProductSpecs) -> list[str]:
    """Catalog facts only — skip empty / '-' fields."""
    bits: list[str] = []
    if _spec_is_published(product.massage_mechanism):
        bits.append(product.massage_mechanism.strip())
    if _spec_is_published(product.track_type):
        bits.append(product.track_type.strip())
    fit = lookup_fit_spec(product.display_name)
    if fit is not None:
        if fit.max_user_lb is not None:
            bits.append(f"{fit.max_user_lb:g} lb max")
        if fit.door_asm_in is not None:
            bits.append(f'{fit.door_asm_in:g}" doorway')
    return bits[:4]


def _chair_highlight_line(product: ProductSpecs) -> str:
    return " · ".join(_chair_highlight_bits(product))


def _product_attr_tags(product: Optional[ProductSpecs]) -> dict[str, str]:
    if product is None:
        return {}
    tags: dict[str, str] = {}
    if _spec_is_published(product.massage_mechanism):
        tags["mech"] = product.massage_mechanism.strip()
    if _spec_is_published(product.track_type):
        tags["track"] = product.track_type.strip()
    auto = _auto_programs_bit(product.auto_programs)
    if auto:
        tags["auto"] = auto
    air = _airbag_bit(product.airbag)
    if air:
        tags["air"] = air
    zg = (product.zero_gravity or "").strip()
    if _spec_is_published(zg) and zg.lower() not in {"no", "false", "0"}:
        tags["zg"] = zg if "zero" in zg.lower() else f"{zg} zero gravity"
    heat = (product.heating or "").strip()
    if _spec_is_published(heat) and heat.lower() not in {"no", "false", "0"}:
        tags["heat"] = f"heat ({heat})" if "," in heat or heat.lower() != "yes" else "heat"
    foot = (product.foot_roller or "").strip()
    if _spec_is_published(foot) and foot.lower() not in {"no", "false", "0"}:
        tags["foot"] = "foot/calf rollers"
    return tags


def _contrast_tier_blurbs(
    products: list[Optional[ProductSpecs]],
    *,
    prefs: dict[str, str],
    doorway_ins: list[Optional[float]],
) -> list[str]:
    """One distinct fact-line per tier — do not repeat the same goal phrase."""
    tag_rows = [_product_attr_tags(p) for p in products]
    counts: dict[tuple[str, str], int] = {}
    for tags in tag_rows:
        for key, value in tags.items():
            counts[(key, value)] = counts.get((key, value), 0) + 1

    key_order = ("mech", "track", "auto", "zg", "heat", "air", "foot")
    compact = (prefs.get("space") or "") in {"Narrow Doorway", "Small Room"}
    blurbs: list[str] = []
    for idx, tags in enumerate(tag_rows):
        bits: list[str] = []
        unique = [
            (key, tags[key])
            for key in key_order
            if key in tags and counts.get((key, tags[key]), 0) == 1
        ]
        for _key, value in unique:
            if value not in bits:
                bits.append(value)
            if len(bits) >= 2:
                break
        if len(bits) < 2:
            for key in ("mech", "track"):
                value = tags.get(key)
                if value and value not in bits:
                    bits.append(value)
                if len(bits) >= 2:
                    break
        door = doorway_ins[idx] if idx < len(doorway_ins) else None
        if compact and door is not None:
            door_bit = f'~{door:g}" doorway'
            if door_bit not in bits:
                bits.append(door_bit)
        if prefs.get("goal") == "Foot & Calf" and tags.get("foot") and tags["foot"] not in bits:
            bits.append(tags["foot"])
        if len(bits) < 2 and idx < len(_TIER_ROLE_BITS):
            bits.append(_TIER_ROLE_BITS[idx])
        blurbs.append(" · ".join(bits[:3]))
    return blurbs


def _product_closeout(
    product: ProductSpecs,
    *,
    domain: str,
) -> tuple[str, list[QuickReply], dict]:
    """Why this chair, the product link, and an email-me CTA."""
    why = _chair_highlight_line(product)
    url = product_page_url(domain, product.handle or "")
    lines: list[str] = []
    if why:
        lines.append(why + ".")
    if url:
        lines.append(f"Shop: {url}")
    lines.append("Want this emailed to you? Tap **Email me this pick**.")
    extra = "\n\n" + "\n".join(lines)
    quick: list[QuickReply] = []
    if url and url.startswith("https://"):
        quick.append(QuickReply(label="Shop this chair", payload=f"open:{url}"))
    quick.append(QuickReply(label="Email me this pick", payload="lead:save_pick"))
    summary = f"{product.display_name} — {_fmt_price(product.price_usd)}"
    if url:
        summary += f"\n{url}"
    patch = {
        "pending_primary": product.display_name,
        "pending_product_url": url,
        "pending_pick_summary": summary,
    }
    return extra, quick, patch


def _menu_quick_replies() -> list[QuickReply]:
    """Default set of quick-reply buttons — always present as an escape hatch."""
    return [
        QuickReply(label="Recommend a chair", payload="recommend"),
        QuickReply(label="Check a price", payload="price"),
        QuickReply(label="Availability / stock", payload="stock"),
        QuickReply(label="Compare two models", payload="compare"),
        QuickReply(label="Talk to a human", payload="human"),
    ]


_EMAIL_PICK_RE = re.compile(
    r"email\s+me\s+(?:this|these|the)\s+picks?|"
    r"send\s+(?:this|it|the\s+pick)\s+to\s+my\s+email",
    re.I,
)

def _department_phones() -> str:
    try:
        from config import department_phone_directory

        return department_phone_directory()
    except ImportError:
        return (
            "**Sales (delivery & orders):** +1-888-848-2630 ext. 2\n"
            "**Warranty (setup & defects):** +1-888-848-2630 ext. 3"
        )


_MENU_INTRO = (
    "Hi! I'm the Osaki shopping assistant. Tell me **height** and what the "
    "chair should help with — I'll look for matching models.\n\n"
    "I can also check **price**, **specs**, **stock**, **shipping**, and "
    "**returns** here.\n\n"
    f"{_department_phones()}"
)


# ---------------------------------------------------------------------------
# Extract "topic" (model name) from free text
# ---------------------------------------------------------------------------


def _normalize_orion_model_name(text: str) -> str:
    # "And" between the Orion's two mechanisms is not a comparison between
    # two chairs. Keep real comparisons elsewhere in the sentence intact.
    return re.sub(r"(\borion\s+duo\s+4\s*d)\s+and\s+(3\s*d\b)", r"\1+\2", text or '', flags=re.I)


def _guess_model_match(text: str) -> Optional[ProductMatch]:
    """Resolve a named chair and whether the hit is strong enough to answer."""
    # The generic resolver can mistake the long Orion Duo name for the
    # Manhattan Duo when token overlap outweighs the distinct family name.
    text = re.sub(r"\b(?:not|rather\s+than|instead\s+of)\s+(?:the\s+)?(?:osaki\s+)?(?:ai\s+)?orion\s+duo\b",
                  " ", text or '', flags=re.I)
    if re.search(r"\borion\b", text or '', re.I) and re.search(r"\bduo\b|\b[34]\s*d\b", text or '', re.I):
        pair = split_compare_terms(_normalize_orion_model_name(text))
        if not (pair and all(resolve_product(part) is not None for part in pair)):
            orion = product_by_handle('osaki-4d-3d-orion-duo-mech')
            if orion is not None:
                return ProductMatch(orion, "high", "orion_duo")
    match = resolve_product_match(text or "")
    requested_mechanisms = re.findall(r"\b([2345]D)\b", text or "", re.I)

    def consistent(candidate: Optional[ProductSpecs]) -> bool:
        return candidate is not None and (not requested_mechanisms or any(
            mechanism.lower() in ' '.join([candidate.massage_mechanism or '', candidate.display_name or '', candidate.title or '']).lower()
            for mechanism in requested_mechanisms
        ))

    if match is not None and consistent(match.product):
        return match
    if re.search(r"\b\d+\.\d+\b", text or ""):
        # Do not discard a requested generation when a nickname fallback
        # recognizes only the older family name.
        return None
    pair = split_compare_terms(text or "")
    if pair and all(resolve_product(part) is not None for part in pair):
        return None
    # `resolve_product` matches names, not sentences, so "tell me about the
    # Maestro" slips past it. The fallback index knows which catalog token was
    # in the message, so retry with just that name.
    named = named_model_in_text(text or "")
    if not named:
        return None
    named_match = resolve_product_match(named)
    if named_match is None or not consistent(named_match.product):
        return None
    # A bare nickname recovered from a sentence is still only as strong as
    # that nickname match — keep low confidence when the hit was fuzzy.
    return named_match


def _guess_model_from_text(text: str) -> Optional[ProductSpecs]:
    match = _guess_model_match(text)
    return match.product if match is not None else None


_YES_MODEL_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|correct|right|exactly|that(?:'s|\s+is)\s+(?:it|right|correct|the\s+one)|"
    r"맞아요|맞습니다|네)\s*[.!]?\s*$",
    re.I,
)
_NO_MODEL_CONFIRM_RE = re.compile(
    r"^\s*(?:no|nope|nah|wrong|different|not\s+(?:that|it)|다른\s*거|아니요|아니)\b",
    re.I,
)


def _clear_model_confirm_prefs(prefs: Optional[dict]) -> dict:
    patch = dict(prefs or {})
    patch["awaiting_model_confirm"] = False
    patch["pending_model_confirm_handle"] = ""
    patch["pending_model_confirm_question"] = ""
    patch["pending_model_confirm_intent"] = ""
    return patch


def _ask_model_confirm(
    product: ProductSpecs,
    original_message: str,
    *,
    intent_label: str,
) -> SalesReply:
    short = short_model_label(product)
    return SalesReply(
        reply=(
            f"Just to confirm — did you mean **{product.display_name}**?\n\n"
            "Reply **yes** to continue with that chair, or type the exact model name."
        ),
        intent="model_confirm",
        quick_replies=[
            QuickReply(
                label=f"Yes — {short}",
                payload=f"model_confirm:yes:{product.handle}",
            ),
            QuickReply(label="Different model", payload="model_confirm:no"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.resolve_product"],
        products=[product.as_public_dict()],
        prefs_patch={
            "awaiting_model_confirm": True,
            "pending_model_confirm_handle": product.handle,
            "pending_model_confirm_question": (original_message or "").strip()[:500],
            "pending_model_confirm_intent": intent_label,
            "pending_primary": product.display_name,
        },
        flow_stage="model_confirm",
    )


def _model_confirm_needed(
    message: str,
    prefs: Optional[dict],
    *,
    intent_label: str,
) -> Optional[SalesReply]:
    """Ask once when a fuzzy catalog hit would otherwise answer as a specific chair."""
    data = prefs or {}
    if data.get("awaiting_model_confirm"):
        return None
    if intent_label not in {
        INTENT_PRICE,
        INTENT_SPECS,
        INTENT_STOCK,
        INTENT_UNCLEAR,
        INTENT_PREPURCHASE_POLICY,
    } and not looks_like_color_question(message or ""):
        return None
    if intent_label == INTENT_PREPURCHASE_POLICY:
        from sales_owner_cases import asks_warranty_terms_before_buying
        from sales_policy import is_model_independent_question

        if is_model_independent_question(message or "") or asks_warranty_terms_before_buying(message or ""):
            return None
    match = _guess_model_match(message or "")
    if match is None or match.confidence != "low":
        return None
    if re.fullmatch(r"\W*\w{1,2}\W*", message or ""):
        return None  # "zo" is a typing slip, not a piece of a chair's name.
    if data.get("confirmed_model_handle") == match.product.handle:
        return None
    return _ask_model_confirm(
        match.product,
        message or "",
        intent_label=intent_label,
    )


def _resume_after_model_confirm(
    prefs: Optional[dict],
    *,
    domain: str,
    product: ProductSpecs,
    named_in: str = "",
) -> SalesReply:
    data = _clear_model_confirm_prefs(prefs)
    data["confirmed_model_handle"] = product.handle
    data["pending_primary"] = product.display_name
    confirm_clear = {
        "awaiting_model_confirm": False,
        "pending_model_confirm_handle": "",
        "pending_model_confirm_question": "",
        "pending_model_confirm_intent": "",
        "confirmed_model_handle": product.handle,
        "pending_primary": product.display_name,
    }
    question = str((prefs or {}).get("pending_model_confirm_question") or "").strip()
    if named_in and classify(question).label == INTENT_UNCLEAR:
        question = named_in  # The first message was only a misread name; asking it again repeats the wrong guess.
    if not question:
        extra, close_quick, close_patch = _product_closeout(product, domain=domain)
        return SalesReply(
            reply=(
                f"Got it — **{product.display_name}**. "
                f"What would you like to know about it?{extra}"
            ),
            intent=INTENT_SPECS,
            quick_replies=[
                *close_quick,
                QuickReply(label="Check the price", payload=f"price:{product.handle}"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
            products=[product.as_public_dict()],
            prefs_patch={**close_patch, **confirm_clear},
        )
    # Replay the original question with the confirmed focus already set.
    reply = _respond_turn(question, domain=domain, prefs=data)
    reply.prefs_patch = {**(reply.prefs_patch or {}), **confirm_clear}
    return reply


_CHEAPER_FROM_LIST_RE = re.compile(
    r"\b("
    r"(?:something|anything|a|the)\s+cheaper(?:\s+(?:one|option|chair))?"
    r"|cheaper\s+(?:one|option|chair)"
    r"|less\s+expensive(?:\s+(?:one|option|chair))?"
    r"|lower\s+(?:tier|priced?)"
    r"|budget\s+(?:one|option|pick|chair)"
    r")\b",
    re.I,
)
_DISCOUNT_KEEP_RE = re.compile(
    r"\b("
    r"discount|coupon|promo(?:tion|s)?|sale|deals?|costco|"
    r"price\s+match|financing|monthly\s+payment"
    r")\b",
    re.I,
)


def _focus_product_from_prefs(prefs: Optional[dict]) -> Optional[ProductSpecs]:
    """Last recommended / opened chair — used when the shopper says 'it' / 'this'."""
    pending = str((prefs or {}).get("pending_primary") or "").strip()
    if pending:
        found = resolve_product(pending) or _guess_model_from_text(pending)
        if found is not None:
            return found
    picks = (prefs or {}).get("pending_tier_picks") or []
    if isinstance(picks, list) and picks and isinstance(picks[0], dict):
        return _product_from_tier_pick(picks[0])
    return None


def _resolve_focus_product(
    message: str,
    prefs: Optional[dict] = None,
    *,
    allow_named: bool = True,
) -> Optional[ProductSpecs]:
    """Named model in the message wins; otherwise the pending pick."""
    if allow_named:
        named = _guess_model_from_text(message or "")
        if named is not None:
            return named
        # A misspelled explicit mechanism/model must not silently become a
        # different chair through the saved-focus fallback.
        if re.search(r"\b(?:[2345]D|\d+\.\d+)\b", message or "", re.I) and named_model_in_text(message or ""):
            return None
    idx = _pending_tier_index(message or "", prefs)
    if idx is not None:
        picks = (prefs or {}).get("pending_tier_picks") or []
        if isinstance(picks, list) and idx < len(picks) and isinstance(picks[idx], dict):
            found = _product_from_tier_pick(picks[idx])
            if found is not None:
                return found
    return _focus_product_from_prefs(prefs)


def _wants_cheaper_from_picks(message: str, prefs: Optional[dict]) -> bool:
    """True when a 3-pick list is up and the shopper wants the Value chair."""
    picks = (prefs or {}).get("pending_tier_picks") or []
    if not isinstance(picks, list) or not picks:
        return False
    raw = message or ""
    if _DISCOUNT_KEEP_RE.search(raw):
        return False
    return bool(_CHEAPER_FROM_LIST_RE.search(raw))


# ---------------------------------------------------------------------------
# Response builders per intent
# ---------------------------------------------------------------------------


def _ask_question_before_human() -> SalesReply:
    return SalesReply(
        reply=(
            "Before I connect you, tell me **the one thing** you need answered. "
            "I can finish price, specs, stock, shipping, returns, or a "
            "recommendation right here.\n\n"
            "A specialist is only needed after that for **discounts**, a "
            "**custom freight quote**, or an **order you already placed**."
        ),
        intent="human_offer",
        handoff=False,
        quick_replies=[
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Check a price", payload="price"),
            QuickReply(label="Shipping times", payload="ask:shipping"),
            QuickReply(label="Return policy", payload="ask:returns"),
            QuickReply(label="Still connect me to sales", payload="human:confirm"),
        ],
        tools_used=["human.offer"],
        prefs_patch={"human_offered": True, "awaiting_pre_human_question": True},
        flow_stage="menu",
    )


_WARRANTY_FAULT_WORDS_RE = re.compile(
    r"\b(?:broken|broke|won'?t|not\s+working|stopped|error|defect\w*|damaged|stuck|noise|leak\w*|torn|ripped)\b",
    re.I,
)
# "How do I verify warranty has been submitted for a dealer purchase?"
_WARRANTY_ON_FILE_CHECK_RE = re.compile(
    r"\b(?:verify|confirm|check|make\s+sure|know|see)\b[^.?!]{0,40}\bwarranty\b[^.?!]{0,40}"
    r"\b(?:submitted|registered|activated|active|on\s+file|recorded|in\s+(?:place|effect)|valid)\b|"
    r"\bwarranty\s+(?:status|activation)\b",
    re.I,
)


def _direct_shopper_reply(message: str) -> Optional[SalesReply]:
    """Answer the question that was asked before a discount or definition template."""
    raw = message or ""
    human = [QuickReply(label="Talk to a human", payload="human")]
    if re.search(r"letter of medical|\bmedical\s+necessit|\blmn\b", raw, re.I):
        return SalesReply(
            reply=(
                "I can't write or sign a **letter of medical necessity**. "
                "A clinician who treats you has to decide whether a letter is appropriate.\n\n"
                "A sales specialist can send the published product description for a named model. "
                "This chat cannot say a chair is medically required, or that a plan will reimburse it."
            ),
            intent=INTENT_PREPURCHASE_POLICY,
            quick_replies=human,
            tools_used=["policy.medical_necessity"],
            flow_stage="policy",
        )
    checks_registration = bool(_WARRANTY_ON_FILE_CHECK_RE.search(raw))
    if (
        (checks_registration or re.search(r"\bregist(?:er|ered|ering|ration)\b", raw, re.I))
        and re.search(r"\b(?:warranty|product|chair|purchase)\b", raw, re.I)
        and not _WARRANTY_FAULT_WORDS_RE.search(raw)
    ):
        from sales_followups import WARRANTY_PHONE
        lead = (
            "I can't look up whether a warranty is on file from this chat"
            if checks_registration else "I can't register a chair from this chat"
        )
        return SalesReply(
            reply=(
                f"{lead}, and I won't guess at a registration rule. "
                "The published warranty requires **proof of purchase** for any claim, so keep your receipt "
                "or order confirmation.\n\n"
                f"To ask whether your purchase also needs a registration, call the Warranty team at **{WARRANTY_PHONE}** "
                "(Mon–Fri, 10:00 AM–6:00 PM CST) or email **service@osakititan.com** with your model and order number."
            ),
            intent=INTENT_PREPURCHASE_POLICY,
            quick_replies=human,
            tools_used=["policy.warranty_registration"],
            flow_stage="policy",
        )
    if (
        re.search(r"\b(?:costco|walmart|sam'?s\s+club|amazon)\b", raw, re.I)
        and re.search(r"\b(?:same|identical|equivalent|exactly)\b", raw, re.I)
        and re.search(r"\b(?:model|product|chair|mechanism|components?)\b", raw, re.I)
        and not re.search(r"\bprice\s+match\b|\bbest\s+price\b", raw, re.I)
    ):
        return SalesReply(
            reply=(
                "I can't confirm that a **club or marketplace listing** is the same chair "
                "as a model on this storefront. Those listings often use a different model number, "
                "even when the name looks similar.\n\n"
                "A sales specialist can check the listing's model number against ours. "
                "I won't treat the two prices as the same product."
            ),
            intent=INTENT_PREPURCHASE_POLICY,
            quick_replies=human,
            tools_used=["policy.retail_identity"],
            flow_stage="policy",
        )
    if re.search(
        r"\bblack\s+friday\b|\bcyber\s+monday\b|"
        r"\bwhen\s+is\s+(?:the\s+|your\s+)?(?:next\s+)?sale\b",
        raw,
        re.I,
    ):
        # "Arrive before Black Friday" is a delivery question, not a sale date.
        if re.search(r"\b(?:before|by|arrive|deliver|ship(?:ping)?|delivery)\b", raw, re.I) and not re.search(
            r"\bwhen\s+is\b|\bsales?\b|\bdeals?\b|\bdiscount", raw, re.I
        ):
            return None
        return SalesReply(
            reply=(
                "I don't have a published **sale calendar**, including Black Friday or Cyber Monday. "
                "The price I can confirm is the current storefront price.\n\n"
                "A specialist is the only person who can say whether a limited-time offer exists."
            ),
            intent=INTENT_PREPURCHASE_POLICY,
            quick_replies=human,
            tools_used=["policy.sale_calendar"],
            flow_stage="policy",
        )
    if re.search(r"\b(?:ai\s+)?health\s*pro\b", raw, re.I):
        return SalesReply(
            reply=(
                "I don't see **AI HealthPro** as a published catalog model name on this storefront, "
                "so I won't map it to another chair or invent its features.\n\n"
                "If you have a product link, model number, or the exact storefront title, paste it here "
                "and I'll check the published listing — or ask Sales to confirm which model that name refers to."
            ),
            intent=INTENT_SPECS,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
            flow_stage="specs",
        )
    return None


_COVER_NOUN_RE = re.compile(
    r"\b(?:a|the|this|that|standard|titan|osaki|chair|protective|massage\s+chair)\s+(?:slip\s*)?covers?\b|"
    r"\b(?:slip\s*)?covers?\s+(?:for|from|that|to\s+fit)\b|\bslip\s*covers?\b",
    re.I,
)
_COVER_WORDS_RE = re.compile(
    r"\b(?:standard|titan|osaki|chair|protective|massage\s+chair)?\s*(?:slip\s*)?covers?\b", re.I,
)


def _cover_accessory_reply(message: str, prefs: Optional[dict], *, domain: str = "osakiusa.com") -> Optional[SalesReply]:
    """Which cover to buy is an accessory-fit question, not a two-chair comparison."""
    raw = message or ""
    if not _COVER_NOUN_RE.search(raw) or re.search(r"\bwarrant\w*|\bcovered\b|\bcoverage\b", raw, re.I):
        return None
    if not re.search(r"\b(?:buy|pick|choose|which|need|want|get|order|fits?|compatible|work|sell|have|looking\s+for|cleaner)\b", raw, re.I):
        return None
    covers = [p for p in (product_by_handle("massage-chair-cover"),
                          product_by_handle("package-deal-cleaner-massage-chair-cover"))
              if p is not None and p.listed]
    if not covers:
        return None
    chair = _guess_model_from_text(_COVER_WORDS_RE.sub(" ", raw)) or _focus_product_from_prefs(prefs)
    if chair is not None and chair.handle in {p.handle for p in covers}:
        chair = None
    names = " and ".join(f"**{p.display_name}**" for p in covers)
    target = f"**{chair.display_name}**" if chair is not None else "your chair"
    elsewhere = (" I also can't confirm that a cover sold on another site fits or is safe to use on the chair."
                 if re.search(rf"\b(?:{_RETAILERS})\b|\bonline\b|\banother\s+(?:site|store)\b", raw, re.I) else "")
    from sales_published_answers import COVER_FIT_NOTE

    return SalesReply(
        reply=(
            f"The store lists {names}. {COVER_FIT_NOTE}\n\n"
            f"There isn't a model-by-model fit list, so I can't confirm a fit for {target}.{elsewhere} "
            "If your chair is larger than those, Sales can confirm the right cover before you order."
            + "".join(f"\n{url}" for p in covers if (url := product_page_url(domain, p.handle)))
        ),
        intent=INTENT_SPECS,
        quick_replies=[QuickReply(label="Talk to a human", payload="human")],
        tools_used=["catalog.accessory_fit"],
        products=[p.as_public_dict() for p in covers],
        prefs_patch={"pending_primary": chair.display_name} if chair is not None else None,
        flow_stage="specs",
    )


_CONDITION_RE = re.compile(
    r"\b(?:arthritis|sciatica|scoliosis|fibromyalgia|neuropathy|stenosis|osteoporosis|"
    r"(?:herniated|bulging|degenerative)\s+discs?|(?:back|neck|chronic)\s+pain)\b",
    re.I,
)
_CONDITION_FEATURE_RE = re.compile(
    r"\b(?:features?|help(?:s|ful)?|best|good|benefit\w*|difference|work\s+for|suitable)\b", re.I,
)


def _condition_feature_reply(message: str, prefs: Optional[dict]) -> Optional[SalesReply]:
    """A named chair plus a health condition: published features, no health claim."""
    raw = message or ""
    condition_match = _CONDITION_RE.search(raw)
    if not (condition_match and _CONDITION_FEATURE_RE.search(raw)):
        return None
    product = _guess_model_from_text(raw) or _focus_product_from_prefs(prefs)
    if product is None:
        return None
    lines = [
        f"- **{label}**: {'Yes' if shown.strip().lower() == 'yes' else shown}"
        for label, value in (("Mechanism", product.massage_mechanism), ("Track", product.track_type),
                             ("Heating", product.heating), ("Zero gravity", product.zero_gravity))
        if (shown := _spec_customer_value(value))
    ]
    condition = condition_match.group(0).lower()
    body = "\n".join(lines) if lines else "- The back-related specs aren't published for this model."
    return SalesReply(
        reply=(
            f"I can't say which feature would help with **{condition}** — please check with your doctor before using "
            f"a massage chair for a medical condition. Here is what **{product.display_name}** publishes for the back:\n"
            f"{body}\n\nA sales specialist can explain how these work, or you can try the chair in person at our showroom."
        ),
        intent=INTENT_SPECS,
        quick_replies=[QuickReply(label=f"Specs for {product.display_name}", payload=f"specs:{product.handle}"),
                       QuickReply(label="Visit showroom", payload="cta:showroom"),
                       QuickReply(label="Talk to a human", payload="human")],
        tools_used=["catalog.resolve_product", "policy.medical_scope"],
        products=[product.as_public_dict()],
        prefs_patch={"pending_primary": product.display_name},
        flow_stage="specs",
    )


_SAME_COMPANY_RE = re.compile(
    r"\bsame\s+(?:company|business|store|owner|people)\b|"
    r"\b(?:affiliated|associated|connected|related)\s+(?:with|to)\b|\bpart\s+of\s+(?:the\s+same|your)\b|"
    r"\b(?:legit(?:imate)?|official|real)\s+(?:site|store|website|seller)\b|\blegit(?:imate)?\b|\ba?\s*scam\b",
    re.I,
)
_SITE_RE = re.compile(r"\b(?:https?://)?(?:www\.)?([a-z0-9-]+\.(?:com|net|org|shop|store|us|co))\b", re.I)
_CONTACT_INFO_RE = re.compile(
    r"\bwhat(?:'s|\s+is)\s+(?:your|the)\s+(?:e-?mail(?:\s+address)?|phone(?:\s+number)?|(?:contact\s+)?number|"
    r"contact(?:\s+info(?:rmation)?)?)\b|\b(?:your|an?)\s+e-?mail\s+address\b|"
    r"\bhow\s+(?:can|do)\s+i\s+(?:contact|reach|email|e-mail)\s+(?:you|sales|someone|your\s+team)\b|"
    r"\bcontact\s+(?:info|information|details)\b",
    re.I,
)
# "Who do I call?" asks for a number; a chair fault in the same message stays with Warranty.
_CALL_WHO_RE = re.compile(
    r"\b(?:who|where|what\s+(?:phone\s+)?number)\s+(?:do|can|should|would)\s+i\s+(?:call|phone|ring|contact|reach)\b|"
    r"\bcan\s+i\s+(?:call|phone|ring)\s+(?:you|sales|someone|anyone|your\s+team|the\s+store)?\s*[?.!]*$|"
    r"\b(?:number|phone)\s+(?:to|i\s+can)\s+call\b",
    re.I,
)


_TALK_WHO_RE = re.compile(r"\bwho\s+(?:do|can|should|would|could)\s+i\s+(?:talk|speak)\s+(?:to|with)\b", re.I)


_CONTACT_UNREACHABLE_RE = re.compile(
    r"\b(?:phones?|phone\s+(?:lines?|numbers?|system)|(?:your|the)\s+(?:lines?|number)|hotline)\b"
    r"[^.?!]{0,20}?\b(?:(?:is|are)\s+not\s+working|is\s*n'?t\s+working|are\s*n'?t\s+working|not\s+working|"
    r"(?:is|are)\s+(?:down|dead|disconnected|out\s+of\s+service))\b|"
    r"\b(?:no\s*one|nobody)\s+(?:answers|answered|is\s+answering|picks?\s+up|picked\s+up)\b|"
    r"\bcan'?t\s+get\s+through\b",
    re.I,
)


def _company_contact_reply(message: str, *, domain: str) -> Optional[SalesReply]:
    """Store identity and contact questions get the published contact, not the menu."""
    from store_config import SUPPORTED_STOREFRONT_DOMAINS, normalize_storefront_domain
    from warranty_scope import support_contact

    raw = message or ""
    human = [QuickReply(label="Talk to a human", payload="human")]
    if (_CALL_WHO_RE.search(raw) or _TALK_WHO_RE.search(raw)) and classify(raw).label in {
        "warranty_redirect", "parts_technician",
    }:
        # They asked who to reach about a faulty chair: give the contact, then offer to submit it.
        team = support_contact("warranty", domain)
        offer = _warranty_submit_offer_reply(classify(raw).label, prior=(
            f"For a problem with a chair you own, reach our **Warranty team** at **{team['phone']}** "
            f"({team['hours']}) or **{team.get('email', '')}**. Have your model and proof of purchase ready."
        ))
        offer.tools_used = ["support.warranty_contact", "warranty.submit_offer"]
        return offer
    site = _SITE_RE.search(raw)
    if site and _SAME_COMPANY_RE.search(raw):
        host = normalize_storefront_domain(site.group(1))
        if host in SUPPORTED_STOREFRONT_DOMAINS:
            names = [f"**{name}**" for name in ("osakiusa.com", "titanchair.com", "osakimassagechair.com") if name != host]
            others = ", ".join(names[:-1]) + " and " + names[-1]
            reply = (f"Yes — **{host}** is one of our storefronts, along with {others}. "
                     "They share the same warranty service team (**1-888-848-2630 ext. 3**). "
                     "For an order, contact the store you ordered from.")
        else:
            reply = (f"I can't verify **{host}**. Our storefronts are **osakiusa.com**, **titanchair.com** and "
                     "**osakimassagechair.com**. A sales specialist can confirm whether another site is an authorized seller.")
        return SalesReply(reply=reply, intent=INTENT_PREPURCHASE_POLICY, quick_replies=human,
                          tools_used=["policy.storefront_identity"])
    # A chair fault reported alongside "nobody answers" still goes to Warranty.
    unreachable = bool(
        _CONTACT_UNREACHABLE_RE.search(raw)
        and not _WARRANTY_FAULT_WORDS_RE.search(_CONTACT_UNREACHABLE_RE.sub(" ", raw))
    )
    from sales_owner_cases import asks_customer_service_contact

    call_who = bool((_CALL_WHO_RE.search(raw) or asks_customer_service_contact(raw))
                    and not _WARRANTY_FAULT_WORDS_RE.search(raw))
    if unreachable or call_who or _CONTACT_INFO_RE.search(raw):
        sales = support_contact("sales", domain)
        warranty = support_contact("warranty", domain)
        sales_email = f"**{sales['email']}** · " if sales.get("email") else ""
        lines = (
            f"- **Sales (shopping and orders):** {sales_email}**{sales['phone']}** ({sales['hours']})\n"
            f"- **Warranty and repairs:** **{warranty.get('email', '')}** · **{warranty['phone']}** ({warranty['hours']})"
        )
        if unreachable:
            lines = (
                "Sorry you couldn't get through. I can't check the phone lines from this chat. "
                "Calls are answered during the hours below; email works any time.\n\n"
                f"{lines}\n\n"
                "Or tap **Talk to a human** to leave your request in this chat."
            )
        return SalesReply(
            reply=lines,
            intent=INTENT_PREPURCHASE_POLICY, quick_replies=human,
            tools_used=["policy.contact"] + (["contact.unreachable"] if unreachable else []),
        )
    return None


def _cart_color_report_reply(message: str, prefs: Optional[dict]) -> Optional[SalesReply]:
    """The shopper saw fewer colors at checkout than the one they asked for."""
    from sales_catalog import parse_all_colors

    raw = message or ""
    if not (re.search(r"\b(?:cart|card|checkout|product\s+page|page|site|website|options?)\b", raw, re.I)
            and re.search(r"\b(?:only|just)\b", raw, re.I)):
        return None
    shown = parse_all_colors(raw)
    wanted = parse_asked_color(str((prefs or {}).get("last_shopper_question") or ""))
    product = _guess_model_from_text(raw) or _focus_product_from_prefs(prefs)
    if not shown or not wanted or wanted in shown or product is None:
        return None
    return SalesReply(
        reply=(
            f"Thanks for checking. If the cart only offers **{' and '.join(shown)}** for **{product.display_name}**, "
            f"then **{wanted}** isn't available to order right now, even though it appears among the listed colors. "
            f"A sales specialist can check whether {wanted} is expected back."
        ),
        intent=INTENT_STOCK,
        quick_replies=[QuickReply(label="Check the price", payload=f"price:{product.handle}"),
                       QuickReply(label="Talk to a human", payload="human")],
        tools_used=["catalog.color_checkout_report"],
        products=[product.as_public_dict()],
        prefs_patch={"pending_primary": product.display_name},
        flow_stage="stock",
    )


def _named_compare_pair(message: str) -> bool:
    """True when the shopper named two chairs, even without the word compare."""
    from sales_model_questions import has_compare_cue, mentioned_models

    if len((message or "").split()) > 9 and not has_compare_cue(message) and len(mentioned_models(message)) < 2:
        return False  # "I like the Yoga Flex and would like a plan under $112 a month" names one chair.
    pair = split_compare_terms(_normalize_orion_model_name(message))
    if not pair:
        return False

    def specific(term: str) -> bool:
        if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*(?:lbs?|pounds?|kg|kilograms?|inches?|in|cm)\s*[?.!]?\s*", term, re.I):
            return False  # A user's measurement is not a second model.
        looked = lookup_shop_models(term)
        if looked.matches:
            return True
        return bool(re.search(r"\b(?:osaki|titan|quest|maestro|malibu|duke|kairos|paragon)\b|\d", term, re.I))

    return specific(pair[0]) and specific(pair[1])


def _discount_facts_reply(message: str, prefs: Optional[dict], *, domain: str) -> SalesReply:
    """Published facts only — never a % — then a specialist can negotiate."""
    from sales_published_answers import asks_for_coupon_code, asks_for_sale_items, coupon_lines, sale_section_line

    product = _guess_model_from_text(message or "")
    if product is None:
        named = ((prefs or {}).get("pending_primary") or "").strip()
        if named:
            product = resolve_product(named)
    price_match = looks_like_price_match(message or "")
    seen = seen_price_mention(message or "")
    costco = mentions_costco(message or "")
    coupon = not (costco or price_match or seen) and asks_for_coupon_code(message or "")
    sale_items = not (costco or price_match or seen or coupon) and asks_for_sale_items(message or "")
    if costco:
        lines = [COSTCO_PRICE_FACT]
    elif price_match or seen:
        lines = ["I can't approve a **price match** or change a price in chat. A sales specialist reviews those requests."]
    elif coupon:
        lines = coupon_lines(domain, message or "")
    elif sale_items:
        lines = [sale_section_line(domain), "Which chairs are marked down can change, so I won't list them from memory."]
    else:
        lines = ["I can't quote a **discount, coupon, or sale price** here — a specialist has to do that."]
    if product is not None:
        snap = fetch_live_stock(product.handle, domain=domain)
        lines.append(
            f"Our current storefront price for **{product.display_name}** is "
            f"{_fmt_live_price(snap, product.price_usd)} ({stock_badge(snap)})."
        )
    if costco:
        lines.append("If you'd like, I can help you compare the chairs on this site, or a specialist can walk you through the differences.")
    elif looks_like_price_gap(message or ""):
        lines.append(
            "Listings at other stores are often a **different chair model** than the one on this site, "
            "even when the name looks similar, so the prices may not line up. "
            "Send the specialist the listing link so they can compare the exact model."
        )
    elif seen:
        lines.append(
            f"If our product page or cart shows **{seen}**, the checkout price is the one that applies. "
            "If you saw it somewhere else, send the specialist the link so they can compare the exact model."
        )
    elif price_match:
        lines.append("Send the specialist the **listing link** and the model name so they can compare the exact chair.")
    else:
        lines.append("If spreading the cost helps, **Affirm** financing is available at checkout (I won't quote a rate).")
    return SalesReply(
        reply="\n\n".join(lines),
        intent=INTENT_DISCOUNT,
        handoff=False,
        quick_replies=[
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Check a price", payload="price"),
            QuickReply(label="Still connect me to sales", payload="human:confirm"),
        ],
        tools_used=[
            "human.complete",
            "policy.costco_price" if costco else "policy.price_match" if price_match or seen else "policy.discount_facts",
            *(["policy.coupon_code"] if coupon else []),
            *(["policy.sale_sections"] if sale_items else []),
        ],
        products=[product.as_public_dict()] if product is not None else [],
        flow_stage="menu",
    )


_HUMAN_FOOTERS = (
    ("policy.price_match", "Tap **Still connect me to sales** to have a specialist review that price."),
    ("policy.discount_facts", "Tap **Still connect me to sales** if you'd like a specialist to check for an offer."),
    ("policy.costco_price", "Tap **Still connect me to sales** if you'd like a specialist to compare the models with you."),
)


def _attach_human_footer(inner: SalesReply) -> SalesReply:
    """Keep the real answer, then let the shopper dismiss or still connect."""
    tools = set(inner.tools_used or [])
    specific = next((text for tool, text in _HUMAN_FOOTERS if tool in tools), None)
    footer = "\n\n---\n" + (specific or (
        "If that covers it, you're set. Tap **Still connect me to sales** only "
        "for a discount, a freight quote, or an order you already placed."
    ))
    inner.reply = (inner.reply or "").rstrip() + footer
    inner.handoff = False
    inner.handoff_reason = None
    kept = [
        q
        for q in inner.quick_replies
        if q.payload not in {"human", "human:confirm"}
    ]
    kept.append(QuickReply(label="That's all I needed", payload="done"))
    kept.append(QuickReply(label="Still connect me to sales", payload="human:confirm"))
    inner.quick_replies = kept
    inner.tools_used = list(inner.tools_used or []) + ["human.complete"]
    patch = dict(inner.prefs_patch or {})
    patch["human_offered"] = True
    patch["awaiting_pre_human_question"] = False
    inner.prefs_patch = patch
    if not inner.flow_stage:
        inner.flow_stage = "menu"
    return inner


def _prefs_for_inner(prefs: Optional[dict]) -> dict:
    out = dict(prefs or {})
    out.pop("awaiting_pre_human_question", None)
    out.pop("human_offered", None)
    return out


_BARE_HUMAN_REQUEST_RE = re.compile(
    r"^(?:please\s+)?(?:"
    r"talk\s+to\s+(?:a\s+)?(?:human|person|representative|rep|agent|sales|someone)|"
    r"speak\s+(?:with|to)\s+(?:a\s+)?(?:human|person|rep|agent|sales|someone)|"
    r"human(?:\s+please)?|agent|representative|real\s+person"
    r")[!.?\s]*$",
    re.I,
)
_RESTATE_QUESTION_RE = re.compile(
    r"question\s+above|answer\s+my\s+question",
    re.I,
)


def _complete_then_offer_human(
    *,
    prefs: Optional[dict],
    domain: str,
    reason: str = "human",
    message: str = "",
) -> SalesReply:
    """Answer the shopper's actual question before any sales-agent transfer."""
    data = prefs or {}
    question = str(data.get("last_shopper_question") or "").strip()
    asked = (message or "").strip() or question
    summary = str(data.get("pending_pick_summary") or "").strip()

    if reason == "human" and asked:
        if _RESTATE_QUESTION_RE.search(asked):
            return _ask_question_before_human()
        if (
            classify(asked).label == INTENT_HUMAN
            and not _BARE_HUMAN_REQUEST_RE.match(asked)
        ):
            return _handoff_reply(
                SalesIntent(label=INTENT_HUMAN, confidence="high", handoff=True)
            )

    if reason == "discount" or (
        asked and classify(asked).label == INTENT_DISCOUNT
    ):
        return _attach_human_footer(
            _discount_facts_reply(asked, data, domain=domain)
        )

    if question:
        inner_intent = classify(question)
        recovered = (
            resolve_unclear(question)
            if inner_intent.label == INTENT_UNCLEAR
            else None
        )
        label = recovered.label if recovered is not None else inner_intent.label
        if label not in HANDOFF_INTENTS and label != INTENT_HUMAN:
            inner = respond(
                question,
                domain=domain,
                prefs=_prefs_for_inner(data),
                before_handoff=True,
            )
            if inner.intent not in {INTENT_UNCLEAR, INTENT_GREETING, "human_offer"}:
                return _attach_human_footer(inner)

    if summary:
        primary = str(data.get("pending_primary") or "your pick").strip()
        return _attach_human_footer(
            SalesReply(
                reply=f"Here's the pick I already have for you:\n\n{summary}",
                intent=INTENT_RECOMMEND,
                quick_replies=[
                    QuickReply(label=f"See {primary[:28]}", payload="tier:1"),
                    QuickReply(label="Email me these picks", payload="lead:save_pick"),
                ],
                tools_used=["human.complete"],
                flow_stage="recommend",
            )
        )

    return _ask_question_before_human()


def _warranty_submit_offer_reply(intent_label: str, *, prior: str = "") -> SalesReply:
    """Ask before saving a Warranty review request from Sales."""
    return SalesReply(
        reply=warranty_submit_offer_message(prior=prior),
        intent=intent_label,
        handoff=False,
        handoff_reason=None,
        quick_replies=[
            QuickReply(label="Yes — submit to Warranty", payload="warranty_submit:yes"),
            QuickReply(label="No — I'll contact them", payload="warranty_submit:no"),
        ],
        tools_used=["warranty.submit_offer"],
        prefs_patch={
            "awaiting_warranty_submit_consent": True,
            "awaiting_warranty_submit_email": False,
            "technical_support_topic": intent_label,
            "awaiting_recommend": False,
        },
        flow_stage="warranty",
    )


def _warranty_submit_decline_reply(intent_label: str) -> SalesReply:
    return SalesReply(
        reply=warranty_self_serve_contact_message(),
        intent=intent_label,
        handoff=True,
        handoff_reason=intent_label,
        quick_replies=[
            QuickReply(label="Back to menu", payload="menu"),
            QuickReply(label="Talk to Sales", payload="human"),
        ],
        tools_used=["warranty.submit_declined"],
        prefs_patch={
            "awaiting_warranty_submit_consent": False,
            "awaiting_warranty_submit_email": False,
            "technical_support_topic": intent_label,
            "awaiting_recommend": False,
        },
        flow_stage="warranty",
    )


def _warranty_submit_ask_email_reply(intent_label: str) -> SalesReply:
    return SalesReply(
        reply=warranty_submit_email_ask_message(),
        intent=intent_label,
        handoff=False,
        quick_replies=[
            QuickReply(label="No — I'll contact them", payload="warranty_submit:no"),
            QuickReply(label="Back to menu", payload="menu"),
        ],
        tools_used=["warranty.submit_email_ask"],
        prefs_patch={
            "awaiting_warranty_submit_consent": False,
            "awaiting_warranty_submit_email": True,
            "technical_support_topic": intent_label,
            "awaiting_recommend": False,
        },
        flow_stage="warranty",
    )


def _warranty_submit_capture_reply(email: str, prefs: Optional[dict]) -> SalesReply:
    topic = str((prefs or {}).get("technical_support_topic") or INTENT_WARRANTY_REDIRECT)
    question = str((prefs or {}).get("last_shopper_question") or "").strip()
    summary = (
        f"Warranty review request ({topic})"
        + (f": {question[:400]}" if question else "")
    )
    return SalesReply(
        reply=warranty_submit_saved_message(),
        intent=topic,
        handoff=True,
        handoff_reason="warranty_submit",
        quick_replies=[
            QuickReply(label="Back to menu", payload="menu"),
            QuickReply(label="Talk to Sales", payload="human"),
        ],
        tools_used=["warranty.submit_saved", "lead.capture"],
        prefs_patch={
            "awaiting_warranty_submit_consent": False,
            "awaiting_warranty_submit_email": False,
            "warranty_submit_saved": True,
            "technical_support_topic": topic,
            "awaiting_recommend": False,
            "followup_request_saved": True,
        },
        lead_capture={
            "email": email,
            "interest_summary": summary,
            "reason": "warranty_submit",
        },
        flow_stage="warranty",
    )


def _handoff_reply(intent: SalesIntent, *, message: str = "") -> SalesReply:
    if intent.label == INTENT_HUMAN:
        from config import SUPPORT_BUSINESS_HOURS

        return SalesReply(
            reply=("I've requested a sales specialist for you — you don't need to repeat the question or details "
                   "already in this chat. A team member has not yet confirmed they have joined, so if you'd rather not "
                   f"wait, call **+1-888-848-2630 ext. 2** ({SUPPORT_BUSINESS_HOURS}). "
                   "Sharing contact details for a follow-up is optional."),
            intent=INTENT_HUMAN, handoff=True, handoff_reason=INTENT_HUMAN,
            quick_replies=[QuickReply(label='Share contact for follow-up', payload='lead:email'),
                           QuickReply(label='Continue chatting', payload='menu')],
            tools_used=['human.requested'],
            prefs_patch={'human_requested': True, 'awaiting_pre_human_question': False,
                         'handoff_state': 'requested'},
            flow_stage='handoff',
        )
    if intent.label in {INTENT_WARRANTY_REDIRECT, INTENT_PARTS_TECHNICIAN}:
        return _warranty_submit_offer_reply(intent.label)
    reply = handoff_message(intent, customer_text=message) or (
        "Let me connect you with a human. Share your **email** and someone "
        "from our team will reach out within one business day."
    )
    return SalesReply(
        reply=reply,
        intent=intent.label,
        handoff=True,
        handoff_reason=intent.label,
        prefs_patch=({'sales_support_topic': intent.label, 'awaiting_recommend': False}
                     if intent.label in {'order_status', 'cancel_refund', 'order_change'} else None),
        quick_replies=[
            QuickReply(label="Share my email", payload="lead:email"),
            QuickReply(label="Back to menu", payload="menu"),
        ],
    )


def _price_candidates(limit: int = 3) -> list[ProductSpecs]:
    """A few mid-catalog anchors when the shopper didn't name a model."""
    active = [
        p
        for p in list_active_products()
        if p.price_usd and is_public_browse_pick(p)
    ]
    if not active:
        return []
    active.sort(key=lambda p: p.price_usd or 0)
    # Pick around the 25th / 50th / 75th percentile so we don't dump only cheap chairs.
    n = len(active)
    idxs = sorted({max(0, min(n - 1, int(n * frac))) for frac in (0.25, 0.5, 0.75)})
    picks: list[ProductSpecs] = []
    for i in idxs[:limit]:
        picks.append(active[i])
    return picks


def _price_extreme_product(message: str) -> Optional[ProductSpecs]:
    """Lowest / highest published storefront price — catalog fact, not a guess."""
    raw = message or ""
    active = [
        p
        for p in list_active_products()
        if p.price_usd and is_public_browse_pick(p)
    ]
    if not active:
        return None
    if re.search(r"\b(cheapest|least\s+expensive|lowest\s+price)\b", raw, re.I):
        return min(active, key=lambda p: p.price_usd or 1e9)
    if re.search(
        r"\b(most\s+expensive|highest\s+price|top[\s-]?of[\s-]?the[\s-]?line)\b",
        raw,
        re.I,
    ):
        return max(active, key=lambda p: p.price_usd or 0)
    return None


def _not_listed_reply(product: ProductSpecs, intent: str, *, domain: str) -> SalesReply:
    """A chair another of our stores sells: no price here, and never the other store's price."""
    return SalesReply(
        reply=(f"{not_listed_line([product.display_name], domain)}\n\n"
               "I can suggest a similar chair that is sold here, or Sales can tell you about this one."),
        intent=intent,
        quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"),
                       QuickReply(label=f"Specs for {product.display_name}", payload=f"specs:{product.handle}"),
                       QuickReply(label="Talk to a human", payload="human")],
        tools_used=["catalog.not_listed_here"],
        products=[product.as_public_dict()],
        prefs_patch={"pending_primary": product.display_name, "pending_product_url": None},
    )


def _price_reply(
    message: str,
    *,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    product = _guess_model_from_text(message)
    extreme_note = ""
    if product is None:
        extreme = _price_extreme_product(message)
        if extreme is not None:
            product = extreme
            if re.search(
                r"cheapest|least\s+expensive|lowest\s+price", message or "", re.I
            ):
                extreme_note = (
                    "Lowest **published catalog price** I can quote right now "
                    "(not a sale, and Costco-only listings are left out):\n\n"
                )
            else:
                extreme_note = (
                    "Highest **published catalog price** I can quote right now:\n\n"
                )
    if product is None:
        product = _resolve_focus_product(message, prefs, allow_named=False)
    if product is None:
        samples = _price_candidates()
        lines = [
            "Sure — which model are you asking about? Type the model name "
            "(e.g. *Osaki OS-Pro Maestro LE*), or tap **Recommend a chair** "
            "and I'll match fit first."
        ]
        if samples:
            lines.append("\nPopular catalog price points:")
            for p in samples:
                lines.append(f"- **{p.display_name}** — {_fmt_price(p.price_usd)}")
        return SalesReply(
            reply="\n".join(lines),
            intent=INTENT_PRICE,
            quick_replies=[
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
            products=[p.as_public_dict() for p in samples],
        )

    if not product.listed:
        return _not_listed_reply(product, INTENT_PRICE, domain=domain)
    live = fetch_live_stock(
        product.handle,
        domain=domain,
        title=product.title or product.display_name,
    )
    price_txt = _fmt_live_price(live, product.price_usd)
    if live is not None:
        availability = (
            "✅ Available to buy now."
            if live.in_stock
            else "⚠️ Not currently available to buy."
        )
    else:
        availability = (
            "✅ Currently in our active catalog; checkout confirms final availability."
            if product.status.lower() == "active"
            else "⚠️ This model is not in our active catalog right now — a rep can confirm availability."
        )
    price_source = (
        "This price was checked live on Shopify."
        if live is not None and live.price_usd is not None
        else "Live pricing was unavailable, so this is the latest catalog price."
    )
    reply = (
        f"{extreme_note}**{product.display_name}** — {price_txt}.\n\n"
        f"{availability}\n\n"
        f"{price_source}"
    )
    extra, close_quick, close_patch = _product_closeout(product, domain=domain)
    public = product.as_public_dict()
    if live is not None and live.price_usd is not None:
        public["price_usd"] = live.price_usd
        public["price_max_usd"] = live.price_max_usd
        public["stock"] = stock_badge(live)
    return SalesReply(
        reply=reply + extra,
        intent=INTENT_PRICE,
        quick_replies=[
            *close_quick,
            QuickReply(label=f"Specs for {product.display_name}", payload=f"specs:{product.handle}"),
            QuickReply(label="Compare with another model", payload="compare"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=[
            "catalog.resolve_product",
            *(["shopify.price_inventory"] if live is not None else []),
        ],
        products=[public],
        prefs_patch=close_patch,
    )


def _stock_reply(
    message: str,
    *,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    product = _resolve_focus_product(message, prefs)
    if product is None:
        return SalesReply(
            reply=(
                "Happy to check live inventory — which model? Type the name or "
                "tap **See all models**."
            ),
            intent=INTENT_STOCK,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
        )

    if not product.listed:
        return _not_listed_reply(product, INTENT_STOCK, domain=domain)
    live = fetch_live_stock(
        product.handle,
        domain=domain,
        title=product.title or product.display_name,
    )
    tools = ["catalog.resolve_product"]
    color = parse_asked_color(re.sub(r"\bwhite[\s-]+glove\b", " ", message or "", flags=re.I))
    if color:
        exact_handles = {store_handle(domain, product.handle), product.handle, product.handle.removesuffix('-massage-chair'), product.handle.removesuffix('-massage-chairs')}
        def title_key(value):
            return re.sub(r'[^a-z0-9]', '', (value or '').lower())
        exact_titles = {key for value in (product.title, product.display_name) if (key := title_key(value))}
        same_product = live is not None and (live.handle in exact_handles or title_key(live.title) in exact_titles)
        color_available = live.available_in_color(color) if same_product and live is not None else None
        if same_product:
            tools.append("shopify.inventory")
        if color_available is True:
            reply = (f"**{product.display_name}** in **{color}** is currently listed as **available to order**. "
                     "That does not confirm warehouse inventory or a delivery date.")
        elif color_available is False:
            reply = (f"Shopify does not currently list **{product.display_name}** in **{color}** as available to order. "
                     "I don't have a confirmed restock date.")
        else:
            reply = (f"I couldn't confirm live availability for **{product.display_name}** in **{color}**. "
                     "Select that color on the product page or ask Sales to verify it; another color's availability is not confirmation.")
    elif live is not None:
        tools.append("shopify.inventory")
        if live.in_stock:
            low = " (low stock)" if live.is_low else ""
            reply = (
                f"**{product.display_name}** is **available to buy** right now{low}.\n\n"
                "Exact configuration (color/options) is confirmed at checkout."
            )
        else:
            reply = (
                f"**{product.display_name}** is **not available to buy right now** "
                "(out of stock or not listed for sale). A rep can check restock — "
                "I won't invent a date."
            )
    elif product.status.lower() == "active":
        reply = (
            f"**{product.display_name}** is **active in our catalog**, but I "
            "couldn't reach live inventory just now. Checkout will show the "
            "final availability — or I can hand you to a rep."
        )
    else:
        reply = (
            f"**{product.display_name}** is **not in our active catalog** right now. "
            "A rep can confirm restock timing — I won't guess a date."
        )
    if re.search(r"\blead\s+time\b|\bhow\s+long\b|\bshipping\s+time\b", message or "", re.I):
        reply += (
            "\n\nI don't have a confirmed lead time. Sales can check it for this configuration, "
            "delivery ZIP code and service (curbside or White Glove)."
        )
    if asks_restock_alert(message or ""):
        reply += f"\n\n{RESTOCK_ALERT_FACT}"
    elif re.search(r"\brestock\w*|\bback\s+in\s+stock\b|\bwhen\b.{0,40}\b(?:available|back)\b", message or "", re.I) and \
            "restock" not in reply.lower():
        reply += (
            "\n\nIncoming inventory isn't published, so I don't have a restock date. "
            "A sales specialist can check whether it's expected back and when."
        )
    extra, close_quick, close_patch = _product_closeout(product, domain=domain)
    return SalesReply(
        reply=reply + extra,
        intent=INTENT_STOCK,
        quick_replies=[
            *close_quick,
            QuickReply(label="Check the price", payload=f"price:{product.handle}"),
            QuickReply(label="See similar models", payload="recommend"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=tools,
        products=[product.as_public_dict()],
        prefs_patch=close_patch,
    )


def _fmt_inches(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _in_recommend_wait(prefs: Optional[dict]) -> bool:
    data = prefs or {}
    if data.get("awaiting_recommend"):
        return True
    rec = data.get("recommend_prefs")
    if not isinstance(rec, dict) or not rec:
        return False
    if missing_ask(rec):
        return True
    space = (rec.get("space") or "").strip()
    if space in _COMPACT_SPACES and (
        _needs_doorway_inches(rec) or _needs_doorway_fit(rec)
    ):
        return True
    return False


def _resume_recommend_after_side(
    side: SalesReply,
    prefs: Optional[dict],
    *,
    domain: str,
) -> SalesReply:
    # Answer a named product question as its own turn. Keeping the unfinished
    # recommendation state lets the shopper resume without appending the same
    # height/focus interview to every direct feature question.
    if side.intent in {INTENT_SPECS, INTENT_PRICE, INTENT_STOCK} and side.products:
        return side
    rec = dict((prefs or {}).get("recommend_prefs") or {})
    side_patch = dict(side.prefs_patch or {})
    extra_rec = side_patch.get("recommend_prefs")
    if isinstance(extra_rec, dict):
        rec.update(extra_rec)
    merged = dict(prefs or {})
    merged["recommend_prefs"] = rec
    resume = _recommend_reply("recommend", domain=domain, prefs=merged)
    side.reply = side.reply.rstrip() + "\n\n" + resume.reply
    patch = dict(side.prefs_patch or {})
    patch.update(resume.prefs_patch or {})
    side.prefs_patch = patch
    side.quick_replies = resume.quick_replies
    side.intent = resume.intent
    side.flow_stage = resume.flow_stage
    side.handoff = resume.handoff
    side.tools_used = list(side.tools_used or []) + list(resume.tools_used or [])
    if resume.products and not side.products:
        side.products = resume.products
    return side


def _color_reply(
    message: str,
    *,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    color = parse_asked_color(message)
    product = _resolve_focus_product(message, prefs)
    checkout = "Exact color is confirmed at checkout."
    if product is None:
        asked = f"**{color}**" if color else "that color"
        return SalesReply(
            reply=(
                f"I can check {asked} once we know the chair. {checkout}\n\n"
                "Which **model**, or tell me the **user height** and I'll recommend?"
            ),
            intent=INTENT_STOCK,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.color"],
        )

    live = fetch_live_stock(
        product.handle,
        domain=domain,
        title=product.title or product.display_name,
    )
    tools = ["catalog.resolve_product", "catalog.color"]
    if live is not None:
        tools.append("shopify.inventory")
        if live.in_stock:
            low = " (low stock)" if live.is_low else ""
            stock_line = f"The chair is **available to buy** right now{low}."
        else:
            stock_line = (
                "The chair is **not available to buy right now** "
                "(out of stock or not listed for sale)."
            )
    elif product.status.lower() == "active":
        stock_line = (
            "It's **active in our catalog**; checkout confirms final availability."
        )
    else:
        stock_line = "This model is **not in our active catalog** right now."

    if color and product.colors:
        matched = color_is_listed(product, color)
        if matched:
            color_line = (
                f"**{product.display_name}** is listed in **{', '.join(matched)}**."
            )
        else:
            color_line = (
                f"I don't see **{color}** on the published options for "
                f"**{product.display_name}**. Listed: {', '.join(product.colors)}."
            )
    elif product.colors:
        color_line = (
            f"**{product.display_name}** listed colors: {', '.join(product.colors)}."
        )
    elif color:
        color_line = (
            f"**{product.display_name}** — I don't have published color options "
            f"to confirm **{color}** from the catalog."
        )
    else:
        color_line = (
            f"**{product.display_name}** — color options aren't listed in the "
            "catalog I can quote."
        )

    extra, close_quick, close_patch = _product_closeout(product, domain=domain)
    return SalesReply(
        reply=f"{color_line}\n\n{stock_line}\n\n{checkout}{extra}",
        intent=INTENT_STOCK,
        quick_replies=[
            *close_quick,
            QuickReply(label="Check the price", payload=f"price:{product.handle}"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=tools,
        products=[product.as_public_dict()],
        prefs_patch=close_patch,
    )


def _doorway_fit_reply(
    message: str,
    *,
    prefs: Optional[dict] = None,
    domain: str = "osakiusa.com",
) -> SalesReply:
    inches = _parse_doorway_inches_message(message or "")
    product = _resolve_focus_product(message, prefs)
    rec = dict((prefs or {}).get("recommend_prefs") or {})
    exact = extract_constraints(message)
    if exact.get('doorway_fit'):
        rec['doorway_fit'] = exact['doorway_fit']
    if inches is None:
        inches = _doorway_limit_in(rec)
    if inches is not None:
        rec["doorway_in"] = _fmt_inches(inches)
        if "space" not in rec:
            rec["space"] = "Narrow Doorway"

    if product is not None and inches is not None:
        fit = lookup_fit_spec(product.display_name)
        lines = [
            f"For a **{inches:g}\" doorway** and **{product.display_name}**:"
        ]
        if fit is not None and fit.door_asm_in is not None:
            lines.append(
                f"- Assembled doorway listed at **{fit.door_asm_in:g} in**."
            )
            if doorway_ok(product.display_name, limit_in=inches, mode="assembled"):
                lines.append("That assembled figure fits the width you gave.")
            else:
                lines.append(
                    "That assembled figure is wider than the doorway you gave."
                )
                if fit.door_dis_in is not None:
                    lines.append(
                        f"- Disassembled is listed at **{fit.door_dis_in:g} in**."
                    )
                    if rec.get('doorway_fit') == 'assembled':
                        lines.append('You excluded disassembly, so the disassembled figure does not satisfy your requirement.')
                    elif doorway_ok(
                        product.display_name, limit_in=inches, mode="disassembled"
                    ):
                        lines.append(
                            "Disassembly may be needed — I won't promise the "
                            "crew will do that."
                        )
                    else:
                        lines.append(
                            "Even the disassembled figure is wider than that doorway."
                        )
        else:
            lines.append(
                "I don't have a published doorway number for that chair. "
                "A specialist can confirm."
            )
        extra, close_quick, close_patch = _product_closeout(product, domain=domain)
        patch = dict(close_patch)
        patch["recommend_prefs"] = rec
        return SalesReply(
            reply="\n".join(lines) + extra,
            intent=INTENT_SPECS,
            quick_replies=[
                *close_quick,
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.doorway"],
            products=[product.as_public_dict()],
            prefs_patch=patch,
        )

    if product is not None:
        fit = lookup_fit_spec(product.display_name)
        doors = [f"**{value:g} in** {label}" for value, label in (
            (getattr(fit, "door_asm_in", None), "assembled"), (getattr(fit, "door_dis_in", None), "disassembled"),
        ) if value is not None]
        listed = (f"**{product.display_name}** lists a doorway clearance of {' and '.join(doors)}."
                  if doors else f"I don't have a published doorway number for **{product.display_name}**.")
        extra, close_quick, close_patch = _product_closeout(product, domain=domain)
        return SalesReply(
            reply=(f"{listed} What's the narrowest doorway width on the delivery path? "
                   "I'll check it against those figures." + extra),
            intent=INTENT_SPECS,
            quick_replies=[*close_quick, QuickReply(label="Talk to a human", payload="human")],
            tools_used=["catalog.doorway"],
            products=[product.as_public_dict()],
            prefs_patch={**close_patch, "recommend_prefs": rec},
        )
    inch_bit = f"**{inches:g}\"** " if inches is not None else ""
    return SalesReply(
        reply=(
            f"A {inch_bit}doorway is tight for some chairs. Which **model**, "
            "or tell me the **user height** and I'll only keep chairs that can fit?"
        ),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            *_HEIGHT_REPLIES,
            QuickReply(label="See all models", payload="list"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.doorway"],
        prefs_patch={"recommend_prefs": rec, "awaiting_recommend": True},
        flow_stage="ask_height",
    )


_SPEC_QUESTION_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bbluetooth\b", re.I), "bluetooth_speakers", "Bluetooth speakers"),
    (re.compile(r"\bbody[\s-]*scann?(?:ing)?\b", re.I), "body_scanning", "Body scanning"),
    (re.compile(r"\bzero[\s-]?grav", re.I), "zero_gravity", "Zero gravity"),
    (re.compile(r"\bheat(?:ing|er)?\b", re.I), "heating", "Heating"),
    (re.compile(r"\bairbags?\b", re.I), "airbag", "Airbags"),
    (re.compile(r"\bfoot\s*rollers?\b|\bcalf\s*rollers?\b", re.I), "foot_roller", "Foot/calf roller"),
    (re.compile(r"\b(?:sl|l|s)[\s-]?track\b|\btrack\s*type\b", re.I), "track_type", "Track"),
    (
        re.compile(
            r"\bmechanism\b|\b(?:2|3|4)\s*d\s+(?:roller|massage|mechanism)",
            re.I,
        ),
        "massage_mechanism",
        "Mechanism",
    ),
)


def _yes_no_spec(value: str) -> str:
    v = (value or "").strip().lower()
    if not v or v in {"n/a", "na", "none", "-", "no", "false", "0"}:
        return "No"
    if v in {"yes", "true", "1", "y"}:
        return "Yes"
    return value.strip()


def _specs_reply(
    message: str,
    *,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    product = _resolve_focus_product(message, prefs)
    if product is None:
        education = _feature_education_reply(message) or _general_attribute_reply(message)
        if education is not None:
            return education
    if product is None:
        return SalesReply(
            reply=(
                "Which model would you like specs for? Type the model name or "
                "tap **See all models**."
            ),
            intent=INTENT_SPECS,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
        )

    from sales_catalog import product_feature_answer
    specific_answer = product_feature_answer(product, message)
    if specific_answer is not None:
        extra, close_quick, close_patch = _product_closeout(product, domain=domain)
        return SalesReply(reply=specific_answer + extra, intent=INTENT_SPECS,
                          quick_replies=[*close_quick, QuickReply(label="Talk to a human", payload="human")],
                          tools_used=["catalog.resolve_product", "catalog.features"],
                          products=[product.as_public_dict()], prefs_patch=close_patch)

    public = product.as_public_dict()
    specs = public["specs"]
    fit = lookup_fit_spec(product.display_name)
    lines = [f"**{product.display_name}** — {_fmt_price(product.price_usd)}"]

    if re.search(r"\b(?:how\s+heavy|chair\s+weigh|chair\s+weight|weight\s+of\s+(?:the\s+)?chair)\b", message or "", re.I):
        lines.append("The chair's own weight is not verified in this catalog. Maximum user weight is a different specification; a specialist can confirm shipping and chair weight for this exact model.")
    if re.search(r"\b(?:min(?:imum)?|max(?:imum)?|supported|user)\b.{0,25}\bheight\b|\bheight\s+(?:range|limit)\b|"
                 r"\bwhat\s+height\b|\bheight\b.{0,30}\baccommodat\w*", message or "", re.I):
        heights = saved_heights((prefs or {}).get("recommend_prefs") or {})
        lines.append(
            "A height range for this exact model is not published. Our standard chairs are designed for users 5'0\"–6'2\" "
            "and our XL line for 6'3\"–6'5\"; "
            + ("this model is in the XL line." if is_xl_line(product) else "this model is a standard-line chair.")
            + (" " + " ".join(height_guidance(value, product) for value in heights.values()) if heights else
               " Outside those ranges, a specialist should confirm the fit.")
        )

    asked = [
        (label, key)
        for pattern, key, label in _SPEC_QUESTION_PATTERNS
        if pattern.search(message or "")
    ]
    if asked:
        lines.append("")
        for label, key in asked:
            val = str(specs.get(key) or "").strip()
            if not _spec_is_published(val):
                lines.append(f"- **{label}**: not listed")
            elif key in {"zero_gravity", "heating", "airbag", "foot_roller"}:
                shown = _spec_customer_value(val) or "not listed"
                lines.append(f"- **{label}**: {_yes_no_spec(shown) if shown != 'not listed' else shown}")
            else:
                shown = _spec_customer_value(val) or "not listed"
                lines.append(f"- **{label}**: {shown}")
        lines.append("\nFull quick specs:")

    for label, key in (
        ("Mechanism", "massage_mechanism"),
        ("Track", "track_type"),
        ("Zero gravity", "zero_gravity"),
        ("Heating", "heating"),
        ("Airbag", "airbag"),
        ("Foot roller", "foot_roller"),
        ("Auto programs", "auto_programs"),
        ("Massage styles", "massage_styles"),
    ):
        val = str(specs.get(key) or "").strip()
        shown = _spec_customer_value(val)
        if shown:
            lines.append(f"- **{label}**: {shown}")
    if fit is not None:
        fit_public = {
            "max_user_lb": fit.max_user_lb,
            "doorway_assembled_in": fit.door_asm_in,
            "doorway_disassembled_in": fit.door_dis_in,
            "wall_clearance_in": fit.wall_clearance_in,
        }
        public["fit_specs"] = fit_public
        if fit.max_user_lb is not None:
            lines.append(f"- **Maximum user weight**: {fit.max_user_lb:g} lb")
        if fit.door_asm_in is not None:
            lines.append(f"- **Doorway (assembled)**: {fit.door_asm_in:g} in")
        if fit.door_dis_in is not None:
            lines.append(f"- **Doorway (disassembled)**: {fit.door_dis_in:g} in")
        if fit.wall_clearance_in is not None:
            lines.append(f"- **Wall clearance**: {fit.wall_clearance_in:g} in")
    extra, close_quick, close_patch = _product_closeout(product, domain=domain)
    return SalesReply(
        reply="\n".join(lines) + extra,
        intent=INTENT_SPECS,
        quick_replies=[
            *close_quick,
            QuickReply(label="Check the price", payload=f"price:{product.handle}"),
            QuickReply(label="Compare with another model", payload="compare"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.resolve_product"],
        products=[public],
        prefs_patch=close_patch,
    )


_HEIGHT_REPLIES = (
    QuickReply(label='Under 5\'4"', payload="recommend:height:petite"),
    QuickReply(label='5\'4"–5\'11"', payload="recommend:height:average"),
    QuickReply(label='6\'0"–6\'2"', payload="recommend:height:tall"),
    QuickReply(label='6\'3"+', payload="recommend:height:extra_tall"),
)

_WEIGHT_REPLIES = (
    QuickReply(label="≤180 lb", payload="recommend:weight:le180"),
    QuickReply(label="181–220 lb", payload="recommend:weight:181_220"),
    QuickReply(label="221–260 lb", payload="recommend:weight:221_260"),
    QuickReply(label="261–300 lb", payload="recommend:weight:261_300"),
    QuickReply(label="301+ lb", payload="recommend:weight:301_plus"),
)

_GOAL_REPLIES = (
    QuickReply(label="Neck & shoulders", payload="recommend:goal:neck"),
    QuickReply(label="Lower back", payload="recommend:goal:lower_back"),
    QuickReply(label="Foot & calf", payload="recommend:goal:feet"),
    QuickReply(label="Full-body relax", payload="recommend:goal:full_body"),
)

_INTENSITY_REPLIES = (
    QuickReply(label="Gentle", payload="recommend:intensity:gentle"),
    QuickReply(label="Balanced", payload="recommend:intensity:balanced"),
    QuickReply(label="Strong / deep", payload="recommend:intensity:strong"),
    QuickReply(label="Highly adjustable", payload="recommend:intensity:adjustable"),
)

_FOOT_REPLIES = (
    QuickReply(label="Foot not important", payload="recommend:foot:not_important"),
    QuickReply(label="Foot important", payload="recommend:foot:important"),
    QuickReply(label="Foot is top priority", payload="recommend:foot:top"),
)

_SPACE_REPLIES = (
    QuickReply(label="No space issue", payload="recommend:space:none"),
    QuickReply(label="Small room", payload="recommend:space:small_room"),
    QuickReply(label="Narrow doorway", payload="recommend:space:narrow_door"),
)

_DOORWAY_INCH_REPLIES = (
    QuickReply(label='28"', payload="recommend:doorway:28"),
    QuickReply(label='30"', payload="recommend:doorway:30"),
    QuickReply(label='32"', payload="recommend:doorway:32"),
    QuickReply(label="Not sure", payload="recommend:doorway:skip"),
)

_DOORWAY_FIT_REPLIES = (
    QuickReply(label="Assembled only", payload="recommend:doorway_fit:assembled"),
    QuickReply(
        label="OK to disassemble",
        payload="recommend:doorway_fit:disassembled",
    ),
    QuickReply(label="Not sure", payload="recommend:doorway_fit:assembled"),
)

_COMPACT_SPACES = frozenset({"Narrow Doorway", "Small Room"})

def _why_pick(product: ProductSpecs, request: RecommendationRequest) -> str:
    """One short reason so recommendations don't feel like a random list."""
    bits: list[str] = []
    if request.budget_usd and product.price_usd is not None:
        bits.append(f"near your ${request.budget_usd:,.0f} budget")
    if request.height_in and needs_xl_line(request.height_in) and is_xl_line(product):
        bits.append("XL line for 6'3\"–6'5\" users")
    if "back" in request.focus_areas and product.track_type in {"L-Track", "SL-Track"}:
        bits.append("strong back / full-body track coverage")
    if "neck" in request.focus_areas and product.massage_mechanism in {"3D", "4D"}:
        bits.append(f"{product.massage_mechanism} depth for neck/shoulders")
    if "feet" in request.focus_areas and "yes" in (product.foot_roller or "").lower():
        bits.append("includes foot/calf rollers")
    if product.massage_mechanism and not bits:
        bits.append(f"{product.massage_mechanism} mechanism")
    elif product.massage_mechanism and product.massage_mechanism not in " ".join(bits):
        bits.append(product.massage_mechanism)
    return "; ".join(bits[:2])


def _parse_doorway_inches_message(text: str) -> Optional[float]:
    """Pull a doorway width like 30\" / 32 in from free text."""
    return doorway_width_from_text(text)


def _needs_doorway_inches(prefs: dict[str, str]) -> bool:
    space = (prefs.get("space") or "").strip()
    if space not in _COMPACT_SPACES:
        return False
    return not (prefs.get("doorway_in") or "").strip()


def _needs_doorway_fit(prefs: dict[str, str]) -> bool:
    """After inches (not skip), ask assembled vs disassemble once."""
    raw = (prefs.get("doorway_in") or "").strip().lower()
    if not raw or raw == "skip":
        return False
    return not (prefs.get("doorway_fit") or "").strip()


def _doorway_limit_in(prefs: dict[str, str]) -> Optional[float]:
    raw = (prefs.get("doorway_in") or "").strip().lower()
    if not raw or raw == "skip":
        return None
    try:
        return float(raw.rstrip("+"))
    except ValueError:
        return None


def _doorway_fit_mode(prefs: dict[str, str]) -> str:
    mode = (prefs.get("doorway_fit") or "assembled").strip().lower()
    if mode in {"assembled", "disassembled", "either"}:
        return mode
    return "assembled"


def _clarify_doorway_inches(prefs: dict[str, str]) -> SalesReply:
    return SalesReply(
        reply=(
            "What's the **narrowest doorway** on the delivery path "
            "(inches)?\n\n"
            "I'll only keep chairs that can fit — or tap **Not sure** to skip."
        ),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            *_DOORWAY_INCH_REPLIES,
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cases.clarify"],
        prefs_patch={"recommend_prefs": prefs, "awaiting_recommend": True},
        flow_stage="ask_doorway",
    )


def _clarify_doorway_fit(prefs: dict[str, str]) -> SalesReply:
    inches = (prefs.get("doorway_in") or "").strip()
    inch_bit = f' ({inches}")' if inches and inches != "skip" else ""
    return SalesReply(
        reply=(
            f"Got it{inch_bit}. Can the delivery team **fully disassemble** "
            "the chair if needed?\n\n"
            "**Assembled only** uses the stricter clearance. "
            "**OK to disassemble** may unlock a few more models."
        ),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            *_DOORWAY_FIT_REPLIES,
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cases.clarify"],
        prefs_patch={"recommend_prefs": prefs, "awaiting_recommend": True},
        flow_stage="ask_doorway_fit",
    )



def _hard_limits_rule_out_catalog(prefs: dict[str, str]) -> bool:
    """True when the customer's explicit limits alone exclude every active chair."""
    explicit = {key: prefs[key] for key in ("budget_max_usd", "weight_lb", "mechanism", "excluded_mechanisms",
                                            "allowed_mechanisms", "doorway_in", "doorway_fit", "track", "chair_width_in") if prefs.get(key)}
    if explicit.get("doorway_in") == "skip":
        explicit.pop("doorway_in")
    if not any(key in explicit for key in ("budget_max_usd", "weight_lb", "mechanism", "doorway_in", "track", "chair_width_in")):
        return False
    modes = [explicit] if explicit.get("doorway_fit") or "doorway_in" not in explicit else [
        {**explicit, "doorway_fit": mode} for mode in ("assembled", "disassembled")
    ]
    return not any(
        product.price_usd is not None and not _product_gate_misses(product, limits)
        for product in list_home_chairs() for limits in modes
    )


def _clarify_recommend(missing: str, prefs: dict[str, str]) -> SalesReply:
    if missing != "doorway_in" and _hard_limits_rule_out_catalog(prefs):
        return _no_fit_recommend_reply(prefs)
    patch = {"recommend_prefs": prefs, "awaiting_recommend": True}
    stage = f"ask_{missing}" if missing in {
        "height", "weight", "goal", "intensity", "foot", "space", "doorway_in",
        "doorway_fit",
    } else "ask_height"
    if missing == "height":
        weight = f"{float(prefs['weight_lb']):g} lb user" if prefs.get("weight_lb") else ""
        limits = ", ".join(bit for bit in (weight, stated_limits_label(prefs)) if bit)
        noted = f"Noted: **{limits}**. I'll only show chairs that meet these.\n\n" if limits else ""
        return SalesReply(
            reply=(
                f"{noted}What's the **user height**? Tap a range, or type it "
                "(like *5'10*). Then I'll ask the main focus and look for "
                "models within your requirements."
            ),
            intent=INTENT_RECOMMEND,
            quick_replies=[*_HEIGHT_REPLIES, QuickReply(label="Talk to a human", payload="human")],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    if missing == "weight":
        if prefs.get("weight_unknown"):
            patch["recommend_prefs"] = {**prefs, "weight_unknown": "asked"}
        return SalesReply(
            reply="Thanks. Roughly what **weight range**? Tap one, or type it (like *320 lb*).",
            intent=INTENT_RECOMMEND,
            # Tidio shows five buttons; drop the lightest range so 301+ lb is always offered.
            quick_replies=[*_WEIGHT_REPLIES[1:], QuickReply(label="Talk to a human", payload="human")],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    if missing == "space":
        return SalesReply(
            reply=(
                "Any **doorway / space** constraint?\n\n"
                "Narrow doorways and tight rooms matter for delivery and placement."
            ),
            intent=INTENT_RECOMMEND,
            quick_replies=[*_SPACE_REPLIES, QuickReply(label="Talk to a human", payload="human")],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    if missing == "doorway_in":
        return _clarify_doorway_inches(prefs)
    if missing == "doorway_fit":
        return _clarify_doorway_fit(prefs)
    if missing == "goal":
        return SalesReply(
            reply=(
                "What's the **main focus**? Tap one, or type *back*, *neck*, "
                "or *feet*."
            ),
            intent=INTENT_RECOMMEND,
            quick_replies=[*_GOAL_REPLIES, QuickReply(label="Talk to a human", payload="human")],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    if missing == "intensity":
        return SalesReply(
            reply="Preferred **massage intensity**?",
            intent=INTENT_RECOMMEND,
            quick_replies=[
                *_INTENSITY_REPLIES,
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    if missing == "foot":
        return SalesReply(
            reply="How important are **foot & calf** rollers / kneading?",
            intent=INTENT_RECOMMEND,
            quick_replies=[*_FOOT_REPLIES, QuickReply(label="Talk to a human", payload="human")],
            tools_used=["cases.clarify"],
            prefs_patch=patch,
            flow_stage=stage,
        )
    return SalesReply(
        reply="Got it. What's the **user height**?",
        intent=INTENT_RECOMMEND,
        quick_replies=[*_HEIGHT_REPLIES, QuickReply(label="Talk to a human", payload="human")],
        tools_used=["cases.clarify"],
        prefs_patch=patch,
        flow_stage="ask_height",
    )


def _why_case_pick_lines(
    *,
    prefs: dict[str, str],
    reason: str,
    product: Optional[ProductSpecs],
    priority_note: Optional[str] = None,
) -> list[str]:
    """Customer-facing 'why this chair' bullets from fit guide + catalog facts."""
    lines = ["**Why we recommend it:**"]
    fit_bits: list[str] = []
    if prefs.get("goal"):
        fit_bits.append(f"targets **{prefs['goal']}**")
    if prefs.get("height"):
        fit_bits.append(f"height preference **{prefs['height']}** (fit verification needed)")
    if prefs.get("weight"):
        fit_bits.append(f"rated for **{prefs['weight']}**")
    if prefs.get("intensity"):
        fit_bits.append(f"requested **{prefs['intensity']}** intensity (pressure verification needed)")
    if fit_bits:
        lines.append("• Built around your fit: " + "; ".join(fit_bits) + ".")
    cleaned_reason = (reason or "").strip()
    if cleaned_reason:
        lines.append(f"• {cleaned_reason}")
    if product is not None:
        bits = [
            bit
            for bit in (product.massage_mechanism, product.track_type)
            if bit
        ]
        if bits:
            lines.append(
                "• This model’s hardware: **"
                + " + ".join(bits)
                + "**."
            )
        if product.price_usd is not None:
            lines.append(f"• Listed around {_fmt_price(product.price_usd)} on the storefront.")
    if priority_note:
        # Strip markdown stars for nested reuse; caller may already bold names.
        note = re.sub(r"\*\*([^*]+)\*\*", r"\1", priority_note).strip()
        if note:
            lines.append(f"• {note}")
    if len(lines) == 1:
        lines.append("• Best match from our sales fit guide for your answers.")
    return lines


def _short_height_label(height: str) -> str:
    text = (height or "").strip()
    inner = re.search(r"\(([^)]+)\)", text)
    return inner.group(1).strip() if inner else text


_DOORWAY_IN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*in(?:ch(?:es)?)?\s*min(?:imum)?\s*doorway",
    re.I,
)


def _parse_min_doorway_in(reason: str) -> Optional[float]:
    match = _DOORWAY_IN_RE.search(reason or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _compact_space(prefs: dict[str, str]) -> bool:
    return (prefs.get("space") or "") in {"Narrow Doorway", "Small Room"}


def _stock_rank(snap: Optional[LiveStockSnapshot]) -> int:
    if snap is None:
        return 1
    if snap.in_stock:
        return 0
    return 2


def _model_doorway_key(
    model_name: str,
    *,
    reason: str,
    mode: str,
) -> float:
    """Per-model doorway inches for sort/filter; 999 = unknown."""
    door = doorway_inches_for_model(model_name, mode=mode)
    if door is not None:
        return door
    parsed = _parse_min_doorway_in(reason)
    return parsed if parsed is not None else 999.0


def _passes_fit_gates(
    model_name: str,
    prefs: dict[str, str],
    *,
    limit: Optional[float],
    mode: str,
) -> bool:
    product = resolve_product(model_name)
    if product_constraint_issues(product, prefs):
        return False
    if not weight_ok(model_name, prefs.get("weight") or ""):
        return False
    if not wall_ok(model_name, prefs.get("space") or ""):
        return False
    if not doorway_ok(model_name, limit_in=limit, mode=mode):
        return False
    return True


def _collect_tier_candidates(
    prefs: dict[str, str],
    *,
    budgets: tuple[str, ...],
    brand: str,
    used_models: set[str],
) -> list[tuple[str, str, float]]:
    """Return (model_name, reason, doorway_in_or_999) candidates for a tier."""
    seen: set[str] = set()
    out: list[tuple[str, str, float]] = []
    limit = _doorway_limit_in(prefs)
    mode = _doorway_fit_mode(prefs)

    def _gather(*, apply_hard_filter: bool) -> list[tuple[str, str, float]]:
        local: list[tuple[str, str, float]] = []
        local_seen: set[str] = set()
        for budget in budgets:
            match = lookup_case(
                enrich_implied_prefs({**prefs, "budget": budget}),
                brand=brand,
            )
            if match is None:
                continue
            lead, others, _ = rank_case_models(
                match.primary_model,
                match.alternative_1,
                match.alternative_2,
                brand=brand,
            )
            reason = match.reason or ""
            for name in [lead, *others]:
                if not name or name in used_models or name in local_seen:
                    continue
                if apply_hard_filter and not _passes_fit_gates(
                    name, prefs, limit=limit, mode=mode
                ):
                    continue
                local_seen.add(name)
                door_key = _model_doorway_key(name, reason=reason, mode=mode)
                local.append((name, reason, door_key))
        return local

    return _gather(apply_hard_filter=True)


def _choose_tier_pick(
    candidates: list[tuple[str, str, float]],
    *,
    domain: str,
    prefer_compact: bool,
    prefs: Optional[dict] = None,
) -> Optional[tuple[str, Optional[ProductSpecs], Optional[LiveStockSnapshot], str, Optional[float]]]:
    """Pick best candidate by stock, then doorway when space is tight, then list order."""
    if not candidates:
        return None
    products = {name: resolve_product(name) for name, _, _ in candidates}
    lookups: list[tuple[str, Optional[str]]] = [
        (product.handle, product.title or product.display_name or name)
        for name, product in products.items() if product is not None
    ]
    snapshots = {}
    for start in range(0, len(lookups), 32):
        snapshots.update(fetch_stock_many(lookups[start:start + 32], domain=domain, fetcher=fetch_live_stock))
    scored: list[tuple] = []
    for idx, (name, reason, door_key) in enumerate(candidates):
        product = products[name]
        snap = snapshots.get(product.handle) if product is not None else None
        live_price = getattr(snap, 'price_usd', None) if snap else None
        if product_constraint_issues(product, prefs or {}, price_usd=live_price):
            continue
        door_sort = door_key if prefer_compact else 0.0
        scored.append(
            (
                _stock_rank(snap),
                door_sort,
                idx,
                name,
                product,
                snap,
                reason,
                door_key if door_key < 999 else None,
            )
        )
    if not scored:
        return None
    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    best = scored[0]
    return best[3], best[4], best[5], best[6], best[7]


def _product_gate_misses(product: ProductSpecs, prefs: dict[str, str]) -> list[str]:
    """Every hard limit a chair misses, using the same gates as the tier picks."""
    misses = list(dict.fromkeys(product_constraint_issues(product, prefs)))
    name = product.display_name
    if not weight_ok(name, prefs.get("weight") or "") and "weight_capacity" not in misses:
        misses.append("weight_capacity")
    if not wall_ok(name, prefs.get("space") or ""):
        misses.append("space")
    limit = _doorway_limit_in(prefs)
    if not doorway_ok(name, limit_in=limit, mode=_doorway_fit_mode(prefs)) and "doorway" not in misses:
        misses.append("doorway")
    return misses


def _verified_catalog_picks(
    prefs: dict[str, str],
    *,
    request: RecommendationRequest,
    domain: str,
) -> list[tuple[ProductSpecs, Optional[LiveStockSnapshot]]]:
    """Best active chair per price shelf that clears every saved limit (whole catalog)."""
    passing = [
        product for product in list_home_chairs()
        if product.price_usd is not None and not _product_gate_misses(product, prefs)
    ]
    if not passing:
        return []
    lookups: list[tuple[str, Optional[str]]] = [(p.handle, p.title or p.display_name) for p in passing]
    snapshots: dict = {}
    for start in range(0, len(lookups), 32):
        snapshots.update(fetch_stock_many(lookups[start:start + 32], domain=domain, fetcher=fetch_live_stock))
    shelves: dict[str, list[tuple]] = {}
    for product in passing:
        snap = snapshots.get(product.handle)
        live_price = getattr(snap, "price_usd", None) if snap else None
        if product_constraint_issues(product, prefs, price_usd=live_price):
            continue
        price = live_price if live_price is not None else product.price_usd
        tier = price_tier_label(price) or ""
        shelves.setdefault(tier, []).append(
            (_stock_rank(snap), missing_features(product, prefs), -fit_score(product, request), price, product.display_name, product, snap)
        )
    picks = []
    for label, _, _ in PRICE_TIERS:
        rows = sorted(shelves.get(label, []), key=lambda row: row[:5])
        if rows:
            picks.append((rows[0][5], rows[0][6]))
    return picks


def _published_doorway(product: ProductSpecs, mode: str) -> Optional[float]:
    fit = lookup_fit_spec(product.display_name)
    return fit.doorway_for_mode(mode) if fit else None


def stated_limits_label(prefs: dict[str, str]) -> str:
    """The hard limits the customer named (budget, mechanism, track), in their words."""
    bits = []
    budget = str((prefs or {}).get("budget_max_usd") or "")
    if budget.replace(".", "", 1).isdigit():
        bits.append(f"under ${float(budget):,.0f}")
    allowed = [value for value in str((prefs or {}).get("allowed_mechanisms") or "").split(",") if value]
    if allowed:
        bits.append(" or ".join(allowed))
    elif (prefs or {}).get("mechanism"):
        bits.append(str(prefs["mechanism"]))
    if (prefs or {}).get("track"):
        bits.append(str(prefs["track"]))
    if (prefs or {}).get("chair_width_in"):
        bits.append(f'{prefs["chair_width_in"]}" wide or less')
    return ", ".join(bits)


def _miss_phrase(product: ProductSpecs, miss: str, prefs: dict[str, str]) -> str:
    if miss == "not_listed":
        return "isn't listed on this site"
    if miss == "budget":
        cap = float(prefs.get("budget_max_usd") or 0)
        return f"{_fmt_price(product.price_usd)} is above your ${cap:,.0f} budget"
    if miss == "weight_capacity":
        fit = lookup_fit_spec(product.display_name)
        cap = getattr(fit, "max_user_lb", None) if fit else None
        need = prefs.get("weight_lb") or prefs.get("weight") or "your saved weight"
        if cap:
            return f"lists a {cap:g} lb maximum user weight (you need {need} lb)"
        return "has no published maximum user weight"
    if miss == "doorway":
        mode = _doorway_fit_mode(prefs)
        width = _published_doorway(product, mode)
        door = prefs.get("doorway_in") or ""
        label = "with disassembly" if mode == "disassembled" else "assembled"
        if width is not None:
            return f'needs a {width:g}" doorway {label} (yours is {door}")'
        return f"has no published {label} doorway width"
    if miss == "mechanism":
        listed = product.massage_mechanism or "an unlisted mechanism"
        wanted = prefs.get("mechanism") or prefs.get("allowed_mechanisms") or "mechanism"
        return f"is {listed}, not the {wanted} you asked for"
    if miss == "excluded_mechanism":
        return f"is {product.massage_mechanism}, which you ruled out"
    if miss == "track":
        listed = product.track_type or "an unlisted track"
        return f"has {listed}, not the {prefs.get('track')} you asked for"
    if miss == "chair_width":
        width = standing_width(product)
        return f'is {width:g}" wide (you asked for {prefs.get("chair_width_in")}")' if width else "has no published width"
    if miss == "space":
        return "does not have a verified small-room wall clearance"
    if miss == "height":
        return f"is a standard-line chair (designed for up to 6'2\"; you are {feet(float(prefs['height_in']))})"
    return "misses one saved limit"


def _closest_catalog_misses(prefs: dict[str, str], *, limit: int = 3) -> list[tuple[ProductSpecs, str]]:
    """Active chairs that miss exactly one saved limit, closest gap first."""
    rows = []
    for product in list_home_chairs():
        if product.price_usd is None:
            continue
        misses = _product_gate_misses(product, prefs)
        if len(misses) != 1:
            continue
        miss = misses[0]
        gap = 1.0
        if miss == "budget" and prefs.get("budget_max_usd"):
            cap = float(prefs["budget_max_usd"])
            gap = (product.price_usd - cap) / cap if cap else 1.0
        elif miss == "doorway":
            doorway_limit = _doorway_limit_in(prefs)
            width = _published_doorway(product, _doorway_fit_mode(prefs))
            if doorway_limit and width is not None:
                gap = (width - doorway_limit) / doorway_limit
        elif miss == "chair_width":
            width = standing_width(product)
            asked = float(prefs["chair_width_in"])
            gap = (width - asked) / asked if width else 9.0
        elif miss == "weight_capacity" and prefs.get("weight_lb"):
            fit = lookup_fit_spec(product.display_name)
            cap = getattr(fit, "max_user_lb", None) if fit else None
            need = float(prefs["weight_lb"])
            if cap:
                gap = (need - cap) / need
        rows.append((gap, product.price_usd, product.display_name, product, miss))
    rows.sort(key=lambda row: row[:3])
    return [(row[3], _miss_phrase(row[3], row[4], prefs)) for row in rows[:limit]]


def _no_fit_recommend_reply(
    prefs: dict[str, str],
    *,
    defaults_applied: Optional[list[str]] = None,
) -> SalesReply:
    """Honest empty result when hard fit gates leave no tier picks."""
    bits: list[str] = []
    if prefs.get('budget_max_usd'):
        bits.append(f"a **${float(prefs['budget_max_usd']):,.0f} maximum budget**")
    if prefs.get('mechanism'):
        bits.append(f"a **{prefs['mechanism']} mechanism**")
    if prefs.get('weight_lb'):
        bits.append(f"a published capacity of at least **{prefs['weight_lb']} lb**")
    door = (prefs.get("doorway_in") or "").strip()
    if door and door != "skip":
        mode = _doorway_fit_mode(prefs)
        mode_bit = (
            " (assembled)"
            if mode == "assembled"
            else " (with disassembly)"
            if mode == "disassembled"
            else ""
        )
        bits.append(f'a **{door}"** doorway{mode_bit}')
    if prefs.get("chair_width_in"):
        bits.append(f'a chair **{prefs["chair_width_in"]}"** wide or less')
    if prefs.get("weight") and not prefs.get('weight_lb'):
        bits.append(f"**{prefs['weight']}** capacity")
    if needs_xl_line(prefs.get("height_in")):
        bits.append(f"an **XL-line chair** for your {feet(float(prefs['height_in']))} height")
    if prefs.get("space") == "Small Room":
        bits.append("**small-room** wall clearance")
    constraint = ", ".join(bits) if bits else "your fit answers"
    lines = [
        f"I checked every active chair, and none clears all of these published limits: {constraint}.",
        "",
    ]
    closest = _closest_catalog_misses(prefs)
    if closest:
        lines.append("Closest chairs — each misses only one limit:")
        lines.extend(f"• **{product.display_name}** — {phrase}" for product, phrase in closest)
        lines.append("")
    lines.extend([
        "You can:",
        "• Adjust the limit that blocks the closest chair (budget, doorway or disassembly)",
        "• Relax the space constraint",
        "• Talk to a specialist for custom delivery options",
        "",
    ])
    defaults_note = format_defaults_note(defaults_applied or [], prefs)
    if defaults_note:
        lines.append(defaults_note)
        lines.append("")
    lines.append("Or ask to visit the Carrollton showroom.")
    replies = [
        QuickReply(label="Widen doorway / skip", payload="recommend:doorway:skip"),
        QuickReply(
            label="OK to disassemble",
            payload="recommend:doorway_fit:disassembled",
        ),
        QuickReply(label="No space issue", payload="recommend:space:none"),
        QuickReply(label="Talk to a human", payload="human"),
        QuickReply(label="Visit showroom", payload="cta:showroom"),
    ]
    return SalesReply(
        reply="\n".join(lines).rstrip(),
        intent=INTENT_RECOMMEND,
        quick_replies=replies,
        tools_used=["cases.nofit"],
        prefs_patch={"recommend_prefs": prefs, "awaiting_recommend": False,
                     "pending_tier_picks": [], "pending_primary": "",
                     "pending_product_url": "", "pending_pick_summary": ""},
        flow_stage="recommend_nofit",
    )


def _tiered_case_recommend_reply(
    prefs: dict[str, str],
    *,
    domain: str,
    request: RecommendationRequest,
    defaults_applied: Optional[list[str]] = None,
) -> Optional[SalesReply]:
    """Fit-first recommend: one primary pick per Value / Mid / Premium budget band."""
    brand = brand_for_domain(domain)
    if not cases_available(brand):
        return None

    fit_bits = [
        prefs.get("height"),
        prefs.get("weight"),
        prefs.get("space"),
        prefs.get("goal"),
    ]
    fit_label = ", ".join(b for b in fit_bits if b) or "your answers"
    header = f"Based on **{fit_label}**, here are three options:"
    if stated_limits_label(prefs):
        header = f"Based on **{fit_label}** and your limits (**{stated_limits_label(prefs)}**), here are three options:"

    public_products: list[dict] = []
    used_models: set[str] = set()
    picked: list[dict] = []
    stock_checked = False
    prefer_compact = _compact_space(prefs)

    for tier_label, budgets in TIER_BUDGETS:
        candidates = _collect_tier_candidates(
            prefs,
            budgets=budgets,
            brand=brand,
            used_models=used_models,
        )
        chosen = _choose_tier_pick(
            candidates,
            domain=domain,
            prefer_compact=prefer_compact,
            prefs=prefs,
        )
        if chosen is None:
            continue
        pick_name, product, snap, reason, doorway_in = chosen
        if snap is not None:
            stock_checked = True
        # Swap to an in-stock alt when the lead is confirmed OOS.
        if snap is not None and not snap.in_stock:
            for alt_name, alt_reason, alt_door in candidates:
                if alt_name == pick_name:
                    continue
                alt_product = resolve_product(alt_name)
                if alt_product is None:
                    continue
                alt_snap = fetch_live_stock(
                    alt_product.handle,
                    domain=domain,
                    title=alt_product.title or alt_product.display_name or alt_name,
                )
                if alt_snap is not None and alt_snap.in_stock:
                    if product_constraint_issues(alt_product, prefs, price_usd=getattr(alt_snap, 'price_usd', None)):
                        continue
                    pick_name, product, snap = alt_name, alt_product, alt_snap
                    reason = alt_reason
                    doorway_in = alt_door if alt_door < 999 else None
                    break

        used_models.add(pick_name)
        badge = stock_badge(snap) if stock_checked else None
        store_handle = (snap.handle if snap and snap.handle else None) or (
            product.handle if product else None
        )
        url = product_page_url(domain, store_handle or "") if store_handle else None
        display = (product.display_name if product else None) or pick_name
        live_price = getattr(snap, "price_usd", None) if snap is not None else None
        catalog_price = product.price_usd if product else None
        show_price = live_price if live_price is not None else catalog_price
        picked.append(
            {
                "tier": price_tier_label(show_price) or "Price not verified",
                "pick_name": pick_name,
                "product": product,
                "snap": snap,
                "doorway_in": doorway_in,
                "badge": badge,
                "url": url,
                "display": display,
                "show_price": show_price,
                "price": _fmt_live_price(snap, catalog_price),
                "reason": reason,
            }
        )

    # The shortlist for this height and focus may lack a feature the shopper named: take the
    # same price shelf's best chair that lists more of them.
    if any(missing_features(row["product"], prefs) for row in picked):
        shelf = {}
        for product, snap in _verified_catalog_picks(prefs, request=request, domain=domain):
            price = getattr(snap, "price_usd", None) if snap is not None else None
            shelf[price_tier_label(price if price is not None else product.price_usd)] = (product, snap)
        for row in picked:
            product, snap = shelf.get(row["tier"], (None, None))
            if (product is None or product.handle in {r["product"].handle for r in picked if r["product"] is not None}
                    or missing_features(product, prefs) >= missing_features(row["product"], prefs)
                    or _stock_rank(snap) > _stock_rank(row["snap"])):
                continue
            live = getattr(snap, "price_usd", None) if snap is not None else None
            row.update(pick_name=product.display_name, product=product, snap=snap, display=product.display_name, reason="",
                       doorway_in=_published_doorway(product, _doorway_fit_mode(prefs)),
                       badge=stock_badge(snap) if snap is not None else None,
                       url=product_page_url(domain, (snap.handle if snap and snap.handle else None) or product.handle),
                       show_price=live if live is not None else product.price_usd, price=_fmt_live_price(snap, product.price_usd))

    catalog_scan = False
    if not picked:
        for product, snap in _verified_catalog_picks(prefs, request=request, domain=domain):
            if snap is not None:
                stock_checked = True
            url = product_page_url(domain, (snap.handle if snap and snap.handle else None) or product.handle)
            live_price = getattr(snap, "price_usd", None) if snap is not None else None
            show_price = live_price if live_price is not None else product.price_usd
            picked.append(
                {
                    "tier": price_tier_label(show_price) or "Price not verified",
                    "pick_name": product.display_name,
                    "product": product,
                    "snap": snap,
                    "doorway_in": _published_doorway(product, _doorway_fit_mode(prefs)),
                    "badge": stock_badge(snap) if snap is not None else None,
                    "url": url,
                    "display": product.display_name,
                    "show_price": show_price,
                    "price": _fmt_live_price(snap, product.price_usd),
                    "reason": "",
                }
            )
        catalog_scan = bool(picked)
    if not picked:
        return _no_fit_recommend_reply(prefs, defaults_applied=defaults_applied)

    count_label = '1 option' if len(picked) == 1 else f'{len(picked)} options'
    limits = stated_limits_label(prefs)
    are = "is" if len(picked) == 1 else "are"
    header = f"Based on **{fit_label}**, here {are} {count_label} within the verified constraints:"
    if limits:
        header = (f"Based on **{fit_label}** and your limits (**{limits}**), "
                  f"here {are} {count_label} that {'meets' if len(picked) == 1 else 'meet'} them:")
    if catalog_scan:
        header += (
            "\n\n_The usual shortlist for this profile missed at least one of your limits, "
            "so I checked every active chair against them._"
        )

    blurbs = _contrast_tier_blurbs(
        [row["product"] for row in picked],
        prefs=prefs,
        doorway_ins=[row["doorway_in"] for row in picked],
    )
    lines = [header, ""]
    tier_leads: list[dict] = []
    for n, row in enumerate(picked, start=1):
        stock_bit = f" · *{row['badge']}*" if row["badge"] else ""
        lines.append(
            f"**{n}. {row['tier']}** — **{row['display']}** · {row['price']}{stock_bit}"
        )
        if n <= len(blurbs) and blurbs[n - 1]:
            lines.append(blurbs[n - 1])
        wanted = feature_line(row["product"], prefs)
        if wanted:
            lines.append(wanted)
        if prefs.get("chair_width_in") and (wide := standing_width(row["product"])):
            lines.append(f'{wide:g}" wide')
        if row["url"]:
            lines.append(row["url"])
        product = row["product"]
        if product is not None:
            card = product.as_public_dict()
            if row["show_price"] is not None:
                card["price_usd"] = row["show_price"]
            snap = row["snap"]
            if snap is not None and getattr(snap, "price_max_usd", None) is not None:
                card["price_max_usd"] = snap.price_max_usd
            if row["url"]:
                card["product_url"] = row["url"]
            if row["badge"]:
                card["stock"] = row["badge"]
            public_products.append(card)
        lines.append("")
        tier_leads.append(
            {
                "tier": row["tier"],
                "model": row["pick_name"],
                "display": row["display"],
                "handle": product.handle if product else None,
                "url": row["url"],
                "stock": row["badge"],
            }
        )

    defaults_note = format_defaults_note(defaults_applied or [], prefs)
    if defaults_note:
        lines.append(defaults_note)
        lines.append("")

    for note in constraint_verification_notes(prefs):
        lines.extend([note, ""])

    if is_sales_after_hours():
        lines.append(after_hours_blurb())
        lines.append("")

    lines.append(
        "Reply with the option number for that chair, or email these picks. "
        "A specialist can confirm delivery and fit details before purchase."
    )

    primary = tier_leads[0]
    primary_url = primary.get("url")
    pick_summary = format_fit_guide_summary(
        domain=domain,
        prefs=prefs,
        primary=primary["model"],
        alternatives=[t["model"] for t in tier_leads[1:]],
        product_url=primary_url,
        stock_label=primary.get("stock"),
    )

    # Order matters: numbered menu 1–3 must match Value / Mid / Premium.
    quick: list[QuickReply] = []
    for i, tier in enumerate(tier_leads[:3], start=1):
        short_tier = tier["tier"].split("(")[0].strip()
        label = f"{short_tier}: {tier['display']}"
        quick.append(QuickReply(label=label, payload=f"tier:{i}"))
    if len(tier_leads) >= 2:
        quick.append(
            QuickReply(
                label="Compare first two options",
                payload="compare:tiers:1:2",
            )
        )
    quick.append(QuickReply(label="Email me these picks", payload="lead:save_pick"))
    quick.append(QuickReply(label="Talk to a human", payload="human"))
    # Keep 1–3 as the tier picks after Tidio button ranking/cap.

    tools = ["cases.lookup", "cases.tiered", "catalog.resolve_product", "cta.product_url"]
    if catalog_scan:
        tools.append("catalog.verified_scan")
    if stock_checked:
        tools.append("shopify.inventory")

    return SalesReply(
        reply="\n".join(lines).rstrip(),
        intent=INTENT_RECOMMEND,
        quick_replies=quick,
        tools_used=tools,
        products=public_products,
        flow_stage="recommend",
        prefs_patch={
            "recommend_prefs": prefs,
            "pending_pick_summary": pick_summary,
            "pending_primary": primary["model"],
            "pending_product_url": primary_url,
            "pending_tier_picks": tier_leads,
            "awaiting_recommend": False,
        },
    )


def _case_recommend_reply(
    prefs: dict[str, str],
    *,
    domain: str,
    request: RecommendationRequest,
    defaults_applied: Optional[list[str]] = None,
) -> Optional[SalesReply]:
    brand = brand_for_domain(domain)
    if not cases_available(brand):
        return None
    match = lookup_case(prefs, brand=brand)
    if match is None:
        return None

    lead, others, priority_note = rank_case_models(
        match.primary_model,
        match.alternative_1,
        match.alternative_2,
        brand=brand,
    )
    model_names = [n for n in [lead, *others] if n]

    catalog_products = {name: resolve_product(name) for name in model_names}
    model_names = [name for name in model_names if catalog_products[name] is None or catalog_products[name].listed]
    if not model_names:
        return None
    lead, others = model_names[0], model_names[1:]
    snapshots = fetch_stock_many(
        [(product.handle, product.title or product.display_name or name)
         for name, product in catalog_products.items() if product is not None],
        domain=domain, fetcher=fetch_live_stock,
    )
    resolved: list[tuple[str, Optional[ProductSpecs], Optional[LiveStockSnapshot]]] = []
    stock_checked = False
    for name in model_names:
        product = catalog_products[name]
        snap = snapshots.get(product.handle) if product is not None else None
        if snap is not None:
            stock_checked = True
        resolved.append((name, product, snap))

    def _stock_rank(
        item: tuple[str, Optional[ProductSpecs], Optional[LiveStockSnapshot]],
    ) -> tuple:
        _name, _product, snap = item
        if snap is None:
            return (1, 0)  # unknown — keep mid priority
        if snap.in_stock:
            return (0, 1 if snap.is_low else 0)
        return (2, 0)  # OOS last

    ordered = sorted(enumerate(resolved), key=lambda pair: (_stock_rank(pair[1]), pair[0]))
    resolved = [item for _, item in ordered]

    if resolved and resolved[0][0] != lead:
        # Stock demotion changed the lead.
        lead = resolved[0][0]
        others = [n for n, _, _ in resolved[1:]]
        priority_note = (
            (priority_note + " ") if priority_note else ""
        ) + f"Showing **{lead}** first because live inventory looks better right now."

    bucket_bits = [
        match.buckets.get("budget"),
        match.buckets.get("height"),
        match.buckets.get("weight"),
        match.buckets.get("goal"),
        match.buckets.get("intensity"),
        match.buckets.get("foot"),
        match.buckets.get("space"),
    ]
    lead_product = resolved[0][1] if resolved else None
    lines = [
        "Based on our **sales fit guide** "
        f"({', '.join(b for b in bucket_bits if b)}):",
        "",
        f"**Primary pick: {lead}**",
        "",
    ]
    lines.extend(
        _why_case_pick_lines(
            prefs=match.buckets,
            reason=match.reason,
            product=lead_product,
            priority_note=priority_note,
        )
    )
    defaults_note = format_defaults_note(defaults_applied or [], match.buckets)
    if defaults_note:
        lines.append(f"\n_{defaults_note}_")
    if others:
        lines.append(f"\n**Also consider:** {' / '.join(others)}")
    if match.trade_off and "no major" not in match.trade_off.lower():
        lines.append(f"\nTrade-off: {match.trade_off}")
    caveat = short_do_not_recommend(match.do_not_recommend_when)
    if caveat:
        lines.append(f"\n**Skip this pick if:** {caveat}")

    products: list[ProductSpecs] = []
    seen_handles: set[str] = set()
    priced_lines: list[str] = []
    public_products: list[dict] = []
    product_links: list[tuple[str, str]] = []
    primary_url: Optional[str] = None
    primary_stock: Optional[str] = None
    for name, product, snap in resolved:
        badge = stock_badge(snap) if stock_checked else None
        store_handle = (snap.handle if snap and snap.handle else None) or (
            product.handle if product else None
        )
        url = product_page_url(domain, store_handle or "") if store_handle else None
        if product is None:
            if badge:
                priced_lines.append(f"- **{name}** — catalog match pending ({badge})")
            if url:
                product_links.append((name, url))
            continue
        if product.handle in seen_handles:
            continue
        seen_handles.add(product.handle)
        products.append(product)
        detail = ", ".join(
            bit for bit in (product.massage_mechanism, product.track_type) if bit
        )
        display = product.display_name or name
        line = (
            f"- **{display}** — {_fmt_price(product.price_usd)}"
            + (f" ({detail})" if detail else "")
        )
        if badge:
            line += f" — *{badge}*"
        if url:
            # Plain URL so Tidio / SMS-style clients stay clickable.
            line += f"\n  → {url}"
            product_links.append((display, url))
        priced_lines.append(line)
        card = product.as_public_dict()
        if url:
            card["product_url"] = url
        if badge:
            card["stock"] = badge
        public_products.append(card)
        if primary_url is None and url:
            primary_url = url
            primary_stock = badge

    if priced_lines:
        lines.append("\nLive catalog + stock:")
        lines.extend(priced_lines)
    elif model_names:
        lines.append(
            "\n(Catalog price lookup didn't match every model name — "
            "a rep can confirm live pricing.)"
        )

    if product_links:
        lines.append("\n**Open these links to shop:**")
        for label, url in product_links:
            lines.append(f"• {label}: {url}")

    if is_sales_after_hours():
        lines.append(f"\n{after_hours_blurb()}")

    buy_path = is_strong_buy_path(product_url=primary_url, stock_label=primary_stock)
    finance_url = financing_page_url(domain, product_url=primary_url) if buy_path else None
    if buy_path:
        lines.append(
            "\nReady when you are: tap a product link above (Affirm / financing "
            "options appear at checkout — I won't invent rates), visit the "
            "Carrollton showroom, or email this pick to sales. "
            "Discounts and delivery dates still need a specialist."
        )
    else:
        lines.append(
            "\nNext step: open a product link above, email this pick to sales, "
            "or talk to a specialist (stock / discounts / delivery dates)."
        )

    pick_summary = format_fit_guide_summary(
        domain=domain,
        prefs=match.buckets,
        primary=lead,
        alternatives=others,
        product_url=primary_url,
        stock_label=primary_stock,
    )

    quick: list[QuickReply] = []
    if buy_path and primary_url:
        quick.append(QuickReply(label="Shop this chair", payload=f"open:{primary_url}"))
        if finance_url:
            quick.append(
                QuickReply(label="Financing at checkout", payload=f"cta:financing:{finance_url}")
            )
        quick.append(QuickReply(label="Visit showroom", payload="cta:showroom"))
    elif primary_url:
        quick.append(QuickReply(label="View this chair", payload=f"open:{primary_url}"))
    quick.append(QuickReply(label="Email me this pick", payload="lead:save_pick"))
    # After secondary defaults, offer a short refine path → re-runs case lookup.
    if defaults_applied:
        quick.extend(
            [
                QuickReply(label="Prefer stronger", payload="recommend:intensity:strong"),
                QuickReply(label="Prefer gentler", payload="recommend:intensity:gentle"),
                QuickReply(label="Foot rollers matter", payload="recommend:foot:important"),
                QuickReply(label="Tight space / doorway", payload="recommend:space:small_room"),
            ]
        )
    for product in products[:2]:
        quick.append(
            QuickReply(label=f"Specs for {product.display_name}", payload=f"specs:{product.handle}")
        )
    quick.append(QuickReply(label="Talk to a human", payload="human"))

    tools = ["cases.lookup", "cases.priority", "catalog.resolve_product", "cta.product_url"]
    if stock_checked:
        tools.append("shopify.inventory")
    if buy_path:
        tools.append("cta.conversion")

    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_RECOMMEND,
        quick_replies=quick,
        tools_used=tools,
        products=public_products,
        flow_stage="recommend",
        prefs_patch={
            "recommend_prefs": match.buckets,
            "pending_pick_summary": pick_summary,
            "pending_primary": lead,
            "pending_product_url": primary_url,
            "awaiting_recommend": False,
        },
    )


def _catalog_tier_recommend_reply(
    message: str,
    request: RecommendationRequest,
    *,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    """Fallback when practical-case file is missing or incomplete."""
    has_hints = any(
        [request.height_in, request.weight_lb, request.budget_usd, request.focus_areas]
    )
    picks = [product for product in recommend(request, limit=3) if _passes_fit_gates(
        product.display_name, prefs or {}, limit=_doorway_limit_in(prefs or {}), mode=_doorway_fit_mode(prefs or {})
    )]
    if not picks:
        if (prefs or {}).get('height'):
            return _no_fit_recommend_reply(prefs or {})
        return SalesReply(
            reply=(
                "What's the **user height**? Tap a range, or type it "
                "(like *5'10*). Then I'll ask the main focus and show "
                "**Value / Mid / Premium**."
            ),
            intent=INTENT_RECOMMEND,
            quick_replies=[
                *_HEIGHT_REPLIES,
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.parse_hints"],
            flow_stage="ask_height",
            prefs_patch={"awaiting_recommend": True},
        )

    header_bits: list[str] = []
    if request.height_in:
        header_bits.append(f"height ~{request.height_in}\"")
    if request.weight_lb:
        header_bits.append(f"weight ~{request.weight_lb} lb")
    if request.focus_areas:
        header_bits.append("focus: " + ", ".join(request.focus_areas))

    if header_bits:
        header = (
            f"Based on {'; '.join(header_bits)}, here are options "
            "across **Value / Mid / Premium**:"
        )
    else:
        header = (
            "Here are three strong options across price tiers — "
            "**Value (under ~$3k)**, **Mid-range (~$5–7k)**, and **Premium ($7k+)**:"
        )

    lines = [header]
    for i, product in enumerate(picks, start=1):
        detail = ", ".join(
            [
                bit
                for bit in (
                    product.massage_mechanism,
                    product.track_type,
                    "Zero-G" if "yes" in product.zero_gravity.lower() else "",
                    "Heating" if "yes" in product.heating.lower() else "",
                )
                if bit
            ]
        )
        tier = price_tier_label(product.price_usd)
        why = _why_pick(product, request)
        tier_bit = f"{tier}" if tier else f"Option {i}"
        line = (
            f"**{i}. {tier_bit}**\n"
            f"- **{product.display_name}** — {_fmt_price(product.price_usd)}"
            + (f"  ({detail})" if detail else "")
        )
        if why:
            line += f"\n  → {why}"
        lines.append(line)
    lines.append(
        "\nReply with a number, ask for specs, or connect with a sales specialist."
    )

    primary = picks[0]
    tier_leads = [
        {
            "tier": price_tier_label(product.price_usd) or f"Option {i}",
            "model": product.display_name,
            "display": product.display_name,
            "handle": product.handle,
            "url": product_page_url(domain, product.handle or ""),
            "stock": None,
        }
        for i, product in enumerate(picks, start=1)
    ]

    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            *[
                QuickReply(label=f"Specs for {p.display_name}", payload=f"specs:{p.handle}")
                for p in picks[:3]
            ],
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.recommend"]
        + (["catalog.parse_hints"] if has_hints else []),
        products=[p.as_public_dict() for p in picks],
        flow_stage="recommend",
        prefs_patch={
            "awaiting_recommend": False,
            "pending_primary": primary.display_name,
            "pending_product_url": product_page_url(domain, primary.handle or ""),
            "pending_tier_picks": tier_leads,
        },
    )


def _recommend_reply(
    message: str,
    *,
    payload: Optional[str] = None,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
) -> SalesReply:
    awaiting_interview = bool((prefs or {}).get("awaiting_recommend"))
    # Concrete catalog questions answer first; height interview waits for "help me choose".
    if not awaiting_interview and not payload and (message or "").strip():
        from sales_intent import _DIRECT_SPEC_QUESTION_RE, _SPECS_RE, _matched

        if _DIRECT_SPEC_QUESTION_RE.search(message) and _matched(_SPECS_RE, message):
            looked = lookup_shop_models(message)
            if looked.unique is not None or looked.matches:
                return _specs_reply(message, domain=domain, prefs=prefs)

    request = parse_recommendation_hints(message)
    merged = dict((prefs or {}).get("recommend_prefs") or {})
    if payload:
        merged = apply_payload_codes(merged, payload)
    merged = merge_prefs_from_hints(
        merged,
        height_in=request.height_in,
        weight_lb=request.weight_lb,
        budget_usd=request.budget_usd,
        focus_areas=request.focus_areas,
        free_text=request.free_text or message,
    )
    merged = extract_constraints(message, merged)
    # Rebuild the request from retained exact answers; short follow-ups must
    # not drop a budget/capacity supplied earlier in the same conversation.
    request.height_in = int(float(merged['height_in'])) if merged.get('height_in') else request.height_in
    request.weight_lb = float(merged['weight_lb']) if merged.get('weight_lb') else request.weight_lb
    request.budget_usd = int(float(merged['budget_max_usd'])) if merged.get('budget_max_usd') else request.budget_usd
    request.free_text = ' '.join([message or '', merged.get('mechanism') or ''])
    merged = merge_prefs_from_hints(merged, height_in=request.height_in, weight_lb=request.weight_lb, budget_usd=request.budget_usd)
    before_defaults = dict(merged)
    awaiting = bool((prefs or {}).get("awaiting_recommend"))
    height_just_set = False
    bare_weight = None
    if awaiting and not merged.get("height"):
        answered_height = height_from_shopper_answer(message or "")
        if answered_height:
            merged["height"] = answered_height
            height_just_set = True
            typed_inches = height_inches_from_answer(message or "")
            if typed_inches and not merged.get("height_in"):
                # "4.11" or "4 11" keeps the exact height, so an out-of-range fit is still flagged.
                merged["height_in"] = str(typed_inches)
        else:
            # A bare "225" at the height step is a body weight, not a height.
            bare = re.fullmatch(r"\s*(\d{2,3})\s*[.!]?\s*", message or "")
            if bare and 80 <= int(bare.group(1)) <= 500:
                bare_weight = int(bare.group(1))
                merged = merge_prefs_from_hints(merged, weight_lb=bare_weight)
                merged["weight_lb"] = str(bare_weight)
    if merged.get("weight"):
        merged.pop("weight_unknown", None)
    elif merged.get("weight_unknown") == "asked":
        # A bare "350" answers the weight question; anything else keeps the cautious default.
        bare = re.fullmatch(r"\s*(?:about|around|over|like)?\s*(\d{2,3})\s*\+?\s*[.!]?\s*", message or "", re.I)
        if bare and 80 <= int(bare.group(1)) <= 700:
            merged = merge_prefs_from_hints(merged, weight_lb=int(bare.group(1)))
            merged["weight_lb"] = bare.group(1)
            merged.pop("weight_unknown", None)
    elif not merged.get("weight_unknown") and mentions_heavy_user(message or ""):
        merged["weight_unknown"] = "ask"
    if (
        awaiting
        and merged.get("height")
        and not merged.get("goal")
        and not height_just_set
    ):
        if re.search(
            r"\b(not\s+sure|idk|i\s+don'?t\s+know|dunno|no\s+idea|everything|general)\b",
            message or "",
            re.I,
        ):
            merged["goal"] = "Full-Body Relaxation"
    # Bare "30 inch" / '32"' answers after ask_doorway.
    door_msg = _parse_doorway_inches_message(message or "")
    if door_msg is not None:
        merged["doorway_in"] = (
            str(int(door_msg)) if door_msg == int(door_msg) else str(door_msg)
        )
        if "space" not in merged:
            merged["space"] = "Narrow Doorway"

    # Case-book bands select shelves; exact budgets remain hard ceilings.
    merged = enrich_implied_prefs(merged)
    defaults_applied = secondary_defaults_applied(before_defaults, merged)

    # After compact space, ask doorway inches, then assembled vs disassemble.
    if (
        merged.get("height")
        and merged.get("weight")
        and (merged.get("space") or "") in _COMPACT_SPACES
        and _needs_doorway_inches(merged)
    ):
        return _clarify_doorway_inches(merged)
    if (
        merged.get("height")
        and merged.get("weight")
        and (merged.get("space") or "") in _COMPACT_SPACES
        and _needs_doorway_fit(merged)
    ):
        return _clarify_doorway_fit(merged)

    missing = missing_ask(merged)
    if missing:
        clarify = _clarify_recommend(missing[0], merged)
        if bare_weight and missing[0] == "height":
            clarify.reply = (f"Got it — I've noted **{bare_weight} lb** as the user weight. "
                             + re.sub(r"^Noted: .*?\n\n", "", clarify.reply, flags=re.S))
        elif missing[0] != "height" and len(saved_heights(merged)) > 1 and clarify.intent == INTENT_RECOMMEND:
            note = (height_note(merged) or "").removeprefix("Height: ")
            weight = merged.get("weight_lb")
            cap = (f" I'll only show chairs whose published weight capacity covers **{float(weight):g} lb**."
                   if weight else "")
            if note:
                clarify.reply = f"{note[:1].upper()}{note[1:]}{cap}\n\n{clarify.reply}"
        return clarify

    tiered = _tiered_case_recommend_reply(
        merged,
        domain=domain,
        request=request,
        defaults_applied=defaults_applied,
    )
    if tiered is not None:
        return tiered

    result = _catalog_tier_recommend_reply(message, request, domain=domain, prefs=merged)
    result.prefs_patch = {**(result.prefs_patch or {}), 'recommend_prefs': merged}
    notes = constraint_verification_notes(merged)
    if result.products and notes:
        result.reply += '\n\n' + '\n'.join(notes)
    return result



_COMPARE_SPEC_FIELDS = (
    ("Mechanism", "mechanism"),
    ("Track", "track"),
    ("Zero gravity", "zero_gravity"),
    ("Heating", "heating"),
    ("Foot roller", "foot_roller"),
)


def _clear_compare_state() -> dict:
    return {
        "awaiting_compare_pick": "",
        "pending_compare_left": "",
        "pending_compare_right": "",
        "pending_compare_left_query": "",
        "pending_compare_right_query": "",
        "pending_compare_candidates": [],
        "pending_compare_pair": [],
        "awaiting_compare_recommend": False,
    }


def _compare_example_prompt() -> str:
    left = lookup_shop_models("Maestro 4D").unique
    right = lookup_shop_models("Paragon").unique
    if left is not None and right is not None:
        return (
            f'Try *"{short_model_label(left)} vs {short_model_label(right)}"* '
            "or *\"Maestro LE vs Champ II\"*."
        )
    return 'Try *"Maestro 4D vs Paragon"* — short names are fine.'


def _compare_spec_lines(diff: dict) -> list[str]:
    lines: list[str] = []
    for label, key in _COMPARE_SPEC_FIELDS:
        pair = diff.get(key) or ("", "")
        left_shown = _spec_customer_value(pair[0]) or "not listed"
        right_shown = _spec_customer_value(pair[1]) or "not listed"
        if left_shown == "not listed" and right_shown == "not listed":
            continue
        lines.append(
            f"- **{label}**: {left_shown} vs {right_shown}"
        )
    delta = diff.get("price_delta_usd")
    if delta is not None:
        if abs(delta) < 1:
            lines.append("- **Price gap**: same published price.")
        else:
            direction = "more" if delta > 0 else "less"
            lines.append(
                f"- **Price gap**: the second is about ${abs(delta):,.0f} {direction}."
            )
    differing = [
        label.lower()
        for label, key in _COMPARE_SPEC_FIELDS
        if (_spec_customer_value((diff.get(key) or ("", ""))[0]) or "not listed")
        != (_spec_customer_value((diff.get(key) or ("", ""))[1]) or "not listed")
        and (
            _spec_customer_value((diff.get(key) or ("", ""))[0]) is not None
            or _spec_customer_value((diff.get(key) or ("", ""))[1]) is not None
        )
    ]
    if not differing and abs(delta or 0) < 1:
        lines.append(
            "\n**Bottom line:** These two sit in the same tier on published "
            "specs/price — a rep can help you choose by feel/fit."
        )
    elif differing:
        lines.append("\n**Biggest differences:** " + ", ".join(differing) + ".")
    return lines


def _compare_resolved_reply(
    left: ProductSpecs,
    right: ProductSpecs,
    *,
    domain: str,
) -> SalesReply:
    result = compare_products(left, right)
    diff = result["diff"]
    left_url = product_page_url(domain, left.handle)
    right_url = product_page_url(domain, right.handle)
    lines = [
        f"**{left.display_name}** — {_fmt_price(left.price_usd)}",
        f"**{right.display_name}** — {_fmt_price(right.price_usd)}",
        "",
        *_compare_spec_lines(diff),
    ]
    quick: list[QuickReply] = []
    if left_url:
        quick.append(
            QuickReply(
                label=f"Shop {short_model_label(left, limit=18)}",
                payload=f"open:{left_url}",
            )
        )
    if right_url:
        quick.append(
            QuickReply(
                label=f"Shop {short_model_label(right, limit=18)}",
                payload=f"open:{right_url}",
            )
        )
    quick.append(
        QuickReply(label="Recommend which one", payload="compare:recommend")
    )
    quick.append(QuickReply(label="Talk to a human", payload="human"))
    patch = _clear_compare_state()
    patch["pending_compare_pair"] = [left.handle, right.handle]
    patch["pending_compare_left"] = left.handle
    patch["pending_compare_right"] = right.handle
    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_COMPARE,
        quick_replies=quick,
        tools_used=["catalog.compare"],
        products=[result["left"], result["right"]],
        prefs_patch=patch,
    )


def _compare_missing_reply(
    *,
    found: Optional[ProductSpecs],
    missing_query: str,
    found_slot: str,
    other_query: str,
    domain: str,
) -> SalesReply:
    if found is not None and not (missing_query or "").strip():
        missing_line = f"I have **{found.display_name}**. Which chair should I compare it with? A short name is fine."
    elif found is not None:
        missing_line = (f"I have **{found.display_name}**. {_spoken_term(missing_query) or 'The other name'} is not on "
                        "the current store catalog — it may be an older or warranty-only "
                        "name.\n\nType another model we sell now, or tap **See all models**.")
    if found is None:
        return SalesReply(
            reply=(
                f"{_spoken_term(missing_query) or 'That name'} is not on the current store catalog — "
                "it may be an older or warranty-only name. "
                "Which two chairs we sell now should I compare?"
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
            prefs_patch=_clear_compare_state(),
        )
    other_slot = "right" if found_slot == "left" else "left"
    patch = _clear_compare_state()
    patch["awaiting_compare_pick"] = other_slot
    patch[f"pending_compare_{found_slot}"] = found.handle
    patch[f"pending_compare_{found_slot}_query"] = found.display_name
    patch[f"pending_compare_{other_slot}_query"] = other_query
    return SalesReply(
        reply=missing_line,
        intent=INTENT_COMPARE,
        quick_replies=[
            QuickReply(label="See all models", payload="list"),
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.compare"],
        products=[found.as_public_dict()],
        prefs_patch=patch,
    )


def _ask_compare_which(
    slot: str,
    query: str,
    matches: list[ProductSpecs],
    *,
    prefs: Optional[dict],
    left_q: str,
    right_q: str,
    left_handle: str = "",
    right_handle: str = "",
    missing_note: str = "",
) -> SalesReply:
    listed = "\n".join(f"- **{item.display_name}**" for item in matches)
    quick: list[QuickReply] = []
    for item in matches[:3]:
        quick.append(
            QuickReply(
                label=short_model_label(item),
                payload=f"compare:pick:{item.handle}",
            )
        )
    if len(matches) > 3:
        extra = "\n".join(f"- **{item.display_name}**" for item in matches[3:])
        listed = listed + "\n" + extra
    quick.append(QuickReply(label="Talk to a human", payload="human"))
    patch = {
        "awaiting_compare_pick": slot,
        "pending_compare_left_query": left_q,
        "pending_compare_right_query": right_q,
        "pending_compare_left": left_handle,
        "pending_compare_right": right_handle,
        "pending_compare_candidates": [
            {"handle": item.handle, "display": item.display_name}
            for item in matches
        ],
        "awaiting_compare_recommend": False,
    }
    head = f"{missing_note}\n\n" if missing_note else ""
    return SalesReply(
        reply=(
            f"{head}Which **{query}** do you mean?\n\n{listed}\n\n"
            "I won't guess the family member."
        ),
        intent=INTENT_COMPARE,
        quick_replies=quick,
        tools_used=["catalog.compare"],
        products=[item.as_public_dict() for item in matches[:3]],
        prefs_patch=patch,
    )


def _finish_compare_pair(
    left: Optional[ProductSpecs],
    right: Optional[ProductSpecs],
    *,
    left_q: str,
    right_q: str,
    prefs: Optional[dict],
    domain: str,
) -> SalesReply:
    if left is not None and right is not None:
        if left.handle == right.handle:
            # "4000T vs 4000XT": one letter apart is a different model, not the same chair.
            numbered = [q for q in (left_q, right_q) if re.search(r"\d{3}", q)
                        and re.sub(r"\W", "", q).lower()[-5:] not in re.sub(r"\W", "", left.display_name).lower()]
            if len(numbered) == 1:
                return _compare_missing_reply(found=left, missing_query=numbered[0], found_slot="left",
                                              other_query=numbered[0], domain=domain)
            return SalesReply(
                reply=(
                    f"Those both resolve to **{left.display_name}**. "
                    "Name a second chair to compare it with."
                ),
                intent=INTENT_COMPARE,
                quick_replies=[
                    QuickReply(label="See all models", payload="list"),
                    QuickReply(label="Talk to a human", payload="human"),
                ],
                tools_used=["catalog.compare"],
                prefs_patch={
                    "awaiting_compare_pick": "right",
                    "pending_compare_left": left.handle,
                    "pending_compare_left_query": left.display_name,
                    "pending_compare_right": "",
                    "pending_compare_right_query": "",
                    "pending_compare_candidates": [],
                    "awaiting_compare_recommend": False,
                },
            )
        return _compare_resolved_reply(left, right, domain=domain)
    if left is None and right is None:
        spoken = [_spoken_term(left_q), _spoken_term(right_q)]
        both = " or ".join(spoken) if all(spoken) else "those names"
        return SalesReply(
            reply=(
                f"I couldn't match {both} to the current "
                "store catalog. Short names are fine — they just have to be "
                "chairs we sell now."
                if all(spoken) else
                "I couldn't tell which two chairs to compare. Name two current models, "
                "like *Pro Quest 3D vs Aspire*, or ask me about one feature at a time."
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
            prefs_patch=_clear_compare_state(),
        )
    if left is None:
        return _compare_missing_reply(
            found=right,
            missing_query=left_q,
            found_slot="right",
            other_query=left_q,
            domain=domain,
        )
    return _compare_missing_reply(
        found=left,
        missing_query=right_q,
        found_slot="left",
        other_query=right_q,
        domain=domain,
    )


def _resolve_compare_side(
    query: str,
    *,
    slot: str,
    other: Optional[ProductSpecs],
    other_query: str,
    left_q: str,
    right_q: str,
    prefs: Optional[dict],
    domain: str,
) -> Optional[SalesReply]:
    """Return a reply when this side is not a unique match; None if unique."""
    looked = lookup_shop_models(query)
    if looked.vague:
        brand = {"osaki": "Osaki", "titan": "Titan", "ador": "Ador"}.get((query or "").strip().lower())
        if other is not None and brand:
            return SalesReply(
                reply=(
                    f"**{other.display_name}** is one side. **{brand}** is a brand, not one model. "
                    f"Which {brand} chair should I compare it with?"
                ),
                intent=INTENT_COMPARE,
                quick_replies=[
                    QuickReply(label="See all models", payload="list"),
                    QuickReply(label="Talk to a human", payload="human"),
                ],
                tools_used=["catalog.compare"],
                prefs_patch={
                    "awaiting_compare_pick": slot,
                    "pending_compare_left_query": other.display_name if slot == "right" else query,
                    "pending_compare_right_query": other.display_name if slot == "left" else query,
                    "pending_compare_left": other.handle if slot == "right" else "",
                    "pending_compare_right": other.handle if slot == "left" else "",
                    "pending_compare_candidates": [],
                    "awaiting_compare_recommend": False,
                },
            )
        return SalesReply(
            reply=(
                f"**{query or 'that'}** is too vague — I need a model nickname "
                f"like Maestro or Paragon. {_compare_example_prompt()}"
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
        )
    if len(looked.matches) > 1:
        left_handle = (
            other.handle if other is not None and slot == "right" else ""
        )
        right_handle = (
            other.handle if other is not None and slot == "left" else ""
        )
        return _ask_compare_which(
            slot,
            query,
            list(looked.matches),
            prefs=prefs,
            left_q=left_q,
            right_q=right_q,
            left_handle=left_handle,
            right_handle=right_handle,
        )
    return None


def _compare_reply(
    message: str,
    *,
    prefs: Optional[dict] = None,
    domain: str = "osakiusa.com",
) -> SalesReply:
    counted = re.sub(
        r",\s*(?:not|rather\s+than|instead\s+of)\s+[2345]\s*D\b.*$",
        "",
        message or "",
        flags=re.I,
    )
    terms = [term.strip() for term in re.split(r"\s+(?:vs\.?|versus|and)\s+|,", counted, flags=re.I) if term.strip()]
    if len(terms) > 2:
        return SalesReply(reply="You named more than two models. Which two should I compare first? I can compare the remaining model afterward.", intent=INTENT_COMPARE, quick_replies=[QuickReply(label="See all models", payload="list"), QuickReply(label="Talk to a human", payload="human")], tools_used=['catalog.compare'], prefs_patch=_clear_compare_state())
    pair = split_compare_terms(message)
    if pair is None:
        return SalesReply(
            reply=(
                "Sure — which two models? Short names are fine. "
                f"{_compare_example_prompt()}"
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Recommend a chair", payload="recommend"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
            prefs_patch=_clear_compare_state(),
        )

    left_q, right_q = pair
    left_lookup = lookup_shop_models(left_q)
    right_lookup = lookup_shop_models(right_q)
    left = left_lookup.unique
    right = right_lookup.unique
    left_missing = not left_lookup.vague and not left_lookup.matches
    right_missing = not right_lookup.vague and not right_lookup.matches

    def _not_on_catalog(name: str) -> str:
        return (
            f"**{name}** is not on the current store catalog — "
            "it may be an older or warranty-only name."
        )

    if left_missing or right_missing:
        if left_missing and right_missing:
            return _finish_compare_pair(
                None,
                None,
                left_q=left_q,
                right_q=right_q,
                prefs=prefs,
                domain=domain,
            )
        if right_missing and len(left_lookup.matches) > 1:
            return _ask_compare_which(
                "left",
                left_q,
                list(left_lookup.matches),
                prefs=prefs,
                left_q=left_q,
                right_q=right_q,
                missing_note=_not_on_catalog(right_q),
            )
        if left_missing and len(right_lookup.matches) > 1:
            return _ask_compare_which(
                "right",
                right_q,
                list(right_lookup.matches),
                prefs=prefs,
                left_q=left_q,
                right_q=right_q,
                missing_note=_not_on_catalog(left_q),
            )
        if left_missing:
            return _compare_missing_reply(
                found=right,
                missing_query=left_q,
                found_slot="right",
                other_query=left_q,
                domain=domain,
            )
        return _compare_missing_reply(
            found=left,
            missing_query=right_q,
            found_slot="left",
            other_query=right_q,
            domain=domain,
        )

    blocked = _resolve_compare_side(
        left_q,
        slot="left",
        other=right,
        other_query=right_q,
        left_q=left_q,
        right_q=right_q,
        prefs=prefs,
        domain=domain,
    )
    if blocked is not None:
        return blocked
    blocked = _resolve_compare_side(
        right_q,
        slot="right",
        other=left,
        other_query=left_q,
        left_q=left_q,
        right_q=right_q,
        prefs=prefs,
        domain=domain,
    )
    if blocked is not None:
        return blocked
    return _finish_compare_pair(
        left,
        right,
        left_q=left_q,
        right_q=right_q,
        prefs=prefs,
        domain=domain,
    )


def _apply_compare_pick(
    handle: str,
    prefs: Optional[dict],
    *,
    domain: str,
) -> SalesReply:
    picked = product_by_handle(handle) or resolve_product(handle)
    data = prefs or {}
    slot = str(data.get("awaiting_compare_pick") or "left").strip().lower()
    if slot not in {"left", "right"}:
        slot = "left"
    if picked is None:
        return SalesReply(
            reply=(
                "I couldn't match that tap to a current store chair. "
                f"{_compare_example_prompt()}"
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
        )

    left_q = str(data.get("pending_compare_left_query") or "").strip()
    right_q = str(data.get("pending_compare_right_query") or "").strip()
    left_handle = str(data.get("pending_compare_left") or "").strip()
    right_handle = str(data.get("pending_compare_right") or "").strip()
    if slot == "left":
        left_handle = picked.handle
        left_q = picked.display_name
    else:
        right_handle = picked.handle
        right_q = picked.display_name

    left = product_by_handle(left_handle) if left_handle else None
    right = product_by_handle(right_handle) if right_handle else None
    if left is None and right is None:
        left, right = (picked, None) if slot == "left" else (None, picked)

    if left is None and right_q:
        looked = lookup_shop_models(right_q)
        if looked.unique:
            right = looked.unique
        elif len(looked.matches) > 1:
            return _ask_compare_which(
                "right",
                right_q,
                list(looked.matches),
                prefs=data,
                left_q=left_q or picked.display_name,
                right_q=right_q,
                left_handle=picked.handle,
            )
    if right is None and left_q:
        looked = lookup_shop_models(left_q)
        if looked.unique:
            left = looked.unique
        elif len(looked.matches) > 1:
            return _ask_compare_which(
                "left",
                left_q,
                list(looked.matches),
                prefs=data,
                left_q=left_q,
                right_q=right_q or picked.display_name,
                right_handle=picked.handle,
            )

    return _finish_compare_pair(
        left,
        right,
        left_q=left_q or (left.display_name if left else ""),
        right_q=right_q or (right.display_name if right else ""),
        prefs=data,
        domain=domain,
    )


def _compare_digit_reply(message: str, prefs: Optional[dict], *, domain: str) -> Optional[SalesReply]:
    if not (prefs or {}).get("awaiting_compare_pick"):
        return None
    digit = re.fullmatch(r"([1-9])[).:\s]*", (message or "").strip())
    if not digit:
        return None
    cands = (prefs or {}).get("pending_compare_candidates") or []
    if not isinstance(cands, list):
        return None
    idx = int(digit.group(1)) - 1
    if not (0 <= idx < len(cands)):
        return None
    handle = str((cands[idx] or {}).get("handle") or "").strip()
    if not handle:
        return None
    return _apply_compare_pick(handle, prefs, domain=domain)


def _clarify_compare_recommend(
    missing: str,
    rec: dict[str, str],
    left: ProductSpecs,
    right: ProductSpecs,
) -> SalesReply:
    result = _clarify_recommend(missing, rec)
    names = f"**{left.display_name}** and **{right.display_name}**"
    if missing == "height":
        result.reply = (
            f"To choose between {names}, what's the **user height**?\n\n"
            "I'll pick from these two using published fit specs — "
            "not which one feels better."
        )
    elif missing == "goal":
        result.reply = (
            f"What's the **main focus** so I can choose between {names}?"
        )
    patch = dict(result.prefs_patch or {})
    patch["recommend_prefs"] = rec
    patch["awaiting_compare_recommend"] = True
    patch["pending_compare_pair"] = [left.handle, right.handle]
    result.prefs_patch = patch
    result.tools_used = (result.tools_used or []) + ["catalog.compare"]
    return result


def _compare_recommend_reply(
    message: str,
    *,
    payload: Optional[str] = None,
    prefs: Optional[dict] = None,
    domain: str = "osakiusa.com",
) -> SalesReply:
    data = prefs or {}
    handles = data.get("pending_compare_pair") or []
    if not isinstance(handles, list) or len(handles) < 2:
        left = product_by_handle(str(data.get("pending_compare_left") or ""))
        right = product_by_handle(str(data.get("pending_compare_right") or ""))
    else:
        left = product_by_handle(str(handles[0] or ""))
        right = product_by_handle(str(handles[1] or ""))
    if left is None or right is None:
        return SalesReply(
            reply=(
                "I need two current store chairs first. "
                f"{_compare_example_prompt()}"
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="See all models", payload="list"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
            prefs_patch={"awaiting_compare_recommend": False},
        )

    rec = dict(data.get("recommend_prefs") or {})
    request = parse_recommendation_hints(message or "")
    if payload:
        rec = apply_payload_codes(rec, payload)
    rec = merge_prefs_from_hints(
        rec,
        height_in=request.height_in,
        weight_lb=request.weight_lb,
        budget_usd=request.budget_usd,
        focus_areas=request.focus_areas,
        free_text=request.free_text or message,
    )
    rec = extract_constraints(message, rec)
    rec = enrich_implied_prefs(rec)
    missing = missing_ask(rec)
    if missing:
        return _clarify_compare_recommend(missing[0], rec, left, right)

    eligible = [product for product in (left, right) if _passes_fit_gates(
        product.display_name, rec, limit=_doorway_limit_in(rec), mode=_doorway_fit_mode(rec)
    )]
    if len(eligible) < 2:
        if not eligible:
            reply = _no_fit_recommend_reply(rec)
            reply.prefs_patch = {**(reply.prefs_patch or {}), 'awaiting_compare_recommend': False}
            return reply
        product = eligible[0]
        url = product_page_url(domain, product.handle)
        return SalesReply(
            reply=f"Of these two, only **{product.display_name}** passes the verified budget, mechanism and fit limits you supplied. The other model does not meet every verified requirement.\n\n" + '\n'.join(constraint_verification_notes(rec)) + (f'\n\n{url}' if url else ''),
            intent=INTENT_COMPARE, products=[product.as_public_dict()],
            quick_replies=[QuickReply(label='Talk to a human', payload='human')],
            tools_used=['catalog.compare', 'cases.fit_gates'],
            prefs_patch={'recommend_prefs': rec, 'pending_primary': product.display_name,
                         'pending_product_url': url, 'awaiting_compare_recommend': False},
        )

    left_score, right_score = pair_fit_scores(left, right, {"recommend_prefs": rec})
    if abs(left_score - right_score) < 0.75:
        result = compare_products(left, right)
        lines = [
            f"Published fit is too close to call between **{left.display_name}** "
            f"and **{right.display_name}**.",
            "",
            *_compare_spec_lines(result["diff"]),
            "",
            "I won't invent which one feels better — a specialist can sit you "
            "in both at the showroom.",
        ]
        left_url = product_page_url(domain, left.handle)
        right_url = product_page_url(domain, right.handle)
        quick: list[QuickReply] = []
        if left_url:
            quick.append(
                QuickReply(
                    label=f"Shop {short_model_label(left, limit=18)}",
                    payload=f"open:{left_url}",
                )
            )
        if right_url:
            quick.append(
                QuickReply(
                    label=f"Shop {short_model_label(right, limit=18)}",
                    payload=f"open:{right_url}",
                )
            )
        quick.append(QuickReply(label="Talk to a human", payload="human"))
        return SalesReply(
            reply="\n".join(lines),
            intent=INTENT_COMPARE,
            quick_replies=quick,
            tools_used=["catalog.compare", "cases.tiered"],
            products=[result["left"], result["right"]],
            prefs_patch={
                "recommend_prefs": rec,
                "pending_compare_pair": [left.handle, right.handle],
                "awaiting_compare_recommend": False,
            },
        )

    winner, other = (left, right) if left_score >= right_score else (right, left)
    reasons = pair_fit_reasons(winner, other, {"recommend_prefs": rec})
    url = product_page_url(domain, winner.handle)
    other_url = product_page_url(domain, other.handle)
    lines = [
        f"Between these two, **{winner.display_name}** is the better "
        f"match for your stated preferences"
        + (f" and **{rec.get('goal')}**" if rec.get("goal") else "")
        + ".",
        "",
    ]
    if reasons:
        lines.extend(f"- {bit}" for bit in reasons)
    else:
        lines.append(
            "- Catalog track, mechanism, and listed capacity line up better "
            "on this one."
        )
    lines.append(
        "\nThat is catalog fit, not which chair feels stronger in person."
    )
    lines.extend(constraint_verification_notes(rec))
    if url:
        lines.append(f"\nShop: {url}")
    quick = []
    if url:
        quick.append(QuickReply(label="Shop this chair", payload=f"open:{url}"))
    if other_url:
        quick.append(
            QuickReply(
                label=f"Shop {short_model_label(other, limit=18)}",
                payload=f"open:{other_url}",
            )
        )
    quick.append(QuickReply(label="Talk to a human", payload="human"))
    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_COMPARE,
        quick_replies=quick,
        tools_used=["catalog.compare", "cases.tiered"],
        products=[winner.as_public_dict(), other.as_public_dict()],
        prefs_patch={
            "recommend_prefs": rec,
            "pending_primary": winner.display_name,
            "pending_product_url": url,
            "pending_compare_pair": [left.handle, right.handle],
            "awaiting_compare_recommend": False,
        },
    )


def _feature_education_reply(message: str) -> Optional[SalesReply]:
    """Explain general feature terminology without a body-fit interview."""
    if not re.search(r"\b(?:mean|meaning|explain|what\s+(?:is|are)|how\s+does)\b", message, re.I):
        return None
    if re.search(r"\bzero[\s-]*gravity\b", message, re.I):
        copy = ("**Zero gravity** is a reclined position that raises your legs and changes how your weight is supported. "
                "The available positions and controls vary by model. Tell me a model name if you would like its published settings.")
    elif re.search(r"\bbody[\s-]*scann?(?:ing)?\b", message, re.I):
        copy = ("**Body scanning** uses the chair's sensors to estimate body landmarks so its massage program can position the rollers. "
                "The scanning method and adjustment range vary by model; it is not a medical examination.")
    else:
        return None
    return SalesReply(reply=copy, intent=INTENT_SPECS, tools_used=["catalog.feature_definition"],
                      quick_replies=[QuickReply(label="See all models", payload="list"),
                                     QuickReply(label="Talk to a human", payload="human")])


def _general_attribute_reply(message: str) -> Optional[SalesReply]:
    """Answer a no-model attribute question with what is and isn't published."""
    from sales_catalog import asks_unpublished_attribute
    from sales_height import STANDARD_RANGE, XL_RANGE

    raw = message or ""
    if re.search(r"\b(?:leather|upholstery|material|fabric)\b", raw, re.I):
        copy = ("Upholstery material isn't a published spec line in this catalog, so I won't say whether a chair "
                "is leather or synthetic. Tell me the model you're looking at, and Sales can confirm its cover material.")
    elif re.search(r"\bwhat\s+height\b|\bheight\b.{0,30}\baccommodat\w*|\b(?:max(?:imum)?|min(?:imum)?|user)\s+height\b", raw, re.I):
        copy = (f"Our standard chairs are designed for users **{STANDARD_RANGE}** and our XL line for **{XL_RANGE}**. "
                "Model-specific height limits aren't published. Which model are you looking at? I'll tell you which line it's in.")
    elif asks_unpublished_attribute(raw):
        copy = ("Seat depth, seat height, footrest style and removable arms aren't published spec fields, so I won't "
                "estimate them. Which model are you looking at? I can share its published doorway and fit numbers, "
                "and Sales can confirm the rest.")
    else:
        return None
    return SalesReply(reply=copy, intent=INTENT_SPECS, tools_used=["catalog.unpublished_attribute"],
                      quick_replies=[QuickReply(label="See all models", payload="list"),
                                     QuickReply(label="Talk to a human", payload="human")],
                      prefs_patch={"pending_attribute_question": raw})


def _intensity_reply(message: str, prefs: Optional[dict] = None) -> SalesReply:
    product = _resolve_focus_product(message, prefs)
    if product is not None:
        mech = product.massage_mechanism or "adjustable"
        per_zone = re.search(
            r"\b(?:different|separate(?:ly)?|independent(?:ly)?|individual(?:ly)?|per[\s-]*(?:zone|area|part)|each\s+(?:zone|area|part))\b"
            r".{0,60}\b(?:strength|intensity|pressure|setting)s?\b|\b(?:strength|intensity|pressure)\b.{0,40}\bthan\b.{0,25}\bfor\s+my\b|"
            r"\b(?:strength|intensity|pressure)\b.{0,25}\b(?:separately|independently|individually|differently)\b",
            message or "", re.I,
        )
        adjustable = re.search(r"\b(?:adjust(?:able|ment)?|change|levels?|settings?|control)\b", message or "", re.I)
        listed = [f"**{value}** {label.lower()}" for label, value in spec_details_for_model(product.display_name)
                  if label in {"Massage intensity levels", "Air pressure intensity levels"} and value.strip()]
        if per_zone:
            body = (
                f"Not verified: the published specs for **{product.display_name}** do not say whether you can set a different "
                "strength for one area (like the calves) than another (like the back). I won't assume per-zone or independent "
                "intensity control. A specialist can confirm the remote's settings, or you can try it in the showroom."
            )
        elif listed:
            body = (
                f"The published specs for **{product.display_name}** list {' and '.join(listed)}. "
                "They don't rate how strong each level feels, so the showroom is the best way to judge firmness."
            )
        elif adjustable:
            body = (
                f"Adjustable intensity is not listed in the published specs for **{product.display_name}**, so I can't confirm "
                f"how many levels it has or how it is adjusted. It is listed with a **{mech} mechanism**, but that label alone "
                "does not describe the strength settings. A specialist can confirm them, or you can try it in the showroom."
            )
        else:
            body = (
                f"**{product.display_name}** is listed with a **{mech} mechanism**. "
                "The exact intensity levels and pressure range are not verified in this catalog. "
                "A mechanism label alone does not establish how strong it will feel. "
                "A specialist can confirm this model's settings, or you can try it in the showroom."
            )
        return SalesReply(
            reply=body,
            intent=INTENT_INTENSITY,
            quick_replies=[
                QuickReply(label="Check the price", payload=f"price:{product.handle}"),
                QuickReply(label="Compare with another model", payload="compare"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.resolve_product"],
            products=[product.as_public_dict()],
            prefs_patch={"pending_primary": product.display_name},
        )
    return SalesReply(
        reply=(
            "Intensity settings and pressure vary by model; I don't have a verified "
            "setting count for every chair. Which model are you considering? "
            "I can check the published mechanism and help you ask a specialist about pressure."
        ),
        intent=INTENT_INTENSITY,
        quick_replies=_menu_quick_replies(),
    )


def _order_status_reply(_message: str) -> SalesReply:
    from sales_intent import SalesIntent, INTENT_ORDER_STATUS, handoff_message

    intent = SalesIntent(label=INTENT_ORDER_STATUS, confidence="high", handoff=True)
    return SalesReply(
        reply=handoff_message(intent) or "",
        intent=INTENT_ORDER_STATUS,
        handoff=True,
        handoff_reason=INTENT_ORDER_STATUS,
        quick_replies=[
            QuickReply(label="Back to menu", payload="menu"),
        ],
    )


def _short_chair_label(name: str) -> str:
    text = (name or "").strip()
    for prefix in ("Osaki ", "Titan "):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()
            break
    if len(text) <= 22:
        return text
    return text[:22].rstrip()


def _greeting_reply(prefs: Optional[dict] = None) -> SalesReply:
    data = prefs or {}
    if data.get("visitor_resume_declined") or data.get("visitor_resume_accepted"):
        return SalesReply(
            reply=_MENU_INTRO,
            intent=INTENT_GREETING,
            quick_replies=_menu_quick_replies(),
        )
    if not has_resume_memory(data):
        return SalesReply(
            reply=_MENU_INTRO,
            intent=INTENT_GREETING,
            quick_replies=_menu_quick_replies(),
        )

    primary = str(data.get("pending_primary") or "").strip()
    rec = data.get("recommend_prefs") or {}
    if not isinstance(rec, dict):
        rec = {}
    height = str(rec.get("height") or "").strip()
    goal = str(rec.get("goal") or "").strip()

    if primary:
        lines = [f"Still looking at the **{primary}**?"]
        if height and goal:
            lines.append(
                f"Last fit was {_short_height_label(height)} for **{goal}**."
            )
        lines.append("Pick up there, see three price tiers, or start over.")
    else:
        lines = [
            f"Welcome back. Last fit was {_short_height_label(height)} for **{goal}**.",
            "Want those three picks again, or start over?",
        ]

    quick: list[QuickReply] = []
    if primary:
        quick.append(
            QuickReply(
                label=f"Continue: {_short_chair_label(primary)}",
                payload="resume:continue",
            )
        )
    if height and goal:
        quick.append(
            QuickReply(label="Show my three picks", payload="resume:picks")
        )
    quick.append(QuickReply(label="Start over", payload="resume:reset"))
    quick.append(QuickReply(label="Talk to a human", payload="human"))
    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_GREETING,
        quick_replies=quick,
        tools_used=["visitor.resume_offer"],
        prefs_patch={"visitor_resume_offered": True},
        flow_stage="menu",
    )


def _resume_continue_reply(prefs: Optional[dict], *, domain: str) -> SalesReply:
    primary = str((prefs or {}).get("pending_primary") or "").strip()
    product = resolve_product(primary) if primary else None
    if product is None and primary:
        product = _guess_model_from_text(primary)
    if product is None:
        return _resume_picks_reply(prefs, domain=domain)

    _, close_quick, close_patch = _product_closeout(product, domain=domain)
    url = str(close_patch.get("pending_product_url") or "").strip()
    rec = (prefs or {}).get("recommend_prefs") or {}
    has_fit = isinstance(rec, dict) and bool(
        str(rec.get("height") or "").strip() and str(rec.get("goal") or "").strip()
    )
    highlight = _chair_highlight_line(product)
    lines = [
        f"Still looking at the **{product.display_name}** — "
        f"{_fmt_price(product.price_usd)}."
    ]
    if highlight:
        lines.append(highlight + ".")
    if url:
        lines.append(f"Shop: {url}")
    lines.append(
        "Shop this one, see other price tiers, or open the full spec sheet."
    )

    quick: list[QuickReply] = []
    if url.startswith("https://"):
        quick.append(QuickReply(label="Shop this chair", payload=f"open:{url}"))
    if has_fit:
        quick.append(
            QuickReply(label="Other price tiers", payload="resume:picks")
        )
    else:
        quick.append(
            QuickReply(label="Recommend other chairs", payload="recommend")
        )
    if product.handle:
        quick.append(
            QuickReply(label="Full specs", payload=f"specs:{product.handle}")
        )
    quick.extend(close_quick)
    deduped: list[QuickReply] = []
    seen: set[str] = set()
    for item in quick:
        key = item.payload.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    deduped.append(QuickReply(label="Talk to a human", payload="human"))

    patch = dict(close_patch)
    patch["visitor_resume_accepted"] = True
    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_SPECS,
        quick_replies=deduped,
        tools_used=["visitor.resume_continue", "catalog.resolve_product"],
        products=[product.as_public_dict()],
        prefs_patch=patch,
        flow_stage="shop",
    )


def _resume_picks_reply(prefs: Optional[dict], *, domain: str) -> SalesReply:
    result = _recommend_reply("recommend", domain=domain, prefs=prefs)
    patch = dict(result.prefs_patch or {})
    patch["visitor_resume_accepted"] = True
    result.prefs_patch = patch
    result.tools_used = (result.tools_used or []) + ["visitor.resume_picks"]
    return result


def _resume_reset_reply() -> SalesReply:
    return SalesReply(
        reply=_MENU_INTRO,
        intent=INTENT_GREETING,
        quick_replies=_menu_quick_replies(),
        tools_used=["visitor.resume_reset"],
        prefs_patch={
            "visitor_resume_declined": True,
            "visitor_resume_accepted": False,
            "visitor_resume_offered": False,
            "recommend_prefs": None,
            "pending_primary": "",
            "pending_product_url": "",
            "pending_pick_summary": "",
            "pending_tier_picks": [],
            "owner_service_case": None,
            "owner_case_acknowledged": False,
            "owner_purchase_model": "",
            "visitor_memory_hydrated": False,
            "awaiting_compare_pick": "",
            "pending_compare_pair": [],
            "awaiting_compare_recommend": False,
        },
        flow_stage="menu",
    )


#: Answers substantive enough to be worth rating. Asking after a menu prompt
#: or a clarifying question would measure nothing and add friction.
RATEABLE_INTENTS = frozenset(
    {
        INTENT_PREPURCHASE_POLICY,
        INTENT_PRICE,
        INTENT_SPECS,
        INTENT_STOCK,
        INTENT_COMPARE,
    }
)


def feedback_quick_replies() -> list[QuickReply]:
    return [
        QuickReply(label="That helped", payload="feedback:up"),
        QuickReply(label="Not what I needed", payload="feedback:down"),
    ]


def _feedback_reply(direction: str, prefs: Optional[dict]) -> Optional[SalesReply]:
    """Acknowledge a rating and hand the router a row to persist."""
    if direction not in {"up", "down"}:
        return None
    rating = "helpful" if direction == "up" else "not_helpful"
    rated_intent = str((prefs or {}).get("last_rateable_intent") or "") or None

    if rating == "helpful":
        text = "Glad that helped. Anything else I can check for you?"
        quick = _menu_quick_replies()
    else:
        text = (
            "Sorry that missed the mark — thanks for telling me. "
            "Want me to try a different angle, or put you with a specialist?"
        )
        quick = [
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Talk to a human", payload="human"),
        ]

    return SalesReply(
        reply=text,
        intent="feedback",
        quick_replies=quick,
        tools_used=[f"feedback.{rating}"],
        feedback={"rating": rating, "intent": rated_intent},
    )


def _prepurchase_policy_reply(message: str, *, domain: str, topic: Optional[str] = None) -> SalesReply:
    """Answer a published policy question instead of handing it to a human."""
    from sales_policy import TOPIC_WARRANTY_TERMS, local_dealer_requested

    topic = topic or detect_policy_topic(message)
    answer = policy_answer(topic, domain, message=message) if topic else None
    if answer is None:
        return _unclear_reply()
    patch = {"last_policy_topic": topic}
    named = _guess_model_from_text(message)
    local_demo = topic == TOPIC_SHOWROOM and local_dealer_requested(message)
    if topic == TOPIC_SHOWROOM and named is not None:
        if not local_demo:
            answer = (f"I cannot confirm whether **{named.display_name}** is on the showroom floor today. "
                      "Please ask Sales to confirm that exact model before you travel.\n\n" + answer)
        patch.update(_product_closeout(named, domain=domain)[2])
    if (
        topic == TOPIC_WARRANTY_TERMS
        and named is not None
        and re.search(r"\bprice\b|\bcost\b|\bhow\s+much\b", message or "", re.I)
    ):
        live = fetch_live_stock(
            named.handle,
            domain=domain,
            title=named.title or named.display_name,
        )
        price_txt = _fmt_live_price(live, named.price_usd)
        answer = (
            f"**{named.display_name}** — {price_txt} on the published catalog "
            "(checkout confirms the final amount).\n\n" + answer
        )
        patch.update(_product_closeout(named, domain=domain)[2])

    followups = [QuickReply(label="Recommend a chair", payload="recommend")]
    if topic in (TOPIC_SHIPPING, TOPIC_WHITE_GLOVE, TOPIC_REMOTE_SHIPPING):
        followups.append(
            QuickReply(label="Check doorway fit", payload="recommend:space:narrow")
        )
    if topic == TOPIC_SHOWROOM and not local_demo:
        followups.insert(
            0, QuickReply(label="Request a visit", payload="cta:showroom:book")
        )
    elif topic != TOPIC_SHOWROOM:
        followups.append(QuickReply(label="Visit showroom", payload="cta:showroom"))
    followups.append(QuickReply(label="Talk to a human", payload="human"))

    products = [named.as_public_dict()] if named is not None and topic == TOPIC_WARRANTY_TERMS else None
    return SalesReply(
        reply=answer,
        intent=INTENT_PREPURCHASE_POLICY,
        quick_replies=followups,
        tools_used=[f"policy.{topic}"],
        prefs_patch=patch,
        products=products or [],
    )


def _unclear_reply(prefs: Optional[dict] = None, *, message: str = "") -> SalesReply:
    """Generic menu, or a reminder of what this conversation is already about."""
    data = prefs or {}
    asked = bool(re.search(
        r"\?\s*$|^\s*(?:can|could|do|does|did|is|are|will|would|what|which|how|why|where|when|who)\b\s+\S+\s+\S+",
        message or "", re.I,
    ))
    from sales_context import _pair_from_prefs

    pair = _pair_from_prefs(data) if data.get("last_rateable_intent") == "compare" else None
    picks = [product for product in (_product_from_tier_pick(pick) for pick in data.get("pending_tier_picks") or []
                                     if isinstance(pick, dict)) if product is not None]
    focus = list(pair) if pair else picks or [p for p in [_focus_product_from_prefs(data)] if p]
    if focus:
        rec = dict(data.get("recommend_prefs") or {})
        limits = []
        if rec.get("budget_max_usd"):
            limits.append(f"under ${float(rec['budget_max_usd']):,.0f}")
        if rec.get("doorway_in") and rec["doorway_in"] != "skip":
            limits.append(f"{rec['doorway_in']}\" doorway ({rec.get('doorway_fit') or 'assembled'})")
        if rec.get("weight_lb"):
            limits.append(f"{rec['weight_lb']} lb user")
        names = " and ".join(f"**{product.display_name}**" for product in focus[:3])
        lead = "We're comparing" if pair else "We're looking at"
        saved = f" with your saved limits ({', '.join(limits)})" if limits else ""
        opener = ("I don't have a published answer for that, so I won't guess — a specialist can check it."
                  if asked else "I didn't catch what you'd like next.")
        return SalesReply(
            reply=(
                f"{opener} {lead} {names}{saved}. "
                "You can ask about price, doorway width, capacity or a feature, ask for a new recommendation, "
                "or type *start over*."
            ),
            intent=INTENT_UNCLEAR,
            quick_replies=[QuickReply(label=product.display_name, payload=f"specs:{product.handle}") for product in focus[:3]]
            + [QuickReply(label="Talk to a human", payload="human")],
            tools_used=["conversation.product_context"],
        )
    if asked:
        return SalesReply(
            reply=(
                "I don't have a published answer for that, so I won't guess. A specialist can check it, "
                "or I can help with a recommendation, a price, specs, stock or shipping."
            ),
            intent=INTENT_UNCLEAR,
            quick_replies=_menu_quick_replies(),
        )
    return SalesReply(
        reply=(
            "I can help with a recommendation, a price, specs, stock, or "
            "shipping — I just need a bit more. Tap one of these, or type a "
            "model name (e.g. *\"price of the OS-Pro Maestro\"*)."
        ),
        intent=INTENT_UNCLEAR,
        quick_replies=_menu_quick_replies(),
    )


def _list_reply() -> SalesReply:
    picks = [p for p in list_active_products() if is_public_browse_pick(p)][:8]
    if not picks:
        return _unclear_reply()
    lines = ["Here's a snapshot of the current catalog:"]
    for product in picks:
        lines.append(
            f"- **{product.display_name}** — {_fmt_price(product.price_usd)}"
            + (f"  ({product.massage_mechanism} / {product.track_type})"
               if product.massage_mechanism or product.track_type else "")
        )
    lines.append("\nTap a model's name in chat or ask for specs, price, or a comparison.")
    return SalesReply(
        reply="\n".join(lines),
        intent="list",
        quick_replies=[
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Compare two models", payload="compare"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["catalog.list_active"],
        products=[p.as_public_dict() for p in picks],
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


_PAYLOAD_ROUTES = {
    "list": lambda _msg: _list_reply(),
    "compare": lambda msg: _compare_reply(msg),  # prefs/domain filled in _payload_reply
    "price": lambda msg: _price_reply(msg),
    "stock": lambda msg: _stock_reply(msg),
    "specs": lambda msg: _specs_reply(msg),
    "intensity": lambda msg: _intensity_reply(msg),
    "human": lambda _msg: _handoff_reply(SalesIntent(label=INTENT_HUMAN, confidence='high', handoff=True)),
}


def _ask_email_for_pick(prefs: Optional[dict]) -> SalesReply:
    summary = ((prefs or {}).get("pending_pick_summary") or (prefs or {}).get('last_shopper_question') or "").strip()
    primary = ((prefs or {}).get("pending_primary") or "").strip()
    subject = f"**{primary}** and your saved preferences" if primary else 'your saved question and details'
    blurb = (
        f"Share your **email** if you'd like sales to follow up about {subject}.\n\n"
        "This is optional. You can keep browsing and using the chat without sharing it."
    )
    if is_sales_after_hours():
        blurb += f"\n\n{after_hours_blurb()}"
    return SalesReply(
        reply=blurb,
        intent="lead_capture",
        handoff=False,
        quick_replies=[
            QuickReply(label="Talk to a human instead", payload="human"),
            QuickReply(label="Back to menu", payload="menu"),
        ],
        tools_used=["cta.email_pick"],
        prefs_patch={
            "awaiting_email_for_pick": True,
            "pending_pick_summary": summary,
            "pending_primary": primary,
            "pending_product_url": (prefs or {}).get("pending_product_url"),
        },
    )


def _capture_pick_lead(email: str, prefs: Optional[dict], *, domain: str) -> SalesReply:
    summary = ((prefs or {}).get("pending_pick_summary") or "").strip()
    if not summary:
        summary = str((prefs or {}).get('last_shopper_question') or '').strip() or format_fit_guide_summary(
            domain=domain,
            prefs=(prefs or {}).get("recommend_prefs") or {},
            primary=str((prefs or {}).get("pending_primary") or "Sales AI pick"),
            alternatives=[],
            product_url=(prefs or {}).get("pending_product_url"),
        )
    primary = ((prefs or {}).get("pending_primary") or "").strip()
    url = ((prefs or {}).get("pending_product_url") or "").strip()
    lines = [
        f"Thanks — I saved **{email}** " + (f"with your pick (**{primary}**)." if primary else 'with your follow-up request.'),
        "Your follow-up request is saved. A team member has not yet confirmed receipt or an appointment.",
    ]
    if url:
        lines.append(f"\nMeanwhile you can review it here: {url}")
    if is_sales_after_hours():
        lines.append(f"\n{after_hours_blurb()}")
    return SalesReply(
        reply="\n".join(lines),
        intent="lead_capture",
        handoff=True,
        handoff_reason="save_pick",
        quick_replies=[
            QuickReply(label="Back to menu", payload="menu"),
            QuickReply(label="Recommend another chair", payload="recommend"),
        ],
        tools_used=["cta.email_pick", "lead.capture"],
        prefs_patch={
            "awaiting_email_for_pick": False,
            "pending_pick_summary": summary,
            "followup_request_saved": True,
            "sales_followup_save_failed": False,
        },
        lead_capture={
            "email": email,
            "interest_summary": summary,
            "reason": "save_pick",
        },
    )


def _open_product_reply(url: str, prefs: Optional[dict]) -> SalesReply:
    primary = ((prefs or {}).get("pending_primary") or "this chair").strip()
    return SalesReply(
        reply=(
            f"Here's the product page for **{primary}**:\n{url}\n\n"
            "Financing (Affirm) is offered **at checkout** on that page — "
            "I won't invent rates or terms. "
            "Want me to email this pick to sales, or see other options?"
        ),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            QuickReply(label="Email me this pick", payload="lead:save_pick"),
            QuickReply(label="Visit showroom", payload="cta:showroom"),
            QuickReply(label="Recommend again", payload="recommend"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.product_url"],
    )


def _financing_cta_reply(url: str, prefs: Optional[dict]) -> SalesReply:
    primary = ((prefs or {}).get("pending_primary") or "this chair").strip()
    return SalesReply(
        reply=(
            f"For **{primary}**, open the product page and choose **Affirm / "
            f"financing at checkout**:\n{url}\n\n"
            "Eligibility and monthly amounts are shown by Affirm there — "
            "I won't invent rates. A specialist can still help with promotions "
            "or delivery timing."
        ),
        intent=INTENT_RECOMMEND,
        quick_replies=[
            QuickReply(label="Shop this chair", payload=f"open:{url}"),
            QuickReply(label="Email me this pick", payload="lead:save_pick"),
            QuickReply(label="Visit showroom", payload="cta:showroom"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.financing"],
    )


def _showroom_cta_reply(prefs: Optional[dict], *, domain: str) -> SalesReply:
    primary = ((prefs or {}).get("pending_primary") or "").strip()
    url = ((prefs or {}).get("pending_product_url") or "").strip()
    quick = [
        QuickReply(label="Request a visit", payload="cta:showroom:book"),
        QuickReply(label="Talk to a human", payload="human"),
    ]
    if url.startswith("https://"):
        quick.insert(1, QuickReply(label="Shop this chair", payload=f"open:{url}"))
    return SalesReply(
        reply=showroom_blurb(domain=domain, primary=primary),
        intent=INTENT_PREPURCHASE_POLICY,
        quick_replies=quick,
        tools_used=["cta.showroom"],
        flow_stage="shop",
    )


def _showroom_book_windows_reply() -> SalesReply:
    hours = showroom_hours()
    return SalesReply(
        reply=(
            "Which window should I **request**?\n\n"
            f"Showroom hours: **{hours}**.\n"
            "Sales will confirm — this is not a locked appointment."
        ),
        intent=INTENT_PREPURCHASE_POLICY,
        quick_replies=[
            QuickReply(
                label="Weekday morning",
                payload="cta:showroom:window:weekday_am",
            ),
            QuickReply(
                label="Weekday afternoon",
                payload="cta:showroom:window:weekday_pm",
            ),
            QuickReply(
                label="Saturday",
                payload="cta:showroom:window:saturday",
            ),
            QuickReply(label="I'll type a time", payload="cta:showroom:type"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.showroom_book"],
        flow_stage="lead",
        prefs_patch={
            "awaiting_showroom_window": False,
            "awaiting_showroom_email": False,
            "showroom_request_pending": True,
        },
    )


def _showroom_type_time_reply() -> SalesReply:
    hours = showroom_hours()
    return SalesReply(
        reply=(
            f"Type a day and time that fits **{hours}**.\n\n"
            "I'll send it as a request — sales still confirms the slot."
        ),
        intent=INTENT_PREPURCHASE_POLICY,
        quick_replies=[
            QuickReply(label="Back to windows", payload="cta:showroom:book"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.showroom_book"],
        flow_stage="lead",
        prefs_patch={"awaiting_showroom_window": True, "awaiting_showroom_email": False, "showroom_request_pending": True},
    )


def _showroom_ask_email_reply(prefs: Optional[dict], *, window: str) -> SalesReply:
    window = (window or "").strip() or "a time sales will confirm"
    primary = ((prefs or {}).get("pending_primary") or "").strip()
    extra = f" for the **{primary}**" if primary else ""
    return SalesReply(
        reply=(
            f"Got it — I'll request **{window}**{extra} at the Carrollton showroom.\n\n"
            "Type your **email** so sales can confirm. "
            "This is a request, not a booked appointment."
        ),
        intent="lead_capture",
        quick_replies=[
            QuickReply(label="Back to windows", payload="cta:showroom:book"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.showroom_book"],
        flow_stage="lead",
        prefs_patch={
            "awaiting_showroom_window": False,
            "awaiting_showroom_email": True,
            "pending_showroom_window": window,
            "showroom_request_pending": True,
        },
    )


def _capture_showroom_visit(
    email: str, prefs: Optional[dict], *, domain: str
) -> SalesReply:
    window = str((prefs or {}).get("pending_showroom_window") or "").strip() or (
        "a time sales will confirm"
    )
    primary = ((prefs or {}).get("pending_primary") or "").strip()
    url = ((prefs or {}).get("pending_product_url") or "").strip()
    summary_lines = [
        "Showroom visit request (not a confirmed appointment)",
        f"Store: {domain}",
        f"Requested window: {window}",
        f"Address: {showroom_address()}",
    ]
    if primary:
        summary_lines.append(f"Chair: {primary}")
    if url:
        summary_lines.append(f"Product URL: {url}")
    summary = "\n".join(summary_lines)
    lines = [
        f"Saved a **visit request** for **{window}** at the Carrollton showroom.",
        f"I saved **{email}** so sales can confirm — this is **not** a locked appointment.",
    ]
    if is_sales_after_hours():
        lines.append(after_hours_blurb())
    return SalesReply(
        reply="\n".join(lines),
        intent="lead_capture",
        handoff=False,
        quick_replies=[
            QuickReply(label="Back to menu", payload="menu"),
            QuickReply(label="Recommend a chair", payload="recommend"),
            QuickReply(label="Talk to a human", payload="human"),
        ],
        tools_used=["cta.showroom_book", "lead.capture"],
        flow_stage="lead",
        prefs_patch={
            "awaiting_showroom_email": False,
            "awaiting_showroom_window": False,
            "showroom_request_pending": False,
            "followup_request_saved": True,
            "sales_followup_save_failed": False,
        },
        lead_capture={
            "email": email,
            "interest_summary": summary,
            "reason": "showroom_visit",
        },
    )


def _payload_reply(
    payload: str,
    message: str,
    *,
    domain: str,
    prefs: Optional[dict],
) -> Optional[SalesReply]:
    parts = (payload or "").split(":")
    root = parts[0].strip().lower() if parts else ""
    if root == "done":
        return SalesReply(
            reply=(
                "Glad that covers it. Ask another question whenever you want, "
                "or tap **Start over** for a new search."
            ),
            intent=INTENT_GREETING,
            quick_replies=[
                QuickReply(label="Start over", payload="menu"),
                QuickReply(label="Recommend a chair", payload="recommend"),
            ],
            flow_stage="menu",
        )
    if root == "model_confirm":
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        if action == "yes":
            handle = ":".join(parts[2:]).strip() if len(parts) > 2 else ""
            product = product_by_handle(handle) if handle else None
            if product is None:
                pending = str((prefs or {}).get("pending_model_confirm_handle") or "").strip()
                product = product_by_handle(pending) if pending else None
            if product is None:
                cleared = _clear_model_confirm_prefs(prefs)
                return SalesReply(
                    reply="Which model did you mean? Type the full name and I'll check again.",
                    intent=INTENT_UNCLEAR,
                    quick_replies=_menu_quick_replies(),
                    prefs_patch=cleared,
                )
            return _resume_after_model_confirm(prefs, domain=domain, product=product)
        if action == "no":
            cleared = _clear_model_confirm_prefs(prefs)
            cleared["pending_primary"] = ""
            return SalesReply(
                reply=(
                    "No problem — which model did you mean? "
                    "Type the exact name (for example *Osaki OS-Pro Soho II*)."
                ),
                intent=INTENT_UNCLEAR,
                quick_replies=_menu_quick_replies(),
                prefs_patch=cleared,
            )
        return None
    if root == "menu":
        return _greeting_reply(prefs)
    if root == "list_more":
        start = parts[1].strip() if len(parts) > 1 else ""
        return _more_of_list_reply(prefs, int(start) if start.isdigit() else None) or _list_reply()
    if root == "resume":
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        if action == "continue":
            return _resume_continue_reply(prefs, domain=domain)
        if action == "picks":
            return _resume_picks_reply(prefs, domain=domain)
        if action == "reset":
            return _resume_reset_reply()
        return _greeting_reply(prefs)
    if root == "tier" and len(parts) >= 2:
        try:
            n = int(re.sub(r"\D", "", parts[1]) or "0")
        except ValueError:
            n = 0
        if 1 <= n <= 3:
            return _tier_followup_reply(n - 1, prefs, domain=domain)
        return None
    if root == "compare":
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        if action == "tiers" and len(parts) >= 4:
            try:
                left_n = int(parts[2])
                right_n = int(parts[3])
            except ValueError:
                return None
            return _compare_pending_tiers_reply(
                prefs, left_n, right_n, domain=domain
            )
        if action == "pick" and len(parts) >= 3:
            return _apply_compare_pick(
                ":".join(parts[2:]), prefs, domain=domain
            )
        if action == "recommend":
            return _compare_recommend_reply(
                message or "",
                payload=payload,
                prefs=prefs,
                domain=domain,
            )
        return _compare_reply(message or "", prefs=prefs, domain=domain)
    if root == "recommend":
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        full_recommend = action in {"", "again"}
        if (prefs or {}).get("awaiting_compare_recommend") and not full_recommend:
            return _compare_recommend_reply(
                message or "",
                payload=payload,
                prefs=prefs,
                domain=domain,
            )
        patched = dict(prefs or {})
        if full_recommend:
            patched["awaiting_compare_pick"] = ""
            patched["awaiting_compare_recommend"] = False
            patched["pending_compare_candidates"] = []
        return _recommend_reply(
            message or "recommend",
            payload=payload,
            domain=domain,
            prefs=patched,
        )
    if root == "stock":
        return _stock_reply(message or payload, domain=domain, prefs=prefs)
    if root == "price":
        return _price_reply(message or payload, domain=domain, prefs=prefs)
    if root == "specs":
        return _specs_reply(message or payload, domain=domain, prefs=prefs)
    if root == "lead":
        action = parts[1].strip().lower() if len(parts) > 1 else "save_pick"
        if action in {"save_pick", "email", "email_pick"}:
            # If they already typed an email with the button tap, capture immediately.
            email = extract_email(message or "")
            if email:
                return _capture_pick_lead(email, prefs, domain=domain)
            return _ask_email_for_pick(prefs)
    if root == "ask" and len(parts) >= 2:
        topic = parts[1].strip().lower()
        if topic == "shipping":
            return _prepurchase_policy_reply(
                "how long does shipping take", domain=domain
            )
        if topic == "returns":
            return _prepurchase_policy_reply(
                "what is your return policy", domain=domain
            )
    if root == "human":
        return _handoff_reply(SalesIntent(label=INTENT_HUMAN, confidence="high", handoff=True))
    if root == "warranty_submit":
        topic = str((prefs or {}).get("technical_support_topic") or INTENT_WARRANTY_REDIRECT)
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        if action in {"yes", "y", "submit"}:
            email = extract_email(message or "")
            if email:
                return _warranty_submit_capture_reply(email, prefs)
            return _warranty_submit_ask_email_reply(topic)
        if action in {"no", "n", "decline", "self"}:
            return _warranty_submit_decline_reply(topic)
        return _warranty_submit_offer_reply(topic)
    if root == "feedback" and len(parts) >= 2:
        return _feedback_reply(parts[1].strip().lower(), prefs)
    if root == "open" and len(parts) >= 2:
        url = payload.split(":", 1)[1].strip()
        if url.startswith("https://"):
            return _open_product_reply(url, prefs)
    if root == "cta":
        action = parts[1].strip().lower() if len(parts) > 1 else ""
        if action == "showroom":
            sub = parts[2].strip().lower() if len(parts) > 2 else ""
            if sub == "book":
                return _showroom_book_windows_reply()
            if sub == "type":
                return _showroom_type_time_reply()
            if sub == "window":
                code = parts[3].strip().lower() if len(parts) > 3 else ""
                label = showroom_window_label(code)
                if not label:
                    return _showroom_book_windows_reply()
                email = extract_email(message or "")
                patched = dict(prefs or {})
                patched["pending_showroom_window"] = label
                if email:
                    return _capture_showroom_visit(email, patched, domain=domain)
                return _showroom_ask_email_reply(patched, window=label)
            return _showroom_cta_reply(prefs, domain=domain)
        if action == "financing":
            url = payload.split(":", 2)[2].strip() if len(parts) >= 3 else ""
            if not url.startswith("https://"):
                url = ((prefs or {}).get("pending_product_url") or "").strip()
            if url.startswith("https://"):
                return _financing_cta_reply(url, prefs)
            return _showroom_cta_reply(prefs, domain=domain)
    factory = _PAYLOAD_ROUTES.get(root)
    if factory is None:
        return None
    return factory(message or payload)


def _finalize_flow_stage(result: SalesReply) -> SalesReply:
    """Resolve the flow stage, then instrument the turn for analytics."""
    result = _resolve_flow_stage(result)

    # Stamp the stage into tools_used so per-question drop-off can be measured
    # from the message log without a schema change.
    stage = result.flow_stage or "menu"
    tools = result.tools_used or []
    if not any(t.startswith("stage:") for t in tools):
        result.tools_used = tools + [f"stage:{stage}"]

    # Offer a rating after published answers (not mid-interview prompts).
    published_recommend = (
        result.intent == INTENT_RECOMMEND
        and bool(result.products)
        and not stage.startswith("ask_")
    )
    if (result.intent in RATEABLE_INTENTS or published_recommend) and not result.handoff:
        existing = {q.payload for q in result.quick_replies}
        for quick in feedback_quick_replies():
            if quick.payload not in existing:
                result.quick_replies.append(quick)
        patch = dict(result.prefs_patch or {})
        patch["last_rateable_intent"] = result.intent
        result.prefs_patch = patch

    human_payloads = {"human", "human:confirm"}
    human = [
        q
        for q in result.quick_replies
        if q.payload.strip().lower() in human_payloads
    ]
    others = [
        q
        for q in result.quick_replies
        if q.payload.strip().lower() not in human_payloads
    ]
    if human:
        result.quick_replies = others + [human[0]]

    return result


def _resolve_flow_stage(result: SalesReply) -> SalesReply:
    """Fill flow_stage for Tidio static Decision branching when callers omit it."""
    if result.flow_stage and result.flow_stage not in {"", "menu"}:
        # Explicit ask_* / recommend / etc. already set.
        if result.flow_stage.startswith("ask_") or result.flow_stage in {
            "recommend",
            "recommend_nofit",
            "lead",
            "handoff",
            "warranty",
            "shop",
            "ask_doorway",
            "ask_doorway_fit",
        }:
            return result
    from sales_intent import WARRANTY_ROUTE_INTENTS

    if result.intent in WARRANTY_ROUTE_INTENTS:
        result.flow_stage = "warranty"
    elif result.lead_capture:
        result.flow_stage = "lead"
    elif result.handoff:
        result.flow_stage = "handoff"
    elif result.intent == INTENT_GREETING or result.intent == INTENT_UNCLEAR:
        result.flow_stage = "menu"
    elif "cases.clarify" in (result.tools_used or []):
        # Prefer already-set ask_* from clarify; otherwise height (fit-first).
        if not (result.flow_stage or "").startswith("ask_"):
            result.flow_stage = "ask_height"
    elif "cases.lookup" in (result.tools_used or []) or "cta.conversion" in (
        result.tools_used or []
    ):
        result.flow_stage = "recommend"
    elif "cta.product_url" in (result.tools_used or []) or "cta.showroom" in (
        result.tools_used or []
    ):
        result.flow_stage = "shop"
    elif result.intent == INTENT_RECOMMEND:
        result.flow_stage = "ask_height"
    else:
        result.flow_stage = "menu"
    return result


def _tier_followup_reply(
    idx: int,
    prefs: Optional[dict],
    *,
    domain: str = "osakiusa.com",
) -> Optional[SalesReply]:
    """After 1/2/3: why-this-chair card + shop / specs / email / compare."""
    picks = (prefs or {}).get("pending_tier_picks") or []
    if not isinstance(picks, list) or not (0 <= idx < len(picks)):
        return None
    pick = picks[idx]
    if not isinstance(pick, dict):
        return None

    display = (pick.get("display") or pick.get("model") or "this chair").strip()
    tier = (pick.get("tier") or f"Option {idx + 1}").strip()
    url = (pick.get("url") or "").strip()
    handle = (pick.get("handle") or "").strip()
    stock = (pick.get("stock") or "").strip()
    product = resolve_product(handle or display)
    rec_prefs = ((prefs or {}).get("recommend_prefs") or {})
    if not _passes_fit_gates(display, rec_prefs, limit=_doorway_limit_in(rec_prefs), mode=_doorway_fit_mode(rec_prefs)):
        return _no_fit_recommend_reply(rec_prefs)

    why_bits: list[str] = []
    if rec_prefs.get("goal"):
        why_bits.append(f"targets **{rec_prefs['goal']}**")
    if rec_prefs.get("height"):
        why_bits.append(f"height preference **{rec_prefs['height']}** (fit verification needed)")
    if product is not None:
        for bit in (product.massage_mechanism, product.track_type):
            if bit:
                why_bits.append(bit)
    if stock:
        why_bits.append(stock)
    if rec_prefs.get("doorway_in") and rec_prefs.get("doorway_in") != "skip":
        fit = _doorway_fit_mode(rec_prefs)
        fit_bit = (
            ", assembled"
            if fit == "assembled"
            else ", with disassembly"
            if fit == "disassembled"
            else ""
        )
        why_bits.append(
            f"checked against your **{rec_prefs['doorway_in']}\"** doorway{fit_bit}"
        )

    lines = [
        f"**{tier}** — **{display}**"
        + (f" · {_fmt_price(product.price_usd)}" if product and product.price_usd else ""),
        "",
        "**Why this pick:**",
    ]
    if why_bits:
        lines.append("• " + " · ".join(why_bits[:4]))
    else:
        lines.append("• Best match in this price tier for your fit answers.")
    if url:
        lines.append(f"\nShop: {url}")
    lines.append(
        "\nFinancing (Affirm) shows at checkout — I won't invent rates. "
        "Want specs, a compare, or email this to sales?"
    )

    patched = dict(prefs or {})
    patched["pending_primary"] = display
    if url:
        patched["pending_product_url"] = url

    quick: list[QuickReply] = []
    if url.startswith("https://"):
        quick.append(QuickReply(label="Shop this chair", payload=f"open:{url}"))
    if handle:
        quick.append(QuickReply(label="Full specs", payload=f"specs:{handle}"))
    quick.append(QuickReply(label="Email me this pick", payload="lead:save_pick"))
    # Compare this tier to the other of Value/Mid when possible.
    if idx == 0 and len(picks) >= 2:
        quick.append(QuickReply(label="Compare vs Mid", payload="compare:tiers:1:2"))
    elif idx == 1 and len(picks) >= 1:
        quick.append(QuickReply(label="Compare vs Value", payload="compare:tiers:1:2"))
    elif idx == 2 and len(picks) >= 2:
        quick.append(QuickReply(label="Compare vs Mid", payload="compare:tiers:2:3"))
    quick.append(QuickReply(label="Back to list", payload="recommend:again"))
    quick.append(QuickReply(label="Talk to a human", payload="human"))

    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_RECOMMEND,
        quick_replies=quick,
        tools_used=["cases.tiered", "cta.product_url"],
        products=[product.as_public_dict()] if product else [],
        flow_stage="recommend",
        prefs_patch=patched,
    )


def _compare_pending_tiers_reply(
    prefs: Optional[dict],
    left_n: int,
    right_n: int,
    *,
    domain: str = "osakiusa.com",
) -> Optional[SalesReply]:
    """Compare two pending tier picks by 1-based indexes."""
    picks = (prefs or {}).get("pending_tier_picks") or []
    if not isinstance(picks, list):
        return None
    li, ri = left_n - 1, right_n - 1
    if not (0 <= li < len(picks) and 0 <= ri < len(picks)):
        return None
    left_pick = picks[li]
    right_pick = picks[ri]
    if not isinstance(left_pick, dict) or not isinstance(right_pick, dict):
        return None
    left_name = left_pick.get("model") or left_pick.get("display") or ""
    right_name = right_pick.get("model") or right_pick.get("display") or ""
    left_prod = (
        product_by_handle(str(left_pick.get("handle") or ""))
        or resolve_product(left_name)
    )
    right_prod = (
        product_by_handle(str(right_pick.get("handle") or ""))
        or resolve_product(right_name)
    )
    if left_prod is None or right_prod is None:
        return SalesReply(
            reply=(
                f"I couldn't line up **{left_pick.get('display') or left_name}** vs "
                f"**{right_pick.get('display') or right_name}** in the catalog. "
                "A specialist can compare them side by side."
            ),
            intent=INTENT_COMPARE,
            quick_replies=[
                QuickReply(label="Back to list", payload="recommend:again"),
                QuickReply(label="Talk to a human", payload="human"),
            ],
            tools_used=["catalog.compare"],
            flow_stage="recommend",
        )

    result = compare_products(left_prod, right_prod)
    left = result["left"]
    right = result["right"]
    lt = (left_pick.get("tier") or "Option A").split("(")[0].strip()
    rt = (right_pick.get("tier") or "Option B").split("(")[0].strip()
    lines = [
        f"**{lt}: {left['model']}** — {_fmt_price(left['price_usd'])}",
        f"**{rt}: {right['model']}** — {_fmt_price(right['price_usd'])}",
        "",
        *_compare_spec_lines(result["diff"]),
        "",
        "Reply **1** for Value, **2** for Mid, or ask me which of these two "
        "fits better.",
    ]
    quick = [
        QuickReply(label=f"Choose {lt}", payload=f"tier:{left_n}"),
        QuickReply(label=f"Choose {rt}", payload=f"tier:{right_n}"),
        QuickReply(label="Recommend which one", payload="compare:recommend"),
        QuickReply(label="Back to list", payload="recommend:again"),
        QuickReply(label="Talk to a human", payload="human"),
    ]
    return SalesReply(
        reply="\n".join(lines),
        intent=INTENT_COMPARE,
        quick_replies=quick,
        tools_used=["catalog.compare", "cases.tiered"],
        products=[left, right],
        flow_stage="recommend",
        prefs_patch={
            "pending_tier_picks": picks,
            "recommend_prefs": (prefs or {}).get("recommend_prefs") or {},
            "pending_compare_pair": [left_prod.handle, right_prod.handle],
            "pending_compare_left": left_prod.handle,
            "pending_compare_right": right_prod.handle,
            "awaiting_compare_recommend": False,
        },
    )


def _product_from_tier_pick(pick: dict) -> Optional[ProductSpecs]:
    handle = str(pick.get("handle") or "").strip()
    name = str(pick.get("display") or pick.get("model") or "").strip()
    if handle:
        found = product_by_handle(handle)
        if found is not None:
            return found
        found = resolve_product(handle)
        if found is not None:
            return found
    return resolve_product(name) if name else None


def _pending_tier_index(message: str, prefs: Optional[dict]) -> Optional[int]:
    """Value / Mid / Premium aliases after a 3-pick list. Not a new search."""
    picks = (prefs or {}).get("pending_tier_picks") or []
    if not isinstance(picks, list) or not picks:
        return None
    raw = (message or "").strip().lower()
    if not raw:
        return None
    if extract_constraints(raw):
        return None
    if re.search(
        r"\b(recommend|another|different|start over|new search)\b", raw
    ):
        return None
    rules: tuple[tuple[int, str], ...] = (
        (
            0,
            r"\b(the\s+)?(first|value|budget)\b|"
            r"\boption\s*1\b|\bnumber\s*1\b|#\s*1\b|"
            r"the\s+cheap(?:est)?\s+one|"
            r"something\s+cheaper|a\s+cheaper\s+(?:one|option|chair)|"
            r"cheaper\s+(?:one|option|chair)|lower\s+tier",
        ),
        (
            1,
            r"\b(the\s+)?(second|mid(?:[- ]?range)?|middle)\b|"
            r"\boption\s*2\b|\bnumber\s*2\b|#\s*2\b",
        ),
        (
            2,
            r"\b(the\s+)?(third|premium|top)\b|"
            r"\boption\s*3\b|\bnumber\s*3\b|#\s*3\b|"
            r"the\s+expensive\s+one",
        ),
    )
    for idx, pattern in rules:
        if idx < len(picks) and re.search(pattern, raw, re.I):
            return idx
    return None


def _pending_tier_follow_reply(
    message: str,
    intent_label: str,
    prefs: Optional[dict],
    *,
    domain: str,
) -> Optional[SalesReply]:
    idx = _pending_tier_index(message, prefs)
    if idx is None:
        return None
    picks = (prefs or {}).get("pending_tier_picks") or []
    pick = picks[idx]
    if not isinstance(pick, dict):
        return None
    product = _product_from_tier_pick(pick)
    named = product.display_name if product is not None else ""
    if intent_label == INTENT_PRICE and named:
        return _price_reply(named, domain=domain, prefs=prefs)
    if intent_label == INTENT_STOCK and named:
        return _stock_reply(named, domain=domain, prefs=prefs)
    if intent_label == INTENT_SPECS and named:
        return _specs_reply(named, domain=domain, prefs=prefs)
    return _tier_followup_reply(idx, prefs, domain=domain)


_FOCUS_PRONOUN_RE = re.compile(
    r"\b(that\s+one|this\s+one|the\s+one\s+you\s+(?:just\s+)?recommended|"
    r"this\s+chair|that\s+chair)\b|"
    r"^(it|this|that)[?.!\s]*$",
    re.I,
)


def _pronoun_follow_reply(
    message: str,
    prefs: Optional[dict],
    *,
    domain: str,
) -> Optional[SalesReply]:
    """'That one' / 'this chair' after a recommendation uses the pending pick."""
    if not _FOCUS_PRONOUN_RE.search(message or ""):
        return None
    picks = (prefs or {}).get("pending_tier_picks") or []
    primary = str((prefs or {}).get("pending_primary") or "").strip().lower()
    if isinstance(picks, list):
        for idx, pick in enumerate(picks):
            if not isinstance(pick, dict):
                continue
            label = str(pick.get("model") or pick.get("display") or "").strip().lower()
            if primary and label == primary:
                return _tier_followup_reply(idx, prefs, domain=domain)
        if picks and isinstance(picks[0], dict) and primary:
            found = _focus_product_from_prefs(prefs)
            if found is not None:
                return _specs_reply(found.display_name, domain=domain, prefs=prefs)
    found = _focus_product_from_prefs(prefs)
    if found is None:
        return None
    return _specs_reply(found.display_name, domain=domain, prefs=prefs)


def _tier_digit_reply(message: str, prefs: Optional[dict]) -> Optional[SalesReply]:
    """Map bare 1/2/3 to the matching Value/Mid/Premium follow-up card."""
    digit = re.fullmatch(r"([1-3])[).:\s]*", (message or "").strip())
    if not digit:
        return None
    picks = (prefs or {}).get("pending_tier_picks") or []
    if not isinstance(picks, list) or not picks:
        return None
    return _tier_followup_reply(int(digit.group(1)) - 1, prefs)


def _should_remember_question(message: str, payload: Optional[str]) -> bool:
    if payload:
        return False
    text = (message or "").strip()
    if len(text) < 4 or extract_email(text):
        return False
    if re.fullmatch(r"[1-3][).:\s]*", text):
        return False
    label = classify(text).label
    if label in {INTENT_HUMAN, INTENT_GREETING}:
        return False
    return True


def _remember_question(result: SalesReply, message: str, payload: Optional[str]) -> SalesReply:
    if not _should_remember_question(message, payload):
        return result
    patch = dict(result.prefs_patch or {})
    patch["last_shopper_question"] = message.strip()[:500]
    result.prefs_patch = patch
    return result


def _published_data_reply(message: str, data: dict, product) -> Optional[SalesReply]:
    """Manuals, older models and language questions, answered from published sources."""
    from sales_published_answers import (asks_about_language, asks_for_manual, language_answer,
                                         legacy_model_answer, legacy_model_match, manual_answer)

    named = _guess_model_from_text(message)
    asked = data.get('awaiting_manual_model')
    follow_up = bool(asked and asked == data.get('last_shopper_question') and named is not None
                     and len(message.split()) <= 6)
    if asks_for_manual(message) or follow_up:
        about = f"{message} {asked if follow_up else ''}"
        chair = named or (product if re.search(r"\bthis\s+(?:chair|model|one)\b", message, re.I) else None)
        if chair is None:
            from sales_model_questions import mentioned_models

            chair = next((m.product for m in mentioned_models(message) if m.product is not None), None)
        named = chair
        if named is None:
            return SalesReply(reply=manual_answer(), intent=INTENT_SPECS, tools_used=['support.manual_library'],
                              prefs_patch={'awaiting_manual_model': message.strip()[:500]},
                              quick_replies=[QuickReply(label='Talk to a human', payload='human')])
        video = ""
        if re.search(r"\b(?:install\w*|assembl\w*|set\s*-?\s*up|setup|put\w*\s+(?:it\s+|the\s+.{0,20})?together)\b", about, re.I):
            from install_videos import lookup_install_video

            guide = lookup_install_video(named.display_name)
            if guide.get("match") == "model" and "youtu" in str(guide.get("url")):
                video = f"Here is the installation video for **{named.display_name}**: {guide['url']}\n\n"
        return SalesReply(reply=video + manual_answer(named.display_name, named.vendor or ''),
                          intent=INTENT_SPECS, tools_used=['support.manual_library'],
                          prefs_patch={'awaiting_manual_model': '', 'pending_primary': named.handle},
                          quick_replies=[QuickReply(label='Talk to a human', payload='human')])
    if product is not None and asks_about_language(message):
        spec = lookup_fit_spec(product.display_name)
        details = dict(spec.details) if spec else {}
        return SalesReply(reply=language_answer(message, product.display_name, details), intent=INTENT_SPECS,
                          tools_used=['catalog.resolve_product', 'support.language_unpublished'],
                          prefs_patch={'pending_primary': product.handle},
                          quick_replies=[QuickReply(label='Talk to a human', payload='human')])
    if named is None:
        legacy = legacy_model_match(message)
        if legacy is not None:
            return SalesReply(reply=legacy_model_answer(*legacy), intent=INTENT_SPECS,
                              tools_used=['support.legacy_model'],
                              quick_replies=[QuickReply(label='Recommend a chair', payload='recommend'),
                                             QuickReply(label='See all models', payload='list')])
    return None


def _spoken_term(query: str) -> str:
    """A name worth repeating back; a whole sentence is not one."""
    text = (query or "").strip()
    return f"**{text}**" if text and len(text.split()) <= 5 and not re.search(
        r"\b(?:i|i'm|im|is|are|you|this|that|it|my|which|what|better|difference)\b", text, re.I) else ""


def _named_chairs_compare_reply(message: str, data: dict, *, domain: str) -> Optional[SalesReply]:
    """Compare the chairs a whole sentence names, when splitting it on "and" or "vs" can't find them."""
    from sales_model_questions import compares_with_current, has_compare_cue, heights_for, mentioned_models, side_by_side

    if re.search(r"\bheight\s+(?:compatib\w*|min|max|limit|range|requirement)", message, re.I):
        tall = [m.product for m in mentioned_models(message) if m.product is not None]
        # The second name may be a chair no longer sold; the first still gets its height range.
        missing = ("\n\nI couldn't match the other name to a chair we sell now. Check its exact name and I'll look again."
                   if len(tall) == 1 and re.search(r"\band\s+(?:also\s+)?(?:the\s+)?(?:osaki|titan)\b", message, re.I) else "")
        return SalesReply(reply=heights_for(tall) + missing, intent=INTENT_SPECS, tools_used=["catalog.height_fit"],
                          quick_replies=[QuickReply(label="Talk to a human", payload="human")],
                          products=[p.as_public_dict() for p in tall[:3]]) if len(tall) >= 2 or missing else None
    from sales_context import _pair_from_prefs

    if _pair_from_prefs(data) is not None and re.search(r"\b(?:replac\w*|swap|switch|keep)\b", message, re.I):
        return None  # Changing one side of the comparison on the table has its own reader.
    if not has_compare_cue(message):
        listed = [m.product for m in mentioned_models(message) if m.product is not None and m.product.listed]
        if len(listed) >= 2 and re.search(r"\bdon't\s+see\b|\bavailable\b", message.replace("’", "'"), re.I):
            rows = "\n".join(f"- **{p.display_name}** — {_fmt_price(p.price_usd)}: {product_page_url(domain, p.handle)}" for p in listed[:4])
            return SalesReply(reply=f"These are in the current catalog:\n{rows}\n\nEach product page and checkout show final availability.",
                              intent=INTENT_STOCK, tools_used=["catalog.resolve_product"], products=[p.as_public_dict() for p in listed[:3]],
                              quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"), QuickReply(label="Talk to a human", payload="human")])
        return None
    pair = split_compare_terms(message)
    named = mentioned_models(message)
    known = [m.product for m in named if m.product is not None]
    if len(named) <= 2 and pair is not None:
        left, right = (lookup_shop_models(term).unique for term in pair)
        if left is not None and right is not None and left.handle != right.handle:
            return None
    if not named:
        return None
    if len(named) >= 3 and known:
        shown = [p for m in named for p in m.products][:5]
        return SalesReply(reply=side_by_side(shown), intent=INTENT_COMPARE, tools_used=["catalog.compare"],
                          quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"),
                                         QuickReply(label="Talk to a human", payload="human")],
                          products=[p.as_public_dict() for p in shown], prefs_patch=_clear_compare_state(), flow_stage="compare")
    if len(known) == 2:
        reply = _compare_resolved_reply(known[0], known[1], domain=domain)
        if re.search(r"\bnewer\b|\bnewest\b", message, re.I):
            reply.reply = "The store doesn't publish release dates, so I can't say which one is newer. Here is how they compare:\n\n" + reply.reply
        return reply
    if len(named) == 2 and len(known) == 1:
        unclear_at = 0 if named[0].product is None else 1
        slot, other = ("left", "right") if unclear_at == 0 else ("right", "left")
        return _ask_compare_which(
            slot, named[unclear_at].phrase, list(named[unclear_at].products),
            prefs=data, left_q=named[0].phrase, right_q=named[1].phrase, **{f"{other}_handle": known[0].handle})
    if len(named) == 1 and known and pair is not None and not compares_with_current(message):
        sides = [mentioned_models(term) for term in pair]
        if all(len(side) == 1 and side[0].product is not None and side[0].product.handle == known[0].handle for side in sides):
            return SalesReply(
                reply=(f"Both of those names point to one chair in the current catalog: **{known[0].display_name}** "
                       f"({_fmt_price(known[0].price_usd)}). A different version may be an older model or another store's listing.\n\n"
                       "Name another chair and I'll compare it with this one."),
                intent=INTENT_COMPARE, tools_used=["catalog.compare"], products=[known[0].as_public_dict()],
                quick_replies=[QuickReply(label="See all models", payload="list"), QuickReply(label="Talk to a human", payload="human")],
                prefs_patch={**_clear_compare_state(), "awaiting_compare_pick": "right", "pending_compare_left": known[0].handle,
                             "pending_compare_left_query": known[0].display_name}, flow_stage="compare")
        if re.search(r"\bsame\s+chair\b", message, re.I) and re.search(r"\bosaki\s+platinum\b", message, re.I):
            return SalesReply(
                reply=(f"No. **{known[0].display_name}** is one chair ({_fmt_price(known[0].price_usd)}), and **Osaki Platinum** is a brand line "
                       "with several chairs. Tell me which Osaki Platinum model you mean and I'll compare the two."),
                intent=INTENT_COMPARE, tools_used=["catalog.compare"], products=[known[0].as_public_dict()],
                quick_replies=[QuickReply(label="See all models", payload="list"), QuickReply(label="Talk to a human", payload="human")],
                prefs_patch={**_clear_compare_state(), "awaiting_compare_pick": "right", "pending_compare_left": known[0].handle,
                             "pending_compare_left_query": known[0].display_name}, flow_stage="compare")
    if len(named) == 1 and compares_with_current(message):
        current = _focus_product_from_prefs(data)
        if len(named[0].products) > 1:
            return _ask_compare_which(
                "right", named[0].phrase, list(named[0].products), prefs=data, right_q=named[0].phrase,
                left_q=current.display_name if current else "", left_handle=current.handle if current else "")
        if current is not None and current.handle != known[0].handle:
            return _compare_resolved_reply(current, known[0], domain=domain)
        return SalesReply(
            reply=f"I have **{known[0].display_name}**. Which chair should I compare it with? A short name is fine.",
            intent=INTENT_COMPARE, tools_used=["catalog.compare"], products=[known[0].as_public_dict()],
            quick_replies=[QuickReply(label="See all models", payload="list"), QuickReply(label="Talk to a human", payload="human")],
            prefs_patch={**_clear_compare_state(), "awaiting_compare_pick": "left", "pending_compare_right": known[0].handle,
                         "pending_compare_right_query": known[0].display_name}, flow_stage="compare")
    return None


def _catalog_question_reply(message: str, data: dict, product: Optional[ProductSpecs], *, domain: str) -> Optional[SalesReply]:
    """Comparisons, "which models have …" lists, similar chairs and brand questions, from the catalog."""
    from sales_followups import capacity_list_reply, narrow_catalog_reply
    from sales_model_questions import (brand_difference_answer, catalog_list_page, lineup_question, price_drivers_answer,
                                       price_peer_line, same_price_models, similar_models)

    compared = _named_chairs_compare_reply(message, data, domain=domain)
    if compared is not None:
        return compared
    if re.fullmatch(r"\W*(?:the\s+)?(?:osaki\s+)?high\s+point(?:\s+4d)?\W*", message, re.I):
        return _specs_reply("Highpointe", domain=domain, prefs=data)  # Written as two words, it wasn't read as a chair name.
    buttons = [QuickReply(label="Recommend a chair", payload="recommend"), QuickReply(label="Talk to a human", payload="human")]
    general = brand_difference_answer(message) or price_drivers_answer(message)
    if general:
        return SalesReply(reply=general, intent=INTENT_COMPARE, tools_used=["catalog.brand_overview"], quick_replies=buttons)
    lineup = lineup_question(message)
    if lineup:
        return _feature_list_reply(catalog_list_page(lineup))
    limits = {key: value for key, value in dict(data.get("recommend_prefs") or {}).items() if key != "budget_max_usd"}
    if product is not None:
        peers = same_price_models(message, product)
        if peers is not None:
            peers = [p for p in peers if not product_constraint_issues(p, limits)][:3]
            if not peers:
                return SalesReply(reply=(f"No other current chair is priced close to **{product.display_name}** ({_fmt_price(product.price_usd)}) "
                                         "and meets what you told me. Give me a price range and I'll look there."),
                                  intent=INTENT_COMPARE, tools_used=["catalog.same_price"], quick_replies=buttons,
                                  prefs_patch={"pending_primary": product.display_name})
            return SalesReply(
                reply=("The store doesn't rank its chairs, so I can't say one is better for everyone. These are priced closest to "
                       f"**{product.display_name}**, with the published differences:\n{price_peer_line(product)}  *(the one you asked about)*\n"
                       + "\n".join(price_peer_line(p) for p in peers) +
                       "\n\nType a name and I'll compare it in full, or tell me what matters most, such as heat, foot rollers or a weight limit."),
                intent=INTENT_COMPARE, tools_used=["catalog.same_price"], quick_replies=buttons,
                products=[p.as_public_dict() for p in peers], prefs_patch={"pending_primary": product.display_name})
        close = [p for p in similar_models(message, product) if not product_constraint_issues(p, limits)]
        if close:
            rows = "\n".join(f"- **{p.display_name}** — {_fmt_price(p.price_usd)}" for p in close)
            kind = " / ".join(x for x in (product.massage_mechanism, product.track_type) if x)
            return SalesReply(
                reply=(f"The closest current chairs to **{product.display_name}** ({_fmt_price(product.price_usd)}) with the same "
                       f"{kind} specs:\n{rows}\n\nWant me to compare one of these with it? Just type the name."),
                intent=INTENT_COMPARE, tools_used=["catalog.similar_models"], quick_replies=buttons,
                products=[p.as_public_dict() for p in close], prefs_patch={"pending_primary": product.display_name})
    if _in_recommend_wait(data) and not re.search(r"\b(?:which|what)\b|\bany\b[^.?!]{0,20}\bchairs?\b", message, re.I) and not (
            data.get("catalog_list_question") and re.search(r"\b(?:these|those)\s+(?:models|chairs)\b", message, re.I)):
        return None
    from sales_context import _pair_from_prefs

    if _pair_from_prefs(data) is not None and not re.search(r"\b(?:any|other|all|what)\b[^.?!]{0,25}\b(?:chairs?|models?)\b", message, re.I):
        return None  # Two chairs are on the table; "which one fits my door" is about them.
    if capacity_list_reply(message, data) is not None or narrow_catalog_reply(message, data) is not None:
        return None
    question = str(data.get("catalog_list_question") or "")
    if question and data.get("catalog_list_next") and _SHOW_MORE_RE.fullmatch(message or ""):
        return _more_of_list_reply(data)
    return _feature_list_reply(catalog_list_page(message, question))


_SHOW_MORE_RE = re.compile(
    r"\W*(?:(?:yes|ok|okay|sure)\W+)?(?:please\s+)?(?:can\s+(?:you|i)\s+)?(?:show|see|list|give)?\s*(?:me\s+)?"
    r"(?:(?:the\s+)?(?:\d+\s+)?more|(?:the\s+)?(?:rest|others?|other\s+(?:\d+|ones|chairs|models)|remaining(?:\s+\w+)?)|all(?:\s+of\s+them)?)"
    r"(?:\s+(?:chairs|models|please|of\s+them))*\W*", re.I)


def _feature_list_reply(page) -> Optional[SalesReply]:
    if page is None:
        return None
    buttons = [QuickReply(label="Recommend a chair", payload="recommend"), QuickReply(label="Talk to a human", payload="human")]
    if page.next_start:
        buttons.insert(0, QuickReply(label=f"Show {page.next_count} more", payload=f"list_more:{page.next_start}"))
    return SalesReply(reply=page.text, intent=INTENT_SPECS, tools_used=["catalog.feature_list"], quick_replies=buttons,
                      products=[p.as_public_dict() for p in page.shown],
                      prefs_patch={"catalog_list_question": page.question, "catalog_list_next": page.next_start})


def _more_of_list_reply(data: Optional[dict], start: Optional[int] = None) -> Optional[SalesReply]:
    """The next chairs of the list on screen, from the same conditions."""
    from sales_model_questions import catalog_list_page

    prefs = data or {}
    start = start or int(prefs.get("catalog_list_next") or 0)
    question = str(prefs.get("catalog_list_question") or "")
    return _feature_list_reply(catalog_list_page(question, start=start, resumed=True)) if question and start else None


def _catalog_gap_reply(message: str, data: dict, *, domain: str) -> Optional[SalesReply]:
    """A chair with published specs but no listing here, or a foot massager: never read as another chair or a height question."""
    from sales_catalog_gaps import asks_foot_massager, foot_massager_answer, unlisted_model, unlisted_model_answer
    from sales_model_questions import mentioned_models
    from sales_multi_question import multi_question_answer
    from sales_plain_questions import plain_answer
    from sales_published_answers import asks_for_manual
    from sales_storefronts import site_name
    from store_config import get_storefront_base_url

    if any(data.get(key) for key in _TRANSIENT_FLOW_KEYS if key != 'awaiting_pre_human_question'):
        return None  # A form or a "did you mean" is waiting for this answer.

    # The chairs this message names come before the one from earlier in the chat.
    # "Maestro" alone fits two chairs; it gets the same one as everywhere else in the chat.
    chosen = [m.product or (_resolve_focus_product(m.phrase, {}) if m.products else None) for m in mentioned_models(message)]
    named = list({p.handle: p for p in chosen if p is not None}.values())[:2]
    if not named and (focus := _resolve_focus_product(message, data)) is not None:
        named = [focus]

    def availability(product) -> str:
        snap = fetch_live_stock(product.handle, domain=domain)
        return stock_badge(snap) if snap is not None else "I couldn't check live stock just now; the product page shows it"

    several = multi_question_answer(message, named, domain=domain, availability=availability)
    if several is not None:
        return SalesReply(reply=several, intent=INTENT_PREPURCHASE_POLICY, tools_used=["support.multi_question"],
                          quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"), QuickReply(label="Talk to a human", payload="human")],
                          products=[p.as_public_dict() for p in named],
                          prefs_patch={"pending_primary": named[0].display_name} if len(named) == 1 else {})
    if classify(message).label in HANDOFF_INTENTS - {'eta_shipping'} or detect_policy_topic(message) is not None:
        return None
    # A bare model name can answer "which chair?" of a repair, an order, a manual or a comparison.
    if asks_for_manual(message) or plain_answer(message) is not None or any(data.get(key) for key in (
            'technical_support_topic', 'sales_support_topic', 'awaiting_manual_model', 'awaiting_compare_pick')):
        return None
    buttons = [QuickReply(label="Recommend a chair", payload="recommend"), QuickReply(label="Talk to a human", payload="human")]
    if asks_foot_massager(message, answering_focus=_in_recommend_wait(data)):
        return SalesReply(
            reply=foot_massager_answer(message, base_url=get_storefront_base_url(domain).rstrip("/"),
                                       stock=lambda items: fetch_stock_many(items, domain=domain, fetcher=fetch_live_stock)),
            intent=INTENT_STOCK, tools_used=["catalog.foot_massager"], quick_replies=buttons, prefs_patch={"awaiting_recommend": False})
    spec = unlisted_model(message)
    if spec is None:
        return None
    return SalesReply(reply=unlisted_model_answer(message, spec, site=site_name(domain), door_in=_parse_doorway_inches_message(message)),
                      intent=INTENT_SPECS, tools_used=["catalog.unlisted_model"], quick_replies=buttons)


def _answer_specific_shopper_request(message: str, prefs: Optional[dict], *, domain: str) -> Optional[SalesReply]:
    """Let explicit questions outrank older context and generic spec templates."""
    from sales_answer_first import (replacement_parts_answer, requests_stock, vivant_settings_answer,
                                    wants_higher_capacity_yoga_alternative)
    from sales_policy import TOPIC_LEASE, TOPIC_TECHNICAL_SERVICE, local_dealer_requested
    from sales_verified_model_specs import verified_model_answer
    from store_config import normalize_storefront_domain

    data = prefs or {}
    intent = classify(message)
    if intent.label in HANDOFF_INTENTS - {'eta_shipping', 'warranty_redirect', 'parts_technician', 'discount'}:
        return None
    if intent.label not in HANDOFF_INTENTS:
        cover = (_cover_accessory_reply(message, data, domain=domain) or _cart_color_report_reply(message, data)
                 or _condition_feature_reply(message, data))
        if cover is not None:
            return cover
    parts = replacement_parts_answer(message, continuing_parts=data.get('technical_support_topic') == 'parts_technician')
    if parts is not None:
        offer = _warranty_submit_offer_reply('parts_technician', prior=parts)
        offer.tools_used = ['support.replacement_parts', 'warranty.submit_offer']
        return offer
    product = _resolve_focus_product(message, data)
    guide = vivant_settings_answer(message, focused_handle=product.handle if product else '')
    if guide is not None and (product is None or product.handle == 'osaki-pro-vivant-5d'):
        return SalesReply(reply=guide, intent=INTENT_SPECS, tools_used=['support.model_guide'],
                          prefs_patch={'pending_primary': 'osaki-pro-vivant-5d'},
                          quick_replies=[QuickReply(label='Talk to a human', payload='human')])
    published = _published_data_reply(message, data, product)
    if published is not None:
        return published
    if intent.label not in HANDOFF_INTENTS:
        from sales_plain_questions import asks_help_choosing, plain_answer, wants_to_buy_this

        plain = plain_answer(message, product)
        if plain is not None:
            tool, text = plain
            return SalesReply(reply=text, intent=INTENT_SPECS if tool.startswith("catalog.") else INTENT_PREPURCHASE_POLICY,
                              tools_used=[tool], prefs_patch={"pending_primary": product.display_name} if product is not None else {},
                              quick_replies=[QuickReply(label="Recommend a chair", payload="recommend"),
                                             QuickReply(label="Talk to a human", payload="human")])
        if product is not None and wants_to_buy_this(message):
            url = product_page_url(domain, product.handle)
            if url:
                return _open_product_reply(url, {**data, "pending_primary": product.display_name})
        if asks_help_choosing(message) and not _in_recommend_wait(data):
            return _payload_reply("recommend", message, domain=domain, prefs=data)

    topic = detect_policy_topic(message)
    if topic == TOPIC_LEASE or (topic == TOPIC_TECHNICAL_SERVICE and intent.label != INTENT_WARRANTY_REDIRECT) or (topic == TOPIC_SHOWROOM and local_dealer_requested(message)):
        return _prepurchase_policy_reply(message, domain=domain, topic=topic)

    if intent.label in HANDOFF_INTENTS - {'eta_shipping'}:
        return None
    if product is not None and requests_stock(message):
        return _stock_reply(message, domain=domain, prefs=data)

    if wants_higher_capacity_yoga_alternative(message):
        # The official Duke XL listing verifies the higher capacity; this is a
        # model to compare, not a fit claim without the buyer's requirements.
        duke = product_by_handle('osaki-duke-xl-4d')
        duke = duke if duke is not None and duke.listed else None
        constraints = dict(data.get('recommend_prefs') or {})
        hard_no_stretch = bool(re.search(r"\b(?:no\s+stretch\w*\s+(?:at all|whatsoever)|must\s+not\s+stretch|no\s+stretching\s+(?:program|function|feature))\b", message, re.I))
        eligible = duke is not None and not hard_no_stretch and not product_constraint_issues(duke, constraints)
        text = "The **Yoga Flex** is designed around stretching, so I wouldn't suggest the same chair for this request. "
        if eligible:
            text += (f"One higher-capacity chair to compare is the [**Osaki Duke XL 4D**]({product_page_url(domain, duke.handle)}). "
                     "Osaki lists a **400 lb maximum user weight** and highlights 4D massage and calf massage. "
                     "This is not a guarantee of fit or a claim that it has no stretch programs. ")
        text += "What user weight and height must it accommodate? I can narrow the options to that fit."
        return SalesReply(reply=text, intent=INTENT_RECOMMEND, tools_used=['catalog.capacity_alternative'],
                          quick_replies=[QuickReply(label='Talk to a human', payload='human')])

    catalog = _catalog_question_reply(message, data, product, domain=domain)
    if catalog is not None:
        return catalog

    if product is not None and not _named_compare_pair(message):
        from sales_model_questions import published_detail_answer

        verified = verified_model_answer(product, message)
        answer = verified or published_detail_answer(message, product)
        if answer:
            return SalesReply(reply=answer, intent=INTENT_SPECS,
                              tools_used=['catalog.resolve_product', 'catalog.verified_model_specs'],
                              prefs_patch={'pending_primary': product.display_name},
                              products=[] if verified else [product.as_public_dict()],
                              quick_replies=[QuickReply(label='Talk to a human', payload='human')])
    return None


def _owner_warranty_reply(message: str, prefs: Optional[dict], intent: Optional[SalesIntent] = None) -> SalesReply:
    from sales_followups import (
        WARRANTY_EMAIL,
        WARRANTY_PHONE,
        WARRANTY_PORTAL,
        _CONTACT_OR_STATUS,
        owner_case_patch,
    )

    data = prefs or {}
    patch = owner_case_patch(message, data)
    case = patch.get('owner_service_case') or {}
    model = case.get('model')
    issue = f" ({case['issue']})" if case.get('issue') else ''
    intent_label = (intent.label if intent else INTENT_WARRANTY_REDIRECT)

    # Explicit "what number / who do I call" → self-serve contacts (no silent ticket).
    if _CONTACT_OR_STATUS.search(message or ""):
        if model:
            body = (
                f"For **{model}**{issue}, contact **Warranty** at **{WARRANTY_PHONE}** or **{WARRANTY_EMAIL}**. "
                f"You can also submit a service request at {WARRANTY_PORTAL}. Have your order number or proof of "
                "purchase available if you have it. This is a referral: I haven't submitted a service ticket, "
                "booked a callback, or approved a repair or replacement."
            )
        else:
            body = warranty_self_serve_contact_message()
        reply = SalesReply(
            reply=body,
            intent=intent_label,
            handoff=True,
            handoff_reason=intent_label,
            tools_used=['routing.warranty', 'conversation.owner_service_case'],
            quick_replies=[
                QuickReply(label="Yes — submit to Warranty", payload="warranty_submit:yes"),
                QuickReply(label="Back to menu", payload="menu"),
            ],
            prefs_patch={
                "awaiting_warranty_submit_consent": False,
                "awaiting_warranty_submit_email": False,
                "technical_support_topic": intent_label,
            },
            flow_stage="warranty",
        )
    else:
        prior = f"Noted: **{model}**{issue}." if model else ""
        reply = _warranty_submit_offer_reply(intent_label, prior=prior)
        reply.tools_used = ['routing.warranty', 'conversation.owner_service_case']

    if model and model != (data.get('owner_service_case') or {}).get('model'):
        patch['owner_case_acknowledged'] = False
    reply.prefs_patch = {**(reply.prefs_patch or {}), **patch}
    return reply


def _respond_turn(
    message: str,
    *,
    payload: Optional[str] = None,
    domain: str = "osakiusa.com",
    prefs: Optional[dict] = None,
    before_handoff: bool = False,
) -> SalesReply:
    """Return a SalesReply for one customer message (+ optional button payload).

    ``payload`` is the ``QuickReply.payload`` value emitted by a previous
    turn. When set, it overrides intent classification so button taps behave
    predictably — critical for hitting 100% satisfaction on menu paths.

    ``prefs`` is ``sales_sessions.collected_data`` (recommend answers accumulate
    across turns via ``prefs_patch`` on the reply).

    ``before_handoff`` replays a stored question so we can answer it fully
    without treating "talk to a human" as the question.
    """
    # Order support and delivery evidence must not be mistaken for a form
    # answer, a recommendation, or a technical fault inferred from ownership.
    if not payload and not before_handoff:
        from sales_followups import (ambiguous_owner_cost_reply, dual_task_reply, is_owner_repair_followup,
                                     prospective_repair_question)
        from sales_order_support import maybe_sales_support_reply

        dual = dual_task_reply(message, prefs or {})
        if dual is not None:
            return _remember_question(_finalize_flow_stage(dual), message, payload)

        support = maybe_sales_support_reply(message, prefs, domain=domain)
        if support is not None:
            return _finalize_flow_stage(support)

        if prospective_repair_question(message):
            from sales_policy import TOPIC_TECHNICAL_SERVICE

            policy = detect_policy_topic(message) or TOPIC_TECHNICAL_SERVICE
            return _remember_question(_finalize_flow_stage(
                _prepurchase_policy_reply(message, domain=domain, topic=policy)), message, payload)

        if is_owner_repair_followup(message, prefs or {}):
            return _remember_question(_finalize_flow_stage(
                _owner_warranty_reply(message, prefs)), message, payload)

        clarification = ambiguous_owner_cost_reply(message, prefs or {})
        if clarification is not None:
            return _remember_question(_finalize_flow_stage(clarification), message, payload)

    if not payload and message.strip():
        gap = _catalog_gap_reply(message, prefs or {}, domain=domain)
        if gap is not None:
            if not before_handoff and (prefs or {}).get('awaiting_pre_human_question'):
                gap = _attach_human_footer(gap)
            return _remember_question(_finalize_flow_stage(gap), message, payload)
        early_confirm = _model_confirm_needed(
            message,
            prefs,
            intent_label=classify(message or "").label,
        )
        if early_confirm is not None:
            return _remember_question(_finalize_flow_stage(early_confirm), message, payload)
        pending_attr = str((prefs or {}).get("pending_attribute_question") or "")
        named_for_attr = _guess_model_from_text(message) if pending_attr and len(message.split()) <= 6 else None
        if named_for_attr is not None:
            answer = _specs_reply(f"{pending_attr} {named_for_attr.display_name}", domain=domain, prefs=prefs)
            answer.prefs_patch = {**(answer.prefs_patch or {}), "pending_attribute_question": ""}
            answer.tools_used = [*(answer.tools_used or []), "context.pending_answer"]
            asked_heights = saved_heights(extract_constraints(pending_attr))
            if asked_heights and re.search(r"\b(?:fit|tall|height|short|work|use|good)\b", pending_attr, re.I):
                # Answer every height the customer asked about before the model was named.
                answer.reply = " ".join(height_guidance(value, named_for_attr)
                                        for value in asked_heights.values()) + "\n\n" + answer.reply
                if outside_published_range(asked_heights.values()):
                    answer.tools_used.append("catalog.height_outside_range")
            return _remember_question(_finalize_flow_stage(answer), message, payload)
        if not before_handoff:
            from sales_context import _pair_from_prefs
            from sales_turn_context import ask_which_model_reply, unknown_referent_question

            has_focus = (_guess_model_from_text(message) is not None
                         or _focus_product_from_prefs(prefs) is not None
                         or _pair_from_prefs(prefs or {}) is not None)
            if (unknown_referent_question(message, has_focus=has_focus)
                    and classify(message).label not in HANDOFF_INTENTS
                    and detect_policy_topic(message) not in {"returns", "white_glove", "showroom", "shipping", "trade_in", "warranty_terms"}):
                return _remember_question(_finalize_flow_stage(ask_which_model_reply(message)), message, payload)
        specific = _answer_specific_shopper_request(message, prefs, domain=domain)
        if specific is not None:
            if not before_handoff and (prefs or {}).get('awaiting_pre_human_question'):
                if specific.handoff:
                    specific.prefs_patch = {**(specific.prefs_patch or {}), 'awaiting_pre_human_question': False}
                else:
                    specific = _attach_human_footer(specific)
            return _remember_question(_finalize_flow_stage(specific), message, payload)

    if not payload and not before_handoff:
        previous_policy = policy_followup_topic(message, (prefs or {}).get("last_policy_topic"))
        early_intent = classify(message or "")
        if previous_policy and early_intent.label not in HANDOFF_INTENTS - {'eta_shipping'}:
            return _remember_question(_finalize_flow_stage(
                _prepurchase_policy_reply(message, domain=domain, topic=previous_policy)), message, payload)

    # Low-confidence model guess — confirm before answering price/specs/stock.
    if (prefs or {}).get("awaiting_model_confirm") and not payload:
        pending_handle = str((prefs or {}).get("pending_model_confirm_handle") or "").strip()
        pending_product = product_by_handle(pending_handle) if pending_handle else None
        raw_confirm = (message or "").strip()
        if pending_product is not None and _YES_MODEL_CONFIRM_RE.match(raw_confirm):
            return _finalize_flow_stage(
                _resume_after_model_confirm(prefs, domain=domain, product=pending_product)
            )
        if _NO_MODEL_CONFIRM_RE.match(raw_confirm):
            cleared = _clear_model_confirm_prefs(prefs)
            cleared["pending_primary"] = ""
            return _finalize_flow_stage(
                SalesReply(
                    reply=(
                        "No problem — which model did you mean? "
                        "Type the exact name (for example *Osaki OS-Pro Soho II*)."
                    ),
                    intent=INTENT_UNCLEAR,
                    quick_replies=_menu_quick_replies(),
                    prefs_patch=cleared,
                )
            )
        # A new model name replaces the pending guess.
        replacement = _guess_model_match(raw_confirm)
        if replacement is not None and replacement.confidence == "high":
            return _finalize_flow_stage(
                _resume_after_model_confirm(
                    prefs, domain=domain, product=replacement.product, named_in=raw_confirm
                )
            )
        if replacement is not None and replacement.confidence == "low":
            return _finalize_flow_stage(
                _ask_model_confirm(
                    replacement.product,
                    str((prefs or {}).get("pending_model_confirm_question") or raw_confirm),
                    intent_label=str(
                        (prefs or {}).get("pending_model_confirm_intent") or INTENT_SPECS
                    ),
                )
            )
        cleared = _clear_model_confirm_prefs(prefs)
        cleared["pending_primary"] = ""
        return _finalize_flow_stage(
            SalesReply(
                reply=(
                    "I still need the exact model name before I answer. "
                    "Type it the way it appears on the product page."
                ),
                intent=INTENT_UNCLEAR,
                quick_replies=_menu_quick_replies(),
                prefs_patch=cleared,
            )
        )

    # Awaiting email after "Email me this pick" — capture before other intents.
    if (prefs or {}).get("awaiting_email_for_pick"):
        email = extract_email(message or "")
        if email:
            return _finalize_flow_stage(_capture_pick_lead(email, prefs, domain=domain))

    if (prefs or {}).get("awaiting_warranty_submit_email"):
        topic = str((prefs or {}).get("technical_support_topic") or INTENT_WARRANTY_REDIRECT)
        email = extract_email(message or "")
        if email:
            return _finalize_flow_stage(_warranty_submit_capture_reply(email, prefs))
        if re.search(r"^\s*(no|nope|nah)\b", message or "", re.I) or (payload or "") == "warranty_submit:no":
            return _finalize_flow_stage(_warranty_submit_decline_reply(topic))
        return _finalize_flow_stage(_warranty_submit_ask_email_reply(topic))

    if (prefs or {}).get("awaiting_warranty_submit_consent"):
        topic = str((prefs or {}).get("technical_support_topic") or INTENT_WARRANTY_REDIRECT)
        raw_consent = (message or "").strip().lower()
        payload_consent = (payload or "").strip().lower()
        if (
            payload_consent in {"warranty_submit:yes", "warranty_submit:y", "warranty_submit:submit"}
            or re.search(r"^\s*(yes|yeah|yep|y|sure|please|ok|okay|submit)\b", raw_consent)
        ):
            email = extract_email(message or "")
            if email:
                return _finalize_flow_stage(_warranty_submit_capture_reply(email, prefs))
            return _finalize_flow_stage(_warranty_submit_ask_email_reply(topic))
        if (
            payload_consent in {"warranty_submit:no", "warranty_submit:n", "warranty_submit:decline"}
            or re.search(r"^\s*(no|nope|nah|no thanks|i'?ll contact)\b", raw_consent)
        ):
            return _finalize_flow_stage(_warranty_submit_decline_reply(topic))
        return _finalize_flow_stage(_warranty_submit_offer_reply(topic))

    if (prefs or {}).get("awaiting_showroom_email"):
        email = extract_email(message or "")
        if email:
            return _finalize_flow_stage(
                _capture_showroom_visit(email, prefs, domain=domain)
            )

    if (
        (prefs or {}).get("awaiting_showroom_window")
        and not (payload or "").strip()
        and (message or "").strip()
    ):
        email = extract_email(message or "")
        window = (message or "").strip()[:200]
        patched = dict(prefs or {})
        patched["pending_showroom_window"] = window
        if email:
            return _finalize_flow_stage(
                _capture_showroom_visit(email, patched, domain=domain)
            )
        return _finalize_flow_stage(
            _showroom_ask_email_reply(patched, window=window)
        )

    # They asked for a person, then typed the real question.
    if (
        not before_handoff
        and (prefs or {}).get("awaiting_pre_human_question")
        and (message or "").strip()
        and (payload or "") not in {"human", "human:confirm"}
    ):
        intent = classify(message or "")
        if intent.label == INTENT_HUMAN:
            return _finalize_flow_stage(_handoff_reply(intent))
        if intent.label in HANDOFF_INTENTS and intent.label != INTENT_DISCOUNT:
            return _finalize_flow_stage(_handoff_reply(intent, message=message or ""))
        if intent.label == INTENT_DISCOUNT:
            return _finalize_flow_stage(
                _attach_human_footer(
                    _discount_facts_reply(message, prefs, domain=domain)
                )
            )
        inner = respond(
            message,
            domain=domain,
            prefs=_prefs_for_inner(prefs),
            before_handoff=True,
        )
        return _finalize_flow_stage(_attach_human_footer(inner))

    if not payload:
        compare_digit = _compare_digit_reply(message, prefs, domain=domain)
        if compare_digit is not None:
            return _remember_question(
                _finalize_flow_stage(compare_digit), message, payload
            )

    if (
        not payload
        and (prefs or {}).get("awaiting_compare_pick")
        and (message or "").strip()
    ):
        if split_compare_terms(message or ""):
            return _remember_question(
                _finalize_flow_stage(
                    _compare_reply(message, prefs=prefs, domain=domain)
                ),
                message,
                payload,
            )
        looked = lookup_shop_models(message or "")
        if looked.unique is not None:
            return _remember_question(
                _finalize_flow_stage(
                    _apply_compare_pick(
                        looked.unique.handle, prefs, domain=domain
                    )
                ),
                message,
                payload,
            )
        if len(looked.matches) > 1:
            slot = str((prefs or {}).get("awaiting_compare_pick") or "left")
            return _remember_question(
                _finalize_flow_stage(
                    _ask_compare_which(
                        slot,
                        looked.query or (message or "").strip(),
                        list(looked.matches),
                        prefs=prefs,
                        left_q=str((prefs or {}).get("pending_compare_left_query") or ""),
                        right_q=str((prefs or {}).get("pending_compare_right_query") or ""),
                        left_handle=str((prefs or {}).get("pending_compare_left") or ""),
                        right_handle=str((prefs or {}).get("pending_compare_right") or ""),
                    )
                ),
                message,
                payload,
            )

    # After a tier list, bare "1"/"2"/"3" opens that chair (chat + Tidio).
    if not payload:
        tier_reply = _tier_digit_reply(message, prefs)
        if tier_reply is not None:
            return _finalize_flow_stage(tier_reply)

    if payload:
        forced = _payload_reply(payload, message, domain=domain, prefs=prefs)
        if forced is not None:
            return _remember_question(
                _finalize_flow_stage(forced), message, payload
            )

    if not payload:
        direct = _direct_shopper_reply(message or "") or _company_contact_reply(message or "", domain=domain)
        if direct is not None:
            return _remember_question(_finalize_flow_stage(direct), message, payload)

    intent = classify(message or "")

    # Regexes miss unusual phrasing, which showed up in production as a 27%
    # `unclear` rate. Re-route those turns before falling back to the menu.
    if intent.label == INTENT_UNCLEAR:
        recovered = resolve_unclear(message or "")
        if recovered is not None:
            intent = recovered
    elif intent.label == INTENT_RECOMMEND:
        revised = revise_recommend(intent, message or "")
        if revised is not None:
            intent = revised

    if (
        not payload
        and intent.label in {INTENT_UNCLEAR, INTENT_PRICE}
        and seen_price_mention(message or "")
        and (_guess_model_from_text(message or "") is not None or str((prefs or {}).get("pending_primary") or "").strip())
    ):
        intent = SalesIntent(label=INTENT_DISCOUNT, confidence="high", handoff=True, matched_terms=("seen price",))

    if not payload and intent.label in {INTENT_SPECS, INTENT_UNCLEAR} and _named_compare_pair(message or ""):
        return _remember_question(
            _finalize_flow_stage(_compare_reply(message or "", prefs=prefs, domain=domain)),
            message,
            payload,
        )

    if not before_handoff and intent.label == INTENT_HUMAN:
        reply = _handoff_reply(intent)
        if not _BARE_HUMAN_REQUEST_RE.match((message or '').strip()):
            if reply.prefs_patch is None:
                reply.prefs_patch = {}
            reply.prefs_patch['last_shopper_question'] = (message or '').strip()[:500]
        return _finalize_flow_stage(reply)

    if not payload and intent.label == INTENT_DISCOUNT:
        from sales_context import relative_price_followup
        relative = relative_price_followup(message, prefs, domain=domain)
        if relative is not None:
            return _remember_question(_finalize_flow_stage(relative), message, payload)

    if _wants_cheaper_from_picks(message or "", prefs):
        cheaper = _pending_tier_follow_reply(
            "the first one", INTENT_RECOMMEND, prefs, domain=domain
        )
        if cheaper is None:
            cheaper = _tier_followup_reply(0, prefs, domain=domain)
        if cheaper is not None:
            return _remember_question(
                _finalize_flow_stage(cheaper), message, payload
            )

    if not before_handoff and intent.label == INTENT_DISCOUNT:
        return _remember_question(
            _finalize_flow_stage(
                _complete_then_offer_human(
                    prefs=prefs, domain=domain, reason="discount", message=message
                )
            ),
            message,
            payload,
        )

    if not payload and intent.label not in HANDOFF_INTENTS:
        from sales_followups import followup_reply
        followup = followup_reply(message, prefs, domain=domain)
        if followup is not None:
            return _remember_question(_finalize_flow_stage(followup), message, payload)

    if intent.label in HANDOFF_INTENTS:
        reply = (_owner_warranty_reply(message, prefs, intent) if intent.label == INTENT_WARRANTY_REDIRECT
                 else _handoff_reply(intent, message=message or ""))
        return _finalize_flow_stage(reply)

    if not payload and (prefs or {}).get('recommend_prefs') and not _guess_model_from_text(message) and re.search(
        r"\b(?:use|apply|keep)\b.{0,45}\b(?:dimensions|measurements|limits|requirements)\b.{0,35}\b(?:gave|shared|supplied|already|told)\b|"
        r"\b(?:try|find|show)\b.{0,20}\banother\s+option\b.{0,60}\b(?:fit|match|verified)\b|"
        r"\bwhat\s+else\b.{0,30}\b(?:fits?|matches|works?)\b|\b(?:other|more)\s+(?:options|chairs|models)\b.{0,30}\b(?:fit|match)\b", message or '', re.I,
    ):
        return _remember_question(_finalize_flow_stage(_recommend_reply(message, domain=domain, prefs=prefs)), message, payload)

    topical_policy = policy_followup_topic(message, (prefs or {}).get("last_policy_topic")) if not payload else None
    if topical_policy:
        return _remember_question(_finalize_flow_stage(
            _prepurchase_policy_reply(message, domain=domain, topic=topical_policy)), message, payload)

    if not payload:
        from sales_context import reply_for_context
        contextual = reply_for_context(message, prefs, domain=domain)
        if contextual is not None:
            return _remember_question(_finalize_flow_stage(contextual), message, payload)

    waiting = _in_recommend_wait(prefs)

    from sales_intent import _ELECTRICAL_POWER_RE  # noqa: WPS433

    if _ELECTRICAL_POWER_RE.search(message or ""):
        result = _prepurchase_policy_reply(message, domain=domain, topic="limits")
        if waiting:
            result = _resume_recommend_after_side(result, prefs, domain=domain)
        return _remember_question(_finalize_flow_stage(result), message, payload)

    if intent.label == INTENT_INTENSITY and re.search(r"\?|\b(?:can|does|how|what|which|adjust|settings?)\b", message or '', re.I):
        return _remember_question(_finalize_flow_stage(_intensity_reply(message, prefs)), message, payload)

    constraints = extract_constraints(message or '')
    if constraints and ((prefs or {}).get('recommend_prefs') or waiting) and (
        intent.label in {INTENT_RECOMMEND, INTENT_INTENSITY, INTENT_UNCLEAR}
        or re.search(r"\b(?:actually|correction|instead|my budget|budget is|budget now)\b", message or '', re.I)
    ):
        return _remember_question(_finalize_flow_stage(_recommend_reply(message, domain=domain, prefs=prefs)), message, payload)

    if intent.label == INTENT_PREPURCHASE_POLICY:
        result = _prepurchase_policy_reply(message, domain=domain)
        if waiting:
            result = _resume_recommend_after_side(result, prefs, domain=domain)
        return _remember_question(
            _finalize_flow_stage(result), message, payload
        )

    if intent.label == INTENT_GREETING:
        if 'positive_feedback' in intent.matched_terms:
            return _finalize_flow_stage(SalesReply(reply="Thank you for sharing! I'm glad you're enjoying your chair. If you have a question about it, I'm here to help.", intent=INTENT_GREETING, quick_replies=[QuickReply(label="Back to menu", payload="menu")]))
        return _finalize_flow_stage(_greeting_reply(prefs))

    if _EMAIL_PICK_RE.search(message or ""):
        if (prefs or {}).get("pending_primary"):
            result = _ask_email_for_pick(prefs)
        else:
            named_pick = _guess_model_from_text(message or "")
            if named_pick is not None:
                _extra, _quick, patch = _product_closeout(named_pick, domain=domain)
                merged = dict(prefs or {})
                merged.update(patch)
                result = _ask_email_for_pick(merged)
            else:
                result = SalesReply(
                    reply=(
                        "I can email a chair to you once we know which one. "
                        "Name a model, or tap **Recommend a chair** first, then "
                        "**Email me this pick**."
                    ),
                    intent=INTENT_RECOMMEND,
                    quick_replies=[
                        QuickReply(label="Recommend a chair", payload="recommend"),
                        QuickReply(label="Talk to a human", payload="human"),
                    ],
                    tools_used=["cta.email_pick"],
                )
        return _remember_question(
            _finalize_flow_stage(result), message, payload
        )

    if intent.label == INTENT_ORDER_STATUS:
        return _finalize_flow_stage(_order_status_reply(message))

    pending_tier = _pending_tier_follow_reply(
        message or "", intent.label, prefs, domain=domain
    )
    if pending_tier is not None:
        return _remember_question(
            _finalize_flow_stage(pending_tier), message, payload
        )

    if intent.label == INTENT_UNCLEAR:
        pronoun_pick = _pronoun_follow_reply(message or "", prefs, domain=domain)
        if pronoun_pick is not None:
            return _remember_question(
                _finalize_flow_stage(pronoun_pick), message, payload
            )

    color_ask = looks_like_color_question(message or "")
    door_in = _parse_doorway_inches_message(message or "")
    named = _guess_model_from_text(message or "")
    hints = parse_recommendation_hints(message or "")

    confirm_gate = _model_confirm_needed(
        message or "",
        prefs,
        intent_label=(
            INTENT_STOCK if color_ask else intent.label
        ),
    )
    if confirm_gate is not None:
        return _remember_question(_finalize_flow_stage(confirm_gate), message, payload)

    if color_ask and not (intent.label == INTENT_RECOMMEND and hints.height_in):
        if named is not None or waiting or intent.label in {
            INTENT_UNCLEAR,
            INTENT_STOCK,
            INTENT_SPECS,
        }:
            result = _color_reply(message, domain=domain, prefs=prefs)
            if waiting:
                result = _resume_recommend_after_side(result, prefs, domain=domain)
            return _remember_question(
                _finalize_flow_stage(result), message, payload
            )

    if door_in is not None and named is not None:
        result = _doorway_fit_reply(message, prefs=prefs, domain=domain)
        if waiting:
            result = _resume_recommend_after_side(result, prefs, domain=domain)
        return _remember_question(
            _finalize_flow_stage(result), message, payload
        )

    if waiting and door_in is not None:
        return _remember_question(
            _finalize_flow_stage(
                _recommend_reply(message, domain=domain, prefs=prefs)
            ),
            message,
            payload,
        )

    if (
        door_in is not None
        and named is None
        and re.search(r"\bdoor(?:way)?s?\b", message or "", re.I)
        and intent.label in {INTENT_UNCLEAR, INTENT_RECOMMEND, INTENT_SPECS}
    ):
        return _remember_question(
            _finalize_flow_stage(
                _doorway_fit_reply(message, prefs=prefs, domain=domain)
            ),
            message,
            payload,
        )

    if waiting and intent.label in {INTENT_UNCLEAR, INTENT_INTENSITY}:
        return _remember_question(
            _finalize_flow_stage(
                _recommend_reply(message or "recommend", domain=domain, prefs=prefs)
            ),
            message,
            payload,
        )

    if waiting and intent.label in {INTENT_PRICE, INTENT_STOCK, INTENT_SPECS}:
        if intent.label == INTENT_PRICE:
            inner = _price_reply(message, domain=domain, prefs=prefs)
        elif intent.label == INTENT_STOCK:
            inner = _stock_reply(message, domain=domain, prefs=prefs)
        else:
            inner = _specs_reply(message, domain=domain, prefs=prefs)
        return _remember_question(
            _finalize_flow_stage(
                _resume_recommend_after_side(inner, prefs, domain=domain)
            ),
            message,
            payload,
        )

    if intent.label == INTENT_PRICE:
        return _remember_question(
            _finalize_flow_stage(_price_reply(message, domain=domain, prefs=prefs)),
            message,
            payload,
        )
    if intent.label == INTENT_STOCK:
        return _remember_question(
            _finalize_flow_stage(_stock_reply(message, domain=domain, prefs=prefs)),
            message,
            payload,
        )
    if looks_like_compare_pair(message or ""):
        return _remember_question(
            _finalize_flow_stage(
                _compare_reply(message, prefs=prefs, domain=domain)
            ),
            message,
            payload,
        )
    if intent.label == INTENT_SPECS:
        return _remember_question(
            _finalize_flow_stage(_specs_reply(message, domain=domain, prefs=prefs)),
            message,
            payload,
        )

    if intent.label == INTENT_RECOMMEND:
        pair_handles = (prefs or {}).get("pending_compare_pair") or []
        if (prefs or {}).get("awaiting_compare_recommend") or (
            isinstance(pair_handles, list)
            and len(pair_handles) >= 2
            and is_which_of_pair(message or "")
        ):
            return _remember_question(
                _finalize_flow_stage(
                    _compare_recommend_reply(
                        message, prefs=prefs, domain=domain
                    )
                ),
                message,
                payload,
            )
        return _remember_question(
            _finalize_flow_stage(
                _recommend_reply(message, domain=domain, prefs=prefs)
            ),
            message,
            payload,
        )
    if intent.label == INTENT_COMPARE:
        return _remember_question(
            _finalize_flow_stage(
                _compare_reply(message, prefs=prefs, domain=domain)
            ),
            message,
            payload,
        )
    if intent.label == INTENT_INTENSITY:
        return _remember_question(
            _finalize_flow_stage(_intensity_reply(message, prefs)),
            message,
            payload,
        )

    return _remember_question(
        _finalize_flow_stage(_unclear_reply(prefs, message=message or "")), message, payload
    )


_TRANSIENT_FLOW_KEYS = (
    'awaiting_showroom_window', 'awaiting_showroom_email',
    'awaiting_email_for_pick', 'awaiting_pre_human_question',
    'awaiting_model_confirm',
    'awaiting_warranty_submit_consent', 'awaiting_warranty_submit_email',
)


def _retain_shopper_constraints(message: str, data: dict, intent: Optional[SalesIntent]) -> dict:
    """Keep explicit fit answers even when the turn routes to policy or a person."""
    from sales_catalog_gaps import asks_foot_massager

    if asks_foot_massager(message, answering_focus=_in_recommend_wait(data)):
        return {}  # A foot massager is a product here, not "feet" as the focus of a chair.
    previous = dict(data.get('recommend_prefs') or {})
    explicit = extract_constraints(message)
    combined = extract_constraints(message, previous)
    exact = {key: combined[key] for key in explicit if key in combined}
    label = intent.label if intent is not None else INTENT_UNCLEAR
    shopper = bool(re.search(r"\b(?:i(?:'m| am| weigh| have)|my|our|we|buyer|user|person|husband|wife|father|mother|dad|mom)\b", message, re.I))
    hints = parse_recommendation_hints(message)
    body_answer = bool(hints.focus_areas) and (
        label in {INTENT_RECOMMEND, INTENT_INTENSITY}
        or shopper and bool(re.search(r'\b(?:massage|relief|pain|focus|target|want|need|prefer)\b', message, re.I))
    )
    if not exact and not body_answer:
        return {}
    measured = any(key in exact for key in ('height_in', 'weight_lb', 'doorway_in'))
    buyer_budget = bool(re.search(r'\b(?:my|our)\s+(?:budget|maximum|max|spending\s+limit|price\s+limit)\b', message, re.I))
    if not (previous or label in {INTENT_RECOMMEND, INTENT_INTENSITY} or (shopper and measured) or buyer_budget):
        return {}
    # A product's advertised capacity or price is not a new limit for its buyer.
    if label in {INTENT_SPECS, INTENT_PRICE, INTENT_STOCK, INTENT_COMPARE} and not shopper:
        return {}
    budget_answer = re.search(r'\b(?:budget|under|below|at most|maximum|max|up to|no more than)\b', message, re.I) or re.fullmatch(r'\s*\$?\s*\d[\d,.]*\s*(?:k|dollars?|usd)?\s*', message, re.I)
    if not budget_answer:
        exact.pop('budget_max_usd', None)
    mechanism_answer = re.search(r'\b(?:require|need|want|prefer|must have|must be|only)\b.{0,35}\b[2345]\s*D\b', message, re.I) or re.fullmatch(r'\s*[2345]\s*D\s*', message, re.I)
    if not mechanism_answer and 'allowed_mechanisms' not in exact:
        exact.pop('mechanism', None)
    if not exact and not body_answer:
        return {}
    retained = {**previous, **exact}
    retained = merge_prefs_from_hints(
        retained,
        height_in=int(exact['height_in']) if exact.get('height_in') else None,
        weight_lb=float(exact['weight_lb']) if exact.get('weight_lb') else None,
        budget_usd=int(float(exact['budget_max_usd'])) if exact.get('budget_max_usd') else None,
        focus_areas=hints.focus_areas if body_answer else None,
        free_text=message if body_answer else '',
    )
    data['recommend_prefs'] = retained
    return {'recommend_prefs': retained} if retained != previous else {}


@answers_for_storefront
def respond(message: str, *, payload: Optional[str] = None,
            domain: str = 'osakiusa.com', prefs: Optional[dict] = None,
            before_handoff: bool = False) -> SalesReply:
    """Resolve task interruptions before collecting pending form answers."""
    from sales_language import (currency_scope_message, localize_reply, medical_scope_message,
                                names_care_condition, prepare_message)
    from sales_followups import (is_owner_repair_followup, owner_purchase_model_patch,
                                 owner_purchase_question, owner_task_clauses)
    from sales_turn_context import closing_reply, interview_note, is_closing

    data = dict(prefs or {})
    rec_before = dict(data.get('recommend_prefs') or {})
    original = (message or '').strip()
    from sales_safety import interrupt_sales_for_safety

    safety = interrupt_sales_for_safety(original, data)
    if safety is not None:
        return safety
    raw, language = prepare_message(original, data)
    data['conversation_language'] = language
    from sales_ai_answer import page_focus

    viewed = page_focus(raw, data) if raw and not payload else ''
    if viewed:
        data['pending_primary'] = viewed
    reset = {}
    task_switch = re.search(
        r"\b(?:return|refund|order|support)\b[^.!?;]{0,45}\b(?:finished|done|over|closed|resolved)\b"
        r"[^.!?;]{0,15}[.!?;]?\s*(?:and\s+)?(?:now|next|instead)\s+(.+)", raw, re.I,
    )
    if task_switch and re.search(r"\b(?:pick|choose|recommend|find|buy|shop)\b.{0,45}\b(?:chair|model)\b", task_switch.group(1), re.I):
        raw = task_switch.group(1)
        reset.update({'sales_support_topic': '', 'last_policy_topic': '', 'technical_support_topic': ''})
        data.update(reset)
    intent = classify(raw) if raw and not payload else None
    menu = (payload or '').lower() in {'menu', 'root', 'start', 'start_over'} or (not payload and bool(re.fullmatch(r'(?:back to )?menu|start over|cancel(?: that)?|never mind|nevermind', raw, re.I)))
    currency_caution = currency_scope_message(original, language) if original and not payload else None
    captured = {}
    focused_question = None
    if raw and not payload and not menu and not currency_caution:
        repair, shopping = owner_task_clauses(raw, data)
        if repair and shopping:
            # In a mixed turn, measurements on the existing chair must not
            # be applied as requirements for the new one.
            shopping_text = ' '.join(piece for piece in shopping if piece not in repair)
            if shopping_text:
                captured = _retain_shopper_constraints(shopping_text, data, classify(shopping_text))
        elif not is_owner_repair_followup(raw, data):
            focused_question = owner_purchase_question(raw, data)
            if focused_question:
                captured = _retain_shopper_constraints(raw, data, classify(focused_question))
            elif intent is not None and intent.label not in {INTENT_WARRANTY_REDIRECT, 'parts_technician'}:
                captured = _retain_shopper_constraints(raw, data, intent)
    waiting_form = any(data.get(key) for key in _TRANSIENT_FLOW_KEYS if key != 'awaiting_pre_human_question')
    # A showroom request must look like a day/time. A technical question,
    # cancellation or request for a person is never an appointment window.
    time_answer = bool(re.search(r'\b(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?|today|tomorrow|weekday|weekend|morning|afternoon|evening|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b|\b\d{1,2}[/-]\d{1,2}\b', raw, re.I))
    interrupts = intent is not None and intent.label != INTENT_UNCLEAR and (intent.label in HANDOFF_INTENTS or not extract_email(raw))
    if menu or (waiting_form and (interrupts or (data.get('awaiting_showroom_window') and raw and not time_answer))):
        reset: dict[str, object] = {key: False for key in _TRANSIENT_FLOW_KEYS}
        reset['pending_showroom_window'] = ''
        data.update(reset)
    clinical_caution = medical_scope_message(original, language) if original and not payload else None
    care_condition = bool(original and not payload and not clinical_caution and names_care_condition(original))
    if (care_condition and not waiting_form and not data.get('awaiting_recommend')
            and (intent is None or intent.label == INTENT_UNCLEAR)):
        # Only a diagnosis was given, so there is no product question to answer first.
        clinical_caution = medical_scope_message(original, language, force=True)
    elif care_condition and intent is not None and intent.label not in HANDOFF_INTENTS:
        health = {**dict(data.get('recommend_prefs') or {}), **dict(captured.get('recommend_prefs') or {}),
                  'health_caution': '1'}
        data['recommend_prefs'] = health
        captured = {**captured, 'recommend_prefs': health}
    if clinical_caution:
        data['medical_scope_pending'] = True
        if raw and not captured:
            # The caution answers this turn; the chair needs it also states are kept for the interview.
            captured = _retain_shopper_constraints(raw, data, SalesIntent(label=INTENT_RECOMMEND, confidence='low'))
        health = {**dict(data.get('recommend_prefs') or {}), **dict(captured.get('recommend_prefs') or {}),
                  'health_caution': '1'}
        data['recommend_prefs'] = health
        captured = {**captured, 'recommend_prefs': health}
    if menu:
        reset.update({'awaiting_recommend': False, **_clear_compare_state()})
        data.update(reset)
        if re.fullmatch(r'start over', raw, re.I) or (payload or '').lower() in {'start', 'start_over'}:
            result = _finalize_flow_stage(_resume_reset_reply())
        else:
            reset['visitor_resume_declined'] = True
            data.update(reset)
            result = _finalize_flow_stage(_greeting_reply(data))
    elif clinical_caution and (intent is None or intent.label not in HANDOFF_INTENTS):
        result = _finalize_flow_stage(SalesReply(
            reply=clinical_caution, intent=INTENT_PREPURCHASE_POLICY,
            tools_used=['policy.medical_scope'],
            quick_replies=[QuickReply(label='Recommend a chair', payload='recommend'), QuickReply(label='Talk to a human', payload='human')],
            prefs_patch={'medical_scope_pending': True, 'awaiting_recommend': False},
        ))
    elif currency_caution and (intent is None or intent.label not in HANDOFF_INTENTS):
        result = _finalize_flow_stage(SalesReply(
            reply=currency_caution, intent=INTENT_PREPURCHASE_POLICY,
            tools_used=['policy.currency_scope'],
            quick_replies=[QuickReply(label='Talk to a human', payload='human')],
        ))
    elif not payload and not before_handoff and not waiting_form and is_closing(raw):
        result = _finalize_flow_stage(closing_reply(raw))
    elif not before_handoff and re.search(r'\b(?:just answer|already (?:asked|told)|stop (?:asking|repeating)|not what i asked|you (?:are not|aren.t) listening)\b', raw, re.I):
        result = SalesReply(reply="I haven't resolved your question clearly. A sales specialist can help with the exact model or requirement; please use **Talk to a human** below.", intent=INTENT_HUMAN, handoff=True, handoff_reason='answer_unresolved', quick_replies=[QuickReply(label='Talk to a human', payload='human:confirm')], flow_stage='handoff')
        result = _finalize_flow_stage(result)
    else:
        result = _respond_turn(focused_question or raw, payload=payload, domain=domain, prefs=data, before_handoff=before_handoff)
    if raw and not payload and result.intent == INTENT_RECOMMEND and 'conversation.dual_task' not in result.tools_used:
        from sales_followups import new_purchase_note
        note = new_purchase_note(raw, data)
        if note:
            result.reply = note + "\n\n" + result.reply
            result.prefs_patch = {**(result.prefs_patch or {}), 'owner_case_acknowledged': True}
    owner_purchase_patch = owner_purchase_model_patch(focused_question or raw, data, result) if raw and not payload and not menu else {}
    patch = {**captured, **reset, **owner_purchase_patch, **(result.prefs_patch or {})}
    if viewed:
        patch.setdefault('pending_primary', viewed)
    if data.get('last_policy_topic') and result.intent not in {INTENT_PREPURCHASE_POLICY, INTENT_UNCLEAR}:
        patch['last_policy_topic'] = ''
    if data.get('pending_attribute_question') and 'pending_attribute_question' not in (result.prefs_patch or {}):
        patch['pending_attribute_question'] = ''
    if data.get('technical_support_topic') and result.intent not in {'warranty_redirect', 'parts_technician', INTENT_UNCLEAR}:
        patch['technical_support_topic'] = ''
    if data.get('sales_support_topic') and result.intent not in {'order_status', 'cancel_refund', 'order_change', INTENT_UNCLEAR}:
        # A later shopping/form task owns its own follow-ups. An earlier order
        # question must not consume the new task's contact email.
        patch['sales_support_topic'] = ''
    if clinical_caution:
        patch['medical_scope_pending'] = True
        if result.handoff and result.intent == INTENT_HUMAN:
            result.reply += '\n\n' + clinical_caution
    if captured and isinstance(patch.get('recommend_prefs'), dict):
        patch['recommend_prefs'] = {**captured['recommend_prefs'], **patch['recommend_prefs']}
    saved_rec = {**dict(data.get('recommend_prefs') or {}), **dict(patch.get('recommend_prefs') or {})}
    cap = str(saved_rec.get('budget_max_usd') or '')
    if result.intent == INTENT_RECOMMEND and result.products and cap.replace('.', '', 1).isdigit():
        tops = [float(top.replace(',', '')) for top in re.findall(r"\$[\d,]+–\$([\d,]+) depending on options", result.reply)]
        if any(top > float(cap) for top in tops):
            result.reply += (f"\n\n_The starting price fits your ${float(cap):,.0f} budget; "
                             "some options at checkout raise it above that._")
    health_note = ''
    if result.intent == INTENT_RECOMMEND and result.products and saved_rec.get('health_caution'):
        health_note = "_You mentioned a health condition, so please check with your clinician before using any massage chair."
        if saved_rec.get('intensity') in {None, '', 'Highly Adjustable'}:
            health_note += " These picks start from adjustable intensity rather than strong pressure."
        health_note += "_"
        result.reply += "\n\n" + health_note
    range_note = ''
    if result.intent == INTENT_RECOMMEND and result.products and outside_published_range(saved_heights(saved_rec).values()):
        range_note = height_note(saved_rec) or ''
    asked_before = str(data.get('last_ask_stage') or '')
    if result.flow_stage.startswith('ask_'):
        patch['last_ask_stage'] = result.flow_stage
    elif asked_before:
        patch['last_ask_stage'] = ''
    if (raw and not payload and not before_handoff and asked_before
            and result.flow_stage == asked_before and result.intent == INTENT_RECOMMEND):
        # The same prompt again: say what the answer filled, or that it did not fit.
        rec_after = {**rec_before, **(patch.get('recommend_prefs') or {})}
        # The saved limits were already confirmed once; the note replaces that line.
        prompt = re.sub(r"^Noted: \*\*[^\n]*\n\n", "", result.reply)
        result.reply = interview_note(asked_before[len('ask_'):], rec_before, rec_after) + "\n\n" + prompt
        result.tools_used = [*(result.tools_used or []), 'context.interview_repeat']
    if result.intent == INTENT_RECOMMEND and result.products:
        retained = dict(data.get('recommend_prefs') or {})
        retained.update(patch.get('recommend_prefs') or {})
        # Defense in depth for legacy/saved recommendation branches. Displayed
        # facts requested for a specific chair remain available through specs.
        if any(product_constraint_issues(resolve_product(card.get('model') or ''), retained, price_usd=card.get('price_usd')) for card in result.products):
            result = _finalize_flow_stage(_no_fit_recommend_reply(retained))
            patch.update(result.prefs_patch or {})
    if raw and not payload and not before_handoff:
        digest = hashlib.sha256(re.sub(r'\W+', '', original.lower()).encode()).hexdigest()
        count = min(3, int(data.get('quality_repeat_count') or 0) + 1) if data.get('quality_last_question_hash') == digest else 1
        unresolved = result.intent == INTENT_UNCLEAR or result.flow_stage.startswith('ask_')
        if count >= 2 and unresolved:
            result = _finalize_flow_stage(SalesReply(reply="I keep asking without resolving your question. A sales specialist should help with this requirement. Please use **Talk to a human** below.", intent=INTENT_HUMAN, handoff=True, handoff_reason='repeated_unresolved', quick_replies=[QuickReply(label='Talk to a human', payload='human:confirm')], flow_stage='handoff'))
            patch.update({'awaiting_recommend': False})
        patch.update({'quality_last_question_hash': digest, 'quality_repeat_count': count})
    patch['conversation_language'] = language
    if not before_handoff and _should_remember_question(raw, payload):
        patch['last_shopper_question'] = original[:500]
    elif original != raw and patch.get('last_shopper_question') == raw[:500]:
        # A translated bare handoff or contact answer is not a new buying
        # question. The router still stores the customer's original message.
        patch.pop('last_shopper_question', None)
    # "_" keys are per-turn evidence from the router and are never persisted.
    patch = {key: value for key, value in patch.items() if not key.startswith('_')}
    result.prefs_patch = patch or None
    if raw and not payload and not menu and not before_handoff and not clinical_caution and not currency_caution:
        from sales_ai_answer import answer_with_facts
        from sales_language import localize_labels

        # A model name that answers "which chair?" is read with the question it answers.
        pending_question = str(data.get('pending_attribute_question') or '')
        asked = (f"{pending_question} {original}" if pending_question and 'context.pending_answer' in result.tools_used
                 else original)
        written = answer_with_facts(asked, result, data, domain=domain, language=language)
        if written is not None:
            if health_note and not re.search(r"\b(?:clinician|doctor|physician)\b", written.reply, re.I):
                # A rewrite may shorten the picks, never the health caution.
                written.reply += "\n\n" + health_note
            if range_note and "design range" not in written.reply:
                written.reply += "\n\n" + range_note
            return localize_labels(written, language)
    return localize_reply(result, language, data)
