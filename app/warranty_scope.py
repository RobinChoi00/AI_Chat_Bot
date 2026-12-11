"""
Warranty-chat scope gate — setup, defect support, and verified delivery lookup.

The warranty embed is not a general product/sales assistant. Off-topic,
sales/pricing questions get a fixed refusal (sales phone ext. 2) without KB
lookup or LLM answers. Post-purchase tracking uses the verified lookup route.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

try:
    from config import SALES_PHONE, department_phone_directory
except ImportError:  # pragma: no cover — tests still have project root on path
    SALES_PHONE = "+1-888-848-2630 ext. 2"

    def department_phone_directory() -> str:
        return (
            f"**Sales (delivery & orders):** {SALES_PHONE}\n"
            "**Warranty (setup & defects):** +1-888-848-2630 ext. 3"
        )

_GREETING_RE = re.compile(
    r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|howdy|"
    r"thanks|thank\s+you|thx|bye|goodbye)[!.?\s]*$",
    re.IGNORECASE,
)

_WARRANTY_TOPIC_RE = re.compile(
    r"\b("
    r"warranty|install(?:ation|ing)?|setup|set\s*up|assembly|deliver(?:y|ed)?|"
    r"tracking|shipment|fedex|ups|usps|order\s*(?:status|number|#)?|"
    r"defect|malfunction|broken|not\s+working|won'?t\s+(?:turn|power|start|inflate)|"
    r"repair|troubleshoot|fix|error\s*code|err\s*\d+|e\d{1,3}|"
    r"replacement|refund|exchange|rma|compensation|"
    r"damaged|damage|missing\s+part|wrong\s+item|"
    r"remote|controller|footrest|airbag|roller|recline|power|heat|"
    r"evidence|invoice|serial|model\s*number|"
    r"보증|워런티|배송|설치|고장|수리|교환|"
    r"garant[ií]a|entrega|instalaci[oó]n|aver[ií]a|reemplazo"
    r")\b",
    re.IGNORECASE,
)

_SALES_ONLY_RE = re.compile(
    r"\b("
    r"how\s+much|what'?s?\s+the\s+price|price\s+of|cost\s+of|on\s+sale|discount|"
    r"coupon|promo\s*code|financing|affirm|buy\s+now|purchase|"
    r"how\s+(?:can|do)\s+(?:i|we|you)\s+pay|how\s+to\s+pay|ways?\s+to\s+pay|"
    r"payment\s+methods?|methods?\s+of\s+payment|payment\s+plan|monthly\s+payments?|"
    r"recommend|suggest|best\s+chair|compare\s+models|which\s+chair\s+should|"
    r"showroom|visit\s+(?:your|the)\s+store|"
    r"demo\s+(?:your|a|the)\s+chairs?|"
    r"where.{0,40}demo|"
    r"(?:local|nearby|nearest)\s+(?:dealer|retailer|showroom)|"
    r"costco|walmart|amazon|sam'?s\s+club|"
    r"weight\s+capacity|user\s+weight|\d{2,4}\s*(?:lb|lbs|pounds?)\s+(?:or\s+above|capacity)|"
    r"(?:ai\s+)?health\s*pro|"
    r"specs?\s+only|dimensions?\s+only|tell\s+me\s+about\s+(?:the\s+)?(?:chair|model)\b|"
    r"가격|할인|구매|추천|"
    r"precio|descuento|comprar|recomienda"
    r")\b",
    re.IGNORECASE,
)

_PRE_PURCHASE_SALES_RE = re.compile(
    r"\b("
    r"haven'?t\s+(?:bought|purchased|ordered)|have\s+not\s+(?:bought|purchased)|"
    r"considering\s+(?:to\s+buy|buying)|interested\s+in\s+(?:buying|purchasing)|"
    r"planning\s+to\s+(?:buy|purchase|order)|"
    r"looking\s+for\s+(?:a\s+|an\s+)?(?:\d+d\s+|massage\s+)?(?:chair|seat)|"
    r"sales\s+(?:team|rep(?:resentative)?|department|specialist)|"
    r"connect\s+me\s+with\s+(?:a\s+)?sales|"
    r"black\s+friday|price\s+match|"
    r"fsa|hsa|flexible\s+spending|health\s+savings"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_PURCHASE_RE = re.compile(
    r"\b(?:want|plan|hoping|look(?:ing)?)\s+(?:to\s+)?(?:buy|purchase)\b|"
    r"\bbefore\s+(?:i\s+|we\s+)?(?:buy|purchase|buying|purchasing)\b",
    re.IGNORECASE,
)
_NEGATED_PURCHASE_RE = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:want|plan|look)\s+(?:to\s+)?(?:buy|purchase)\b",
    re.IGNORECASE,
)
_REPLACEMENT_PURCHASE_RE = re.compile(
    r"\b(?:buy|purchase)\b[^.!?;\n]{0,50}\b(?:replacement\s+)?"
    r"(?:remote(?:\s+control)?|controller|adapter|cable|power\s+cord|spare\s+part|replacement\s+part)\b",
    re.IGNORECASE,
)
_PRODUCT_MEDIA_RE = re.compile(r"\b(?:photos?|pictures?|images?|videos?|demo(?:nstration)?s?)\b", re.I)

_WHITE_GLOVE_POLICY_RE = re.compile(
    r"\bwhite[- ]?glove\b.{0,90}\b("
    r"include|included|assembly|install|set\s*up|living\s+room|packaging|"
    r"what(?:'s| is) (?:included|in)|fee|cost|\$\d|deliver"
    r")|"
    r"\bwhite[- ]?glove\b|"
    r"\b("
    r"include|included|assembly|install|set\s*up|what(?:'s| is) included"
    r").{0,90}\bwhite[- ]?glove\b",
    re.IGNORECASE,
)

_HALLWAY_FIT_RE = re.compile(
    r"\b(?:tight|narrow)\s+(?:hallway|doorway|stair(?:s|case)?|doors?)\b|"
    r"\b(?:hallway|doorway|stair(?:s|case)?)\b.{0,60}\b(?:fit|fits|ok|okay|delivery|deliver|width|wide)|"
    r"\b(?:fit|fits|fitting)\b.{0,60}\b(?:hallway|doorway|stair(?:s|case)?|doors?)\b|"
    r"\bfit\s+(?:through|in)\s+(?:the\s+|my\s+|a\s+)?.{0,24}\b(?:hallway|doors?|doorway|stair)|"
    r"\b(?:door|doorway|hallway)\s+width\b|"
    r"\b\d{2}(?:\.\d+)?\s*(?:\"|in(?:ch(?:es)?)?)\s+(?:wide\s+)?(?:door|doorway|hallway|opening)|"
    r"\b(?:door|doorway|hallway|opening)\s+(?:is\s+|of\s+)?\d{2}(?:\.\d+)?\s*(?:\"|in)|"
    r"\bdisassembl\w*\b.{0,80}\b(?:door|doorway|opening|hallway|through)\b|"
    r"\b(?:door|doorway|opening|hallway)\b.{0,80}\bdisassembl\w*\b|"
    r"\barm\s+panels?\b.{0,60}\b(?:door|doorway|opening|disassembl)",
    re.IGNORECASE,
)

_SALES_CONTACT_RE = re.compile(
    r"\bsales\s+(?:team|rep(?:resentative)?|department|specialist)\b|"
    r"\b(?:connect|speak|talk|email).{0,40}\bsales\b|"
    r"\bsales.{0,24}\b(?:email|chat|phone)\b",
    re.IGNORECASE,
)

_OWNED_CHAIR_RE = re.compile(
    r"\b("
    r"my\s+(?:chair|unit)\s+(?:is|won'?t|doesn'?t|does\s+not)|"
    r"not\s+working|malfunction|defect|broken|"
    r"won'?t\s+(?:turn|power|start|inflate)|error\s*code|"
    r"need\s+(?:a\s+)?new\s+(?:touch\s*)?screen|rattl"
    r")\b",
    re.IGNORECASE,
)

# Pre-purchase shipping eligibility (not post-purchase tracking / damage claims).
_RESTRICTED_SHIP_REGION_RE = re.compile(
    r"\b("
    r"hawaii|hawaiian|alaska|alaskan|guam|guamanian|"
    r"honolulu|anchorage"
    r")\b",
    re.IGNORECASE,
)

_RESTRICTED_STATE_CODE_RE = re.compile(
    r"(?:^|[^\w])(?:hi|ak)(?:$|[^\w])",
    re.IGNORECASE,
)

# "Hi, I'm planning delivery" is a greeting, not Hawaii.
_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi|hello|hey|howdy)(?:\s*,)?\s+",
    re.IGNORECASE,
)

_PRE_PURCHASE_SHIPPING_ASK_RE = re.compile(
    r"(?:"
    r"\bfree\s+(?:deliver(?:y|ies)?|shipping)\b|"
    r"\b(?:do\s+you|can\s+you|will\s+you|able\s+to)\s+(?:deliver|ship)\b|"
    r"\b(?:deliver|ship|shipping|delivery)\s+to\b|"
    r"\bship\s+to\b|\bdeliver\s+to\b|"
    r"\b(?:available|eligibility)\s+(?:in|for|to)\b|"
    r"\bshipping\s+(?:to|for|policy|cost|fee|rate|price|time|eta)\b|"
    r"\bdelivery\s+(?:to|for|available|fee|cost|time|eta)\b|"
    r"\b(?:ship(?:ping)?|deliver(?:y)?)\s+eta\b|\bshipping\s+eta\b|"
    r"\bhow\s+(?:long|soon|fast|many\s+days?)\b.{0,48}\b(?:ship(?:ping|ment)?|deliver(?:y|ies)?|arriv\w*|get\s+delivered|receive)\b|"
    r"\b(?:how\s+long|how\s+soon|how\s+fast)\b.{0,40}\b(?:to\s+)?(?:get\s+delivered|receive|arriv\w*)\b|"
    r"\b(?:estimate|estimated|approx(?:imate)?)\b.{0,24}\b(?:ship(?:ping)?|deliver(?:y)?)\b|"
    r"\blead\s+time\b|\bshipping\s+time\b|\bdelivery\s+time\b|\btransit\s+time\b|"
    r"\b(?:if\s+i\s+(?:buy|order|purchase)|before\s+i\s+buy|when\s+i\s+order)\b.{0,40}\b(?:ship(?:ping)?|deliver(?:y)?)\b|"
    r"\b(?:ship(?:ping)?|deliver(?:y)?)\b.{0,40}\b(?:if\s+i\s+(?:buy|order|purchase)|before\s+i\s+buy|when\s+i\s+order)\b|"
    r"\bif\s+i\s+(?:buy|order|purchase)\b.{0,48}\b(?:when|how\s+soon|arriv\w*|get\s+(?:it|here)|ship\w*|deliver\w*|receive)\b|"
    r"\b(?:when|how\s+soon)\b.{0,48}\b(?:arriv\w*|ship\w*|deliver\w*|get\s+(?:it|here|the\s+chair)|receive)\b"
    r".{0,40}\bif\s+i\s+(?:buy|order|purchase)\b|"
    r"\bwhen\s+can\s+i\s+get\b.{0,40}\b(?:chair|it)\b.{0,40}\bif\s+i\s+(?:buy|order|purchase)\b"
    r")",
    re.IGNORECASE,
)

_POST_PURCHASE_DELIVERY_RE = re.compile(
    r"\b("
    r"tracking|track(?:ing)?\s+(?:number|my)|fedex|ups|usps|"
    r"in\s+transit|where\s+is\s+my\s+(?:order|chair|package|shipment)|"
    r"damaged|damage|box\s+(?:was\s+)?(?:damage|crushed|opened)|"
    r"missing\s+part|wrong\s+item|signed\s+(?:cleared|damaged)|"
    r"my\s+order\s+(?:#|number)|order\s+(?:#|number)\s*[a-z0-9]"
    r")\b",
    re.IGNORECASE,
)

# Post-purchase delivery / tracking enters the verified delivery flow.
_DELIVERY_INQUIRY_RE = re.compile(
    r"("
    r"\btracking\b|"
    r"track(?:ing)?\s+(?:number|my)|"
    r"^\s*track\s+(?:the\s+|a\s+)?(?:package|order|shipment|delivery)\b|"
    r"\bfedex\b|\bups\b|\busps\b|"
    r"in\s+transit|"
    r"where(?:'?s|\s+is)\s+my\s+(?:order|chair|package|shipment)|"
    r"when\s+will\s+my\s+(?:chair|order|package|shipment)\b.{0,40}\b(?:delivered|shipped|arrive|here)|"
    r"when\s+will\s+it\s+be\s+shipped|"
    r"why\s+can(?:not|'t)\s+i\s+track|"
    r"how\s+come\s+my\s+order|"
    r"my\s+order\s+(?:hasn'?t|has\s+not|gasnt|hasnt|didn'?t)|"
    r"(?:my|this)\s+order\b.{0,40}\b(?:christmas|xmas|track|shipped|delivered)|"
    r"when\s+will\s+it\s+(?:arrive|deliver|ship)|"
    r"how\s+long.{0,40}(?:ship|deliver|arriv)|"
    r"late\s+deliver|"
    r"never\s+arrived|"
    r"marked\s+delivered|"
    r"box\s+(?:was\s+)?(?:damage|crushed|opened)|"
    r"signed\s+(?:cleared|damaged)|"
    r"^(?:delivery|shipping|tracking)[\s!.?]*$"
    r")",
    re.IGNORECASE,
)

_OFF_TOPIC_RE = [
    re.compile(
        r"\b(write|generate|create|make)\s+(me\s+)?(a\s+)?"
        r"(poem|story|essay|code|script|song|lyrics|joke)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(python|javascript|typescript|java|c\+\+|react|sql)\b", re.IGNORECASE),
    re.compile(r"\b(recipe|cook|cooking|weather|forecast|bitcoin|crypto)\b", re.IGNORECASE),
    re.compile(r"\b(homework|math\s+problem|capital\s+of|who\s+won)\b", re.IGNORECASE),
    re.compile(r"\b(movie|netflix|anime|celebrity|politics|election)\b", re.IGNORECASE),
]

_SALES_ANSWER_KEYS = frozenset({"sales"})

# Cancel / refund / return — do not troubleshoot; escalate to warranty team.
_ORDER_CANCEL_RE = re.compile(
    r"\b("
    r"cancel(?:ling|led)?\s+(?:my\s+)?(?:order|purchase|buy|subscription)|"
    r"(?:want|need|please|how\s+(?:do|can)\s+i)\s+to\s+cancel|"
    r"cancel\s+(?:my\s+)?(?:order|purchase)|"
    r"order\s+cancel|"
    r"refund(?:\s+my\s+(?:order|purchase|money|payment))?|"
    r"(?:want|need|please)\s+(?:a\s+)?refund|"
    r"return\s+(?:my\s+)?(?:order|chair|purchase|item)|"
    r"undo\s+(?:my\s+)?(?:order|purchase)|"
    r"취소|환불|반품"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WarrantyScopeDecision:
    in_scope: bool
    reason: str

    @property
    def is_blocked(self) -> bool:
        return not self.in_scope


def is_order_cancel_request(text: str) -> bool:
    """True when the customer wants to cancel, refund, or return an order."""
    raw = re.sub(r"[._]+", " ", (text or "").strip())
    if not raw:
        return False
    return bool(_ORDER_CANCEL_RE.search(raw))


def is_pre_purchase_sales(text: str) -> bool:
    """True for buying, sales-team, White Glove policy, or fit-before-order questions."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _POST_PURCHASE_DELIVERY_RE.search(raw):
        return False
    affirmed = _NEGATED_PURCHASE_RE.sub("", raw.replace("’", "'"))
    if _EXPLICIT_PURCHASE_RE.search(affirmed) and not _REPLACEMENT_PURCHASE_RE.search(raw):
        # A request to buy a spare part, unlike shopping for a chair, stays
        # in support. An explicit reported failure still gets handled there.
        return not bool(_OWNED_CHAIR_RE.search(raw))
    if _OWNED_CHAIR_RE.search(raw) and not _PRE_PURCHASE_SALES_RE.search(raw):
        return False
    if _PRE_PURCHASE_SALES_RE.search(raw):
        return True
    if _WHITE_GLOVE_POLICY_RE.search(raw) and not re.search(
        r"\b(?:damag|broken|missing|scratch|dent)\w*\b",
        raw,
        re.I,
    ):
        return True
    if _HALLWAY_FIT_RE.search(raw) and not re.search(
        r"\b(?:damaged|broken|crushed|dented|missing)\b",
        raw,
        re.I,
    ):
        return True
    return False


def is_pre_purchase_product_media(text: str) -> bool:
    """Distinguish a shopper's product photos/demo from repair evidence or setup video."""
    raw = (text or "").strip().replace("’", "'")
    return bool(_PRODUCT_MEDIA_RE.search(raw) and is_pre_purchase_sales(raw))


def wants_sales_contact(text: str) -> bool:
    """True when the customer asked for Sales, not Warranty."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(_SALES_CONTACT_RE.search(raw) or is_pre_purchase_sales(raw))


_SALES_CHAT_SCOPE_REASONS = frozenset({"sales", "sales_topic", "general_product", "shipping_policy"})
_SENDS_TO_SALES_RE = re.compile(r"\bsales\b", re.I)
# Topic replies that already say the question belongs to Sales.
_HANDLED_BY_SALES_RE = re.compile(r"\bhandled by \*\*Sales\*\*", re.I)


def is_shopping_question(text: str) -> bool:
    """True when a shopper asked the warranty chat something only Sales can help with."""
    raw = (text or "").strip()
    if not raw or is_order_cancel_request(raw):
        return False
    if is_sales_workflow_answer(raw) or is_pre_purchase_sales(raw):
        return True
    return evaluate_warranty_scope(raw).reason in _SALES_CHAT_SCOPE_REASONS


def should_offer_sales_chat(customer_text: str, reply: str) -> bool:
    """Offer the storefront Sales chat when this reply sends a shopper to Sales.

    The warranty chat cannot sell, so these shoppers used to get a phone number
    and leave. The widget turns this into a button only on pages that have the
    Sales chat; elsewhere the phone number in the reply stays the answer.
    """
    if not (reply or "").strip() or not _SENDS_TO_SALES_RE.search(reply):
        return False
    if is_order_cancel_request(customer_text):
        return False
    return bool(_HANDLED_BY_SALES_RE.search(reply)) or is_shopping_question(customer_text)


# Signals that the customer owns the chair or is reporting a problem with it.
_OWNER_CONTEXT_RE = re.compile(
    r"\b(?:my|mine|our\s+chair|i\s+(?:have|own|bought|purchased|got|received|ordered)|"
    r"broke|broken|not\s+working|stopped|error|noise|loose|tighten|fix|repair|"
    r"assembl\w*|install\w*|set\s*up|remote|power|warranty|deliver\w*|order\w*|"
    r"track\w*|shipp\w*|package)\b",
    re.I,
)
_QUESTION_FORM_RE = re.compile(
    r"\?\s*$|^\s*(?:what|which|how|is|are|does|do|can|could|will|would|when|where|why|any)\b",
    re.I,
)
_PRODUCT_QUESTION_RE = re.compile(
    r"\b(?:vs\.?|versus|differen\w*|compare\w*|in\s+stock|back\s+in\s+stock|available|"
    r"seat\s+depth|dimension\w*|width|height|weight|wheels?|color|colou?rs?|"
    r"showroom|feature\w*|model\w*)\b",
    re.I,
)


def is_unrouted_shopping_question(text: str) -> bool:
    """A product question the warranty flow cannot answer and no owner context."""
    raw = (text or "").strip()
    if len(raw.split()) < 3 or _OWNER_CONTEXT_RE.search(raw):
        return False
    if _PRODUCT_QUESTION_RE.search(raw):
        return True
    # "Can you help me?" asks for help, not about a product.
    return bool(_QUESTION_FORM_RE.search(raw)) and not re.search(r"\bhelp\b|\bassist", raw, re.I)


def build_unrouted_opening_reply(text: str, *, model_name: str = "") -> tuple[str, bool]:
    """Reply for a first message no branch recognized, instead of a bare area menu.

    Returns the reply and whether it sends the customer to Sales (so the widget
    can offer the storefront Sales chat).
    """
    raw = (text or "").strip()
    menu = "If you already own the chair, choose an area below: **setup**, **delivery**, or a **chair malfunction**."
    if is_unrouted_shopping_question(raw):
        return (
            "This chat helps owners with **setup, delivery, and chair problems**, so I can't answer "
            "product, pricing, or stock questions here. Our **Sales** team can — "
            f"call **sales** at {SALES_PHONE}.\n\n{menu}",
            True,
        )
    model = (model_name or "").strip()
    if model:
        return (f"Got it — **{model}**. What do you need help with: setup, delivery, or a chair malfunction?", False)
    if _GREETING_RE.match(raw):
        return (
            "Hi! I help owners with **setup, delivery, and chair problems**. "
            f"For shopping, pricing, or product questions, **Sales** can help at {SALES_PHONE}.\n\n{menu}",
            True,
        )
    return (
        "I want to make sure I send you to the right help. "
        f"{menu} For shopping or product questions, **Sales** can help at {SALES_PHONE}.",
        False,
    )


def build_order_cancel_handoff_message() -> str:
    """Minimal confirmation — no cancel policy advice from the bot."""
    return (
        "Your request is saved with this case for **warranty team** review. "
        "An email response or callback time has not been confirmed. "
        "For direct follow-up, use the warranty contact below.\n\n"
        f"{department_phone_directory()}"
    )


def build_warranty_scope_refusal(reason: str = "") -> str:
    phones = department_phone_directory()
    if (reason or "").strip().lower() == "order_cancel":
        return build_order_cancel_handoff_message()
    if (reason or "").strip().lower() == "shipping_policy":
        try:
            from sales_policy import TOPIC_SHIPPING, policy_answer  # noqa: WPS433
            from warranty_defaults import DEFAULT_WARRANTY_DOMAIN  # noqa: WPS433
        except ImportError:  # pragma: no cover
            policy_answer = None  # type: ignore
            TOPIC_SHIPPING = "shipping"
            DEFAULT_WARRANTY_DOMAIN = "osakiusa.com"
        shipping = policy_answer(TOPIC_SHIPPING, DEFAULT_WARRANTY_DOMAIN) if policy_answer else None
        lead = (
            f"{shipping}\n\n"
            if shipping
            else "Pre-purchase shipping timing uses the published storefront lead times.\n\n"
        )
        return (
            f"{lead}"
            "Ship-to eligibility and free-shipping rules for **Hawaii, Alaska, or Guam** "
            f"are confirmed by **sales** at {SALES_PHONE}. "
            "I won't quote freight, eligibility, a ship date, or a dollar amount here.\n\n"
            f"{phones}"
        )
    if (reason or "").strip().lower() == "delivery":
        return (
            "I can check a delivery after you provide both your **order number** "
            "and the **email used at checkout**. Carrier estimates are not guaranteed arrival dates.\n\n"
            f"{phones}"
        )
    return (
        "This chat is for **warranty support** only — setup or a chair "
        "malfunction.\n\n"
        "For **sales, pricing, product recommendations, or delivery**, "
        f"please call **sales** at {SALES_PHONE}.\n\n"
        f"{phones}\n\n"
        "If you have a warranty issue, describe your chair model and what "
        "you need help with (setup or a defect)."
    )


def is_delivery_inquiry(text: str) -> bool:
    """True for post-purchase delivery / tracking supported by this chat."""
    raw = (text or "").strip()
    if not raw:
        return False
    if is_pre_purchase_sales(raw):
        return False
    if _normalize(raw) == "delivery":
        return True
    if bool(_DELIVERY_INQUIRY_RE.search(raw)):
        return True
    # Vague "shipping help" / "delivery status" still belongs to sales, not
    # the warranty flowchart — unless it's clearly setup/defect or HI/AK policy.
    if is_pre_purchase_shipping_policy(raw):
        return False
    if re.search(
        r"\b(install|installation|setup|assembly|broken|defect|won't\s+turn|"
        r"airbag|footrest|remote|error\s*code)\b",
        raw,
        re.I,
    ):
        return False
    has_ship = bool(
        re.search(r"\b(shipping|shipment|delivery|deliveries|tracking)\b", raw, re.I)
    )
    has_help = bool(
        re.search(
            r"\b(help|status|where|when|late|track|package|order|question|issue)\b",
            raw,
            re.I,
        )
    )
    return has_ship and has_help


def _has_restricted_ship_region(text: str) -> bool:
    """True for Hawaii / Alaska / Guam — not the greeting 'Hi,'."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _RESTRICTED_SHIP_REGION_RE.search(raw):
        return True
    remainder = _GREETING_PREFIX_RE.sub("", raw, count=1)
    return bool(_RESTRICTED_STATE_CODE_RE.search(remainder))


def is_pre_purchase_shipping_policy(text: str) -> bool:
    """True for free-shipping / region-eligibility / ETA questions (not claim tracking)."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _POST_PURCHASE_DELIVERY_RE.search(raw):
        return False

    has_region = _has_restricted_ship_region(raw)
    has_shipping_ask = bool(_PRE_PURCHASE_SHIPPING_ASK_RE.search(raw))

    if has_region and has_shipping_ask:
        return True
    # "free delivery?" with no region still belongs to sales/shipping policy.
    if has_shipping_ask and re.search(r"\bfree\s+(?:deliver|shipping)", raw, re.I):
        return True
    # Region + delivery/shipping word without post-purchase signal.
    if has_region and re.search(r"\b(deliver|delivery|ship|shipping)\b", raw, re.I):
        return True
    # Pre-purchase ETA / lead-time questions (no order/tracking markers above).
    if has_shipping_ask and re.search(
        r"\b(?:how\s+long|how\s+soon|how\s+fast|how\s+many\s+days?|estimate|estimated|approx|"
        r"lead\s+time|shipping\s+time|delivery\s+time|transit\s+time|shipping\s+eta|\beta\b|"
        r"if\s+i\s+(?:buy|order|purchase)|before\s+i\s+buy|when\s+i\s+order|"
        r"arriv\w*|get\s+(?:it|here|delivered)|receive)\b",
        raw,
        re.I,
    ):
        return True
    return False


def _enabled() -> bool:
    return os.environ.get("WARRANTY_SCOPE_GATE_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def is_sales_workflow_answer(answer: str) -> bool:
    return _normalize(answer) in _SALES_ANSWER_KEYS


def evaluate_warranty_scope(
    text: str,
    *,
    node_id: Optional[str] = None,
    issue_type: Optional[str] = None,
    skip: bool = False,
) -> WarrantyScopeDecision:
    """
    Return whether free text belongs in the warranty embed chat.

    Workflow answer keys and delivery-spec questions are handled by callers.
    """
    if skip or not _enabled():
        return WarrantyScopeDecision(in_scope=True, reason="disabled")

    raw = (text or "").strip()
    if not raw:
        return WarrantyScopeDecision(in_scope=True, reason="empty")

    if _GREETING_RE.match(raw):
        return WarrantyScopeDecision(in_scope=True, reason="greeting")

    # Cancel / refund / return → warranty team handoff (not sales, not defect flow).
    if is_order_cancel_request(raw):
        return WarrantyScopeDecision(in_scope=False, reason="order_cancel")

    if is_sales_workflow_answer(raw):
        return WarrantyScopeDecision(in_scope=False, reason="sales")

    # Buying, sales-team, White Glove policy, and fit-before-order questions
    # stay out of the warranty flowchart even if they mention "warranty" or "delivery".
    if is_pre_purchase_sales(raw):
        return WarrantyScopeDecision(in_scope=False, reason="sales_topic")

    # Pre-purchase HI/AK/Guam / free-shipping questions must not enter the
    # post-purchase delivery flowchart (even though they contain "delivery").
    if is_pre_purchase_shipping_policy(raw):
        return WarrantyScopeDecision(in_scope=False, reason="shipping_policy")

    # Post-purchase tracking is supported through the verified delivery lookup.
    if is_delivery_inquiry(raw):
        return WarrantyScopeDecision(in_scope=True, reason="delivery")

    try:
        from delivery_intake import detect_delivery_spec_question  # noqa: WPS433

        if detect_delivery_spec_question(raw):
            return WarrantyScopeDecision(in_scope=True, reason="delivery_spec")
    except ImportError:
        pass

    normalized = _normalize(raw)

    if any(p.search(raw) for p in _OFF_TOPIC_RE):
        if not _WARRANTY_TOPIC_RE.search(raw):
            return WarrantyScopeDecision(in_scope=False, reason="off_topic")

    if _SALES_ONLY_RE.search(raw) and not _WARRANTY_TOPIC_RE.search(raw):
        return WarrantyScopeDecision(in_scope=False, reason="sales_topic")

    # During an active warranty path, allow short replies that may be workflow answers.
    if issue_type in ("installation", "delivery", "defect") and len(normalized.split()) <= 3:
        return WarrantyScopeDecision(in_scope=True, reason="short_active_flow")

    if node_id and node_id not in ("root", "issue_type") and issue_type:
        if _WARRANTY_TOPIC_RE.search(raw):
            return WarrantyScopeDecision(in_scope=True, reason="warranty_keywords")

    if node_id in (None, "root", "issue_type") or not issue_type:
        if not _WARRANTY_TOPIC_RE.search(raw):
            if _looks_like_general_product_question(raw):
                return WarrantyScopeDecision(in_scope=False, reason="general_product")

    return WarrantyScopeDecision(in_scope=True, reason="allow")


def _looks_like_general_product_question(text: str) -> bool:
    if "?" not in text and not re.search(r"^(what|how|tell|give|show)\b", text, re.I):
        return False
    if _WARRANTY_TOPIC_RE.search(text):
        return False
    product_hint = re.search(
        r"\b(osaki|titan|hypnos|nova|chair|model|spec|dimension|feature|weight)\b",
        text,
        re.I,
    )
    return bool(product_hint) and bool(_SALES_ONLY_RE.search(text) or "spec" in text.lower())


def filter_warranty_menu_options(node: dict) -> list[dict]:
    """Keep post-purchase delivery available; hide general sales routing."""
    options = list(node.get("options") or [])
    node_id = str(node.get("node_id") or "")
    if node_id not in ("root", "issue_type"):
        return options
    hidden = {"sales"}
    return [
        opt
        for opt in options
        if _normalize(str(opt.get("answer_key") or "")) not in hidden
    ]


def human_support_reason(text: str) -> Optional[str]:
    """Detect explicit support/callback requests before any workflow mapping."""
    raw = (text or "").strip().replace("’", "'")
    # A request not to call or transfer must not itself cause that action.
    raw = re.sub(
        r"\b(?:don't|do not|never|no need to)\s+(?:call\s+me(?:\s+back)?|phone\s+me|"
        r"(?:connect|transfer)\s+me\s+(?:to|with)\s+(?:a\s+)?(?:human|person|agent))\b|"
        r"\b(?:don't|do not)\s+(?:need|want)\s+(?:a\s+)?(?:human|person|agent|callback)\b|"
        r"\b(?:don't|do not)\s+(?:want|need)\s+you\s+to\s+(?:call\s+me(?:\s+back)?|phone\s+me)\b|"
        r"\b(?:no|not)\s+(?:(?:a\s+)?(?:human|person|(?:live\s+)?agent|callback)\s+(?:needed|required|necessary)|"
        r"(?:requesting|asking\s+for)\s+(?:a\s+)?(?:callback|human|person|agent))\b|"
        r"\bno\s+callback(?:\s+please)?(?=[.!?,;]|$)", "", raw, flags=re.I,
    )
    if re.search(r"\b(?:call\s+me|call\s+(?:me\s+)?back|callback|phone\s+me)\b|전화\s*(?:해|주세요|부탁)|ll[aá]m(?:e|ame)", raw, re.I):
        return "callback_request"
    if re.search(
        r"\b(?:human|real\s+person|live\s+(?:agent|person)|representative)\b|"
        r"^\s*customer\s+service[.!?\s]*$|"
        r"\b(?:speak|talk|connect|transfer)\s+(?:me\s+)?(?:to|with)\s+customer\s+service\b|"
        r"\b(?:speak|talk|connect)\s+(?:me\s+)?(?:to|with)\s+(?:a\s+)?(?:person|someone|agent|support)\b|"
        r"\b(?:have|get|ask)\s+(?:a\s+)?(?:person|someone|agent|specialist)\s+(?:to\s+)?(?:review|help|assist|contact)\b|"
        r"\b(?:need|want|would like)\s+(?:a\s+)?(?:person|someone|agent|specialist)\s+(?:to\s+)?(?:help|review|assist|contact)\b|"
        r"\b(?:someone|a person)\s+(?:to\s+)?(?:review|help|assist)\s+(?:me|with|this|my)\b|"
        r"상담원|(?:직원|담당자)(?:와|하고|에게|랑)?\s*(?:직접\s*)?(?:연결|상담|도움)|"
        r"hablar\s+con\s+(?:una?\s+)?(?:persona|agente)|"
        r"(?:necesito|quiero)\s+(?:que\s+)?(?:una?\s+)?(?:persona|agente|alguien)\b", raw, re.I
    ):
        return "customer_request"
    # Do not repeat a disassembly instruction once the customer says that
    # they cannot safely attempt it. The current diagnosis stays available for
    # staff review rather than being interpreted as a yes/no workflow answer.
    if re.search(
        r"\b(?:cannot|can't|unable to|not able to)\s+(?:safely\s+)?"
        r"(?:remove|open|disconnect|disassemble|lift|reach|move|perform|complete|try|do)\b[^.!?\n]{0,90}"
        r"\b(?:panel|hose|wire|cable|chair|step|check|test|that|this|it)\b|"
        r"\b(?:cannot|can't|unable to)\s+safely\s+(?:do|try|continue|proceed)\b|"
        r"\b(?:don't|do not)\s+feel\s+safe\s+(?:opening|removing|disconnecting|lifting|doing|trying)\b|"
        r"(?:안전하게\s*)?(?:분해|패널|호스|점검)[^.!?\n]{0,30}(?:못\s*하|할\s*수\s*없)|"
        r"(?:no puedo|no me siento segur[oa])\s+(?:(?:hacer|quitar|abrir|desconectar|realizar)\b|.*\bcon seguridad\b)", raw, re.I,
    ):
        return "customer_request"
    return None


def support_contact(department: str = "warranty", domain: str = "") -> dict[str, str]:
    """Customer contact details from the same verified application constants."""
    from config import SALES_EMAIL_BY_DOMAIN, SUPPORT_BUSINESS_HOURS, WARRANTY_BUSINESS_HOURS, WARRANTY_PHONE, WARRANTY_PUBLIC_EMAIL

    is_sales = department == "sales"
    phone = SALES_PHONE if is_sales else WARRANTY_PHONE
    base, _, extension = phone.partition(" ext.")
    phone_href = "tel:" + re.sub(r"[^+\d]", "", base)
    if extension.strip().isdigit():
        phone_href += ";ext=" + extension.strip()
    email = next((address for key, address in SALES_EMAIL_BY_DOMAIN.items() if key in (domain or "").lower()), "") if is_sales else WARRANTY_PUBLIC_EMAIL
    result = {"department": "sales" if is_sales else "warranty", "phone": phone, "phone_href": phone_href,
              "hours": SUPPORT_BUSINESS_HOURS if is_sales else WARRANTY_BUSINESS_HOURS}
    if re.fullmatch(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", email or ""):
        result["email"] = email
    return result
