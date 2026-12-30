"""
sales_intent.py
===============
Deterministic intent router for the Sales AI (Tidio) chat.

Design philosophy (aligned with warranty_scope):
  1. Confirm-before-advance. Guardrail intents (cancel, warranty, discount, ETA
     promise, parts/technician) are detected up front and *never* fall through
     to the sales answer path.
  2. Facts only. Anything that would require negotiation, promising a delivery
     date, quoting an unofficial discount, or diagnosing a defect exits the
     AI branch and routes to a human or the warranty chat.
  3. Buttons over free text. Ambiguous inputs are labeled ``unclear`` so the
     caller can present quick-reply buttons instead of guessing.

The classifier is rule-based on purpose — it must be reproducible in tests,
runnable offline, and safe to expose to a public storefront.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Intent labels — kept small on purpose. Everything unclassified maps to
# ``unclear`` so the UI can show a quick-reply menu.
# ---------------------------------------------------------------------------

INTENT_WARRANTY_REDIRECT = "warranty_redirect"
INTENT_CANCEL_REFUND = "cancel_refund"
INTENT_PARTS_TECHNICIAN = "parts_technician"
INTENT_DISCOUNT = "discount"
INTENT_ETA_SHIPPING = "eta_shipping"
INTENT_ORDER_STATUS = "order_status"
INTENT_ORDER_CHANGE = "order_change"
INTENT_PRICE = "price"
INTENT_STOCK = "stock"
INTENT_RECOMMEND = "recommend"
INTENT_COMPARE = "compare"
INTENT_SPECS = "specs"
INTENT_INTENSITY = "intensity"
INTENT_HUMAN = "human"
INTENT_GREETING = "greeting"
INTENT_PREPURCHASE_POLICY = "prepurchase_policy"
INTENT_UNCLEAR = "unclear"

# Intents that must NEVER be answered by the AI — always hand off / redirect.
HANDOFF_INTENTS = frozenset(
    {
        INTENT_WARRANTY_REDIRECT,
        INTENT_CANCEL_REFUND,
        INTENT_PARTS_TECHNICIAN,
        INTENT_DISCOUNT,
        INTENT_ETA_SHIPPING,
        INTENT_ORDER_STATUS,  # tracking / "where's my order" → sales phone
        INTENT_ORDER_CHANGE,
        INTENT_HUMAN,
    }
)

# Route to Warranty path in Tidio (end flow — not sales Inbox assign).
# Delivery / tracking is sales (ext. 2), not this warranty redirect.
# Cancel/refund goes to a sales agent instead (see handoff_message).
WARRANTY_ROUTE_INTENTS = frozenset(
    {
        INTENT_WARRANTY_REDIRECT,
        INTENT_PARTS_TECHNICIAN,
    }
)


# ---------------------------------------------------------------------------
# Guardrail patterns
# ---------------------------------------------------------------------------

_GREETING_EN_RE = re.compile(
    r"^(hi|hello|hey)(\s+there)?[!.?\s]*$|"
    r"^(good\s+(morning|afternoon|evening)|howdy|"
    r"thanks|thank\s+you|thx|bye|goodbye|help)[!.?\s]*$",
    re.IGNORECASE,
)
# Korean greetings: word boundaries don't fire between CJK chars.
_GREETING_KO_RE = re.compile(r"(안녕|반가워|고마워|고맙)")


_TIDIO_TEMPLATE_RE = re.compile(r"^\{\{\s*[^}]+\s*\}\}$")


def _is_greeting(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if _GREETING_EN_RE.match(raw):
        return True
    if _GREETING_KO_RE.search(raw) and not re.search(
        r"의자|추천|가격|얼마|재고|배송|마사지|안마|상담원|담당자|연결|비교|[A-Za-z]{4,}", raw,
    ):
        return True
    # Tidio Flow sometimes posts the unsubstituted `{{visitor_question}}` chip.
    if _TIDIO_TEMPLATE_RE.fullmatch(raw):
        return True
    # Emoji / sticker-only turns (no letters or digits) are a hello, not a menu dump.
    if not re.search(r"[A-Za-z0-9가-힣]", raw):
        return True
    return False

# --- Warranty / post-purchase support (Tidio Sales AI must redirect these) ---
_WARRANTY_DEFECT_VERBS = (
    r"(?:stuck|broken|leak(?:ing)?|not\s+working|won'?t\s+\w+|"
    r"stopped\s+\w+|failing|fails|failed|dead|died|"
    r"loose|noisy|smell(?:s|ing)?)"
)
_REPORTED_PART_FAULT_RE = re.compile(
    r"\b(?:remote(?:\s+(?:control|screen))?|screen|buttons?|foot\s+rollers?|"
    r"calf\s+rollers?|rollers?|air\s*bags?|footrest|armrest|upholstery|chair|heater|heat)\b"
    r"[^.!?;]{0,65}?\b(?:"
    r"(?:do|does|did)\s+not\s+(?:respond|work|start|turn|inflate|heat)|"
    r"(?:doesn'?t|don'?t|won'?t)\s+(?:respond|work|start|turn|inflate|heat)|"
    r"(?:has\s+|have\s+)?stopped\s+(?:working|responding|moving|inflating|heating)|"
    r"(?:is|are)\s+(?:(?:still|now|completely)\s+)?(?:blank|black|dead|unresponsive|cracked|torn|ripped)|"
    r"(?:arrived|came)\s+(?:with\s+)?(?:a\s+)?(?:cracked|torn|broken|ripped)|"
    r"(?:is|are)\s+not\s+(?:working|responding|moving|inflating|heating|warming\s+up))\b",
    re.I,
)


# "The touchscreen is stuck on ... wasting electricity" and "I bought a chair and
# it's making a noise" are faults, not power-use or noise-level questions.
_STUCK_OR_NOISY_RE = re.compile(
    r"\b(?:touch\s*screen|screen|display|remote|tablet|controller|foot\s*rest|leg\s*rest|back\s*rest|recline|rollers?|air\s*bags?)\b"
    r"[^.!?;]{0,30}?\b(?:is|are|gets?|got|keeps?\s+getting|stays?)\s+(?:(?:still|now|completely|always)\s+)?stuck\b|"
    r"\b(?:my|our|i\s+(?:just\s+|recently\s+)?(?:bought|purchased|have|own|got))\b[^.!?;]{0,60}?"
    r"\b(?:is|its|it's|it\s+is|are|started|keeps?|been)\s+making\s+(?:(?:a|an|some|this|that|really|very|weird|loud|strange|"
    r"odd|funny|terrible|awful|bad|clicking|grinding|squeaking|knocking)\s+)*(?:noises?|sounds?)\b",
    re.I,
)


def reports_product_fault(text: str) -> bool:
    """Recognize a reported part failure before color and feature matching."""
    from sales_policy import is_prospective_clause_before

    raw = (text or "").replace("’", "'")
    for match in (*_REPORTED_PART_FAULT_RE.finditer(raw), *_STUCK_OR_NOISY_RE.finditer(raw)):
        # A hypothetical failure is a feature/coverage question, not a report
        # that this customer's chair has stopped working.
        if is_prospective_clause_before(raw, match.start()):
            continue
        return True
    return False
_WARRANTY_REDIRECT_RE = re.compile(
    r"\b("
    r"warranty|defect|malfunction|broken|not\s+working|"
    r"won'?t\s+(?:turn|power|start|inflate|operat\w*|run|move)|"
    r"won'?t\s+let\s+(?:the\s+|my\s+)?chair\s+operat\w*|"
    r"repair|troubleshoot|"
    r"error\s*code|err\s*\d+|e\d{1,3}|"
    r"number\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+code|"
    r"code\s+(?:number\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b|"
    # part + defect verb (order matters — allows "footrest is stuck", "airbag stopped inflating")
    rf"(?:remote|footrest|airbag|roller|heat|heater|recline|motor|calf\s+massager)\s+"
    rf"(?:(?:is|are|was|were|has|have|keeps?|keep|got|got\s+stuck)\s+)?{_WARRANTY_DEFECT_VERBS}|"
    r"already\s+(?:bought|ordered|purchased|own(?:ed)?)|"
    r"delivered\s+(?:damaged|broken)|damaged\s+(?:on\s+)?arriv|missing\s+part|"
    r"(?:arrived|came|showed\s+up)\s+(?:damaged|broken|cracked|dented)|"
    r"install(?:ation|ing)?\s+(?:help|problem|issue)|assembly\s+(?:help|problem)|"
    r"(?:need|want|send(?:\s+me)?|email\s+me)\s+(?:a\s+|the\s+)?(?:user\s+)?manual|"
    r"\buser\s+manual\b|"
    r"how\s+to\s+connect.{0,32}app|"
    r"(?:connect|pair|sync|log\s*in).{0,24}(?:osaki|titan)\s+app|"
    # "Is there an Osaki app?" is a shopping question; only app trouble is service.
    r"(?:osaki|titan)\s+app\b.{0,40}?\b(?:won'?t|can'?t|cannot|doesn'?t|does\s+not|isn'?t|is\s+not|"
    r"not\s+(?:working|connecting|pairing)|fail\w*|stopped|keeps?\s+\w+ing|crash\w*|error|disconnect\w*)|"
    r"my\s+chair\s+(?:is|has|won'?t|does\s+not|isn'?t|doesn'?t)|"
    r"보증|워런티|고장|수리|불량"
    r")\b",
    re.IGNORECASE,
)
_NEGATED_FAULT_STATE_RE = re.compile(
    r"\b(?:(?:is|are|was|were)\s+(?:not|no\s+longer)|isn'?t|aren'?t|wasn'?t|weren'?t)\s+"
    r"(?:(?:actually|really|currently)\s+)?(?:broken|faulty|defective|stuck|dead)\b",
    re.I,
)
# Storefront titles carry the coverage term: "Osaki OS-Highpointe 4D (Official 5 Yr Warranty)".
_TITLE_WARRANTY_TERM_RE = re.compile(
    r"\(?\s*(?:official\s+)?\d+\s*[-\s]?(?:yr|year)s?\.?\s+(?:limited\s+)?warranty\s*\)?",
    re.I,
)
# "Your phone lines are not working" is about reaching us, not a chair fault.
_NON_CHAIR_NOT_WORKING_RE = re.compile(
    r"\b(?:phones?|phone\s+(?:lines?|numbers?|system)|(?:your|the)\s+lines?|hotline|"
    r"(?:web\s*)?site|website|web\s*page|link|checkout|coupon|promo(?:\s+code)?|discount\s+code|"
    r"code|email\s+address|chat)\s+(?:(?:is|are)\s+not|is\s*n'?t|are\s*n'?t|not)\s+working\b",
    re.I,
)

# --- Parts / technician (post-purchase service; must route to warranty team) ---
_PARTS_TECHNICIAN_RE = re.compile(
    r"\b("
    r"replacement\s+parts?|spare\s+parts?|need\s+(?:a\s+)?parts?|order\s+(?:a\s+)?parts?|"
    r"(?:replacement|spare)\s+(?:remote(?:\s+control(?:ler)?)?|tablet|controller|"
    r"screen|touchscreen|foot[\s-]*rest|head(?:\s+and\s+shoulder)?\s+cushion|shoulder\s+cushion)|"
    r"(?:remote(?:\s+control(?:ler)?)?|tablet|controller|screen|foot[\s-]*rest|"
    r"cushion)\s+replacement|"
    r"(?:replace|replacing)\s+(?:(?:the|my|a)\s+)?(?:remote(?:\s+control(?:ler)?)?|"
    r"tablet|controller|screen|foot[\s-]*rest|head(?:\s+and\s+shoulder)?\s+cushion|shoulder\s+cushion)|"
    # Owned-chair tablet / remote asks without the word "replacement".
    r"(?:looking\s+for|need|want|get|order|buy)\s+(?:(?:a|an|the|my|osaki|titan)\s+)*"
    r"(?:tablet|remote(?:\s+control(?:ler)?)?|controller|touchscreen)|"
    r"(?:tablet|remote(?:\s+control(?:ler)?)?)\s+for\s+(?:(?:my|the|an?|osaki|titan|os-?pro)\s+)+"
    r"(?:alpina|maestro|chair|model)|"
    r"send\s+(?:me\s+)?(?:a\s+)?parts?|buy\s+(?:a\s+)?parts?|"
    # Bare "part(s)" covers Tidio short triggers; longer phrases stay above.
    r"parts?|"
    r"technician|repair\s+(?:tech|person|man|service)|service\s+call|on-?site\s+service|"
    r"send\s+someone|come\s+(?:and\s+)?fix|come\s+(?:out\s+)?to\s+(?:my|our)\s+(?:house|home)|"
    r"labor\s+visit"
    r")\b",
    re.IGNORECASE,
)

# --- Cancel / refund / return — same handling as warranty chat ------------
# English uses word boundaries; Korean tokens are matched without them since
# `\b` doesn't fire between two CJK word characters (e.g. "환불해주세요").
_CANCEL_REFUND_RE = re.compile(
    r"(?:\b(?:"
    r"cancel(?:ling|led|lation)?\s+(?:my\s+)?(?:order|purchase|buy|subscription)|"
    r"(?:want|need|please|how\s+(?:do|can)\s+i)\s+to\s+cancel|"
    r"cancel\s+(?:my\s+)?(?:order|purchase)|order\s+cancel|"
    r"order\s+change\s+or\s+cancell?ation|cancell?ation|"
    r"refund(?:\s+my\s+(?:order|purchase|money|payment))?|"
    r"(?:want|need|please)\s+(?:a\s+)?refund|"
    r"return\s+(?:(?:my|the|this|that)\s+)?(?:(?:delivered|ordered)\s+)?(?:order|chair|purchase|item)|"
    r"return\s+(?:it|this|that|the\s+chair)|"
    r"send\s+(?:(?:my|the|this|that)\s+)?(?:chair|it)\s+back|"
    r"send\s+back\s+(?:(?:my|the|this|that)\s+)?(?:chair|it)|"
    r"undo\s+(?:my\s+)?(?:order|purchase)|"
    r"(?:switch|change|modify)\s+my\s+order"
    r")\b)|(?:취소|환불|반품)",
    re.IGNORECASE,
)

# --- Discount / negotiation — AI never invents % ------------------------
_DISCOUNT_RE = re.compile(
    r"(?:"
    r"\b("
    r"discount(?:s)?|promo(?:tions?|s)?|coupon(?:s|\s+code)?|promo\s*code|"
    # Bare "sale"/"deal" for Tidio — not "sales" (as in sales team).
    r"sale|deals?|"
    r"any\s+(?:deal|deals|sale|sales|offer|offers)|"
    # Wall or doorway clearance is a measurement, not a clearance sale.
    r"on\s+sale|(?<!wall\s)(?<!door\s)(?<!doorway\s)(?<!rear\s)(?<!back\s)(?<!much\s)(?<!space\s)"
    r"clearance(?!\s+(?:behind|from|to|between|needed|required|space|for\s+(?:the\s+)?(?:wall|recline)|is\s+needed|does|do)\b)|"
    r"can\s+you\s+(?:do\s+)?(?:any\s+)?better|"
    r"best\s+price|lower\s+price|price[\s-]*match(?:es|ed|ing)?|"
    r"match\s+(?:(?:a|the|that|this|their|its|competitor'?s?|other|lower)\s+)?(?:price|deal|offer)s?|"
    r"(?:beat|honou?r)\s+(?:(?:a|the|that|this|their)\s+)?(?:price|deal|offer)s?|"
    r"(?:lowest\s+)?price\s+guarantee|"
    r"can\s+i\s+get\s+(?:it\s+)?cheaper|first\s+order\s+(?:code|discount)|\d+\s*(?:%|percent)\s*off|"
    r"code\s+(?:\w+\s+){0,4}(?:doesn'?t|does\s+not|isn'?t|won'?t|is\s+not|not)\s+work\w*|"
    r"financing|monthly\s+payment|payment\s+plan|"
    r"할인|쿠폰|프로모|"
    r"descuento|c[oó]digo\s+de\s+descuento"
    r")\b|"
    r"코스트코.{0,16}(?:가격|할인|비싸|더\s*싸)|왜\s*더\s*비싸"
    r")",
    re.IGNORECASE,
)

# "Target" and "best buy" are also everyday words; only the store forms count.
_RETAILERS = (
    r"costco|walmart|amazon|sam'?s\s+club|brook\s*stone|bestbuy|(?:at|on|from)\s+best\s+buy|"
    r"wayfair|ebay|overstock|bed\s*ba(?:th|g)\s*(?:and|&|n)?\s*beyond|"
    r"nebraska\s+furniture(?:\s+mart)?|home\s*depot|lowe'?s|bj'?s|sharper\s+image|qvc|hsn"
)

# Competitor / "why is this $1000 more" — never a recommend budget.
_PRICE_GAP_RE = re.compile(
    r"("
    rf"\b(?:{_RETAILERS})\b.{{0,64}}"
    r"(?:\b(?:cheaper|expensive|price|priced|discount|deal|coupon|different)|\$\s*\d|"
    r"\b(?:sell(?:s|ing)?|sold|selling\s+(?:it|is|them))\b.{0,24}\bfor\s+\$?\d[\d,]{2,})|"
    r"\b(?:cheaper|expensive|price|priced|discount|deal|coupon|different|\$\s*\d).{0,64}"
    rf"\b(?:{_RETAILERS}|here|your\s+(?:site|store|price)|website)\b|"
    r"on\s+amazon|"
    r"amazon\.com|"
    r"amazon\s+site|"
    r"more\s+expensive|"
    r"cheaper\s+(?:on|at|than)|"
    r"price\s+(?:gap|difference)|"
    r"why\s+is\s+(?:this|it|your).{0,40}more|"
    r"\$\s*\d[\d,]{2,5}\s+more|"
    r"\d[\d,]{2,5}\s+(?:dollars?\s+)?more\s+than|"
    r"코스트코.{0,16}(?:가격|할인|비싸|더\s*싸)|왜\s*더\s*비싸"
    r")",
    re.IGNORECASE,
)

# --- Shipping / ETA — OsakiUSA: never answer; redirect to Warranty chat ---
# Covers delivery dates, free shipping, ship-to region, and freight questions.
_ETA_SHIPPING_RE = re.compile(
    r"\b("
    r"when\s+(?:will|does)\s+(?:it|this|my)\s+(?:arrive|ship|deliver)|"
    r"how\s+(?:long|many\s+days)\s+(?:until|to\s+(?:deliver|arrive|ship))|"
    r"delivery\s+(?:date|time|eta|fee|cost|price|window)|"
    r"estimated\s+(?:delivery|arrival)|"
    r"lead\s+time|shipping\s+(?:time|cost|fee|rate|price|policy)|"
    # Bare Tidio triggers: "shipping", "delivery", "arrive"
    r"shipping|delivery|arrive|arrival|freight|"
    r"free\s+(?:shipping|delivery)|"
    r"(?:do\s+you|can\s+you|will\s+you)\s+(?:ship|deliver)\b|"
    r"(?:ship|deliver|shipping|delivery)\s+to\b|"
    r"guarantee\s+(?:by|before)|"
    r"(?:promise|guarantee)\b.{0,45}\b(?:reach|be\s+(?:here|there)|get\s+to)\b.{0,55}\b(?:by|before|next|this)\b|"
    r"before\s+(?:christmas|xmas|new\s*year|thanksgiving|father'?s\s+day|mother'?s\s+day|"
    r"black\s+friday|cyber\s+monday|holidays?)|"
    r"hawaii|alaska|guam"
    r")\b",
    re.IGNORECASE,
)

# --- Order status (post-purchase tracking) — route to order-status tool -----
_ORDER_STATUS_RE = re.compile(
    r"\b("
    # Prefer "tracking" / "track my …" — bare "track" would steal "L-track"/"SL-Track".
    r"tracking(?:\s+(?:number|my|#))?|"
    r"track\s+(?:number|my|order|package|shipment|#)|"
    r"where(?:'?s|\s+is)\s+my\s+(?:order|package|chair|shipment)|"
    r"when\s+will\s+my\s+(?:chair|order|package|shipment)\b.{0,30}\b(?:be\s+)?(?:delivered|shipped|arrive|here)|"
    r"why\s+can(?:not|'t)\s+i\s+track|"
    r"how\s+come\s+my\s+order|"
    r"(?:christmas|xmas|receiv\w*|where|when|track\w*|shipped|delivered).{0,40}(?:my|this)\s+order|"
    r"(?:my|this)\s+order.{0,50}(?:christmas|xmas|receiv\w*|where|when|track\w*|shipped|delivered)|"
    r"my\s+order\s+(?:hasn'?t|has\s+not|gasnt|hasnt|didn'?t|never)|"
    r"order\s+(?:#|number)\s*[a-z0-9]|"
    r"my\s+order\s+(?:status|update)|fedex|ups|usps|"
    r"in\s+transit"
    r")\b",
    re.IGNORECASE,
)

# --- Explicit request for a human ------------------------------------------
_HUMAN_RE = re.compile(
    r"\b("
    r"talk\s+to\s+(?:a\s+)?(?:human|person|representative|rep|agent|sales|someone)|"
    r"speak\s+(?:with|to)\s+(?:a\s+)?(?:human|person|rep|agent|sales|someone)|"
    r"(?:talk|speak|chat)\s+(?:with|to)\s+(?:(?:a|any)\s+)?(?:member\s+of\s+)?"
    r"(?:(?:your|the|our)\s+)?(?:sales|support|customer\s+service)\s+(?:team|staff|associate|adviser|advisor)|"
    r"connect\s+me\s+(?:(?:to|with)\s+(?:a\s+)?(?:human|person|rep|agent|sales|someone|somebody)|now)|"
    r"(?:have|get|ask)\s+(?:a\s+)?(?:someone|somebody|sales\s+(?:person|rep|representative)|person|rep|representative)\s+"
    r"(?:to\s+)?(?:call|phone|contact|follow\s*up)\b|"
    r"call\s+me|phone\s+me|human\s+please|(?:real|live)\s+(?:sales\s+)?(?:person|rep|representative|agent)|"
    r"have\s+feedback|feedback\s+for\s+you|"
    r"answer\s+my\s+question\s+above|question\s+above|"
    r"create\s+an?\s+invoice|need\s+an?\s+invoice|"
    r"this\s+is\s+ridiculous|"
    # Bare Tidio triggers
    r"agent|representative|human|"
    r"사람|상담원|담당자"
    r")\b",
    re.IGNORECASE,
)

_NEGATED_REQUEST_PREFIX = re.compile(
    r"\b(?:do\s+not|don't|dont|not|never|no)\s+"
    r"(?:(?:want|need|wish|intend|plan|ask(?:ing)?|request(?:ing)?)\s+(?:to\s+|for\s+)?)?"
    r"(?:an?\s+|the\s+)?$",
    re.I,
)

_POSITIVE_PURCHASE_RE = re.compile(
    r"\b(?:love\s+(?:it|this|my\s+chair|the\s+chair)|works?\s+(?:great|perfectly)|"
    r"(?:very\s+)?happy\s+with|thank\s+you|thanks)\b",
    re.I,
)

_EXISTING_ORDER_CHANGE_RE = re.compile(
    r"\border\s+change\b|"
    r"\b(?:upgrade|modify)\s+(?:my\s+)?order\b|"
    r"\bchange\s+(?:my\s+)?order\s+to\b|"
    r"\border\s+(?:upgrade|modification)\b|"
    r"forgot\s+(?:to\s+)?(?:add|choose|select)|"
    r"(?:add|upgrade|change|modify).{0,55}(?:white[\s-]*glove|delivery\s+(?:method|service)|"
    r"shipping\s+(?:address|method)|delivery\s+address)|"
    r"(?:white[\s-]*glove|delivery\s+address).{0,45}(?:add|change|upgrade|too\s+late)|"
    r"(?:change|switch|correct|update).{0,45}(?:colou?r|model|billing|invoice)|"
    r"(?:switch|change)\s+(?:it|the\s+chair)\s+to\s+(?:black|brown|beige|taupe|white|gray|grey)|"
    r"(?:change|switch|modify)\s+(?:(?:the|my)\s+)?(?:ordered|purchased)\s+chair|"
    r"(?:proof\s+of\s+purchase)",
    re.I,
)

_DIRECT_SPEC_QUESTION_RE = re.compile(
    r"\b(?:does|do|has|have|can|what|how|is|are|will)\b.{0,160}"
    r"\b(?:rollers?|heat(?:ing)?|airbags?|recline|capacity|dimensions?|weight|height|"
    r"wide|heavy|track|bluetooth|wifi|wi-fi|body\s+scann?(?:ing)?|colou?rs?|upholstery|leather|"
    r"app|voice\s+(?:control|commands?)|scann?(?:ing)?\s+(?:(?:my|your|the)\s+)?body|"
    r"cover|slipcover|accessory|ottoman|aromodule|seat\s+(?:depth|height|width|size)|"
    r"(?:open|closed)[\s-]*toe|foot\s*rest|arm\s*rests?|arms?\s+(?:come\s+off|detach\w*|remov\w*)|material)\b|"
    r"\b(?:foot|calf)\s+rollers?\s+(?:on|for)\b|"
    r"\b(?:cover|slipcover|accessory|ottoman|aromodule)\b.{0,40}\b(?:fit|compatible|work)\b|"
    r"\b(?:fit|compatible|work)\b.{0,40}\b(?:cover|slipcover|accessory|ottoman|aromodule)\b",
    re.I,
)

# --- Sales sub-intents -----------------------------------------------------
_PRICE_RE = re.compile(
    r"\b("
    r"price|cost|how\s+much|what'?s?\s+the\s+price|how\s+expensive|msrp|list\s+price|"
    r"cheapest|least\s+expensive|most\s+expensive|lowest\s+price|"
    r"가격|얼마"
    r")\b",
    re.IGNORECASE,
)

_STOCK_RE = re.compile(
    r"\b("
    r"in\s+stock|out\s+of\s+stock|available|availability|backorder|back\s+order|"
    r"restock(?:ed)?(?:\s+(?:date|eta|timing))?|"
    r"discontinued|still\s+made|still\s+sell(?:ing)?|"
    r"can\s+i\s+(?:buy|order)\s+(?:it|this|one)\s+(?:now|today)|"
    r"do\s+you\s+have\s+(?:it|this|one|the)\s+.*(?:in\s+stock|available)?|"
    r"재고|입고"
    r")\b",
    re.IGNORECASE,
)

_RECOMMEND_RE = re.compile(
    r"(?:"
    r"\b(?:"
    r"recommend|suggestion|which\s+(?:chair|model|product)|what\s+(?:chair|model).*should|"
    r"which\s+(?:product|one)\s+is\s+right|right\s+(?:chair|product|one)\s+for\s+me|"
    r"help\s+me\s+(?:pick|choose|decide|find|select)|"
    r"(?:pick|choose|recommend|find)\s+(?:(?:a|the|my)\s+)?(?:new|second|different|another)\s+chair|"
    r"(?:i|we)\s+(?:(?:do\s+not|don't)\s+)?(?:want|need|prefer|require)\s+(?:(?:a|an|the)\s+)?[2345]\s*d|"
    r"first[\s-]?time\s+buyer|best[\s-]?sellers?|most\s+popular|"
    r"looking\s+for\s+a(?:n)?\s+(?:chair|massage)|"
    r"best\s+chair(?:\s+for)?|good\s+chair\s+for|fit\s+for\s+me|good\s+for\s+(?:tall|short|back|neck)|"
    r"my\s+height|my\s+weight|i\s+am\s+\d+\s*(?:ft|feet|cm|kg|lb|lbs|pounds|inches|'|\"|tall)|"
    r"small\s+apartment|narrow\s+hallway|tight\s+space|"
    r"two\s+chairs|his\s+and\s+hers|his\s*[&/]\s*hers|\ba\s+couple\b|"
    r"for\s+my\s+office|chair\s+for.{0,16}office|"
    r"budget|추천"
    r")\b|"
    r"\b(?:not|don'?t|won'?t|can'?t|cannot)\b[^.;!?\d]{0,20}\b(?:spend|pay)\s+(?:more\s+than|over|above)\s*\$?\s*\d[\d,]{2,}|"
    # Budget bands only — never a bare "$1000 more than Costco".
    r"(?:^|[\s,])(?:under|around|about|near|max|up\s+to|below)\s*(?:\$|usd)?\s*\d{1,2}\s*k\b|"
    r"(?:^|[\s,])(?:under|around|about|near|max|up\s+to|below)\s*(?:\$|usd)?\s*\d{3,5}\b|"
    r"(?:^|[\s,])(?:budget|spend(?:ing)?)\s*(?:of|is|around|under|about)?\s*(?:\$|usd)?\s*\d{3,5}\b|"
    r"(?:^|[\s,])\$\s*\d{1,2}\s*k\b"
    r")",
    re.IGNORECASE,
)

_COMPARE_RE = re.compile(
    r"\b("
    r"compare|comparison|difference(?:\s+between)?|vs\.?|versus|"
    r"which\s+is\s+better|better\s+than|"
    r"(?:deciding|choosing|decide|choose|torn|debating|better|best)\s+between|"
    r"which\s+(?:chair|one|model)\s+is\s+(?:the\s+)?better|which\s+is\s+the\s+better|"
    r"비교|차이"
    r")\b",
    re.IGNORECASE,
)

_SPECS_RE = re.compile(
    r"\b("
    r"spec(?:s|ification)?|features?|dimensions?|sizes?|weight\s+capacity|weight\s+limit|"
    r"max(?:imum)?\s+user\s+weight|user\s+weight|how\s+wide|how\s+heavy|"
    r"shipping\s+weight|boxed\s+(?:size|weight|dimensions)|chair\s+weight|"
    r"how\s+much.{0,48}\bweigh|"
    r"recline|width|height\s+range|track\s+type|s-?track|l-?track|sl-?track|zero\s+gravity|"
    r"3d|4d|airbags?|heat(?:ing|er)?|foot\s+rollers?|calf\s+rollers?|bluetooth|"
    r"app\s+control|\bapp\b|voice\s+(?:control|commands?)|"
    r"scann?(?:ing)?\s+(?:(?:my|your|the)\s+)?body|"
    r"wi[\s-]?fi|body\s+scann?(?:ing)?|colou?rs?|leather|upholstery|"
    r"cover|slipcover|accessory\s+fit|(?:ai\s+)?health\s*pro|"
    r"seat(?:ing)?\s+(?:depth|height|width|size|dimensions?|material)|(?:open|closed)[\s-]*toe|"
    r"arm\s*rests?|arms?\s+(?:come\s+off|detach\w*|remov\w*)|material|"
    r"what\s+height|(?:max(?:imum)?|min(?:imum)?|user)\s+height|height\b.{0,30}\baccommodat\w*"
    r")\b",
    re.IGNORECASE,
)

_INTENSITY_RE = re.compile(
    r"\b("
    r"intensity|(?:massage\s+)?strong|(?:massage\s+)?strength|"
    r"massage\s+power|powerful|"
    r"(?:massage\s+)?deep|(?:massage\s+)?hard|(?:massage\s+)?soft|"
    r"gentle\s+massage|firm\s+massage"
    r")\b",
    re.IGNORECASE,
)

# Electrical / outlet questions must not collide with massage "power".
_ELECTRICAL_POWER_RE = re.compile(
    r"voltage|special\s+outlet|what\s+outlet|"
    r"(?:110|120|220|240)\s*v(?:olts?)?|"
    r"\d{2,3}\s*hz|"
    r"power\s+input|ac\s+(?:power|input|voltage)|"
    r"supports?\s+(?:both\s+)?(?:\d+\s*v|120|240)",
    re.IGNORECASE,
)

# --- Body-fit hints — treat as strong recommend signal -----------------------
# When a message mentions height / weight / body-part cues, the customer is
# almost always asking us to recommend a chair for *their* body (even if the
# same sentence also mentions "strong" or "deep" massage). Without this
# override "I'm 5'5", 200 pounds and prefer strong massage" was being
# labelled `intensity`, so the recommend flow never ran.
_BODY_FIT_RE = re.compile(
    r"("
    # Height patterns: 5'5, 6 ft 2, 6 feet, 6'2", 175 cm
    r"\b\d\s*(?:'|ft|feet|foot)\s*\d{0,2}\s*(?:\"|in|inches)?|"
    r"\b\d{3}\s*cm\b|"
    # Weight patterns: 200 lb, 200 lbs, 200 pounds, 90 kg
    r"\b\d{2,3}\s*(?:lb|lbs|pound|pounds|kg)\b|"
    # "I'm 6", "I am 5'5", "im 200 lb"
    r"\bi(?:\s*am|'m|m)\s+\d+|"
    # Body-part cues typical of "recommend a chair for my …"
    r"\b(?:back|neck|shoulder|shoulders|lower\s+back|hip|hips|calf|calves|"
    r"foot|feet|hamstring|hamstrings|glute|glutes|buttock|buttocks|"
    r"sciatica|scoliosis|posture)\b|"
    r"\bmy\s+(?:height|weight|back|neck|shoulders?|posture|body)\b|"
    r"\b(?:tall|petite|short|large|big\s+guy)\b"
    r")",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Korean substring lookup — `\b` doesn't work between CJK chars, so we do a
# plain "in text" check for the few tokens we care about.
# ---------------------------------------------------------------------------

_KOREAN_INTENT_TOKENS: tuple[tuple[str, str], ...] = (
    # 1) Guardrails first — a cancel or warranty message must never fall through.
    ("고장", INTENT_WARRANTY_REDIRECT),
    ("수리", INTENT_WARRANTY_REDIRECT),
    ("불량", INTENT_WARRANTY_REDIRECT),
    ("워런티", INTENT_WARRANTY_REDIRECT),
    ("보증", INTENT_WARRANTY_REDIRECT),
    ("환불", INTENT_CANCEL_REFUND),
    ("취소", INTENT_CANCEL_REFUND),
    ("반품", INTENT_CANCEL_REFUND),
    ("할인", INTENT_DISCOUNT),
    ("쿠폰", INTENT_DISCOUNT),
    ("프로모", INTENT_DISCOUNT),
    ("배송", INTENT_ETA_SHIPPING),
    ("택배", INTENT_ETA_SHIPPING),
    ("상담원", INTENT_HUMAN),
    ("담당자", INTENT_HUMAN),
    ("사람 연결", INTENT_HUMAN),
    # 2) Specific-first for sales sub-intents so a mixed sentence like
    #    "세기가 얼마나 세나요" is labelled intensity rather than price.
    ("세기", INTENT_INTENSITY),
    ("강도", INTENT_INTENSITY),
    ("코스트코", INTENT_DISCOUNT),
    ("왜 더 비싸", INTENT_DISCOUNT),
    ("비교", INTENT_COMPARE),
    ("차이", INTENT_COMPARE),
    ("재고", INTENT_STOCK),
    ("입고", INTENT_STOCK),
    ("추천", INTENT_RECOMMEND),
    ("가격", INTENT_PRICE),
    ("얼마", INTENT_PRICE),
)


def _korean_intent(text: str) -> Optional[str]:
    for token, label in _KOREAN_INTENT_TOKENS:
        if token in text:
            return label
    return None


# ---------------------------------------------------------------------------
# Decision object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SalesIntent:
    """Classifier output.

    Attributes
    ----------
    label:
        One of the ``INTENT_*`` constants above.
    confidence:
        ``"high"`` when a strong regex hit, ``"medium"`` for keyword-only
        matches, ``"low"`` for greetings, ``"none"`` for empty input.
    handoff:
        True when the AI must not answer directly — a human or the warranty
        chat has to take over.
    """

    label: str
    confidence: str = "medium"
    handoff: bool = False
    matched_terms: tuple[str, ...] = ()

    @property
    def is_handoff(self) -> bool:
        return self.handoff or self.label in HANDOFF_INTENTS


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


def _matched(pattern: re.Pattern, text: str) -> tuple[str, ...]:
    return tuple(m.group(0).strip().lower() for m in pattern.finditer(text))


def _requested_matches(pattern: re.Pattern, text: str) -> tuple[str, ...]:
    """Skip only locally negated requests; defects such as 'not working' remain intact."""
    return tuple(
        match.group(0).strip().lower()
        for match in pattern.finditer(text)
        if not _NEGATED_REQUEST_PREFIX.search(text[max(0, match.start() - 70):match.start()])
        and not re.search(
            r"\b(?:not|no)\s+(?:(?:a|an|the)\s+)?(?:repair|warranty|defect)"
            r"(?:\s+(?:claim|issue|problem))?\s+(?:or|and)\s+(?:(?:a|an|the)\s+)?$",
            text[max(0, match.start() - 85):match.start()], re.I,
        )
    )


def looks_like_price_gap(text: str) -> bool:
    """True when the shopper is comparing our price to Costco/Amazon/etc."""
    return bool(_PRICE_GAP_RE.search(text or ""))


_PRICE_MATCH_RE = re.compile(
    r"\bprice[\s-]*match(?:es|ed|ing)?\b|"
    r"\bmatch\s+(?:(?:a|the|that|this|their|its|competitor'?s?|other|lower)\s+)?(?:price|deal|offer)s?\b|"
    r"\b(?:beat|honou?r)\s+(?:(?:a|the|that|this|their)\s+)?(?:price|deal|offer)s?\b|"
    r"\bprice\s+guarantee\b",
    re.I,
)
_RETAILER_RE = re.compile(rf"\b(?:{_RETAILERS})\b", re.I)
_SEEN_PRICE_RE = re.compile(
    r"\b(?:i\s+am|i'?m|we\s+are|we'?re)\s+(?:showing|seeing|getting|finding)\s+(?:it\s+(?:for|at)\s+)?\$\s*\d|"
    r"\b(?:i|we)\s+(?:saw|see|found|find)\b[^.!?]{0,60}\b(?:for|at)\s+\$\s*\d|"
    r"\b(?:it|cart|page|site|website|checkout|listing|ad)\s+(?:shows?|says|is\s+showing|lists?)\s+\$\s*\d|"
    r"\b(?:is|are)\s+only\s+\$\s*\d",
    re.I,
)


def looks_like_price_match(text: str) -> bool:
    """A price-match request or a lower price seen somewhere else."""
    raw = (text or "").replace("’", "'")
    return bool(_PRICE_MATCH_RE.search(raw) or _RETAILER_RE.search(raw) and looks_like_price_gap(raw))


def seen_price_mention(text: str) -> Optional[str]:
    """The dollar amount a shopper says they saw, e.g. ``$2,799``."""
    raw = (text or "").replace("’", "'")
    if not (_SEEN_PRICE_RE.search(raw) or looks_like_price_match(raw)):
        return None
    amount = re.search(r"\$\s*(\d{1,2},?\d{3}|\d{3,5})(?:\.\d{2})?\b", raw)
    if amount is None:
        return None
    return f"${int(amount.group(1).replace(',', '')):,}"


_BARE_DOLLAR_TERM = re.compile(r"^\$?\s*\d[\d,]{2,5}$")


def recommend_matched_dollar_only(matched_terms: tuple[str, ...]) -> bool:
    """True when recommend fired only because a $amount looked like a budget."""
    if not matched_terms:
        return False
    return all(_BARE_DOLLAR_TERM.fullmatch((term or "").strip()) for term in matched_terms)


def _prepurchase_policy_topic(text: str) -> Optional[str]:
    """Imported lazily so ``sales_policy`` can import intent labels."""
    from sales_policy import detect_topic

    return detect_topic(text)


# "receipt" is often mistyped ("receipyt", "reciept"); "my receipt" is itself an existing order.
_ORDER_DOCUMENT_RE = re.compile(r"\b(?:invoices?|rec(?:ei|ie|e|i)p?y?ts?)\b", re.I)
_MY_ORDER_DOCUMENT_RE = re.compile(
    r"\b(?:my|our)\s+(?:order\s+)?(?:invoices?|rec(?:ei|ie|e|i)p?y?ts?)\b|"
    r"\b(?:copy|duplicate|resend|re-send|another)\s+(?:of\s+)?(?:my|the|our)?\s*(?:invoices?|rec(?:ei|ie|e|i)p?y?ts?)\b",
    re.I,
)


def classify(text: str) -> SalesIntent:
    """Classify a customer message into a sales intent.

    The order below is critical — guardrail intents are checked first so a
    single message like *"my chair is broken and how much is the OS-Pro 4D?"*
    is routed to warranty (not price), which is the safe behavior.
    """
    raw = (text or "").strip().replace("’", "'")
    if not raw:
        return SalesIntent(label=INTENT_UNCLEAR, confidence="none")

    from sales_policy import is_post_purchase, reports_owned_chair_problem

    if (
        is_post_purchase(raw)
        and _POSITIVE_PURCHASE_RE.search(raw)
        and not re.search(
            rf"\?|{_WARRANTY_DEFECT_VERBS}|"
            r"\b(?:but|however|except|problem|issue|need|refund|cancel|warranty|"
            r"repair|replacement|manual|defect|damaged|error|tracking|delivery)\b",
            raw,
            re.I,
        )
        and not _requested_matches(_PARTS_TECHNICIAN_RE, raw)
        and not _requested_matches(_HUMAN_RE, raw)
    ):
        return SalesIntent(
            label=INTENT_GREETING,
            confidence="high",
            matched_terms=("positive_feedback",),
        )

    cancellation_hits = _requested_matches(_CANCEL_REFUND_RE, raw)
    explicit_cancellation = any(
        not re.fullmatch(r"(?:switch|change|modify)\s+my\s+order", term, re.I)
        for term in cancellation_hits
    )
    if _ORDER_DOCUMENT_RE.search(raw) and (is_post_purchase(raw) or _MY_ORDER_DOCUMENT_RE.search(raw)):
        return SalesIntent(label=INTENT_ORDER_STATUS, confidence="high", handoff=True,
                           matched_terms=("order_document",))
    order_change_hits = _requested_matches(_EXISTING_ORDER_CHANGE_RE, raw)
    explicit_order_change = bool(
        re.search(
            r"\border\s+change\b|\b(?:upgrade|modify)\s+(?:my\s+)?order\b|"
            r"\bchange\s+(?:my\s+)?order\s+to\b|\border\s+(?:upgrade|modification)\b",
            raw,
            re.I,
        )
    )
    if (
        order_change_hits
        and not explicit_cancellation
        and (is_post_purchase(raw) or explicit_order_change)
    ):
        return SalesIntent(
            label=INTENT_ORDER_CHANGE,
            confidence="high",
            handoff=True,
            matched_terms=("existing_order_change",),
        )

    from sales_owner_cases import (asks_for_broken_part, asks_for_manager, asks_warranty_terms_before_buying,
                                   compares_with_warranty_wish, existing_order_case, is_placing_order,
                                   negotiates_before_buying, reports_owner_fault)

    from sales_plain_questions import PERSON_REQUEST_RE, asks_for_discount, asks_for_part

    if not cancellation_hits:
        order_case = existing_order_case(raw)
        if asks_for_broken_part(raw) or asks_for_part(raw):
            return SalesIntent(label=INTENT_PARTS_TECHNICIAN, confidence="high", handoff=True,
                               matched_terms=("broken_part_request",))
        # "My order arrived and the remote is not working" is the fault, not the order.
        if reports_owner_fault(raw):
            return SalesIntent(label=INTENT_WARRANTY_REDIRECT, confidence="high", handoff=True,
                               matched_terms=("reported_owner_fault",))
        if order_case and not reports_product_fault(raw) and not reports_owned_chair_problem(raw):
            label = {"cancel_refund": INTENT_CANCEL_REFUND, "order_change": INTENT_ORDER_CHANGE,
                     "price_adjust": INTENT_ORDER_CHANGE}.get(order_case, INTENT_ORDER_STATUS)
            return SalesIntent(label=label, confidence="high", handoff=True, matched_terms=("existing_" + order_case,))
        if asks_for_manager(raw):
            return SalesIntent(label=INTENT_HUMAN, confidence="high", handoff=True, matched_terms=("manager_request",))

    if not cancellation_hits and reports_product_fault(raw):
        return SalesIntent(label=INTENT_WARRANTY_REDIRECT, confidence="high",
                           handoff=True, matched_terms=("reported_part_failure",))

    # 0) Pre-purchase policy questions ("what's your return policy?", "how long
    #    is the warranty?", "how much is shipping?"). These have published
    #    answers and must be handled before the guardrails below, which would
    #    otherwise send a shopper to the Warranty Department. `detect_topic`
    #    returns None the moment the message mentions an existing order or
    #    chair, so post-purchase messages still fall through to the guardrails.
    human_hits = _requested_matches(_HUMAN_RE, raw) or _requested_matches(PERSON_REQUEST_RE, raw)
    if asks_for_discount(raw, first=True) and not is_post_purchase(raw):
        return SalesIntent(label=INTENT_DISCOUNT, confidence="high", handoff=True, matched_terms=("discount_request",))
    from sales_policy import asks_how_to_clean, asks_warranty_transfer

    if asks_how_to_clean(raw):
        return SalesIntent(label=INTENT_PREPURCHASE_POLICY, confidence="high", matched_terms=("maintenance",))
    from sales_wanted_features import wanted_width

    if wanted_width(raw) is not None and not is_post_purchase(raw):
        return SalesIntent(label=INTENT_RECOMMEND, confidence="high", matched_terms=("chair_width",))
    if asks_warranty_transfer(raw):
        return SalesIntent(label=INTENT_PREPURCHASE_POLICY, confidence="high", matched_terms=("warranty_terms",))
    policy_topic = _prepurchase_policy_topic(raw)
    if policy_topic:
        # A requested callback is the task even when the reason mentions a
        # shipping policy. Medical eligibility still gets its clinical caution.
        if human_hits and policy_topic != "limits":
            return SalesIntent(
                label=INTENT_HUMAN,
                confidence="high",
                handoff=True,
                matched_terms=human_hits,
            )
        return SalesIntent(
            label=INTENT_PREPURCHASE_POLICY,
            confidence="high",
            matched_terms=(policy_topic,),
        )

    # 1) Cancel / refund / return → warranty team (silent AI). Highest priority
    #    because a message like "I want to cancel my broken chair" must not
    #    fall into the defect flow.
    hits = cancellation_hits
    if hits:
        return SalesIntent(
            label=INTENT_CANCEL_REFUND,
            confidence="high",
            handoff=True,
            matched_terms=hits,
        )

    # 2) Parts / technician requests. Checked *before* generic warranty so a
    #    phrase like "dispatch a repair tech" is labeled parts_technician
    #    rather than the broader warranty bucket.
    hits = _requested_matches(_PARTS_TECHNICIAN_RE, raw)
    if hits:
        return SalesIntent(
            label=INTENT_PARTS_TECHNICIAN,
            confidence="high",
            handoff=True,
            matched_terms=hits,
        )

    # 3) Warranty / defect / already-purchased problems → warranty chat.
    # Neither "my chair is" nor "broken" on either end of a negated fault
    # description should override an otherwise unrelated shopping question.
    # "Price and warranty for Model X" is shopping policy, not a claim.
    shopping_price_and_warranty = bool(
        _PRICE_RE.search(raw)
        and re.search(r"\bwarrant", raw, re.I)
        and not is_post_purchase(raw)
        and not reports_owned_chair_problem(raw)
        and not reports_product_fault(raw)
    )
    warranty_text = _NEGATED_FAULT_STATE_RE.sub(" ", raw)
    warranty_text = _TITLE_WARRANTY_TERM_RE.sub(" ", warranty_text)
    warranty_text = _NON_CHAIR_NOT_WORKING_RE.sub(" ", warranty_text)
    hits = _requested_matches(_WARRANTY_REDIRECT_RE, warranty_text)
    if (shopping_price_and_warranty or compares_with_warranty_wish(raw)
            or negotiates_before_buying(raw)) and set(hits) <= {"warranty"}:
        hits = ()
    if hits and asks_warranty_terms_before_buying(raw) and not reports_owned_chair_problem(raw):
        # Someone still deciding asks what the coverage is; there is no claim to submit.
        return SalesIntent(label=INTENT_PREPURCHASE_POLICY, confidence="high", matched_terms=("warranty_terms",))
    if hits or reports_owned_chair_problem(raw):
        return SalesIntent(
            label=INTENT_WARRANTY_REDIRECT,
            confidence="high",
            handoff=True,
            matched_terms=hits or ("owner_service_request",),
        )

    # 4) Discount / promo / competitor price-gap → specialist. Never treat
    #    "$1000 more than Costco" as a recommend budget.
    hits = (_matched(_DISCOUNT_RE, raw) or _matched(_PRICE_GAP_RE, raw)
            or (("discount_request",) if asks_for_discount(raw) else ()))
    if hits:
        return SalesIntent(
            label=INTENT_DISCOUNT,
            confidence="high",
            handoff=True,
            matched_terms=hits,
        )

    # 5) Order status (post-purchase tracking) — before bare shipping/delivery
    #    triggers so "FedEx delivery for my order" stays order_status.
    hits = _matched(_ORDER_STATUS_RE, raw)
    if hits and not is_placing_order(raw):
        return SalesIntent(
            label=INTENT_ORDER_STATUS,
            confidence="high",
            handoff=True,
            matched_terms=hits,
        )

    # An explicit person/callback request takes precedence over an ETA mention;
    # cancellation, repairs, and order status above retain their specialist route.
    if human_hits:
        return SalesIntent(
            label=INTENT_HUMAN,
            confidence="high",
            handoff=True,
            matched_terms=human_hits,
        )

    # 6) ETA / delivery date promise → Warranty Department redirect.
    # An in-stock question that also asks lead time is still a catalog question.
    hits = _matched(_ETA_SHIPPING_RE, raw)
    if hits and not re.search(r"\b(?:in\s+stock|out\s+of\s+stock)\b", raw, re.I):
        return SalesIntent(
            label=INTENT_ETA_SHIPPING,
            confidence="high",
            handoff=True,
            matched_terms=hits,
        )

    # 8) Greetings — friendly but no auto-recommendation.
    if _is_greeting(raw):
        return SalesIntent(label=INTENT_GREETING, confidence="low")

    # 9) Sales sub-intents — priority: price > stock > compare > recommend
    #    > intensity > specs. This mirrors what customers actually ask when
    #    they combine signals ("how much is the OS-Pro Maestro?" → price).
    # "What models in the under 2K price range would work for me" is a search with a budget.
    price_text = raw
    if re.search(r"\b(?:what|which|any)\s+(?:\w+\s+)?(?:models?|chairs?|options?|ones?)\b", raw, re.I) and re.search(
            r"\b(?:work|fit|good|right|best|suit\w*)\s+(?:for\s+)?(?:me|my|someone|a\s+person)\b", raw, re.I):
        price_text = re.sub(r"\bprice\s+(?:range|point)\b", " ", raw, flags=re.I)
    price_hits = _matched(_PRICE_RE, price_text)
    stock_hits = _matched(_STOCK_RE, raw)
    compare_hits = _matched(_COMPARE_RE, raw)
    if compare_hits and re.search(r"\bmakes?\s+(?:the\s+most|a|any|much\s+of\s+a|a\s+big|the\s+biggest)\s+difference\b", raw, re.I) \
            and not re.search(r"\bdifference\s+between\b|\bcompar\w*|\bvs\.?\b|\bversus\b|\bbetter\s+than\b", raw, re.I):
        compare_hits = ()
    recommend_hits = _matched(_RECOMMEND_RE, raw)
    body_fit_hits = _matched(_BODY_FIT_RE, raw)
    intensity_hits = () if _ELECTRICAL_POWER_RE.search(raw) else _matched(_INTENSITY_RE, raw)
    specs_hits = _matched(_SPECS_RE, raw)

    if price_hits:
        # "how much does it weigh" is a spec, not a storefront price.
        if re.search(
            r"how\s+much.{0,48}\bweigh|"
            r"\b(?:chair|product|shipping|boxed)\s+weight\b|"
            r"how\s+heavy",
            raw,
            re.I,
        ):
            return SalesIntent(
                label=INTENT_SPECS,
                confidence="medium",
                matched_terms=specs_hits or price_hits,
            )
        return SalesIntent(label=INTENT_PRICE, confidence="high", matched_terms=price_hits)
    if stock_hits:
        return SalesIntent(label=INTENT_STOCK, confidence="high", matched_terms=stock_hits)
    if compare_hits:
        return SalesIntent(label=INTENT_COMPARE, confidence="high", matched_terms=compare_hits)
    # Real fit signals (height/weight/"I'm 6'") — not product-feature words like
    # "foot rollers", "calf rollers", or "scan my body" on a Does-it-have ask.
    real_body_fit = bool(
        body_fit_hits
        and re.search(
            r"\b\d\s*(?:'|ft|feet|foot)\s*\d{0,2}|"
            r"\b\d{2,3}\s*(?:lb|lbs|pound|pounds|kg)\b|"
            r"\bi(?:\s*am|'m|m)\s+\d+|"
            r"\bmy\s+(?:height|weight|back|neck|shoulders?|posture)\b|"
            r"\b(?:tall|petite|short|large|big\s+guy)\b|"
            r"\b(?:sciatica|scoliosis|posture)\b|"
            r"\b(?:lower\s+back|hamstring|glute|buttock)s?\b",
            raw,
            re.I,
        )
    )
    if specs_hits and _DIRECT_SPEC_QUESTION_RE.search(raw) and not real_body_fit:
        # Fact questions about a named feature beat a weak "which chair" match.
        return SalesIntent(label=INTENT_SPECS, confidence="high", matched_terms=specs_hits)
    if intensity_hits and not recommend_hits and re.search(r"\?|\b(?:can|does|how|what|adjust|settings?)\b", raw, re.I):
        return SalesIntent(label=INTENT_INTENSITY, confidence="high", matched_terms=intensity_hits)
    # Body-fit cues (height/weight/body-part) win over intensity — a customer
    # who shares physical details wants a recommendation, not a lecture on
    # massage strength.
    body_fit_for_recommend = body_fit_hits if (
        real_body_fit
        or (body_fit_hits and not (specs_hits and _DIRECT_SPEC_QUESTION_RE.search(raw)))
    ) else ()
    if recommend_hits or body_fit_for_recommend:
        if looks_like_price_gap(raw):
            return SalesIntent(
                label=INTENT_DISCOUNT,
                confidence="high",
                handoff=True,
                matched_terms=_matched(_PRICE_GAP_RE, raw) or recommend_hits,
            )
        return SalesIntent(
            label=INTENT_RECOMMEND,
            confidence="high",
            matched_terms=recommend_hits + body_fit_for_recommend,
        )
    if intensity_hits:
        return SalesIntent(
            label=INTENT_INTENSITY, confidence="high", matched_terms=intensity_hits
        )
    if specs_hits:
        return SalesIntent(label=INTENT_SPECS, confidence="medium", matched_terms=specs_hits)

    # Korean fallback — needed because `\b` doesn't fire between CJK word chars.
    korean_label = _korean_intent(raw)
    if korean_label is not None:
        return SalesIntent(
            label=korean_label,
            confidence="medium",
            handoff=korean_label in HANDOFF_INTENTS,
        )

    return SalesIntent(label=INTENT_UNCLEAR, confidence="low")


# ---------------------------------------------------------------------------
# Handoff copy — kept next to the classifier so refusals are consistent.
# ---------------------------------------------------------------------------


def _phone_directory() -> str:
    try:
        from config import department_phone_directory

        return department_phone_directory()
    except ImportError:
        return (
            "**Sales (delivery & orders):** +1-888-848-2630 ext. 2\n"
            "**Warranty (setup & defects):** +1-888-848-2630 ext. 3"
        )


def _sales_phone() -> str:
    try:
        from config import SALES_PHONE

        return SALES_PHONE
    except ImportError:
        return "+1-888-848-2630 ext. 2"


_WARRANTY_SERVICE_CONTACT = (
    "Our **Warranty Department** handles chair faults, technical support, and replacement parts. "
    "Please email **service@osakititan.com** with your chair model, a description of the issue, "
    "and your order number or proof of purchase if available.\n\n"
    f"{_phone_directory()}\n"
    "\nYou can also submit a service request at "
    "https://titanchair.freshdesk.com/support/home. "
    "The team will review the issue and any applicable coverage; this chat has not approved a repair or replacement."
)

_WARRANTY_SUBMIT_OFFER = (
    "I can send this to our **Warranty team** for review. "
    "This does **not** approve a repair, replacement, or parts shipment.\n\n"
    "Would you like me to submit it?"
)

_WARRANTY_SUBMIT_EMAIL_ASK = (
    "Please share the **email** we should attach to the Warranty review request "
    "(order number helps if you have it).\n\n"
    "Submitting only asks the team to review the case — it does **not** approve a repair or replacement."
)

_WARRANTY_SUBMIT_SAVED = (
    "Thanks — your Warranty review request is **saved** with this chat. "
    "A team member has **not** confirmed receipt, and this chat has **not** approved a repair or replacement.\n\n"
    f"{_phone_directory()}\n"
    "\nYou can also follow up at **service@osakititan.com** or "
    "https://titanchair.freshdesk.com/support/home."
)

_SALES_DELIVERY_CONTACT = (
    "I can't look up live tracking or promise a delivery date from this chat.\n"
    "\n"
    f"For **delivery and order status**, please call **sales** at {_sales_phone()}.\n"
    "\n"
    f"{_phone_directory()}"
)

_AGENT_CONNECT = (
    "I've requested a sales specialist for you. A team member has not yet confirmed they have joined, "
    "so share your **email** if you'd like a follow-up, or call **sales** now.\n\n"
    f"{_phone_directory()}"
)

_AGENT_CONNECT_CANCEL = (
    "A **Sales agent** must review cancellation, return, and refund requests. "
    "Please provide your **order number** and **checkout email**. "
    "No order has been canceled and no return or refund has been approved by this chat.\n\n"
    f"{_phone_directory()}"
)


def warranty_submit_offer_message(*, prior: str = "") -> str:
    """Ask before creating a Warranty review request from Sales."""
    lead = (prior or "").strip()
    if lead:
        return f"{lead}\n\n{_WARRANTY_SUBMIT_OFFER}"
    return _WARRANTY_SUBMIT_OFFER


def warranty_submit_email_ask_message() -> str:
    return _WARRANTY_SUBMIT_EMAIL_ASK


def warranty_submit_saved_message() -> str:
    return _WARRANTY_SUBMIT_SAVED


def warranty_self_serve_contact_message() -> str:
    return _WARRANTY_SERVICE_CONTACT


def _eta_handoff_message(text: str) -> str:
    """Published lead time, then the refusal to promise a date or look up an order."""
    raw = text or ""
    owned = bool(re.search(
        r"\b(?:my\s+(?:chair|order|package|shipment)|already\s+ordered|i\s+(?:just\s+)?ordered|tracking)\b",
        raw,
        re.I,
    ))
    if owned:
        return _SALES_DELIVERY_CONTACT
    if re.search(r"\bwhite[- ]?glove\b|\bstairs?\b|\bfloor\b", raw, re.I):
        from sales_policy import white_glove_fee_facts

        lead = (
            "White Glove (brought inside and assembled) currently takes **up to 3 weeks**. "
            "Standard curbside is **up to 2 weeks**. "
            f"{white_glove_fee_facts()} "
            "Crews cannot move furniture. "
            "I can't promise a calendar date, a holiday arrival, or that a specific floor is possible."
        )
    else:
        lead = (
            "Standard curbside delivery currently takes **up to 2 weeks**, and White Glove "
            "(brought inside and assembled) **up to 3 weeks**. "
            "I can't promise a specific calendar date or a holiday arrival from this chat."
        )
    return f"{lead}\n\n{_SALES_DELIVERY_CONTACT}"


def handoff_message(intent: SalesIntent, *, customer_text: str = "") -> Optional[str]:
    """Return the safe, non-committal reply for a handoff intent.

    OsakiUSA Sales (Tidio) policy:
      - Never invent discount % or shipping ETAs in this chat.
      - Defect / parts / technician → ask to submit a Warranty review (no approval).
      - Delivery date / tracking / order status → sales phone (ext. 2).
      - Cancel / refund / return → sales agent.
      - Discount / explicit human request → sales agent (email capture).
    """
    label = intent.label
    if label == INTENT_ORDER_STATUS and 'order_document' in intent.matched_terms:
        return ("Sales can help locate an invoice or receipt for your existing order. "
                "Please provide your **order number** and **checkout email**. "
                "This chat has not retrieved or issued an invoice.\n\n" + _phone_directory())
    if label == INTENT_ETA_SHIPPING:
        return _eta_handoff_message(customer_text)
    if label == INTENT_ORDER_STATUS:
        return _SALES_DELIVERY_CONTACT
    if label in (
        INTENT_WARRANTY_REDIRECT,
        INTENT_PARTS_TECHNICIAN,
    ):
        return warranty_submit_offer_message()
    if label == INTENT_CANCEL_REFUND:
        return _AGENT_CONNECT_CANCEL
    if label == INTENT_ORDER_CHANGE:
        return (
            "Sales needs to check whether the requested change can still be added to your existing order. "
            "Please share your **order number** and **email** so the team can review it. "
            "No delivery upgrade or order change has been confirmed by this chat.\n\n"
            f"{_phone_directory()}"
        )
    if label == INTENT_DISCOUNT:
        return _AGENT_CONNECT
    if label == INTENT_HUMAN:
        return (
            "I've requested a sales specialist for you. A team member has not yet confirmed they have joined, "
            "so share your **email** (and optionally a phone number) if you'd like a follow-up, or call **sales** now.\n\n"
            f"{_phone_directory()}"
        )
    return None
