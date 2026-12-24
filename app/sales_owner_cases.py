"""Messages from someone who already has an order or a chair.

Customers rarely write "my order status" or "my chair is not working". They write
"ordered a chair on nov 20", "fault 24", or "chair making loud noise". These readers
name the case so it reaches the order or Warranty answer instead of a spec sheet, the
recommendation interview or the menu. Shopping and "what if" questions are left alone.
"""
from __future__ import annotations

import re
from typing import Optional

# "If I ordered today", "before I buy", "can I order": nothing has been bought yet.
_NOT_YET_BOUGHT_RE = re.compile(
    r"\b(?:if|when|once|before|after|suppose|in\s+case|unless)\s+(?:i|we|you|an?\s+order|the\s+order|my\s+order|this)\b|"
    r"\b(?:thinking\s+(?:of|about)|planning\s+(?:to|on)|looking\s+to|interested\s+in|about\s+to|ready\s+to|want(?:ing)?\s+to|"
    r"would\s+like\s+to|like\s+to)\s+(?:buy\w*|purchas\w*|order\w*|get(?:ting)?)\b|"
    r"\b(?:i'?m|i\s+am|im)\s+(?:buying|purchasing)\b",
    re.I,
)
_BOUGHT_RE = re.compile(
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:just\s+|already\s+|recently\s+|accidentally\s+)*(?:bought|purchased|ordered|received|got)\b|"
    r"\b(?:just|recently|already)\s+(?:bought|purchased|ordered|received|got)\b|"
    r"^\W*(?:(?:hi|hello|hey|good\s+\w+)\W+)?(?:bought|purchased|ordered|received)\b|"
    r"\b(?:purchased|bought|ordered)\s+(?:product|chair|unit)\b|"
    r"\b(?:our|my)\s+(?:new\s+)?(?:massage\s+)?chair\s+(?:was|got|has\s+been)\s+delivered\b|\bchair\s+delivered\b",
    re.I,
)
_HAVE_CHAIR_RE = re.compile(
    r"\b(?:my|our)\s+(?:\w+\s+){0,4}(?:chair|osaki|titan|unit|ai|recliner)\b|"
    r"\b(?:i|we)(?:'ve\s+got|\s+have|\s+own)\s+(?:here\s+)?(?:a|an|the|this|one|our|my|osaki|titan)\b|\bi\s+have\s+here\b",
    re.I,
)

# --- Faults -------------------------------------------------------------------

_PART = (
    r"(?:chairs?|unit|massag\w*|(?:foot|feet|calf|leg|back|neck)?\s*(?:rollers?|toller)|remote|tablet|screen|touch\s*screen|heat\w*|air\s*bags?|"
    r"motor|speakers?|foot\s*rest|leg\s*rest|recliner?|bluetooth|power|arm\s*rest)"
)
_FAULT_CODE_RE = re.compile(
    r"\b(?:fault|error|err)\s*(?:codes?|messages?|numbers?|no\.?)?\s*[:#-]?\s*\d{1,3}\b|"
    r"\b(?:error|fault)\s+(?:codes?|messages?)\b|\b(?:error|fault)\s+\d+\s+(?:code|message)\b|^\W*(?:fault|error)\W*$",
    re.I,
)
# A failed page, card or code is not a chair fault.
_NOT_CHAIR_RE = re.compile(
    r"\b(?:web\s*site|site|page|checkout|cart|card|payment|pay|coupon|promo\w*|discount|code\s+they|email|link|phone\s+(?:line|number))\b", re.I,
)
_NOISE_RE = re.compile(
    r"\b(?:making|makes|started\s+making|has|hear)\s+(?:(?:a|an|some|this|that|really|very|so|much)\s+)*"
    r"(?:loud|weird|strange|odd|funny|terrible|awful|bad|clicking|grinding|squeak\w*|knocking|popping|rattling)\s+"
    r"(?:\w+\s+){0,2}(?:noises?|sounds?)\b|\bchair\s+(?:is\s+)?(?:making|squeak\w*|grinding|rattling)\b|"
    r"\b(?:my|our)\s+(?:\w+\s+){0,3}chair\s+makes\s+(?:\w+\s+){0,2}(?:noises?|sounds?)\b",
    re.I,
)
_NOT_WORKING_RE = re.compile(
    rf"\b{_PART}\b[^.!?;]{{0,60}}?\b(?:won'?t|will\s+not|doesn'?t|does\s+not|don'?t|do\s+not|isn'?t|is\s+not|not|no\s+longer|stopped|so\s+not)\s+"
    r"(?:work\w*|massag\w*|heat\w*(?:\s+up)?|turn\w*\s+on|respond\w*|inflat\w*|reclin\w*|roll\w*|power\w*(?:\s+on)?)\b|"
    r"\b(?:my|our)\s+\w+\s+(?:doesn'?t|does\s+not|isn'?t|is\s+not|won'?t)\s+work(?:ing)?\b|"
    r"\b(?:isn'?t|is\s+not|aren'?t)\s+reaching\s+my\b",
    re.I,
)
_LEAK_RE = re.compile(r"\bleak(?:ing|s|ed)?\s+air\b|\bair\s+(?:is\s+)?leak\w*|\bair\s*(?:tube|hose)\b[^.!?;]{0,40}\bfix\b", re.I)
_HAVING_ISSUE_RE = re.compile(
    r"\b(?:issues?|problems?|trouble)\s+(?:\w+\s+)?with\s+(?:(?:my|our|the|this|a|purchased|new|massage|osaki|titan)\s+)*"
    r"(?:chairs?|product|unit|rollers?|remote|tablet|screen|motor|air\s*bags?|foot\s*rest|recliner)\b",
    re.I,
)
_SHORT_PART_ISSUE_RE = re.compile(
    r"^\W*(?:rolling|rollers?|remote|power|screen|tablet|heat\w*|air\s*bags?|chair|motor|foot\s*rest)\s+(?:issues?|problems?)\W*$", re.I)
_FIX_THIS_RE = re.compile(r"\bhow\s+(?:do|can|to|should)\s+(?:i\s+|we\s+)?(?:get\s+)?fix(?:ed)?\s+(?:this|it|that)\b", re.I)
_SERVICE_VISIT_RE = re.compile(
    r"\bchair\b[^.!?;]{0,40}\b(?:scheduled|rescheduled|supposed)\b[^.!?;]{0,30}\bservic\w*|"
    r"\b(?:would\s+like|need|want)\s+(?:it|my\s+chair|our\s+chair|the\s+chair)\s+(?:to\s+be\s+)?(?:serviced|repaired|fixed)\b",
    re.I,
)
_WEAK_PART_RE = re.compile(r"\bpressure\b[^.!?;]{0,50}\b(?:is\s+not\s+much|isn'?t\s+much|too\s+weak|very\s+weak)\b", re.I)
_BROKE_PART_RE = re.compile(r"\b(?:i|we|my\s+\w+)\s+(?:accidentally\s+)?broke\s+(?:the|my|our|a)\s+\w+", re.I)
_FEATURE_QUESTION_RE = re.compile(r"^\W*(?:(?:hi|hello|hey)\W+)?(?:does|do|is|are|will|would|can|could|what\s+if|how\s+(?:loud|noisy))\b", re.I)


# The delivery already failed and Sales promised another chair: an order to follow up, not a repair.
_REPLACEMENT_PROMISED_RE = re.compile(
    r"\b(?:took|taken|sent)\s+(?:it|the\s+chair)\s+back\b[\s\S]{0,200}\b(?:new|replacement|expedite|order)\b", re.I)
# Trouble with another chair given as the reason for a new pick.
_PICK_FOR_ME_RE = re.compile(r"\b(?:best|which|what|right)\s+(?:model|chair)\b|\brecommend\b", re.I)


def _plain(message: str) -> str:
    text = (message or "").replace("’", "'").replace("‘", "'").strip()
    # "I was wondering if you could help" is polite, not a supposition.
    return re.sub(r"\b(?:wonder(?:ing|ed)?|see|know|ask(?:ing)?)\s+if\b|\bif\s+(?:you|someone|anyone)\s+(?:can|could)\b",
                  "please", text, flags=re.I)


def _states(pattern: re.Pattern, text: str) -> bool:
    """The match is reported as fact, not supposed in an "if" clause."""
    from sales_policy import is_prospective_clause_before

    return any(not is_prospective_clause_before(text, match.start()) for match in pattern.finditer(text))


def reports_owner_fault(message: str) -> bool:
    raw = _plain(message)
    if not raw:
        return False
    if _REPLACEMENT_PROMISED_RE.search(raw) or _PICK_FOR_ME_RE.search(raw):
        return False
    owner = bool(_BOUGHT_RE.search(raw) or _HAVE_CHAIR_RE.search(raw))
    if _states(_FAULT_CODE_RE, raw) and not _NOT_CHAIR_RE.search(raw):
        return True
    if _SHORT_PART_ISSUE_RE.search(raw) or _states(_SERVICE_VISIT_RE, raw):
        return True
    asks_feature = bool(_FEATURE_QUESTION_RE.search(raw)) and not owner
    if asks_feature or _NOT_YET_BOUGHT_RE.search(raw) and not owner:
        return False
    from sales_plain_questions import reports_more_faults

    if reports_more_faults(raw):
        return True
    if _states(_LEAK_RE, raw) or _states(_NOISE_RE, raw):
        return True
    if _states(_NOT_WORKING_RE, raw) and not _NOT_CHAIR_RE.search(raw):
        return True
    if _states(_HAVING_ISSUE_RE, raw) and (owner or re.search(r"\b(?:purchased|bought|having|have)\b", raw, re.I)):
        return True
    return owner and bool(_states(_FIX_THIS_RE, raw) or _states(_WEAK_PART_RE, raw))


def asks_for_broken_part(message: str) -> bool:
    """"I broke the arm that holds the tablet. How can I get a new arm?\""""
    raw = _plain(message)
    return bool(_BROKE_PART_RE.search(raw) and re.search(r"\b(?:new|another|replac\w*|get|order|buy)\b", raw, re.I)
                and (_BOUGHT_RE.search(raw) or _HAVE_CHAIR_RE.search(raw)))


# --- Existing orders ------------------------------------------------------------

_MY_ORDER_RE = re.compile(r"\b(?:my|our)\s+order\b|\border\s*(?:number|#|no\.)\s*:?\s*\W?\w|\b(?:status|eta|update)\s+(?:for|on|of)\s+order\b", re.I)
_CART_ORDER_RE = re.compile(
    r"\b(?:plac(?:e|ing)|complet(?:e|ing)|finish(?:ing)?|submit(?:ting)?|mak(?:e|ing)|put(?:ting)?\s+in|start(?:ing)?|pay\w*\s+for)\s+(?:my|our)\s+order\b|"
    r"\b(?:off|discount\s+on|coupon\s+(?:for|on)|tax\s+on|finance|financing)\s+(?:of\s+)?(?:my|our)\s+(?:first\s+)?order\b|\bnew\s+order\b",
    re.I,
)
_STATUS_WORD_RE = re.compile(
    r"\b(?:when|where|update\w*|status|expect\w*|arriv\w*|eta|track(?:ing)?\s+(?:number|info\w*|it)|ship(?:s|ped|ping|pping)?|shippping|"
    r"deliver(?:y|ed)?\s+date|be\s+delivered|(?:have|has|did|didn'?t|haven'?t|hasn'?t|not|never)\s+(?:not\s+)?(?:yet\s+)?(?:rece\w+|get|got|arrived|heard)|"
    r"confirmation)\b",
    re.I,
)
_ORDERED_RE = re.compile(
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:just\s+|already\s+|recently\s+)*ordered\b|^\W*(?:(?:hi|hello|hey|good\s+\w+)\W+)?(?:just\s+)?ordered\b", re.I)
_ORDERED_ON_DATE_RE = re.compile(
    r"^\W*(?:(?:hi|hello|hey)\W+)?(?:i\s+|we\s+)?(?:just\s+)?(?:ordered|bought|purchased)\s+(?:a|an|the|my|one)\s+(?:\w+\s+){0,4}"
    r"(?:on|in|from)?\s*(?:the\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{1,2}[/-]\d|\d{1,2}(?:st|nd|rd|th))\w*\W*(?:\d{1,4}(?:st|nd|rd|th)?)?\W*$",
    re.I,
)
_BOUGHT_SHIP_RE = re.compile(
    r"\bhow\s+(?:long|soon|quickly|fast|many\s+days)\b[^.!?]{0,60}\b(?:ship|deliver\w*|arrive|get\s+here)\b|\bwhen\b[^.!?]{0,40}\b(?:ship|deliver\w*|arrive|receive)\b", re.I)
_SAYS_SHIPPED_RE = re.compile(r"\b(?:says|shows|marked|status\s+is)\s+(?:it\s+(?:is\s+|has\s+)?|as\s+)?shipped\b", re.I)
_CANCEL_ORDER_RE = re.compile(
    r"cancel\w*\s+(?:my\s+|the\s+|an?\s+|and\s+|this\s+|our\s+)*(?:order|purchase)\b|"
    r"\b(?:order\w*|bought|purchased)\b[^.!?]{0,40}\bby\s+(?:mistake|accident)\b[^.!?]{0,40}\bcancel\w*", re.I)
_SWAP_RE = re.compile(
    r"\b(?:change|exchange|swap|trade|switch)\s+(?:it|this|that|the\s+chair|my\s+chair)\s+(?:for|to|with)\s+(?:another|a\s+(?:different|new)|the\s+)\b", re.I)
_CHANGE_ORDER_RE = re.compile(
    r"\b(?:mak\w+\s+)?chang\w+\s+(?:to|on|in)\s+(?:my|our|an?\s+existing)\s+order\b|"
    r"\b(?:accidentally|mistakenly)\s+(?:ordered|bought|purchased)\b|\b(?:ordered|bought|purchased)\s+the\s+wrong\b", re.I)
_ADD_DELIVERY_RE = re.compile(r"\b(?:need|want|add|get|arrange)\b[^.!?]{0,40}\bwhite[\s-]*glove\b", re.I)
_PRICE_ADJUST_RE = re.compile(
    r"\b(?:refund\w*|pay|give|get|credit\w*|honou?r)\b[^.!?]{0,30}\bdifference\b|\bdifference\s+(?:be\s+)?refund\w*|"
    r"\bprice\s+(?:adjust\w*|protection)\b|\b(?:it\s+is|it's|its|they\s+are)\s+(?:now\s+)?on\s+sale\b|\bnow\s+(?:it'?s\s+)?(?:on\s+sale|cheaper|less)\b|"
    r"\bwhy\s+is\s+it\s+so\s+(?:expensive|much|cheap)\s+now\b", re.I)
_MISSING_DOC_RE = re.compile(
    r"\b(?:never|not|n'?t|kot|no)\b[^.!?]{0,25}\b(?:rec\w+|got|get|see)\b[^.!?]{0,40}\b(?:invoice|confirmation|receipt)\b|\bconfirmation\s+e-?mail\b", re.I)


_KEEP_ORDER_RE = re.compile(r"\b(?:do\s+not|don'?t|not|never|no)\s+(?:(?:want|need|wish|intend|plan)\s+(?:to\s+)?)?$", re.I)
_DEFECT_OR_PART_RE = re.compile(
    r"\b(?:damag\w*|broken|defect\w*|missing|torn|crack\w*|dent\w*|scratch\w*|replacement|spare|parts?|not\s+working|"
    r"repair\w*|warranty)\b", re.I)


def existing_order_case(message: str) -> Optional[str]:
    """``order_status``, ``order_change``, ``cancel_refund``, ``price_adjust`` or None."""
    raw = _plain(message)
    if not raw:
        return None
    from sales_policy import is_prospective_clause_before

    bought_match = _BOUGHT_RE.search(raw)
    bought = bool(bought_match and not is_prospective_clause_before(raw, bought_match.start()))
    cancel = _CANCEL_ORDER_RE.search(raw)
    if cancel and _KEEP_ORDER_RE.search(raw[:cancel.start()]):
        return None
    if cancel and _states(_CANCEL_ORDER_RE, raw) and not re.search(r"\b(?:policy|if)\b", raw, re.I):
        return "cancel_refund"
    if _REPLACEMENT_PROMISED_RE.search(raw):
        return "order_status"
    if bought and _PRICE_ADJUST_RE.search(raw):
        return "price_adjust"
    if bought and _SWAP_RE.search(raw):
        return "cancel_refund"
    if _states(_CHANGE_ORDER_RE, raw) or bought and _ADD_DELIVERY_RE.search(raw):
        return "order_change"
    from sales_plain_questions import more_order_case

    more = more_order_case(message)
    if more is not None:
        return more
    if _DEFECT_OR_PART_RE.search(raw):
        return None  # Warranty and parts read these with their own rules.
    my_order = _states(_MY_ORDER_RE, raw) and not _CART_ORDER_RE.search(raw)
    ordered = bool(_ORDERED_RE.search(raw)) and bought
    if my_order or _SAYS_SHIPPED_RE.search(raw) or _ORDERED_ON_DATE_RE.search(raw):
        return "order_status"
    if ordered and (_STATUS_WORD_RE.search(raw) or _MISSING_DOC_RE.search(raw)):
        return "order_status"
    if bought and _BOUGHT_SHIP_RE.search(raw):
        return "order_status"
    if re.search(r"\bnever\b[^.!?]{0,20}\brec\w+\b[^.!?]{0,40}\binvoice\b", raw, re.I):
        return "order_status"
    return None


# --- Repairs, contacts and coverage questions ------------------------------------

_REPAIR_SERVICE_QUESTION_RE = re.compile(
    r"\b(?:service|repair)\s+(?:center|centre|provider|location|shop|person)s?\b|"
    r"\b(?:looking\s+for|need|is\s+there)\s+(?:a\s+|any\s+)?(?:service|repairs?)\s+(?:in|near|around)\b|"
    r"\bwhere\b[^.!?]{0,30}\b(?:get|have)\s+(?:the\s+|it\s+|a\s+chair\s+|my\s+chair\s+)?repair(?:s|ed)?\b|"
    r"\bhow\s+(?:do|can|would)\s+(?:i|we)\s+get\s+(?:a|an|the)\s+(?:\w+\s+){0,3}chair\s+(?:repaired|serviced|fixed)\b|"
    r"\bdo\s+you\s+(?:come\s+out|send\s+someone)\b[^.!?]{0,20}\b(?:fix|repair|service)\b",
    re.I,
)
_CUSTOMER_SERVICE_RE = re.compile(
    r"\b(?:customer|client)\s+(?:service|support|care)\b|\bphone\s+number\b\W*$", re.I)
_ESCALATE_RE = re.compile(
    r"\b(?:sales\s+manager|manager|supervisor|executive|anybody\s+above|someone\s+above)\b[^?]{0,200}\b(?:call|email|speak|talk|respon\w+|contact)\b", re.I)


def asks_repair_service(message: str) -> bool:
    return bool(_REPAIR_SERVICE_QUESTION_RE.search(_plain(message)))


def asks_customer_service_contact(message: str) -> bool:
    """A short "customer service phone number", not a complaint that names it."""
    from sales_plain_questions import asks_contact

    raw = _plain(message)
    if asks_contact(message) and not reports_owner_fault(raw):
        return True
    return len(raw.split()) <= 10 and bool(_CUSTOMER_SERVICE_RE.search(raw)) and not reports_owner_fault(raw)


def asks_for_manager(message: str) -> bool:
    return bool(_ESCALATE_RE.search(_plain(message)))


_SHOPPING_WARRANTY_RE = re.compile(
    r"\bwhat\s+is\s+(?:a\s+|the\s+)?limited\s+warranty\b|"
    r"\b(?:offer|have|has|get|include\w*|come\s+with|good|better|long(?:er)?|free)\b[^.!?]{0,40}\bwarranty\b|"
    r"\b(?:manufacturer'?s?|normal|standard|extended?)\s+warrant(?:y|ies)\b|\bwarranty\s+(?:extension|be|coverage|terms|length)\b", re.I)
_MODEL_WARRANTY_RE = re.compile(r"^\W*(?:[\w.+-]+\s+){1,7}warranty\W*$", re.I)
_CLAIM_WORD_RE = re.compile(r"\b(?:claim|file|activate|register\w*|set\s*up|submit|issue|question|service|broken|repair|my|status|number|department)\b", re.I)


# A price request that lists the free warranty among the terms is still about the price.
_PRICE_NEGOTIATION_RE = re.compile(
    r"\bmatch\s+(?:that|this|the|their|your)\b|\b(?:best|better|lower)\b[^.!?]{0,40}\b(?:price|deal|offer)\b|\bprice\s+match\w*|"
    r"\b(?:additional|extra|any|further|more)\s+(?:\w+\s+){0,2}discounts?\b|\bpromo\w*\s+codes?\b", re.I)


def negotiates_before_buying(message: str) -> bool:
    raw = _plain(message)
    return bool(_PRICE_NEGOTIATION_RE.search(raw) and not _BOUGHT_RE.search(raw) and not reports_owner_fault(raw))


def is_placing_order(message: str) -> bool:
    """"I want to place my order, when will it arrive": nothing has been ordered yet."""
    raw = _plain(message)
    return bool(_CART_ORDER_RE.search(raw) and _NOT_YET_BOUGHT_RE.search(raw)
                or re.search(r"\b(?:want|going|ready|like|about)\s+to\s+(?:place|complete|submit|make)\s+(?:my|our|an?)\s+order\b", raw, re.I))


def compares_with_warranty_wish(message: str) -> bool:
    """"Is it a better chair than X for a senior who wants a good warranty": a comparison."""
    return bool(re.search(r"\bbetter\s+(?:chair\s+|model\s+|one\s+)?than\b", message or "", re.I)
                and re.search(r"\b(?:good|better|long)\s+warranty\b", message or "", re.I))


def asks_warranty_terms_before_buying(message: str) -> bool:
    """"OS-Pro 4D Encore warranty", or a buyer asking what the coverage is."""
    raw = _plain(message)
    if not re.search(r"\bwarrant", raw, re.I) or reports_owner_fault(raw):
        return False
    if _BOUGHT_RE.search(raw) or _HAVE_CHAIR_RE.search(raw) or compares_with_warranty_wish(raw):
        return False
    if _PRICE_NEGOTIATION_RE.search(raw):
        return False
    if _MODEL_WARRANTY_RE.search(raw) and not _CLAIM_WORD_RE.search(raw):
        return True
    return bool(_SHOPPING_WARRANTY_RE.search(raw)
                and (_NOT_YET_BOUGHT_RE.search(raw) or not re.search(r"\b(?:claim|broken|repair\w*|not\s+working|activate|register\w*)\b", raw, re.I)))
