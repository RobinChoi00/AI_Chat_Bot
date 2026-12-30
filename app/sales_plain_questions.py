"""Everyday questions that used to fall to the menu, or were read by one stray word.

"Is there any stores in Atlanta", "transfer me to a specialist", "do you take away the old one",
"I need new foam rollers for my chair". Each reader names an existing route (a person, Warranty,
an order, a published policy) or returns a short answer made only of facts already published.
"""
from __future__ import annotations

import re
from typing import Optional

_I = re.I


def _text(message: str) -> str:
    return re.sub(r"\s+", " ", (message or "").replace("’", "'")).strip()


_WHAT_IF_RE = re.compile(r"\b(?:what\s+if|in\s+case|if\s+(?:i|it|the|something|a\s+part)\b|before\s+(?:i|we)\s+(?:buy|order|purchase))", _I)

# --- Parts ------------------------------------------------------------------------------

_PART_NOUN = (
    r"(?:zipper\s+(?:\w+\s+)?pads?|foam\s+rollers?|roller\s+assembly|mother\s*board|circuit\s+board|(?:fragrance|aroma\w*|scent)\s+(?:pods?|capsules?|cartridges?)|"
    r"(?:tablet|phone|remote)\s+(?:holder|arm|stand|mount)|remote(?:\s+controls?)?|head\s*rest|(?:head\s+|neck\s+)?pillow(?:\s+pads?)?|"
    r"(?:seat\s+|back\s+|chair\s+)?(?:cushions?|pads?|fabrics?|upholstery|leather)|charger|charging\s+cable|(?:foot\s+|leg\s+)?actuators?|power\s+(?:cord|supply))"
)
_PART_ASK_RE = re.compile(
    rf"\b(?:replac\w*|new|just|only|sell|order|buy|lost|quote\s+for|spare|missing|replacements?\s+(?:for|of))\s+(?:the\s+|a\s+|an\s+|some\s+|new\s+|my\s+|of\s+)*"
    rf"(?:(?!with\b|chairs?\s+(?:with|that)\b|that\b|which\b|have\b|has\b|cover\b)[\w'-]+\s+){{0,3}}?{_PART_NOUN}\b|"
    rf"\b{_PART_NOUN}\s+(?:section\s+)?(?:replacements?|(?:is|are|was)\s+lost)\b|"
    rf"\b(?:quote|price)\s+(?:for|on)\s+(?:the\s+|a\s+)?{_PART_NOUN}\b", _I)
_PART_NAMED_RE = re.compile(r"\b(?:zipper\s+(?:\w+\s+)?pad|roller\s+assembly|mother\s*board|(?:foot|leg)\s+actuator)\b", _I)
_NOT_PART_RE = re.compile(r"\b(?:come|comes|included?|includes)\s+with\b|\bdoes\s+(?:it|this|the\s+chair)\b|\bnew\s+(?:massage\s+)?chair\b|\bwarranty\s+cover", _I)


def asks_for_part(message: str) -> bool:
    raw = _text(message)
    if _WHAT_IF_RE.search(raw) or _NOT_PART_RE.search(raw):
        return False
    return bool(_PART_ASK_RE.search(raw) or _PART_NAMED_RE.search(raw) and len(raw.split()) <= 9)


# --- A chair the customer already has ---------------------------------------------------------

_MY_CHAIR = r"\b(?:my|our)\s+(?:\w+\s+){0,3}(?:chair|osaki|titan|recliner)\b"
_FAULT_RES = (
    re.compile(r"\b(?:chair|osaki|titan|unit|model)\b[^.!?]{0,50}\b(?:does\s+not|doesn'?t|won'?t|will\s+not|not|isn'?t)\s+(?:function\w*|operat\w*|power\w*\s+on|turn\w*\s+on)\b", _I),
    re.compile(r"\b(?:keeps?|started|starts|constantly)\s+(?:on\s+)?(?:beep\w*|buzz\w*|click\w*)\b", _I),
    re.compile(r"\b(?:it|chair)\s+needs?\s+(?:servic\w*|to\s+be\s+(?:serviced|repaired|fixed)|repairs?)\b", _I),
    re.compile(rf"\b(?:having|have)\s+(?:some\s+|an?\s+)?(?:issues?|problems?|trouble)\s+with\s+{_MY_CHAIR[2:]}", _I),
    re.compile(rf"\b(?:need|want)\s+(?:some\s+)?(?:assistance|help|support)\s+(?:with|for|on)\s+{_MY_CHAIR[2:]}", _I),
    re.compile(r"\b(?:chair|unit|it)\s+(?:is|was|arrived)\s+(?:doa|dead\s+on\s+arrival)\b", _I),
    re.compile(r"^\W*(?:it|it's|its|the\s+chair)\b[^.!?]{0,12}\bnot\s+(?:going|getting)\s+(?:in|into|to)\s+(?:in\s+|the\s+)?zero\s+gravity", _I),
    re.compile(r"\b(?:leans?|moves?|reclines?|raises?|turns?\s+on|starts?)\b[^.!?]{0,60}\b(?:by\s+itself|on\s+its\s+own|(?:minutes|hours)[^.!?]{0,20}after)\b", _I),
    re.compile(r"\b(?:sounds?|audio|music|lights?|leds?)\b[^.!?]{0,40}\b(?:do|does|did)(?:\s+not|n'?t)\s+(?:come|turn|stay)\s+(?:on|off)\b", _I),
    re.compile(r"\b(?:not|isn'?t|won'?t|doesn'?t|never)\s+(?:adjust\w*|siz\w*|fit\w*\s+itself|scan\w*)\s+(?:itself\s+)?(?:to\s+)?(?:me|my\s+(?:height|body|size|shoulders?|back))\b", _I),
    re.compile(r"\bpress(?:ing)?\b[^.!?]{0,60}\bnothing\s+happens\b", _I),
    re.compile(r"\bgot\b[^.!?]{0,60}\b(?:light|led)\b[^.!?]{0,40}\bnot\s+sticking\b", _I),
    re.compile(r"\b(?:logged|locked)\s+me\s+out\b|\bwon'?t\s+let\s+me\s+(?:log|sign)\s*(?:back\s+)?in\b", _I),
    re.compile(r"\b(?:i|we)\s+have\b[^?]{0,140}\btoo\s+strong\b[^?]{0,60}\b(?:lowest|minimum)\b", _I),
    re.compile(r"\bremote(?:\s+control)?\s+is\s+broke\b", _I),
    re.compile(r"\bfirm\s*ware\s+(?:upgrade|update)\b", _I),
)


def reports_more_faults(message: str) -> bool:
    raw = _text(message)
    if _WHAT_IF_RE.search(raw) or re.search(r"\b(?:website|page|cart|checkout|coupon|code|card)\b", raw, _I):
        return False
    if re.match(r"\W*(?:does|do|can|will|would)\b", raw, _I) and not re.search(r"\b(?:my|our)\b", raw, _I):
        return False  # "Does the chair turn on by itself?" asks about a feature.
    return any(pattern.search(raw) for pattern in _FAULT_RES)


_ORDER_STATUS_RES = (
    re.compile(r"\b(?:status|update)\s+(?:of|on|for)\s+my\s+(?:\w+\s+){0,4}order\b", _I),
    re.compile(r"\bmy\s+(?:\w+\s+){0,3}order\b[^.!?]{0,30}\b(?:missing|lost|late|delayed)\b", _I),
    re.compile(r"\b(?:check|track)\s+(?:on\s+)?(?:the|my|an)\s+order\b", _I),
    re.compile(r"\bdeliver(?:y)?\s+status\b|\bwhen\s+(?:are|will)\s+you\b[^.!?]{0,20}\bdeliver\w*\s+my\b", _I),
    re.compile(r"^\W*order\s+\S+[^.!?]{0,10}\bwhen\s+(?:should|will|can)\s+i\s+(?:expect|get|receive)\b", _I),
)
_ORDER_CHANGE_RES = (
    re.compile(r"\b(?:change|modify|edit|update)\s+my\s+(?:\w+\s+){0,3}order\b", _I),
    re.compile(r"\bplaced\s+(?:the|my|an)\s+order\b[^.!?]{0,40}\b(?:wrong|mistake)\b", _I),
)


def more_order_case(message: str) -> Optional[str]:
    raw = _text(message)
    if any(p.search(raw) for p in _ORDER_CHANGE_RES):
        return "order_change"
    return "order_status" if any(p.search(raw) for p in _ORDER_STATUS_RES) else None


# --- A person, a contact, a discount ---------------------------------------------------------------

_PERSON = r"(?:specialist|person|human|someone|some\s+one|somebody|rep(?:resentative)?|agent|associate|advis[eo]r)"
PERSON_REQUEST_RE = re.compile(
    rf"\b(?:transfer|connect|put|get)\s+(?:me\s+)?(?:on\s+|through\s+|over\s+)?(?:to|with)\s+(?:an?\s+|your\s+|the\s+)?(?:sales\s+)?{_PERSON}\b|"
    rf"\b(?:speak|talk|chat)\s+(?:to|with)\s+(?:an?\s+|your\s+|the\s+)?(?:sales\s+)?{_PERSON}\b|"
    rf"\b(?:a|any)\s+{_PERSON}\s+(?:that\s+|who\s+|whom\s+)?i\s+(?:can|could)\s+(?:speak|talk|chat)\b|"
    r"\bl\s*ive\s+(?:person|agent|rep\w*|human|chat)\b|\bsales\s+rep(?:resentative)?\s+please\b|"
    r"\b(?:some\s*one|somebody|rep|person)\s+(?:to\s+)?(?:please\s+)?call(?:ed)?\s+me\b|"
    r"\b(?:like|want|need|get|send)\s+(?:me\s+)?an?\s+(?:itemized\s+)?(?:invoice|written\s+quote)\b|"
    r"^\W*(?:yes\W+)?(?:an?\s+|the\s+)?(?:sales\s+)?specialist(?:\s+please)?\W*$", _I)


def asks_for_person(message: str) -> bool:
    return bool(PERSON_REQUEST_RE.search(_text(message)))


def asks_contact(message: str) -> bool:
    return bool(re.search(
        r"\bhow\s+(?:to|do\s+i|can\s+i)\s+(?:contact|reach|call)\s+(?:support|sales|you|customer|the\s+(?:store|company))|"
        r"\b(?:business|store|office|opening|sales)\s+hours?\b|\bwhat\s+(?:are\s+your\s+hours|time\s+do\s+you\s+(?:open|close))\b|\bhours\s+of\s+operation\b",
        _text(message), _I)) and not re.search(r"\bshowroom\b", message or "", _I)


_DISCOUNT_RE = re.compile(
    r"\bpromotions\b|\badditional\s+savings\b|\bbett?er\s*price\b|\bbottom\s+(?:price|dollar)\b|\b(?:can|could|will|would)\s+(?:you|u)\s+(?:price\s+)?(?:match|beat)\s+(?:it|that|this)\b|\bsales?\s+on\s+(?:this|the|that)\b|"
    r"\b\d+\s*%\s*(?:off\s+)?(?:code|coupon)\b|\bpri\w*e\s+match\b|\bfirst[\s-]+time\s+(?:buyer|customer)\b|"
    r"\b(?:price|listed)\b[^.?!]{0,30}\b(?:in|on)\s+your\s+ads?\b|\b(?:the|your)\s+ads?\b[^.?!]{0,20}\b(?:says?|said|shows?|listed)\b|"
    r"\bhow\s+come\s+your\s+price\b|\bwhy\s+(?:is|are)\s+(?:your|the)\s+price\w*\b[^.?!]{0,90}\b(?:more|higher|expensive|high)\b|"
    r"\bwhy\b[^.?!]{0,20}\bso\s+expensive\s+now\b", _I)
# These name a price request even when delivery or a policy is mentioned beside it.
_DISCOUNT_FIRST_RE = re.compile(r"\bdiscount\s+codes?\b|\bfirst[\s-]+time\s+(?:buyer|customer)\b|\bwhy\s+(?:is|are)\s+your\s+price|\b(?:offer|give)\b[^.?!]{0,20}\byour\s+best\b[^.?!]{0,25}\bprice\b", _I)


def asks_for_discount(message: str, *, first: bool = False) -> bool:
    return bool((_DISCOUNT_FIRST_RE if first else _DISCOUNT_RE).search(_text(message)))


# --- Published policies ------------------------------------------------------------------------------

_STORE = r"(?:stores?|retailers?|dealers?|showrooms?|locations?)"
_NEAR_STORE_RE = re.compile(
    rf"\b(?:any|are\s+there|is\s+there|find|looking\s+for|where(?:'?s|\s+is|\s+are)?|which|what)\b[^.?!]{{0,40}}\b{_STORE}\b[^.?!]{{0,40}}"
    r"\b(?:in|near|around|close|carry|sell|have)\b|"
    rf"^\W*{_STORE}\W*$|^[\w\s,]{{2,40}}\b(?:dealer|retailer)s?\s+to\s+(?:see|try|test)\b|"
    r"\b(?:place|places|somewhere|anywhere|where)\b[^.?!]{0,70}\b(?:try|test|demo|sample|sit\s+in|trying|testing)\b|"
    r"\b(?:can|could|how\s+can)\s+i\s+(?:try|test|demo|sample)\s+(?:out\s+)?(?:this|the|one|it|a|your|that)\b|"
    r"\b(?:like|want|love)\s+to\s+try\s+(?:one|it|this|them)\s+out\b|"
    r"\bgave\s+me\s+(?:texas|tx|dallas|carrollton)\b", _I)
_LOCAL_HINT_RE = re.compile(
    rf"\b(?:in|near|around)\s+(?!stock\b|person\b|store\b|the\s+(?:box|room|photo))\w|\bl(?:i|ea)ve\s+in\b|^\W*{_STORE}\W*$|\bany\s+place\b|\bretailers?\b|\bdealers?\b|\bgave\s+me\b|"
    r"\b(?:where|place|somewhere|anywhere)\b[^.?!]{0,70}\b(?:try|test|demo|sample|trying)\b|\bcan\s+i\s+try\b", _I)


def asks_nearby_store(message: str) -> bool:
    raw = _text(message)
    return bool(_NEAR_STORE_RE.search(raw)) and not re.search(r"\bat\s+home\b|\bcostco\b|\bcoupon|\bcode\b|\bcard\b|\bin\s+stock\b(?!.*\btry)", raw, _I)


def store_question_is_local(message: str) -> bool:
    if re.search(r"\bin\s+person\b", message or "", _I) and not re.search(r"\b(?:near|around|area)\b", message or "", _I):
        return False  # "Do you have a store where I can try one in person" asks about the showroom.
    return asks_nearby_store(message) and bool(_LOCAL_HINT_RE.search(_text(message)))


_COMMERCIAL_RE = re.compile(
    r"\bcommercial(?:ly)?\b(?!\s+(?:break|on\s+tv))|\b(?:in|for|at)\s+(?:a\s+|my\s+|our\s+|the\s+)?(?:gyms?|studios?|facility|spas?|salons?|clinics?|hotels?|airbnb)\b|\bco-?working\b|\b(?:for|in|at)\s+(?:our|the|an?)\s+(?:office|workplace)\b(?!\s+chair)|"
    r"\b(?:for|by)\s+(?:a|my|our)\s+business\b|\bbusiness\s+use\b", _I)
_BENEFIT_RE = re.compile(r"\bmedicare\b|\bmedicaid\b|\bpay\s+with\s+has\b|\bhsa\b|\bfsa\b", _I)
_PAY_RE = re.compile(r"\b(?:accept|take)\s+(?:a\s+)?(?:purchase\s+orders?|care\s*credit|checks?|cash|bitcoin|crypto\w*|zelle)\b", _I)
_TAX_RE = re.compile(r"\btax(?:es)?\b", _I)
_EVENT_RE = re.compile(r"\blocal\s+shows?\b|\bvarious\s+events?\b", _I)
_YEARLY_CARE_RE = re.compile(r"\bchair\s+(?:maintained|serviced)\s+(?:once|every|each|yearly|annually)", _I)


def limits_kind(message: str) -> Optional[str]:
    raw = _text(message)
    for kind, pattern in (("benefit_payment", _BENEFIT_RE), ("payments", _PAY_RE), ("event_display", _EVENT_RE), ("maintenance", _YEARLY_CARE_RE)):
        if pattern.search(raw):
            return kind
    if _COMMERCIAL_RE.search(raw):
        return "commercial"
    if _TAX_RE.search(raw) and not re.search(r"\btax\s+id|\birs\b|\bexempt|\bresale|\bafter\s+tax|\btaxes?\s+(?:and\s+\w+\s+)?included\s+and\b|\bunder\s+\$", raw, _I):
        return "tax"
    return None


_MONTHLY_RE = re.compile(r"\b(?:plan|pay|payments?|afford)\b[^.?!]{0,50}\b(?:a|per|each)\s+month\b|\$\s*\d+\s*(?:/\s*mo|(?:a|per)\s+month)\b", _I)
_OLD_CHAIR_RE = re.compile(
    r"\bha[uw]l(?:ing)?\s*-?\s*away\b|\b(?:take|pick\s*up|remove|dispose\s+of|get\s+rid\s+of|carry)\b[^.?!]{0,20}\b(?:the\s+|my\s+|our\s+|an?\s+)?old\s+(?:one|chair|massage\s+chair|unit)\b|"
    r"\bold\s+chair\s+(?:taken|removed|hauled)\b", _I)
# The chair is already there, so the question is about help with it, not about a delivery service.
_HAS_CHAIR_RE = re.compile(r"\b(?:just|already|recently)\s+(?:arrived|came|got|received|delivered)\b|\barrived\s+(?:yesterday|today)\b|\bwas\s+delivered\b", _I)
_INSTALL_RE = re.compile(
    r"\b(?:do|does|can|could|will|would)\b[^.?!]{0,40}\b(?:installation|install|set\s*-?\s*up)\b(?!\s+video)|"
    r"\b(?:someone|somebody|anyone|person|people|crew)\b[^.?!]{0,40}\b(?:install|set\s*-?\s*up|put\s+(?:it|the\s+chair)?\s*together|assemble)\b", _I)
_WHEN_SHIP_RE = re.compile(
    r"\b(?:in\s+time\s+for|by|before)\s+(?:christmas|x-?mas|the\s+holidays?|new\s+year\w*|thanksgiving)\b|\bship\s+date\b|"
    r"\b(?:could|can|will)\b[^.?!]{0,20}\bship\s+in\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", _I)


def policy_topic(message: str) -> Optional[str]:
    """A published policy these words ask for; checked after the main topic patterns."""
    raw = _text(message)
    if asks_for_person(raw) or asks_for_part(raw):
        return None
    if _EVENT_RE.search(raw):
        return "limits"
    if asks_nearby_store(raw):
        return "showroom"
    if _OLD_CHAIR_RE.search(raw):
        return "white_glove" if re.search(r"\bdeliver\w*|\bset\s*up\b|\bupstairs\b", raw, _I) else "trade_in"
    if _MONTHLY_RE.search(raw) and not re.search(r"\baffirm\b", raw, _I):
        return "financing"
    if _INSTALL_RE.search(raw) and not _HAS_CHAIR_RE.search(raw) and not re.search(r"\b(?:wall|space|how\s+(?:far|much|big)|custom\s+setting|scan|program|guide|video)\b", raw, _I):
        return "white_glove"
    if _WHEN_SHIP_RE.search(raw) and not re.search(r"\b(?:guarantee\w*|promise\w*)\b", raw, _I):
        return "shipping"
    return "limits" if limits_kind(raw) else None


# --- Short answers -------------------------------------------------------------------------------------

_GUIDE_RE = re.compile(
    r"\bvideos?\b[^.?!]{0,40}\b(?:use|using|how|install\w*|set\s*up|chair)\b|\b(?:how[\s-]*to|installation|install|instruction\w*|tutorial|best)\s+videos?\b|\bvideo\s+instructions?\b|"
    r"\binst(?:r)?uctions?\s+for\b|\binstruction\s+manual\b|\b(?:assembly|setup|set-up|user)\s+(?:guides?|instructions?)\b|\bneed\s+(?:a\s+)?guide\b|"
    r"\bdescriptions?\s+of\s+(?:each|the|all)\b[^.?!]{0,20}\bprograms?\b|\bwhat\s+(?:do|does)\b[^.?!]{0,20}\bhealth\s+reports?\s+mean\b|"
    r"\bai\s+care\b[^.?!]{0,60}\btime\b", _I)


def asks_for_guide(message: str) -> bool:
    return bool(_GUIDE_RE.search(_text(message)))


_HELP_CHOOSE_RE = re.compile(
    r"^\W*(?:hi\W+|hello\W+)?(?:i\s+)?need\s+(?:some\s+)?(?:your\s+)?(?:help|guidance)\s+(?:deciding|choosing|picking|to\s+(?:decide|choose|pick|purchase|buy)\b.*)\W*$|"
    r"\bhow\s+(?:do|should|can)\s+i\s+(?:pick|choose|select)\s+(?:a|the\s+right|one)\b|^\W*what\s+do\s+you\s+(?:suggest|recommend)\W*$|"
    r"\btoo\s+many\s+(?:chairs|options|models|choices)\b|\bhelp\s+me\s+(?:with\s+)?(?:buy\w*|choos\w*|pick\w*|decid\w*)\b", _I)


def asks_help_choosing(message: str) -> bool:
    from sales_model_questions import mentioned_models

    return bool(_HELP_CHOOSE_RE.search(_text(message))) and not mentioned_models(message)


_BUY_THIS_RE = re.compile(r"^\W*i(?:'d|\s+would|'m|\s+am)?\s*(?:want|like|ready)\s+to\s+(?:buy|purchase|order)\s+(?:it|this|that|this\s+(?:one|chair))\W*$", _I)


def wants_to_buy_this(message: str) -> bool:
    return bool(_BUY_THIS_RE.search(_text(message)))


_WARRANTY_LINE = "the Warranty team at **1-888-848-2630 ext. 3** or **service@osakititan.com**"
_SALES_LINE = "Sales at **1-888-848-2630 ext. 2**"


def plain_answer(message: str, product=None) -> Optional[tuple[str, str]]:
    """(tool name, answer) for a question with one short published answer or an honest "not published"."""
    from sales_catalog import is_public_browse_pick, list_active_products
    from sales_model_questions import mentioned_models, side_details
    from sales_policy import white_glove_fee_facts
    from sales_published_answers import SUPPORT_LIBRARY_URL

    raw = _text(message)
    name = f"**{product.display_name}**" if product is not None else "this chair"
    price = f"${product.price_usd:,.0f}" if product is not None and product.price_usd else ""
    guide = f"The model's files in the official [support library]({SUPPORT_LIBRARY_URL}) are the place to check"

    if re.search(r"\bhow\s+long\b[^.?!]{0,50}\bprice\b[^.?!]{0,15}\b(?:hold|last|good|valid|stay)|\bprice\b[^.?!]{0,20}\b(?:hold|good|valid)\s+(?:until|for\s+how\s+long)", raw, _I):
        now = f"{name} is listed at **{price}** right now. " if price else ""
        return "policy.price_validity", (f"{now}I don't have a published end date for that price, so I can't promise how long it stays. "
                                         f"Checkout confirms the final amount, and {_SALES_LINE} can tell you whether an offer is ending.")
    if re.search(r"\brefurbish\w*\b", raw, _I) and re.search(r"\bis\s+(?:this|it|that)\b", raw, _I):
        from sales_policy import policy_answer

        return "policy.refurbished", policy_answer("refurbished", "osakiusa.com", raw)
    if re.search(r"\b(?:reviews?|ratings?)\b", raw, _I) and re.search(r"\b(?:no|any|find|see|why|where|customer|leave|write|post|give)\b", raw, _I):
        if re.search(r"\b(?:leave|write|post|give|submit)\b", raw, _I):
            return "policy.reviews", f"I can't take a review in this chat. {_SALES_LINE[0].upper() + _SALES_LINE[1:]} can tell you where to post one for your chair."
        return "policy.reviews", ("I don't have customer reviews or ratings I can quote here, and I can't see why a page shows none.\n\n"
                                  "To judge a chair before you buy, you can try one at the Carrollton showroom or a dealer, "
                                  "and the published return window is **30 days from delivery** (you pay the freight).")
    if re.search(r"\b(?:which|what)\s+(?:one\s+)?(?:is|was)\s+(?:the\s+)?(?:older|newer|newest|oldest)\b|\b(?:latest|newest)\s+(?:model|chair|osaki|titan)|"
                 r"\b(?:your|the)\s+best\s+(?:model|chair)\W*$|\btop\s+of\s+the\s+line\b|\bflag\s*ship\s+model\b", raw, _I) and not mentioned_models(raw):
        pool = sorted((p for p in list_active_products() if is_public_browse_pick(p)), key=lambda p: p.price_usd)
        low, high = pool[0], pool[-1]
        lead = "The store doesn't publish release dates, so I can't say which chair is newest. " if re.search(r"\b(?:old|new|late)", raw, _I) else \
               "The store doesn't publish a ranking, so I won't name one chair as the best. "
        if product is not None and price and re.search(r"\b(?:this|it)\b", raw, _I):
            lead += f"{name} is **{price}**. "
        return "catalog.no_ranking", (f"{lead}By price, the current catalog runs from **{low.display_name}** (${low.price_usd:,.0f}) to "
                                      f"**{high.display_name}** (${high.price_usd:,.0f}).\n\n"
                                      "Tell me the user's height, weight and budget and I'll pick the chairs that fit.")
    if product is not None and re.search(r"\b(?:other|different)\s+sizes?\b|\bsizes?\s+other\s+than\b|\bcome\s+in\s+(?:one|other|different|more\s+than\s+one)\s+sizes?\b", raw, _I):
        family = next((w for w in product.display_name.split() if len(w) > 3 and w.lower() not in {"osaki", "titan", "platinum", "massage", "chair"}), "")
        same = [p.display_name for p in list_active_products() if family and re.search(rf"\b{re.escape(family)}\b", p.display_name, _I) and is_public_browse_pick(p)]
        if len(same) <= 1:
            return "catalog.sizes", f"{name} is the only {family or 'version'} in the current catalog. No other size is listed."
        return "catalog.sizes", "The current catalog lists: " + ", ".join(f"**{n}**" for n in same) + "."
    if re.search(r"\b(?:shoe|foot|feet)\s+size\b|\bsize\s+\d{1,2}(?:\.5)?\s+(?:foot|feet|shoes?)\b", raw, _I):
        return "catalog.foot_size", (f"The published specs for {name} don't list a shoe or foot size limit, so I can't confirm that fit. "
                                     "What is the user's height? The chair lines are designed by height, and trying one at the showroom is the sure way to check the foot section.")
    walking = re.search(r"\b(?:air|robo)\s*-?\s*walk\w*", raw, _I)
    if walking and re.search(r"\b(?:what|difference|mean|explain|how)\b", raw, _I):
        return "catalog.no_definition", ("I don't have a published definition of **air walking** or **robo walking**, so I won't guess at the difference. "
                                         f"{_SALES_LINE[0].upper() + _SALES_LINE[1:]} can explain how each one feels, or you can compare them at the showroom.")
    if re.search(r"\bwhat\s+(?:does|is)\s+(?:the\s+)?(?:foot|calf|feet)\s+scrap\w*", raw, _I):
        return "catalog.no_definition", ("Some listings name **foot or calf scraping** as a massage feature, but they don't publish a definition, so I won't guess at how it works. "
                                         "You can feel it at the showroom, or a specialist can describe it for a specific model.")
    if re.search(r"\b(?:cord|power\s+cable)\b", raw, _I) and re.search(r"\b(?:long|length|size|gauge|reach|inches|feet)\b", raw, _I):
        return "catalog.not_published", (f"The published specs for {name} don't list the power cord's length or gauge. {guide}, "
                                         f"or ask {_WARRANTY_LINE} before you place the chair.")
    if re.search(r"\b(?:3\s*-?\s*d|ar|virtual)\s+(?:view|method|tool)\b|\bvisual(?:ly|ize)\b[^.?!]{0,40}\b(?:room|place|home)\b", raw, _I):
        size = side_details(product) if product is not None else ""
        return "policy.no_room_view", ("I don't have a 3D or phone room-view tool to link." +
                                       (f" These are the published sizes for {name}, so you can mark the space on the floor:\n{size}" if size else
                                        " Tell me the model and I'll give you its published size so you can mark the space."))
    if re.search(r"\b(?:mov(?:e|ing)|relocat\w*)\s+(?:a|the|my|our)\s+(?:massage\s+)?chair\s+to\s+(?:a\s+)?(?:new|another|different)\b", raw, _I):
        return "support.moving", (f"I don't have a published moving service. Before you take a chair apart, ask {_WARRANTY_LINE} for the steps for your model. {guide} for the manual.")
    if re.search(r"\b(?:ios|android|phone|mobile|osaki|titan|your|the)\s+app\b", raw, _I) and re.search(r"\b(?:control|fix\w*|download|looking|find|work\w*|update|use|connect)\b", raw, _I) \
            and not re.search(r"\bapp\s+(?:says?|said|\w+\s+said)\b", raw, _I):
        return "support.app", (f"I can't see or fix app problems from this chat, and I don't have a published app link for every model. {guide} for app files, "
                               f"and {_WARRANTY_LINE} can help with a chair you own.\n\nWhich model is it?")
    if re.search(r"\b(?:need|want|get|have)\s+(?:my|the|our)\s+chair\s+(?:put\s+together|assembled|installed|set\s*up)\b", raw, _I) or (
            _INSTALL_RE.search(raw) and _HAS_CHAIR_RE.search(raw)):
        upset = "I'm sorry the setup has been this frustrating. " if re.search(r"\b(?:livid|nightmare|angry|upset|frustrat\w*|terrible)\b", raw, _I) else ""
        return "support.setup", (f"{upset}For help with a chair you already have, contact {_WARRANTY_LINE} with your model name. "
                                 f"{guide} for the assembly guide.\n\nWhite Glove, which includes assembly, is a delivery service, so ask {_SALES_LINE} whether anything can still be arranged for your order.")
    if re.search(r"\bdis-?assembled\b", raw, _I) and re.search(r"\b(?:come|comes|included|arrive\w*|deliver\w*)\b", raw, _I):
        return "policy.assembly", ("The listing shows two doorway widths: one with the chair assembled, and a smaller one with it taken apart. "
                                   "The chair needs assembly after it arrives. Standard curbside delivery **doesn't include assembly**; **White Glove** adds in-home delivery and assembly. "
                                   "Ask Sales to confirm your doorway with them before you order.\n\nWhich chair is it, and how wide is the narrowest door? I'll check the published widths.")
    if re.search(r"\bhow\s+(?:long|hard|difficult|easy)\b[^.?!]{0,40}\b(?:put\s+together|assembl\w*|set\s*up|install)\b|\brequires?\s+as\w*mbl\w*|\bassembly\s+required\b", raw, _I):
        details = side_details(product, fields=("Shipping boxes",)) if product is not None else ""
        return "policy.assembly", ((f"{name} publishes this:\n{details}\n\n" if details else "") +
                                   f"I don't have a published assembly time{' for ' + name if product is not None else ''}. Standard curbside delivery **doesn't include assembly**, so plan to set the chair up, "
                                   f"or choose White Glove, which adds in-home delivery and assembly. {white_glove_fee_facts()}")
    control = re.search(r"\bcan\b[^.?!]{0,50}\b(?:be\s+)?turn(?:ed)?\s+off\b|\b(?:get|be|go)\s+(?:any\s+)?(?:warmer|hotter)\b|\b(?:heat\w*)\b[^.?!]{0,40}\b\d{2,3}\s*degrees\b", raw, _I)
    if control and re.search(r"\b(?:feet|foot|calf|roller\w*|heat\w*|arms?|airbags?|legs?)\b", raw, _I):
        what = "a heater temperature" if re.search(r"\b(?:warm|hot|degrees|heat)", raw, _I) else "whether that part can be turned off by itself"
        return "catalog.not_published", (f"The published specs for {name} don't state {what}, so I won't guess. {guide} for the controls, "
                                         f"or {_SALES_LINE} can check a specific model.")
    return None
