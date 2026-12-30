"""Deterministic answers for common warranty questions.

These replies use published contacts and policy pages only. They never approve
a replacement, refund, repair quote, technician visit, or timeline.
"""

from __future__ import annotations

import re
from typing import Optional

try:
    from config import (
        SALES_PHONE,
        WARRANTY_BUSINESS_HOURS,
        WARRANTY_PHONE,
        WARRANTY_PUBLIC_EMAIL as WARRANTY_TEAM_EMAIL,
    )
except ImportError:  # pragma: no cover
    SALES_PHONE = "+1-888-848-2630 ext. 2"
    WARRANTY_PHONE = "+1-888-848-2630 ext. 3"
    WARRANTY_BUSINESS_HOURS = "Mon-Fri, 10:00 AM - 6:00 PM CST"
    WARRANTY_TEAM_EMAIL = "service@osakititan.com"

from warranty_defaults import DEFAULT_WARRANTY_DOMAIN, normalize_warranty_domain

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_SPANISH_RE = re.compile(
    r"\b(?:qué|que|cómo|como|cuánto|cuanto|dónde|donde|por qué|porque|"
    r"hola|gracias|silla|garantía|garantia)\b",
    re.I,
)
_GIBBERISH_RE = re.compile(
    r"^(?:asdfg?h?j?k?l?|qwer+t?y?|zxcv+b?n?m?|[sdfghjkl]{5,})$",
    re.I,
)

_WARRANTY_LENGTH_RE = re.compile(
    r"\b(?:how long|how many years?|what(?:'s| is) the (?:length|term|period) of)\b"
    r".{0,40}\bwarrant|"
    r"\bwarrant\w*.{0,20}\b(?:how long|how many years?|length|term|period|coverage)\b|"
    r"\b(?:warranty (?:length|term|period|coverage)|years? of (?:the )?warranty)\b",
    re.I,
)
_COVERED_RE = re.compile(
    r"\b(?:is (?:this|it|that|my (?:chair|issue|problem)) covered|"
    r"(?:does|do) (?:the )?warrant\w* cover|"
    r"under warrant\w*|warrant\w* cover)\b",
    re.I,
)
_REPLACE_RE = re.compile(
    r"\b(?:will you replace|replace (?:my|the) (?:chair|unit)|"
    r"send me a new chair|new chair instead)\b",
    re.I,
)
_SEND_PART_RE = re.compile(
    r"\b(?:just send|send|ship|mail)\b.{0,30}\b(?:new\s+)?(?:parts?|remote|controller|fuse|airbag|cover|cord)\b|"
    r"\b(?:new|replacement)\s+(?:parts?|remote|controller)\b|"
    r"\b(?:parts?\s+diagram|exploded\s+view)\b",
    re.I,
)
_REFUND_RE = re.compile(
    r"\b(?:refund|money back|chargeback)\b",
    re.I,
)
_RETURN_RE = re.compile(
    r"\b(?:return (?:it|the chair|my chair|this)|send it back|"
    r"can i return|want to return)\b",
    re.I,
)
_REPAIR_COST_RE = re.compile(
    r"\b(?:how much|what(?:'s| is) the (?:cost|price|fee)|"
    r"repair cost|cost of (?:a |the )?repair|pay for (?:a |the )?repair|"
    r"out of pocket)\b.{0,40}\b(?:repair|fix|service|technician|labor)\b|"
    r"\b(?:repair|service call|technician)\b.{0,25}\b(?:cost|price|fee|charge)\b",
    re.I,
)
_PART_SHIP_COST_RE = re.compile(
    r"\b(?:pay for shipping|shipping (?:for|on) (?:the )?parts?|"
    r"parts? shipping|freight for (?:the )?parts?)\b",
    re.I,
)
_TECH_WHEN_RE = re.compile(
    r"\b(?:when|how soon).{0,40}\b(?:technician|tech(?:nician)? visit|"
    r"service (?:tech|visit|appointment|call)|repair (?:person|tech|visit))|"
    r"\b(?:technician|tech)\b.{0,30}\b(?:come|arrive|visit|scheduled)|"
    r"\b(?:do you have|is there|are there|can you send)\b.{0,40}\btechnicians?\b|"
    r"\btechnicians?\b.{0,40}\b(?:come|to (?:the |my )?house|on[- ]?site|home)\b|"
    r"\b(?:house|home)\s+(?:visit|service|call)\b",
    re.I,
)
_HOW_LONG_RE = re.compile(
    r"\bhow long (?:will|does|is) this (?:take|going to take)|"
    r"\bhow long (?:will|does) (?:the )?(?:repair|fix|service|case)\b|"
    r"\b(?:eta|timeline) (?:for|on) (?:the )?(?:repair|case|service)\b",
    re.I,
)
_CASE_STATUS_RE = re.compile(
    r"\b(?:status|update) of my (?:case|ticket|claim|warranty)|"
    r"\b(?:my )?(?:case|ticket|claim) status\b|"
    r"\bwhat(?:'s| is) the status of my (?:case|ticket|claim)\b",
    re.I,
)
_PHONE_RE = re.compile(
    r"\b(?:what(?:'s| is)|whats)\b.{0,20}\b(?:phone|number|email|contact)|"
    r"\b(?:phone number|call you|contact (?:number|info|information|email))\b|"
    r"\bhow do i (?:call|reach|contact)\b",
    re.I,
)
_MODEL_WHERE_RE = re.compile(
    r"\b(?:where|how)\b.{0,40}\b(?:find|locate|look|read)\b.{0,45}"
    r"\b(?:model\s+(?:number|name|label)|serial)|"
    r"\bwhere(?:'s|\s+is|\s+are)\s+(?:the\s+|my\s+)?(?:model|serial)\b|"
    r"\b(?:can't|cannot|couldn't|could not)\s+find\s+(?:the\s+|my\s+)?"
    r"(?:model|serial)\b",
    re.I,
)
_DONT_KNOW_RE = re.compile(
    r"^\s*(?:i\s+)?(?:don'?t|do not)\s+know\b|"
    r"^\s*(?:not sure|no idea|idk|dunno)\s*[.!?]*\s*$|"
    r"\b(?:can't|cannot|couldn'?t)\s+(?:check|tell|see|find out)\b",
    re.I,
)
_CONFUSION_RE = re.compile(
    r"\b(?:i\s+)?(?:don'?t|do not)\s+understand\b|"
    r"\bwhat does this mean\b|\bwhat do you mean\b|"
    r"\b(?:can you )?(?:explain|clarify)\b|"
    r"\bnone of (?:these|those|the) (?:choices?|options?)\b",
    re.I,
)
_ALREADY_TRIED_RE = re.compile(
    r"\b(?:i\s+)?(?:already|just) tried\b|\bthat didn'?t work\b|"
    r"\bstill (?:the same|not working|doesn'?t work)\b|"
    r"\bdid that already\b",
    re.I,
)
_EXTENDED_COVER_RE = re.compile(
    r"\bextended warrant|"
    r"\bwarrant\w*.{0,60}\bcover|"
    r"\bwhat does (?:the |it |extended )?warrant|"
    r"\bwhat does it cover\b",
    re.I,
)
_WHITE_GLOVE_RE = re.compile(
    r"\bwhite[- ]?glove\b.{0,90}\b("
    r"include|included|assembly|install|set\s*up|living\s+room|packaging|"
    r"what(?:'s| is)|fee|cost|\$\d"
    r")|"
    r"\b("
    r"include|included|assembly|what(?:'s| is) included"
    r").{0,90}\bwhite[- ]?glove\b|"
    r"\bwhite[- ]?glove\b",
    re.I,
)
_BLUETOOTH_PAIR_RE = re.compile(
    r"\b(?:how do i|how to|help(?: me)?)\b.{0,40}\b(?:pair|connect)\b.{0,40}\bbluetooth|"
    r"\bpair(?:ing)? (?:my |the )?(?:chair|bluetooth)|"
    r"\bbluetooth.{0,40}\b(?:pair|connect|set up|setup)\b",
    re.I,
)
_BLUETOOTH_FAULT_RE = re.compile(
    r"\b(?:will\s+not|won't|does\s+not|doesn't|cannot|can't)\s+(?:pair|connect)\b|"
    r"\bbluetooth\s+(?:connection\s+)?(?:fault|problem|failure|issue)\b",
    re.I,
)
_FSA_RECEIPT_RE = re.compile(
    r"\b(?:fsa|hsa|flexible spending|health savings)\b|"
    r"\breceipt\b.{0,40}\b(?:fsa|hsa|eligible)|"
    r"\b(?:fsa|hsa|eligible).{0,40}\breceipt\b",
    re.I,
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
    re.I,
)
_MANUAL_REQUEST_RE = re.compile(
    r"\b(?:pdf|user)\s+manual\b|"
    r"\bmanual\s+pdf\b|"
    r"\b(?:send|email|need|want|where|get|download|looking for)\b.{0,40}\bmanual\b|"
    r"\bmanual\b.{0,20}\b(?:pdf|download|link)\b",
    re.I,
)
_UNASSEMBLED_SHIP_RE = re.compile(
    r"\b(?:ship(?:ped|s)?|arrive[sd]?|comes?|delivered)\b.{0,40}\b(?:unassembled|not assembled|in pieces|disassembled)\b|"
    r"\b(?:unassembled|not assembled|in pieces|disassembled)\b.{0,40}\b(?:ship(?:ped|s)?|arrive|delivery|box|chairs?)\b|"
    r"\bchairs?\s+shipped\s+unassembled\b",
    re.I,
)
_CHAIR_HEIGHT_RE = re.compile(
    r"\b(?:min(?:imum)?|standing|reclined|chair)\s+heights?\b|"
    r"\bheights?\s+(?:requirement|clearance|minimum|of the chair)\b|"
    r"\bhow\s+(?:tall|high)\s+is\b|"
    r"\bminimum\s+height\b",
    re.I,
)
_UNASSEMBLED_DIMENSION_RE = re.compile(
    r"\b(?:unassembled|disassembled|in pieces|boxed|carton)\b.{0,40}"
    r"\b(?:dimension|size|width|measurement)s?\b|"
    r"\b(?:dimension|size|width|measurement)s?\b.{0,40}"
    r"\b(?:unassembled|disassembled|in pieces|boxed)\b",
    re.I,
)
_PARTS_PURCHASE_RE = re.compile(
    r"\b(?:parts?[-\s]?only|paid\s+parts?|d-?clip|retaining\s+lock)\b|"
    r"\b(?:buy|purchase|order)\b.{0,40}\b(?:spare\s+)?parts?\b",
    re.I,
)
_BOX_CONTENTS_RE = re.compile(
    r"\bwhat(?:'s| is|s)\s+in\s+the\s+box\b|\bbox\s+contents\b|"
    r"\bwhat\s+comes\s+in\s+the\s+box\b",
    re.I,
)
_NARROW_MODEL_RE = re.compile(
    r"\b(?:under|less\s+than|narrower\s+than|at\s+most)\s+"
    r"(\d{2}(?:\.\d+)?)\s*(?:\"|in\b|inch(?:es)?)",
    re.I,
)
_DISCOUNT_CODE_RE = re.compile(
    r"\b(?:discount|promo|coupon)\s+code\b|c[oó]digo\s+de\s+descuento|\bdescuento\b",
    re.I,
)
_ASSEMBLY_HOWTO_RE = re.compile(
    r"\b(?:how\s+(?:do|can)\s+(?:i|you|we)|how\s+to|how\s+do\s+you)\b.{0,40}\b"
    r"(?:assembl(?:e|y|ing)|install(?:ation)?|set\s*up)\b|"
    r"\bassembl(?:y|e|ing)\s+(?:instructions?|guide|video|manual|steps?)\b",
    re.I,
)
_AIR_INTENSITY_RE = re.compile(
    r"\b(?:airbags?|air bags?|air)\b.{0,50}\b(?:too\s+(?:intense|strong|hard|much)|over[\s-]?inflat)|"
    r"\b(?:too\s+(?:intense|strong|hard)|over[\s-]?inflat).{0,50}\b(?:airbags?|air bags?|air)|"
    r"\b(?:lower|reduce|turn\s+down)\b.{0,40}\b(?:air\s+)?(?:intensity|pressure|airbags?)\b|"
    r"\bhow\s+(?:do|can)\s+i\b.{0,40}\b(?:lower|reduce|turn\s+down).{0,24}\b(?:intensity|pressure|airbags?)|"
    r"\b(?:not|isn'?t|aren'?t|don'?t|doesn'?t|dont|does not|do not)\s+squeez\w*|"
    r"\bnot\s+enough\s+(?:pressure|squeeze)\b|"
    r"\b(?:too\s+)?(?:small|petite)(?:[\s-]?framed)?\b.{0,60}\b(?:squeez|pressure|shoulder|arm)|"
    r"\b(?:squeez\w*|pressure).{0,40}\b(?:small|petite|short|thin)\b",
    re.I,
)
_WARRANTY_REGISTER_RE = re.compile(
    r"\b(?:do i (?:need|have) to|need to|must i|should i|have to)\b.{0,48}\bregist\w*.{0,48}\bwarrant|"
    r"\bregist\w*.{0,48}\b(?:my |the )?(?:chair|product|massage).{0,48}\bwarrant|"
    r"\bwarrant\w*.{0,40}\bregist|"
    r"\bregist\w*\s+(?:for|to (?:get|have|activate))\s+(?:the\s+)?warrant",
    re.I,
)
_ACCESSORY_COMPAT_RE = re.compile(
    r"\b(?:aromodule|aro[\s-]?module|ottoman|accessory|attachment)\b.{0,40}\b(?:fit|compatible|work with)|"
    r"\b(?:does|will|can)\b.{0,48}\b(?:aromodule|aro[\s-]?module|ottoman|accessory|attachment)\b.{0,40}\bfit|"
    r"\bdoes\b.{0,40}\bfit\b.{0,40}\b(?:osaki|titan|platinum|escape|duo|chair)\b",
    re.I,
)
_AUTO_CHECK_RE = re.compile(
    r"\b(?:auto[\s-]?check|automatic\s+check)\b|"
    r"\bhow\s+(?:do|can)\s+i\b.{0,40}\b(?:start|run|begin)\b.{0,30}\b(?:body[\s-]?scan|auto)\b|"
    r"\b(?:start|run|begin)\b.{0,20}\b(?:the\s+)?(?:auto[\s-]?check|body[\s-]?scan)\b",
    re.I,
)
_WATTS_RE = re.compile(
    r"\b(?:watts?|wattage|power\s+draw|amps?|amperage)\b",
    re.I,
)
_PARTS_DIAGRAM_RE = re.compile(
    r"\b(?:parts?\s+diagram|exploded\s+view|schematic)\b|"
    r"\b(?:replacement|spare)\s+parts?\b",
    re.I,
)
_PAYMENT_PURCHASE_RE = re.compile(
    r"\b(?:how\s+(?:can|do)\s+(?:i|we|you)\s+pay|"
    r"how\s+to\s+pay|"
    r"ways?\s+to\s+pay|"
    r"payment\s+methods?|"
    r"methods?\s+of\s+payment|"
    r"pay\s+(?:with|by|using)\b|"
    r"financing|affirm|klarna|afterpay|"
    r"monthly\s+payments?|"
    r"payment\s+plan|"
    r"how\s+(?:can|do)\s+(?:i|we|you)\s+(?:buy|purchase)|"
    r"how\s+to\s+(?:buy|purchase)\b|"
    r"(?:accept|take|offer)\s+(?:credit\s+cards?|debit|affirm|paypal|financing)|"
    r"(?:credit\s+cards?|paypal)\s+(?:accepted|ok|okay|allowed)\b"
    r")",
    re.I,
)
_WEIGHT_CAPACITY_SHOP_RE = re.compile(
    r"\b(?:anything|something|chair|model|option|options)\b.{0,40}"
    r"\b(?:for|over|above|up\s+to)\b.{0,12}"
    r"\b\d{2,4}\s*(?:lb|lbs|pounds?)\b|"
    r"\b\d{2,4}\s*(?:lb|lbs|pounds?)\b.{0,24}"
    r"\b(?:or\s+above|or\s+more|and\s+above|capacity|limit|user\s+weight)\b|"
    r"\b(?:weight\s+capacity|user\s+weight|max(?:imum)?\s+weight)\b.{0,40}"
    r"\b(?:recommend|looking|need|want|have|support|handle)\b|"
    r"\b(?:recommend|looking|need|want|have)\b.{0,40}"
    r"\b(?:weight\s+capacity|user\s+weight|max(?:imum)?\s+weight|\d{2,4}\s*(?:lb|lbs|pounds?))\b",
    re.I,
)
_PRICE_COMPARE_SHOP_RE = re.compile(
    r"\b(?:costco|walmart|amazon|sam'?s\s+club)\b.{0,60}"
    r"\b(?:price|priced|\$\s*\d|different|cheaper|expensive|discount|deal)\b|"
    r"\b(?:price|priced|\$\s*\d|different|cheaper|expensive)\b.{0,60}"
    r"\b(?:costco|walmart|amazon|sam'?s\s+club|here|your\s+site|website)\b|"
    r"\b(?:here|your\s+(?:site|store|price)|website)\b.{0,40}\b(?:different|higher|lower|more)\b",
    re.I,
)
_PREPURCHASE_SHIP_ETA_RE = re.compile(
    r"\b(?:how\s+long|how\s+many\s+days?|how\s+soon|how\s+fast|what(?:'s|\s+is)\s+the\s+(?:eta|lead\s+time))\b"
    r".{0,48}\b(?:ship(?:ping|ment)?|deliver(?:y|ies)?|arriv\w*|get\s+delivered|receive)\b|"
    r"\b(?:how\s+long|how\s+soon|how\s+fast)\b.{0,40}\b(?:to\s+)?(?:get\s+delivered|receive|arriv\w*)\b|"
    r"\b(?:estimate|estimated|approx(?:imate)?)\b.{0,24}\b(?:ship(?:ping)?|deliver(?:y)?)\b|"
    r"\b(?:ship(?:ping)?|deliver(?:y)?)\s+eta\b|\bshipping\s+eta\b|"
    r"\b(?:ship(?:ping)?|deliver(?:y)?)\b.{0,40}\b(?:if\s+i\s+(?:buy|order|purchase)|before\s+i\s+buy|when\s+i\s+order)\b|"
    r"\bif\s+i\s+(?:buy|order|purchase)\b.{0,48}\b(?:when|how\s+soon|arriv\w*|get\s+(?:it|here)|ship\w*|deliver\w*|receive)\b|"
    r"\b(?:when|how\s+soon)\b.{0,48}\b(?:arriv\w*|ship\w*|deliver\w*|get\s+(?:it|here|the\s+chair)|receive)\b"
    r".{0,40}\bif\s+i\s+(?:buy|order|purchase)\b|"
    r"\bwhen\s+can\s+i\s+get\b.{0,40}\b(?:chair|it)\b.{0,40}\bif\s+i\s+(?:buy|order|purchase)\b|"
    r"\bhow\s+fast\b.{0,40}\b(?:get|receive|have)\b|"
    r"\bafter\s+placing\b.{0,30}\border\b|"
    r"\bprojected\s+delivery\b|"
    r"\bby\s+(?:christmas|xmas|the\s+holidays?)\b|"
    r"\blead\s+time\b|\bshipping\s+time\b|\bdelivery\s+time\b|\btransit\s+time\b",
    re.I,
)
_FEATURE_SHOP_RE = re.compile(
    r"\b(?:ai\s+)?health\s*pro\b|"
    r"\bwhat\s+model\s+(?:it\s+)?(?:has|have|includes?|comes?\s+with)\b|"
    r"\b(?:which|what)\s+(?:model|chair|product)\b.{0,40}\b(?:has|have|includes?|with)\b|"
    r"\bdoes\b.{0,40}\b(?:model|chair)\b.{0,24}\bhave\b|"
    r"\blooking\s+for\b.{0,40}\b(?:feature|with|that\s+has)\b",
    re.I,
)
_DEALER_DEMO_SHOP_RE = re.compile(
    # "try to operate the chair" describes using an owned chair, not a demo.
    r"\b(?:where|how)\b.{0,40}\b(?:demo|try|test|sit\s+in)\b(?!\s+(?:to|and|again)\b)|"
    r"\b(?:demo|try|test)\b(?!\s+(?:to|and|again)\b).{0,40}\b(?:chair|model|showroom|dealer|store)\b|"
    r"\b(?:local|nearby|nearest)\s+(?:dealer|retailer|showroom|store)\b|"
    r"\b(?:dealer|retailer)\s+locator\b",
    re.I,
)
_AIR_NOT_INFLATING_RE = re.compile(
    r"\b(?:will\s+not|won't|does\s+not|doesn't|cannot|can't|not)\s+"
    r"(?:inflat(?:e|ing)|stay\s+inflated)\b|"
    r"\bno\s+air\b|\bnot\s+inflating\b",
    re.I,
)
_ASSEMBLY_FAULT_RE = re.compile(
    r"\b(?:will\s+not|won't|cannot|can't|does\s+not|doesn't)\s+"
    r"(?:assembl(?:e|y)|attach|install|fit|go\s+together)\b|"
    r"\b(?:missing|broken|damaged)\s+(?:part|piece|bolt|screw|panel|footrest)\b|"
    r"\b(?:won't|will\s+not|can't)\s+(?:attach|go\s+on|fit\s+together)\b",
    re.I,
)

_DESCRIPTION_TEXT_NODES = frozenset({
    "delivery_missing_parts_q",
    "delivery_other_problem_q",
    "install_model",
})


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _reprompt(node: dict) -> str:
    prompt = str((node or {}).get("prompt") or "").strip()
    if prompt:
        return prompt
    return "Please choose one of the options above to continue."


def _domain_from(ticket) -> str:
    if ticket is None:
        return DEFAULT_WARRANTY_DOMAIN
    return normalize_warranty_domain(str(getattr(ticket, "domain", "") or ""))


def _is_exact_option_text(node: dict, text: str) -> bool:
    norm = _normalize(text)
    if not norm:
        return False
    for opt in (node or {}).get("options") or []:
        label = _normalize(str(opt.get("label") or ""))
        key = _normalize(str(opt.get("answer_key") or ""))
        if norm == label or (key and norm == key):
            return True
    return False


def _join(lead: str, node: dict, *, reprompt: bool = True) -> str:
    text = lead.rstrip()
    if not reprompt:
        return text
    return f"{text}\n\n{_reprompt(node)}"


def _join_without_issue_menu(lead: str, node: dict) -> str:
    """Sales/how-to answers should not reopen setup / delivery / malfunction."""
    node_id = str((node or {}).get("node_id") or "")
    if node_id in ("", "root", "issue_type"):
        return _join(lead, node, reprompt=False)
    return _join(lead, node)


def _contact_blurb() -> str:
    return (
        f"Warranty support is **{WARRANTY_PHONE}**, {WARRANTY_BUSINESS_HOURS}. "
        f"Email **{WARRANTY_TEAM_EMAIL}**."
    )


def _policy_url(domain: str, path: str) -> str:
    from store_config import get_storefront_base_url

    return f"{get_storefront_base_url(domain).rstrip('/')}/{path.lstrip('/')}"


def _warranty_length_answer(domain: str) -> str:
    url = _policy_url(domain, "pages/warranty")
    return (
        "Coverage depends on the chair model and the original purchase date. "
        "This chat cannot confirm or approve a claim. The warranty team does that "
        "after reviewing your case.\n\n"
        "The published storefront terms describe standard coverage as **three (3) years** "
        "for defects in parts or workmanship, with year 1 covering "
        "parts and labor, and years 2 and 3 covering parts only. Extended plans are sold at purchase on some chairs: the 4-year plan covers "
        "parts and labor for 2 years and parts for 4, and the 5-year plan covers parts and "
        "labor for 3 years and parts for 5. "
        "Your chair may differ.\n\n"
        f"Full terms: {url}\n\n"
        f"{_contact_blurb()}"
    )


def _returns_lead(domain: str) -> str:
    url = _policy_url(domain, "pages/sales-policy")
    return (
        "This chat cannot start a return, refund, or RMA. "
        f"**Sales** handles that at **{SALES_PHONE}**, and I have not changed your order.\n\n"
        "The published return window is **30 days from delivery**, with both-way freight "
        "paid by the customer and an RMA required first. White Glove fees are not refundable.\n\n"
        f"Full policy: {url}"
    )


def _replacement_answer() -> str:
    return (
        "This chat cannot approve a replacement chair or ship a part. "
        "After we finish the questions here, the warranty team reviews the case and decides "
        "the next step. Nothing has been approved.\n\n"
        f"{_contact_blurb()}"
    )


def _cost_answer() -> str:
    return (
        "I won't quote a repair cost, service-call fee, or part-shipping charge here. "
        "Those depend on the chair, the part, and whether the team finds the issue in warranty. "
        "Nothing has been billed from this chat.\n\n"
        f"{_contact_blurb()}"
    )


def _timing_answer() -> str:
    return (
        "Nothing has been scheduled from this chat, and I can't promise a technician visit, "
        "repair date, or case timeline. A callback has not been booked.\n\n"
        f"{_contact_blurb()}"
    )


def _phone_answer() -> str:
    return (
        f"{_contact_blurb()}\n"
        f"For sales, orders, or returns, call **{SALES_PHONE}**."
    )


def _model_where_answer() -> str:
    return (
        "Look for the model name on the serial-number sticker on the chair base, "
        "but check it only if it is visible and easy to reach. "
        "You can use **Snap a photo of the serial sticker** to help read a visible label. "
        "Do not lift, tip, or open the chair to find it. "
        "If the label is inaccessible or unreadable, ask for a person to help identify your chair."
    )


def _white_glove_answer(domain: str) -> str:
    from sales_policy import white_glove_fee_facts

    url = _policy_url(domain, "pages/shipping-handling")
    return (
        "**White Glove** is in-home delivery plus assembly of the chair. "
        "Standard curbside delivery does not include assembly. "
        f"{white_glove_fee_facts()} This chat cannot add White Glove to an order or book a crew.\n\n"
        "Published details: the usual team is two people; they do not move your furniture, "
        "remove doors, or haul away an old chair. The White Glove fee is not refundable. "
        "Sales confirms the amount for your address and whether it is on your order.\n\n"
        f"Full details: {url}\n\n"
        f"Call **{SALES_PHONE}** for White Glove, fees, or scheduling."
    )


def _bluetooth_pair_answer() -> str:
    return (
        "This chat does not walk through a model-specific pairing sequence. "
        "On most Osaki and Titan chairs, Bluetooth is turned on from the remote or tablet, "
        "then you pair from your phone's Bluetooth list. Button names differ by model.\n\n"
        "If pairing still fails after that, choose **setup** below if you are assembling the chair, "
        "or **malfunction** if an already-setup chair will not connect.\n\n"
        f"{_contact_blurb()}"
    )


def _fsa_receipt_answer() -> str:
    return (
        "This chat cannot issue an FSA/HSA letter or a copy of your receipt. "
        f"**Sales** handles order documents at **{SALES_PHONE}**. I have not changed your order."
    )


def _hallway_model_name(text: str, ticket=None) -> str:
    try:
        from product_catalog import resolve_model_name  # noqa: WPS433

        named = resolve_model_name(text)
        if named:
            return named
    except Exception:
        pass
    return str(getattr(ticket, "model_name", "") or "").strip()


def _hallway_opening_inches(text: str) -> Optional[float]:
    try:
        from sales_constraints import doorway_width_from_text  # noqa: WPS433

        inches = doorway_width_from_text(text)
        if inches is not None:
            return inches
    except Exception:
        pass
    match = re.search(
        r"(\d{2}(?:\.\d+)?)\s*(?:\"|in(?:ch(?:es)?)?)\s+(?:wide\s+)?"
        r"(?:hallway|door|doorway|opening|stair)|"
        r"(?:hallway|door|doorway|opening|stair).{0,24}?"
        r"(\d{2}(?:\.\d+)?)\s*(?:\"|in(?:ch(?:es)?)?)",
        text or "",
        re.I,
    )
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    try:
        width = float(raw)
    except (TypeError, ValueError):
        return None
    if 20 <= width <= 48:
        return width
    return None


def _hallway_fit_answer(text: str, ticket=None) -> str:
    """Compare the shopper's opening to published assembled / disassembled doorway width."""
    model = _hallway_model_name(text, ticket)
    inches = _hallway_opening_inches(text)
    fit = None
    if model:
        try:
            from sales_spec_index import lookup_fit_spec  # noqa: WPS433

            fit = lookup_fit_spec(model)
        except Exception:
            fit = None

    lines = [
        "We check hallway and door fit against the **published doorway width** "
        "for the model — assembled and, when listed, disassembled. "
        "Measure the **narrowest opening** on the path (door, hallway, or stair width).",
    ]
    if model and fit is not None and fit.door_asm_in is not None:
        from sales_spec_index import doorway_ok  # noqa: WPS433

        lines.append(f"**{model}** published doorway:")
        lines.append(f"- Assembled: **{fit.door_asm_in:g} in**")
        if fit.door_dis_in is not None:
            lines.append(f"- Disassembled: **{fit.door_dis_in:g} in**")
        if inches is not None:
            if doorway_ok(model, limit_in=inches, mode="assembled"):
                lines.append(
                    f"A **{inches:g} in** opening is at least as wide as the assembled figure, "
                    "so that published width fits."
                )
            else:
                lines.append(
                    f"The assembled figure is wider than a **{inches:g} in** opening."
                )
                if fit.door_dis_in is not None:
                    if doorway_ok(model, limit_in=inches, mode="disassembled"):
                        lines.append(
                            "The disassembled figure fits that width. "
                            "I won't promise a delivery crew will disassemble on site."
                        )
                    else:
                        lines.append(
                            "Even the disassembled figure is wider than that opening."
                        )
        else:
            lines.append(
                "Tell me the width in inches of the **narrowest door or hallway** on the path "
                "and I will compare it to those numbers."
            )
    elif model:
        lines.append(
            f"I don't have a published doorway number for **{model}**. "
            "Share the **narrowest opening in inches** and Sales can still check "
            f"at **{SALES_PHONE}**."
        )
    elif inches is not None:
        lines.append(
            f"A **{inches:g} in** opening is tight for some chairs. "
            "Which **model** should I compare against the published doorway figures?"
        )
    else:
        lines.append(
            "Tell me the **model** and the **narrowest door or hallway width in inches**, "
            "and I will compare them to the published doorway figures."
        )
    lines.append(
        "This check is **width only**. It does not confirm a stair turn, furniture in the path, "
        "or that White Glove will remove a door."
    )
    return "\n".join(lines)


def _is_air_intensity_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _AIR_NOT_INFLATING_RE.search(raw):
        return False
    return bool(_AIR_INTENSITY_RE.search(raw))


def _air_intensity_answer() -> str:
    return (
        "This chat's **air** path is for bags that **will not inflate**. "
        "It does not cover bags that feel **too strong** or **not strong enough**.\n\n"
        "Published warranty materials do not list a model-specific control for raising or lowering "
        "air pressure, so I will not invent a remote setting. A smaller or larger body can change "
        "how the bags feel; that is not, by itself, a broken bag.\n\n"
        "Look up your exact model at [https://www.otasupport.com](https://www.otasupport.com) "
        "for the remote buttons that are documented there. "
        "If a bag **stays over-inflated and will not release**, or **never inflates**, say that — "
        "that is a malfunction."
    )


def _auto_check_answer() -> str:
    return (
        "I don't have a published button sequence for starting the **automatic body check** "
        "on this model, so I won't guess the remote buttons.\n\n"
        "Look up your exact model at [https://www.otasupport.com](https://www.otasupport.com). "
        "If the check starts and then shows a **fault code**, tell me the code."
    )


def _watts_answer() -> str:
    return (
        "A **wattage** or power-draw figure for this chair is not in the published specs I can quote. "
        "I won't estimate it.\n\n"
        "The manual for your exact model is at [https://www.otasupport.com](https://www.otasupport.com)."
    )


def _parts_diagram_answer() -> str:
    return (
        "I can't send a **parts diagram** or ship a part from this chat. "
        "Email **service@osakititan.com** with the chair model, the broken piece, and a photo. "
        "Warranty reviews parts requests; nothing has been approved here.\n\n"
        f"You can also call **{WARRANTY_PHONE}**."
    )


def _manual_request_answer() -> str:
    return (
        "I can't attach a PDF from this chat. "
        "The manual for your exact model is at "
        "[https://www.otasupport.com](https://www.otasupport.com)."
    )


def _unassembled_ship_answer(domain: str) -> str:
    from sales_policy import TOPIC_SHIPPING, policy_answer  # noqa: WPS433

    shipping = policy_answer(TOPIC_SHIPPING, domain, "Does the chair ship unassembled?")
    if shipping:
        return shipping
    return (
        "Assembly is not included — the chair ships with instructions and tools. "
        "I won't guess which models arrive in more than one piece."
    )


def _published_height_lines(model_name: str) -> list[str]:
    try:
        from sales_spec_index import lookup_fit_spec  # noqa: WPS433
    except Exception:
        return [f"I don't have a published height for **{model_name}**."]
    spec = lookup_fit_spec(model_name)
    details = dict(spec.details) if spec is not None else {}
    standing = str(details.get("Standing height") or "").strip()
    reclined = str(details.get("Fully reclined height") or "").strip()
    label = spec.name if spec is not None and spec.name else model_name
    if not standing and not reclined:
        return [f"I don't have a published height for **{label}**."]
    lines = [f"**{label}** published chair heights:"]
    if standing:
        lines.append(f"- Standing height: **{standing}**")
    if reclined:
        lines.append(f"- Fully reclined height: **{reclined}**")
    return lines


def _chair_height_answer(text: str, ticket=None) -> str:
    """Quote published chair heights. A missing number stays missing."""
    models: list[str] = []
    try:
        from product_catalog import resolve_model_name  # noqa: WPS433

        chunks = re.split(r"\band\b|,|&", text or "", flags=re.I)
        for chunk in [text, *chunks]:
            named = resolve_model_name(chunk or "")
            if named and named not in models:
                models.append(named)
    except Exception:
        pass
    if not models:
        saved = str(getattr(ticket, "model_name", "") or "").strip()
        if saved:
            models.append(saved)
    lines: list[str] = []
    if models:
        for model in models:
            lines.extend(_published_height_lines(model))
    else:
        lines.append(
            "Tell me the chair model and I can check the published standing and reclined heights."
        )
    lines.append(
        "These are chair dimensions from the published spec sheet, not a minimum user height. "
        "I won't invent a user-height limit that is not published."
    )
    return "\n".join(lines)


def _assembly_howto_answer() -> str:
    return (
        "This chat does not walk through a model-specific assembly sequence. "
        "Published setup guides are at [https://www.otasupport.com](https://www.otasupport.com) — "
        "look up your exact model there.\n\n"
        "If a part will not attach, a piece is missing, or an already-assembled chair is wrong, "
        "say that and we can continue with **setup** or a **malfunction**."
    )


def _warranty_register_answer() -> str:
    return (
        "I won't invent a registration rule here. Whether a product registration is required "
        "for coverage depends on the **purchase channel and the warranty terms that came with "
        "your chair**.\n\n"
        "Check the warranty card or the page linked from your order, or ask Warranty at "
        f"**{WARRANTY_PHONE}** / **{WARRANTY_TEAM_EMAIL}** with your model and proof of purchase. "
        "This chat has not registered a chair or opened a claim."
    )


def _accessory_compat_answer() -> str:
    return (
        "Accessory fit (for example an **Aromodule**, ottoman, or add-on) is a **Sales** "
        "compatibility question, not a repair intake.\n\n"
        f"Contact Sales at **{SALES_PHONE}** with both product names, or continue in the Sales chat. "
        "I will not mark the chair as defective for an accessory-fit question."
    )


def _is_payment_or_purchase_question(text: str) -> bool:
    """Checkout / financing / how-to-pay — Sales, not warranty intake."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _REPAIR_COST_RE.search(raw) or _PART_SHIP_COST_RE.search(raw):
        return False
    if re.search(r"\b(?:repair|parts?|technician|service\s+call)\b", raw, re.I) and re.search(
        r"\bpay(?:ment|ing)?\b", raw, re.I
    ):
        return False
    return bool(_PAYMENT_PURCHASE_RE.search(raw))


def _payment_purchase_answer() -> str:
    return (
        "Payment and purchasing are handled by **Sales**, not this warranty chat. "
        "I cannot take a payment, change an order, or quote financing terms here.\n\n"
        "**Affirm** (pay over time) appears at checkout on the store once you pick a chair — "
        "the monthly amount and any interest depend on Affirm's approval, so I won't quote a rate.\n\n"
        f"For payment methods, checkout help, or a purchase, call **Sales at {SALES_PHONE}**."
    )


def _is_owned_defect_context(text: str) -> bool:
    """True when the message is about a chair already owned / failing — stay in warranty."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(
        re.search(
            r"\b(?:(?:my|our)\s+chair|broken|defect(?:ive)?|malfunction(?:ing|s)?|not\s+working|"
            r"won'?t\s+(?:turn|power|start|move|work|recline)|"
            r"(?:does\s*n[o']?t|did\s*n[o']?t|do\s*n[o']?t|is\s*n[o']?t|can\s*n?[o']?t|cannot|will\s+not)\s+"
            r"(?:move|work|operate|turn\s+on|power\s+on|start|respond|recline|inflate|heat)|"
            r"stopped\s+(?:working|moving)|beep(?:s|ing|ed)?|(?:flash|blink)(?:es|ing|ed)|"
            r"troubleshoot(?:ing)?|error(?:\s*code)?|repair|technician|already\s+(?:bought|purchased|own)|"
            r"worked\s+(?:fine|properly|well)|plugged\s+it\s+in)\b",
            raw,
            re.I,
        )
    )


def _is_weight_capacity_shop_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _is_owned_defect_context(raw):
        return False
    return bool(_WEIGHT_CAPACITY_SHOP_RE.search(raw))


def _is_price_compare_shop_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _is_owned_defect_context(raw):
        return False
    if _REPAIR_COST_RE.search(raw) or _PART_SHIP_COST_RE.search(raw):
        return False
    return bool(_PRICE_COMPARE_SHOP_RE.search(raw))


def _is_prepurchase_ship_eta_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _is_owned_defect_context(raw):
        return False
    if re.search(
        r"\b(?:tracking|track(?:ing)?\s+(?:number|my)|fedex|ups|usps|my\s+order|"
        r"where\s+is\s+my|in\s+transit|never\s+arrived|my\s+chair|"
        r"(?:my|this)\s+order|can(?:not|'t)\s+i\s+track)\b",
        raw,
        re.I,
    ):
        return False
    return bool(_PREPURCHASE_SHIP_ETA_RE.search(raw))


def _is_feature_shop_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _is_owned_defect_context(raw):
        return False
    return bool(_FEATURE_SHOP_RE.search(raw))


def _is_dealer_demo_shop_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _is_owned_defect_context(raw):
        return False
    return bool(_DEALER_DEMO_SHOP_RE.search(raw))


def _sales_redirect_answer(topic: str) -> str:
    return (
        f"{topic} is handled by **Sales**, not this warranty chat. "
        "I won't recommend models, quote prices, compare storefronts, or promise a ship date here.\n\n"
        f"Call **Sales at {SALES_PHONE}**, or continue in the Sales chat with the model and details you care about."
    )


def _is_assembly_howto(text: str) -> bool:
    """How-to assembly questions only — a failed install is still a setup case."""
    raw = (text or "").strip()
    if not raw or _ASSEMBLY_FAULT_RE.search(raw):
        return False
    return bool(_ASSEMBLY_HOWTO_RE.search(raw))


def _white_glove_is_policy(text: str) -> bool:
    raw = text or ""
    if re.search(r"\b(?:damag|broken|missing|scratch|dent)\w*\b", raw, re.I):
        return False
    return bool(_WHITE_GLOVE_RE.search(raw))


def _named_models(text: str, ticket=None) -> list[str]:
    models: list[str] = []
    try:
        from product_catalog import resolve_model_name  # noqa: WPS433

        chunks = re.split(r"\band\b|,|&", text or "", flags=re.I)
        for chunk in [text, *chunks]:
            named = resolve_model_name(chunk or "")
            if named and named not in models:
                models.append(named)
    except Exception:
        pass
    if not models:
        saved = str(getattr(ticket, "model_name", "") or "").strip()
        if saved:
            models.append(saved)
    return models


def _detail(spec, label: str) -> str:
    if spec is None:
        return ""
    for key, value in spec.details:
        if key == label and str(value or "").strip():
            return str(value).strip()
    return ""


def _unassembled_dimension_answer(text: str, ticket=None) -> str:
    """Say when a boxed or in-pieces size is not on the sheet."""
    try:
        from sales_spec_index import lookup_fit_spec  # noqa: WPS433
    except Exception:
        lookup_fit_spec = None  # type: ignore
    models = _named_models(text, ticket)
    lines: list[str] = []
    if not models:
        lines.append("Tell me the chair model and I can check the published sizes.")
    for model in models:
        spec = lookup_fit_spec(model) if lookup_fit_spec else None
        label = spec.name if spec is not None and spec.name else model
        lines.append(f"I don't have a published unassembled or boxed size for **{label}**.")
        standing = _detail(spec, "Standing width")
        door = _detail(spec, "Minimum doorway (assembled)")
        apart = _detail(spec, "Minimum doorway (disassembled)")
        if standing:
            lines.append(
                f"Published standing width (the upright chair, not the size in pieces): **{standing}**"
            )
        if door:
            lines.append(f"Published assembled doorway: **{door}**")
        if apart:
            lines.append(f"Published disassembled doorway: **{apart}**")
        else:
            lines.append("A disassembled doorway width is not published for this model.")
    lines.append("I won't use the standing width as the unassembled dimension.")
    return "\n".join(lines)


def _parts_purchase_answer() -> str:
    return (
        "A paid parts purchase is handled by **Sales**, not as a warranty approval. "
        "This chat has not reserved or shipped a part.\n\n"
        f"Call **Sales at {SALES_PHONE}** with the part name, the chair model, and a photo. "
        "I won't send a manual in place of that request."
    )


def _box_contents_answer() -> str:
    return (
        "I don't have a published box-contents list in this chat, so I won't guess the pieces. "
        "The manual for the exact model is at "
        "[https://www.otasupport.com](https://www.otasupport.com)."
    )


def _narrow_model_answer(text: str) -> str:
    match = _NARROW_MODEL_RE.search(text or "")
    if match is None:
        return _sales_redirect_answer("Choosing a chair by width")
    try:
        from sales_spec_index import summarize_standing_width_at_most  # noqa: WPS433

        return summarize_standing_width_at_most(float(match.group(1)))
    except Exception:
        return _sales_redirect_answer("Choosing a chair by width")


def _discount_code_answer() -> str:
    return (
        "I can't create or share a discount code from this chat.\n\n"
        f"Call **Sales at {SALES_PHONE}** and they can tell you which published offers apply. "
        "I won't invent a percent off or a coupon."
    )


def is_sales_bound_opening_question(text: str) -> bool:
    """Policy/sales openings — answer these without the install/delivery/defect menu."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(
        _FSA_RECEIPT_RE.search(raw)
        or _HALLWAY_FIT_RE.search(raw)
        or _UNASSEMBLED_SHIP_RE.search(raw)
        or _CHAIR_HEIGHT_RE.search(raw)
        or _UNASSEMBLED_DIMENSION_RE.search(raw)
        or _PARTS_PURCHASE_RE.search(raw)
        or _BOX_CONTENTS_RE.search(raw)
        or _NARROW_MODEL_RE.search(raw)
        or _DISCOUNT_CODE_RE.search(raw)
        or _white_glove_is_policy(raw)
        or _is_assembly_howto(raw)
        or _WARRANTY_REGISTER_RE.search(raw)
        or _ACCESSORY_COMPAT_RE.search(raw)
        or _is_air_intensity_question(raw)
        or _is_payment_or_purchase_question(raw)
        or _is_weight_capacity_shop_question(raw)
        or _is_price_compare_shop_question(raw)
        or _is_prepurchase_ship_eta_question(raw)
        or _is_feature_shop_question(raw)
        or _is_dealer_demo_shop_question(raw)
    )


def _is_bluetooth_pairing_howto(text: str) -> bool:
    """How-to pairing questions only — a failed pair is a malfunction, not a FAQ."""
    raw = (text or "").strip()
    if not raw or _BLUETOOTH_FAULT_RE.search(raw):
        return False
    return bool(_BLUETOOTH_PAIR_RE.search(raw))


def looks_like_factual_common_question(text: str) -> bool:
    """True when the message is a common policy/contact question, not a menu pick."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(
        _WARRANTY_LENGTH_RE.search(raw)
        or _COVERED_RE.search(raw)
        or _EXTENDED_COVER_RE.search(raw)
        or _REPLACE_RE.search(raw)
        or _SEND_PART_RE.search(raw)
        or _REFUND_RE.search(raw)
        or _RETURN_RE.search(raw)
        or _REPAIR_COST_RE.search(raw)
        or _PART_SHIP_COST_RE.search(raw)
        or _TECH_WHEN_RE.search(raw)
        or _HOW_LONG_RE.search(raw)
        or _CASE_STATUS_RE.search(raw)
        or _PHONE_RE.search(raw)
        or _MODEL_WHERE_RE.search(raw)
        or _white_glove_is_policy(raw)
        or _is_bluetooth_pairing_howto(raw)
        or _FSA_RECEIPT_RE.search(raw)
        or _HALLWAY_FIT_RE.search(raw)
        or _MANUAL_REQUEST_RE.search(raw)
        or _UNASSEMBLED_SHIP_RE.search(raw)
        or _CHAIR_HEIGHT_RE.search(raw)
        or _UNASSEMBLED_DIMENSION_RE.search(raw)
        or (_PARTS_PURCHASE_RE.search(raw) and not _is_owned_defect_context(raw))
        or _BOX_CONTENTS_RE.search(raw)
        or (_NARROW_MODEL_RE.search(raw) and re.search(r"\b(?:wide|width|narrow)\b", raw, re.I))
        or _DISCOUNT_CODE_RE.search(raw)
        or _is_assembly_howto(raw)
        or _is_air_intensity_question(raw)
        or _WARRANTY_REGISTER_RE.search(raw)
        or _ACCESSORY_COMPAT_RE.search(raw)
        or _is_payment_or_purchase_question(raw)
        or _is_weight_capacity_shop_question(raw)
        or _is_price_compare_shop_question(raw)
        or _is_prepurchase_ship_eta_question(raw)
        or _is_feature_shop_question(raw)
        or _is_dealer_demo_shop_question(raw)
        or _AUTO_CHECK_RE.search(raw)
        or _WATTS_RE.search(raw)
        or _PARTS_DIAGRAM_RE.search(raw)
    )


def looks_like_confusion(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if _GIBBERISH_RE.match(raw):
        return True
    return bool(
        _DONT_KNOW_RE.search(raw)
        or _CONFUSION_RE.search(raw)
        or _ALREADY_TRIED_RE.search(raw)
    )


def try_factual_common_question(
    node: dict,
    text: str,
    *,
    ticket=None,
) -> Optional[str]:
    """Answer a policy/contact question without advancing the flowchart."""
    raw = (text or "").strip()
    if not raw or not node or _is_exact_option_text(node, raw):
        return None
    domain = _domain_from(ticket)
    if (
        _WARRANTY_LENGTH_RE.search(raw)
        or _COVERED_RE.search(raw)
        or (re.search(r"\bwarrant", raw, re.I) and re.search(r"\bcover", raw, re.I))
        or _EXTENDED_COVER_RE.search(raw)
    ):
        return _join(_warranty_length_answer(domain), node)
    if _white_glove_is_policy(raw):
        return _join_without_issue_menu(_white_glove_answer(domain), node)
    if _is_bluetooth_pairing_howto(raw):
        return _join(_bluetooth_pair_answer(), node)
    if _FSA_RECEIPT_RE.search(raw):
        return _join_without_issue_menu(_fsa_receipt_answer(), node)
    if _is_payment_or_purchase_question(raw):
        return _join_without_issue_menu(_payment_purchase_answer(), node)
    if _is_weight_capacity_shop_question(raw):
        return _join_without_issue_menu(
            _sales_redirect_answer("Weight capacity and chair recommendations"), node
        )
    if _is_price_compare_shop_question(raw):
        return _join_without_issue_menu(
            _sales_redirect_answer("Price comparisons and checkout pricing"), node
        )
    if _is_prepurchase_ship_eta_question(raw):
        from sales_policy import TOPIC_SHIPPING, policy_answer  # noqa: WPS433

        domain = normalize_warranty_domain(
            str(getattr(ticket, "domain", "") or "") if ticket is not None else ""
        )
        shipping = policy_answer(TOPIC_SHIPPING, domain, raw)
        return _join_without_issue_menu(
            shipping or _sales_redirect_answer("Pre-purchase shipping timing"),
            node,
        )
    if _is_feature_shop_question(raw):
        return _join_without_issue_menu(
            _sales_redirect_answer("Model features and shopping questions"), node
        )
    if _is_dealer_demo_shop_question(raw):
        return _join_without_issue_menu(
            _sales_redirect_answer("Showroom / dealer demos"), node
        )
    if _UNASSEMBLED_DIMENSION_RE.search(raw):
        return _join_without_issue_menu(_unassembled_dimension_answer(raw, ticket), node)
    if _PARTS_PURCHASE_RE.search(raw) and not _is_owned_defect_context(raw):
        return _join_without_issue_menu(_parts_purchase_answer(), node)
    if _BOX_CONTENTS_RE.search(raw):
        return _join_without_issue_menu(_box_contents_answer(), node)
    if _NARROW_MODEL_RE.search(raw) and re.search(r"\b(?:wide|width|narrow)\b", raw, re.I):
        return _join_without_issue_menu(_narrow_model_answer(raw), node)
    if _DISCOUNT_CODE_RE.search(raw):
        return _join_without_issue_menu(_discount_code_answer(), node)
    if _HALLWAY_FIT_RE.search(raw):
        return _join_without_issue_menu(_hallway_fit_answer(raw, ticket), node)
    if _CHAIR_HEIGHT_RE.search(raw):
        return _join_without_issue_menu(_chair_height_answer(raw, ticket), node)
    if _UNASSEMBLED_SHIP_RE.search(raw):
        return _join_without_issue_menu(_unassembled_ship_answer(domain), node)
    if _MANUAL_REQUEST_RE.search(raw):
        return _join(_manual_request_answer(), node)
    if _is_assembly_howto(raw):
        return _join_without_issue_menu(_assembly_howto_answer(), node)
    if _is_air_intensity_question(raw):
        return _join_without_issue_menu(_air_intensity_answer(), node)
    if _WARRANTY_REGISTER_RE.search(raw):
        return _join_without_issue_menu(_warranty_register_answer(), node)
    if _ACCESSORY_COMPAT_RE.search(raw):
        return _join_without_issue_menu(_accessory_compat_answer(), node)
    if _AUTO_CHECK_RE.search(raw):
        return _join(_auto_check_answer(), node)
    if _WATTS_RE.search(raw):
        return _join_without_issue_menu(_watts_answer(), node)
    if _PARTS_DIAGRAM_RE.search(raw) or _SEND_PART_RE.search(raw):
        return _join(_parts_diagram_answer() if _PARTS_DIAGRAM_RE.search(raw) else _replacement_answer(), node)
    if _REPLACE_RE.search(raw) or _SEND_PART_RE.search(raw):
        return _join(_replacement_answer(), node)
    if _REFUND_RE.search(raw) or _RETURN_RE.search(raw):
        return _join(_returns_lead(domain), node)
    if _REPAIR_COST_RE.search(raw) or _PART_SHIP_COST_RE.search(raw):
        return _join(_cost_answer(), node)
    if _TECH_WHEN_RE.search(raw) or _HOW_LONG_RE.search(raw) or _CASE_STATUS_RE.search(raw):
        return _join(_timing_answer(), node)
    if _PHONE_RE.search(raw):
        return _join(_phone_answer(), node)
    if _MODEL_WHERE_RE.search(raw):
        return _join(_model_where_answer(), node)
    try:
        from sales_policy import (  # noqa: WPS433
            TOPIC_INTERNATIONAL,
            TOPIC_REMOTE_SHIPPING,
            TOPIC_RESTRICTED_REGION,
            detect_topic,
            policy_answer,
        )

        topic = detect_topic(raw)
        if topic in {TOPIC_INTERNATIONAL, TOPIC_REMOTE_SHIPPING, TOPIC_RESTRICTED_REGION}:
            answer = policy_answer(topic, domain, raw)
            if answer:
                return _join_without_issue_menu(answer, node)
    except Exception:
        pass
    return None


def try_confusion_common_question(node: dict, text: str) -> Optional[str]:
    """Re-explain the current step when the customer is stuck, without advancing."""
    raw = (text or "").strip()
    if not raw or not node or _is_exact_option_text(node, raw):
        return None
    node_id = str(node.get("node_id") or "")
    hangul = bool(_HANGUL_RE.search(raw))
    spanish = bool(_SPANISH_RE.search(raw))

    if hangul and node_id not in _DESCRIPTION_TEXT_NODES:
        return _join(
            "이 채팅은 아래 영어 선택지로 이어집니다. 상담이 필요하시면 "
            f"**{WARRANTY_PHONE}** ({WARRANTY_BUSINESS_HOURS})로 전화해 주세요.\n\n"
            "This chat continues in English with the current question. "
            f"For a person, call **{WARRANTY_PHONE}** ({WARRANTY_BUSINESS_HOURS}).",
            node,
        )
    if spanish and node_id not in _DESCRIPTION_TEXT_NODES and not re.search(r"[a-z]{4,}", raw, re.I):
        return _join(
            "Este chat continúa en inglés con la pregunta de abajo. "
            f"Para hablar con una persona, llame al **{WARRANTY_PHONE}** "
            f"({WARRANTY_BUSINESS_HOURS}).",
            node,
        )

    if _ALREADY_TRIED_RE.search(raw):
        return _join(
            "Understood — I'll keep that you already tried the last step. "
            "Please answer the current question so we can continue, or ask for a person. "
            f"{_contact_blurb()}",
            node,
        )
    if _CONFUSION_RE.search(raw) or _DONT_KNOW_RE.search(raw):
        extra = (
            "If you can't check this from where you are, choose the closest option "
            "or ask for a person. "
        )
        if node.get("type") == "question_text":
            extra = (
                "If you don't have that detail, say so in a short sentence "
                "(for example *I don't have the order number*) and I'll tell you what we can use instead. "
            )
        return _join(
            "No problem — here is the current question again. "
            + extra
            + _contact_blurb(),
            node,
        )
    if _GIBBERISH_RE.match(raw):
        return _join(
            "I didn't catch that. Please answer the current question, or tap one of the options.",
            node,
        )
    return None


def try_answer_common_question(
    node: dict,
    text: str,
    *,
    ticket=None,
    allow_confusion: bool = True,
) -> Optional[str]:
    factual = try_factual_common_question(node, text, ticket=ticket)
    if factual:
        return factual
    if allow_confusion:
        return try_confusion_common_question(node, text)
    return None
