"""Answers to shopper questions that used to dead-end, built only from published pages.

Sources, checked 2026-12-17:
  - https://www.otasupport.com — the support file library: one folder per brand, and in
    Osaki and Titan one folder per model, current and older (data/sales/support_library.json).
  - https://osakiusa.com/products/massage-chair-cover — the cover product page.
  - osakiusa.com and titanchair.com headers — a Deals menu and Clearance; the
    osakiusa.com email signup offers subscriber discounts.
  - /pages/shipping-handling — delivery windows; no separate ship-out time.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Optional

SUPPORT_LIBRARY_URL = "https://www.otasupport.com"
_LIBRARY_PATH = Path(__file__).resolve().parent.parent / "data" / "sales" / "support_library.json"


@lru_cache(maxsize=1)
def _library_data() -> dict:
    try:
        return json.loads(_LIBRARY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def support_library() -> dict[str, tuple[str, ...]]:
    """Model folders by brand folder (Osaki and Titan)."""
    return {brand: tuple(names) for brand, names in (_library_data().get("folders") or {}).items()}


def library_brands(display_name: str, vendor: str = "") -> list[str]:
    """Brand folders to look in, from the model name first, then the catalog vendor.

    'Osaki OS-Pro Maestro 4D' -> ['Osaki', ...]; 'Ti-H7' -> ['Titan']; vendor 'Titan Chair' -> 'Titan'.
    """
    brands = list(_library_data().get("brands") or ())
    found: list[str] = []
    for source in (display_name, vendor):
        key = _norm(source)
        if re.match(r"\s*t[ip]\s*-", source or "", re.I):
            found.append("Titan")
        elif re.match(r"\s*o[sp]\s*-", source or "", re.I):
            found.append("Osaki")
        found.extend(b for b in brands if key == _norm(b) or key.startswith(_norm(b) + " "))
    return [b for b in dict.fromkeys(found) if b in brands]


def _norm(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", plain.lower()).strip()


def _folder_aliases(folder: str) -> tuple[str, ...]:
    """'Zion -> Horizon' and 'Nexus / Imperial' are one folder with two names."""
    parts = [p.strip() for p in re.split(r"\s*(?:->|/)\s*", folder) if p.strip()]
    return tuple(dict.fromkeys([folder, *parts]))


_ROMAN = {"ii": "2", "iii": "3", "iv": "4"}


def _match_key(name: str) -> str:
    """'Champ II' and 'Champ 2', 'Aeris 4D Duo' and 'Aeris Duo' share one key."""
    words = _norm(_MECHANISM_RE.sub(" ", name or "")).split()
    return "".join(_ROMAN.get(w, w) for w in words)


def find_library_folder(name: str, brand: str) -> Optional[str]:
    """The model folder inside one brand folder whose name matches, or None."""
    target = _match_key(name)
    if not target:
        return None
    for folder in support_library().get(brand, ()):
        if any(_match_key(alias) == target for alias in _folder_aliases(folder)):
            return folder
    return None


_LEADING_BRAND_RE = re.compile(r"^(?:osaki\s+platinum|osaki|titan|amamedic|ador|kanji|premium|platinum)\b[\s\-]*", re.I)
_LINE_PREFIX_RE = re.compile(r"\b(?:os|op|tp|ti|pro)\s*-\s*|\bti\s+", re.I)
_MECHANISM_RE = re.compile(r"\b\d\s*d\s*(?:\+\s*\d\s*d)?\+?(?=[\s\-)]|$)", re.I)
_NOISE_RE = re.compile(r"\([^)]*\)|\bmade\s+in\s+japan\b|\bmassage\s+chair\b|\bbig\s+and\s+tall\b|\bai\b|\bseries\b|\bmech\b|\b(?:recliner\s+)?relax\s+chair\b", re.I)


def support_search_name(display_name: str) -> str:
    """The name to look for in the support library, e.g. 'Osaki OS-3D Champ II' -> 'Champ II'."""
    original = (display_name or "").strip()
    name = _NOISE_RE.sub(" ", original)
    name = _MECHANISM_RE.sub(" ", name)
    name = _LINE_PREFIX_RE.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip(" -")
    while True:
        stripped = _LEADING_BRAND_RE.sub("", name).strip(" -")
        if stripped == name:
            break
        name = stripped
    name = re.sub(r"^pro\s+", "", name, flags=re.I)
    return re.sub(r"\s+", " ", name).strip(" -") or original


# --- Manuals ---------------------------------------------------------------

_MANUAL_RE = re.compile(
    r"\b(?:manuals?(?!\s+(?:programs?|modes?|massage|settings?|controls?|recline|techniques?|options?|functions?|adjust\w*|styles?))|user\s+guides?|owner'?s?\s+guides?|instruction\s+(?:book(?:let)?|guide)s?|"
    r"operating\s+instructions|instructions?\s+(?:pdf|book(?:let)?))\b",
    re.I,
)
_MANUAL_ASK_RE = re.compile(
    r"\b(?:download|find|get|where|link|access|copy|send|pdf|look\s+up|need|have|see|is\s+there|lost|want|looking\s+for|"
    r"provide|manuals?\s+for)\b", re.I,
)


def asks_for_manual(message: str) -> bool:
    from sales_plain_questions import asks_for_guide

    raw = message or ""
    return bool(_MANUAL_RE.search(raw) and _MANUAL_ASK_RE.search(raw)) or asks_for_guide(raw)


def manual_answer(display_name: str = "", vendor: str = "") -> str:
    if not display_name:
        return (f"Manuals are in the official [support library]({SUPPORT_LIBRARY_URL}). "
                "I can't attach a PDF from this chat.\n\n"
                "Open your brand's folder (**Osaki**, **Titan** or **Amamedic**), then your model's folder, "
                "or type the model name into **Search files and folders** at the top. If you can't find it there, "
                "the Warranty team at **1-888-848-2630 ext. 3** can help.\n\n"
                "Which chair is it? Tell me the name and I'll tell you where to look.")
    search = support_search_name(display_name)
    brands = library_brands(display_name, vendor)
    brand, folder = next(((b, f) for b in brands for f in [find_library_folder(search, b)] if f), ("", None))
    if folder:
        where = f"open **{brand} → {folder}**"
    else:
        where = f"type **{search}** into **Search files and folders** at the top"
    return (f"For **{display_name}**, look in the official [support library]({SUPPORT_LIBRARY_URL}): {where}. "
            "That's where the model's manuals and support files are posted. I can't attach a PDF from this chat.\n\n"
            "If you can't find the manual there, the Warranty team at **1-888-848-2630 ext. 3** can help.")


# --- Older (no longer sold) models --------------------------------------------

_LEGACY_CUE_RE = re.compile(
    r"\b(?:was\s+there|were\s+there|ever|discontinued|older|old\s+model|previous|used\s+to|no\s+longer|"
    r"any\s*more|anymore|still\s+(?:sell|make|have|carry|offer)|(?:model|chair)\s+(?:called|named))\b",
    re.I,
)
_LEGACY_MARKER_RE = re.compile(
    r"\b(?:model|chair|called|named|the|osaki|titan|os[-\s]?pro|op)\s+$", re.I,
)
_SKIP_WORDS = frozenset({"model", "chair", "massage", "called", "named", "the", "osaki", "titan", "pro", "os"})


def _words(text: str) -> list[tuple[str, int]]:
    return [(m.group(0), m.start()) for m in re.finditer(r"[a-z0-9][a-z0-9.\-]*", (text or "").lower())]


def legacy_model_match(message: str) -> Optional[tuple[str, str]]:
    """(brand, folder) for an older model a shopper names, or None.

    Only for a question about whether a model exists or is still sold, and only
    when the name comes right after a word like "model", "called" or a brand.
    """
    raw = message or ""
    if not _LEGACY_CUE_RE.search(raw):
        return None
    words = _words(raw)
    best: Optional[tuple[float, str, str]] = None
    for brand, folders in support_library().items():
        for folder in folders:
            for alias in _folder_aliases(folder):
                alias_norm = _norm(alias)
                alias_words = alias_norm.split()
                if not alias_words or len(alias_norm) < 4 or alias_norm.isdigit():
                    continue
                n = len(alias_words)
                for i in range(len(words) - n + 1):
                    window = words[i:i + n]
                    if window[0][0] in _SKIP_WORDS:
                        continue
                    if not _LEGACY_MARKER_RE.search(raw.lower()[:window[0][1]]):
                        continue
                    candidate = _norm(" ".join(w for w, _ in window))
                    candidate = re.sub(r"^os\s+", "", candidate)
                    ratio = difflib.SequenceMatcher(None, candidate, alias_norm).ratio()
                    if ratio >= 0.84 and (best is None or ratio > best[0]):
                        best = (ratio, brand, folder)
    return (best[1], best[2]) if best else None


def legacy_model_answer(brand: str, folder: str) -> str:
    related = [f for f in support_library().get(brand, ())
               if f != folder and _norm(f).startswith(_norm(folder) + " ")]
    also = f" There is also a **{related[0]}** folder." if related else ""
    return (f"**{folder}** is an older **{brand}** model. It isn't in the current catalog, "
            f"but its support files are in the official [support library]({SUPPORT_LIBRARY_URL}) "
            f"under **{brand} → {folder}**.{also}\n\n"
            "If you're shopping for a chair now, I can suggest a current model.")


# --- Language / "Chinese setting" ---------------------------------------------

_LANGUAGES = ("chinese", "mandarin", "cantonese", "spanish", "korean", "japanese", "vietnamese",
              "french", "english", "tagalog", "russian", "arabic", "hindi", "portuguese")
_LANGUAGE_RE = re.compile(
    r"\b(?:" + "|".join(_LANGUAGES) + r")\b.{0,30}\b(?:setting|language|version|display|voice|screen|menu|option|mode)s?\b|"
    r"\b(?:language|languages)\b.{0,40}\b(?:setting|support|available|option|remote|screen|voice|display|change)|"
    r"\b(?:setting|support|available|option|remote|screen|voice|display|change)\w*\b.{0,40}\blanguages?\b|"
    r"\bin\s+(?:" + "|".join(_LANGUAGES) + r")\b",
    re.I,
)


def asks_about_language(message: str) -> bool:
    raw = message or ""
    if re.search(r"\b(?:chinese|thai|japanese|swedish|shiatsu)\s+(?:massage|program|technique|style)\b", raw, re.I):
        return False
    return bool(_LANGUAGE_RE.search(raw))


def language_answer(message: str, display_name: str, spec_details: dict) -> str:
    raw = (message or "").lower()
    lang = next((l for l in _LANGUAGES if re.search(rf"\b{l}\b", raw)), "")
    label = f"a **{lang.capitalize()}** setting" if lang else "which languages it supports"
    lines = [f"The published specs for **{display_name}** don't list the languages of its remote, screen or "
             f"voice control, so I can't confirm {label}."]
    programs = " ".join(str(spec_details.get(k) or "") for k in ("Auto program names", "Manual program names"))
    if lang == "chinese":
        if re.search(r"\bchinese\s+massage\b", programs, re.I):
            lines.append("If you meant the **Chinese Massage** program, that one is listed among its programs.")
        elif programs.strip():
            lines.append("If you meant a **Chinese Massage** program, it isn't among its listed programs.")
    search = support_search_name(display_name)
    lines.append(f"The model's documents are in the [support library]({SUPPORT_LIBRARY_URL}) (search **{search}**), "
                 "or a specialist can confirm the language options before you order.")
    return " ".join(lines[:1]) + ("\n\n" + " ".join(lines[1:]) if len(lines) > 1 else "")


# --- Coupon codes -------------------------------------------------------------

def asks_for_coupon_code(message: str) -> bool:
    raw = message or ""
    return bool(re.search(r"\bcoupons?\b|\bpromo\b|\bvoucher\b|\b(?:discount|promo|sale|offer)\s+codes?\b|"
                          r"\bcodes?\s+for\s+(?:a\s+)?(?:discount|sale|offer)\b", raw, re.I)
                or _CODE_FAILED_RE.search(raw.replace("’", "'")))


def asks_for_sale_items(message: str) -> bool:
    """"Any Osaki on sale / clearance?" wants the marked-down chairs, not a negotiation."""
    raw = message or ""
    return bool(re.search(r"\bclearance\s+(?:sales?|chairs?|models?|items?|section|page|deals?|prices?)\b|"
                          r"\b(?:on|for|any|in)\s+(?:\w+\s+){0,2}clearance\b|\bsales?\s+(?:or\s+|and\s+)?clearance\b|"
                          r"\b(?:any|which|what|are\s+there|have)\b[^.?!]{0,40}\bon\s+sale\b|"
                          r"\b(?:any|a|another|current|having|have|running)\s+(?:\w+(?:'s)?\s+){0,3}(?:sales?|deals|specials|promotions?)\b(?!\s+(?:rep\w*|person|team|tax|agent|associate|price|department|manager))", raw, re.I)
                and not re.search(r"\bwall\b|\bdoor\w*|\binch(?:es)?\b|\brecline\b", raw, re.I))


# Checked on the live store menu 2026-12-23. The other stores have no verified link.
OSAKIUSA_CLEARANCE_URL = "https://osakiusa.com/collections/osaki-clearance-sale"


def sale_section_line(domain: str) -> str:
    line = ("Sale prices already show on the product pages, and the **Deals** and **Clearance** sections "
            "at the top of the store list marked-down chairs.")
    host = (domain or "").lower()
    if "titanchair" not in host and "osakimassage" not in host:
        line += f" [Clearance chairs]({OSAKIUSA_CLEARANCE_URL})"
    return line


_CODE_FAILED_RE = re.compile(
    r"\bcodes?\b[^.?!]{0,40}\b(?:doesn'?t|does\s+not|isn'?t|aren'?t|won'?t|is\s+not|are\s+not|not)\s+work\w*", re.I)


def coupon_lines(domain: str, message: str = "") -> list[str]:
    host = (domain or "").lower()
    if _CODE_FAILED_RE.search((message or "").replace("’", "'")):
        return [
            "Sorry the code isn't working. I can't check, fix or replace a code from this chat.",
            "Sales can look into it before you order. Have the code, the email it came in and the chair you want ready.",
            sale_section_line(domain),
        ]
    lines = ["I don't have a coupon or promo code to give out in this chat.", sale_section_line(domain)]
    if "titanchair" not in host and "osakimassage" not in host:
        lines.append("The store's **email signup** says subscribers get extra discounts and deal updates.")
    return lines


# --- Cover fit ----------------------------------------------------------------

COVER_FIT_NOTE = (
    "The product page describes the **Massage Chair Cover** as elastic and made to adapt to any size. "
    "It shows the fit on a smaller chair (Osaki Platinum Vera 4D+, 30.5\" W × 51\" L × 50\" H) and a larger "
    "one (OS-Pro 4D DuoMax, 31.5\" W × 68\" L × 50\" H)."
)


# --- Ship-out time -------------------------------------------------------------

_SHIP_OUT_RE = re.compile(
    r"\b(?:ship(?:ping|ped|s)?\s+(?:it\s+|the\s+\w+\s+|a\s+product\s+|products?\s+)?out|processing\s+time|"
    r"handling\s+time|dispatch\w*|leave\s+(?:the|your)\s+warehouse|(?:days?|long)\s+to\s+ship)\b",
    re.I,
)


def asks_ship_out_time(message: str) -> bool:
    raw = message or ""
    if re.search(r"\b(?:delay\w*|hold|postpone\w*|later|reschedul\w*|out\s*of\s+town)\b", raw, re.I):
        return False
    return bool(_SHIP_OUT_RE.search(raw))


SHIP_OUT_NOTE = (
    "A separate processing or ship-out time isn't published. The delivery windows below are the published "
    "timing, and customer support emails you the freight tracking link."
)
