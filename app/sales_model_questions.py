"""Shopping questions about chairs that the sentence splitters used to misread.

Three kinds, all answered from the current catalog and the published spec sheet:
  - which chairs a long sentence names ("I'm deciding between the Vera and the Orion, which is better?");
  - "which models have …" lists;
  - one published detail of a named chair ("how long is the SL track on the Hamilton?").
Nothing here estimates a value: a field that is not published is left out or said to be unpublished.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional

from sales_catalog import _CSV_PATH, ProductSpecs, is_home_chair, is_public_browse_pick, list_active_products, list_home_chairs
from sales_spec_index import lookup_fit_spec, spec_details_for_model

# --- Which chairs a sentence names ------------------------------------------------

# Catalog words that also appear in ordinary sentences. They extend a name but never start one.
_NOT_A_NAME = frozenset({
    "big", "tall", "mech", "relax", "recliner", "duo", "flex", "sync", "ai", "max", "op", "20",
    "grand", "signature", "ultra", "nayax", "375lbs", "se", "v2", "v03", "jp", "flagship", "escape", "drift", "liberty",
})
# Listing words that are plain English in a sentence; they end a name instead of extending it.
_BREAKS = frozenset({"and", "to", "in", "up", "two", "one", "made", "box", "card", "reader", "package", "deal", "cleaner", "bundle",
                     "fence", "cover", "vending", "with", "for"})
# Two of these together do name a chair: "Grand Duo", "Escape Duo".
_NAME_PAIRS = (("grand", "duo"), ("flagship", "duo"), ("escape", "duo"), ("signature", "ii"), ("ultra", "2"), ("pro", "liberty"),
               ("3d", "drift"), ("3d", "liberty"))
_FILLER = frozenset({"osaki", "osaka", "ossaki", "oski", "titan", "ador", "adore", "amamedic", "anamedic", "os", "tp", "ti", "op", "pro",
                     "premium", "platinum", "ai", "al", "a", "i", "series", "japan", "the", "massage", "chair", "model"})
_DIMS = frozenset({"2d", "3d", "4d", "5d"})
_VARIANTS = frozenset({"le", "ii", "xl", "plus", "max", "se", "v2", "2", "11", "20"})


def _normalize(text: str) -> str:
    from sales_catalog import roman_generation

    raw = (text or "").replace("’", "'")
    for pattern, new in (
        (r"\bduo\s*max\b", "duomax"), (r"\bhigh\s*point(?:e)?\b", "highpointe"), (r"\bx[\s-]*(?:rest|test)\b", "xrest"),
        (r"\bai[\s-]*apex\b", "ai apex"), (r"\b([2-5])\s*-?\s*d\b", r"\1d"), (r"\b([2-5])d([2-5])d\b", r"\1d \2d"),
        (r"\b(emperor|soho|champ|admiral|nova|signature|fleetwood)\s+(?:11|ll|2)\b(?!\.\d)", r"\1 ii"),
        (r"\bsynk\b|\bsynch\b", "sync"), (r"\bproquest\b", "pro quest"), (r"\bma(?:stero|estero|estra)\b", "maestro"), (r"\b4000\s+(le|xt)\b", r"4000\1"), (r"\bspecial\b", " "),
    ):
        raw = re.sub(pattern, new, raw, flags=re.I)
    return roman_generation(raw)


@lru_cache(maxsize=1)
def _vocabulary() -> frozenset[str]:
    from sales_compare import _name_index

    return frozenset(token for card in _name_index() for token in card.tokens)


def _same_card(tokens: list[str]) -> bool:
    from sales_compare import _name_index

    wanted = set(tokens)
    return any(wanted <= set(card.tokens) for card in _name_index())


def _known(token: str, *, beside_brand: bool = False, brand: str = "") -> Optional[str]:
    """The catalog spelling of a name word, correcting one typo in a longer word."""
    from sales_compare import _one_typo

    words = _vocabulary()
    if token in words and token not in _BREAKS:
        return token
    if token in _BREAKS or len(token) < (5 if beside_brand else 6) or re.search(r"\d", token):
        return None
    close = [w for w in words if len(w) >= 5 and w not in _NOT_A_NAME and w != "master" and _one_typo(token, w)]
    if len(close) > 1 and brand:  # "Amamedic Helux" is one letter from both Hilux and Helix.
        close = [w for w in close if any(p.display_name.lower().startswith(brand) and w in p.display_name.lower().split() for p in list_active_products())]
    return close[0] if len(close) == 1 else None


@dataclass(frozen=True)
class Mention:
    phrase: str
    products: tuple[ProductSpecs, ...]

    @property
    def product(self) -> Optional[ProductSpecs]:
        return self.products[0] if len(self.products) == 1 else None


def _starts_name(tokens: list[str]) -> bool:
    return any(t in _vocabulary() and t not in _NOT_A_NAME and t not in _DIMS and t not in _VARIANTS and t not in _FILLER
               for t in tokens) or any(set(pair) <= set(tokens) for pair in _NAME_PAIRS)


def mentioned_models(message: str) -> list[Mention]:
    """Current chairs a sentence names, in order, whatever words surround the names."""
    spans: list[list[str]] = []
    current: list[str] = []
    anchors: list[str] = []

    def close() -> None:
        nonlocal current, anchors
        if current and _starts_name(current):
            spans.append(current)
        current, anchors = [], []

    text = _normalize(message)
    last_end = 0
    for match in re.finditer(r"[A-Za-z0-9]+(?:\.0\b)?", text):
        gap, last_end = text[last_end:match.start()], match.end()
        token = match.group(0).lower().replace(".", "")
        if re.search(r"[,;?!/\n]|\.\s", gap):
            close()
        if token in _DIMS or token in _FILLER or token in _VARIANTS:
            current.append(token)
            continue
        around = {*current[-1:], *(w.lower() for w in re.findall(r"[A-Za-z0-9]+", text[match.end():match.end() + 6])[:1])}
        known = _known(token, beside_brand=bool(around & (_DIMS | {"osaki", "osaka", "titan", "amamedic", "ador", "duo", "vs", "massage"})),
                       brand=next((w for w in reversed(current) if w in {"osaki", "titan", "amamedic", "ador"}), ""))
        if known is None:
            close()
            continue
        if known not in _NOT_A_NAME:
            # A second family name starts the next chair: "Monarch vs Ultima", "Vera Orion".
            if anchors and known not in anchors and not _same_card([*anchors, known]):
                close()
            anchors.append(known)
        current.append(known)
    close()

    found: list[Mention] = []
    for span in spans:
        matches = _look_up(span)
        if not matches or any(m.products == matches for m in found):
            continue
        found.append(Mention(" ".join(w for w in span if w not in {"a", "i", "al", "the", "chair", "massage", "model"}), matches))
    return found


def _look_up(span: list[str]) -> tuple[ProductSpecs, ...]:
    """The span as typed, then without loose words, then without a wrong mechanism, then the family alone."""
    from sales_compare import lookup_shop_models

    words = [w for w in span if w not in {"a", "i", "al", "the", "chair", "massage", "model"}]
    plain = [w for w in words if w not in _FILLER]
    for attempt in (words, plain, [w for w in plain if w not in _DIMS], [w for w in plain if w not in _DIMS | _VARIANTS]):
        looked = lookup_shop_models(" ".join(attempt)) if attempt else None
        chairs = tuple(p for p in looked.matches if is_home_chair(p)) if looked is not None else ()
        if chairs:
            return chairs
    return ()


_COMPARE_CUE_RE = re.compile(
    r"\bcompar\w*|\bdiff\w*\b|\bvs\.?\b|\bversus\b|\bbetter\b|\bbetween\b|\bor\b|\bchoos\w*|\bdecid\w*|\bnewer\b|\brecommend\b|"
    r"\bsame\s+(?:chair|as)\b|\bwhich\b", re.I)


def has_compare_cue(message: str) -> bool:
    raw = message or ""
    if re.search(r"\b(?:intens\w+|aggressive)\b|\bcompetitors?\b|\bcompar\w*\s+(?:to|with)\s+others?\b|\bhow\s+tall\b|\bheight\s+(?:min|max|limit|range)", raw, re.I):
        return False
    strong = re.search(r"\bcompar\w*|\bdiff\w*\b|\bvs\.?\b|\bversus\b|\bbetter\b|\bbetween\b|\bnewer\b|\bsame\s+chair\b", raw, re.I)
    if not strong and re.search(r"\b(?:available|don't\s+see|in\s+stock|discounts?|promotion\w*|best\s+(?:price|deal)|financ\w*|warrant\w*)\b", raw, re.I):
        return False  # "I don't see the Admiral II or Quest" asks about stock, not which is better.
    return bool(_COMPARE_CUE_RE.search(raw))


_THIS_CHAIR_RE = re.compile(
    r"\b(?:this|that)\s+(?:chair|model|one|unit)\b[^.?!]{0,25}\b(?:compar\w*|vs\.?|versus|better\s+than|differ\w*\s+from)\b|"
    r"\b(?:differ\w*|decid\w*|choos\w*)\b[^.?!]{0,20}\b(?:between|from)\s+(?:this|that|it)\b|\b(?:between|compar\w*|than)\s+(?:this|it|that)\b|\b(?:this|it|that)\s+compar\w*|"
    r"\bis\s+(?:this|it|that)\s+compar\w*|\bis\s+(?:this|it|that)\b[^.?!]{0,20}\bbetter\b[^.?!]{0,15}\bthan\b|\bcompar(?:e|ed|ing)\s+(?:to|with)\b|^\W*compared?\s+to\b|\b(?:choosing|deciding)\s+between\s+this\b", re.I)


def heights_for(products: list[ProductSpecs]) -> str:
    """The design range of each named chair's line."""
    from sales_height import STANDARD_RANGE, XL_RANGE, is_xl_line

    rows = "\n".join(f"- **{p.display_name}** — {'XL' if is_xl_line(p) else 'standard'} chair, designed for **{XL_RANGE if is_xl_line(p) else STANDARD_RANGE}**"
                     for p in products)
    return ("The store publishes a user-height range by chair line, not by model:\n" + rows +
            "\n\nOutside that range, a specialist should confirm the fit.")


def compares_with_current(message: str) -> bool:
    """"How does it compare to the Duke?": the chair in view is the other side."""
    return bool(_THIS_CHAIR_RE.search(message or ""))


# --- Brand, price and similar-chair questions ----------------------------------------

_BRANDS = {"osaki": "Osaki", "titan": "Titan", "amamedic": "AmaMedic", "ador": "Ador"}


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _brand_of(product: ProductSpecs) -> str:
    name = f"{product.display_name} ".lower()
    if name.startswith("osaki platinum"):
        return "Osaki Platinum"
    for key, label in _BRANDS.items():
        if name.startswith(key):
            return label
    return ""


def _range(products: list[ProductSpecs]) -> str:
    prices = sorted(p.price_usd for p in products if p.price_usd)
    return f"{_money(prices[0])}–{_money(prices[-1])}" if len(prices) > 1 else _money(prices[0])


def brand_difference_answer(message: str) -> Optional[str]:
    raw = message or ""
    if mentioned_models(raw):
        return None
    named = [label for key, label in _BRANDS.items() if re.search(rf"\b{key}\b", raw, re.I)]
    platinum = bool(re.search(r"\bplatinum\b", raw, re.I))
    if platinum:
        named = ["Osaki", "Osaki Platinum"] if len(named) <= 1 else [*named, "Osaki Platinum"]
    generic = bool(re.search(r"\bdiffer\w*\b[^.?!]{0,25}\bbrands?\b|\bbrands?(?:\s+name)?\s+differ\w*|\bcompar\w*\s+brands?\b", raw, re.I))
    if not generic and not (len(named) >= 2 and re.search(r"\bcompar|\bdiffer|\bvs\b|\bversus\b|\bbetter\b|\bsame\b|\bbetween\b", raw, re.I)):
        return None
    chairs = [p for p in list_home_chairs() if p.price_usd]
    rows = []
    for label in (named if len(named) >= 2 else ["Osaki", "Osaki Platinum", "Titan", "AmaMedic"]):
        mine = [p for p in chairs if _brand_of(p) == label]
        if mine:
            mechanisms = ", ".join(sorted({p.massage_mechanism for p in mine if p.massage_mechanism}))
            rows.append(f"- **{label}** — {len(mine)} chairs listed under that name, {_range(mine)}" + (f" ({mechanisms})" if mechanisms else ""))
    if not rows:
        return None
    return ("These are brand names in the same catalog, and they share one warranty service team. What changes from chair to chair "
            "is the model, not the brand name:\n" + "\n".join(rows) +
            "\n\nI don't have a published statement ranking one brand above another. Name two models and I'll compare them.")


_WHY_PRICE_RE = re.compile(
    r"\bwhy\b[^.?!]{0,40}\b(?:big\s+|such\s+)*(?:differ\w+)\b[^.?!]{0,30}\bpric\w*|"
    r"\bdiffer\w*\b[^.?!]{0,60}\b(?:chang\w+|affect\w*|make)\b[^.?!]{0,20}\b(?:the\s+)?(?:cost|price)\b|"
    r"\bdiffer\w*\b[^.?!]{0,30}\$\s*\d[\d,]*\s+(?:and|vs\.?|or|to)\s+\$?\s*\d", re.I)


def price_drivers_answer(message: str) -> Optional[str]:
    raw = message or ""
    if not _WHY_PRICE_RE.search(raw) or mentioned_models(raw):
        return None
    chairs = [p for p in list_home_chairs() if is_public_browse_pick(p)]
    rows = []
    for mech in ("2D", "3D", "4D"):
        mine = [p for p in chairs if p.massage_mechanism == mech and not re.search(r"\bduo", p.display_name, re.I)]
        if len(mine) > 1:
            rows.append(f"- **{mech}** — {_range(mine)}")
    duo = [p for p in chairs if re.search(r"\bduo", p.display_name, re.I)]
    if len(duo) > 1:
        rows.append(f"- **Duo models** — {_range(duo)}")
    return ("In the current catalog, the clearest price step is the massage mechanism:\n" + "\n".join(rows) +
            "\n\nWithin a group, the published specs that change are the track, zero-gravity positions, heating areas, air cells, "
            "foot rollers and controls. Name two models and I'll show exactly what differs, or tell me your budget.")


_SIMILAR_RE = re.compile(
    r"\bsimilar\b(?!\s+(?:to\s+)?(?:problem|issue))|\bcompar(?:e|es|able)\s+(?:to|with)\s+(?:this|that|it)\b|"
    r"\b(?:any|a)\s+better\s+(?:unit|chair|model|one)\s+than\s+(?:this|that|it)\b|\banother\s+(?:model|chair|one)\s+with\s+(?:these|the\s+same)\s+features\b",
    re.I)


def similar_models(message: str, product: ProductSpecs, limit: int = 3) -> list[ProductSpecs]:
    """Closest current chairs on the published mechanism, track and price; empty when that isn't the question."""
    raw = message or ""
    if not _SIMILAR_RE.search(raw) or product.price_usd is None:
        return []
    if re.search(r"\b(?:how\s+(?:does|do|is)|costco|website)\b[^.?!]{0,30}\bcompar", raw, re.I):
        return []
    dual = bool(re.search(r"\bduo", product.display_name, re.I)) or bool(re.search(r"\b(?:dual|duo)\b", raw, re.I))
    pool = [p for p in list_active_products() if is_public_browse_pick(p) and p.handle != product.handle
            and p.massage_mechanism == product.massage_mechanism and p.track_type == product.track_type
            and bool(re.search(r"\bduo", p.display_name, re.I)) == dual]
    if re.search(r"\b(?:cheaper|less\s+expensive|lower\s+price\w*|less\s+money)\b", raw, re.I):
        pool = [p for p in pool if p.price_usd < product.price_usd]
    elif re.search(r"\b(?:upgrade|better|nicer|higher[\s-]end)\b", raw, re.I):
        pool = [p for p in pool if p.price_usd > product.price_usd]
    if re.search(r"\b(?:more\s+weight|higher\s+(?:weight|capacity)|heavier\s+(?:person|user))\b", raw, re.I):
        pool = [p for p in pool if (_capacity(p) or 0) > (_capacity(product) or 0)]
    return sorted(pool, key=lambda p: (abs(p.price_usd - product.price_usd), p.price_usd, p.display_name))[:limit]


_SAME_PRICE_RE = re.compile(
    r"\b(?:better|nicer|another|other|else|similar|comparable|something|options?|alternatives?|chairs?|models?|ones?)\b[^.?!]{0,45}?"
    r"\b(?:(?:the\s+|a\s+)?(?:same|similar)|(?:for|at|around|near|in)\s+(?:this|that))\s+(?:exact\s+)?(?:price|money|cost|budget)\b", re.I)
SAME_PRICE_BAND = 0.15


def same_price_models(message: str, product: ProductSpecs, limit: int = 3) -> Optional[list[ProductSpecs]]:
    """Chairs priced within 15% of this one; None when that isn't the question."""
    if product.price_usd is None or not _SAME_PRICE_RE.search(message or ""):
        return None
    price = product.price_usd
    pool = [p for p in list_active_products() if is_public_browse_pick(p) and p.handle != product.handle and p.in_stock is not False
            and p.price_usd and abs(p.price_usd - price) <= price * SAME_PRICE_BAND]
    return sorted(pool, key=lambda p: (abs(p.price_usd - price), p.display_name))[:limit * 3]


def price_peer_line(product: ProductSpecs) -> str:
    """The published facts that tell two chairs at one price apart."""
    capacity = _capacity(product)
    heat = _detail(product, "Heating location")
    facts = [_money(product.price_usd) if product.price_usd else "", " / ".join(x for x in (product.massage_mechanism, product.track_type) if x),
             f"{capacity:g} lb max user" if capacity else "", f"heat: {heat}" if heat else ""]
    programs = _detail(product, "Auto programs")
    facts.append(f"{programs} auto programs" if programs.isdigit() else "")
    return f"- **{product.display_name}** — " + " · ".join(f for f in facts if f)


# --- "Which models have …" --------------------------------------------------------------

def _detail(product: ProductSpecs, *labels: str) -> str:
    details = dict(spec_details_for_model(product.display_name))
    return next((str(details[label]).strip() for label in labels if str(details.get(label) or "").strip()), "")


def _yes(value: str) -> bool:
    return bool(value) and not re.match(r"\s*(?:no|none|n/?a|-|not)\b", value, re.I) and value.strip() not in {"-", "0"}


def _inches(value: str) -> Optional[float]:
    match = re.search(r"\d+(?:\.\d+)?", value or "")
    return float(match.group(0)) if match else None


@dataclass(frozen=True)
class _Filter:
    label: str
    test: Callable[[ProductSpecs], bool]
    show: Optional[Callable[[ProductSpecs], str]] = None


@lru_cache(maxsize=1)
def _flex_track_handles() -> frozenset[str]:
    """Chairs whose own product description says the track is flexible."""
    if not _CSV_PATH.is_file():
        return frozenset()
    with _CSV_PATH.open(newline="", encoding="utf-8") as handle:
        return frozenset(
            row["Handle"] for row in csv.DictReader(handle)
            if re.search(r"\bflex(?:ible)?[\s-]*(?:sl[\s-]*|l[\s-]*)?track", re.sub(r"<[^>]+>", " ", row.get("Body (HTML)") or ""), re.I))


def _doors(product: ProductSpecs) -> tuple[Optional[float], Optional[float]]:
    fit = lookup_fit_spec(product.display_name)
    return (fit.door_asm_in, fit.door_dis_in) if fit else (None, None)


def _door_text(product: ProductSpecs) -> str:
    assembled, apart = _doors(product)
    parts = [f"{assembled:g} in assembled"] if assembled else []
    if apart:
        parts.append(f"{apart:g} in disassembled")
    return ", ".join(parts)


def _capacity(product: ProductSpecs) -> Optional[float]:
    fit = lookup_fit_spec(product.display_name)
    return fit.max_user_lb if fit else None


_DOOR_IN_RE = re.compile(
    r"(\d{2}(?:\.\d+)?)\s*(?:\"|”|''|’’|-?\s*in(?:ch(?:es)?)?\b)?\s*(?:wide\s+)?(?:door\w*|entrance|opening|width)|"
    r"\bdoor\w*\b[^.?!]{0,30}?\b(\d{2}(?:\.\d+)?)\s*(?:\"|”|''|’’|-?\s*in(?:ch(?:es)?)?\b)", re.I)


def door_inches(message: str) -> Optional[float]:
    match = _DOOR_IN_RE.search(message or "")
    value = float(next(g for g in match.groups() if g)) if match else None
    return value if value and 20 <= value <= 48 else None


_LINEUP_RE = re.compile(
    r"\b(?:list|show|see|give|what|which|rank|all|every|have)\b[^.?!]{0,40}?\b(osaki|titan|titian|amamedic|ador)\b(?!\s+platinum)[\s\w-]{0,12}?"
    r"\b(?:model\s+lines?|line\s*-?\s*ups?|models?|chairs|lines?)\b(?!\s+for\s+(?:me|my|a\b|someone|tall|back))", re.I)
_LINEUP_QUESTION_RE = re.compile(r"^Which (Osaki|Titan|AmaMedic|Ador) models are in the lineup( by features)?\?$")


def lineup_question(message: str) -> Optional[str]:
    """"Can you list the Titan model line in order by features" in one saved form, or None."""
    for part in re.split(r"(?<=[.?!])\s+", (message or "").strip()):
        hit = _LINEUP_RE.search(part)
        if hit is None or mentioned_models(part) or _filters(part) or _ADVICE_RE.search(part) or _NOT_LIST_RE.search(part) or re.search(
                r"\b(?:difference|compar\w*|vs|better|cheap\w*|expensive|warrant\w*|return|ship\w*|deliver\w*|manuals?|parts?|sale|discount\w*|"
                r"best|popular|newest|latest|stores?|showroom|made)\b|\bwhat\s+(?:is|does)\b", part, re.I):
            continue
        brand = {"osaki": "Osaki", "amamedic": "AmaMedic", "ador": "Ador"}.get(hit.group(1).lower(), "Titan")
        return f"Which {brand} models are in the lineup{' by features' if re.search(r'features?|specs?|mechanism|type', part, re.I) else ''}?"
    return None


def _in_brand(product: ProductSpecs, brand: str) -> bool:
    name = product.display_name.lower()
    return name.startswith(brand.lower()) or brand == "Titan" and bool(re.match(r"t[ip]-", name)) or brand == "Osaki" and bool(re.match(r"o[sp]-", name))


def _filters(raw: str) -> list[_Filter]:
    found: list[_Filter] = []

    def add(label, test, show=None):
        found.append(_Filter(label, test, show))

    if re.search(r"\bflex(?:ible)?\b[^.?!]{0,12}\btrack\b", raw, re.I):
        add("a flexible track", lambda p: p.handle in _flex_track_handles())
    elif re.search(r"\bsl[\s-]?(?:track|rail)?\b(?!\w)", raw, re.I):
        add("an SL-Track", lambda p: p.track_type == "SL-Track")
    elif re.search(r"\bl[\s-]track\b", raw, re.I):
        add("an L-Track", lambda p: p.track_type == "L-Track")
    elif re.search(r"\bs[\s-]track\b", raw, re.I):
        add("an S-Track", lambda p: p.track_type == "S-Track")
    mech = re.findall(r"\b([2345])\s*-?\s*d\b", raw, re.I)
    if len(set(mech)) == 1:
        dim = f"{mech[0]}D"
        add(f"{dim} massage", (lambda p: "5D" in p.display_name.upper()) if dim == "5D" else (lambda p: p.massage_mechanism == dim))
    if re.search(r"\b(?:duo|dual)\b", raw, re.I):
        add("a dual (Duo) mechanism", lambda p: bool(re.search(r"\bduo", p.display_name, re.I)))
    if re.search(r"\bcal(?:f|ves)\s+(?:rollers?|kneading|massag\w*)\b", raw, re.I):
        add("calf rollers or calf kneading", lambda p: _yes(_detail(p, "Calf roller or bumper")) or _yes(_detail(p, "Calf kneading")))
    if re.search(r"\b(?:foot|feet)\s+(?:rollers?|massag\w*)\b", raw, re.I):
        add("foot rollers", lambda p: _yes(p.foot_roller) or _yes(_detail(p, "Foot rollers (each side)")))
    if re.search(r"\bhands?\s+(?:massag\w*|rollers?|air\s*bags?)\b", raw, re.I):
        add("arm and hand air massage", lambda p: _yes(_detail(p, "Air cells: arms and hands")))
    positions = re.search(r"\b(three|two|3|2)[\s-]+(?:stages?|positions?|levels?|steps?)\b", raw, re.I) if re.search(r"\bgravity\b", raw, re.I) else None
    if positions:
        count = {"three": "3", "two": "2"}.get(positions.group(1).lower(), positions.group(1))
        add(f"{count}-stage zero gravity", lambda p: (re.search(r"\d", p.zero_gravity or "") or [""])[0] == count)
    for pattern, label, field in (
        (r"\bbluetooth\b", "a Bluetooth speaker", "Bluetooth speaker"), (r"\bvoice\b", "voice commands", "Voice command"),
        (r"\bwireless\s+charg\w*", "a wireless charger", "Wireless charger"), (r"\btouch\s*screen\b", "a touch screen", "Touch screen"),
        (r"\bmemory\b", "a memory function", "Memory function"), (r"\bheated\s+rollers?\b", "heated rollers", "Heated roller"),
    ):
        if re.search(pattern, raw, re.I):
            add(label, lambda p, f=field: _yes(_detail(p, f)))
    door = door_inches(raw)
    if door:
        def fits(p, limit=door):
            return any(v is not None and v <= limit for v in _doors(p))
        add(f"a minimum doorway of {door:g} in or less (assembled or disassembled)", fits, _door_text)
    wide = re.search(r"\b(?:under|less\s+than|at\s+most|narrower\s+than)\s+(\d{2}(?:\.\d+)?)\s*(?:\"|”|''|in\w*)\s+(?:wide|in\s+width)", raw, re.I)
    if wide:
        most = float(wide.group(1))
        add(f"a standing width of {most:g} in or less", lambda p: (_inches(_detail(p, "Standing width")) or 999) <= most,
            lambda p: f"{_detail(p, 'Standing width')} wide")
    weight = re.search(r"\b(\d{3})\s*(?:lbs?|pounds?|#)", raw, re.I)
    if weight:
        need = float(weight.group(1))
        add(f"a maximum user weight of {need:g} lb or more", lambda p: (_capacity(p) or 0) >= need,
            lambda p: f"{_capacity(p):g} lb max user weight")
    price = re.search(r"\b(?:under|below|less\s+than|up\s+to|max(?:imum)?|cost\s+under)\s*\$?\s*(\d[\d,]{2,6})\b|\bin\s+the\s+\$?\s*(\d[\d,]{3,6})\s+range\b", raw, re.I)
    if price and not re.search(r"\b(?:lbs?|pounds?)\b", raw[price.end():price.end() + 8], re.I):
        cap = float((price.group(1) or price.group(2)).replace(",", ""))
        if cap >= 500:
            add(f"a price of {_money(cap)} or less", lambda p: p.price_usd is not None and p.price_usd <= cap)
    return found


_LIST_ASK_RE = re.compile(
    r"\b(?:what|which|any|other)\s+(?:\w+\s+){0,3}(?:models?|chairs?|ones?|units?|options?)\b|\b(?:models?|chairs?|ones)\s+(?:with|that|which|have|has)\b|"
    r"\bwhich\s+of\s+(?:those|these|them)\b|\bdo\s+(?:you|any)\b[^.?!]{0,30}\b(?:ones?|chairs?|models?)\b|"
    r"\b(?:looking\s+for|find|show)\b[^.?!]{0,20}\b(?:a\s+)?(?:[2345]d|models?|chairs?)\b|\bwhat\s+osaki\b", re.I)
_SUPERLATIVES = (
    (re.compile(r"\b(?:most|highest|max(?:imum)?|heaviest)\b[^.?!]{0,20}\b(?:user\s+)?(?:weight|duty|capacity)\b", re.I),
     "the highest published user weight", _capacity, True, lambda p: f"{_capacity(p):g} lb max user weight"),
    (re.compile(r"\bwidest\b[^.?!]{0,12}\bseat|\bwide(?:st)?\s+seat", re.I),
     "the widest published seat", lambda p: _inches(_detail(p, "Seat width")), True, lambda p: f"{_detail(p, 'Seat width')} seat width"),
    (re.compile(r"\b(?:smallest|narrowest|most\s+compact|small\s+size|compact)\b", re.I),
     "the narrowest published width", lambda p: _inches(_detail(p, "Standing width")), False,
     lambda p: f"{_detail(p, 'Standing width')} wide, {_detail(p, 'Standing length')} long upright"),
    (re.compile(r"\b(?:biggest|largest|bigger|widest|roomiest)\b", re.I),
     "the widest published shoulder space", lambda p: _inches(_detail(p, "Inside shoulder width")), True,
     lambda p: f"{_detail(p, 'Inside shoulder width')} between the shoulders"),
)
# A person's body or a request for advice belongs to the recommendation interview.
_ADVICE_RE = re.compile(
    r"\b(?:recommend|suggest|best|right|good|fit)\b[^.?!]{0,25}\b(?:for|suits?|fits?)\s+(?:me|my|us|someone|a\s+(?:person|man|woman))\b|"
    r"\bi(?:'m|\s+am|m)\s+\d|\brecommend\b|\b(?:support|hold|carry)s?\s+(?:me|him|her|us)\b|\b\d\s*'\s*\d|\bpain\b|\bmy\s+(?:wife|husband|budget|mom|dad|height|weight)\b|\bdeep\s+tissue\b|\bdifference\b|\bbest\b", re.I)


_NOT_LIST_RE = re.compile(
    r"\bsimilar\b|\bmy\s+(?:model|chair)\b|\bapp\b|\b(?:man|woman|person|guy|husband|wife|covers?)\b|\b(?:same|identical)\b|\bcostco\b", re.I)


LIST_ROWS = 6


@dataclass(frozen=True)
class ListPage:
    text: str
    shown: list[ProductSpecs]
    question: str  # The conditions in the customer's words, for the next page and for "which of those…"
    next_start: int = 0
    next_count: int = 0


def catalog_list_answer(message: str, previous: str = "") -> Optional[tuple[str, list[ProductSpecs]]]:
    page = catalog_list_page(message, previous)
    return None if page is None else (page.text, page.shown)


def catalog_list_page(message: str, previous: str = "", *, start: int = 0, resumed: bool = False) -> Optional[ListPage]:
    """"Which models have an SL track?" gets the chairs that publish it, lowest price first and sold-out last.

    ``previous`` is the last list question, so "which of those are under $4,000" keeps its conditions
    and searches every chair that met them, not only the rows shown. ``resumed`` repeats a saved question.
    """
    raw = (message or "").replace("’", "'")
    if resumed:
        return _list_page(raw, raw, start=start)
    if re.search(r"\blooking\s+for\s+(?:the|this)\b", raw, re.I) or _NOT_LIST_RE.search(raw) or re.search(r"\bmanual\b", raw, re.I):
        return None
    if len(raw.split()) > 32:
        raw = re.split(r"(?<=[?!.])\s", raw)[0]  # A door width asked first still gets its list.
        if not door_inches(raw):
            return None
    referring = re.search(r"\b(?:of|from|any)\s+(?:the\s+)?(?:those|these|them|two|your\s+options)\b|\bboth\b|\b(?:are|do)\s+(?:these|those)\s+(?:models|chairs)\b", raw, re.I)
    if referring and not previous:
        return None  # The chairs already shown, not the whole catalog.
    if referring:
        raw = f"{raw}. {previous}"
    return _list_page(raw, raw.strip()[:300])


def _sold_out(product: ProductSpecs) -> str:
    return " · sold out" if product.in_stock is False else ""


def _list_page(raw: str, question: str, *, start: int = 0) -> Optional[ListPage]:
    if mentioned_models(raw) or _ADVICE_RE.search(raw) and not re.search(r"\bdoor", raw, re.I):
        return None
    pool = [p for p in list_active_products() if is_public_browse_pick(p) and not re.search(r"\bbed\b|therabed", p.display_name, re.I)]
    for pattern, label, value, highest, show in _SUPERLATIVES:
        hit = pattern.search(raw)
        if hit is None or door_inches(raw) or not re.search(
                r"^[^.?!]{0,30}\b(?:chairs?|models?|seats?|ones?|recliner)\b", raw[hit.start():], re.I) and not re.search(
                r"\b(?:which|what)\b[^.?!]{0,30}\b(?:chairs?|models?|ones?)\b", raw[:hit.start()], re.I):
            continue
        if re.search(r"\b(?:cover|this|that|it)\b", raw, re.I):
            return None
        ranked = sorted((p for p in pool if value(p)), key=lambda p: ((-value(p)) if highest else value(p), p.price_usd))[:5]
        if ranked:
            rows = "\n".join(f"- **{p.display_name}** — {_money(p.price_usd)} · {show(p)}{_sold_out(p)}" for p in ranked)
            return ListPage(f"Current chairs with {label}:\n{rows}\n\nChairs that don't publish this number are left out. "
                    "Tell me the user's height and weight, your doorway width or a budget and I'll narrow it down.", ranked[:3], question)
    lineup = _LINEUP_QUESTION_RE.match(raw)
    if not lineup and not _LIST_ASK_RE.search(raw):
        return None
    if re.search(r"\blift\s+(?:function|model|chair|assist)|\bin\s+a\s+lift\b", raw, re.I):
        return None
    filters = ([_Filter(f"in the {lineup.group(1)} line", lambda p: _in_brand(p, lineup.group(1)))] if lineup else _filters(raw))
    if not filters or all(f.label.startswith("a price") for f in filters):
        return None
    rows = sorted((p for p in pool if all(f.test(p) for f in filters)),
                  key=lambda p: (p.in_stock is False, -int((re.search(r"\d", p.massage_mechanism or "") or [0])[0]) if lineup and lineup.group(2) else 0,
                                 p.price_usd or 0, p.display_name))
    labels = [f.label for f in filters]
    wanted = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
    if not rows:
        return ListPage(f"No current chair lists {wanted}. If one of those can change, tell me which and I'll look again.",
                        [], question)
    if start >= len(rows):
        start = 0
    shows = [f.show for f in filters if f.show]
    lines = []
    for p in rows[start:start + LIST_ROWS]:
        facts = [_money(p.price_usd), *([" / ".join(x for x in (p.massage_mechanism, p.track_type) if x)] if p.massage_mechanism else []),
                 *(show(p) for show in shows)]
        lines.append(f"- **{p.display_name}** — " + " · ".join(facts) + _sold_out(p))
    end = start + len(lines)
    left = min(LIST_ROWS, len(rows) - end)
    more = (f"\n\n{len(rows) - end} more {'chair matches' if len(rows) - end == 1 else 'chairs match'}. "
            f"Tap **Show {left} more** or type *show more*." if left > 0 else "")
    count = "1 current chair lists" if len(rows) == 1 else f"{len(rows)} current chairs list"
    note = ("\n\nA published width is only a width check. Turns, stairs and packaging still need confirming before delivery."
            if door_inches(raw) else "")
    order = ", lowest price first" if len(rows) > 1 else ""
    if order and any(p.in_stock is False for p in rows):
        order += " with sold-out chairs last"
    showing = f" (showing {start + 1}–{end})" if len(rows) > LIST_ROWS else ""
    if lineup:
        count, wanted = f"**{lineup.group(1)}** has {len(rows)} current chairs", "listed"
        if lineup.group(2):
            count = "The store doesn't publish a feature ranking, so these are grouped by massage mechanism (4D, then 3D, then 2D, then not listed). " + count
            order = order.replace("lowest price first", "lowest price first in each group")
    return ListPage(f"{count} {wanted}{order}{showing}:\n" + "\n".join(lines) + more + note +
                    "\n\nTell me the user's height and weight, or a budget, and I'll narrow it down.",
                    rows[start:start + 3], question, end if left > 0 else 0, max(left, 0))


# --- One published detail of a chair ------------------------------------------------------

_DETAILS: tuple[tuple[re.Pattern, tuple[str, ...], str], ...] = (
    (re.compile(r"\b(?:how\s+long|length|inches?|measure\w*)\b[^.?!]{0,30}\b(?:track|rail)\b|\btrack\s+(?:length|range)\b|\blength\s+of\b[^.?!]{0,15}\btrack\b", re.I),
     ("Track length (full metal)", "Track moving range"), "track length"),
    (re.compile(r"\bhow\s+many\s+(?:air\s*)?(?:cells?|bags?|air\s*bags?)\b|\bnumber\s+of\s+air\s*(?:cells?|bags?)\b", re.I), ("Air cells (total)",), "air cell count"),
    (re.compile(r"\b(?:custom|save[ds]?|memory|user\s+profiles?|program\s+in)\b[^.?!]{0,40}\b(?:settings?|program\w*|scan|profiles?|data|massage)\b|\bprofiles?\b[^.?!]{0,30}\bsaved?\b", re.I),
     ("Memory function", "AI user custom program"), "memory or custom-program feature"),
    (re.compile(r"\bcharg(?:ing|er|es?)\b", re.I), ("Wireless charger", "USB-A charger", "USB-C charger"), "phone charger"),
    (re.compile(r"\bcal(?:f|ves)\s+(?:rollers?|kneading)\b", re.I), ("Calf roller or bumper", "Calf kneading"), "calf roller"),
    (re.compile(r"\bhow\s+(?:many|much)\s+(?:box\w*|cartons?|pieces?)\b|\bbox\s+(?:size|dimension)s?\b|\b(?:size|dimension|measure)\w*\b[^.?!]{0,60}\bbox(?:es)?\b", re.I),
     ("Shipping boxes", "Box 1 size (W x L x H)", "Box 1 weight", "Box 2 size (W x L x H)", "Box 2 weight"), "box count"),
    (re.compile(r"\b(?:from|off|to)\s+(?:the\s+)?wall\b|\bwall\s+(?:clearance|space|hug\w*)\b", re.I), ("Space-saving wall clearance",), "wall clearance"),
    (re.compile(r"\b(?:dimensions?|measurements?|footprint|how\s+much\s+space|how\s+(?:wide|long|tall|big)\s+is\s+(?:the|this|it)\b(?!\s+(?:sl\W?)?track))", re.I),
     ("Standing width", "Standing length", "Standing height", "Fully reclined length", "Fully reclined height"), "size"),
    (re.compile(r"\bseat\s+width\b|\bhow\s+wide\b[^.?!]{0,15}\bseat\b", re.I), ("Seat width", "Inside shoulder width"), "seat width"),
    (re.compile(r"\broller\b[^.?!]{0,12}\bwidth\b[^.?!]{0,12}\badjust\w*|\bwidth\b[^.?!]{0,20}\brollers?\b[^.?!]{0,12}\badjust\w*", re.I), (), "adjustable roller width"),
    (re.compile(r"\bdegrees?\b[^.?!]{0,40}\bstretch|\bstretch\w*\b[^.?!]{0,30}\bdegrees?\b", re.I), (), "stretch angle"),
    (re.compile(r"\b(?:decompress\w*|stretch\w*|traction)\b", re.I), ("Auto program names", "Manual program names"), "stretch program"),
    (re.compile(r"\bgentle\s+(?:cycle|program|mode|setting|massage)\b", re.I), ("Auto program names", "Massage intensity levels"), "gentle program"),
    (re.compile(r"\bupc\b|\bbar\s*code\b|\bmodel\s+number\b", re.I), (), "model number or UPC"),
    (re.compile(r"\bman[ua]fac\w*\s+(?:date|day|year)|\bmodel\s+year\b|\bwh(?:at|ich)\s+year\b|\bhow\s+old\s+is\s+(?:the|this|it)\b", re.I), (), "release or manufacturing date"),
)
_NOT_DETAIL_RE = re.compile(r"\b(?:recommend\w*|prefer|(?:dimensions?|measurements?)\s+(?:that\s+)?(?:i|we)\s+(?:gave|told|shared)|(?:my|our|'s)\s+(?:own\s+)?(?:measurements?|dimensions?)|compar\w*|vs\.?|versus|difference|better|similar|white[\s-]*glove|deliver\w*|install\w*|warranty|return|replacement|log(?:ged)?|node|extension)\b", re.I)


def published_detail_answer(message: str, product: ProductSpecs) -> Optional[str]:
    """Only the published fields the question asks for, or a plain "not published"."""
    raw = message or ""
    if _NOT_DETAIL_RE.search(raw) and not re.search(r"\bhow\s+many\s+(?:box\w*|pieces?)\b", raw, re.I):
        return None
    details = dict(spec_details_for_model(product.display_name))
    lines: list[str] = []
    for pattern, labels, topic in _DETAILS:
        if not pattern.search(raw) or topic == "size" and lines or topic == "stretch program" and "angle" in " ".join(lines):
            continue
        if topic == "size" and re.search(r"\bassembled\b", raw, re.I):
            continue  # "How wide is it assembled" asks for the doorway figure.
        if topic == "stretch program" and not re.search(r"\?|\b(?:does|do|has|have|how|which|is)\b", raw, re.I):
            continue
        rows = [(label, str(details[label]).strip()) for label in labels if str(details.get(label) or "").strip()]
        if topic in {"stretch program", "gentle program"}:
            word = r"stretch\w*|decompress\w*|traction" if topic == "stretch program" else r"gentle|soft|relax\w*"
            named = [n.strip() for _, v in rows for n in v.split(",") if re.search(rf"\b(?:{word})\b", n, re.I)]
            if named:
                label = "Stretch programs" if topic == "stretch program" else "Gentle or relaxing programs"
                lines.append(f"- **{label}**: {', '.join(dict.fromkeys(named))}")
            elif rows:
                lines.append(f"- The published program list doesn't name a {topic}.")
            levels = str(details.get("Massage intensity levels") or "").strip()
            if topic == "gentle program" and levels:
                lines.append(f"- **Massage intensity levels**: {levels}")
            continue
        if topic == "air cell count" and rows and re.search(r"\bair\s*bags?\b", raw, re.I):
            rows = [("Airbags (air cells, total)", rows[0][1])]
        if rows:
            lines += [f"- **{label}**: {value}" for label, value in rows]
        else:
            lines.append(f"- The {topic} isn't in the published specs, so I won't guess. Sales can confirm it for this model.")
    if not lines:
        return None
    if re.search(r"\bheight\s+(?:range|limit|requirement)s?\b", raw, re.I):
        from sales_height import STANDARD_RANGE, XL_RANGE, is_xl_line

        line, tall = ("XL", XL_RANGE) if is_xl_line(product) else ("standard", STANDARD_RANGE)
        lines.append(f"- **User height**: {tall}, the range published for the {line} chair line, not for this model alone")
    if re.search(r"\bdoor", raw, re.I) and _door_text(product):
        lines.append(f"- **Minimum doorway**: {_door_text(product)}")
    return f"**{product.display_name}**\n" + "\n".join(dict.fromkeys(lines))


# --- Several chairs side by side ---------------------------------------------------------------

def side_by_side(products: list[ProductSpecs]) -> str:
    """Three or four named chairs, one line each, published facts only."""
    rows = []
    for p in products:
        facts = [_money(p.price_usd) if p.price_usd else "price not listed", *(x for x in (p.massage_mechanism, p.track_type) if x)]
        length, weight, door = _detail(p, "Track length (full metal)"), _capacity(p), _door_text(p)
        if length:
            facts.append(f"track {length}")
        if p.zero_gravity:
            facts.append(f"zero gravity: {p.zero_gravity}")
        if weight:
            facts.append(f"{weight:g} lb max user weight")
        if door:
            facts.append(f"doorway {door}")
        rows.append(f"- **{p.display_name}** — " + " · ".join(facts))
    return ("Here they are side by side, from the published specs:\n" + "\n".join(rows) +
            "\n\nPick any two and I'll show the full comparison, or tell me the user's height and weight and I'll say which ones fit.")


def side_details(product: ProductSpecs, fields: tuple[str, ...] = (
        "Standing width", "Standing length", "Standing height", "Fully reclined length", "Fully reclined height")) -> str:
    """The named published fields of one chair as a short list, or an empty string."""
    details = dict(spec_details_for_model(product.display_name))
    return "\n".join(f"- **{label}**: {details[label]}" for label in fields if str(details.get(label) or "").strip())
