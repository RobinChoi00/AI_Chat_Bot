"""Questions about products the chair catalog does not carry.

Older and other-channel chairs have published specs in the spec sheet but no listing in the store
("OS4000T through a 35 inch door", "Titan Jupiter LE Premium"). Foot massagers are sold in the
store but are not chairs. Both used to be read as another chair or as a body height question.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Optional

from sales_spec_index import ModelFitSpec, load_spec_index, lookup_fit_spec

_BRANDS = r"(?:osaki|titan|amamedic|theramedic|ador|inada)"
# Names that are ordinary words: only a brand right before them makes them a model.
_PLAIN_WORDS = frozenset({
    "first", "class", "premium", "elite", "renew", "vista", "escape", "harmony", "premier", "cascade", "honor", "alpha",
    "flagship", "one", "aurora", "luxe", "japan", "robo", "massage", "vending", "maxim", "glanz", "flex", "silo", "summit",
})
_WEAK = frozenset({"pro", "2d", "3d", "4d", "5d", "le", "xl", "ii", "2", "se", "lt", "plus", "duo", "mech", "os", "tp", "ti", "am", "ad", "op"})


def _tokens(text: str) -> list[str]:
    spaced = re.sub(r"\b(os|op|tp|ti|am)[\s-]*(?=\d{3,4}[a-z]{0,3}\b)", r"\1 ", (text or "").lower())
    spaced = re.sub(r"(?<=[a-z])\+", " plus", spaced)  # "Ekon+" is the Ekon Plus, not the older Ekon.
    return re.findall(r"[a-z0-9]+(?:\.\d)?", spaced)


@lru_cache(maxsize=1)
def _unlisted_names() -> tuple[tuple[tuple[str, ...], bool, ModelFitSpec], ...]:
    """(name words, needs a brand before it, spec) for spec-sheet chairs the store catalog doesn't have."""
    from sales_catalog import base_product_index

    listed = {spec.name for p in base_product_index() if p.status.lower() == "active"
              and (spec := lookup_fit_spec(p.display_name)) is not None}
    titles = [f" {' '.join(_tokens(p.display_name))} " for p in base_product_index() if p.status.lower() == "active"]
    names: dict[tuple[str, ...], tuple[tuple[str, ...], bool, ModelFitSpec]] = {}
    for spec in load_spec_index().values():
        if spec.name in listed:
            continue
        words = tuple(w for w in _tokens(re.sub(rf"^\s*{_BRANDS}\b", "", spec.name, flags=re.I)) if w not in {"os", "tp", "ti", "am", "ad", "op"})
        # Shoppers drop "Pro", the mechanism and a trailing "Premium": "Jupiter XL", "Jupiter LE".
        short = tuple(w for w in words if w not in {"pro", "2d", "3d", "4d", "5d"})
        forms = {words, short, short[:-1] if short[-1:] == ("premium",) and len(short) > 2 else short}
        for form in forms:
            core = [w for w in form if w not in _WEAK]
            if core and form not in names and not any(f" {' '.join(form)} " in title for title in titles):
                names[form] = (form, all(w in _PLAIN_WORDS or w.isdigit() for w in core), spec)
    return tuple(sorted(names.values(), key=lambda row: -len(row[0])))


def unlisted_model(message: str) -> Optional[ModelFitSpec]:
    """The one published chair a message names that the store catalog doesn't carry, matched exactly."""
    from sales_model_questions import mentioned_models

    words = _tokens(message)
    if not words:
        return None
    for name, needs_brand, spec in _unlisted_names():
        for start in range(len(words) - len(name) + 1):
            if tuple(words[start:start + len(name)]) != name:
                continue
            before = words[max(0, start - 3):start]
            branded = any(re.fullmatch(_BRANDS, w) for w in before) or bool({"os", "tp", "ti"} & set(before[-1:]))
            if needs_brand and not branded or name[-1].isdigit() and len(name) == 1 and not {"os", "tp"} & set(before[-1:]):
                continue
            # A word that extends the name makes it another chair: "4000T" is not "4000T XL".
            after = words[start + len(name):start + len(name) + 1]
            if after and after[0] in {"le", "xl", "ii", "se", "plus", "2.0"}:
                continue
            # "4D ... Ekon" is not the 3D Ekon.
            said, published = set(words) & {"2d", "3d", "4d", "5d"}, set(re.findall(r"\dd", dict(spec.details).get("Mechanism", "").lower()))
            if said and published and not said & published:
                return None
            return None if mentioned_models(message) else spec
    return None


_WARRANTY = "the Warranty team at **1-888-848-2630 ext. 3** or **service@osakititan.com**"
_OWNS_RE = re.compile(r"\b(?:i|we)\s+(?:already\s+)?(?:have|own|bought|got)\b|\b(?:my|our)\b[^.?!]{0,30}\b(?:chair|model|os|osaki|titan)\b", re.I)
_FACTS = ("Mechanism", "Track type", "Zero gravity positions", "Heating location", "Auto programs", "Maximum user weight",
          "Minimum doorway (assembled)", "Minimum doorway (disassembled)", "Space-saving wall clearance",
          "Standing width", "Standing length", "Standing height")


def unlisted_model_answer(message: str, spec: ModelFitSpec, *, site: str, door_in: Optional[float] = None) -> str:
    owns = bool(_OWNS_RE.search(message or ""))
    raw = message or ""
    if door_in is not None or re.search(r"\bdoor(?:way|s)?\b", raw, re.I):
        lines = []
        if spec.door_asm_in is None:
            lines.append(f"I don't have a published doorway width for the **{spec.name}**.")
        else:
            lines.append(f"The published minimum doorway for the **{spec.name}** is **{spec.door_asm_in:g} in** assembled"
                         + (f" and **{spec.door_dis_in:g} in** disassembled." if spec.door_dis_in else "."))
            if door_in is not None:
                gap = door_in - spec.door_asm_in
                if gap == 0:
                    lines.append(f"Your {door_in:g} in door is exactly that width, so there is no room to spare. "
                                 "Measure the clear opening with the door fully open, because the frame, hinges and door itself can take some of it.")
                elif gap > 0:
                    lines.append(f"Your {door_in:g} in door is {gap:g} in wider than that. Measure the clear opening with the door fully open, "
                                 "and check the turns and hallway too.")
                elif spec.door_dis_in and door_in >= spec.door_dis_in:
                    lines.append(f"Your {door_in:g} in door is too narrow for it assembled, but it meets the disassembled width.")
                else:
                    lines.append(f"Your {door_in:g} in door is narrower than that.")
            if spec.door_dis_in is None:
                lines.append("A width with parts removed isn't published for this chair.")
        lines.append(f"Before you take anything off the chair, ask {_WARRANTY} which parts come off and in what order.")
        return " ".join(lines[:-1]) + "\n\n" + lines[-1]
    details = dict(spec.details)
    rows = "\n".join(f"- **{label}**: {details[label]}" for label in _FACTS if details.get(label))
    tail = (f"For help with a chair you own, contact {_WARRANTY}." if owns else
            "I can suggest a similar chair that is sold here now, or Sales at **1-888-848-2630 ext. 2** can tell you about this one.")
    return (f"The **{spec.name}** isn't listed on **{site}** right now, so I don't have a price or availability for it. "
            f"These are its published specs:\n{rows}\n\n{tail}")


# --- Foot massagers --------------------------------------------------------------------

FOOT_MASSAGERS = (
    ("osaki-os-xt5-shiatsu-foot-massager", "Osaki OS-XT5 Shiatsu Foot Massager"),
    ("amamedic-am-919-foot-massager", "AmaMedic AM-919 Foot Massager"),
    ("am-50181-sonic-vibration-foot-massager", "AM 50181 Sonic Vibration Foot Massager"),
    ("amamedic-am-34-shiatsu-foot-massager", "AmaMedic AM-34 Shiatsu Foot Massager"),
)
_FOOT_CODES = (("osaki-os-xt5-shiatsu-foot-massager", r"\bxt[\s-]?5\b"), ("amamedic-am-919-foot-massager", r"\bam[\s-]?919\b"),
               ("am-50181-sonic-vibration-foot-massager", r"\b50181\b"), ("amamedic-am-34-shiatsu-foot-massager", r"\bam[\s-]?34\b"))
_FOOT_RE = re.compile(r"\b(?:foot|feet)\s+massagers?\b", re.I)
_CHAIR_FEATURE_RE = re.compile(
    r"\bchairs?\b|\brecliner\b|\b(?:has|have|with|include\w*)\s+(?:a\s+|the\s+)?(?:good\s+|built[\s-]in\s+)?(?:foot|feet)\s+massager\b(?!s)|"
    r"\b(?:foot|feet)\s+massager\s+(?:on|in|of)\s+(?:this|the|it|that)\b|\bdoes\s+(?:it|this|that)\b", re.I)


def asks_foot_massager(message: str, *, answering_focus: bool = False) -> bool:
    """A foot massager as a product, not a chair's foot rollers or "feet" as the main focus."""
    raw = message or ""
    coded = any(re.search(pattern, raw, re.I) for _, pattern in _FOOT_CODES)
    if not (coded or _FOOT_RE.search(raw)) or _CHAIR_FEATURE_RE.search(raw) and not coded:
        return False
    return coded or not answering_focus or bool(re.search(r"\?|\b(?:sell|buy|stock|price|when|available)\b", raw, re.I))


def foot_massager_answer(message: str, *, base_url: str, stock: Callable[[list[tuple[str, Optional[str]]]], dict]) -> str:
    raw = message or ""
    chosen = {handle for handle, pattern in _FOOT_CODES if re.search(pattern, raw, re.I)}
    items = [item for item in FOOT_MASSAGERS if not chosen or item[0] in chosen]
    live = stock([(handle, None) for handle, _ in items]) or {}
    # Shopify's admin also returns products this store does not publish; their links are dead.
    hidden = [name for handle, name in items if getattr(live.get(handle), "published", None) is False]
    rows, sold_out = [], False
    for handle, name in items:
        snap = live.get(handle)
        if snap is None or name in hidden:
            continue
        price = f"${snap.price_usd:,.2f}".replace(".00", "") if snap.price_usd else "price on the page"
        sold_out = sold_out or not snap.in_stock
        rows.append(f"- [{name}]({base_url}/products/{snap.handle or handle}) — {price} · {'in stock' if snap.in_stock else 'sold out'}")
    if rows:
        text = "Foot massagers are sold separately from the chairs. Right now the store shows:\n" + "\n".join(rows)
    elif len(hidden) == len(items):
        named = f"The **{items[0][1]}** isn't" if len(items) == 1 else "Foot massagers aren't"
        return (f"{named} listed on this site right now. Sales at **1-888-848-2630 ext. 2** can tell you "
                "whether one can still be ordered.")
    else:
        named = f"the **{items[0][1]}**" if len(items) == 1 else "foot massagers"
        text = (f"I couldn't read the store's current stock for {named}. "
                f"The [foot massager search]({base_url}/search?q=foot+massager) shows what can be ordered now.")
    if sold_out or not rows or re.search(r"\b(?:when|restock\w*|replenish\w*|back|again)\b", raw, re.I):
        text += ("\n\nI don't have a published restock date, and the store doesn't offer back-in-stock alerts. "
                 "Sales at **1-888-848-2630 ext. 2** can check whether more are coming.")
    return text
