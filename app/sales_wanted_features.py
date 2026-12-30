"""Features and a chair width a shopper asks a recommendation for.

"heat, body scan, Bluetooth and lighting" and "a chair 29 inches wide" used to be dropped, so the
picks could miss them without saying so. Features order the picks and are named under each one;
the width is a limit, checked against the published standing width.
"""
from __future__ import annotations

import re
from typing import Optional

from sales_spec_index import lookup_fit_spec

_ASKS_RE = re.compile(
    r"\b(?:need|want|looking\s+for|shopping\s+for|search(?:ing)?\s+for|prefer|would\s+like|i'd\s+like|recommend|suggest|"
    r"must\s+have|has\s+to\s+have|nice\s+to\s+have|would\s+be\s+(?:a\s+plus|nice|great)|(?:chair|one|model|unit)\s+(?:with|that\s+has))\b", re.I)
# key -> (words a shopper uses, name in the answer, spec-sheet rows)
_FEATURES = {
    "heat": (r"\bheat(?:ed|ing|er)?\b", "heat", ("Heating location", "Heated roller")),
    "body_scan": (r"\bbody\s*-?\s*scan\w*", "body scan", ()),
    "bluetooth": (r"\bblue\s*-?\s*tooth\b", "Bluetooth speaker", ("Bluetooth speaker",)),
    "lighting": (r"\b(?:lighting|led\s+lights?|mood\s+lights?|chromotherapy)\b", "lighting", ("Lighting",)),
    "voice": (r"\bvoice\s+(?:command|control)\w*", "voice command", ("Voice command",)),
    "wireless_charger": (r"\bwireless\s+charg\w+", "wireless charger", ("Wireless charger",)),
    "calf_kneading": (r"\bcalf\s+knead\w*", "calf kneading", ("Calf kneading",)),
}


# "no heat", or a whole list after "I do not need any of the extras such as ...".
_REFUSED_RE = re.compile(
    r"\b(?:no|not|without)\b(?:(?!\bbut\b)[^,.;]){0,25}$|"
    r"\b(?:do(?:es)?\s+not|don'?t|doesn'?t)\s+(?:really\s+)?(?:need|want|care)\b(?:(?!\bbut\b)[^.;]){0,80}$", re.I)


def wanted_features(text: str) -> str:
    """Comma-joined feature keys the shopper wants, leaving out the ones they refuse."""
    raw = (text or "").replace("’", "'")
    if not _ASKS_RE.search(raw):
        return ""
    found = []
    for key, (pattern, _, _) in _FEATURES.items():
        match = re.search(pattern, raw, re.I)
        if match and not _REFUSED_RE.search(raw[:match.start()]):
            found.append(key)
    return ",".join(found)


def lists_feature(product, key: str) -> bool:
    spec = lookup_fit_spec(product.display_name)
    details = dict(spec.details) if spec else {}
    values = [details.get(row, "") for row in _FEATURES[key][2]]
    if key == "heat":
        values.append(product.heating or "")
    elif key == "body_scan":
        values.append(product.body_scanning or "")
    elif key == "bluetooth":
        values.append(product.bluetooth_speakers or "")
    return any(str(v).strip().lower() not in {"", "-", "no", "none", "n/a"} for v in values)


def _keys(prefs: Optional[dict]) -> list[str]:
    return [k for k in str((prefs or {}).get("wanted_features") or "").split(",") if k in _FEATURES]


def missing_features(product, prefs: Optional[dict]) -> int:
    return sum(not lists_feature(product, k) for k in _keys(prefs)) if product is not None else len(_keys(prefs))


def feature_line(product, prefs: Optional[dict]) -> str:
    """"Lists heat, lighting · body scan not listed" for one pick, or an empty string."""
    keys = _keys(prefs)
    if not keys or product is None:
        return ""
    has = [_FEATURES[k][1] for k in keys if lists_feature(product, k)]
    lacks = [_FEATURES[k][1] for k in keys if not lists_feature(product, k)]
    return " · ".join(bit for bit in ("Lists " + ", ".join(has) if has else "", ", ".join(lacks) + " not listed" if lacks else "") if bit)


_NUM = r"(\d{2}(?:\.\d+)?)\s*-?\s*(?:inch(?:es)?\b|in\b|[\"″”])"
_LIMIT = r"(?:(?:that(?:'s|\s+is)|which\s+is|about|around|approximately|no\s+(?:wider|more)\s+than|not\s+wider\s+than|under|less\s+than|narrower\s+than|up\s+to|at\s+most|max(?:imum)?|only|is|of)\s+)*"
_WIDTH_RES = tuple(re.compile(p, re.I) for p in (
    rf"\b(?:chairs?|recliners?|one|something|anything|model|unit)\s+{_LIMIT}{_NUM}\s*(?:wide|in\s+width|width|or\s+(?:less|narrower|under))",
    rf"{_NUM}\s*(?:wide|width)\s+(?:massage\s+)?(?:chairs?|recliners?)\b",
    rf"\bno\s+wider\s+than\s+{_NUM}",
    rf"\b(?:chair|max(?:imum)?)\s+width\s+{_LIMIT}{_NUM}",
))


def wanted_width(text: str) -> Optional[float]:
    """The widest chair the shopper can use. A door width or a question about a named chair is not one."""
    raw = (text or "").replace("’", "'")
    if re.search(r"\bdoor|\bentr(?:y|ance)\b|\bhallway\b|\bopening\b|\bseat\b|\bshoulders?\b", raw, re.I) or not re.search(
            r"\b(?:need|want|looking\s+for|shopping\s+for|search(?:ing)?\s+for|prefer|would\s+like|i'd\s+like|recommend|suggest|"
            r"(?:which|what|any|have)\s+(?:\w+\s+){0,2}(?:chairs?|models?|ones?)|anything|something|must|has\s+to|can'?t\s+be)\b", raw, re.I):
        return None
    for pattern in _WIDTH_RES:
        match = pattern.search(raw)
        if match and 20 <= float(match.group(1)) <= 60:
            return float(match.group(1))
    return None


def standing_width(product) -> Optional[float]:
    spec = lookup_fit_spec(getattr(product, "display_name", "") or "")
    match = re.match(r"\s*(\d{2}(?:\.\d+)?)", dict(spec.details).get("Standing width", "") if spec else "")
    return float(match.group(1)) if match else None
