"""
sales_spec_index.py
===================
Runtime fit specs keyed by sales / case-book model name.

Authoritative doorway (assembled / disassembled), max user weight, and wall
clearance come from ``data/sales/spec_index.json`` (exported from the Massage
Chair specification workbook). Recommendation filtering must use this index
per *model*, not the shared case-row reason string.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sales"
_SPEC_INDEX_PATH = _DATA_DIR / "spec_index.json"

# Required capacity = top of the shopper weight band (same policy as refill).
WEIGHT_HARD_LB: dict[str, float] = {
    "≤180 lb": 180,
    "181–220 lb": 220,
    "221–260 lb": 260,
    "261–300 lb": 297,
    "301+ lb": 330,
}

SMALL_ROOM_MAX_WALL_IN = 6.0


@dataclass(frozen=True)
class ModelFitSpec:
    name: str
    brand: str = ""
    max_user_lb: Optional[float] = None
    door_asm_in: Optional[float] = None
    door_dis_in: Optional[float] = None
    wall_clearance_in: Optional[float] = None
    # Customer-facing workbook columns, as (label, value) in sheet order.
    details: tuple[tuple[str, str], ...] = ()

    def doorway_for_mode(self, mode: str) -> Optional[float]:
        """Return the clearance inches to compare against the shopper's door.

        * ``assembled`` (default / conservative): assembled only
        * ``disassembled``: prefer disassembled when listed, else assembled
        * ``either``: best (smallest) of the two available numbers
        """
        mode = (mode or "assembled").strip().lower()
        asm = self.door_asm_in
        dis = self.door_dis_in
        if mode == "disassembled":
            return dis if dis is not None else asm
        if mode == "either":
            vals = [v for v in (asm, dis) if v is not None]
            return min(vals) if vals else None
        # Never substitute a disassembled width for an assembled-only request.
        return asm


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


@lru_cache(maxsize=1)
def load_spec_index() -> dict[str, ModelFitSpec]:
    """Map normalized model name → ModelFitSpec."""
    path = _SPEC_INDEX_PATH
    if not path.is_file():
        logger.warning("sales_spec_index: missing %s", path)
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("sales_spec_index: failed to read %s", path)
        return {}
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, list):
        logger.warning("sales_spec_index: unexpected shape in %s", path)
        return {}

    out: dict[str, ModelFitSpec] = {}
    for row in models:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        raw_details = row.get("details")
        details = raw_details if isinstance(raw_details, dict) else {}
        spec = ModelFitSpec(
            name=name,
            brand=str(row.get("brand") or "").strip(),
            max_user_lb=_as_float(row.get("max_user_lb")),
            door_asm_in=_as_float(row.get("door_asm_in")),
            door_dis_in=_as_float(row.get("door_dis_in")),
            wall_clearance_in=_as_float(row.get("wall_clearance_in")),
            details=tuple(
                (str(label), str(value)) for label, value in details.items()
                if str(label).strip() and str(value).strip()
            ),
        )
        keys = {_normalize_key(name)}
        for alias in row.get("aliases") or []:
            alias_s = str(alias or "").strip()
            if alias_s:
                keys.add(_normalize_key(alias_s))
        for key in keys:
            if key:
                out[key] = spec
    return out


_ROMAN = {"ii": "2", "iii": "3", "iv": "4"}
# Brand / line prefixes that shop titles add or drop; they never tell two models apart.
_NON_DISTINCTIVE = frozenset({
    "osaki", "titan", "platinum", "amamedic", "kanji", "theramedic", "ador", "os", "op",
    "massage", "chair", "the", "series", "vending",
})


def _name_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [_ROMAN[word] if word in _ROMAN else word for word in words]


@lru_cache(maxsize=1)
def _word_candidates() -> tuple[tuple[frozenset, bool, ModelFitSpec], ...]:
    """(distinctive words of one published name or alias, active?, its spec)."""
    index = load_spec_index()
    by_name = {spec.name: spec for spec in index.values()}
    try:
        models = json.loads(_SPEC_INDEX_PATH.read_text(encoding="utf-8")).get("models") or []
    except Exception:
        return ()
    out = []
    for row in models:
        spec = by_name.get(str(row.get("name") or "").strip()) if isinstance(row, dict) else None
        if spec is None:
            continue
        active = str(row.get("status") or "").strip().lower() != "discontinued"
        for variant in [row.get("name"), *(row.get("aliases") or [])]:
            words = frozenset(word for word in _name_words(str(variant or "")) if word not in _NON_DISTINCTIVE)
            if words:
                out.append((words, active, spec))
    return tuple(out)


# Generation / edition words: a title that has one names a different chair
# than a sheet row without it ("Emperor II" is not "4D Emperor").
_VARIANT_WORDS = frozenset({"le", "xl", "se", "xt", "max", "plus", "v2", "2", "3"})
# Words shop titles add or drop for the same chair. They may be missing, but
# a title's 3D must not match a sheet row that only lists 4D.
_MECH_WORDS = frozenset({"2d", "3d", "4d", "5d"})
_OPTIONAL_WORDS = _MECH_WORDS | {"pro"}


def _word_present(word: str, words: set[str], joined: str) -> bool:
    if word in words:
        return True
    if len(word) >= 4:
        return word in joined
    # "duo" inside "duoflex": only at a word edge, never mid-word.
    return len(word) == 3 and any(have.startswith(word) or have.endswith(word) for have in words)


@lru_cache(maxsize=4096)
def _best_word_match(model_name: str) -> Optional[ModelFitSpec]:
    """Most specific published name whose distinctive words all appear in the title."""
    words = set(_name_words(model_name))
    joined = "".join(_name_words(model_name))
    title_mech = words & _MECH_WORDS
    title_variants = words & _VARIANT_WORDS
    best = None
    for required, active, spec in _word_candidates():
        core = required - _OPTIONAL_WORDS
        if not core or not all(_word_present(word, words, joined) for word in core):
            continue
        mech = required & _MECH_WORDS
        if title_mech and mech and not (title_mech & mech):
            continue
        whole = sum(1 for word in core if word in words)
        if whole == 0 and len(core) == 1:
            continue
        optional_missing = sum(1 for word in required & _OPTIONAL_WORDS if word not in words)
        score = (
            -len(title_variants - required),
            len(core),
            whole,
            -optional_missing,
            sum(len(word) for word in core),
            active,
        )
        if best is None or score > best[0]:
            best = (score, spec)
    return best[1] if best else None


def lookup_fit_spec(model_name: str) -> Optional[ModelFitSpec]:
    key = _normalize_key(model_name)
    if not key:
        return None
    index = load_spec_index()
    hit = index.get(key)
    if hit is not None:
        return hit
    hit = _best_word_match(model_name)
    if hit is not None:
        return hit
    # Last resort: soft contains match against longer index keys / names.
    # Short sheet aliases ("flex") sit inside unrelated titles, so skip them.
    for cand_key, spec in index.items():
        if min(len(key), len(cand_key)) < 6:
            continue
        if key in cand_key or cand_key in key:
            return spec
    return None


def spec_details_for_model(model_name: str) -> tuple[tuple[str, str], ...]:
    """Approved spec-sheet columns for one chair, or ``()`` when unmatched."""
    spec = lookup_fit_spec(model_name)
    return spec.details if spec is not None else ()


def doorway_inches_for_model(
    model_name: str,
    *,
    mode: str = "assembled",
) -> Optional[float]:
    spec = lookup_fit_spec(model_name)
    if spec is None:
        return None
    return spec.doorway_for_mode(mode)


def weight_ok(model_name: str, weight_bucket: str) -> bool:
    """True when capacity is known and covers the requested shopper band."""
    need = WEIGHT_HARD_LB.get((weight_bucket or "").strip())
    if need is None:
        return True
    spec = lookup_fit_spec(model_name)
    if spec is None or spec.max_user_lb is None:
        return False
    return spec.max_user_lb >= need


def wall_ok(model_name: str, space: str) -> bool:
    if (space or "").strip() != "Small Room":
        return True
    spec = lookup_fit_spec(model_name)
    if spec is None or spec.wall_clearance_in is None:
        return False
    return spec.wall_clearance_in <= SMALL_ROOM_MAX_WALL_IN


def doorway_ok(
    model_name: str,
    *,
    limit_in: Optional[float],
    mode: str = "assembled",
) -> bool:
    """True when no limit, or a known chair dimension clears the doorway."""
    if limit_in is None:
        return True
    door = doorway_inches_for_model(model_name, mode=mode)
    if door is None:
        return False
    return door <= limit_in


def _as_float(value) -> Optional[float]:
    if value is None or value == "" or value == "-":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"(\d+(?:\.\d+)?)", str(value).replace(",", ""))
    return float(match.group(1)) if match else None


def clear_spec_index_cache() -> None:
    load_spec_index.cache_clear()
    _word_candidates.cache_clear()
    _best_word_match.cache_clear()


def sales_artifact_health() -> dict:
    """Deployment-safe snapshot for health/admin surfaces."""
    files = {
        "spec_index": _SPEC_INDEX_PATH,
        "cases_osaki": _DATA_DIR / "practical_cases_osaki.csv.gz",
        "cases_titan": _DATA_DIR / "practical_cases_titan.csv.gz",
    }
    snapshot = {}
    for name, path in files.items():
        exists = path.is_file()
        modified_at = None
        size_bytes = 0
        if exists:
            stat = path.stat()
            size_bytes = stat.st_size
            modified_at = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).replace(microsecond=0).isoformat()
        snapshot[name] = {
            "exists": exists,
            "size_bytes": size_bytes,
            "modified_at": modified_at,
        }
    index = load_spec_index()
    unique_models = {spec.name for spec in index.values()}
    doorway_models = {
        spec.name
        for spec in index.values()
        if spec.door_asm_in is not None or spec.door_dis_in is not None
    }
    return {
        "ok": all(row["exists"] for row in snapshot.values())
        and len(unique_models) >= 150,
        "models": len(unique_models),
        "doorway_models": len(doorway_models),
        "files": snapshot,
    }


def _standing_width_inches(spec: ModelFitSpec) -> Optional[float]:
    for label, value in spec.details:
        if label != "Standing width":
            continue
        match = re.search(r"(\d+(?:\.\d+)?)", value or "")
        if match:
            return float(match.group(1))
    return None


def summarize_standing_width_at_most(limit_in: float) -> str:
    """Name the narrowest active chairs at or under a published standing width."""
    from sales_catalog import list_active_products  # noqa: WPS433

    rows: list[tuple[float, str]] = []
    seen: set[str] = set()
    for product in list_active_products():
        name = str(getattr(product, "display_name", "") or "").strip()
        if not name or name in seen:
            continue
        spec = lookup_fit_spec(name)
        width = _standing_width_inches(spec) if spec is not None else None
        if width is None or width > limit_in:
            continue
        seen.add(name)
        rows.append((width, name))
    rows.sort()
    if not rows:
        return (
            f"No active chair publishes a standing width of **{limit_in:g} inches** or less. "
            "I won't guess a fit from a width that is not on the spec sheet."
        )
    shown = rows[:6]
    lines = [
        f"**{len(rows)}** active chairs publish a standing width of **{limit_in:g} inches** or less. "
        "These are upright chair widths from the spec sheet, not the boxed size and not a doorway-fit guarantee.",
        "Narrowest published standing widths:",
    ]
    for width, name in shown:
        lines.append(f"- **{name}**: **{width:g} in**")
    if len(rows) > len(shown):
        lines.append(f"There are {len(rows) - len(shown)} more. Name a model and I can check that one.")
    return "\n".join(lines)
