#!/usr/bin/env python3
"""Export runtime fit specs from the Massage Chair specification workbook.

Writes ``data/sales/spec_index.json`` keyed by sales / case-book model names
(plus aliases) so recommend filtering does not depend on reason-text parsing.

Each model also carries ``details``: the customer-facing spec columns Sales
approved for chat answers. Manufacturer, manufacturer code, update date and
the design / video / coder rep columns are never exported.

Usage:
  python script/export_sales_spec_index.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from openpyxl import load_workbook  # noqa: E402

SPEC_XLSX = ROOT / "raw_data" / "Specification_Massage Chair.xlsx"
OUT_PATH = ROOT / "data" / "sales" / "spec_index.json"

# Case-book sales name → (spec Brand, spec Name) — shared with refill scripts.
MAP = {
    "Titan 3D Quantum": ("Titan", "3D Quantum"),
    "Osaki Oasis": ("Osaki", "Oasis"),
    "Titan Rejuv 4D": ("Titan", "Rejūv 4D"),
    "Osaki 4D Helix LE": ("Osaki Platinum", "Helix LE"),
    "Titan TP-Epic 4D": ("Titan", "TP Epic 4D"),
    "Osaki JP-Nexus 4D Made in Japan": ("Osaki Japan", "JP-Nexus 4D"),
    "Osaki 4D+3D Manhattan Duo": ("Osaki", "Manhattan Duo"),
    "Osaki OS-Trion Flex Duo 4D+3D": ("Osaki", "Trion Flex Duo"),
    "Osaki Platinum - Escape Duo 4D": ("Osaki Platinum", "4D Escape Duo"),
    "Osaki OS-Champ": ("Osaki", "Champ"),
    "Osaki Signature II": ("Osaki", "Signature II"),
    "Osaki Nova II 3D+": ("Osaki", "Nova II"),
    "OS-3D AI Vito": ("Osaki", "Vito"),
    "Titan Malibu Sync": ("Titan", "Malibu Sync"),
    "Ventura 3D": ("Osaki", "Ventura"),
    "Grande XL-Big and Tall": ("Titan", "Grande XL"),
    "Titan Pro 4D Astro": ("Titan", "Pro 4D Astro"),
    "Titan Pro Cura 4D": ("Titan", "Cura"),
    "Osaki Virtus Duo 4D": ("Osaki", "Virtus"),
    "Osaki aI 4D Yoga Flex": ("Osaki", "4D Yoga Flex"),
    "Osaki Pro 4D Epic LE": ("Osaki", "Epic LE"),
    "Osaki OS-Highpointe 4D": ("Osaki", "Highpointe"),
    "Osaki 5D+4D Kairos Duo": ("Osaki Platinum", "Kairos 5D+4D"),
    "Osaki 4D Bravo Duo Mech 4D+3D": ("Osaki", "Bravo Duo Mech"),
    "Osaki Duke XL 4D": ("Osaki", "Duke XL"),
    "Osaki 4D+3D Bravo Duo Flex": ("Osaki Platinum", "Bravo Duo Flex"),
    "Osaki 4D Maestro LE 2.0": ("Osaki", "Maestro LE 2.0"),
    "Osaki OP-4D Master": ("Osaki Platinum", "Master"),
    "Osaki OP-AI Xrest 4D": ("Osaki Platinum", "Xrest"),
    "Osaki AI Apex 5D+4D Duo": ("Osaki", "Apex Duo"),
    "Osaki OS-Pro 4D+3D DuoMax": ("Osaki", "DuoMax"),
    "Osaki OS-Pro 4D+3D DuoMax SE": ("Osaki Platinum", "4D DuoMax SE"),
    "Pinnacle 5D Duoflex AI": ("Osaki Platinum", "Pinnacle 5D DuoFlex AI"),
}

KAIROS_MAX_USER = 280.0

SPEC_OVERRIDES = {
    "Osaki OS-Highpointe 4D": {"door_asm": 36.5, "door_dis": None},
    "Osaki OS-Champ": {"max_user": 260},
}

# Customer-facing columns: (0-based column, header fragment, label, unit).
# The header fragment is checked so a reordered workbook fails the export
# instead of attaching values to the wrong label.
DETAIL_COLUMNS: tuple[tuple[int, str, str, str], ...] = (
    (9, "color", "Colors", ""),
    (10, "dimensionality", "Mechanism", ""),
    (11, "roller ball", "Roller balls", ""),
    (12, "intensity levels", "Massage intensity levels", ""),
    (13, "speed levels", "Massage speed levels", ""),
    (14, "adjustable shoulder", "Adjustable shoulder", ""),
    (15, "type", "Track type", ""),
    (16, "moving range", "Track moving range", "in"),
    (17, "track length", "Track length (full metal)", "in"),
    (18, "total", "Air cells (total)", ""),
    (19, "shoulder", "Air cells: shoulder", ""),
    (20, "arm", "Air cells: arms and hands", ""),
    (21, "calf", "Air cells: calf", ""),
    (22, "foot", "Air cells: foot", ""),
    (23, "back", "Air cells: back and seat", ""),
    (24, "etc", "Air cells: other areas", ""),
    (25, "air pressure", "Air pressure intensity levels", ""),
    (26, "# of auto", "Auto programs", ""),
    (27, "auto(detail)", "Auto program names", ""),
    (28, "# of manual", "Manual programs", ""),
    (29, "manual(detail)", "Manual program names", ""),
    (30, "timer", "Timer", "min"),
    (31, "open toe", "Foot massage design", ""),
    (32, "foot roller", "Foot rollers (each side)", ""),
    (33, "footrest extension", "Footrest extension length", "in"),
    (34, "operation type", "Footrest extension operation", ""),
    (35, "calf kneading", "Calf kneading", ""),
    (36, "calf roller", "Calf roller or bumper", ""),
    (37, "location", "Heating location", ""),
    (38, "heated roller", "Heated roller", ""),
    (39, "steps", "Zero gravity positions", ""),
    (40, "inches", "Space-saving wall clearance", "in"),
    (41, "handheld", "Controller type", ""),
    (42, "touch screen", "Touch screen", ""),
    (43, "quick control", "Quick control", ""),
    (44, "voice command", "Voice command", ""),
    (45, "memory function", "Memory function", ""),
    (46, "health monitor", "Health monitor", ""),
    (47, "muscle tension", "Muscle tension detection", ""),
    (48, "ai series", "AI user custom program", ""),
    (49, "usb-a", "USB-A charger", ""),
    (50, "usb-c", "USB-C charger", ""),
    (51, "wireless charger", "Wireless charger", ""),
    (52, "bluetooth speaker", "Bluetooth speaker", ""),
    (53, "lighting", "Lighting", ""),
    (54, "app", "App", ""),
    (55, "width", "Standing width", "in"),
    (56, "length", "Standing length", "in"),
    (57, "height", "Standing height", "in"),
    (58, "length", "Fully reclined length", "in"),
    (59, "height", "Fully reclined height", "in"),
    (60, "inside of shoulder", "Inside shoulder width", "in"),
    (61, "seat width", "Seat width", "in"),
    (62, "chair weight", "Chair weight", "lb"),
    (63, "maximum", "Maximum user weight", "lb"),
    (64, "assembled", "Minimum doorway (assembled)", "in"),
    (65, "disassembled", "Minimum doorway (disassembled)", "in"),
    (66, "# of box", "Shipping boxes", ""),
    (67, "2-box", "Two-box split", ""),
)
# Shipping box columns: (box number, first column). Each box is W, L, H, lb.
BOX_COLUMNS = ((1, 68), (2, 72), (3, 76))
_MISSING_DETAIL = re.compile(r"^(?:part missing|tbd|unknown|n/?a|none|\?+)$", re.I)

# Extra lookup aliases (case / Shopify / customer phrasing).
EXTRA_ALIASES = {
    "Osaki aI 4D Yoga Flex": ["Osaki 4D Yoga Flex"],
    "Grande XL-Big and Tall": ["Titan Grande XL", "Grande XL"],
    "OS-3D AI Vito": ["Osaki OS-3D AI Vito", "Osaki Vito"],
    "Titan Rejuv 4D": ["Titan Rejūv 4D"],
    "Ventura 3D": ["Osaki Ventura 3D", "Osaki Ventura"],
}


def _num(v) -> Optional[float]:
    if v is None or v == "" or v == "-":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    match = re.search(r"(\d+(?:\.\d+)?)", str(v).replace(",", ""))
    return float(match.group(1)) if match else None


def _cell_text(v) -> str:
    """Model names typed as numbers (e.g. Osaki "4000") load as floats."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _number_text(value: float) -> str:
    return f"{value:g}"


def _detail_value(raw, unit: str) -> Optional[str]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (datetime, date)):
        # Excel stores a typed "4/4" (up / down rollers) as April 4.
        return f"{raw.month}/{raw.day}"
    if isinstance(raw, (int, float)):
        text = _number_text(float(raw))
        return f"{text} {unit}" if unit else text
    # openpyxl keeps control characters as _xHHHH_ escapes; "(?)" marks an unconfirmed entry.
    text = re.sub(r"_x[0-9A-Fa-f]{4}_", "", str(raw))
    text = re.sub(r"\s*\(\?\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or text in {"-", "—", "–"} or _MISSING_DETAIL.match(text):
        return None
    if text.lower() in {"yes", "y"} or (text.lower().startswith("yes") and "#" in text):
        return "Yes"
    if text.lower() in {"no", "n"}:
        return "No"
    if unit and re.fullmatch(r"\d+(?:\.\d+)?(?:\s*[/,~–-]\s*\d+(?:\.\d+)?)*", text):
        return f"{text} {unit}"
    return text[0].upper() + text[1:]


def _check_detail_headers(header: tuple) -> None:
    problems = []
    for col, fragment, label, _unit in DETAIL_COLUMNS:
        cell = re.sub(r"\s+", " ", str(header[col] or "")).strip().lower()
        if fragment not in cell:
            problems.append(f"column {col} ({label}): expected '{fragment}', found '{cell}'")
    for number, first in BOX_COLUMNS:
        found = [str(header[first + i] or "").strip().lower() for i in range(4)]
        if found != ["w", "l", "h", "lb"]:
            problems.append(f"box {number} columns {first}-{first + 3}: found {found}")
    if problems:
        raise SystemExit("spec workbook columns moved:\n  " + "\n  ".join(problems))


def _details(row: tuple) -> dict[str, str]:
    out: dict[str, str] = {}
    for col, _fragment, label, unit in DETAIL_COLUMNS:
        value = _detail_value(row[col] if col < len(row) else None, unit)
        if value:
            out[label] = value
    for number, first in BOX_COLUMNS:
        dims = [_num(row[first + i]) if first + i < len(row) else None for i in range(3)]
        weight = _num(row[first + 3]) if first + 3 < len(row) else None
        if all(dim is not None for dim in dims):
            out[f"Box {number} size (W x L x H)"] = " x ".join(_number_text(dim) for dim in dims) + " in"
        if weight is not None:
            out[f"Box {number} weight"] = f"{_number_text(weight)} lb"
    return out


def _apply_fit_overrides(details: dict[str, str], entry: dict[str, Any]) -> dict[str, str]:
    """Keep the detail text identical to the corrected fit numbers."""
    out = dict(details)
    for label, key in (
        ("Maximum user weight", "max_user_lb"),
        ("Minimum doorway (assembled)", "door_asm_in"),
        ("Minimum doorway (disassembled)", "door_dis_in"),
    ):
        unit = "lb" if key == "max_user_lb" else "in"
        if entry.get(key) is None:
            out.pop(label, None)
        else:
            out[label] = f"{_number_text(float(entry[key]))} {unit}"
    return out


def main() -> None:
    if not SPEC_XLSX.is_file():
        raise SystemExit(f"missing spec workbook: {SPEC_XLSX}")

    wb = load_workbook(SPEC_XLSX, read_only=True, data_only=True)
    ws = wb["Massage Chair"]
    header = next(ws.iter_rows(min_row=4, max_row=4, values_only=True))
    _check_detail_headers(header)
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ws.iter_rows(min_row=5, values_only=True):
        brand = row[0]
        name = row[1]
        if not name:
            continue
        by_key[(_cell_text(brand), _cell_text(name))] = {
            "brand": _cell_text(brand),
            "spec_name": _cell_text(name),
            "status": _cell_text(row[5]) if row[5] else "",  # col 6
            "max_user_lb": _num(row[63]),  # col 64
            "wall_clearance_in": _num(row[40]),  # col 41
            "door_asm_in": _num(row[64]),  # col 65
            "door_dis_in": _num(row[65]),  # col 66
            "details": _details(row),
        }

    models: list[dict[str, Any]] = []
    missing: list[str] = []
    for sales_name, key in MAP.items():
        row = by_key.get(key)
        if row is None:
            missing.append(f"{sales_name} → {key}")
            continue
        entry = {
            "name": sales_name,
            "brand": row["brand"],
            "spec_name": row["spec_name"],
            "status": row["status"],
            "max_user_lb": row["max_user_lb"],
            "wall_clearance_in": row["wall_clearance_in"],
            "door_asm_in": row["door_asm_in"],
            "door_dis_in": row["door_dis_in"],
            "aliases": list(EXTRA_ALIASES.get(sales_name, [])),
        }
        if sales_name == "Osaki 5D+4D Kairos Duo":
            entry["max_user_lb"] = KAIROS_MAX_USER
        ov = SPEC_OVERRIDES.get(sales_name) or {}
        if "door_asm" in ov:
            entry["door_asm_in"] = ov["door_asm"]
        if "door_dis" in ov:
            entry["door_dis_in"] = ov["door_dis"]
        if "max_user" in ov:
            entry["max_user_lb"] = float(ov["max_user"])
        entry["details"] = _apply_fit_overrides(row["details"], entry)
        # Also index under the sheet display name.
        if row["spec_name"] and row["spec_name"] not in entry["aliases"]:
            entry["aliases"].append(row["spec_name"])
        branded = f"{row['brand']} {row['spec_name']}".strip()
        if branded and branded not in entry["aliases"] and branded != sales_name:
            entry["aliases"].append(branded)
        models.append(entry)

    if missing:
        raise SystemExit("missing MAP rows in spec sheet:\n  " + "\n  ".join(missing))

    # Also include every Active-ish sheet row not already covered, for specs Q&A.
    covered = {(m["brand"], m["spec_name"]) for m in models}
    for key, row in by_key.items():
        if key in covered:
            continue
        if row["door_asm_in"] is None and row["door_dis_in"] is None and row["max_user_lb"] is None:
            continue
        models.append(
            {
                "name": f"{row['brand']} {row['spec_name']}".strip(),
                "brand": row["brand"],
                "spec_name": row["spec_name"],
                "status": row["status"],
                "max_user_lb": row["max_user_lb"],
                "wall_clearance_in": row["wall_clearance_in"],
                "door_asm_in": row["door_asm_in"],
                "door_dis_in": row["door_dis_in"],
                "aliases": [row["spec_name"]],
                "details": row["details"],
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(SPEC_XLSX.name),
        "model_count": len(models),
        "models": models,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with_door = sum(1 for m in models if m.get("door_asm_in") or m.get("door_dis_in"))
    print(f"wrote {OUT_PATH} ({len(models)} models, {with_door} with doorway)")


if __name__ == "__main__":
    main()
