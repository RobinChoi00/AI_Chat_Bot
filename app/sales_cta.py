"""
sales_cta.py
============
Post-recommendation CTAs and sales-rep lead cards.

Keeps URLs, after-hours copy, and fit-guide summaries out of the big
orchestrator so recommend replies stay readable.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from store_config import getenv_store, get_store_key_prefix, get_storefront_base_url

_EMAIL_RE = re.compile(r"\b([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})\b", re.I)

# America/Chicago by default — Osaki HQ / most USA sales coverage.
_TZ_NAME = os.getenv("SALES_BUSINESS_TZ", "America/Chicago")
# Inclusive start hour, exclusive end hour (local). Default Mon–Fri 09:00–18:00.
_OPEN_HOUR = int(os.getenv("SALES_BUSINESS_OPEN_HOUR", "9"))
_CLOSE_HOUR = int(os.getenv("SALES_BUSINESS_CLOSE_HOUR", "18"))

_SHOWROOM_ADDRESS = "1001 W Crosby Rd, Carrollton, TX 75006"
_SHOWROOM_HOURS = "Mon-Fri, 9:30 AM - 6:30 PM / Sat, 10:00 AM - 4:00 PM CST"
_SHOWROOM_WINDOWS = {
    "weekday_am": "weekday morning (9:30 AM–12:00 PM CST)",
    "weekday_pm": "weekday afternoon (12:00–6:30 PM CST)",
    "saturday": "Saturday (10:00 AM–4:00 PM CST)",
}


def product_page_url(domain: str, handle: str) -> Optional[str]:
    handle = (handle or "").strip().strip("/")
    if not handle:
        return None
    from sales_storefronts import store_handle

    listed = store_handle(domain, handle)
    if not listed:
        return None
    base = get_storefront_base_url(domain).rstrip("/")
    return f"{base}/products/{listed}"


def financing_page_url(domain: str, *, product_url: Optional[str] = None) -> Optional[str]:
    """
    Affirm / pay-over-time lives at checkout on our storefronts.

    Prefer an explicit financing page via env; otherwise send shoppers to the
    product page so they can open Affirm at checkout (no invented APR/terms).
    """
    prefix = get_store_key_prefix(domain)
    override = getenv_store(prefix, "FINANCING_URL") or (os.getenv("SALES_FINANCING_URL") or "").strip()
    if override:
        return override
    return product_url


def showroom_address() -> str:
    try:
        from config import COMPANY_ADDRESS  # type: ignore

        return (COMPANY_ADDRESS or _SHOWROOM_ADDRESS).strip() or _SHOWROOM_ADDRESS
    except Exception:
        return _SHOWROOM_ADDRESS


def showroom_hours() -> str:
    try:
        from config import SUPPORT_BUSINESS_HOURS  # type: ignore

        text = (SUPPORT_BUSINESS_HOURS or "").strip()
        if text:
            return text
    except Exception:
        pass
    return _SHOWROOM_HOURS


def showroom_maps_url() -> str:
    from urllib.parse import quote_plus

    return "https://maps.google.com/?q=" + quote_plus(showroom_address())


def showroom_phone(domain: str = "") -> str:
    try:
        from config import SALES_PHONE_BY_DOMAIN  # type: ignore
    except Exception:
        return "+1-888-501-5988"
    from sales_storefronts import contact_domain

    lowered = contact_domain(domain or "").lower()
    if "titanchair" in lowered or "osakichair" in lowered:
        return str(SALES_PHONE_BY_DOMAIN.get("titanchair") or "")
    if "osakimassage" in lowered:
        return str(SALES_PHONE_BY_DOMAIN.get("osakimassagechair") or "")
    return str(SALES_PHONE_BY_DOMAIN.get("osakiusa") or "+1-888-501-5988")


def showroom_window_label(code: str) -> Optional[str]:
    key = (code or "").strip().lower()
    return _SHOWROOM_WINDOWS.get(key)


def showroom_blurb(*, domain: str = "", primary: str = "") -> str:
    addr = showroom_address()
    hours = showroom_hours()
    phone = showroom_phone(domain)
    lines = [
        "You're welcome to visit our **showroom** in Carrollton, TX:",
        addr,
        f"**Hours:** {hours}",
    ]
    if phone:
        lines.append(f"**Call:** {phone}")
    lines.append(f"Map: {showroom_maps_url()}")
    if (primary or "").strip():
        lines.append(f"\nYour current pick: **{primary.strip()}**.")
    lines.append(
        "\nI can send a **visit request** to sales — they confirm the time. "
        "I won't lock a calendar slot from this chat."
    )
    return "\n".join(lines)


def extract_email(text: str) -> Optional[str]:
    match = _EMAIL_RE.search(text or "")
    return match.group(1).strip() if match else None


def is_sales_after_hours(now: Optional[datetime] = None) -> bool:
    """True when a human sales follow-up is unlikely to be immediate."""
    try:
        tz = ZoneInfo(_TZ_NAME)
    except Exception:
        tz = ZoneInfo("America/Chicago")
    current = now or datetime.now(tz)
    if current.tzinfo is None:
        current = current.replace(tzinfo=tz)
    else:
        current = current.astimezone(tz)
    if current.weekday() >= 5:  # Sat/Sun
        return True
    return not (_OPEN_HOUR <= current.hour < _CLOSE_HOUR)


def after_hours_blurb() -> str:
    return (
        "After hours — I can recommend from our fit guide now. "
        "A specialist follows up next business day on **pricing, delivery dates, "
        "and discounts** (I won't invent those)."
    )


def format_defaults_note(applied: list[str], prefs: dict[str, str]) -> Optional[str]:
    """Short note when we skipped weight/space/intensity/foot questions."""
    if not applied:
        return None
    bits = []
    if "weight" in applied and prefs.get("weight"):
        bits.append(f"weight {prefs['weight']}")
    if "height" in applied and prefs.get("height"):
        bits.append(f"height {prefs['height']}")
    if "space" in applied and prefs.get("space"):
        bits.append("no doorway constraint")
    if "intensity" in applied and prefs.get("intensity"):
        bits.append(prefs["intensity"].lower())
    if "foot" in applied and prefs.get("foot"):
        bits.append(f"foot {prefs['foot'].lower()}")
    if not bits:
        return None
    if "intensity" in applied and prefs.get("intensity") == "Strong":
        return (f"_Assumed {', '.join(bits)} — strong pressure is only a starting guess for back focus. "
                "Type *gentle* or *medium* if you prefer lighter pressure, or say if anything else should change._")
    return f"_Assumed {', '.join(bits)} — say if that should change._"


def format_fit_guide_summary(
    *,
    domain: str,
    prefs: dict[str, str],
    primary: str,
    alternatives: list[str],
    product_url: Optional[str] = None,
    stock_label: Optional[str] = None,
) -> str:
    """One card a sales rep can act on without re-reading the chat."""
    bits = [
        prefs.get("budget"),
        prefs.get("height"),
        prefs.get("weight"),
        prefs.get("goal"),
        prefs.get("intensity"),
        prefs.get("foot"),
        prefs.get("space"),
    ]
    fit = " / ".join(b for b in bits if b) or "fit details n/a"
    alts = ", ".join(a for a in alternatives if a) or "—"
    stock = f" ({stock_label})" if stock_label else ""
    lines = [
        f"Store: {domain}",
        f"Fit: {fit}",
        f"Primary: {primary}{stock}",
        f"Alternatives: {alts}",
    ]
    if product_url:
        lines.append(f"Product URL: {product_url}")
    lines.append("Note: AI must not quote unofficial discounts or hard ETAs.")
    return "\n".join(lines)


def is_strong_buy_path(*, product_url: Optional[str], stock_label: Optional[str]) -> bool:
    """In-stock (or low stock) + product URL → push shop / financing / showroom."""
    if not product_url:
        return False
    label = (stock_label or "").lower()
    if not label or "unchecked" in label:
        # Still offer shop link; treat as soft conversion.
        return True
    if "out of stock" in label:
        return False
    return "in stock" in label or "low stock" in label
