"""
sales_storefronts.py
====================
Each storefront's own price, stock and product link, laid over the shared catalog.

The chairs, names and specs come from one catalog file (the OsakiUSA export). The
same chair can cost thousands of dollars more or less on titanchair.com or
osakimassagechair.com, use another handle there, or not be sold there at all.
A turn is answered for one storefront (``using_storefront``); inside it,
``sales_catalog.load_product_index`` returns that store's prices.

Prices are read from Shopify every 30 minutes. Until the first read succeeds, or
while Shopify can't be reached, the last good read is used. After a restart that
is ``data/sales/storefront_catalog.json`` for Titan and Osaki Massage Chair, and
the catalog file for OsakiUSA. A price from one store is never shown on another.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from store_config import get_store_config, get_store_key_prefix, get_storefront_base_url, normalize_storefront_domain

logger = logging.getLogger(__name__)

STORE_DOMAINS = {
    "OSAKIUSA": "osakiusa.com",
    "TITANCHAIR": "titanchair.com",
    "OSAKIMASSAGE": "osakimassagechair.com",
}
_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "sales" / "storefront_catalog.json"
# The same bounds product_catalog uses: a placeholder price is not a chair price.
_MIN_PRICE, _MAX_PRICE = 500.0, 50000.0
# A read that loses this much of the known lineup is treated as a failed read.
_MIN_KEPT = 0.7
_MAX_PAGES = 20
_COLOR_NAMES = frozenset({"color", "colour"})


@dataclass(frozen=True)
class StoreListing:
    handle: str
    price_usd: Optional[float] = None
    in_stock: Optional[bool] = None  # None: known from the saved file, not checked
    colors: tuple[str, ...] = ()
    options: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class StoreCatalog:
    listings: Mapping[str, StoreListing]  # catalog handle -> this store's listing
    version: int = 0
    live: bool = False
    views: dict = field(default_factory=dict, compare=False, repr=False)


_store: ContextVar[str] = ContextVar("sales_storefront", default="")
_contact: ContextVar[str] = ContextVar("sales_contact_domain", default="")
_lock = threading.Lock()
_catalogs: dict[str, StoreCatalog] = {}
_snapshot_loaded = False
_versions = 0


def _next_version() -> int:
    global _versions
    _versions += 1
    return _versions


# ---------------------------------------------------------------------------
# Which storefront this turn is for
# ---------------------------------------------------------------------------


def _prefix(domain: Optional[str] = None) -> str:
    raw = (domain or "").strip() or _store.get() or os.getenv("TIDIO_DOMAIN") or "osakiusa.com"
    return get_store_key_prefix(raw)


def answer_domain(tracked: str, fallback: str) -> str:
    """The storefront whose prices answer this shopper: the one they are on, when it has its own catalog."""
    host = normalize_storefront_domain(tracked)
    return host if host in STORE_DOMAINS.values() else fallback


@contextmanager
def using_storefront(domain: Optional[str], *, contact_domain: Optional[str] = None) -> Iterator[None]:
    """Answer with this store's prices. ``contact_domain`` keeps another store's showroom phone."""
    store_token = _store.set((domain or "").strip())
    contact_token = _contact.set(contact_domain) if contact_domain else None
    try:
        yield
    finally:
        _store.reset(store_token)
        if contact_token is not None:
            _contact.reset(contact_token)


def contact_domain(domain: str = "") -> str:
    return _contact.get() or domain


def site_name(domain: Optional[str] = None) -> str:
    return normalize_storefront_domain(get_storefront_base_url(STORE_DOMAINS.get(_prefix(domain)) or domain or ""))


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def _load_snapshot() -> None:
    global _snapshot_loaded
    if _snapshot_loaded:
        return
    with _lock:
        if _snapshot_loaded:
            return
        try:
            stores = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))["stores"]
        except (OSError, ValueError, KeyError):
            logger.exception("sales_storefronts: saved storefront prices are unavailable")
            stores = {}
        for prefix, rows in stores.items():
            if prefix in STORE_DOMAINS and prefix not in _catalogs:
                _catalogs[prefix] = StoreCatalog(
                    {handle: StoreListing(row["handle"], row.get("price_usd"), None, tuple(row.get("colors") or ()),
                                          tuple((name, tuple(values)) for name, values in row.get("options") or ()))
                     for handle, row in rows.items()}, _next_version())
        _snapshot_loaded = True


def _catalog(domain: Optional[str] = None) -> Optional[StoreCatalog]:
    _load_snapshot()
    return _catalogs.get(_prefix(domain))


def catalog_version(domain: Optional[str] = None) -> tuple[str, int]:
    """Cache key for anything built from catalog prices, links or stock."""
    current = _catalog(domain)
    return _prefix(domain), current.version if current else 0


def products_for_store(base: tuple) -> tuple:
    """The shared catalog with this store's prices. Chairs it does not sell keep their specs, not a price."""
    current = _catalog()
    if current is None:
        return base
    saved = current.views.get("products")
    if saved is not None and saved[0] is base:
        return saved[1]
    own_colors = _prefix() != "OSAKIUSA"
    view = []
    for product in base:
        listing = current.listings.get(product.handle)
        if product.status.lower() != "active":
            view.append(product)
        elif listing is None:
            view.append(replace(product, price_usd=None, listed=False))
        else:
            view.append(replace(
                product, price_usd=listing.price_usd, in_stock=listing.in_stock,
                colors=listing.colors if own_colors and listing.colors else product.colors))
    current.views["products"] = (base, tuple(view))
    return current.views["products"][1]


def store_handle(domain: Optional[str], handle: str) -> Optional[str]:
    """This store's handle for a catalog chair, or None when the store does not sell it."""
    current = _catalog(domain)
    if current is None:
        return handle
    listing = current.listings.get(handle)
    if listing is not None:
        return listing.handle
    if any(listing.handle == handle for listing in current.listings.values()):
        return handle
    from sales_catalog import active_catalog_handles

    return None if handle in active_catalog_handles() else handle


def catalog_handle(domain: Optional[str], handle: str) -> str:
    """The catalog handle behind a store's own product page."""
    current = _catalog(domain)
    if current is None or handle in current.listings and current.listings[handle].handle == handle:
        return handle
    return next((base for base, listing in current.listings.items() if listing.handle == handle), handle)


def store_options(handle: str) -> Optional[dict[str, list[str]]]:
    """Delivery and warranty choices on this store's page; None when only the catalog file has them."""
    current = _catalog()
    if current is None or _prefix() == "OSAKIUSA":
        return None
    listing = current.listings.get(handle)
    return {name: list(values) for name, values in listing.options} if listing else {}


def not_listed_line(names: list[str], domain: Optional[str] = None) -> str:
    shown = " and ".join(f"**{name}**" for name in names)
    verb, them = ("isn't", "it") if len(names) == 1 else ("aren't", "them")
    return (f"{shown} {verb} listed on **{site_name(domain)}** right now, "
            f"so I don't have a price or availability for {them} on this site.")


def _with_not_listed_note(reply: Any, domain: str) -> Any:
    """Specs and comparisons stay useful for a chair this store doesn't sell, but the reply says so."""
    from sales_catalog import load_product_index

    text = getattr(reply, "reply", "") or ""
    if not text or reply.handoff or "listed on **" in text or not (reply.products or reply.prefs_patch):
        return reply
    handles = {str(card.get("catalog_handle") or "") for card in reply.products or []}
    primary = str((reply.prefs_patch or {}).get("pending_primary") or "")
    names = [product.display_name for product in load_product_index()
             if not product.listed and (product.handle in handles or product.display_name == primary)
             and product.display_name in text]
    if names:
        reply.reply = f"{not_listed_line(names, domain)}\n\n{text}"
    return reply


def answers_for_storefront(respond):
    """Run a turn with the prices, stock and links of the ``domain`` it was asked on."""
    @functools.wraps(respond)
    def wrapper(message, *args, domain: str = "osakiusa.com", **kwargs):
        with using_storefront(domain):
            return _with_not_listed_note(respond(message, *args, domain=domain, **kwargs), domain)
    return wrapper


# ---------------------------------------------------------------------------
# Reading the stores
# ---------------------------------------------------------------------------

_PAGE_QUERY = """
query StorefrontCatalog($cursor: String) {
  products(first: 100, after: $cursor) {
    pageInfo { hasNextPage endCursor }
    nodes {
      handle
      title
      status
      onlineStoreUrl
      options { name values }
      variants(first: 25) { nodes { price availableForSale } }
    }
  }
}
"""


def _fetch_products(domain: str, *, timeout: float = 20.0) -> Optional[list[dict]]:
    """Every published product of one store (read-only), or None when any page fails."""
    from sales_shopify_stock import _graphql

    cfg = get_store_config(domain)
    shop, token = cfg.get("shop_domain") or "", cfg.get("shop_access_token") or ""
    if not shop or not token:
        return None
    rows: list[dict] = []
    cursor = None
    for _ in range(_MAX_PAGES):
        body = _graphql(shop_domain=shop, token=token, query=_PAGE_QUERY, variables={"cursor": cursor}, timeout=timeout)
        page = ((body or {}).get("data") or {}).get("products")
        if not page:
            return None
        rows += [row for row in page.get("nodes") or []
                 if str(row.get("status") or "").upper() == "ACTIVE" and row.get("onlineStoreUrl")]
        info = page.get("pageInfo") or {}
        if not info.get("hasNextPage"):
            return rows
        cursor = info.get("endCursor")
    return None


def _listing(row: dict) -> StoreListing:
    prices, available = [], []
    for variant in (row.get("variants") or {}).get("nodes") or []:
        try:
            price = float(variant.get("price"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(price) and _MIN_PRICE <= price <= _MAX_PRICE:
            prices.append(price)
            available.append(variant.get("availableForSale"))
    options = [(str(o.get("name") or "").strip(), tuple(str(v).strip() for v in o.get("values") or [] if str(v).strip()))
               for o in row.get("options") or []]
    return StoreListing(
        handle=str(row.get("handle") or ""),
        # The lowest option is curbside delivery with the standard warranty, as on the product page.
        price_usd=min(prices) if prices else None,
        in_stock=any(available) if available and all(isinstance(v, bool) for v in available) else None,
        colors=next((values for name, values in options if name.lower() in _COLOR_NAMES), ()),
        options=tuple((name, values) for name, values in options
                      if values and name.lower() not in _COLOR_NAMES | {"title"}),
    )


def match_listings(base: tuple, rows: list[dict], known: Mapping[str, StoreListing]) -> dict[str, StoreListing]:
    """Pair catalog chairs with a store's products: the known handle, the same handle, then the exact name."""
    from product_catalog import _normalize_key, format_model_display_name
    from sales_shopify_stock import _handle_candidates

    by_handle = {str(row.get("handle") or ""): row for row in rows}
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        by_name.setdefault(_normalize_key(format_model_display_name(str(row.get("title") or ""))), []).append(row)
    out: dict[str, StoreListing] = {}
    used: set[str] = set()

    def take(product, row) -> None:
        if row is None or product.handle in out or row["handle"] in used:
            return
        used.add(row["handle"])
        out[product.handle] = _listing(row)

    active = [product for product in base if product.status.lower() == "active"]
    for product in active:
        if product.handle in known:
            take(product, by_handle.get(known[product.handle].handle))
    for product in active:
        take(product, by_handle.get(product.handle))
    for product in active:
        take(product, next((by_handle[h] for h in _handle_candidates(product.handle) if h in by_handle), None))
    for product in active:
        named = by_name.get(_normalize_key(product.display_name)) or []
        take(product, named[0] if len(named) == 1 else None)
    return out


def refresh_store(prefix: str, *, fetch=None) -> bool:
    """Replace one store's prices with a complete read; keep the last good one otherwise."""
    from sales_catalog import base_product_index

    domain = STORE_DOMAINS[prefix]
    _load_snapshot()
    try:
        rows = (fetch or _fetch_products)(domain)
    except Exception:
        logger.exception("sales_storefronts: reading %s failed", domain)
        rows = None
    if not rows:
        return False
    base = base_product_index()
    before = _catalogs.get(prefix)
    found = match_listings(base, rows, before.listings if before else {})
    expected = len(before.listings) if before else sum(p.status.lower() == "active" for p in base)
    if len(found) < expected * _MIN_KEPT:
        logger.warning("sales_storefronts: %s returned %d of %d chairs; keeping the last prices",
                       domain, len(found), expected)
        return False
    if prefix == "OSAKIUSA":
        # The catalog file is this store's own export, so an unreadable price falls back to it.
        saved = {product.handle: product.price_usd for product in base}
        found = {handle: replace(row, price_usd=row.price_usd if row.price_usd is not None else saved.get(handle))
                 for handle, row in found.items()}
    _catalogs[prefix] = StoreCatalog(found, _next_version(), live=True)
    changed = sum(1 for handle, row in found.items()
                  if before and handle in before.listings and before.listings[handle].price_usd != row.price_usd)
    logger.info("sales_storefronts: %s refreshed, %d chairs, %d price changes", domain, len(found), changed)
    return True


def refresh_all() -> dict[str, bool]:
    with ThreadPoolExecutor(max_workers=len(STORE_DOMAINS)) as pool:
        return dict(zip(STORE_DOMAINS, pool.map(refresh_store, STORE_DOMAINS)))


# ---------------------------------------------------------------------------
# Periodic refresh
# ---------------------------------------------------------------------------

_stop = threading.Event()
_worker: Optional[threading.Thread] = None


def _refresh_minutes() -> float:
    try:
        value = float(os.getenv("SALES_STORE_REFRESH_MINUTES", "30"))
    except ValueError:
        return 30.0
    return 0.0 if value <= 0 else min(1440.0, max(5.0, value)) if math.isfinite(value) else 30.0


def _worker_loop(minutes: float) -> None:
    while not _stop.is_set():
        started = time.monotonic()
        done = False
        try:
            done = all(refresh_all().values())
        except Exception:
            logger.exception("sales_storefronts: refresh failed")
        # A failed read is retried sooner, without hammering a store that is down.
        wait = minutes * 60 if done else min(300.0, minutes * 60)
        _stop.wait(max(1.0, wait - (time.monotonic() - started)))


def start_store_refresh() -> None:
    """Refresh now and then on a schedule. Off without store credentials or with a 0 interval."""
    global _worker
    minutes = _refresh_minutes()
    configured = any(get_store_config(domain).get("shop_access_token") for domain in STORE_DOMAINS.values())
    if not minutes or not configured or (_worker is not None and _worker.is_alive()):
        return
    _stop.clear()
    _worker = threading.Thread(target=_worker_loop, args=(minutes,), name="sales-store-refresh", daemon=True)
    _worker.start()


def stop_store_refresh() -> None:
    _stop.set()
    if _worker is not None:
        _worker.join(timeout=5.0)
