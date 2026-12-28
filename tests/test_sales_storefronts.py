"""Each storefront answers with its own price, stock, link and lineup."""

from __future__ import annotations

import json

import pytest

import sales_agent
import sales_shopify_stock
import sales_storefronts as stores
from sales_ai_answer import _catalog_table, _product_sheet, should_answer
from sales_catalog import base_product_index, is_home_chair, list_active_products, load_product_index, resolve_product
from sales_cta import product_page_url, showroom_phone
from sales_model_questions import catalog_list_page

USA, TITAN, MASSAGE = "osakiusa.com", "titanchair.com", "osakimassagechair.com"
DOOR = 'Are there any massage chairs that will fit through a 28" door opening?'


@pytest.fixture(autouse=True)
def _own_store_state(monkeypatch):
    stores._load_snapshot()
    monkeypatch.setattr(stores, "_catalogs", dict(stores._catalogs))
    monkeypatch.setattr(sales_agent, "fetch_live_stock", lambda *a, **k: None)


def _ask(domain, message="", prefs=None, payload=None):
    return sales_agent.respond(message, payload=payload, domain=domain, prefs=dict(prefs or {}))


def _price(domain, name):
    with stores.using_storefront(domain):
        return resolve_product(name).price_usd


def _row(handle, title, price, *, sellable=True, status="ACTIVE", url="https://x"):
    return {"handle": handle, "title": title, "status": status, "onlineStoreUrl": url,
            "options": [{"name": "Color", "values": ["Black"]}, {"name": "Delivery", "values": ["Curbside"]}],
            "variants": {"nodes": [{"price": str(price + 275), "availableForSale": sellable},
                                   {"price": str(price), "availableForSale": sellable}]}}


def _usa_rows(**changed):
    rows = [_row(p.handle, p.title, p.price_usd or 100) for p in base_product_index() if p.status.lower() == "active"]
    for row in rows:
        if row["handle"] in changed:
            row["variants"]["nodes"] = [{"price": str(changed[row["handle"]]), "availableForSale": True}]
    return rows


def test_the_same_chair_is_quoted_at_each_sites_own_price():
    replies = {d: _ask(d, "how much is the Titan Pro Cura 4D?").reply for d in (USA, TITAN, MASSAGE)}
    assert "$8,999" in replies[USA] and "https://osakiusa.com/products/" in replies[USA]
    assert "$8,999" in replies[TITAN] and "https://titanchair.com/products/" in replies[TITAN]
    assert "$2,799" in replies[MASSAGE] and "https://osakimassagechair.com/products/" in replies[MASSAGE]
    assert "8,999" not in replies[MASSAGE]


def test_one_turn_does_not_change_the_store_of_the_next():
    _ask(MASSAGE, "how much is the Titan Pro Cura 4D?")
    assert resolve_product("Titan Pro Cura 4D").price_usd == 8999


def test_links_use_the_handle_the_site_gives_the_chair():
    assert product_page_url(MASSAGE, "osaki-duke-xl-4d") == "https://osakimassagechair.com/products/duke-xl-4d"
    assert product_page_url(TITAN, "titan-ecabin-3d-massage-chair") == "https://titanchair.com/products/titan-ecabin-3d"
    assert product_page_url(USA, "osaki-duke-xl-4d") == "https://osakiusa.com/products/osaki-duke-xl-4d"
    assert stores.catalog_handle(MASSAGE, "duke-xl-4d") == "osaki-duke-xl-4d"


def test_the_product_page_a_shopper_is_on_is_read_by_that_sites_handle():
    reply = _ask(MASSAGE, "how much is this chair?", {"_page_product_handle": "duke-xl-4d"})
    assert "Duke XL" in reply.reply and "$6,999" in reply.reply


@pytest.mark.parametrize("message", ["price of the Osaki OS-Atai", "is the Osaki OS-Atai in stock?"])
def test_a_chair_the_site_does_not_sell_gets_no_price_or_link(message):
    reply = _ask(MASSAGE, message)
    assert "isn't listed on **osakimassagechair.com**" in reply.reply
    assert "$" not in reply.reply and "/products/" not in reply.reply
    assert not should_answer(message, reply, {})


def test_specs_of_a_chair_sold_elsewhere_stay_but_say_so():
    reply = _ask(MASSAGE, "specs for Osaki OS-Monarch").reply
    assert reply.startswith("**Osaki OS-Monarch** isn't listed on") and "260 lb" in reply and "$" not in reply


def test_recommendations_lists_and_ai_facts_leave_out_chairs_the_site_does_not_sell():
    with stores.using_storefront(MASSAGE):
        missing = [p for p in list_active_products() if not p.listed and is_home_chair(p)]
        assert missing and all(p.price_usd is None for p in missing)
        table = _catalog_table(MASSAGE)
        assert not any(f"\n{p.display_name} |" in table for p in missing)
        assert "Not listed on osakimassagechair.com" in _product_sheet(missing[0], domain=MASSAGE, live=None)
    names = {p.display_name for p in missing}
    prefs = {"height": "average", "height_in": "69", "goal": "Full Body", "budget_max_usd": "3000"}
    reply = _ask(MASSAGE, "recommend a chair under $3000 for back pain, I'm 5'9 and 180 lb", {"recommend_prefs": prefs})
    assert not names & {card["model"] for card in reply.products or []}


def test_the_ai_price_table_is_kept_per_store_and_rebuilt_after_a_refresh():
    assert "Titan Pro Cura 4D | $8,999" in _catalog_table(USA)
    with stores.using_storefront(MASSAGE):
        assert "Titan Pro Cura 4D | $2,799" in _catalog_table(MASSAGE)
    assert stores.refresh_store("OSAKIUSA", fetch=lambda _d: _usa_rows(**{"titan-pro-cura-4d": 8499}))
    assert "Titan Pro Cura 4D | $8,499" in _catalog_table(USA)


def test_a_price_drop_brings_the_chair_into_a_budget():
    assert _price(USA, "Osaki 4D Emperor II") == 4499
    assert stores.refresh_store("OSAKIUSA", fetch=lambda _d: _usa_rows(**{"osaki-emperor-ii": 3999}))
    assert _price(USA, "Osaki 4D Emperor II") == 3999
    page = catalog_list_page("which 4D chairs with an SL track are under $4,000?")
    while page and not any(p.handle == "osaki-emperor-ii" for p in page.shown) and page.next_start:
        assert "Emperor II" in page.text or page.next_start
        if "Emperor II" in page.text:
            break
        page = catalog_list_page(page.question, start=page.next_start, resumed=True)
    assert "Emperor II" in page.text and "$3,999" in page.text


@pytest.mark.parametrize("rows", [None, [], [_row("osaki-4d-optim", "Osaki 4D Optim", 1)]])
def test_a_failed_or_partial_read_keeps_the_last_prices(rows):
    before = _price(MASSAGE, "Osaki 4D Optim")
    assert stores.refresh_store("OSAKIMASSAGE", fetch=lambda _d: rows) is False
    assert _price(MASSAGE, "Osaki 4D Optim") == before == 2999


def test_a_read_that_raises_keeps_the_last_prices():
    def broken(_domain):
        raise TimeoutError
    assert stores.refresh_store("TITANCHAIR", fetch=broken) is False
    assert _price(TITAN, "Titan Pro Cura 4D") == 8999


def test_an_unreadable_price_is_not_shown_as_zero():
    stores.refresh_store("OSAKIUSA", fetch=lambda _d: _usa_rows(**{"titan-pro-cura-4d": 0}))
    assert _price(USA, "Titan Pro Cura 4D") == 8999


def test_a_chair_taken_off_the_site_stops_being_offered():
    rows = [row for row in _usa_rows() if row["handle"] != "titan-pro-cura-4d"]
    assert stores.refresh_store("OSAKIUSA", fetch=lambda _d: rows)
    assert "isn't listed on **osakiusa.com**" in _ask(USA, "how much is the Titan Pro Cura 4D?").reply


def test_only_published_products_are_read(monkeypatch):
    page = {"pageInfo": {"hasNextPage": False}, "nodes": [
        _row("a", "A", 900), _row("b", "B", 900, status="DRAFT"), _row("c", "C", 900, url=None)]}
    monkeypatch.setattr(stores, "get_store_config", lambda _d: {"shop_domain": "s", "shop_access_token": "t"})
    monkeypatch.setattr(sales_shopify_stock, "_graphql", lambda **_k: {"data": {"products": page}})
    assert [row["handle"] for row in stores._fetch_products(USA)] == ["a"]
    monkeypatch.setattr(sales_shopify_stock, "_graphql", lambda **_k: None)
    assert stores._fetch_products(USA) is None


def test_the_live_check_never_matches_a_similar_name_for_a_chair_not_sold_here(monkeypatch):
    calls = []
    monkeypatch.setattr(sales_shopify_stock, "get_store_config", lambda _d: {"shop_domain": "s", "shop_access_token": "t"})
    monkeypatch.setattr(sales_shopify_stock, "_fetch_stock_uncached", lambda handle, **_k: calls.append(handle))
    sales_shopify_stock.clear_stock_cache()
    assert sales_shopify_stock.fetch_live_stock("osaki-os-atai", domain=MASSAGE, title="Osaki OS-Atai") is None
    sales_shopify_stock.fetch_live_stock("osaki-duke-xl-4d", domain=MASSAGE, title="Osaki Duke XL 4D")
    sales_shopify_stock.clear_stock_cache()
    assert calls == ["duke-xl-4d"]


def test_saved_store_file_is_complete_and_unambiguous():
    saved = json.loads(stores._SNAPSHOT_PATH.read_text(encoding="utf-8"))["stores"]
    active = {p.handle for p in base_product_index() if p.status.lower() == "active"}
    assert set(saved) == {"TITANCHAIR", "OSAKIMASSAGE"}
    for rows in saved.values():
        used = [row["handle"] for row in rows.values()]
        assert len(used) == len(set(used)) and set(rows) <= active and len(rows) > 100
        assert not {row["handle"] for base, row in rows.items() if row["handle"] != base} & active


def test_the_showroom_phone_can_stay_with_the_flow():
    with stores.using_storefront(TITAN, contact_domain=USA):
        assert showroom_phone(TITAN) == showroom_phone(USA)
    assert showroom_phone(TITAN) != showroom_phone(USA)


def test_a_long_list_says_how_many_match_and_shows_the_rest():
    first = _ask(USA, DOOR)
    assert "9 current chairs" in first.reply and "showing 1–6" in first.reply and "3 more chairs match" in first.reply
    button = next(b for b in first.quick_replies if b.payload.startswith("list_more:"))
    assert button.label == "Show 3 more"
    for reply in (_ask(USA, payload=button.payload, prefs=first.prefs_patch), _ask(USA, "show more", first.prefs_patch)):
        assert "showing 7–9" in reply.reply and "Vista 4D" in reply.reply
        assert not any(b.payload.startswith("list_more:") for b in reply.quick_replies)


def test_a_follow_up_searches_every_match_not_only_the_rows_shown():
    first = _ask(USA, DOOR)
    second = _ask(USA, "Are these models SL track?", first.prefs_patch)
    assert second.reply.startswith("6 current chairs") and "Vista 4D" in second.reply
    third = _ask(USA, "Which of those are under $8,000?", {**first.prefs_patch, **second.prefs_patch})
    assert "28 in or less" in third.reply and "SL-Track" in third.reply and "Vista 4D" not in third.reply


def test_the_ai_does_not_rewrite_a_catalog_list():
    assert not should_answer(DOOR, _ask(USA, DOOR), {})


def test_sold_out_chairs_come_last_and_are_marked():
    rows = _usa_rows()
    next(r for r in rows if r["handle"] == "osaki-os-monarch")["variants"]["nodes"] = [{"price": "1799", "availableForSale": False}]
    assert stores.refresh_store("OSAKIUSA", fetch=lambda _d: rows)
    page = catalog_list_page(DOOR)
    assert "Monarch" not in page.text and "sold-out chairs last" in page.text
    rest = catalog_list_page(page.question, start=page.next_start, resumed=True)
    assert rest.text.split("\n- ")[-1].startswith("**Osaki OS-Monarch**") and "sold out" in rest.text


def test_catalog_file_is_unchanged_by_a_store_view():
    with stores.using_storefront(MASSAGE):
        assert len(load_product_index()) == len(base_product_index())
    assert all(p.listed for p in base_product_index())
