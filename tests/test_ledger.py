"""The ledger generator: reproducible, internally consistent, realistic, and its hidden
labels stay hidden behind the sandbox."""

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from distill.config import load_data_config
from distill.data.ledger import Ledger, generate, make_all, period
from distill.data.people import NAME_SETS, PEOPLE
from distill.sandbox import ALLOWED_VIEWS, run_query

CFG = load_data_config()


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> list[tuple[Ledger, Path]]:
    return make_all(CFG.seed, CFG.start_date, CFG.months, tmp_path_factory.mktemp("ledgers"))


def _rows(ledger: Ledger) -> list[tuple]:
    return [(t.id, t.day, t.kind, t.amount, t.merchant, t.category, t.note, len(t.items))
            for t in ledger.txs]  # fmt: skip


# ---------- reproducible ----------


def test_same_seed_same_ledger():
    a = generate(PEOPLE[0], CFG.seed, CFG.start_date, CFG.months)
    b = generate(PEOPLE[0], CFG.seed, CFG.start_date, CFG.months)
    assert _rows(a) == _rows(b)


def test_other_seed_other_ledger():
    a = generate(PEOPLE[0], CFG.seed, CFG.start_date, CFG.months)
    b = generate(PEOPLE[0], CFG.seed + 1, CFG.start_date, CFG.months)
    assert _rows(a) != _rows(b)


def test_period_is_13_whole_months():
    first, last = period(date(2025, 11, 1), 13)
    assert (first, last) == (date(2025, 11, 1), date(2026, 11, 30))


# ---------- internally consistent ----------


def test_dates_and_ids(built):
    for ledger, _ in built:
        days = [t.day for t in ledger.txs]
        assert days == sorted(days)
        assert all(ledger.start <= d <= ledger.end for d in days)
        assert [t.id for t in ledger.txs] == list(range(1, len(ledger.txs) + 1))


def test_receipt_items_add_up(built):
    for ledger, _ in built:
        for t in ledger.txs:
            if t.items:
                assert sum(i.price_eur for i in t.items) == t.amount
                for i in t.items:
                    assert i.discount_eur >= 0 and i.price_eur > 0


def test_money_has_cents_only(built):
    for ledger, _ in built:
        for t in ledger.txs:
            assert t.amount == t.amount.quantize(Decimal("0.01"))


def test_refunds_point_back(built):
    refunds = [t for ledger, _ in built for t in ledger.txs if t.refund_of]
    assert refunds, "expected a few refunds"
    for r in refunds:
        assert r.amount < 0 and r.refund_of.amount > 0
        assert r.day > r.refund_of.day and r.merchant == r.refund_of.merchant


def test_no_local_life_while_travelling(built):
    """On trip days: no groceries or market at home, only trip spending (and fixed bills)."""
    for ledger, _ in built:
        for trip in ledger.person.trips:
            away = {trip.start + timedelta(days=i) for i in range(trip.nights + 1)}
            for t in ledger.txs:
                if t.day in away and t.category == "groceries":
                    pytest.fail(f"{ledger.person.key}: groceries at home on {t.day}")


def test_every_trip_is_labelled(built):
    for ledger, _ in built:
        for trip in ledger.person.trips:
            tagged = [t for t in ledger.txs if t.trip == trip.key]
            assert any(t.category == "hotels" for t in tagged)
            assert any(t.category == "eating_out" for t in tagged)


# ---------- Ammar's style rules (D32) ----------


def test_style_rules(built):
    all_txs = [t for ledger, _ in built for t in ledger.txs]
    items = [i for t in all_txs for i in t.items]
    # several shops on one day
    shops_per_day: dict[tuple, set] = {}
    for ledger, _ in built:
        for t in ledger.txs:
            if t.category == "groceries" and t.account != "cash":
                shops_per_day.setdefault((ledger.person.key, t.day), set()).add(t.merchant)
    assert any(len(s) >= 2 for s in shops_per_day.values())
    # market: cash, short note, no items, hidden group
    market = [t for t in all_txs if t.account == "cash" and t.category == "groceries"]
    assert market and all(not t.items and t.note and len(t.note) <= 20 for t in market)
    assert any(t.true_group == "meat" for t in market)
    # receipts: discounts, house brands, mixed baskets
    assert any(i.discount_eur > 0 for i in items)
    assert any(i.name_raw.startswith("AH ") for i in items)
    assert {"household", "personal_care"} & {i.group for i in items}
    assert {"deposit", "bag", "biscuits", "chocolate"} <= {i.item_type for i in items}
    # "why" notes on non-grocery spending
    assert sum(1 for t in all_txs if t.note and t.category != "groceries") > 50


def test_vegetarian_buys_no_meat(built):
    for ledger, _ in built:
        avoid = set(ledger.person.groceries.avoid)
        bought = {i.group for t in ledger.txs for i in t.items}
        assert not avoid & bought


# ---------- the database, seen through the sandbox ----------


def test_every_view_answers(built):
    for _, path in built:
        for view in ALLOWED_VIEWS:
            r = run_query(path, f"SELECT count(*) FROM {view}")
            assert r.ok and r.rows[0][0] > 0, view


def test_hidden_labels_stay_hidden(built):
    _, path = built[0]
    r = run_query(path, "SELECT * FROM v_spending LIMIT 1")
    assert not {"trip", "true_group", "refund_of", "kind"} & set(r.columns)
    r = run_query(path, "SELECT * FROM v_items LIMIT 1")
    assert "true_group" not in r.columns and "group" not in r.columns
    for table in ("_transactions", "_items", "_categories"):
        assert not run_query(path, f"SELECT * FROM {table}").ok


def test_sandbox_totals_match_generator(built):
    for ledger, path in built:
        expected = sum(t.amount for t in ledger.txs if t.kind == "expense")
        r = run_query(path, "SELECT sum(amount_eur) FROM v_spending")
        assert r.rows[0][0] == expected


def test_test_people_see_their_own_names(built):
    for ledger, path in built:
        names = {row[0] for row in run_query(path, "SELECT name FROM v_categories").rows}
        assert names == set(NAME_SETS[ledger.person.names].values())


def test_top_category_rolls_up(built):
    _, path = built[0]
    r = run_query(path, "SELECT DISTINCT top_category FROM v_spending WHERE category = 'Taxi'")
    assert r.rows == [["Transport"]]


def test_trip_tags_visible(built):
    ledger, path = built[0]  # Lena: Valencia
    sql = "SELECT count(*) FROM v_spending WHERE list_contains(tags, 'trip-valencia')"
    r = run_query(path, sql)
    hidden = sum(1 for t in ledger.txs if t.trip == "valencia-2026-05")
    assert r.rows[0][0] == hidden > 3


def test_prices_creep_up(built):
    """The same product costs a bit more at the end of the year than at the start."""
    ledger, _ = built[0]
    milk = [(t.day, i.price_eur / i.quantity) for t in ledger.txs for i in t.items
            if i.name_clean == "semi-skimmed milk 1L" and not i.discount_eur]  # fmt: skip
    early = [p for d, p in milk if d < date(2026, 2, 1)]
    late = [p for d, p in milk if d >= date(2026, 9, 1)]
    assert sum(late) / len(late) > sum(early) / len(early)


# The exact columns of the real Finance Agent views (its migration 002 and SCHEMA_CARD),
# so the same SQL runs in both. If Finance Agent changes, this test says what to update.
FINANCE_AGENT_VIEWS = {
    "v_spending": ["id", "occurred_at", "day", "account_id", "category_id", "category",
                   "parent_category", "top_category", "category_kind", "amount_eur",
                   "merchant", "note", "tags"],
    "v_income": ["id", "occurred_at", "day", "account_id", "category_id", "category",
                 "amount_eur", "merchant", "note", "tags"],
    "v_items": ["id", "transaction_id", "day", "account_id", "category_id", "merchant",
                "name_raw", "name_clean", "item_type", "quantity", "quantity_unit",
                "price_eur", "discount_eur", "price_per_unit"],
    "v_accounts": ["id", "name", "description", "unit", "is_default_expense",
                   "is_default_income", "is_active"],
    "v_categories": ["id", "name", "parent", "kind", "description", "aliases", "is_active"],
}  # fmt: skip


@pytest.mark.parametrize("view", sorted(FINANCE_AGENT_VIEWS))
def test_views_match_finance_agent(built, view):
    _, path = built[0]
    r = run_query(path, f"SELECT * FROM {view} LIMIT 1")
    assert r.columns == FINANCE_AGENT_VIEWS[view]


def test_refunds_negative_in_view(built):
    _, path = built[0]
    r = run_query(path, "SELECT min(amount_eur) FROM v_spending")
    assert r.rows[0][0] < 0
    r = run_query(path, "SELECT count(*) FROM v_spending WHERE category_kind = 'structural'")
    assert r.rows[0][0] >= 13  # at least rent every month


def test_account_names_need_a_join(built):
    _, path = built[0]
    sql = """SELECT a.name, count(*) FROM v_spending s JOIN v_accounts a ON a.id = s.account_id
             GROUP BY 1 ORDER BY 1"""
    r = run_query(path, sql)
    assert [row[0] for row in r.rows] == ["Cash", "Credit card", "Main account"]


def test_day_trip_day_has_only_trip_spending(built):
    """The trip rule in docs/conventions.md: an untagged day trip = everything spent that day."""
    for ledger, _ in built:
        for d in ledger.person.day_trips:
            spent = [t for t in ledger.txs if t.day == d.day and t.kind == "expense"]
            assert spent and all(t.trip == d.key and not t.tags for t in spent)
            assert sum(t.amount for t in spent) == sum(Decimal(str(sp.amount)) for sp in d.spends)
