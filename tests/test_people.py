"""The six personas are consistent settings: every name they use exists, every date
falls inside the ledger period, and the train/test split matches configs/data.yaml."""

from datetime import date

import pytest

from distill.config import load_data_config
from distill.data.catalog import ITEM_GROUPS, PRODUCTS
from distill.data.people import EXPENSE_TREE, INCOME_CATEGORIES, NAME_SETS, PEOPLE, Person

CFG = load_data_config()
START = CFG.start_date
END = date(START.year + (START.month - 1 + CFG.months) // 12,
           (START.month - 1 + CFG.months) % 12 + 1, 1)  # first day AFTER the period  # fmt: skip


def test_split_matches_config():
    assert sum(p.split == "train" for p in PEOPLE) == CFG.train_people
    assert sum(p.split == "test" for p in PEOPLE) == CFG.test_people


def test_keys_unique():
    assert len({p.key for p in PEOPLE}) == len(PEOPLE)


def test_test_people_use_other_names():
    """Test people must not share category or account names with train people."""
    for p in PEOPLE:
        assert p.names == ("A" if p.split == "train" else "B")
    train_accounts = {a.name for p in PEOPLE if p.split == "train" for a in p.accounts.values()}
    test_accounts = {a.name for p in PEOPLE if p.split == "test" for a in p.accounts.values()}
    assert not train_accounts & test_accounts
    a, b = NAME_SETS["A"], NAME_SETS["B"]
    assert a.keys() == b.keys()
    assert not set(a.values()) & set(b.values())


def test_name_sets_cover_every_category():
    for names in NAME_SETS.values():
        assert set(names) == set(EXPENSE_TREE) | set(INCOME_CATEGORIES)


def _expense_categories(p: Person) -> list[str]:
    spends = [sp for d in p.day_trips for sp in d.spends]
    return [x.category for x in (*p.bills, *p.habits, *p.events, *spends)]


@pytest.mark.parametrize("p", PEOPLE, ids=lambda p: p.key)
def test_categories_exist(p: Person):
    for cat in _expense_categories(p):
        assert cat in EXPENSE_TREE
    for cat in [h.category for h in p.income_habits] + [e.category for e in p.income_events]:
        assert cat in INCOME_CATEGORIES


@pytest.mark.parametrize("p", PEOPLE, ids=lambda p: p.key)
def test_dates_inside_period(p: Person):
    days = [e.day for e in (*p.events, *p.income_events, *p.day_trips)]
    days += [t.start for t in p.trips]
    for d in days:
        assert START <= d < END, f"{p.key}: {d} outside the ledger period"


@pytest.mark.parametrize("p", PEOPLE, ids=lambda p: p.key)
def test_item_groups_are_real(p: Person):
    for t in p.groceries.avoid:
        assert t in ITEM_GROUPS
    if p.market:
        for buy in p.market.buys:
            assert buy.group is None or buy.group in ITEM_GROUPS


def test_everyone_has_income_and_rent():
    for p in PEOPLE:
        assert p.salary or p.income_habits, p.key
        assert any(b.category == "rent" for b in p.bills), p.key


def test_catalog_prices_sane():
    for prod in PRODUCTS:
        lo, hi = prod.price
        assert 0 < lo <= hi < 50, prod.clean


def test_everyone_has_a_day_trip():
    for p in PEOPLE:
        assert p.day_trips, p.key
        for d in p.day_trips:
            assert len(d.spends) >= 3 and any(sp.note for sp in d.spends)
