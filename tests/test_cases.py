"""ASK cases: periods follow the conventions page, and every right answer is computed
twice (Python from the generator's rows, reference SQL through the sandbox) and agrees."""

from datetime import date
from pathlib import Path

import pytest

from distill.answers import is_correct, make_expected
from distill.config import load_data_config
from distill.data.cases import (
    QUESTION_TYPES,
    AskCase,
    make_ask_cases,
    pick_todays,
    resolve_period,
    snapshot_name,
    write_snapshots,
)
from distill.data.ledger import generate
from distill.data.people import PEOPLE
from distill.sandbox import run_query

CFG = load_data_config()


# ---------- periods (docs/conventions.md) ----------

TODAY = date(2026, 3, 18)  # a Wednesday


@pytest.mark.parametrize(
    ("kind", "month", "first", "last"),
    [
        ("this_month", None, date(2026, 3, 1), date(2026, 3, 18)),
        ("last_month", None, date(2026, 2, 1), date(2026, 2, 28)),
        ("this_week", None, date(2026, 3, 16), date(2026, 3, 18)),
        ("last_week", None, date(2026, 3, 9), date(2026, 3, 15)),
        ("last_30_days", None, date(2026, 2, 17), date(2026, 3, 18)),
        ("this_year", None, date(2026, 1, 1), date(2026, 3, 18)),
        ("named_month", 3, date(2026, 3, 1), date(2026, 3, 18)),  # this month: up to today
        ("named_month", 1, date(2026, 1, 1), date(2026, 1, 31)),
        ("named_month", 11, date(2025, 11, 1), date(2025, 11, 30)),  # not started: last year
    ],
)
def test_periods(kind, month, first, last):
    got_first, got_last, _ = resolve_period(kind, TODAY, month)
    assert (got_first, got_last) == (first, last)


def test_last_month_in_january():
    assert resolve_period("last_month", date(2026, 1, 5))[:2] == (
        date(2025, 12, 1),
        date(2025, 12, 31),
    )


# ---------- the cases ----------


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[list[AskCase], Path]:
    out = tmp_path_factory.mktemp("snapshots")
    cases: list[AskCase] = []
    for person in PEOPLE:
        ledger = generate(person, CFG.seed, CFG.start_date, CFG.months)
        todays = pick_todays(ledger, CFG.seed, 2)
        write_snapshots(ledger, todays, out)
        cases += make_ask_cases(ledger, todays, per_type=3, seed=CFG.seed)
    return cases, out


def test_python_and_sql_agree(built):
    """The core guarantee: two independent calculations give the same right answer."""
    cases, out = built
    for case in cases:
        r = run_query(out / snapshot_name(case.person, case.today), case.sql)
        assert r.ok, f"{case.id}: {r.error}"
        expected = make_expected(case.answer["type"], case.answer["values"])
        from_sql = make_expected(case.answer["type"], r.rows[0])
        assert is_correct(expected, from_sql), f"{case.id}: {case.answer} vs SQL {r.rows}"


def test_every_type_appears(built):
    """Trip questions need a trip that already happened before "today"; all others always."""
    cases, _ = built
    assert {c.qtype for c in cases} == set(QUESTION_TYPES)
    always = set(QUESTION_TYPES) - {"trip_total", "day_trip_total"}
    for person in PEOPLE:
        assert always <= {c.qtype for c in cases if c.person == person.key}, person.key


def test_ids_unique_and_split_from_person(built):
    cases, _ = built
    assert len({c.id for c in cases}) == len(cases)
    split = {p.key: p.split for p in PEOPLE}
    assert all(c.split == split[c.person] for c in cases)


def test_few_zero_answers(built):
    cases, _ = built
    zeros = sum(c.answer["values"] in (["0.00"], ["0"]) for c in cases)
    assert 0 < zeros <= 0.15 * len(cases)


def test_same_seed_same_cases():
    ledger = generate(PEOPLE[0], CFG.seed, CFG.start_date, CFG.months)
    todays = pick_todays(ledger, CFG.seed, 2)
    assert make_ask_cases(ledger, todays, 2, CFG.seed) == make_ask_cases(
        ledger, todays, 2, CFG.seed
    )


def test_snapshot_has_no_future(built):
    cases, out = built
    case = cases[0]
    r = run_query(out / snapshot_name(case.person, case.today), "SELECT max(day) FROM v_spending")
    assert r.rows[0][0] <= case.today


def test_test_people_use_their_own_names(built):
    cases, _ = built
    marta = [c for c in cases if c.person == "marta" and c.qtype == "category_total"]
    names = {c.params["category"] for c in marta}
    assert "Groceries" not in names and "Food" not in names
