"""ASK cases: one question, one "today", one right answer computed by code.

How a case is made:
  1. pick a person and a "today"; the database for that case is a snapshot that ends
     on that day (no future rows, like the real agent);
  2. pick a question type and its details (a period, a category, a merchant);
  3. compute the right answer **in Python** from the generator's own rows, using the
     rules in docs/conventions.md;
  4. store a **reference SQL** too: one correct way to get the answer from the views.

Steps 3 and 4 are two independent calculations. A test runs every reference SQL
through the sandbox and checks it gives the same answer as Python. When two
different methods agree, the right answer can be trusted.

The `question` here is a plain template ("How much did I spend on Groceries last
month?"). In step 7 a writer model rephrases it the way people really ask; the
answer never changes.
"""

from __future__ import annotations

import calendar
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from distill.answers import make_expected
from distill.data.ledger import Ledger, Tx, write_duckdb
from distill.data.people import EXPENSE_TREE, NAME_SETS

MONTHS = list(calendar.month_name)[1:]
FIRST_TODAY = date(2026, 6, 1)  # "today" is picked after this: at least 7 months of history
ZERO_SHARE = 0.1  # keep about 1 in 10 "nothing found" answers (an edge case), skip the rest


class AskCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: str  # train / test (from the person)
    person: str
    today: date
    qtype: str  # question type, e.g. "category_total"
    params: dict[str, str]  # the details the question was built from
    question: str  # plain template wording
    answer: dict[str, Any]  # {"type": "money", "values": ["35.90"]}
    sql: str  # reference SQL: one correct solution (never shown to models)


# ---------- periods, exactly as in docs/conventions.md ----------


def month_range(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def resolve_period(kind: str, today: date, month: int | None = None) -> tuple[date, date, str]:
    """(first day, last day, words) for a period kind; all periods end at most today."""
    if kind == "this_month":
        return today.replace(day=1), today, "this month"
    if kind == "last_month":
        last = today.replace(day=1) - timedelta(days=1)
        return last.replace(day=1), last, "last month"
    if kind == "this_week":
        return today - timedelta(days=today.weekday()), today, "this week"
    if kind == "last_week":
        monday = today - timedelta(days=today.weekday() + 7)
        return monday, monday + timedelta(days=6), "last week"
    if kind == "last_30_days":
        return today - timedelta(days=29), today, "in the last 30 days"
    if kind == "this_year":
        return date(today.year, 1, 1), today, "this year"
    if kind == "named_month":
        assert month is not None
        year = today.year if month <= today.month else today.year - 1  # most recent started
        first, last = month_range(year, month)
        return first, min(last, today), f"in {MONTHS[month - 1]}"
    raise ValueError(f"unknown period: {kind}")


PERIOD_KINDS = ("this_month", "last_month", "this_week", "last_week", "last_30_days",
                "named_month", "this_year")  # fmt: skip


def _sql_date(d: date) -> str:
    return f"DATE '{d.isoformat()}'"


def _between(first: date, last: date) -> str:
    return f"day BETWEEN {_sql_date(first)} AND {_sql_date(last)}"


def _sql_text(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


# ---------- what one person looks like on one "today" ----------


@dataclass
class Context:
    ledger: Ledger
    today: date
    rng: random.Random

    def __post_init__(self) -> None:
        self.txs = [t for t in self.ledger.txs if t.day <= self.today]
        self.spending = [t for t in self.txs if t.kind == "expense"]
        self.income = [t for t in self.txs if t.kind == "income"]
        self.names = NAME_SETS[self.ledger.person.names]

    def period(self) -> tuple[date, date, str, dict[str, str]]:
        kind = self.rng.choice(PERIOD_KINDS)
        month = None
        if kind == "named_month":  # any month that has started, back to the data's start
            month = self.rng.choice([m for m in range(1, 13) if date(
                self.today.year if m <= self.today.month else self.today.year - 1, m, 1
            ) >= self.ledger.start])  # fmt: skip
        first, last, words = resolve_period(kind, self.today, month)
        params = {"period": kind, "from": first.isoformat(), "to": last.isoformat()}
        return first, last, words, params

    def in_period(self, txs: list[Tx], first: date, last: date) -> list[Tx]:
        return [t for t in txs if first <= t.day <= last]

    def category(self, exclude: tuple[str, ...] = ()) -> tuple[str, str, list[Tx]]:
        """A used category (a parent or a leaf): its column, its name, and its spending.
        A parent covers its children (`top_category`, see conventions)."""
        used = {t.category for t in self.spending} | {
            EXPENSE_TREE[t.category] or t.category for t in self.spending
        }
        key = self.rng.choice(sorted(used - set(exclude)))
        if any(parent == key for parent in EXPENSE_TREE.values()):
            hits = [t for t in self.spending if (EXPENSE_TREE[t.category] or t.category) == key]
            return "top_category", self.names[key], hits
        return "category", self.names[key], [t for t in self.spending if t.category == key]

    def recent_merchants(self, days: int = 120) -> list[str]:
        """Merchants with a purchase in the last `days` days (sorted, so seeding is stable)."""
        since = self.today - timedelta(days=days)
        return sorted({t.merchant for t in self.spending if t.day >= since and t.amount > 0})


def _total(txs: list[Tx]) -> Decimal:
    return sum((t.amount for t in txs), Decimal("0.00"))


def _answer(answer_type: str, values: list[Any]) -> dict[str, Any]:
    expected = make_expected(answer_type, values)  # normalised exactly like a model's answer
    return {"type": expected.type, "values": [str(v) for v in expected.values]}


Built = tuple[str, dict[str, str], dict[str, Any], str] | None  # question, params, answer, sql


# ---------- question types ----------


def period_total(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    total = _total(ctx.in_period(ctx.spending, first, last))
    sql = (f"SELECT coalesce(sum(amount_eur), 0) FROM v_spending "
           f"WHERE {_between(first, last)}")  # fmt: skip
    return f"How much did I spend in total {words}?", params, _answer("money", [total]), sql


def category_total(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    column, name, hits = ctx.category()
    total = _total(ctx.in_period(hits, first, last))
    sql = (f"SELECT coalesce(sum(amount_eur), 0) FROM v_spending "
           f"WHERE {column} = {_sql_text(name)} AND {_between(first, last)}")  # fmt: skip
    params |= {"category": name}
    return f"How much did I spend on {name} {words}?", params, _answer("money", [total]), sql


def merchant_total(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    merchant = ctx.rng.choice(ctx.recent_merchants())
    hits = [t for t in ctx.in_period(ctx.spending, first, last) if t.merchant == merchant]
    sql = (f"SELECT coalesce(sum(amount_eur), 0) FROM v_spending WHERE merchant = "
           f"{_sql_text(merchant)} AND {_between(first, last)}")  # fmt: skip
    params |= {"merchant": merchant}
    q = f"How much did I spend at {merchant} {words}?"
    return q, params, _answer("money", [_total(hits)]), sql


def merchant_count(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    merchant = ctx.rng.choice(ctx.recent_merchants())
    hits = [
        t
        for t in ctx.in_period(ctx.spending, first, last)
        if t.merchant == merchant and t.amount > 0
    ]  # refunds are not purchases
    sql = (f"SELECT count(*) FROM v_spending WHERE merchant = {_sql_text(merchant)} "
           f"AND amount_eur > 0 AND {_between(first, last)}")  # fmt: skip
    params |= {"merchant": merchant}
    q = f"How many times did I buy something at {merchant} {words}?"
    return q, params, _answer("count", [len(hits)]), sql


def biggest_purchase(ctx: Context) -> Built:
    """Within one category: across all spending the answer would nearly always be rent."""
    first, last, words, params = ctx.period()
    column, name, hits = ctx.category(exclude=("home", "rent"))
    amounts = sorted((t.amount for t in ctx.in_period(hits, first, last)), reverse=True)
    if not amounts or (len(amounts) > 1 and amounts[0] == amounts[1]):
        return None  # nothing bought, or a tie: no single biggest purchase (rejected)
    sql = (f"SELECT max(amount_eur) FROM v_spending "
           f"WHERE {column} = {_sql_text(name)} AND {_between(first, last)}")  # fmt: skip
    params |= {"category": name}
    q = f"What was my biggest single purchase on {name} {words}?"
    return q, params, _answer("money", [amounts[0]]), sql


def last_purchase(ctx: Context) -> Built:
    merchant = ctx.rng.choice(ctx.recent_merchants())
    day = max(t.day for t in ctx.spending if t.merchant == merchant and t.amount > 0)
    sql = (f"SELECT max(day) FROM v_spending WHERE merchant = {_sql_text(merchant)} "
           f"AND amount_eur > 0")  # fmt: skip
    q = f"When did I last buy something at {merchant}?"
    return q, {"merchant": merchant}, _answer("date", [day]), sql


def income_total(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    total = _total(ctx.in_period(ctx.income, first, last))
    sql = (f"SELECT coalesce(sum(amount_eur), 0) FROM v_income "
           f"WHERE {_between(first, last)}")  # fmt: skip
    return f"How much money came in {words}?", params, _answer("money", [total]), sql


QUESTION_TYPES: dict[str, Callable[[Context], Built]] = {
    "period_total": period_total,
    "category_total": category_total,
    "merchant_total": merchant_total,
    "merchant_count": merchant_count,
    "biggest_purchase": biggest_purchase,
    "last_purchase": last_purchase,
    "income_total": income_total,
}


# ---------- building many cases ----------


def pick_todays(ledger: Ledger, seed: int, k: int) -> list[date]:
    """k different "today" dates for one person, between FIRST_TODAY and the ledger's end."""
    rng = random.Random(f"{seed}-{ledger.person.key}-today")
    days = (ledger.end - FIRST_TODAY).days + 1
    return sorted(FIRST_TODAY + timedelta(days=d) for d in rng.sample(range(days), k))


def snapshot_name(person: str, today: date) -> str:
    return f"{person}_{today.isoformat()}.duckdb"


def write_snapshots(ledger: Ledger, todays: list[date], out_dir: Path) -> list[Path]:
    paths = []
    for today in todays:
        path = out_dir / snapshot_name(ledger.person.key, today)
        write_duckdb(ledger, path, until=today)
        paths.append(path)
    return paths


def make_ask_cases(ledger: Ledger, todays: list[date], per_type: int, seed: int) -> list[AskCase]:
    """`per_type` cases of every question type for each "today" of one person."""
    person = ledger.person
    cases: list[AskCase] = []
    seen: set[str] = set()
    for today in todays:
        rng = random.Random(f"{seed}-{person.key}-{today}-cases")
        ctx = Context(ledger, today, rng)
        for qtype, build in QUESTION_TYPES.items():
            made, tries = 0, 0
            while made < per_type and tries < per_type * 20:
                tries += 1
                built = build(ctx)
                if built is None:
                    continue
                question, params, answer, sql = built
                if answer["values"] in (["0.00"], ["0"]) and rng.random() > ZERO_SHARE:
                    continue  # mostly ask about things that happened
                key = f"{today}|{qtype}|{sorted(params.items())}"
                if key in seen:
                    continue  # the same question twice on the same day
                seen.add(key)
                made += 1
                cases.append(AskCase(
                    id=f"ask-{person.key}-{today:%m%d}-{qtype}-{made}", split=person.split,
                    person=person.key, today=today, qtype=qtype, params=params,
                    question=question, answer=answer, sql=sql,
                ))  # fmt: skip
    return cases
