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
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from distill.answers import make_expected
from distill.config import DataConfig
from distill.data.catalog import ITEM_GROUPS, PRODUCTS
from distill.data.ledger import Ledger, Tx, generate, money, write_duckdb
from distill.data.people import EXPENSE_TREE, NAME_SETS, PEOPLE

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
    held_out: bool = False  # a question type that never appears in training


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
    if kind in ("last_3_months", "last_6_months"):
        n = int(kind.split("_")[1])
        last = today.replace(day=1) - timedelta(days=1)  # end of last month
        first = last.replace(day=1)
        for _ in range(n - 1):
            first = (first - timedelta(days=1)).replace(day=1)
        return first, last, f"over the last {n} months"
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


def top_category(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for t in ctx.in_period(ctx.spending, first, last):
        if t.category != "rent":
            totals[ctx.names[t.category]] += t.amount
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ranked or ranked[0][1] <= 0 or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return None  # nothing spent, or a tie
    rent = ctx.names["rent"]
    sql = (f"SELECT category FROM v_spending WHERE category <> {_sql_text(rent)} "
           f"AND {_between(first, last)} "
           f"GROUP BY category ORDER BY sum(amount_eur) DESC LIMIT 1")  # fmt: skip
    q = f"Apart from rent, which category did I spend the most on {words}?"
    return q, params, _answer("text", [ranked[0][0]]), sql


def monthly_average(ctx: Context) -> Built:
    """Held out of training."""
    kind = ctx.rng.choice(("last_3_months", "last_6_months"))
    first, last, words = resolve_period(kind, ctx.today)
    n = 3 if kind == "last_3_months" else 6
    column, name, hits = ctx.category()
    exact = _total(ctx.in_period(hits, first, last)) / n
    if (exact * 1000) % 10 == 5:
        # Exactly half a cent (76.485): DuckDB divides decimals as floating point and may
        # round it down, while Postgres (the real agent) rounds it up. Not the model's
        # fault, so such cases are skipped.
        return None
    average = money(exact)
    sql = (f"SELECT round(coalesce(sum(amount_eur), 0) / {n}, 2) FROM v_spending "
           f"WHERE {column} = {_sql_text(name)} AND {_between(first, last)}")  # fmt: skip
    params = {"period": kind, "from": first.isoformat(), "to": last.isoformat(), "category": name}
    q = f"On average, how much did I spend per month on {name} {words}?"
    return q, params, _answer("money", [average]), sql


def comparison(ctx: Context) -> Built:
    """Held out of training. Two whole months before this month (at most 12 back)."""
    months = []
    first = ctx.today.replace(day=1)
    for _ in range(12):
        first = (first - timedelta(days=1)).replace(day=1)
        if first < ctx.ledger.start:
            break
        months.append(first)
    a, b = sorted(ctx.rng.sample(months, 2))
    column, name, hits = ctx.category()
    ranges = [month_range(m.year, m.month) for m in (a, b)]
    ta, tb = (_total(ctx.in_period(hits, f, last)) for f, last in ranges)
    if ta == tb:
        return None  # a tie (also: nothing in either month)
    na, nb = MONTHS[a.month - 1], MONTHS[b.month - 1]
    part = "SELECT coalesce(sum(amount_eur), 0) AS s FROM v_spending WHERE {} = {} AND {}"
    sql = (f"WITH a AS ({part.format(column, _sql_text(name), _between(*ranges[0]))}), "
           f"b AS ({part.format(column, _sql_text(name), _between(*ranges[1]))}) "
           f"SELECT CASE WHEN a.s > b.s THEN {_sql_text(na)} "
           f"ELSE {_sql_text(nb)} END FROM a, b")  # fmt: skip
    params = {"category": name, "month_a": a.isoformat(), "month_b": b.isoformat()}
    q = f"Did I spend more on {name} in {na} or in {nb}?"
    return q, params, _answer("text", [na if ta > tb else nb]), sql


def account_total(ctx: Context) -> Built:
    first, last, words, params = ctx.period()
    accounts = ctx.ledger.person.accounts
    role = ctx.rng.choice(sorted(accounts))
    name = accounts[role].name
    hits = [t for t in ctx.in_period(ctx.spending, first, last) if t.account == role]
    sql = (f"SELECT coalesce(sum(s.amount_eur), 0) FROM v_spending s "
           f"JOIN v_accounts a ON a.id = s.account_id "
           f"WHERE a.name = {_sql_text(name)} AND s.{_between(first, last)}")  # fmt: skip
    params |= {"account": name}
    q = f"How much did I pay from my {name} {words}?"
    return q, params, _answer("money", [_total(hits)]), sql


def trip_total(ctx: Context) -> Built:
    done = [t for t in ctx.ledger.person.trips if t.start + timedelta(days=t.nights) <= ctx.today]
    if not done:
        return None
    trip = ctx.rng.choice(done)
    total = _total([t for t in ctx.spending if t.trip == trip.key])
    tag = f"trip-{trip.place.lower()}"
    sql = f"SELECT sum(amount_eur) FROM v_spending WHERE list_contains(tags, {_sql_text(tag)})"
    q = f"How much did my trip to {trip.place} cost in total?"
    return q, {"trip": trip.key}, _answer("money", [total]), sql


def day_trip_total(ctx: Context) -> Built:
    done = [d for d in ctx.ledger.person.day_trips if d.day <= ctx.today]
    if not done:
        return None
    trip = ctx.rng.choice(done)
    total = _total([t for t in ctx.spending if t.trip == trip.key])
    sql = f"SELECT sum(amount_eur) FROM v_spending WHERE day = {_sql_date(trip.day)}"
    q = f"How much did I spend on my day out in {trip.place}?"
    return q, {"trip": trip.key}, _answer("money", [total]), sql


GROUP_WORDS = {"fruit_veg": "fruit and vegetables", "personal_care": "personal care"}


def item_group_total(ctx: Context) -> Built:
    """Receipt lines of a hidden group + no-receipt market buys whose note is that group."""
    first, last, words, params = ctx.period()
    group = ctx.rng.choice(ITEM_GROUPS)
    period = ctx.in_period(ctx.spending, first, last)
    total = sum((i.price_eur for t in period for i in t.items if i.group == group), Decimal(0))
    total += _total([t for t in period if t.true_group == group])
    types = ", ".join(_sql_text(x) for x in sorted({p.item_type for p in PRODUCTS
                                                     if p.group == group}))  # fmt: skip
    sql = (f"SELECT (SELECT coalesce(sum(price_eur), 0) FROM v_items "
           f"WHERE item_type IN ({types}) AND {_between(first, last)})")  # fmt: skip
    market = ctx.ledger.person.market
    notes = sorted({b.note for b in market.buys if b.group == group}) if market else []
    if notes:
        sql += (f" + (SELECT coalesce(sum(amount_eur), 0) FROM v_spending "
                f"WHERE merchant = {_sql_text(market.name)} "
                f"AND note IN ({', '.join(map(_sql_text, notes))}) "
                f"AND {_between(first, last)})")  # fmt: skip
    group_words = GROUP_WORDS.get(group, group)
    params |= {"group": group_words}
    q = f"How much did I spend on {group_words} {words}?"
    return q, params, _answer("money", [total]), sql


def _unique_note(ctx: Context) -> Tx | None:
    """A purchase (not groceries, not a refund) whose note appears only once so far."""
    counts = Counter(t.note for t in ctx.spending if t.note)
    options = [t for t in ctx.spending if t.note and counts[t.note] == 1 and t.amount > 0
               and t.category != "groceries"]  # fmt: skip
    return ctx.rng.choice(options) if options else None


def note_date(ctx: Context) -> Built:
    tx = _unique_note(ctx)
    if tx is None:
        return None
    sql = f"SELECT day FROM v_spending WHERE note = {_sql_text(tx.note)}"
    q = f'When did I pay for "{tx.note}"?'
    return q, {"note": tx.note}, _answer("date", [tx.day]), sql


def note_merchant(ctx: Context) -> Built:
    tx = _unique_note(ctx)
    if tx is None:
        return None
    sql = f"SELECT merchant FROM v_spending WHERE note = {_sql_text(tx.note)}"
    q = f'Where did I pay for "{tx.note}"?'
    return q, {"note": tx.note}, _answer("text", [tx.merchant]), sql


QUESTION_TYPES: dict[str, Callable[[Context], Built]] = {
    "period_total": period_total,
    "category_total": category_total,
    "merchant_total": merchant_total,
    "merchant_count": merchant_count,
    "biggest_purchase": biggest_purchase,
    "last_purchase": last_purchase,
    "income_total": income_total,
    "top_category": top_category,
    "monthly_average": monthly_average,
    "comparison": comparison,
    "account_total": account_total,
    "trip_total": trip_total,
    "day_trip_total": day_trip_total,
    "item_group_total": item_group_total,
    "note_date": note_date,
    "note_merchant": note_merchant,
}
# Never in training, only in the test set: did the model learn the skill, or the pattern?
HELD_OUT = frozenset({"monthly_average", "comparison"})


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


def make_ask_cases(
    ledger: Ledger,
    todays: list[date],
    per_type: int,
    seed: int,
    types: Iterable[str] | None = None,
) -> list[AskCase]:
    """`per_type` cases of each question type (default: all) for each "today" of one person."""
    person = ledger.person
    cases: list[AskCase] = []
    seen: set[str] = set()
    for today in todays:
        rng = random.Random(f"{seed}-{person.key}-{today}-cases")
        ctx = Context(ledger, today, rng)
        for qtype in types or QUESTION_TYPES:
            build = QUESTION_TYPES[qtype]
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
                    question=question, answer=answer, sql=sql, held_out=qtype in HELD_OUT,
                ))  # fmt: skip
    return cases


# ---------- the files: data/cases/{train,test}.jsonl ----------


class FrozenTestSetError(RuntimeError):
    """The committed test set would change. It is frozen: never edited after creation."""


def build_all(cfg: DataConfig, snapshot_dir: Path) -> tuple[list[AskCase], list[AskCase]]:
    """All train and test cases (and their snapshots). Train people never get held-out types."""
    train: list[AskCase] = []
    test: list[AskCase] = []
    for person in PEOPLE:
        ledger = generate(person, cfg.seed, cfg.start_date, cfg.months)
        is_test = person.split == "test"
        k = cfg.cases.test_todays if is_test else cfg.cases.train_todays
        per_type = cfg.cases.test_per_type if is_test else cfg.cases.train_per_type
        todays = pick_todays(ledger, cfg.seed, k)
        write_snapshots(ledger, todays, snapshot_dir)
        types = (
            list(QUESTION_TYPES) if is_test else [t for t in QUESTION_TYPES if t not in HELD_OUT]
        )
        (test if is_test else train).extend(
            make_ask_cases(ledger, todays, per_type, cfg.seed, types)
        )
    return train, test


def to_jsonl(cases: Sequence[BaseModel]) -> str:
    return "".join(c.model_dump_json() + "\n" for c in cases)


def load_cases(path: Path) -> list[AskCase]:
    with path.open(encoding="utf-8") as f:
        return [AskCase.model_validate_json(line) for line in f if line.strip()]


def save_frozen(path: Path, text: str) -> None:
    """Write a frozen file: if it exists, it must stay identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FrozenTestSetError(
            f"{path.name} is frozen and the new one would differ. The generator or the "
            "data changed. Find out why; only delete the file on purpose (visible in git)."
        )
    path.write_text(text, encoding="utf-8")


def save_cases(
    train: Sequence[BaseModel], test: Sequence[BaseModel], out_dir: Path, prefix: str = ""
) -> None:
    """Write `<prefix>train.jsonl` and `<prefix>test.jsonl` (ASK: no prefix; RECORD:
    "record_"). The test file is frozen: if it exists, it must stay identical."""
    save_frozen(out_dir / f"{prefix}test.jsonl", to_jsonl(test))
    (out_dir / f"{prefix}train.jsonl").write_text(to_jsonl(train), encoding="utf-8")
