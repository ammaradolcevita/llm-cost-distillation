"""Persona questions: hand labels (data/human/labels.yaml) -> frozen test cases.

The questions in data/human/questions.csv were written by Claude playing three
different people (source "persona-claude", never called "human" in results). Each
one was labelled by hand with a **spec**: which rows, which period, what to compute.
Code turns a spec into the right answer **twice**: in Python from the generator's
own rows, and as SQL through the sandbox; a test requires both to agree (like D42).

Questions often hold several parts ("how much ... and which month ..."). Our answer
format holds one typed answer, so the first supported part is scored; questions with
no supported part (advice, predictions, vague periods) are counted, not scored.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from distill.answers import make_expected
from distill.data.cases import MONTHS, AskCase, _answer, _sql_date, _sql_text, write_snapshots
from distill.data.human import HUMAN_TODAY, HumanQuestion, load_human_questions
from distill.data.ledger import Ledger, Tx, money
from distill.data.people import EXPENSE_TREE, NAME_SETS
from distill.data.record_cases import RecordCase, _record

REASONS = ("advice", "prediction", "vague_period", "ambiguous", "needs_conversation", "table",
           "not_in_data", "outside_data")  # fmt: skip
ANSWER_TYPE = {"sum": "money", "max": "money", "count": "count", "days": "count",
               "last_day": "date", "any": "text", "changed": "text", "top_merchant": "text",
               "avg_month": "money", "avg_week": "money", "went_up": "text",
               "left_after": "money", "top_month": "text", "per_month": "table"}  # fmt: skip


class Spec(BaseModel):
    """A precise, hand-written translation of (part of) a question."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    of: Literal["spending", "income", "items"]
    what: Literal[
        "sum",
        "count",
        "days",
        "max",
        "last_day",
        "any",
        "changed",
        "top_merchant",
        "avg_month",
        "avg_week",
        "went_up",
        "left_after",
        "top_month",
        "per_month",
    ]
    from_: date | None = Field(None, alias="from")
    to: date | None = None
    merchant: list[str] = []
    category: str | None = None
    top_category: str | None = None
    trip: str | None = None
    account: str | None = None
    item_type: list[str] = []
    not_merchant: list[str] = []
    not_note: list[str] = []
    not_category: str | None = None
    before_from: date | None = None  # went_up: the earlier period to compare with
    before_to: date | None = None
    spend_from: date | None = None  # left_after: spending between two salaries
    spend_to: date | None = None


class NotScored(BaseModel):
    """A part code cannot mark right or wrong (an agent may still answer it well)."""

    model_config = ConfigDict(extra="forbid")

    not_scored: Literal[REASONS]  # type: ignore[valid-type]


class RecordLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["expense", "income", "refund", "transfer"]
    amount_eur: str
    account: str
    category: str | None = None
    merchant: str | None = None
    note: str | None = None
    unscored: list[str] = []


def load_labels(path: Path) -> tuple[dict[str, list[Spec | NotScored]], dict[str, RecordLabel]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    ask = {
        qid: [NotScored(**p) if "not_scored" in p else Spec(**p) for p in parts]
        for qid, parts in raw["ask"].items()
    }
    record = {qid: RecordLabel(**label) for qid, label in raw["record"].items()}
    return ask, record


# ---------- the answer, way 1: Python over the generator's rows ----------


def python_answer(spec: Spec, ledger: Ledger, today: date = HUMAN_TODAY) -> Any:
    if spec.what == "went_up":
        now = python_answer(spec.model_copy(update={"what": "sum"}), ledger, today)
        before = python_answer(
            spec.model_copy(
                update={"what": "sum", "from_": spec.before_from, "to": spec.before_to}
            ),
            ledger,
            today,
        )
        return "yes" if now > before else "no"
    if spec.what == "left_after":
        salary = python_answer(spec.model_copy(update={"what": "sum"}), ledger, today)
        spent = python_answer(Spec(of="spending", what="sum", **{"from": spec.spend_from},
                                   to=spec.spend_to), ledger, today)  # fmt: skip
        return salary - spent
    names = NAME_SETS[ledger.person.names]
    accounts = {role: a.name for role, a in ledger.person.accounts.items()}
    kind = "income" if spec.of == "income" else "expense"
    first, last = spec.from_ or ledger.start, min(spec.to or today, today)
    rows: list[Tx] = []
    for t in ledger.txs:
        if t.kind != kind or not first <= t.day <= last:
            continue
        top = names[EXPENSE_TREE.get(t.category) or t.category] if kind == "expense" else None
        if (spec.merchant and t.merchant not in spec.merchant
                or t.merchant in spec.not_merchant
                or spec.category and names[t.category] != spec.category
                or spec.not_category and names[t.category] == spec.not_category
                or spec.top_category and top != spec.top_category
                or spec.trip and t.trip != spec.trip
                or spec.account and accounts[t.account] != spec.account
                or t.note and t.note in spec.not_note):  # fmt: skip
            continue
        rows.append(t)
    if spec.of == "items":
        prices = [i.price_eur for t in rows for i in t.items if i.item_type in spec.item_type]
        return _python_agg(spec, [], prices)
    if spec.what in ("avg_month", "avg_week"):
        total = sum((t.amount for t in rows), Decimal("0.00"))
        if spec.what == "avg_week":
            return money(total * 7 / ((last - first).days + 1))
        months = (last.year - first.year) * 12 + last.month - first.month + 1
        return money(total / months)
    if spec.what in ("top_month", "per_month"):
        by_month: dict[str, Decimal] = defaultdict(Decimal)
        if spec.what == "per_month":  # every month of the data, nothing spent = 0
            for t in ledger.txs:
                if first <= t.day <= last:
                    by_month[f"{t.day:%Y-%m}"] += 0
        for t in rows:
            key = (
                f"{MONTHS[t.day.month - 1]} {t.day.year}"
                if spec.what == "top_month"
                else f"{t.day:%Y-%m}"
            )
            by_month[key] += t.amount
        if spec.what == "per_month":
            return [[m, by_month[m]] for m in sorted(by_month)]
        ranked = sorted(by_month.items(), key=lambda kv: -kv[1])
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            raise ValueError("a tie: no single top month")
        return ranked[0][0]
    return _python_agg(spec, rows, [t.amount for t in rows])


def _python_agg(spec: Spec, rows: list[Tx], amounts: list[Decimal]) -> Any:
    bought = [t for t in rows if t.amount > 0]
    if spec.what == "sum":
        return sum(amounts, Decimal("0.00"))
    if spec.what == "count":
        return len(bought)
    if spec.what == "days":  # one visit can be several purchases
        return len({t.day for t in bought})
    if spec.what == "max":
        return max(t.amount for t in bought)
    if spec.what == "last_day":
        return max(t.day for t in bought)
    if spec.what == "any":
        return "yes" if bought else "no"
    if spec.what == "changed":
        return "yes" if len({t.amount for t in bought}) > 1 else "no"
    totals: dict[str, Decimal] = defaultdict(Decimal)  # top_merchant
    for t in rows:
        totals[t.merchant] += t.amount
    ranked = sorted(totals.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        raise ValueError("a tie: no single top merchant")
    return ranked[0][0]


# ---------- the answer, way 2: SQL on the views (run through the sandbox) ----------


def sql_for(spec: Spec, ledger: Ledger, today: date = HUMAN_TODAY) -> str:
    if spec.what == "went_up":
        now = sql_for(spec.model_copy(update={"what": "sum"}), ledger, today)
        before = sql_for(
            spec.model_copy(
                update={"what": "sum", "from_": spec.before_from, "to": spec.before_to}
            ),
            ledger,
            today,
        )
        return f"SELECT CASE WHEN ({now}) > ({before}) THEN 'yes' ELSE 'no' END"
    if spec.what == "left_after":
        salary = sql_for(spec.model_copy(update={"what": "sum"}), ledger, today)
        spent = sql_for(Spec(of="spending", what="sum", **{"from": spec.spend_from},
                             to=spec.spend_to), ledger, today)  # fmt: skip
        return f"SELECT ({salary}) - ({spent})"
    view = {"spending": "v_spending", "income": "v_income", "items": "v_items"}[spec.of]
    where = []
    first, last = spec.from_ or ledger.start, min(spec.to or today, today)
    where.append(f"s.day BETWEEN {_sql_date(first)} AND {_sql_date(last)}")
    if spec.merchant:
        where.append(f"s.merchant IN ({', '.join(map(_sql_text, spec.merchant))})")
    if spec.not_merchant:
        where.append(f"s.merchant NOT IN ({', '.join(map(_sql_text, spec.not_merchant))})")
    if spec.category:
        where.append(f"s.category = {_sql_text(spec.category)}")
    if spec.not_category:
        where.append(f"s.category <> {_sql_text(spec.not_category)}")
    if spec.top_category:
        where.append(f"s.top_category = {_sql_text(spec.top_category)}")
    if spec.not_note:
        notes = ", ".join(map(_sql_text, spec.not_note))
        where.append(f"(s.note IS NULL OR s.note NOT IN ({notes}))")
    if spec.item_type:
        where.append(f"s.item_type IN ({', '.join(map(_sql_text, spec.item_type))})")
    if spec.trip:
        trip = next((t for t in ledger.person.trips if t.key == spec.trip), None)
        if trip:  # trips are tagged; a day trip is the only spending of its day
            where.append(f"list_contains(s.tags, {_sql_text('trip-' + trip.place.lower())})")
        else:
            day = next(d for d in ledger.person.day_trips if d.key == spec.trip).day
            where.append(f"s.day = {_sql_date(day)}")
    join = ""
    if spec.account:
        join = " JOIN v_accounts a ON a.id = s.account_id"
        where.append(f"a.name = {_sql_text(spec.account)}")
    amount = "s.price_eur" if spec.of == "items" else "s.amount_eur"
    cond = " AND ".join(where)
    base = f"FROM {view} s{join} WHERE {cond}"
    bought = f"{base} AND {amount} > 0"
    if spec.what in ("avg_month", "avg_week"):
        if spec.what == "avg_week":
            divisor = f"{(last - first).days + 1} / 7"
        else:
            divisor = str((last.year - first.year) * 12 + last.month - first.month + 1)
        # Exact decimal division, then half-up rounding to the cent (as in Python).
        return (f"SELECT round(CAST(coalesce(sum({amount}), 0) AS DECIMAL(18, 6)) "
                f"/ ({divisor}), 2) {base}")  # fmt: skip
    if spec.what == "top_month":
        return (f"SELECT strftime(s.day, '%B %Y') {base} GROUP BY 1 "
                f"ORDER BY sum({amount}) DESC LIMIT 1")  # fmt: skip
    if spec.what == "per_month":  # months from all spending, so empty months show as 0
        span = f"day BETWEEN {_sql_date(first)} AND {_sql_date(last)}"
        return (f"SELECT m.month, coalesce(x.total, 0) FROM "
                f"(SELECT DISTINCT strftime(day, '%Y-%m') AS month FROM v_spending "
                f"WHERE {span}) m LEFT JOIN (SELECT strftime(s.day, '%Y-%m') AS month, "
                f"sum({amount}) AS total {base} GROUP BY 1) x ON x.month = m.month "
                f"ORDER BY m.month")  # fmt: skip
    return {
        "sum": f"SELECT coalesce(sum({amount}), 0) {base}",
        "count": f"SELECT count(*) {bought}",
        "days": f"SELECT count(DISTINCT s.day) {bought}",
        "max": f"SELECT max({amount}) {bought}",
        "last_day": f"SELECT max(s.day) {bought}",
        "any": f"SELECT CASE WHEN count(*) > 0 THEN 'yes' ELSE 'no' END {bought}",
        "changed": f"SELECT CASE WHEN count(DISTINCT {amount}) > 1 THEN 'yes' ELSE 'no' END "
        f"{bought}",
        "top_merchant": f"SELECT s.merchant {base} GROUP BY s.merchant "
        f"ORDER BY sum({amount}) DESC LIMIT 1",
    }[spec.what]


# ---------- building the frozen persona test files ----------


class NotScoredQuestion(BaseModel):
    """A question with no part code can score: counted and reported (an agent may still
    answer it well; code just cannot mark it right or wrong)."""

    id: str
    person: str
    question: str
    reasons: list[str]


def build_persona(
    questions: list[HumanQuestion],
    labels: tuple[dict[str, list[Spec | NotScored]], dict[str, RecordLabel]],
    ledgers: dict[str, Ledger],
) -> tuple[list[AskCase], list[RecordCase], list[NotScoredQuestion]]:
    ask_labels, record_labels = labels
    ask: list[AskCase] = []
    record: list[RecordCase] = []
    skipped: list[NotScoredQuestion] = []
    for q in questions:
        ledger = ledgers[q.person]
        common = {"source": q.source, "author": q.author}
        if q.kind == "record":
            label = record_labels[q.id]
            fields = label.model_dump(exclude={"unscored"})
            answer = _record(date=HUMAN_TODAY, **fields)
            record.append(RecordCase(
                id=f"per-{q.id}", split="test", person=q.person, today=HUMAN_TODAY,
                kind="persona", params=common | {"unscored": ",".join(label.unscored)},
                message=q.text, answer=answer,
                default_account=ledger.person.accounts["main"].name,
            ))  # fmt: skip
            continue
        parts = ask_labels[q.id]
        reasons = [p.not_scored for p in parts if isinstance(p, NotScored)]
        specs = [(n, p) for n, p in enumerate(parts, start=1) if isinstance(p, Spec)]
        if not specs:
            skipped.append(NotScoredQuestion(id=f"per-{q.id}", person=q.person, question=q.text,
                                        reasons=reasons))  # fmt: skip
            continue
        n, spec = specs[0]
        value = python_answer(spec, ledger)
        ask.append(AskCase(
            id=f"per-{q.id}", split="test", person=q.person, today=HUMAN_TODAY,
            qtype=f"persona:{spec.what}",
            params=common | {"parts": str(len(parts)), "scored_part": str(n),
                             "unsupported_parts": ",".join(reasons)},
            question=q.text, answer=_typed(ANSWER_TYPE[spec.what], value),
            sql=sql_for(spec, ledger),
        ))  # fmt: skip
    return ask, record, skipped


def _typed(answer_type: str, value: Any) -> dict[str, Any]:
    if answer_type == "table":  # rows as [label, "amount"], checked by the same normaliser
        make_expected("table", value)
        return {"type": "table", "values": [[label, str(amount)] for label, amount in value]}
    return _answer(answer_type, [value])


def persona_snapshots(ledgers: dict[str, Ledger], out_dir: Path) -> None:
    for ledger in ledgers.values():
        write_snapshots(ledger, [HUMAN_TODAY], out_dir)


def not_scored_jsonl(items: list[NotScoredQuestion]) -> str:
    return "".join(json.dumps(i.model_dump()) + "\n" for i in items)


def load_persona(human_dir: Path) -> tuple[list[HumanQuestion], Any]:
    return load_human_questions(human_dir / "questions.csv"), load_labels(human_dir / "labels.yaml")
