"""RECORD cases: one chat message, one "today", one right reply computed by code.

The idea is the same as for ASK cases: the examiner fills in the form first and only
then writes the message that would produce it. So the right answer is known by
construction, never guessed by a model.

How a case is made:
  1. pick a person and a "today" (the same days and snapshots as the ASK cases);
  2. pick a case kind ("expense said yesterday", "cash from the ATM", "no amount");
  3. take a realistic purchase from that person's own history (a merchant they really
     use, so its category is known) with a fresh amount and a date relative to today;
  4. write the right reply: a full transaction, or "ask the user for X";
  5. write a plain template message ("Paid 12.40 at Bolt yesterday"). In step 7 a
     writer model rephrases it the way people really type; the reply never changes.

"Should ask" cases (about 1 in 6) leave out a fact that cannot be guessed: the
amount, or the euro amount of a payment in a foreign currency. Inventing a number
there is worse than asking, so the right reply is `{"action": "ask", ...}`.
The rules a model gets are in docs/conventions.md ("Recording a transaction").
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from distill.config import DataConfig
from distill.data.cases import MONTHS, pick_todays, save_cases
from distill.data.ledger import Ledger, Tx, generate, money
from distill.data.people import NAME_SETS, PEOPLE
from distill.schemas import AskReply, Missing, RecordReply, Transaction

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SHOPPING = {"clothes", "electronics", "household", "gifts"}  # where refunds happen

# Payments abroad: (merchant, category key, currency, price range in that currency).
# Chains, used only as flavour.
FOREIGN = (
    ("Pret A Manger", "coffee", "GBP", (3, 12)), ("Tesco Express", "groceries", "GBP", (4, 40)),
    ("Wagamama", "eating_out", "GBP", (14, 60)), ("Starbucks", "coffee", "USD", (4, 14)),
    ("Uber", "taxi", "USD", (9, 45)), ("Migros", "groceries", "CHF", (6, 70)),
    ("SBB", "public_transport", "CHF", (5, 80)),
)  # fmt: skip
EUR_PER = {"GBP": Decimal("1.17"), "USD": Decimal("0.92"), "CHF": Decimal("1.06")}


class RecordCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: str  # train / test (from the person)
    person: str
    today: date
    kind: str  # case kind, e.g. "expense_yesterday", "ask_amount"
    params: dict[str, str]  # the details the message was built from
    message: str  # plain template wording
    answer: dict[str, Any]  # a RecordReply or AskReply, as JSON
    default_account: str  # what an omitted account means (the scorer needs it)


# ---------- one person on one "today" ----------


@dataclass
class Context:
    ledger: Ledger
    today: date
    rng: random.Random

    def __post_init__(self) -> None:
        person = self.ledger.person
        self.names = NAME_SETS[person.names]
        self.accounts = {role: a.name for role, a in person.accounts.items()}
        past = [t for t in self.ledger.txs if t.day <= self.today and t.trip is None]
        # Merchants that always had the same category, so the right category is clear.
        cats: dict[str, set[str]] = defaultdict(set)
        for t in self.ledger.txs:
            cats[t.merchant].add(t.category)
        clear = {m for m, c in cats.items() if len(c) == 1}
        self.purchases = [t for t in past if t.kind == "expense" and t.amount > 0
                          and t.merchant in clear]  # fmt: skip
        self.paid_from_main = [t for t in self.purchases if t.account == "main"]
        self.noted = [t for t in self.paid_from_main if t.note]
        self.shopping = [t for t in self.purchases if t.category in SHOPPING]
        self.income = [t for t in past if t.kind == "income" and t.merchant in clear]
        amounts: dict[str, set[Decimal]] = defaultdict(set)
        for t in self.ledger.txs:
            amounts[t.merchant].add(t.amount)
        self.fixed_price = {m for m, a in amounts.items() if len(a) == 1}  # rent, passes

    def pick(self, txs: list[Tx]) -> Tx:
        return self.rng.choice(sorted(txs, key=lambda t: t.id))

    def new_amount(self, tx: Tx) -> Decimal:
        """A fresh amount near a real one (prices move, baskets change); a fixed-price
        bill (rent, a monthly pass) keeps its price."""
        if tx.merchant in self.fixed_price:
            return abs(tx.amount)
        return max(money(tx.amount * Decimal(str(self.rng.uniform(0.8, 1.2)))), Decimal("0.50"))

    def when(self, kind: str | None = None) -> tuple[date, str]:
        """A day relative to today and the words for it (docs/conventions.md)."""
        kind = kind or self.rng.choice(("today", "yesterday", "weekday", "date"))
        if kind == "today":
            return self.today, self.rng.choice(("", "today"))  # no date = today
        if kind == "yesterday":
            return self.today - timedelta(days=1), "yesterday"
        if kind == "weekday":  # 2-6 days back: "on Saturday" can only mean one day
            day = self.today - timedelta(days=self.rng.randint(2, 6))
            return day, f"on {WEEKDAYS[day.weekday()]}"
        day = self.today - timedelta(days=self.rng.randint(7, 40))
        return day, f"on {day.day} {MONTHS[day.month - 1]}"


Built = tuple[str, dict[str, str], dict[str, Any]] | None  # message, params, answer


def _say(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def _record(**fields: Any) -> dict[str, Any]:
    return RecordReply(transaction=Transaction(**fields)).model_dump(mode="json")


def _ask(missing: Missing) -> dict[str, Any]:
    return AskReply(missing=missing).model_dump(mode="json", exclude={"question"})


# ---------- case kinds ----------


def _expense(ctx: Context, when: str) -> Built:
    tx = ctx.pick(ctx.paid_from_main)
    day, words = ctx.when(when)
    amount = ctx.new_amount(tx)
    msg = _say(f"Paid {amount} at {tx.merchant}", words)
    answer = _record(amount_eur=amount, date=day, account=ctx.accounts["main"],
                     category=ctx.names[tx.category], merchant=tx.merchant)  # fmt: skip
    return msg, {"merchant": tx.merchant, "when": when}, answer


def expense_today(ctx: Context) -> Built:
    return _expense(ctx, "today")


def expense_yesterday(ctx: Context) -> Built:
    return _expense(ctx, "yesterday")


def expense_weekday(ctx: Context) -> Built:
    return _expense(ctx, "weekday")


def expense_date(ctx: Context) -> Built:
    return _expense(ctx, "date")


def expense_account(ctx: Context) -> Built:
    """Paid from a named account that is not the default."""
    tx = ctx.pick(ctx.paid_from_main)
    role = ctx.rng.choice(("credit", "cash"))
    day, words = ctx.when()
    amount = ctx.new_amount(tx)
    msg = _say(f"Paid {amount} at {tx.merchant}", words, f"with my {ctx.accounts[role]}")
    answer = _record(amount_eur=amount, date=day, account=ctx.accounts[role],
                     category=ctx.names[tx.category], merchant=tx.merchant)  # fmt: skip
    return msg, {"merchant": tx.merchant, "account": ctx.accounts[role]}, answer


def expense_note(ctx: Context) -> Built:
    """The user says why: that goes into the note."""
    if not ctx.noted:
        return None
    tx = ctx.pick(ctx.noted)
    day, words = ctx.when()
    amount = ctx.new_amount(tx)
    msg = _say(f"Paid {amount} at {tx.merchant}", words, f"- {tx.note}")
    answer = _record(amount_eur=amount, date=day, account=ctx.accounts["main"],
                     category=ctx.names[tx.category], merchant=tx.merchant,
                     note=tx.note)  # fmt: skip
    return msg, {"merchant": tx.merchant, "note": tx.note}, answer


def refund(ctx: Context) -> Built:
    """A real earlier purchase returned in full, to the account it was paid from."""
    day, words = ctx.when()
    bought = [t for t in ctx.shopping if t.day < day]
    if not bought:
        return None
    tx = ctx.pick(bought)
    amount = tx.amount
    account = ctx.accounts[tx.account]
    to = "" if tx.account == "main" else f"to my {account}"
    msg = _say(f"{tx.merchant} refunded {amount}", to, words)
    answer = _record(type="refund", amount_eur=amount, date=day, account=account,
                     category=ctx.names[tx.category], merchant=tx.merchant)  # fmt: skip
    return msg, {"merchant": tx.merchant}, answer


def income(ctx: Context) -> Built:
    if not ctx.income:
        return None
    tx = ctx.pick(ctx.income)
    day, words = ctx.when()
    amount = ctx.new_amount(tx)
    msg = _say(f"Got {amount} from {tx.merchant}", words)
    answer = _record(type="income", amount_eur=amount, date=day, account=ctx.accounts["main"],
                     category=ctx.names[tx.category], merchant=tx.merchant)  # fmt: skip
    return msg, {"merchant": tx.merchant}, answer


def cash_withdrawal(ctx: Context) -> Built:
    """Cash from the ATM: a transfer from the default account to the cash account."""
    day, words = ctx.when()
    amount = Decimal(ctx.rng.choice((20, 40, 50, 100, 150))).quantize(Decimal("0.01"))
    msg = _say(f"Took {amount} out of the ATM", words)
    answer = _record(type="transfer", amount_eur=amount, date=day, account=ctx.accounts["main"],
                     to_account=ctx.accounts["cash"])  # fmt: skip
    return msg, {"amount": str(amount)}, answer


def _foreign(ctx: Context) -> tuple[str, str, str, Decimal, Decimal, date, str]:
    merchant, category, unit, (low, high) = ctx.rng.choice(FOREIGN)
    units = money(ctx.rng.uniform(low, high))
    rate = EUR_PER[unit] * Decimal(str(ctx.rng.uniform(0.98, 1.02)))  # bank's rate + fee
    day, words = ctx.when()
    return merchant, category, unit, units, money(units * rate), day, words


def foreign(ctx: Context) -> Built:
    """Paid in another currency, and the user says what the bank charged in euros."""
    merchant, category, unit, units, eur, day, words = _foreign(ctx)
    msg = _say(f"Paid {units} {unit} at {merchant}", words, f"(my bank charged EUR {eur})")
    answer = _record(
        amount_eur=eur,
        date=day,
        account=ctx.accounts["main"],
        category=ctx.names[category],
        merchant=merchant,
        units=units,
        unit=unit,
    )
    return msg, {"merchant": merchant, "unit": unit}, answer


def ask_amount(ctx: Context) -> Built:
    """No amount at all: it cannot be guessed, so ask."""
    tx = ctx.pick(ctx.paid_from_main)
    _, words = ctx.when()
    return _say(f"Paid {tx.merchant}", words), {"merchant": tx.merchant}, _ask("amount")


def ask_eur_amount(ctx: Context) -> Built:
    """Foreign money without the euro amount: the bank's rate is unknown, so ask."""
    merchant, _, unit, units, _, _, words = _foreign(ctx)
    msg = _say(f"Paid {units} {unit} at {merchant}", words)
    return msg, {"merchant": merchant, "unit": unit}, _ask("eur_amount")


CASE_KINDS: dict[str, Callable[[Context], Built]] = {
    "expense_today": expense_today,
    "expense_yesterday": expense_yesterday,
    "expense_weekday": expense_weekday,
    "expense_date": expense_date,
    "expense_account": expense_account,
    "expense_note": expense_note,
    "refund": refund,
    "income": income,
    "cash_withdrawal": cash_withdrawal,
    "foreign": foreign,
    "ask_amount": ask_amount,
    "ask_eur_amount": ask_eur_amount,
}


# ---------- building many cases ----------


def make_record_cases(
    ledger: Ledger, todays: list[date], per_kind: int, seed: int
) -> list[RecordCase]:
    """`per_kind` cases of every kind for each "today" of one person."""
    person = ledger.person
    cases: list[RecordCase] = []
    for today in todays:
        ctx = Context(ledger, today, random.Random(f"{seed}-{person.key}-{today}-record"))
        for kind, build in CASE_KINDS.items():
            seen: set[str] = set()
            for _ in range(per_kind * 20):
                if len(seen) == per_kind:
                    break
                built = build(ctx)
                if built is None or built[0] in seen:
                    continue  # nothing to build from, or the same message twice
                message, params, answer = built
                seen.add(message)
                cases.append(RecordCase(
                    id=f"rec-{person.key}-{today:%m%d}-{kind}-{len(seen)}", split=person.split,
                    person=person.key, today=today, kind=kind, params=params,
                    message=message, answer=answer, default_account=ctx.accounts["main"],
                ))  # fmt: skip
    return cases


def build_all_record(cfg: DataConfig) -> tuple[list[RecordCase], list[RecordCase]]:
    """All train and test RECORD cases, on the same "today" dates as the ASK cases."""
    train: list[RecordCase] = []
    test: list[RecordCase] = []
    for person in PEOPLE:
        ledger = generate(person, cfg.seed, cfg.start_date, cfg.months)
        is_test = person.split == "test"
        todays = pick_todays(ledger, cfg.seed, cfg.cases.test_todays if is_test
                             else cfg.cases.train_todays)  # fmt: skip
        per_kind = cfg.cases.test_record_per_kind if is_test else cfg.cases.train_record_per_kind
        (test if is_test else train).extend(make_record_cases(ledger, todays, per_kind, cfg.seed))
    return train, test


def load_record_cases(path: Path) -> list[RecordCase]:
    with path.open(encoding="utf-8") as f:
        return [RecordCase.model_validate_json(line) for line in f if line.strip()]


def save_record_cases(train: list[RecordCase], test: list[RecordCase], out_dir: Path) -> None:
    """data/cases/record_{train,test}.jsonl; the test file is frozen like the ASK one."""
    save_cases(train, test, out_dir, prefix="record_")
