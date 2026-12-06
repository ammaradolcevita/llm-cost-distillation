"""Human test questions: the brief for the writers, and the file their questions go into.

Real people (Ammar + 2-3 friends) write questions the way they would really ask.
They can't see the database, so they get a **brief**: who Marta and Tom are, their
accounts, bills, usual shops, trips and one-off purchases. The brief is generated
from the ledgers themselves, so every fact in it is true in the data.

No totals are given on purpose: the writers should ask, not copy numbers.

Every question is answered "as of" one fixed day (`HUMAN_TODAY`, the last day of the
data). Later, each question is matched by hand to a question type and its details;
code then computes the right answer, as for every other case.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from distill.data.ledger import Ledger
from distill.data.people import NAME_SETS, Person

HUMAN_TODAY = date(2026, 11, 30)  # a Monday, the last day of the ledgers
USUAL_PER_CATEGORY = 3
COLUMNS = ("id", "author", "source", "person", "kind", "text")


def _day(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def person_brief(ledger: Ledger, today: date = HUMAN_TODAY) -> str:
    """One person's section: only facts from their own ledger and settings."""
    p: Person = ledger.person
    names = NAME_SETS[p.names]
    txs = [t for t in ledger.txs if t.day <= today]
    lines = [f"## {p.name}, {p.city}", ""]

    if p.salary:
        lines.append(f"**Money in:** a salary from {p.salary.source}, around the "
                     f"{_ordinal(p.salary.day)} of each month.")  # fmt: skip
    else:
        clients = sorted({t.merchant for t in txs if t.kind == "income"
                          and t.category == "freelance"})  # fmt: skip
        lines.append(f"**Money in:** freelance work, paid by clients at irregular times "
                     f"({', '.join(clients)}).")  # fmt: skip
    lines += ["", "**Accounts:**"]
    for role, account in p.accounts.items():
        default = " (the default for everyday spending)" if role == "main" else ""
        lines.append(f"- {account.name}{default}: {account.description}")

    lines += ["", "**Fixed monthly bills:**", "", "| Paid to | Category | About | When |",
              "|---|---|---|---|"]  # fmt: skip
    for bill in p.bills:
        lines.append(f"| {bill.merchant} | {names[bill.category]} | €{round(bill.amount)} | "
                     f"the {_ordinal(bill.day)} |")  # fmt: skip

    usual: dict[str, Counter] = defaultdict(Counter)
    bill_merchants = {b.merchant for b in p.bills}
    for t in txs:
        if t.kind == "expense" and t.trip is None and t.merchant not in bill_merchants:
            usual[t.category][t.merchant] += 1
    lines += ["", "**Where the everyday money goes** (most frequent first):"]
    for category in sorted(usual, key=lambda c: -sum(usual[c].values())):
        top = [m for m, _ in usual[category].most_common(USUAL_PER_CATEGORY)]
        lines.append(f"- {names[category]}: {', '.join(top)}")
    if p.market:
        weekday = _day_name(p.market.weekday)
        lines.append(f"- A weekly street market, {p.market.name}, on {weekday}s, paid in cash "
                     f"with a short note (e.g. \"{p.market.buys[0].note}\").")  # fmt: skip
    lines.append("- Supermarket receipts are often saved line by line (milk, cheese, "
                 "chocolate...), so questions about kinds of products work too.")  # fmt: skip

    trips = [t for t in p.trips if t.start <= today]
    day_trips = [d for d in p.day_trips if d.day <= today]
    if trips or day_trips:
        lines += ["", "**Trips:**"]
        for t in trips:
            lines.append(f"- {t.place}: {t.nights} nights from {_day(t.start)} "
                         f"(travel, hotel, food there; tagged in the app)")  # fmt: skip
        for d in day_trips:
            lines.append(f"- A day out in {d.place} on {_day(d.day)}")

    events = [e for e in p.events if e.day <= today]
    if events:
        lines += ["", "**Some one-off purchases** (with the note they wrote):"]
        for e in sorted(events, key=lambda e: e.day):
            note = f' "{e.note}"' if e.note else ""
            lines.append(f"- {_day(e.day)}: {e.merchant}{note}")
    lines += ["", f"**Categories in {p.name}'s app:** "
              + ", ".join(sorted({names[t.category] for t in txs}))]  # fmt: skip
    return "\n".join(lines)


def _day_name(weekday: int) -> str:
    return ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[weekday]


INTRO = f"""\
# Help me test an AI money assistant: write questions

Thank you for helping! I am testing whether a small AI model can answer questions about
someone's spending as well as a big, expensive one (Claude). I need questions written by
**real people, the way you would really ask**, not by me or by an AI.

**The setup.** Two people use a personal expense-tracking app. They are made up (fake
people, fake data), but their bank history is realistic: 13 months of bills, groceries,
coffee, taxis, trips. Below is what you need to know about them. Imagine **today is
{HUMAN_TODAY:%A} {_day(HUMAN_TODAY)}** and you are Marta or Tom, asking the app's assistant.

## What to write

- **10-20 questions** about their money, split between Marta and Tom. Anything you would
  want to know: totals, a shop, a category, a trip, "when did I last...", "why did I...",
  comparisons, the biggest thing, how often...
- **Write the way you would type it** on your phone: short, sloppy, with typos, in any
  style. You don't need to know the answer, and the answer may be €0.
- **Optional:** 3-5 messages that *log* a new purchase, as if telling the app
  ("coffee 3,20 at Cafe Gracinha", "uber home last night 18 eur").
- Please don't use anything about your own real life or money.

## How to send them

A simple numbered list, saying who is asking. For example:

```
Marta: how much did i spend on cafes last month
Tom: when was the last time I went to Paradiso?
Tom (log): albert heijn 23,40 yesterday
```

Your questions may be published (anonymously, as "writer A/B/C") in my open-source
project. If you'd rather not, just tell me.
"""


def make_brief(ledgers: list[Ledger], today: date = HUMAN_TODAY) -> str:
    sections = [person_brief(ledger, today) for ledger in ledgers]
    return INTRO + "\n" + "\n\n".join(sections) + "\n"


# ---------- the questions file: data/human/questions.csv ----------


class HumanQuestion(BaseModel):
    """One question as a human wrote it (never edited afterwards)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^h\d{3}$")  # h001, h002...
    author: str = Field(pattern=r"^[A-Z]$")  # anonymous: A, B, C...
    source: Literal["human", "persona-claude"]  # who really wrote it (never blurred)
    person: Literal["marta", "tom"]
    kind: Literal["ask", "record"]
    text: str = Field(min_length=1)


class HumanFileError(ValueError):
    """The questions file has a problem (named with its line number)."""


def load_human_questions(path: Path) -> list[HumanQuestion]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise HumanFileError(f"columns must be {','.join(COLUMNS)}")
        out, seen = [], set()
        for line, row in enumerate(reader, start=2):
            try:
                q = HumanQuestion(**{k: (v or "").strip() for k, v in row.items()})
            except ValueError as e:
                raise HumanFileError(f"line {line}: {e}") from None
            if q.id in seen:
                raise HumanFileError(f"line {line}: id {q.id} is used twice")
            seen.add(q.id)
            out.append(q)
    return out
