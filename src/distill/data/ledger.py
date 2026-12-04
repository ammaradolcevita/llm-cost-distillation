"""Turn a persona (people.py) into a year of transactions, then into a DuckDB file.

How it works, in one sentence: shared rules + one person's settings + seeded dice.
The rules say *how* things happen (rent on the bill day, 2-4 grocery visits a week,
no groceries at home while travelling); the settings say *how much* and *where*;
`random.Random(seed-person)` rolls the dice, so the same seed gives the same ledger
on every machine.

Every row also stores **hidden labels** that no model ever sees (they live in `_`
tables, and the sandbox only allows the `v_*` views):

    trip        "valencia-2026-05"  -> which transactions belong to that trip
    true_group  "meat"              -> what a market purchase with note "ribeye steak" was
    refund_of   id                  -> which purchase a refund belongs to

Later, the case generator uses these labels to compute right answers by code.
"""

from __future__ import annotations

import calendar
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb

from distill.data.catalog import PRODUCTS, Product
from distill.data.people import (
    EXPENSE_TREE,
    INCOME_CATEGORIES,
    NAME_SETS,
    PEOPLE,
    Habit,
    Person,
)

CENT = Decimal("0.01")
GRAM = Decimal("0.001")
WINTER_MONTHS = {11, 12, 1, 2, 3}
SUMMER_MONTHS = {6, 7, 8}
# House-brand prefixes some tills print in front of product names.
HOUSE_BRANDS = {"Albert Heijn": "AH", "Jumbo": "JUMBO", "Lidl": "LIDL", "REWE": "REWE BIO",
                "Mercadona": "HACENDADO", "Delhaize": "DELH", "Pingo Doce": "PD",
                "Continente": "CONT", "Colruyt": "BONI", "Edeka": "GUT&GUENSTIG"}  # fmt: skip


def money(x: float | Decimal) -> Decimal:
    """Euros rounded to the cent, half up (the rule in docs/conventions.md)."""
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass
class Item:
    name_raw: str
    name_clean: str
    item_type: str
    quantity: Decimal
    quantity_unit: str  # "pcs" or "kg"
    price_eur: Decimal  # what was paid for this line, after discount
    discount_eur: Decimal
    price_per_unit: Decimal  # shelf price per piece or per kg


@dataclass
class Tx:
    day: date
    kind: str  # "expense" or "income"
    amount: Decimal  # expense: positive; refund: negative (as in Finance Agent)
    merchant: str
    category: str  # category key from people.py, e.g. "eating_out"
    account: str  # account role: main / credit / cash
    note: str | None = None
    items: list[Item] = field(default_factory=list)
    # hidden labels (never visible to models)
    trip: str | None = None
    true_group: str | None = None
    refund_of: Tx | None = None
    id: int = 0  # set after sorting by date


@dataclass
class Ledger:
    person: Person
    start: date
    end: date  # last day, inclusive
    txs: list[Tx]


# ---------- dates ----------


def period(start: date, months: int) -> tuple[date, date]:
    """First and last day (inclusive) of `months` calendar months from `start`."""
    y, m = divmod(start.month - 1 + months, 12)
    return start, date(start.year + y, m + 1, 1) - timedelta(days=1)


def month_starts(start: date, end: date) -> list[date]:
    out, d = [], start.replace(day=1)
    while d <= end:
        out.append(d)
        d = (d + timedelta(days=32)).replace(day=1)
    return out


def days_in(month: date) -> int:
    return calendar.monthrange(month.year, month.month)[1]


def payday(month: date, day: int) -> date:
    """The given day of the month, or the Friday before it when it falls on a weekend."""
    d = month.replace(day=min(day, days_in(month)))
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


# ---------- the generator ----------


class _Gen:
    def __init__(self, person: Person, seed: int, start: date, end: date):
        self.p = person
        self.rng = random.Random(f"{seed}-{person.key}")  # string seed: stable everywhere
        self.start, self.end = start, end
        self.txs: list[Tx] = []
        self.away = self._away_days()  # days on a trip: no groceries or local habits

    def add(self, tx: Tx) -> Tx | None:
        if self.start <= tx.day <= self.end:
            self.txs.append(tx)
            return tx
        return None

    def pick_amount(self, lo: float, hi: float) -> Decimal:
        return money(self.rng.uniform(lo, hi))

    def maybe_note(self, notes: tuple[str, ...], chance: float) -> str | None:
        return self.rng.choice(notes) if notes and self.rng.random() < chance else None

    def _away_days(self) -> set[date]:
        return {t.start + timedelta(days=i) for t in self.p.trips for i in range(t.nights + 1)}

    # --- fixed things ---

    def salary(self) -> None:
        s = self.p.salary
        if not s:
            return
        for month in month_starts(self.start, self.end):
            self.add(Tx(payday(month, s.day), "income", money(s.amount), s.source, "salary",
                        "main"))  # fmt: skip
            if month.month == s.holiday_allowance_month:
                self.add(Tx(payday(month, s.day), "income", money(s.amount * 0.9), s.source,
                            "salary", "main", note="holiday allowance"))  # fmt: skip

    def bills(self) -> None:
        for month in month_starts(self.start, self.end):
            for b in self.p.bills:
                factor = 1 + self.rng.uniform(-b.vary, b.vary)
                if month.month in WINTER_MONTHS:
                    factor += b.winter_extra
                day = month.replace(day=min(b.day, days_in(month)))
                self.add(Tx(day, "expense", money(b.amount * factor), b.merchant, b.category,
                            b.account, note=b.note))  # fmt: skip

    # --- random habits ---

    def habits(self, habits: tuple[Habit, ...], kind: str) -> None:
        for month in month_starts(self.start, self.end):
            for h in habits:
                factor = h.summer if month.month in SUMMER_MONTHS else 1.0
                factor *= h.december if month.month == 12 else 1.0
                n = round(self.rng.randint(*h.per_month) * factor)
                for _ in range(n):
                    day = month.replace(day=self.rng.randint(1, days_in(month)))
                    if day in self.away:
                        continue
                    tx = self.add(Tx(day, kind, self.pick_amount(*h.amount),
                                     self.rng.choice(h.merchants), h.category, h.account,
                                     note=self.maybe_note(h.notes, h.note_chance)))  # fmt: skip
                    if tx and self.rng.random() < h.refund_chance:
                        self.refund(tx, tx.amount, after=(5, 20))

    def refund(self, tx: Tx, amount: Decimal, after: tuple[int, int]) -> None:
        day = tx.day + timedelta(days=self.rng.randint(*after))
        self.add(Tx(day, "expense", -money(amount), tx.merchant, tx.category, tx.account,
                    note=f"refund: returned to {tx.merchant}", refund_of=tx))  # fmt: skip

    # --- groceries with receipt items ---

    def groceries(self) -> None:
        g = self.p.groceries
        monday = self.start - timedelta(days=self.start.weekday())
        while monday <= self.end:
            visits = self.rng.randint(*g.visits_per_week)
            for offset in sorted(self.rng.sample(range(7), min(visits, 7))):
                day = monday + timedelta(days=offset)
                if day in self.away:
                    continue
                favourite = g.shops[0] if self.rng.random() < 0.6 else self.rng.choice(g.shops)
                shops = [favourite]
                if self.rng.random() < g.multi_shop_chance:  # 2-3 shops on one day
                    others = [s for s in g.shops if s != favourite]
                    shops += self.rng.sample(others, self.rng.randint(1, min(2, len(others))))
                for i, shop in enumerate(shops):
                    lo, hi = g.basket
                    n = self.rng.randint(lo, hi) if i == 0 else self.rng.randint(1, max(1, lo))
                    self.add(self.receipt(day, shop, n))
            monday += timedelta(days=7)

    def receipt(self, day: date, shop: str, lines: int) -> Tx:
        g = self.p.groceries
        allowed = [p for p in PRODUCTS if p.item_type not in g.avoid]
        products = self.rng.choices(allowed, weights=[p.weight for p in allowed], k=lines)
        items = [self.item(shop, prod) for prod in products]
        total = sum((i.price_eur for i in items), Decimal("0"))
        keep_items = self.rng.random() < g.receipt_chance  # sometimes no receipt was saved
        return Tx(day, "expense", total, shop, "groceries", g.account,
                  items=items if keep_items else [])  # fmt: skip

    def item(self, shop: str, prod: Product) -> Item:
        unit_price = self.pick_amount(*prod.price)
        if prod.by_weight:
            qty, unit = Decimal(str(self.rng.uniform(0.25, 1.2))).quantize(GRAM), "kg"
        else:
            qty, unit = Decimal(self.rng.choice((1, 1, 1, 1, 2, 2, 3))), "pcs"
        gross = money(unit_price * qty)
        discount = Decimal("0.00")
        if self.rng.random() < 0.12:  # a promotion: 25% or 35% off this line
            discount = money(gross * Decimal(self.rng.choice(("0.25", "0.35"))))
        brand = HOUSE_BRANDS.get(shop)
        raw = f"{brand} {prod.raw}" if brand and self.rng.random() < 0.3 else prod.raw
        return Item(raw, prod.clean, prod.item_type, qty, unit, gross - discount, discount,
                    unit_price)  # fmt: skip

    # --- market: cash, a very short note, no items ---

    def market(self) -> None:
        mk = self.p.market
        if not mk:
            return
        monday = self.start - timedelta(days=self.start.weekday())
        while monday <= self.end:
            day = monday + timedelta(days=mk.weekday)
            if day not in self.away and self.rng.random() < mk.chance:
                for buy in self.rng.sample(mk.buys, self.rng.randint(1, 3)):
                    self.add(Tx(day, "expense", self.pick_amount(*buy.amount), mk.name,
                                "groceries", "cash", note=buy.note,
                                true_group=buy.group))  # fmt: skip
            monday += timedelta(days=7)

    # --- trips, one-off events ---

    def trips(self) -> None:
        for t in self.p.trips:
            if t.flight:
                airline, price = t.flight
                self.add(Tx(t.start - timedelta(days=42), "expense", self.pick_amount(*price),
                            airline, "flights", "credit", note=f"flight to {t.place}",
                            trip=t.key))  # fmt: skip
            hotel, per_night = t.hotel
            self.add(Tx(t.start, "expense", money(self.rng.uniform(*per_night) * t.nights),
                        hotel, "hotels", "credit", note=f"{t.nights} nights in {t.place}",
                        trip=t.key))  # fmt: skip
            if t.taxi:
                company, price = t.taxi
                self.add(Tx(t.start, "expense", self.pick_amount(*price), company, "taxi",
                            "credit", note=f"taxi from the airport in {t.place}",
                            trip=t.key))  # fmt: skip
            for i in range(t.nights + 1):
                for _ in range(self.rng.randint(*t.meals_per_day)):
                    self.add(Tx(t.start + timedelta(days=i), "expense",
                                self.pick_amount(14, 55), self.rng.choice(t.restaurants),
                                "eating_out", "credit", trip=t.key))  # fmt: skip

    def events(self) -> None:
        for e in self.p.events:
            tx = self.add(Tx(e.day, "expense", money(e.amount), e.merchant, e.category,
                             e.account, note=e.note))  # fmt: skip
            if tx and e.refund:
                self.refund(tx, money(e.refund), after=(8, 12))
        for e in self.p.income_events:
            self.add(Tx(e.day, "income", money(e.amount), e.source, e.category, "main",
                        note=e.note))  # fmt: skip

    def run(self) -> list[Tx]:
        self.salary()
        self.bills()
        self.habits(self.p.habits, "expense")
        self.habits(self.p.income_habits, "income")
        self.groceries()
        self.market()
        self.trips()
        self.events()
        self.txs.sort(key=lambda t: t.day)  # stable: same-day order stays as generated
        for i, tx in enumerate(self.txs, start=1):
            tx.id = i
        return self.txs


def generate(person: Person, seed: int, start: date, months: int) -> Ledger:
    first, last = period(start, months)
    return Ledger(person, first, last, _Gen(person, seed, first, last).run())


# ---------- writing the DuckDB file ----------

# Internal tables (`_`) hold everything, hidden labels included. Models only ever see
# the five `v_*` views below; the sandbox rejects any other name.
_SCHEMA = """
CREATE TABLE _accounts (role TEXT PRIMARY KEY, name TEXT, kind TEXT, currency TEXT,
                        description TEXT);
CREATE TABLE _categories (key TEXT PRIMARY KEY, name TEXT, parent_key TEXT, kind TEXT);
CREATE TABLE _transactions (id INTEGER PRIMARY KEY, date DATE, kind TEXT,
    amount_eur DECIMAL(10,2), merchant TEXT, category_key TEXT, account_role TEXT, note TEXT,
    trip TEXT, true_group TEXT, refund_of INTEGER);
CREATE TABLE _items (id INTEGER PRIMARY KEY, transaction_id INTEGER, name_raw TEXT,
    name_clean TEXT, item_type TEXT, quantity DECIMAL(8,3), quantity_unit TEXT,
    price_eur DECIMAL(10,2), discount_eur DECIMAL(10,2), price_per_unit DECIMAL(10,2));

CREATE VIEW v_spending AS
SELECT t.id, t.date, t.amount_eur, t.merchant, c.name AS category,
       coalesce(p.name, c.name) AS top_category, a.name AS account, t.note
FROM _transactions t
JOIN _categories c ON c.key = t.category_key
LEFT JOIN _categories p ON p.key = c.parent_key
JOIN _accounts a ON a.role = t.account_role
WHERE t.kind = 'expense';

CREATE VIEW v_income AS
SELECT t.id, t.date, t.amount_eur, t.merchant AS source, c.name AS category,
       a.name AS account, t.note
FROM _transactions t
JOIN _categories c ON c.key = t.category_key
JOIN _accounts a ON a.role = t.account_role
WHERE t.kind = 'income';

CREATE VIEW v_items AS
SELECT i.id, i.transaction_id, t.date, t.merchant, i.name_raw, i.name_clean, i.item_type,
       i.quantity, i.quantity_unit, i.price_eur, i.discount_eur, i.price_per_unit
FROM _items i JOIN _transactions t ON t.id = i.transaction_id;

CREATE VIEW v_accounts AS
SELECT name, kind, currency, description FROM _accounts;

CREATE VIEW v_categories AS
SELECT c.name, p.name AS parent, c.kind
FROM _categories c LEFT JOIN _categories p ON p.key = c.parent_key;
"""


def write_duckdb(ledger: Ledger, path: Path) -> None:
    """Write one ledger to a fresh DuckDB file (an old file at `path` is replaced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    p = ledger.person
    names = NAME_SETS[p.names]
    con = duckdb.connect(str(path))
    try:
        con.execute(_SCHEMA)
        con.executemany(
            "INSERT INTO _accounts VALUES (?, ?, ?, 'EUR', ?)",
            [(role, a.name, a.kind, a.description) for role, a in p.accounts.items()],
        )
        cats = [(k, names[k], parent, "expense") for k, parent in EXPENSE_TREE.items()]
        cats += [(k, names[k], None, "income") for k in INCOME_CATEGORIES]
        con.executemany("INSERT INTO _categories VALUES (?, ?, ?, ?)", cats)
        con.executemany(
            "INSERT INTO _transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(t.id, t.day, t.kind, t.amount, t.merchant, t.category, t.account, t.note,
              t.trip, t.true_group, t.refund_of.id if t.refund_of else None)
             for t in ledger.txs],
        )  # fmt: skip
        items = [(t.id, i) for t in ledger.txs for i in t.items]
        con.executemany(
            "INSERT INTO _items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(n, tx_id, i.name_raw, i.name_clean, i.item_type, i.quantity, i.quantity_unit,
              i.price_eur, i.discount_eur, i.price_per_unit)
             for n, (tx_id, i) in enumerate(items, start=1)],
        )  # fmt: skip
    finally:
        con.close()


def make_all(seed: int, start: date, months: int, out_dir: Path) -> list[tuple[Ledger, Path]]:
    """Generate and write every person's ledger to `out_dir/<key>.duckdb`."""
    done = []
    for person in PEOPLE:
        ledger = generate(person, seed, start, months)
        path = out_dir / f"{person.key}.duckdb"
        write_duckdb(ledger, path)
        done.append((ledger, path))
    return done
