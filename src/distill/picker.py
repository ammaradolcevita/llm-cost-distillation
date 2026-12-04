"""Labels by construction: code picks the right answer FIRST, then a writer model
turns it into a realistic message (step 2b). So every case has a known answer.

Everything here is deterministic for a given random seed: same seed, same cases.
"""

import random
from datetime import date, timedelta
from decimal import Decimal

from distill.schemas import Case, Expense

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

TODAY_START = date(2026, 9, 1)  # each case gets its own "today" in this window,
TODAY_DAYS = 212  # so models must really work the dates out


def pick_today(rng: random.Random) -> date:
    return TODAY_START + timedelta(days=rng.randrange(TODAY_DAYS))


def _absolute(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]}"


def past_date(rng: random.Random, today: date) -> tuple[date, str]:
    """An expense date and the exact words for it.

    Rule: a weekday name means the most recent such day strictly before today (1–7 days back).
    """
    kind = rng.choice(["today", "yesterday", "weekday", "absolute"])
    if kind == "today":
        return today, "today"
    if kind == "yesterday":
        return today - timedelta(days=1), "yesterday"
    if kind == "weekday":
        d = today - timedelta(days=rng.randint(1, 7))
        return d, f"on {WEEKDAYS[d.weekday()]}"
    d = today - timedelta(days=rng.randint(2, 30))
    return d, f"on {_absolute(d)}"


# ---------- record: expense messages ----------

CATEGORY_SHOPS = {
    "groceries": (["Albert Heijn", "Jumbo", "Lidl", "Aldi", "Plus"], (3, 120)),
    "eating_out": (
        ["Bakery Bart", "Cafe De Pijp", "Sushi Point", "Burger Bar", "Pizza Napoli"],
        (3, 80),
    ),
    "transport": (["NS", "GVB", "Shell", "Uber", "Q-Park"], (2, 90)),
    "housing": (["Landlord", "IKEA", "Gamma", "Praxis"], (10, 1500)),
    "utilities": (["Vattenfall", "Eneco", "Ziggo", "KPN", "Waternet"], (20, 200)),
    "health": (["Etos", "Kruidvat", "Pharmacy Centrum", "Dentist Smile", "Basic-Fit"], (5, 150)),
    "shopping": (["HEMA", "Zara", "Bol", "Coolblue", "Action"], (5, 400)),
    "entertainment": (["Pathe", "Concert Hall", "Steam", "Museum Store", "Escape Room"], (8, 120)),
    "subscriptions": (["Netflix", "Spotify", "iCloud", "Duolingo", "NYTimes"], (3, 25)),
    "travel": (["KLM", "Booking", "Transavia", "Airbnb", "Flixbus"], (25, 900)),
}
ACCOUNT_WORDS = {
    "main_card": ["with my debit card", "from my main account", "with the main card"],
    "credit_card": ["on the credit card", "with my credit card"],
    "cash": ["in cash", "paid cash"],
    "savings": ["from savings", "out of my savings account"],
}


def pick_expense(rng: random.Random, today: date) -> tuple[Expense, dict]:
    category = rng.choice(list(CATEGORY_SHOPS))
    shops, (low, high) = CATEGORY_SHOPS[category]
    cents = rng.randint(low * 100, high * 100)
    amount = Decimal(cents) / 100
    currency = rng.choices(["EUR", "USD", "GBP"], weights=[85, 10, 5])[0]
    d, date_words = past_date(rng, today)
    account = rng.choice(list(ACCOUNT_WORDS)) if rng.random() < 0.7 else None

    symbol = {"EUR": "€", "USD": "$", "GBP": "£"}[currency]
    fmt = rng.choice(["dot", "comma", "symbol"])
    amount_words = {
        "dot": f"{amount:.2f} {currency.lower() if currency != 'EUR' else 'euro'}",
        "comma": f"{amount:.2f}".replace(".", ",")
        + (" euro" if currency == "EUR" else f" {currency}"),
        "symbol": f"{symbol}{amount:.2f}",
    }[fmt]

    answer = Expense(
        amount=amount,
        currency=currency,
        date=d,
        merchant=rng.choice(shops),
        category=category,
        account=account,
    )
    brief = {
        "amount_words": amount_words,
        "date_words": date_words,
        "merchant": answer.merchant,
        "category_hint": category,
    }
    if account:
        brief["account_words"] = rng.choice(ACCOUNT_WORDS[account])
    _add_style(rng, brief)
    return answer, brief


# ---------- shared ----------


def _add_style(rng: random.Random, brief: dict) -> None:
    """Variety so the data isn't too easy: language mix, typos, length."""
    brief["language"] = rng.choices(["english", "english_with_some_dutch"], weights=[75, 25])[0]
    brief["typos"] = rng.random() < 0.3
    brief["length"] = rng.choice(["one line", "one short sentence"])  # chat messages are short


def make_case(task: str, split: str, index: int, rng: random.Random) -> Case:
    today = pick_today(rng)
    if task == "record":
        answer, brief = pick_expense(rng, today)
    else:
        raise ValueError(f"unknown or not yet built task: {task}")
    return Case(
        id=f"{task}-{split}-{index:04d}",
        task=task,
        split=split,
        today=today,
        answer=answer.model_dump(mode="json"),
        brief=brief,
    )
