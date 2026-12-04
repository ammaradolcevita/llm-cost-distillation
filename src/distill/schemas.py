"""Finance Agent tasks, written down as exact answer shapes (Pydantic models).

Every contestant model must return JSON that fits one of these shapes.
Code compares it with the right answer.
"""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------- "record": turn a chat message into one expense ----------

Currency = Literal["EUR", "USD", "GBP"]
Category = Literal[
    "groceries",
    "eating_out",
    "transport",
    "housing",
    "utilities",
    "health",
    "shopping",
    "entertainment",
    "subscriptions",
    "travel",
]
Account = Literal["main_card", "credit_card", "cash", "savings"]

CURRENCIES: tuple[str, ...] = Currency.__args__
CATEGORIES: tuple[str, ...] = Category.__args__
ACCOUNTS: tuple[str, ...] = Account.__args__


class Expense(BaseModel):
    """One expense from a short chat message. Money is Decimal, never float."""

    model_config = ConfigDict(extra="forbid")

    amount: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    currency: Currency
    date: date
    merchant: str = Field(min_length=1)
    category: Category
    account: Account | None = None


# ---------- one test/training case ----------

TaskName = Literal["record", "ask"]


class Case(BaseModel):
    """One example: the right answer (chosen by code) + instructions for the writer model.

    `message` is empty until a writer model fills it in.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    task: TaskName
    split: Literal["train", "test"]
    today: date
    answer: dict
    brief: dict
    message: str = ""
