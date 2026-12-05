"""RECORD task: the exact shapes a model's reply must have (Pydantic models).

A chat message ("Bolt 12.40 yesterday, late from the client office") becomes either

    {"action": "record", "transaction": {...}}     # a transaction, like Finance Agent's
    {"action": "ask", "missing": "amount"}         # a needed fact is missing: ask the user

`Transaction` mirrors the fields of the real Finance Agent's `TransactionIn` that this
eval uses (same names, same meaning). Left out on purpose: receipt items, time,
opening balances and revaluations (D51). Money is Decimal, never float.
"""

from __future__ import annotations

from datetime import date as Date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

TxType = Literal["expense", "income", "refund", "transfer"]
Missing = Literal["amount", "eur_amount"]  # what the model must ask for

Money = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=2)]


class Transaction(BaseModel):
    """One transaction. `None` means "not given": the scorer fills in the defaults
    (date: today; account: the default account), like Finance Agent does."""

    model_config = ConfigDict(extra="forbid")

    type: TxType = "expense"
    amount_eur: Money
    date: Date | None = None
    account: str | None = Field(None, max_length=100)
    to_account: str | None = Field(None, max_length=100)  # transfers only
    category: str | None = Field(None, max_length=100)  # required for expense and refund
    merchant: str | None = Field(None, max_length=200)
    note: str | None = Field(None, max_length=1000)
    tags: list[str] = Field(default_factory=list, max_length=10)
    units: Decimal | None = Field(None, gt=0)  # foreign money paid, e.g. 38.50 ...
    unit: str | None = Field(None, pattern=r"^[A-Z]{3}$")  # ... in GBP


class RecordReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["record"] = "record"
    transaction: Transaction


class AskReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["ask"] = "ask"
    missing: Missing
    question: str = ""  # the question to the user (not scored)


Reply = Annotated[RecordReply | AskReply, Field(discriminator="action")]
