"""Typed final answers and the exact comparison used for scoring (ASK task).

A model ends with one JSON object (see docs/conventions.md):

    {"type": "money", "values": [35.90], "explanation": "..."}

`parse_answer` turns the model's raw text into an `Answer` (or says why it can't), and
`is_correct` compares it with the right answer computed by code. The comparison is
strict on the value (money to the cent) but forgiving on harmless format details
("€35.90", "35.9", "Albert heijn ").
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field

AnswerType = Literal["money", "count", "date", "text", "table"]
CENT = Decimal("0.01")


class Answer(BaseModel):
    """A final answer. `values` holds already-normalised values (see `normalise`)."""

    type: AnswerType
    values: list[Any] = Field(min_length=1)
    explanation: str = ""


class AnswerFormatError(ValueError):
    """The model's reply is not a usable answer (counted as a 'format' error)."""


# ---------- normalising one value ----------


def to_money(value: Any) -> Decimal:
    """35.9, "35.90", "€35.90", "€1,234.50" -> Decimal('35.90'). Rounded half up to the cent."""
    if isinstance(value, bool):
        raise AnswerFormatError(f"not money: {value!r}")
    text = str(value).strip().replace("€", "").replace("EUR", "").replace(" ", "")
    if re.fullmatch(r"-?\d+,\d{2}", text):
        text = text.replace(",", ".")  # "35,90": a European decimal comma
    text = text.replace(",", "")  # otherwise a comma is a thousands separator ("1,234.50")
    try:
        return Decimal(text).quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise AnswerFormatError(f"not money: {value!r}") from None


def to_count(value: Any) -> int:
    if isinstance(value, bool):
        raise AnswerFormatError(f"not a count: {value!r}")
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        raise AnswerFormatError(f"not a count: {value!r}") from None
    if number != number.to_integral_value():
        raise AnswerFormatError(f"not a whole number: {value!r}")
    return int(number)


def to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        raise AnswerFormatError(f"not a YYYY-MM-DD date: {value!r}") from None


def to_text(value: Any) -> str:
    """Case, extra spaces and a trailing full stop don't matter."""
    return " ".join(str(value).split()).rstrip(".").casefold()


def to_row(value: Any) -> tuple[str, Decimal]:
    """A table row: [label, number] -> ("2026-10", Decimal("12.40"))."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise AnswerFormatError(f"a table row must be [label, number]: {value!r}")
    return to_text(value[0]), to_money(value[1])


_NORMALISERS = {"money": to_money, "count": to_count, "date": to_date, "text": to_text,
                "table": to_row}  # fmt: skip


def normalise(answer_type: AnswerType, values: list[Any]) -> list[Any]:
    return [_NORMALISERS[answer_type](v) for v in values]


# ---------- parsing a model's reply ----------

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_answer(raw: str) -> Answer:
    """Find the JSON answer in a model's reply. Raises AnswerFormatError if there is none."""
    data = _find_json(raw)
    answer_type = data.get("type")
    if answer_type not in _NORMALISERS:
        raise AnswerFormatError(f"unknown type: {answer_type!r}")
    values = data.get("values")
    if not isinstance(values, list):
        values = [values] if values is not None else []
    if not values:
        raise AnswerFormatError("values is empty")
    explanation = data.get("explanation") or ""
    return Answer(
        type=answer_type,
        values=normalise(answer_type, values),
        explanation=str(explanation),
    )


def _find_json(raw: str) -> dict:
    """Accept bare JSON, JSON in a ``` fence, or one {...} object inside other text."""
    candidates = [raw.strip()]
    candidates += _FENCE.findall(raw)
    if "{" in raw and "}" in raw:
        candidates.append(raw[raw.index("{") : raw.rindex("}") + 1])
    for text in candidates:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise AnswerFormatError("no JSON answer object found")


# ---------- comparing ----------


def make_expected(answer_type: AnswerType, values: list[Any]) -> Answer:
    """The right answer, built by code (case generators use this)."""
    return Answer(type=answer_type, values=normalise(answer_type, values))


def is_correct(expected: Answer, got: Answer) -> bool:
    """Same type and the same values (order does not matter, duplicates do)."""
    if expected.type != got.type:
        return False
    return sorted(map(str, expected.values)) == sorted(map(str, got.values))
