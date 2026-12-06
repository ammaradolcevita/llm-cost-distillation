"""The grader: turns saved results (results/*.jsonl) into scores. Code only, no model.

It reads what the runner saved and the frozen right answers; it never calls a model,
so any run can be re-scored offline, for free, as often as needed.

ASK, per case:
  correct       the typed answer equals the right answer (money to the cent)
  error type    why not: model_error · tool_limit · format · wrong_type ·
                sql_error (its last query failed) · no_query (answered from its head) ·
                copied_wrong (the right value WAS in its fetched rows, it reported
                another) · wrong_value (it fetched the wrong thing)
  faithfulness  share of numbers in the explanation that are backed by fetched rows
                (or by the question itself); invented numbers lower it

RECORD, per case:
  correct       a should-ask case: asked for the right missing fact;
                a normal case: every field that matters is right
  fields        type, amount_eur, date (none = today), account (none = default),
                category, merchant, to_account (transfers), units + unit (foreign
                money), note (present or not; the wording is free)
  error type    model_error · tool_limit · format · should_have_asked ·
                asked_needlessly · wrong_missing · wrong_fields

Every accuracy comes with a 95% confidence interval (Wilson), so a small difference
between two models is not mistaken for a real one.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from distill.answers import AnswerFormatError, _find_json, is_correct, make_expected, parse_answer
from distill.config import Price
from distill.costs import usd
from distill.data.cases import MONTHS, AskCase
from distill.data.record_cases import RecordCase
from distill.runner import RunRecord
from distill.schemas import AskReply, Reply

Z95 = 1.96  # 95% of a normal distribution lies within 1.96 standard deviations
CENT = Decimal("0.01")
REPLY = TypeAdapter(Reply)


class CaseScore(BaseModel):
    case_id: str
    task: str
    correct: bool
    error: str | None = None  # why it is wrong (None when correct)
    detail: str = ""  # e.g. which RECORD fields were wrong
    faithfulness: float | None = None  # ASK: share of backed numbers (None: no numbers)
    fields: dict[str, bool] = {}  # RECORD: field -> right?
    group: str = ""  # ASK question type / RECORD case kind
    held_out: bool = False
    should_ask: bool = False  # RECORD: the right reply was to ask
    asked: bool = False  # RECORD: the model asked


# ---------- confidence interval ----------


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n. Better than "p ± 1.96·se" when
    p is near 0% or 100%, which is exactly where fake models and good models sit."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / (1 + Z95**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------- ASK ----------

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTH = "|".join(MONTHS)
_DAY_MONTH = re.compile(
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\b|\b(?:{_MONTH})\s+\d{{1,2}}\b"
)
_YEAR = re.compile(r"\b20\d\d\b")
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")


def _to_decimal(text: str) -> Decimal | None:
    if re.fullmatch(r"-?\d+,\d{2}", text):
        text = text.replace(",", ".")  # 35,90: a decimal comma
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def numbers_in(text: str) -> list[Decimal]:
    """Amounts and counts in a text; dates and years are not counted as numbers."""
    for pattern in (_ISO_DATE, _DAY_MONTH, _YEAR):
        text = pattern.sub(" ", text)
    found = (_to_decimal(m) for m in _NUMBER.findall(text))
    return [d for d in found if d is not None]


def fetched_numbers(record: RunRecord) -> set[Decimal]:
    """Every number in the rows the model fetched, also rounded to the cent."""
    out: set[Decimal] = set()
    for call in record.tool_calls:
        for row in call.result.get("rows", []):
            for cell in row:
                if isinstance(cell, bool) or cell is None:
                    continue
                d = _to_decimal(str(cell)) if re.fullmatch(r"-?[\d.]+", str(cell)) else None
                if d is not None:
                    out |= {d, d.quantize(CENT), abs(d), abs(d).quantize(CENT)}
    return out


def faithfulness(explanation: str, record: RunRecord, question: str) -> float | None:
    """Share of numbers in the explanation that come from the fetched rows (or the
    question: "the last 3 months"). None when the explanation has no numbers."""
    said = numbers_in(explanation)
    if not said:
        return None
    backed = fetched_numbers(record) | set(numbers_in(question))
    return sum(n in backed for n in said) / len(said)


def score_ask(case: AskCase, record: RunRecord) -> CaseScore:
    base = {"case_id": case.id, "task": "ask", "group": case.qtype, "held_out": case.held_out}
    if record.status != "answered":
        return CaseScore(correct=False, error=record.status, **base)
    try:
        got = parse_answer(record.final_text)
    except (AnswerFormatError, ValidationError) as e:
        return CaseScore(correct=False, error="format", detail=str(e)[:200], **base)
    expected = make_expected(case.answer["type"], case.answer["values"])
    faith = faithfulness(got.explanation, record, case.question)
    if is_correct(expected, got):
        return CaseScore(correct=True, faithfulness=faith, **base)
    if got.type != expected.type:
        error = "wrong_type"
    elif not record.tool_calls:
        error = "no_query"
    elif not record.tool_calls[-1].ok:
        error = "sql_error"
    elif _value_was_fetched(expected, record):
        error = "copied_wrong"
    else:
        error = "wrong_value"
    return CaseScore(correct=False, error=error, faithfulness=faith, **base)


def _value_was_fetched(expected: Any, record: RunRecord) -> bool:
    """Was the right answer somewhere in the model's fetched rows?"""
    for call in record.tool_calls:
        for row in call.result.get("rows", []):
            for cell in row:
                try:
                    if is_correct(expected, make_expected(expected.type, [cell])):
                        return True
                except (AnswerFormatError, ValidationError):
                    continue
    return False


# ---------- RECORD ----------


def _text(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _money(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value)).quantize(CENT)


def compare_fields(expected: dict, got: dict, today: date, default_account: str) -> dict[str, bool]:
    """Field -> right? Only the fields that matter for this kind of transaction."""
    got_date = got.get("date") or today.isoformat()
    fields = {
        "type": got["type"] == expected["type"],
        "amount_eur": _money(got["amount_eur"]) == _money(expected["amount_eur"]),
        "date": str(got_date) == expected["date"],
        "account": _text(got.get("account") or default_account) == _text(expected["account"]),
        "note": bool(got.get("note")) == bool(expected["note"]),
    }
    if expected["type"] == "transfer":
        fields["to_account"] = _text(got.get("to_account")) == _text(expected["to_account"])
    else:
        fields["category"] = _text(got.get("category")) == _text(expected["category"])
        fields["merchant"] = _text(got.get("merchant")) == _text(expected["merchant"])
    if expected["units"] or got.get("units"):  # foreign money: both must be right
        fields["units"] = _money(got.get("units")) == _money(expected["units"]) and _text(
            got.get("unit")
        ) == _text(expected["unit"])
    return fields


def score_record(case: RecordCase, record: RunRecord) -> CaseScore:
    should_ask = case.answer["action"] == "ask"
    base: dict[str, Any] = {"case_id": case.id, "task": "record", "group": case.kind,
                            "should_ask": should_ask}  # fmt: skip
    unscored = set(filter(None, case.params.get("unscored", "").split(",")))
    if not should_ask:  # until proven right, every field that matters counts as wrong
        tx = case.answer["transaction"]
        keys = [f for f in compare_fields(tx, tx, case.today, "") if f not in unscored]
        base["fields"] = dict.fromkeys(keys, False)
    if record.status != "answered":
        return CaseScore(correct=False, error=record.status, **base)
    try:
        reply = REPLY.validate_python(_find_json(record.final_text))
    except (AnswerFormatError, ValidationError) as e:
        return CaseScore(correct=False, error="format", detail=str(e)[:200], **base)
    asked = isinstance(reply, AskReply)
    base["asked"] = asked
    if should_ask:
        if not asked:
            return CaseScore(correct=False, error="should_have_asked", **base)
        if reply.missing != case.answer["missing"]:
            return CaseScore(correct=False, error="wrong_missing", **base)
        return CaseScore(correct=True, **base)
    if asked:
        return CaseScore(correct=False, error="asked_needlessly", **base)
    got = json.loads(reply.transaction.model_dump_json())
    fields = compare_fields(
        case.answer["transaction"], got, case.today, case.default_account
    )  # fmt: skip
    fields = {f: ok for f, ok in fields.items() if f not in unscored}  # left open by the message
    wrong = [f for f, ok in fields.items() if not ok]
    return CaseScore(
        correct=not wrong, error="wrong_fields" if wrong else None,
        detail=", ".join(wrong), **(base | {"fields": fields}),
    )  # fmt: skip


# ---------- one whole run ----------


def score_run(records: list[RunRecord], cases: dict[str, AskCase | RecordCase]) -> list[CaseScore]:
    out = []
    for r in records:
        case = cases[r.case_id]
        out.append(score_ask(case, r) if r.task == "ask" else score_record(case, r))
    return out


def _rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "ci95": [low, high]}


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def summarise(
    scores: list[CaseScore], records: list[RunRecord], price: Price | None = None
) -> dict[str, Any]:
    """The numbers for one run: accuracy with CI, errors, cost, and task-specific extras.
    `price` None = unknown price: the cost fields stay None (never guessed)."""
    n = len(scores)
    seconds = [r.seconds for r in records]
    summary: dict[str, Any] = {
        "model": records[0].model if records else "",
        "task": scores[0].task if scores else "",
        "prompt_version": records[0].prompt_version if records else "",
        "test_set": "persona"
        if scores and all(s.case_id.startswith("per-") for s in scores)
        else "main",
        "accuracy": _rate(sum(s.correct for s in scores), n),
        "errors": dict(Counter(s.error for s in scores if s.error).most_common()),
        "latency_s": {
            "median": statistics.median(seconds) if seconds else 0.0,
            "p95": _percentile(seconds, 0.95),
        },  # fmt: skip
        "tokens": {
            "input": sum(r.input_tokens for r in records),
            "output": sum(r.output_tokens for r in records),
        },  # fmt: skip
    }
    correct = summary["accuracy"]["k"]
    tokens = summary["tokens"]
    total = usd(tokens["input"], tokens["output"], price) if price else None
    summary["cost_usd"] = {
        "total": total,  # all tokens: what the run costs without the cache
        "billed": usd(sum(r.billed_input_tokens for r in records),
                      sum(r.billed_output_tokens for r in records), price) if price else None,
        "per_1000_cases": total / n * 1000 if total is not None and n else None,
        "per_correct": total / correct if total is not None and correct else None,
    }  # fmt: skip
    by_group: dict[str, list[bool]] = defaultdict(list)
    for s in scores:
        by_group[s.group].append(s.correct)
    summary["by_group"] = {g: _rate(sum(v), len(v)) for g, v in sorted(by_group.items())}
    if summary["task"] == "ask":
        known = [s for s in scores if not s.held_out]
        held = [s for s in scores if s.held_out]
        summary["known_types"] = _rate(sum(s.correct for s in known), len(known))
        summary["held_out_types"] = _rate(sum(s.correct for s in held), len(held))
        faiths = [s.faithfulness for s in scores if s.faithfulness is not None]
        summary["faithfulness"] = {"mean": statistics.mean(faiths) if faiths else None,
                                   "answers_with_numbers": len(faiths)}  # fmt: skip
    else:
        ask = [s for s in scores if s.should_ask]
        normal = [s for s in scores if not s.should_ask]
        summary["asked_when_it_should"] = _rate(sum(s.correct for s in ask), len(ask))
        summary["asked_needlessly"] = _rate(sum(s.asked for s in normal), len(normal))
        fields: dict[str, list[bool]] = defaultdict(list)
        for s in normal:
            for f, ok in s.fields.items():
                fields[f].append(ok)
        summary["fields"] = {f: _rate(sum(v), len(v)) for f, v in fields.items()}
    return summary
