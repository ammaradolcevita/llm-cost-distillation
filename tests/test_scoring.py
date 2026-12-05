"""The grader: every rule pinned down with a hand-made reply, then proven on the fake
students (perfect must score 100%, broken and rule-breaker 0% with the right label)."""

import json
from datetime import date
from decimal import Decimal

import pytest

from distill.config import CONFIG_DIR, load_data_config
from distill.contestants.fake import BrokenFake, PerfectFake, RuleBreakerFake
from distill.data.cases import AskCase, load_cases, pick_todays, write_snapshots
from distill.data.ledger import generate
from distill.data.people import PEOPLE
from distill.data.record_cases import RecordCase, load_record_cases
from distill.runner import RunRecord, ToolCall, run_cases
from distill.scoring import (
    compare_fields,
    faithfulness,
    numbers_in,
    score_ask,
    score_record,
    score_run,
    summarise,
    wilson,
)

CASES = CONFIG_DIR.parent / "data" / "cases"
TODAY = date(2026, 11, 20)

ASK_CASE = AskCase(
    id="a1", split="test", person="tom", today=TODAY, qtype="category_total", params={},
    question="How much did I spend on Supermarket last month?",
    answer={"type": "money", "values": ["35.90"]}, sql="SELECT 1",
)  # fmt: skip


def rec(final="", calls=(), status="answered", task="ask", case_id="a1") -> RunRecord:
    return RunRecord(
        case_id=case_id, task=task, model="test", prompt_version="v1", today=TODAY,
        status=status, final_text=final, tool_calls=list(calls), input_tokens=0,
        output_tokens=0, seconds=0.1,
    )  # fmt: skip


def rows(*values, ok=True) -> ToolCall:
    if not ok:
        return ToolCall(sql="SELECT x", ok=False, result={"error": "rejected"})
    return ToolCall(
        sql="SELECT x", ok=True, result={"columns": ["v"], "rows": [[v] for v in values]}
    )


def answer(values, explanation="", type_="money") -> str:
    return json.dumps({"type": type_, "values": values, "explanation": explanation})


# ---------- confidence interval ----------


def test_wilson_interval_known_values():
    low, high = wilson(50, 100)
    assert round(low, 3) == 0.404 and round(high, 3) == 0.596
    assert wilson(0, 10)[0] == 0.0 and round(wilson(0, 10)[1], 3) == 0.278
    assert wilson(10, 10)[1] == 1.0 and wilson(0, 0) == (0.0, 0.0)


# ---------- ASK: one example per error type ----------


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (rec(answer(["35.90"]), [rows("35.90")]), None),
        (rec("€35,90 is my guess {", [rows("35.90")]), "format"),
        (rec(status="tool_limit"), "tool_limit"),
        (rec(status="model_error"), "model_error"),
        (rec(answer([3], type_="count"), [rows("35.90")]), "wrong_type"),
        (rec(answer(["12.00"])), "no_query"),
        (rec(answer(["12.00"]), [rows("35.90"), rows(ok=False)]), "sql_error"),
        (rec(answer(["12.00"]), [rows("12.00", "35.90")]), "copied_wrong"),
        (rec(answer(["12.00"]), [rows("12.00")]), "wrong_value"),
    ],
)
def test_ask_error_types(record, error):
    s = score_ask(ASK_CASE, record)
    assert s.error == error and s.correct == (error is None)


def test_numbers_ignore_dates_and_read_decimal_commas():
    text = "On 2026-10-03 and 3 March 2026 you spent €1,234.50, then 35,90 and 7 times."
    assert numbers_in(text) == [Decimal("1234.50"), Decimal("35.90"), Decimal(7)]


@pytest.mark.parametrize(
    ("explanation", "expected"),
    [
        ("You spent €35.90 at 3 shops.", 1.0),  # 3 comes from the rows
        ("You spent €35.90, that is €12 more than usual.", 0.5),  # 12 invented
        ("Your biggest category was Supermarket.", None),  # no numbers: not counted
        ("Over the last 3 months: €35.9.", 1.0),  # 3 from the question, 35.9 = 35.90
        ("Average 11.97 per month.", 1.0),  # 11.9666 fetched, rounded to the cent
    ],
)
def test_faithfulness(explanation, expected):
    record = rec(calls=[rows("35.90", 3, "11.9666")])
    assert faithfulness(explanation, record, "...over the last 3 months?") == expected


def test_a_wrong_answer_still_gets_a_faithfulness_score():
    s = score_ask(ASK_CASE, rec(answer(["99.00"], "It was €99."), [rows("35.90")]))
    assert not s.correct and s.faithfulness == 0.0


# ---------- RECORD ----------

TX = {"type": "expense", "amount_eur": "12.40", "date": "2026-11-19", "account": "Wallet",
      "to_account": None, "category": "Taxis & rides", "merchant": "Bolt", "note": None,
      "tags": [], "units": None, "unit": None}  # fmt: skip


def record_case(answer_: dict, kind="expense_yesterday") -> RecordCase:
    return RecordCase(
        id="r1", split="test", person="tom", today=TODAY, kind=kind, params={},
        message="...", answer=answer_, default_account="Everyday account",
    )  # fmt: skip


def reply(**changes) -> str:
    return json.dumps({"action": "record", "transaction": {**TX, **changes}})


def score_tx(final: str, expected: dict = TX):
    return score_record(record_case({"action": "record", "transaction": expected}),
                        rec(final, task="record", case_id="r1"))  # fmt: skip


def test_record_all_right_and_forgiving_details():
    assert score_tx(reply()).correct
    # merchant case/spaces, amount as a number, note wording is free
    assert score_tx(reply(merchant=" bolt ", amount_eur=12.4)).correct
    noted = {**TX, "note": "late from the client office"}
    assert score_tx(reply(note="came home late from client"), noted).correct


def test_record_defaults_fill_omitted_date_and_account():
    expected = {**TX, "date": TODAY.isoformat(), "account": "Everyday account"}
    assert score_tx(reply(date=None, account=None), expected).correct
    assert not score_tx(reply(date=None, account=None)).correct  # TX says yesterday + Wallet


def test_record_wrong_fields_are_named():
    s = score_tx(reply(category="Car costs", date="2026-11-18"))
    assert s.error == "wrong_fields" and s.detail == "date, category"
    assert s.fields["amount_eur"] and not s.fields["category"]


def test_record_transfer_and_foreign_fields():
    transfer = {**TX, "type": "transfer", "account": "Everyday account", "to_account": "Wallet",
                "category": None, "merchant": None}  # fmt: skip
    s = score_tx(reply(**transfer), transfer)
    assert s.correct and "to_account" in s.fields and "category" not in s.fields
    foreign = {**TX, "units": "10.00", "unit": "GBP"}
    assert score_tx(reply(units=10, unit="GBP"), foreign).correct
    assert score_tx(reply(units=10, unit="USD"), foreign).detail == "units"
    assert score_tx(reply(units=10, unit="GBP")).detail == "units"  # units where none belong


@pytest.mark.parametrize(
    ("expected", "final", "correct", "error"),
    [
        ({"action": "ask", "missing": "amount"},
         '{"action": "ask", "missing": "amount", "question": "How much?"}', True, None),
        ({"action": "ask", "missing": "amount"},
         '{"action": "ask", "missing": "eur_amount"}', False, "wrong_missing"),
        ({"action": "ask", "missing": "amount"}, reply(), False, "should_have_asked"),
        ({"action": "record", "transaction": TX},
         '{"action": "ask", "missing": "amount"}', False, "asked_needlessly"),
        ({"action": "record", "transaction": TX}, "Recorded!", False, "format"),
        ({"action": "record", "transaction": TX}, reply(amount_eur=-5), False, "format"),
    ],
)  # fmt: skip
def test_record_asking(expected, final, correct, error):
    s = score_record(record_case(expected), rec(final, task="record", case_id="r1"))
    assert (s.correct, s.error) == (correct, error)


def test_failed_record_counts_every_field_wrong():
    """Otherwise field accuracy would only cover the replies that parsed."""
    s = score_tx("no json here")
    assert s.fields and not any(s.fields.values())
    assert set(s.fields) == set(compare_fields(TX, TX, TODAY, ""))


# ---------- the fake students, end to end ----------


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    cfg, out = load_data_config(), tmp_path_factory.mktemp("snapshots")
    for person in (p for p in PEOPLE if p.split == "test"):
        ledger = generate(person, cfg.seed, cfg.start_date, cfg.months)
        write_snapshots(ledger, pick_todays(ledger, cfg.seed, cfg.cases.test_todays), out)
    return out


@pytest.mark.parametrize(
    ("fake", "accuracy", "error"),
    [(PerfectFake, 1.0, None), (BrokenFake, 0.0, "format"), (RuleBreakerFake, 0.0, "tool_limit")],
)
def test_fake_students_get_exactly_the_expected_scores(fake, accuracy, error, snapshots, tmp_path):
    ask, record = load_cases(CASES / "test.jsonl"), load_record_cases(CASES / "record_test.jsonl")
    for cases in (ask, record):
        cases_by_id = {c.id: c for c in cases}
        records = run_cases(fake(cases, snapshots), cases, snapshots, tmp_path / "r.jsonl")
        scores = score_run(records, cases_by_id)
        summary = summarise(scores, records)
        assert summary["accuracy"]["rate"] == accuracy
        assert summary["errors"] == ({error: len(cases)} if error else {})
        if summary["task"] == "ask":
            assert summary["held_out_types"]["n"] == 40
            if fake is PerfectFake:
                assert summary["faithfulness"]["mean"] == 1.0
        else:
            assert summary["asked_when_it_should"]["n"] == 20
            assert all(f["n"] in (90, 100, 10) for f in summary["fields"].values())
