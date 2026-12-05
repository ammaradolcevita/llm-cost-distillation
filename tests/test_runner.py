"""The runner and the fake models: the plumbing is proven before any real model runs.

A fake model has known answers, so we know what must come out (see the obsidian
question "why a fake model"). No paid API is ever called here."""

import json
from pathlib import Path

import pytest

from distill.answers import AnswerFormatError, is_correct, make_expected, parse_answer
from distill.config import CONFIG_DIR, load_data_config
from distill.contestants import Message, Turn
from distill.contestants.fake import BrokenFake, PerfectFake, RuleBreakerFake
from distill.data.cases import load_cases, pick_todays, write_snapshots
from distill.data.ledger import generate
from distill.data.people import PEOPLE
from distill.data.record_cases import load_record_cases
from distill.prompt import MAX_TOOL_CALLS, SCHEMA_CARD, build_system_prompt
from distill.runner import load_records, run_case, run_cases

CASES = CONFIG_DIR.parent / "data" / "cases"
ASK = load_cases(CASES / "test.jsonl")
RECORD = load_record_cases(CASES / "record_test.jsonl")


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    """The test people's snapshots, built fresh (data/ledgers is not in git)."""
    cfg, out = load_data_config(), tmp_path_factory.mktemp("snapshots")
    for person in (p for p in PEOPLE if p.split == "test"):
        ledger = generate(person, cfg.seed, cfg.start_date, cfg.months)
        write_snapshots(ledger, pick_todays(ledger, cfg.seed, cfg.cases.test_todays), out)
    return out


class Scripted:
    """A tiny model that plays back a fixed list of turns (for edge cases)."""

    name = "scripted"

    def __init__(self, turns: list[Turn]) -> None:
        self.turns, self.seen = list(turns), []

    def next_turn(self, system, tool_description, messages):
        self.seen.append(list(messages))
        if not self.turns:
            raise RuntimeError("connection lost")
        return self.turns.pop(0)


def test_perfect_fake_gets_every_ask_case_right(snapshots):
    """End to end: prompt -> reference SQL in the sandbox -> answer from the fetched rows."""
    model = PerfectFake(ASK, snapshots)
    for case in ASK:
        r = run_case(model, case, snapshots)
        assert r.status == "answered" and len(r.tool_calls) == 1 and r.tool_calls[0].ok, case.id
        expected = make_expected(case.answer["type"], case.answer["values"])
        assert is_correct(expected, parse_answer(r.final_text)), case.id


def test_perfect_fake_record_reply_is_the_right_answer(snapshots):
    model = PerfectFake(RECORD, snapshots)
    for case in RECORD[:24]:
        r = run_case(model, case, snapshots)
        assert r.status == "answered" and json.loads(r.final_text) == case.answer


def test_broken_fake_is_recorded_as_it_is(snapshots):
    r = run_case(BrokenFake(ASK[:1], snapshots), ASK[0], snapshots)
    assert r.status == "answered" and not r.tool_calls
    with pytest.raises(AnswerFormatError):  # the scorer (6b) will count it as "format"
        parse_answer(r.final_text)


def test_rule_breaker_is_stopped_after_3_queries(snapshots):
    r = run_case(RuleBreakerFake(ASK[:1], snapshots), ASK[0], snapshots)
    assert r.status == "tool_limit" and len(r.tool_calls) == MAX_TOOL_CALLS == 3
    assert r.final_text == ""


def test_a_4th_query_is_refused_once_then_the_model_may_answer(snapshots):
    q = Turn(sql="SELECT count(*) FROM v_spending")
    model = Scripted([q, q, q, q, Turn(text='{"type": "count", "values": [1]}')])
    r = run_case(model, ASK[0], snapshots)
    assert r.status == "answered" and len(r.tool_calls) == 3
    assert "limit of 3 queries" in model.seen[-1][-1].text  # it was told why


def test_sql_errors_go_back_to_the_model_and_the_loop_goes_on(snapshots):
    model = Scripted([Turn(sql="SELECT * FROM _transactions"), Turn(text="done")])
    r = run_case(model, ASK[0], snapshots)
    assert r.status == "answered" and not r.tool_calls[0].ok
    assert "error" in r.tool_calls[0].result and "error" in model.seen[-1][-1].text


def test_a_failing_model_is_recorded_not_hidden(snapshots):
    r = run_case(Scripted([]), ASK[0], snapshots)
    assert r.status == "model_error" and "connection lost" in r.error


def test_the_prompt_has_everything_and_nothing_hidden(snapshots):
    case = ASK[0]
    db = snapshots / f"{case.person}_{case.today.isoformat()}.duckdb"
    system = build_system_prompt("ask", db, case.today)
    assert case.today.isoformat() in system and "Everyday account" in system
    assert "Supermarket" in system and "## The answer format" in system  # conventions page
    assert "Recording a transaction" in build_system_prompt("record", db, case.today)
    for hidden in ("_transactions", "true_group", "refund_of", "trip TEXT"):
        assert hidden not in system and hidden not in SCHEMA_CARD


def test_results_file_round_trip(snapshots, tmp_path: Path):
    out = tmp_path / "run.jsonl"
    records = run_cases(PerfectFake(RECORD[:5], snapshots), RECORD[:5], snapshots, out)
    assert load_records(out) == records and len(records) == 5
    assert all(r.prompt_version and r.model == "fake-perfect" for r in records)


def test_messages_keep_the_conversation_in_order(snapshots):
    model = Scripted([Turn(sql="SELECT 1 FROM v_accounts LIMIT 1"), Turn(text="x")])
    run_case(model, ASK[0], snapshots)
    assert [m.role for m in model.seen[-1]] == ["user", "assistant", "tool"]
    assert isinstance(model.seen[-1][0], Message) and model.seen[-1][0].text == ASK[0].question
