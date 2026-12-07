"""Training data for the fine-tune: right format, right answers, training people only,
and exactly what the model will see at test time."""

import json

import pytest

from distill.answers import is_correct, make_expected, parse_answer
from distill.config import load_data_config
from distill.contestants.local import parse_reply
from distill.data.cases import make_ask_cases, pick_todays, write_snapshots
from distill.data.ledger import generate
from distill.data.people import LENA, MARTA
from distill.data.record_cases import make_record_cases
from distill.prompt import TOOL_NAME
from distill.runner import tool_result, tool_text
from distill.sandbox import run_query
from distill.schemas import Reply
from distill.training import (
    TrainingLeak,
    ask_example,
    build,
    record_example,
    size_estimate,
    split_valid,
    write_jsonl,
)

CFG = load_data_config()


@pytest.fixture(scope="module")
def lena(tmp_path_factory):
    snapshots = tmp_path_factory.mktemp("snapshots")
    ledger = generate(LENA, CFG.seed, CFG.start_date, CFG.months)
    todays = pick_todays(ledger, CFG.seed, 3)
    write_snapshots(ledger, todays, snapshots)
    ask = make_ask_cases(ledger, todays, 1, CFG.seed, ["category_total", "trip_total",
                                                       "last_purchase"])  # fmt: skip
    record = make_record_cases(ledger, todays, 1, CFG.seed)
    return ask, record, snapshots


def test_ask_example_is_the_full_correct_path(lena):
    ask, _, snapshots = lena
    case = ask[0]
    msgs = ask_example(case, snapshots)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[1]["content"] == case.question
    assert msgs[2]["tool_calls"][0]["function"]["arguments"]["sql"] == case.sql
    db = snapshots / f"{case.person}_{case.today}.duckdb"
    assert msgs[3]["content"] == tool_text(tool_result(run_query(db, case.sql)))  # as at test time
    expected = make_expected(case.answer["type"], case.answer["values"])
    assert is_correct(expected, parse_answer(msgs[4]["content"]))
    assert parse_reply(msgs[4]["content"]).sql is None  # the last turn is a final answer


def test_record_example_reply_is_valid(lena):
    _, record, snapshots = lena
    from pydantic import TypeAdapter

    for case in record:
        msgs = record_example(case, snapshots)["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        TypeAdapter(Reply).validate_python(json.loads(msgs[2]["content"]))


def test_tools_are_included_for_the_chat_template(lena):
    ask, _, snapshots = lena
    tools = ask_example(ask[0], snapshots)["tools"]
    assert tools[0]["function"]["name"] == TOOL_NAME


def test_test_people_and_held_out_types_are_refused(tmp_path):
    ledger = generate(MARTA, CFG.seed, CFG.start_date, CFG.months)
    todays = pick_todays(ledger, CFG.seed, 1)
    write_snapshots(ledger, todays, tmp_path)
    test_case = make_ask_cases(ledger, todays, 1, CFG.seed, ["category_total"])[0]
    with pytest.raises(TrainingLeak):
        ask_example(test_case, tmp_path)
    held = test_case.model_copy(update={"split": "train", "held_out": True})
    with pytest.raises(TrainingLeak):
        ask_example(held, tmp_path)


def test_validation_takes_whole_days(lena):
    ask, record, _ = lena
    for cases in (ask, record):
        train, valid = split_valid(cases)
        assert train and valid and len(train) + len(valid) == len(cases)
        assert not {(c.person, c.today) for c in train} & {(c.person, c.today) for c in valid}


def test_build_write_and_size(lena, tmp_path):
    ask, record, snapshots = lena
    train, valid = build(ask, record, snapshots)
    assert len(train) + len(valid) == len(ask) + len(record)
    write_jsonl(train, tmp_path / "train.jsonl")
    lines = (tmp_path / "train.jsonl").read_text().splitlines()
    assert len(lines) == len(train) and "messages" in json.loads(lines[0])
    avg, top = size_estimate(train)
    assert 1000 < avg <= top  # the long system prompt dominates (planning for step 9)
