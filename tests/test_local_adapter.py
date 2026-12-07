"""The local-model adapter and the C3+ examples, tested without any model: replies are
recorded text in the format Qwen-style models write."""

import json

import pytest

from distill.config import load_data_config
from distill.contestants import Message, Turn
from distill.contestants.local import LocalModel, parse_reply, to_chat, tools
from distill.data.cases import make_ask_cases, pick_todays, write_snapshots
from distill.data.ledger import generate
from distill.data.people import LENA, MARTA
from distill.data.record_cases import make_record_cases
from distill.fewshot import (
    ASK_TYPES,
    RECORD_KINDS,
    LeakError,
    WithExamples,
    ask_examples,
    record_examples,
)
from distill.prompt import TOOL_NAME

CFG = load_data_config()
SQL = "SELECT sum(amount_eur) FROM v_spending"


def call(sql: str = SQL, name: str = TOOL_NAME) -> str:
    return f'<tool_call>\n{{"name": "{name}", "arguments": {{"sql": "{sql}"}}}}\n</tool_call>'


# ---------- our conversation -> chat format ----------


def test_to_chat_keeps_roles_and_the_tool_call():
    msgs = [Message(role="user", text="How much?"),
            Message(role="assistant", text="", sql=SQL),
            Message(role="tool", text='{"rows": [["35.90"]]}'),
            Message(role="assistant", text='{"type": "money", "values": [35.9]}')]  # fmt: skip
    chat = to_chat("SYSTEM", msgs)
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "tool", "assistant"]
    assert chat[2]["tool_calls"][0]["function"] == {"name": TOOL_NAME, "arguments": {"sql": SQL}}
    assert chat[3]["name"] == TOOL_NAME and "35.90" in chat[3]["content"]
    assert tools()[0]["function"]["parameters"]["required"] == ["sql"]


# ---------- model text -> Turn ----------


@pytest.mark.parametrize(
    ("raw", "sql", "text"),
    [
        (call(), SQL, ""),  # a plain tool call
        ("<think>I need the total.</think>\n" + call(), SQL, ""),  # thinking is removed
        ("Let me check.\n" + call(), SQL, "Let me check."),  # words before the call kept
        ('<tool_call>{"name": "run_query", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}'
         "</tool_call>", "SELECT 1", ""),  # arguments sent as a JSON string
        (call() + call("SELECT 2"), SQL, ""),  # two calls: the first wins
    ],
)  # fmt: skip
def test_tool_calls_are_read(raw, sql, text):
    turn = parse_reply(raw)
    assert (turn.sql, turn.text) == (sql, text)


@pytest.mark.parametrize(
    "raw",
    [
        '{"type": "money", "values": [35.9], "explanation": "..."}',  # a final answer
        call(name="delete_everything"),  # an unknown tool is not run
        "<tool_call>{not json}</tool_call>",  # broken: graded as a format error later
        '<tool_call>{"name": "run_query", "arguments": {}}</tool_call>',  # no SQL
    ],
)
def test_everything_else_is_a_final_reply(raw):
    turn = parse_reply(raw)
    assert turn.sql is None and turn.text


def test_local_model_refuses_missing_or_unsafe_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalModel(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(ValueError, match="pickle"):
        LocalModel(tmp_path)
    (tmp_path / "pytorch_model.bin").unlink()
    assert LocalModel(tmp_path).name == f"local-{tmp_path.name}"  # nothing loaded yet


# ---------- C3+ examples ----------


@pytest.fixture(scope="module")
def train_material(tmp_path_factory):
    """One training person's cases and snapshots, like make-cases builds them."""
    snapshots = tmp_path_factory.mktemp("snapshots")
    ledger = generate(LENA, CFG.seed, CFG.start_date, CFG.months)
    todays = pick_todays(ledger, CFG.seed, CFG.cases.train_todays)
    write_snapshots(ledger, todays, snapshots)
    ask = make_ask_cases(ledger, todays, 1, CFG.seed, [t for t in ASK_TYPES])
    record = make_record_cases(ledger, todays, 1, CFG.seed)
    return ask, record, snapshots


def test_ask_examples_show_the_whole_path(train_material):
    ask, _, snapshots = train_material
    block = ask_examples(ask, snapshots)
    assert block.count("Example ") == len(ASK_TYPES) == 8
    assert block.count("run_query: SELECT") == 8 and block.count("Result: [[") == 8
    for line in (x for x in block.splitlines() if x.startswith("Final answer: ")):
        json.loads(line.removeprefix("Final answer: "))  # valid JSON, as models must write
    assert "Marta" not in block and "Tom" not in block


def test_record_examples(train_material):
    _, record, _ = train_material
    block = record_examples(record)
    assert block.count("Example ") == len(RECORD_KINDS)
    assert '"action": "ask"' in block and '"type": "transfer"' in block


def test_test_people_can_never_be_examples(tmp_path):
    ledger = generate(MARTA, CFG.seed, CFG.start_date, CFG.months)
    todays = pick_todays(ledger, CFG.seed, 2)
    write_snapshots(ledger, todays, tmp_path)
    test_cases = make_ask_cases(ledger, todays, 1, CFG.seed, ["category_total"])
    with pytest.raises((LeakError, StopIteration)):
        ask_examples(test_cases, tmp_path)


def test_with_examples_adds_the_block_and_nothing_else():
    seen = {}

    class Echo:
        name = "echo"

        def next_turn(self, system, tool_description, messages):
            seen.update(system=system, tool=tool_description, messages=messages)
            return Turn(text="ok")

    model = WithExamples(Echo(), "EXAMPLES ...")
    msgs = [Message(role="user", text="hi")]
    assert model.name == "echo+examples"
    assert model.next_turn("SYSTEM", "TOOL", msgs).text == "ok"
    assert seen == {"system": "SYSTEM\n\nEXAMPLES ...", "tool": "TOOL", "messages": msgs}
