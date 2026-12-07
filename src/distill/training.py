"""Training data for the fine-tune (step 9): every training case as a full example
conversation, in the chat format mlx-lm trains on.

ASK:    system prompt -> question -> run_query(reference SQL) -> the real result
        (exactly the text the runner sends) -> the final answer JSON
RECORD: system prompt -> message -> the right reply JSON

Rules (the frozen test set must stay untouched):
  - only training people (Lena, Jonas, Sofia, Pieter); never Marta or Tom
  - never the held-out question types (they test generalisation)
  - same system prompt, tool schema and chat format as at test time
  - validation set = each training person's last "today" (whole days, so no
    near-duplicate of a validation example is in training)

One line per example: {"messages": [...], "tools": [...]} -> data/train/{train,valid}.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill.contestants import Message
from distill.contestants.local import to_chat, tools
from distill.data.cases import AskCase, snapshot_name
from distill.data.record_cases import RecordCase
from distill.prompt import build_system_prompt
from distill.runner import tool_result, tool_text
from distill.sandbox import run_query

CHARS_PER_TOKEN = 4  # rough; real token counts come from the tokenizer in step 9


class TrainingLeak(ValueError):
    """A test person or a held-out type reached the training data."""


def _check(case: AskCase | RecordCase) -> None:
    if case.split != "train" or getattr(case, "held_out", False):
        raise TrainingLeak(f"{case.id} must never be trained on")


def ask_example(case: AskCase, snapshot_dir: Path) -> dict[str, Any]:
    _check(case)
    db = snapshot_dir / snapshot_name(case.person, case.today)
    result = run_query(db, case.sql)
    if not result.ok:
        raise RuntimeError(f"{case.id}: reference SQL failed: {result.error}")
    values = case.answer["values"]
    final = {"type": case.answer["type"], "values": values,
             "explanation": f"From the ledger: {', '.join(values)}."}  # fmt: skip
    messages = [
        Message(role="user", text=case.question),
        Message(role="assistant", text="", sql=case.sql),
        Message(role="tool", text=tool_text(tool_result(result))),
        Message(role="assistant", text=json.dumps(final)),
    ]
    system = build_system_prompt("ask", db, case.today)
    return {"messages": to_chat(system, messages), "tools": tools()}


def record_example(case: RecordCase, snapshot_dir: Path) -> dict[str, Any]:
    _check(case)
    db = snapshot_dir / snapshot_name(case.person, case.today)
    messages = [Message(role="user", text=case.message),
                Message(role="assistant", text=json.dumps(case.answer))]  # fmt: skip
    system = build_system_prompt("record", db, case.today)
    return {"messages": to_chat(system, messages), "tools": tools()}


def split_valid(cases: list[AskCase | RecordCase]) -> tuple[list, list]:
    """Validation = each person's last "today" (whole days stay on one side)."""
    last = {}
    for c in cases:
        last[c.person] = max(last.get(c.person, c.today), c.today)
    valid = [c for c in cases if c.today == last[c.person]]
    train = [c for c in cases if c.today != last[c.person]]
    return train, valid


def build(
    ask: list[AskCase], record: list[RecordCase], snapshot_dir: Path
) -> tuple[list[dict], list[dict]]:
    ask_train, ask_valid = split_valid(ask)
    rec_train, rec_valid = split_valid(record)
    train = [ask_example(c, snapshot_dir) for c in ask_train]
    train += [record_example(c, snapshot_dir) for c in rec_train]
    valid = [ask_example(c, snapshot_dir) for c in ask_valid]
    valid += [record_example(c, snapshot_dir) for c in rec_valid]
    return train, valid


def write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                    encoding="utf-8")  # fmt: skip


def size_estimate(examples: list[dict]) -> tuple[int, int]:
    """(average, largest) rough token count per example: memory planning for step 9."""
    sizes = [len(json.dumps(e)) // CHARS_PER_TOKEN for e in examples]
    return (sum(sizes) // len(sizes), max(sizes)) if sizes else (0, 0)
