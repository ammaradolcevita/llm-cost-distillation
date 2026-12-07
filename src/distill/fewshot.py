"""C3+: the same model, with a few worked examples in the prompt ("few-shot").

Why: if a handful of examples already gets the small model most of the way, training
(step 9) is not worth it. If not, the fine-tune has to earn its place.

The examples come **only from training people** (never Marta or Tom) and never from
held-out question types, so no exam answer leaks into the prompt. Each ASK example
shows the whole path: question -> the reference SQL -> its real result (run through
the sandbox) -> the final answer. RECORD examples show message -> reply.

`WithExamples` wraps any contestant: same system prompt, plus the examples block.
"""

from __future__ import annotations

import json
from pathlib import Path

from distill.contestants import Message, Model, Turn
from distill.data.cases import AskCase, snapshot_name
from distill.data.record_cases import RecordCase
from distill.sandbox import run_query

# One example per type: a spread of skills, chosen once (not tuned on the test set).
ASK_TYPES = ("category_total", "merchant_total", "merchant_count", "last_purchase",
             "biggest_purchase", "trip_total", "item_group_total", "note_merchant")  # fmt: skip
RECORD_KINDS = ("expense_yesterday", "expense_account", "cash_withdrawal", "foreign",
                "ask_eur_amount")  # fmt: skip
HEADER = ("EXAMPLES (from other people's ledgers: their names, dates and amounts are not "
          "yours; follow the method, not the numbers)")  # fmt: skip


class LeakError(ValueError):
    """An example came from a test person or a held-out type."""


def _check(case: AskCase | RecordCase) -> None:
    if case.split != "train" or getattr(case, "held_out", False):
        raise LeakError(f"{case.id} may not be an example (test person or held-out type)")


def ask_examples(cases: list[AskCase], snapshot_dir: Path) -> str:
    """The first training case of each chosen type, with its real query result."""
    blocks = [HEADER]
    for n, qtype in enumerate(ASK_TYPES, start=1):
        case = next(c for c in cases if c.qtype == qtype and c.split == "train")
        _check(case)
        result = run_query(snapshot_dir / snapshot_name(case.person, case.today), case.sql)
        if not result.ok:
            raise RuntimeError(f"example {case.id}: {result.error}")
        values = case.answer["values"]
        answer = {"type": case.answer["type"], "values": values,
                  "explanation": f"From the ledger: {', '.join(values)}."}  # fmt: skip
        blocks.append(
            f"Example {n} (today: {case.today})\n"
            f"User: {case.question}\n"
            f"run_query: {case.sql}\n"
            f"Result: {json.dumps(result.rows, default=str)}\n"
            f"Final answer: {json.dumps(answer)}"
        )
    return "\n\n".join(blocks)


def record_examples(cases: list[RecordCase]) -> str:
    blocks = [HEADER]
    for n, kind in enumerate(RECORD_KINDS, start=1):
        case = next(c for c in cases if c.kind == kind and c.split == "train")
        _check(case)
        blocks.append(
            f"Example {n} (today: {case.today}; default account: {case.default_account})\n"
            f"User: {case.message}\n"
            f"Reply: {json.dumps(case.answer)}"
        )
    return "\n\n".join(blocks)


class WithExamples:
    """Any contestant + an examples block at the end of the system prompt."""

    def __init__(self, model: Model, examples: str) -> None:
        self.model = model
        self.examples = examples
        self.name = f"{model.name}+examples"

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        return self.model.next_turn(f"{system}\n\n{self.examples}", tool_description, messages)
