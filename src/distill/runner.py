"""The runner: puts each case to a model and saves everything that happened.

For one case:
  1. build the system prompt (prompt.py) from the case's own snapshot and "today";
  2. send the user's words (an ASK question or a RECORD message);
  3. the agent loop: while the model asks for a query, run it **in the sandbox** on
     that snapshot and send back the rows (or the error). At most 3 queries; a 4th
     request is refused once with "answer now"; if it asks again, the case ends
     without an answer (status "tool_limit");
  4. save one `RunRecord` per case: the final reply exactly as written, every query
     with its result, tokens and time. Scoring (step 6b) reads only these files, so
     results can be re-scored any time without calling a model again.

The runner never judges answers; it only records them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from distill.contestants import Message, Model
from distill.costs import Budget
from distill.data.cases import AskCase, snapshot_name
from distill.data.record_cases import RecordCase
from distill.prompt import MAX_TOOL_CALLS, PROMPT_VERSION, TOOL_DESCRIPTION, build_system_prompt
from distill.sandbox import QueryResult, run_query

LIMIT_NOTE = (
    f"Refused: the limit of {MAX_TOOL_CALLS} queries is reached. "
    "Give your final answer now, using what you already fetched."
)


class ToolCall(BaseModel):
    sql: str
    ok: bool
    result: dict[str, Any]  # what the model was sent back: columns + rows, or the error


class RunRecord(BaseModel):
    """Everything about one case on one model (one line in results/<run>.jsonl)."""

    case_id: str
    task: str  # ask / record
    model: str
    prompt_version: str
    today: date
    status: str  # answered / tool_limit / model_error
    final_text: str  # the model's last reply, unchanged (parsed only by the scorer)
    tool_calls: list[ToolCall]
    input_tokens: int  # all tokens of the case (what it costs without a cache)
    output_tokens: int
    seconds: float
    error: str | None = None
    billed_input_tokens: int = 0  # only turns really sent to the model this time
    billed_output_tokens: int = 0
    cached_turns: int = 0


def tool_result(r: QueryResult) -> dict[str, Any]:
    """What a model is sent back after a query: columns + rows, or the error."""
    if r.ok:
        return {"columns": r.columns, "rows": r.rows, "truncated": r.truncated}
    return {"error": r.error}


def tool_text(result: dict[str, Any]) -> str:
    """The exact text a model sees (training data uses the same, so it matches)."""
    return json.dumps(result, default=str)


def _task(case: AskCase | RecordCase) -> tuple[str, str]:
    if isinstance(case, AskCase):
        return "ask", case.question
    return "record", case.message


def run_case(model: Model, case: AskCase | RecordCase, snapshot_dir: Path) -> RunRecord:
    task, words = _task(case)
    db = snapshot_dir / snapshot_name(case.person, case.today)
    system = build_system_prompt(task, db, case.today)
    messages = [Message(role="user", text=words)]
    calls: list[ToolCall] = []
    tokens_in = tokens_out = billed_in = billed_out = cached = 0
    status, final, error, refused = "answered", "", None, False
    start = time.perf_counter()
    while True:
        try:
            turn = model.next_turn(system, TOOL_DESCRIPTION, messages)
        except Exception as e:  # a model or network failure is recorded, never hidden
            status, error = "model_error", f"{type(e).__name__}: {e}"
            break
        tokens_in += turn.input_tokens
        tokens_out += turn.output_tokens
        if turn.cached:
            cached += 1
        else:
            billed_in += turn.input_tokens
            billed_out += turn.output_tokens
        messages.append(Message(role="assistant", text=turn.text, sql=turn.sql))
        if turn.sql is None:
            final = turn.text
            break
        if len(calls) >= MAX_TOOL_CALLS:
            if refused:  # it was told once and asked again
                status = "tool_limit"
                break
            refused = True
            messages.append(Message(role="tool", text=json.dumps({"error": LIMIT_NOTE})))
            continue
        r = run_query(db, turn.sql)
        result = tool_result(r)
        calls.append(ToolCall(sql=turn.sql, ok=r.ok, result=result))
        messages.append(Message(role="tool", text=tool_text(result)))
    return RunRecord(
        case_id=case.id, task=task, model=model.name, prompt_version=PROMPT_VERSION,
        today=case.today, status=status, final_text=final, tool_calls=calls,
        input_tokens=tokens_in, output_tokens=tokens_out,
        seconds=round(time.perf_counter() - start, 3), error=error,
        billed_input_tokens=billed_in, billed_output_tokens=billed_out, cached_turns=cached,
    )  # fmt: skip


def run_cases(
    model: Model,
    cases: Iterable[AskCase | RecordCase],
    snapshot_dir: Path,
    out_path: Path,
    budget: Budget | None = None,
) -> list[RunRecord]:
    """Run every case and write one JSON line per case to `out_path` (replaced).

    With a `budget`, the run stops before a case that could go over the cap; the
    cases done so far are kept (the summary then shows fewer cases)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out_path.open("w", encoding="utf-8") as f:
        for case in cases:
            if budget is not None and not budget.can_afford_next():
                break
            record = run_case(model, case, snapshot_dir)
            f.write(record.model_dump_json() + "\n")
            f.flush()  # a stopped or crashed run keeps everything paid for so far
            records.append(record)
            if budget is not None:
                budget.add(record.billed_input_tokens, record.billed_output_tokens)
    return records


def load_records(path: Path) -> list[RunRecord]:
    with path.open(encoding="utf-8") as f:
        return [RunRecord.model_validate_json(line) for line in f if line.strip()]
