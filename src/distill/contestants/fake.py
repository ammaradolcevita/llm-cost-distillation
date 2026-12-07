"""Fake models: a few lines of code that pretend to be a model, with answers we know.

They test our own runner and (in step 6b) our grader, at $0 and in a second:

  perfect       runs the case's reference SQL, then answers with what it fetched
                (RECORD: replies with the right answer) -> the score must be 100%
  broken        replies with no JSON at all             -> must score 0%, as "format"
  rule_breaker  keeps asking for queries forever        -> the runner must stop it at 3

They are not AIs. See obsidian question "why a fake model".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill.contestants import Message, Turn
from distill.data.cases import snapshot_name
from distill.prompt import build_system_prompt


class _Fake:
    name = "fake"

    def __init__(self, cases: list[Any], snapshot_dir: Path) -> None:
        # The fake recognises a case by its whole prompt + the user's words. The words
        # alone are not enough: "...last month?" is asked on several different days.
        # A wrapper may add text after the prompt (C3+ examples), so the prompt is
        # matched by its start.
        self.cases: dict[str, list[tuple[str, Any]]] = {}
        for c in cases:
            task, words = ("ask", c.question) if hasattr(c, "question") else ("record", c.message)
            db = snapshot_dir / snapshot_name(c.person, c.today)
            self.cases.setdefault(words, []).append((build_system_prompt(task, db, c.today), c))

    def case_for(self, system: str, messages: list[Message]) -> Any:
        for prompt, case in self.cases[messages[0].text]:
            if system.startswith(prompt):
                return case
        raise KeyError(messages[0].text)


class PerfectFake(_Fake):
    name = "fake-perfect"

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        case = self.case_for(system, messages)
        if hasattr(case, "message"):  # RECORD: no lookup needed, reply right away
            return Turn(text=json.dumps(case.answer))
        if messages[-1].role == "user":  # ASK, first turn: run the reference SQL
            return Turn(sql=case.sql)
        result = json.loads(messages[-1].text)  # ASK, second turn: answer from the rows
        table = case.answer["type"] == "table"
        values = result["rows"] if table else result["rows"][0]
        return Turn(text=json.dumps({
            "type": case.answer["type"], "values": values,
            "explanation": "From the ledger." if table
            else f"From the ledger: {', '.join(map(str, values))}.",
        }))  # fmt: skip


class BrokenFake(_Fake):
    name = "fake-broken"

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        return Turn(text="I think it was about 40 euros, roughly.")


class RuleBreakerFake(_Fake):
    name = "fake-rule-breaker"

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        return Turn(sql="SELECT count(*) FROM v_spending")


FAKES = {m.name: m for m in (PerfectFake, BrokenFake, RuleBreakerFake)}
