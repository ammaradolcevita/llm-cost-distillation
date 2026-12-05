"""Response cache: never pay twice for exactly the same request.

A wrapper around any contestant. Before calling the model it builds a fingerprint
(a SHA-256 hash) of everything the model would see: its name, the system prompt,
the tool description and the whole conversation. If a saved reply with that
fingerprint exists in cache/<model>/, it is returned for free; otherwise the model
is called and its reply saved.

Same request -> same fingerprint -> same saved reply. Change one character of the
prompt and the fingerprint changes, so a new prompt is never answered from an old
one. Models run at temperature 0, so reusing a reply does not change results.
The cache/ folder is git-ignored (it is a local copy, rebuilt by running again).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from distill.contestants import Message, Model, Turn


def fingerprint(model: str, system: str, tool_description: str, messages: list[Message]) -> str:
    payload = json.dumps(
        {"model": model, "system": system, "tool": tool_description,
         "messages": [m.model_dump() for m in messages]},
        sort_keys=True, ensure_ascii=False,
    )  # fmt: skip
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CachedModel:
    def __init__(self, model: Model, cache_dir: Path) -> None:
        self.model = model
        self.name = model.name
        self.dir = cache_dir / model.name
        self.hits = self.misses = 0

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        key = fingerprint(self.name, system, tool_description, messages)
        path = self.dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return Turn.model_validate_json(path.read_text(encoding="utf-8")).model_copy(
                update={"cached": True}
            )
        turn = self.model.next_turn(system, tool_description, messages)
        self.misses += 1
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")  # write, then rename: never a half-written file
        tmp.write_text(turn.model_dump_json(), encoding="utf-8")
        tmp.replace(path)
        return turn
