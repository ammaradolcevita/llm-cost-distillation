"""The local contestant: a small open model on this Mac, run with Apple's MLX.

Three parts, so most of it can be tested without the model:
  to_chat()      our conversation -> the standard chat format (system / user /
                 assistant with tool_calls / tool), the one models are trained on
  parse_reply()  the model's raw text -> a Turn: "run this SQL" or a final reply
  LocalModel     loads the weights with mlx-lm and generates (temperature 0)

Qwen-style models write a tool call as
    <tool_call>{"name": "run_query", "arguments": {"sql": "SELECT ..."}}</tool_call>
and may first "think" inside <think>...</think>; thinking is switched off and, if it
appears anyway, removed before parsing. A broken tool call is kept as plain text, so
the grader counts it as a format error instead of the runner guessing.

Safety: weights are loaded only from a local folder (safetensors); no remote code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from distill.contestants import Message, Turn
from distill.prompt import TOOL_NAME, tool_schema

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def tools() -> list[dict]:
    """The tool list in the OpenAI-style format chat templates expect."""
    return [{"type": "function", "function": tool_schema()}]


def to_chat(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    chat: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "user":
            chat.append({"role": "user", "content": m.text})
        elif m.role == "assistant" and m.sql is not None:
            chat.append({"role": "assistant", "content": m.text, "tool_calls": [
                {"type": "function",
                 "function": {"name": TOOL_NAME, "arguments": {"sql": m.sql}}}]})  # fmt: skip
        elif m.role == "assistant":
            chat.append({"role": "assistant", "content": m.text})
        else:
            chat.append({"role": "tool", "name": TOOL_NAME, "content": m.text})
    return chat


def parse_reply(raw: str) -> Turn:
    """Model text -> Turn. The first valid run_query call wins (one query per turn)."""
    text = _THINK.sub("", raw).strip()
    for block in _TOOL_CALL.findall(text):
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        args = call.get("arguments") if isinstance(call, dict) else None
        if isinstance(args, str):  # some models send the arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        if call.get("name") == TOOL_NAME and isinstance(args, dict) and args.get("sql"):
            before = text[: text.find("<tool_call>")].strip()
            return Turn(text=before, sql=str(args["sql"]))
    return Turn(text=text)


class LocalModel:
    """A model folder on disk (MLX format), run greedily (temperature 0)."""

    def __init__(self, model_dir: Path, max_tokens: int = 1024) -> None:
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"no model in {model_dir} (config.json missing)")
        if list(model_dir.glob("*.bin")) or list(model_dir.glob("*.pt")):
            raise ValueError("refusing pickle weights (.bin/.pt); use safetensors only")
        self.name = f"local-{model_dir.name}"
        self.dir = model_dir
        self.max_tokens = max_tokens
        self._model = self._tokenizer = None

    def _load(self) -> None:
        from mlx_lm import load  # imported here: tests and CI never need MLX

        self._model, self._tokenizer = load(str(self.dir))

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn:
        if self._model is None:
            self._load()
        from mlx_lm import generate

        prompt = self._tokenizer.apply_chat_template(
            to_chat(system, messages), tools=tools(), add_generation_prompt=True,
            tokenize=False, enable_thinking=False,
        )  # fmt: skip
        raw = generate(self._model, self._tokenizer, prompt=prompt, max_tokens=self.max_tokens)
        turn = parse_reply(raw)
        return turn.model_copy(update={
            "input_tokens": len(self._tokenizer.encode(prompt)),
            "output_tokens": len(self._tokenizer.encode(raw)),
        })  # fmt: skip
