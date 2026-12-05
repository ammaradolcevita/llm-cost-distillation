"""The one shape every contestant follows: fake, local (MLX), Claude, Ergo.

A conversation is a list of `Message`s. The runner asks the model for its next
`Turn`: either a request to run one SQL query (`sql`), or a final reply (`text`).
Each real provider (Anthropic, Bedrock, the local server) gets a small adapter that
turns this into its own API format, so the runner never changes.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    text: str = ""  # user words, assistant words, or the tool result as JSON
    sql: str | None = None  # assistant: the query it asked to run


class Turn(BaseModel):
    """One answer from the model: a query to run, or the final reply."""

    text: str = ""
    sql: str | None = None  # set = "please run this query"
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False  # True: served from the response cache (no new cost)


class Model(Protocol):
    name: str

    def next_turn(self, system: str, tool_description: str, messages: list[Message]) -> Turn: ...
