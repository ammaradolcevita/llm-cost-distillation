"""Money: what a run costs, an estimate before it starts, and a hard spending cap.

  price_of(model)       USD per 1M input/output tokens (configs/prices.yaml);
                        fake models cost 0; a missing price refuses a paid run
  usd(tokens, price)    the cost of some tokens
  estimate(...)         a deliberately rough upper estimate before a run, from the
                        prompt length and typical turns (assumptions below)
  Budget                the hard cap during a run (`--max-usd`): counts only tokens
                        really billed (cache hits are free) and stops the run when the
                        next case could go over the cap

Costs are always calculated by code from measured tokens, never by a model.
"""

from __future__ import annotations

from dataclasses import dataclass

from distill.config import Price, load_prices

CHARS_PER_TOKEN = 4  # rough rule for English text; real counts come from the API
# Typical turns per case (each turn re-sends the whole conversation so far):
# ASK = 2 queries + 1 answer; RECORD = 1 reply, sometimes after 1 query.
TURNS = {"ask": 3, "record": 2}
EXTRA_INPUT_PER_TURN = 600  # tokens of query results + earlier turns, on average
OUTPUT_PER_TURN = 250  # tokens the model writes per turn (SQL or the answer)

FREE = Price(provider="fake", input_usd_per_mtok=0, output_usd_per_mtok=0)


class PriceMissing(RuntimeError):
    """The model's price is not filled in: a paid run must not start."""


def price_of(model: str) -> Price:
    if model.startswith("fake"):
        return FREE
    prices = load_prices().models
    if model not in prices:
        raise PriceMissing(f"no price for {model!r} in configs/prices.yaml")
    price = prices[model]
    if price.input_usd_per_mtok is None or price.output_usd_per_mtok is None:
        raise PriceMissing(f"the price of {model!r} is not filled in (configs/prices.yaml)")
    return price


def usd(input_tokens: int, output_tokens: int, price: Price) -> float:
    return (
        input_tokens * (price.input_usd_per_mtok or 0)
        + output_tokens * (price.output_usd_per_mtok or 0)
    ) / 1_000_000


@dataclass
class Estimate:
    cases: int
    input_tokens: int
    output_tokens: int
    usd: float


def estimate(task: str, cases: int, system_prompt_chars: int, price: Price) -> Estimate:
    """Rough cost before a run. Stated assumptions, not a promise; the cap is the guard."""
    turns = TURNS[task]
    per_turn_input = system_prompt_chars // CHARS_PER_TOKEN + EXTRA_INPUT_PER_TURN
    tokens_in = cases * turns * per_turn_input
    tokens_out = cases * turns * OUTPUT_PER_TURN
    return Estimate(cases, tokens_in, tokens_out, usd(tokens_in, tokens_out, price))


def refuse_reason(est: Estimate, price: Price, max_usd: float | None) -> str | None:
    """Why a run must not start (None = it may start). Called before every run."""
    paid = bool(price.input_usd_per_mtok or price.output_usd_per_mtok)
    if paid and max_usd is None:
        return "a paid run needs --max-usd (the most you allow it to spend)"
    if max_usd is not None and est.usd > max_usd:
        return f"the estimate ${est.usd:.2f} is above --max-usd ${max_usd:.2f}"
    return None


@dataclass
class Budget:
    """The hard cap. `spent` counts only billed tokens (not cache hits)."""

    max_usd: float
    price: Price
    spent: float = 0.0
    biggest_case: float = 0.0  # the most one case has cost so far

    def add(self, billed_input: int, billed_output: int) -> None:
        cost = usd(billed_input, billed_output, self.price)
        self.spent += cost
        self.biggest_case = max(self.biggest_case, cost)

    def can_afford_next(self) -> bool:
        """Stop before a case that could push the total over the cap."""
        return self.spent + self.biggest_case <= self.max_usd
