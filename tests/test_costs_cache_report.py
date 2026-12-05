"""Money safety and the report: prices, the estimate, the hard cap, the response cache
and the results table. No paid API: a scripted model pretends to bill tokens."""

import pytest

from distill.cache import CachedModel, fingerprint
from distill.config import CONFIG_DIR, Price, load_data_config
from distill.contestants import Message, Turn
from distill.costs import (
    FREE,
    Budget,
    PriceMissing,
    estimate,
    price_of,
    refuse_reason,
    usd,
)
from distill.data.cases import load_cases, pick_todays, write_snapshots
from distill.data.ledger import generate
from distill.data.people import PEOPLE
from distill.report import make_report
from distill.runner import run_cases
from distill.scoring import score_run, summarise

ASK = load_cases(CONFIG_DIR.parent / "data" / "cases" / "test.jsonl")
PAID = Price(provider="test", input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    cfg, out = load_data_config(), tmp_path_factory.mktemp("snapshots")
    for person in (p for p in PEOPLE if p.split == "test"):
        ledger = generate(person, cfg.seed, cfg.start_date, cfg.months)
        write_snapshots(ledger, pick_todays(ledger, cfg.seed, cfg.cases.test_todays), out)
    return out


class Billing:
    """Answers at once and 'bills' 1,000 input + 500 output tokens per call."""

    name = "billing"

    def __init__(self) -> None:
        self.calls = 0

    def next_turn(self, system, tool_description, messages):
        self.calls += 1
        return Turn(text='{"type": "money", "values": [1]}', input_tokens=1000, output_tokens=500)


# ---------- prices and the estimate ----------


def test_usd_math():
    assert usd(1_000_000, 0, PAID) == 3.0 and usd(0, 1_000_000, PAID) == 15.0
    assert usd(1000, 500, PAID) == pytest.approx(0.0105)


def test_fakes_are_free_and_unknown_prices_refuse():
    assert price_of("fake-perfect") == FREE
    with pytest.raises(PriceMissing, match="not filled in"):
        price_of("claude")  # null in configs/prices.yaml until step 9
    with pytest.raises(PriceMissing, match="no price"):
        price_of("some-new-model")


def test_estimate_uses_prompt_length_and_turns():
    est = estimate("ask", cases=100, system_prompt_chars=8000, price=PAID)
    per_turn = 8000 // 4 + 600
    assert est.input_tokens == 100 * 3 * per_turn and est.output_tokens == 100 * 3 * 250
    assert est.usd == pytest.approx(usd(est.input_tokens, est.output_tokens, PAID))
    assert estimate("record", 100, 8000, PAID).input_tokens < est.input_tokens


def test_refuse_reason():
    cheap, dear = estimate("ask", 10, 8000, PAID), estimate("ask", 10_000, 8000, PAID)
    assert "needs --max-usd" in refuse_reason(cheap, PAID, None)
    assert "above --max-usd" in refuse_reason(dear, PAID, 1.0)
    assert refuse_reason(cheap, PAID, 5.0) is None
    assert refuse_reason(dear, FREE, None) is None  # free models need no cap


# ---------- the hard cap ----------


def test_budget_stops_before_going_over(snapshots, tmp_path):
    """Each case costs $0.0105; a $0.025 cap allows 2 cases, never a 3rd."""
    budget = Budget(max_usd=0.025, price=PAID)
    records = run_cases(Billing(), ASK[:10], snapshots, tmp_path / "r.jsonl", budget)
    assert len(records) == 2 and budget.spent <= 0.025
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2  # kept on disk


def test_no_budget_runs_everything(snapshots, tmp_path):
    assert len(run_cases(Billing(), ASK[:5], snapshots, tmp_path / "r.jsonl")) == 5


# ---------- the response cache ----------


def test_cache_pays_once(snapshots, tmp_path):
    model = Billing()
    cached = CachedModel(model, tmp_path / "cache")
    first = run_cases(cached, ASK[:4], snapshots, tmp_path / "a.jsonl", Budget(1.0, PAID))
    budget = Budget(1.0, PAID)
    second = run_cases(cached, ASK[:4], snapshots, tmp_path / "b.jsonl", budget)
    assert model.calls == 4 and (cached.hits, cached.misses) == (4, 4)
    assert [r.final_text for r in first] == [r.final_text for r in second]
    assert all(r.cached_turns == 1 and r.billed_input_tokens == 0 for r in second)
    assert all(r.input_tokens == 1000 for r in second)  # true cost is still recorded
    assert budget.spent == 0.0
    assert not list((tmp_path / "cache").rglob("*.tmp"))  # no half-written files


def test_fingerprint_changes_with_any_detail():
    msgs = [Message(role="user", text="How much on Cafes last month?")]
    base = fingerprint("m", "system", "tool", msgs)
    assert base == fingerprint("m", "system", "tool", list(msgs))
    assert base != fingerprint("m", "system.", "tool", msgs)  # one character of the prompt
    assert base != fingerprint("m2", "system", "tool", msgs)  # another model
    assert base != fingerprint("m", "system", "tool", [Message(role="user", text="How much?")])


# ---------- cost in the summary, and the report ----------


def test_summary_cost_and_report(snapshots, tmp_path):
    cases = {c.id: c for c in ASK[:6]}
    records = run_cases(Billing(), ASK[:6], snapshots, tmp_path / "r.jsonl")
    summary = summarise(score_run(records, cases), records, PAID)
    cost = summary["cost_usd"]
    assert cost["total"] == pytest.approx(6 * 0.0105) and cost["billed"] == cost["total"]
    assert cost["per_1000_cases"] == pytest.approx(10.5)
    k = summary["accuracy"]["k"]
    assert cost["per_correct"] == (pytest.approx(cost["total"] / k) if k else None)
    unknown = summarise(score_run(records, cases), records, None)["cost_usd"]
    assert unknown == {"total": None, "billed": None, "per_1000_cases": None, "per_correct": None}

    better = {**summary, "model": "better", "accuracy": {**summary["accuracy"], "rate": 1.0}}
    text = make_report([summary, better, {**summary, "model": "nocost", "cost_usd": unknown}])
    rows = [line for line in text.splitlines() if line.startswith("| ")][1:]
    assert rows[0].startswith("| better |")  # best accuracy first
    assert "$10.5000" in text or "$10.50" in text
    assert "| – | – |" in rows[-1] or rows[-1].endswith("| – | – |")
    assert "RECORD" not in text  # no RECORD runs given
    assert "No scored runs" in make_report([])
