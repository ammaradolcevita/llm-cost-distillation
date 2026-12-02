"""Tests for the answer picker, the dataset builder and the writer prompt.
No model is called: these tests check the code that decides the right answers."""

import random
from datetime import date, timedelta
from decimal import Decimal

from distill.dataset import build, case_key, load, save
from distill.picker import make_case, past_date
from distill.schemas import Expense
from distill.writer_prompt import build_writer_prompt


def test_same_seed_gives_same_cases():
    a, _ = build("record", n_test=20, n_train=30)
    b, _ = build("record", n_test=20, n_train=30)
    assert [c.model_dump() for c in a] == [c.model_dump() for c in b]


def test_train_and_test_never_share_a_case():
    train, test = build("record", n_test=300, n_train=2000)
    assert len(test) == 300 and len(train) == 2000
    assert not {case_key(c) for c in train} & {case_key(c) for c in test}


def test_answers_fit_the_schema():
    train, test = build("record", n_test=100, n_train=100)
    for c in train + test:
        Expense.model_validate(c.answer)


def test_past_dates_follow_the_rules():
    rng = random.Random(2)
    today = date(2026, 12, 2)
    for _ in range(500):
        d, words = past_date(rng, today)
        assert d <= today
        if words == "yesterday":
            assert d == today - timedelta(days=1)
        if words.startswith("on ") and words[3:].endswith("day"):
            assert 1 <= (today - d).days <= 7
            assert d.strftime("%A") == words[3:]


def test_money_is_decimal_with_two_places():
    _, test = build("record", n_test=200, n_train=10)
    for c in test:
        amount = Expense.model_validate(c.answer).amount
        assert amount == amount.quantize(Decimal("0.01"))


def test_save_and_load_round_trip(tmp_path):
    _, test = build("record", n_test=10, n_train=10)
    path = tmp_path / "t.jsonl"
    save(test, path)
    assert [c.model_dump() for c in load(path)] == [c.model_dump() for c in test]


def test_writer_prompt_has_amount_date_and_payment_rule():
    rng = random.Random(3)
    for _ in range(100):
        case = make_case("record", "test", 0, rng)
        prompt = build_writer_prompt(case)
        assert case.brief["amount_words"] in prompt
        assert case.brief["date_words"] in prompt
        assert ("How it was paid" in prompt) == ("account_words" in case.brief)
