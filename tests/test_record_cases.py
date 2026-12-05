"""RECORD cases: every right reply fits the shape, uses only names that exist in that
person's database, and matches what the message says (dates, amounts, accounts).
The frozen RECORD test set is committed and still matches the generator."""

import re
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from distill.config import CONFIG_DIR, load_data_config
from distill.data.cases import MONTHS, FrozenTestSetError, to_jsonl
from distill.data.ledger import generate, write_duckdb
from distill.data.people import PEOPLE
from distill.data.record_cases import (
    CASE_KINDS,
    EUR_PER,
    WEEKDAYS,
    build_all_record,
    load_record_cases,
    save_record_cases,
)
from distill.sandbox import run_query
from distill.schemas import Reply

COMMITTED = CONFIG_DIR.parent / "data" / "cases" / "record_test.jsonl"
REPLY = TypeAdapter(Reply)
CFG = load_data_config()


@pytest.fixture(scope="module")
def built():
    return build_all_record(CFG)


@pytest.fixture(scope="module")
def names(tmp_path_factory):
    """Per person: the account and category names, read from their database through the
    sandbox (the same way a model sees them), and the default account."""
    out = {}
    for person in PEOPLE:
        db = tmp_path_factory.mktemp("db") / f"{person.key}.duckdb"
        write_duckdb(generate(person, CFG.seed, CFG.start_date, CFG.months), db)
        accounts = run_query(db, "SELECT name, is_default_expense FROM v_accounts").rows
        categories = run_query(db, "SELECT name, parent FROM v_categories").rows
        out[person.key] = {
            "accounts": {a for a, _ in accounts},
            "default": next(a for a, d in accounts if d),
            "leaves": {c for c, parent in categories if parent is not None}
            | {c for c, _ in categories if c not in {p for _, p in categories}},
        }
    return out


def _tx(case):
    return case.answer["transaction"]


def test_same_seed_same_cases(built):
    again = build_all_record(CFG)
    assert to_jsonl(built[0]) == to_jsonl(again[0]) and to_jsonl(built[1]) == to_jsonl(again[1])


def test_split_by_person_and_sizes(built):
    train, test = built
    test_people = {p.key for p in PEOPLE if p.split == "test"}
    assert {c.person for c in test} == test_people
    assert not {c.person for c in train} & test_people
    assert len(test) == 120 and len(train) == 384
    assert {c.kind for c in test} == {c.kind for c in train} == set(CASE_KINDS)
    assert len({c.id for c in train + test}) == len(train) + len(test)


def test_about_one_in_six_should_ask(built):
    for cases in built:
        share = sum(c.answer["action"] == "ask" for c in cases) / len(cases)
        assert 0.1 <= share <= 0.25


def test_every_answer_fits_the_reply_shape(built):
    for c in built[0] + built[1]:
        REPLY.validate_python(c.answer)


def test_names_exist_in_the_persons_database(built, names):
    """Accounts and categories are real names from that person's v_accounts and
    v_categories, and categories are leaves (the most specific one)."""
    for c in built[0] + built[1]:
        n = names[c.person]
        assert c.default_account == n["default"], c.id
        if c.answer["action"] == "ask":
            continue
        tx = _tx(c)
        assert tx["account"] in n["accounts"], c.id
        if tx["type"] == "transfer":
            assert tx["to_account"] in n["accounts"] and tx["category"] is None, c.id
        else:
            assert tx["category"] in n["leaves"], (c.id, tx["category"])


def test_dates_match_the_words(built):
    for c in built[0] + built[1]:
        if c.answer["action"] == "ask":
            continue
        day = _tx(c)["date"]
        back = (c.today - type(c.today).fromisoformat(day)).days
        assert 0 <= back <= 40, c.id
        if "yesterday" in c.message:
            assert back == 1, c.id
        elif m := re.search(r"on (\w+day)\b", c.message):
            assert 2 <= back <= 6 and WEEKDAYS[(c.today - timedelta(back)).weekday()] == m[1]
        elif m := re.search(r"on (\d+) (\w+)", c.message):
            d = c.today - timedelta(back)
            assert (d.day, MONTHS[d.month - 1]) == (int(m[1]), m[2]) and back >= 7, c.id
        else:
            assert back == 0, c.id  # "today" or no date at all


def test_message_holds_the_facts(built):
    """The amount, merchant, account and note in the reply are all said in the message."""
    for c in built[0] + built[1]:
        if c.answer["action"] == "ask":
            continue
        tx = _tx(c)
        if tx["units"]:
            assert f"{tx['units']} {tx['unit']}" in c.message and tx["amount_eur"] in c.message
        else:
            assert tx["amount_eur"] in c.message, c.id
        if tx["merchant"]:
            assert tx["merchant"] in c.message, c.id
        if tx["note"]:
            assert tx["note"] in c.message, c.id
        if tx["account"] != c.default_account:
            assert tx["account"] in c.message, c.id


def test_should_ask_messages_really_lack_the_fact(built):
    for c in built[0] + built[1]:
        if c.kind == "ask_amount":
            assert c.answer == {"action": "ask", "missing": "amount"}
            assert not re.search(r"\d+\.\d\d", c.message), c.id  # no amount at all
        elif c.kind == "ask_eur_amount":
            assert c.answer == {"action": "ask", "missing": "eur_amount"}
            assert "EUR" not in c.message and re.search(r"(GBP|USD|CHF)", c.message), c.id


def test_foreign_euro_amount_is_plausible(built):
    for c in built[0] + built[1]:
        if c.kind == "foreign":
            tx = _tx(c)
            rate = Decimal(tx["amount_eur"]) / Decimal(tx["units"])
            assert abs(rate / EUR_PER[tx["unit"]] - 1) <= Decimal("0.03"), c.id


def test_refund_returns_a_real_earlier_purchase(built):
    ledgers = {p.key: generate(p, CFG.seed, CFG.start_date, CFG.months) for p in PEOPLE}
    for c in built[0] + built[1]:
        if c.kind == "refund":
            tx = _tx(c)
            assert any(
                t.merchant == tx["merchant"]
                and str(t.amount) == tx["amount_eur"]
                and t.day.isoformat() < tx["date"]
                for t in ledgers[c.person].txs
            ), c.id


def test_frozen_record_test_set_cannot_change(built, tmp_path: Path):
    train, test = built
    save_record_cases(train, test, tmp_path)
    changed = [test[0].model_copy(update={"message": "edited"}), *test[1:]]
    with pytest.raises(FrozenTestSetError):
        save_record_cases(train, changed, tmp_path)


def test_committed_record_test_set_matches_the_generator(built):
    assert COMMITTED.exists(), "run `uv run distill make-cases` and commit record_test.jsonl"
    assert COMMITTED.read_text(encoding="utf-8") == to_jsonl(built[1])
    assert len(load_record_cases(COMMITTED)) == 120
