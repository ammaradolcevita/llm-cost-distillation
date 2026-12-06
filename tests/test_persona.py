"""Persona questions: every label is complete and valid, every answer is computed twice
(Python and SQL agree), the frozen persona files match, and the grader honours
fields a message leaves open."""

import json

import pytest

from distill.config import CONFIG_DIR, load_data_config
from distill.data.cases import load_cases, to_jsonl
from distill.data.ledger import generate
from distill.data.people import NAME_SETS, PEOPLE
from distill.data.persona import (
    Spec,
    build_persona,
    load_persona,
    persona_snapshots,
    python_answer,
    sql_for,
    unanswerable_jsonl,
)
from distill.data.record_cases import load_record_cases
from distill.runner import RunRecord
from distill.sandbox import run_query
from distill.scoring import score_record

ROOT = CONFIG_DIR.parent
CASES = ROOT / "data" / "cases"
CFG = load_data_config()
QUESTIONS, LABELS = load_persona(ROOT / "data" / "human")


@pytest.fixture(scope="module")
def ledgers():
    return {p.key: generate(p, CFG.seed, CFG.start_date, CFG.months)
            for p in PEOPLE if p.split == "test"}  # fmt: skip


@pytest.fixture(scope="module")
def built(ledgers):
    return build_persona(QUESTIONS, LABELS, ledgers)


def test_every_question_has_exactly_one_label_of_its_kind():
    ask, record = LABELS
    assert {q.id for q in QUESTIONS if q.kind == "ask"} == set(ask)
    assert {q.id for q in QUESTIONS if q.kind == "record"} == set(record)


def test_python_and_sql_agree_on_every_labelled_part(ledgers, tmp_path):
    """Two independent calculations of every right answer (the D42 rule)."""
    persona_snapshots(ledgers, tmp_path)
    person = {q.id: q.person for q in QUESTIONS}
    checked = 0
    for qid, parts in LABELS[0].items():
        ledger = ledgers[person[qid]]
        for spec in (p for p in parts if isinstance(p, Spec)):
            result = run_query(tmp_path / f"{ledger.person.key}_2026-11-30.duckdb",
                               sql_for(spec, ledger))  # fmt: skip
            assert result.ok, (qid, result.error)
            assert str(result.rows[0][0]) == str(python_answer(spec, ledger)), qid
            checked += 1
    assert checked >= 40


def test_specs_only_use_names_from_that_persons_app(ledgers):
    person = {q.id: q.person for q in QUESTIONS}
    for qid, parts in LABELS[0].items():
        ledger = ledgers[person[qid]]
        names = set(NAME_SETS[ledger.person.names].values())
        merchants = {t.merchant for t in ledger.txs}
        accounts = {a.name for a in ledger.person.accounts.values()}
        trips = {t.key for t in ledger.person.trips} | {d.key for d in ledger.person.day_trips}
        for spec in (p for p in parts if isinstance(p, Spec)):
            for m in spec.merchant + spec.not_merchant:
                assert m in merchants, (qid, m)
            for c in (spec.category, spec.top_category, spec.not_category):
                assert c is None or c in names, (qid, c)
            assert spec.account is None or spec.account in accounts, qid
            assert spec.trip is None or spec.trip in trips, qid


def test_record_labels_use_real_names(ledgers):
    person = {q.id: q.person for q in QUESTIONS}
    for qid, label in LABELS[1].items():
        p = ledgers[person[qid]].person
        assert label.account in {a.name for a in p.accounts.values()}, qid
        assert label.category in set(NAME_SETS[p.names].values()), qid
        assert set(label.unscored) <= {"note", "merchant", "account", "category", "date"}, qid


def test_counts_and_honest_source(built):
    ask, record, skipped = built
    assert len(ask) + len(skipped) == 45 and len(record) == 12
    assert all(c.params["source"] == "persona-claude" for c in ask + record)
    assert all(s.reasons for s in skipped)  # every unanswerable question says why


def test_market_days_are_not_purchases(ledgers):
    """One market visit can be several purchases: 'how many Saturdays' counts days."""
    marta = ledgers["marta"]
    spec = {"of": "spending", "merchant": ["Mercado de Campo de Ourique"]}
    days = python_answer(Spec(**spec, what="days"), marta)
    purchases = python_answer(Spec(**spec, what="count"), marta)
    assert 0 < days < purchases


def test_committed_persona_files_match_the_builder(built):
    ask, record, skipped = built
    assert (CASES / "persona_test.jsonl").read_text(encoding="utf-8") == to_jsonl(ask)
    assert (CASES / "persona_record_test.jsonl").read_text(encoding="utf-8") == to_jsonl(record)
    unanswerable = (CASES / "persona_unanswerable.jsonl").read_text(encoding="utf-8")
    assert unanswerable == unanswerable_jsonl(skipped)
    assert len(load_cases(CASES / "persona_test.jsonl")) == len(ask)
    assert len(load_record_cases(CASES / "persona_record_test.jsonl")) == 12


def test_grader_skips_fields_the_message_leaves_open(built):
    """h055 'kruitvat ... with card': merchant spelling and which card stay open."""
    case = next(c for c in built[1] if c.id == "per-h055")
    tx = dict(case.answer["transaction"], merchant="kruitvat", account="Visa card")
    record = RunRecord(
        case_id=case.id, task="record", model="t", prompt_version="v1", today=case.today,
        status="answered", final_text=json.dumps({"action": "record", "transaction": tx}),
        tool_calls=[], input_tokens=0, output_tokens=0, seconds=0.0,
    )  # fmt: skip
    s = score_record(case, record)
    assert s.correct and "merchant" not in s.fields and "account" not in s.fields
    wrong = dict(tx, category="Gadgets")
    s = score_record(case, record.model_copy(update={"final_text": json.dumps(
        {"action": "record", "transaction": wrong})}))  # fmt: skip
    assert not s.correct and s.detail == "category"
