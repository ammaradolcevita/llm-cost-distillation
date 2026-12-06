"""Human questions: the brief tells the truth about the data, gives away no answers,
and the questions file is checked strictly."""

from pathlib import Path

import pytest

from distill.config import CONFIG_DIR, load_data_config
from distill.data.human import (
    HUMAN_TODAY,
    HumanFileError,
    load_human_questions,
    make_brief,
)
from distill.data.ledger import generate
from distill.data.people import NAME_SETS, PEOPLE

ROOT = CONFIG_DIR.parent
CFG = load_data_config()
TEST_PEOPLE = [p for p in PEOPLE if p.split == "test"]


@pytest.fixture(scope="module")
def ledgers():
    return [generate(p, CFG.seed, CFG.start_date, CFG.months) for p in TEST_PEOPLE]


@pytest.fixture(scope="module")
def brief(ledgers):
    return make_brief(ledgers)


def test_today_is_the_last_day_of_the_data(ledgers):
    assert all(ledger.end == HUMAN_TODAY for ledger in ledgers)
    assert "Monday 30 November 2026" in make_brief(ledgers)


def test_every_fact_in_the_brief_is_in_the_data(ledgers, brief):
    for ledger in ledgers:
        p, names = ledger.person, NAME_SETS[ledger.person.names]
        merchants = {t.merchant for t in ledger.txs}
        for bill in p.bills:
            assert bill.merchant in merchants and bill.merchant in brief
        for trip in p.trips + p.day_trips:
            assert trip.place in brief and trip.key in {t.trip for t in ledger.txs}
        for e in p.events:
            assert e.merchant in brief and (e.note is None or e.note in brief)
        for account in p.accounts.values():
            assert account.name in brief
        assert all(names[t.category] in brief for t in ledger.txs)


def test_only_test_people_and_no_hidden_labels_or_totals(brief):
    for p in PEOPLE:
        assert (p.name in brief) == (p.split == "test")
    for hidden in ("true_group", "refund_of", "_transactions", "fruit_veg"):
        assert hidden not in brief
    # No answers given away: the only euro amounts are the fixed bills (table rows).
    for line in brief.splitlines():
        if "€" in line:
            assert line.startswith("| ") or "€0" in line, line


def test_committed_brief_matches_the_generator(brief):
    """docs/human-questions.md is what friends read: it must be the current data."""
    assert (ROOT / "docs" / "human-questions.md").read_text(encoding="utf-8") == brief


def test_questions_file_is_valid_and_honestly_labelled():
    qs = load_human_questions(ROOT / "data" / "human" / "questions.csv")
    assert len(qs) == 57 and {q.source for q in qs} == {"persona-claude"}


def _csv(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "q.csv"
    path.write_text("id,author,source,person,kind,text\n" + body, encoding="utf-8")
    return path


def test_questions_file_reads_well_formed_rows(tmp_path):
    rows = (
        "h001,A,human,marta,ask,how much on cafes last month\n"
        'h002,B,persona-claude,tom,record,"albert heijn 23,40 yesterday"\n'
    )
    path = _csv(tmp_path, rows)
    qs = load_human_questions(path)
    assert [q.id for q in qs] == ["h001", "h002"] and qs[1].text == "albert heijn 23,40 yesterday"


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ("h001,A,human,lena,ask,hi\n", "line 2"),  # a training person
        ("h001,A,human,tom,chat,hi\n", "line 2"),  # unknown kind
        ("h001,Ammar,human,tom,ask,hi\n", "line 2"),  # authors stay anonymous: one letter
        ("h001,A,human,tom,ask,\n", "line 2"),  # empty question
        ("h001,A,friend,tom,ask,hi\n", "line 2"),  # unknown source
        ("h001,A,human,tom,ask,hi\nh001,B,human,tom,ask,yo\n", "used twice"),
    ],
)
def test_questions_file_problems_are_named(tmp_path, body, problem):
    with pytest.raises(HumanFileError, match=problem):
        load_human_questions(_csv(tmp_path, body))


def test_wrong_columns_are_refused(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("question,who\nhi,me\n", encoding="utf-8")
    with pytest.raises(HumanFileError, match="columns"):
        load_human_questions(path)
