"""The case files: a clean train/test split, held-out types only in the test set, and a
frozen test set that is committed to the repo and still matches the data."""

from pathlib import Path

import pytest

from distill.answers import is_correct, make_expected
from distill.config import CONFIG_DIR, load_data_config
from distill.data.cases import (
    HELD_OUT,
    QUESTION_TYPES,
    FrozenTestSetError,
    build_all,
    load_cases,
    save_cases,
    snapshot_name,
    to_jsonl,
)
from distill.data.people import PEOPLE
from distill.sandbox import run_query

COMMITTED_TEST = CONFIG_DIR.parent / "data" / "cases" / "test.jsonl"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    snapshots = tmp_path_factory.mktemp("snapshots")
    train, test = build_all(load_data_config(), snapshots)
    return train, test, snapshots


def test_split_by_person(built):
    train, test, _ = built
    test_people = {p.key for p in PEOPLE if p.split == "test"}
    assert {c.person for c in test} == test_people
    assert not {c.person for c in train} & test_people
    assert all(c.split == "train" for c in train) and all(c.split == "test" for c in test)


def test_held_out_types_only_in_test(built):
    train, test, _ = built
    assert not {c.qtype for c in train} & HELD_OUT
    assert {c.qtype for c in test} == set(QUESTION_TYPES)
    assert all(c.held_out == (c.qtype in HELD_OUT) for c in test)


def test_sizes(built):
    train, test, _ = built
    assert 250 <= len(test) <= 350
    assert len(train) >= 1000
    assert len({c.id for c in train + test}) == len(train) + len(test)


def test_frozen_test_set_cannot_change(built, tmp_path: Path):
    train, test, _ = built
    save_cases(train, test, tmp_path)
    save_cases(train, test, tmp_path)  # identical: fine
    changed = [test[0].model_copy(update={"question": "edited"}), *test[1:]]
    with pytest.raises(FrozenTestSetError):
        save_cases(train, changed, tmp_path)


def test_committed_test_set_matches_the_generator(built):
    """If this fails, code or data changed what the frozen exam would be. Find out why."""
    _, test, _ = built
    assert COMMITTED_TEST.exists(), "run `uv run distill make-cases` and commit test.jsonl"
    assert COMMITTED_TEST.read_text(encoding="utf-8") == to_jsonl(test)


def test_committed_answers_still_hold(built):
    """Every frozen right answer is confirmed again by its reference SQL."""
    _, _, snapshots = built
    for case in load_cases(COMMITTED_TEST):
        r = run_query(snapshots / snapshot_name(case.person, case.today), case.sql)
        assert r.ok, f"{case.id}: {r.error}"
        expected = make_expected(case.answer["type"], case.answer["values"])
        assert is_correct(expected, make_expected(case.answer["type"], r.rows[0])), case.id
