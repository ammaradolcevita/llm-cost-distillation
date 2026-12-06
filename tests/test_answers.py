"""Tests for typed answers and exact scoring (step 4a)."""

from datetime import date
from decimal import Decimal

import pytest

from distill.answers import (
    AnswerFormatError,
    is_correct,
    make_expected,
    parse_answer,
    to_money,
)

# ---------- money is exact to the cent, format is forgiving ----------


@pytest.mark.parametrize(
    "raw",
    [35.9, 35.90, "35.90", "€35.90", "35.90 EUR", "35,90", " 35.9 ", 35.899999, 35.895],
)
def test_money_forms_that_mean_35_90(raw):
    assert to_money(raw) == Decimal("35.90")


def test_money_thousands_and_negative():
    assert to_money("€1,234.50") == Decimal("1234.50")
    assert to_money(-12.5) == Decimal("-12.50")


def test_money_off_by_one_cent_is_wrong():
    expected = make_expected("money", [35.90])
    assert not is_correct(expected, parse_answer('{"type": "money", "values": [35.89]}'))
    assert is_correct(expected, parse_answer('{"type": "money", "values": ["€35.90"]}'))


@pytest.mark.parametrize("raw", ["about 36", "n/a", True, ""])
def test_not_money(raw):
    with pytest.raises(AnswerFormatError):
        to_money(raw)


# ---------- other types ----------


def test_count_date_text():
    assert is_correct(
        make_expected("count", [11]), parse_answer('{"type":"count","values":["11"]}')
    )
    assert is_correct(
        make_expected("date", [date(2026, 3, 15)]),
        parse_answer('{"type":"date","values":["2026-03-15"]}'),
    )
    assert is_correct(
        make_expected("text", ["Albert Heijn"]),
        parse_answer('{"type":"text","values":["  albert   heijn."]}'),
    )


def test_count_must_be_whole():
    with pytest.raises(AnswerFormatError):
        parse_answer('{"type":"count","values":[2.5]}')


def test_wrong_type_is_wrong_even_if_number_matches():
    assert not is_correct(
        make_expected("money", [11]), parse_answer('{"type":"count","values":[11]}')
    )


# ---------- several values: order doesn't matter, every value does ----------


def test_several_values():
    expected = make_expected("text", ["Groceries", "Rent", "Transport"])
    good = parse_answer('{"type":"text","values":["rent","transport","groceries"]}')
    missing = parse_answer('{"type":"text","values":["rent","groceries"]}')
    extra = parse_answer('{"type":"text","values":["rent","groceries","transport","fun"]}')
    assert is_correct(expected, good)
    assert not is_correct(expected, missing)
    assert not is_correct(expected, extra)


# ---------- finding the JSON in a model's reply ----------


def test_json_inside_text_and_fence():
    fenced = 'Here you go:\n```json\n{"type":"money","values":[5],"explanation":"x"}\n```'
    inline = 'Answer: {"type": "money", "values": [5], "explanation": "x"} Hope this helps!'
    for raw in (fenced, inline):
        answer = parse_answer(raw)
        assert answer.values == [Decimal("5.00")] and answer.explanation == "x"


def test_single_value_not_in_list_is_accepted():
    assert parse_answer('{"type":"money","values":12.5}').values == [Decimal("12.50")]


@pytest.mark.parametrize(
    "raw",
    [
        "You spent 35.90 euros.",
        '{"type": "euro", "values": [35.9]}',
        '{"type": "money", "values": []}',
        '{"type": "money"}',
        "[35.9]",
    ],
)
def test_format_errors(raw):
    with pytest.raises(AnswerFormatError):
        parse_answer(raw)


# ---------- tables (per-month answers) ----------


def test_table_rows_are_checked_one_by_one():
    expected = make_expected("table", [["2026-10", "12.40"], ["2026-11", 0]])
    same = parse_answer('{"type": "table", "values": [["2026-11", 0], ["2026-10", 12.4]]}')
    assert is_correct(expected, same)  # order and number format don't matter
    one_wrong = parse_answer('{"type": "table", "values": [["2026-10", 12.41], ["2026-11", 0]]}')
    assert not is_correct(expected, one_wrong)
    missing = parse_answer('{"type": "table", "values": [["2026-10", 12.40]]}')
    assert not is_correct(expected, missing)  # a forgotten month (0) is wrong too


def test_table_row_must_be_a_pair():
    with pytest.raises(AnswerFormatError):
        parse_answer('{"type": "table", "values": [12.40]}')
