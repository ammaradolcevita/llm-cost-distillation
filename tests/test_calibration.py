"""Every persona's spending mix stays close to Eurostat's household budget shares."""

import pytest

from distill.config import load_data_config
from distill.data.calibration import check_person, load_calibration, problems
from distill.data.ledger import generate
from distill.data.people import EXPENSE_TREE, PEOPLE

CFG = load_data_config()
CAL = load_calibration()


def test_config_is_complete():
    assert set(CAL.country_of) == {p.key for p in PEOPLE}
    assert set(CAL.coicop_of) <= set(EXPENSE_TREE)
    groups = set(CAL.coicop_of.values())
    for country, shares in CAL.countries.items():
        assert set(shares) == groups, country
    assert CAL.source["dataset"] == "HBS_STR_T211"


@pytest.mark.parametrize("person", PEOPLE, ids=lambda p: p.key)
def test_person_is_calibrated(person):
    check = check_person(generate(person, CFG.seed, CFG.start_date, CFG.months), CAL)
    assert problems(check, CAL.band) == []


def test_check_catches_a_bad_mix():
    """The check is not toothless: a person who only eats out fails it."""
    ledger = generate(PEOPLE[0], CFG.seed, CFG.start_date, CFG.months)
    ledger.txs = [t for t in ledger.txs if t.category in ("rent", "eating_out")]
    found = problems(check_person(ledger, CAL), CAL.band)
    assert any("CP11" in p for p in found) and any("CP01" in p for p in found)
