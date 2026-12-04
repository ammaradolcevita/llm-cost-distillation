"""Compare each fake person's spending mix with real household statistics.

Calibration = tuning a simulation until its output looks like known real numbers.
The real numbers are Eurostat's Household Budget Survey shares (configs/calibration.yaml):
for example, Dutch households spend 11.6% of their budget on food at home.

Two checks per person:
  1. Mix: each COICOP group's share of **non-housing** spending is within the band
     (1/3x to 3x) of the same share for their country. Housing is left out of the
     mix because Eurostat's housing share also counts owners' "imputed rent", while
     all our people rent.
  2. Housing: rent + energy is at least the national housing share (renters in cities
     pay more than the average household, never less).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from distill.config import CONFIG_DIR
from distill.data.ledger import Ledger

HOUSING = "CP04"


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: dict[str, str | int]
    coicop_of: dict[str, str]
    countries: dict[str, dict[str, int]]
    country_of: dict[str, str]
    band: tuple[float, float]


class GroupCheck(BaseModel):
    group: str
    ours: float  # share of the person's non-housing spending (0-1)
    eurostat: float  # same share for their country (0-1)

    @property
    def ratio(self) -> float:
        return self.ours / self.eurostat


class PersonCheck(BaseModel):
    person: str
    country: str
    housing_ours: float
    housing_eurostat: float
    groups: list[GroupCheck]


def load_calibration(config_dir: Path = CONFIG_DIR) -> Calibration:
    with (config_dir / "calibration.yaml").open(encoding="utf-8") as f:
        return Calibration.model_validate(yaml.safe_load(f))


def check_person(ledger: Ledger, cal: Calibration) -> PersonCheck:
    """Spending shares by COICOP group for one person, next to Eurostat's."""
    totals: dict[str, float] = defaultdict(float)
    for t in ledger.txs:
        if t.kind == "expense" and t.category in cal.coicop_of:
            totals[cal.coicop_of[t.category]] += float(t.amount)  # refunds are negative
    country = cal.country_of[ledger.person.key]
    real = cal.countries[country]

    ours_rest = sum(v for g, v in totals.items() if g != HOUSING)
    real_rest = sum(v for g, v in real.items() if g != HOUSING)
    groups = [
        GroupCheck(group=g, ours=totals.get(g, 0.0) / ours_rest, eurostat=real[g] / real_rest)
        for g in sorted(real)
        if g != HOUSING
    ]
    return PersonCheck(
        person=ledger.person.key,
        country=country,
        housing_ours=totals[HOUSING] / sum(totals.values()),
        housing_eurostat=real[HOUSING] / sum(real.values()),
        groups=groups,
    )


def problems(check: PersonCheck, band: tuple[float, float]) -> list[str]:
    """Human-readable list of what is outside the band (empty = calibrated)."""
    lo, hi = band
    out = [
        f"{check.person} {g.group}: {g.ratio:.2f}x Eurostat (allowed {lo}-{hi}x)"
        for g in check.groups
        if not lo <= g.ratio <= hi
    ]
    if check.housing_ours < check.housing_eurostat:
        out.append(f"{check.person} housing {check.housing_ours:.0%} < national share")
    return out
