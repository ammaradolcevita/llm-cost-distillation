"""Load the settings files in configs/ and check them with Pydantic.

Settings live in YAML, not in code: changing a price or a seed never means
editing Python. A typo in a file (a missing field, a text where a number
should be) fails loudly here, before any run starts.
"""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class CasesConfig(BaseModel):
    """How many exam questions to make (configs/data.yaml, `cases:`)."""

    model_config = ConfigDict(extra="forbid")

    test_todays: int = Field(gt=0)
    test_per_type: int = Field(gt=0)
    train_todays: int = Field(gt=0)
    train_per_type: int = Field(gt=0)
    test_record_per_kind: int = Field(gt=0)
    train_record_per_kind: int = Field(gt=0)


class DataConfig(BaseModel):
    """How the synthetic data is generated (configs/data.yaml)."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    train_people: int = Field(gt=0)
    test_people: int = Field(gt=0)
    start_date: date
    months: int = Field(gt=0)
    currency: str
    cases: CasesConfig


class Price(BaseModel):
    """Price of one model in US dollars per 1 million tokens.

    None means "not filled in yet": paid runs refuse to start until it is set.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)
    note: str = ""


class PricesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, Price]


def _read_yaml(name: str, config_dir: Path) -> dict:
    with (config_dir / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)  # safe_load: plain data only, never runs code from the file


def load_data_config(config_dir: Path = CONFIG_DIR) -> DataConfig:
    return DataConfig.model_validate(_read_yaml("data.yaml", config_dir))


def load_prices(config_dir: Path = CONFIG_DIR) -> PricesConfig:
    return PricesConfig.model_validate(_read_yaml("prices.yaml", config_dir))
