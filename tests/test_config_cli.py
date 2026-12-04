"""The config files load and validate; the CLI runs."""

import pytest
from pydantic import ValidationError

from distill.cli import main
from distill.config import load_data_config, load_prices


def test_data_config_loads():
    cfg = load_data_config()
    assert cfg.train_people > 0 and cfg.test_people > 0
    assert cfg.currency == "EUR"


def test_prices_load_and_local_is_free():
    prices = load_prices()
    assert {"claude", "ergo", "local"} <= prices.models.keys()
    assert prices.models["local"].input_usd_per_mtok == 0


def test_bad_config_fails_loudly(tmp_path):
    (tmp_path / "data.yaml").write_text("seed: 1\ntrain_people: -3\n")
    with pytest.raises(ValidationError):
        load_data_config(tmp_path)


def test_cli_show_config(capsys):
    assert main(["show-config"]) == 0
    out = capsys.readouterr().out
    assert "train_people" in out and "claude" in out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "distill" in capsys.readouterr().out


def test_cli_make_ledgers(tmp_path, capsys, monkeypatch):
    import distill.cli as cli

    monkeypatch.setattr(cli, "LEDGER_DIR", tmp_path)
    cli.make_ledgers(tmp_path)
    out = capsys.readouterr().out
    assert "lena" in out and "tom" in out
    assert len(list(tmp_path.glob("*.duckdb"))) == 6
