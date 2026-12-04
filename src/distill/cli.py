"""The `distill` command: one entry point for everything the project runs.

    uv run distill --version
    uv run distill show-config
    uv run distill make-ledgers        # fake people -> data/ledgers/<person>.duckdb

Later steps add subcommands here (cases, run, score, report).
"""

import argparse
from importlib.metadata import version
from pathlib import Path

from distill.config import CONFIG_DIR, load_data_config, load_prices

LEDGER_DIR = CONFIG_DIR.parent / "data" / "ledgers"


def show_config() -> None:
    data = load_data_config()
    print("Data (configs/data.yaml)")
    for key, value in data.model_dump().items():
        print(f"  {key:<14} {value}")

    print("\nPrices, USD per 1M tokens (configs/prices.yaml)")
    for name, p in load_prices().models.items():

        def fmt(x: float | None) -> str:
            return "not set" if x is None else f"{x:g}"

        print(
            f"  {name:<14} in {fmt(p.input_usd_per_mtok):>8}   "
            f"out {fmt(p.output_usd_per_mtok):>8}   ({p.provider})"
        )


def make_ledgers(out_dir: Path = LEDGER_DIR) -> None:
    from distill.data.ledger import make_all  # imported here: only this command needs it

    cfg = load_data_config()
    print(f"Ledgers (seed {cfg.seed}, {cfg.months} months from {cfg.start_date}) -> {out_dir}")
    for ledger, path in make_all(cfg.seed, cfg.start_date, cfg.months, out_dir):
        spend = sum(t.amount for t in ledger.txs if t.kind == "expense")
        items = sum(len(t.items) for t in ledger.txs)
        print(
            f"  {ledger.person.key:<7} {ledger.person.split:<5} {len(ledger.txs):>4} transactions"
            f"  {items:>5} receipt items  spent EUR {spend:>10,.2f}  {path.name}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="distill",
        description="Can an open model run my Finance Agent? Eval toolkit.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('llm-cost-distillation')}"
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("show-config", help="print the loaded settings from configs/")
    sub.add_parser("make-ledgers", help="generate the fake people's ledgers (data/ledgers/)")

    args = parser.parse_args(argv)
    if args.command == "show-config":
        show_config()
    elif args.command == "make-ledgers":
        make_ledgers()
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
