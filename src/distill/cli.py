"""The `distill` command: one entry point for everything the project runs.

    uv run distill --version
    uv run distill show-config

Later steps add subcommands here (generate, run, score, report).
"""

import argparse
from importlib.metadata import version

from distill.config import load_data_config, load_prices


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

    args = parser.parse_args(argv)
    if args.command == "show-config":
        show_config()
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
