"""The `distill` command: one entry point for everything the project runs.

    uv run distill --version
    uv run distill show-config
    uv run distill make-ledgers        # fake people -> data/ledgers/<person>.duckdb
    uv run distill check-calibration   # compare their spending mix with Eurostat
    uv run distill make-cases          # exam cases -> data/cases/{,record_}{train,test}.jsonl
    uv run distill run --model fake-perfect --task ask   # answers -> results/<model>_<task>.jsonl

Later steps add subcommands here (cases, run, score, report).
"""

import argparse
from importlib.metadata import version
from pathlib import Path

from distill.config import CONFIG_DIR, load_data_config, load_prices

LEDGER_DIR = CONFIG_DIR.parent / "data" / "ledgers"
CASES_DIR = CONFIG_DIR.parent / "data" / "cases"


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


def check_calibration() -> int:
    from distill.data.calibration import check_person, load_calibration, problems
    from distill.data.ledger import generate
    from distill.data.people import PEOPLE

    cfg, cal = load_data_config(), load_calibration()
    print(f"Share of non-housing spending: ours / Eurostat {cal.source['dataset']} "
          f"{cal.source['year']} (allowed {cal.band[0]}-{cal.band[1]}x)")  # fmt: skip
    found = []
    for person in PEOPLE:
        check = check_person(generate(person, cfg.seed, cfg.start_date, cfg.months), cal)
        cells = "  ".join(f"{g.group} {g.ours:4.0%}/{g.eurostat:3.0%}" for g in check.groups)
        print(f"  {check.person:<7} {check.country}  housing {check.housing_ours:3.0%}  {cells}")
        found += problems(check, cal.band)
    print("\n".join(["Outside the band:", *found]) if found else "All people within the band.")
    return 1 if found else 0


def make_cases(snapshot_dir: Path = LEDGER_DIR, out_dir: Path = CASES_DIR) -> int:
    from collections import Counter

    from distill.data.cases import FrozenTestSetError, build_all, save_cases
    from distill.data.record_cases import build_all_record, save_record_cases

    cfg = load_data_config()
    train, test = build_all(cfg, snapshot_dir)
    rec_train, rec_test = build_all_record(cfg)
    try:
        save_cases(train, test, out_dir)
        save_record_cases(rec_train, rec_test, out_dir)
    except FrozenTestSetError as e:
        print(f"Refused: {e}")
        return 1
    print("ASK")
    for name, cases in (("train", train), ("test", test)):
        held = sum(c.held_out for c in cases)
        print(f"  {name}: {len(cases)} cases ({held} held-out) -> {out_dir / (name + '.jsonl')}")
    print("  per type (test):", dict(sorted(Counter(c.qtype for c in test).items())))
    print("RECORD")
    for name, cases in (("train", rec_train), ("test", rec_test)):
        asks = sum(c.answer["action"] == "ask" for c in cases)
        path = out_dir / f"record_{name}.jsonl"
        print(f"  {name}: {len(cases)} messages ({asks} should ask) -> {path}")
    return 0


RESULTS_DIR = CONFIG_DIR.parent / "results"


def run(model_name: str, task: str, limit: int | None, out_dir: Path = RESULTS_DIR) -> int:
    """Put the frozen test cases to one model. Only fake models exist so far (step 6a)."""
    from collections import Counter

    from distill.contestants.fake import FAKES
    from distill.data.cases import load_cases
    from distill.data.record_cases import load_record_cases
    from distill.runner import run_cases

    if task == "ask":
        cases = load_cases(CASES_DIR / "test.jsonl")
    else:
        cases = load_record_cases(CASES_DIR / "record_test.jsonl")
    cases = cases[:limit] if limit else cases
    missing = {c.person for c in cases if not any(LEDGER_DIR.glob(f"{c.person}_*.duckdb"))}
    if missing:
        print(f"No snapshots for {sorted(missing)}: run `uv run distill make-cases` first.")
        return 1
    model = FAKES[model_name](cases, LEDGER_DIR)
    out = out_dir / f"{model_name}_{task}.jsonl"
    records = run_cases(model, cases, LEDGER_DIR, out)
    calls = sum(len(r.tool_calls) for r in records)
    print(f"{model.name} on {len(records)} {task.upper()} cases -> {out}")
    print(f"  status: {dict(Counter(r.status for r in records))}  queries run: {calls}")
    return 0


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
    sub.add_parser("check-calibration", help="compare spending mix with Eurostat shares")
    sub.add_parser("make-cases", help="build the ASK and RECORD exam cases (data/cases/)")
    run_p = sub.add_parser("run", help="put the frozen test cases to a model (results/)")
    run_p.add_argument("--model", required=True, choices=["fake-perfect", "fake-broken",
                                                         "fake-rule-breaker"])  # fmt: skip
    run_p.add_argument("--task", required=True, choices=["ask", "record"])
    run_p.add_argument("--limit", type=int, help="only the first N cases")

    args = parser.parse_args(argv)
    if args.command == "show-config":
        show_config()
    elif args.command == "make-ledgers":
        make_ledgers()
    elif args.command == "check-calibration":
        return check_calibration()
    elif args.command == "make-cases":
        return make_cases()
    elif args.command == "run":
        return run(args.model, args.task, args.limit)
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
