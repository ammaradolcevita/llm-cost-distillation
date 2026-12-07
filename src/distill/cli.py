"""The `distill` command: one entry point for everything the project runs.

    uv run distill --version
    uv run distill show-config
    uv run distill make-ledgers        # fake people -> data/ledgers/<person>.duckdb
    uv run distill check-calibration   # compare their spending mix with Eurostat
    uv run distill make-cases          # exam cases -> data/cases/{,record_}{train,test}.jsonl
    uv run distill run --model fake-perfect --task ask   # answers -> results/<model>_<task>.jsonl
    uv run distill score results/fake-perfect_ask.jsonl  # grade them (code only)
    uv run distill report                                # all runs in one table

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
    return make_persona_cases(cfg, snapshot_dir, out_dir)


HUMAN_DIR = CONFIG_DIR.parent / "data" / "human"


def make_persona_cases(cfg, snapshot_dir: Path, out_dir: Path) -> int:
    """Persona questions (data/human/) -> frozen persona test files, answers by code."""
    from collections import Counter

    from distill.data.cases import FrozenTestSetError, save_frozen, to_jsonl
    from distill.data.ledger import generate
    from distill.data.people import PEOPLE
    from distill.data.persona import (
        build_persona,
        load_persona,
        not_scored_jsonl,
        persona_snapshots,
    )

    ledgers = {p.key: generate(p, cfg.seed, cfg.start_date, cfg.months)
               for p in PEOPLE if p.split == "test"}  # fmt: skip
    persona_snapshots(ledgers, snapshot_dir)
    ask, record, skipped = build_persona(*load_persona(HUMAN_DIR), ledgers)
    try:
        save_frozen(out_dir / "persona_test.jsonl", to_jsonl(ask))
        save_frozen(out_dir / "persona_record_test.jsonl", to_jsonl(record))
        save_frozen(out_dir / "persona_not_scored.jsonl", not_scored_jsonl(skipped))
    except FrozenTestSetError as e:
        print(f"Refused: {e}")
        return 1
    reasons = Counter(r for s in skipped for r in s.reasons)
    print("PERSONA (written by Claude in 3 roles; labelled by hand; answers by code)")
    print(f"  ask: {len(ask)} scored, {len(skipped)} not scored by code {dict(reasons)}")
    print(f"  record: {len(record)} messages")
    return 0


RESULTS_DIR = CONFIG_DIR.parent / "results"
BRIEF_PATH = CONFIG_DIR.parent / "docs" / "human-questions.md"


TRAIN_DIR = CONFIG_DIR.parent / "data" / "train"


def make_training_data(out_dir: Path = TRAIN_DIR) -> int:
    """Training cases -> chat examples for the fine-tune (data/train/, git-ignored)."""
    from distill.data.cases import load_cases
    from distill.data.record_cases import load_record_cases
    from distill.training import build, size_estimate, write_jsonl

    ask_path, rec_path = CASES_DIR / "train.jsonl", CASES_DIR / "record_train.jsonl"
    if not (ask_path.exists() and rec_path.exists()):
        print("No training cases: run `uv run distill make-cases` first.")
        return 1
    train, valid = build(load_cases(ask_path), load_record_cases(rec_path), LEDGER_DIR)
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(valid, out_dir / "valid.jsonl")
    avg, top = size_estimate(train + valid)
    print(f"Training data -> {out_dir}: {len(train)} train, {len(valid)} valid examples")
    print(f"  size per example: ~{avg:,} tokens on average, ~{top:,} at most (rough)")
    return 0


def make_human_brief(out: Path = BRIEF_PATH) -> int:
    """The brief for human question writers: Marta and Tom, from their own ledgers."""
    from distill.data.human import HUMAN_TODAY, make_brief
    from distill.data.ledger import generate
    from distill.data.people import PEOPLE

    cfg = load_data_config()
    test_people = [p for p in PEOPLE if p.split == "test"]
    ledgers = [generate(p, cfg.seed, cfg.start_date, cfg.months) for p in test_people]
    out.write_text(make_brief(ledgers), encoding="utf-8")
    print(f"Brief for {', '.join(p.name for p in test_people)} as of {HUMAN_TODAY} -> {out}")
    return 0


CACHE_DIR = CONFIG_DIR.parent / "cache"


def run(
    model_name: str,
    task: str,
    limit: int | None,
    max_usd: float | None = None,
    test_set: str = "main",
    examples: bool = False,
    out_dir: Path = RESULTS_DIR,
) -> int:
    """Put the frozen test cases to one model: estimate first, then run under the cap.
    Only fake models exist so far; real ones (steps 8-11) go through the same checks."""
    from collections import Counter

    from distill.cache import CachedModel
    from distill.contestants.fake import FAKES
    from distill.costs import Budget, PriceMissing, estimate, price_of, refuse_reason
    from distill.data.cases import load_cases, snapshot_name
    from distill.data.record_cases import load_record_cases
    from distill.prompt import build_system_prompt
    from distill.runner import run_cases

    prefix = "" if test_set == "main" else "persona_"
    if task == "ask":
        cases = load_cases(CASES_DIR / f"{prefix}test.jsonl")
    else:
        cases = load_record_cases(CASES_DIR / f"{prefix}record_test.jsonl")
    cases = cases[:limit] if limit else cases
    missing = {c.person for c in cases if not any(LEDGER_DIR.glob(f"{c.person}_*.duckdb"))}
    if missing:
        print(f"No snapshots for {sorted(missing)}: run `uv run distill make-cases` first.")
        return 1
    try:
        price = price_of(model_name)
    except PriceMissing as e:
        print(f"Refused: {e}.")
        return 1
    first = LEDGER_DIR / snapshot_name(cases[0].person, cases[0].today)
    est = estimate(task, len(cases), len(build_system_prompt(task, first, cases[0].today)), price)
    print(f"Estimate: {est.cases} cases, ~{est.input_tokens:,} input + ~{est.output_tokens:,} "
          f"output tokens -> ~${est.usd:.2f} (rough; the cap below is the real guard)")  # fmt: skip
    reason = refuse_reason(est, price, max_usd)
    if reason:
        print(f"Refused: {reason}.")
        return 1
    model = FAKES[model_name](cases, LEDGER_DIR)
    if examples:  # C3+: worked examples from training people only
        from distill.fewshot import WithExamples, ask_examples, record_examples

        if task == "ask":
            block = ask_examples(load_cases(CASES_DIR / "train.jsonl"), LEDGER_DIR)
        else:
            block = record_examples(load_record_cases(CASES_DIR / "record_train.jsonl"))
        model = WithExamples(model, block)
    cached = None if model_name.startswith("fake") else CachedModel(model, CACHE_DIR)
    budget = Budget(max_usd, price) if max_usd is not None else None
    suffix = "" if test_set == "main" else f"_{test_set}"
    out = out_dir / f"{model.name}_{task}{suffix}.jsonl"
    records = run_cases(cached or model, cases, LEDGER_DIR, out, budget)
    calls = sum(len(r.tool_calls) for r in records)
    print(f"{model.name} on {len(records)} {task.upper()} cases -> {out}")
    print(f"  status: {dict(Counter(r.status for r in records))}  queries run: {calls}")
    if cached:
        print(f"  cache: {cached.hits} replies reused, {cached.misses} new")
    if budget:
        print(f"  spent ${budget.spent:.4f} of ${budget.max_usd:.2f}")
        if len(records) < len(cases):
            print(f"  STOPPED by the cap after {len(records)} of {len(cases)} cases.")
    return 0


def score(results_path: Path) -> int:
    """Grade one results file (code only, no model) and print the summary."""
    import json

    from distill.costs import PriceMissing, price_of
    from distill.data.cases import load_cases
    from distill.data.record_cases import load_record_cases
    from distill.runner import load_records
    from distill.scoring import score_run, summarise

    records = load_records(results_path)
    if not records:
        print(f"{results_path} is empty.")
        return 1
    cases = {}
    for prefix in ("", "persona_"):
        cases |= {c.id: c for c in load_cases(CASES_DIR / f"{prefix}test.jsonl")}
        cases |= {c.id: c for c in load_record_cases(CASES_DIR / f"{prefix}record_test.jsonl")}
    scores = score_run(records, cases)
    try:
        price = price_of(records[0].model)
    except PriceMissing:
        price = None  # scored anyway; cost stays empty, never guessed
    summary = summarise(scores, records, price)
    stem = results_path.name.removesuffix(".jsonl")
    scored = results_path.with_name(f"{stem}.scores.jsonl")
    scored.write_text("".join(s.model_dump_json() + "\n" for s in scores), encoding="utf-8")
    results_path.with_name(f"{stem}.summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    def pct(r: dict) -> str:
        low, high = r["ci95"]
        return f"{r['rate']:6.1%}  (95% CI {low:.1%}-{high:.1%}, {r['k']}/{r['n']})"

    print(f"{summary['model']} · {summary['task'].upper()} · prompt {summary['prompt_version']}")
    print(f"  accuracy          {pct(summary['accuracy'])}")
    if summary["task"] == "ask":
        print(f"  known types       {pct(summary['known_types'])}")
        print(f"  held-out types    {pct(summary['held_out_types'])}")
        f = summary["faithfulness"]
        mean = "n/a" if f["mean"] is None else f"{f['mean']:.1%}"
        print(f"  faithfulness      {mean} (answers with numbers: {f['answers_with_numbers']})")
    else:
        print(f"  asked when should {pct(summary['asked_when_it_should'])}")
        print(f"  asked needlessly  {pct(summary['asked_needlessly'])}")
        for name, r in summary["fields"].items():
            print(f"    {name:<15} {pct(r)}")
    print(f"  errors            {summary['errors'] or 'none'}")
    cost = summary["cost_usd"]
    if cost["total"] is not None:
        print(f"  cost              ${cost['total']:.4f} total, ${cost['billed']:.4f} billed")
    print(f"  -> {scored.name}, {stem}.summary.json")
    return 0


def report(results_dir: Path = RESULTS_DIR) -> int:
    """One table of every scored run (results/*.summary.json) -> results/report.md."""
    from distill.report import load_summaries, make_report

    text = make_report(load_summaries(results_dir))
    (results_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {results_dir / 'report.md'}")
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
    run_p.add_argument("--max-usd", type=float, help="hard spending cap; required for paid models")
    run_p.add_argument(
        "--set",
        dest="test_set",
        default="main",
        choices=["main", "persona"],
        help="main: the generated test set; persona: the hand-labelled one",
    )
    run_p.add_argument(
        "--examples",
        action="store_true",
        help="add worked examples from training people to the prompt (C3+)",
    )
    score_p = sub.add_parser("score", help="grade a results file (code only, no model)")
    score_p.add_argument("results", type=Path, help="e.g. results/fake-perfect_ask.jsonl")
    sub.add_parser("report", help="one table of all scored runs (results/report.md)")
    sub.add_parser("make-human-brief", help="the brief for human question writers (docs/)")
    sub.add_parser("make-training-data", help="chat examples for the fine-tune (data/train/)")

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
        return run(args.model, args.task, args.limit, args.max_usd, args.test_set, args.examples)
    elif args.command == "score":
        return score(args.results)
    elif args.command == "report":
        return report()
    elif args.command == "make-human-brief":
        return make_human_brief()
    elif args.command == "make-training-data":
        return make_training_data()
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
