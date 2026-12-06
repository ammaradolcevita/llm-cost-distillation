"""The report: every scored run side by side in one table (Markdown).

Reads results/*.summary.json (written by `distill score`) and makes one row per run.
Every number comes from those files; nothing is typed in by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TITLES = {"ask": "ASK: questions about money", "record": "RECORD: chat → transaction"}


def load_summaries(results_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(results_dir.glob("*.summary.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def _pct(rate: dict[str, Any] | None) -> str:
    if not rate or not rate["n"]:
        return "–"
    low, high = rate["ci95"]
    return f"{rate['rate']:.1%} ({low:.0%}–{high:.0%})"


def _usd(value: float | None) -> str:
    return "–" if value is None else f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def make_report(summaries: list[dict[str, Any]]) -> str:
    lines = []
    for task, title in TITLES.items():
        rows = [s for s in summaries if s["task"] == task]
        if not rows:
            continue
        if task == "ask":
            head = ["Model", "n", "Accuracy (95% CI)", "Known types", "Held-out types",
                    "Faithfulness", "Median s", "$ / 1,000", "$ / correct"]  # fmt: skip
        else:
            head = ["Model", "n", "Accuracy (95% CI)", "Asked when it should",
                    "Asked needlessly", "Median s", "$ / 1,000", "$ / correct"]  # fmt: skip
        lines += [f"## {title}", "", "| " + " | ".join(head) + " |",
                  "|" + "---|" * len(head)]  # fmt: skip
        for s in sorted(rows, key=lambda s: -s["accuracy"]["rate"]):
            cost = s.get("cost_usd", {})
            test_set = s.get("test_set", "main")
            label = s["model"] if test_set == "main" else f"{s['model']} · {test_set} set"
            cells = [label, str(s["accuracy"]["n"]), _pct(s["accuracy"])]
            if task == "ask":
                faith = s["faithfulness"]["mean"]
                cells += [_pct(s["known_types"]), _pct(s["held_out_types"]),
                          "–" if faith is None else f"{faith:.0%}"]  # fmt: skip
            else:
                cells += [_pct(s["asked_when_it_should"]), _pct(s["asked_needlessly"])]
            cells += [f"{s['latency_s']['median']:.2f}", _usd(cost.get("per_1000_cases")),
                      _usd(cost.get("per_correct"))]  # fmt: skip
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    if not lines:
        return "No scored runs yet: run `distill run` and `distill score` first.\n"
    note = ("Accuracy ranges are 95% Wilson intervals; overlapping ranges mean the difference "
            "may be luck. Costs come from measured tokens × configs/prices.yaml.")  # fmt: skip
    return "# Results\n\n" + "\n".join(lines) + "\n" + note + "\n"
