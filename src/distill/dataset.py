"""Build the train and test sets (answers + briefs) and save them as .jsonl.

The test set is built first and frozen. A training case that is identical to a
test case (same answer, same brief, same "today") is skipped, so the writer can
never be asked for the same message twice across the split. Different cases may
share an answer (e.g. the same shop and amount): their messages differ.
"""

import json
import random
from pathlib import Path

from distill.picker import make_case
from distill.schemas import Case

SEEDS = {
    ("record", "test"): 102,
    ("record", "train"): 202,
    ("ask", "test"): 103,
    ("ask", "train"): 203,
}


def case_key(case: Case) -> str:
    """Everything that decides what the writer is asked to write."""
    return json.dumps([case.answer, case.brief, case.today.isoformat()], sort_keys=True)


def make_split(task: str, split: str, n: int, exclude: set[str] | None = None) -> list[Case]:
    rng = random.Random(SEEDS[(task, split)])
    exclude = exclude or set()
    cases: list[Case] = []
    seen: set[str] = set()
    attempts = 0
    while len(cases) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError(f"could not build {n} unique {task}/{split} cases")
        case = make_case(task, split, len(cases), rng)
        key = case_key(case)
        if key in exclude or key in seen:
            continue
        seen.add(key)
        cases.append(case)
    return cases


def build(task: str, n_test: int, n_train: int) -> tuple[list[Case], list[Case]]:
    test = make_split(task, "test", n_test)
    train = make_split(task, "train", n_train, exclude={case_key(c) for c in test})
    return train, test


def save(cases: list[Case], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in cases:
            f.write(c.model_dump_json() + "\n")


def load(path: Path) -> list[Case]:
    with path.open() as f:
        return [Case.model_validate_json(line) for line in f if line.strip()]
