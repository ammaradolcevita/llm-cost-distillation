"""What every model is told: the same words for every contestant (fairness rule).

Three parts, like the real Finance Agent:
  1. the `run_query` tool description with the **schema card** (which views and
     columns exist), copied from Finance Agent and trimmed to the 5 views we have;
  2. the **conventions page** (docs/conventions.md), word for word;
  3. today's **context**: the date, the accounts and the categories, read from the
     person's own snapshot through the sandbox (like Finance Agent's get_context).

The prompt is frozen before the first paid test run; `PROMPT_VERSION` is saved with
every result, so a changed prompt is always visible.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from distill.config import CONFIG_DIR
from distill.sandbox import run_query

PROMPT_VERSION = "v1"
MAX_TOOL_CALLS = 3  # like the real agent: enough for "look at items, then sum"
CONVENTIONS = CONFIG_DIR.parent / "docs" / "conventions.md"

# Finance Agent's SCHEMA_CARD, minus the views this eval leaves out (v_movements,
# v_account_balances, change_log; D31) and with DuckDB instead of Postgres limits.
SCHEMA_CARD = """\
Views you can read (nothing else; one SELECT or WITH statement; 3 s; max 500 rows; DuckDB SQL):
- v_spending(id, occurred_at, day, account_id, category_id, category, parent_category, top_category,
  category_kind, amount_eur, merchant, note, tags) — spending: expenses +, refunds −.
  Use top_category for "how much on <parent>" (it covers the parent and its children).
  category_kind: regular (everyday) or structural (rent, travel).
- v_income(id, occurred_at, day, account_id, category_id, category, amount_eur, merchant, note,
  tags) — real income only.
- v_items(id, transaction_id, day, account_id, category_id, merchant, name_raw, name_clean,
  item_type, quantity, quantity_unit, price_eur, discount_eur, price_per_unit) — receipt lines.
- v_accounts(id, name, description, unit, is_default_expense, is_default_income, is_active)
- v_categories(id, name, parent, kind, description, aliases, is_active)
Rules: filter dates with the `day` column (the user's local date); do all sums and averages in
SQL, never in your head; join v_accounts/v_categories for names; amount_eur values come back as
strings."""

TOOL_NAME = "run_query"
TOOL_DESCRIPTION = (
    "Answer a question about the user's money with one read-only SQL query on their ledger. "
    "Returns columns and rows, or an error to fix.\n\n" + SCHEMA_CARD
)


def tool_schema() -> dict:
    """The run_query tool as a JSON schema (provider adapters wrap it in their format)."""
    return {
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "one read-only SELECT"}},
            "required": ["sql"],
        },
    }


ROLE = """\
You are the assistant inside a personal expense tracker. The user writes in chat; you work only
with the facts in their ledger, which you read with the run_query tool (at most {max_calls} calls
per message). Follow the conventions below exactly."""

TASKS = {
    "ask": """\
TASK: answer the user's question about their money. Look the facts up with run_query, then end
with exactly one JSON object as described in "The answer format".""",
    "record": """\
TASK: the user's message describes one transaction to record. Reply with exactly one JSON object
as described in "Recording a transaction (RECORD)": either {"action": "record", "transaction":
{...}} or {"action": "ask", "missing": ..., "question": ...}. You may use run_query to look things
up (for example, which category a merchant had before). Do not save anything; only reply.""",
}


def read_context(db_path: str | Path, today: date) -> str:
    """Today's date, the accounts and the categories, as the model sees them."""
    accounts = run_query(db_path, "SELECT name, description, is_default_expense, "
                                  "is_default_income FROM v_accounts ORDER BY id")  # fmt: skip
    categories = run_query(db_path, "SELECT name, parent, description FROM v_categories "
                                    "WHERE is_active ORDER BY id")  # fmt: skip
    if not (accounts.ok and categories.ok):
        raise RuntimeError(f"cannot read the context of {Path(db_path).name}")
    lines = [f"Today is {today:%A} {today.isoformat()}.", "", "Accounts:"]
    for name, description, default_expense, default_income in accounts.rows:
        flags = [f for f, on in (("default for expenses", default_expense),
                                 ("default for income", default_income)) if on]  # fmt: skip
        extra = f" ({', '.join(flags)})" if flags else ""
        lines.append(f"- {name}{extra}: {description}")
    lines += ["", "Categories (name, under parent: what it is for):"]
    for name, parent, description in categories.rows:
        under = f" (under {parent})" if parent else ""
        lines.append(f"- {name}{under}: {description}")
    return "\n".join(lines)


def build_system_prompt(task: str, db_path: str | Path, today: date) -> str:
    """The whole system prompt for one case. Same template for every model."""
    conventions = CONVENTIONS.read_text(encoding="utf-8")
    return "\n\n".join([
        ROLE.format(max_calls=MAX_TOOL_CALLS),
        TASKS[task],
        "CONTEXT\n" + read_context(db_path, today),
        "CONVENTIONS\n" + conventions,
    ])  # fmt: skip
