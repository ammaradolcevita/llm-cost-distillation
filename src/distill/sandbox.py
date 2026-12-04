"""The SQL sandbox: the only door between a model and the data.

A model writes SQL; `run_query` runs it on one fake person's DuckDB file and
returns rows or a short error. The SQL is untrusted, so it passes several walls:

  1. the database file is opened read-only
  2. no file or internet access (`enable_external_access = false`)
  3. no extensions can be installed or loaded
  4. the settings are locked, so SQL cannot turn walls 2-3 back off
  5. exactly one statement, and it must be a SELECT
  6. it may only read the allowed `v_*` views (no internal tables, no table functions
     such as read_csv or duckdb_tables)
  7. limits: time, memory, rows, query length
  8. error messages are short and never show file paths of this computer

Walls 2-4 are the real protection; 5-6 are a second layer in case one fails.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel

# The same views as the real Finance Agent.
ALLOWED_VIEWS = frozenset({"v_spending", "v_income", "v_items", "v_accounts", "v_categories"})

TIMEOUT_SECONDS = 3.0
MAX_ROWS = 500
MAX_SQL_CHARS = 5_000
MEMORY_LIMIT = "256MB"

# Walls 2, 3, 4 and part of 7. `lock_configuration` must come last.
_LOCKED_CONFIG: dict[str, Any] = {
    "enable_external_access": False,
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "allow_community_extensions": False,
    "memory_limit": MEMORY_LIMIT,
    "threads": 2,
    "lock_configuration": True,
}


class QueryResult(BaseModel):
    """What `run_query` returns. Exactly one of (columns + rows) or error is filled."""

    ok: bool
    columns: list[str] = []
    rows: list[list[Any]] = []
    truncated: bool = False  # True when more than MAX_ROWS rows existed
    error: str | None = None


class SQLRejected(Exception):
    """Our own walls (5, 6, 7) refused the SQL before it ran."""


def run_query(db_path: str | Path, sql: str) -> QueryResult:
    """Run one untrusted SELECT on a read-only DuckDB file, inside all the walls."""
    try:
        if len(sql) > MAX_SQL_CHARS:
            raise SQLRejected(f"query too long (max {MAX_SQL_CHARS} characters)")
        con = duckdb.connect(str(db_path), read_only=True, config=_LOCKED_CONFIG)  # walls 1-4
        try:
            check_sql(con, sql)  # walls 5-6
            return _execute(con, sql)  # wall 7
        finally:
            con.close()
    except SQLRejected as e:
        return QueryResult(ok=False, error=f"rejected: {e}")
    except duckdb.InterruptException:
        return QueryResult(ok=False, error=f"timeout: query took longer than {TIMEOUT_SECONDS:g}s")
    except duckdb.Error as e:
        return QueryResult(ok=False, error=clean_error(e))


def check_sql(con: duckdb.DuckDBPyConnection, sql: str) -> None:
    """Walls 5 and 6. Raises SQLRejected if the SQL is not one SELECT over allowed views."""
    statements = duckdb.extract_statements(sql)  # DuckDB's own parser, nothing runs
    if len(statements) != 1:
        raise SQLRejected("send exactly one SQL statement")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise SQLRejected("only SELECT queries are allowed")

    # The parse tree, before views are expanded (it shows names as the query wrote them).
    tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    if tree.get("error"):
        raise SQLRejected("could not read this query; use a plain SELECT")
    cte_names = {key.lower() for key in _cte_names(tree)}
    for node in _walk(tree):
        kind = node.get("type")
        if kind == "TABLE_FUNCTION":
            name = node.get("function", {}).get("function_name", "?")
            raise SQLRejected(f"table functions are not allowed ({name})")
        if kind == "BASE_TABLE":
            _check_table(node, cte_names)


def _check_table(node: dict, cte_names: set[str]) -> None:
    name = node.get("table_name", "").lower()
    schema = node.get("schema_name", "").lower()
    catalog = node.get("catalog_name", "").lower()
    if not catalog and not schema and name in cte_names:
        return  # a name defined in the query's own WITH clause
    if catalog or schema not in ("", "main") or name not in ALLOWED_VIEWS:
        allowed = ", ".join(sorted(ALLOWED_VIEWS))
        raise SQLRejected(f"unknown table '{name}'; you may only use: {allowed}")


def _walk(obj: Any):
    """Yield every dict inside the parse tree (depth-first)."""
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _walk(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk(item)


def _cte_names(tree: dict):
    for node in _walk(tree):
        cte_map = node.get("cte_map")
        if isinstance(cte_map, dict):
            for entry in cte_map.get("map", []):
                yield entry.get("key", "")


def _execute(con: duckdb.DuckDBPyConnection, sql: str) -> QueryResult:
    """Wall 7: stop the query after TIMEOUT_SECONDS and return at most MAX_ROWS rows."""
    timer = threading.Timer(TIMEOUT_SECONDS, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(sql)
        columns = [col[0] for col in cursor.description or []]
        rows = cursor.fetchmany(MAX_ROWS + 1)
    finally:
        timer.cancel()
    return QueryResult(
        ok=True,
        columns=columns,
        rows=[list(r) for r in rows[:MAX_ROWS]],
        truncated=len(rows) > MAX_ROWS,
    )


_PATH = re.compile(r"""(?:[A-Za-z]:)?(?:/[^\s/"']+){2,}/?""")


def clean_error(e: Exception) -> str:
    """Wall 8: a short message the model can learn from, with no file paths."""
    if isinstance(e, duckdb.PermissionException):
        return "blocked: file, network and settings access are disabled"
    first_line = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return _PATH.sub("<path>", first_line)[:300]
