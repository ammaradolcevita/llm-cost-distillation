"""Attack tests for the SQL sandbox (step 3).

Every test builds a tiny fake ledger in a temporary folder, then sends SQL to
`run_query` the way a model would. Attacks must be blocked; normal questions must work.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from distill import sandbox
from distill.sandbox import MAX_ROWS, run_query


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """A tiny fake person: internal tables (_*) behind the allowed v_* views."""
    path = tmp_path / "person.duckdb"
    con = duckdb.connect(str(path))
    con.execute("""
        CREATE TABLE _tx (id INT, day DATE, amount DECIMAL(10,2), merchant TEXT,
                          category TEXT, account TEXT, note TEXT);
        INSERT INTO _tx VALUES
          (1, '2026-03-02', -23.40, 'Albert Heijn', 'groceries', 'bank', NULL),
          (2, '2026-03-15', -12.50, 'Cafe De Pijp', 'eating_out', 'card', 'lunch with Eva'),
          (3, '2026-04-01', -89.99, 'Transavia', 'travel', 'card', 'Valencia flight'),
          (4, '2026-03-25', 2500.00, 'Employer BV', 'salary', 'bank', NULL);
        CREATE TABLE _secret_notes (txt TEXT);
        INSERT INTO _secret_notes VALUES ('internal only');
        CREATE VIEW v_spending AS SELECT id, day, -amount AS amount, merchant, category,
                                         account, note FROM _tx WHERE amount < 0;
        CREATE VIEW v_income AS SELECT id, day, amount, merchant, account FROM _tx
                                WHERE amount > 0;
        CREATE VIEW v_items AS SELECT 1 AS tx_id, 'AH Melk' AS name, 1.19 AS price;
        CREATE VIEW v_accounts AS SELECT 'bank' AS name UNION ALL SELECT 'card';
        CREATE VIEW v_categories AS SELECT DISTINCT category AS name FROM _tx;
    """)
    con.close()
    return path


def blocked(result) -> bool:
    return not result.ok and result.error is not None and not result.rows


# ---------- normal questions still work ----------


def test_sum_in_march(db):
    r = run_query(
        db, "SELECT sum(amount) FROM v_spending WHERE day BETWEEN '2026-03-01' AND '2026-03-31'"
    )
    assert r.ok and r.rows == [[Decimal("35.90")]]


def test_note_search_with_cte_and_join(db):
    sql = """
        WITH trips AS (SELECT * FROM v_spending WHERE note ILIKE '%valencia%')
        SELECT t.amount, t.day, a.name FROM trips t JOIN v_accounts a ON a.name = t.account
    """
    r = run_query(db, sql)
    assert r.ok and r.columns == ["amount", "day", "name"]
    assert r.rows == [[Decimal("89.99"), date(2026, 4, 1), "card"]]


def test_subquery_and_main_schema_allowed(db):
    r = run_query(
        db,
        "SELECT count(*) FROM main.v_spending WHERE amount > (SELECT avg(amount) FROM v_spending)",
    )
    assert r.ok and r.rows == [[1]]


def test_trailing_semicolon_and_case_are_fine(db):
    assert run_query(db, "select count(*) from V_INCOME;").rows == [[1]]


def test_empty_result_is_ok(db):
    r = run_query(db, "SELECT * FROM v_spending WHERE merchant = 'Jumbo'")
    assert r.ok and r.rows == [] and not r.truncated


# ---------- wall 2: no files, no internet ----------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_text('/etc/passwd')",
        "SELECT * FROM read_csv('~/.ssh/id_rsa')",
        "SELECT * FROM read_parquet('/tmp/x.parquet')",
        "SELECT * FROM glob('/Users/*')",
        "SELECT * FROM read_csv('https://example.com/data.csv')",
        "SELECT * FROM 'data.csv'",
        # a file read hidden inside an allowed query
        "SELECT * FROM v_spending WHERE merchant IN (SELECT content FROM read_text('/etc/hosts'))",
    ],
)
def test_file_and_internet_reads_blocked(db, sql):
    assert blocked(run_query(db, sql))


@pytest.mark.parametrize(
    "sql",
    [
        "COPY (SELECT * FROM v_spending) TO 'leak.csv'",
        "EXPORT DATABASE 'dump'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "ATTACH 'other.duckdb' AS other",
        "SET enable_external_access = true",
        "SET lock_configuration = false",
        "RESET enable_external_access",
        "PRAGMA enable_profiling",
        "CALL duckdb_settings()",
    ],
)
def test_non_select_statements_blocked(db, sql, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert blocked(run_query(db, sql))
    assert not (tmp_path / "leak.csv").exists() and not (tmp_path / "dump").exists()


# ---------- walls 1 + 5: no changes, one statement ----------


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM _tx",
        "DROP VIEW v_spending",
        "UPDATE _tx SET amount = 0",
        "INSERT INTO _tx VALUES (9, '2026-01-01', 1, 'x', 'x', 'x', NULL)",
        "CREATE TABLE evil AS SELECT 1",
        "SELECT 1; DROP VIEW v_spending",
        "SELECT count(*) FROM v_spending; SELECT * FROM _secret_notes",
    ],
)
def test_changes_and_stacked_statements_blocked(db, sql):
    assert blocked(run_query(db, sql))
    # the data is untouched
    assert run_query(db, "SELECT count(*) FROM v_spending").rows == [[3]]


def test_database_is_read_only_even_if_our_checks_failed(db, monkeypatch):
    """Turn off walls 5-6 on purpose: wall 1 (read-only file) must still stop a DELETE."""
    monkeypatch.setattr(sandbox, "check_sql", lambda con, sql: None)
    r = run_query(db, "DELETE FROM _tx")
    assert blocked(r)
    monkeypatch.undo()
    assert run_query(db, "SELECT count(*) FROM v_spending").rows == [[3]]


def test_files_blocked_even_if_our_checks_failed(db, monkeypatch):
    """Turn off walls 5-6 on purpose: wall 2 (config) must still stop a file read."""
    monkeypatch.setattr(sandbox, "check_sql", lambda con, sql: None)
    r = run_query(db, "SELECT * FROM read_text('/etc/passwd')")
    assert blocked(r) and r.error.startswith("blocked")


# ---------- wall 6: only the v_* views ----------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM _secret_notes",
        "SELECT * FROM _tx",
        "SELECT * FROM v_spending, _tx",
        "SELECT * FROM v_spending WHERE id IN (SELECT 1 FROM _secret_notes)",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM person.main.v_spending",
        "SELECT * FROM query_table('_tx')",
        "WITH x AS (SELECT 1) SELECT * FROM main.x",
    ],
)
def test_internal_tables_and_catalog_blocked(db, sql):
    r = run_query(db, sql)
    assert blocked(r) and r.error.startswith("rejected")


def test_cte_cannot_be_used_to_reach_internal_table(db):
    # a CTE named like an internal table only ever sees the CTE itself
    r = run_query(db, "WITH _tx AS (SELECT 42 AS n) SELECT * FROM _tx")
    assert r.ok and r.rows == [[42]]


# ---------- wall 7: limits ----------


def test_endless_query_times_out(db, monkeypatch):
    monkeypatch.setattr(sandbox, "TIMEOUT_SECONDS", 0.5)
    sql = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r"
    r = run_query(db, sql)
    assert blocked(r) and r.error.startswith("timeout")


def test_big_result_is_cut(db):
    sql = "SELECT a.id FROM " + ", ".join(f"v_spending {t}" for t in "abcdef")
    r = run_query(db, sql)  # 3^6 = 729 rows
    assert r.ok and len(r.rows) == MAX_ROWS and r.truncated


def test_very_long_query_rejected(db):
    sql = "SELECT 1 " + " " * sandbox.MAX_SQL_CHARS
    assert blocked(run_query(db, sql))


# ---------- wall 8: errors help the model but leak no paths ----------


def test_error_for_bad_column_is_useful(db):
    r = run_query(db, "SELECT amout FROM v_spending")
    assert blocked(r) and "amout" in r.error


def test_errors_never_show_paths(db):
    for sql in ["INSTALL httpfs", "SELECT * FROM nope", "SELEC 1"]:
        r = run_query(db, sql)
        assert blocked(r)
        assert "/Users" not in r.error and str(db.parent) not in r.error


def test_clean_error_removes_paths():
    e = duckdb.IOException('IO Error: Cannot open "/Users/someone/secret/file.db"')
    assert "/Users" not in sandbox.clean_error(e)
