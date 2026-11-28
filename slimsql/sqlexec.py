"""Run SQL safely in throwaway SQLite databases and compare results.

This is the ground truth for every experiment: a predicted query counts as
correct when it returns the same rows as the reference query on the same data
("execution accuracy"), not when the text looks the same.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass

import sqlglot

_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply (code fences, extra prose, several statements)."""
    m = _FENCE.search(text)
    sql = m.group(1) if m else text
    sql = sql.strip()
    # keep only the first statement
    if ";" in sql:
        sql = sql.split(";", 1)[0] + ";"
    return sql.strip()


def build_db(context: str) -> sqlite3.Connection:
    """Create an in-memory database from CREATE/INSERT statements."""
    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.executescript(context)
    return con


def schema_of(context: str) -> str:
    """Only the CREATE statements of a context: what the model is shown."""
    con = build_db(context)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL"
        ).fetchall()
    finally:
        con.close()
    return "\n".join(r[0].strip() + ";" for r in rows)


class QueryTimeout(Exception):
    pass


def run_query(con: sqlite3.Connection, sql: str, timeout_s: float = 2.0, max_rows: int = 10_000):
    """Execute one statement with a time limit and a row cap."""
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        return cur.fetchmany(max_rows)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise QueryTimeout(f"query took longer than {timeout_s}s") from e
        raise
    finally:
        con.set_progress_handler(None, 0)


def _norm_value(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return round(v, 4)
    if isinstance(v, str):
        return v.strip()
    return v


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    g = [tuple(_norm_value(v) for v in row) for row in gold]
    p = [tuple(_norm_value(v) for v in row) for row in pred]
    return g == p if ordered else Counter(g) == Counter(p)


def normalize_sql(sql: str) -> str:
    """Canonical text form, for the (stricter, less useful) exact-match metric."""
    try:
        return sqlglot.transpile(sql, read="sqlite", write="sqlite", pretty=False)[0].lower()
    except Exception:
        return " ".join(sql.lower().replace(";", "").split())


def is_read_only(sql: str) -> bool:
    """True if the statement only reads data (SELECT / WITH ... SELECT)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return False
    return isinstance(tree, sqlglot.exp.Query)  # SELECT, WITH ... SELECT, UNION, ...


@dataclass
class Score:
    valid: bool          # parsed and ran without error
    correct: bool        # same result rows as the reference
    exact: bool          # same normalized SQL text
    error: str = ""


def score(context: str, gold_sql: str, pred_sql: str, timeout_s: float = 2.0) -> Score:
    con = build_db(context)
    try:
        gold = run_query(con, gold_sql, timeout_s)
        try:
            pred = run_query(con, pred_sql, timeout_s)
        except Exception as e:  # invalid SQL, wrong column, timeout...
            return Score(False, False, False, f"{type(e).__name__}: {e}")
        ordered = "order by" in gold_sql.lower()
        return Score(True, results_match(gold, pred, ordered),
                     normalize_sql(gold_sql) == normalize_sql(pred_sql))
    finally:
        con.close()


def check_against_schema(schema: str, sql: str, timeout_s: float = 1.0) -> str | None:
    """Return an error message if `sql` fails on an empty database with this schema."""
    try:
        con = build_db(schema)
    except Exception as e:
        return f"invalid schema: {e}"
    try:
        run_query(con, sql, timeout_s, max_rows=1)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    finally:
        con.close()
