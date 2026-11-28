"""Spider dev set: a human-written text-to-SQL benchmark on unseen databases.

Spider (Yu et al., 2018) has questions written by people over real multi-table
SQLite databases. The dev set has 1,034 questions on 20 databases, none of
which appear in Spider's training split, and none of which slimsql was trained
on. It tests whether the model generalizes beyond the synthetic data it was
fine-tuned on.

Get the data with `python -m slimsql.spider` (downloads the official zip linked
from https://yale-lily.github.io/spider, about 200 MB, into data/spider/), or
unzip it yourself so that `<root>/dev.json` and
`<root>/database/<db_id>/<db_id>.sqlite` exist.

Scoring is execution accuracy, as in the rest of slimsql: the predicted query
and the reference query run on the real database (opened read-only) and the
result rows are compared.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .sqlexec import Score, normalize_sql, results_match, run_query


@dataclass
class SpiderExample:
    id: str
    question: str
    schema: str          # CREATE statements of the database (shown to the model)
    db_path: str         # SQLite file used for scoring
    sql: str             # reference query
    complexity: str      # single-table / join / nested (see `category`)
    db_id: str


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    """Open a database read-only, so a generated query can never change it."""
    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")  # a few Spider DBs hold bad UTF-8
    return con


@lru_cache(maxsize=None)
def db_schema(db_path: str) -> str:
    """The CREATE TABLE statements of a database, one per line."""
    con = connect_ro(db_path)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    finally:
        con.close()
    return "\n".join(" ".join(r[0].split()) + ";" for r in rows)


_SET_OP = re.compile(r"\b(union|intersect|except)\b", re.I)
_JOIN = re.compile(r"\bjoin\b", re.I)


def category(sql: str) -> str:
    """A simple structural bucket for the reference query.

    nested: a subquery or a set operation (UNION / INTERSECT / EXCEPT)
    join: several tables, no nesting
    single-table: everything else

    This is not Spider's official easy/medium/hard/extra hardness, which needs
    the official parser; it is a coarse split that is easy to explain.
    """
    s = sql.lower()
    if s.count("select") > 1 or _SET_OP.search(s):
        return "nested"
    if _JOIN.search(s) or re.search(r"\bfrom\s+\w+(\s+as\s+\w+)?\s*,", s):
        return "join"
    return "single-table"


def load_spider(root: str | Path, limit: int | None = None, split: str = "dev") -> list[SpiderExample]:
    root = Path(root)
    items = json.loads((root / f"{split}.json").read_text())
    rows = []
    for i, it in enumerate(items):
        db = root / "database" / it["db_id"] / f"{it['db_id']}.sqlite"
        rows.append(SpiderExample(f"{split}-{i}", it["question"].strip(), db_schema(str(db)), str(db),
                                  it["query"].strip(), category(it["query"]), it["db_id"]))
        if limit and len(rows) >= limit:
            break
    return rows


TRAIN_FILES = ("train_spider.json", "train_others.json")


def training_rows(root: str | Path) -> list[dict]:
    """Spider's training questions (8,659 on 146 databases, none shared with dev).

    Returned in the same shape as slimsql.data.Example, so train.py can read
    them from a train.jsonl. `context` is empty: training only needs the schema
    prompt and the reference query, not the data.
    """
    root = Path(root)
    rows = []
    for name in TRAIN_FILES:
        for i, it in enumerate(json.loads((root / name).read_text())):
            db = root / "database" / it["db_id"] / f"{it['db_id']}.sqlite"
            rows.append({"id": f"{Path(name).stem}-{i}", "question": it["question"].strip(),
                         "schema": db_schema(str(db)), "context": "", "sql": it["query"].strip(),
                         "complexity": category(it["query"]), "domain": it["db_id"]})
    return rows


def score_db(db_path: str | Path, gold_sql: str, pred_sql: str, timeout_s: float = 5.0) -> Score:
    """Execution accuracy on a real database file (read-only)."""
    con = connect_ro(db_path)
    try:
        gold = run_query(con, gold_sql, timeout_s)
        try:
            pred = run_query(con, pred_sql, timeout_s)
        except Exception as e:  # invalid SQL, unknown column, timeout, attempted write...
            return Score(False, False, False, f"{type(e).__name__}: {e}")
        ordered = "order by" in gold_sql.lower()
        return Score(True, results_match(gold, pred, ordered),
                     normalize_sql(gold_sql) == normalize_sql(pred_sql))
    finally:
        con.close()


SPIDER_ZIP = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"


def download(dest: str | Path = "data/spider") -> Path:
    """Download and unzip the official Spider 1.0 release; returns the data root."""
    import urllib.request
    import zipfile

    dest = Path(dest)
    root = dest / "spider_data"
    if (root / "dev.json").exists():
        return root
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "spider_data.zip"
    print(f"downloading Spider (~200 MB) to {zpath}")
    urllib.request.urlretrieve(SPIDER_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    zpath.unlink()
    return root


if __name__ == "__main__":
    print(download())
