import torch

from slimsql.data import Example, collate, encode_for_training, prompt_text
from slimsql.sqlexec import (
    QueryTimeout, build_db, check_against_schema, extract_sql, is_read_only, normalize_sql,
    results_match, run_query, schema_of, score,
)

from .conftest import CONTEXT, SCHEMA


def test_extract_sql_handles_fences_prose_and_extra_statements():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1;"
    assert extract_sql("Here you go:\n```\nSELECT a FROM t\n```\nHope it helps") == "SELECT a FROM t"
    assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1;"
    assert extract_sql("  SELECT 2  ") == "SELECT 2"


def test_schema_of_keeps_only_create_statements():
    s = schema_of(CONTEXT)
    assert "CREATE TABLE sales" in s and "INSERT" not in s


def test_score_execution_vs_exact_match():
    gold = "SELECT SUM(amount) FROM sales WHERE region = 'EU'"
    same_rows_other_text = "SELECT TOTAL(amount) FROM sales WHERE region IN ('EU')"
    s = score(CONTEXT, gold, same_rows_other_text)
    assert s.valid and s.correct and not s.exact      # why execution accuracy is the main metric
    assert score(CONTEXT, gold, gold.lower()).exact
    wrong = score(CONTEXT, gold, "SELECT SUM(amount) FROM sales")
    assert wrong.valid and not wrong.correct
    bad = score(CONTEXT, gold, "SELECT nope FROM sales")
    assert not bad.valid and "no such column" in bad.error


def test_row_order_matters_only_with_order_by():
    a, b = [(1,), (2,)], [(2,), (1,)]
    assert results_match(a, b, ordered=False)
    assert not results_match(a, b, ordered=True)
    assert results_match([(0.123456,)], [(0.12346,)], ordered=False)  # float rounding


def test_runaway_query_is_stopped():
    con = build_db(SCHEMA)
    infinite = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c"
    try:
        run_query(con, infinite, timeout_s=0.2)
        raise AssertionError("expected timeout")
    except QueryTimeout:
        pass


def test_read_only_and_schema_checks():
    assert is_read_only("SELECT * FROM sales")
    assert is_read_only("WITH x AS (SELECT 1) SELECT * FROM x")
    assert not is_read_only("DELETE FROM sales")
    assert not is_read_only("this is not sql")
    assert check_against_schema(SCHEMA, "SELECT region FROM sales") is None
    assert "no such table" in check_against_schema(SCHEMA, "SELECT * FROM orders")
    assert normalize_sql("select  a from t;") == normalize_sql("SELECT a FROM t")


def test_training_labels_mask_the_prompt(tok):
    ex = Example("1", "Total EU sales?", SCHEMA, CONTEXT, "SELECT 1", "basic SQL", "retail")
    enc = encode_for_training(tok, ex, max_len=10_000)
    n_prompt = len(tok(prompt_text(tok, ex.question, ex.schema))["input_ids"])
    assert enc["labels"][:n_prompt] == [-100] * n_prompt          # no loss on the prompt
    assert enc["labels"][n_prompt:] == enc["input_ids"][n_prompt:]  # loss on SQL + end token
    assert len(enc["labels"]) - n_prompt == len("SELECT 1|")
    assert encode_for_training(tok, ex, max_len=20) is None        # too long -> dropped


def test_collate_pads_and_masks():
    b = collate([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}], pad_id=0)
    assert b["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert b["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert b["input_ids"].dtype == torch.long
