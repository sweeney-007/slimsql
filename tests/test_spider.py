"""Spider loader and scorer, on a tiny fake Spider folder (no download needed)."""
import json
import sqlite3

import pytest

from slimsql.spider import category, load_spider, score_db


@pytest.fixture
def spider_root(tmp_path):
    db_dir = tmp_path / "database" / "music"
    db_dir.mkdir(parents=True)
    con = sqlite3.connect(db_dir / "music.sqlite")
    con.executescript("""
        CREATE TABLE singer (id INT PRIMARY KEY, name TEXT, age INT);
        CREATE TABLE song (id INT, singer_id INT, title TEXT);
        INSERT INTO singer VALUES (1, 'Ana', 30), (2, 'Bo', 25), (3, 'Cy', 41);
        INSERT INTO song VALUES (1, 1, 'Rain'), (2, 1, 'Sun'), (3, 3, 'Snow');
    """)
    con.commit()
    con.close()
    items = [
        {"db_id": "music", "question": "How many singers are there?", "query": "SELECT count(*) FROM singer"},
        {"db_id": "music", "question": "Names of singers with a song, by name.",
         "query": "SELECT DISTINCT T1.name FROM singer AS T1 JOIN song AS T2 ON T1.id = T2.singer_id ORDER BY T1.name"},
        {"db_id": "music", "question": "Singers older than average?",
         "query": "SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)"},
    ]
    (tmp_path / "dev.json").write_text(json.dumps(items))
    return tmp_path


def test_load_spider_reads_questions_schema_and_categories(spider_root):
    rows = load_spider(spider_root)
    assert len(rows) == 3 and rows[0].db_id == "music"
    assert "CREATE TABLE singer" in rows[0].schema and "CREATE TABLE song" in rows[0].schema
    assert [r.complexity for r in rows] == ["single-table", "join", "nested"]
    assert len(load_spider(spider_root, limit=2)) == 2


def test_category_buckets():
    assert category("SELECT a FROM t") == "single-table"
    assert category("SELECT a FROM t1, t2 WHERE t1.x = t2.y") == "join"
    assert category("SELECT a FROM t UNION SELECT b FROM u") == "nested"
    assert category("SELECT a FROM t WHERE x IN (SELECT y FROM u)") == "nested"


def test_score_db_is_execution_based(spider_root):
    db = load_spider(spider_root)[0].db_path
    assert score_db(db, "SELECT count(*) FROM singer", "SELECT COUNT(id) FROM singer").correct
    assert not score_db(db, "SELECT count(*) FROM singer", "SELECT count(*) FROM singer WHERE age > 26").correct
    bad = score_db(db, "SELECT count(*) FROM singer", "SELECT nope FROM singer")
    assert not bad.valid and "OperationalError" in bad.error


def test_score_db_respects_order_only_when_gold_orders(spider_root):
    db = load_spider(spider_root)[0].db_path
    gold = "SELECT name FROM singer ORDER BY name"
    assert not score_db(db, gold, "SELECT name FROM singer ORDER BY name DESC").correct
    assert score_db(db, "SELECT name FROM singer", "SELECT name FROM singer ORDER BY name DESC").correct


def test_score_db_cannot_modify_the_database(spider_root):
    db = load_spider(spider_root)[0].db_path
    s = score_db(db, "SELECT count(*) FROM singer", "DELETE FROM singer")
    assert not s.correct
    assert score_db(db, "SELECT count(*) FROM singer", "SELECT 3").correct  # rows still there


def test_training_rows_match_example_shape(spider_root):
    from slimsql.data import Example
    from slimsql.spider import training_rows

    (spider_root / "train_spider.json").write_text((spider_root / "dev.json").read_text())
    (spider_root / "train_others.json").write_text("[]")
    rows = training_rows(spider_root)
    assert len(rows) == 3
    ex = Example(**rows[2])  # loads as a training Example
    assert ex.id == "train_spider-2" and ex.complexity == "nested" and ex.domain == "music"
    assert ex.context == "" and "CREATE TABLE song" in ex.schema
