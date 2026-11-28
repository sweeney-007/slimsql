import asyncio

import pytest
from fastapi.testclient import TestClient

from slimsql.api import create_app
from slimsql.config import Settings
from slimsql.engine import Batcher, FakeBackend, QueueFull

from .conftest import SCHEMA

Q = {"question": "Total sales in the EU?", "schema": SCHEMA}


def client(backend=None, **overrides):
    s = Settings(backend="fake", **overrides)
    return TestClient(create_app(s, backend or FakeBackend("```sql\nSELECT SUM(amount) FROM sales;\n```")))


# ---------- batcher ----------

async def test_concurrent_requests_are_batched():
    be = FakeBackend(delay_s=0.05)
    b = Batcher(be, max_batch_size=8, max_wait_ms=30)
    b.start()
    res = await asyncio.gather(*[b.submit(f"q{i}", SCHEMA) for i in range(16)])
    await b.stop()
    assert len(res) == 16
    assert max(be.batch_sizes) > 1 and len(be.batch_sizes) < 16   # fewer model calls than requests
    assert all(n <= 8 for n in be.batch_sizes)


async def test_full_queue_is_rejected_not_queued_forever():
    b = Batcher(FakeBackend(), max_queue=1)   # worker not started: nothing drains the queue
    first = asyncio.create_task(b.submit("q1", SCHEMA))
    await asyncio.sleep(0)
    with pytest.raises(QueueFull):
        await b.submit("q2", SCHEMA)
    first.cancel()


async def test_backend_errors_reach_every_caller():
    b = Batcher(FakeBackend(fail=True), max_wait_ms=10)
    b.start()
    results = await asyncio.gather(b.submit("a", SCHEMA), b.submit("b", SCHEMA), return_exceptions=True)
    await b.stop()
    assert all(isinstance(r, RuntimeError) for r in results)


# ---------- API ----------

def test_generates_validated_sql():
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/ready").json()["status"] == "ready"
        r = c.post("/v1/sql", json=Q)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["sql"] == "SELECT SUM(amount) FROM sales;"   # fences stripped
        assert body["valid"] is True and body["read_only"] is True and body["error"] is None
        assert body["batch_size"] == 1
        assert r.headers["x-request-id"]


def test_sql_that_fails_on_the_schema_is_flagged():
    with client(FakeBackend("SELECT revenue FROM sales")) as c:
        body = c.post("/v1/sql", json=Q).json()
        assert body["valid"] is False and "no such column" in body["error"]
        assert c.post("/v1/sql", json={**Q, "validate": False}).json()["valid"] is None


def test_write_queries_are_marked_not_read_only():
    with client(FakeBackend("DELETE FROM sales")) as c:
        assert c.post("/v1/sql", json=Q).json()["read_only"] is False


def test_input_errors():
    with client(max_question_chars=50) as c:
        assert c.post("/v1/sql", json={"question": "hi"}).status_code == 422            # missing schema
        r = c.post("/v1/sql", json={**Q, "schema": "CREATE TABLE oops (;"})
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_schema"
        r = c.post("/v1/sql", json={**Q, "question": "x" * 60})
        assert r.status_code == 413
        assert r.json()["request_id"] == r.headers["x-request-id"]


def test_timeout_and_backend_failure_return_clean_errors():
    with client(FakeBackend(delay_s=0.5), request_timeout_s=0.1) as c:
        r = c.post("/v1/sql", json=Q)
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
    with client(FakeBackend(fail=True)) as c:
        r = c.post("/v1/sql", json=Q)
        assert r.status_code == 500 and r.json()["error"]["code"] == "generation_failed"
        assert "backend failure" not in r.text   # internal details are not leaked


def test_metrics_endpoint():
    with client() as c:
        c.post("/v1/sql", json=Q)
        c.post("/v1/sql", json={**Q, "schema": "CREATE TABLE oops (;"})
        text = c.get("/metrics").text
        assert 'slimsql_requests_total{status="200"} 1' in text
        assert 'slimsql_requests_total{status="400"} 1' in text
        assert "slimsql_request_seconds_count 1" in text
        assert 'slimsql_batch_size{size="1"} 1' in text
