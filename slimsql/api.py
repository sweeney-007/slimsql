"""FastAPI service: question + schema in, checked SQL out.

    uv run fastapi run slimsql/api.py            # real model (settings from env)
    SLIMSQL_BACKEND=fake uv run fastapi dev slimsql/api.py   # no model, for trying the API
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .engine import Backend, Batcher, FakeBackend, HFBackend, QueueFull
from .sqlexec import build_db, check_against_schema, extract_sql, is_read_only

LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, float("inf"))


class SQLRequest(BaseModel):
    question: str = Field(min_length=3)
    schema_sql: str = Field(min_length=10, alias="schema",
                            description="CREATE TABLE statements (SQLite dialect)")
    validate_sql: bool | None = Field(None, alias="validate",
                                      description="override the server default for checking the SQL")

    model_config = {"populate_by_name": True}


class SQLResponse(BaseModel):
    sql: str
    valid: bool | None        # None when validation was skipped
    read_only: bool
    error: str | None = None  # why validation failed
    model: str
    batch_size: int
    queue_ms: float
    compute_ms: float
    total_ms: float


class Metrics:
    """Tiny Prometheus text-format exporter (no extra dependency)."""

    def __init__(self):
        self.requests = Counter()
        self.latency = Counter()
        self.latency_sum = 0.0
        self.latency_count = 0
        self.batch_hist = Counter()

    def observe(self, status: int, seconds: float | None = None, batch: int | None = None):
        self.requests[status] += 1
        if seconds is not None:
            self.latency_sum += seconds
            self.latency_count += 1
            for b in LATENCY_BUCKETS:
                if seconds <= b:
                    self.latency[b] += 1
        if batch:
            self.batch_hist[batch] += 1

    def render(self, queue_depth: int, batches: int, batched: int) -> str:
        out = ["# TYPE slimsql_requests_total counter"]
        out += [f'slimsql_requests_total{{status="{s}"}} {n}' for s, n in sorted(self.requests.items())]
        out.append("# TYPE slimsql_request_seconds histogram")
        for b in LATENCY_BUCKETS:
            le = "+Inf" if b == float("inf") else b
            out.append(f'slimsql_request_seconds_bucket{{le="{le}"}} {self.latency[b]}')
        out += [f"slimsql_request_seconds_sum {self.latency_sum:.4f}",
                f"slimsql_request_seconds_count {self.latency_count}",
                "# TYPE slimsql_batch_size counter"]
        out += [f'slimsql_batch_size{{size="{k}"}} {v}' for k, v in sorted(self.batch_hist.items())]
        out += ["# TYPE slimsql_queue_depth gauge", f"slimsql_queue_depth {queue_depth}",
                "# TYPE slimsql_batches_total counter", f"slimsql_batches_total {batches}",
                "# TYPE slimsql_batched_requests_total counter", f"slimsql_batched_requests_total {batched}"]
        return "\n".join(out) + "\n"


def make_backend(s: Settings) -> Backend:
    if s.backend == "fake":
        return FakeBackend()
    return HFBackend(s.model, s.quant, s.adapter, s.device, s.max_new_tokens, s.torch_threads)


def create_app(settings: Settings | None = None, backend: Backend | None = None) -> FastAPI:
    s = settings or get_settings()
    state: dict = {"ready": False}
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        b = backend or await asyncio.to_thread(make_backend, s)  # model load off the event loop
        state["batcher"] = Batcher(b, s.max_batch_size, s.max_wait_ms, s.max_queue)
        state["batcher"].start()
        state["model"] = b.name
        state["ready"] = True
        yield
        await state["batcher"].stop()

    app = FastAPI(title="slimsql", version="0.1.0", lifespan=lifespan,
                  description="Text-to-SQL with a small, quantized, LoRA-tuned model.")

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.rid = rid
        resp = await call_next(request)
        resp.headers["x-request-id"] = rid
        return resp

    def error(status: int, code: str, message: str, request: Request, headers: dict | None = None):
        metrics.observe(status)
        return JSONResponse({"error": {"code": code, "message": message}, "request_id": request.state.rid},
                            status_code=status, headers=headers)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if not state["ready"]:
            raise HTTPException(503, "model loading")
        return {"status": "ready", "model": state["model"], "queue_depth": state["batcher"].depth}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prom():
        b = state.get("batcher")
        return metrics.render(b.depth if b else 0, b.batches if b else 0, b.batched_items if b else 0)

    @app.post("/v1/sql", response_model=SQLResponse)
    async def generate_sql(req: SQLRequest, request: Request):
        if not state["ready"]:
            return error(503, "not_ready", "model is still loading", request, {"Retry-After": "5"})
        if len(req.question) > s.max_question_chars or len(req.schema_sql) > s.max_schema_chars:
            return error(413, "too_large",
                         f"question max {s.max_question_chars} chars, schema max {s.max_schema_chars} chars", request)
        try:
            build_db(req.schema_sql).close()
        except Exception as e:
            return error(400, "invalid_schema", f"schema is not valid SQLite: {e}", request)

        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(state["batcher"].submit(req.question, req.schema_sql), s.request_timeout_s)
        except QueueFull:
            return error(503, "overloaded", "server is busy, retry shortly", request, {"Retry-After": "2"})
        except asyncio.TimeoutError:
            return error(504, "timeout", f"generation took longer than {s.request_timeout_s}s", request)
        except Exception:
            return error(500, "generation_failed", "the model failed to generate a reply", request)

        sql = extract_sql(res.text)
        do_validate = s.validate_sql if req.validate_sql is None else req.validate_sql
        err = check_against_schema(req.schema_sql, sql) if do_validate else None
        total = time.perf_counter() - t0
        metrics.observe(200, total, res.batch_size)
        return SQLResponse(sql=sql, valid=(err is None) if do_validate else None, read_only=is_read_only(sql),
                           error=err, model=state["model"], batch_size=res.batch_size,
                           queue_ms=round(res.queue_ms, 1), compute_ms=round(res.compute_ms, 1),
                           total_ms=round(total * 1000, 1))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        return error(500, "internal", "internal server error", request)

    return app


app = create_app()
