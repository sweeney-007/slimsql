"""Inference backends and a dynamic batcher.

LLM generation is much cheaper per request in batches: one forward pass
serves every sequence in the batch. The batcher collects requests that
arrive within `max_wait_ms` (up to `max_batch_size`) and runs them together
in a worker thread, so the event loop stays free to accept more requests.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol

from .data import prompt_text


class Backend(Protocol):
    name: str

    def generate(self, items: list[tuple[str, str]]) -> list[str]:
        """items: (question, schema) pairs -> raw model replies."""


class HFBackend:
    """Transformers model, optionally LoRA-merged and quantized (see modeling.py)."""

    def __init__(self, model: str, quant: str, adapter: str | None, device: str,
                 max_new_tokens: int, torch_threads: int | None = None):
        import torch

        from .modeling import load_model

        if torch_threads:
            torch.set_num_threads(torch_threads)
        self.loaded = load_model(model, quant=quant, adapter=adapter, device=device)
        self.max_new_tokens = max_new_tokens
        self.name = f"{model}{'+lora' if adapter else ''} ({quant})"

    def generate(self, items):
        from .modeling import generate

        tok = self.loaded.tokenizer
        texts, _ = generate(self.loaded, [prompt_text(tok, q, s) for q, s in items], self.max_new_tokens)
        return texts


class FakeBackend:
    """Deterministic stand-in for tests and for running the API without a model."""

    name = "fake"

    def __init__(self, reply: str = "SELECT 1;", delay_s: float = 0.0, fail: bool = False):
        self.reply, self.delay_s, self.fail = reply, delay_s, fail
        self.batch_sizes: list[int] = []

    def generate(self, items):
        self.batch_sizes.append(len(items))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("backend failure")
        return [self.reply for _ in items]


class QueueFull(Exception):
    pass


@dataclass
class _Job:
    question: str
    schema: str
    future: asyncio.Future
    enqueued: float = field(default_factory=time.perf_counter)


@dataclass
class Result:
    text: str
    batch_size: int
    queue_ms: float
    compute_ms: float


class Batcher:
    def __init__(self, backend: Backend, max_batch_size: int = 8, max_wait_ms: int = 25, max_queue: int = 64):
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_ms / 1000
        self.queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=max_queue)
        self._task: asyncio.Task | None = None
        self.batches = 0
        self.batched_items = 0

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    @property
    def depth(self) -> int:
        return self.queue.qsize()

    async def submit(self, question: str, schema: str) -> Result:
        fut = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait(_Job(question, schema, fut))
        except asyncio.QueueFull:
            raise QueueFull from None
        return await fut

    async def _loop(self) -> None:
        while True:
            jobs = [await self.queue.get()]
            deadline = time.perf_counter() + self.max_wait
            while len(jobs) < self.max_batch_size:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    jobs.append(await asyncio.wait_for(self.queue.get(), left))
                except asyncio.TimeoutError:
                    break
            jobs = [j for j in jobs if not j.future.cancelled()]  # caller timed out meanwhile
            if not jobs:
                continue
            start = time.perf_counter()
            try:
                texts = await asyncio.to_thread(self.backend.generate, [(j.question, j.schema) for j in jobs])
            except Exception as e:
                for j in jobs:
                    if not j.future.done():
                        j.future.set_exception(e)
                continue
            compute_ms = (time.perf_counter() - start) * 1000
            self.batches += 1
            self.batched_items += len(jobs)
            for j, t in zip(jobs, texts):
                if not j.future.done():
                    j.future.set_result(Result(t, len(jobs), (start - j.enqueued) * 1000, compute_ms))
