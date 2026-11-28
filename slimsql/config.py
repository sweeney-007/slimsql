"""Service settings, read from environment variables (prefix SLIMSQL_) or .env."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SLIMSQL_", env_file=".env", extra="ignore")

    # model
    backend: Literal["hf", "fake"] = "hf"
    model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    adapter: str | None = None            # LoRA adapter folder (merged at load time)
    quant: str = "int8-pc-mixed"          # int8 with down_proj kept fp32: no accuracy loss, see docs/RESULTS.md
    device: str = "auto"
    max_new_tokens: int = 160
    torch_threads: int | None = None

    # dynamic batching
    max_batch_size: int = 8
    max_wait_ms: int = 25                 # how long to wait for more requests to fill a batch
    max_queue: int = 64                   # beyond this, reply 503 instead of queueing forever

    # requests
    request_timeout_s: float = 60.0
    max_question_chars: int = 1_000
    max_schema_chars: int = 12_000
    validate_sql: bool = True             # run the generated SQL against the schema (empty tables)


@lru_cache
def get_settings() -> Settings:
    return Settings()
