"""Dataset loading, filtering, prompts and tokenization.

Data: gretelai/synthetic_text_to_sql (100k train / 5.8k test, Apache-2.0).
Each row has a question, CREATE + INSERT statements and a reference query.
We keep rows whose reference query runs in SQLite, so every example can be
scored by execution.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .sqlexec import build_db, is_read_only, run_query, schema_of

DATASET = "gretelai/synthetic_text_to_sql"

SYSTEM_PROMPT = (
    "You are an expert in SQLite. Given a database schema and a question, write one "
    "SQLite query that answers the question. Reply with the SQL only."
)


@dataclass
class Example:
    id: str
    question: str
    schema: str          # CREATE statements only (shown to the model)
    context: str         # CREATE + INSERT statements (used for scoring)
    sql: str             # reference query
    complexity: str
    domain: str


def user_message(question: str, schema: str) -> str:
    return f"Schema:\n{schema}\n\nQuestion: {question}"


def messages(question: str, schema: str, answer: str | None = None) -> list[dict]:
    m = [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": user_message(question, schema)}]
    if answer is not None:
        m.append({"role": "assistant", "content": answer})
    return m


def _usable(row: dict, for_eval: bool) -> Example | None:
    try:
        con = build_db(row["sql_context"])
        try:
            rows = run_query(con, row["sql"], timeout_s=1.0)
        finally:
            con.close()
        schema = schema_of(row["sql_context"])
    except Exception:
        return None
    if for_eval and (not rows or not is_read_only(row["sql"])):
        return None  # eval: only SELECTs that return rows, so a match is meaningful
    return Example(str(row["id"]), row["sql_prompt"], schema, row["sql_context"],
                   row["sql"].strip(), row["sql_complexity"], row["domain"])


def prepare(out_dir: str | Path, n_train: int = 20_000, n_eval: int = 500, seed: int = 0) -> dict:
    """Download, filter and save train.jsonl / eval.jsonl. Returns counts."""
    from datasets import load_dataset

    ds = load_dataset(DATASET)
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_idx = list(range(len(ds["test"])))
    rng.shuffle(test_idx)
    eval_rows = []
    for i in test_idx:
        ex = _usable(ds["test"][i], for_eval=True)
        if ex:
            eval_rows.append(ex)
        if len(eval_rows) >= n_eval:
            break

    train_idx = list(range(len(ds["train"])))
    rng.shuffle(train_idx)
    train_rows = []
    for i in train_idx:
        ex = _usable(ds["train"][i], for_eval=False)
        if ex:
            train_rows.append(ex)
        if len(train_rows) >= n_train:
            break

    for name, rows in (("train", train_rows), ("eval", eval_rows)):
        with open(out / f"{name}.jsonl", "w") as f:
            for ex in rows:
                f.write(json.dumps(asdict(ex)) + "\n")
    meta = {"dataset": DATASET, "seed": seed, "train": len(train_rows), "eval": len(eval_rows)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_jsonl(path: str | Path, limit: int | None = None) -> list[Example]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(Example(**json.loads(line)))
            if limit and len(rows) >= limit:
                break
    return rows


def prompt_text(tokenizer, question: str, schema: str) -> str:
    return tokenizer.apply_chat_template(messages(question, schema), tokenize=False,
                                         add_generation_prompt=True)


def encode_for_training(tokenizer, ex: Example, max_len: int = 512) -> dict | None:
    """Token ids plus labels where the prompt is masked out (-100).

    The loss is computed on the answer only: the model learns to write SQL,
    not to repeat the schema. Returns None if the example is too long.
    """
    prompt = prompt_text(tokenizer, ex.question, ex.schema)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    end = tokenizer.eos_token or ""
    a_ids = tokenizer(ex.sql + end, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad a training batch."""
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}
