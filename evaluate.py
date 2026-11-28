"""Measure accuracy, speed and size of one model configuration.

Accuracy is execution accuracy: the generated query is run against the
example's SQLite data and counts as correct if it returns the same rows as
the reference query.

Examples:
    python evaluate.py --quant fp32 --n 200 --out runs/eval_base_fp32.json
    python evaluate.py --adapter runs/lora_r16/adapter --quant int8-dynamic --n 200
    python evaluate.py --dataset spider --n 0 --out runs/spider/base_fp32.json --save-predictions

With --dataset spider the questions come from the Spider dev set (human-written,
20 unseen multi-table databases; see slimsql/spider.py) and queries run on the
real database files.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from slimsql.data import load_jsonl, prompt_text
from slimsql.modeling import DEFAULT_MODEL, QUANTS, generate, load_model
from slimsql.spider import load_spider, score_db
from slimsql.sqlexec import extract_sql, score


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder")
    ap.add_argument("--quant", default="fp32", choices=QUANTS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dataset", default="synthetic", choices=("synthetic", "spider"))
    ap.add_argument("--data", default="data")
    ap.add_argument("--spider-root", default="data/spider/spider_data")
    ap.add_argument("--n", type=int, default=200, help="number of eval questions (0 = all)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--latency-samples", type=int, default=10,
                    help="extra single-request runs to measure latency (batch size 1)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--save-predictions", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    L = load_model(args.model, quant=args.quant, adapter=args.adapter, device=args.device)
    if args.dataset == "spider":
        rows = load_spider(args.spider_root, args.n or None)
        score_fn = lambda e, sql: score_db(e.db_path, e.sql, sql)  # noqa: E731
    else:
        rows = load_jsonl(Path(args.data) / "eval.jsonl", args.n or None)
        score_fn = lambda e, sql: score(e.context, e.sql, sql)  # noqa: E731

    preds, gen_seconds, new_tokens = [], 0.0, 0
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        texts, st = generate(L, [prompt_text(L.tokenizer, e.question, e.schema) for e in chunk],
                             args.max_new_tokens)
        preds += texts
        gen_seconds += st["seconds"]
        new_tokens += st["new_tokens"]
        print(f"  {min(i + args.batch, len(rows))}/{len(rows)}", end="\r", file=sys.stderr, flush=True)

    scores = [score_fn(e, extract_sql(p)) for e, p in zip(rows, preds)]
    by = defaultdict(list)
    for e, s in zip(rows, scores):
        by[e.complexity].append(s.correct)

    lat = []
    for e in rows[: args.latency_samples]:
        t0 = time.perf_counter()
        generate(L, [prompt_text(L.tokenizer, e.question, e.schema)], args.max_new_tokens)
        lat.append(time.perf_counter() - t0)

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    n = len(rows)
    res = {
        "dataset": args.dataset, "model": args.model, "adapter": args.adapter, "quant": args.quant, "device": L.device, "n": n,
        "exec_accuracy": round(sum(s.correct for s in scores) / n, 4),
        "valid_sql": round(sum(s.valid for s in scores) / n, 4),
        "exact_match": round(sum(s.exact for s in scores) / n, 4),
        "by_complexity": {k: {"n": len(v), "acc": round(sum(v) / len(v), 3)} for k, v in sorted(by.items())},
        "size_mb": round(L.size_mb), "load_seconds": round(L.load_seconds, 1), "peak_rss_mb": round(peak_mb),
        "throughput_tok_s": round(new_tokens / gen_seconds, 1), "batch": args.batch,
        "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
        "latency_max_s": round(max(lat), 2) if lat else None,
    }
    if L.device == "cuda":
        import torch
        res["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        if args.save_predictions:
            with open(Path(args.out).with_suffix(".predictions.jsonl"), "w") as f:
                for e, p, s in zip(rows, preds, scores):
                    f.write(json.dumps({"id": e.id, "question": e.question, "gold": e.sql,
                                        "pred": extract_sql(p), "correct": s.correct, "error": s.error}) + "\n")
    return res


if __name__ == "__main__":
    main()
