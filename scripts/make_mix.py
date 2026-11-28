"""Build a training set that mixes Spider's human-written questions with synthetic ones.

Takes every Spider training question (train_spider + train_others, 146
databases, none of them in Spider dev) and an equal-size random sample of
data/train.jsonl, shuffles them together and writes <out>/train.jsonl.

    python scripts/make_mix.py                  # -> data/mix/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slimsql.spider import training_rows  # noqa: E402


def build(spider_root: str, synthetic: str, out: str, seed: int = 0) -> dict:
    rng = random.Random(seed)
    spider = training_rows(spider_root)
    synth = [json.loads(line) for line in open(synthetic)]
    synth = rng.sample(synth, min(len(spider), len(synth)))
    rows = spider + synth
    rng.shuffle(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"seed": seed, "spider": len(spider), "synthetic": len(synth), "total": len(rows),
            "spider_by_type": dict(Counter(r["complexity"] for r in spider))}
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spider-root", default="data/spider/spider_data")
    ap.add_argument("--synthetic", default="data/train.jsonl")
    ap.add_argument("--out", default="data/mix")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(build(a.spider_root, a.synthetic, a.out, a.seed), indent=2))
