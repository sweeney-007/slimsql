"""Paired comparison of two eval runs on the same questions (exact McNemar test).

    python scripts/compare.py runs/quant/fp32/eval_fp32.predictions.jsonl runs/lora/lora_r16_all/eval_fp32.predictions.jsonl
"""
import json
import sys
from math import comb


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact p-value: b = only A right, c = only B right."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main(a_path, b_path):
    a, b = load(a_path), load(b_path)
    ids = sorted(set(a) & set(b))
    only_a = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    only_b = sum(b[i]["correct"] and not a[i]["correct"] for i in ids)
    acc_a = sum(a[i]["correct"] for i in ids) / len(ids)
    acc_b = sum(b[i]["correct"] for i in ids) / len(ids)
    print(f"n={len(ids)}  A={acc_a:.3f}  B={acc_b:.3f}  diff={acc_b - acc_a:+.3f}  "
          f"only A right={only_a}  only B right={only_b}  McNemar p={mcnemar_p(only_a, only_b):.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
