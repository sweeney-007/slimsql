"""Run a suite of train/eval variants and write a results table.

Each variant runs in its own process, so memory numbers are clean.
Finished variants are skipped on re-run (delete the folder to redo one).

Suites (see docs/RESEARCH.md for the questions each one answers):
    quant    base model in each precision                      (CPU: fp32 and three int8 schemes)
    lora     LoRA fine-tune, then evaluated in fp32 and int8   (does quantization undo fine-tuning?)
    rank     LoRA rank 4 / 16 / 64
    targets  LoRA on attention only / MLP only / all layers
    data     500 / 2000 / 8000 training examples
    gpu      fp16 / int8 / nf4 base, then QLoRA evaluated in fp16 and nf4 (CUDA, e.g. Colab)

Examples:
    python experiments.py --suite quant --n 200
    python experiments.py --suite lora --n 200 -- --steps 200 --batch 4 --grad-accum 2
    python experiments.py --suite gpu --dataset spider --n 0 --only base_fp16 base_nf4 qlora_nf4

--dataset spider evaluates on the Spider dev set (n 0 = all 1,034 questions); its
results go to eval_<label>_spider.json and results_spider.md next to the others.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable

# variant name -> (train args or None, list of (eval label, eval args))
SUITES: dict[str, dict] = {
    "quant": {
        "fp32": (None, [("fp32", ["--quant", "fp32"])]),
        "int8-dynamic": (None, [("int8-dynamic", ["--quant", "int8-dynamic"])]),
        "int8-pc": (None, [("int8-pc", ["--quant", "int8-pc"])]),
        "int8-pc-mixed": (None, [("int8-pc-mixed", ["--quant", "int8-pc-mixed"])]),
    },
    "lora": {
        "lora_r16_all": ([], [("fp32", ["--quant", "fp32"]), ("int8-dynamic", ["--quant", "int8-dynamic"]),
                              ("int8-pc", ["--quant", "int8-pc"]), ("int8-pc-mixed", ["--quant", "int8-pc-mixed"])]),
    },
    "rank": {f"r{r}": (["--r", str(r)], [("fp32", ["--quant", "fp32"])]) for r in (4, 16, 64)},
    "targets": {t: (["--targets", t], [("fp32", ["--quant", "fp32"])]) for t in ("attn", "mlp", "all")},
    "data": {f"n{n}": (["--n-train", str(n)], [("fp32", ["--quant", "fp32"])]) for n in (500, 2000, 8000)},
    "gpu": {
        "base_fp16": (None, [("fp16", ["--quant", "fp16"])]),
        "base_int8": (None, [("int8", ["--quant", "int8"])]),
        "base_nf4": (None, [("nf4", ["--quant", "nf4"])]),
        "qlora_nf4": (["--quant", "nf4"], [("fp16", ["--quant", "fp16"]), ("nf4", ["--quant", "nf4"])]),
    },
}

COLUMNS = ["variant", "eval", "exec_accuracy", "valid_sql", "exact_match", "size_mb",
           "throughput_tok_s", "latency_p50_s", "peak_rss_mb", "train_min", "trainable_params"]


def run(cmd: list[str], log: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=list(SUITES))
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=200, help="eval questions per variant (0 = all)")
    ap.add_argument("--dataset", default="synthetic", choices=("synthetic", "spider"))
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--only", nargs="*", help="run only these variants")
    args = ap.parse_args(argv)

    root = Path(args.runs_dir) / args.suite
    root.mkdir(parents=True, exist_ok=True)
    model_arg = ["--model", args.model] if args.model else []
    suffix = "" if args.dataset == "synthetic" else f"_{args.dataset}"
    rows = []
    for name, (train_args, evals) in SUITES[args.suite].items():
        if args.only and name not in args.only:
            continue
        vdir = root / name
        vdir.mkdir(exist_ok=True)
        adapter = []
        train_stats = {}
        if train_args is not None:
            if not (vdir / "train.json").exists():
                run([PY, "train.py", "--out", str(vdir), *model_arg, *train_args, *extra], vdir / "train.log")
            train_stats = json.loads((vdir / "train.json").read_text())
            adapter = ["--adapter", str(vdir / "adapter")]
        for label, eval_args in evals:
            res_path = vdir / f"eval_{label}{suffix}.json"
            if not res_path.exists():
                run([PY, "evaluate.py", "--n", str(args.n), "--out", str(res_path), "--save-predictions",
                     "--dataset", args.dataset, *model_arg, *adapter, *eval_args], vdir / f"eval{suffix}.log")
            res = json.loads(res_path.read_text())
            res.update(variant=name, eval=label,
                       train_min=round(train_stats["train_seconds"] / 60, 1) if train_stats else "",
                       trainable_params=f"{train_stats['trainable_params'] / 1e6:.1f}M" if train_stats else "")
            rows.append(res)
            print(f"{name:>16} {label:>13}  acc {res['exec_accuracy']:.3f}  {res['size_mb']} MB  "
                  f"{res['throughput_tok_s']} tok/s", flush=True)

    n_text = args.n or "all"
    lines = [f"# {args.suite} suite ({args.dataset})", "",
             f"{n_text} eval questions; execution accuracy = same result rows as the reference query.", "",
             "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in COLUMNS) + " |")
    (root / f"results{suffix}.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {root / f'results{suffix}.md'}")


if __name__ == "__main__":
    main()
