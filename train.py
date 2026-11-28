"""Fine-tune with LoRA (or QLoRA / DoRA) on the text-to-SQL data.

A plain PyTorch training loop (no Trainer), so every step is visible:
masked-prompt loss, gradient accumulation, warmup + cosine schedule,
gradient clipping.

Examples:
    python train.py --out runs/lora_r16 --steps 300
    python train.py --out runs/qlora_7b --model Qwen/Qwen2.5-Coder-7B-Instruct --quant nf4   # CUDA
    python train.py --out runs/attn_only --targets attn
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import sys
import time
from pathlib import Path

import torch

from slimsql.data import collate, encode_for_training, load_jsonl
from slimsql.modeling import DEFAULT_MODEL, load_model

TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="data")
    ap.add_argument("--quant", default="fp32", choices=["fp32", "bf16", "nf4", "int8"],
                    help="precision of the frozen base model (nf4 = QLoRA, needs CUDA)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 2*r)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="all", choices=list(TARGETS))
    ap.add_argument("--dora", action="store_true", help="weight-decomposed LoRA (DoRA)")
    ap.add_argument("--n-train", type=int, default=None, help="use only this many examples")
    ap.add_argument("--steps", type=int, default=300, help="optimizer steps")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=10)
    return ap.parse_args(argv)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def main(argv=None):
    args = parse(argv)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    L = load_model(args.model, quant=args.quant, device=args.device, for_training=True)
    model, tok, device = L.model, L.tokenizer, ("cuda" if args.quant in ("nf4", "int8") else L.device)
    if args.quant in ("nf4", "int8"):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_checkpointing)
    elif args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha or 2 * args.r, lora_dropout=args.dropout,
                     target_modules=TARGETS[args.targets], use_dora=args.dora, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)", flush=True)

    rows = load_jsonl(Path(args.data) / "train.jsonl", args.n_train)
    encoded = [e for e in (encode_for_training(tok, ex, args.max_len) for ex in rows) if e]
    print(f"training examples: {len(encoded)} (dropped {len(rows) - len(encoded)} longer than {args.max_len} tokens)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    model.train()
    order: list[int] = []
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "loss", "lr", "seconds"])
    t0 = time.perf_counter()
    seen = 0
    run_loss, run_n = 0.0, 0
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        for _ in range(args.grad_accum):
            if len(order) < args.batch:
                order = list(range(len(encoded)))
                random.shuffle(order)
            idx, order = order[: args.batch], order[args.batch:]
            batch = collate([encoded[i] for i in idx], tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item()
            seen += len(idx)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run_n += 1
        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            el = time.perf_counter() - t0
            log.writerow([step + 1, round(run_loss / run_n, 4), lr_at(step, args), round(el, 1)])
            log_f.flush()
            print(f"step {step + 1}/{args.steps}  loss {run_loss / run_n:.4f}  {el / (step + 1):.2f}s/step", flush=True)
            run_loss, run_n = 0.0, 0
    log_f.close()

    model.save_pretrained(out / "adapter")
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    stats = {"args": vars(args), "trainable_params": trainable, "total_params": total,
             "train_examples": len(encoded), "examples_seen": seen,
             "train_seconds": round(time.perf_counter() - t0, 1), "peak_rss_mb": round(peak_mb),
             "device": device}
    if device == "cuda":
        stats["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "train.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
