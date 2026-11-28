"""Chart: accuracy of each int8 scheme, base vs fine-tuned (docs/results/int8_schemes.png).

    uv run --with "matplotlib<3.9" python scripts/plot_results.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BASE, TUNED = "#2a78d6", "#eb6834"
schemes = [("fp32", "fp32\n(1,885 MB)"), ("int8-dynamic", "int8, 1 scale\nper matrix (861 MB)"),
           ("int8-pc", "int8, 1 scale\nper row (866 MB)"), ("int8-pc-mixed", "int8 per row,\ndown_proj fp32 (1,165 MB)")]
base_dir = {"fp32": "fp32", "int8-dynamic": "int8-dynamic", "int8-pc": "int8-pc", "int8-pc-mixed": "int8-pc-mixed"}
acc = lambda p: json.loads(Path(p).read_text())["exec_accuracy"] * 100
base = [acc(f"runs/quant/{base_dir[s]}/eval_{s}.json") for s, _ in schemes]
tuned = [acc(f"runs/lora/lora_r16_all/eval_{s}.json") for s, _ in schemes]

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120, facecolor=SURF)
ax.set_facecolor(SURF)
x = range(len(schemes))
w = 0.36
for off, vals, color, label in ((-w / 2, base, BASE, "Base model"), (w / 2, tuned, TUNED, "LoRA fine-tuned")):
    bars = ax.bar([i + off for i in x], vals, w - 0.03, color=color, label=label)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:g}%", ha="center", fontsize=11, color=INK)
ax.set_xticks(list(x), [l for _, l in schemes], fontsize=10, color=INK)
ax.set_ylabel("Execution accuracy (%)", color=INK2)
ax.set_ylim(0, 62)
ax.set_title("Qwen2.5-Coder-0.5B on text-to-SQL: which int8 recipe keeps the accuracy?",
             loc="left", fontsize=13, color=INK, pad=14)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", colors=INK2, length=0)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
fig.text(0.01, 0.01, "200 test questions; a query is correct if it returns the same rows as the reference. CPU, PyTorch dynamic int8.",
         fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("docs/results/int8_schemes.png", facecolor=SURF)
