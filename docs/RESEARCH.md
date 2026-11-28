# Research design

**Goal:** find out how small, cheap and fast an open LLM can be made for one
real task (text-to-SQL) before quality drops, and which techniques buy the
most.

Hypotheses were written down *before* running the experiments. Results and
whether each hypothesis held are in [RESULTS.md](RESULTS.md).

## Task and metric

- **Data:** [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
  (100k train / 5.8k test, Apache-2.0). Each row has a question, CREATE and
  INSERT statements, and a reference query, across 100 domains and 7
  complexity levels (basic SQL to window functions).
- **Filtering:** only rows whose reference query runs in SQLite (about 78%).
  The eval set also requires a read-only query that returns rows, so a match
  means something. 500 eval questions are saved, and 200 are used per run.
- **The model sees** the CREATE statements and the question. The INSERT data
  is used only for scoring.
- **Main metric: execution accuracy.** The predicted query runs on the
  example's data, and it is correct if it returns the same rows as the
  reference (order matters only with ORDER BY, floats rounded to 4 places).
  Exact text match is also reported, to show how much it underestimates
  quality.
- **Efficiency metrics:** weights size (MB), peak process memory, generation
  throughput (tokens/s at batch 8), single-request latency (p50), load time,
  training time and trainable parameters.

## Questions and hypotheses

| # | Question | Hypothesis (before running) |
|---|---|---|
| Q1 | How much accuracy does each quantization scheme cost? | int8 costs < 2 points, NF4 2–5 points; size drops 2× (int8) and ~4× (NF4) |
| Q2 | Does LoRA fine-tuning help a model that is already code-tuned? | Yes, +10 points or more, mostly from learning SQLite dialect and output format |
| Q3 | Does quantizing *after* fine-tuning lose the gain? | Most of the gain survives int8 |
| Q4 | Which layers should LoRA adapt? | All linear layers > attention only, at the same rank |
| Q5 | Which LoRA rank? | Gains flatten above r=16 |
| Q6 | How much data? | Most of the gain comes from the first ~2k examples |
| Q7 | Can a fine-tuned small model match a bigger base model? | Fine-tuned 0.5B ≥ 1.5B base on this task |
| Q8 | QLoRA vs LoRA: does a 4-bit base hurt the adapter? | Within 1–2 points of LoRA |
| Q9 | What does dynamic batching buy in the API? | 2–4× throughput at 8 concurrent users, at some cost to latency |

## Method

- One change at a time from a fixed baseline: Qwen2.5-Coder-0.5B-Instruct,
  LoRA r=16 on all linear layers, lr 2e-4, warmup + cosine decay, batch 4 ×
  2 accumulation, greedy decoding, max 160 new tokens.
- Each variant runs in its own process, so memory numbers don't leak
  between runs (`experiments.py`).
- Loss is masked to the answer tokens, so the model learns to write SQL,
  not to repeat schemas.
- Every run saves its predictions (`eval_*.predictions.jsonl`) for error
  analysis.

## Where this runs

| Hardware | Used for |
|---|---|
| iMac (Intel i5-9600K, 32 GB, no CUDA) | 0.5B model: fp32 vs dynamic int8, LoRA training, the API, load tests |
| Free Colab / Kaggle T4 (16 GB) | fp16, bitsandbytes int8 / NF4, QLoRA of 1.5B and 7B models, LoRA sweeps (`notebooks/colab_gpu.ipynb`) |

The Intel iMac can't run bitsandbytes or CUDA kernels, and PyTorch 2.2.2 is
the last release for Intel Macs. The project pins it on every platform, so
results are comparable.

## Threats to validity

- **Synthetic data:** questions are LLM-generated and fairly regular. Scores
  will be higher than on human-written benchmarks such as Spider or BIRD.
- **Small eval:** 200 questions gives roughly ±7 points (95% CI) on a single
  accuracy near 50%. Comparisons use paired McNemar tests on the same
  questions, which are more sensitive; differences under ~5 points are not
  claims without one.
- **Single seed** for training runs, for budget reasons. Differences from one
  run are not tested across seeds.
- **CPU timings** depend on what else the machine is doing. Runs were done
  one at a time on an otherwise idle machine where possible.
