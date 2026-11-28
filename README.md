# slimsql

[![tests](https://github.com/sweeney-007/slimsql/actions/workflows/tests.yml/badge.svg)](https://github.com/sweeney-007/slimsql/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sweeney-007/slimsql/blob/main/notebooks/colab_gpu.ipynb)

**How small, cheap and fast can an open LLM get for one real task before it
gets worse?** This project takes Qwen2.5-Coder, quantizes it (int8, 4-bit
NF4), fine-tunes it with LoRA / QLoRA for text-to-SQL, and serves it from a
FastAPI service with dynamic batching. Every claim is measured by
*running* the generated SQL.

## Results so far

![int8 schemes](docs/results/int8_schemes.png)

| Model | Precision | Execution accuracy | Valid SQL | Weights |
|---|---|---|---|---|
| Qwen2.5-Coder-0.5B base | fp32 | 46.0% | 83.5% | 1,885 MB |
| base | int8 (PyTorch default) | 25.0% | 78.5% | 861 MB |
| + LoRA (8.8M params, 42 min on CPU) | fp32 | 50.0% | 94.0% | 1,885 MB |
| **+ LoRA** | **int8, `down_proj` kept fp32** | **51.0%** | **94.5%** | **1,165 MB** |

- **PyTorch's default int8 recipe nearly halves accuracy** on this small
  model (p < 0.0001). The cause is activation outliers entering the MLP
  `down_proj` layers, not the weights. Keeping those 24 layers in fp32
  recovers it all: fine-tuned + quantized scores the same as fp32
  (p = 0.81) with **38% smaller weights**.
- **LoRA mainly taught the SQLite dialect and output format**: valid SQL
  rose from 83.5% to 94%.
- **On a free Colab T4, QLoRA lifts the 1.5B model from 49.5% to 58.5%**
  (99% valid SQL, p = 0.008) in 18 minutes, and serving it in 4-bit needs 2.6× less
  memory than fp16. GPU int8 (LLM.int8, which handles outliers itself) loses
  nothing, consistent with the CPU finding.
- **The adapter and the dataset can both be tiny:** rank 4 vs 64, attention
  layers only vs all, and 500 vs 8,000 training examples all score within
  noise of each other (56–60%). Only fine-tuning itself is significant
  (p = 0.008); every efficiency choice tested costs nothing measurable.
- **Dynamic batching in the API gives 1.6–1.8× throughput** at 4+
  concurrent users.
- Exact text match would have reported 31% for a model that is right 51% of
  the time.
- **On Spider (1,034 human-written questions over 20 unseen databases), the
  fine-tuning gain disappears:** 40.8% → 41.2% (p = 0.84). LoRA lifts simple
  single-table questions (+4.6 points, p = 0.03) but hurts nested queries
  (−6.3, p = 0.04): it learned the synthetic data's habits, such as extra
  joins. Mixed int8 still loses nothing there.
- **Mixing human-written Spider training questions into the same LoRA fixes
  most of that:** 46.3% on Spider (+5.5 over base, p < 0.001), nested queries
  back to the base level, and the synthetic score kept (51.5%). Joins stay
  flat: the model now mislabels table aliases (`T2.name`).

Full results, significance tests and which hypotheses failed:
[docs/RESULTS.md](docs/RESULTS.md). GPU experiments run from the Colab
notebook.


## What's inside

| Part | What it does |
|---|---|
| [`slimsql/modeling.py`](slimsql/modeling.py) | Loads a model in fp32 / bf16 / fp16, three CPU int8 recipes (per-matrix, per-row, mixed), or bitsandbytes int8 / NF4 (GPU); merges LoRA adapters |
| [`train.py`](train.py) | LoRA, QLoRA and DoRA fine-tuning in a plain PyTorch loop: prompt-masked loss, gradient accumulation, warmup + cosine, clipping |
| [`evaluate.py`](evaluate.py) | Execution accuracy, valid-SQL rate, exact match, accuracy by SQL complexity, throughput, latency, size, memory |
| [`slimsql/spider.py`](slimsql/spider.py) | Spider benchmark: download, schema prompts from the real databases, read-only execution scoring, query-type buckets (`--dataset spider`) |
| [`experiments.py`](experiments.py) | Suites of controlled experiments (`quant`, `lora`, `rank`, `targets`, `data`, `gpu`) → results tables |
| [`slimsql/api.py`](slimsql/api.py) | FastAPI service: dynamic batching, bounded queue (503 when overloaded), timeouts, SQL checked against the schema, read-only flag, Prometheus `/metrics`, request ids |
| [`bench_api.py`](bench_api.py) | Load test: throughput and p50/p95 latency at each concurrency level |
| [`Dockerfile`](Dockerfile) | CPU image with the model baked in, health check, non-root user |
| [`tests/`](tests) | 28 tests: SQL scoring, Spider loading and scoring, label masking, LoRA training and merging, int8 quantization on a tiny Qwen2 model, batching, every API error path. No downloads, ~20 s |
| [`notebooks/colab_gpu.ipynb`](notebooks/colab_gpu.ipynb) | GPU experiments on a free T4: fp16, int8, NF4, QLoRA of 1.5B / 7B models |

Research questions, hypotheses and method: [docs/RESEARCH.md](docs/RESEARCH.md).

## Quickstart

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Runs on a CPU.

```bash
git clone https://github.com/sweeney-007/slimsql.git && cd slimsql
uv sync
uv run pytest -q                                   # 28 tests, no downloads
uv run python -c "from slimsql.data import prepare; print(prepare('data'))"
uv run python evaluate.py --quant int8-pc-mixed --n 50
```

Fine-tune and evaluate:

```bash
uv run python train.py --out runs/my_lora --steps 200 --batch 4 --grad-accum 2
uv run python evaluate.py --adapter runs/my_lora/adapter --quant int8-pc-mixed --n 200
uv run python experiments.py --suite rank -- --steps 200     # one suite of experiments
```

Test on Spider (human-written questions, unseen databases):

```bash
uv run python -m slimsql.spider                    # download, ~200 MB
uv run python evaluate.py --dataset spider --n 0 --adapter runs/my_lora/adapter --quant int8-pc-mixed
uv run python scripts/make_mix.py                 # Spider train + synthetic -> data/mix/ (train with --data data/mix)
```

Serve it:

```bash
SLIMSQL_ADAPTER=runs/my_lora/adapter uv run fastapi run slimsql/api.py
curl -s localhost:8000/v1/sql -H 'content-type: application/json' -d '{
  "question": "Which region had the highest total sales?",
  "schema": "CREATE TABLE sales (id INT, region TEXT, amount REAL);"}'
```

```json
{"sql": "SELECT region, SUM(amount) as total_sales FROM sales GROUP BY region ORDER BY total_sales DESC LIMIT 1;",
 "valid": true, "read_only": true, "error": null,
 "model": "Qwen/Qwen2.5-Coder-0.5B-Instruct+lora (int8-pc-mixed)",
 "batch_size": 1, "queue_ms": 25.5, "compute_ms": 2999.3, "total_ms": 3025.3}
```

Or with Docker: `docker build -t slimsql . && docker run -p 8000:8000 slimsql`.

## Design choices

| Choice | Why |
|---|---|
| Execution accuracy, not text match | Many different queries are correct. Running them is the only fair test |
| Qwen2.5-Coder 0.5B → 7B | Same family at several sizes, so size can be studied on its own; Apache-2.0 |
| Plain PyTorch training loop | Every step is visible and easy to change for experiments |
| Mixed int8 on CPU, NF4 on GPU | The best option each kind of hardware supports natively; `down_proj` stays fp32 because of activation outliers |
| Merge LoRA before serving | No adapter overhead at inference; then quantize the merged weights |
| One worker + in-process batching | One copy of the model in memory; concurrent requests share forward passes |
| SQL checked against the schema | Catches wrong table or column names before the caller runs the query |

## License

MIT. The dataset is Apache-2.0 and the Qwen2.5-Coder models are Apache-2.0.
