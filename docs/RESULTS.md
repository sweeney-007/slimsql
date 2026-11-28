# Results

Sections 1–2: Qwen2.5-Coder-0.5B on an Intel i5-9600K iMac (6 cores, 32 GB, no
CUDA). Section 3: Qwen2.5-Coder-1.5B on a free Colab T4. Run 2026-11-09. 200 eval
questions for every row. Accuracy is **execution accuracy**: the generated
query returns the same rows as the reference. Significance comes from exact
McNemar tests on the same 200 questions (`scripts/compare.py`).
Questions and hypotheses: [RESEARCH.md](RESEARCH.md).

![int8 schemes](results/int8_schemes.png)

## 1. Quantization and fine-tuning

| Model | Precision | Exec. accuracy | Valid SQL | Exact match | Weights | Throughput (tok/s, batch 8) | Latency p50 |
|---|---|---|---|---|---|---|---|
| base | fp32 | 46.0% | 83.5% | 21.5% | 1,885 MB | 16.0 | 2.08 s |
| base | int8, one scale per matrix | 25.0% | 78.5% | 9.0% | 861 MB | 19.6 | 1.57 s |
| base | int8, one scale per row | 28.0% | 78.0% | 13.5% | 866 MB | 20.2 | 1.94 s |
| base | int8 per row, `down_proj` in fp32 | 40.0% | 86.5% | 21.5% | 1,165 MB | 21.0 | 1.79 s |
| LoRA r=16 | fp32 | 50.0% | 94.0% | 31.0% | 1,885 MB | 18.7 | 2.10 s |
| LoRA r=16 | int8, one scale per matrix | 34.5% | 88.5% | 17.0% | 861 MB | 20.9 | 1.42 s |
| LoRA r=16 | int8, one scale per row | 30.0% | 88.5% | 14.0% | 866 MB | 22.6 | 1.07 s |
| **LoRA r=16** | **int8 per row, `down_proj` in fp32** | **51.0%** | **94.5%** | **31.0%** | **1,165 MB** | **20.8** | **1.99 s** |

LoRA: rank 16 on all linear layers, 8.8M trainable parameters (1.75% of
503M), 200 steps × 8 examples (1,600 examples), 42 minutes on the CPU.
Full tables: [results/quant.md](results/quant.md), [results/lora.md](results/lora.md).

### Findings

1. **PyTorch's default int8 recipe badly hurts this small model:** 46% → 25%
   (p < 0.0001). The int8 answers are still valid SQL, but the model invents
   filters (`WHERE agency = 'YourAgency'`) and misreads questions. The
   damage is to its reasoning, not its syntax.
2. **The weights are not the problem; the `down_proj` inputs are.** Giving
   every weight row its own scale didn't help (28%). Keeping only the 24
   MLP `down_proj` layers in fp32 recovered almost everything. These layers
   take the SwiGLU output, where LLMs have their largest activation outliers,
   and dynamic int8 uses one activation scale per tensor, so a few huge
   values crush the precision of the rest. This matches the outlier
   findings behind LLM.int8() and SmoothQuant.
3. **Fine-tune first, then use the right int8 recipe, and nothing is lost:**
   LoRA + mixed int8 scores 51.0% vs 50.0% for LoRA in fp32 (p = 0.81), with
   38% smaller weights and ~11% more throughput.
4. **LoRA mostly taught the output format and SQLite dialect:** valid SQL
   went from 83.5% to 94%, and exact match from 21.5% to 31%. The +4 point
   accuracy gain alone is within noise (p = 0.20). Fine-tuning helps most
   on joins (21% → 41%) and aggregations (32% → 39%).
5. **A fine-tuned model also survives quantization better:** 34.5% vs 25%
   for the default int8 recipe (p = 0.008).
6. **Exact match underestimates quality by more than half** (31% vs 51%).
   Running the SQL is the right way to score it.

### Hypotheses (from RESEARCH.md) vs results

| # | Hypothesis | Result |
|---|---|---|
| Q1 | int8 costs < 2 points | ❌ Default int8 cost 21 points. ✅ It costs ~0 with `down_proj` kept in fp32 (after fine-tuning) |
| Q2 | LoRA gives +10 points | ❌ +4 points (not significant). ✅ It made the SQL valid much more often (+10.5 points) |
| Q3 | The fine-tuning gain survives int8 | ✅ With the mixed recipe, yes |
| Q4 | All layers > attention only | ❌ Equal: attention only 58%, all 58%, MLP only 57%, with 4× fewer params for attention |
| Q5 | Gains flatten above r=16 | ✅ Flat everywhere: r4 56%, r16 58%, r64 59% (within noise) |
| Q6 | Most gain from the first ~2k examples | ✅ Even stronger: 500 examples give 57.5% vs 59% for 8,000 (p = 0.75) |
| Q7 | Fine-tuned 0.5B ≥ 1.5B base | ✅ 51% vs 49.5% (equal, p = 0.76) |
| Q8 | QLoRA within 1–2 points of LoRA | ➖ Not compared directly, but QLoRA gave the biggest gain of all (+9 points on 1.5B, p = 0.008) |
| Q9 | Batching gives 2–4× throughput | ➖ 1.6–1.8× on CPU (below) |

## 2. Serving: dynamic batching

The API served the LoRA + mixed int8 model. Each concurrency level sent 16
requests (`bench_api.py`), first with batching (up to 8 requests per forward
pass), then with batching turned off.

| Concurrent users | Throughput, batching | Throughput, no batching | p50 latency, batching | p50 latency, no batching |
|---|---|---|---|---|
| 1 | 0.42 req/s | 0.53 req/s | 2.2 s | 1.7 s |
| 4 | 0.84 req/s | 0.54 req/s | 4.0 s | 6.9 s |
| 8 | 0.75 req/s | 0.55 req/s | 10.6 s | 12.7 s |
| 16 | 0.97 req/s | 0.54 req/s | 13.9 s | 15.9 s |

- Batching gives **1.6–1.8× the throughput** once 4 or more users are
  waiting, and lower latency for them too.
- With a single user it costs a little (the 25 ms wait for company, and
  padding), so a production setup would only batch when the queue is
  non-empty.
- The gain is smaller than on a GPU because a 6-core CPU is already busy
  with one sequence. Continuous batching (vLLM) on a GPU would do better.

Raw numbers: [results/batch8.json](results/batch8.json), [results/batch1.json](results/batch1.json).

## 3. GPU: Qwen2.5-Coder-1.5B on a free Colab T4

Same 200 questions, run with `notebooks/colab_gpu.ipynb`. QLoRA: rank 16 on
all linear layers of the 4-bit (NF4) base model, 18.5M trainable parameters,
300 steps × 16 examples (4,800 examples), 17.6 minutes on the T4.

| Model | Precision | Exec. accuracy | Valid SQL | Exact match | Weights | Throughput (tok/s, batch 8) | Latency p50 |
|---|---|---|---|---|---|---|---|
| base | fp16 | 49.5% | 94.0% | 26.5% | 2,944 MB | 86.3 | 0.64 s |
| base | int8 (bitsandbytes, LLM.int8) | 49.0% | 93.5% | 25.5% | 1,695 MB | 24.6 | 2.82 s |
| base | NF4 4-bit | 46.0% | 88.5% | 25.0% | 1,070 MB | 62.5 | 1.00 s |
| QLoRA | fp16 (adapter merged) | 58.0% | 98.5% | 35.0% | 2,944 MB | 99.3 | 0.66 s |
| **QLoRA** | **NF4 (adapter not merged)** | **58.5%** | **99.0%** | **35.5%** | **1,141 MB** | **37.8** | **2.04 s** |

Full table: [results/gpu.md](results/gpu.md).

### Findings

1. **GPU int8 is lossless here (49.5% → 49.0%, p = 1.0), unlike PyTorch's default CPU
   int8 (−21 points).** bitsandbytes int8 is LLM.int8(): it detects outlier
   activation channels and computes them in fp16. That is the same fix the CPU
   experiments found by hand (`down_proj` kept in fp32), so the two results
   support the outlier explanation. The cost: it is 3.5× slower than fp16 on a
   T4.
2. **QLoRA gives the largest gain of any experiment:** +9 points over the fp16
   base (p = 0.008; +12.5 over the NF4 base, p = 0.0002) and 99% valid SQL, from 18 minutes on a free GPU. A frozen 4-bit base
   did not stop the adapter from learning.
3. **Best accuracy per MB: QLoRA served in NF4,** 58.5% at 1,141 MB, 2.6× less
   memory than fp16. Serving it unmerged in 4-bit is slower (38 vs 99 tok/s),
   so a GPU with memory to spare should merge into fp16 instead.
4. **NF4 alone costs ~3.5 points** on the base model (not significant,
   p = 0.12), and nothing once the model is fine-tuned in that format
   (58.0% fp16 vs 58.5% NF4, p = 1.0).
5. **A fine-tuned 0.5B matches a 3× larger base model:** 51% (0.5B + LoRA,
   mixed int8, CPU) vs 49.5% (1.5B base, fp16), p = 0.76.

### LoRA rank (QLoRA, 1.5B)

Same QLoRA setup (NF4 base, all linear layers, 300 steps × 16 examples), only
the rank changes. Each adapter is merged and evaluated in fp32.

| Rank | Trainable params | Exec. accuracy | Valid SQL | Exact match | Training time |
|---|---|---|---|---|---|
| 4 | 4.6M | 56.0% | 98.5% | 34.0% | 17.5 min |
| 16 | 18.5M | 58.0% | 98.5% | 35.0% | 17.6 min |
| 64 | 73.9M | 59.0% | 97.5% | 36.0% | 18.9 min |

- **Rank barely matters here:** 16× more adapter parameters (r4 → r64) buys
  3 points, not significant (p = 0.24; r16 → r64 p = 0.79). Even rank 4 keeps almost
  all of the +9-point QLoRA gain. The task mostly needs format and dialect,
  which a small adapter can learn.
- Training time hardly changes with rank, because the frozen 1.5B base
  dominates the compute.
- **Reproducibility check:** the r16 run repeats the `qlora_nf4` setup with
  the same seed. It gets exactly the same questions right; only 2 of 200
  generated queries differ in text (GPU arithmetic is not bit-exact). This
  says the pipeline is reproducible, not how much results vary between
  seeds, which still needs multiple seeds.

Full table: [results/rank.md](results/rank.md).

### Which layers to adapt (QLoRA r=16, 1.5B)

| LoRA on | Trainable params | Exec. accuracy | Valid SQL | Exact match | Training time |
|---|---|---|---|---|---|
| Attention only (q, k, v, o) | 4.4M | 58.0% | 98.5% | 33.5% | 13.9 min |
| MLP only (gate, up, down) | 14.1M | 57.0% | 98.5% | 34.5% | 16.4 min |
| All linear layers | 18.5M | 58.0% | 98.5% | 35.0% | 17.6 min |

- **Attention-only LoRA is as good as all layers** (58.0% both, p = 1.0) with 4× fewer
  trainable parameters and 21% less training time. The hypothesis that all
  layers would win was wrong for this task.
- Together with the rank sweep, this says the adaptation needed here is
  small: any reasonable adapter gets 56–59%. The cheapest one, attention
  only, is the sensible default.
- The "all layers" run is the third repeat of the same setup: again the
  same questions right, 1 query differing in text.

Full table: [results/targets.md](results/targets.md).

### How much training data (QLoRA r=16, 1.5B)

Every run trains for the same 300 steps × 16 = 4,800 examples, so this asks:
*with a fixed training budget, how many distinct examples are needed?*
Smaller sets are repeated (500 examples ≈ 10 passes).

| Distinct examples | Passes over the data | Final train loss | Exec. accuracy | Valid SQL | Exact match |
|---|---|---|---|---|---|
| 500 | 9.6 | 0.004 | 57.5% | 96.0% | 32.0% |
| 2,000 | 2.4 | 0.09 | 60.0% | 100.0% | 33.0% |
| 8,000 | 0.6 | 0.22 | 59.0% | 98.0% | 33.5% |
| 20,000 (the `qlora_nf4` run) | 0.24 | | 58.0% | 98.5% | 35.0% |

- **500 examples are enough for most of the gain:** 57.5% vs 49.5% for the
  base model (p = 0.037). Going from 500 to 8,000 examples adds 1.5 points
  (p = 0.75).
- **Memorizing the training set barely hurt.** With 500 examples the
  training loss falls to 0.004, so the adapter has memorized them, yet test
  accuracy only drops 2.5 points vs 2,000 examples (p = 0.49). The one visible
  cost is valid SQL: 96% vs 100%.
- The best run, 2,000 examples, is 2 points above the 20,000-example run:
  noise, not a trend.

Full table: [results/data.md](results/data.md).

### Significance tests for section 3

Exact McNemar tests on the same 200 questions (`scripts/compare.py`).
"Only A / only B" counts the questions only one of the two got right.

| Comparison | Accuracy | Only A / only B | p |
|---|---|---|---|
| base fp16 → base int8 | 49.5% → 49.0% | 2 / 1 | 1.00 |
| base fp16 → base NF4 | 49.5% → 46.0% | 11 / 4 | 0.12 |
| base fp16 → QLoRA fp16 | 49.5% → 58.0% | 9 / 26 | **0.006** |
| base fp16 → QLoRA NF4 | 49.5% → 58.5% | 12 / 30 | **0.008** |
| base NF4 → QLoRA NF4 | 46.0% → 58.5% | 10 / 35 | **0.0002** |
| QLoRA fp16 → QLoRA NF4 | 58.0% → 58.5% | 10 / 11 | 1.00 |
| rank 4 → rank 64 | 56.0% → 59.0% | 6 / 12 | 0.24 |
| attention only → all layers | 58.0% → 58.0% | 5 / 5 | 1.00 |
| 500 → 8,000 examples | 57.5% → 59.0% | 18 / 21 | 0.75 |
| base fp16 → QLoRA on 500 examples | 49.5% → 57.5% | 18 / 34 | **0.037** |
| 1.5B base fp16 → 0.5B LoRA, mixed int8 (CPU) | 49.5% → 51.0% | 20 / 23 | 0.76 |

Only fine-tuning itself is significant. Every efficiency choice tested
(int8, NF4, smaller rank, fewer layers, less data) costs nothing measurable.
Per-question predictions: `runs/gpu_colab/` (not committed; regenerate with
the notebook).

## 4. Spider: human-written questions on unseen databases

Sections 1–3 test on held-out questions from the same synthetic dataset the
model was fine-tuned on. Spider (Yu et al., 2018) asks whether that transfers:
1,034 dev questions written by people over 20 real multi-table SQLite
databases that appear in no training data. Same prompt, same greedy decoding,
execution accuracy on the real database files (opened read-only). Queries are
bucketed by structure: single-table (544), join (331), nested = subquery or
UNION/INTERSECT/EXCEPT (159). These buckets are a simple split, not Spider's
official hardness levels. Qwen2.5-Coder-0.5B on the iMac CPU, run 2026-11-18.

![Spider by query type](results/spider_by_type.png)

| Model | Exec. accuracy | Valid SQL | Single-table | Join | Nested | Weights | Latency p50 |
|---|---|---|---|---|---|---|---|
| 0.5B base, fp32 | 40.8% | 59.0% | 53.5% | 27.5% | 25.2% | 1,885 MB | 4.7 s |
| + LoRA (synthetic data), fp32 | 41.2% | 71.0% | 58.1% | 24.2% | 18.9% | 1,885 MB | 3.9 s |
| + LoRA, int8 with `down_proj` fp32 | 41.6% | 70.0% | 57.9% | 24.8% | 20.8% | 1,165 MB | 2.4 s |
| + LoRA (synthetic + Spider train), fp32 | **46.3%** | 67.4% | **64.5%** | 26.3% | 25.8% | 1,885 MB | 2.7 s |

Exact McNemar tests on the same questions:

| Comparison | Questions | Accuracy | Only A / only B | p |
|---|---|---|---|---|
| base → LoRA, all | 1,034 | 40.8% → 41.2% | 105 / 109 | 0.84 |
| base → LoRA, single-table | 544 | 53.5% → 58.1% | 49 / 74 | **0.030** |
| base → LoRA, join | 331 | 27.5% → 24.2% | 41 / 30 | 0.24 |
| base → LoRA, nested | 159 | 25.2% → 18.9% | 15 / 5 | **0.041** |
| LoRA fp32 → LoRA mixed int8 | 1,034 | 41.2% → 41.6% | 70 / 74 | 0.80 |
| base → mixed-data LoRA, all | 1,034 | 40.8% → 46.3% | 68 / 125 | **<0.001** |
| LoRA → mixed-data LoRA, all | 1,034 | 41.2% → 46.3% | 78 / 131 | **<0.001** |
| LoRA → mixed-data LoRA, single-table | 544 | 58.1% → 64.5% | 41 / 76 | **0.002** |
| LoRA → mixed-data LoRA, join | 331 | 24.2% → 26.3% | 31 / 38 | 0.47 |
| LoRA → mixed-data LoRA, nested | 159 | 18.9% → 25.8% | 6 / 17 | **0.035** |
| base → mixed-data LoRA, nested | 159 | 25.2% → 25.8% | 10 / 11 | 1.00 |

### Findings

- **The fine-tuning gain does not transfer as a whole.** LoRA's +4 points on
  synthetic questions becomes +0.4 points on Spider (p = 0.84).
- **It moves accuracy between query types instead.** Simple single-table
  questions improve significantly (+4.6 points, p = 0.03); nested queries get
  worse (−6.3 points, p = 0.04), and joins drop by an amount within noise.
- **LoRA trades one error for another.** Queries that fail to run fall from
  41% to 29% ("no such column" errors: 392 → 269), so the adapter did teach
  the model to use the schema's real column names. But queries that run and
  return the wrong rows rise from 188 to 308.
- **Reading the misses shows synthetic-data habits.** The adapter adds joins
  the question does not need (joining `singer_in_concert` to list song names
  by age), adds `DISTINCT`, and picks a plausible but wrong column
  (`Location` instead of `Name` for a stadium). The synthetic training queries
  are short, alias-heavy and often join two small tables, and the model now
  writes that shape everywhere.
- **The quantization result does replicate.** Mixed int8 matches fp32
  (p = 0.80) on Spider too, with 38% smaller weights and lower latency.
- 0.5B on Spider sits at ~41% execution accuracy, in the range reported for
  small open models without schema linking or self-correction.

What this means: a fine-tune on one synthetic dataset can look like a clear
win on its own test set and be neutral on real questions.

### Mixing human-written data into training

The test of that explanation: train the same LoRA (rank 16, all layers,
200 steps × 8 examples, same learning rate and seed) on a 50/50 mix of all
8,659 Spider training questions (146 databases, none shared with dev) and
8,659 synthetic ones (`scripts/make_mix.py`). Spider prompts are longer, so
`--max-len` went from 512 to 768; 1,511 Spider rows with very large schemas
were still dropped, leaving 15,807 examples. Training took 3.1 hours on the
CPU (vs 42 minutes), because the prompts are about 3x longer.

- **Spider accuracy rises to 46.3%, +5.5 points over the base model and +5.1
  over the synthetic-only LoRA** (both p < 0.001). Since both LoRAs see the
  same number of examples, the difference comes from what they were trained on.
- **Nested queries recover** from 18.9% to 25.8% (p = 0.035), back to the
  base level. Set operations come back: "countries with a singer above 40 and
  one below 30" is now an `INTERSECT` instead of the impossible
  `Age > 40 AND Age < 30`.
- **Single-table questions improve further**, to 64.5% (+11.0 over base).
  Wrong-row answers fall from 308 to 218, and needless `DISTINCT` from 20 to 5.
- **Joins do not improve** (26.3%, p = 0.47 vs LoRA). The adapter learned
  Spider's `T1`/`T2` alias style and then attaches a column to the wrong
  alias: 158 "no such column: T2.name"-type errors, vs 15 for the
  synthetic-only LoRA. Invalid SQL goes back up from 29% to 33%. This is
  exactly what constrained decoding or an error-feedback retry should fix.
- **The synthetic gain is kept:** 51.5% on the 200 synthetic questions vs 50.0%
  for the synthetic-only LoRA (p = 0.70) and 46.0% for the base model.

Next steps: constrained decoding against the schema and a retry that feeds
the SQLite error back to the model (both target the join and alias errors),
and the same mix for 1.5B QLoRA on Colab.

Reproduce:

```bash
python -m slimsql.spider    # downloads Spider (~200 MB) to data/spider/
python evaluate.py --dataset spider --n 0 --quant fp32 --out runs/spider/base_fp32.json --save-predictions
python evaluate.py --dataset spider --n 0 --quant fp32 --adapter runs/lora/lora_r16_all/adapter --out runs/spider/lora_fp32.json --save-predictions
python scripts/compare.py runs/spider/base_fp32.predictions.jsonl runs/spider/lora_fp32.predictions.jsonl
python scripts/make_mix.py  # -> data/mix/train.jsonl
python train.py --out runs/lora/lora_mix --data data/mix --steps 200 --batch 4 --grad-accum 2 --max-len 768
python evaluate.py --dataset spider --n 0 --quant fp32 --adapter runs/lora/lora_mix/adapter --out runs/spider/lora_mix_fp32.json --save-predictions
```

## Caveats

- 200 questions → about ±7 points 95% confidence interval on a single
  accuracy. Paired tests are used for comparisons.
- One training seed. Synthetic questions are easier than human benchmarks;
  section 4 measures how much (Spider dev, 1,034 questions, ±3 points).
- CPU throughput and latency numbers vary by ±10–15% with background load.
  Compare within a table, not across machines.
