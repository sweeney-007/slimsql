# targets suite

Qwen/Qwen2.5-Coder-1.5B-Instruct, QLoRA r=16 on an NF4 base, Colab T4. 200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| attn | fp32 | 0.58 | 0.985 | 0.335 | 5889 | 61.3 | 0.71 | 9835 | 13.9 | 4.4M |
| mlp | fp32 | 0.57 | 0.985 | 0.345 | 5889 | 59.5 | 0.78 | 9579 | 16.4 | 14.1M |
| all | fp32 | 0.58 | 0.985 | 0.35 | 5889 | 58.6 | 0.72 | 10010 | 17.6 | 18.5M |
