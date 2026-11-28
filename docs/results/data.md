# data suite

Qwen/Qwen2.5-Coder-1.5B-Instruct, QLoRA r=16 on an NF4 base, 300 steps × 16 examples, Colab T4. 200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| n500 | fp32 | 0.575 | 0.96 | 0.32 | 5889 | 57.9 | 0.73 | 10064 | 17.3 | 18.5M |
| n2000 | fp32 | 0.6 | 1.0 | 0.33 | 5889 | 58.7 | 0.7 | 9929 | 17.5 | 18.5M |
| n8000 | fp32 | 0.59 | 0.98 | 0.335 | 5889 | 56.8 | 0.74 | 10318 | 17.6 | 18.5M |
