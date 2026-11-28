# gpu suite

Qwen/Qwen2.5-Coder-1.5B-Instruct on a Colab T4. 200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| base_fp16 | fp16 | 0.495 | 0.94 | 0.265 | 2944 | 86.3 | 0.64 | 7579 |  |  |
| base_int8 | int8 | 0.49 | 0.935 | 0.255 | 1695 | 24.6 | 2.82 | 4730 |  |  |
| base_nf4 | nf4 | 0.46 | 0.885 | 0.25 | 1070 | 62.5 | 1.0 | 4769 |  |  |
| qlora_nf4 | fp16 | 0.58 | 0.985 | 0.35 | 2944 | 99.3 | 0.66 | 7449 | 17.6 | 18.5M |
| qlora_nf4 | nf4 | 0.585 | 0.99 | 0.355 | 1141 | 37.8 | 2.04 | 4768 | 17.6 | 18.5M |
