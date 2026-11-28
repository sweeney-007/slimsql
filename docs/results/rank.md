# rank suite

Qwen/Qwen2.5-Coder-1.5B-Instruct, QLoRA on an NF4 base, Colab T4. 200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| r4 | fp32 | 0.56 | 0.985 | 0.34 | 5889 | 60.1 | 0.73 | 9755 | 17.5 | 4.6M |
| r16 | fp32 | 0.58 | 0.985 | 0.35 | 5889 | 58.2 | 0.73 | 10304 | 17.6 | 18.5M |
| r64 | fp32 | 0.59 | 0.975 | 0.36 | 5889 | 58.8 | 0.61 | 9960 | 18.9 | 73.9M |
