# lora suite

200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| lora_r16_all | fp32 | 0.5 | 0.94 | 0.31 | 1885 | 18.7 | 2.1 | 3122 | 42.1 | 8.8M |
| lora_r16_all | int8-dynamic | 0.345 | 0.885 | 0.17 | 861 | 20.9 | 1.42 | 3535 | 42.1 | 8.8M |
| lora_r16_all | int8-pc | 0.3 | 0.885 | 0.14 | 866 | 22.6 | 1.07 | 3589 | 42.1 | 8.8M |
| lora_r16_all | int8-pc-mixed | 0.51 | 0.945 | 0.31 | 1165 | 20.8 | 1.99 | 3453 | 42.1 | 8.8M |
