# quant suite

200 eval questions; execution accuracy = same result rows as the reference query.

| variant | eval | exec_accuracy | valid_sql | exact_match | size_mb | throughput_tok_s | latency_p50_s | peak_rss_mb | train_min | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | fp32 | 0.46 | 0.835 | 0.215 | 1885 | 16.0 | 2.08 | 3124 |  |  |
| int8-dynamic | int8-dynamic | 0.25 | 0.785 | 0.09 | 861 | 19.6 | 1.57 | 3506 |  |  |
| int8-pc | int8-pc | 0.28 | 0.78 | 0.135 | 866 | 20.2 | 1.94 | 3502 |  |  |
| int8-pc-mixed | int8-pc-mixed | 0.4 | 0.865 | 0.215 | 1165 | 21.0 | 1.79 | 3540 |  |  |
