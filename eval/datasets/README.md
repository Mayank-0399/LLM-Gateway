# Evaluation datasets

Put prompt workloads and labeled response pairs here as JSONL. Keep raw prompts and model outputs access-controlled if they contain private data. Record the dataset source/license and a manifest with date, model IDs, prices, judge model, and generation parameters.

`cache_sweep.py` expects `query`, `answer`, and a human- or judge-reviewed `cluster_id`; add `baseline_latency_ms` to estimate saved latency. Different cluster IDs are the hard-negative set. Generated paraphrases and Zipf-distributed request schedules must be labeled synthetic in every report.

`hard_negatives.example.jsonl` provides a small synthetic starter covering entities, numbers, negation, intent, and timing conflicts. Review and expand it for the target domain before treating its false-hit rate as representative.

`router_pareto.py` expects `cheap_score`, `strong_score`, and their `cheap_cost_usd`, `strong_cost_usd` per prompt. Use the separately validated judge labels; do not treat placeholder/synthetic values as measured results.
