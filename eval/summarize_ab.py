"""Summarize the direct-strong/cache-only/cache+router A/B JSONL with bootstrap CIs."""

import argparse
import json
import random
from pathlib import Path


def mean_ci(values: list[float], seed: int) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(1000))
    return {
        "mean": sum(values) / len(values),
        "ci_low": means[25],
        "ci_high": means[974],
    }


def summarize(rows: list[dict]) -> dict:
    fields = {
        "direct_strong": ("direct_strong_quality", "direct_strong_cost_usd", "direct_strong_latency_ms"),
        "cache_only": ("cache_only_score", "cache_only_cost_usd", "cache_only_latency_ms"),
        "cache_router": ("cache_router_score", "cache_router_cost_usd", "cache_router_latency_ms"),
    }
    report = {"prompts": len(rows), "paths": {}}
    for path_index, (name, (quality_key, cost_key, latency_key)) in enumerate(fields.items()):
        quality = [float(row[quality_key]) for row in rows if row.get(quality_key) is not None]
        costs = [float(row[cost_key]) for row in rows if row.get(cost_key) is not None]
        latencies = [float(row[latency_key]) for row in rows if row.get(latency_key) is not None]
        report["paths"][name] = {
            "quality": mean_ci(quality, 17 + path_index),
            "cost_usd_per_prompt": mean_ci(costs, 31 + path_index),
            "latency_ms": mean_ci(latencies, 53 + path_index),
        }
    baseline_cost = report["paths"]["direct_strong"]["cost_usd_per_prompt"]["mean"]
    for name, path in report["paths"].items():
        path["cost_fraction_of_direct_strong"] = (
            path["cost_usd_per_prompt"]["mean"] / baseline_cost if baseline_cost else 0.0
        )
    report["note"] = "Quality uses the separately configured judge; intervals bootstrap prompts, not repeated model runs."
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="JSONL produced by eval.ab_benchmark")
    parser.add_argument("--output", type=Path, default=Path("eval/results/ab_summary.json"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("A/B results file contains no rows.")
    report = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
