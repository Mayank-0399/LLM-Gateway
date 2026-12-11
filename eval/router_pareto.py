"""Compute a cost-quality frontier from judge-labeled cheap/strong responses."""

import argparse
import csv
import json
import random
from pathlib import Path


def frontier(rows: list[dict], tolerances: list[float]) -> list[dict]:
    results = []
    for tolerance in tolerances:
        costs = []
        qualities = []
        for row in rows:
            cheap_score, strong_score = float(row["cheap_score"]), float(row["strong_score"])
            use_cheap = strong_score - cheap_score <= tolerance
            score = cheap_score if use_cheap else strong_score
            cost = float(row["cheap_cost_usd"] if use_cheap else row["strong_cost_usd"])
            qualities.append(score)
            costs.append(cost)
        def interval(values: list[float], seed: int) -> tuple[float, float]:
            if not values:
                return (0.0, 0.0)
            rng = random.Random(seed)
            means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(1000))
            return means[25], means[974]

        quality_low, quality_high = interval(qualities, 31)
        cost_low, cost_high = interval(costs, 53)
        results.append({
            "tolerance": tolerance,
            "mean_quality": sum(qualities) / max(1, len(rows)),
            "quality_ci_low": quality_low, "quality_ci_high": quality_high,
            "mean_cost_usd": sum(costs) / max(1, len(rows)),
            "cost_ci_low_usd": cost_low, "cost_ci_high_usd": cost_high,
            "strong_baseline_cost_usd": sum(float(row["strong_cost_usd"]) for row in rows) / max(1, len(rows)),
            "strong_baseline_quality": sum(float(row["strong_score"]) for row in rows) / max(1, len(rows)),
            "prompts": len(rows),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="JSONL with judge scores and dated per-prompt costs")
    parser.add_argument("--output", type=Path, default=Path("eval/results/router_pareto.csv"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    points = frontier(rows, [round(i / 20, 2) for i in range(21)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install `uv sync --extra analysis` to render the cost-quality plot.")
    else:
        figure, axis = plt.subplots(figsize=(7, 5))
        axis.errorbar(
            [p["mean_cost_usd"] for p in points], [p["mean_quality"] for p in points],
            xerr=[[p["mean_cost_usd"] - p["cost_ci_low_usd"] for p in points],
                  [p["cost_ci_high_usd"] - p["mean_cost_usd"] for p in points]],
            yerr=[[p["mean_quality"] - p["quality_ci_low"] for p in points],
                  [p["quality_ci_high"] - p["mean_quality"] for p in points]],
            marker="o", label="Threshold router",
        )
        axis.scatter([points[0]["strong_baseline_cost_usd"]], [points[0]["strong_baseline_quality"]], label="Always strong")
        axis.set(xlabel="Mean cost per prompt (USD)", ylabel="Mean judge score", title="Router cost-quality frontier")
        axis.grid(True, alpha=.3)
        axis.legend()
        figure.tight_layout()
        chart_path = args.output.with_suffix(".png")
        figure.savefig(chart_path, dpi=160)
        plt.close(figure)
        print(f"Wrote chart to {chart_path}")
    print(f"Wrote {len(points)} Pareto candidates to {args.output}")


if __name__ == "__main__":
    main()
