"""Sweep semantic-cache thresholds on a labeled JSONL workload.

Expected fields per line: query, answer, cluster_id. Queries with the same cluster_id
are approved paraphrases; different IDs are hard negatives. This is a synthetic proxy
for answer correctness and should be followed by a judge/human review.
"""

import argparse
import csv
import json
import random
from pathlib import Path

from gateway.cache.store import CacheStore, LocalEmbedder


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if "query" in row]


def bootstrap_ci(values: list[float], seed: int = 17, rounds: int = 1000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return samples[int(rounds * 0.025)], samples[min(rounds - 1, int(rounds * 0.975))]


def sweep(rows: list[dict], model_name: str, thresholds: list[float]) -> list[dict]:
    import numpy as np

    embedder = LocalEmbedder(model_name)
    unique_queries = list(dict.fromkeys(str(row["query"]) for row in rows))
    query_index = {query: index for index, query in enumerate(unique_queries)}
    representative = {}
    for row in rows:
        representative.setdefault(str(row["query"]), row)
    vectors = np.asarray(embedder.embed_many(unique_queries), dtype=np.float32)
    similarities = vectors @ vectors.T
    results = []
    for threshold in thresholds:
        hits = wrong = saved = hard_hits = hard_wrong = 0
        outcomes = []
        cached_indices: list[int] = []
        exact_cache: dict[str, int] = {}
        for index, row in enumerate(rows):
            query = str(row["query"])
            vector_index = query_index[query]
            selected_index = exact_cache.get(query)
            hit = selected_index is not None
            if not hit and cached_indices:
                nearest = max(cached_indices, key=lambda candidate: similarities[vector_index, candidate])
                if similarities[vector_index, nearest] >= threshold and CacheStore._safe_semantic_pair(
                    query, unique_queries[nearest]
                ):
                    hit = True
                    selected_index = nearest
            candidate = rows[0] if selected_index is None else representative[unique_queries[selected_index]]
            incorrect = hit and candidate["cluster_id"] != row["cluster_id"]
            hits += int(hit)
            wrong += int(incorrect)
            if row.get("hard_negative", False):
                hard_hits += int(hit)
                hard_wrong += int(incorrect)
            latency = float(row.get("baseline_latency_ms", 0))
            saved += max(0.0, latency - float(row.get("cache_lookup_latency_ms", 0))) if hit else 0
            outcomes.append((int(hit), int(incorrect)))
            if not hit:
                cached_indices.append(vector_index)
                exact_cache[query] = vector_index
        hit_rate = hits / max(1, len(rows))
        wrong_rate = wrong / max(1, hits)
        hit_ci = bootstrap_ci([value[0] for value in outcomes])
        wrong_ci = bootstrap_ci([value[1] for value in outcomes if value[0]])
        results.append({
            "threshold": threshold, "hit_rate": hit_rate,
            "hit_ci_low": hit_ci[0], "hit_ci_high": hit_ci[1],
            "wrong_hit_rate": wrong_rate, "wrong_ci_low": wrong_ci[0],
            "wrong_ci_high": wrong_ci[1], "mean_latency_saved_ms": saved / max(1, len(rows)),
            "hard_negative_hit_rate": hard_hits / max(1, sum(bool(row.get("hard_negative", False)) for row in rows)),
            "hard_negative_wrong_hit_rate": hard_wrong / max(1, hard_hits),
            "queries": len(rows),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", type=Path, default=Path("eval/results/cache_sweep.csv"))
    args = parser.parse_args()
    rows = load_rows(args.dataset)
    results = sweep(rows, args.model, [round(x / 100, 2) for x in range(80, 100)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install `uv sync --extra analysis` to render the hit-rate / wrong-hit-rate chart.")
    else:
        figure, axis = plt.subplots(figsize=(7, 5))
        axis.plot([r["wrong_hit_rate"] for r in results], [r["hit_rate"] for r in results], marker="o")
        for row in results[::3]:
            axis.annotate(f"{row['threshold']:.2f}", (row["wrong_hit_rate"], row["hit_rate"]))
        axis.set(xlabel="Wrong-hit rate among cache hits", ylabel="Cache hit rate", title="Semantic cache threshold sweep")
        axis.grid(True, alpha=.3)
        figure.tight_layout()
        chart_path = args.output.with_suffix(".png")
        figure.savefig(chart_path, dpi=160)
        plt.close(figure)
        print(f"Wrote chart to {chart_path}")
    print(f"Wrote {len(results)} threshold rows to {args.output}")


if __name__ == "__main__":
    main()
