"""Create explicitly synthetic paraphrases and Zipf-like request traffic."""

import argparse
import asyncio
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from eval.label_model_pairs import build_provider
from gateway.config import load_settings
from gateway.schemas import ChatCompletionRequest


async def make_workload(
    seed_path: Path, output_path: Path, hard_negative_path: Path | None,
    request_count: int, random_seed: int,
) -> None:
    if request_count < 1:
        raise SystemExit("Request count must be positive.")
    config = load_settings()
    spec = next(
        (provider for provider in config.providers if provider.role == "paraphraser"),
        next((provider for provider in config.providers if provider.role == "strong"), None),
    )
    if spec is None:
        raise SystemExit("Configure a provider with role: paraphraser or strong before generating variants.")
    paraphraser = build_provider(spec)
    seeds = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(seeds) < 500:
        raise SystemExit(f"Expected approximately 500 or more seed queries; found {len(seeds)}.")

    variants: dict[str, list[dict]] = defaultdict(list)
    for index, seed in enumerate(seeds):
        query = str(seed["query"])
        prompt = (
            "Generate exactly three diverse user paraphrases of the same request. Preserve every "
            "number, named entity, negation, and requested action. Return JSON only as "
            '{"paraphrases":["...","...","..."]}. Do not answer the request.\n\nRequest: ' + query
        )
        result = await paraphraser.complete(ChatCompletionRequest(
            model=paraphraser.model, temperature=0.7, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        ))
        try:
            paraphrases = json.loads(result.text)["paraphrases"]
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Paraphraser returned invalid JSON for seed {index}") from error
        cluster = str(seed.get("cluster_id", seed.get("id", f"seed-{index}")))
        variants[cluster].append({
            "query": query, "answer": seed.get("answer", ""), "cluster_id": cluster,
            "hard_negative": False, "variant": "seed",
        })
        for paraphrase in paraphrases[:3]:
            variants[cluster].append({
                "query": str(paraphrase), "answer": seed.get("answer", ""), "cluster_id": cluster,
                "hard_negative": False, "variant": "llm_paraphrase",
            })
        if (index + 1) % 25 == 0:
            print(f"Generated paraphrases for {index + 1}/{len(seeds)} seed queries")

    if hard_negative_path:
        for index, row in enumerate(
            json.loads(line) for line in hard_negative_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ):
            cluster = str(row.get("cluster_id", f"hard-negative-{index}"))
            variants[cluster].append({
                "query": str(row["query"]), "answer": row.get("answer", ""),
                "cluster_id": cluster, "hard_negative": True,
                "variant": "reviewed_hard_negative",
            })

    rng = random.Random(random_seed)
    clusters = list(variants)
    rng.shuffle(clusters)
    weights = [1 / ((rank + 1) ** 1.15) for rank in range(len(clusters))]
    population = [
        cluster
        for rank, cluster in enumerate(clusters)
        for _ in range(max(1, round(weights[rank] * 100_000)))
    ]
    traffic = []
    for _ in range(request_count):
        cluster = rng.choice(population)
        traffic.append(rng.choice(variants[cluster]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "synthetic": True, "seed_count": len(seeds), "request_count": len(traffic),
        "zipf_alpha": 1.15, "random_seed": random_seed,
        "paraphrase_model": paraphraser.model,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "warning": "LLM paraphrases are synthetic and require manual review; results are not production traffic claims.",
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(json.dumps({"_metadata": metadata}) + "\n")
        for row in traffic:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=Path, help="JSONL with at least 500 records containing query and answer")
    parser.add_argument("--hard-negatives", type=Path)
    parser.add_argument("--output", type=Path, default=Path("eval/datasets/cache_workload.jsonl"))
    parser.add_argument("--requests", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    asyncio.run(make_workload(args.seeds, args.output, args.hard_negatives, args.requests, args.seed))


if __name__ == "__main__":
    main()
