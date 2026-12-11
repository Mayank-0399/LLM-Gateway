"""Compare direct-strong, gateway-cache-only, and gateway-cache-plus-router paths."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from eval.label_model_pairs import build_provider, judge
from gateway.config import load_settings
from gateway.schemas import ChatCompletionRequest


async def run(input_path: Path, output_path: Path, base_url: str, gateway_key: str) -> None:
    config = load_settings()
    specs = {spec.role: spec for spec in config.providers}
    if not {"strong", "judge"}.issubset(specs):
        raise SystemExit("Configure strong and judge providers before running the A/B benchmark.")
    strong, judge_model = build_provider(specs["strong"]), build_provider(specs["judge"])
    specs_by_model = {spec.model: spec for spec in config.providers}
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {gateway_key}"}
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=120) as client:
        with output_path.open("w", encoding="utf-8") as output_file:
            for row in rows:
                prompt = str(row.get("prompt", row.get("query", "")))
                if not prompt:
                    continue
                messages = [{"role": "user", "content": prompt}]
                baseline = await strong.complete(ChatCompletionRequest(
                    model=strong.model, temperature=0, messages=messages,
                ))
                baseline_spec = specs["strong"]
                baseline_cost = (
                    baseline.prompt_tokens * baseline_spec.price_per_million_input_tokens
                    + baseline.completion_tokens * baseline_spec.price_per_million_output_tokens
                ) / 1_000_000

                path_results = {}
                for name, model in (("cache_only", strong.model), ("cache_router", "auto")):
                    started = time.perf_counter()
                    response = await client.post("/v1/chat/completions", json={
                        "model": model, "temperature": 0,
                        "messages": messages,
                    })
                    response.raise_for_status()
                    body = response.json()
                    completion = body["choices"][0]["message"].get("content") or ""
                    usage = body.get("usage") or {}
                    cache_status = response.headers.get("x-cache-status", "unknown")
                    provider_spec = specs_by_model[body["model"]]
                    gateway_latency_ms = (time.perf_counter() - started) * 1000
                    reported_cost = response.headers.get("x-provider-cost-usd")
                    cost = float(reported_cost) if reported_cost is not None else 0.0 if cache_status.endswith("hit") else (
                        int(usage.get("prompt_tokens", 0)) * provider_spec.price_per_million_input_tokens
                        + int(usage.get("completion_tokens", 0)) * provider_spec.price_per_million_output_tokens
                    ) / 1_000_000
                    candidate_score, _ = await judge(judge_model, prompt, completion, baseline.text)
                    path_results[name] = {
                        "answer": completion, "score": candidate_score, "cost_usd": cost,
                        "latency_ms": gateway_latency_ms,
                        "cache_status": cache_status, "model": body["model"],
                    }

                record = {
                    "id": row.get("id"), "prompt": prompt,
                    "strong_model": strong.model, "judge_model": judge_model.model,
                    "direct_strong_cost_usd": baseline_cost, "direct_strong_quality": 1.0,
                    "direct_strong_latency_ms": baseline.latency_ms,
                    "cache_only_score": path_results["cache_only"]["score"],
                    "cache_only_cost_usd": path_results["cache_only"]["cost_usd"],
                    "cache_only_latency_ms": path_results["cache_only"]["latency_ms"],
                    "cache_only_status": path_results["cache_only"]["cache_status"],
                    "cache_router_score": path_results["cache_router"]["score"],
                    "cache_router_cost_usd": path_results["cache_router"]["cost_usd"],
                    "cache_router_latency_ms": path_results["cache_router"]["latency_ms"],
                    "cache_router_status": path_results["cache_router"]["cache_status"],
                    "cheap_score": path_results["cache_router"]["score"],
                    "strong_score": 1.0,
                    "cheap_cost_usd": path_results["cache_router"]["cost_usd"],
                    "strong_cost_usd": baseline_cost,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output", type=Path, default=Path("eval/results/ab_benchmark.jsonl"))
    args = parser.parse_args()
    import os

    key = args.api_key or os.getenv("GATEWAY_API_KEY", "dev-key-change-me")
    asyncio.run(run(args.dataset, args.output, args.base_url, key))


if __name__ == "__main__":
    main()
