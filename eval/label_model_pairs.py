"""Run configured cheap/strong models and a separate position-swapped LLM judge."""

import argparse
import asyncio
import json
from pathlib import Path

from gateway.config import load_settings
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compatible import OpenAICompatibleProvider
from gateway.schemas import ChatCompletionRequest


def build_provider(spec):
    return MockProvider(spec) if spec.kind == "mock" else OpenAICompatibleProvider(spec)


async def judge(judge_provider, prompt: str, answer_a: str, answer_b: str) -> tuple[float, float]:
    instructions = (
        "Score which answer better satisfies the user request. Return JSON only: "
        '{"A": number, "B": number}, each 0 to 1. Treat correctness and completeness as primary. '
        "Do not reward verbosity or style unless it helps answer the request."
    )
    scores = []
    for a, b in ((answer_a, answer_b), (answer_b, answer_a)):
        request = ChatCompletionRequest(model=judge_provider.model, temperature=0, response_format={"type": "json_object"}, messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": f"Request:\n{prompt}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}"},
        ])
        result = await judge_provider.complete(request)
        parsed = json.loads(result.text)
        scores.append((float(parsed["A"]), float(parsed["B"])))
    # Position-swapped pair; average each candidate's score across its two positions.
    return (scores[0][0] + scores[1][1]) / 2, (scores[0][1] + scores[1][0]) / 2


async def run(input_path: Path, output_path: Path) -> None:
    config = load_settings()
    specs = {spec.role: spec for spec in config.providers}
    if not {"cheap", "strong", "judge"}.issubset(specs):
        raise SystemExit("Configure provider roles cheap, strong, and judge in config.yaml first.")
    cheap, strong, judge_model = (build_provider(specs[name]) for name in ("cheap", "strong", "judge"))
    prompts = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for row in prompts:
            prompt = str(row["prompt"])
            user_messages = [{"role": "user", "content": prompt}]
            cheap_answer = await cheap.complete(ChatCompletionRequest(model=cheap.model, temperature=0, messages=user_messages))
            strong_answer = await strong.complete(ChatCompletionRequest(model=strong.model, temperature=0, messages=user_messages))
            cheap_score, strong_score = await judge(judge_model, prompt, cheap_answer.text, strong_answer.text)
            cheap_spec, strong_spec = specs["cheap"], specs["strong"]
            def cost(result, spec):
                return result.actual_cost_usd if result.actual_cost_usd is not None else (result.prompt_tokens * spec.price_per_million_input_tokens
                        + result.completion_tokens * spec.price_per_million_output_tokens) / 1_000_000

            record = {
                "id": row.get("id"), "prompt": prompt,
                "cheap_model": cheap.model, "strong_model": strong.model, "judge_model": judge_model.model,
                "cheap_answer": cheap_answer.text, "strong_answer": strong_answer.text,
                "cheap_score": cheap_score, "strong_score": strong_score,
                "cheap_prompt_tokens": cheap_answer.prompt_tokens,
                "cheap_completion_tokens": cheap_answer.completion_tokens,
                "strong_prompt_tokens": strong_answer.prompt_tokens,
                "strong_completion_tokens": strong_answer.completion_tokens,
                "cheap_cost_usd": cost(cheap_answer, cheap_spec),
                "strong_cost_usd": cost(strong_answer, strong_spec),
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("eval/results/model_pairs.jsonl"))
    args = parser.parse_args()
    asyncio.run(run(args.input, args.output))


if __name__ == "__main__":
    main()
