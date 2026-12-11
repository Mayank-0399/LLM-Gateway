"""Compare human labels with judge labels using exact agreement and Cohen's kappa."""

import argparse
import json
from pathlib import Path


def agreement(rows: list[dict]) -> dict[str, float | int]:
    if not rows:
        return {"samples": 0, "agreement": 0.0, "cohen_kappa": 0.0}
    humans = [bool(row["human_cheap_good_enough"]) for row in rows]
    judges = [bool(row["judge_cheap_good_enough"]) for row in rows]
    observed = sum(h == j for h, j in zip(humans, judges)) / len(rows)
    p_h = sum(humans) / len(rows)
    p_j = sum(judges) / len(rows)
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"samples": len(rows), "agreement": observed, "cohen_kappa": kappa}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(agreement(rows), indent=2))


if __name__ == "__main__":
    main()
