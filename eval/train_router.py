"""Train a cheap-sufficiency classifier from human/judge-labeled model-pair JSONL."""

import argparse
import json
from pathlib import Path


def records(path: Path, tolerance: float) -> tuple[list[str], list[int]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts, labels = [], []
    for row in rows:
        prompt = str(row.get("prompt", row.get("query", ""))).strip()
        if not prompt or "cheap_score" not in row or "strong_score" not in row:
            continue
        texts.append(prompt)
        labels.append(int(float(row["strong_score"]) - float(row["cheap_score"]) <= tolerance))
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="Labeled model-pair JSONL from eval.label_model_pairs")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("eval/results/learned_router.joblib"))
    parser.add_argument("--test-dataset", type=Path, help="Optional separate dataset for OOD evaluation")
    args = parser.parse_args()
    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.pipeline import make_pipeline
    except ImportError as error:
        raise SystemExit("Install learned-router dependencies with `uv sync --extra router`.") from error

    texts, labels = records(args.dataset, args.tolerance)
    if len(texts) < 20 or len(set(labels)) < 2:
        raise SystemExit("Training requires at least 20 labeled prompts and examples from both classes.")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50_000, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=17),
    )
    model.fit(texts, labels)
    metrics = {"training_prompts": len(texts), "cheap_sufficient_rate": sum(labels) / len(labels)}
    if args.test_dataset:
        test_texts, test_labels = records(args.test_dataset, args.tolerance)
        if not test_texts:
            raise SystemExit("The test dataset has no labeled prompts.")
        predictions = model.predict(test_texts)
        metrics.update({
            "test_prompts": len(test_texts),
            "test_accuracy": float(accuracy_score(test_labels, predictions)),
            "test_f1": float(f1_score(test_labels, predictions, zero_division=0)),
            "test_dataset": str(args.test_dataset),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    print(json.dumps({**metrics, "model_path": str(args.output), "label_tolerance": args.tolerance}, indent=2))


if __name__ == "__main__":
    main()
