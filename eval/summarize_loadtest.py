"""Turn Locust CSV output into a small, reproducible JSON run summary."""

import argparse
import csv
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def number(row: dict[str, str], *keys: str) -> float:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            try:
                return float(row[key])
            except ValueError:
                continue
    return 0.0


def summarize(prefix: Path) -> dict:
    stats_path = Path(f"{prefix}_stats.csv")
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing Locust stats CSV: {stats_path}")
    stats = read_rows(stats_path)
    aggregate = next((row for row in stats if row.get("Name") == "Aggregated"), stats[-1])
    failures_path = Path(f"{prefix}_failures.csv")
    failure_rows = read_rows(failures_path) if failures_path.exists() else []
    history_path = Path(f"{prefix}_stats_history.csv")
    history = read_rows(history_path) if history_path.exists() else []
    rps_values = [number(row, "Requests/s", "Requests per second") for row in history]
    return {
        "source_prefix": str(prefix),
        "requests": int(number(aggregate, "Request Count", "Requests")),
        "failures": int(number(aggregate, "Failure Count", "Failures")),
        "failure_rows": len(failure_rows),
        "mean_response_ms": number(aggregate, "Average Response Time", "Average Response Time (ms)"),
        "p95_response_ms": number(aggregate, "95%", "95%ile"),
        "p99_response_ms": number(aggregate, "99%", "99%ile"),
        "mean_requests_per_second": number(aggregate, "Requests/s", "Requests per second"),
        "max_observed_requests_per_second": max(rps_values, default=0.0),
        "history_samples": len(history),
        "note": "Mock-upstream measurements isolate gateway overhead; real-provider latency must be reported separately.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_prefix", type=Path, help="Locust --csv prefix, without _stats.csv")
    parser.add_argument("--output", type=Path, default=Path("eval/results/loadtest_summary.json"))
    args = parser.parse_args()
    report = summarize(args.csv_prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
