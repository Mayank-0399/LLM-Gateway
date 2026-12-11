import csv
from pathlib import Path

from eval.summarize_ab import summarize as summarize_ab
from eval.summarize_loadtest import summarize as summarize_loadtest


def test_ab_summary_reports_three_paths_and_cost_ratio():
    row = {
        "direct_strong_quality": 1.0, "direct_strong_cost_usd": 0.10, "direct_strong_latency_ms": 900,
        "cache_only_score": 0.9, "cache_only_cost_usd": 0.05, "cache_only_latency_ms": 400,
        "cache_router_score": 0.95, "cache_router_cost_usd": 0.06, "cache_router_latency_ms": 450,
    }
    report = summarize_ab([row])
    assert set(report["paths"]) == {"direct_strong", "cache_only", "cache_router"}
    assert report["paths"]["cache_router"]["cost_fraction_of_direct_strong"] == 0.6


def test_locust_summary_uses_aggregated_stats_and_history():
    folder = Path(".tmp/test-locust-summary")
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / "load"
    with Path(f"{prefix}_stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["Name", "Request Count", "Failure Count", "Average Response Time", "95%", "99%", "Requests/s"])
        writer.writeheader()
        writer.writerow({"Name": "Aggregated", "Request Count": 100, "Failure Count": 2, "Average Response Time": 12, "95%": 30, "99%": 40, "Requests/s": 10})
    with Path(f"{prefix}_stats_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["Requests/s"])
        writer.writeheader()
        writer.writerows([{"Requests/s": 8}, {"Requests/s": 14}])
    report = summarize_loadtest(prefix)
    assert report["requests"] == 100
    assert report["failures"] == 2
    assert report["max_observed_requests_per_second"] == 14
    Path(f"{prefix}_stats.csv").unlink()
    Path(f"{prefix}_stats_history.csv").unlink()
