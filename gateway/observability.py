import sqlite3
import time
from pathlib import Path

from gateway.config import ProviderSettings
from gateway.providers.base import ProviderResult


class UsageStore:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, created REAL NOT NULL, model TEXT NOT NULL,
                provider TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL, cache_status TEXT NOT NULL,
                route TEXT NOT NULL, status TEXT NOT NULL,
                route_latency_ms REAL NOT NULL DEFAULT 0,
                tenant_id TEXT NOT NULL DEFAULT ''
            )"""
        )
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(requests)")}
        if "route_latency_ms" not in columns:
            self.connection.execute("ALTER TABLE requests ADD COLUMN route_latency_ms REAL NOT NULL DEFAULT 0")
        if "tenant_id" not in columns:
            self.connection.execute("ALTER TABLE requests ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS budget_reservations (
                request_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
                created REAL NOT NULL, amount_usd REAL NOT NULL
            )"""
        )
        self.connection.commit()

    def record(
        self, request_id: str, result: ProviderResult, provider: ProviderSettings,
        cache_status: str = "miss", route: str = "default", latency_ms: float | None = None,
        route_latency_ms: float = 0, tenant_id: str = "",
    ) -> float:
        cost = 0.0 if cache_status.endswith("hit") else result.actual_cost_usd if result.actual_cost_usd is not None else (
            result.prompt_tokens * provider.price_per_million_input_tokens
            + result.completion_tokens * provider.price_per_million_output_tokens
        ) / 1_000_000
        self.connection.execute(
            "INSERT INTO requests (id,created,model,provider,prompt_tokens,completion_tokens,cost_usd,latency_ms,cache_status,route,status,route_latency_ms,tenant_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                request_id,
                time.time(),
                result.model,
                result.provider,
                result.prompt_tokens,
                result.completion_tokens,
                cost,
                latency_ms if latency_ms is not None else result.latency_ms,
                cache_status,
                route,
                "success",
                route_latency_ms,
                tenant_id,
            ),
        )
        self.connection.execute("DELETE FROM budget_reservations WHERE request_id=?", (request_id,))
        self.connection.commit()
        return cost

    def reserve_budget(self, request_id: str, tenant_id: str, daily_limit_usd: float, amount_usd: float) -> bool:
        """Atomically reserve a conservative request estimate against the UTC-day cap."""
        now = time.time()
        day_start = now - now % 86400
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            spent = self.connection.execute(
                "SELECT COALESCE(SUM(cost_usd),0) FROM requests WHERE tenant_id=? AND created>=?",
                (tenant_id, day_start),
            ).fetchone()[0]
            reserved = self.connection.execute(
                "SELECT COALESCE(SUM(amount_usd),0) FROM budget_reservations WHERE tenant_id=? AND created>=?",
                (tenant_id, day_start),
            ).fetchone()[0]
            allowed = spent + reserved + amount_usd <= daily_limit_usd
            if allowed:
                self.connection.execute(
                    "INSERT INTO budget_reservations VALUES (?,?,?,?)",
                    (request_id, tenant_id, now, amount_usd),
                )
            self.connection.commit()
            return allowed
        except BaseException:
            self.connection.rollback()
            raise

    def release_budget(self, request_id: str) -> None:
        self.connection.execute("DELETE FROM budget_reservations WHERE request_id=?", (request_id,))
        self.connection.commit()

    def summary(self) -> dict:
        row = self.connection.execute(
            """SELECT COUNT(*), COALESCE(SUM(cost_usd),0), COALESCE(AVG(latency_ms),0),
               COALESCE(SUM(cache_status IN ('exact_hit','semantic_hit')),0), COALESCE(SUM(status!='success'),0)
               FROM requests"""
        ).fetchone()
        providers = self.connection.execute(
            "SELECT provider,COUNT(*),COALESCE(SUM(cost_usd),0) FROM requests GROUP BY provider"
        ).fetchall()
        latencies = [r[0] for r in self.connection.execute(
            "SELECT latency_ms FROM requests WHERE status='success' ORDER BY latency_ms"
        ).fetchall()]
        route_latencies = [r[0] for r in self.connection.execute(
            "SELECT route_latency_ms FROM requests WHERE status='success' ORDER BY route_latency_ms"
        ).fetchall()]
        routes = self.connection.execute(
            "SELECT route,COUNT(*) FROM requests GROUP BY route"
        ).fetchall()
        errors = self.connection.execute(
            "SELECT status,COUNT(*) FROM requests WHERE status!='success' GROUP BY status"
        ).fetchall()

        def percentile(fraction: float) -> float:
            if not latencies:
                return 0.0
            return latencies[min(len(latencies) - 1, int((len(latencies) - 1) * fraction))]

        return {
            "requests": row[0], "cost_usd": row[1], "mean_latency_ms": row[2],
            "cache_hits": row[3], "errors": row[4],
            "cost_per_1k_requests_usd": row[1] * 1000 / max(1, row[0]),
            "cache_hit_rate": row[3] / max(1, row[0]),
            "latency_ms": {"p50": percentile(.50), "p95": percentile(.95), "p99": percentile(.99)},
            "mean_router_decision_ms": (
                sum(route_latencies) / len(route_latencies) if route_latencies else 0.0
            ),
            "routes": [{"route": p[0], "requests": p[1]} for p in routes],
            "error_statuses": [{"status": p[0], "requests": p[1]} for p in errors],
            "providers": [{"provider": p[0], "requests": p[1], "cost_usd": p[2]} for p in providers],
        }

    def prometheus(self) -> str:
        summary = self.summary()
        fallback_count = self.connection.execute(
            "SELECT COUNT(*) FROM requests WHERE route LIKE '%-fallback'"
        ).fetchone()[0]
        lines = [
            "# HELP gateway_requests_total Total completed and failed gateway requests",
            "# TYPE gateway_requests_total counter",
            f"gateway_requests_total {summary['requests']}",
            "# HELP gateway_cost_usd_total Estimated provider cost in USD",
            "# TYPE gateway_cost_usd_total counter",
            f"gateway_cost_usd_total {summary['cost_usd']}",
            "# HELP gateway_cost_per_1k_requests_usd Estimated cost per 1000 requests",
            "# TYPE gateway_cost_per_1k_requests_usd gauge",
            f"gateway_cost_per_1k_requests_usd {summary['cost_per_1k_requests_usd']}",
            "# HELP gateway_cache_hits_total Cache hits",
            "# TYPE gateway_cache_hits_total counter",
            f"gateway_cache_hits_total {summary['cache_hits']}",
            "# HELP gateway_cache_hit_rate Fraction of requests served from cache",
            "# TYPE gateway_cache_hit_rate gauge",
            f"gateway_cache_hit_rate {summary['cache_hit_rate']}",
            "# HELP gateway_errors_total Terminal provider failures",
            "# TYPE gateway_errors_total counter",
            f"gateway_errors_total {summary['errors']}",
            "# HELP gateway_fallback_requests_total Requests served by a fallback provider",
            "# TYPE gateway_fallback_requests_total counter",
            f"gateway_fallback_requests_total {fallback_count}",
            "# HELP gateway_latency_mean_ms Mean request latency in milliseconds",
            "# TYPE gateway_latency_mean_ms gauge",
            f"gateway_latency_mean_ms {summary['mean_latency_ms']}",
            f"gateway_latency_p50_ms {summary['latency_ms']['p50']}",
            f"gateway_latency_p95_ms {summary['latency_ms']['p95']}",
            f"gateway_latency_p99_ms {summary['latency_ms']['p99']}",
            "# HELP gateway_router_decision_mean_ms Mean model routing decision time",
            "# TYPE gateway_router_decision_mean_ms gauge",
            f"gateway_router_decision_mean_ms {summary['mean_router_decision_ms']}",
        ]
        for provider in summary["providers"]:
            label = provider["provider"].replace('\\', '\\\\').replace('"', '\\"')
            lines.append(f'gateway_provider_requests_total{{provider="{label}"}} {provider["requests"]}')
        for route in summary["routes"]:
            label = route["route"].replace('\\', '\\\\').replace('"', '\\"')
            lines.append(f'gateway_route_requests_total{{route="{label}"}} {route["requests"]}')
        return "\n".join(lines) + "\n"

    def record_failure(
        self, request_id: str, message: str, route: str, latency_ms: float, tenant_id: str = ""
    ) -> None:
        # Store only the exception class and status; provider error text can contain sensitive input.
        safe_status = message.split(":", 1)[0][:80] or "provider_error"
        self.connection.execute(
            "INSERT INTO requests (id,created,model,provider,prompt_tokens,completion_tokens,cost_usd,latency_ms,cache_status,route,status,route_latency_ms,tenant_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (request_id, time.time(), "", safe_status, 0, 0, 0.0, latency_ms,
             "miss", route, "provider_error", 0.0, tenant_id),
        )
        self.connection.execute("DELETE FROM budget_reservations WHERE request_id=?", (request_id,))
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
