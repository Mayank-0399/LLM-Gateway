from gateway.config import ProviderSettings
from gateway.observability import UsageStore
from gateway.providers.base import ProviderResult


def test_budget_reservations_are_atomic_and_tenant_scoped():
    store = UsageStore(":memory:")
    try:
        assert store.reserve_budget("request-a", "tenant-a", 1.0, 0.6)
        assert not store.reserve_budget("request-b", "tenant-a", 1.0, 0.5)
        assert store.reserve_budget("request-c", "tenant-b", 1.0, 0.5)
        store.release_budget("request-a")
        assert store.reserve_budget("request-b", "tenant-a", 1.0, 0.5)
    finally:
        store.close()


def test_actual_usage_replaces_reservation_in_daily_spend():
    store = UsageStore(":memory:")
    provider = ProviderSettings(
        name="mock", model="mock", price_per_million_input_tokens=1,
        price_per_million_output_tokens=1,
    )
    try:
        assert store.reserve_budget("request-a", "tenant-a", 0.01, 0.005)
        store.record(
            "request-a", ProviderResult("answer", 1000, 1000, "mock", "mock", 1),
            provider, tenant_id="tenant-a",
        )
        assert not store.reserve_budget("request-b", "tenant-a", 0.01, 0.009)
        assert store.reserve_budget("request-c", "tenant-b", 0.01, 0.009)
    finally:
        store.close()
