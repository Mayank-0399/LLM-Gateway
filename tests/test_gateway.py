import socket
import threading
import time

import uvicorn
from fastapi.testclient import TestClient
from openai import OpenAI

from gateway.cache.store import CacheStore
from gateway.config import AppSettings, MockSettings, ProviderSettings, ResilienceSettings, Settings
from gateway.main import create_app
from gateway.providers.mock import MockProvider
from gateway.router.rules import choose_provider
from gateway.schemas import ChatCompletionRequest


def settings() -> Settings:
    return Settings(
        app=AppSettings(api_key="test-key", database_path=":memory:", requests_per_minute=50),
        providers=[
            ProviderSettings(name="cheap", model="cheap-model", role="cheap", mock=MockSettings(latency_ms=0)),
            ProviderSettings(name="strong", model="strong-model", role="strong", mock=MockSettings(latency_ms=0)),
        ],
        resilience=ResilienceSettings(circuit_failure_threshold=2, circuit_recovery_seconds=0.01),
    )


def test_openai_compatible_nonstream_and_stream():
    with TestClient(create_app(settings())) as client:
        payload = {"model": "cheap-model", "messages": [{"role": "user", "content": "hello"}]}
        response = client.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer test-key"})
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"].endswith("hello")
        stream = client.post("/v1/chat/completions", json={**payload, "stream": True}, headers={"Authorization": "Bearer test-key"})
        assert stream.status_code == 200
        assert "data: [DONE]" in stream.text


def test_openai_python_sdk_works_with_gateway_base_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings()), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="test-key") as client:
            result = client.chat.completions.create(
                model="cheap-model", messages=[{"role": "user", "content": "SDK smoke test"}]
            )
            stream = client.chat.completions.create(
                model="cheap-model", stream=True,
                messages=[{"role": "user", "content": "streaming SDK smoke test"}],
            )
            streamed = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
        assert result.choices[0].message.content.endswith("SDK smoke test")
        assert streamed.endswith("streaming SDK smoke test")
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_authentication_and_models_endpoint():
    with TestClient(create_app(settings())) as client:
        assert client.get("/v1/models").status_code == 401
        models = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
        assert {item["id"] for item in models.json()["data"]} == {"cheap-model", "strong-model"}


def test_cache_records_exact_match_and_no_cache_bypasses():
    with TestClient(create_app(settings())) as client:
        headers = {"Authorization": "Bearer test-key"}
        payload = {"model": "cheap-model", "temperature": 0, "messages": [{"role": "user", "content": "hello"}]}
        first = client.post("/v1/chat/completions", json=payload, headers=headers).json()
        second = client.post("/v1/chat/completions", json=payload, headers=headers).json()
        assert second["choices"] == first["choices"]
        summary = client.get("/admin/summary", headers=headers).json()
        assert summary["cache_hits"] == 1
        client.post("/v1/chat/completions", json=payload, headers={**headers, "X-Cache-Control": "no-cache"})
        assert client.get("/admin/summary", headers=headers).json()["cache_hits"] == 1


def test_rules_router_selects_strong_for_complex_query():
    cfg = settings()
    providers = [MockProvider(spec) for spec in cfg.providers]
    request = ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": "Debug this architecture and prove why it fails"}])
    decision = choose_provider(request, providers, cfg.providers)
    assert decision.provider.name == "strong"


def test_semantic_guard_rejects_changed_numbers_and_negation():
    assert not CacheStore._safe_semantic_pair("cancel after 14 days", "cancel after 30 days")
    assert not CacheStore._safe_semantic_pair("can I cancel?", "can I not cancel?")
    assert CacheStore._safe_semantic_pair("How do I cancel my order?", "How can I cancel an order?")


def test_failed_primary_falls_back_to_strong_provider():
    cfg = settings()
    cfg.providers[0].mock.failure_rate = 1
    cfg.providers[0].mock.failure_status = 429
    with TestClient(create_app(cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "cheap-model", "messages": [{"role": "user", "content": "hello"}]},
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 200
        assert response.json()["model"] == "strong-model"
        summary = client.get("/admin/summary", headers={"Authorization": "Bearer test-key"}).json()
        assert summary["routes"][0]["route"] == "requested-model-fallback"


def test_timed_out_primary_falls_back_to_strong_provider():
    cfg = settings()
    cfg.providers[0].mock.latency_ms = 50
    cfg.providers[0].timeout_seconds = 0.005
    cfg.providers[0].retries = 0
    cfg.providers[1].timeout_seconds = 0.2
    with TestClient(create_app(cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "cheap-model", "messages": [{"role": "user", "content": "hello"}]},
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 200
        assert response.json()["model"] == "strong-model"


def test_api_keys_have_independent_rate_limits():
    cfg = settings()
    cfg.app.api_keys = {"customer-key-one": 1, "customer-key-two": 1}
    with TestClient(create_app(cfg)) as client:
        url = "/v1/chat/completions"
        body = {"model": "cheap-model", "messages": [{"role": "user", "content": "hello"}]}
        first = client.post(url, json=body, headers={"Authorization": "Bearer customer-key-one"})
        limited = client.post(url, json=body, headers={"Authorization": "Bearer customer-key-one"})
        independent = client.post(url, json=body, headers={"Authorization": "Bearer customer-key-two"})
        assert first.status_code == 200
        assert limited.status_code == 429
        assert independent.status_code == 200


def test_cache_is_isolated_between_api_keys():
    cfg = settings()
    cfg.app.api_keys = {"customer-key-one": 50, "customer-key-two": 50}
    with TestClient(create_app(cfg)) as client:
        body = {"model": "cheap-model", "temperature": 0,
                "messages": [{"role": "user", "content": "same prompt"}]}
        one = {"Authorization": "Bearer customer-key-one"}
        two = {"Authorization": "Bearer customer-key-two"}
        client.post("/v1/chat/completions", json=body, headers=one)
        client.post("/v1/chat/completions", json=body, headers=two)
        summary = client.get("/admin/summary", headers=one).json()
        assert summary["cache_hits"] == 0


def test_request_size_limit():
    cfg = settings()
    cfg.app.max_request_bytes = 1024
    with TestClient(create_app(cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "cheap-model", "messages": [{"role": "user", "content": "x" * 2000}]},
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 413


def test_midstream_failure_emits_error_without_replaying_fallback():
    cfg = settings()
    cfg.providers[0].mock.midstream_failure = True
    cfg.providers[0].mock.stream_failure_after_chunks = 1
    with TestClient(create_app(cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "cheap-model", "stream": True,
                  "messages": [{"role": "user", "content": "simulate a stream failure"}]},
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 200
        assert "Upstream stream failed after output began" in response.text
        assert "data: [DONE]" not in response.text
