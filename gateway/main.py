import asyncio
import hashlib
import json
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from gateway.cache.policy import cache_allowed, normalized_messages
from gateway.cache.qdrant import QdrantSemanticIndex
from gateway.cache.store import CachedAnswer, CacheStore, LocalEmbedder, semantic_query
from gateway.cache.verifier import SemanticVerifier
from gateway.config import Settings, load_settings
from gateway.middleware import RequestSizeLimitMiddleware
from gateway.observability import UsageStore
from gateway.providers.base import ProviderError, ProviderResult
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compatible import OpenAICompatibleProvider
from gateway.resilience import ProviderChain
from gateway.router.learned import LearnedRouter
from gateway.router.rules import choose_provider
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse, Choice, Usage
from gateway.tracing import setup_tracing, stage_span


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or load_settings()
    provider_specs = [spec for spec in config.providers if spec.use_for_gateway]
    providers = [
        MockProvider(spec) if spec.kind == "mock" else OpenAICompatibleProvider(spec)
        for spec in provider_specs
    ]
    chain = ProviderChain(
        [(provider, spec.retries, spec.timeout_seconds) for provider, spec in zip(providers, provider_specs)],
        config.resilience,
    )
    provider_configs = {provider.name: spec for provider, spec in zip(providers, provider_specs)}
    store = UsageStore(config.app.database_path)
    cache = CacheStore(store.connection)
    embedder = LocalEmbedder(config.app.embedding_model) if config.app.semantic_cache_enabled else None
    verifier = SemanticVerifier(config.app.semantic_verifier_model) if config.app.semantic_verifier_enabled else None
    qdrant = None
    if config.app.semantic_vector_backend == "qdrant":
        dimensions = embedder.model.get_sentence_embedding_dimension()
        qdrant = QdrantSemanticIndex(config.app.qdrant_url, config.app.qdrant_collection, dimensions)
    learned_router = (
        LearnedRouter(config.router.learned_model_path)
        if config.router.mode == "learned" else None
    )
    rate_windows: dict[str, deque[float]] = defaultdict(deque)
    key_limits = {config.app.api_key: config.app.requests_per_minute, **config.app.api_keys}
    for budget_key in config.app.api_key_daily_budgets_usd:
        key_limits.setdefault(budget_key, config.app.requests_per_minute)
    budget_limits = {
        hashlib.sha256(key.encode()).hexdigest(): limit
        for key, limit in config.app.api_key_daily_budgets_usd.items()
    }

    def accepted_key(supplied: str) -> str | None:
        for configured in key_limits:
            if secrets.compare_digest(supplied, configured):
                return configured
        return None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        store.close()

    app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.state.settings = config
    app.state.chain = chain
    setup_tracing(app)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        if request.url.path.startswith("/v1/"):
            auth = request.headers.get("authorization", "")
            supplied = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else ""
            matched_key = accepted_key(supplied)
            if matched_key is None:
                return JSONResponse({"error": {"message": "Invalid API key", "type": "authentication_error"}}, status_code=401)
            key = matched_key
            request.state.cache_tenant = hashlib.sha256(matched_key.encode()).hexdigest()
            now = time.monotonic()
            window = rate_windows[key]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= key_limits[matched_key]:
                return JSONResponse({"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}}, status_code=429)
            window.append(now)
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        return {"status": "ready", "providers": [provider.name for provider in providers]}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(store.prometheus(), media_type="text/plain; version=0.0.4")

    @app.get("/admin/summary")
    async def summary(authorization: str | None = Header(default=None)):
        supplied = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
        if accepted_key(supplied) is None:
            raise HTTPException(status_code=401, detail="Invalid API key")
        return store.summary()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [
            {"id": spec.model, "object": "model", "created": 0, "owned_by": spec.name}
            for spec in provider_specs
        ]}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
        x_cache_control: str | None = Header(default=None),
    ):
        request_started = time.perf_counter()
        no_cache = x_cache_control is not None and x_cache_control.strip().lower() in {"no-cache", "bypass"}
        messages = normalized_messages(body)
        cache_ok = not no_cache and cache_allowed(body, messages)
        # Explicit model names pin routing; "auto" uses the configured rules or learned router.
        routing_started = time.perf_counter()
        with stage_span(app, "gateway.router") as route_span:
            decision = choose_provider(
                body, providers, provider_specs, learned_router,
                config.router.cheap_probability_threshold,
            )
            if route_span is not None:
                route_span.set_attribute("gateway.route", decision.policy)
                route_span.set_attribute("gateway.route_reason", decision.reason)
        routing_latency_ms = (time.perf_counter() - routing_started) * 1000
        preferred, route = decision.provider, decision.policy
        span = app.state.current_span()
        if span is not None:
            span.set_attribute("gateway.route", route)
            span.set_attribute("gateway.route_reason", decision.reason)
        scope = next(
            (s.model_family or s.model for p, s in zip(providers, provider_specs) if p.name == preferred.name),
            preferred.model,
        )
        tenant_scope = request.state.cache_tenant
        if body.user:
            tenant_scope += ":user:" + hashlib.sha256(body.user.encode()).hexdigest()
        scope = f"{scope}:tenant:{tenant_scope}"
        if cache_ok:
            with stage_span(app, "gateway.cache.exact_lookup") as cache_span:
                cached = cache.exact_get(body, scope)
                if cache_span is not None:
                    cache_span.set_attribute("gateway.cache.hit", cached is not None)
            if cached is not None:
                result = ProviderResult(
                    cached.text, cached.prompt_tokens, cached.completion_tokens, cached.model,
                    cached.provider, (time.perf_counter() - request_started) * 1000,
                )
                cache_status = "exact_hit"
            else:
                cached = None
                vector = None
                query = semantic_query(body)
                if embedder is not None:
                    with stage_span(app, "gateway.cache.semantic_lookup") as cache_span:
                        vector = await run_in_threadpool(embedder.embed, query)
                        if qdrant is not None:
                            cached = await run_in_threadpool(
                                qdrant.semantic_get, body, scope, query, vector,
                                config.app.semantic_cache_threshold,
                            )
                        else:
                            cached = cache.semantic_get(body, scope, query, vector, config.app.semantic_cache_threshold)
                        if cached is not None and verifier is not None and cached.similarity <= (
                            config.app.semantic_cache_threshold + config.app.semantic_verifier_band
                        ):
                            score = await run_in_threadpool(
                                verifier.score, query, cached.source_query or query
                            )
                            if score < config.app.semantic_verifier_min_score:
                                cached = None
                            if cache_span is not None:
                                cache_span.set_attribute("gateway.cache.verifier_score", score)
                        if cache_span is not None:
                            cache_span.set_attribute("gateway.cache.hit", cached is not None)
                if cached is not None:
                    result = ProviderResult(
                        cached.text, cached.prompt_tokens, cached.completion_tokens, cached.model,
                        cached.provider, (time.perf_counter() - request_started) * 1000,
                    )
                    cache_status = "semantic_hit"
                else:
                    cache_status = "miss"
        else:
            vector = None
            query = semantic_query(body)
            cache_status = "bypass" if no_cache else "ineligible"
        if span is not None:
            span.set_attribute("gateway.cache_status", cache_status)
        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(datetime.now(UTC).timestamp())
        cache_request = body
        tenant_id = request.state.cache_tenant
        budget_reservation = False
        if cache_status not in {"exact_hit", "semantic_hit"} and tenant_id in budget_limits:
            budget_body = body
            output_limit = body.max_completion_tokens or body.max_tokens
            if output_limit is None:
                output_limit = config.app.budget_default_max_output_tokens
                budget_body = body.model_copy(update={"max_tokens": output_limit})
            prompt_bytes = len(json.dumps([message.model_dump() for message in body.messages]).encode("utf-8"))
            max_input_price = max(spec.price_per_million_input_tokens for spec in provider_specs)
            max_output_price = max(spec.price_per_million_output_tokens for spec in provider_specs)
            reserve_usd = (prompt_bytes * max_input_price + output_limit * max_output_price) / 1_000_000
            with stage_span(app, "gateway.budget.reserve") as budget_span:
                reserved = store.reserve_budget(
                    request_id, tenant_id, budget_limits[tenant_id], reserve_usd
                )
                if budget_span is not None:
                    budget_span.set_attribute("gateway.budget.reserve_usd", reserve_usd)
                    budget_span.set_attribute("gateway.budget.allowed", reserved)
            if not reserved:
                return JSONResponse(
                    status_code=429,
                    content={"error": {"message": "Daily spend budget reached", "type": "budget_exceeded"}},
                    headers={"X-Budget-Limit-USD": str(budget_limits[tenant_id])},
                )
            budget_reservation = True
            body = budget_body
        if body.stream and cache_status not in {"exact_hit", "semantic_hit"}:
            try:
                with stage_span(app, "gateway.provider.stream_start") as provider_span:
                    session = await chain.open_stream(body, preferred_provider=preferred.name)
                    if provider_span is not None:
                        provider_span.set_attribute("gateway.provider", session.provider.name)
            except ProviderError as error:
                store.record_failure(request_id, str(error), route,
                                     (time.perf_counter() - request_started) * 1000, tenant_id)
                if budget_reservation:
                    store.release_budget(request_id)
                return JSONResponse(
                    status_code=error.status_code,
                    content={"error": {"message": str(error), "type": "provider_error", "code": error.status_code}},
                )

            async def provider_events():
                text_parts: list[str] = []
                tool_calls = []
                prompt_tokens = completion_tokens = 0
                actual_cost_usd = None
                finish_reason = "stop"
                failed = False
                try:
                    async for upstream in session.chunks():
                        usage = upstream.get("usage") or {}
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                        if usage.get("cost") is not None:
                            actual_cost_usd = float(usage["cost"])
                        choices = upstream.get("choices") or []
                        for choice in choices:
                            delta = choice.get("delta") or {}
                            content = delta.get("content")
                            if isinstance(content, str):
                                text_parts.append(content)
                            if delta.get("tool_calls"):
                                tool_calls.extend(delta["tool_calls"])
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            chunk = {
                                "id": request_id, "object": "chat.completion.chunk", "created": created,
                                "model": upstream.get("model", session.provider.model),
                                "choices": [{
                                    "index": choice.get("index", 0), "delta": delta,
                                    "finish_reason": choice.get("finish_reason"),
                                }],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                    if body.stream_options and body.stream_options.get("include_usage"):
                        estimated_prompt = prompt_tokens or max(1, len(str(body.messages)) // 4)
                        estimated_completion = completion_tokens or max(1, len("".join(text_parts)) // 4)
                        usage_chunk = {
                            "id": request_id, "object": "chat.completion.chunk", "created": created,
                            "model": session.provider.model, "choices": [],
                            "usage": {"prompt_tokens": estimated_prompt,
                                      "completion_tokens": estimated_completion,
                                      "total_tokens": estimated_prompt + estimated_completion},
                        }
                        yield f"data: {json.dumps(usage_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                except asyncio.CancelledError:
                    failed = True
                    store.record_failure(request_id, "client_cancelled", route,
                                         (time.perf_counter() - request_started) * 1000, tenant_id)
                    raise
                except ProviderError as error:
                    failed = True
                    chain.breakers[session.provider.name].failure()
                    store.record_failure(request_id, str(error), route,
                                         (time.perf_counter() - request_started) * 1000, tenant_id)
                    failure = {"error": {"message": "Upstream stream failed after output began", "type": "provider_error"}}
                    yield f"data: {json.dumps(failure)}\n\n"
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                    failed = True
                    chain.breakers[session.provider.name].failure()
                    store.record_failure(request_id, "stream_protocol_error", route,
                                         (time.perf_counter() - request_started) * 1000, tenant_id)
                    failure = {"error": {"message": "Upstream stream failed after output began", "type": "provider_error"}}
                    yield f"data: {json.dumps(failure)}\n\n"
                finally:
                    if not failed:
                        prompt_count = prompt_tokens or max(1, len(str(body.messages)) // 4)
                        completion_count = completion_tokens or max(1, len("".join(text_parts)) // 4)
                        result = ProviderResult(
                            "".join(text_parts), prompt_count, completion_count, session.provider.model,
                            session.provider.name, (time.perf_counter() - request_started) * 1000,
                            tool_calls=tool_calls or None, finish_reason=finish_reason,
                            actual_cost_usd=actual_cost_usd,
                        )
                        recorded_route = route + "-fallback" if session.provider.name != preferred.name else route
                        with stage_span(app, "gateway.usage.write") as usage_span:
                            stream_cost = store.record(
                                request_id, result, provider_configs[result.provider], cache_status,
                                recorded_route, (time.perf_counter() - request_started) * 1000,
                                routing_latency_ms, tenant_id,
                            )
                            if usage_span is not None:
                                usage_span.set_attribute("gateway.cost_usd", stream_cost)
                                usage_span.set_attribute("gateway.prompt_tokens", prompt_count)
                                usage_span.set_attribute("gateway.completion_tokens", completion_count)
                        if cache_ok and not result.tool_calls:
                            answer_to_cache = CachedAnswer(
                                result.text, result.model, result.prompt_tokens, result.completion_tokens,
                                result.provider, exact=False,
                            )
                            with stage_span(app, "gateway.cache.write"):
                                cache.put(
                                    cache_request, scope, answer_to_cache,
                                    config.app.semantic_cache_ttl_seconds,
                                    query if embedder else "", vector if qdrant is None else None,
                                )
                                if qdrant is not None and vector is not None:
                                    await run_in_threadpool(
                                        qdrant.put, cache_request, scope, answer_to_cache,
                                        config.app.semantic_cache_ttl_seconds, query, vector,
                                    )

            return StreamingResponse(
                provider_events(), media_type="text/event-stream",
                headers={"X-Cache-Status": cache_status, "X-Provider": session.provider.name},
            )
        try:
            if cache_status not in {"exact_hit", "semantic_hit"}:
                with stage_span(app, "gateway.provider.complete") as provider_span:
                    result = await chain.complete(body, preferred_provider=preferred.name)
                    if provider_span is not None:
                        provider_span.set_attribute("gateway.provider", result.provider)
                        provider_span.set_attribute("gateway.model", result.model)
        except ProviderError as error:
            store.record_failure(request_id, str(error), route,
                                 (time.perf_counter() - request_started) * 1000, tenant_id)
            return JSONResponse(
                status_code=error.status_code,
                content={"error": {"message": str(error), "type": "provider_error", "code": error.status_code}},
            )
        elapsed_ms = (time.perf_counter() - request_started) * 1000
        recorded_route = (
            route + "-fallback"
            if cache_status not in {"exact_hit", "semantic_hit"} and result.provider != preferred.name
            else route
        )
        with stage_span(app, "gateway.usage.write") as usage_span:
            cost_usd = store.record(
                request_id, result, provider_configs[result.provider], cache_status,
                recorded_route, elapsed_ms, routing_latency_ms, tenant_id,
            )
            if usage_span is not None:
                usage_span.set_attribute("gateway.cost_usd", cost_usd)
                usage_span.set_attribute("gateway.prompt_tokens", result.prompt_tokens)
                usage_span.set_attribute("gateway.completion_tokens", result.completion_tokens)
        if span is not None:
            span.set_attribute("gateway.provider", result.provider)
            span.set_attribute("gateway.model", result.model)
            span.set_attribute("gateway.prompt_tokens", result.prompt_tokens)
            span.set_attribute("gateway.completion_tokens", result.completion_tokens)
            span.set_attribute("gateway.latency_ms", elapsed_ms)
            span.set_attribute("gateway.router_decision_ms", routing_latency_ms)
        if cache_ok and cache_status == "miss" and not result.tool_calls:
            cached_answer = CachedAnswer(
                result.text, result.model, result.prompt_tokens, result.completion_tokens,
                result.provider, exact=False,
            )
            with stage_span(app, "gateway.cache.write"):
                cache.put(
                    cache_request, scope, cached_answer,
                    config.app.semantic_cache_ttl_seconds, query if embedder else "",
                    vector if qdrant is None else None,
                )
                if qdrant is not None and vector is not None:
                    await run_in_threadpool(
                        qdrant.put, cache_request, scope, cached_answer,
                        config.app.semantic_cache_ttl_seconds, query, vector,
                    )
        if body.stream:
            async def events():
                first = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": result.model,
                         "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                yield f"data: {json.dumps(first)}\n\n"
                if result.tool_calls:
                    chunk = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": result.model,
                             "choices": [{"index": 0, "delta": {"tool_calls": result.tool_calls}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                for token in re.findall(r"\S+\s*", result.text):
                    chunk = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": result.model,
                             "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                    await asyncio.sleep(0)
                last = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": result.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": result.finish_reason}]}
                yield f"data: {json.dumps(last)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(
                events(), media_type="text/event-stream",
                headers={"X-Cache-Status": cache_status, "X-Provider": result.provider},
            )
        response = ChatCompletionResponse(
            id=request_id,
            created=created,
            model=result.model,
            choices=[Choice(
                message={"role": "assistant", "content": result.text or None,
                         **({"tool_calls": result.tool_calls} if result.tool_calls else {})},
                finish_reason=result.finish_reason,
            )],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
        )
        return JSONResponse(
            response.model_dump(exclude_none=True),
            headers={"X-Cache-Status": cache_status, "X-Provider": result.provider,
                     "X-Provider-Cost-USD": str(cost_usd)},
        )

    app.add_middleware(RequestSizeLimitMiddleware, maximum_bytes=config.app.max_request_bytes)
    return app


app = create_app()
