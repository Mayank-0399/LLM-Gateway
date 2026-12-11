import asyncio
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from gateway.config import ResilienceSettings
from gateway.providers.base import Provider, ProviderError, ProviderResult
from gateway.schemas import ChatCompletionRequest


@dataclass
class ProviderStreamSession:
    provider: Provider
    first_event: dict
    events: AsyncIterator[dict]

    async def chunks(self):
        yield self.first_event
        async for event in self.events:
            yield event


class CircuitBreaker:
    def __init__(self, threshold: int, recovery_seconds: float):
        self.threshold = threshold
        self.recovery_seconds = recovery_seconds
        self.failures = 0
        self.opened_at: float | None = None
        self.probe_in_flight = False

    def available(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.recovery_seconds:
            if self.probe_in_flight:
                return False
            self.probe_in_flight = True
            return True
        return False

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.probe_in_flight = False

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = time.monotonic()
        self.probe_in_flight = False


class ProviderChain:
    def __init__(self, providers: list[tuple[Provider, int, float]], resilience: ResilienceSettings):
        self.providers = providers
        self.breakers = {
            provider.name: CircuitBreaker(
                resilience.circuit_failure_threshold, resilience.circuit_recovery_seconds
            )
            for provider, _, _ in providers
        }

    async def complete(self, request: ChatCompletionRequest, preferred_provider: str | None = None) -> ProviderResult:
        errors: list[str] = []
        ordered = self.providers
        if preferred_provider:
            ordered = sorted(self.providers, key=lambda item: item[0].name != preferred_provider)
        for provider, retries, timeout in ordered:
            breaker = self.breakers[provider.name]
            if not breaker.available():
                errors.append(f"{provider.name}: circuit open")
                continue
            for attempt in range(retries + 1):
                try:
                    result = await asyncio.wait_for(provider.complete(request), timeout=timeout)
                    breaker.success()
                    return result
                except asyncio.CancelledError:
                    breaker.probe_in_flight = False
                    raise
                except (ProviderError, TimeoutError) as error:
                    status = error.status_code if isinstance(error, ProviderError) else 504
                    retryable = status == 429 or status >= 500
                    if retryable:
                        breaker.failure()
                    else:
                        breaker.success()  # A provider response with 4xx proves the service is reachable.
                    errors.append(f"{provider.name}: {error}")
                    if not retryable or attempt >= retries:
                        break
                    await asyncio.sleep(min(0.2 * (2**attempt), 2) + random.uniform(0, 0.15))
        raise ProviderError("All providers failed: " + "; ".join(errors), 503)

    async def open_stream(
        self, request: ChatCompletionRequest, preferred_provider: str | None = None
    ) -> ProviderStreamSession:
        errors: list[str] = []
        ordered = self.providers
        if preferred_provider:
            ordered = sorted(self.providers, key=lambda item: item[0].name != preferred_provider)
        for provider, retries, timeout in ordered:
            breaker = self.breakers[provider.name]
            if not breaker.available():
                errors.append(f"{provider.name}: circuit open")
                continue
            for attempt in range(retries + 1):
                iterator = None
                try:
                    stream_method = getattr(provider, "stream", None)
                    if stream_method is None:
                        result = await asyncio.wait_for(provider.complete(request), timeout=timeout)
                        iterator = self._mock_events(result)
                    else:
                        iterator = stream_method(request)
                    first = await asyncio.wait_for(anext(iterator), timeout=timeout)
                    breaker.success()
                    return ProviderStreamSession(provider, first, iterator)
                except asyncio.CancelledError:
                    breaker.probe_in_flight = False
                    if iterator is not None and hasattr(iterator, "aclose"):
                        await iterator.aclose()
                    raise
                except (ProviderError, TimeoutError, StopAsyncIteration) as error:
                    status = error.status_code if isinstance(error, ProviderError) else 504
                    retryable = status == 429 or status >= 500
                    if retryable:
                        breaker.failure()
                    else:
                        breaker.success()
                    errors.append(f"{provider.name}: {error or 'empty stream'}")
                    if iterator is not None and hasattr(iterator, "aclose"):
                        await iterator.aclose()
                    if not retryable or attempt >= retries:
                        break
                    await asyncio.sleep(min(0.2 * (2**attempt), 2) + random.uniform(0, 0.15))
        raise ProviderError("All providers failed before stream start: " + "; ".join(errors), 503)

    @staticmethod
    async def _mock_events(result: ProviderResult):
        yield {"model": result.model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        import re

        for token in re.findall(r"\S+\s*", result.text):
            yield {"model": result.model, "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]}
            await asyncio.sleep(0)
        yield {"model": result.model, "choices": [{"index": 0, "delta": {}, "finish_reason": result.finish_reason}],
               "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens}}
