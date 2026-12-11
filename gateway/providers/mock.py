import asyncio
import random
import re
import time

from gateway.config import ProviderSettings
from gateway.providers.base import ProviderError, ProviderResult
from gateway.schemas import ChatCompletionRequest


class MockProvider:
    def __init__(self, settings: ProviderSettings):
        self.settings = settings
        self.name = settings.name
        self.model = settings.model

    async def complete(self, request: ChatCompletionRequest) -> ProviderResult:
        started = time.perf_counter()
        await asyncio.sleep(self.settings.mock.latency_ms / 1000)
        if random.random() < self.settings.mock.failure_rate:
            raise ProviderError("Simulated provider failure", self.settings.mock.failure_status)
        prompt = " ".join(
            str(message.content or "") for message in request.messages if message.content is not None
        )
        last_user = next(
            (str(message.content) for message in reversed(request.messages) if message.role == "user"),
            "",
        )
        answer = f"[mock:{self.model}] {last_user}".strip()
        return ProviderResult(
            text=answer,
            prompt_tokens=max(1, len(prompt.split())),
            completion_tokens=self.settings.mock.tokens_per_response,
            model=self.model,
            provider=self.name,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def stream(self, request: ChatCompletionRequest):
        result = await self.complete(request)
        yield {"model": result.model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        chunks = re.findall(r"\S+\s*", result.text)
        for index, token in enumerate(chunks, start=1):
            if self.settings.mock.midstream_failure and index > self.settings.mock.stream_failure_after_chunks:
                raise ProviderError("Simulated mid-stream failure", 503)
            yield {"model": result.model, "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]}
            await asyncio.sleep(0)
        yield {
            "model": result.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": result.finish_reason}],
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
        }
