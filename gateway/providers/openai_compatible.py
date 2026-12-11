import json
import os
import time
from collections.abc import AsyncIterator

import httpx

from gateway.config import ProviderSettings
from gateway.providers.base import ProviderError, ProviderResult
from gateway.schemas import ChatCompletionRequest


class OpenAICompatibleProvider:
    """Adapter for OpenAI chat-completions compatible services (OpenAI, Groq, Gemini, Ollama, etc.)."""

    def __init__(self, settings: ProviderSettings):
        if not settings.base_url:
            raise ValueError(f"Provider {settings.name} requires base_url")
        self.settings = settings
        self.name = settings.name
        self.model = settings.model

    async def complete(self, request: ChatCompletionRequest) -> ProviderResult:
        headers = {}
        if self.settings.api_key_env:
            api_key = os.getenv(self.settings.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        payload = request.model_dump(exclude_none=True)
        payload["model"] = self.model
        payload["stream"] = False
        if "openrouter.ai" in self.settings.base_url:
            payload["usage"] = {"include": True}
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                response = await client.post(
                    f"{self.settings.base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                )
            if response.status_code >= 400:
                raise ProviderError(f"{self.name} returned HTTP {response.status_code}", response.status_code)
            data = response.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            content = choice["message"].get("content") or ""
            tool_calls = choice["message"].get("tool_calls")
            if not isinstance(content, str):
                raise ProviderError(f"{self.name} returned unsupported non-text content", 502)
            return ProviderResult(
                text=content,
                prompt_tokens=int(usage.get("prompt_tokens", max(1, len(str(request.messages)) // 4))),
                completion_tokens=int(usage.get("completion_tokens", max(1, len(content) // 4))),
                model=str(data.get("model", self.model)),
                provider=self.name,
                latency_ms=(time.perf_counter() - started) * 1000,
                tool_calls=tool_calls,
                finish_reason=choice.get("finish_reason") or "stop",
                actual_cost_usd=(float(usage["cost"]) if "cost" in usage else None),
            )
        except httpx.TimeoutException as error:
            raise ProviderError(f"{self.name} timed out", 504) from error
        except httpx.HTTPError as error:
            raise ProviderError(f"{self.name} connection failed: {error}", 503) from error
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(f"{self.name} returned an invalid chat completion", 502) from error

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[dict]:
        headers = {}
        if self.settings.api_key_env:
            api_key = os.getenv(self.settings.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        payload = request.model_dump(exclude_none=True)
        payload["model"] = self.model
        payload["stream"] = True
        if "openrouter.ai" in self.settings.base_url:
            payload["usage"] = {"include": True}
        try:
            async with (
                httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client,
                client.stream(
                    "POST", f"{self.settings.base_url.rstrip('/')}/chat/completions",
                    headers=headers, json=payload,
                ) as response,
            ):
                    if response.status_code >= 400:
                        await response.aread()
                        raise ProviderError(f"{self.name} returned HTTP {response.status_code}", response.status_code)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError as error:
                            raise ProviderError(f"{self.name} returned malformed SSE data", 502) from error
                        if isinstance(event, dict) and event.get("error"):
                            upstream_error = event["error"]
                            message = upstream_error.get("message", "upstream stream error") if isinstance(upstream_error, dict) else str(upstream_error)
                            code = upstream_error.get("code", 503) if isinstance(upstream_error, dict) else 503
                            try:
                                status = int(code)
                            except (TypeError, ValueError):
                                status = 503
                            raise ProviderError(f"{self.name} stream error: {message}", status)
                        yield event
        except ProviderError:
            raise
        except httpx.TimeoutException as error:
            raise ProviderError(f"{self.name} stream timed out", 504) from error
        except httpx.HTTPError as error:
            raise ProviderError(f"{self.name} stream connection failed: {error}", 503) from error
