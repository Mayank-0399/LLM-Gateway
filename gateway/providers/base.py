from dataclasses import dataclass
from typing import Protocol

from gateway.schemas import ChatCompletionRequest


@dataclass
class ProviderResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    latency_ms: float
    tool_calls: list[dict] | None = None
    finish_reason: str = "stop"
    actual_cost_usd: float | None = None


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


class Provider(Protocol):
    name: str
    model: str

    async def complete(self, request: ChatCompletionRequest) -> ProviderResult: ...
