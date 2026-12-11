import hashlib
import json
import re

from gateway.schemas import ChatCompletionRequest

PII_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d[ .()-]*){9,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


def normalized_messages(request: ChatCompletionRequest) -> str:
    return "\n".join(
        f"{message.role}:{message.content}" for message in request.messages
    ).strip()


def exact_key(request: ChatCompletionRequest, model_family: str) -> str:
    # The full prompt history is part of the key: no cross-context multi-turn hits.
    params = request.model_dump(exclude={"model", "messages", "stream", "user"}, exclude_none=False)
    material = "\n".join([model_family, normalized_messages(request), json.dumps(params, sort_keys=True, default=str)])
    return hashlib.sha256(material.encode()).hexdigest()


def cache_allowed(request: ChatCompletionRequest, messages: str) -> bool:
    if request.tool_choice is not None or request.tools:
        return False
    if request.temperature is None or request.temperature > 0.2:
        return False
    if request.n != 1 or not request.messages or not any(m.role == "user" for m in request.messages):
        return False
    return not any(pattern.search(messages) for pattern in PII_PATTERNS)
