"""Configurable OpenAI-compatible upstream for local resilience and load tests."""

import asyncio
import json
import os
import random
import re
import uuid
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="LLM Gateway Mock Upstream")


def setting(name: str, default: str) -> str:
    return os.getenv(name, default)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    result = await completion_from_body(body)
    if isinstance(result, JSONResponse):
        return result
    if not body.get("stream"):
        return result

    async def events():
        choice = result["choices"][0]
        prefix = {key: result[key] for key in ("id", "object", "created", "model")}
        first = {**prefix, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        yield f"data: {json.dumps(first)}\n\n"
        content = choice["message"]["content"]
        chunks = re.findall(r"\S+\s*", content)
        fail_after = int(setting("MOCK_PROVIDER_STREAM_FAILURE_AFTER_CHUNKS", "0"))
        for index, token in enumerate(chunks, start=1):
            if fail_after and index > fail_after:
                yield f"data: {json.dumps({'error': {'message': 'Configured mock stream failure'}})}\n\n"
                return
            chunk = {**prefix, "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0)
        usage = {**prefix, "choices": [], "usage": result["usage"]}
        yield f"data: {json.dumps(usage)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


async def completion_from_body(body: dict) -> dict | JSONResponse:
    latency_ms = max(0, int(setting("MOCK_PROVIDER_LATENCY_MS", "25")))
    await asyncio.sleep(latency_ms / 1000)
    failure_rate = min(1.0, max(0.0, float(setting("MOCK_PROVIDER_FAILURE_RATE", "0"))))
    if random.random() < failure_rate:
        status = int(setting("MOCK_PROVIDER_FAILURE_STATUS", "503"))
        return JSONResponse({"error": {"message": "Configured mock failure"}}, status_code=status)
    messages = body.get("messages", [])
    prompt = " ".join(str(message.get("content") or "") for message in messages)
    query = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), "")
    text = f"[mock-upstream] {query}".strip()
    prompt_tokens = max(1, len(prompt.split()))
    completion_tokens = max(1, int(setting("MOCK_PROVIDER_COMPLETION_TOKENS", str(len(text.split())))))
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(datetime.now(UTC).timestamp()),
        "model": body.get("model", "mock-upstream"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }
