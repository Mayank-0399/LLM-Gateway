"""Optional Qdrant vector index for semantic cache entries; exact keys remain in SQLite."""

import time
import uuid

from gateway.cache.policy import exact_key
from gateway.cache.store import CachedAnswer, CacheStore
from gateway.schemas import ChatCompletionRequest


class QdrantSemanticIndex:
    def __init__(self, url: str, collection: str, vector_size: int):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as error:
            raise RuntimeError("Install Qdrant support with `uv sync --extra qdrant`. ") from error
        self.models = models
        self.client = QdrantClient(url=url)
        self.collection = collection
        for attempt in range(8):
            try:
                names = {item.name for item in self.client.get_collections().collections}
                if collection not in names:
                    self.client.create_collection(
                        collection_name=collection,
                        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
                    )
                break
            except Exception as error:
                if attempt == 7:
                    raise RuntimeError(f"Qdrant at {url} did not become ready") from error
                time.sleep(min(attempt + 1, 3))

    def semantic_get(
        self, request: ChatCompletionRequest, scope: str, query: str,
        vector: list[float], threshold: float,
    ) -> CachedAnswer | None:
        scoped = CacheStore._semantic_scope(request, scope)
        matches = self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            query_filter=self.models.Filter(must=[
                self.models.FieldCondition(key="scope", match=self.models.MatchValue(value=scoped)),
                self.models.FieldCondition(key="expires_at", range=self.models.Range(gte=time.time())),
            ]),
            limit=32,
            with_payload=True,
        )
        for match in matches:
            payload = match.payload or {}
            if float(payload.get("expires_at", 0)) <= time.time():
                continue
            if not CacheStore._safe_semantic_pair(query, str(payload.get("query", ""))):
                continue
            if match.score < threshold:
                return None
            return CachedAnswer(
                str(payload["answer"]), str(payload["model"]), int(payload["prompt_tokens"]),
                int(payload["completion_tokens"]), str(payload["provider"]), False,
                similarity=float(match.score),
                source_query=str(payload.get("query", "")),
            )
        return None

    def put(
        self, request: ChatCompletionRequest, scope: str, answer: CachedAnswer,
        ttl_seconds: int, query: str, vector: list[float],
    ) -> None:
        scoped = CacheStore._semantic_scope(request, scope)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, exact_key(request, scope)))
        self.client.upsert(
            collection_name=self.collection,
            points=[self.models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "scope": scoped, "query": query, "answer": answer.text,
                    "model": answer.model, "prompt_tokens": answer.prompt_tokens,
                    "completion_tokens": answer.completion_tokens, "provider": answer.provider,
                    "expires_at": time.time() + ttl_seconds,
                },
            )],
        )
