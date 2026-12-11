import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass

from gateway.cache.policy import exact_key, normalized_messages
from gateway.schemas import ChatCompletionRequest


@dataclass
class CachedAnswer:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    exact: bool
    similarity: float = 1.0
    source_query: str | None = None


class LocalEmbedder:
    """Optional local SentenceTransformer; model files stay on the host after first download."""

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install the optional dependency with `uv sync --extra semantic`.") from error
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=64).tolist()


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    return dot / (norm_l * norm_r) if norm_l and norm_r else 0.0


class CacheStore:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS response_cache (
                key TEXT PRIMARY KEY, scope TEXT NOT NULL, query TEXT NOT NULL,
                embedding TEXT, answer TEXT NOT NULL, model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
                provider TEXT NOT NULL, expires_at REAL NOT NULL
            )"""
        )
        self.connection.commit()

    def exact_get(self, request: ChatCompletionRequest, scope: str) -> CachedAnswer | None:
        key = exact_key(request, scope)
        row = self.connection.execute(
            "SELECT answer,model,prompt_tokens,completion_tokens,provider FROM response_cache "
            "WHERE key=? AND expires_at>?", (key, time.time())
        ).fetchone()
        return CachedAnswer(*row, exact=True) if row else None

    def semantic_get(
        self, request: ChatCompletionRequest, scope: str, query: str, vector: list[float], threshold: float
    ) -> CachedAnswer | None:
        rows = self.connection.execute(
            "SELECT scope,query,embedding,answer,model,prompt_tokens,completion_tokens,provider "
            "FROM response_cache WHERE expires_at>? AND embedding IS NOT NULL", (time.time(),)
        ).fetchall()
        best: tuple[float, tuple] | None = None
        # Scope comprises model family and preceding conversation; this prevents tenant/context bleed.
        scoped = self._semantic_scope(request, scope)
        for row in rows:
            if row[0] != scoped or not self._safe_semantic_pair(query, row[1]):
                continue
            score = cosine(vector, json.loads(row[2]))
            if best is None or score > best[0]:
                best = (score, row)
        if best and best[0] >= threshold:
            row = best[1]
            return CachedAnswer(
                row[3], row[4], row[5], row[6], row[7], exact=False,
                similarity=best[0], source_query=row[1],
            )
        return None

    def put(
        self, request: ChatCompletionRequest, scope: str, answer: CachedAnswer,
        ttl_seconds: int, query: str, vector: list[float] | None = None,
    ) -> None:
        scoped = self._semantic_scope(request, scope)
        self.connection.execute("DELETE FROM response_cache WHERE expires_at<=?", (time.time(),))
        self.connection.execute(
            "INSERT OR REPLACE INTO response_cache VALUES (?,?,?,?,?,?,?,?,?,?)",
            (exact_key(request, scope), scoped, query,
             json.dumps(vector) if vector is not None else None,
             answer.text, answer.model, answer.prompt_tokens, answer.completion_tokens,
             answer.provider, time.time() + ttl_seconds),
        )
        self.connection.commit()

    @staticmethod
    def _semantic_scope(request: ChatCompletionRequest, scope: str) -> str:
        preceding = "\n".join(f"{m.role}:{m.content}" for m in request.messages[:-1])
        params = json.dumps(
            request.model_dump(exclude={"model", "messages", "stream", "user"}, exclude_none=False),
            sort_keys=True,
            default=str,
        )
        return f"{scope}:{hashlib.sha256((preceding + '|' + params).encode()).hexdigest()}"

    def purge_expired(self) -> int:
        cursor = self.connection.execute("DELETE FROM response_cache WHERE expires_at<=?", (time.time(),))
        self.connection.commit()
        return cursor.rowcount

    @staticmethod
    def _safe_semantic_pair(query: str, candidate: str) -> bool:
        """Reject obvious semantic-cache traps: changed quantities or polarity."""
        import re

        if re.findall(r"\d+(?:\.\d+)?", query) != re.findall(r"\d+(?:\.\d+)?", candidate):
            return False
        polarity = {"not", "no", "never", "without", "cannot", "can't", "isn't", "aren't", "don't", "doesn't"}
        left = {word.lower() for word in re.findall(r"[\w']+", query)} & polarity
        right = {word.lower() for word in re.findall(r"[\w']+", candidate)} & polarity
        return left == right


def semantic_query(request: ChatCompletionRequest) -> str:
    last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
    return normalized_messages(request) if not isinstance(last_user, str) else last_user
