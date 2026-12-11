import json
import math
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class MockSettings(BaseModel):
    latency_ms: int = Field(default=20, ge=0, le=120_000)
    failure_rate: float = Field(default=0, ge=0, le=1)
    failure_status: int = Field(default=503, ge=400, le=599)
    tokens_per_response: int = Field(default=24, ge=1)
    midstream_failure: bool = False
    stream_failure_after_chunks: int = Field(default=2, ge=1)


class ProviderSettings(BaseModel):
    name: str
    kind: Literal["mock", "openai_compatible"] = "mock"
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    model_family: str | None = None
    role: Literal["cheap", "strong", "judge", "paraphraser", "default"] = "default"
    use_for_gateway: bool = True
    price_per_million_input_tokens: float | None = Field(default=None, ge=0)
    price_per_million_output_tokens: float | None = Field(default=None, ge=0)
    pricing_checked_at: str | None = None
    timeout_seconds: float = Field(default=10, gt=0)
    retries: int = Field(default=1, ge=0, le=5)
    mock: MockSettings = Field(default_factory=MockSettings)

    @model_validator(mode="after")
    def require_real_provider_pricing(self):
        if self.kind == "mock":
            self.price_per_million_input_tokens = self.price_per_million_input_tokens or 0.0
            self.price_per_million_output_tokens = self.price_per_million_output_tokens or 0.0
        elif (
            self.price_per_million_input_tokens is None
            or self.price_per_million_output_tokens is None
            or not self.pricing_checked_at
        ):
            raise ValueError(
                "Real providers require input/output prices and pricing_checked_at so cost reports aren't silently zeroed"
            )
        return self


class AppSettings(BaseModel):
    api_key: str = "dev-key-change-me"
    api_keys: dict[str, int] = Field(default_factory=dict)
    api_key_daily_budgets_usd: dict[str, float] = Field(default_factory=dict)
    database_path: str = "./gateway.sqlite3"
    max_request_bytes: int = Field(default=1_048_576, ge=1024)
    requests_per_minute: int = Field(default=60, ge=1)
    semantic_cache_enabled: bool = False
    semantic_cache_threshold: float = Field(default=0.90, ge=0, le=1)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=1)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_verifier_enabled: bool = False
    semantic_verifier_model: str = "cross-encoder/stsb-roberta-large"
    semantic_verifier_min_score: float = Field(default=0.75, ge=0, le=1)
    semantic_verifier_band: float = Field(default=0.04, ge=0, le=0.2)
    semantic_vector_backend: Literal["sqlite", "qdrant"] = "sqlite"
    qdrant_url: str | None = None
    qdrant_collection: str = "llm_gateway_cache"
    budget_default_max_output_tokens: int = Field(default=4096, ge=1)


class ResilienceSettings(BaseModel):
    circuit_failure_threshold: int = Field(default=3, ge=1)
    circuit_recovery_seconds: float = Field(default=15, gt=0)


class RouterSettings(BaseModel):
    mode: Literal["rules", "learned"] = "rules"
    learned_model_path: str | None = None
    cheap_probability_threshold: float = Field(default=0.65, ge=0, le=1)


class Settings(BaseModel):
    app: AppSettings = Field(default_factory=AppSettings)
    providers: list[ProviderSettings] = Field(min_length=1)
    resilience: ResilienceSettings = Field(default_factory=ResilienceSettings)
    router: RouterSettings = Field(default_factory=RouterSettings)

    @model_validator(mode="after")
    def unique_provider_names(self):
        names = [provider.name for provider in self.providers]
        if len(names) != len(set(names)):
            raise ValueError("Provider names must be unique")
        if not any(provider.use_for_gateway for provider in self.providers):
            raise ValueError("At least one provider must be enabled for the gateway")
        if self.app.semantic_verifier_enabled and not self.app.semantic_cache_enabled:
            raise ValueError("semantic_verifier_enabled requires semantic_cache_enabled")
        if self.app.semantic_vector_backend == "qdrant" and not self.app.semantic_cache_enabled:
            raise ValueError("Qdrant semantic storage requires semantic_cache_enabled")
        if self.app.semantic_vector_backend == "qdrant" and not self.app.qdrant_url:
            raise ValueError("qdrant_url is required when semantic_vector_backend is qdrant")
        if self.router.mode == "learned" and not self.router.learned_model_path:
            raise ValueError("router.learned_model_path is required when router.mode is learned")
        if any(not math.isfinite(limit) or limit <= 0 for limit in self.app.api_key_daily_budgets_usd.values()):
            raise ValueError("API key daily budget limits must be finite positive USD amounts")
        return self


def load_env_file(path: str | Path = ".env") -> None:
    """Load simple KEY=value entries, without replacing values already set in the shell."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        valid_key = bool(key) and (key[0].isalpha() or key[0] == "_") and all(
            character.isalnum() or character == "_" for character in key[1:]
        )
        if not separator or not valid_key:
            raise ValueError(f"Invalid .env entry on line {line_number}; expected KEY=value")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_settings(path: str | Path = "config.yaml") -> Settings:
    load_env_file()
    config_path = Path(os.getenv("GATEWAY_CONFIG", str(path)))
    with config_path.open(encoding="utf-8") as config_file:
        settings = Settings.model_validate(yaml.safe_load(config_file))
    if api_key := os.getenv("GATEWAY_API_KEY"):
        settings.app.api_key = api_key
    if api_keys := os.getenv("GATEWAY_API_KEYS"):
        parsed_keys = json.loads(api_keys)
        if not isinstance(parsed_keys, dict) or not all(
            isinstance(key, str) and isinstance(limit, int) and limit > 0
            for key, limit in parsed_keys.items()
        ):
            raise ValueError("GATEWAY_API_KEYS must be a JSON object of API key strings to positive rate limits")
        settings.app.api_keys = parsed_keys
    if budgets := os.getenv("GATEWAY_API_BUDGETS"):
        parsed_budgets = json.loads(budgets)
        if not isinstance(parsed_budgets, dict) or any(
            not isinstance(key, str) or isinstance(limit, bool) or not isinstance(limit, (int, float))
            for key, limit in parsed_budgets.items()
        ):
            raise ValueError("GATEWAY_API_BUDGETS must be a JSON object of API key strings to daily USD limits")
        settings.app.api_key_daily_budgets_usd = {
            key: float(limit) for key, limit in parsed_budgets.items()
        }
        if any(
            not key or not math.isfinite(limit) or limit <= 0
            for key, limit in settings.app.api_key_daily_budgets_usd.items()
        ):
            raise ValueError("GATEWAY_API_BUDGETS values must be positive numbers")
    if url := os.getenv("GATEWAY_QDRANT_URL"):
        settings.app.qdrant_url = url
    if database_path := os.getenv("GATEWAY_DATABASE_PATH"):
        settings.app.database_path = database_path
    return settings
