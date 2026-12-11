# LLM Gateway

An OpenAI-compatible gateway that aims to reduce LLM cost and latency through exact and semantic caching, quality-aware routing, and resilient provider fallback. The project measures the quality tradeoff instead of treating every cache hit or cheap-model response as correct.

**Current state:** runnable gateway foundation with mock and OpenAI-compatible provider adapters, retries/fallback, circuit breaker, SQLite usage/cost accounting, exact and optional semantic caching, a rules router, basic metrics, Docker packaging, and evaluation scripts. No savings or quality claims have been measured yet.

## Architecture

```mermaid
flowchart LR
  Client[OpenAI SDK client] -->|/v1/chat/completions| API[FastAPI gateway]
  API --> Auth[API key and in-memory rate limit]
  Auth --> Cache[Exact cache + optional local-vector cache]
  Cache --> Router[Rules router]
  Router --> Chain[Retry, circuit breaker, ordered fallback]
  Chain --> Mock[Mock provider]
  Chain --> Providers[OpenAI-compatible provider adapter]
  API --> SQLite[SQLite usage and cost ledger]
  API --> Metrics[Prometheus / Grafana]
  Eval[Cache and router evaluation scripts] -.-> API
```

## Quickstart

Requires Python 3.11+ and `uv` (or pip). The default config uses local mock providers and makes no external API calls. The gateway API key is a client-to-gateway secret; the OpenAI SDK's `api_key` field can contain that value. Provider keys are separate credentials used by the gateway to call Groq/Gemini/OpenRouter. The app reads a local `.env` file at startup; copy `.env.example` to `.env` and put secrets there. `.env` is excluded from Git. `config.providers.example.yaml` shows provider configuration for those services and Ollama. Replace model IDs, set current provider prices, and set `pricing_checked_at` before using the example; real-provider startup validation rejects missing pricing to prevent silent zero-cost reports. Never commit or share `.env`.

### Example model pair and dated rates

The provider example is filled with a candidate pair checked on **2026-12-01**. The estimates assume paid API use; verify the account tier and rates again before each experiment.

| Provider / model | Role | Input / output per 1M tokens (USD) |
| --- | --- | ---: |
| Groq `openai/gpt-oss-20b` | Cheap | $0.075 / $0.30 ([Groq model pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b)) |
| Gemini `gemini-3.8-flash` | Strong | $0.75 / $3.75 through Dec 31, 2026 ([Google pricing](https://ai.google.dev/gemini-api/docs/pricing)) |
| OpenRouter `openai/gpt-oss-120b` | Judge | $0.03 / $0.17 listed ([OpenRouter model pricing](https://openrouter.ai/openai/gpt-oss-120b/pricing)) |

Google's published Gemini 3.8 Flash paid rates change to $1.50 input and $7.50 output on Jan 1, 2027. The Gemini free tier is listed as free, but Google says free-tier prompts may be used to improve its products; use paid access for private evaluation data. OpenRouter responses can include actual `usage.cost`, which the adapter uses instead of an estimate. Ollama's example is $0 token billing and excludes hardware and electricity.

```powershell
uv sync --extra dev
Copy-Item .env.example .env
notepad .env
.\start_gateway.ps1
```

In another terminal:

```powershell
$env:OPENAI_API_KEY = "dev-key-change-me"
@'
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dev-key-change-me")
print(client.chat.completions.create(model="mock-fast", messages=[{"role":"user","content":"Hello"}]))
'@ | uv run python -
```

Streaming is available with `stream=True`; real compatible providers are streamed upstream and emitted as OpenAI-shaped SSE. The gateway chooses the fallback provider before returning the first chunk. A later stream failure emits an SSE error and is logged; it cannot safely switch providers after partial output. Mock providers emit synthetic token chunks for local testing. The API key and request-size limit are set in `config.yaml`; `GATEWAY_API_KEY` and `GATEWAY_DATABASE_PATH` can override the key and ledger path. `GATEWAY_API_KEYS` accepts a JSON object mapping client keys to per-minute limits. `GATEWAY_API_BUDGETS` accepts a JSON object mapping keys to persistent UTC-day USD admission caps, for example `{"customer-a": 10}`. Budgeted requests reserve a conservative estimate based on prompt bytes and an output-token ceiling, then settle against recorded cost. Requests without a token ceiling use `budget_default_max_output_tokens`; provider price discrepancies can still cause a one-request overrun. Change the development key before exposing the service. `/health` is liveness, `/ready` lists configured providers, `/metrics` exposes Prometheus counters, and `/admin/summary` returns an authenticated SQLite summary.

Docker: `docker compose up --build`. This starts the gateway, Prometheus, and Grafana locally. The compose file forwards `GATEWAY_API_KEY`, `GATEWAY_API_KEYS`, `GATEWAY_API_BUDGETS`, `GROQ_API_KEY`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY` from the shell. Set `GATEWAY_EXTRAS=semantic,otel` before building if you enable local semantic embeddings or tracing in Docker. Grafana is at `http://localhost:3000` (demo login `admin` / `admin`); Prometheus is at `http://localhost:9090`. Change the Grafana password before exposing it. The sample compose setup is for local demonstration; production deployment still needs secret injection, TLS/reverse proxy, persistent database handling, and public endpoint abuse controls. For an Ollama host, use `host.docker.internal` instead of `localhost` in the provider base URL when the gateway runs in Docker Desktop.

To test the actual HTTP provider adapter against a separate configurable upstream, run the opt-in mock service with the gateway:

```powershell
$env:GATEWAY_CONFIG_FILE = "./config.mock-upstream.example.yaml"
$env:MOCK_PROVIDER_LATENCY_MS = "25"
$env:MOCK_PROVIDER_FAILURE_RATE = "0.1"
docker compose --profile testing up --build
```

The mock exposes `/v1/chat/completions` on port 8001. Configure latency, random HTTP failure rate/status, completion token count, and failure after a chosen number of streamed chunks with the `MOCK_PROVIDER_*` environment variables. Use `MOCK_PROVIDER_FAILURE_RATE=1` and status `429` or `503` to exercise retry and fallback; set `MOCK_PROVIDER_STREAM_FAILURE_AFTER_CHUNKS` to exercise an upstream stream failure. The default profile keeps this test service disabled.

For semantic cache scaling, `config.qdrant.example.yaml` uses a Qdrant vector collection while SQLite retains exact keys and request accounting. Start both services with:

```powershell
$env:GATEWAY_CONFIG_FILE = "./config.qdrant.example.yaml"
$env:GATEWAY_EXTRAS = "semantic,qdrant"
docker compose -f docker-compose.yml -f docker-compose.qdrant.yml up --build
```

Set `semantic_verifier_enabled: true` in that config to run the optional local cross-encoder on semantic matches close to the threshold. It uses the semantic dependency and downloads its model on first use.

## Five-week plan (about 1–2 hours/day)

Keep the research output in scope alongside the gateway. Suggested order:

1. **Foundation and protocol:** the current baseline supports chat completions, generic OpenAI-compatible provider adapters, true upstream SSE for compatible providers, configurable internal and standalone HTTP mock providers, retry/fallback, circuit breaker, per-key process-local rate limits, body-size limits, health, and usage records. A timeout-fallback integration test and persistent 429 failure test are included. Remaining: execute them in a working asyncio environment and harden provider-specific compatibility against live accounts.
2. **Caching:** exact cache and optional local SentenceTransformer semantic scan are implemented, with optional Qdrant and a local cross-encoder verifier. Policy covers low-temperature requests, model family, full exact prompt context, preceding-turn and generation-setting semantic scope, TTL, bypass, PII patterns, and tool-call exclusion. Number/negation conflicts are rejected. Remaining: build the reviewed synthetic/hard-negative workload and publish measured threshold results.
3. **Routing research:** rules routing and an optional trainable TF-IDF/logistic classifier are implemented. Remaining: train on reviewed labels, manually label about 100 samples, measure judge-human agreement, and test generalization on a separate dataset.
4. **Measurement and operations:** SQLite accounting, persistent per-key daily budget reservations, Prometheus exposition, Grafana dashboard, Locust client and CSV summary tool, cache/router analysis scripts, confidence intervals, router decision timing, and optional OpenTelemetry router/cache/provider/budget/usage spans are included. Remaining: run and publish experiments and compare direct-strong vs cache-only vs cache+router on identical workloads.
5. **Hardening and communication:** config validation, key-scoped rate limiting and persistent daily budget admission, request limits, log redaction, graceful shutdown, CI and integration coverage; deploy a rate-limited demo or record one; publish benchmark report, failure analysis, README, and two-minute demo. Prompt compression, online learning, and hedged requests remain optional follow-on research.

## Evaluation design

- Start with a named workload (support queries, MT-Bench/Alpaca-style prompts, or RouterBench). For cache experiments, make about 500 seed queries, generate 2–3 paraphrases per seed, and sample a Zipf-like request distribution. Clearly label generated traffic as synthetic.
- For every cache threshold report hit rate, wrong-hit rate (the cached answer's labeled cluster does not fit the new query; validate a sample with an independent judge), latency saved, and confidence intervals or repeated runs. Report hard-negative false hits separately. Choose the operating point from the measured risk curve.
- For routing, report judged quality, cost, and decision overhead; plot a cost-quality Pareto frontier and headline retained quality at a fraction of always-strong cost. Report judge-human agreement and cross-dataset generalization.
- Benchmark three paths on identical prompts: direct strong model, gateway with cache only, gateway with cache and router. Separate mock-only gateway overhead from real end-to-end provider latency.
- Don't claim production savings based only on synthetic traffic. Record dataset, model identifiers, dated prices, judge, thresholds, run count, and confidence intervals.

Evaluation commands (install `uv sync --extra dev --extra semantic --extra analysis` and configure separate `cheap`, `strong`, and `judge` roles first):

```powershell
uv run python -m eval.generate_cache_workload eval/datasets/seeds.jsonl --hard-negatives eval/datasets/hard_negatives.jsonl
uv run python -m eval.label_model_pairs eval/datasets/prompts.jsonl
uv run python -m eval.ab_benchmark eval/datasets/prompts.jsonl
uv run python -m eval.summarize_ab eval/results/ab_benchmark.jsonl
uv run python -m eval.router_pareto eval/results/model_pairs.jsonl
uv run python -m eval.judge_agreement eval/results/human_review.jsonl
uv run python -m eval.cache_sweep eval/datasets/cache_workload.jsonl
locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --csv eval/results/mock-load
uv run python -m eval.summarize_loadtest eval/results/mock-load
```

The synthetic workload generator requires at least 500 seeds and generates three paraphrases per seed using the configured paraphraser (or strong) provider, then samples a Zipf-like request stream. The model-pair runner calls the cheap and strong models and position-swaps the separate judge comparison. `ab_benchmark.py` compares direct-strong, gateway-forced-strong with cache, and gateway-auto with cache; run it against a fresh gateway database for a cold-start comparison, then repeat with repeated traffic for warm-cache behavior. The cache sweep uses embedding similarity plus cluster labels and bootstrapped confidence intervals. These scripts produce analysis inputs; paraphrases need manual review, and they do not replace validation on real workloads.

Train a router from labeled model pairs (install `uv sync --extra router`):

```powershell
uv run python -m eval.train_router eval/results/model_pairs.jsonl --test-dataset eval/datasets/held_out_pairs.jsonl
```

Set `router.mode: learned` and `router.learned_model_path: eval/results/learned_router.joblib` in the gateway config to enable it. The classifier predicts whether the cheap response is within the configured quality tolerance. Keep the separate-dataset metrics with the model; in-dataset accuracy does not establish generalization.

## Prior art to read and cite

- [RouteLLM (LMSYS)](https://github.com/lm-sys/RouteLLM)
- [GPTCache](https://github.com/zilliztech/GPTCache)
- [RouterBench](https://github.com/withmartian/routerbench)
- [LiteLLM Proxy](https://docs.litellm.ai/docs/proxy/quick_start)

Provider compatibility references: [Groq's OpenAI-compatible API](https://console.groq.com/docs/openai), [Gemini's OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai), [OpenRouter API](https://openrouter.ai/docs/quickstart), and [Ollama OpenAI compatibility](https://docs.ollama.com/openai). Check each provider's current model list, feature compatibility, rate limits, retention terms, and pricing before enabling it. For example, Groq documents some unsupported Chat Completions fields; an adapter accepting a field does not mean every upstream supports it. Gemini's current pricing is listed on [Google's pricing page](https://ai.google.dev/gemini-api/docs/pricing/).

Compare against these in the write-up: compatibility and provider coverage, cache correctness, routing quality/cost, latency overhead, operational requirements, and the project's measured limitations. Verify current API pricing/free-tier quotas at experiment time because they change.

## Current implementation boundaries

- The gateway supports mock and generic OpenAI-compatible adapters; provider-specific behavior and model capabilities still need live credentialed checks. Incoming model IDs map to configured providers; `auto` invokes configured rules or the trained classifier.
- A failure after the first SSE chunk cannot be transparently retried without risking duplicate output. The gateway emits an SSE error and marks the request failed; clients should handle stream errors.
- The circuit breaker is process-local and permits concurrent half-open probes; use a shared state store and single probe if operating multiple workers.
- SQLite full-scan semantic search remains the default. Optional Qdrant vector search and a local cross-encoder verifier are implemented, but need load and correctness measurements at scale.
- Rate limiting is in-memory with configurable per-key limits; it resets on process restart and is not shared between workers. Persistent daily budget reservations use hashed tenant IDs and SQLite, but are single-database/process admission controls. They use configured prices and bounded output tokens, so provider price discrepancies may cause a one-request overrun.
- The router can use rules or an optional TF-IDF/logistic classifier trained from labeled examples. A trained model, cross-dataset quality result, and judge-human agreement are not included because the labeled prompt sets do not exist yet.
- Usage and terminal provider failures are recorded; cache hits have zero provider cost. Router/cache/provider/budget/usage spans are available when OTLP tracing is enabled; provider token reconciliation, distributed metrics, and cancellation accounting remain incomplete.
- No measured quality, cache savings, or load-test figures exist yet. Producing the threshold and Pareto charts, three-way A/B table, judge-human validation, failure analysis, and load report requires workload/human labels and live provider access. The real-provider example rates are checked and dated but will change; recheck them and the provider's account tier before cost studies.
- No VM deployment, public demo endpoint, dashboard screenshots, blog post, or recorded demo has been produced. Those require a target account/host and user review before publication.

## Next milestone

Install dependencies and run automated checks, configure live provider credentials and models, execute integration/load/evaluation runs, and publish only measured results. Keep an experiment log under `eval/` with raw runs and environment metadata before publishing any headline number.
