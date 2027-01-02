# Configuration

## Overview

The project supports two configuration approaches:
- **`app/settings.py`**: Modern, type-safe configuration via `pydantic-settings` (recommended)
- **`config.py`**: Legacy flat configuration (backward compatible)

Both load from `.env` files and environment variables.

## Environment Variables

### Required

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key |

### Google Cloud (Optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `GCP_PROJECT_ID` | - | Google Cloud project ID |
| `GCP_SA_CREDENTIALS_PATH` | `_conf/ibola_agent_sa.json` | Service account key path |
| `GCHAT_WEBHOOK_URL` | - | Google Chat webhook for alerts |
| `REDIRECT_LOG_SHEET_ID` | - | Google Sheets ID for redirect logging |
| `GOOGLE_OAUTH_CREDENTIALS_PATH` | - | OAuth credentials path |

### Server

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `ALLOWED_ORIGIN_REGEX` | `https://(.+\.)?bolablg\.com` | CORS origin regex |

### Conversation history

History uses `REDIS_URL` when configured, otherwise Firestore when `FIRESTORE_HISTORY_ENABLED=true`, otherwise process memory. The retired session cache and its TTL are not part of history storage. Redirect handling follows the graph's fixed progression.

### LLM Settings

The routing score threshold is fixed at 60 in the graph. The older routing/grading/rewrite temperature fields are not runtime overrides; model-specific provider parameters are selected in `app/graph/nodes.py`.

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL_NAME` | `gemini-3.5-flash-lite` | Answer model name |
| `LLM_GENERATION_TEMPERATURE` | `0.7` | Temperature for answer generation |
| `LLM_MAX_RETRIEVAL_ATTEMPTS` | `2` | Max query rewrite + re-retrieve cycles |

### Search Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `SEARCH_USE_HYBRID` | `true` | Enable BM25 alongside vector search |
| `SEARCH_USE_RERANKER` | `true` | Allow cross-encoder reranking in the search pipeline |
| `SEARCH_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker model (multilingual) |
| `ENABLE_CROSS_ENCODER_RERANKER` | `false` | Load the cross-encoder at startup (off by default: adds startup latency) |
| `SEARCH_RRF_RANK_CONSTANT` | `60` | RRF fusion constant |
| `SEARCH_VECTOR_TOP_K` | `8` | Results to return |

### Tracing (Langfuse)

| Variable | Default | Description |
|----------|---------|-------------|
| `LANGFUSE_ENABLED` | `false` | Enable Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | - | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | - | Langfuse secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse server URL (also accepts the `LANGFUSE_BASE_URL` alias) |

### Cache

| Variable | Default | Description |
|----------|---------|-------------|
| `CACHE_RESPONSE_TTL` | `1800` | Response cache TTL in seconds |
| `CACHE_LANGUAGE_TTL` | `7200` | Localized welcome cache TTL in seconds |

## Configuration Hierarchy

```
pydantic-settings (app/settings.py)
  └── reads from: environment variables → .env file → defaults
  └── sub-settings: LLMSettings, SearchSettings, CacheSettings, TracingSettings

legacy config (config.py)
  └── reads from: .env file → os.getenv() → hardcoded defaults
```

## Files

| File | Purpose |
|------|---------|
| `app/settings.py` | `AppSettings` (pydantic-settings) with nested sub-settings |
| `config.py` | Shared flat config used by the graph, services, and ingestion tools |
| `.env` | Environment variables (never committed) |
| `sample.env` | Template for `.env` |
