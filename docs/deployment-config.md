# Deployment and Configuration

You are an agent configuring a harness-agent host or demo. Read [Conventions](conventions.md) first. Generate config-file edits from the schema; this document defines semantics and defaults.

## Configuration surface

The web demo reads `config.yaml` from the process working directory. It is mandatory and fails fast when missing or malformed. Unknown fields are rejected.

| Field | Default | Semantics |
|---|---|---|
| `bind_addr` | `127.0.0.1:8080` | HTTP listen address |
| `db_path` | `data/sessions.db` | configured SQLite store path; the demo uses in-memory store |
| `jwt_secret` | required | HMAC secret for demo access tokens; must be at least 32 bytes |
| `jwt_ttl_secs` | 604800 | configured token TTL; demo issues tokens with session TTL |
| `session_ttl_secs` | 7200 | demo session, in-memory profile, and endpoint TTL |

There are no environment-variable overrides for these fields. `RUST_LOG` is the only observed environment variable (tracing filter).

## Library vs demo vs external contracts

- Library: `/v1/turn`, `/v1/turn/cancel`, `/v1/turn/close`. No CORS, no health, no token issuance.
- Web demo: `/health`, page/static assets, `/api/login`, `/api/profile`, `GET`/`POST /api/mcp`, `GET /api/agent`. Permissive CORS is demo-only.
- External session-store backend: `POST`/`GET`/`DELETE /sessions`, `GET /version`, `POST`/`GET /messages` from `src/store/http.rs`. These are endpoints the host's remote store must implement; they are not served by harness-agent.

Do not treat demo routes as the library contract, or store callbacks as client endpoints.

## Timeouts, limits, and budgets

Process-wide `ServerPolicy` holds runtime limits (LLM 120s, tool 120s, turn 600s, max 32 tool iterations, max 4 concurrent tool calls). Model window/output defaults are `128K / 4K` unless a host supplies `ModelLimits`.

Per-agent `AgentProfile.context_config_json` may override `model_window`, `max_output_tokens`, `safety_margin_tokens`, `token_budget`, `max_turns`, `compress_at_ratio`, `compress_at_tokens`, `summary_target_ratio`, and `summary_max_tokens`. Ranges are clamped; invalid override shapes are rejected by the host's profile API.

Compression order: tool-result elision → checkpoint summary → hard trim; system prompt and newest turn are never dropped. A provider context-length 400 triggers up to two retries with compressed ratios halved. Repeated `context_overflow` is a stop condition, not a reason to keep retrying.

## LLM and MCP integration

- Upstream LLM: OpenAI-compatible `POST {llm_base_url}/chat/completions`; requests carry `X-Session-Id` and `X-Turn-Id`.
- MCP: outbound only; see [MCP bridge](mcp-bridge.md).
- CORS: the host must decide policy for `/v1/*` when a browser calls it. The demo uses permissive CORS; production hosts should not copy that blindly.

## Verify before success

- service starts with the expected bind address and config file;
- `/health` responds only when the demo/ host explicitly exposes it;
- profiles resolve from the host's configured store;
- a turn reaches a terminal AG-UI event;
- external store endpoints, if used, satisfy the HTTP store protocol.

Stop when the config is missing/invalid, `jwt_secret` is weak, a profile cannot be resolved, or external store callbacks fail.
