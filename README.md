# harness-agent

A server-side agent engine in Rust. HTTP + SSE carries AG-UI 1.0; session history is kept in an append-only DSH-style event log (envelope-compatible subset; the payload is an engine projection, not full DSH `ContentBlock`/`TokenUsage`). The crate is a pure library; the standalone web demo lives in `examples/web-demo`.

## Design

- Namespaces: `agent` → `subject` → `session`. Tokens are verified with a configured key; `AuthContext` is passed to `AgentProfileResolver` and the tool factory on every turn.
- `AgentProfile` holds an LLM endpoint, model, system prompt, credential, session persistence flag and optional per-agent context overrides. `AgentProfileResolver` is the lookup interface.
- Store implementations: SQLite, Memory and HTTP.
- `ServerPolicy` holds process-wide `RuntimeLimits` (timeouts, tool loop/concurrency caps) and `ContextDefaults` (compression/summary policy). Per-agent context overrides come from `AgentProfile.context_config_json` and resolve into `ContextPolicy`; model window/output defaults come from `ModelLimits` (default `128K / 4K`).
- LLM protocols implement the `llm::LlmClient` trait, with protocol-neutral deltas. OpenAI-compatible chat completions lives in `llm::chat`; token counting lives in `llm::token`. New protocols (e.g. Anthropic Messages) can be added beside `chat`.
- Tool sets are built per turn by `ToolFactory`; there are no built-in tools. The `tool::mcp` module exposes remote MCP servers (streamable HTTP) as local tools through `rmcp`, with an `EndpointResolver` selecting the servers for each agent. The MCP client negotiates `2026-07-28` via `server/discover` and automatically falls back to legacy `initialize`; `McpEndpoint.context` can optionally fetch a text MCP resource (or a no-argument discovery tool) and append the capped context to the turn's system prompt.
- Observability: each `run_turn` runs inside a `turn` tracing span carrying `agent_id`, `subject_id`, `session_id` and the 1-based `turn_id` stored on its messages; every tool call runs in a child `tool_call{tool, call_id}` span. OpenAI-compatible upstream LLM requests send `X-Session-Id` and `X-Turn-Id` headers (including context-summary calls), and MCP `tools/call` forwards reserved `_meta.session_id`, `_meta.turn_id` and `_meta.subject_id`, so LLM gateways and downstream sandbox/tool services can record the same correlation ids.
- All library error types live in the `error` module (`AgentError`, `AuthError`, `ProfileError`, `SessionError`, `SessionCloseError`, `StoreError`, `ToolError`, `McpError`, `EndpointValidationError`); HTTP error responses are in `error::http`.

## Agent integration guides

For agent-readable contracts, terminology, state machines, verification, and stop conditions, read the guides served at `/docs` (templates in [`src/docs.rs`](src/docs.rs)). They cover AG-UI streaming, client integration, deployment/config, and the outbound MCP bridge, and are rendered from the active runtime policy/configuration; this README remains a human design overview.

## Endpoints

- Library router (`turn::http::router`): `POST /v1/turn`, `POST /v1/turn/cancel`, `POST /v1/turn/close`.
- The `web-demo` example adds `GET /health`, the page/static assets, `GET /api/agent`, `POST /api/login`, `POST /api/profile`, and `GET`/`POST /api/mcp`.
- `src/store/http.rs` describes an external session-store callback contract, not routes served by this crate.

See the rendered guides at `/docs` for the full request/response semantics and scope boundaries.

## Storage

Stored events have the shape `{seq, time, type, data, surfaceOp?, ignorable?}` with `type` values `user/message`, `assistant/message`, `tool/result`, `system/message`, `compaction/checkpoint` and `usage`; `tool/call` is accepted for DSH log compatibility, while the engine stores tool calls on assistant messages. Transcript events carry `surfaceOp: "append"`; the two engine extensions (`compaction/checkpoint`, `usage`) are `ignorable: true` and never enter model history. `usage` is emitted once per turn with camelCase token fields (last call's prompt size, the turn's summed output, reasoning split and estimate markers) and is for context maintenance/display rather than billing reconciliation. New events are always appended with a new monotonic `seq`; existing events are never rewritten. Appends use a version check; reads start after the latest checkpoint. AG-UI events are a projection of live turn events, not a second storage format.

## Context compression

Before every LLM call the engine assembles the prompt from the active history (the messages after the newest `compaction/checkpoint`) and applies, in order:

1. **Tool-result elision** — older `tool/result` messages become a short stub in the assembled prompt only; the full results stay in the session store.
2. **Summary** — the oldest turns are summarized into a checkpoint. A failed summary keeps the previous checkpoint, drops the prefix and leaves a visible marker so a later turn retries compression.
3. **Hard trim** — if summary + tail still exceed the budget, the oldest remaining turns are dropped (with a visible marker).

The system prompt and the newest turn are never dropped. If the fixed parts alone exceed the window the turn fails with `context_overflow`.

Pre-flight counting uses one global tiktoken encoding plus `estimation_margin_tokens` (default 8192) to absorb tokenizer differences and provider-injected system prompts/tools. After each turn a `usage` event stores the provider's real usage, or a marked estimate when the provider reported none. The next pre-flight decision takes the last real `prompt_tokens` as its baseline — minus the system prompt, tool specs and summary, plus the locally estimated tokens of messages appended since that call — falling back to a full local estimate when no real count exists. Reasoning tokens are excluded from the baseline: they are billed as output but are not re-sent as history. They come from the provider when it breaks them out, otherwise from the reasoning/reply character ratio.

After compaction the engine deliberately does **not** re-check the assembled size locally: the provider's answer is the authority. A context-length `400` triggers up to `max_compression_retries` retries (default 2) with `compress_at_ratio` and `summary_target_ratio` halved per retry, reusing the existing checkpoint instead of re-summarizing the same prefix. Retries share the turn deadline; other provider errors are not retried. The `usage` on `RUN_FINISHED` is a display-only sum of tokens spent in the turn — it drives no context decision and is not for billing reconciliation.

## Library use

1. Implement `AgentProfileResolver` and `TokenVerifier`.
2. Pick a `SessionStore` (SQLite, Memory, HTTP or a custom implementation).
3. Build a `ServerCtx` with `with_stores` and a `ServerPolicy` (replaceable via `with_policy`), then add `with_tool_factory`, `with_model_limits`, `with_tool_metadata` or `with_session_close_hook` as needed.
4. Mount `turn::http::router(TurnHttpState { ctx })` in your own axum router, together with any additional routes (the web demo adds `/health` and its own routes this way).

## Demo

```bash
cp examples/web-demo/config.example.yaml config.yaml
cargo run --example web-demo
```

Sign in with any OpenAI-compatible endpoint and API key. Every user starts with no tools; use **MCP servers** in the page header to add one or more streamable HTTP MCP endpoints and bearer tokens. They become available on the next turn. MCP endpoint definitions are kept in process memory for the demo and expire with the session TTL.
