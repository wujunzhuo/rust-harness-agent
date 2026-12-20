# harness-agent

A server-side agent engine in Rust. HTTP + SSE carries AG-UI 1.0; session history is kept in an append-only DSH event log. The crate is a pure library; the standalone web demo lives in `examples/web-demo`.

## Design

- Namespaces: `agent` → `subject` → `session`. Tokens are verified with a configured key; `AuthContext` is passed to `AgentProfileResolver` and the tool factory on every turn.
- `AgentProfile` holds an LLM endpoint, model, system prompt, credential, session persistence flag and optional per-agent context overrides. `AgentProfileResolver` is the lookup interface.
- Store implementations: SQLite, Memory and HTTP.
- `ServerPolicy` holds process-wide `RuntimeLimits` (timeouts, tool loop/concurrency caps) and `ContextDefaults` (compression/summary policy). Per-agent context overrides come from `AgentProfile.context_config_json` and resolve into `ContextPolicy`; model window/output defaults come from `ModelLimits` (default `128K / 4K`).
- LLM protocols implement the `llm::LlmClient` trait, with protocol-neutral deltas. OpenAI-compatible chat completions lives in `llm::chat`; token counting lives in `llm::token`. New protocols (e.g. Anthropic Messages) can be added beside `chat`.
- Tool sets are built per turn by `ToolFactory`; there are no built-in tools. The `tool::mcp` module exposes remote MCP servers (streamable HTTP) as local tools through `rmcp`, with an `EndpointResolver` selecting the servers for each agent. The MCP client negotiates `2026-07-28` via `server/discover` and automatically falls back to legacy `initialize`; `McpEndpoint.context` can optionally fetch a text MCP resource (or a no-argument discovery tool) and append the capped context to the turn's system prompt.
- Observability: each `run_turn` runs inside a `turn` tracing span carrying `agent_id`, `subject_id`, `session_id` and the 1-based `turn_id` stored on its messages; every tool call runs in a child `tool_call{tool, call_id}` span. OpenAI-compatible upstream LLM requests send `X-Session-Id` and `X-Turn-Id` headers (including context-summary calls), and MCP `tools/call` forwards reserved `_meta.session_id`, `_meta.turn_id` and `_meta.subject_id`, so LLM gateways and downstream sandbox/tool services can record the same correlation ids.
- All library error types live in the `error` module (`AgentError`, `AuthError`, `ProfileError`, `SessionError`, `SessionCloseError`, `StoreError`, `ToolError`, `McpError`, `EndpointValidationError`); HTTP error responses are in `error::http`.

## Endpoints

- `POST /v1/turn`: Bearer JWT plus an AG-UI `RunAgentInput`; returns a `text/event-stream` of AG-UI events (`RUN_STARTED`, `TEXT_MESSAGE_*`, `REASONING_*`, `TOOL_CALL_*`, `RUN_FINISHED` / `RUN_ERROR`). `threadId` is the session id; `X-Session-Id` is used when `threadId` is absent or empty, and a new session is created and echoed in `RUN_STARTED` only when both are absent or empty.
- `POST /v1/turn/cancel`: cancels the in-flight turn for the session in `X-Session-Id`.
- `POST /v1/turn/close`: releases process-local session state. Stored history is kept.
- The `web-demo` example adds `GET /health`, the page plus `GET /api/agent`, `POST /api/login`, `POST /api/profile` and `GET`/`POST /api/mcp`.

## Storage

Stored events have the shape `{seq, time, type, data}` with `type` values `user/message`, `assistant/message`, `tool/result`, `system/message` and `compaction/checkpoint`; `tool/call` is accepted for DSH log compatibility, while the engine stores tool calls on assistant messages. `token/counts` is emitted once per turn with the last call's prompt size and the turn's summed output tokens (marked as estimated when usage was missing); it is metadata only, never part of the transcript, and is for context maintenance/display rather than billing reconciliation. New events are always appended with a new monotonic `seq`; existing events are never rewritten. Appends use a version check; reads start after the latest checkpoint. AG-UI events are a projection of live turn events, not a second storage format.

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
