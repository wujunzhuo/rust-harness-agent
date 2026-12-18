# harness-agent

A server-side agent engine in Rust. HTTP + SSE carries AG-UI 1.0; session history is kept in an append-only DSH event log.

## Design

- Namespaces: `agent` → `subject` → `session`. Tokens are verified with a configured key; `AuthContext` is passed to `AgentProfileResolver` and the tool factory on every turn.
- `AgentProfile` holds an LLM endpoint, model, system prompt, credential, session persistence flag and optional per-agent context overrides. `AgentProfileResolver` is the lookup interface.
- Store implementations: SQLite, Memory and HTTP.
- Context and output limits come from `ModelLimits`; the default is `(128K, 4K)`. Per-agent overrides can be supplied through `AgentProfile.context_config_json`.
- LLM protocols implement the `llm::LlmClient` trait, with protocol-neutral deltas. OpenAI-compatible chat completions lives in `llm::chat`; token counting lives in `llm::token`. New protocols (e.g. Anthropic Messages) can be added beside `chat`.
- Tool sets are built per turn by `ToolFactory`; command execution is provided by `ExecutionBackend`. There are no built-in tools. The `mcp` module exposes remote MCP servers (streamable HTTP) as local tools through `rmcp`, with an `EndpointResolver` selecting the servers for each agent.
- All error types live in the `error` module (`AgentError`, `AuthError`, `ConfigError`, `ProfileError`, `SessionError`, `StoreError`, `ToolError`, `ExecutionError`, `McpError`); HTTP error responses are in `error::http`.

## Endpoints

- `POST /v1/turn`: Bearer JWT plus an AG-UI `RunAgentInput`; returns a `text/event-stream` of AG-UI events (`RUN_STARTED`, `TEXT_MESSAGE_*`, `REASONING_*`, `TOOL_CALL_*`, `RUN_FINISHED` / `RUN_ERROR`). `threadId` is the session id; an empty one creates a session and is echoed in `RUN_STARTED` (the `X-Session-Id` header is accepted when `threadId` is absent).
- `POST /v1/turn/cancel`: cancels the in-flight turn for the session in `X-Session-Id`.
- `POST /v1/turn/close`: releases process-local session state. Stored history is kept.
- `GET /health`: health check.
- With the `demo` feature, `server::serve` also mounts `GET /api/agent` (Bearer JWT auth). The `web-demo` binary adds the page plus `POST /api/login`, `POST /api/profile` and `GET`/`POST /api/mcp`.

## Storage

Stored events have the shape `{seq, time, type, data}` with `type` values `user/message`, `assistant/message`, `tool/call`, `tool/result`, `system/message` and `compaction/checkpoint`. Appends use a version check; reads start after the latest checkpoint. AG-UI events are a projection of live turn events, not a second storage format.

## Library use

1. Implement `AgentProfileResolver` and `TokenVerifier`.
2. Pick a `SessionStore` (SQLite, Memory, HTTP or a custom implementation).
3. Build a `ServerCtx` with `with_stores`, then add `with_tool_factory`, `with_execution`, `with_model_limits`, `with_tool_metadata` or `with_session_close_hook` as needed.
4. Call `server::serve(ctx, bind_addr)`, or mount `server::build_router(ctx)` together with `turn_http::router(TurnHttpState { ctx })` in your own router (the web demo adds its routes this way).

## Demo

```bash
cp config.example.yaml config.yaml
cargo run --bin web-demo
```

Sign in with any OpenAI-compatible endpoint and API key. Every user starts with no tools; use **MCP servers** in the page header to add one or more streamable HTTP MCP endpoints and bearer tokens. They become available on the next turn. MCP endpoint definitions are kept in process memory for the demo and expire with the session TTL.
