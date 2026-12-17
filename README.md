# harness-agent

A server-side agent engine in Rust. HTTP + SSE carries AG-UI 1.0; session history is kept in an append-only DSH event log.

## Design

- Namespaces: `agent` → `subject` → `session`. Tokens are verified with a configured key; `AuthContext` is passed to `AgentProfileResolver` and the tool factory.
- `AgentProfile` holds an LLM endpoint, model, system prompt, credential and session persistence flag. `AgentProfileResolver` is the lookup interface.
- Store implementations: SQLite, Memory and HTTP.
- Context and output limits come from `ModelLimits`; the default is `(128K, 4K)`.
- Tool sets are built by `ToolFactory`; command execution is provided by `ExecutionBackend`. The built-in `bash` tool is compiled only with the `demo` feature.
- The `mcp` module wraps MCP services as local tools using `rmcp`.

## Endpoints

- `POST /v1/turn`: Bearer JWT plus an AG-UI `RunAgentInput`; returns an `text/event-stream` of AG-UI events (`RUN_STARTED`, `TEXT_MESSAGE_*`, `REASONING_*`, `TOOL_CALL_*`, `RUN_FINISHED` / `RUN_ERROR`). `threadId` is the session id; an empty one creates a session and is echoed in `RUN_STARTED`.
- `POST /v1/turn/close`: releases process-local session state. Stored history is kept.
- `GET /health`: health check.
- `POST /api/access_token` and `GET /api/agent`: demo REST routes with Bearer JWT auth.

## Storage

Stored events have the shape `{seq, time, type, data}` with `type` values `user/message`, `assistant/message`, `tool/call`, `tool/result`, `system/message` and `compaction/checkpoint`. Appends use a version check; reads start after the latest checkpoint. AG-UI events are a projection of live turn events, not a second storage format.

## Library use

1. Implement `AgentProfileResolver` and `TokenVerifier`.
2. Pick a `SessionStore` (SQLite, Memory, HTTP or a custom implementation).
3. Build a `ServerCtx` with `with_stores`, then add `with_tool_factory`, `with_execution`, `with_model_limits`, `with_tool_metadata` or `with_session_close_hook` as needed.
4. Call `server::serve(ctx, bind_addr)`, or use `server::build_router(ctx)` to merge routes into another router.

## Demo

```bash
cp config.example.yaml config.yaml
cargo run --bin web-demo -- --agent-key <key> --db-path <path>
```
