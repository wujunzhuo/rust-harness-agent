# Client Integration

You are an agent mounting the harness-agent engine or calling its turn endpoints. Read [Conventions](conventions.md) and [AG-UI streaming](ag-ui-streaming.md) first.

## Public library routes

`turn::http::router(TurnHttpState { ctx })` exposes:

- `POST /v1/turn`: Bearer JWT + `RunAgentInput`; returns `text/event-stream`.
- `POST /v1/turn/cancel`: cancels the in-flight turn for `X-Session-Id`; 204.
- `POST /v1/turn/close`: releases process-local session state; retains stored history; 204.

The library router does not add CORS or health routes. Host services add their own.

## Session resolution

For `POST /v1/turn`:

1. Non-empty `threadId` in `RunAgentInput` wins.
2. Otherwise non-empty `X-Session-Id` header wins.
3. Otherwise the registry creates a new UUIDv7 session.

The chosen id is echoed in `RUN_STARTED.threadId` and the `X-Session-Id` response header. Client-supplied ids are claimed for the authenticated `subject`; a session owned or in use elsewhere returns 409. Do not switch ids to bypass ownership.

## Request body contract

- Body is a strict AG-UI `RunAgentInput`; malformed JSON returns 400 `invalid_request`.
- Only the last user message is used to form the prompt. Prior history is loaded from the configured `SessionStore`; do not send the transcript in the body.
- Text and image parts are supported; empty prompt with no image returns 400 `empty_prompt`.
- An unknown agent resolved from the token returns 401 `unknown_agent`.

## Host responsibilities

To mount the router, provide:

- a `TokenVerifier` matching the credentials you issue;
- an `AgentProfileResolver` whose profile supplies LLM endpoint, model, system prompt, credential, and persistence flag;
- a `SessionStore` (SQLite, Memory, HTTP, or custom);
- optional `ToolFactory`, `EndpointResolver`, model limits, tool metadata, and session-close hook.

The engine is a library; it does not issue tokens, store profiles, or define an HTTP origin. Those are host concerns.

## Demo routes are not production contracts

`examples/web-demo` adds `/health`, the page/static assets, `POST /api/login`, `POST /api/profile`, `GET`/`POST /api/mcp`, and `GET /api/agent`. Its config comes from `config.yaml`; demo MCP endpoint definitions are in-memory and expire with session TTL. Do not copy demo HS256 tokens, permissive CORS, or in-memory profile behavior into a production host.

## Verify before success

- `RUN_STARTED` arrives with the expected session id.
- `X-Session-Id` response header matches `RUN_STARTED.threadId`.
- A terminal event arrives; `exit` is not inferred from connection close.
- `cancel` / `close` return 204 when used.
- A 404 means unknown session, not necessarily deleted; a 409 means stop and ask, not retry the same turn.

## Stop conditions

Stop when the token/agent/session cannot be resolved, a 409 indicates another owner or active turn, the profile is unavailable, or the stream fails to produce a terminal event. Do not guess a session id or send credentials in request bodies.
