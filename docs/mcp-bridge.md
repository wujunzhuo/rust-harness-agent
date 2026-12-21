# MCP Bridge

You are an agent configuring or debugging the engine's outbound MCP tool bridge. Read [Conventions](conventions.md) and [Client integration](client-integration.md) first. This module does not expose an inbound MCP endpoint; it turns remote MCP servers into tools for a turn.

## Endpoint contract

`McpEndpoint` fields:

- `url`: streamable HTTP MCP endpoint;
- `token`: raw bearer token, the client adds `Bearer`;
- `headers`: extra validated headers, e.g. a trusted on-behalf-of header for service credentials;
- `context`: optional MCP context source.

`EndpointResolver` is host-supplied and called per agent. The engine does not hardcode server URLs or credentials.

## Protocol and context

The MCP client negotiates `2026-07-28` via `server/discover` and falls back to legacy `initialize`. Optional context can be read from an MCP resource (`McpContextSource::Resource`) or a no-argument discovery tool (`McpContextSource::Tool`). Context text is capped and appended to the turn's system prompt; a host must explicitly opt in by setting `McpEndpoint.context`.

## Reserved metadata

On `tools/call`, the bridge injects reserved `_meta` fields:

- `session_id`: current session id;
- `turn_id`: 1-based turn id;
- `subject_id`: authenticated subject.

User-supplied metadata with these keys is overridden; downstream services can trust them as engine-generated correlation fields. Outbound HTTP requests to the LLM also carry `X-Session-Id` and `X-Turn-Id`.

Cancellation propagates to MCP as `notifications/cancelled`.

## External session-store protocol

`src/store/http.rs` defines endpoints an external backend must implement for `HttpSessionStore`: `POST`/`GET`/`DELETE /sessions`, `GET /version`, `POST`/`GET /messages`, authenticated with a short-lived token. `GET /version` may return `checkpoint` and serialized `checkpoint_summary` used to restore compressed history. These are callback contracts, not routes exposed by this engine.

## Verify and stop conditions

Verify that:

- endpoint URLs and headers are valid before connecting;
- the MCP server negotiates modern or legacy protocol successfully;
- optional context source returns text within the cap;
- downstream logs show matching `_meta.session_id`, `_meta.turn_id`, `_meta.subject_id`;
- if using `HttpSessionStore`, the external backend implements the store protocol.

Stop when endpoint validation fails, reserved metadata is being spoofed by caller input, context exceeds limits, or the external store cannot provide version/checkpoint data. Do not expose MCP bearer tokens in logs or responses.
