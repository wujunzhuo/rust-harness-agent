# harness-agent Conventions

You are an agent using the harness-agent guides. Read this once before acting. Role guides add details but do not override these rules unless stated explicitly.

## Commands and source of truth

These guides define endpoints, request/response semantics, and safety rules. Generate commands from the API and type definitions; do not treat this document as a script library. Secrets belong in environment variables, credentials stores, or the host's backend — never in command arguments, prompts, logs, or final responses.

## Terminology

| Term | Meaning |
|---|---|
| `agent_id` | host-defined id resolved from the Bearer token |
| `subject` | JWT `sub`; the user namespace under an agent |
| session id / `threadId` | AG-UI session id; `X-Session-Id` is the header form |
| `turn_id` | 1-based turn counter stored on messages and propagated to tools/LLM |
| `runId` | AG-UI client-generated run id; server echoes it, does not derive identity from it |
| MCP `_meta.session_id` | correlation id forwarded to downstream MCP tools, not a separate user identity |
| store `session` query | parameter of the external session-store HTTP protocol, not a turn endpoint header |
| `RunAgentInput.messages` | the current turn input; history is **not** rebuilt from this array |

When a guide says session id without a qualifier, it means `threadId` / `X-Session-Id`. Never use a session id as a user identity.

## Identity and trust boundaries

- Turn endpoints require `Authorization: Bearer <JWT>`; failures are HTTP 401 with `{"error":"missing_access_token"}` or `invalid_access_token`.
- Token verification is supplied by the host's `TokenVerifier`; the engine does not hardcode an issuer or audience.
- Demo tokens are HS256 from `config.yaml`; they are for the demo only. Production hosts should supply an asymmetric verifier and not copy demo token practices.
- `AuthContext` carries `subject`, `agent_id`, and optional model/base-url claims from the token. Built-in profile loading uses the resolved profile, not arbitrary token claims, to choose model/tool configuration.
- Do not send API keys or LLM credentials in request bodies; keep them in the host's profile/credential store.

## Errors and verification

HTTP errors use `{"error": <stable_reason>}`. Internal error text is logged server-side and never returned.

| HTTP | Reason | Meaning |
|---|---|---|
| 401 | `missing_access_token`, `invalid_access_token`, `unknown_agent` | missing/invalid credential or unresolved agent |
| 400 | `invalid_request`, `empty_prompt`, `missing_session_id` | malformed body, no text/image content, missing id for cancel/close |
| 404 | `session_not_found` | session does not exist; do not infer deleted versus never-created |
| 409 | `turn_in_progress`, `session_in_use` | another turn or owner holds the session; do not retry the same turn blindly |
| 500 | `agent_profile_error`, `storage_error`, `tools_error`, `internal_error` | server-side failure; retry only with host guidance |

SSE `RUN_ERROR` carries human-readable display text, **not** the stable `AgentError::reason()` code. Do not classify failures from the stream text alone. `RUN_FINISHED` does not distinguish normal completion, cancellation, or max-turn exhaustion.

Verify before reporting success:

- first stream event is `RUN_STARTED`;
- `RUN_STARTED.threadId` equals the `X-Session-Id` response header;
- a terminal `RUN_FINISHED` or `RUN_ERROR` arrives;
- `usage` on `RUN_FINISHED` is display-only and not a billing source;
- cancel/close return 204 when expected.

Final responses include non-secret ids and outcomes only.

## Stop conditions

Stop and ask when:

- the credential, agent, or session id is ambiguous;
- a 401 indicates a credential mismatch — do not try a different credential type blindly;
- a 409 indicates the session is busy or owned elsewhere — do not steal or retry the same turn;
- `RUN_ERROR` repeats without a stable reason;
- context compression repeatedly ends in `context_overflow`;
- a demo route would be treated as a production contract.

## Security boundaries

- Private keys, JWTs, LLM keys, and MCP bearer tokens stay in the host/backend and Authorization headers.
- `X-Session-Id` is a routing id, not an authentication token.
- The library router applies no CORS; the host must add its own policy. The demo uses permissive CORS for local development only.
- The engine appends to an event log; it does not rewrite history. AG-UI events are a projection of live turn events, not a second storage format.
