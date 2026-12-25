//! Public read-only routes for the agent-facing guides.
//!
//! Guide skeletons and their default sections are Rust string constants in
//! this file. Every route is rendered on request from the active runtime
//! policy/configuration plus optional host overrides, so changing a config
//! value never leaves the served docs stale.
//!
//! Hosts reuse [`GUIDES`] and override only the named slots whose semantics
//! differ locally via [`GuideVars`] / [`router_from_at`], avoiding duplicated
//! guide bodies.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use crate::auth::static_metadata::SUBJECT_METADATA_KEY;
use crate::context::{
    DEFAULT_ESTIMATION_MARGIN_TOKENS, DEFAULT_MAX_COMPRESSION_RETRIES, DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TURNS, DEFAULT_MODEL_WINDOW,
};
use crate::policy::ServerPolicy;

// ---------------------------------------------------------------------------
// Guide skeletons: `{{slot}}` placeholders are filled from active runtime
// values and optional host overrides.
// ---------------------------------------------------------------------------

pub const INDEX: &str = r#"{{index_title}}

{{index_intro}}

## Guides

{{guide_list}}

## Typical flows

{{index_flows}}

## Scope boundary

{{index_scope}}
"#;

pub const CONVENTIONS: &str = r#"{{conventions_title}}

{{conventions_intro}}

## Commands and source of truth

{{commands_note}}

## Terminology

{{terminology}}

## Identity and trust boundaries

{{identity_and_trust}}

## Errors and verification

{{section_errors}}

## Stop conditions

{{section_stop_conditions}}

## Security boundaries

{{section_security_boundaries}}
{{extra_conventions}}"#;

pub const AG_UI_STREAMING: &str = r#"# AG-UI Streaming

You are an agent implementing or debugging an AG-UI 1.0 client for `/v1/turn`. Read [Conventions](conventions.md) first. This document is the single owner of stream semantics; do not duplicate it in other guides.

## Response contract

- Success: HTTP 200, `Content-Type: text/event-stream`.
- Frames use standard `data: <json>\n\n` form via `ag_ui::SseFormatter`.
- A `: ping\n\n` heartbeat is emitted every {{heartbeat_secs}} seconds. Clients must ignore non-`data:` lines; they are not events.
- First event is `RUN_STARTED` carrying the session id (`threadId`) and the client's `runId`.
- A terminal `RUN_FINISHED` or `RUN_ERROR` ends the stream.

## Event mapping

Engine turn events project to AG-UI events as follows:

- `MessageStart` / `Message` / `MessageEnd` → `TEXT_MESSAGE_START` / `TEXT_MESSAGE_CONTENT` / `TEXT_MESSAGE_END`.
- `Thought*` → `REASONING_MESSAGE_START` / `REASONING_MESSAGE_CONTENT` / `REASONING_MESSAGE_END`.
- `ToolCall` → `TOOL_CALL_CHUNK` with id, name, and JSON-string arguments; clients must parse arguments as JSON.
- `ToolResult` → `TOOL_CALL_RESULT` with fixed message id `assistant`.

`RUN_FINISHED` may include `result.model` and `usage: [{model, inputTokens, outputTokens, totalTokens}]`. Usage is a display-only sum for the turn. It is not billing reconciliation data and does not drive context decisions.

{{section_stream_limitations}}

## Image input

AG-UI 1.0 image parts use `{type:"image", source:{type:"url", value, mimeType}}`. Legacy `image_url.url` and bare `url` forms are also accepted. Missing MIME type defaults to `image/png`. Empty text with no image returns `400 empty_prompt`.

## Verification and stop conditions

Verify that:

- non-`data:` heartbeat lines are ignored without breaking the parser;
- `RUN_STARTED.threadId` matches the `X-Session-Id` response header;
- `TOOL_CALL_CHUNK.arguments` parses as JSON;
- a terminal event arrives before reporting success.

Stop when the stream ends without a terminal event, `RUN_ERROR` repeats without progress, or a session conflict suggests another owner is using the same thread. Do not treat `usage` as billing data.
{{extra_ag_ui}}"#;

pub const CLIENT_INTEGRATION: &str = r#"# Client Integration

You are an agent mounting the harness-agent engine or calling its turn endpoints. Read [Conventions](conventions.md) and [AG-UI streaming](ag-ui-streaming.md) first.

## Public library routes

{{section_library_routes}}

## Session resolution

{{section_session_resolution}}

## Request body contract

{{section_request_body}}

## Host responsibilities

{{section_host_responsibilities}}

## Demo routes are not production contracts

{{demo_routes_note}}

## Verify before success

{{section_verify_before_success}}

## Stop conditions

{{section_stop_conditions}}
{{extra_client_integration}}"#;

pub const DEPLOYMENT_CONFIG: &str = r#"# Deployment and Configuration

You are an agent configuring a harness-agent host or demo. Read [Conventions](conventions.md) first. Generate config-file edits from the schema; this document defines semantics and defaults.

## Configuration surface

{{config_section}}

## Library vs demo vs external contracts

{{section_library_demo_external}}

## Timeouts, limits, and budgets

{{section_timeouts}}

## LLM and MCP integration

{{section_llm_mcp}}

## Verify before success

{{section_deployment_verify}}
{{extra_deployment}}"#;

pub const MCP_BRIDGE: &str = r#"# MCP Bridge

You are an agent configuring or debugging the engine's outbound MCP tool bridge. Read [Conventions](conventions.md) and [Client integration](client-integration.md) first. This module does not expose an inbound MCP endpoint; it turns remote MCP servers into tools for a turn.

## Endpoint contract

{{section_endpoint_contract}}

## Protocol and context

{{section_protocol_context}}

## Reserved metadata

{{section_reserved_metadata}}

## External session-store protocol

{{section_external_store}}

## Verify and stop conditions

{{section_mcp_verify}}
{{extra_mcp}}"#;

/// Built-in guides as `(path_suffix, template)` pairs.
/// Served under `/docs` by default; hosts may pass another prefix to
/// [`router_from_at`].
pub const GUIDES: &[(&str, &str)] = &[
    ("", INDEX),
    ("/", INDEX),
    ("/index.md", INDEX),
    ("/conventions.md", CONVENTIONS),
    ("/ag-ui-streaming.md", AG_UI_STREAMING),
    ("/client-integration.md", CLIENT_INTEGRATION),
    ("/deployment-config.md", DEPLOYMENT_CONFIG),
    ("/mcp-bridge.md", MCP_BRIDGE),
];

// ---------------------------------------------------------------------------
// Default slot content. Hosts override only the slots whose semantics differ.
// ---------------------------------------------------------------------------

pub const SECTION_INDEX_TITLE: &str = "# harness-agent Agent Guides";
pub const SECTION_INDEX_INTRO: &str = "You are an agent integrating or operating the `harness-agent` engine. These guides are instructions for agents, not a human manual: reuse context, avoid asking for known values, verify changes, and never expose credentials.\n\nThe top-level [README]({{readme_link}}) remains a human design overview. These docs define contracts, state machines, and stop conditions. Generate commands from the API/type definitions; this guide set is not a script library.\n\nHosts can mount `harness_agent::docs::router()` to serve these guides as `text/markdown` at `/docs`, `/docs/index.md`, and the per-guide paths. The web demo mounts it automatically.";
pub const SECTION_INDEX_GUIDES: &str = r#"- [Conventions](conventions.md) — read first: terminology, identity, errors, verification, stop conditions, security boundaries.
- [AG-UI streaming](ag-ui-streaming.md) — SSE frame rules, event order, event field contract, heartbeat, limitations of `RUN_ERROR` and `usage`.
- [Client integration](client-integration.md) — mount and call `/v1/turn`, `/v1/turn/cancel`, `/v1/turn/close`; host responsibilities.
- [Deployment and configuration](deployment-config.md) — configuration, limits, CORS, model/context defaults, library vs demo vs external routes.
- [MCP bridge](mcp-bridge.md) — outbound MCP tools, context injection, reserved metadata, external session-store contract.
- [Root README]({{readme_link}}) — architecture and library-use overview."#;
pub const SECTION_INDEX_FLOWS: &str = r#"- **You are adding the engine to a service:** read Conventions → Client integration → Deployment → MCP bridge as needed.
- **You are building an AG-UI client:** read Conventions → AG-UI streaming → Client integration.
- **You are debugging a turn:** read Conventions § Errors and verification, then AG-UI streaming for stream semantics.
- **You are configuring a host:** read Deployment and MCP bridge. The web demo is an example, not the production contract."#;
pub const SECTION_INDEX_SCOPE: &str = "The library exposes only `/v1/turn`, `/v1/turn/cancel`, and `/v1/turn/close` through `turn::http::router`. The `web-demo` example adds `/health`, `/`, static assets, and `/api/*`. The HTTP session store protocol in `src/store/http.rs` is a contract that an **external backend** implements for the engine; it is not a route this service serves. Do not mix these three surfaces.";

pub const SECTION_CONVENTIONS_TITLE: &str = "# harness-agent Conventions";
pub const SECTION_CONVENTIONS_INTRO: &str = "You are an agent using the harness-agent guides. Read this once before acting. Role guides add details but do not override these rules unless stated explicitly.";
pub const SECTION_COMMANDS_NOTE: &str = "These guides define endpoints, request/response semantics, and safety rules. Generate commands from the API and type definitions; do not treat this document as a script library. Secrets belong in environment variables, credentials stores, or the host's backend — never in command arguments, prompts, logs, or final responses.";
pub const SECTION_TERMINOLOGY: &str = r#"| Term | Meaning |
|---|---|
| `agent_id` | host-defined id resolved from the Bearer token |
| `subject` | JWT `sub`; the user namespace under an agent |
| session id / `threadId` | AG-UI session id; `X-Session-Id` is the header form |
| `turn_id` | 1-based turn counter stored on messages and propagated to tools/LLM |
| `runId` | AG-UI client-generated run id; server echoes it, does not derive identity from it |
| MCP `_meta.session_id` | correlation id forwarded to downstream MCP tools, not a separate user identity |
| store `session` query | parameter of the external session-store HTTP protocol, not a turn endpoint header |
| `RunAgentInput.messages` | the current turn input; history is **not** rebuilt from this array |

When a guide says session id without a qualifier, it means `threadId` / `X-Session-Id`. Never use a session id as a user identity."#;
pub const SECTION_IDENTITY_AND_TRUST: &str = r#"- Turn endpoints require `Authorization: Bearer <JWT>`; failures are HTTP 401 with `{"error":"missing_access_token"}` or `invalid_access_token`.
- Token verification is supplied by the host's `TokenVerifier`; the engine does not hardcode an issuer or audience.
- Demo tokens are HS256 from `config.yaml`; they are for the demo only. Production hosts should supply an asymmetric verifier and not copy demo token practices.
- A static-token host may read the end-user subject from the fixed trusted metadata key `{{subject_header}}`, never from untrusted request payloads.
- `AuthContext` carries `subject`, `agent_id`, and optional model/base-url claims from the token. Built-in profile loading uses the resolved profile, not arbitrary token claims, to choose model/tool configuration.
- Do not send API keys or LLM credentials in request bodies; keep them in the host's profile/credential store."#;

/// Shared block: error table and verification checklist. Reusable by hosts.
pub const SECTION_ERRORS: &str = r#"HTTP errors use `{"error": <stable_reason>}`. Internal error text is logged server-side and never returned.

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

Final responses include non-secret ids and outcomes only."#;

/// Shared block: stop conditions. Reusable by hosts.
pub const SECTION_STOP_CONDITIONS: &str = r#"Stop and ask when:

- the credential, agent, or session id is ambiguous;
- a 401 indicates a credential mismatch — do not try a different credential type blindly;
- a 409 indicates the session is busy or owned elsewhere — do not steal or retry the same turn;
- `RUN_ERROR` repeats without a stable reason;
- context compression repeatedly ends in `context_overflow`;
- a demo route would be treated as a production contract."#;

/// Shared block: security boundaries. Reusable by hosts.
pub const SECTION_SECURITY_BOUNDARIES: &str = r#"- Private keys, JWTs, LLM keys, and MCP bearer tokens stay in the host/backend and Authorization headers.
- `X-Session-Id` is a routing id, not an authentication token.
- The library router applies no CORS; the host must add its own policy. The demo uses permissive CORS for local development only.
- The engine appends to an event log; it does not rewrite history. AG-UI events are a projection of live turn events, not a second storage format."#;

/// Shared block: AG-UI stream limitations. Reusable by hosts.
pub const SECTION_STREAM_LIMITATIONS: &str = r#"## Important limitations

- `RunAgentInput.messages` supplies only the last user text/image for this turn. Do not expect prior turns to be reconstructed from the request body; history comes from the session store.
- `RUN_ERROR` carries `err.to_string()`, not the stable `AgentError::reason()` code. Do not infer retryability from the message text.
- The engine's `TurnOutcome` (`EndTurn`, `Cancelled`, `MaxTurnRequests`) is not exposed as distinct AG-UI event types. A cancelled or budget-limited turn can still end with `RUN_FINISHED`.
- Cancel is request-scoped: `POST /v1/turn/cancel` triggers cancellation for the session in `X-Session-Id`, but the session slot is retained until the turn task reaches `end_turn`.
- Close releases process-local owner/turn state; it does not delete stored history."#;

pub const SECTION_LIBRARY_ROUTES: &str = r#"`turn::http::router(TurnHttpState { ctx })` exposes:

- `POST /v1/turn`: Bearer JWT + `RunAgentInput`; returns `text/event-stream`.
- `POST /v1/turn/cancel`: cancels the in-flight turn for `X-Session-Id`; 204.
- `POST /v1/turn/close`: releases process-local session state; retains stored history; 204.

The library router does not add CORS or health routes. Host services add their own."#;

pub const SECTION_SESSION_RESOLUTION: &str = r#"For `POST /v1/turn`:

1. Non-empty `threadId` in `RunAgentInput` wins.
2. Otherwise non-empty `X-Session-Id` header wins.
3. Otherwise the registry creates a new UUIDv7 session.

The chosen id is echoed in `RUN_STARTED.threadId` and the `X-Session-Id` response header. Client-supplied ids are claimed for the authenticated `subject`; a session owned or in use elsewhere returns 409. Do not switch ids to bypass ownership."#;

pub const SECTION_REQUEST_BODY: &str = r#"- Body is a strict AG-UI `RunAgentInput`; malformed JSON returns 400 `invalid_request`.
- Only the last user message is used to form the prompt. Prior history is loaded from the configured `SessionStore`; do not send the transcript in the body.
- Text and image parts are supported; empty prompt with no image returns 400 `empty_prompt`.
- An unknown agent resolved from the token returns 401 `unknown_agent`."#;

/// Shared block: host responsibilities. Reusable by hosts.
pub const SECTION_HOST_RESPONSIBILITIES: &str = r#"To mount the router, provide:

- a `TokenVerifier` matching the credentials you issue;
- an `AgentProfileResolver` whose profile supplies LLM endpoint, model, system prompt, credential, and persistence flag;
- a `SessionStore` (SQLite, Memory, HTTP, or custom);
- optional `ToolFactory`, `EndpointResolver`, model limits, tool metadata, and session-close hook.

The engine is a library; it does not issue tokens, store profiles, or define an HTTP origin. Those are host concerns."#;

pub const SECTION_DEMO_ROUTES_NOTE: &str = "`examples/web-demo` adds `/health`, the page/static assets, `POST /api/login`, `POST /api/profile`, `GET`/`POST /api/mcp`, and `GET /api/agent`. Its config comes from `config.yaml`; demo MCP endpoint definitions are in-memory and expire with session TTL. Do not copy demo HS256 tokens, permissive CORS, or in-memory profile behavior into a production host.";

/// Shared block: turn verification checklist. Reusable by hosts.
pub const SECTION_VERIFY_BEFORE_SUCCESS: &str = r#"- `RUN_STARTED` arrives with the expected session id.
- `X-Session-Id` response header matches `RUN_STARTED.threadId`.
- A terminal event arrives; `exit` is not inferred from connection close.
- `cancel` / `close` return 204 when used.
- A 404 means unknown session, not necessarily deleted; a 409 means stop and ask, not retry the same turn."#;

/// Default config section: the web demo's `config.yaml`. Hosts can replace
/// this slot via `GuideVars` / overrides.
pub const SECTION_DEMO_CONFIG: &str = r#"The web demo reads `config.yaml` from the process working directory. It is mandatory and fails fast when missing or malformed. Unknown fields are rejected.

| Field | Default | Semantics |
|---|---|---|
| `bind_addr` | `{{demo_bind_addr}}` | HTTP listen address |
| `db_path` | `{{demo_db_path}}` | configured SQLite store path; the demo uses in-memory store |
| `jwt_secret` | required | HMAC secret for demo access tokens; must be at least 32 bytes |
| `jwt_ttl_secs` | {{demo_jwt_ttl_secs}} | configured token TTL; demo issues tokens with session TTL |
| `session_ttl_secs` | {{demo_session_ttl_secs}} | demo session, in-memory profile, and endpoint TTL |

There are no environment-variable overrides for these fields. `RUST_LOG` is the only observed environment variable (tracing filter)."#;

/// Shared block: route surface distinctions. Reusable by hosts.
pub const SECTION_LIBRARY_DEMO_EXTERNAL: &str = r#"- Library: `/v1/turn`, `/v1/turn/cancel`, `/v1/turn/close`. No CORS, no health, no token issuance.
- Web demo: `/health`, page/static assets, `/api/login`, `/api/profile`, `GET`/`POST /api/mcp`, `GET /api/agent`. Permissive CORS is demo-only.
- External session-store backend: `POST`/`GET`/`DELETE /sessions`, `GET /version`, `POST`/`GET /messages` from `src/store/http.rs`. These are endpoints the host's remote store must implement; they are not served by harness-agent.

Do not treat demo routes as the library contract, or store callbacks as client endpoints."#;

/// Shared block: runtime limits and context budget. Reusable by hosts.
pub const SECTION_TIMEOUTS: &str = r#"Process-wide `ServerPolicy` holds runtime limits (LLM {{llm_timeout_secs}}s, tool {{tool_timeout_secs}}s, turn {{turn_timeout_secs}}s, max {{max_tool_iterations}} tool iterations, max {{max_concurrent_tool_calls}} concurrent tool calls). Model window/output defaults are {{model_window_k}}K / {{max_output_k}}K unless a host supplies `ModelLimits`.

Per-agent `AgentProfile.context_config_json` may override `model_window`, `max_output_tokens`, `safety_margin_tokens`, `token_budget`, `max_turns`, `compress_at_ratio`, `compress_at_tokens`, `summary_target_ratio`, and `summary_max_tokens`. Ranges are clamped; invalid override shapes are rejected by the host's profile API.

Compression order: tool-result elision → checkpoint summary → hard trim; system prompt and newest turn are never dropped. Pre-flight counting adds {{estimation_margin_tokens}} estimation margin tokens before real provider usage is available. A provider context-length 400 triggers up to {{max_compression_retries}} retries with compressed ratios halved. Repeated `context_overflow` is a stop condition, not a reason to keep retrying."#;

/// Shared block: LLM and MCP integration. Reusable by hosts.
pub const SECTION_LLM_MCP: &str = r#"- Upstream LLM: OpenAI-compatible `POST {llm_base_url}/chat/completions`; requests carry `X-Session-Id` and `X-Turn-Id`.
- MCP: outbound only; see [MCP bridge](mcp-bridge.md).
- CORS: the host must decide policy for `/v1/*` when a browser calls it. The demo uses permissive CORS; production hosts should not copy that blindly."#;

/// Shared block: deployment verification. Reusable by hosts.
pub const SECTION_DEPLOYMENT_VERIFY: &str = r#"- service starts with the expected bind address and config file;
- `/health` responds only when the demo/ host explicitly exposes it;
- profiles resolve from the host's configured store;
- a turn reaches a terminal AG-UI event;
- external store endpoints, if used, satisfy the HTTP store protocol.

Stop when the config is missing/invalid, `jwt_secret` is weak, a profile cannot be resolved, or external store callbacks fail."#;

pub const SECTION_ENDPOINT_CONTRACT: &str = r#"`McpEndpoint` fields:

- `url`: streamable HTTP MCP endpoint;
- `token`: raw bearer token, the client adds `Bearer`;
- `headers`: extra validated headers, e.g. a trusted on-behalf-of header for service credentials;
- `context`: optional MCP context source.

`EndpointResolver` is host-supplied and called per agent. The engine does not hardcode server URLs or credentials."#;

pub const SECTION_PROTOCOL_CONTEXT: &str = r#"The MCP client negotiates `2026-07-28` via `server/discover` and falls back to legacy `initialize`. Optional context can be read from an MCP resource (`McpContextSource::Resource`) or a no-argument discovery tool (`McpContextSource::Tool`). Context text is capped and appended to the turn's system prompt; a host must explicitly opt in by setting `McpEndpoint.context`."#;

/// Shared block: reserved metadata. Reusable by hosts.
pub const SECTION_RESERVED_METADATA: &str = r#"On `tools/call`, the bridge injects reserved `_meta` fields:

- `session_id`: current session id;
- `turn_id`: 1-based turn id;
- `subject_id`: authenticated subject.

User-supplied metadata with these keys is overridden; downstream services can trust them as engine-generated correlation fields. Outbound HTTP requests to the LLM also carry `X-Session-Id` and `X-Turn-Id`.

Cancellation propagates to MCP as `notifications/cancelled`."#;

/// Shared block: external session-store callback contract. Reusable by hosts.
pub const SECTION_EXTERNAL_STORE: &str = r#"`src/store/http.rs` defines endpoints an external backend must implement for `HttpSessionStore`: `POST`/`GET`/`DELETE /sessions`, `GET /version`, `POST`/`GET /messages`, authenticated with a short-lived token. `GET /version` may return `checkpoint` and serialized `checkpoint_summary` used to restore compressed history. These are callback contracts, not routes exposed by this engine."#;

pub const SECTION_MCP_VERIFY: &str = r#"Verify that:

- endpoint URLs and headers are valid before connecting;
- the MCP server negotiates modern or legacy protocol successfully;
- optional context source returns text within the cap;
- downstream logs show matching `_meta.session_id`, `_meta.turn_id`, `_meta.subject_id`;
- if using `HttpSessionStore`, the external backend implements the store protocol.

Stop when endpoint validation fails, reserved metadata is being spoofed by caller input, context exceeds limits, or the external store cannot provide version/checkpoint data. Do not expose MCP bearer tokens in logs or responses."#;

/// Named slots exposed to hosts composing custom guides.
pub const SECTIONS: &[(&str, &str)] = &[
    ("index_title", SECTION_INDEX_TITLE),
    ("index_intro", SECTION_INDEX_INTRO),
    ("guide_list", SECTION_INDEX_GUIDES),
    ("index_flows", SECTION_INDEX_FLOWS),
    ("index_scope", SECTION_INDEX_SCOPE),
    ("conventions_title", SECTION_CONVENTIONS_TITLE),
    ("conventions_intro", SECTION_CONVENTIONS_INTRO),
    ("commands_note", SECTION_COMMANDS_NOTE),
    ("terminology", SECTION_TERMINOLOGY),
    ("identity_and_trust", SECTION_IDENTITY_AND_TRUST),
    ("section_errors", SECTION_ERRORS),
    ("section_stop_conditions", SECTION_STOP_CONDITIONS),
    ("section_security_boundaries", SECTION_SECURITY_BOUNDARIES),
    ("section_stream_limitations", SECTION_STREAM_LIMITATIONS),
    ("section_library_routes", SECTION_LIBRARY_ROUTES),
    ("section_session_resolution", SECTION_SESSION_RESOLUTION),
    ("section_request_body", SECTION_REQUEST_BODY),
    (
        "section_host_responsibilities",
        SECTION_HOST_RESPONSIBILITIES,
    ),
    ("demo_routes_note", SECTION_DEMO_ROUTES_NOTE),
    (
        "section_verify_before_success",
        SECTION_VERIFY_BEFORE_SUCCESS,
    ),
    ("config_section", SECTION_DEMO_CONFIG),
    (
        "section_library_demo_external",
        SECTION_LIBRARY_DEMO_EXTERNAL,
    ),
    ("section_timeouts", SECTION_TIMEOUTS),
    ("section_llm_mcp", SECTION_LLM_MCP),
    ("section_deployment_verify", SECTION_DEPLOYMENT_VERIFY),
    ("section_endpoint_contract", SECTION_ENDPOINT_CONTRACT),
    ("section_protocol_context", SECTION_PROTOCOL_CONTEXT),
    ("section_reserved_metadata", SECTION_RESERVED_METADATA),
    ("section_external_store", SECTION_EXTERNAL_STORE),
    ("section_mcp_verify", SECTION_MCP_VERIFY),
];

// ---------------------------------------------------------------------------
// Rendering and routes
// ---------------------------------------------------------------------------

/// Template values keyed by placeholder name. The same type serves as an
/// override map; override values take precedence over policy-derived values.
#[derive(Clone, Debug, Default)]
pub struct GuideVars {
    values: BTreeMap<String, String>,
}

impl GuideVars {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, key: impl Into<String>, value: impl ToString) -> &mut Self {
        self.values.insert(key.into(), value.to_string());
        self
    }

    /// Render a template against the current values and store it under `key`.
    pub fn set_rendered(&mut self, key: impl Into<String>, template: &str) -> &mut Self {
        let rendered = render(template, self, &GuideVars::new());
        self.set(key, rendered)
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.values
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }

    /// Copy all values from `other`, overwriting matching keys.
    pub fn merge(&mut self, other: &GuideVars) {
        for (key, value) in other.iter() {
            self.values.insert(key.to_string(), value.to_string());
        }
    }

    /// Build all non-secret guide values from the active server policy.
    pub fn from_policy(policy: &ServerPolicy) -> Self {
        let mut vars = Self::new();
        vars.set("readme_link", "../README.md");
        vars.set("subject_header", SUBJECT_METADATA_KEY);
        vars.set("heartbeat_secs", "15");
        vars.set("llm_timeout_secs", policy.runtime.llm_timeout.as_secs());
        vars.set("tool_timeout_secs", policy.runtime.tool_timeout.as_secs());
        vars.set("turn_timeout_secs", policy.runtime.turn_timeout.as_secs());
        vars.set("max_tool_iterations", policy.runtime.max_tool_iterations);
        vars.set(
            "max_concurrent_tool_calls",
            policy.runtime.max_concurrent_tool_calls,
        );
        vars.set("model_window_k", DEFAULT_MODEL_WINDOW / 1024);
        vars.set("max_output_k", DEFAULT_MAX_OUTPUT_TOKENS / 1024);
        vars.set("estimation_margin_tokens", DEFAULT_ESTIMATION_MARGIN_TOKENS);
        vars.set("max_compression_retries", DEFAULT_MAX_COMPRESSION_RETRIES);
        vars.set("default_max_turns", DEFAULT_MAX_TURNS);
        vars.set("demo_bind_addr", "127.0.0.1:8080");
        vars.set("demo_db_path", "data/sessions.db");
        vars.set("demo_jwt_ttl_secs", "604800");
        vars.set("demo_session_ttl_secs", "7200");
        vars.set("extra_conventions", "");
        vars.set("extra_ag_ui", "");
        vars.set("extra_client_integration", "");
        vars.set("extra_deployment", "");
        vars.set("extra_mcp", "");

        for &(key, section) in SECTIONS {
            vars.set_rendered(key, section);
        }
        vars
    }
}

/// Substitute `{{key}}` placeholders in a single pass. Overrides win over
/// policy-derived values; unknown keys stay visible so tests catch typos.
pub fn render(template: &str, vars: &GuideVars, overrides: &GuideVars) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            out.push_str("{{");
            out.push_str(after);
            return out;
        };
        let key = after[..end].trim();
        match overrides.get(key).or_else(|| vars.get(key)) {
            Some(value) => out.push_str(value),
            None => {
                out.push_str("{{");
                out.push_str(key);
                out.push_str("}}");
            }
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    out
}

/// Render templates into `(route_path, markdown)` pairs.
pub fn render_guides(
    prefix: &str,
    templates: &[(&'static str, &'static str)],
    vars: &GuideVars,
    overrides: &GuideVars,
) -> Vec<(String, String)> {
    templates
        .iter()
        .map(|(suffix, template)| {
            (
                format!("{prefix}{suffix}"),
                render(template, vars, overrides),
            )
        })
        .collect()
}

#[derive(Clone)]
struct DocsState {
    vars: Arc<GuideVars>,
    overrides: Arc<GuideVars>,
}

/// Routes serving rendered guides as `text/markdown` under `prefix`.
/// Hosts can pass [`GUIDES`] plus their own templates and override only the
/// slots whose semantics differ locally.
pub fn router_from_at(
    prefix: &str,
    templates: &[(&'static str, &'static str)],
    vars: GuideVars,
    overrides: GuideVars,
) -> Router<()> {
    let state = DocsState {
        vars: Arc::new(vars),
        overrides: Arc::new(overrides),
    };
    let mut router = Router::new();
    for &(suffix, template) in templates {
        let path = format!("{prefix}{suffix}");
        router = router.route(
            &path,
            get(move |State(state): State<DocsState>| async move {
                markdown_document(render(template, &state.vars, &state.overrides))
            }),
        );
    }
    router.with_state(state)
}

/// Built-in guide routes under `/docs` rendered from default policy values.
pub fn router() -> Router<()> {
    router_with(
        GuideVars::from_policy(&ServerPolicy::default()),
        GuideVars::new(),
    )
}

/// Built-in guide routes under `/docs` rendered from the active policy/config.
pub fn router_with(vars: GuideVars, overrides: GuideVars) -> Router<()> {
    router_from_at("/docs", GUIDES, vars, overrides)
}

fn markdown_document(content: String) -> Response {
    (
        [(header::CONTENT_TYPE, "text/markdown; charset=utf-8")],
        content,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use tower::ServiceExt;

    use super::*;

    #[test]
    fn all_builtin_guides_render_without_placeholders() {
        let vars = GuideVars::from_policy(&ServerPolicy::default());
        for (path, markdown) in render_guides("/docs", GUIDES, &vars, &GuideVars::new()) {
            assert!(!markdown.contains("{{"), "unresolved placeholder in {path}");
            assert!(markdown.starts_with("# "), "missing title in {path}");
        }
    }

    #[test]
    fn policy_changes_reflect_in_rendered_guides() {
        let mut policy = ServerPolicy::default();
        policy.runtime.llm_timeout = std::time::Duration::from_secs(30);
        let docs = render_guides(
            "/docs",
            GUIDES,
            &GuideVars::from_policy(&policy),
            &GuideVars::new(),
        );
        let deployment = &docs
            .iter()
            .find(|(path, _)| path == "/docs/deployment-config.md")
            .unwrap()
            .1;
        assert!(deployment.contains("LLM 30s"));
    }

    #[test]
    fn overrides_allow_local_section_deltas() {
        let mut vars = GuideVars::from_policy(&ServerPolicy::default());
        vars.set("index_title", "# Local Agent Guides");
        vars.set_rendered("section_stop_conditions", "Local stop rules.");
        let docs = render_guides("/docs", GUIDES, &vars, &GuideVars::new());
        let index = &docs
            .iter()
            .find(|(path, _)| path == "/docs/index.md")
            .unwrap()
            .1;
        assert!(index.starts_with("# Local Agent Guides"));
        let conventions = &docs
            .iter()
            .find(|(path, _)| path == "/docs/conventions.md")
            .unwrap()
            .1;
        assert!(conventions.contains("Local stop rules."));
    }

    #[tokio::test]
    async fn docs_routes_serve_markdown() {
        let router = router();
        for (path, marker) in [
            ("/docs", "# harness-agent Agent Guides"),
            ("/docs/", "# harness-agent Agent Guides"),
            ("/docs/index.md", "# harness-agent Agent Guides"),
            ("/docs/conventions.md", "# harness-agent Conventions"),
            ("/docs/ag-ui-streaming.md", "# AG-UI Streaming"),
            ("/docs/client-integration.md", "# Client Integration"),
            (
                "/docs/deployment-config.md",
                "# Deployment and Configuration",
            ),
            ("/docs/mcp-bridge.md", "# MCP Bridge"),
        ] {
            let response = router
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(
                response.headers()[header::CONTENT_TYPE],
                "text/markdown; charset=utf-8",
                "{path}"
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(body.contains(marker), "{path}");
            assert!(!body.contains("{{"), "{path}");
        }
    }
}
