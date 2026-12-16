//! Stateless HTTP turn endpoint with DSH-compatible SSE output.
//!
//! Request: `POST /v1/turn` with `X-Harness-Protocol: vivgrid-turn`, a Bearer
//! JWT, optional `X-Session-Id`, and a JSON body `{ prompt, system_prompt?,
//! developer_prompt?, images? }`. Response: `text/event-stream` using the
//! Vivgrid event prefixes (m/c/g/f/r/u/h/p) used by the Vivgrid LLM gateway.
//!
//! Every request is self-contained: it creates a temporary ACP connection,
//! claims the session, runs one turn and closes. No cross-request state is
//! required, which suits serverless deployments. The session belongs to the
//! JWT's `(agent_id, sub)`; a foreign `X-Session-Id` is rejected.
//!
//! Error semantics (JSON `{ "error": reason }`, reasons match the ACP
//! taxonomy in `error.rs`):
//! - `400 invalid_request` / `empty_prompt` / `unsupported_protocol`: bad input
//! - `401 missing_access_token` / `invalid_access_token` / `unknown_agent`
//! - `404 session_not_found`: the id does not exist for this `(agent_id, sub)`
//! - `409 session_in_use` / `turn_in_progress`: concurrent use of a session
//! - `500 agent_profile_error` / `storage_error` / `tools_error`: server-side faults
//!
//! `POST /v1/turn/close` releases a session without deleting its message log:
//! same protocol header, Bearer JWT and `X-Session-Id`. It drops process-local
//! ownership and calls an optional deployment hook (e.g. sandbox cleanup).
//!
//! Once the SSE response has started, a turn failure is reported in-band as
//! `e: { "reason": ... }` followed by `h: error` and `p: finish`. A `: ping`
//! comment is sent periodically to keep proxies and Safari's fetch stream from
//! buffering a quiet turn.

use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::v1::schema::{ContentBlock, SessionUpdate};
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use bytes::Bytes;
use futures::stream::unfold;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;

use crate::agent::{BoundApp, ServerCtx};
use crate::agent_config::load_by_id;
use crate::auth::AuthContext;
use crate::config::ServerLimits;
use crate::context::ImageRef;
use crate::http_error::{agent_error, error, session_error, tools_error};
use crate::model_limits::DefaultModelLimits;
use crate::turn::{TurnNotifier, run_turn};

pub const PROTOCOL_HEADER: &str = "x-harness-protocol";
pub const PROTOCOL_VALUE: &str = "vivgrid-turn";
pub const SESSION_HEADER: &str = "x-session-id";

const PREFIX_MODEL: &str = "m: ";
const PREFIX_CONTENT: &str = "c: ";
const PREFIX_REASONING: &str = "g: ";
const PREFIX_TOOL_CALL: &str = "f: ";
const PREFIX_TOOL_RESULT: &str = "r: ";
const PREFIX_USAGE: &str = "u: ";
const PREFIX_FINISH_REASON: &str = "h: ";
const PREFIX_FINISH: &str = "p: ";
const PREFIX_ERROR: &str = "e: ";
const HEARTBEAT: &[u8] = b": ping\n\n";
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct TurnHttpState {
    pub ctx: ServerCtx,
}

pub fn router(state: TurnHttpState) -> Router {
    Router::new()
        .route("/v1/turn", post(turn))
        .route("/v1/turn/close", post(close))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
struct TurnRequest {
    prompt: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    developer_prompt: Option<String>,
    #[serde(default)]
    images: Vec<ImageRef>,
}

fn line(prefix: &str, payload: &str) -> Bytes {
    Bytes::from(format!("{prefix}{payload}\n\n"))
}

fn line_json(prefix: &str, payload: &Value) -> Bytes {
    line(
        prefix,
        &serde_json::to_string(payload).unwrap_or_else(|_| "{}".into()),
    )
}

/// Map one ACP turn event to a Vivgrid SSE line.
fn event_line(update: SessionUpdate) -> Option<Bytes> {
    match update {
        SessionUpdate::AgentMessageChunk(chunk) => match chunk.content {
            ContentBlock::Text(text) => Some(line(PREFIX_CONTENT, &text.text)),
            _ => None,
        },
        SessionUpdate::AgentThoughtChunk(chunk) => match chunk.content {
            ContentBlock::Text(text) => Some(line(PREFIX_REASONING, &text.text)),
            _ => None,
        },
        SessionUpdate::ToolCall(call) => {
            let value = serde_json::to_value(&call).ok()?;
            let payload = json!({
                "tool_call_id": value.get("toolCallId").cloned().unwrap_or(Value::Null),
                "name": value.get("name").cloned().unwrap_or(Value::Null),
                "arguments": value.get("rawInput").cloned().unwrap_or(Value::Null),
            });
            Some(line_json(PREFIX_TOOL_CALL, &payload))
        }
        SessionUpdate::ToolCallUpdate(update) => {
            let value = serde_json::to_value(&update).ok()?;
            let mut text = String::new();
            if let Some(contents) = value.get("content").and_then(Value::as_array) {
                for item in contents {
                    if let Some(t) = item
                        .get("content")
                        .and_then(|c| c.get("text"))
                        .and_then(Value::as_str)
                    {
                        text.push_str(t);
                    }
                }
            }
            let status = value.get("status").and_then(Value::as_str).unwrap_or("");
            let payload = if status.eq_ignore_ascii_case("failed") {
                json!({
                    "tool_call_id": value.get("toolCallId").cloned().unwrap_or(Value::Null),
                    "error": text,
                })
            } else {
                json!({
                    "tool_call_id": value.get("toolCallId").cloned().unwrap_or(Value::Null),
                    "result": text,
                })
            };
            Some(line_json(PREFIX_TOOL_RESULT, &payload))
        }
        _ => None,
    }
}

fn protocol_ok(headers: &HeaderMap) -> bool {
    headers
        .get(PROTOCOL_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case(PROTOCOL_VALUE))
}

/// Explicitly close a turn session. History is kept; only process-local state
/// and deployment-specific per-session resources are released.
async fn close(State(state): State<TurnHttpState>, headers: HeaderMap) -> Response {
    if !protocol_ok(&headers) {
        return error(StatusCode::BAD_REQUEST, "unsupported_protocol");
    }
    let claims = match bearer(&headers) {
        Some(token) => match state.ctx.verifier.verify(token) {
            Ok(claims) => claims,
            Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
        },
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let session_id = match headers
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|id| !id.is_empty())
    {
        Some(id) => id.to_string(),
        None => return error(StatusCode::BAD_REQUEST, "missing_session_id"),
    };
    if let Err(err) = state
        .ctx
        .sessions
        .release_session(&auth.agent_id, &auth.subject_id, &session_id)
        .await
    {
        return session_error(&err);
    }
    if let Some(hook) = &state.ctx.session_close_hook
        && let Err(err) = hook(
            auth.agent_id.clone(),
            auth.subject_id.clone(),
            session_id.clone(),
        )
        .await
    {
        // Cleanup is best-effort: a failed hook must not make the client think
        // the session is still open. The store TTL is the fallback.
        tracing::error!(err = %err, "session close hook failed");
    }
    StatusCode::NO_CONTENT.into_response()
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .filter(|t| !t.is_empty())
}

async fn turn(State(state): State<TurnHttpState>, headers: HeaderMap, body: Bytes) -> Response {
    if !protocol_ok(&headers) {
        return error(StatusCode::BAD_REQUEST, "unsupported_protocol");
    }
    let body: TurnRequest = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(err) => {
            tracing::warn!(err = %err, "invalid turn request body");
            return error(StatusCode::BAD_REQUEST, "invalid_request");
        }
    };
    if body.prompt.trim().is_empty() {
        return error(StatusCode::BAD_REQUEST, "empty_prompt");
    }

    let claims = match bearer(&headers) {
        Some(token) => match state.ctx.verifier.verify(token) {
            Ok(claims) => claims,
            Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
        },
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let agent_id = auth.agent_id.clone();
    let subject = auth.subject_id.clone();

    let mut loaded = match load_by_id(
        state.ctx.store.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &auth,
    )
    .await
    {
        Ok(Some(agent)) => agent,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "unknown_agent"),
        Err(err) => return agent_error(&err, "turn"),
    };

    // Per-request prompt overrides. Developer text is folded into the system
    // prompt because the engine has a single system role at prompt assembly.
    let override_prompt = match (body.system_prompt, body.developer_prompt) {
        (Some(s), Some(d)) => Some(format!("{s}\n\n[Developer]\n{d}")),
        (Some(s), None) => Some(s),
        (None, Some(d)) => Some(format!("[Developer]\n{d}")),
        (None, None) => None,
    };
    if let Some(prompt) = override_prompt {
        loaded.config.system_prompt = prompt;
    }

    let session_id = match headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok()) {
        Some(id) if !id.is_empty() => id.to_string(),
        _ => match state.ctx.sessions.create(&agent_id, &subject).await {
            Ok(id) => id,
            Err(err) => return session_error(&err),
        },
    };
    if let Err(err) = state
        .ctx
        .sessions
        .claim_session(&agent_id, &subject, &session_id, &subject)
        .await
    {
        return session_error(&err);
    }
    let turn_handle = match state
        .ctx
        .sessions
        .begin_turn(&agent_id, &subject, &session_id)
        .await
    {
        Ok(handle) => handle,
        Err(err) => return session_error(&err),
    };

    let bound = match BoundApp::from_loaded(
        &loaded,
        &auth,
        state.ctx.execution.clone(),
        state.ctx.tools.clone(),
        state.ctx.semaphore_for(&loaded),
        (state.ctx.tool_metadata)(&auth),
    )
    .await
    {
        Ok(bound) => bound,
        Err(err) => return tools_error(&err),
    };

    let (tx, rx) = mpsc::unbounded_channel::<Bytes>();
    let final_tx = tx.clone();
    let notify: TurnNotifier = Arc::new(move |update| {
        if let Some(line) = event_line(update) {
            let _ = tx.send(line);
        }
    });

    let run_ctx = state.ctx.clone();
    let run_app = agent_id.clone();
    let run_sub = subject.clone();
    let run_sid = session_id.clone();
    let run_prompt = body.prompt.clone();
    let run_images = body.images;

    // Keep the stream warm during long, quiet LLM/tool phases. The heartbeat
    // is an SSE comment, ignored by clients that only understand m/c/g/f/r/u/h/p.
    let heartbeat = CancellationToken::new();
    let heartbeat_stop = heartbeat.clone();
    let heartbeat_tx = final_tx.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = sleep(HEARTBEAT_INTERVAL) => {
                    if heartbeat_tx.send(Bytes::from_static(HEARTBEAT)).is_err() {
                        break;
                    }
                }
                _ = heartbeat_stop.cancelled() => break,
            }
        }
    });

    tokio::spawn(async move {
        if let Some(model) = bound.state.llm.model() {
            let _ = final_tx.send(line(PREFIX_MODEL, model));
        }
        let result = run_turn(
            &notify,
            &run_ctx.sessions,
            &run_sub,
            &run_sid,
            &run_prompt,
            run_images,
            &bound,
            turn_handle.turn_id(),
            turn_handle.token().clone(),
        )
        .await;
        let _ = run_ctx
            .sessions
            .end_turn(&run_app, &run_sub, &run_sid, &turn_handle)
            .await;
        match result {
            Ok(result) => {
                if let Some(usage) = result.usage {
                    let payload = json!({
                        "prompt_tokens": usage.input_tokens,
                        "completion_tokens": usage.output_tokens,
                        "total_tokens": usage.total_tokens,
                    });
                    let _ = final_tx.send(line_json(PREFIX_USAGE, &payload));
                }
                let stop = serde_json::to_value(result.outcome.to_stop_reason())
                    .ok()
                    .and_then(|value| value.as_str().map(str::to_string))
                    .unwrap_or_else(|| "end_turn".into());
                let _ = final_tx.send(line(PREFIX_FINISH_REASON, &stop));
            }
            Err(err) => {
                tracing::error!(err = %err, "turn failed");
                let _ = final_tx.send(line_json(PREFIX_ERROR, &json!({ "reason": err.reason() })));
                let _ = final_tx.send(line(PREFIX_FINISH_REASON, "error"));
            }
        }
        heartbeat.cancel();
        let _ = final_tx.send(line(PREFIX_FINISH, "finish"));
    });

    let stream = unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|item| (Ok::<Bytes, std::io::Error>(item), rx))
    });
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    if let Ok(value) = HeaderValue::from_str(PROTOCOL_VALUE) {
        response.headers_mut().insert(PROTOCOL_HEADER, value);
    }
    if let Ok(value) = HeaderValue::from_str(&session_id) {
        response.headers_mut().insert(SESSION_HEADER, value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::v1::schema::{
        ContentChunk, TextContent, ToolCall, ToolCallId, ToolCallStatus,
    };

    fn text(update: SessionUpdate) -> String {
        String::from_utf8(event_line(update).unwrap().to_vec()).unwrap()
    }

    #[test]
    fn maps_text_and_thought_chunks() {
        let content = ContentChunk::new(ContentBlock::Text(TextContent::new("hello")));
        assert_eq!(
            text(SessionUpdate::AgentMessageChunk(content.clone())),
            "c: hello\n\n"
        );
        assert_eq!(
            text(SessionUpdate::AgentThoughtChunk(content)),
            "g: hello\n\n"
        );
    }

    #[test]
    fn heartbeat_is_an_sse_comment() {
        assert_eq!(HEARTBEAT, b": ping\n\n");
    }

    #[test]
    fn maps_turn_failure_event() {
        let line =
            String::from_utf8(line_json(PREFIX_ERROR, &json!({ "reason": "llm_error" })).to_vec())
                .unwrap();
        assert_eq!(line, "e: {\"reason\":\"llm_error\"}\n\n");
    }

    #[test]
    fn maps_tool_call_and_result() {
        let call = ToolCall::new(ToolCallId::from("call-1"), "Run shell")
            .name("shell".to_string())
            .status(ToolCallStatus::Completed)
            .raw_input(json!({"command": "ls"}));
        let line = text(SessionUpdate::ToolCall(call));
        assert!(line.starts_with("f: {"));
        assert!(line.contains("\"tool_call_id\":\"call-1\""));
        assert!(line.contains("\"arguments\""));
    }
}
