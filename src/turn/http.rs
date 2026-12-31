//! Stateless HTTP turn endpoint speaking AG-UI 1.0 over HTTP + SSE.
//!
//! Request: `POST /v1/turn` with a Bearer JWT, optional `X-Session-Id`, and an
//! AG-UI `RunAgentInput` body. Response: `text/event-stream` with AG-UI events
//! (`RUN_STARTED`, `TEXT_MESSAGE_*`, `REASONING_*`, `TOOL_CALL_*`,
//! `RUN_FINISHED` / `RUN_ERROR`). `threadId` carries the session; when it is
//! absent or empty, `X-Session-Id` is used, and only when both are absent or
//! empty is a new session created and echoed in `RUN_STARTED`.
//!
//! Durable events stay in the append-only DSH store. The AG-UI stream is a
//! projection of live [`TurnEvent`]s, not a second storage format.
//!
//! `POST /v1/turn/cancel` cancels the in-flight turn for the `X-Session-Id`.
//! `POST /v1/turn/close` releases a session without deleting its message log.

use std::sync::Arc;
use std::time::Duration;

use ag_ui::{Event, RunFinishedEvent, RunOutcome, SseFormatter, TextMessageRole, TokenUsage};
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use bytes::Bytes;
use futures::stream::unfold;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;

use crate::agent::load_by_id;
use crate::agent::{BoundAgent, ServerCtx};
use crate::auth::AuthContext;
use crate::context::ImageRef;
use crate::error::http::{agent_error, error, session_error, tools_error};
use crate::session::{SessionRegistry, TurnHandle};

use super::event::TurnEvent;
use super::run::{TurnNotifier, run_turn};
use super::scope::{TurnScope, current_scope};

pub const SESSION_HEADER: &str = "x-session-id";

const HEARTBEAT: &[u8] = b": ping\n\n";
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Holds the turn slot between `begin_turn` and the spawned turn task.
///
/// If the HTTP handler future is dropped before the task takes ownership
/// (client abort, timeout, cancelled setup), `Drop` synchronously releases the
/// slot so the session is not permanently stuck with `409 turn_in_progress`.
struct TurnGuard {
    sessions: SessionRegistry,
    agent_id: String,
    subject: String,
    session_id: String,
    turn: TurnHandle,
    armed: bool,
}

impl TurnGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if self.armed {
            self.sessions.force_end_turn(
                &self.agent_id,
                &self.subject,
                &self.session_id,
                &self.turn,
            );
        }
    }
}

#[derive(Clone)]
pub struct TurnHttpState {
    pub ctx: ServerCtx,
}

pub fn router(state: TurnHttpState) -> Router {
    Router::new()
        .route("/v1/turn", post(turn))
        .route("/v1/turn/cancel", post(cancel))
        .route("/v1/turn/close", post(close))
        .with_state(state)
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .filter(|t| !t.is_empty())
}

fn header_metadata(headers: &HeaderMap) -> std::collections::HashMap<String, String> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_string(), value.to_string()))
        })
        .collect()
}

/// Bound and sanitize one client correlation header before forwarding it to
/// the upstream LLM. Control characters are stripped so the value always
/// produces a valid HTTP header; overly long values are truncated.
fn clean_correlation_header(value: &str, max_chars: usize) -> Option<String> {
    let cleaned: String = value
        .trim()
        .chars()
        .filter(|ch| !ch.is_control())
        .take(max_chars)
        .collect();
    let cleaned = cleaned.trim();
    (!cleaned.is_empty()).then(|| cleaned.to_string())
}

/// Extract the bounded client correlation headers forwarded with LLM requests:
/// `(x-forwarded-for, x-real-ip, user-agent)`.
fn upstream_correlation_headers(
    headers: &HeaderMap,
) -> (Option<String>, Option<String>, Option<String>) {
    let forwarded_for = headers
        .get("x-forwarded-for")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(',').next())
        .and_then(|first| clean_correlation_header(first, 512));
    let real_ip = headers
        .get("x-real-ip")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| clean_correlation_header(value, 45));
    let user_agent = headers
        .get(header::USER_AGENT)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| clean_correlation_header(value, 255));
    (forwarded_for, real_ip, user_agent)
}

/// Extract the last user message: text plus standard image references.
fn last_user_prompt(messages: &[ag_ui::Message]) -> (String, Vec<ImageRef>) {
    let values: Vec<Value> = messages
        .iter()
        .filter_map(|message| serde_json::to_value(message).ok())
        .collect();
    last_user_prompt_values(&values)
}

/// Same extraction over raw JSON so both AG-UI 1.0 and legacy image parts are testable.
fn last_user_prompt_values(messages: &[Value]) -> (String, Vec<ImageRef>) {
    for value in messages.iter().rev() {
        if value.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let mut text = String::new();
        let mut images = Vec::new();
        match value.get("content") {
            Some(Value::String(content)) => text.push_str(content),
            Some(Value::Array(parts)) => {
                for part in parts {
                    match part.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            text.push_str(part.get("text").and_then(Value::as_str).unwrap_or(""));
                        }
                        Some("image_url") | Some("image") => {
                            // AG-UI 1.0 uses `{type:"image", source:{type:"url", value}}`;
                            // older clients send `image_url.url` or a bare `url`.
                            let source = part.get("source");
                            let url = part
                                .get("image_url")
                                .and_then(|image| image.get("url"))
                                .and_then(Value::as_str)
                                .or_else(|| part.get("url").and_then(Value::as_str))
                                .or_else(|| {
                                    source
                                        .and_then(|src| src.get("value"))
                                        .and_then(Value::as_str)
                                });
                            let mime = source
                                .and_then(|src| src.get("mimeType"))
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            if let Some(url) = url {
                                images.push(ImageRef {
                                    url: url.to_string(),
                                    mime: mime.to_string(),
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        return (text, images);
    }
    (String::new(), Vec::new())
}

/// Turn one live event into an AG-UI event.
fn event_line(event: TurnEvent) -> Event {
    match event {
        TurnEvent::MessageStart { id } => Event::text_message_start(id, TextMessageRole::Assistant),
        TurnEvent::Message { id, text } => Event::text_message_content(id, text),
        TurnEvent::MessageEnd { id } => Event::text_message_end(id),
        TurnEvent::ThoughtStart { id } => Event::reasoning_message_start(id),
        TurnEvent::Thought { id, text } => Event::reasoning_message_content(id, text),
        TurnEvent::ThoughtEnd { id } => Event::reasoning_message_end(id),
        TurnEvent::ToolCall {
            id,
            name,
            arguments,
        } => {
            let args = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".into());
            Event::tool_call_chunk(Some(id.into()), Some(name), Some(args))
        }
        TurnEvent::ToolResult { id, result, error } => {
            let content = result.or(error).unwrap_or_default();
            Event::tool_call_result(TOOL_RESULT_MESSAGE_ID, id, content)
        }
    }
}

const TOOL_RESULT_MESSAGE_ID: &str = "assistant";

/// Cancel the in-progress turn for a session. The slot stays occupied until
/// the turn task observes the cancellation, so a later send can start cleanly.
async fn cancel(State(state): State<TurnHttpState>, headers: HeaderMap) -> Response {
    let claims = match bearer(&headers) {
        Some(token) => match state
            .ctx
            .verifier
            .verify(token, Some(&header_metadata(&headers)))
            .await
        {
            Ok(claims) => claims,
            Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
        },
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let session_id = match headers
        .get(SESSION_HEADER)
        .and_then(|value| value.to_str().ok())
        .filter(|id| !id.is_empty())
    {
        Some(id) => id.to_string(),
        None => return error(StatusCode::BAD_REQUEST, "missing_session_id"),
    };
    tracing::info!(
        agent_id = %auth.agent_id,
        subject = %auth.subject_id,
        session_id = %session_id,
        "turn cancel requested"
    );
    state
        .ctx
        .sessions
        .cancel(&auth.agent_id, &auth.subject_id, &session_id)
        .await;
    StatusCode::NO_CONTENT.into_response()
}

/// Explicitly close a session without deleting its stored history.
async fn close(State(state): State<TurnHttpState>, headers: HeaderMap) -> Response {
    let claims = match bearer(&headers) {
        Some(token) => match state
            .ctx
            .verifier
            .verify(token, Some(&header_metadata(&headers)))
            .await
        {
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
        tracing::error!(err = %err, "session close hook failed");
    }
    tracing::info!(
        agent_id = %auth.agent_id,
        subject = %auth.subject_id,
        session_id = %session_id,
        "session close requested"
    );
    StatusCode::NO_CONTENT.into_response()
}

async fn turn(State(state): State<TurnHttpState>, headers: HeaderMap, body: Bytes) -> Response {
    let scope = TurnScope::new();
    scope.enter(turn_inner(state, headers, body)).await
}

async fn turn_inner(state: TurnHttpState, headers: HeaderMap, body: Bytes) -> Response {
    let claims = match bearer(&headers) {
        Some(token) => match state
            .ctx
            .verifier
            .verify(token, Some(&header_metadata(&headers)))
            .await
        {
            Ok(claims) => claims,
            Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
        },
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);

    let input: ag_ui::RunAgentInput = match serde_json::from_slice(&body) {
        Ok(input) => input,
        Err(err) => {
            tracing::warn!(err = %err, "invalid AG-UI run input");
            return error(StatusCode::BAD_REQUEST, "invalid_request");
        }
    };
    let input_value = serde_json::to_value(&input).unwrap_or(Value::Null);
    let requested_thread = input_value
        .get("threadId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string);
    let run_id = input_value
        .get("runId")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let (prompt, images) = last_user_prompt(&input.messages);
    if prompt.trim().is_empty() && images.is_empty() {
        return error(StatusCode::BAD_REQUEST, "empty_prompt");
    }

    let agent_id = auth.agent_id.clone();
    let subject = auth.subject_id.clone();
    let loaded = match load_by_id(
        state.ctx.store.as_ref(),
        &state.ctx.policy,
        state.ctx.model_limits.as_ref(),
        &auth,
    )
    .await
    {
        Ok(Some(loaded)) => loaded,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "unknown_agent"),
        Err(err) => return agent_error(&err, "turn"),
    };
    state
        .ctx
        .sessions
        .set_persistent_session(&loaded.agent_id, loaded.persistent_session);

    let session_id = match requested_thread.or_else(|| {
        headers
            .get(SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .filter(|id| !id.is_empty())
            .map(str::to_string)
    }) {
        Some(id) => id,
        None => match state.ctx.sessions.create(&agent_id, &subject).await {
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
    let turn_id = turn_handle.turn_id();
    let guard = TurnGuard {
        sessions: state.ctx.sessions.clone(),
        agent_id: agent_id.clone(),
        subject: subject.clone(),
        session_id: session_id.clone(),
        turn: turn_handle.clone(),
        armed: true,
    };
    // Setup work (tool metadata and tool factory) can await DB/MCP calls;
    // make it cancelable so `/v1/turn/cancel` releases the slot even before
    // the turn task starts, and `TurnGuard` covers client-aborted futures.
    let metadata = tokio::select! {
        _ = turn_handle.token().cancelled() => {
            return error(StatusCode::CONFLICT, "turn_in_progress");
        }
        metadata = (state.ctx.tool_metadata)(&auth) => metadata,
    };
    let bound = tokio::select! {
        _ = turn_handle.token().cancelled() => {
            return error(StatusCode::CONFLICT, "turn_in_progress");
        }
        bound = BoundAgent::from_loaded(
            &loaded,
            &auth,
            state.ctx.tools.clone(),
            state.ctx.semaphore_for(&loaded),
            metadata,
        ) => match bound {
            Ok(bound) => bound,
            Err(err) => return tools_error(&err),
        },
    };
    tracing::info!(
        agent_id = %agent_id,
        subject = %subject,
        session_id = %session_id,
        turn_id = turn_id,
        run_id = %run_id,
        prompt_chars = prompt.chars().count(),
        images = images.len(),
        tools = bound.tools.openai_specs().len(),
        "turn request"
    );

    let formatter = Arc::new(SseFormatter::new());
    let encode_event = |formatter: &SseFormatter, event: &Event| -> Option<Bytes> {
        match formatter.encode_to_string(event) {
            Ok(text) => Some(Bytes::from(text)),
            Err(err) => {
                tracing::warn!(err = %err, "failed to encode AG-UI event");
                None
            }
        }
    };

    let (tx, rx) = mpsc::unbounded_channel::<Bytes>();
    let final_tx = tx.clone();
    let heartbeat_tx = final_tx.clone();
    if let Some(line) = encode_event(
        &formatter,
        &Event::run_started(session_id.clone(), run_id.clone()),
    ) {
        let _ = tx.send(line);
    }

    let notify_formatter = formatter.clone();
    let notify: TurnNotifier = Arc::new(move |event| {
        let line = event_line(event);
        if let Some(bytes) = encode_event(&notify_formatter, &line) {
            let _ = tx.send(bytes);
        }
    });

    // Keep quiet turns warm for proxies and browser fetch streams. The sender
    // lives in this task; it is dropped when the turn ends so the stream closes.
    let heartbeat = CancellationToken::new();
    let heartbeat_stop = heartbeat.clone();
    let heartbeat_task_stop = heartbeat.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = sleep(HEARTBEAT_INTERVAL) => {
                    if heartbeat_tx.send(Bytes::from_static(HEARTBEAT)).is_err() {
                        break;
                    }
                }
                _ = heartbeat_task_stop.cancelled() => break,
            }
        }
    });

    let (forwarded_for, real_ip, user_agent) = upstream_correlation_headers(&headers);
    let run_ctx = state.ctx.clone();
    let run_agent = agent_id.clone();
    let run_sub = subject.clone();
    let run_sid = session_id.clone();
    let run_rid = run_id.clone();
    let turn_scope = current_scope().unwrap_or_default();
    tokio::spawn(turn_scope.enter(async move {
        let mut guard = guard;
        let result = run_turn(
            &notify,
            &run_ctx.sessions,
            &run_sub,
            &run_sid,
            &prompt,
            images,
            &bound,
            turn_id,
            turn_handle.token().clone(),
            forwarded_for,
            real_ip,
            user_agent,
        )
        .await;
        let _ = run_ctx
            .sessions
            .end_turn(&run_agent, &run_sub, &run_sid, &turn_handle)
            .await;
        guard.disarm();
        let fallback_model = bound.runtime.llm.model().map(str::to_string);
        let finished = match result {
            Ok(turn) => {
                tracing::info!(
                    session_id = %run_sid,
                    turn_id = turn_id,
                    outcome = ?turn.outcome,
                    usage = ?turn.usage,
                    "turn finished"
                );
                let model = turn
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.model.clone())
                    .or(fallback_model);
                let mut finished = RunFinishedEvent::new(run_sid.clone(), run_rid.clone())
                    .with_outcome(RunOutcome::Success);
                if let Some(model) = &model {
                    finished = finished.with_result(json!({ "model": model }));
                }
                if let Some(usage) = turn.usage {
                    finished = finished.with_usage(vec![TokenUsage {
                        model: usage.model.or(model),
                        input_tokens: Some(usage.input_tokens),
                        output_tokens: Some(usage.output_tokens),
                        total_tokens: Some(usage.total_tokens),
                        ..TokenUsage::default()
                    }]);
                }
                finished.into()
            }
            Err(err) => {
                tracing::error!(
                    err = %err,
                    session_id = %run_sid,
                    turn_id = turn_id,
                    "turn failed"
                );
                Event::run_error(err.to_string())
            }
        };
        if let Some(line) = encode_event(&formatter, &finished) {
            let _ = final_tx.send(line);
        }
        heartbeat_stop.cancel();
    }));
    // The heartbeat stops when the turn finishes (cancelling its token) or
    // when a send fails after the SSE stream receiver is dropped.
    let stream = unfold((rx, heartbeat), |(mut rx, heartbeat)| async move {
        let item = rx.recv().await;
        if item.is_none() {
            heartbeat.cancel();
        }
        item.map(|bytes| (Ok::<Bytes, std::io::Error>(bytes), (rx, heartbeat)))
    });

    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    if let Ok(value) = HeaderValue::from_str(&session_id) {
        response.headers_mut().insert(SESSION_HEADER, value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropped_turn_guard_releases_the_slot() {
        let sessions = SessionRegistry::new();
        let session_id = sessions.create("agent", "subject").await.unwrap();
        let turn = sessions
            .begin_turn("agent", "subject", &session_id)
            .await
            .unwrap();
        let guard = TurnGuard {
            sessions: sessions.clone(),
            agent_id: "agent".into(),
            subject: "subject".into(),
            session_id: session_id.clone(),
            turn: turn.clone(),
            armed: true,
        };
        assert!(
            sessions
                .begin_turn("agent", "subject", &session_id)
                .await
                .is_err()
        );
        drop(guard);
        assert!(
            sessions
                .begin_turn("agent", "subject", &session_id)
                .await
                .is_ok()
        );
    }

    #[test]
    fn turn_events_map_to_ag_ui_events() {
        let start = event_line(TurnEvent::MessageStart { id: "m1".into() });
        assert_eq!(start.event_type(), ag_ui::EventType::TextMessageStart);

        let message = event_line(TurnEvent::Message {
            id: "m1".into(),
            text: "hi".into(),
        });
        assert!(matches!(message, Event::TextMessageContent(_)));
        assert_eq!(message.event_type(), ag_ui::EventType::TextMessageContent);

        let thought_start = event_line(TurnEvent::ThoughtStart { id: "r1".into() });
        assert_eq!(
            thought_start.event_type(),
            ag_ui::EventType::ReasoningMessageStart
        );

        let thought = event_line(TurnEvent::Thought {
            id: "r1".into(),
            text: "why".into(),
        });
        assert_eq!(
            thought.event_type(),
            ag_ui::EventType::ReasoningMessageContent
        );

        let thought_end = event_line(TurnEvent::ThoughtEnd { id: "r1".into() });
        assert_eq!(
            thought_end.event_type(),
            ag_ui::EventType::ReasoningMessageEnd
        );

        let call = event_line(TurnEvent::ToolCall {
            id: "c1".into(),
            name: "bash".into(),
            arguments: serde_json::json!({"command": "ls"}),
        });
        assert_eq!(call.event_type(), ag_ui::EventType::ToolCallChunk);

        let result = event_line(TurnEvent::ToolResult {
            id: "c1".into(),
            result: Some("ok".into()),
            error: None,
        });
        assert_eq!(result.event_type(), ag_ui::EventType::ToolCallResult);
    }

    #[test]
    fn last_user_prompt_reads_ag_ui_1_image_parts() {
        let messages: Vec<Value> = serde_json::from_value(serde_json::json!([{
            "id": "m1",
            "role": "user",
            "content": [
                { "type": "text", "text": "style this" },
                { "type": "image", "source": { "type": "url", "value": "https://cdn/x.png", "mimeType": "image/jpeg" } }
            ]
        }]))
        .unwrap();
        let (text, images) = last_user_prompt_values(&messages);
        assert_eq!(text, "style this");
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].url, "https://cdn/x.png");
        assert_eq!(images[0].mime, "image/jpeg");
    }

    #[test]
    fn last_user_prompt_reads_legacy_image_url_parts() {
        let messages: Vec<Value> = serde_json::from_value(serde_json::json!([{
            "id": "m1",
            "role": "user",
            "content": [
                { "type": "text", "text": "hi" },
                { "type": "image_url", "image_url": { "url": "https://cdn/old.png" } }
            ]
        }]))
        .unwrap();
        let (text, images) = last_user_prompt_values(&messages);
        assert_eq!(text, "hi");
        assert_eq!(images[0].url, "https://cdn/old.png");
        assert_eq!(images[0].mime, "image/png");
    }

    #[test]
    fn ag_ui_events_use_standard_sse_framing() {
        let formatter = SseFormatter::new();
        let encoded = formatter
            .encode_to_string(&Event::run_started("thread-1", "run-1"))
            .unwrap();
        assert!(encoded.starts_with("data: {\"type\":\"RUN_STARTED\""));
        assert!(encoded.ends_with("\n\n"));
    }

    #[test]
    fn upstream_correlation_headers_are_bounded_and_sanitized() {
        let long = "x".repeat(600);
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-forwarded-for",
            format!("  198.51.100.1 , {long}").parse().unwrap(),
        );
        headers.insert("x-real-ip", "  203.0.113.9  ".parse().unwrap());
        headers.insert(header::USER_AGENT, format!("  {long}  ").parse().unwrap());
        headers.insert("x-trace-id", "  trace-42  ".parse().unwrap());

        let (xff, real_ip, ua) = upstream_correlation_headers(&headers);
        assert_eq!(xff.as_deref(), Some("198.51.100.1"));
        assert_eq!(real_ip.as_deref(), Some("203.0.113.9"));
        assert_eq!(ua.as_deref().map(str::len), Some(255));
        assert_eq!(
            clean_correlation_header("  trace-\u{0007}42  ", 64).as_deref(),
            Some("trace-42")
        );

        let empty = HeaderMap::new();
        assert_eq!(upstream_correlation_headers(&empty), (None, None, None));

        headers.insert("x-forwarded-for", "  , 10.0.0.1".parse().unwrap());
        headers.insert("x-real-ip", format!("  {long}  ").parse().unwrap());
        let (xff, real_ip, _) = upstream_correlation_headers(&headers);
        assert_eq!(real_ip.as_deref().map(str::len), Some(45));
        assert_eq!(xff, None);
    }
}
