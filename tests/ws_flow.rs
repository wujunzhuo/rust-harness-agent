//! End-to-end tests: a real ACP client (WebSocket) drives the agent, which
//! talks to a mock OpenAI-compatible LLM server.
//!
//! Covers: initialize capabilities, `access_token` authentication (including
//! the `/api/access_token` exchange), multiple sessions on one connection,
//! streaming `agent_message_chunk` updates, multi-turn history,
//! `session/cancel` interruption, rate-limit error mapping, the tool-call
//! loop, and multi-tenancy (per-app/subject isolation, session reuse across
//! reconnects).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    AuthMethod, AuthMethodId, AuthenticateRequest, CancelNotification, ContentBlock,
    DeleteSessionRequest, InitializeRequest, ListSessionsRequest, LoadSessionRequest,
    NewSessionRequest, PromptRequest, SessionId, SessionNotification, SessionUpdate, StopReason,
    TextContent, ToolCall, ToolCallId, ToolCallStatus, ToolCallUpdate, ToolKind,
};
use agent_client_protocol::{Agent, Client, on_receive_notification};
use agent_client_protocol_http::{AcpHttpServer, HttpClient};
use serial_test::serial;

use harness_agent::agent::{ServerCtx, build_agent};
use harness_agent::api;
use harness_agent::auth::{DEV_JWT_SECRET, issue_access_token, verify_access_token};
use harness_agent::config::ServerLimits;
use harness_agent::store::{AppRow, AppStore, SessionStore, SqliteStore};

// ---------------------------------------------------------------------------
// Mock OpenAI-compatible LLM server
// ---------------------------------------------------------------------------

/// One tool call inside a scripted response.
#[derive(Clone)]
struct ScriptedCall {
    id: String,
    name: String,
    arguments: String,
}

/// One scripted `POST /chat/completions` response.
#[derive(Clone)]
enum Scripted {
    /// Stream the given text deltas (optionally paced for cancel tests).
    Text {
        chunks: Vec<String>,
        chunk_delay_ms: u64,
    },
    /// Stream one or more tool calls with fragmented arguments. Multiple
    /// calls in one response are the parallel-tool-call case.
    ToolCall {
        calls: Vec<ScriptedCall>,
        fragment_size: usize,
    },
    /// Text plus a final chunk with provider-reported token usage.
    TextWithUsage {
        chunks: Vec<String>,
        input_tokens: u64,
        output_tokens: u64,
    },
    /// Reasoning deltas followed by final text in one response.
    ReasoningThenText {
        reasoning: Vec<String>,
        chunks: Vec<String>,
    },
    /// An in-band `{"error": ...}` event inside an otherwise 200 SSE stream.
    ErrorChunk { message: String, code: String },
    /// Text deltas followed by a `finish_reason` chunk, then `[DONE]`.
    TextWithFinish {
        chunks: Vec<String>,
        finish_reason: String,
    },
    /// Text deltas and no `[DONE]` / `finish_reason`: a truncated stream
    /// that must surface as an error, not a final answer.
    Truncated { chunks: Vec<String> },
    /// Answer with an HTTP error status instead of a stream.
    Status {
        code: u16,
        retry_after_secs: Option<u64>,
    },
    /// Accept the request but delay response headers past the LLM deadline.
    DelayHeaders { delay_ms: u64 },
    /// Return a raw status/body verbatim (JSON or an SSE stream).
    Raw {
        status: u16,
        content_type: &'static str,
        body: String,
    },
}

#[derive(Clone)]
struct MockLlm {
    /// Every request body received, in order.
    requests: Arc<Mutex<Vec<Value>>>,
    /// Authorization header of every request, in order.
    auth_headers: Arc<Mutex<Vec<Option<String>>>>,
    /// Scripted responses, consumed one per request.
    script: Arc<Mutex<VecDeque<Scripted>>>,
    /// Number of `GET /v1/models` requests received.
    model_requests: Arc<AtomicUsize>,
}

async fn chat_completions(
    State(mock): State<MockLlm>,
    headers: axum::http::HeaderMap,
    body: String,
) -> Response {
    let request: Value = serde_json::from_str(&body).expect("mock received invalid JSON");
    mock.requests.lock().unwrap().push(request);
    mock.auth_headers.lock().unwrap().push(
        headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string),
    );

    // Drop the guard before matching: one scripted branch awaits a delay.
    let scripted = mock.script.lock().unwrap().pop_front();
    match scripted {
        Some(Scripted::Status {
            code,
            retry_after_secs,
        }) => {
            let mut builder = Response::builder().status(code);
            if let Some(secs) = retry_after_secs {
                builder = builder.header("retry-after", secs.to_string());
            }
            builder
                .body(Body::from("mock: scripted failure"))
                .expect("build status response")
        }
        Some(Scripted::DelayHeaders { delay_ms }) => {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            sse_response(vec![text_chunk_event("too late")], 0)
        }
        Some(Scripted::Raw {
            status,
            content_type,
            body,
        }) => Response::builder()
            .status(status)
            .header("content-type", content_type)
            .body(Body::from(body))
            .expect("build raw response"),
        Some(Scripted::Text {
            chunks,
            chunk_delay_ms,
        }) => {
            let events = chunks.iter().map(|c| text_chunk_event(c)).collect();
            sse_response(events, chunk_delay_ms)
        }
        Some(Scripted::TextWithUsage {
            chunks,
            input_tokens,
            output_tokens,
        }) => {
            let mut events: Vec<String> = chunks.iter().map(|c| text_chunk_event(c)).collect();
            events.push(format!(
                "data: {}\n\n",
                json!({
                    "model": "mock-served-model",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                    }
                })
            ));
            sse_response(events, 0)
        }
        Some(Scripted::ErrorChunk { message, code }) => {
            let events = vec![format!(
                "data: {}\n\n",
                json!({ "error": { "message": message, "code": code, "type": "server_error" } })
            )];
            sse_response(events, 0)
        }
        Some(Scripted::TextWithFinish {
            chunks,
            finish_reason,
        }) => {
            let mut events: Vec<String> = chunks.iter().map(|c| text_chunk_event(c)).collect();
            events.push(format!(
                "data: {}\n\n",
                json!({
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
                })
            ));
            sse_response(events, 0)
        }
        Some(Scripted::Truncated { chunks }) => {
            // No `[DONE]`, no `finish_reason`: the connection just ends.
            let events: Vec<String> = chunks.iter().map(|c| text_chunk_event(c)).collect();
            sse_response_without_done(events)
        }
        Some(Scripted::ReasoningThenText { reasoning, chunks }) => {
            let mut events: Vec<String> = reasoning
                .iter()
                .map(|text| reasoning_chunk_event(text))
                .collect();
            events.extend(chunks.iter().map(|text| text_chunk_event(text)));
            sse_response(events, 0)
        }
        Some(Scripted::ToolCall {
            calls,
            fragment_size,
        }) => {
            let mut events = Vec::new();
            for (index, call) in calls.iter().enumerate() {
                events.push(tool_call_start_event(index, &call.id, &call.name));
                events.extend(tool_call_argument_events(
                    index,
                    &call.arguments,
                    fragment_size,
                ));
            }
            sse_response(events, 0)
        }
        None => sse_response(vec![text_chunk_event("mock default")], 0),
    }
}

fn text_chunk_event(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "model": "mock-served-model",
            "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": null }]
        })
    )
}

fn reasoning_chunk_event(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "choices": [{
                "index": 0,
                "delta": { "reasoning_content": text },
                "finish_reason": null
            }]
        })
    )
}

fn tool_call_start_event(index: usize, id: &str, name: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": index,
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": "" }
                    }]
                },
                "finish_reason": null
            }]
        })
    )
}

fn tool_call_argument_events(index: usize, arguments: &str, fragment_size: usize) -> Vec<String> {
    let mut events = Vec::new();
    let mut fragment = String::new();
    for ch in arguments.chars() {
        fragment.push(ch);
        if fragment.chars().count() >= fragment_size {
            events.push(tool_call_argument_event(index, &fragment));
            fragment.clear();
        }
    }
    if !fragment.is_empty() {
        events.push(tool_call_argument_event(index, &fragment));
    }
    events
}

fn tool_call_argument_event(index: usize, arguments_fragment: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{ "index": index, "function": { "arguments": arguments_fragment } }]
                },
                "finish_reason": null
            }]
        })
    )
}

/// Like [`sse_response`] but omits the trailing `[DONE]` marker, simulating
/// a provider that dies mid-stream.
fn sse_response_without_done(events: Vec<String>) -> Response {
    let stream = futures::stream::iter(
        events
            .into_iter()
            .map(|event| Ok::<_, std::convert::Infallible>(Bytes::from(event))),
    );
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(stream))
        .expect("build SSE response")
}

fn sse_response(events: Vec<String>, chunk_delay_ms: u64) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(32);
    tokio::spawn(async move {
        for event in events {
            if tx.send(event).await.is_err() {
                return; // client went away
            }
            if chunk_delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(chunk_delay_ms)).await;
            }
        }
        let _ = tx.send("data: [DONE]\n\n".to_string()).await;
    });
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|event| (Ok::<_, std::convert::Infallible>(Bytes::from(event)), rx))
    });
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(stream))
        .expect("build SSE response")
}

// ---------------------------------------------------------------------------
// Test environment
// ---------------------------------------------------------------------------

struct TestEnv {
    /// `ws://host:port` for the ACP server (HttpClient appends `/acp`).
    ws_url: String,
    /// Handles for asserting on LLM-side traffic.
    mock: MockLlm,
}

/// The test app's shared secret (see [`app_spec`]).
const TEST_API_KEY: &str = "test-api-key";

/// One app row pointing at a mock LLM.
fn app_spec(id: &str, api_key: &str, base_url: &str) -> AppRow {
    AppRow {
        id: id.into(),
        api_key: api_key.into(),
        llm_base_url: base_url.into(),
        llm_model: Some("mock-model".into()),
        llm_api_key: "test-key".into(),
        system_prompt: None,
        context_model_window: Some(32_768),
        context_max_output_tokens: 4_096,
        persistent_session: true,
    }
}

/// Insert app rows into a store.
async fn seed_apps(store: &dyn AppStore, apps: Vec<AppRow>) {
    for app in apps {
        store.insert_app(app).await.expect("seed app");
    }
}

async fn start_test_env(script: Vec<Scripted>) -> TestEnv {
    let (llm_base_url, mock) = start_mock_llm(script).await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let ws_url = start_acp_server(store).await;
    TestEnv { ws_url, mock }
}

/// Like [`start_test_env`], but with a short server-enforced LLM deadline.
async fn start_test_env_with_timeout(script: Vec<Scripted>, timeout_secs: u64) -> TestEnv {
    let (llm_base_url, mock) = start_mock_llm(script).await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let limits = ServerLimits {
        llm_timeout: Duration::from_secs(timeout_secs),
        ..ServerLimits::default()
    };
    let ws_url = start_acp_server_with_limits(store, limits).await;
    TestEnv { ws_url, mock }
}

async fn start_mock_llm(script: Vec<Scripted>) -> (String, MockLlm) {
    let mock = MockLlm {
        requests: Arc::new(Mutex::new(Vec::new())),
        auth_headers: Arc::new(Mutex::new(Vec::new())),
        script: Arc::new(Mutex::new(script.into())),
        model_requests: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", axum::routing::get(models))
        .with_state(mock.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}/v1"), mock)
}

/// Model-list endpoint used for context-window discovery in tests.
async fn models(State(mock): State<MockLlm>) -> Response {
    mock.model_requests.fetch_add(1, Ordering::SeqCst);
    Response::builder()
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"object":"list","data":[{"id":"mock-model","max_model_len":8192}]}"#,
        ))
        .unwrap()
}

/// ACP server with a specific SQLite store, for restart-recovery tests.
async fn start_acp_server_with_db(db_path: PathBuf, apps: Vec<AppRow>) -> String {
    let server = ServerCtx::open(
        &db_path,
        DEV_JWT_SECRET.to_string(),
        Duration::from_secs(3_600),
    )
    .unwrap();
    seed_apps(server.demo.admin_apps.as_deref().unwrap(), apps).await;
    spawn_acp_server(server).await
}

/// Start the ACP server with an in-memory store (like main.rs, minus the file).
async fn start_acp_server(store: Arc<SqliteStore>) -> String {
    spawn_acp_server(ServerCtx::with_store(store)).await
}

/// Start with explicit server limits (deadline/policy tests).
async fn start_acp_server_with_limits(store: Arc<SqliteStore>, limits: ServerLimits) -> String {
    spawn_acp_server(ServerCtx::with_store_and_limits(store, limits)).await
}

async fn spawn_acp_server(server: ServerCtx) -> String {
    let api_router = api::router(api::ApiState::from_ctx(&server, reqwest::Client::new()));
    let app = AcpHttpServer::new(move || build_agent(server.clone()))
        .into_router()
        .merge(api_router);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("ws://{addr}")
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_cannot_be_claimed_by_two_connections() {
    let env = start_test_env(vec![]).await;
    let saved: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));
    // Keep the first connection alive until the takeover attempt is done.
    let (close_tx, close_rx) = tokio::sync::oneshot::channel::<()>();

    let ws_url = env.ws_url.clone();
    let saved_in_task = saved.clone();
    let first = tokio::spawn(async move {
        let saved = saved_in_task;
        connect_collecting(&ws_url, move |cx, _| {
            let saved = saved.clone();
            Box::pin(async move {
                let id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
                *saved.lock().unwrap() = Some(id);
                let _ = close_rx.await;
                Ok(())
            })
        })
        .await;
    });
    for _ in 0..200 {
        if saved.lock().unwrap().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let session_id = saved
        .lock()
        .unwrap()
        .clone()
        .expect("first session created");

    connect_collecting(&env.ws_url, move |cx, _| {
        let session_id = session_id.clone();
        Box::pin(async move {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();

            // A valid access token is not enough: the session is still held
            // by the first connection, so loading it is rejected.
            cx.send_request(authenticate_request(TEST_API_KEY))
                .block_task()
                .await
                .unwrap();
            let error = cx
                .send_request(LoadSessionRequest::new(
                    session_id.clone(),
                    std::env::temp_dir(),
                ))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(
                error.data.as_ref().unwrap()["reason"],
                json!("session_in_use")
            );

            // The rejected connection creates its own session instead of
            // sharing the first one's history.
            let fresh = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            assert_ne!(fresh.0, session_id.0);

            // This connection does not own the other connection's session.
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(
                error.data.as_ref().unwrap()["reason"],
                json!("session_not_found")
            );
            Ok(())
        })
    })
    .await;
    let _ = close_tx.send(());
    first.await.unwrap();
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_connection_can_prompt_multiple_sessions() {
    let env = start_test_env(vec![
        Scripted::Text {
            chunks: vec!["ok".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["ok".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    connect_collecting(&env.ws_url, |cx, _| {
        Box::pin(async move {
            let first = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let second = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            assert_ne!(first.0, second.0);

            // Both sessions belong to this connection: either can be prompted.
            let response = cx
                .send_request(PromptRequest::new(first, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);

            let response = cx
                .send_request(PromptRequest::new(second, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_claim_is_released_when_connection_closes() {
    let env = start_test_env(vec![]).await;
    let saved: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));
    connect_collecting(&env.ws_url, {
        let saved = saved.clone();
        move |cx, _| {
            Box::pin(async move {
                let id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
                *saved.lock().unwrap() = Some(id);
                Ok(())
            })
        }
    })
    .await;

    // Give the terminated watcher a moment to release the claim.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let session_id = saved.lock().unwrap().clone().unwrap();
    connect_collecting(&env.ws_url, move |cx, _| {
        Box::pin(async move {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();
            let response = cx
                .send_request(authenticate_request(TEST_API_KEY))
                .block_task()
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(&response).unwrap()["_meta"]["appId"],
                json!("test")
            );
            // The former owner released the claim; reloading works.
            cx.send_request(LoadSessionRequest::new(session_id, std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            Ok(())
        })
    })
    .await;
}

// ---------------------------------------------------------------------------
// Client-side helpers
// ---------------------------------------------------------------------------

type Updates = Arc<Mutex<Vec<SessionNotification>>>;

/// Connect a client that records every `session/update` it receives.
async fn connect_collecting(
    ws_url: &str,
    scenario: impl FnOnce(
        ConnectionTo<Agent>,
        Updates,
    ) -> futures::future::BoxFuture<
        'static,
        Result<(), agent_client_protocol::Error>,
    >,
) {
    let transport = HttpClient::new(ws_url).unwrap();
    let updates: Updates = Arc::new(Mutex::new(Vec::new()));
    let collector = updates.clone();
    Client
        .v1()
        .on_receive_notification(
            async move |notification: SessionNotification, _cx| {
                collector.lock().unwrap().push(notification);
                Ok(())
            },
            on_receive_notification!(),
        )
        .connect_with(transport, move |cx: ConnectionTo<Agent>| {
            let updates = updates.clone();
            Box::pin(async move { scenario(cx, updates).await })
        })
        .await
        .unwrap();
}

/// Text of all `agent_message_chunk` updates received so far.
fn chunks_text(updates: &Updates) -> String {
    updates
        .lock()
        .unwrap()
        .iter()
        .filter_map(|notification| match &notification.update {
            SessionUpdate::AgentMessageChunk(chunk) => match &chunk.content {
                ContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn text_block(text: &str) -> ContentBlock {
    ContentBlock::Text(TextContent::new(text))
}

/// Text of all `agent_thought_chunk` updates received so far.
fn thoughts_text(updates: &Updates) -> String {
    updates
        .lock()
        .unwrap()
        .iter()
        .filter_map(|notification| match &notification.update {
            SessionUpdate::AgentThoughtChunk(chunk) => match &chunk.content {
                ContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// All `tool_call` announcements carrying the given status.
fn tool_calls_with_status(updates: &Updates, status: ToolCallStatus) -> Vec<ToolCall> {
    updates
        .lock()
        .unwrap()
        .iter()
        .filter_map(|notification| match &notification.update {
            SessionUpdate::ToolCall(tool_call) if tool_call.status == status => {
                Some(tool_call.clone())
            }
            _ => None,
        })
        .collect()
}

/// All `tool_call_update`s targeting one call id.
fn tool_call_updates(updates: &Updates, tool_call_id: &str) -> Vec<ToolCallUpdate> {
    updates
        .lock()
        .unwrap()
        .iter()
        .filter_map(|notification| match &notification.update {
            SessionUpdate::ToolCallUpdate(update)
                if update.tool_call_id == ToolCallId::new(tool_call_id.to_string()) =>
            {
                Some(update.clone())
            }
            _ => None,
        })
        .collect()
}

/// Test-only shortcut: issue an access token directly with the dev secret.
/// Browser clients obtain theirs from `/api/access_token` instead.
fn access_token_for(api_key: &str) -> String {
    let app_id = match api_key {
        TEST_API_KEY => "test",
        "key-a" => "app-a",
        "key-b" => "app-b",
        _ => "test",
    };
    issue_access_token(
        DEV_JWT_SECRET,
        Duration::from_secs(3_600),
        app_id,
        "test-subject",
    )
    .unwrap()
    .access_token
}

/// An `authenticate` request carrying an access token in `_meta.accessToken`.
fn authenticate_request(api_key: &str) -> AuthenticateRequest {
    authenticate_request_with_access_token(&access_token_for(api_key))
}

fn authenticate_request_with_access_token(access_token: &str) -> AuthenticateRequest {
    let mut meta = serde_json::Map::new();
    meta.insert("accessToken".to_string(), json!(access_token));
    AuthenticateRequest::new(AuthMethodId::new("access-token")).meta(meta)
}

/// `initialize` + `authenticate`: binds the connection to the test app.
async fn initialize_and_authenticate(cx: &ConnectionTo<Agent>, api_key: &str) {
    cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
        .block_task()
        .await
        .unwrap();
    cx.send_request(authenticate_request(api_key))
        .block_task()
        .await
        .unwrap();
}

/// `initialize` + `authenticate` + `session/load` claiming an existing session.
async fn initialize_and_authenticate_session(
    cx: &ConnectionTo<Agent>,
    api_key: &str,
    session_id: &str,
) {
    initialize_and_authenticate(cx, api_key).await;
    cx.send_request(LoadSessionRequest::new(
        SessionId::from(session_id.to_string()),
        std::env::temp_dir(),
    ))
    .block_task()
    .await
    .unwrap();
}

/// `initialize` + `authenticate` + `session/new`; returns the new session id.
async fn authenticate_and_new_session(cx: &ConnectionTo<Agent>, api_key: &str) -> SessionId {
    initialize_and_authenticate(cx, api_key).await;
    let new = cx
        .send_request(NewSessionRequest::new(std::env::temp_dir()))
        .block_task()
        .await
        .unwrap();
    new.session_id
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn initialize_advertises_minimal_capabilities() {
    let env = start_test_env(vec![]).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let init = cx
                .send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();

            // Protocol version 1.
            assert_eq!(init.protocol_version, ProtocolVersion::V1);

            // loadSession/session/list are advertised; promptCapabilities all false.
            let caps = &init.agent_capabilities;
            assert!(caps.load_session, "loadSession must be true");
            assert!(caps.session_capabilities.list.is_some());
            assert!(!caps.prompt_capabilities.image);
            assert!(!caps.prompt_capabilities.audio);
            assert!(!caps.prompt_capabilities.embedded_context);

            // Exactly one auth method: the access-token agent method.
            assert_eq!(init.auth_methods.len(), 1);
            match &init.auth_methods[0] {
                AuthMethod::Agent(method) => {
                    assert_eq!(&*method.id.0, "access-token");
                    assert_eq!(method.name, "Access token");
                }
                other => panic!("unexpected auth method: {other:?}"),
            }

            // session/new is gated until `authenticate`.
            let error = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.code.value(), -32000);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("unauthenticated"));

            // After authenticating, session/new returns fresh session ids.
            cx.send_request(authenticate_request(TEST_API_KEY))
                .block_task()
                .await
                .unwrap();
            let first = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            let second = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            assert!(!first.session_id.to_string().is_empty());
            assert_ne!(first.session_id, second.session_id);

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_streams_chunks_and_keeps_multi_turn_history() {
    let env = start_test_env(vec![
        Scripted::Text {
            chunks: vec!["Hello".into(), ", ".into(), "world!".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["second turn ok".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;

            // --- Turn 1: streaming + end_turn ---
            updates.lock().unwrap().clear();
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("hi")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "Hello, world!");

            // --- Turn 2: history from turn 1 is sent to the LLM ---
            updates.lock().unwrap().clear();
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("again")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "second turn ok");

            Ok(())
        })
    })
    .await;

    // The second LLM request must carry the full first turn.
    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let messages = requests[1]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[1], json!({ "role": "user", "content": "hi" }));
    assert_eq!(messages[2]["role"], "assistant");
    assert_eq!(messages[2]["content"], "Hello, world!");
    assert_eq!(messages[3], json!({ "role": "user", "content": "again" }));
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_interrupts_stream_and_reports_cancelled() {
    // 30 chunks at 150ms apart: plenty of time to cancel mid-stream.
    let env = start_test_env(vec![Scripted::Text {
        chunks: (0..30).map(|i| format!("chunk-{i} ")).collect(),
        chunk_delay_ms: 150,
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;

            // Kick the prompt off in a spawned task so this future can send
            // the cancel notification while the turn streams.
            let prompt_cx = cx.clone();
            let prompt_session_id = session_id.clone();
            let (tx, rx) = tokio::sync::oneshot::channel();
            cx.spawn(async move {
                let result = prompt_cx
                    .send_request(PromptRequest::new(
                        prompt_session_id.clone(),
                        vec![text_block("long running task")],
                    ))
                    .block_task()
                    .await;
                let _ = tx.send(result);
                Ok(())
            })
            .unwrap();

            // Let a couple of chunks through, then cancel.
            tokio::time::sleep(Duration::from_millis(400)).await;
            cx.send_notification(CancelNotification::new(session_id.clone()))
                .unwrap();

            let result = tokio::time::timeout(Duration::from_secs(10), rx)
                .await
                .expect("prompt response should arrive after cancel")
                .unwrap();
            let response = result.unwrap();
            // Cancellation must surface as stopReason "cancelled", not an error.
            assert_eq!(response.stop_reason, StopReason::Cancelled);

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_parallel_tools_preserves_a_complete_batch_for_the_next_prompt() {
    let (llm_base_url, mock) = start_mock_llm(vec![
        Scripted::ToolCall {
            calls: [
                ("call_done", "echo finished-tool"),
                ("call_interrupted", "sleep 30"),
            ]
            .map(|(id, command)| ScriptedCall {
                id: id.into(),
                name: "bash".into(),
                arguments: json!({ "command": command }).to_string(),
            })
            .into(),
            fragment_size: 8,
        },
        Scripted::Text {
            chunks: vec!["continued".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let ws_url = start_acp_server(store.clone()).await;

    connect_collecting(&ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let prompt = cx.send_request(PromptRequest::new(
                session_id.clone(),
                vec![text_block("run both tools")],
            ));
            tokio::time::timeout(Duration::from_secs(5), async {
                while tool_call_updates(&updates, "call_done").is_empty() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("first tool should finish before cancellation");

            let records = store
                .list_by_session("test", "test-subject", &session_id.0)
                .await
                .unwrap();
            assert_eq!(records.len(), 1, "no partial tool batch should be visible");
            cx.send_notification(CancelNotification::new(session_id.clone()))?;
            let response = tokio::time::timeout(Duration::from_secs(5), prompt.block_task())
                .await
                .expect("cancelled prompt should finish promptly")?;
            assert_eq!(response.stop_reason, StopReason::Cancelled);

            let continued = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("continue")]))
                .block_task()
                .await?;
            assert_eq!(continued.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    let requests = mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let messages = requests[1]["messages"].as_array().unwrap();
    let batch_start = messages
        .iter()
        .position(|msg| msg["tool_calls"].is_array())
        .unwrap();
    let batch = &messages[batch_start..batch_start + 4];
    for (index, id) in ["call_done", "call_interrupted"].into_iter().enumerate() {
        assert_eq!(batch[0]["tool_calls"][index]["id"], id);
        assert_eq!(batch[index + 1]["role"], "tool");
        assert_eq!(batch[index + 1]["tool_call_id"], id);
    }
    assert!(
        batch[1]["content"]
            .as_str()
            .unwrap()
            .contains("finished-tool")
    );
    assert!(
        batch[2]["content"]
            .as_str()
            .unwrap()
            .contains("result unknown")
    );
    assert_eq!(batch[3]["role"], "user");
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_band_error_chunk_is_reported_as_provider_error() {
    // Some providers fail *inside* a 200-OK SSE stream with {"error": ...}.
    // Ignoring it would surface as an empty "successful" reply.
    let env = start_test_env(vec![Scripted::ErrorChunk {
        message: "backend exploded".into(),
        code: "server_error".into(),
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), -32603);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("llm_error"));
            let message = error.message.to_string();
            assert!(
                message.contains("backend exploded"),
                "provider message is surfaced: {message}"
            );

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncated_stream_without_finish_reason_is_an_error() {
    // The provider sends some text, then the connection dies without [DONE]
    // or any finish_reason. A partial answer must not be stored as final.
    let env = start_test_env(vec![Scripted::Truncated {
        chunks: vec!["half an ".into(), "answer".into()],
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), -32603);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("llm_error"));
            assert!(
                error.message.to_string().contains("finish_reason"),
                "error explains the truncation: {}",
                error.message
            );

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finish_reason_length_is_reported_instead_of_storing_a_partial_answer() {
    // finish_reason=length means the reply was cut off by the token limit;
    // storing it as a normal end_turn would hide the failure.
    let env = start_test_env(vec![Scripted::TextWithFinish {
        chunks: vec!["cut off at ".into(), "the limit".into()],
        finish_reason: "length".into(),
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), -32603);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("llm_error"));
            assert!(
                error.message.to_string().contains("length"),
                "error names the finish reason: {}",
                error.message
            );

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_completion_does_not_run_tools() {
    for reason in ["length", "content_filter", "stop", "tool_calls"] {
        let mut body = String::new();
        if reason != "tool_calls" {
            body.push_str(&tool_call_start_event(0, "call_rejected", "bash"));
            body.extend(tool_call_argument_events(
                0,
                r#"{"command":"echo must-not-run"}"#,
                64,
            ));
        }
        body.push_str(&format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
        ));
        let env = start_test_env(vec![Scripted::Raw {
            status: 200,
            content_type: "text/event-stream",
            body,
        }])
        .await;

        connect_collecting(&env.ws_url, |cx, updates| {
            Box::pin(async move {
                let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
                let error = cx
                    .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                    .block_task()
                    .await
                    .unwrap_err();

                assert_eq!(error.data.unwrap()["reason"], "llm_error");
                assert!(error.message.contains(&format!("finish_reason={reason}")));
                assert!(tool_calls_with_status(&updates, ToolCallStatus::Pending).is_empty());
                assert!(tool_call_updates(&updates, "call_rejected").is_empty());
                Ok(())
            })
        })
        .await;
        assert_eq!(env.mock.requests.lock().unwrap().len(), 1);
    }
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_finish_reason_stop_ends_the_turn_normally() {
    // A provider that reports finish_reason=stop (no [DONE] reliance) must
    // still produce a clean end_turn.
    let env = start_test_env(vec![Scripted::TextWithFinish {
        chunks: vec!["complete ".into(), "answer".into()],
        finish_reason: "stop".into(),
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            updates.lock().unwrap().clear();
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "complete answer");

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rate_limit_maps_to_identifiable_jsonrpc_error() {
    // Two failures: the client retries the first 429 once, then surfaces the
    // second one with the provider's retryAfterMs intact.
    let env = start_test_env(vec![
        Scripted::Status {
            code: 429,
            retry_after_secs: Some(2),
        },
        Scripted::Status {
            code: 429,
            retry_after_secs: Some(2),
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("hi")],
                ))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), -32603);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("rate_limited"));
            assert_eq!(data["retryAfterMs"], json!(2000));

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rate_limit_is_retried_once_and_then_succeeds() {
    let env = start_test_env(vec![
        Scripted::Status {
            code: 429,
            retry_after_secs: None,
        },
        Scripted::Text {
            chunks: vec!["ok after retry".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            updates.lock().unwrap().clear();
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "ok after retry");
            Ok(())
        })
    })
    .await;
    assert_eq!(env.mock.requests.lock().unwrap().len(), 2);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_error_is_retried_once_and_then_succeeds() {
    let env = start_test_env(vec![
        Scripted::Status {
            code: 503,
            retry_after_secs: None,
        },
        Scripted::Text {
            chunks: vec!["recovered".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            updates.lock().unwrap().clear();
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "recovered");
            Ok(())
        })
    })
    .await;
    assert_eq!(env.mock.requests.lock().unwrap().len(), 2);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn llm_timeout_covers_response_headers() {
    // The provider accepts the request but takes 3s to send headers, while
    // the app's configured deadline is 1s. The prompt must fail at ~1s with
    // reason "timeout", not hang until the headers eventually arrive.
    let env =
        start_test_env_with_timeout(vec![Scripted::DelayHeaders { delay_ms: 3_000 }], 1).await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let start = tokio::time::Instant::now();
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), -32603);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("timeout"));
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "prompt ignored the configured LLM deadline"
            );

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn turn_deadline_caps_a_slow_streaming_reply() {
    // Each LLM call would fit its own 120s timeout; the whole turn only has
    // 700ms, so the slow stream must be cut off at that absolute deadline.
    let (llm_base_url, _mock) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["slow ".into(); 100],
        chunk_delay_ms: 200,
    }])
    .await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let limits = ServerLimits {
        turn_timeout: Duration::from_millis(700),
        ..ServerLimits::default()
    };
    let ws_url = start_acp_server_with_limits(store, limits).await;

    connect_collecting(&ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.data.unwrap()["reason"], "timeout");
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_are_executed_and_fed_back() {
    // The built-in `bash` tool runs server-side in the session's temporary
    // working directory; its stdout is fed back to the model.
    let env = start_test_env(vec![
        Scripted::ToolCall {
            calls: vec![ScriptedCall {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: json!({ "command": "echo hello from tool" }).to_string(),
            }],
            fragment_size: 5,
        },
        Scripted::Text {
            chunks: vec!["done via tool".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("use the bash tool")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "done via tool");

            // ACP progress reporting: the call is announced as `in_progress`
            // and completed with text content, so client SDKs can render it.
            let started = tool_calls_with_status(&updates, ToolCallStatus::InProgress);
            assert_eq!(started.len(), 1, "one tool_call announcement");
            let announced = &started[0];
            assert_eq!(announced.tool_call_id, ToolCallId::from("call_1"));
            assert_eq!(announced.name.as_deref(), Some("bash"));
            assert_eq!(announced.kind, ToolKind::Execute);
            assert_eq!(
                announced.raw_input.as_ref().unwrap()["command"],
                json!("echo hello from tool")
            );

            let updates_for_call = tool_call_updates(&updates, "call_1");
            assert_eq!(updates_for_call.len(), 1, "one completion update");
            let completion = &updates_for_call[0];
            assert_eq!(completion.fields.status, Some(ToolCallStatus::Completed));
            let contents = completion
                .fields
                .content
                .as_ref()
                .expect("completion has content");
            let rendered = serde_json::to_string(contents).unwrap_or_default();
            assert!(
                rendered.contains("hello from tool"),
                "completion carries the tool output: {rendered}"
            );
            Ok(())
        })
    })
    .await;

    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(
        requests.len(),
        2,
        "tool call must trigger a second LLM call"
    );
    for request in requests.iter() {
        assert_eq!(request["max_completion_tokens"], json!(4_096));
        assert!(request.get("max_tokens").is_none());
    }

    // First request advertised the built-in tools (sorted by name).
    let tools = requests[0]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["bash"]);

    // Second request carried the assistant tool-call + tool result messages.
    let messages = requests[1]["messages"].as_array().unwrap();
    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m["tool_calls"].is_array())
        .expect("assistant tool-call message");
    assert_eq!(assistant["tool_calls"][0]["id"], json!("call_1"));
    assert_eq!(
        assistant["tool_calls"][0]["function"]["name"],
        json!("bash")
    );

    let tool_result = messages
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool result message");
    assert_eq!(tool_result["tool_call_id"], json!("call_1"));
    assert!(
        tool_result["content"]
            .as_str()
            .unwrap()
            .contains("hello from tool"),
        "tool result should carry the command output, got: {tool_result}"
    );
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_tool_calls_are_fanned_out_and_reported() {
    // Two independent `bash` calls in a single LLM response: the
    // agent must fan them out in parallel and report both.
    let env = start_test_env(vec![
        Scripted::ToolCall {
            calls: vec![
                ScriptedCall {
                    id: "call_1".into(),
                    name: "bash".into(),
                    arguments: json!({ "command": "echo A" }).to_string(),
                },
                ScriptedCall {
                    id: "call_2".into(),
                    name: "bash".into(),
                    arguments: json!({ "command": "echo B" }).to_string(),
                },
            ],
            fragment_size: 7,
        },
        Scripted::Text {
            chunks: vec!["both done".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("run two commands")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "both done");

            // Both calls announced and completed over ACP.
            let started = tool_calls_with_status(&updates, ToolCallStatus::InProgress);
            let mut started_ids: Vec<String> = started
                .iter()
                .map(|tool_call| tool_call.tool_call_id.to_string())
                .collect();
            started_ids.sort();
            assert_eq!(started_ids, vec!["call_1", "call_2"]);
            for id in ["call_1", "call_2"] {
                let completions = tool_call_updates(&updates, id);
                assert_eq!(completions.len(), 1, "{id} completed exactly once");
                assert_eq!(
                    completions[0].fields.status,
                    Some(ToolCallStatus::Completed)
                );
            }
            Ok(())
        })
    })
    .await;

    // Both results were fed back to the LLM, in call order.
    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let messages = requests[1]["messages"].as_array().unwrap();
    let tool_results: Vec<_> = messages
        .iter()
        .filter(|message| message["role"] == "tool")
        .collect();
    assert_eq!(tool_results.len(), 2);
    let ids: Vec<&str> = tool_results
        .iter()
        .map(|message| message["tool_call_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["call_1", "call_2"]);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reasoning_chunks_are_forwarded_as_agent_thoughts() {
    let env = start_test_env(vec![Scripted::ReasoningThenText {
        reasoning: vec!["let me ".into(), "think".into()],
        chunks: vec!["answer".into()],
    }])
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("go")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(thoughts_text(&updates), "let me think");
            assert_eq!(chunks_text(&updates), "answer");
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn context_compression_retries_a_truncated_summary_and_reuses_the_checkpoint() {
    let long_reply = "detail ".repeat(600);
    let (llm_base_url, mock) = start_mock_llm(vec![
        Scripted::Text {
            chunks: vec![long_reply.clone()],
            chunk_delay_ms: 0,
        },
        Scripted::TextWithFinish {
            chunks: vec!["TRUNCATED SUMMARY".into()],
            finish_reason: "length".into(),
        },
        Scripted::Text {
            chunks: vec!["done".into()],
            chunk_delay_ms: 0,
        },
        // Compression retries before the third chat call.
        Scripted::Text {
            chunks: vec!["ROLLING SUMMARY".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["done2".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["done3".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    let mut spec = app_spec("test", TEST_API_KEY, &llm_base_url);
    spec.context_model_window = Some(4_096);
    spec.context_max_output_tokens = 768;
    let store = SqliteStore::memory();
    seed_apps(store.as_ref(), vec![spec]).await;
    let limits = ServerLimits {
        safety_margin_tokens: 64,
        token_budget: Some(1_500),
        max_turns: 16,
        compress_at_ratio: 0.2,
        summary_target_ratio: 0.1,
        summary_max_tokens: 100,
        ..ServerLimits::default()
    };
    let ws_url = start_acp_server_with_limits(store.clone(), limits).await;
    let env = TestEnv { ws_url, mock };

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let first = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("first question")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(first.stop_reason, StopReason::EndTurn);

            let second = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("second question")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(second.stop_reason, StopReason::EndTurn);
            let snapshot = store
                .snapshot("test", "test-subject", &session_id.0)
                .await
                .unwrap()
                .unwrap();
            assert!(snapshot.checkpoint.is_none());

            // The third turn retries compression and stores a valid checkpoint.
            let third = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("third question")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(third.stop_reason, StopReason::EndTurn);
            let fourth = cx
                .send_request(PromptRequest::new(
                    session_id,
                    vec![text_block("fourth question")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(fourth.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(
        requests.len(),
        6,
        "chat, failed summary, chat, summary, chat, chat"
    );
    for request in [&requests[0], &requests[2], &requests[4], &requests[5]] {
        assert_eq!(request["max_completion_tokens"], json!(768));
    }
    assert!(!requests[2].to_string().contains("TRUNCATED SUMMARY"));

    // The middle request is the summarization call: no tools, bounded output.
    let summary = &requests[3];
    assert_eq!(summary["max_completion_tokens"], json!(100));
    assert!(summary.get("max_tokens").is_none());
    assert!(summary["tools"].is_null());
    let summary_messages = summary["messages"].as_array().unwrap();
    assert_eq!(summary_messages[0]["role"], json!("system"));
    assert!(
        summary_messages[0]["content"]
            .as_str()
            .unwrap()
            .contains("compress")
    );
    assert!(
        summary_messages[1]["content"]
            .as_str()
            .unwrap()
            .contains("first question")
    );

    // The third chat sees the summary instead of the covered old turn.
    let messages = requests[4]["messages"].as_array().unwrap();
    assert!(
        messages.iter().any(|m| {
            m["role"] == json!("system")
                && m["content"]
                    .as_str()
                    .is_some_and(|c| c.contains("ROLLING SUMMARY"))
        }),
        "{messages:#?}"
    );
    assert!(
        !messages.iter().any(|m| m["content"] == json!(long_reply)),
        "covered assistant turn must not be resent"
    );
    assert!(
        messages
            .iter()
            .any(|m| m["content"] == json!("third question"))
    );

    // The fourth turn reuses the stored checkpoint: no new summary request, and the
    // summary is still injected.
    let fourth = requests[5]["messages"].as_array().unwrap();
    assert!(
        fourth.iter().any(|m| {
            m["role"] == json!("system")
                && m["content"]
                    .as_str()
                    .is_some_and(|c| c.contains("ROLLING SUMMARY"))
        }),
        "{fourth:#?}"
    );
    assert!(
        fourth
            .iter()
            .any(|m| m["content"] == json!("fourth question"))
    );
}

// ---------------------------------------------------------------------------
// Multi-tenancy: the authenticate gate
// ---------------------------------------------------------------------------

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unauthenticated_session_methods_are_rejected() {
    let env = start_test_env(vec![]).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();

            // prompt before authenticate: gated.
            let error = cx
                .send_request(PromptRequest::new(
                    SessionId::from("s1".to_string()),
                    vec![text_block("hi")],
                ))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.code.value(), -32000);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("unauthenticated"));

            // session/cancel before authenticate is a no-op (no turn to
            // cancel): it must not error the connection.
            cx.send_notification(CancelNotification::new(SessionId::from("s1".to_string())))
                .unwrap();

            // The connection still works after authenticating.
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            assert!(!session_id.to_string().is_empty());

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn authenticate_rejects_invalid_access_tokens() {
    let env = start_test_env(vec![]).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();

            // Malformed access token.
            let error = cx
                .send_request(authenticate_request_with_access_token("not-a-jwt"))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.code.value(), -32000);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("invalid_access_token"));

            // Missing access token (no `_meta`).
            let error = cx
                .send_request(AuthenticateRequest::new(AuthMethodId::new("access-token")))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("missing_access_token"));

            // Unknown method id.
            let mut meta = serde_json::Map::new();
            meta.insert(
                "accessToken".to_string(),
                json!(access_token_for(TEST_API_KEY)),
            );
            let error = cx
                .send_request(AuthenticateRequest::new(AuthMethodId::new("nope")).meta(meta))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("unknown_auth_method"));

            // The correct API key still works afterwards, and the response
            // confirms which app the connection bound to.
            let response = cx
                .send_request(authenticate_request(TEST_API_KEY))
                .block_task()
                .await
                .unwrap();
            let value = serde_json::to_value(&response).unwrap();
            assert_eq!(value["_meta"]["appId"], json!("test"));

            // A second authenticate on the same connection is rejected.
            let error = cx
                .send_request(authenticate_request(TEST_API_KEY))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("already_authenticated"));

            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sessions_are_isolated_between_apps() {
    let (base_url_a, mock_a) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["a1".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let (base_url_b, mock_b) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["b1".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let apps = vec![
        app_spec("app-a", "key-a", &base_url_a),
        app_spec("app-b", "key-b", &base_url_b),
    ];
    let store = SqliteStore::memory();
    seed_apps(store.as_ref(), apps).await;
    let ws_url = start_acp_server(store).await;

    // App A: create a session and run one turn.
    let session_id: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));
    let captured = session_id.clone();
    connect_collecting(&ws_url, move |cx, _updates| {
        let captured = captured.clone();
        Box::pin(async move {
            initialize_and_authenticate(&cx, "key-a").await;
            let new = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            *captured.lock().unwrap() = Some(new.session_id.clone());
            let response = cx
                .send_request(PromptRequest::new(
                    new.session_id,
                    vec![text_block("hello a")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;
    let session_id = session_id.lock().unwrap().clone().expect("captured");

    // App B: the same session id is not found — the (app, session) namespace
    // makes cross-app access structurally impossible.
    connect_collecting(&ws_url, move |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, "key-b").await;
            let error = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("hello b")],
                ))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.code.value(), -32002);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("session_not_found"));

            // App B's own session works and hits the B mock.
            let new = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            let response = cx
                .send_request(PromptRequest::new(
                    new.session_id,
                    vec![text_block("hello b")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    // Each mock saw exactly its own app's traffic.
    assert_eq!(mock_a.requests.lock().unwrap().len(), 1);
    assert_eq!(mock_b.requests.lock().unwrap().len(), 1);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_survives_reconnect() {
    let env = start_test_env(vec![
        Scripted::Text {
            chunks: vec!["first".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["second".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;

    // Connection 1: create a session, run one turn, disconnect.
    let session_id: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));
    let captured = session_id.clone();
    connect_collecting(&env.ws_url, move |cx, _updates| {
        let captured = captured.clone();
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            *captured.lock().unwrap() = Some(session_id.clone());
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("turn one")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;
    // The scenario finished: connection 1 is torn down. The session lives on
    // in the process-level registry (there is no TTL/GC in this service).

    // Connection 2: authenticate fresh, reuse the session by id.
    let session_id = session_id.lock().unwrap().clone().expect("captured");
    let claimed = session_id.0.to_string();
    connect_collecting(&env.ws_url, move |cx, _updates| {
        let claimed = claimed.clone();
        Box::pin(async move {
            initialize_and_authenticate_session(&cx, TEST_API_KEY, &claimed).await;
            let response = cx
                .send_request(PromptRequest::new(session_id, vec![text_block("turn two")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    // The second turn saw the first turn's history.
    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let messages = requests[1]["messages"].as_array().unwrap();
    // system + user1 + assistant1 + user2
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1]["content"], json!("turn one"));
    assert_eq!(messages[2]["content"], json!("first"));
    assert_eq!(messages[3]["content"], json!("turn two"));
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_history_survives_a_server_restart() {
    let (llm_base_url, mock) = start_mock_llm(vec![
        Scripted::Text {
            chunks: vec!["first answer".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["second answer".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    let apps = vec![app_spec("test", TEST_API_KEY, &llm_base_url)];
    let db_dir = tempfile::tempdir().unwrap();
    let db_path = db_dir.path().join("sessions.db");
    let saved_id: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));

    connect_collecting(
        &start_acp_server_with_db(db_path.clone(), apps.clone()).await,
        |cx, _| {
            let saved = saved_id.clone();
            Box::pin(async move {
                let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
                let response = cx
                    .send_request(PromptRequest::new(
                        session_id.clone(),
                        vec![text_block("first question")],
                    ))
                    .block_task()
                    .await
                    .unwrap();
                assert_eq!(response.stop_reason, StopReason::EndTurn);
                *saved.lock().unwrap() = Some(session_id);
                Ok(())
            })
        },
    )
    .await;

    // One `model` column: request-side rows use the configured model, the
    // assistant row uses the model reported in the provider's SSE response.
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let rows: Vec<(String, Option<String>)> = conn
            .prepare("SELECT role, model FROM message ORDER BY seq")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], ("user".into(), Some("mock-model".into())));
        assert_eq!(
            rows[1],
            ("assistant".into(), Some("mock-served-model".into()))
        );
    }

    // A fresh process-level registry over the same SQLite file.
    // The app row already exists in the DB; do not seed it again.
    connect_collecting(&start_acp_server_with_db(db_path, vec![]).await, |cx, _| {
        let saved = saved_id.clone();
        Box::pin(async move {
            let session_id = saved
                .lock()
                .unwrap()
                .clone()
                .expect("session id from first run");
            initialize_and_authenticate_session(&cx, TEST_API_KEY, &session_id.0).await;
            let response = cx
                .send_request(PromptRequest::new(
                    session_id,
                    vec![text_block("second question")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    let requests = mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2, "both turns reached the LLM");
    let messages = requests[1]["messages"].as_array().unwrap();
    assert!(
        messages
            .iter()
            .any(|message| message["content"] == json!("first answer")),
        "the restarted server must replay the first turn: {messages:?}"
    );
}

fn user_chunks_text(updates: &Updates) -> String {
    updates
        .lock()
        .unwrap()
        .iter()
        .filter_map(|notification| match &notification.update {
            SessionUpdate::UserMessageChunk(chunk) => match &chunk.content {
                ContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_list_returns_the_apps_sessions() {
    let env = start_test_env(vec![]).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            let first = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            let second = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;

            let listed = cx
                .send_request(ListSessionsRequest::new())
                .block_task()
                .await
                .unwrap();
            let ids: Vec<_> = listed
                .sessions
                .iter()
                .map(|info| &info.session_id)
                .collect();
            // Newest-created first; the list never reorders on activity.
            assert_eq!(ids, vec![&second, &first]);
            assert!(listed.next_cursor.is_none());
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_list_paginates_by_session_id_cursor() {
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, "http://127.0.0.1:9/v1")],
    )
    .await;
    for id in [
        "019a0000-0000-7000-8000-000000000001",
        "019a0000-0000-7000-8000-000000000002",
        "019a0000-0000-7000-8000-000000000003",
    ] {
        store.create("test", "test-subject", id).await.unwrap();
    }

    let first = store
        .list_sessions("test", "test-subject", None, 2)
        .await
        .unwrap();
    assert_eq!(
        first
            .iter()
            .map(|row| row.session_id.as_str())
            .collect::<Vec<_>>(),
        vec![
            "019a0000-0000-7000-8000-000000000003",
            "019a0000-0000-7000-8000-000000000002",
        ]
    );
    let second = store
        .list_sessions(
            "test",
            "test-subject",
            Some("019a0000-0000-7000-8000-000000000002"),
            2,
        )
        .await
        .unwrap();
    assert_eq!(
        second
            .iter()
            .map(|row| row.session_id.as_str())
            .collect::<Vec<_>>(),
        vec!["019a0000-0000-7000-8000-000000000001"]
    );
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_load_replays_history_and_keeps_the_binding() {
    let env = start_test_env(vec![
        Scripted::Text {
            chunks: vec!["first answer".into()],
            chunk_delay_ms: 0,
        },
        Scripted::Text {
            chunks: vec!["second answer".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            cx.send_request(PromptRequest::new(
                session_id.clone(),
                vec![text_block("first question")],
            ))
            .block_task()
            .await
            .unwrap();

            updates.lock().unwrap().clear();
            cx.send_request(LoadSessionRequest::new(
                session_id.clone(),
                std::env::temp_dir(),
            ))
            .block_task()
            .await
            .unwrap();
            assert_eq!(user_chunks_text(&updates), "first question");
            assert_eq!(chunks_text(&updates), "first answer");

            // The loaded session is still the bound one: a prompt continues it
            // without needing session/new.
            updates.lock().unwrap().clear();
            cx.send_request(PromptRequest::new(
                session_id,
                vec![text_block("second question")],
            ))
            .block_task()
            .await
            .unwrap();
            assert!(chunks_text(&updates).contains("second answer"));
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_load_replays_tool_calls_and_their_results() {
    // An assistant message that only requests a tool has empty text. Replay
    // must still emit the ToolCall and the matching completed ToolCallUpdate.
    let env = start_test_env(vec![
        Scripted::ToolCall {
            calls: vec![ScriptedCall {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: r#"{"command":"echo hi"}"#.into(),
            }],
            fragment_size: 8,
        },
        Scripted::Text {
            chunks: vec!["done".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            cx.send_request(PromptRequest::new(
                session_id.clone(),
                vec![text_block("run a tool")],
            ))
            .block_task()
            .await
            .unwrap();

            updates.lock().unwrap().clear();
            cx.send_request(LoadSessionRequest::new(session_id, std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();

            let calls = tool_calls_with_status(&updates, ToolCallStatus::InProgress);
            assert!(
                calls
                    .iter()
                    .any(|call| call.name.as_deref() == Some("bash")),
                "the tool request must be replayed: {calls:?}"
            );
            let results = tool_call_updates(&updates, "call_1");
            assert!(
                results
                    .iter()
                    .any(|update| update.fields.status == Some(ToolCallStatus::Completed)),
                "the matching tool result must be replayed: {results:?}"
            );
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_model_window_is_discovered_from_models_endpoint() {
    let (llm_base_url, mock) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["ok".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let store = SqliteStore::memory();
    let mut app = app_spec("test", TEST_API_KEY, &llm_base_url);
    // No stored window: it must be discovered from /v1/models at authenticate.
    app.context_model_window = None;
    seed_apps(store.as_ref(), vec![app]).await;
    let ws_url = start_acp_server(store).await;

    connect_collecting(&ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            let session = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap();
            // The mock reports 8192 tokens. A 9000-token turn would fit the
            // 128K fallback but must overflow with the discovered window.
            let error = cx
                .send_request(PromptRequest::new(
                    session.session_id,
                    vec![text_block(&"word ".repeat(9_000))],
                ))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("context_overflow"));
            Ok(())
        })
    })
    .await;

    assert_eq!(mock.model_requests.load(Ordering::SeqCst), 1);

    // A second connection reuses the cached discovery result.
    connect_collecting(&ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            Ok(())
        })
    })
    .await;
    assert_eq!(mock.model_requests.load(Ordering::SeqCst), 1);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_load_is_rejected_while_another_connection_holds_it() {
    let env = start_test_env(vec![Scripted::Text {
        chunks: vec!["answer".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let (owner_tx, owner_rx) = tokio::sync::oneshot::channel::<SessionId>();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

    let owner = tokio::spawn({
        let ws_url = env.ws_url.clone();
        async move {
            connect_collecting(&ws_url, |cx, _updates| {
                Box::pin(async move {
                    let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
                    let _ = owner_tx.send(session_id);
                    let _ = release_rx.await;
                    Ok(())
                })
            })
            .await;
        }
    });

    let session_id = owner_rx.await.expect("owner created a session");
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            let error = cx
                .send_request(LoadSessionRequest::new(session_id, std::env::temp_dir()))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("session_in_use"));
            Ok(())
        })
    })
    .await;
    let _ = release_tx.send(());
    owner.await.unwrap();
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_delete_soft_deletes_and_hides_the_session() {
    let env = start_test_env(vec![]).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            let first = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            let second = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;

            cx.send_request(DeleteSessionRequest::new(first.clone()))
                .block_task()
                .await
                .unwrap();
            let listed = cx
                .send_request(ListSessionsRequest::new())
                .block_task()
                .await
                .unwrap();
            assert_eq!(listed.sessions.len(), 1);
            assert_eq!(listed.sessions[0].session_id, second);

            let error = cx
                .send_request(LoadSessionRequest::new(first, std::env::temp_dir()))
                .block_task()
                .await
                .unwrap_err();
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("session_not_found"));
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_delete_rejects_a_running_turn_until_it_finishes() {
    let env = start_test_env(vec![Scripted::Text {
        chunks: vec!["working ".into(); 50],
        chunk_delay_ms: 200,
    }])
    .await;
    connect_collecting(&env.ws_url, |cx, updates| {
        let ws_url = env.ws_url.clone();
        Box::pin(async move {
            let session_id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let prompt = cx.send_request(PromptRequest::new(
                session_id.clone(),
                vec![text_block("start a long reply")],
            ));
            tokio::time::timeout(Duration::from_secs(3), async {
                while chunks_text(&updates).is_empty() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("prompt should start streaming");

            let error = cx
                .send_request(DeleteSessionRequest::new(session_id.clone()))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(error.data.unwrap()["reason"], "turn_in_progress");

            connect_collecting(&ws_url, |other, _| {
                let session_id = session_id.clone();
                Box::pin(async move {
                    initialize_and_authenticate(&other, TEST_API_KEY).await;
                    let error = other
                        .send_request(DeleteSessionRequest::new(session_id))
                        .block_task()
                        .await
                        .unwrap_err();
                    assert_eq!(error.data.unwrap()["reason"], "turn_in_progress");
                    Ok(())
                })
            })
            .await;

            cx.send_notification(CancelNotification::new(session_id.clone()))?;
            let result = tokio::time::timeout(Duration::from_secs(3), prompt.block_task())
                .await
                .expect("cancelled prompt should finish promptly")?;
            assert_eq!(result.stop_reason, StopReason::Cancelled);
            cx.send_request(DeleteSessionRequest::new(session_id))
                .block_task()
                .await?;
            Ok(())
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_broken_app_row_does_not_block_other_tenants() {
    // Write a malformed row straight into SQLite: `create-app` would reject it,
    // but an operator or a bad migration can still produce one. Looking up an
    // unrelated, valid app must not validate the whole table.
    let (llm_base_url, _mock) = start_mock_llm(vec![]).await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let mut broken = app_spec("broken", "broken-key", &llm_base_url);
    broken.llm_base_url = String::new();
    store.insert_app(broken).await.unwrap();
    let ws_url = start_acp_server(store).await;
    let http_base = ws_url.replacen("ws://", "http://", 1);
    let client = reqwest::Client::new();

    // The valid tenant still exchanges its key and authenticates over ACP.
    let response = client
        .post(format!("{http_base}/api/access_token"))
        .json(&json!({ "app_key": TEST_API_KEY, "subject": "browser-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert!(body["access_token"].as_str().is_some());

    connect_collecting(&ws_url, |cx, _updates| {
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            Ok(())
        })
    })
    .await;

    // Only the broken app's own lookup fails.
    let response = client
        .post(format!("{http_base}/api/access_token"))
        .json(&json!({ "app_key": "broken-key", "subject": "browser-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        reqwest::StatusCode::INTERNAL_SERVER_ERROR
    );
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"], json!("apps_file_error"));
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn access_token_endpoint_exchanges_the_app_key_for_a_jwt() {
    let env = start_test_env(vec![]).await;
    let http_base = env.ws_url.replacen("ws://", "http://", 1);
    let client = reqwest::Client::new();
    let url = format!("{http_base}/api/access_token");

    // The app key is accepted server-to-server and never returned.
    let response = client
        .post(&url)
        .json(&json!({ "app_key": TEST_API_KEY, "subject": "browser-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    let access_token = body["access_token"].as_str().expect("access_token");
    assert!(body["expires_at"].as_i64().unwrap() > 0);
    assert!(body.get("app_key").is_none());
    let claims = verify_access_token(DEV_JWT_SECRET, access_token).unwrap();
    assert_eq!(claims.app_id, "test");
    assert_eq!(claims.sub, "browser-1");

    // A wrong app key gets a 401 and no token.
    let response = client
        .post(&url)
        .json(&json!({ "app_key": "wrong-key", "subject": "browser-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"], json!("invalid_app_key"));
    assert!(body.get("access_token").is_none());
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn app_info_endpoint_returns_app_table_settings() {
    let env = start_test_env(vec![]).await;
    let http_base = env.ws_url.replacen("ws://", "http://", 1);
    let client = reqwest::Client::new();
    let url = format!("{http_base}/api/app");

    let response = client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"], json!("missing_access_token"));

    let response = client
        .get(&url)
        .bearer_auth(access_token_for(TEST_API_KEY))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["app_id"], json!("test"));
    assert_eq!(body["model"], json!("mock-model"));
    assert_eq!(body["context_model_window"], json!(32_768));
    assert_eq!(body["context_max_output_tokens"], json!(4_096));
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn app_info_reports_an_auto_window_as_null() {
    let (llm_base_url, _mock) = start_mock_llm(vec![]).await;
    let store = SqliteStore::memory();
    let mut app = app_spec("test", TEST_API_KEY, &llm_base_url);
    app.context_model_window = None;
    seed_apps(store.as_ref(), vec![app]).await;
    let ws_url = start_acp_server(store).await;
    let http_base = ws_url.replacen("ws://", "http://", 1);

    let response = reqwest::Client::new()
        .get(format!("{http_base}/api/app"))
        .bearer_auth(access_token_for(TEST_API_KEY))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["model"], json!("mock-model"));
    assert!(body["context_model_window"].is_null());
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ephemeral_sessions_are_dropped_when_the_owner_disconnects() {
    let (llm_base_url, _mock) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["ok".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let store = SqliteStore::memory();
    let mut app = app_spec("test", TEST_API_KEY, &llm_base_url);
    app.persistent_session = false;
    seed_apps(store.as_ref(), vec![app]).await;
    let ws_url = start_acp_server(store).await;
    let saved: Arc<Mutex<Option<SessionId>>> = Arc::new(Mutex::new(None));

    connect_collecting(&ws_url, |cx, _updates| {
        let saved = saved.clone();
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            let session = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            *saved.lock().unwrap() = Some(session.clone());
            cx.send_request(PromptRequest::new(session, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            Ok(())
        })
    })
    .await;

    let dropped = saved.lock().unwrap().clone().unwrap();
    connect_collecting(&ws_url, |cx, _updates| {
        let dropped = dropped.clone();
        Box::pin(async move {
            initialize_and_authenticate(&cx, TEST_API_KEY).await;
            // The watcher releases the owner asynchronously; retry briefly.
            for _ in 0..20 {
                let infos = cx
                    .send_request(ListSessionsRequest::new())
                    .block_task()
                    .await
                    .unwrap();
                if infos.sessions.iter().all(|info| info.session_id != dropped) {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            panic!("ephemeral session survived its owner's disconnect");
        })
    })
    .await;
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completion_endpoint_proxies_provider_responses_verbatim() {
    let completion = json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "Hello" },
            "finish_reason": "stop",
        }],
        "usage": { "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6 },
    })
    .to_string();
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n";
    let rate_limit =
        json!({"error": {"message": "slow down", "type": "rate_limit_error"}}).to_string();
    let env = start_test_env(vec![
        Scripted::Raw {
            status: 200,
            content_type: "application/json",
            body: completion.clone(),
        },
        Scripted::Raw {
            status: 200,
            content_type: "application/json",
            body: completion.clone(),
        },
        Scripted::Raw {
            status: 200,
            content_type: "text/event-stream",
            body: sse.to_string(),
        },
        Scripted::Raw {
            status: 429,
            content_type: "application/json",
            body: rate_limit.clone(),
        },
    ])
    .await;
    let http_base = env.ws_url.replacen("ws://", "http://", 1);
    let url = format!("{http_base}/api/v1/chat/completions");
    let client = reqwest::Client::new();
    let jwt = format!("Bearer {}", access_token_for(TEST_API_KEY));

    // 1. A complete request is forwarded unchanged, with the provider's key
    //    instead of the caller's JWT.
    let response = client
        .post(&url)
        .header("Authorization", &jwt)
        .json(&json!({
            "model": "client-model",
            "messages": [{ "role": "user", "content": "say hello" }],
            "max_completion_tokens": 32,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), completion);

    // 2. A missing model is filled in from the app configuration.
    let response = client
        .post(&url)
        .header("Authorization", &jwt)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), completion);

    // 3. SSE streams are relayed byte-for-byte, never parsed or reassembled.
    let response = client
        .post(&url)
        .header("Authorization", &jwt)
        .json(&json!({
            "model": "mock-model",
            "messages": [{ "role": "user", "content": "title" }],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert_eq!(response.text().await.unwrap(), sse);

    // 4. Provider errors keep their status and body.
    let response = client
        .post(&url)
        .header("Authorization", &jwt)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.text().await.unwrap(), rate_limit);

    {
        let requests = env.mock.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        assert_eq!(requests[0]["model"], json!("client-model"));
        assert_eq!(requests[0]["max_completion_tokens"], json!(32));
        assert_eq!(requests[1]["model"], json!("mock-model"));
        assert_eq!(requests[2]["stream"], json!(true));
    }
    {
        let auth = env.mock.auth_headers.lock().unwrap();
        assert_eq!(auth.len(), 4);
        for value in auth.iter() {
            assert_eq!(value.as_deref(), Some("Bearer test-key"));
        }
    }

    let missing = client
        .post(&url)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), reqwest::StatusCode::UNAUTHORIZED);
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_response_carries_standard_usage_and_model() {
    let env = start_test_env(vec![Scripted::TextWithUsage {
        chunks: vec!["ok".into()],
        input_tokens: 11,
        output_tokens: 3,
    }])
    .await;
    connect_collecting(&env.ws_url, |cx, _| {
        Box::pin(async move {
            let id = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let res = cx
                .send_request(PromptRequest::new(id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            let value = serde_json::to_value(&res).unwrap();
            assert_eq!(value["usage"]["inputTokens"], json!(11));
            assert_eq!(value["usage"]["outputTokens"], json!(3));
            assert_eq!(value["usage"]["totalTokens"], json!(14));
            assert_eq!(value["_meta"]["model"], json!("mock-served-model"));
            Ok(())
        })
    })
    .await;
}

// ---------------------------------------------------------------------------
// Deployment integration: external app resolver + public-key tokens
// ---------------------------------------------------------------------------

/// A fixture standing in for the closed-source deployment's `AppResolver`.
/// It has no local app table and never participates in token issuance.
#[derive(Clone)]
struct ExternalApps {
    row: Arc<Mutex<Option<AppRow>>>,
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl harness_agent::store::AppResolver for ExternalApps {
    async fn app_by_id(
        &self,
        auth: &harness_agent::auth::AuthContext,
    ) -> harness_agent::store::Result<Option<AppRow>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self
            .row
            .lock()
            .unwrap()
            .clone()
            .filter(|row| row.id == auth.app_id))
    }
}

// Fixed test keypair: only the public half is given to the agent.
const TEST_PRIVATE_PEM: &[u8] = br#"-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCp2kCc87KX8gAv
41j9emQrNjx+Bb4h1YLOiP0Wz5BfrEfjUag++w9dfDcZzK7+Q6JRycx7tMPpnHkO
qgF99wYwyCY6QsknbQAPNb815Kx46WkRVxrVFYwZPILgyYdlozkUXyC1x/5no+yE
hf7cNftrhkWvCCQG1FAyawdrjcdCoueQpAEoSTU+L13PoDRu62A4uat8TET285PF
X3sLEPRd43IRpRenA59UrThuFR7LQFxc4JBBf1NQQdb+34VRXjTLOe7OXsfyab6n
2jF+pGc4HV8DAWAWErId77LwFHWQpasca5LVIm8Gfz4rNqoNaFvYDcaMfcBsNpmM
xNZDtoOxAgMBAAECggEAF1zob05L/f9xDCU6697GYXU729/BV9kM/Yi1O0qAotBJ
MRjdyg/xfJvl3lwbo+i8roBR6qAiJIN72UsEGoX8aYBWVcQy9APXsr/jVa/nE1iT
talkDPRCSYRbwjymLZJGeylcj/R651mSYmYl+LdKJm+ZLSqy/ed9QnobUq11P5J7
8QE0+t3pYwHULvRP3Z5+9FvZtpZ3EJ+RE9Jwx/nYZPiqejzXhEAfBvMRKOBE/d/C
jb1hpcMMbxNd0hVnIbuNvRH7c2K9OXwMBmrgHDR9D0LpH5d7FO0BGZFV7Ewjd/pk
E4O3DGAfVu/jsASm6DwAcu+cAQbxLNKmDW8MJx4s2QKBgQDss7oq9UDouFprU3CM
pz//JK9jWDcexqjUXbSo0VYGQKPLsVJWGD+KbqRfP1iNt1AVABKlob0FSWrkGypy
7HZmeMwA9DaFbQjiy2gkI3sSwsiyVBSnon1dCVCGv7NTLo6Z6b9zEt47w3DBOG1t
i/wxczWAbA6MVOKxx91tyf3CjQKBgQC3s0p6V3iUhAldo7eehiETU6ilIlwDhoj6
SvSnpN/3OKMwU11I5zlU+mwR/upK2AY/SHkFlaS8dzgL/s65VP84szER816ybxPi
R70Uqp5BBsopx4sb+jRzEUloqQPsGINZj3w2s9Ihe5BAmpHyO2TZBO00mc/aSXTZ
82sMO1lOtQKBgFYwu8GYvKIBPyuFnp4Y6LzHZvYN0URrol5yIK64S1LLhtlNIGYp
PjnyP/hO4Lf54DdFZ4TYeDPMoBefrL1cTWDS67YNNy0unuW2m51NLiuOsfX9l+fS
y0NteN0YQPwxH8v7ybLlU/b/G7fADFiveI2pHfo9Xq7K2iFSXdb0jmqhAoGBAI1h
cNW90nDDOg4WfbCE3JnqTiZhzl1sQqoX3DnWPAUiUv5Ter0sMETFwz0KazmVDyHP
Xk09AZ+HRdx9jI646wCxcPe2zdAYiz4hJlXshoXXeuoyyE6M/6b7y/q/8ePYbecU
9m2HchcQ6VG/ZMoAijo4f3N3WbBPzp4bqOyuFKrtAoGAYNpkagaV8evIHAL9i9wD
QsV4Y6UDNLLh97a+2X97AiYS+sdoSpq+C8JgMEIumt5sqSMlAe78b+BtZgzvk0oK
xJ8NMtdGWoTT/uFW0Yvk1/M6q7YQO8CWb9fPVvVa/2++7AdxFfElK0XldbDjAOWh
0zwYeCuB4Z4D7+Zml6oloGw=
-----END PRIVATE KEY-----"#;

const TEST_PUBLIC_PEM: &[u8] = br#"-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAqdpAnPOyl/IAL+NY/Xpk
KzY8fgW+IdWCzoj9Fs+QX6xH41GoPvsPXXw3Gcyu/kOiUcnMe7TD6Zx5DqoBffcG
MMgmOkLJJ20ADzW/NeSseOlpEVca1RWMGTyC4MmHZaM5FF8gtcf+Z6PshIX+3DX7
a4ZFrwgkBtRQMmsHa43HQqLnkKQBKEk1Pi9dz6A0butgOLmrfExE9vOTxV97CxD0
XeNyEaUXpwOfVK04bhUey0BcXOCQQX9TUEHW/t+FUV40yznuzl7H8mm+p9oxfqRn
OB1fAwFgFhKyHe+y8BR1kKWrHGuS1SJvBn8+KzaqDWhb2A3GjH3AbDaZjMTWQ7aD
sQIDAQAB
-----END PUBLIC KEY-----"#;

#[derive(serde::Serialize)]
struct ExternalClaims {
    sub: String,
    app_id: String,
    iat: i64,
    exp: i64,
    iss: &'static str,
    aud: &'static str,
}

/// Tokens in this test are minted by the "internal service", not by the agent.
fn external_token(app_id: &str, subject: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let claims = ExternalClaims {
        sub: subject.into(),
        app_id: app_id.into(),
        iat: now,
        exp: now + 600,
        iss: "internal-service",
        aud: "harness-agent",
    };
    jsonwebtoken::encode(
        &jsonwebtoken::Header::new(jsonwebtoken::Algorithm::RS256),
        &claims,
        &jsonwebtoken::EncodingKey::from_rsa_pem(TEST_PRIVATE_PEM).unwrap(),
    )
    .unwrap()
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_resolver_and_public_key_tokens_work_end_to_end() {
    let (llm_base_url, _mock) = start_mock_llm(vec![Scripted::Text {
        chunks: vec!["external ok".into()],
        chunk_delay_ms: 0,
    }])
    .await;
    let resolver = ExternalApps {
        row: Arc::new(Mutex::new(Some(AppRow {
            id: "external-app".into(),
            // No local API key: the deployment's service owns authentication.
            api_key: String::new(),
            llm_base_url,
            llm_model: Some("mock-model".into()),
            llm_api_key: "test-key".into(),
            system_prompt: None,
            context_model_window: Some(32_768),
            context_max_output_tokens: 4_096,
            persistent_session: true,
        }))),
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let verifier = harness_agent::auth::AsymmetricVerifier::rs256(TEST_PUBLIC_PEM)
        .unwrap()
        .with_issuer("internal-service")
        .with_audience("harness-agent");
    let server = ServerCtx::with_stores(
        Arc::new(resolver.clone()),
        SqliteStore::memory(),
        ServerLimits::default(),
        Arc::new(verifier),
    );
    let ws_url = spawn_acp_server(server).await;

    let token = external_token("external-app", "subject-1");
    connect_collecting(&ws_url, |cx, _| {
        let token = token.clone();
        Box::pin(async move {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();
            cx.send_request(authenticate_request_with_access_token(&token))
                .block_task()
                .await
                .unwrap();
            let id = cx
                .send_request(NewSessionRequest::new(std::env::temp_dir()))
                .block_task()
                .await
                .unwrap()
                .session_id;
            let res = cx
                .send_request(PromptRequest::new(id, vec![text_block("hi")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(res.stop_reason, StopReason::EndTurn);
            Ok(())
        })
    })
    .await;

    assert!(resolver.calls.load(Ordering::SeqCst) >= 1);

    // Public-key deployments cannot issue tokens locally.
    let http_base = ws_url.replacen("ws://", "http://", 1);
    let response = reqwest::Client::new()
        .post(format!("{http_base}/api/access_token"))
        .json(&json!({ "app_key": "anything", "subject": "subject-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
}

// ---------------------------------------------------------------------------
// Deployment integration: replacing the built-in tool and execution backend
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RecordingBackend {
    commands: Arc<Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl harness_agent::execution::ExecutionBackend for RecordingBackend {
    async fn execute(
        &self,
        command: &str,
        _cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<harness_agent::execution::ExecutionOutput, String> {
        self.commands.lock().unwrap().push(command.to_string());
        Ok(harness_agent::execution::ExecutionOutput {
            exit_code: Some(0),
            stdout: "sandbox-ok".into(),
            stderr: String::new(),
        })
    }
}

/// A deployment-owned tool: it routes work to the injected backend instead of
/// using the unsandboxed built-in `bash`.
#[derive(Debug)]
struct RuntimeTool;

#[async_trait::async_trait]
impl harness_agent::tool::Tool for RuntimeTool {
    fn name(&self) -> &str {
        "runtime"
    }

    fn description(&self) -> &str {
        "Run a job in the deployment's sandbox."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "script": { "type": "string" } },
            "required": ["script"],
        })
    }

    async fn execute(
        &self,
        arguments: Value,
        ctx: &harness_agent::tool::AppContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<harness_agent::tool::ToolResult, String> {
        let script = arguments
            .get("script")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing script".to_string())?;
        let output = ctx.execution.execute(script, cancellation).await?;
        Ok(harness_agent::tool::ToolResult::text(format!(
            "sandbox:{}:{}",
            output.exit_code.unwrap_or(-1),
            output.stdout.trim()
        )))
    }
}

#[derive(Debug)]
struct RuntimeToolFactory;

#[async_trait::async_trait]
impl harness_agent::tool::ToolFactory for RuntimeToolFactory {
    async fn build(
        &self,
        _app: &harness_agent::tool::AppBinding,
    ) -> Result<harness_agent::tool::ToolRegistry, String> {
        let mut registry = harness_agent::tool::ToolRegistry::new();
        registry.register(Arc::new(RuntimeTool));
        Ok(registry)
    }
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn custom_tool_factory_and_execution_backend_replace_builtin_bash() {
    let (llm_base_url, mock) = start_mock_llm(vec![
        Scripted::ToolCall {
            calls: vec![ScriptedCall {
                id: "call_runtime".into(),
                name: "runtime".into(),
                arguments: json!({ "script": "run-in-sandbox" }).to_string(),
            }],
            fragment_size: 5,
        },
        Scripted::Text {
            chunks: vec!["done via sandbox".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let backend = RecordingBackend::default();
    let server = ServerCtx::with_store(store)
        .with_execution(Arc::new(backend.clone()))
        .with_tool_factory(Arc::new(RuntimeToolFactory));
    let ws_url = spawn_acp_server(server).await;

    connect_collecting(&ws_url, |cx, updates| {
        Box::pin(async move {
            let session = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let response = cx
                .send_request(PromptRequest::new(session, vec![text_block("use runtime")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "done via sandbox");
            let started = tool_calls_with_status(&updates, ToolCallStatus::InProgress);
            assert_eq!(started.len(), 1);
            assert_eq!(started[0].name.as_deref(), Some("runtime"));
            Ok(())
        })
    })
    .await;

    assert_eq!(*backend.commands.lock().unwrap(), vec!["run-in-sandbox"]);
    let requests = mock.requests.lock().unwrap();
    let tools = requests[0]["tools"]
        .as_array()
        .expect("tools are advertised");
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["runtime"], "built-in bash is not advertised");
}

// ---------------------------------------------------------------------------
// Deployment integration: MCP-backed tools through the full ACP turn loop
// ---------------------------------------------------------------------------

async fn mcp_echo_handler(axum::Json(request): axum::Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let method = request
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    if method.starts_with("notifications/") {
        return axum::http::StatusCode::ACCEPTED.into_response();
    }
    let result = match method {
        "initialize" => json!({
            "protocolVersion": "2025-11-25",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "mock-mcp", "version": "1.0.0" },
        }),
        "tools/list" => json!({ "tools": [{
            "name": "remote-echo",
            "description": "Echo the text through the remote MCP service",
            "inputSchema": {
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"],
            },
        }] }),
        "tools/call" => {
            let text = request["params"]["arguments"]["text"]
                .as_str()
                .unwrap_or_default();
            json!({ "content": [{ "type": "text", "text": format!("remote:{text}") }] })
        }
        _ => {
            return (
                axum::http::StatusCode::OK,
                axum::Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": "method not found" },
                })),
            )
                .into_response();
        }
    };
    (
        axum::http::StatusCode::OK,
        axum::Json(json!({ "jsonrpc": "2.0", "id": id, "result": result })),
    )
        .into_response()
}

async fn start_mock_mcp() -> String {
    let app = Router::new().route("/mcp", post(mcp_echo_handler));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}/mcp")
}

#[serial]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_tools_are_advertised_and_results_fed_back() {
    let (llm_base_url, mock) = start_mock_llm(vec![
        Scripted::ToolCall {
            calls: vec![ScriptedCall {
                id: "call_mcp".into(),
                name: "remote-echo".into(),
                arguments: json!({ "text": "hello mcp" }).to_string(),
            }],
            fragment_size: 5,
        },
        Scripted::Text {
            chunks: vec!["done via mcp".into()],
            chunk_delay_ms: 0,
        },
    ])
    .await;
    let mcp_url = start_mock_mcp().await;
    let store = SqliteStore::memory();
    seed_apps(
        store.as_ref(),
        vec![app_spec("test", TEST_API_KEY, &llm_base_url)],
    )
    .await;
    let factory = harness_agent::mcp::McpToolFactory::new(Arc::new(
        move |_: &harness_agent::tool::AppBinding| {
            Ok(harness_agent::mcp::McpEndpoint {
                url: mcp_url.clone(),
                token: "secret".into(),
            })
        },
    ));
    let server = ServerCtx::with_store(store).with_tool_factory(Arc::new(factory));
    let ws_url = spawn_acp_server(server).await;

    connect_collecting(&ws_url, |cx, updates| {
        Box::pin(async move {
            let session = authenticate_and_new_session(&cx, TEST_API_KEY).await;
            let response = cx
                .send_request(PromptRequest::new(session, vec![text_block("use mcp")]))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "done via mcp");
            Ok(())
        })
    })
    .await;

    let requests = mock.requests.lock().unwrap();
    let specs = requests[0]["tools"].as_array().expect("tools advertised");
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0]["function"]["name"], json!("remote-echo"));
    let messages = requests[1]["messages"].as_array().unwrap();
    let tool_result = messages
        .iter()
        .find(|message| message["role"] == "tool")
        .expect("tool result message");
    assert_eq!(tool_result["tool_call_id"], json!("call_mcp"));
    assert!(
        tool_result["content"]
            .as_str()
            .unwrap()
            .contains("remote:hello mcp")
    );
}
