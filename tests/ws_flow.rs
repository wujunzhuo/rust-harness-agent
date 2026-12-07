//! End-to-end tests: a real ACP client (WebSocket) drives the agent, which
//! talks to a mock OpenAI-compatible LLM server.
//!
//! Covers: initialize capabilities, session/new, streaming
//! `agent_message_chunk` updates, multi-turn history, `session/cancel`
//! interruption, rate-limit error mapping, and the tool-call loop.

use std::collections::VecDeque;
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
use agent_client_protocol::v1::schema::{
    CancelNotification, ContentBlock, InitializeRequest, NewSessionRequest, PromptRequest,
    SessionNotification, SessionUpdate, StopReason, TextContent, ToolCall, ToolCallContent,
    ToolCallId, ToolCallStatus, ToolCallUpdate, ToolKind,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{Agent, Client, on_receive_notification};
use agent_client_protocol_http::{AcpHttpServer, HttpClient};

use harness_agent::agent::{AgentState, build_agent};
use harness_agent::config::Config;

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
    /// Answer with an HTTP error status instead of a stream.
    Status {
        code: u16,
        retry_after_secs: Option<u64>,
    },
}

#[derive(Clone)]
struct MockLlm {
    /// Every request body received, in order.
    requests: Arc<Mutex<Vec<Value>>>,
    /// Scripted responses, consumed one per request.
    script: Arc<Mutex<VecDeque<Scripted>>>,
}

async fn chat_completions(State(mock): State<MockLlm>, body: String) -> Response {
    let request: Value = serde_json::from_str(&body).expect("mock received invalid JSON");
    mock.requests.lock().unwrap().push(request);

    match mock.script.lock().unwrap().pop_front() {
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
        Some(Scripted::Text {
            chunks,
            chunk_delay_ms,
        }) => {
            let events = chunks.iter().map(|c| text_chunk_event(c)).collect();
            sse_response(events, chunk_delay_ms)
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
            "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": null }]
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

fn tool_call_argument_events(
    index: usize,
    arguments: &str,
    fragment_size: usize,
) -> Vec<String> {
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
        rx.recv().await.map(|event| {
            (
                Ok::<_, std::convert::Infallible>(Bytes::from(event)),
                rx,
            )
        })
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

async fn start_test_env(script: Vec<Scripted>, workdir: std::path::PathBuf) -> TestEnv {
    let (llm_base_url, mock) = start_mock_llm(script).await;
    let ws_url = start_acp_server(llm_base_url, workdir).await;
    TestEnv { ws_url, mock }
}

async fn start_mock_llm(script: Vec<Scripted>) -> (String, MockLlm) {
    let mock = MockLlm {
        requests: Arc::new(Mutex::new(Vec::new())),
        script: Arc::new(Mutex::new(script.into())),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(mock.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}/v1"), mock)
}

async fn start_acp_server(llm_base_url: String, workdir: std::path::PathBuf) -> String {
    let config = Config {
        bind_addr: "127.0.0.1:0".into(),
        workdir,
        llm_base_url,
        llm_api_key: "test-key".into(),
        llm_model: "mock-model".into(),
        llm_timeout: Duration::from_secs(30),
        tool_timeout: Duration::from_secs(30),
        context: Default::default(),
        system_prompt: "You are a test assistant.".into(),
    };
    let state = AgentState::new(config);
    let app = AcpHttpServer::new(move || build_agent(state.clone())).into_router();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("ws://{addr}")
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
    ) -> futures::future::BoxFuture<'static, Result<(), agent_client_protocol::Error>>,
) {
    let transport = HttpClient::new(ws_url).unwrap();
    let updates: Updates = Arc::new(Mutex::new(Vec::new()));
    let collector = updates.clone();
    Client.v1()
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

async fn initialize_and_new_session(
    cx: &ConnectionTo<Agent>,
) -> (
    Value,
    agent_client_protocol::v1::schema::SessionId,
) {
    let init = cx
        .send_request(InitializeRequest::new(ProtocolVersion::V1))
        .block_task()
        .await
        .unwrap();
    let new = cx
        .send_request(NewSessionRequest::new(std::env::temp_dir()))
        .block_task()
        .await
        .unwrap();
    (serde_json::to_value(&init).unwrap(), new.session_id)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn initialize_advertises_minimal_capabilities() {
    let env = start_test_env(vec![], std::env::temp_dir()).await;
    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let init = cx
                .send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await
                .unwrap();

            // Protocol version 1.
            assert_eq!(init.protocol_version, ProtocolVersion::V1);

            // loadSession: false, promptCapabilities all false, authMethods: [].
            let caps = &init.agent_capabilities;
            assert!(!caps.load_session, "loadSession must be false");
            assert!(!caps.prompt_capabilities.image);
            assert!(!caps.prompt_capabilities.audio);
            assert!(!caps.prompt_capabilities.embedded_context);
            assert!(init.auth_methods.is_empty());

            // session/new returns a fresh session id.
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
    ], std::env::temp_dir())
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let (_init, session_id) = initialize_and_new_session(&cx).await;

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_interrupts_stream_and_reports_cancelled() {
    // 30 chunks at 150ms apart: plenty of time to cancel mid-stream.
    let env = start_test_env(
        vec![Scripted::Text {
            chunks: (0..30).map(|i| format!("chunk-{i} ")).collect(),
            chunk_delay_ms: 150,
        }],
        std::env::temp_dir(),
    )
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let (_init, session_id) = initialize_and_new_session(&cx).await;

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rate_limit_maps_to_identifiable_jsonrpc_error() {
    let env = start_test_env(
        vec![Scripted::Status {
            code: 429,
            retry_after_secs: Some(2),
        }],
        std::env::temp_dir(),
    )
    .await;

    connect_collecting(&env.ws_url, |cx, _updates| {
        Box::pin(async move {
            let (_init, session_id) = initialize_and_new_session(&cx).await;
            let error = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("hi")],
                ))
                .block_task()
                .await
                .unwrap_err();

            assert_eq!(error.code.value(), harness_agent::error::CODE_RATE_LIMITED);
            let data = error.data.as_ref().expect("error carries data");
            assert_eq!(data["reason"], json!("rate_limited"));
            assert_eq!(data["retryAfterMs"], json!(2000));

            Ok(())
        })
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_are_executed_and_fed_back() {
    // The built-in `write` tool runs server-side; relative paths resolve
    // against the app workdir, which this test pins to a fresh temp dir.
    let workdir = std::env::temp_dir().join(format!("harness-agent-e2e-{}", uuid_like_id()));
    std::fs::create_dir_all(&workdir).unwrap();
    let target = workdir.join("notes").join("hello.txt");

    let env = start_test_env(
        vec![
            Scripted::ToolCall {
                calls: vec![ScriptedCall {
                    id: "call_1".into(),
                    name: "write".into(),
                    arguments: json!({
                        "path": "notes/hello.txt",
                        "content": "hello from tool",
                    })
                    .to_string(),
                }],
                fragment_size: 5,
            },
            Scripted::Text {
                chunks: vec!["done via tool".into()],
                chunk_delay_ms: 0,
            },
        ],
        workdir.clone(),
    )
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let (_init, session_id) = initialize_and_new_session(&cx).await;
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("use the write tool")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "done via tool");

            // ACP progress reporting: the call is announced as `in_progress`
            // and completed with a diff, so client SDKs can render it.
            let started = tool_calls_with_status(&updates, ToolCallStatus::InProgress);
            assert_eq!(started.len(), 1, "one tool_call announcement");
            let announced = &started[0];
            assert_eq!(announced.tool_call_id, ToolCallId::from("call_1"));
            assert_eq!(announced.name.as_deref(), Some("write"));
            assert_eq!(announced.kind, ToolKind::Edit);
            assert_eq!(
                announced.raw_input.as_ref().unwrap()["path"],
                json!("notes/hello.txt")
            );
            assert!(
                announced
                    .locations
                    .iter()
                    .any(|loc| loc.path.ends_with("notes/hello.txt")),
                "locations carry the resolved path: {:?}",
                announced.locations
            );

            let updates_for_call = tool_call_updates(&updates, "call_1");
            assert_eq!(updates_for_call.len(), 1, "one completion update");
            let completion = &updates_for_call[0];
            assert_eq!(completion.fields.status, Some(ToolCallStatus::Completed));
            assert!(
                completion.fields.content.as_ref().is_some_and(|contents| {
                    contents.iter().any(|content| match content {
                        ToolCallContent::Diff(diff) => {
                            diff.path.ends_with("notes/hello.txt")
                                && diff.new_text == "hello from tool"
                        }
                        _ => false,
                    })
                }),
                "completion carries a diff: {:?}",
                completion.fields.content
            );
            Ok(())
        })
    })
    .await;

    // The tool actually ran on the server: the file exists under the workdir.
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "hello from tool"
    );

    let requests = env.mock.requests.lock().unwrap();
    assert_eq!(requests.len(), 2, "tool call must trigger a second LLM call");

    // First request advertised the four built-in tools.
    let tools = requests[0]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["bash", "edit", "read", "write"]);

    // Second request carried the assistant tool-call + tool result messages.
    let messages = requests[1]["messages"].as_array().unwrap();
    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m["tool_calls"].is_array())
        .expect("assistant tool-call message");
    assert_eq!(assistant["tool_calls"][0]["id"], json!("call_1"));
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], json!("write"));

    let tool_result = messages
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool result message");
    assert_eq!(tool_result["tool_call_id"], json!("call_1"));
    assert!(
        tool_result["content"]
            .as_str()
            .unwrap()
            .contains("Created"),
        "tool result should confirm creation, got: {tool_result}"
    );

    let _ = std::fs::remove_dir_all(&workdir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_tool_calls_are_fanned_out_and_reported() {
    let workdir = std::env::temp_dir().join(format!("harness-agent-e2e-{}", uuid_like_id()));
    std::fs::create_dir_all(&workdir).unwrap();

    let env = start_test_env(
        vec![
            // Two independent write calls in a single LLM response: the
            // agent must fan them out in parallel and report both.
            Scripted::ToolCall {
                calls: vec![
                    ScriptedCall {
                        id: "call_1".into(),
                        name: "write".into(),
                        arguments: json!({ "path": "a.txt", "content": "A" }).to_string(),
                    },
                    ScriptedCall {
                        id: "call_2".into(),
                        name: "write".into(),
                        arguments: json!({ "path": "b.txt", "content": "B" }).to_string(),
                    },
                ],
                fragment_size: 7,
            },
            Scripted::Text {
                chunks: vec!["both written".into()],
                chunk_delay_ms: 0,
            },
        ],
        workdir.clone(),
    )
    .await;

    connect_collecting(&env.ws_url, |cx, updates| {
        Box::pin(async move {
            let (_init, session_id) = initialize_and_new_session(&cx).await;
            let response = cx
                .send_request(PromptRequest::new(
                    session_id.clone(),
                    vec![text_block("write two files")],
                ))
                .block_task()
                .await
                .unwrap();
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(chunks_text(&updates), "both written");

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

    // Both files landed in the workdir.
    assert_eq!(std::fs::read_to_string(workdir.join("a.txt")).unwrap(), "A");
    assert_eq!(std::fs::read_to_string(workdir.join("b.txt")).unwrap(), "B");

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

    let _ = std::fs::remove_dir_all(&workdir);
}

/// Short random id for unique temp paths (no tempfile dependency needed).
fn uuid_like_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{nanos:x}-{}", std::process::id())
}