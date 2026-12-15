//! OpenAI-compatible streaming chat-completions client.
//!
//! Talks to any provider that implements `POST {base_url}/chat/completions`
//! with `stream: true` (OpenAI, DeepSeek, Moonshot, vLLM, ollama, ...).
//!
//! This module owns the wire protocol only: building the request, parsing the
//! SSE event stream into [`LlmDelta`]s, and classifying HTTP/transport
//! failures into [`AgentError`]s. Callers pass one absolute [`Deadline`] that
//! bounds *every* phase — request upload, response headers, error bodies and
//! the whole stream — so a provider that accepts a connection but stalls
//! before responding can never outlive the configured LLM timeout. Cancellation
//! stays with the caller: dropping the returned stream aborts the request.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures::Stream;
use futures::stream::{StreamExt, unfold};
use reqwest::Client;
use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::time::Instant;

use crate::config::AppConfig;
use crate::context::{ChatMessage, Role};
use crate::error::AgentError;

/// Absolute instant by which one LLM request must be completely finished.
/// Created once by the caller and shared by every I/O phase in this module.
pub type Deadline = Instant;

/// Fallback backoff when a retryable failure has no usable `Retry-After`.
const RETRY_BACKOFF: Duration = Duration::from_millis(500);

/// One incremental piece of a streamed assistant response.
#[derive(Debug, Clone, PartialEq)]
pub enum LlmDelta {
    /// Model name reported by the provider in a response chunk.
    Model(String),
    /// A fragment of the model's reasoning/thinking output.
    Reasoning(String),
    /// A fragment of assistant text.
    Text(String),
    /// A new tool call started. `index` disambiguates parallel calls.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// A fragment of a tool call's JSON arguments (accumulate per `index`).
    ToolCallArguments { index: usize, fragment: String },
    /// The provider reported why the completion ended (`finish_reason`).
    FinishReason(FinishReason),
    /// Billed token counts from the provider's final `usage` chunk. Absent
    /// when the provider does not report usage.
    Usage {
        prompt_tokens: u64,
        completion_tokens: u64,
        total_tokens: u64,
    },
}

/// Why a chat completion stream ended, as reported by the provider in the
/// final chunk's `finish_reason` (absent when the stream just ended at
/// `[DONE]`/EOF without one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced a complete reply.
    Stop,
    /// The reply was cut off by an output token cap or the provider's length limit.
    Length,
    /// The model stopped to request tool calls.
    ToolCalls,
    /// The provider aborted the completion (content filter, backend error).
    ContentFilter,
    /// A provider-specific reason, kept verbatim.
    Other(String),
}

impl FinishReason {
    /// Parse the wire value of `finish_reason`.
    fn from_wire(value: &str) -> Self {
        match value {
            "stop" => Self::Stop,
            "length" => Self::Length,
            "tool_calls" => Self::ToolCalls,
            "content_filter" => Self::ContentFilter,
            other => Self::Other(other.to_string()),
        }
    }

    /// The wire value as reported by the provider (verbatim for `Other`).
    pub fn as_wire(&self) -> &str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::ContentFilter => "content_filter",
            Self::Other(value) => value,
        }
    }
}

/// Validate the terminal chunk before saving a reply or acting on tool calls.
/// Providers that send only `[DONE]`, or use a custom reason, remain supported.
pub(crate) fn validate_completion(
    reason: Option<&FinishReason>,
    has_tool_calls: bool,
) -> Result<(), AgentError> {
    let message = match reason {
        Some(reason @ (FinishReason::Length | FinishReason::ContentFilter)) => format!(
            "completion ended with finish_reason={}; the answer is incomplete",
            reason.as_wire()
        ),
        Some(FinishReason::Stop) if has_tool_calls => {
            "completion ended with finish_reason=stop but included tool calls".into()
        }
        Some(FinishReason::ToolCalls) if !has_tool_calls => {
            "completion ended with finish_reason=tool_calls but no tool calls were received".into()
        }
        _ => return Ok(()),
    };
    Err(AgentError::LlmProvider {
        message,
        status: None,
    })
}

/// Client for one OpenAI-compatible provider.
#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    config: AppConfig,
}

impl LlmClient {
    /// Model name sent in chat-completions requests. `None` omits the field.
    pub fn model(&self) -> Option<&str> {
        self.config
            .llm_model
            .as_deref()
            .filter(|model| !model.is_empty())
    }

    /// Discover this model's context window from the provider's `/models`
    /// endpoint. Any failure (transport, status, shape) yields `None`, so the
    /// caller can keep a configured or built-in default. The whole request,
    /// including the response body, is bounded by `timeout`.
    pub async fn discover_model_window(&self, timeout: Duration) -> Option<usize> {
        let mut request = self.http.get(self.config.models_url());
        if !self.config.llm_api_key.is_empty() {
            request = request.bearer_auth(&self.config.llm_api_key);
        }
        let body = tokio::time::timeout(timeout, async {
            let response = request.send().await.ok()?;
            if !response.status().is_success() {
                return None;
            }
            response.json::<Value>().await.ok()
        })
        .await
        .ok()??;
        parse_model_window(&body, self.model())
    }

    pub fn new(config: &AppConfig) -> Self {
        // No request-level `.timeout()`: a single absolute deadline (passed
        // by the caller) covers send, headers, error bodies and the stream,
        // so the whole request gets one consistent budget. `connect_timeout`
        // is only a short safety cap for connection setup; if the caller's
        // deadline is shorter, it wins.
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .build()
            .expect("build reqwest client");
        Self {
            http,
            config: config.clone(),
        }
    }

    /// Stream one chat completion under `deadline` with the app's configured
    /// output budget sent as `max_completion_tokens`.
    ///
    /// `tools` are pre-serialized OpenAI-format tool definitions (see
    /// [`crate::tool::ToolRegistry::openai_specs`]); an empty slice omits the
    /// `tools` field entirely.
    ///
    /// Returns a stream of deltas. The stream ends after the provider's
    /// `[DONE]` marker or a closed body. Errors are [`AgentError`]s with
    /// provider failures already classified (rate limit / auth / timeout /
    /// generic). `deadline` is absolute and covers the request from `send()`
    /// through the last streamed byte.
    pub async fn stream_chat(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        tools: &[Value],
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LlmDelta, AgentError>> + Send>>, AgentError> {
        let limit = i32::try_from(self.config.context.max_output_tokens).map_err(|_| {
            AgentError::Internal("max output tokens exceeds the supported integer range".into())
        })?;
        self.stream_chat_with(deadline, messages, tools, Some(limit as u32))
            .await
    }

    /// Stream a chat completion with the requested output limit.
    ///
    /// The request body is produced as a stream (one JSON-encoded message per
    /// chunk) instead of one giant `Value`, so 128k+ prompts do not require a
    /// second full-size buffer. The request is sent with
    /// `Transfer-Encoding: chunked`.
    pub async fn stream_chat_with(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        tools: &[Value],
        max_completion_tokens: Option<u32>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LlmDelta, AgentError>> + Send>>, AgentError> {
        let messages = Arc::new(messages);
        // Only failures before the body starts streaming are safe to retry:
        // once deltas reach the client, replaying them would duplicate output.
        let mut retried = false;
        loop {
            match self
                .send_chat(deadline, messages.clone(), tools, max_completion_tokens)
                .await
            {
                Ok(response) => {
                    return Ok(Box::pin(unfold(
                        SseState::new(response.bytes_stream(), deadline),
                        |mut state| async move { state.next_item().await.map(|item| (item, state)) },
                    )));
                }
                Err((err, backoff)) => {
                    if !retried && let Some(delay) = backoff {
                        // The backoff must fit inside the absolute deadline
                        // and leave time for the retried request itself.
                        if Instant::now()
                            .checked_add(delay)
                            .is_some_and(|wake| wake < deadline)
                        {
                            retried = true;
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                    }
                    return Err(err);
                }
            }
        }
    }

    /// One send attempt. The optional duration is a backoff for retryable
    /// failures (429, connection errors, 5xx); other errors are final.
    async fn send_chat(
        &self,
        deadline: Deadline,
        messages: Arc<Vec<ChatMessage>>,
        tools: &[Value],
        max_completion_tokens: Option<u32>,
    ) -> Result<reqwest::Response, (AgentError, Option<Duration>)> {
        let body = PromptBody::new(self.model(), messages, tools, max_completion_tokens);
        let mut request = self
            .http
            .post(self.config.chat_completions_url())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .body(reqwest::Body::wrap_stream(body));
        if !self.config.llm_api_key.is_empty() {
            request = request.bearer_auth(&self.config.llm_api_key);
        }

        // One deadline governs every await below. In particular, a provider
        // that accepts the TCP connection but never sends response headers is
        // cut off here instead of hanging the turn forever.
        let response = match tokio::time::timeout_at(deadline, request.send()).await {
            Ok(Ok(response)) => response,
            Ok(Err(err)) => {
                let retry = err.is_connect();
                return Err((classify_transport(err), retry.then_some(RETRY_BACKOFF)));
            }
            Err(_) => return Err((AgentError::Timeout, None)),
        };
        let status = response.status();

        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after_ms = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|secs| secs.saturating_mul(1_000));
            let delay = retry_after_ms
                .filter(|ms| *ms > 0)
                .map(Duration::from_millis)
                .unwrap_or(RETRY_BACKOFF);
            return Err((AgentError::RateLimited { retry_after_ms }, Some(delay)));
        }

        if !status.is_success() {
            // Error bodies are untrusted too: the status is already known, so
            // a stalled body must not keep the request alive past `deadline`.
            let detail = match tokio::time::timeout_at(deadline, response.text()).await {
                Ok(text) => text.unwrap_or_default(),
                Err(_) => String::new(),
            };
            let detail = detail.chars().take(500).collect::<String>();
            let error = if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
                AgentError::LlmAuth
            } else {
                AgentError::LlmProvider {
                    message: format!("HTTP {status}: {detail}"),
                    status: Some(status.as_u16()),
                }
            };
            let retry = status.is_server_error().then_some(RETRY_BACKOFF);
            return Err((error, retry));
        }

        Ok(response)
    }

    /// Non-streaming convenience: consume a streamed completion and return the
    /// accumulated assistant text under `deadline`. Used for context summaries.
    /// The same absolute deadline covers send, headers and the body; dropping
    /// the returned future aborts the underlying request.
    pub async fn complete(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        max_completion_tokens: u32,
    ) -> Result<String, AgentError> {
        let mut stream = self
            .stream_chat_with(deadline, messages, &[], Some(max_completion_tokens))
            .await?;
        let mut text = String::new();
        let mut finish_reason = None;
        let mut has_tool_calls = false;
        while let Some(item) = stream.next().await {
            match item? {
                LlmDelta::Text(chunk) => text.push_str(&chunk),
                LlmDelta::FinishReason(reason) => finish_reason = Some(reason),
                LlmDelta::ToolCallStart { .. } | LlmDelta::ToolCallArguments { .. } => {
                    has_tool_calls = true;
                }
                LlmDelta::Model(_) | LlmDelta::Reasoning(_) | LlmDelta::Usage { .. } => {}
            }
        }
        validate_completion(finish_reason.as_ref(), has_tool_calls)?;
        if has_tool_calls {
            return Err(AgentError::LlmProvider {
                message: "text-only completion unexpectedly included tool calls".into(),
                status: None,
            });
        }
        Ok(text)
    }
}

/// Extract a positive context window from an OpenAI-compatible `/models`
/// response. vLLM calls it `max_model_len`; compatible proxies may use
/// `context_length`. A configured model wins; with no model name, a lone entry
/// is treated as the provider's default.
fn parse_model_window(body: &Value, model: Option<&str>) -> Option<usize> {
    let data = body.get("data")?.as_array()?;
    let entry = model
        .and_then(|model| {
            data.iter()
                .find(|entry| entry.get("id").and_then(Value::as_str) == Some(model))
        })
        .or_else(|| (data.len() == 1).then(|| &data[0]))?;
    let positive = |value: Option<&Value>| {
        value
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
    };
    for key in ["max_model_len", "context_length", "max_context_length"] {
        if let Some(window) = positive(entry.get(key)) {
            return Some(window);
        }
    }
    positive(body.get("max_model_len"))
}

/// Classify a transport-level (pre-response) reqwest failure.
fn classify_transport(err: reqwest::Error) -> AgentError {
    if err.is_timeout() {
        return AgentError::Timeout;
    }
    AgentError::LlmProvider {
        message: err.to_string(),
        status: err.status().map(|s| s.as_u16()),
    }
}

// ---------------------------------------------------------------------------
// Request serialization
// ---------------------------------------------------------------------------

/// Map one internal message onto the OpenAI chat-completions wire format.
pub fn message_to_wire(msg: &ChatMessage) -> Value {
    match msg.role {
        Role::System => json!({ "role": "system", "content": msg.content }),
        Role::Developer => json!({ "role": "developer", "content": msg.content }),
        Role::User => json!({ "role": "user", "content": msg.content }),
        Role::Assistant => {
            if msg.tool_calls.is_empty() {
                json!({ "role": "assistant", "content": msg.content })
            } else {
                json!({
                    "role": "assistant",
                    // OpenAI expects null content when only tool calls.
                    "content": if msg.content.is_empty() { Value::Null } else { json!(msg.content) },
                    "tool_calls": msg.tool_calls.iter().map(|call| json!({
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    })).collect::<Vec<_>>(),
                })
            }
        }
        Role::Tool => json!({
            "role": "tool",
            "tool_call_id": msg.tool_call_id,
            "content": msg.content,
        }),
    }
}

/// Map internal chat messages onto the OpenAI chat-completions wire format.
pub fn openai_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages.iter().map(message_to_wire).collect()
}

/// Streaming JSON request body.
///
/// Yields the prefix, then one message per poll (serialized just in time), then
/// the suffix with stream options and tool definitions. Memory stays bounded
/// by the largest single message instead of the whole prompt.
struct PromptBody {
    /// Shared so a retry can build a fresh streaming body without deep-copying
    /// a 128k prompt.
    messages: Arc<Vec<ChatMessage>>,
    index: usize,
    head: Option<Bytes>,
    tail: Option<Bytes>,
    first: bool,
}

impl PromptBody {
    fn new(
        model: Option<&str>,
        messages: Arc<Vec<ChatMessage>>,
        tools: &[Value],
        max_completion_tokens: Option<u32>,
    ) -> Self {
        // Omitting `model` lets the provider choose; Vivgrid also supports
        // backend-managed model selection this way.
        let head = match model {
            Some(model) => {
                let model = serde_json::to_string(model).unwrap_or_else(|_| "\"\"".to_string());
                format!("{{\"model\":{model},\"messages\":[")
            }
            None => "{\"messages\":[".to_string(),
        };
        // Ask for the final usage chunk; providers that ignore or reject it
        // simply leave the turn without billed counts.
        let mut tail =
            String::from("],\"stream\":true,\"stream_options\":{\"include_usage\":true}");
        if let Some(limit) = max_completion_tokens {
            tail.push_str(&format!(",\"max_completion_tokens\":{limit}"));
        }
        if !tools.is_empty() {
            tail.push_str(",\"tools\":");
            tail.push_str(&serde_json::to_string(tools).unwrap_or_else(|_| "[]".to_string()));
        }
        tail.push('}');
        Self {
            messages,
            index: 0,
            head: Some(Bytes::from(head)),
            tail: Some(Bytes::from(tail)),
            first: true,
        }
    }
}

impl Stream for PromptBody {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        if let Some(head) = this.head.take() {
            return Poll::Ready(Some(Ok(head)));
        }
        if let Some(msg) = this.messages.get(this.index) {
            this.index += 1;
            let mut buf = String::new();
            if !this.first {
                buf.push(',');
            }
            this.first = false;
            match serde_json::to_string(&message_to_wire(msg)) {
                Ok(json) => {
                    buf.push_str(&json);
                    Poll::Ready(Some(Ok(Bytes::from(buf))))
                }
                Err(err) => Poll::Ready(Some(Err(std::io::Error::other(err)))),
            }
        } else if let Some(tail) = this.tail.take() {
            Poll::Ready(Some(Ok(tail)))
        } else {
            Poll::Ready(None)
        }
    }
}

// ---------------------------------------------------------------------------
// SSE stream parsing
// ---------------------------------------------------------------------------

/// What a single SSE line means for the delta stream.
#[derive(Debug, PartialEq)]
enum LineAction {
    /// Keep-alive comment, unknown field, or blank line: ignore.
    Ignore,
    /// One or more deltas parsed from a `data:` payload.
    Deltas(Vec<LlmDelta>),
    /// The `data: [DONE]` terminator.
    Finished,
    /// An in-band error object (`{"error": ...}`) inside a 200 SSE stream.
    Error(AgentError),
}

/// Parse one SSE line (without the trailing newline).
fn process_line(line: &str) -> Result<LineAction, AgentError> {
    let line = line.trim();
    if line.is_empty() || line.starts_with(':') {
        return Ok(LineAction::Ignore);
    }
    let Some(payload) = line.strip_prefix("data:") else {
        // `event:`, `id:`, `retry:` and anything else: not our business.
        return Ok(LineAction::Ignore);
    };
    let payload = payload.trim();
    if payload == "[DONE]" {
        return Ok(LineAction::Finished);
    }
    let chunk: Value = serde_json::from_str(payload).map_err(|e| AgentError::LlmProvider {
        message: format!("malformed SSE chunk: {e}"),
        status: None,
    })?;
    // In-band errors: some providers report failures as a 200-OK SSE stream
    // carrying `{"error": ...}` (Azure, several OpenAI-compatible proxies).
    // Ignoring those silently would surface as an empty "successful" reply.
    if chunk.get("error").is_some_and(Value::is_object) {
        let error = &chunk["error"];
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("provider reported an in-band error");
        let code = error.get("code");
        let detail = match code {
            Some(Value::String(text)) => format!("{message} (code: {text})"),
            _ => message.to_string(),
        };
        let detail: String = detail.chars().take(500).collect();
        return Ok(LineAction::Error(AgentError::LlmProvider {
            message: detail,
            status: None,
        }));
    }
    Ok(LineAction::Deltas(deltas_from_chunk(&chunk)))
}

/// Extract deltas from one parsed chat-completion chunk.
fn deltas_from_chunk(chunk: &Value) -> Vec<LlmDelta> {
    let mut deltas = Vec::new();
    // Providers report the serving model on the top level of each SSE chunk.
    if let Some(model) = chunk.get("model").and_then(Value::as_str) {
        deltas.push(LlmDelta::Model(model.to_string()));
    }
    if let Some(usage) = chunk.get("usage").and_then(Value::as_object) {
        let number = |a: &str, b: &str| {
            usage
                .get(a)
                .or_else(|| usage.get(b))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };
        deltas.push(LlmDelta::Usage {
            prompt_tokens: number("prompt_tokens", "input_tokens"),
            completion_tokens: number("completion_tokens", "output_tokens"),
            total_tokens: number("total_tokens", "total_tokens"),
        });
    }
    let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
        return deltas;
    };
    for choice in choices {
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            deltas.push(LlmDelta::FinishReason(FinishReason::from_wire(reason)));
        }
        let Some(delta) = choice.get("delta") else {
            continue;
        };
        // Reasoning fields differ between OpenAI-compatible providers:
        // DeepSeek/Qwen/vLLM use `reasoning_content`, OpenRouter uses
        // `reasoning`, some proxies use `thinking`.
        let reasoning = delta
            .get("reasoning_content")
            .and_then(Value::as_str)
            .or_else(|| delta.get("reasoning").and_then(Value::as_str))
            .or_else(|| delta.get("thinking").and_then(Value::as_str));
        if let Some(text) = reasoning
            && !text.is_empty()
        {
            deltas.push(LlmDelta::Reasoning(text.to_string()));
        }
        if let Some(text) = delta.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            deltas.push(LlmDelta::Text(text.to_string()));
        }
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                let name = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !id.is_empty() || !name.is_empty() {
                    deltas.push(LlmDelta::ToolCallStart {
                        index,
                        id: id.to_string(),
                        name: name.to_string(),
                    });
                }
                if let Some(args) = call
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    && !args.is_empty()
                {
                    deltas.push(LlmDelta::ToolCallArguments {
                        index,
                        fragment: args.to_string(),
                    });
                }
            }
        }
    }
    deltas
}

/// Byte-stream state machine behind [`LlmClient::stream_chat`].
///
/// Buffers partial SSE lines, serves one [`LlmDelta`] per poll (extra deltas
/// from a multi-delta line are queued in `pending`), and stops at `[DONE]`,
/// EOF or the shared request `deadline`. Dropping the state drops the
/// underlying HTTP response, which aborts the request — that is how
/// cancellation interrupts the stream.
struct SseState {
    bytes: Pin<Box<dyn Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>,
    // HTTP chunks can split UTF-8 characters; decode only after framing a line.
    buffer: BytesMut,
    pending: std::vec::IntoIter<LlmDelta>,
    finished: bool,
    deadline: Deadline,
    /// Last `finish_reason` the provider reported, if any. A stream that
    /// ends without one (no `[DONE]`, no `finish_reason`) is truncated.
    saw_finish_reason: bool,
}

impl SseState {
    fn new(
        bytes: impl Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
        deadline: Deadline,
    ) -> Self {
        Self {
            bytes: Box::pin(bytes),
            buffer: BytesMut::new(),
            pending: Vec::new().into_iter(),
            finished: false,
            deadline,
            saw_finish_reason: false,
        }
    }

    /// Pull the next delta; `None` ends the stream.
    async fn next_item(&mut self) -> Option<Result<LlmDelta, AgentError>> {
        if let Some(delta) = self.pending.next() {
            if matches!(delta, LlmDelta::FinishReason(_)) {
                self.saw_finish_reason = true;
            }
            return Some(Ok(delta));
        }
        if self.finished {
            return None;
        }
        loop {
            // 1. Serve complete lines already in the buffer.
            if let Some(pos) = self.buffer.iter().position(|&byte| byte == b'\n') {
                let line = self.buffer.split_to(pos + 1);
                match process_line(&String::from_utf8_lossy(&line)) {
                    Ok(LineAction::Ignore) => continue,
                    Ok(LineAction::Deltas(deltas)) => {
                        let mut iter = deltas.into_iter();
                        if let Some(first) = iter.next() {
                            if matches!(first, LlmDelta::FinishReason(_)) {
                                self.saw_finish_reason = true;
                            }
                            self.pending = iter;
                            return Some(Ok(first));
                        }
                    }
                    Ok(LineAction::Finished) => {
                        self.finished = true;
                        return None;
                    }
                    Ok(LineAction::Error(err)) => return Some(Err(err)),
                    Err(err) => return Some(Err(err)),
                }
            }

            // 2. Otherwise pull more bytes, still under the same absolute
            //    deadline that covered `send()` (not a fresh timer per chunk).
            let next = match tokio::time::timeout_at(self.deadline, self.bytes.next()).await {
                Ok(next) => next,
                Err(_) => {
                    self.finished = true;
                    self.pending = Vec::new().into_iter();
                    return Some(Err(AgentError::Timeout));
                }
            };
            match next {
                Some(Ok(chunk)) => {
                    self.buffer.extend_from_slice(&chunk);
                }
                Some(Err(err)) => return Some(Err(classify_transport(err))),
                None => {
                    // EOF: process a trailing line that lacked a newline
                    // (blank/whitespace-only buffers parse as Ignore).
                    self.finished = true;
                    let rest = std::mem::take(&mut self.buffer);
                    let deltas = match process_line(&String::from_utf8_lossy(&rest)) {
                        Ok(LineAction::Deltas(deltas)) => deltas,
                        // A provider may end the stream with `[DONE]` but no
                        // trailing newline; that is an explicit, valid end.
                        Ok(LineAction::Finished) => return None,
                        Ok(LineAction::Error(err)) => return Some(Err(err)),
                        Err(err) => return Some(Err(err)),
                        Ok(LineAction::Ignore) => Vec::new(),
                    };
                    // A stream that died before reporting `finish_reason`
                    // (and without `[DONE]`) is truncated mid-completion:
                    // surfacing it as a normal end would silently store a
                    // partial answer as the final reply.
                    if !self.saw_finish_reason
                        && !deltas
                            .iter()
                            .any(|delta| matches!(delta, LlmDelta::FinishReason(_)))
                    {
                        return Some(Err(AgentError::LlmProvider {
                            message: "provider stream ended unexpectedly before finish_reason"
                                .into(),
                            status: None,
                        }));
                    }
                    self.pending = deltas.into_iter();
                    return self.pending.next().map(Ok);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::response::Response;
    use axum::routing::post;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn eof_without_newline_still_requires_a_terminal_marker() {
        for expected in [None, Some(FinishReason::Stop)] {
            let chunk = json!({"choices": [{
                "delta": {"content": "hi"},
                "finish_reason": expected.as_ref().map(FinishReason::as_wire),
            }]});
            let line = format!("data: {chunk}");
            let bytes = futures::stream::iter([Ok(Bytes::from(line))]);
            let mut state = SseState::new(bytes, Instant::now() + Duration::from_secs(1));

            if let Some(reason) = expected {
                assert_eq!(
                    state.next_item().await.unwrap().unwrap(),
                    LlmDelta::FinishReason(reason)
                );
                assert_eq!(
                    state.next_item().await.unwrap().unwrap(),
                    LlmDelta::Text("hi".into())
                );
            } else {
                let error = state.next_item().await.unwrap().unwrap_err();
                assert!(error.to_string().contains("ended unexpectedly"));
            }
            assert!(state.next_item().await.is_none());
        }
    }

    #[test]
    fn model_field_yields_model_delta() {
        let chunk = json!({"model": "served-model", "choices": []});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::Model("served-model".into())]
        );
    }

    #[test]
    fn text_chunk_yields_text_delta() {
        let chunk = json!({"choices": [{"delta": {"content": "hi"}}]});
        assert_eq!(deltas_from_chunk(&chunk), vec![LlmDelta::Text("hi".into())]);
        // Empty content yields nothing.
        let chunk = json!({"choices": [{"delta": {"content": ""}}]});
        assert!(deltas_from_chunk(&chunk).is_empty());
    }

    #[test]
    fn reasoning_fields_yield_reasoning_deltas() {
        // DeepSeek/Qwen/vLLM.
        let chunk = json!({"choices": [{"delta": {"reasoning_content": "think"}}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::Reasoning("think".into())]
        );
        // OpenRouter and other proxies.
        for field in ["reasoning", "thinking"] {
            let chunk = json!({"choices": [{"delta": {field: "hmm"}}]});
            assert_eq!(
                deltas_from_chunk(&chunk),
                vec![LlmDelta::Reasoning("hmm".into())]
            );
        }
        // Empty reasoning is ignored.
        let chunk = json!({"choices": [{"delta": {"reasoning_content": ""}}]});
        assert!(deltas_from_chunk(&chunk).is_empty());
    }

    #[test]
    fn tool_call_chunk_yields_start_and_argument_deltas() {
        let chunk = json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 1,
                        "id": "call_1",
                        "function": {"name": "echo", "arguments": "{\"mes"}
                    }]
                }
            }]
        });
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![
                LlmDelta::ToolCallStart {
                    index: 1,
                    id: "call_1".into(),
                    name: "echo".into(),
                },
                LlmDelta::ToolCallArguments {
                    index: 1,
                    fragment: "{\"mes".into(),
                },
            ]
        );
    }

    #[test]
    fn argument_fragments_without_id_or_name_are_not_starts() {
        let chunk = json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{"index": 0, "function": {"arguments": "..."}}]
                }
            }]
        });
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::ToolCallArguments {
                index: 0,
                fragment: "...".into(),
            }]
        );
    }

    #[test]
    fn line_processing() {
        assert_eq!(process_line(""), Ok(LineAction::Ignore));
        assert_eq!(process_line(": keep-alive"), Ok(LineAction::Ignore));
        assert_eq!(process_line("event: message"), Ok(LineAction::Ignore));
        assert_eq!(process_line("data: [DONE]"), Ok(LineAction::Finished));
        assert_eq!(
            process_line("data:{\"choices\":[{\"delta\":{\"content\":\"x\"}}]}"),
            Ok(LineAction::Deltas(vec![LlmDelta::Text("x".into())]))
        );
        assert!(process_line("data: {broken").is_err());
    }

    #[test]
    fn finish_reason_chunk_yields_a_finish_delta() {
        let chunk = json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::FinishReason(FinishReason::Stop)]
        );
        let chunk = json!({"choices": [{"finish_reason": "length"}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::FinishReason(FinishReason::Length)]
        );
        let chunk = json!({"choices": [{"finish_reason": "tool_calls"}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::FinishReason(FinishReason::ToolCalls)]
        );
        // Unknown provider-specific reasons are kept, not dropped.
        let chunk = json!({"choices": [{"finish_reason": "function_call"}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::FinishReason(FinishReason::Other(
                "function_call".into()
            ))]
        );
    }

    #[test]
    fn in_band_error_chunk_is_a_provider_error() {
        let line = r#"data: {"error": {"message": "boom", "code": "server_error"}}"#;
        match process_line(line) {
            Ok(LineAction::Error(err)) => {
                assert!(matches!(err, AgentError::LlmProvider { status: None, .. }));
                assert!(err.to_string().contains("boom"), "{err}");
            }
            other => panic!("expected an in-band error, got {other:?}"),
        }
    }

    #[test]
    fn malformed_chunk_is_a_provider_error() {
        let err = process_line("data: not json").unwrap_err();
        assert!(matches!(err, AgentError::LlmProvider { .. }));
    }

    #[tokio::test]
    async fn multibyte_text_survives_split_network_chunks() {
        let line = r#"data: {"choices":[{"delta":{"content":"中文🙂"},"finish_reason":"stop"}]}"#;
        for suffix in ["\n\ndata: [DONE]", ""] {
            let response = format!("{line}{suffix}");
            // One byte per chunk splits every multibyte character, including
            // when the provider closes without a final newline.
            let chunks = response
                .as_bytes()
                .chunks(1)
                .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
                .collect::<Vec<_>>();
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut state = SseState::new(futures::stream::iter(chunks), deadline);

            assert_eq!(
                state.next_item().await,
                Some(Ok(LlmDelta::FinishReason(FinishReason::Stop)))
            );
            assert_eq!(
                state.next_item().await,
                Some(Ok(LlmDelta::Text("中文🙂".into())))
            );
            assert_eq!(state.next_item().await, None);
        }
    }

    #[tokio::test]
    async fn done_without_trailing_newline_ends_the_stream_cleanly() {
        // Some providers close the connection right after `[DONE]` without a
        // final newline. It is still an explicit end, not a truncated stream.
        let bytes =
            futures::stream::iter(vec![Ok::<_, reqwest::Error>(Bytes::from("data: [DONE]"))]);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut state = SseState::new(bytes, deadline);
        assert!(state.next_item().await.is_none());
    }

    #[tokio::test]
    async fn prompt_body_streams_well_formed_json_incrementally() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("hello"),
            ChatMessage::assistant("hi"),
        ];
        let tools = vec![json!({"type": "function", "function": {"name": "bash"}})];
        let mut body = PromptBody::new(Some("mock-model"), messages.into(), &tools, Some(64));
        let mut bytes = Vec::new();
        while let Some(item) = body.next().await {
            bytes.extend_from_slice(&item.expect("body chunk"));
        }
        let value: Value = serde_json::from_slice(&bytes).expect("valid JSON body");
        assert_eq!(value["model"], json!("mock-model"));
        assert_eq!(value["stream"], json!(true));
        assert_eq!(value["max_completion_tokens"], json!(64));
        assert_eq!(value["messages"].as_array().unwrap().len(), 3);
        assert_eq!(value["messages"][1]["content"], json!("hello"));
        assert_eq!(value["tools"][0]["function"]["name"], json!("bash"));
    }

    #[tokio::test]
    async fn prompt_body_omits_model_when_provider_selects_it() {
        let messages: Vec<ChatMessage> = vec![ChatMessage::user("hello")];
        let mut body = PromptBody::new(None, messages.into(), &[], None);
        let mut bytes = Vec::new();
        while let Some(item) = body.next().await {
            bytes.extend_from_slice(&item.expect("body chunk"));
        }
        let value: Value = serde_json::from_slice(&bytes).expect("valid JSON body");
        assert!(value.get("model").is_none());
        assert_eq!(value["stream"], json!(true));
    }

    #[test]
    fn assistant_tool_call_message_serialization() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("q"),
            ChatMessage::assistant_with_tool_calls(
                "",
                vec![crate::context::ToolCallRequest {
                    id: "c1".into(),
                    name: "echo".into(),
                    arguments: "{\"message\":\"hi\"}".into(),
                }],
            ),
            ChatMessage::tool("c1", "echo", "hi"),
        ];
        let wire = openai_messages(&messages);
        assert_eq!(wire[0], json!({"role": "system", "content": "sys"}));
        assert_eq!(wire[1], json!({"role": "user", "content": "q"}));
        assert_eq!(
            wire[2],
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "echo", "arguments": "{\"message\":\"hi\"}"}
                }]
            })
        );
        assert_eq!(
            wire[3],
            json!({"role": "tool", "tool_call_id": "c1", "content": "hi"})
        );
    }

    #[test]
    fn model_window_parsing_prefers_the_named_model() {
        let body = json!({"data": [
            {"id": "other", "max_model_len": 1_000},
            {"id": "test-model", "context_length": 4_096},
        ]});
        assert_eq!(parse_model_window(&body, Some("test-model")), Some(4_096));
        // A zero or missing value is not a usable window.
        assert_eq!(
            parse_model_window(
                &json!({"data": [{"id": "x", "max_model_len": 0}]}),
                Some("x")
            ),
            None
        );
        assert_eq!(parse_model_window(&json!({"data": []}), Some("x")), None);
    }

    #[test]
    fn model_window_parsing_without_a_name_uses_a_single_entry() {
        let one = json!({"data": [{"id": "auto", "max_model_len": 8_192}]});
        assert_eq!(parse_model_window(&one, None), Some(8_192));
        let many = json!({"data": [
            {"id": "a", "max_model_len": 1_000},
            {"id": "b", "max_model_len": 2_000}
        ]});
        assert_eq!(parse_model_window(&many, None), None);
    }

    #[tokio::test]
    async fn discover_model_window_reads_max_model_len() {
        let app = Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                Response::builder()
                    .body(Body::from(
                        r#"{"object":"list","data":[{"id":"test-model","max_model_len":65536}]}"#,
                    ))
                    .unwrap()
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = test_client(&format!("http://{addr}/v1"));
        assert_eq!(
            client.discover_model_window(Duration::from_secs(5)).await,
            Some(65_536)
        );
    }

    #[tokio::test]
    async fn discover_model_window_returns_none_on_provider_error() {
        let app = Router::new().route(
            "/v1/models",
            axum::routing::get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = test_client(&format!("http://{addr}/v1"));
        assert_eq!(
            client.discover_model_window(Duration::from_secs(5)).await,
            None
        );
    }

    // -- deadline coverage ---------------------------------------------------

    fn test_client(base_url: &str) -> LlmClient {
        let config = AppConfig {
            llm_base_url: base_url.into(),
            llm_api_key: String::new(),
            llm_model: Some("test-model".into()),
            llm_timeout: Duration::from_secs(60),
            tool_timeout: Duration::from_secs(60),
            turn_timeout: Duration::from_secs(300),
            context: crate::context::ContextConfig::default(),
            system_prompt: String::new(),
            max_tool_iterations: 1,
            max_concurrent_tool_calls: crate::config::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
        };
        LlmClient::new(&config)
    }

    /// Serve one handler at the chat-completions path on a random port.
    async fn start_server<H, F>(handler: H) -> String
    where
        H: Fn() -> F + Clone + Send + Sync + 'static,
        F: std::future::Future<Output = Response> + Send + 'static,
    {
        let app = Router::new().route(
            "/chat/completions",
            post(move || async move { handler().await }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    fn user_message() -> Vec<ChatMessage> {
        vec![ChatMessage::user("hi")]
    }

    #[tokio::test]
    async fn deadline_covers_waiting_for_response_headers() {
        // The connection is accepted but headers never arrive. The old code
        // had no deadline here, so the turn could hang indefinitely.
        let url = start_server(|| delayed_ok(Duration::from_secs(5))).await;
        let client = test_client(&url);
        let deadline = Instant::now() + Duration::from_millis(100);

        let start = Instant::now();
        let err = match client.stream_chat(deadline, user_message(), &[]).await {
            Ok(_) => panic!("expected the deadline to fire"),
            Err(err) => err,
        };
        assert_eq!(err, AgentError::Timeout);
        assert!(start.elapsed() < Duration::from_secs(2), "{err}");
    }

    #[tokio::test]
    async fn deadline_covers_error_body_read() {
        // Status headers arrive promptly, but the error body never finishes.
        // The status is already known, so we must still answer promptly.
        let url = start_server(|| async {
            Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Body::from_stream(
                    futures::stream::once(async {
                        Ok::<_, std::io::Error>(Bytes::from_static(b"partial "))
                    })
                    .chain(futures::stream::pending()),
                ))
                .unwrap()
        })
        .await;
        let client = test_client(&url);
        let deadline = Instant::now() + Duration::from_millis(100);

        let start = Instant::now();
        let err = match client.stream_chat(deadline, user_message(), &[]).await {
            Ok(_) => panic!("expected the deadline to fire"),
            Err(err) => err,
        };
        assert!(
            matches!(
                err,
                AgentError::LlmProvider {
                    status: Some(500),
                    ..
                }
            ),
            "{err}"
        );
        assert!(start.elapsed() < Duration::from_secs(2), "{err}");
    }

    #[tokio::test]
    async fn deadline_covers_stream_body_from_request_start() {
        // Headers arrive immediately, then the SSE body stalls. The deadline
        // must be the absolute one created before `send()`, not a fresh timer
        // started when the first byte was read.
        let url = start_server(|| async {
            Response::builder()
                .header(reqwest::header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(
                    futures::stream::once(async {
                        Ok::<_, std::io::Error>(Bytes::from_static(b": keep-alive\n\n"))
                    })
                    .chain(futures::stream::pending()),
                ))
                .unwrap()
        })
        .await;
        let client = test_client(&url);
        let deadline = Instant::now() + Duration::from_millis(100);

        let start = Instant::now();
        let mut stream = client
            .stream_chat(deadline, user_message(), &[])
            .await
            .expect("headers should arrive before the deadline");
        let item = stream
            .next()
            .await
            .expect("a stalled stream reports an error item");
        assert_eq!(item.unwrap_err(), AgentError::Timeout);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn complete_uses_the_same_deadline() {
        // Summary requests go through `complete()`; they are covered too.
        let url = start_server(|| delayed_ok(Duration::from_secs(5))).await;
        let client = test_client(&url);
        let deadline = Instant::now() + Duration::from_millis(100);

        let start = Instant::now();
        let err = client
            .complete(deadline, user_message(), 32)
            .await
            .unwrap_err();
        assert_eq!(err, AgentError::Timeout);
        assert!(start.elapsed() < Duration::from_secs(2), "{err}");
    }

    /// Helper for the delayed-header tests: return a response after `delay`.
    async fn delayed_ok(delay: Duration) -> Response {
        tokio::time::sleep(delay).await;
        Response::builder().body(Body::from("ok")).unwrap()
    }
}
