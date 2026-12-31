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

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::Stream;
use futures::stream::{StreamExt, unfold};
use reqwest::Client;
use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::time::Instant;

use crate::agent::AgentConfig;
use crate::context::{ChatMessage, Role};
use crate::error::AgentError;

use super::{
    Deadline, DeltaStream, FinishReason, LlmClient, LlmDelta, LlmRequestContext,
    validate_completion,
};

/// Correlation headers attached to upstream chat-completion requests.
const SESSION_ID_HEADER: &str = "X-Session-Id";
const TURN_ID_HEADER: &str = "X-Turn-Id";
const FORWARDED_FOR_HEADER: &str = "X-Forwarded-For";
const REAL_IP_HEADER: &str = "X-Real-IP";

/// Fallback backoff for transient connect / 5xx failures (HTTP 429 uses the
/// configured `rate_limit_backoff_ms` / `rate_limit_max_backoff_ms` policy).
const RETRY_BACKOFF: Duration = Duration::from_millis(500);

/// Client for one OpenAI-compatible provider.
#[derive(Clone)]
pub struct ChatClient {
    http: Client,
    config: AgentConfig,
}

impl ChatClient {
    /// Model name sent in chat-completions requests. `None` omits the field.
    pub fn model(&self) -> Option<&str> {
        self.config
            .llm_model
            .as_deref()
            .filter(|model| !model.is_empty())
    }

    pub fn new(config: &AgentConfig) -> Self {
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

    fn chat_completions_url(&self) -> String {
        format!(
            "{}/chat/completions",
            self.config.llm_base_url.trim_end_matches('/')
        )
    }

    /// Stream one chat completion under `deadline` with the agent's configured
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
        context: &LlmRequestContext,
    ) -> Result<DeltaStream, AgentError> {
        let limit = i32::try_from(self.config.context.max_output_tokens).map_err(|_| {
            AgentError::Internal("max output tokens exceeds the supported integer range".into())
        })?;
        self.stream_chat_with(deadline, messages, tools, Some(limit as u32), context)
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
        context: &LlmRequestContext,
    ) -> Result<DeltaStream, AgentError> {
        let messages = Arc::new(messages);
        // Only failures before the body starts streaming are safe to retry:
        // once deltas reach the client, replaying them would duplicate output.
        let mut rate_limit_retries = 0usize;
        let mut other_retried = false;
        loop {
            match self
                .send_chat(
                    deadline,
                    messages.clone(),
                    tools,
                    max_completion_tokens,
                    context,
                )
                .await
            {
                Ok(response) => {
                    return Ok(Box::pin(unfold(
                        SseState::new(response.bytes_stream(), deadline),
                        |mut state| async move { state.next_item().await.map(|item| (item, state)) },
                    )));
                }
                Err((err, backoff)) => {
                    let delay = match &err {
                        AgentError::RateLimited { retry_after_ms } => {
                            (rate_limit_retries < self.config.max_rate_limit_retries).then(|| {
                                let ms = retry_after_ms
                                    .unwrap_or(self.config.rate_limit_backoff_ms)
                                    .min(self.config.rate_limit_max_backoff_ms);
                                Duration::from_millis(ms)
                            })
                        }
                        // Transient connect/5xx failures keep one fallback retry.
                        _ if !other_retried => backoff,
                        _ => None,
                    };
                    if let Some(delay) = delay {
                        // The backoff must fit inside the absolute deadline
                        // and leave time for the retried request itself.
                        if Instant::now()
                            .checked_add(delay)
                            .is_some_and(|wake| wake < deadline)
                        {
                            match err {
                                AgentError::RateLimited { .. } => {
                                    rate_limit_retries = rate_limit_retries.saturating_add(1);
                                }
                                _ => other_retried = true,
                            }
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
        context: &LlmRequestContext,
    ) -> Result<reqwest::Response, (AgentError, Option<Duration>)> {
        let body = PromptBody::new(self.model(), messages, tools, max_completion_tokens);
        let url = self.chat_completions_url();
        tracing::debug!(
            model = self.model().unwrap_or("<provider-default>"),
            session_id = %context.session_id,
            turn_id = context.turn_id,
            messages = body.messages.len(),
            tools = tools.len(),
            url = %url,
            "sending chat completion request"
        );
        let mut request = self
            .http
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .body(reqwest::Body::wrap_stream(body));
        if !self.config.llm_api_key.is_empty() {
            request = request.bearer_auth(&self.config.llm_api_key);
        }
        if !context.session_id.is_empty() {
            request = request.header(SESSION_ID_HEADER, &context.session_id);
        }
        if context.turn_id != 0 {
            request = request.header(TURN_ID_HEADER, context.turn_id.to_string());
        }
        if let Some(forwarded_for) = &context.forwarded_for {
            request = request.header(FORWARDED_FOR_HEADER, forwarded_for);
        }
        if let Some(real_ip) = &context.real_ip {
            request = request.header(REAL_IP_HEADER, real_ip);
        }
        if let Some(user_agent) = &context.user_agent {
            request = request.header(reqwest::header::USER_AGENT, user_agent);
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
        tracing::debug!(
            status = %status,
            model = ?self.model(),
            session_id = %context.session_id,
            turn_id = context.turn_id,
            "LLM response received"
        );

        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after_ms = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|secs| secs.saturating_mul(1_000));
            // The retry budget and backoff cap live in `stream_chat_with`.
            return Err((AgentError::RateLimited { retry_after_ms }, None));
        }

        if !status.is_success() {
            tracing::warn!(
                status = %status,
                model = ?self.model(),
                session_id = %context.session_id,
                turn_id = context.turn_id,
                "LLM request failed"
            );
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
        context: &LlmRequestContext,
    ) -> Result<String, AgentError> {
        let mut stream = self
            .stream_chat_with(
                deadline,
                messages,
                &[],
                Some(max_completion_tokens),
                context,
            )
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

#[async_trait]
impl LlmClient for ChatClient {
    fn model(&self) -> Option<&str> {
        ChatClient::model(self)
    }

    async fn stream_chat(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        tools: &[Value],
        context: &LlmRequestContext,
    ) -> Result<DeltaStream, AgentError> {
        ChatClient::stream_chat(self, deadline, messages, tools, context).await
    }

    async fn complete(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        max_completion_tokens: u32,
        context: &LlmRequestContext,
    ) -> Result<String, AgentError> {
        ChatClient::complete(self, deadline, messages, max_completion_tokens, context).await
    }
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

/// Build the OpenAI `content` field. Text-only messages stay strings; images
/// are appended as standard `image_url` parts pointing at their URLs.
fn wire_content(msg: &ChatMessage) -> Value {
    if msg.images.is_empty() {
        return json!(msg.content);
    }
    let mut parts = Vec::new();
    if !msg.content.is_empty() {
        parts.push(json!({ "type": "text", "text": msg.content }));
    }
    for image in &msg.images {
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": image.url },
        }));
    }
    json!(parts)
}

/// Map one internal message onto the OpenAI chat-completions wire format.
pub fn message_to_wire(msg: &ChatMessage) -> Value {
    match msg.role {
        Role::System => json!({ "role": "system", "content": wire_content(msg) }),
        Role::Developer => json!({ "role": "developer", "content": wire_content(msg) }),
        Role::User => json!({ "role": "user", "content": wire_content(msg) }),
        Role::Assistant => {
            if msg.tool_calls.is_empty() {
                json!({ "role": "assistant", "content": wire_content(msg) })
            } else {
                json!({
                    "role": "assistant",
                    // OpenAI expects null content when only tool calls.
                    "content": if msg.content.is_empty() && msg.images.is_empty() {
                        Value::Null
                    } else {
                        wire_content(msg)
                    },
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
            "content": wire_content(msg),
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
        // Omitting `model` lets the provider choose; The provider also supports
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
        let reasoning_tokens = usage
            .get("completion_tokens_details")
            .or_else(|| usage.get("output_tokens_details"))
            .and_then(Value::as_object)
            .and_then(|details| {
                details
                    .get("reasoning_tokens")
                    .or_else(|| details.get("reasoningTokens"))
                    .and_then(Value::as_u64)
            });
        deltas.push(LlmDelta::Usage {
            prompt_tokens: number("prompt_tokens", "input_tokens"),
            completion_tokens: number("completion_tokens", "output_tokens"),
            total_tokens: number("total_tokens", "total_tokens"),
            reasoning_tokens,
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
        // `reasoning`, some proxies use `thinking`. Skip empty strings so a
        // provider padding `reasoning_content: ""` does not shadow another
        // field carrying the real reasoning text.
        let reasoning = ["reasoning_content", "reasoning", "thinking"]
            .into_iter()
            .find_map(|key| {
                delta
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
            });
        if let Some(text) = reasoning {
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

/// Byte-stream state machine behind [`ChatClient::stream_chat`].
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
        // An empty field must not shadow the real reasoning in another field.
        let chunk =
            json!({"choices": [{"delta": {"reasoning_content": "", "reasoning": "actual"}}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::Reasoning("actual".into())]
        );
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

    #[test]
    fn message_to_wire_emits_image_url_parts() {
        let message =
            crate::context::ChatMessage::user("look").with_images(vec![crate::context::ImageRef {
                url: "https://img.example/a.png".into(),
                mime: "image/png".into(),
            }]);
        let wire = message_to_wire(&message);
        assert_eq!(wire["role"], json!("user"));
        assert_eq!(wire["content"][0]["type"], json!("text"));
        assert_eq!(wire["content"][0]["text"], json!("look"));
        assert_eq!(wire["content"][1]["type"], json!("image_url"));
        assert_eq!(
            wire["content"][1]["image_url"]["url"],
            json!("https://img.example/a.png")
        );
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

    // -- deadline coverage ---------------------------------------------------

    fn test_client(base_url: &str) -> ChatClient {
        let config = AgentConfig {
            llm_base_url: base_url.into(),
            llm_api_key: String::new(),
            llm_model: Some("test-model".into()),
            llm_timeout: Duration::from_secs(60),
            tool_timeout: Duration::from_secs(60),
            turn_timeout: Duration::from_secs(300),
            context: crate::context::ContextPolicy::default(),
            system_prompt: String::new(),
            max_tool_iterations: 1,
            max_concurrent_tool_calls: crate::policy::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
            max_rate_limit_retries: crate::policy::DEFAULT_MAX_RATE_LIMIT_RETRIES,
            rate_limit_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_BACKOFF_MS,
            rate_limit_max_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_MAX_BACKOFF_MS,
            degrade_on_rate_limit: false,
        };
        ChatClient::new(&config)
    }

    #[test]
    fn base_url_trailing_slash_is_normalized() {
        let client = test_client("https://example.com/v1/");
        assert_eq!(
            client.chat_completions_url(),
            "https://example.com/v1/chat/completions"
        );
    }

    /// Serve one handler at the chat-completions path on a random port.
    async fn start_server<H, F>(handler: H) -> String
    where
        H: Fn() -> F + Clone + Send + Sync + 'static,
        F: std::future::Future<Output = Response> + Send + 'static,
    {
        let agent = Router::new().route(
            "/chat/completions",
            post(move || async move { handler().await }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, agent).await.unwrap();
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
        let err = match client
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
            .await
        {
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
        let err = match client
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
            .await
        {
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
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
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
            .complete(deadline, user_message(), 32, &LlmRequestContext::default())
            .await
            .unwrap_err();
        assert_eq!(err, AgentError::Timeout);
        assert!(start.elapsed() < Duration::from_secs(2), "{err}");
    }

    #[tokio::test]
    async fn sends_session_and_turn_correlation_headers() {
        use axum::http::HeaderMap;

        let recorded = Arc::new(std::sync::Mutex::new(None::<(String, String)>));
        let captured = recorded.clone();
        let agent = Router::new().route(
            "/chat/completions",
            post(move |headers: HeaderMap| {
                let captured = captured.clone();
                async move {
                    let session = headers
                        .get("x-session-id")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or_default()
                        .to_string();
                    let turn = headers
                        .get("x-turn-id")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or_default()
                        .to_string();
                    *captured.lock().unwrap() = Some((session, turn));
                    Response::builder()
                        .header(reqwest::header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from("data: [DONE]\n\n"))
                        .unwrap()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, agent).await.unwrap();
        });
        let client = test_client(&format!("http://{addr}"));
        let context = LlmRequestContext {
            session_id: "session-42".into(),
            turn_id: 7,
            ..LlmRequestContext::default()
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let _ = client
            .stream_chat(deadline, user_message(), &[], &context)
            .await
            .expect("headers path should open a stream");
        assert_eq!(
            recorded.lock().unwrap().clone(),
            Some(("session-42".into(), "7".into()))
        );
    }

    /// Helper for the delayed-header tests: return a response after `delay`.
    async fn delayed_ok(delay: Duration) -> Response {
        tokio::time::sleep(delay).await;
        Response::builder().body(Body::from("ok")).unwrap()
    }

    #[tokio::test]
    async fn sends_client_correlation_headers() {
        use axum::http::HeaderMap;

        let recorded = Arc::new(std::sync::Mutex::new(None::<HeaderMap>));
        let captured = recorded.clone();
        let agent = Router::new().route(
            "/chat/completions",
            post(move |headers: HeaderMap| {
                let captured = captured.clone();
                async move {
                    *captured.lock().unwrap() = Some(headers);
                    Response::builder()
                        .header(reqwest::header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from("data: [DONE]\n\n"))
                        .unwrap()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, agent).await.unwrap();
        });
        let client = test_client(&format!("http://{addr}"));
        let deadline = Instant::now() + Duration::from_secs(5);
        let context = LlmRequestContext {
            session_id: "session-1".into(),
            turn_id: 3,
            forwarded_for: Some("203.0.113.9".into()),
            real_ip: Some("203.0.113.9".into()),
            user_agent: Some("client/1.0".into()),
        };
        let _ = client
            .stream_chat(deadline, user_message(), &[], &context)
            .await
            .expect("headers path should open a stream");
        let headers = recorded.lock().unwrap().clone().unwrap();
        assert_eq!(headers.get("x-forwarded-for").unwrap(), "203.0.113.9");
        assert_eq!(headers.get("x-real-ip").unwrap(), "203.0.113.9");
        assert_eq!(
            headers.get(reqwest::header::USER_AGENT).unwrap(),
            "client/1.0"
        );
        assert!(headers.get("x-trace-id").is_none());

        let _ = client
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
            .await
            .expect("headers path should open a stream");
        let headers = recorded.lock().unwrap().clone().unwrap();
        assert!(headers.get("x-forwarded-for").is_none());
        assert!(headers.get("x-trace-id").is_none());
        assert_ne!(
            headers
                .get(reqwest::header::USER_AGENT)
                .and_then(|value| value.to_str().ok()),
            Some("client/1.0")
        );
    }

    #[tokio::test]
    async fn rate_limit_retries_are_bounded_by_config() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        for max_retries in [0usize, 2] {
            let attempts = Arc::new(AtomicUsize::new(0));
            let counted = attempts.clone();
            let url = start_server(move || {
                let counted = counted.clone();
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .body(Body::empty())
                        .unwrap()
                }
            })
            .await;
            let mut client = test_client(&url);
            client.config.max_rate_limit_retries = max_retries;
            client.config.rate_limit_backoff_ms = 1;
            client.config.rate_limit_max_backoff_ms = 5;
            let deadline = Instant::now() + Duration::from_secs(5);

            let err = match client
                .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
                .await
            {
                Ok(_) => panic!("expected a rate limit error"),
                Err(err) => err,
            };
            assert!(matches!(err, AgentError::RateLimited { .. }), "{err}");
            assert_eq!(attempts.load(Ordering::SeqCst), max_retries + 1);
        }
    }

    #[tokio::test]
    async fn rate_limit_retry_recovers_and_complete_shares_the_policy() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let attempts = Arc::new(AtomicUsize::new(0));
        let counted = attempts.clone();
        let url = start_server(move || {
            let counted = counted.clone();
            async move {
                if counted.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .body(Body::empty())
                        .unwrap();
                }
                Response::builder()
                    .header(reqwest::header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n",
                    )))
                    .unwrap()
            }
        })
        .await;
        let mut client = test_client(&url);
        client.config.max_rate_limit_retries = 1;
        client.config.rate_limit_backoff_ms = 1;
        client.config.rate_limit_max_backoff_ms = 5;
        let deadline = Instant::now() + Duration::from_secs(5);

        let text = client
            .complete(deadline, user_message(), 32, &LlmRequestContext::default())
            .await
            .expect("retry should recover");
        assert_eq!(text, "ok");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn rate_limit_backoff_is_capped_and_never_exceeds_deadline() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Retry-After: 60 is capped to 10ms so the retry stays inside the
        // deadline (and the test does not wait a minute).
        let attempts = Arc::new(AtomicUsize::new(0));
        let counted = attempts.clone();
        let url = start_server(move || {
            let counted = counted.clone();
            async move {
                if counted.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header(reqwest::header::RETRY_AFTER, "60")
                        .body(Body::empty())
                        .unwrap();
                }
                Response::builder()
                    .header(reqwest::header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from("data: [DONE]\n\n"))
                    .unwrap()
            }
        })
        .await;
        let mut client = test_client(&url);
        client.config.max_rate_limit_retries = 1;
        client.config.rate_limit_max_backoff_ms = 10;
        let deadline = Instant::now() + Duration::from_millis(500);
        let start = Instant::now();
        let _ = client
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
            .await
            .expect("capped backoff should fit the deadline");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(start.elapsed() < Duration::from_secs(2));

        // When the backoff cannot fit the deadline, return the 429 immediately.
        let url = start_server(|| async {
            Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .body(Body::empty())
                .unwrap()
        })
        .await;
        let mut client = test_client(&url);
        client.config.max_rate_limit_retries = 3;
        client.config.rate_limit_backoff_ms = 500;
        client.config.rate_limit_max_backoff_ms = 2_000;
        let deadline = Instant::now() + Duration::from_millis(100);
        let start = Instant::now();
        let err = match client
            .stream_chat(deadline, user_message(), &[], &LlmRequestContext::default())
            .await
        {
            Ok(_) => panic!("expected a rate limit error"),
            Err(err) => err,
        };
        assert!(matches!(err, AgentError::RateLimited { .. }), "{err}");
        assert!(start.elapsed() < Duration::from_millis(500));
    }
}
