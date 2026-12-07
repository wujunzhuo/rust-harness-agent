//! OpenAI-compatible streaming chat-completions client.
//!
//! Talks to any provider that implements `POST {base_url}/chat/completions`
//! with `stream: true` (OpenAI, DeepSeek, Moonshot, vLLM, ollama, ...).
//!
//! This module owns the wire protocol only: building the request, parsing the
//! SSE event stream into [`LlmDelta`]s, and classifying HTTP/transport
//! failures into [`AgentError`]s. Cancellation and overall deadlines are the
//! caller's responsibility — dropping the returned stream aborts the request,
//! and callers typically race it against a [`tokio_util::sync::CancellationToken`]
//! and `tokio::time::timeout` in [`crate::turn`].

use std::pin::Pin;
use std::time::Duration;

use futures::Stream;
use futures::stream::{StreamExt, unfold};
use reqwest::Client;
use reqwest::StatusCode;
use serde_json::{Value, json};

use crate::config::Config;
use crate::context::{ChatMessage, Role};
use crate::error::AgentError;

/// One incremental piece of a streamed assistant response.
#[derive(Debug, Clone, PartialEq)]
pub enum LlmDelta {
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
}

/// Client for one OpenAI-compatible provider.
#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    config: Config,
}

impl LlmClient {
    pub fn new(config: &Config) -> Self {
        // No request-level `.timeout()`: that deadline would also cut off long
        // streaming bodies. Connection setup is bounded via connect_timeout;
        // the overall stream deadline lives in the turn loop.
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .build()
            .expect("build reqwest client");
        Self {
            http,
            config: config.clone(),
        }
    }

    /// Stream one chat completion for `messages`.
    ///
    /// `tools` are pre-serialized OpenAI-format tool definitions (see
    /// [`crate::tools::ToolRegistry::openai_specs`]); an empty slice omits the
    /// `tools` field entirely.
    ///
    /// Returns a stream of deltas. The stream ends after the provider's
    /// `[DONE]` marker or a closed body. Errors are [`AgentError`]s with
    /// provider failures already classified (rate limit / auth / timeout /
    /// generic).
    pub async fn stream_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LlmDelta, AgentError>> + Send>>, AgentError> {
        let mut body = json!({
            "model": self.config.llm_model,
            "messages": openai_messages(messages),
            "stream": true,
        });
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }

        let mut request = self
            .http
            .post(self.config.chat_completions_url())
            .json(&body);
        if !self.config.llm_api_key.is_empty() {
            request = request.bearer_auth(&self.config.llm_api_key);
        }

        let response = request.send().await.map_err(classify_transport)?;
        let status = response.status();

        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after_ms = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|secs| secs.saturating_mul(1_000));
            return Err(AgentError::RateLimited { retry_after_ms });
        }

        if !status.is_success() {
            let detail = response.text().await.unwrap_or_default();
            let detail = detail.chars().take(500).collect::<String>();
            return Err(if status == StatusCode::UNAUTHORIZED
                || status == StatusCode::FORBIDDEN
            {
                AgentError::LlmAuth
            } else {
                AgentError::LlmProvider {
                    message: format!("HTTP {status}: {detail}"),
                    status: u16::try_from(status.as_u16()).ok(),
                }
            });
        }

        Ok(Box::pin(unfold(
            SseState::new(response.bytes_stream()),
            |mut state| async move { state.next_item().await.map(|item| (item, state)) },
        )))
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

/// Map internal chat messages onto the OpenAI chat-completions wire format.
pub fn openai_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|msg| match msg.role {
            Role::System => json!({ "role": "system", "content": msg.content }),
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
        })
        .collect()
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
    Ok(LineAction::Deltas(deltas_from_chunk(&chunk)))
}

/// Extract deltas from one parsed chat-completion chunk.
fn deltas_from_chunk(chunk: &Value) -> Vec<LlmDelta> {
    let mut deltas = Vec::new();
    let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
        return deltas;
    };
    for choice in choices {
        let Some(delta) = choice.get("delta") else {
            continue;
        };
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            if !text.is_empty() {
                deltas.push(LlmDelta::Text(text.to_string()));
            }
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
                {
                    if !args.is_empty() {
                        deltas.push(LlmDelta::ToolCallArguments {
                            index,
                            fragment: args.to_string(),
                        });
                    }
                }
            }
        }
    }
    deltas
}

/// Byte-stream state machine behind [`LlmClient::stream_chat`].
///
/// Buffers partial SSE lines, serves one [`LlmDelta`] per poll (extra deltas
/// from a multi-delta line are queued in `pending`), and stops at `[DONE]`
/// or EOF. Dropping the state drops the underlying HTTP response, which
/// aborts the request — that is how cancellation interrupts the stream.
struct SseState {
    bytes: Pin<Box<dyn Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>,
    buffer: String,
    pending: std::vec::IntoIter<LlmDelta>,
    finished: bool,
}

impl SseState {
    fn new(
        bytes: impl Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
    ) -> Self {
        Self {
            bytes: Box::pin(bytes),
            buffer: String::new(),
            pending: Vec::new().into_iter(),
            finished: false,
        }
    }

    /// Pull the next delta; `None` ends the stream.
    async fn next_item(&mut self) -> Option<Result<LlmDelta, AgentError>> {
        if let Some(delta) = self.pending.next() {
            return Some(Ok(delta));
        }
        if self.finished {
            return None;
        }
        loop {
            // 1. Serve complete lines already in the buffer.
            if let Some(pos) = self.buffer.find('\n') {
                let line: String = self.buffer.drain(..=pos).collect();
                match process_line(&line) {
                    Ok(LineAction::Ignore) => continue,
                    Ok(LineAction::Deltas(deltas)) => {
                        let mut iter = deltas.into_iter();
                        if let Some(first) = iter.next() {
                            self.pending = iter;
                            return Some(Ok(first));
                        }
                    }
                    Ok(LineAction::Finished) => {
                        self.finished = true;
                        return None;
                    }
                    Err(err) => return Some(Err(err)),
                }
            }

            // 2. Otherwise pull more bytes.
            match self.bytes.next().await {
                Some(Ok(chunk)) => {
                    self.buffer.push_str(&String::from_utf8_lossy(&chunk));
                }
                Some(Err(err)) => return Some(Err(classify_transport(err))),
                None => {
                    // EOF: process a trailing line that lacked a newline.
                    self.finished = true;
                    let rest = std::mem::take(&mut self.buffer);
                    if !rest.trim().is_empty() {
                        if let Ok(LineAction::Deltas(deltas)) = process_line(&rest) {
                            let mut iter = deltas.into_iter();
                            if let Some(first) = iter.next() {
                                self.pending = iter;
                                return Some(Ok(first));
                            }
                        }
                    }
                    return None;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_chunk_yields_text_delta() {
        let chunk = json!({"choices": [{"delta": {"content": "hi"}}]});
        assert_eq!(
            deltas_from_chunk(&chunk),
            vec![LlmDelta::Text("hi".into())]
        );
        // Empty content yields nothing.
        let chunk = json!({"choices": [{"delta": {"content": ""}}]});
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
        assert_eq!(
            process_line("data: [DONE]"),
            Ok(LineAction::Finished)
        );
        assert_eq!(
            process_line("data:{\"choices\":[{\"delta\":{\"content\":\"x\"}}]}"),
            Ok(LineAction::Deltas(vec![LlmDelta::Text("x".into())]))
        );
        assert!(process_line("data: {broken").is_err());
    }

    #[test]
    fn malformed_chunk_is_a_provider_error() {
        let err = process_line("data: not json").unwrap_err();
        assert!(matches!(err, AgentError::LlmProvider { .. }));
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
}