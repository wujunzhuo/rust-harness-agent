//! Upstream LLM client interface and protocol implementations.
//!
//! The engine talks to every upstream through [`LlmClient`], consuming
//! protocol-neutral [`LlmDelta`]s under an absolute [`Deadline`]. Protocol
//! modules own request serialization and stream parsing; [`chat`] implements
//! OpenAI-compatible chat completions, and other protocols (for example
//! Anthropic Messages) can implement [`LlmClient`] in a sibling module.
//!
//! Token counting lives in [`token`].

use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;
use serde_json::Value;
use tokio::time::Instant;

use crate::context::ChatMessage;
use crate::error::AgentError;

pub mod chat;
pub mod token;

pub use chat::ChatClient;
pub use token::{LlmTokenCounter, MESSAGE_OVERHEAD_TOKENS, REPLY_PRIMING_TOKENS, TokenizerKind};

/// Absolute instant by which one LLM request must be completely finished.
/// Created once by the caller and shared by every I/O phase of a request.
pub type Deadline = Instant;

/// Correlation metadata attached to one upstream LLM request.
///
/// Protocol clients should forward these to the provider/gateway where
/// supported. The OpenAI-compatible [`chat::ChatClient`] sends
/// `X-Session-Id`, `X-Turn-Id`, `X-Forwarded-For`, `X-Real-IP` and
/// `User-Agent` headers when present.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlmRequestContext {
    /// Harness session id (the conversation/thread).
    pub session_id: String,
    /// 1-based turn number within the session.
    pub turn_id: u64,
    /// Sanitized first hop of the incoming `X-Forwarded-For` chain.
    pub forwarded_for: Option<String>,
    /// Sanitized incoming `X-Real-IP`.
    pub real_ip: Option<String>,
    /// Sanitized incoming `User-Agent`.
    pub user_agent: Option<String>,
}

/// Stream of incremental assistant deltas returned by [`LlmClient::stream_chat`].
pub type DeltaStream = Pin<Box<dyn Stream<Item = Result<LlmDelta, AgentError>> + Send>>;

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
        /// Reasoning tokens when the provider breaks them out; `None` when it
        /// only reports a combined completion count.
        reasoning_tokens: Option<u64>,
    },
}

/// Why a completion stream ended, as reported by the provider in its final
/// chunk or message.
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
    pub(crate) fn from_wire(value: &str) -> Self {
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

/// Validate the terminal state of a streamed completion before saving a reply
/// or acting on tool calls. Providers that send only `[DONE]`, or use a
/// custom reason, remain supported.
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

/// Common interface implemented by upstream protocol clients.
///
/// Implementations translate between the engine's protocol-neutral
/// [`ChatMessage`]/[`LlmDelta`] model and one upstream wire format.
#[async_trait]
pub trait LlmClient: Send + Sync {
    /// Model name sent in requests. `None` lets the provider choose.
    fn model(&self) -> Option<&str>;

    /// Stream one completion under `deadline`.
    ///
    /// `tools` are the serialized tool definitions from
    /// [`crate::tool::ToolRegistry::openai_specs`]; each protocol maps them to
    /// its own wire format, and an empty slice omits tools entirely.
    /// `context` carries the harness `session_id`/`turn_id` and sanitized
    /// client correlation headers for upstream observability.
    async fn stream_chat(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        tools: &[Value],
        context: &LlmRequestContext,
    ) -> Result<DeltaStream, AgentError>;

    /// Non-streaming convenience: consume a streamed completion and return
    /// the accumulated assistant text under `deadline`. Used for context
    /// summaries. `context` carries the owning turn's correlation ids.
    async fn complete(
        &self,
        deadline: Deadline,
        messages: Vec<ChatMessage>,
        max_completion_tokens: u32,
        context: &LlmRequestContext,
    ) -> Result<String, AgentError>;
}
