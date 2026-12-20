//! Session storage interfaces. Agent profiles live in [`crate::agent::profile`].
//!
//! The message log is append-only and uses a DSH-style envelope subset:
//! `{ "seq": n, "time": ms, "type": "...", "data": {}, "surfaceOp"?, "ignorable"? }`.
//! Payloads are an engine projection, not full DSH `ContentBlock`/`TokenUsage`.
//! We reuse DSH's envelope and message event names; clients that understand
//! only the envelope can still skip engine extensions via `ignorable`.
//! `seq` is store-assigned,
//! monotonic within a session, and doubles as the session version and the
//! history cursor. `compaction/checkpoint` and `usage` are
//! engine extensions, filtered out of prompts and replay but retained in the
//! log.

use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::context::{ImageRef, Role, ToolCallRequest};

use crate::error::StoreError;

pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

mod http;
mod memory;
mod sqlite;

pub use http::{HttpSessionStore, StoreTokenProvider};
pub use memory::MemorySessionStore;
pub use sqlite::SqliteStore;

pub type Result<T> = std::result::Result<T, StoreError>;

/// Version information for one session: the maximum event seq and the seq of
/// the newest compaction checkpoint (zero when the session has none).
/// Returned together so a turn can seek directly to the checkpoint instead of
/// scanning the event log backwards.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct StoreVersion {
    pub version: u64,
    pub checkpoint: u64,
    /// Serialized SummaryCheckpoint from the newest checkpoint event.
    #[serde(default)]
    pub checkpoint_summary: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
}

/// DSH-compatible event types. The engine uses a subset; non-transcript kinds
/// are ignored for prompts and replay. `ToolCall` is accepted for reading DSH
/// logs: the engine persists tool calls inside assistant messages and tool
/// results as `ToolResult`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MessageKind {
    #[serde(rename = "user/message")]
    User,
    #[serde(rename = "assistant/message")]
    Assistant,
    /// Accepted for reading DSH logs; this engine persists tool calls inside
    /// assistant messages instead.
    #[serde(rename = "tool/call")]
    ToolCall,
    #[serde(rename = "tool/result")]
    ToolResult,
    #[serde(rename = "system/message")]
    System,
    /// Engine extension: serialized `SummaryCheckpoint` in `data.content`.
    #[serde(rename = "compaction/checkpoint")]
    Checkpoint,
    /// Engine extension: a serialized [`Usage`] record after each turn.
    /// Named `usage` after the DSH community's proposed record name; marked
    /// `ignorable: true` so a strict DSH reader may skip it. Metadata only,
    /// never part of the transcript. Always appended as the newest event with
    /// the next monotonically increasing `seq`; existing events are never
    /// modified, reordered, or inserted before it.
    #[serde(rename = "usage")]
    Usage,
}

impl MessageKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user/message",
            Self::Assistant => "assistant/message",
            Self::ToolCall => "tool/call",
            Self::ToolResult => "tool/result",
            Self::System => "system/message",
            Self::Checkpoint => "compaction/checkpoint",
            Self::Usage => "usage",
        }
    }

    /// Whether this event is shown to the model and replayed to clients.
    pub fn is_transcript(self) -> bool {
        !matches!(self, Self::Checkpoint | Self::Usage)
    }
}

impl std::fmt::Display for MessageKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for MessageKind {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "user/message" => Ok(Self::User),
            "assistant/message" => Ok(Self::Assistant),
            "tool/call" => Ok(Self::ToolCall),
            "tool/result" => Ok(Self::ToolResult),
            "system/message" => Ok(Self::System),
            "compaction/checkpoint" => Ok(Self::Checkpoint),
            "usage" => Ok(Self::Usage),
            other => Err(format!("unknown message kind: {other}")),
        }
    }
}

/// Payload of a DSH-style event. Engine fields live here; the envelope stays
/// stable for other clients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageData {
    pub role: Role,
    pub turn_id: u64,
    pub content: String,
    #[serde(default)]
    pub images: Vec<ImageRef>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallRequest>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

/// Token accounting for one user turn, appended as a `usage` event.
///
/// Used for context maintenance and auxiliary usage display, not for billing
/// reconciliation. Provider usage is authoritative; when a call omits it the
/// pre-flight estimate is used instead and `estimated` is set.
///
/// Input tokens are deliberately **not** summed across calls: every call
/// re-sends the system prompt and the accumulated history, so a sum grows far
/// larger than the actual context. Only the last call's prompt size describes
/// the prompt the model finally saw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Usage {
    /// Input tokens of the **last** LLM call in the turn (billed, or estimated
    /// when `estimated` is true). The provider's view of the final prompt.
    pub prompt_tokens: u64,
    /// Output/completion tokens summed across the turn's calls, reasoning
    /// included (billed, or estimated when `estimated` is true). Display only.
    pub completion_tokens: u64,
    /// Highest transcript `seq` included in the last prompt. Messages after it
    /// are new since that call, so their estimated tokens form the delta added
    /// to `prompt_tokens` for the next pre-flight decision.
    pub covered_seq: i64,
    /// Output tokens of the **last** call, and the reasoning portion of them.
    /// Together with `prompt_tokens` these form the next prompt baseline:
    /// the assistant reply is re-sent as history, reasoning is not.
    pub last_completion_tokens: u64,
    /// Reasoning tokens within `last_completion_tokens`, from the provider when
    /// reported, otherwise estimated from the reasoning/reply character ratio.
    pub reasoning_tokens: u64,
    /// Number of LLM calls made in this turn.
    pub llm_calls: u32,
    /// True when at least one call had no provider usage and estimates were used.
    pub estimated: bool,
    /// 1-based turn these counts belong to.
    pub turn_id: u64,
    /// Unix milliseconds when the record was written.
    pub time: i64,
}

/// One append-only event in a session log, with a DSH-style envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredMessage {
    /// Store-assigned monotonic id; zero before append.
    #[serde(default)]
    pub seq: u64,
    /// Unix milliseconds.
    pub time: i64,
    #[serde(rename = "type")]
    pub kind: MessageKind,
    pub data: MessageData,
    /// DSH surface intent for transcript events (`"append"`). Absent on
    /// metadata-only events, which never enter model history.
    #[serde(default, rename = "surfaceOp", skip_serializing_if = "Option::is_none")]
    pub surface_op: Option<String>,
    /// DSH reader hint: unknown metadata events may be safely skipped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignorable: Option<bool>,
}

impl std::ops::Deref for StoredMessage {
    type Target = MessageData;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

#[async_trait]
pub trait SessionStore: Send + Sync {
    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()>;

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>>;

    /// Soft-delete a session. The append-only message log is untouched.
    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool>;

    async fn close(&self) -> Result<()> {
        Ok(())
    }

    /// Maximum event seq and the seq of the newest checkpoint (both zero when
    /// absent). Backends must update the checkpoint seq and summary when a
    /// `compaction/checkpoint` event is appended; a turn then reads history
    /// after that seq instead of scanning the whole log.
    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion>;

    /// Append one event. `expected_version = Some(v)` is a compare-and-swap.
    /// Returns the newly assigned seq.
    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64>;

    /// Events after the newest checkpoint. `after_seq` is clamped to that
    /// checkpoint (exclusive), so callers can never read the log from the
    /// beginning.
    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>>;
}

#[async_trait]
pub trait SessionStoreDelegate: Send + Sync {
    fn inner_store(&self) -> &dyn SessionStore;

    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()> {
        self.inner_store()
            .create_session(agent, subject, session)
            .await
    }

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        self.inner_store()
            .list_sessions(agent, subject, after, limit)
            .await
    }

    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
        self.inner_store()
            .delete_session(agent, subject, session)
            .await
    }

    async fn close(&self) -> Result<()> {
        self.inner_store().close().await
    }

    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion> {
        self.inner_store().version(agent, subject, session).await
    }

    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64> {
        self.inner_store()
            .append_message(agent, subject, session, expected_version, message)
            .await
    }

    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>> {
        self.inner_store()
            .load_message_history(agent, subject, session, after_seq, limit)
            .await
    }
}

#[async_trait]
impl<T: SessionStoreDelegate> SessionStore for T {
    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()> {
        SessionStoreDelegate::create_session(self, agent, subject, session).await
    }

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        SessionStoreDelegate::list_sessions(self, agent, subject, after, limit).await
    }

    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
        SessionStoreDelegate::delete_session(self, agent, subject, session).await
    }

    async fn close(&self) -> Result<()> {
        SessionStoreDelegate::close(self).await
    }

    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion> {
        SessionStoreDelegate::version(self, agent, subject, session).await
    }

    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64> {
        SessionStoreDelegate::append_message(
            self,
            agent,
            subject,
            session,
            expected_version,
            message,
        )
        .await
    }

    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>> {
        SessionStoreDelegate::load_message_history(self, agent, subject, session, after_seq, limit)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn usage_kind_is_metadata() {
        assert_eq!(MessageKind::Usage.as_str(), "usage");
        assert_eq!(
            "usage".parse::<MessageKind>().unwrap(),
            MessageKind::Usage
        );
        assert_eq!(
            serde_json::to_string(&MessageKind::Usage).unwrap(),
            "\"usage\""
        );
        assert!(!MessageKind::Usage.is_transcript());
        assert!(!MessageKind::Checkpoint.is_transcript());
        assert!(MessageKind::User.is_transcript());
    }

    struct CountingWrapper {
        inner: MemorySessionStore,
        deletes: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl SessionStoreDelegate for CountingWrapper {
        fn inner_store(&self) -> &dyn SessionStore {
            &self.inner
        }

        async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
            self.deletes.fetch_add(1, Ordering::SeqCst);
            self.inner_store()
                .delete_session(agent, subject, session)
                .await
        }
    }

    #[tokio::test]
    async fn delegate_forwards_and_overrides() {
        let deletes = Arc::new(AtomicUsize::new(0));
        let wrapper = CountingWrapper {
            inner: MemorySessionStore::new(),
            deletes: deletes.clone(),
        };
        let store: &dyn SessionStore = &wrapper;
        store
            .create_session("agent", "subject", "session")
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "session").await.unwrap(),
            StoreVersion {
                version: 0,
                checkpoint: 0,
                checkpoint_summary: None,
            }
        );
        assert!(
            store
                .delete_session("agent", "subject", "session")
                .await
                .unwrap()
        );
        assert_eq!(deletes.load(Ordering::SeqCst), 1);
        assert!(matches!(
            store.version("agent", "subject", "session").await,
            Err(StoreError::NotFound(_))
        ));
    }
}
