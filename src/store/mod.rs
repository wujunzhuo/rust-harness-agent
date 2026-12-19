//! Session storage interfaces. Agent profiles live in [`crate::agent::profile`].
//!
//! The message log is append-only and wire-compatible with DSH's session
//! events: each record is `{ "seq": n, "time": ms, "type": "...", "data": {} }`.
//! We implement a subset of DSH event types, so other clients (e.g. iOS) can
//! consume exported logs without a new protocol. `seq` is store-assigned,
//! monotonic within a session, and doubles as the session version and the
//! history cursor. `compaction/checkpoint` and reserved `token/counts` are
//! engine extensions, filtered out of prompts and replay but retained for
//! export.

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

pub fn utc_now() -> String {
    utc_from_millis(now_millis())
}

pub fn utc_from_millis(ms: i64) -> String {
    let secs = ms.div_euclid(1_000);
    let millis = ms.rem_euclid(1_000) as u32;
    let days = secs.div_euclid(86_400);
    let seconds_of_day = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        seconds_of_day / 3_600,
        (seconds_of_day % 3_600) / 60,
        seconds_of_day % 60,
    )
}

pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_097) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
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

/// DSH-compatible event types. The engine uses a subset; unknown types are
/// preserved on export but ignored for prompts and replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MessageKind {
    #[serde(rename = "user/message")]
    User,
    #[serde(rename = "assistant/message")]
    Assistant,
    #[serde(rename = "tool/call")]
    ToolCall,
    #[serde(rename = "tool/result")]
    ToolResult,
    #[serde(rename = "system/message")]
    System,
    /// Engine extension: serialized `SummaryCheckpoint` in `data.content`.
    #[serde(rename = "compaction/checkpoint")]
    Checkpoint,
    /// Engine extension reserved for token-count corrections. Metadata only,
    /// never part of the transcript. When emitted it must be appended as the
    /// newest event with the next monotonically increasing `seq`; existing
    /// events are never modified, reordered, or inserted before it.
    #[serde(rename = "token/counts")]
    TokenCounts,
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
            Self::TokenCounts => "token/counts",
        }
    }

    /// Whether this event is shown to the model and replayed to clients.
    pub fn is_transcript(self) -> bool {
        !matches!(self, Self::Checkpoint | Self::TokenCounts)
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
            "token/counts" => Ok(Self::TokenCounts),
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
    pub tokens: Option<i64>,
    #[serde(default)]
    pub tokenizer: Option<i64>,
    #[serde(default)]
    pub model: Option<String>,
}

/// One append-only event in a session log, wire-compatible with DSH.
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
    /// absent). Backends must update the checkpoint seq when a
    /// `compaction/checkpoint` event is appended; a turn then reads history
    /// from that seq instead of scanning the whole log.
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

    /// Events from the newest checkpoint onward. `after_seq` is clamped to
    /// that checkpoint, so callers can never read the log from the beginning.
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
    fn token_counts_kind_is_reserved_metadata() {
        assert_eq!(MessageKind::TokenCounts.as_str(), "token/counts");
        assert_eq!(
            "token/counts".parse::<MessageKind>().unwrap(),
            MessageKind::TokenCounts
        );
        assert_eq!(
            serde_json::to_string(&MessageKind::TokenCounts).unwrap(),
            "\"token/counts\""
        );
        assert!(!MessageKind::TokenCounts.is_transcript());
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
