//! Storage interfaces and shared definitions. Implementations live in
//! [`sqlite`] and [`memory`].
//!
//! Storage is split in two: [`AppStore`] holds persistent app configuration,
//! while [`SessionStore`] owns a session's metadata and message log, including
//! the atomic `append_batch` / `snapshot` operations spanning both. Apps must
//! survive restarts; sessions may be ephemeral (see [`MemorySessionStore`]).
//!
//! A session is keyed by `(app_id, subject_id, session_id)`: `app_id` is the
//! tenant (server side), `subject_id` is the tenant's opaque end-user identity
//! (carried by the JWT and transparent to Rust), and `session_id` is the
//! conversation. Turn and sequence numbers live in session metadata, not in
//! the message log, so recording messages never requires an aggregate query.

use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;

use crate::context::{Role, ToolCallRequest};

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Current wall-clock time in milliseconds, used for soft-delete markers.
pub fn now_millis() -> i64 {
    now_ms()
}

/// Current UTC time as ISO-8601 with millisecond precision, e.g.
/// `2026-12-10T03:04:05.123Z`.
pub fn utc_now() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    utc_from_millis(now.as_millis() as i64)
}

/// Format an epoch-millisecond timestamp as ISO-8601 UTC.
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
        seconds_of_day % 60
    )
}

/// Days since 1970-01-01 -> (year, month, day), proleptic Gregorian.
/// Howard Hinnant's `civil_from_days` algorithm.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

mod memory;
mod sqlite;

pub use memory::MemorySessionStore;
pub use sqlite::SqliteStore;

/// Result alias for storage operations.
pub type Result<T> = std::result::Result<T, StoreError>;

/// Failures from the persistence layer.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("cannot open session database: {0}")]
    Open(String),
    #[error("database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid stored value: {0}")]
    Decode(String),
    #[error("storage channel closed")]
    Channel,
}

/// What the tenant cares about: whether sessions outlive the connection.
/// The platform decides which store implements that semantic (currently
/// SQLite for persistent, in-memory for ephemeral). Retention periods, etc.
/// can be added here later without exposing engine names to tenants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SessionPersistence {
    /// Sessions survive reconnects and process restarts.
    #[default]
    Persistent,
    /// Sessions die when their owning connection disconnects.
    Ephemeral,
}

impl SessionPersistence {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Persistent => "persistent",
            Self::Ephemeral => "ephemeral",
        }
    }
}

impl std::str::FromStr for SessionPersistence {
    type Err = ();

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "persistent" => Ok(Self::Persistent),
            "ephemeral" => Ok(Self::Ephemeral),
            _ => Err(()),
        }
    }
}

/// One customer-configured app row. Only fields the customer may choose are
/// stored here; all budgets and limits are server-enforced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppRow {
    pub id: String,
    pub api_key: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_api_key: String,
    /// NULL means use the built-in system prompt.
    pub system_prompt: Option<String>,
    /// NULL means discover the model window from the provider's `/models`
    /// endpoint instead of storing a fixed value.
    pub context_model_window: Option<i64>,
    pub context_max_output_tokens: i64,
    pub session_persistence: SessionPersistence,
}

/// Minimal session metadata used by `session/list`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionMeta {
    pub session_id: String,
}

/// One message as it is stored: the same fields as
/// [`crate::context::ChatMessage`] plus the turn it belongs to and a UTC
/// creation timestamp. `seq` is allocated from `sessions.next_seq` by the
/// caller before append; the message store only records it.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMessage {
    /// 1-based number of the user turn inside the session.
    pub turn_id: u64,
    /// Per-session message order, allocated from the session row.
    pub seq: i64,
    /// Exact LLM token count computed once at write time. NULL for legacy rows.
    pub tokens: Option<i64>,
    /// Tokenizer that produced `tokens`, as [`crate::llm_token::TokenizerKind::as_u8`].
    pub tokenizer: Option<i64>,
    pub role: Role,
    pub content: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub tool_call_id: Option<String>,
    pub tool_name: Option<String>,
    /// ISO-8601 UTC, e.g. `2026-12-10T03:04:05.123Z`.
    pub created_at: String,
    /// Model name for this message's side of the conversation: the requested
    /// model for user/tool messages, the provider-reported model for
    /// assistant messages. NULL when none was reported or supplied.
    pub model: Option<String>,
}

/// Consistent view of a session's history and checkpoint.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub messages: Vec<StoredMessage>,
    /// Serialized [`crate::context::SummaryCheckpoint`], if any.
    pub checkpoint: Option<Value>,
}

/// Persistent app configuration. Apps must survive restarts, so this is
/// backed by the relational store; session transports may differ.
#[async_trait]
pub trait AppStore: Send + Sync {
    /// The app whose API key matches exactly, if any.
    async fn app_by_api_key(&self, api_key: &str) -> Result<Option<AppRow>>;

    /// The app with the given stable id, if any.
    async fn app_by_id(&self, id: &str) -> Result<Option<AppRow>>;

    /// Insert one app; fails if the id or API key already exists.
    async fn insert_app(&self, row: AppRow) -> Result<()>;
}

/// One session's metadata and message log, plus the atomic operations that
/// span both. `SqliteStore` persists it; an in-memory implementation can keep
/// it for a connection's lifetime only.
#[async_trait]
pub trait SessionStore: Send + Sync {
    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()>;

    /// Soft-delete a session. Returns whether a live row was marked.
    async fn soft_delete_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        deleted_at_ms: i64,
    ) -> Result<bool>;

    /// Sessions of one `(app, subject)`, newest-created first. `after` is an
    /// exclusive `session_id` cursor; `limit` bounds the result count.
    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>>;

    /// Allocate the next 1-based turn number atomically. Gaps are allowed: a
    /// turn that fails before appending messages still consumes a number.
    async fn allocate_turn(&self, app: &str, subject: &str, session: &str) -> Result<u64>;

    /// Allocate the next per-session message sequence number atomically.
    /// Gaps are allowed; `seq` only has to be monotonic for ordering.
    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64>;

    async fn set_checkpoint(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        json: &str,
    ) -> Result<()>;

    /// Serialized [`crate::context::SummaryCheckpoint`], if any.
    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>>;

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool>;

    /// Record one message with its caller-assigned `seq`.
    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()>;

    /// All messages of a session in `seq` order.
    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>>;

    /// Persist counts recomputed after a tokenizer change: `(seq, tokens, tokenizer)`.
    async fn update_token_counts(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<()>;

    /// Allocate consecutive sequence numbers and commit the whole batch, or
    /// return `false` if the session no longer exists.
    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        messages: Vec<StoredMessage>,
    ) -> Result<bool>;

    /// Read the live session's history and checkpoint from the same snapshot.
    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>>;

    /// Hard-delete a session and its messages. Only ephemeral stores need it;
    /// persistent backends keep the soft-deleted log for the export job.
    async fn remove_session(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        let _ = (app, subject, session);
        Ok(())
    }

    /// Drain queued writes and release resources.
    async fn close(&self) -> Result<()>;
}
