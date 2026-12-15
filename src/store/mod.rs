//! Storage interfaces and shared definitions. Implementations live in
//! [`sqlite`] and [`memory`].
//!
//! Storage is split in two: app configuration and [`SessionStore`]. App reads
//! on the authenticated path go through [`AppResolver`], a deliberately small
//! trait so a deployment can resolve apps from its own service; [`AppStore`]
//! adds the local administration methods used by the standalone demo. Session
//! metadata and message logs, including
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

use crate::auth::AuthContext;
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

/// One customer-configured app row. Only fields the customer may choose are
/// stored here; all budgets and limits are server-enforced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppRow {
    pub id: String,
    pub api_key: String,
    pub llm_base_url: String,
    /// `None` lets the LLM provider choose its own model.
    pub llm_model: Option<String>,
    pub llm_api_key: String,
    /// NULL means use the built-in system prompt.
    pub system_prompt: Option<String>,
    /// Whether this app's sessions survive the owning connection. The
    /// platform maps `false` (the default) to an ephemeral store and `true`
    /// to persistent storage.
    pub persistent_session: bool,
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

/// Read-side app lookup used on every authenticated request.
///
/// The resolver receives the full verified [`AuthContext`], not just `app_id`,
/// so a deployment can use token-carried preferences (model, LLM endpoint)
/// without a side channel. This stays deployment-specific: the trait does not
/// expose the deployment's data structures.
#[async_trait]
pub trait AppResolver: Send + Sync {
    /// Resolve the app for an authenticated connection. `None` means unknown
    /// or disabled; the caller must reject the connection.
    async fn app_by_id(&self, auth: &AuthContext) -> Result<Option<AppRow>>;
}

/// Local app administration for the standalone demo and tests.
///
/// Production deployments issue tokens in their own service and implement
/// only [`AppResolver`]; they do not need API-key lookup or insertion.
#[async_trait]
pub trait AppStore: AppResolver {
    /// The app whose API key matches exactly, if any.
    async fn app_by_api_key(&self, api_key: &str) -> Result<Option<AppRow>>;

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
    async fn delete_session(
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

/// Delegation helper for wrappers that want to override only a few
/// [`SessionStore`] methods (e.g. sandbox cleanup on delete).
///
/// Implement `inner_store()` plus the methods you need to customize; every
/// other method forwards to the inner store through the blanket [`SessionStore`]
/// implementation below. This is Rust's answer to "inherit MemorySessionStore":
/// composition plus a trait, with no per-method boilerplate in the wrapper.
///
/// When overriding a method that still needs the inner behavior, call
/// `self.inner_store().method(...)` directly. Calling the delegate method
/// itself would dispatch back into the override and recurse.
#[async_trait]
pub trait SessionStoreDelegate: Send + Sync {
    /// The store that handles all non-overridden methods.
    fn inner_store(&self) -> &dyn SessionStore;

    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        self.inner_store().create(app, subject, session).await
    }

    async fn delete_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        deleted_at_ms: i64,
    ) -> Result<bool> {
        self.inner_store()
            .delete_session(app, subject, session, deleted_at_ms)
            .await
    }

    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        self.inner_store()
            .list_sessions(app, subject, after, limit)
            .await
    }

    async fn allocate_turn(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        self.inner_store()
            .allocate_turn(app, subject, session)
            .await
    }

    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        self.inner_store().allocate_seq(app, subject, session).await
    }

    async fn set_checkpoint(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        json: &str,
    ) -> Result<()> {
        self.inner_store()
            .set_checkpoint(app, subject, session, json)
            .await
    }

    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>> {
        self.inner_store().checkpoint(app, subject, session).await
    }

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool> {
        self.inner_store().exists(app, subject, session).await
    }

    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()> {
        self.inner_store()
            .append(app, subject, session, message)
            .await
    }

    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>> {
        self.inner_store()
            .list_by_session(app, subject, session)
            .await
    }

    async fn update_token_counts(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<()> {
        self.inner_store()
            .update_token_counts(app, subject, session, entries)
            .await
    }

    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        messages: Vec<StoredMessage>,
    ) -> Result<bool> {
        self.inner_store()
            .append_batch(app, subject, session, messages)
            .await
    }

    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>> {
        self.inner_store().snapshot(app, subject, session).await
    }

    async fn remove_session(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        self.inner_store()
            .remove_session(app, subject, session)
            .await
    }

    async fn close(&self) -> Result<()> {
        self.inner_store().close().await
    }
}

#[async_trait]
impl<T: SessionStoreDelegate> SessionStore for T {
    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        SessionStoreDelegate::create(self, app, subject, session).await
    }

    async fn delete_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        deleted_at_ms: i64,
    ) -> Result<bool> {
        SessionStoreDelegate::delete_session(self, app, subject, session, deleted_at_ms).await
    }

    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        SessionStoreDelegate::list_sessions(self, app, subject, after, limit).await
    }

    async fn allocate_turn(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        SessionStoreDelegate::allocate_turn(self, app, subject, session).await
    }

    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        SessionStoreDelegate::allocate_seq(self, app, subject, session).await
    }

    async fn set_checkpoint(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        json: &str,
    ) -> Result<()> {
        SessionStoreDelegate::set_checkpoint(self, app, subject, session, json).await
    }

    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>> {
        SessionStoreDelegate::checkpoint(self, app, subject, session).await
    }

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool> {
        SessionStoreDelegate::exists(self, app, subject, session).await
    }

    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()> {
        SessionStoreDelegate::append(self, app, subject, session, message).await
    }

    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>> {
        SessionStoreDelegate::list_by_session(self, app, subject, session).await
    }

    async fn update_token_counts(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<()> {
        SessionStoreDelegate::update_token_counts(self, app, subject, session, entries).await
    }

    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        messages: Vec<StoredMessage>,
    ) -> Result<bool> {
        SessionStoreDelegate::append_batch(self, app, subject, session, messages).await
    }

    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>> {
        SessionStoreDelegate::snapshot(self, app, subject, session).await
    }

    async fn remove_session(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        SessionStoreDelegate::remove_session(self, app, subject, session).await
    }

    async fn close(&self) -> Result<()> {
        SessionStoreDelegate::close(self).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingWrapper {
        inner: MemorySessionStore,
        removes: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl SessionStoreDelegate for CountingWrapper {
        fn inner_store(&self) -> &dyn SessionStore {
            &self.inner
        }

        async fn remove_session(&self, app: &str, subject: &str, session: &str) -> Result<()> {
            self.removes.fetch_add(1, Ordering::SeqCst);
            // Call the inner store directly; calling the delegate method here
            // would recurse into this override.
            self.inner_store()
                .remove_session(app, subject, session)
                .await
        }
    }

    #[tokio::test]
    async fn delegate_forwards_unoverridden_methods_and_runs_overrides() {
        let removes = Arc::new(AtomicUsize::new(0));
        let wrapper = CountingWrapper {
            inner: MemorySessionStore::new(),
            removes: removes.clone(),
        };
        let store: &dyn SessionStore = &wrapper;

        store.create("app", "subject", "session").await.unwrap();
        assert!(store.exists("app", "subject", "session").await.unwrap());
        store
            .remove_session("app", "subject", "session")
            .await
            .unwrap();

        assert_eq!(removes.load(Ordering::SeqCst), 1);
        assert!(!store.exists("app", "subject", "session").await.unwrap());
    }
}
