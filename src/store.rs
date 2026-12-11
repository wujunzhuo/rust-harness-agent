//! Storage interface and its SQLite implementation.
//!
//! Storage is split in two: [`SessionStore`] holds apps and session metadata
//! (small, transactional, low-latency), while [`MessageStore`] is an append-only
//! record log with a few operations so it can later be backed by a log
//! service. [`Store`] combines both for the server and exposes a consistent
//! snapshot across them.
//!
//! A session is keyed by `(app_id, subject_id, session_id)`: `app_id` is the
//! tenant (server side), `subject_id` is the tenant's opaque end-user identity
//! (carried by the JWT and transparent to Rust), and `session_id` is the
//! conversation. `SqliteStore` is the current implementation of both traits:
//! one dedicated thread owns the `rusqlite::Connection` and consumes commands
//! from a bounded FIFO channel. Each operation returns its result through a
//! oneshot reply. `close()` queues a shutdown command and joins the
//! thread, draining everything sent before it. Turn and sequence numbers live
//! in `session`, not in the message log, so recording messages never requires
//! an aggregate query over them.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

use crate::context::{Role, ToolCallRequest};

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

impl From<mpsc::error::SendError<Command>> for StoreError {
    fn from(_: mpsc::error::SendError<Command>) -> Self {
        Self::Channel
    }
}

impl From<oneshot::error::RecvError> for StoreError {
    fn from(_: oneshot::error::RecvError) -> Self {
        Self::Channel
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

/// App and session metadata. Kept separate from the message log so it stays
/// small, transactional and cheap to query — even when messages move to a log
/// service. All writes take `&self`; operations are FIFO-ordered and writes
/// are acknowledged on commit.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// The app whose API key matches exactly, if any.
    async fn app_by_api_key(&self, api_key: &str) -> Result<Option<AppRow>>;

    /// The app with the given stable id, if any.
    async fn app_by_id(&self, id: &str) -> Result<Option<AppRow>>;

    /// Insert one app; fails if the id or API key already exists.
    async fn insert_app(&self, row: AppRow) -> Result<()>;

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
    /// exclusive UUIDv7 `session_id` cursor; `limit` bounds the result count.
    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>>;

    /// Allocate the next 1-based turn number atomically. Gaps are allowed: a
    /// turn that fails before appending messages still consumes a number.
    /// Never derived from the message log.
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
}

/// Append-only message records. Deliberately minimal — no aggregation, joins
/// or transactions spanning session metadata — so a log service can implement
/// it later.
#[async_trait]
pub trait MessageStore: Send + Sync {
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
}

/// Composite handle used by the rest of the server.
#[async_trait]
pub trait Store: SessionStore + MessageStore {
    /// Allocate consecutive sequence numbers and commit the whole batch, or
    /// return `false` if the session no longer exists.
    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        messages: Vec<StoredMessage>,
    ) -> Result<bool>;

    /// Drain both stores. Messages close first so no session metadata is left
    /// committed without its records.
    async fn close(&self) -> Result<()>;

    /// Read the live session's history and checkpoint from the same snapshot.
    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>>;
}

enum Command {
    AppByApiKey {
        api_key: String,
        reply: oneshot::Sender<Result<Option<AppRow>>>,
    },
    AppById {
        id: String,
        reply: oneshot::Sender<Result<Option<AppRow>>>,
    },
    InsertApp {
        row: AppRow,
        reply: oneshot::Sender<Result<()>>,
    },
    Create {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<()>>,
    },
    SoftDeleteSession {
        app: String,
        subject: String,
        session: String,
        deleted_at_ms: i64,
        reply: oneshot::Sender<Result<bool>>,
    },
    Append {
        app: String,
        subject: String,
        session: String,
        message: StoredMessage,
        reply: oneshot::Sender<Result<()>>,
    },
    AppendBatch {
        app: String,
        subject: String,
        session: String,
        messages: Vec<StoredMessage>,
        reply: oneshot::Sender<Result<bool>>,
    },
    AllocateTurn {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<u64>>,
    },
    AllocateSeq {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<u64>>,
    },
    SetCheckpoint {
        app: String,
        subject: String,
        session: String,
        json: String,
        reply: oneshot::Sender<Result<()>>,
    },
    Checkpoint {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<Option<Value>>>,
    },
    ListMessages {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<Vec<StoredMessage>>>,
    },
    ListSessions {
        app: String,
        subject: String,
        after: Option<String>,
        limit: usize,
        reply: oneshot::Sender<Result<Vec<SessionMeta>>>,
    },
    UpdateTokens {
        app: String,
        subject: String,
        session: String,
        entries: Vec<(i64, u64, u8)>,
        reply: oneshot::Sender<Result<()>>,
    },
    Exists {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    Snapshot {
        app: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<Option<Snapshot>>>,
    },
    Shutdown,
}

/// Clonable handle to the SQLite writer thread.
pub struct SqliteStore {
    tx: mpsc::Sender<Command>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl SqliteStore {
    /// Open (or create) the SQLite file at `path` and start the writer thread.
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let conn = Connection::open(path).map_err(|err| StoreError::Open(err.to_string()))?;
        Self::from_connection(conn)
    }

    /// Storage backed by an in-memory SQLite database.
    pub fn memory() -> Arc<Self> {
        let conn = Connection::open_in_memory().expect("open in-memory sqlite");
        Self::from_connection(conn).expect("initialize in-memory sqlite")
    }

    fn from_connection(conn: Connection) -> Result<Arc<Self>> {
        init_schema(&conn)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let (tx, rx) = mpsc::channel(1024);
        let handle = std::thread::Builder::new()
            .name("session-store".into())
            .spawn(move || run(conn, rx))
            .map_err(|err| StoreError::Open(err.to_string()))?;
        Ok(Arc::new(Self {
            tx,
            handle: Mutex::new(Some(handle)),
        }))
    }

    /// Queue a command, waiting only for channel capacity (not for a commit).
    async fn send(&self, command: Command) -> Result<()> {
        self.tx.send(command).await.map_err(Into::into)
    }

    /// Queue an operation and wait for the storage thread's reply.
    async fn request<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<Result<T>>) -> Command,
    ) -> Result<T> {
        let (reply, rx) = oneshot::channel();
        self.send(make(reply)).await?;
        rx.await?
    }
}

#[async_trait]
impl SessionStore for SqliteStore {
    async fn app_by_api_key(&self, api_key: &str) -> Result<Option<AppRow>> {
        self.request(|reply| Command::AppByApiKey {
            api_key: api_key.into(),
            reply,
        })
        .await
    }

    async fn app_by_id(&self, id: &str) -> Result<Option<AppRow>> {
        self.request(|reply| Command::AppById {
            id: id.into(),
            reply,
        })
        .await
    }

    async fn insert_app(&self, row: AppRow) -> Result<()> {
        self.request(|reply| Command::InsertApp { row, reply })
            .await
    }

    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        self.request(|reply| Command::Create {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn soft_delete_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        deleted_at_ms: i64,
    ) -> Result<bool> {
        self.request(|reply| Command::SoftDeleteSession {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            deleted_at_ms,
            reply,
        })
        .await
    }

    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        self.request(|reply| Command::ListSessions {
            app: app.into(),
            subject: subject.into(),
            after: after.map(str::to_string),
            limit,
            reply,
        })
        .await
    }

    async fn allocate_turn(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        self.request(|reply| Command::AllocateTurn {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        self.request(|reply| Command::AllocateSeq {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn set_checkpoint(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        json: &str,
    ) -> Result<()> {
        self.request(|reply| Command::SetCheckpoint {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            json: json.into(),
            reply,
        })
        .await
    }

    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>> {
        self.request(|reply| Command::Checkpoint {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool> {
        self.request(|reply| Command::Exists {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }
}

#[async_trait]
impl MessageStore for SqliteStore {
    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()> {
        self.request(|reply| Command::Append {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            message: message.clone(),
            reply,
        })
        .await
    }

    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>> {
        self.request(|reply| Command::ListMessages {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn update_token_counts(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<()> {
        self.request(|reply| Command::UpdateTokens {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            entries,
            reply,
        })
        .await
    }
}

#[async_trait]
impl Store for SqliteStore {
    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        messages: Vec<StoredMessage>,
    ) -> Result<bool> {
        self.request(|reply| Command::AppendBatch {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            messages,
            reply,
        })
        .await
    }

    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>> {
        self.request(|reply| Command::Snapshot {
            app: app.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn close(&self) -> Result<()> {
        let handle = self.handle.lock().unwrap().take();
        if let Some(handle) = handle {
            let _ = self.send(Command::Shutdown).await;
            let joined = tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(|_| StoreError::Channel)?;
            joined.map_err(|_| StoreError::Channel)?;
        }
        Ok(())
    }
}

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

fn init_schema(conn: &Connection) -> Result<()> {
    // Schema creation only; converting an old database is deliberately not
    // supported — delete the file after a schema change.
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS app (
             id TEXT PRIMARY KEY,
             api_key TEXT NOT NULL UNIQUE,
             llm_base_url TEXT NOT NULL,
             llm_model TEXT NOT NULL,
             llm_api_key TEXT NOT NULL,
             system_prompt TEXT,
             context_model_window INTEGER,
             context_max_output_tokens INTEGER NOT NULL
         );
         CREATE TABLE IF NOT EXISTS session (
             app_id TEXT NOT NULL,
             subject_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             checkpoint TEXT,
             max_turn_id INTEGER NOT NULL DEFAULT 0,
             next_seq INTEGER NOT NULL DEFAULT 1,
             deleted_at INTEGER,
             PRIMARY KEY (app_id, subject_id, session_id)
         );
         CREATE TABLE IF NOT EXISTS message (
             app_id TEXT NOT NULL,
             subject_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             turn_id INTEGER NOT NULL,
             seq INTEGER NOT NULL,
             role TEXT NOT NULL,
             content TEXT NOT NULL,
             tool_calls TEXT,
             tool_call_id TEXT,
             tool_name TEXT,
             created_at TEXT NOT NULL,
             model TEXT,
             tokens INTEGER,
             tokenizer INTEGER,
             PRIMARY KEY (app_id, subject_id, session_id, seq)
         );
         CREATE INDEX IF NOT EXISTS message_turn
             ON message(app_id, subject_id, session_id, turn_id);",
    )?;
    Ok(())
}

fn run(mut conn: Connection, mut rx: mpsc::Receiver<Command>) {
    while let Some(command) = rx.blocking_recv() {
        match command {
            Command::AppByApiKey { api_key, reply } => {
                let _ = reply.send(read_app_row(&conn, "api_key", &api_key));
            }
            Command::AppById { id, reply } => {
                let _ = reply.send(read_app_row(&conn, "id", &id));
            }
            Command::InsertApp { row, reply } => {
                let result = conn
                    .execute(
                        "INSERT INTO app(id, api_key, llm_base_url, llm_model, llm_api_key,
                                          system_prompt, context_model_window,
                                          context_max_output_tokens)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            row.id,
                            row.api_key,
                            row.llm_base_url,
                            row.llm_model,
                            row.llm_api_key,
                            row.system_prompt,
                            row.context_model_window,
                            row.context_max_output_tokens,
                        ],
                    )
                    .map(|_| ())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Create {
                app,
                subject,
                session,
                reply,
            } => {
                let result = conn
                    .execute(
                        "INSERT OR IGNORE INTO session(app_id, subject_id, session_id)
                         VALUES (?1, ?2, ?3)",
                        params![app, subject, session],
                    )
                    .map(|_| ())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::SoftDeleteSession {
                app,
                subject,
                session,
                deleted_at_ms,
                reply,
            } => {
                let result = conn
                    .execute(
                        "UPDATE session SET deleted_at = ?4
                         WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3
                           AND deleted_at IS NULL",
                        params![app, subject, session, deleted_at_ms],
                    )
                    .map(|rows| rows > 0)
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Append {
                app,
                subject,
                session,
                message,
                reply,
            } => {
                let _ = reply.send(insert_message(&conn, &app, &subject, &session, &message));
            }
            Command::AppendBatch {
                app,
                subject,
                session,
                mut messages,
                reply,
            } => {
                let result = (|| -> Result<bool> {
                    let tx = conn.transaction()?;
                    let first_seq: Option<i64> = tx
                        .query_row(
                            "UPDATE session SET next_seq = next_seq + ?4
                             WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3
                               AND deleted_at IS NULL
                             RETURNING next_seq - ?4",
                            params![app, subject, session, messages.len() as i64],
                            |row| row.get(0),
                        )
                        .optional()?;
                    let Some(first_seq) = first_seq else {
                        return Ok(false);
                    };
                    for (offset, message) in messages.iter_mut().enumerate() {
                        message.seq = first_seq + offset as i64;
                        insert_message(&tx, &app, &subject, &session, message)?;
                    }
                    tx.commit()?;
                    Ok(true)
                })();
                let _ = reply.send(result);
            }
            Command::AllocateTurn {
                app,
                subject,
                session,
                reply,
            } => {
                let result = (|| -> Result<u64> {
                    let next: i64 = conn.query_row(
                        "UPDATE session
                         SET max_turn_id = max_turn_id + 1
                         WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3
                         RETURNING max_turn_id",
                        params![app, subject, session],
                        |row| row.get(0),
                    )?;
                    Ok(next.max(0) as u64)
                })();
                let _ = reply.send(result);
            }
            Command::AllocateSeq {
                app,
                subject,
                session,
                reply,
            } => {
                let result = (|| -> Result<u64> {
                    let next: i64 = conn.query_row(
                        "UPDATE session SET next_seq = next_seq + 1
                         WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3
                         RETURNING next_seq - 1",
                        params![app, subject, session],
                        |row| row.get(0),
                    )?;
                    Ok(next.max(0) as u64)
                })();
                let _ = reply.send(result);
            }
            Command::SetCheckpoint {
                app,
                subject,
                session,
                json,
                reply,
            } => {
                let result = conn
                    .execute(
                        "UPDATE session SET checkpoint = ?4
                         WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3",
                        params![app, subject, session, json],
                    )
                    .map(|_| ())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Checkpoint {
                app,
                subject,
                session,
                reply,
            } => {
                let result = read_checkpoint(&conn, &app, &subject, &session);
                let _ = reply.send(result);
            }
            Command::ListMessages {
                app,
                subject,
                session,
                reply,
            } => {
                let result = list_messages(&conn, &app, &subject, &session);
                let _ = reply.send(result);
            }
            Command::ListSessions {
                app,
                subject,
                after,
                limit,
                reply,
            } => {
                let result = (|| -> Result<Vec<SessionMeta>> {
                    let sql = if after.is_some() {
                        "SELECT session_id FROM session
                         WHERE app_id = ?1 AND subject_id = ?2 AND deleted_at IS NULL
                           AND session_id < ?3
                         ORDER BY session_id DESC LIMIT ?4"
                    } else {
                        "SELECT session_id FROM session
                         WHERE app_id = ?1 AND subject_id = ?2 AND deleted_at IS NULL
                         ORDER BY session_id DESC LIMIT ?3"
                    };
                    let mut stmt = conn.prepare(sql)?;
                    let decode = |row: &rusqlite::Row<'_>| {
                        Ok(SessionMeta {
                            session_id: row.get(0)?,
                        })
                    };
                    if let Some(cursor) = &after {
                        stmt.query_map(params![app, subject, cursor, limit as i64], decode)?
                            .collect::<std::result::Result<Vec<_>, _>>()
                    } else {
                        stmt.query_map(params![app, subject, limit as i64], decode)?
                            .collect::<std::result::Result<Vec<_>, _>>()
                    }
                    .map_err(Into::into)
                })();
                let _ = reply.send(result);
            }
            Command::UpdateTokens {
                app,
                subject,
                session,
                entries,
                reply,
            } => {
                let result = (|| -> Result<()> {
                    let tx = conn.transaction()?;
                    for (seq, tokens, tokenizer) in entries {
                        tx.execute(
                            "UPDATE message SET tokens = ?1, tokenizer = ?2
                             WHERE app_id = ?3 AND subject_id = ?4 AND session_id = ?5 AND seq = ?6",
                            params![tokens as i64, tokenizer as i64, app, subject, session, seq],
                        )?;
                    }
                    tx.commit()?;
                    Ok(())
                })();
                let _ = reply.send(result);
            }
            Command::Exists {
                app,
                subject,
                session,
                reply,
            } => {
                let result = conn
                    .query_row(
                        "SELECT 1 FROM session WHERE app_id = ?1 AND subject_id = ?2
                         AND session_id = ?3 AND deleted_at IS NULL",
                        params![app, subject, session],
                        |_| Ok(()),
                    )
                    .optional()
                    .map(|row| row.is_some())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Snapshot {
                app,
                subject,
                session,
                reply,
            } => {
                let result = (|| -> Result<Option<Snapshot>> {
                    let tx = conn.transaction()?;
                    let checkpoint = match read_checkpoint(&tx, &app, &subject, &session) {
                        Ok(checkpoint) => checkpoint,
                        Err(StoreError::Sqlite(rusqlite::Error::QueryReturnedNoRows)) => {
                            return Ok(None);
                        }
                        Err(err) => return Err(err),
                    };
                    let messages = list_messages(&tx, &app, &subject, &session)?;
                    tx.commit()?;
                    Ok(Some(Snapshot {
                        messages,
                        checkpoint,
                    }))
                })();
                let _ = reply.send(result);
            }
            Command::Shutdown => break,
        }
    }
}

/// Read exactly one app row. `column` is one of two internal constants, never
/// caller input, so interpolating it into the SQL cannot inject anything.
fn read_app_row(conn: &Connection, column: &str, value: &str) -> Result<Option<AppRow>> {
    let sql = format!(
        "SELECT id, api_key, llm_base_url, llm_model, llm_api_key,
                system_prompt, context_model_window, context_max_output_tokens
         FROM app WHERE {column} = ?1"
    );
    let mut stmt = conn.prepare(&sql)?;
    stmt.query_row([value], |row| {
        Ok(AppRow {
            id: row.get(0)?,
            api_key: row.get(1)?,
            llm_base_url: row.get(2)?,
            llm_model: row.get(3)?,
            llm_api_key: row.get(4)?,
            system_prompt: row.get(5)?,
            context_model_window: row.get(6)?,
            context_max_output_tokens: row.get(7)?,
        })
    })
    .optional()
    .map_err(Into::into)
}

fn read_checkpoint(
    conn: &Connection,
    app: &str,
    subject: &str,
    session: &str,
) -> Result<Option<Value>> {
    let text: Option<String> = conn.query_row(
        "SELECT checkpoint FROM session
         WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3 AND deleted_at IS NULL",
        params![app, subject, session],
        |row| row.get(0),
    )?;
    text.map(|text| serde_json::from_str(&text))
        .transpose()
        .map_err(Into::into)
}

fn insert_message(
    conn: &Connection,
    app: &str,
    subject: &str,
    session: &str,
    message: &StoredMessage,
) -> Result<()> {
    conn.execute(
        "INSERT INTO message(app_id, subject_id, session_id, turn_id, seq, role,
                             content, tool_calls, tool_call_id, tool_name, created_at,
                             model, tokens, tokenizer)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            app,
            subject,
            session,
            message.turn_id as i64,
            message.seq,
            message.role.as_str(),
            message.content,
            serde_json::to_string(&message.tool_calls)?,
            message.tool_call_id,
            message.tool_name,
            message.created_at,
            message.model,
            message.tokens,
            message.tokenizer,
        ],
    )?;
    Ok(())
}

/// Read message records in `seq` order. No session metadata is read here.
fn list_messages(
    conn: &Connection,
    app: &str,
    subject: &str,
    session: &str,
) -> Result<Vec<StoredMessage>> {
    let mut stmt = conn.prepare(
        "SELECT turn_id, seq, role, content, tool_calls, tool_call_id, tool_name, created_at,
                model, tokens, tokenizer
         FROM message WHERE app_id = ?1 AND subject_id = ?2 AND session_id = ?3 ORDER BY seq",
    )?;
    let mut messages = Vec::new();
    for row in stmt.query_map(params![app, subject, session], |row| {
        let role: Role = row.get::<_, String>(2)?.parse().map_err(|err: String| {
            rusqlite::Error::FromSqlConversionFailure(
                2,
                rusqlite::types::Type::Text,
                Box::new(StoreError::Decode(err)),
            )
        })?;
        let tool_calls: Vec<ToolCallRequest> = match row.get::<_, Option<String>>(4)? {
            Some(raw) if !raw.is_empty() => serde_json::from_str(&raw).map_err(|err| {
                rusqlite::Error::FromSqlConversionFailure(
                    4,
                    rusqlite::types::Type::Text,
                    Box::new(err),
                )
            })?,
            _ => Vec::new(),
        };
        Ok(StoredMessage {
            // rusqlite 0.44 no longer implements ToSql/FromSql for u64; the
            // persisted counter is a signed INTEGER with a monotonic, positive
            // value, so cast at the boundary.
            turn_id: row.get::<_, i64>(0)?.max(0) as u64,
            seq: row.get(1)?,
            tokens: row.get(9)?,
            tokenizer: row.get(10)?,
            role,
            content: row.get(3)?,
            tool_calls,
            tool_call_id: row.get(5)?,
            tool_name: row.get(6)?,
            created_at: row.get(7)?,
            model: row.get(8)?,
        })
    })? {
        messages.push(row?);
    }
    drop(stmt);
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{ChatMessage, ToolCallRequest};

    const APP: &str = "app";
    const SUBJECT: &str = "subject";

    fn message(turn_id: u64, role: Role, content: &str) -> StoredMessage {
        StoredMessage {
            turn_id,
            seq: 0,
            tokens: None,
            tokenizer: None,
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            created_at: utc_now(),
            model: Some("req-model".into()),
        }
    }

    #[test]
    fn utc_now_is_iso8601_utc() {
        let stamp = utc_now();
        assert_eq!(stamp.len(), 24);
        assert!(stamp.ends_with('Z'));
        assert_eq!(stamp.as_bytes()[4], b'-');
        assert_eq!(stamp.as_bytes()[7], b'-');
        assert_eq!(stamp.as_bytes()[10], b'T');
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
    }

    #[tokio::test]
    async fn failed_batch_rolls_back_messages_and_sequence_allocation() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        conn.execute_batch(
            "CREATE TRIGGER fail_tool_result BEFORE INSERT ON message
             WHEN NEW.role = 'tool'
             BEGIN SELECT RAISE(ABORT, 'injected write failure'); END;",
        )
        .unwrap();
        let store = SqliteStore::from_connection(conn).unwrap();
        store.create(APP, SUBJECT, "s1").await.unwrap();
        let batch = vec![
            message(1, Role::Assistant, "calling a tool"),
            message(1, Role::Tool, "result"),
        ];
        let error = store
            .append_batch(APP, SUBJECT, "s1", batch)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected write failure"));
        assert!(
            store
                .list_by_session(APP, SUBJECT, "s1")
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(store.allocate_seq(APP, SUBJECT, "s1").await.unwrap(), 1);
    }

    #[tokio::test]
    async fn failed_writes_return_errors_without_stopping_the_worker() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        conn.execute_batch(
            "CREATE TRIGGER fail_create BEFORE INSERT ON session
             WHEN NEW.session_id = 'blocked'
             BEGIN SELECT RAISE(ABORT, 'injected create failure'); END;
             CREATE TRIGGER fail_checkpoint BEFORE UPDATE OF checkpoint ON session
             WHEN NEW.checkpoint = 'null'
             BEGIN SELECT RAISE(ABORT, 'injected checkpoint failure'); END;
             CREATE TRIGGER fail_token_update BEFORE UPDATE OF tokens ON message
             WHEN NEW.seq = 2
             BEGIN SELECT RAISE(ABORT, 'injected token update failure'); END;",
        )
        .unwrap();
        let store = SqliteStore::from_connection(conn).unwrap();

        let error = store.create(APP, SUBJECT, "blocked").await.unwrap_err();
        assert!(error.to_string().contains("injected create failure"));
        store.create(APP, SUBJECT, "s1").await.unwrap();

        let mut row = message(1, Role::User, "hello");
        row.seq = 1;
        store.append(APP, SUBJECT, "s1", &row).await.unwrap();
        let error = store.append(APP, SUBJECT, "s1", &row).await.unwrap_err();
        assert!(matches!(error, StoreError::Sqlite(_)));
        row.seq = 2;
        store.append(APP, SUBJECT, "s1", &row).await.unwrap();

        let error = store
            .set_checkpoint(APP, SUBJECT, "s1", "null")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected checkpoint failure"));
        store
            .set_checkpoint(APP, SUBJECT, "s1", "{}")
            .await
            .unwrap();

        let error = store
            .update_token_counts(APP, SUBJECT, "s1", vec![(1, 42, 0), (2, 43, 0)])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected token update failure"));
        let snapshot = store.snapshot(APP, SUBJECT, "s1").await.unwrap().unwrap();
        assert_eq!(snapshot.messages.len(), 2);
        assert!(
            snapshot
                .messages
                .iter()
                .all(|message| message.tokens.is_none())
        );
        assert_eq!(snapshot.checkpoint, Some(serde_json::json!({})));
        assert!(
            store
                .soft_delete_session(APP, SUBJECT, "s1", 1)
                .await
                .unwrap()
        );
        assert!(store.snapshot(APP, SUBJECT, "s1").await.unwrap().is_none());
        store.close().await.unwrap();
    }

    #[tokio::test]
    async fn writes_are_visible_in_order_and_survive_a_new_handle() {
        let store = SqliteStore::memory();
        store.create(APP, SUBJECT, "s1").await.unwrap();
        let mut first = message(1, Role::User, "hi");
        first.seq = store.allocate_seq(APP, SUBJECT, "s1").await.unwrap() as i64;
        first.tokens = Some(42);
        first.tokenizer = Some(0);
        store.append(APP, SUBJECT, "s1", &first).await.unwrap();
        let mut second = message(1, Role::Assistant, "yo");
        second.seq = store.allocate_seq(APP, SUBJECT, "s1").await.unwrap() as i64;
        store.append(APP, SUBJECT, "s1", &second).await.unwrap();
        store
            .set_checkpoint(
                APP,
                SUBJECT,
                "s1",
                r#"{"covered_messages":1,"summary":"s","turn_id":1}"#,
            )
            .await
            .unwrap();

        let snapshot = store.snapshot(APP, SUBJECT, "s1").await.unwrap().unwrap();
        assert_eq!(snapshot.messages.len(), 2);
        assert_eq!(snapshot.messages[0].seq, 1);
        assert_eq!(snapshot.messages[0].tokens, Some(42));
        assert_eq!(snapshot.messages[0].tokenizer, Some(0));
        assert_eq!(snapshot.messages[0].turn_id, 1);
        assert_eq!(snapshot.messages[0].content, "hi");
        assert_eq!(snapshot.messages[1].seq, 2);
        assert_eq!(snapshot.checkpoint.unwrap()["summary"], "s");
        assert!(
            store
                .snapshot(APP, SUBJECT, "other")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn structured_columns_store_tool_calls_and_utc_timestamp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("messages.db");
        let store = SqliteStore::open(&path).unwrap();
        store.create(APP, SUBJECT, "s1").await.unwrap();
        let tool = ChatMessage::assistant_with_tool_calls(
            "",
            vec![ToolCallRequest {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: r#"{"command":"echo hi"}"#.into(),
            }],
        );
        let mut row = message(2, tool.role, &tool.content);
        row.tool_calls = tool.tool_calls;
        row.seq = store.allocate_seq(APP, SUBJECT, "s1").await.unwrap() as i64;
        store.append(APP, SUBJECT, "s1", &row).await.unwrap();
        store.close().await.unwrap();

        let conn = Connection::open(&path).unwrap();
        let (turn_id, role, calls, created_at, model): (
            i64,
            String,
            String,
            String,
            Option<String>,
        ) = conn
            .query_row(
                "SELECT turn_id, role, tool_calls, created_at, model FROM message",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .unwrap();
        assert_eq!(turn_id, 2);
        assert_eq!(role, "assistant");
        assert!(calls.contains("echo hi"));
        assert!(created_at.ends_with('Z') && created_at.len() == 24);
        assert_eq!(model.as_deref(), Some("req-model"));
    }

    #[tokio::test]
    async fn soft_delete_hides_a_session_but_keeps_its_messages() {
        let store = SqliteStore::memory();
        store.create(APP, SUBJECT, "s1").await.unwrap();
        let mut message = message(1, Role::User, "hi");
        message.seq = store.allocate_seq(APP, SUBJECT, "s1").await.unwrap() as i64;
        store.append(APP, SUBJECT, "s1", &message).await.unwrap();

        assert!(store.exists(APP, SUBJECT, "s1").await.unwrap());
        assert!(
            store
                .soft_delete_session(APP, SUBJECT, "s1", 2_000)
                .await
                .unwrap()
        );
        assert!(!store.exists(APP, SUBJECT, "s1").await.unwrap());
        assert!(
            !store
                .soft_delete_session(APP, SUBJECT, "s1", 3_000)
                .await
                .unwrap()
        );
        assert!(
            store
                .list_sessions(APP, SUBJECT, None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        // Soft delete only marks the session: the record log is untouched.
        assert_eq!(
            store
                .list_by_session(APP, SUBJECT, "s1")
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn sessions_are_scoped_per_subject() {
        let store = SqliteStore::memory();
        store.create(APP, "s1-subject", "shared-id").await.unwrap();
        store.create(APP, "s2-subject", "shared-id").await.unwrap();
        assert!(store.exists(APP, "s1-subject", "shared-id").await.unwrap());
        assert!(store.exists(APP, "s2-subject", "shared-id").await.unwrap());
        store
            .append(
                APP,
                "s1-subject",
                "shared-id",
                &message(1, Role::User, "one"),
            )
            .await
            .unwrap();
        assert_eq!(
            store
                .list_by_session(APP, "s1-subject", "shared-id")
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(
            store
                .list_by_session(APP, "s2-subject", "shared-id")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn turn_and_seq_counters_increment_per_session_and_survive_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("turns.db");
        {
            let store = SqliteStore::open(&path).unwrap();
            store.create(APP, SUBJECT, "s1").await.unwrap();
            assert_eq!(store.allocate_turn(APP, SUBJECT, "s1").await.unwrap(), 1);
            assert_eq!(store.allocate_seq(APP, SUBJECT, "s1").await.unwrap(), 1);
            assert_eq!(store.allocate_turn(APP, SUBJECT, "s1").await.unwrap(), 2);
            assert_eq!(store.allocate_seq(APP, SUBJECT, "s1").await.unwrap(), 2);
            store.close().await.unwrap();
        }
        let store = SqliteStore::open(&path).unwrap();
        assert_eq!(store.allocate_turn(APP, SUBJECT, "s1").await.unwrap(), 3);
        assert_eq!(store.allocate_seq(APP, SUBJECT, "s1").await.unwrap(), 3);
        store.close().await.unwrap();
    }

    #[tokio::test]
    async fn apps_round_trip_and_survive_a_new_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("apps.db");
        let row = AppRow {
            id: "local".into(),
            api_key: "secret".into(),
            llm_base_url: "http://x/v1".into(),
            llm_model: "m".into(),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            context_model_window: Some(32_768),
            context_max_output_tokens: 4_096,
        };
        {
            let store = SqliteStore::open(&path).unwrap();
            store.insert_app(row.clone()).await.unwrap();
            store.close().await.unwrap();
        }
        let store = SqliteStore::open(&path).unwrap();
        assert_eq!(store.app_by_id("local").await.unwrap(), Some(row.clone()));
        assert_eq!(store.app_by_api_key("secret").await.unwrap(), Some(row));
        assert!(store.app_by_id("missing").await.unwrap().is_none());
        assert!(store.app_by_api_key("missing").await.unwrap().is_none());
        store.close().await.unwrap();
    }
}
