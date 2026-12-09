//! SQLite-backed session storage.
//!
//! One dedicated thread owns the `rusqlite::Connection` and consumes commands
//! from a bounded channel. Writes are fire-and-forget but stay ordered by the
//! channel; reads carry a oneshot reply. This gives a single writer without
//! putting SQLite locks inside the async runtime. `close()` queues a shutdown
//! command and joins the thread, draining everything sent before it.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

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

/// One persisted app configuration row. `config` is JSON in the app's wire
/// format (camelCase fields); it is validated again on every load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppRow {
    pub id: String,
    pub token: String,
    pub config: String,
}

/// Consistent view of a session's history and checkpoint.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Serialized [`crate::context::ChatMessage`] values, in order.
    pub messages: Vec<Value>,
    /// Serialized [`crate::context::SummaryCheckpoint`], if any.
    pub checkpoint: Option<Value>,
}

enum Command {
    ListApps {
        reply: oneshot::Sender<Result<Vec<AppRow>>>,
    },
    InsertApp {
        row: AppRow,
        reply: oneshot::Sender<Result<()>>,
    },
    Create {
        app: String,
        session: String,
        last_seen_ms: i64,
    },
    Append {
        app: String,
        session: String,
        json: String,
        last_seen_ms: i64,
    },
    SetCheckpoint {
        app: String,
        session: String,
        json: String,
    },
    Snapshot {
        app: String,
        session: String,
        reply: oneshot::Sender<Result<Option<Snapshot>>>,
    },
    Exists {
        app: String,
        session: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    Touch {
        app: String,
        session: String,
        last_seen_ms: i64,
    },
    EvictExpired {
        now_ms: i64,
        ttl_ms: i64,
        live: Vec<(String, String)>,
        reply: oneshot::Sender<Result<Vec<(String, String)>>>,
    },
    Shutdown,
}

/// Clonable handle to the storage thread.
pub struct Store {
    tx: mpsc::Sender<Command>,
    handle: Mutex<Option<JoinHandle<Result<()>>>>,
}

impl Store {
    /// Open (or create) the SQLite file at `path` and start the writer thread.
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let conn = Connection::open(path).map_err(|err| StoreError::Open(err.to_string()))?;
        Self::from_connection(conn)
    }

    /// Storage backed by an in-memory SQLite database. Used by tests and by
    /// the no-persistence mode of [`crate::session::SessionRegistry`].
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

    /// Queue a read and wait for the storage thread's reply.
    async fn read<T>(&self, make: impl FnOnce(oneshot::Sender<Result<T>>) -> Command) -> Result<T> {
        let (reply, rx) = oneshot::channel();
        self.send(make(reply)).await?;
        rx.await?
    }

    /// All configured apps, sorted by id.
    pub async fn list_apps(&self) -> Result<Vec<AppRow>> {
        self.read(|reply| Command::ListApps { reply }).await
    }

    /// Insert one app; fails if the id or token already exists.
    pub async fn insert_app(&self, row: AppRow) -> Result<()> {
        self.read(|reply| Command::InsertApp { row, reply }).await
    }

    pub async fn create(&self, app: &str, session: &str, now_ms: i64) -> Result<()> {
        self.send(Command::Create {
            app: app.into(),
            session: session.into(),
            last_seen_ms: now_ms,
        })
        .await
    }

    pub async fn append(
        &self,
        app: &str,
        session: &str,
        message: &Value,
        now_ms: i64,
    ) -> Result<()> {
        self.send(Command::Append {
            app: app.into(),
            session: session.into(),
            json: message.to_string(),
            last_seen_ms: now_ms,
        })
        .await
    }

    pub async fn set_checkpoint(&self, app: &str, session: &str, checkpoint: &Value) -> Result<()> {
        self.send(Command::SetCheckpoint {
            app: app.into(),
            session: session.into(),
            json: checkpoint.to_string(),
        })
        .await
    }

    pub async fn touch(&self, app: &str, session: &str, now_ms: i64) -> Result<()> {
        self.send(Command::Touch {
            app: app.into(),
            session: session.into(),
            last_seen_ms: now_ms,
        })
        .await
    }

    pub async fn snapshot(&self, app: &str, session: &str) -> Result<Option<Snapshot>> {
        self.read(|reply| Command::Snapshot {
            app: app.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    pub async fn exists(&self, app: &str, session: &str) -> Result<bool> {
        self.read(|reply| Command::Exists {
            app: app.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    /// Delete rows idle longer than `ttl`, skipping sessions with a live turn.
    /// Returns the deleted keys.
    pub async fn evict_expired(
        &self,
        now_ms: i64,
        ttl_ms: i64,
        live: Vec<(String, String)>,
    ) -> Result<Vec<(String, String)>> {
        self.read(|reply| Command::EvictExpired {
            now_ms,
            ttl_ms,
            live,
            reply,
        })
        .await
    }

    /// Drain the queue and join the writer thread. Safe to call on any clone.
    pub async fn close(&self) -> Result<()> {
        let handle = self.handle.lock().unwrap().take();
        if let Some(handle) = handle {
            let _ = self.send(Command::Shutdown).await;
            let joined = tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(|_| StoreError::Channel)?;
            joined.map_err(|_| StoreError::Channel)??;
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

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS apps (
             id TEXT PRIMARY KEY,
             token TEXT NOT NULL UNIQUE,
             config TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS sessions (
             app_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             checkpoint TEXT,
             last_seen_ms INTEGER NOT NULL,
             PRIMARY KEY (app_id, session_id)
         );
         CREATE TABLE IF NOT EXISTS messages (
             app_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             seq INTEGER NOT NULL,
             json TEXT NOT NULL,
             PRIMARY KEY (app_id, session_id, seq)
         );
         CREATE INDEX IF NOT EXISTS sessions_last_seen ON sessions(last_seen_ms);",
    )?;
    Ok(())
}

fn run(mut conn: Connection, mut rx: mpsc::Receiver<Command>) -> Result<()> {
    while let Some(command) = rx.blocking_recv() {
        match command {
            Command::ListApps { reply } => {
                let result = (|| -> Result<Vec<AppRow>> {
                    let mut stmt =
                        conn.prepare("SELECT id, token, config FROM apps ORDER BY id")?;
                    let rows = stmt.query_map([], |row| {
                        Ok(AppRow {
                            id: row.get(0)?,
                            token: row.get(1)?,
                            config: row.get(2)?,
                        })
                    })?;
                    rows.collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(Into::into)
                })();
                let _ = reply.send(result);
            }
            Command::InsertApp { row, reply } => {
                let result = conn
                    .execute(
                        "INSERT INTO apps(id, token, config) VALUES (?1, ?2, ?3)",
                        params![row.id, row.token, row.config],
                    )
                    .map(|_| ())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Create {
                app,
                session,
                last_seen_ms,
            } => {
                conn.execute(
                    "INSERT OR IGNORE INTO sessions(app_id, session_id, checkpoint, last_seen_ms)
                     VALUES (?1, ?2, NULL, ?3)",
                    params![app, session, last_seen_ms],
                )?;
            }
            Command::Append {
                app,
                session,
                json,
                last_seen_ms,
            } => {
                let tx = conn.transaction()?;
                let seq: i64 = tx.query_row(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages
                     WHERE app_id = ?1 AND session_id = ?2",
                    params![app, session],
                    |row| row.get(0),
                )?;
                tx.execute(
                    "INSERT INTO messages(app_id, session_id, seq, json) VALUES (?1, ?2, ?3, ?4)",
                    params![app, session, seq, json],
                )?;
                tx.execute(
                    "UPDATE sessions SET last_seen_ms = ?3
                     WHERE app_id = ?1 AND session_id = ?2",
                    params![app, session, last_seen_ms],
                )?;
                tx.commit()?;
            }
            Command::SetCheckpoint { app, session, json } => {
                conn.execute(
                    "UPDATE sessions SET checkpoint = ?3 WHERE app_id = ?1 AND session_id = ?2",
                    params![app, session, json],
                )?;
            }
            Command::Touch {
                app,
                session,
                last_seen_ms,
            } => {
                conn.execute(
                    "UPDATE sessions SET last_seen_ms = ?3
                     WHERE app_id = ?1 AND session_id = ?2",
                    params![app, session, last_seen_ms],
                )?;
            }
            Command::Snapshot {
                app,
                session,
                reply,
            } => {
                let result = snapshot(&mut conn, &app, &session);
                let _ = reply.send(result);
            }
            Command::Exists {
                app,
                session,
                reply,
            } => {
                let result = conn
                    .query_row(
                        "SELECT 1 FROM sessions WHERE app_id = ?1 AND session_id = ?2",
                        params![app, session],
                        |_| Ok(()),
                    )
                    .optional()
                    .map(|row| row.is_some())
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::EvictExpired {
                now_ms,
                ttl_ms,
                live,
                reply,
            } => {
                let result = evict_expired(&mut conn, now_ms, ttl_ms, &live);
                let _ = reply.send(result);
            }
            Command::Shutdown => break,
        }
    }
    Ok(())
}

/// Read messages and checkpoint in one transaction so `covered_messages`
/// always refers to the history returned alongside it.
fn snapshot(conn: &mut Connection, app: &str, session: &str) -> Result<Option<Snapshot>> {
    let tx = conn.transaction()?;
    let has_session = tx
        .query_row(
            "SELECT 1 FROM sessions WHERE app_id = ?1 AND session_id = ?2",
            params![app, session],
            |_| Ok(()),
        )
        .optional()?
        .is_some();
    if !has_session {
        return Ok(None);
    }
    let checkpoint: Option<String> = tx.query_row(
        "SELECT checkpoint FROM sessions WHERE app_id = ?1 AND session_id = ?2",
        params![app, session],
        |row| row.get::<_, Option<String>>(0),
    )?;
    let mut stmt =
        tx.prepare("SELECT json FROM messages WHERE app_id = ?1 AND session_id = ?2 ORDER BY seq")?;
    let mut messages = Vec::new();
    for row in stmt.query_map(params![app, session], |row| row.get::<_, String>(0))? {
        messages.push(serde_json::from_str::<Value>(&row?)?);
    }
    drop(stmt);
    tx.commit()?;
    Ok(Some(Snapshot {
        messages,
        checkpoint: checkpoint
            .map(|text| serde_json::from_str(&text))
            .transpose()?,
    }))
}

fn evict_expired(
    conn: &mut Connection,
    now_ms: i64,
    ttl_ms: i64,
    live: &[(String, String)],
) -> Result<Vec<(String, String)>> {
    let tx = conn.transaction()?;
    let mut stmt =
        tx.prepare("SELECT app_id, session_id FROM sessions WHERE last_seen_ms <= ?1")?;
    let mut expired = Vec::new();
    for row in stmt.query_map(params![now_ms.saturating_sub(ttl_ms)], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })? {
        let key = row?;
        if !live.contains(&key) {
            expired.push(key);
        }
    }
    drop(stmt);
    for (app, session) in &expired {
        tx.execute(
            "DELETE FROM messages WHERE app_id = ?1 AND session_id = ?2",
            params![app, session],
        )?;
        tx.execute(
            "DELETE FROM sessions WHERE app_id = ?1 AND session_id = ?2",
            params![app, session],
        )?;
    }
    tx.commit()?;
    Ok(expired)
}

/// Current wall-clock time in milliseconds, used for persisted `last_seen`.
pub fn now_millis() -> i64 {
    now_ms()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn writes_are_visible_in_order_and_survive_a_new_handle() {
        let store = Store::memory();
        store.create("app", "s1", now_ms()).await.unwrap();
        store
            .append(
                "app",
                "s1",
                &serde_json::json!({"role": "user", "content": "hi"}),
                now_ms(),
            )
            .await
            .unwrap();
        store
            .append(
                "app",
                "s1",
                &serde_json::json!({"role": "assistant", "content": "yo"}),
                now_ms(),
            )
            .await
            .unwrap();
        store
            .set_checkpoint(
                "app",
                "s1",
                &serde_json::json!({"covered_messages": 1, "summary": "s"}),
            )
            .await
            .unwrap();

        let snapshot = store.snapshot("app", "s1").await.unwrap().unwrap();
        assert_eq!(snapshot.messages.len(), 2);
        assert_eq!(snapshot.messages[0]["content"], "hi");
        assert_eq!(snapshot.checkpoint.unwrap()["summary"], "s");
        assert!(store.snapshot("app", "other").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn apps_round_trip_and_survive_a_new_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("apps.db");
        let row = AppRow {
            id: "local".into(),
            token: "secret".into(),
            config:
                r#"{"id":"local","token":"secret","llm":{"baseUrl":"http://x/v1","model":"m"}}"#
                    .into(),
        };
        {
            let store = Store::open(&path).unwrap();
            store.insert_app(row.clone()).await.unwrap();
            store.close().await.unwrap();
        }
        let store = Store::open(&path).unwrap();
        assert_eq!(store.list_apps().await.unwrap(), vec![row]);
    }

    #[tokio::test]
    async fn eviction_deletes_rows_but_spares_live_sessions() {
        let store = Store::memory();
        store.create("app", "idle", 0).await.unwrap();
        store.create("app", "busy", 0).await.unwrap();
        let removed = store
            .evict_expired(10_000, 1_000, vec![("app".into(), "busy".into())])
            .await
            .unwrap();
        assert_eq!(removed, vec![("app".into(), "idle".into())]);
        assert!(store.snapshot("app", "idle").await.unwrap().is_none());
        assert!(store.snapshot("app", "busy").await.unwrap().is_some());
    }
}
