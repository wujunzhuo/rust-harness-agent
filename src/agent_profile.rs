//! Tenant agent configuration, separated from session storage.
//!
//! Deployment code supplies an [`AgentProfileResolver`] to read agents from its own
//! service; the standalone CLI uses [`SqliteAgentProfileStore`] for local administration.
//! Nothing here knows about sessions or message history.

use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};

use crate::auth::AuthContext;
use crate::store::{Result, StoreError};

/// One customer-configured agent profile. Only fields the customer may choose are
/// stored here; all budgets and limits are server-enforced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentProfile {
    pub agent_id: String,
    pub api_key: String,
    pub llm_base_url: String,
    /// `None` lets the LLM provider choose its own model.
    pub llm_model: Option<String>,
    pub llm_api_key: String,
    /// NULL means use the built-in system prompt.
    pub system_prompt: Option<String>,
    /// Whether this agent's sessions survive the owning connection.
    pub persistent_session: bool,
}

/// Read-side agent lookup used on every authenticated request.
#[async_trait]
pub trait AgentProfileResolver: Send + Sync {
    async fn profile_by_id(&self, auth: &AuthContext) -> Result<Option<AgentProfile>>;
}

/// Local agent profile administration for the standalone CLI and tests.
#[async_trait]
pub trait AgentProfileStore: AgentProfileResolver {
    async fn profile_by_api_key(&self, api_key: &str) -> Result<Option<AgentProfile>>;
    async fn insert_profile(&self, row: AgentProfile) -> Result<()>;
}

/// SQLite-backed agent profile configuration. Sessions live in a separate store.
#[derive(Clone)]
pub struct SqliteAgentProfileStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteAgentProfileStore {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path).map_err(|err| StoreError::Open(err.to_string()))?;
        Self::from_connection(conn)
    }

    pub fn memory() -> Self {
        let conn = Connection::open_in_memory().expect("open in-memory sqlite");
        Self::from_connection(conn).expect("initialize in-memory sqlite")
    }

    fn from_connection(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS agent (
                 id TEXT PRIMARY KEY,
                 api_key TEXT NOT NULL UNIQUE,
                 llm_base_url TEXT NOT NULL,
                 llm_model TEXT NOT NULL,
                 llm_api_key TEXT NOT NULL,
                 system_prompt TEXT,
                 persistent_session INTEGER NOT NULL DEFAULT 0
             );",
        )?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }
}

#[async_trait]
impl AgentProfileResolver for SqliteAgentProfileStore {
    async fn profile_by_id(&self, auth: &AuthContext) -> Result<Option<AgentProfile>> {
        read_profile_row(&self.conn.lock().unwrap(), "id", &auth.agent_id)
    }
}

#[async_trait]
impl AgentProfileStore for SqliteAgentProfileStore {
    async fn profile_by_api_key(&self, api_key: &str) -> Result<Option<AgentProfile>> {
        read_profile_row(&self.conn.lock().unwrap(), "api_key", api_key)
    }

    async fn insert_profile(&self, row: AgentProfile) -> Result<()> {
        self.conn.lock().unwrap().execute(
            "INSERT INTO agent(id, api_key, llm_base_url, llm_model, llm_api_key,
                                 system_prompt, persistent_session)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                row.agent_id,
                row.api_key,
                row.llm_base_url,
                row.llm_model.unwrap_or_default(),
                row.llm_api_key,
                row.system_prompt,
                row.persistent_session,
            ],
        )?;
        Ok(())
    }
}

/// `column` is an internal constant, never caller input.
fn read_profile_row(conn: &Connection, column: &str, value: &str) -> Result<Option<AgentProfile>> {
    let sql = format!(
        "SELECT id, api_key, llm_base_url, llm_model, llm_api_key,
                 system_prompt, persistent_session
          FROM agent WHERE {column} = ?1"
    );
    let mut stmt = conn.prepare(&sql)?;
    stmt.query_row([value], |row| {
        let model: String = row.get(3)?;
        Ok(AgentProfile {
            agent_id: row.get(0)?,
            api_key: row.get(1)?,
            llm_base_url: row.get(2)?,
            llm_model: (!model.is_empty()).then_some(model),
            llm_api_key: row.get(4)?,
            system_prompt: row.get(5)?,
            persistent_session: row.get(6)?,
        })
    })
    .optional()
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn profile_rows_round_trip() {
        let store = SqliteAgentProfileStore::memory();
        let row = AgentProfile {
            agent_id: "agent".into(),
            api_key: "key".into(),
            llm_base_url: "http://llm".into(),
            llm_model: Some("m".into()),
            llm_api_key: "llm".into(),
            system_prompt: None,
            persistent_session: true,
        };
        store.insert_profile(row.clone()).await.unwrap();
        let auth = AuthContext {
            agent_id: "agent".into(),
            subject_id: "s".into(),
            model: None,
            llm_base_url: None,
        };
        assert_eq!(store.profile_by_id(&auth).await.unwrap(), Some(row));
        assert_eq!(
            store
                .profile_by_api_key("key")
                .await
                .unwrap()
                .unwrap()
                .agent_id,
            "agent"
        );
    }
}
