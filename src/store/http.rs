//! HTTP [`SessionStore`] for services that keep session history in their own
//! service. Each trait method maps to one REST call; the wire format uses
//! plain JSON, so the backend needs no engine internals.
//!
//! - `POST   /sessions?agent=&subject=&session=`
//! - `GET    /sessions?agent=&subject=&after=&limit=` → `[SessionMeta]`
//! - `DELETE /sessions?agent=&subject=&session=` → `{ "deleted": bool }`
//! - `GET    /version?agent=&subject=&session=` → `{ "version": u64, "checkpoint": u64, "checkpoint_summary": Option<String> }`
//! - `POST   /messages?agent=&subject=&session=&expected_version=` → `{ "version": u64 }`
//! - `GET    /messages?agent=&subject=&session=&after_seq=&limit=` → `[StoredMessage]`

use async_trait::async_trait;
use reqwest::{Client, Method, Url};
use serde::Deserialize;
use std::sync::Arc;

use crate::context::KEEP_RECENT_TOOL_RESULTS;
use crate::error::StoreError;

use super::{Result, SessionMeta, SessionStore, StoreVersion, StoredMessage};

/// Supplies the `Authorization: Bearer` value for each store request.
///
/// Callers provide a short-lived signed token (with caching if desired); the
/// engine never keeps a static shared secret. `None` sends no auth header.
pub type StoreTokenProvider = Arc<dyn Fn() -> Option<String> + Send + Sync>;

#[derive(Clone)]
pub struct HttpSessionStore {
    http: Client,
    base_url: String,
    token_provider: Option<StoreTokenProvider>,
}

#[derive(Deserialize)]
struct VersionReply {
    version: u64,
    /// Seq of the newest checkpoint event; zero when there is none.
    #[serde(default)]
    checkpoint: u64,
    /// Serialized SummaryCheckpoint from that event.
    #[serde(default)]
    checkpoint_summary: Option<String>,
}

#[derive(Deserialize)]
struct DeleteReply {
    deleted: bool,
}

impl HttpSessionStore {
    pub fn new(base_url: impl Into<String>, token_provider: Option<StoreTokenProvider>) -> Self {
        Self {
            http: Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            token_provider,
        }
    }

    /// Fixed bearer, for tests and simple backends that do not use signed tokens.
    pub fn with_bearer(base_url: impl Into<String>, bearer: Option<String>) -> Self {
        let provider =
            bearer.map(|bearer| Arc::new(move || Some(bearer.clone())) as StoreTokenProvider);
        Self::new(base_url, provider)
    }

    fn request(
        &self,
        method: Method,
        path: &str,
        query: &[(String, String)],
    ) -> reqwest::RequestBuilder {
        let mut url = Url::parse(&format!("{}{}", self.base_url, path)).expect("valid base URL");
        {
            let mut pairs = url.query_pairs_mut();
            for (key, value) in query {
                pairs.append_pair(key, value);
            }
        }
        let mut request = self.http.request(method, url);
        if let Some(provider) = &self.token_provider
            && let Some(token) = provider()
        {
            request = request.bearer_auth(token);
        }
        request
    }

    fn ids(agent: &str, subject: &str, session: &str) -> [(String, String); 3] {
        [
            ("agent".into(), agent.to_string()),
            ("subject".into(), subject.to_string()),
            ("session".into(), session.to_string()),
        ]
    }

    async fn error(response: reqwest::Response) -> StoreError {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        tracing::warn!(%status, body = %body.trim(), "http session store request failed");
        StoreError::Http(format!("HTTP {status}: {}", body.trim()))
    }
}

#[async_trait]
impl SessionStore for HttpSessionStore {
    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()> {
        let response = self
            .request(
                Method::POST,
                "/sessions",
                &Self::ids(agent, subject, session),
            )
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(Self::error(response).await)
        }
    }

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        let mut query = vec![
            ("agent".into(), agent.to_string()),
            ("subject".into(), subject.to_string()),
            ("limit".into(), limit.to_string()),
        ];
        if let Some(after) = after {
            query.push(("after".into(), after.to_string()));
        }
        let response = self
            .request(Method::GET, "/sessions", &query)
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            response
                .json::<Vec<SessionMeta>>()
                .await
                .map_err(|err| StoreError::Http(err.to_string()))
        } else {
            Err(Self::error(response).await)
        }
    }

    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
        let response = self
            .request(
                Method::DELETE,
                "/sessions",
                &Self::ids(agent, subject, session),
            )
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            response
                .json::<DeleteReply>()
                .await
                .map(|reply| reply.deleted)
                .map_err(|err| StoreError::Http(err.to_string()))
        } else {
            Err(Self::error(response).await)
        }
    }

    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion> {
        let response = self
            .request(Method::GET, "/version", &Self::ids(agent, subject, session))
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            response
                .json::<VersionReply>()
                .await
                .map(|reply| StoreVersion {
                    version: reply.version,
                    checkpoint: reply.checkpoint,
                    checkpoint_summary: reply.checkpoint_summary,
                })
                .map_err(|err| StoreError::Http(err.to_string()))
        } else {
            Err(Self::error(response).await)
        }
    }

    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64> {
        let mut query = Self::ids(agent, subject, session).to_vec();
        if let Some(expected) = expected_version {
            query.push(("expected_version".into(), expected.to_string()));
        }
        let response = self
            .request(Method::POST, "/messages", &query)
            .json(message)
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            response
                .json::<VersionReply>()
                .await
                .map(|reply| reply.version)
                .map_err(|err| StoreError::Http(err.to_string()))
        } else {
            Err(Self::error(response).await)
        }
    }

    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>> {
        let version = self.version(agent, subject, session).await?;
        let after = after_seq.unwrap_or(0).max(version.checkpoint);
        let mut query = Self::ids(agent, subject, session).to_vec();
        query.push(("limit".into(), limit.to_string()));
        query.push(("after_seq".into(), after.to_string()));
        // Optional hint for HTTP backends that can project old tool results
        // without transferring full outputs; unknown params are ignored by
        // other backends, and the engine still elides locally as a fallback.
        query.push((
            "keep_recent_tool_results".into(),
            KEEP_RECENT_TOOL_RESULTS.to_string(),
        ));
        let response = self
            .request(Method::GET, "/messages", &query)
            .send()
            .await
            .map_err(|err| StoreError::Http(err.to_string()))?;
        if response.status().is_success() {
            response
                .json::<Vec<StoredMessage>>()
                .await
                .map_err(|err| StoreError::Http(err.to_string()))
        } else {
            Err(Self::error(response).await)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::extract::{Query, State};
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use serde::Deserialize;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tokio::sync::RwLock;

    #[derive(Deserialize)]
    struct Key {
        agent: String,
        subject: String,
        session: String,
    }

    type Db = Arc<RwLock<HashMap<(String, String, String), Vec<StoredMessage>>>>;

    fn key(k: &Key) -> (String, String, String) {
        (k.agent.clone(), k.subject.clone(), k.session.clone())
    }

    async fn create(Query(k): Query<Key>, State(db): State<Db>) {
        db.write().await.entry(key(&k)).or_default();
    }

    async fn version(Query(k): Query<Key>, State(db): State<Db>) -> impl IntoResponse {
        let messages = db.read().await.get(&key(&k)).cloned().unwrap_or_default();
        let version = messages.last().map_or(0, |m| m.seq);
        let checkpoint = messages
            .iter()
            .rev()
            .find(|m| m.kind == crate::store::MessageKind::Checkpoint)
            .map_or(0, |m| m.seq);
        axum::Json(json!({ "version": version, "checkpoint": checkpoint }))
    }

    #[derive(Deserialize)]
    struct AppendQuery {
        agent: String,
        subject: String,
        session: String,
        expected_version: Option<u64>,
    }

    async fn append(
        Query(q): Query<AppendQuery>,
        State(db): State<Db>,
        axum::Json(mut message): axum::Json<StoredMessage>,
    ) -> impl IntoResponse {
        let mut db = db.write().await;
        let messages = db.entry((q.agent, q.subject, q.session)).or_default();
        let current = messages.last().map_or(0, |m| m.seq);
        if let Some(expected) = q.expected_version
            && expected != current
        {
            return (
                axum::http::StatusCode::CONFLICT,
                axum::Json(json!({ "expected": expected, "found": current })),
            )
                .into_response();
        }
        message.seq = current + 1;
        let id = message.seq;
        messages.push(message);
        axum::Json(json!({ "version": id })).into_response()
    }

    #[derive(Deserialize)]
    struct HistoryQuery {
        agent: String,
        subject: String,
        session: String,
        after_seq: Option<u64>,
        limit: usize,
        keep_recent_tool_results: Option<usize>,
    }

    async fn history(Query(q): Query<HistoryQuery>, State(db): State<Db>) -> impl IntoResponse {
        assert_eq!(q.keep_recent_tool_results, Some(KEEP_RECENT_TOOL_RESULTS));
        let messages = db
            .read()
            .await
            .get(&(q.agent, q.subject, q.session))
            .cloned()
            .unwrap_or_default();
        let result: Vec<StoredMessage> = messages
            .into_iter()
            .filter(|m| q.after_seq.is_none_or(|after| m.seq > after))
            .take(q.limit)
            .collect();
        axum::Json(result)
    }

    #[tokio::test]
    async fn rest_store_round_trips_append_only_history() {
        let db: Db = Arc::new(RwLock::new(HashMap::new()));
        let agent = Router::new()
            .route("/sessions", post(create))
            .route("/version", get(version))
            .route("/messages", post(append).get(history))
            .with_state(db);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, agent).await.unwrap() });

        let store = HttpSessionStore::with_bearer(base, Some("token".into()));
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "s1").await.unwrap(),
            StoreVersion {
                version: 0,
                checkpoint: 0,
                checkpoint_summary: None,
            }
        );

        let mut message = StoredMessage {
            seq: 0,
            time: crate::store::now_millis(),
            kind: crate::store::MessageKind::User,
            data: crate::store::MessageData {
                role: crate::context::Role::User,
                turn_id: 1,
                content: "hello".into(),
                images: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                model: None,
            },
            surface_op: Some("append".into()),
            ignorable: None,
        };
        assert_eq!(
            store
                .append_message("agent", "subject", "s1", Some(0), &message)
                .await
                .unwrap(),
            1
        );
        assert!(matches!(
            store
                .append_message("agent", "subject", "s1", Some(0), &message)
                .await,
            Err(StoreError::Http(_))
        ));
        message.seq = 2;
        let history = store
            .load_message_history("agent", "subject", "s1", None, 10)
            .await
            .unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "hello");
    }
}
