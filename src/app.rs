//! The tenant apps registry, loaded from the `app` table in SQLite.
//!
//! The table holds only customer choices: id, API key, LLM endpoint/model/
//! credentials, system prompt and the model's context window. Budgets and
//! limits come from [`ServerLimits`] and are not customer configurable. The
//! table is re-read whenever an app is needed (authentication, token issue,
//! completion) — nothing is cached, so edits apply without a restart. Loading
//! validates everything up front and fails loudly. Use `harness-agent create-app`
//! to add an app.

use std::collections::HashSet;

use crate::config::{AppConfig, DEFAULT_SYSTEM_PROMPT, ServerLimits};
use crate::context::ContextConfig;
use crate::store::{AppRow, Store};

/// A validated app, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedApp {
    /// Tenant identifier (unique, stable; scopes sessions with the subject).
    pub id: String,
    /// Shared secret accepted only by `POST /api/access_token`; it is never
    /// sent to browsers or included in a JWT.
    pub api_key: String,
    /// Runtime configuration for this app.
    pub config: AppConfig,
}

/// The loaded apps registry: every app the server will accept.
#[derive(Debug, Clone)]
pub struct AppRegistry {
    pub apps: Vec<LoadedApp>,
}

impl AppRegistry {
    /// Read and validate every row using the default server limits.
    pub async fn load_store(store: &dyn Store) -> Result<Self, AppError> {
        Self::load_store_with_limits(store, &ServerLimits::default()).await
    }

    /// Read and validate every row with explicit server-enforced limits.
    ///
    /// Fails loudly on: storage errors, an empty table, duplicate ids or API
    /// keys, empty or missing keys, invalid endpoints/models and a context
    /// window too small for the server's output reservation.
    pub async fn load_store_with_limits(
        store: &dyn Store,
        limits: &ServerLimits,
    ) -> Result<Self, AppError> {
        let rows = store
            .list_apps()
            .await
            .map_err(|err| AppError::Storage(err.to_string()))?;
        Self::from_rows(rows, limits)
    }

    fn from_rows(rows: Vec<AppRow>, limits: &ServerLimits) -> Result<Self, AppError> {
        if rows.is_empty() {
            return Err(AppError::Empty);
        }
        let mut ids: HashSet<String> = HashSet::new();
        let mut api_keys: HashSet<String> = HashSet::new();
        let mut apps = Vec::with_capacity(rows.len());
        for row in rows {
            let app = row.id;
            if app.is_empty() {
                return Err(AppError::Invalid {
                    app,
                    message: "id must not be empty".into(),
                });
            }
            if !ids.insert(app.clone()) {
                return Err(AppError::DuplicateId(app));
            }
            if row.api_key.is_empty() {
                return Err(AppError::BadApiKey { app });
            }
            if !api_keys.insert(row.api_key.clone()) {
                return Err(AppError::BadApiKey { app });
            }
            if row.llm_base_url.trim().is_empty() {
                return Err(AppError::Invalid {
                    app,
                    message: "llm_base_url must not be empty".into(),
                });
            }
            if row.llm_model.trim().is_empty() {
                return Err(AppError::Invalid {
                    app,
                    message: "llm_model must not be empty".into(),
                });
            }
            let model_window =
                usize::try_from(row.context_model_window).map_err(|_| AppError::Invalid {
                    app: app.clone(),
                    message: "context_model_window must be positive".into(),
                })?;
            let max_output_tokens = i32::try_from(row.context_max_output_tokens)
                .ok()
                .filter(|&tokens| tokens > 0)
                .ok_or_else(|| AppError::Invalid {
                    app: app.clone(),
                    message: format!(
                        "context_max_output_tokens must be between 1 and {}",
                        i32::MAX
                    ),
                })? as usize;
            let reserved = max_output_tokens.saturating_add(limits.safety_margin_tokens);
            if reserved >= model_window {
                return Err(AppError::Invalid {
                    app,
                    message: format!(
                        "context_model_window ({model_window}) must exceed \
                         context_max_output_tokens + safety margin ({reserved})"
                    ),
                });
            }
            let config = AppConfig {
                llm_base_url: row.llm_base_url,
                llm_api_key: row.llm_api_key,
                llm_model: row.llm_model,
                llm_timeout: limits.llm_timeout,
                tool_timeout: limits.tool_timeout,
                context: ContextConfig {
                    model_window,
                    max_output_tokens,
                    safety_margin_tokens: limits.safety_margin_tokens,
                    token_budget: limits.token_budget,
                    max_turns: limits.max_turns,
                    compress_at_ratio: limits.compress_at_ratio,
                    compress_at_tokens: limits.compress_at_tokens,
                    summary_target_ratio: limits.summary_target_ratio,
                    summary_max_tokens: limits.summary_max_tokens,
                    tokenizer: limits.tokenizer,
                },
                system_prompt: row
                    .system_prompt
                    .filter(|text| !text.is_empty())
                    .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
                max_tool_iterations: limits.max_tool_iterations,
                max_concurrent_tool_calls: limits.max_concurrent_tool_calls,
            };
            apps.push(LoadedApp {
                id: app,
                api_key: row.api_key,
                config,
            });
        }
        Ok(Self { apps })
    }

    /// The app whose API key matches `presented`. Used only by the
    /// `access_token` endpoint; the app key stays on the tenant server.
    pub fn find_by_api_key(&self, presented: &str) -> Option<&LoadedApp> {
        self.apps
            .iter()
            .find(|app| api_key_equals(&app.api_key, presented))
    }

    /// The app named by a verified access token.
    pub fn find_by_id(&self, id: &str) -> Option<&LoadedApp> {
        self.apps.iter().find(|app| app.id == id)
    }
}

/// What went wrong loading the app table.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("cannot load app records from storage: {0}")]
    Storage(String),
    #[error("no app is configured; add one with harness-agent create-app")]
    Empty,
    #[error("duplicate app id '{0}'")]
    DuplicateId(String),
    #[error("app '{app}': API key must be present, non-empty and unique")]
    BadApiKey { app: String },
    #[error("app '{app}': {message}")]
    Invalid { app: String, message: String },
}

// ---------------------------------------------------------------------------
// API key comparison
// ---------------------------------------------------------------------------

/// Constant-time API key comparison: the byte loop is branch-free so key
/// content does not influence timing. (A length mismatch returns early —
/// leaking only the length, which is acceptable for shared secrets.)
fn api_key_equals(expected: &str, presented: &str) -> bool {
    let (a, b) = (expected.as_bytes(), presented.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::DEFAULT_MODEL_WINDOW;
    use crate::llm_token::TokenizerKind;
    use crate::store::{SessionStore, SqliteStore};

    fn app_row(id: &str, api_key: &str) -> AppRow {
        AppRow {
            id: id.into(),
            api_key: api_key.into(),
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_model: "m".into(),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            context_model_window: DEFAULT_MODEL_WINDOW as i64,
            context_max_output_tokens: crate::context::DEFAULT_MAX_OUTPUT_TOKENS as i64,
        }
    }

    async fn load(rows: Vec<AppRow>) -> Result<AppRegistry, AppError> {
        let store = SqliteStore::memory();
        for row in &rows {
            store.insert_app(row.clone()).await.expect("insert app");
        }
        AppRegistry::load_store(store.as_ref()).await
    }

    #[tokio::test]
    async fn valid_apps_load_and_find_by_api_key() {
        let registry = load(vec![
            app_row("acme", "secret-a"),
            app_row("beta", "secret-b"),
        ])
        .await
        .expect("valid apps");
        assert_eq!(registry.apps.len(), 2);
        assert_eq!(registry.find_by_api_key("secret-a").unwrap().id, "acme");
        assert_eq!(registry.find_by_api_key("secret-b").unwrap().id, "beta");
        assert!(registry.find_by_api_key("secret-c").is_none());

        let acme = &registry.apps[0].config;
        assert_eq!(acme.llm_base_url, "http://127.0.0.1:9/v1");
        assert_eq!(acme.llm_model, "m");
        assert_eq!(acme.llm_api_key, "provider-key");
        assert_eq!(acme.system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(acme.max_tool_iterations, 32);
        assert_eq!(acme.max_concurrent_tool_calls, 4);
        assert_eq!(acme.context.model_window, DEFAULT_MODEL_WINDOW);
        let configured = acme.context.model_window;
        assert!(configured >= 128 * 1024);
        assert_eq!(acme.context.tokenizer, TokenizerKind::Cl100kBase);
    }

    #[tokio::test]
    async fn custom_system_prompt_and_window_are_kept() {
        let mut row = app_row("acme", "secret");
        row.system_prompt = Some("Be terse.".into());
        row.context_model_window = 262_144;
        let registry = load(vec![row]).await.unwrap();
        let config = &registry.apps[0].config;
        assert_eq!(config.system_prompt, "Be terse.");
        assert_eq!(config.context.model_window, 262_144);
    }

    #[tokio::test]
    async fn empty_table_is_an_error() {
        assert!(matches!(load(vec![]).await, Err(AppError::Empty)));
    }

    #[tokio::test]
    async fn duplicate_id_and_api_key_are_rejected_by_storage() {
        let store = SqliteStore::memory();
        store
            .insert_app(app_row("acme", "a"))
            .await
            .expect("insert app");
        assert!(store.insert_app(app_row("acme", "b")).await.is_err());
        assert!(store.insert_app(app_row("beta", "a")).await.is_err());
    }

    #[tokio::test]
    async fn duplicate_id_across_rows_is_rejected_on_load() {
        // Storage prevents duplicate ids, so exercise the validation directly.
        let rows = vec![app_row("acme", "a"), app_row("acme", "b")];
        assert!(matches!(
            AppRegistry::from_rows(rows, &ServerLimits::default()),
            Err(AppError::DuplicateId(_))
        ));
    }

    #[tokio::test]
    async fn empty_or_missing_api_key_is_rejected() {
        let mut row = app_row("acme", "");
        assert!(matches!(
            load(vec![row.clone()]).await,
            Err(AppError::BadApiKey { .. })
        ));
        row.api_key = "secret".into();
        row.llm_base_url = String::new();
        assert!(matches!(
            load(vec![row.clone()]).await,
            Err(AppError::Invalid { .. })
        ));
        row.llm_base_url = "http://x/v1".into();
        row.llm_model = String::new();
        assert!(matches!(
            load(vec![row]).await,
            Err(AppError::Invalid { .. })
        ));
    }

    #[tokio::test]
    async fn window_smaller_than_server_reservation_is_rejected() {
        let mut row = app_row("acme", "secret");
        row.context_model_window = 1_000;
        assert!(matches!(
            load(vec![row]).await,
            Err(AppError::Invalid { .. })
        ));
    }

    #[test]
    fn api_key_comparison_is_exact() {
        assert!(api_key_equals("secret", "secret"));
        assert!(!api_key_equals("secret", "Secret"));
        assert!(!api_key_equals("secret", "secrett"));
        assert!(!api_key_equals("secret", "secre"));
        assert!(api_key_equals("", ""));
    }
}
