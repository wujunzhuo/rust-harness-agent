//! Tenant app lookup. Production deployments resolve apps through their own
//! service via [`AppResolver`]; the standalone demo reads a local SQLite table
//! through [`AppStore`].
//!
//! Validated apps carry the LLM endpoint/model/credentials, system prompt and
//! context window. Budgets and limits come from [`ServerLimits`] and are not
//! customer configurable. Each request reads only the app it needs: by API key
//! when the demo exchanges a tenant secret for a JWT, by id for JWT-authenticated
//! ACP and REST requests. Validation is per row — one broken app cannot block
//! any other tenant.

use crate::auth::AuthContext;
use crate::config::{AppConfig, DEFAULT_SYSTEM_PROMPT, ServerLimits};
use crate::context::{ContextConfig, DEFAULT_MODEL_WINDOW};
use crate::store::{AppResolver, AppRow, AppStore};

/// A validated app, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedApp {
    /// Tenant identifier (unique, stable; scopes sessions with the subject).
    pub id: String,
    /// Shared secret accepted only by `POST /api/access_token`; it is never
    /// sent to browsers or included in a JWT.
    pub api_key: String,
    /// Runtime configuration for this app. When the app row has no stored
    /// window, `context.model_window` is a temporary default and the caller
    /// should discover the real value from the provider.
    pub config: AppConfig,
    /// True when `context_model_window` was NULL in the database.
    pub auto_window: bool,
    /// Whether this app's sessions should outlive the connection.
    pub persistent_session: bool,
}

/// Read the app presenting `api_key` at `POST /api/access_token`.
///
/// `Ok(None)` means the key is unknown. Only this row is read and validated;
/// unrelated apps cannot affect the result.
pub async fn load_by_api_key(
    store: &dyn AppStore,
    limits: &ServerLimits,
    api_key: &str,
) -> Result<Option<LoadedApp>, AppError> {
    let Some(row) = store
        .app_by_api_key(api_key)
        .await
        .map_err(|err| AppError::Storage(err.to_string()))?
    else {
        return Ok(None);
    };
    // The demo's API key is the tenant secret; an external resolver never
    // supplies one, so it is only required on this path.
    if row.api_key.is_empty() {
        return Err(AppError::BadApiKey { app: row.id });
    }
    Ok(Some(from_row(row, limits)?))
}

/// Read the app named by a verified access token.
///
/// `Ok(None)` means the app was removed after the token was issued.
pub async fn load_by_id(
    store: &dyn AppResolver,
    limits: &ServerLimits,
    auth: &AuthContext,
) -> Result<Option<LoadedApp>, AppError> {
    let Some(row) = store
        .app_by_id(auth)
        .await
        .map_err(|err| AppError::Storage(err.to_string()))?
    else {
        return Ok(None);
    };
    Ok(Some(from_row(row, limits)?))
}

/// Validate and build one app. Failures are scoped to this single row.
fn from_row(row: AppRow, limits: &ServerLimits) -> Result<LoadedApp, AppError> {
    let app = row.id;
    if app.is_empty() {
        return Err(AppError::Invalid {
            app,
            message: "id must not be empty".into(),
        });
    }
    if row.llm_base_url.trim().is_empty() {
        return Err(AppError::Invalid {
            app,
            message: "llm_base_url must not be empty".into(),
        });
    }
    let llm_model = row.llm_model.filter(|model| !model.trim().is_empty());
    let (model_window, mut auto_window) = match row.context_model_window {
        Some(raw) => (
            usize::try_from(raw).map_err(|_| AppError::Invalid {
                app: app.clone(),
                message: "context_model_window must be positive".into(),
            })?,
            false,
        ),
        // A placeholder: the real window is fetched from the provider before
        // the app is bound to a connection.
        None => (DEFAULT_MODEL_WINDOW, true),
    };
    // Without a model name there is nothing to look up in the provider's
    // catalog, so treat the window as auto-discovered (or defaulted).
    if llm_model.is_none() {
        auto_window = true;
    }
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
    // With auto-discovery the placeholder is not the real window; the
    // discovered value is checked against `reserved` when the app is bound.
    if !auto_window && reserved >= model_window {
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
        llm_model,
        llm_timeout: limits.llm_timeout,
        tool_timeout: limits.tool_timeout,
        turn_timeout: limits.turn_timeout,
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
    Ok(LoadedApp {
        id: app,
        api_key: row.api_key,
        config,
        auto_window,
        persistent_session: row.persistent_session,
    })
}

/// What went wrong looking up and validating one app row.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("cannot load app record from storage: {0}")]
    Storage(String),
    #[error("app '{app}': API key must be present and non-empty")]
    BadApiKey { app: String },
    #[error("app '{app}': {message}")]
    Invalid { app: String, message: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth(id: &str) -> AuthContext {
        AuthContext {
            app_id: id.into(),
            subject_id: "subject-1".into(),
            model: None,
            llm_base_url: None,
        }
    }
    use crate::context::DEFAULT_MODEL_WINDOW;
    use crate::llm_token::TokenizerKind;
    use crate::store::{AppStore, SqliteStore};
    use std::sync::Arc;

    fn app_row(id: &str, api_key: &str) -> AppRow {
        AppRow {
            id: id.into(),
            api_key: api_key.into(),
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_model: Some("m".into()),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            context_model_window: Some(DEFAULT_MODEL_WINDOW as i64),
            context_max_output_tokens: crate::context::DEFAULT_MAX_OUTPUT_TOKENS as i64,
            persistent_session: true,
        }
    }

    async fn store_with(rows: Vec<AppRow>) -> Arc<SqliteStore> {
        let store = SqliteStore::memory();
        for row in rows {
            store.insert_app(row).await.expect("insert app");
        }
        store
    }

    #[tokio::test]
    async fn loads_only_the_requested_app() {
        let store = store_with(vec![
            app_row("acme", "secret-a"),
            app_row("beta", "secret-b"),
        ])
        .await;
        let limits = ServerLimits::default();

        let acme = load_by_api_key(store.as_ref(), &limits, "secret-a")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(acme.id, "acme");
        assert_eq!(acme.api_key, "secret-a");
        assert_eq!(
            load_by_id(store.as_ref(), &limits, &auth("beta"))
                .await
                .unwrap()
                .unwrap()
                .id,
            "beta"
        );
        assert!(
            load_by_api_key(store.as_ref(), &limits, "secret-c")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            load_by_id(store.as_ref(), &limits, &auth("missing"))
                .await
                .unwrap()
                .is_none()
        );

        let config = acme.config;
        assert_eq!(config.llm_base_url, "http://127.0.0.1:9/v1");
        assert_eq!(config.llm_model.as_deref(), Some("m"));
        assert_eq!(config.llm_api_key, "provider-key");
        assert_eq!(config.system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(config.max_tool_iterations, 32);
        assert_eq!(config.max_concurrent_tool_calls, 4);
        assert_eq!(config.context.model_window, DEFAULT_MODEL_WINDOW);
        assert!(config.context.model_window >= 128 * 1024);
        assert_eq!(config.context.tokenizer, TokenizerKind::Cl100kBase);
    }

    #[tokio::test]
    async fn a_broken_app_does_not_block_another_tenant() {
        let mut broken = app_row("broken", "broken-key");
        broken.llm_base_url = String::new();
        let store = store_with(vec![app_row("acme", "secret"), broken]).await;
        let limits = ServerLimits::default();

        assert_eq!(
            load_by_api_key(store.as_ref(), &limits, "secret")
                .await
                .unwrap()
                .unwrap()
                .id,
            "acme"
        );
        assert_eq!(
            load_by_id(store.as_ref(), &limits, &auth("acme"))
                .await
                .unwrap()
                .unwrap()
                .id,
            "acme"
        );
        assert!(matches!(
            load_by_id(store.as_ref(), &limits, &auth("broken")).await,
            Err(AppError::Invalid { .. })
        ));
        assert!(matches!(
            load_by_api_key(store.as_ref(), &limits, "broken-key").await,
            Err(AppError::Invalid { .. })
        ));
    }

    #[tokio::test]
    async fn custom_system_prompt_and_window_are_kept() {
        let mut row = app_row("acme", "secret");
        row.system_prompt = Some("Be terse.".into());
        row.context_model_window = Some(262_144);
        let store = store_with(vec![row]).await;
        let app = load_by_id(store.as_ref(), &ServerLimits::default(), &auth("acme"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(app.config.system_prompt, "Be terse.");
        assert_eq!(app.config.context.model_window, 262_144);
    }

    #[tokio::test]
    async fn missing_window_uses_a_placeholder_and_is_marked_for_discovery() {
        let mut row = app_row("acme", "secret");
        row.context_model_window = None;
        let store = store_with(vec![row]).await;
        let app = load_by_id(store.as_ref(), &ServerLimits::default(), &auth("acme"))
            .await
            .unwrap()
            .unwrap();
        assert!(app.auto_window);
        assert_eq!(app.config.context.model_window, DEFAULT_MODEL_WINDOW);
    }

    #[tokio::test]
    async fn persistent_session_is_carried_from_the_app_row() {
        let mut row = app_row("acme", "secret");
        row.persistent_session = false;
        let store = store_with(vec![row]).await;
        let app = load_by_id(store.as_ref(), &ServerLimits::default(), &auth("acme"))
            .await
            .unwrap()
            .unwrap();
        assert!(!app.persistent_session);
    }

    #[tokio::test]
    async fn invalid_field_is_rejected_for_that_app_only() {
        let mut row = app_row("acme", "secret");
        row.api_key = String::new();
        let store = store_with(vec![row]).await;
        let limits = ServerLimits::default();
        // API keys are only relevant on the demo's exchange path. An external
        // resolver may leave the field empty when loading by id.
        assert!(matches!(
            load_by_api_key(store.as_ref(), &limits, "").await,
            Err(AppError::BadApiKey { .. })
        ));
        assert!(
            load_by_id(store.as_ref(), &limits, &auth("acme"))
                .await
                .is_ok()
        );

        let mut row = app_row("acme", "secret");
        // An absent model is valid: the provider selects one and the window
        // becomes auto-discovered.
        row.llm_model = None;
        let store = store_with(vec![row]).await;
        let loaded = load_by_id(store.as_ref(), &limits, &auth("acme"))
            .await
            .unwrap()
            .unwrap();
        assert!(loaded.auto_window);

        let mut row = app_row("acme", "secret");
        row.context_model_window = Some(1_000);
        let store = store_with(vec![row]).await;
        assert!(matches!(
            load_by_id(store.as_ref(), &limits, &auth("acme")).await,
            Err(AppError::Invalid { .. })
        ));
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
}
