//! The tenant apps registry, loaded from the `apps` table in SQLite.
//!
//! One row per app (id, shared secret, LLM endpoint/credentials, context
//! limits, iteration budget, system prompt). The table is re-read on every
//! `authenticate` — nothing is cached, so edits apply to the next connection
//! without a restart. Loading validates everything up front (unknown fields,
//! duplicate ids/API keys, empty keys) and fails loudly.
//! Use `scripts/add_app.py` to add an app; see README for the field format.

use std::collections::HashSet;
use std::time::Duration;

use serde::Deserialize;

use crate::config::{AppConfig, DEFAULT_MAX_TOOL_ITERATIONS, DEFAULT_SYSTEM_PROMPT};
use crate::context::{
    ContextConfig, DEFAULT_COMPRESS_AT_RATIO, DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MAX_TURNS,
    DEFAULT_MODEL_WINDOW, DEFAULT_SAFETY_MARGIN_TOKENS, DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_TARGET_RATIO,
};
use crate::store::Store;
use crate::tokens::TokenizerKind;

/// A validated app, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedApp {
    /// Tenant identifier (unique, stable; namespaces its sessions).
    pub id: String,
    /// Shared secret presented in `authenticate`'s `_meta.apiKey`.
    pub api_key: String,
    /// Runtime configuration for this app.
    pub config: AppConfig,
}

/// The loaded apps registry: every app the server will accept.
#[derive(Debug, Clone)]
pub struct AppsRegistry {
    pub apps: Vec<LoadedApp>,
}

impl AppsRegistry {
    /// Read and validate every row of the `apps` table.
    ///
    /// Fails loudly on: storage errors, malformed JSON, unknown fields, an
    /// empty table, duplicate ids or API keys, and empty or missing API keys.
    pub async fn load_store(store: &dyn Store) -> Result<Self, AppsError> {
        let rows = store
            .list_apps()
            .await
            .map_err(|err| AppsError::Storage(err.to_string()))?;
        let mut entries = Vec::with_capacity(rows.len());
        for row in rows {
            let entry: AppEntryJson =
                serde_json::from_str(&row.config).map_err(|source| AppsError::Parse {
                    id: row.id.clone(),
                    source,
                })?;
            entries.push(entry);
        }
        Self::from_entries(entries)
    }

    fn from_entries(entries: Vec<AppEntryJson>) -> Result<Self, AppsError> {
        if entries.is_empty() {
            return Err(AppsError::Empty);
        }
        let mut ids: HashSet<String> = HashSet::new();
        let mut api_keys: HashSet<String> = HashSet::new();
        let mut apps = Vec::with_capacity(entries.len());
        for entry in entries {
            let app = entry.id.clone();
            if app.is_empty() {
                return Err(AppsError::Invalid {
                    app,
                    message: "id must not be empty".into(),
                });
            }
            if !ids.insert(app.clone()) {
                return Err(AppsError::DuplicateId(app));
            }
            let api_key = entry.resolve_api_key()?;
            if !api_keys.insert(api_key.clone()) {
                return Err(AppsError::BadApiKey { app });
            }
            let config = entry.into_config()?;
            apps.push(LoadedApp {
                id: app,
                api_key,
                config,
            });
        }
        Ok(Self { apps })
    }

    /// The app whose API key matches `presented`.
    pub fn find_by_api_key(&self, presented: &str) -> Option<&LoadedApp> {
        self.apps
            .iter()
            .find(|app| api_key_equals(&app.api_key, presented))
    }
}

/// What went wrong loading the apps table.
#[derive(Debug, thiserror::Error)]
pub enum AppsError {
    #[error("cannot load apps from storage: {0}")]
    Storage(String),
    #[error("app '{id}' configuration is not valid: {source}")]
    Parse {
        id: String,
        source: serde_json::Error,
    },
    #[error("no apps are configured; add one with scripts/add_app.py")]
    Empty,
    #[error("duplicate app id '{0}'")]
    DuplicateId(String),
    #[error("app '{app}': API key must be present, non-empty and unique")]
    BadApiKey { app: String },
    #[error("app '{app}': {message}")]
    Invalid { app: String, message: String },
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct AppEntryJson {
    id: String,
    /// Shared secret presented in `authenticate`'s `_meta.apiKey`.
    api_key: Option<String>,
    llm: LlmEntryJson,
    #[serde(default)]
    context: ContextEntryJson,
    #[serde(default)]
    max_tool_iterations: Option<usize>,
    #[serde(default)]
    max_concurrent_tool_calls: Option<usize>,
    #[serde(default)]
    tool_timeout_secs: Option<u64>,
    #[serde(default)]
    system_prompt: Option<String>,
}

impl AppEntryJson {
    /// The app API key: must be present and non-empty.
    fn resolve_api_key(&self) -> Result<String, AppsError> {
        match self.api_key.clone().filter(|k| !k.is_empty()) {
            Some(api_key) => Ok(api_key),
            None => Err(AppsError::BadApiKey {
                app: self.id.clone(),
            }),
        }
    }

    /// Validate the remaining fields and build the runtime config.
    fn into_config(self) -> Result<AppConfig, AppsError> {
        if self.llm.base_url.trim().is_empty() {
            return Err(AppsError::Invalid {
                app: self.id.clone(),
                message: "llm.baseUrl must not be empty".into(),
            });
        }
        if self.llm.model.trim().is_empty() {
            return Err(AppsError::Invalid {
                app: self.id.clone(),
                message: "llm.model must not be empty".into(),
            });
        }
        // Empty API keys are allowed; calls then fail with a mapped auth error.
        let api_key = self.llm.api_key.clone().unwrap_or_default();
        let context = self.context.into_config(&self.id)?;
        let max_tool_iterations = self
            .max_tool_iterations
            .unwrap_or(DEFAULT_MAX_TOOL_ITERATIONS);
        if max_tool_iterations == 0 {
            return Err(AppsError::Invalid {
                app: self.id.clone(),
                message: "maxToolIterations must be greater than 0".into(),
            });
        }
        let max_concurrent_tool_calls = self
            .max_concurrent_tool_calls
            .unwrap_or(crate::config::DEFAULT_MAX_CONCURRENT_TOOL_CALLS);
        if max_concurrent_tool_calls == 0 {
            return Err(AppsError::Invalid {
                app: self.id.clone(),
                message: "maxConcurrentToolCalls must be greater than 0".into(),
            });
        }
        Ok(AppConfig {
            llm_base_url: self.llm.base_url.clone(),
            llm_api_key: api_key,
            llm_model: self.llm.model.clone(),
            llm_timeout: Duration::from_secs(self.llm.timeout_secs.unwrap_or(120)),
            tool_timeout: Duration::from_secs(self.tool_timeout_secs.unwrap_or(120)),
            context,
            system_prompt: self
                .system_prompt
                .clone()
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
            max_tool_iterations,
            max_concurrent_tool_calls,
        })
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct LlmEntryJson {
    base_url: String,
    model: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct ContextEntryJson {
    #[serde(default)]
    model_window: Option<usize>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    safety_margin_tokens: Option<usize>,
    #[serde(default)]
    token_budget: Option<usize>,
    #[serde(default)]
    max_turns: Option<usize>,
    #[serde(default)]
    compress_at_ratio: Option<f64>,
    #[serde(default)]
    compress_at_tokens: Option<usize>,
    #[serde(default)]
    summary_target_ratio: Option<f64>,
    #[serde(default)]
    summary_max_tokens: Option<usize>,
    #[serde(default)]
    tokenizer: Option<String>,
}

impl ContextEntryJson {
    fn into_config(self, app: &str) -> Result<ContextConfig, AppsError> {
        let invalid = |message: String| AppsError::Invalid {
            app: app.to_string(),
            message,
        };
        let tokenizer = match self.tokenizer.as_deref() {
            None => TokenizerKind::default(),
            Some(name) => TokenizerKind::from_name(name).ok_or_else(|| {
                invalid(format!(
                    "context.tokenizer must be one of cl100k_base, o200k_base, \
                     p50k_base, r50k_base (got '{name}')"
                ))
            })?,
        };
        let cfg = ContextConfig {
            model_window: self.model_window.unwrap_or(DEFAULT_MODEL_WINDOW),
            max_output_tokens: self.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
            safety_margin_tokens: self
                .safety_margin_tokens
                .unwrap_or(DEFAULT_SAFETY_MARGIN_TOKENS),
            token_budget: self.token_budget,
            max_turns: self.max_turns.unwrap_or(DEFAULT_MAX_TURNS),
            compress_at_ratio: self.compress_at_ratio.unwrap_or(DEFAULT_COMPRESS_AT_RATIO),
            compress_at_tokens: self.compress_at_tokens,
            summary_target_ratio: self
                .summary_target_ratio
                .unwrap_or(DEFAULT_SUMMARY_TARGET_RATIO),
            summary_max_tokens: self
                .summary_max_tokens
                .unwrap_or(DEFAULT_SUMMARY_MAX_TOKENS),
            tokenizer,
        };

        if cfg.model_window == 0 {
            return Err(invalid("context.modelWindow must be greater than 0".into()));
        }
        if cfg.max_output_tokens == 0 {
            return Err(invalid(
                "context.maxOutputTokens must be greater than 0".into(),
            ));
        }
        let reserved = cfg
            .max_output_tokens
            .checked_add(cfg.safety_margin_tokens)
            .ok_or_else(|| invalid("context output/safety reservation overflows".into()))?;
        if reserved >= cfg.model_window {
            return Err(invalid(format!(
                "context.modelWindow ({}) must exceed maxOutputTokens + safetyMarginTokens ({reserved})",
                cfg.model_window
            )));
        }
        if cfg.max_turns == 0 {
            return Err(invalid("context.maxTurns must be greater than 0".into()));
        }
        if cfg.token_budget == Some(0) {
            return Err(invalid("context.tokenBudget must be greater than 0".into()));
        }
        if !valid_ratio(cfg.compress_at_ratio) {
            return Err(invalid("context.compressAtRatio must be in (0, 1]".into()));
        }
        if cfg.compress_at_tokens == Some(0) {
            return Err(invalid(
                "context.compressAtTokens must be greater than 0".into(),
            ));
        }
        if !valid_ratio(cfg.summary_target_ratio) {
            return Err(invalid(
                "context.summaryTargetRatio must be in (0, 1]".into(),
            ));
        }
        if cfg.summary_max_tokens == 0 {
            return Err(invalid(
                "context.summaryMaxTokens must be greater than 0".into(),
            ));
        }
        if cfg.summary_max_tokens >= cfg.model_window.saturating_sub(reserved) {
            return Err(invalid(
                "context.summaryMaxTokens leaves no room in the model window".into(),
            ));
        }
        Ok(cfg)
    }
}

fn valid_ratio(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 1.0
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
    use crate::store::{AppRow, SqliteStore};
    use serde_json::{Value, json};

    fn entry_json(id: &str, api_key: &str) -> Value {
        json!({
            "id": id,
            "apiKey": api_key,
            "llm": { "baseUrl": "http://127.0.0.1:9/v1", "model": "m" },
        })
    }

    async fn insert(store: &dyn Store, entry: &Value) -> Result<(), crate::store::StoreError> {
        store
            .insert_app(AppRow {
                id: entry["id"].as_str().unwrap_or("").to_string(),
                api_key: entry["apiKey"].as_str().unwrap_or("").to_string(),
                config: entry.to_string(),
            })
            .await
    }

    async fn load_from(entries: Vec<Value>) -> Result<AppsRegistry, AppsError> {
        let store = SqliteStore::memory();
        for entry in &entries {
            insert(store.as_ref(), entry).await.expect("insert app");
        }
        AppsRegistry::load_store(store.as_ref()).await
    }

    #[tokio::test]
    async fn valid_apps_load_and_find_by_api_key() {
        let registry = load_from(vec![
            entry_json("acme", "secret-a"),
            entry_json("beta", "secret-b"),
        ])
        .await
        .expect("valid apps");
        assert_eq!(registry.apps.len(), 2);
        assert_eq!(registry.apps[0].id, "acme");
        assert_eq!(registry.find_by_api_key("secret-a").unwrap().id, "acme");
        assert_eq!(registry.find_by_api_key("secret-b").unwrap().id, "beta");
        assert!(registry.find_by_api_key("secret-c").is_none());

        let acme = registry.find_by_api_key("secret-a").unwrap();
        assert_eq!(acme.config.llm_timeout, Duration::from_secs(120));
        assert_eq!(acme.config.tool_timeout, Duration::from_secs(120));
        assert_eq!(acme.config.max_tool_iterations, DEFAULT_MAX_TOOL_ITERATIONS);
        assert_eq!(
            acme.config.max_concurrent_tool_calls,
            crate::config::DEFAULT_MAX_CONCURRENT_TOOL_CALLS
        );
        assert_eq!(acme.config.context.token_budget, None);
        assert_eq!(acme.config.context.model_window, DEFAULT_MODEL_WINDOW);
        assert_eq!(acme.config.context.tokenizer, TokenizerKind::Cl100kBase);
        assert_eq!(acme.config.system_prompt, DEFAULT_SYSTEM_PROMPT);
    }

    #[tokio::test]
    async fn overrides_are_honored() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxToolIterations"] = json!(3);
        entry["maxConcurrentToolCalls"] = json!(2);
        entry["toolTimeoutSecs"] = json!(45);
        entry["context"] = json!({
            "modelWindow": 131_072,
            "maxOutputTokens": 8_192,
            "safetyMarginTokens": 1_024,
            "tokenBudget": 100_000,
            "maxTurns": 2,
            "compressAtRatio": 0.9,
            "compressAtTokens": 90_000,
            "summaryTargetRatio": 0.7,
            "summaryMaxTokens": 2_048,
            "tokenizer": "o200k_base"
        });
        entry["systemPrompt"] = json!("custom");
        let registry = load_from(vec![entry]).await.expect("valid app");
        let acme = &registry.apps[0];
        assert_eq!(acme.config.max_tool_iterations, 3);
        assert_eq!(acme.config.max_concurrent_tool_calls, 2);
        assert_eq!(acme.config.tool_timeout, Duration::from_secs(45));
        let ctx = &acme.config.context;
        assert_eq!(ctx.model_window, 131_072);
        assert_eq!(ctx.max_output_tokens, 8_192);
        assert_eq!(ctx.safety_margin_tokens, 1_024);
        assert_eq!(ctx.token_budget, Some(100_000));
        assert_eq!(ctx.max_turns, 2);
        assert_eq!(ctx.compress_at_ratio, 0.9);
        assert_eq!(ctx.compress_at_tokens, Some(90_000));
        assert_eq!(ctx.summary_target_ratio, 0.7);
        assert_eq!(ctx.summary_max_tokens, 2_048);
        assert_eq!(ctx.tokenizer, TokenizerKind::O200kBase);
        assert_eq!(acme.config.system_prompt, "custom");
    }

    fn context_entry(context: Value) -> Value {
        let mut entry = entry_json("acme", "secret-a");
        entry["context"] = context;
        entry
    }

    #[tokio::test]
    async fn invalid_context_policies_are_rejected() {
        let cases = [
            json!({ "modelWindow": 0 }),
            json!({ "maxOutputTokens": 0 }),
            json!({ "modelWindow": 1_000, "maxOutputTokens": 900, "safetyMarginTokens": 100 }),
            json!({ "maxTurns": 0 }),
            json!({ "tokenBudget": 0 }),
            json!({ "compressAtRatio": 0.0 }),
            json!({ "compressAtRatio": 1.5 }),
            json!({ "compressAtTokens": 0 }),
            json!({ "summaryTargetRatio": 0.0 }),
            json!({ "summaryMaxTokens": 0 }),
            json!({ "tokenizer": "nope" }),
        ];
        for context in cases {
            let err = load_from(vec![context_entry(context.clone())])
                .await
                .unwrap_err();
            assert!(
                matches!(err, AppsError::Invalid { .. }),
                "{context} should be rejected, got {err}"
            );
        }
    }

    #[tokio::test]
    async fn zero_tool_iterations_is_rejected() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxToolIterations"] = json!(0);
        assert!(matches!(
            load_from(vec![entry]).await.unwrap_err(),
            AppsError::Invalid { .. }
        ));
    }

    #[tokio::test]
    async fn zero_max_concurrent_tool_calls_is_rejected() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxConcurrentToolCalls"] = json!(0);
        assert!(matches!(
            load_from(vec![entry]).await.unwrap_err(),
            AppsError::Invalid { .. }
        ));
    }

    #[tokio::test]
    async fn empty_app_table_is_rejected() {
        assert!(matches!(
            load_from(vec![]).await.unwrap_err(),
            AppsError::Empty
        ));
    }

    #[tokio::test]
    async fn duplicate_id_and_api_key_are_rejected_by_storage() {
        let store = SqliteStore::memory();
        insert(store.as_ref(), &entry_json("acme", "a"))
            .await
            .unwrap();
        assert!(
            insert(store.as_ref(), &entry_json("acme", "b"))
                .await
                .is_err()
        );
        assert!(
            insert(store.as_ref(), &entry_json("beta", "a"))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn empty_or_missing_api_key_is_rejected() {
        assert!(matches!(
            load_from(vec![entry_json("a", "")]).await.unwrap_err(),
            AppsError::BadApiKey { .. }
        ));
        let mut entry = entry_json("a", "x");
        entry.as_object_mut().unwrap().remove("apiKey");
        assert!(matches!(
            load_from(vec![entry]).await.unwrap_err(),
            AppsError::BadApiKey { .. }
        ));
    }

    #[tokio::test]
    async fn malformed_and_unknown_fields_are_parse_errors() {
        let store = SqliteStore::memory();
        store
            .insert_app(AppRow {
                id: "broken".into(),
                api_key: "t".into(),
                config: "id: [unclosed".into(),
            })
            .await
            .unwrap();
        assert!(matches!(
            AppsRegistry::load_store(store.as_ref()).await.unwrap_err(),
            AppsError::Parse { .. }
        ));

        let mut entry = entry_json("a", "x");
        entry["typo"] = json!(1);
        let parsed: Result<AppEntryJson, _> = serde_json::from_str(&entry.to_string());
        assert!(parsed.is_err(), "unknown field must be rejected");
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
