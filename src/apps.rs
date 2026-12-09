//! The tenant apps registry, loaded from a directory of YAML files.
//!
//! One file per app (id, shared secret, LLM endpoint/credentials, context
//! limits, iteration budget, system prompt). The directory is re-read on
//! every `authenticate` — nothing is cached, so edits apply to the next
//! connection without a restart. Loading validates everything up front
//! (unknown fields, duplicate ids/tokens, empty tokens) and fails loudly.
//! Secrets are inline in the files; see `apps/example.yaml` for the format.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::config::{AppConfig, DEFAULT_MAX_TOOL_ITERATIONS, DEFAULT_SYSTEM_PROMPT};
use crate::context::{
    ContextConfig, DEFAULT_COMPRESS_AT_RATIO, DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MAX_TURNS,
    DEFAULT_MODEL_WINDOW, DEFAULT_SAFETY_MARGIN_TOKENS, DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_TARGET_RATIO, DEFAULT_TOOL_EXTERNALIZE_TOKENS, DEFAULT_TOOL_PREVIEW_TOKENS,
};
use crate::tokens::TokenizerKind;

/// A validated app, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedApp {
    /// Tenant identifier (unique, stable; namespaces its sessions).
    pub id: String,
    /// Shared secret presented in `authenticate`'s `_meta.token`.
    pub token: String,
    /// Runtime configuration for this app.
    pub config: AppConfig,
}

/// The loaded apps registry: every app the server will accept.
#[derive(Debug, Clone)]
pub struct AppsRegistry {
    pub apps: Vec<LoadedApp>,
}

impl AppsRegistry {
    /// Read every `*.yaml` / `*.yml` file in `dir` as one app and validate
    /// them together.
    ///
    /// Example/template files (hidden, `_`-prefixed, or `*.example.yaml`) are
    /// skipped. Fails loudly on: unreadable directory or file, malformed YAML,
    /// unknown fields, an empty directory, duplicate ids or tokens, and empty
    /// or missing tokens.
    pub fn load_dir(dir: &Path) -> Result<Self, AppsError> {
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(|source| AppsError::Io {
            path: dir.to_path_buf(),
            source,
        })? {
            let path = entry
                .map_err(|source| AppsError::Io {
                    path: dir.to_path_buf(),
                    source,
                })?
                .path();
            if !path.is_file() {
                continue;
            }
            // Example/template files live alongside real apps but are not
            // apps themselves.
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if name.starts_with('.')
                || name.starts_with('_')
                || name.contains(".example.")
                || name == "example.yaml"
                || name == "example.yml"
            {
                continue;
            }
            let is_yaml = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext == "yaml" || ext == "yml");
            if is_yaml {
                paths.push(path);
            }
        }
        paths.sort();

        let mut entries = Vec::with_capacity(paths.len());
        for path in paths {
            let text = std::fs::read_to_string(&path).map_err(|source| AppsError::Io {
                path: path.clone(),
                source,
            })?;
            let entry: AppEntryJson =
                serde_yaml_ng::from_str(&text).map_err(|source| AppsError::Parse {
                    path: path.clone(),
                    source,
                })?;
            entries.push(entry);
        }
        Self::from_entries(entries, dir)
    }

    fn from_entries(entries: Vec<AppEntryJson>, dir: &Path) -> Result<Self, AppsError> {
        if entries.is_empty() {
            return Err(AppsError::Empty {
                path: dir.to_path_buf(),
            });
        }
        let mut ids: HashSet<String> = HashSet::new();
        let mut tokens: HashSet<String> = HashSet::new();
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
            let token = entry.resolve_token()?;
            if !tokens.insert(token.clone()) {
                return Err(AppsError::BadToken { app });
            }
            let config = entry.into_config()?;
            apps.push(LoadedApp {
                id: app,
                token,
                config,
            });
        }
        Ok(Self { apps })
    }

    /// The app whose token matches `presented`.
    pub fn find_by_token(&self, presented: &str) -> Option<&LoadedApp> {
        self.apps
            .iter()
            .find(|app| token_equals(&app.token, presented))
    }
}

/// What went wrong loading the apps directory.
#[derive(Debug, thiserror::Error)]
pub enum AppsError {
    #[error("cannot read apps directory or file {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("app file {} is not valid: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_yaml_ng::Error,
    },
    #[error("apps directory {} does not contain any app files", path.display())]
    Empty { path: PathBuf },
    #[error("duplicate app id '{0}'")]
    DuplicateId(String),
    #[error("app '{app}': token must be present, non-empty and unique")]
    BadToken { app: String },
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
    /// Shared secret presented in `authenticate`'s `_meta.token`.
    token: Option<String>,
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
    /// The app token: must be present and non-empty.
    fn resolve_token(&self) -> Result<String, AppsError> {
        match self.token.clone().filter(|t| !t.is_empty()) {
            Some(token) => Ok(token),
            None => Err(AppsError::BadToken {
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
    tool_preview_tokens: Option<usize>,
    #[serde(default)]
    tool_externalize_tokens: Option<usize>,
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
            tool_preview_tokens: self
                .tool_preview_tokens
                .unwrap_or(DEFAULT_TOOL_PREVIEW_TOKENS),
            tool_externalize_tokens: self
                .tool_externalize_tokens
                .unwrap_or(DEFAULT_TOOL_EXTERNALIZE_TOKENS),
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
        if cfg.tool_preview_tokens == 0 || cfg.tool_externalize_tokens == 0 {
            return Err(invalid(
                "context.toolPreviewTokens and toolExternalizeTokens must be greater than 0".into(),
            ));
        }
        if cfg.tool_preview_tokens >= cfg.tool_externalize_tokens {
            return Err(invalid(
                "context.toolPreviewTokens must be smaller than context.toolExternalizeTokens"
                    .into(),
            ));
        }
        Ok(cfg)
    }
}

fn valid_ratio(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 1.0
}

// ---------------------------------------------------------------------------
// Token comparison
// ---------------------------------------------------------------------------

/// Constant-time token comparison: the byte loop is branch-free so token
/// content does not influence timing. (A length mismatch returns early —
/// leaking only the length, which is acceptable for shared secrets.)
fn token_equals(expected: &str, presented: &str) -> bool {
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
    use serde_json::{Value, json};

    fn entry_json(id: &str, token: &str) -> Value {
        json!({
            "id": id,
            "token": token,
            "llm": { "baseUrl": "http://127.0.0.1:9/v1", "model": "m" },
        })
    }

    fn load_from(entries: Vec<Value>) -> Result<AppsRegistry, AppsError> {
        let dir = tempfile::tempdir().unwrap();
        for (index, entry) in entries.iter().enumerate() {
            std::fs::write(
                dir.path().join(format!("app{index}.yaml")),
                entry.to_string(), // JSON is valid YAML
            )
            .unwrap();
        }
        AppsRegistry::load_dir(dir.path())
    }

    #[test]
    fn example_app_file_validates() {
        let text = include_str!("../apps/example.yaml");
        let entry: AppEntryJson = serde_yaml_ng::from_str(text).expect("example app file");
        let registry = AppsRegistry::from_entries(vec![entry], Path::new("apps/example.yaml"))
            .expect("valid app");
        assert_eq!(registry.apps.len(), 1);
        assert_eq!(registry.apps[0].id, "local");
    }

    #[test]
    fn yaml_file_with_comments_loads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("local.yaml"),
            r#"
id: local       # unique app id
token: secret
llm:
  baseUrl: http://127.0.0.1:9/v1
  model: m
"#,
        )
        .unwrap();
        let registry = AppsRegistry::load_dir(dir.path()).unwrap();
        assert_eq!(registry.apps.len(), 1);
        assert_eq!(registry.apps[0].id, "local");
    }

    #[test]
    fn example_files_are_not_loaded_as_apps() {
        let dir = tempfile::tempdir().unwrap();
        let example = include_str!("../apps/example.yaml");
        for name in [
            "example.yaml",
            "copy.example.yaml",
            "_template.yaml",
            ".hidden.yaml",
        ] {
            std::fs::write(dir.path().join(name), example).unwrap();
        }
        let err = AppsRegistry::load_dir(dir.path()).unwrap_err();
        assert!(matches!(err, AppsError::Empty { .. }), "{err}");
    }

    #[test]
    fn valid_file_loads_and_finds_by_token() {
        let registry = load_from(vec![
            entry_json("acme", "secret-a"),
            entry_json("beta", "secret-b"),
        ])
        .expect("valid file");
        assert_eq!(registry.apps.len(), 2);
        assert_eq!(registry.find_by_token("secret-a").unwrap().id, "acme");
        assert_eq!(registry.find_by_token("secret-b").unwrap().id, "beta");
        assert!(registry.find_by_token("secret-c").is_none());
        // Defaults filled in.
        let acme = registry.find_by_token("secret-a").unwrap();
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

    #[test]
    fn overrides_are_honored() {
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
            "toolPreviewTokens": 512,
            "toolExternalizeTokens": 1_024,
            "tokenizer": "o200k_base"
        });
        entry["systemPrompt"] = json!("custom");
        let registry = load_from(vec![entry]).expect("valid file");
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
        assert_eq!(ctx.tool_preview_tokens, 512);
        assert_eq!(ctx.tool_externalize_tokens, 1_024);
        assert_eq!(ctx.tokenizer, TokenizerKind::O200kBase);
        assert_eq!(acme.config.system_prompt, "custom");
    }

    fn context_entry(context: Value) -> Value {
        let mut entry = entry_json("acme", "secret-a");
        entry["context"] = context;
        entry
    }

    #[test]
    fn invalid_context_policies_are_rejected() {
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
            json!({ "toolPreviewTokens": 0 }),
            json!({ "toolPreviewTokens": 2_000, "toolExternalizeTokens": 2_000 }),
            json!({ "tokenizer": "nope" }),
        ];
        for context in cases {
            let err = load_from(vec![context_entry(context.clone())]).unwrap_err();
            assert!(
                matches!(err, AppsError::Invalid { .. }),
                "{context} should be rejected, got {err}"
            );
        }
    }

    #[test]
    fn zero_tool_iterations_is_rejected() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxToolIterations"] = json!(0);
        let err = load_from(vec![entry]).unwrap_err();
        assert!(matches!(err, AppsError::Invalid { .. }), "{err}");
    }

    #[test]
    fn zero_max_concurrent_tool_calls_is_rejected() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxConcurrentToolCalls"] = json!(0);
        let err = load_from(vec![entry]).unwrap_err();
        assert!(matches!(err, AppsError::Invalid { .. }), "{err}");
    }

    #[test]
    fn empty_app_list_is_rejected() {
        let err = load_from(vec![]).unwrap_err();
        assert!(matches!(err, AppsError::Empty { .. }), "{err}");
    }

    #[test]
    fn duplicate_id_is_rejected() {
        let err = load_from(vec![entry_json("acme", "a"), entry_json("acme", "b")]).unwrap_err();
        assert!(
            matches!(err, AppsError::DuplicateId(ref id) if id == "acme"),
            "{err}"
        );
    }

    #[test]
    fn duplicate_or_empty_token_is_rejected() {
        let err = load_from(vec![entry_json("a", "same"), entry_json("b", "same")]).unwrap_err();
        assert!(matches!(err, AppsError::BadToken { .. }), "{err}");

        let err = load_from(vec![entry_json("a", "")]).unwrap_err();
        assert!(matches!(err, AppsError::BadToken { .. }), "{err}");
    }

    #[test]
    fn missing_token_is_rejected() {
        let mut entry = entry_json("a", "x");
        entry.as_object_mut().unwrap().remove("token");
        let err = load_from(vec![entry]).unwrap_err();
        assert!(matches!(err, AppsError::BadToken { .. }), "{err}");
    }

    #[test]
    fn unknown_fields_and_bad_yaml_are_parse_errors() {
        // deny_unknown_fields surfaces during serde parsing.
        let mut entry = entry_json("a", "x");
        entry["typo"] = json!(1);
        let parsed: Result<AppEntryJson, _> = serde_yaml_ng::from_str(&entry.to_string());
        assert!(parsed.is_err(), "unknown field must be rejected");

        let broken: Result<AppEntryJson, _> = serde_yaml_ng::from_str("id: [unclosed");
        assert!(broken.is_err());
    }

    #[test]
    fn token_comparison_is_exact() {
        assert!(token_equals("secret", "secret"));
        assert!(!token_equals("secret", "Secret"));
        assert!(!token_equals("secret", "secreT"));
        assert!(!token_equals("secret", "secrett"));
        assert!(!token_equals("secret", "secre"));
        assert!(!token_equals("", "x"));
        assert!(token_equals("", ""));
    }
}
