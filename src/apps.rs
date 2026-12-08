//! The tenant apps registry, loaded from a JSON file.
//!
//! Architecture: one entry per tenant app (id, shared secret, workdir, LLM
//! endpoint/credentials, context limits, iteration budget, system prompt).
//! The file is re-read on every `authenticate` — the process never caches it,
//! so operator edits apply to the next connection without a restart. Loading
//! validates everything up front (unknown fields, duplicate ids/tokens,
//! missing workdirs) and fails loudly. Secrets are inline in the file
//! (prototype stage); see the README for the wire format.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::config::{AppConfig, DEFAULT_SYSTEM_PROMPT};
use crate::context::ContextConfig;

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

/// The loaded apps file: every app the server will accept.
#[derive(Debug, Clone)]
pub struct AppsRegistry {
    pub apps: Vec<LoadedApp>,
}

impl AppsRegistry {
    /// Read, parse and validate the apps file at `path`.
    ///
    /// Fails loudly on: unreadable file, malformed JSON, unknown fields, an
    /// empty app list, duplicate ids or tokens, missing env references and
    /// workdirs that are not existing directories.
    pub fn load(path: &Path) -> Result<Self, AppsError> {
        let text = std::fs::read_to_string(path)
            .map_err(|source| AppsError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let file: AppsFileJson = serde_json::from_str(&text)
            .map_err(|source| AppsError::Parse {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_json(file, path)
    }

    fn from_json(file: AppsFileJson, path: &Path) -> Result<Self, AppsError> {
        if file.apps.is_empty() {
            return Err(AppsError::Empty {
                path: path.to_path_buf(),
            });
        }
        let mut ids: HashSet<String> = HashSet::new();
        let mut tokens: HashSet<String> = HashSet::new();
        let mut apps = Vec::with_capacity(file.apps.len());
        for entry in file.apps {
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

/// What went wrong loading the apps file.
#[derive(Debug, thiserror::Error)]
pub enum AppsError {
    #[error("cannot read apps file {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("apps file {} is not valid: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("apps file {} must list at least one app", path.display())]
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
#[serde(deny_unknown_fields)]
struct AppsFileJson {
    apps: Vec<AppEntryJson>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct AppEntryJson {
    id: String,
    /// Shared secret presented in `authenticate`'s `_meta.token`.
    token: Option<String>,
    workdir: PathBuf,
    llm: LlmEntryJson,
    #[serde(default)]
    context: ContextEntryJson,
    #[serde(default)]
    max_tool_iterations: Option<usize>,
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
        if !self.workdir.is_dir() {
            return Err(AppsError::Invalid {
                app: self.id.clone(),
                message: format!(
                    "workdir {} does not exist or is not a directory",
                    self.workdir.display()
                ),
            });
        }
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
        Ok(AppConfig {
            workdir: self.workdir.clone(),
            llm_base_url: self.llm.base_url.clone(),
            llm_api_key: api_key,
            llm_model: self.llm.model.clone(),
            llm_timeout: Duration::from_secs(self.llm.timeout_secs.unwrap_or(120)),
            tool_timeout: Duration::from_secs(self.tool_timeout_secs.unwrap_or(120)),
            context: ContextConfig {
                token_budget: self.context.token_budget.unwrap_or(8_000),
                max_turns: self.context.max_turns.unwrap_or(16),
            },
            system_prompt: self
                .system_prompt
                .clone()
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
            max_tool_iterations: self.max_tool_iterations.unwrap_or(8),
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
    token_budget: Option<usize>,
    #[serde(default)]
    max_turns: Option<usize>,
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

    fn workdir() -> PathBuf {
        std::env::temp_dir()
    }

    fn entry_json(id: &str, token: &str) -> Value {
        json!({
            "id": id,
            "token": token,
            "workdir": workdir(),
            "llm": { "baseUrl": "http://127.0.0.1:9/v1", "model": "m" },
        })
    }

    fn load_from(entries: Vec<Value>) -> Result<AppsRegistry, AppsError> {
        let text = json!({ "apps": entries }).to_string();
        let file: AppsFileJson = serde_json::from_str(&text).expect("test JSON");
        AppsRegistry::from_json(file, Path::new("test.json"))
    }

    #[test]
    fn valid_file_loads_and_finds_by_token() {
        let registry = load_from(vec![entry_json("acme", "secret-a"), entry_json("beta", "secret-b")])
            .expect("valid file");
        assert_eq!(registry.apps.len(), 2);
        assert_eq!(registry.find_by_token("secret-a").unwrap().id, "acme");
        assert_eq!(registry.find_by_token("secret-b").unwrap().id, "beta");
        assert!(registry.find_by_token("secret-c").is_none());
        // Defaults filled in.
        let acme = registry.find_by_token("secret-a").unwrap();
        assert_eq!(acme.config.llm_timeout, Duration::from_secs(120));
        assert_eq!(acme.config.tool_timeout, Duration::from_secs(120));
        assert_eq!(acme.config.max_tool_iterations, 8);
        assert_eq!(acme.config.context.token_budget, 8_000);
        assert_eq!(acme.config.system_prompt, DEFAULT_SYSTEM_PROMPT);
    }

    #[test]
    fn overrides_are_honored() {
        let mut entry = entry_json("acme", "secret-a");
        entry["maxToolIterations"] = json!(3);
        entry["toolTimeoutSecs"] = json!(45);
        entry["context"] = json!({ "tokenBudget": 100, "maxTurns": 2 });
        entry["systemPrompt"] = json!("custom");
        let registry = load_from(vec![entry]).expect("valid file");
        let acme = &registry.apps[0];
        assert_eq!(acme.config.max_tool_iterations, 3);
        assert_eq!(acme.config.tool_timeout, Duration::from_secs(45));
        assert_eq!(acme.config.context.token_budget, 100);
        assert_eq!(acme.config.context.max_turns, 2);
        assert_eq!(acme.config.system_prompt, "custom");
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
    fn missing_workdir_is_rejected() {
        let mut entry = entry_json("a", "x");
        entry["workdir"] = json!("/nonexistent/path/for/harness-agent-test");
        let err = load_from(vec![entry]).unwrap_err();
        assert!(matches!(err, AppsError::Invalid { .. }), "{err}");
    }

    #[test]
    fn unknown_fields_and_bad_json_are_parse_errors() {
        // deny_unknown_fields surfaces during serde parsing (the path
        // `load()` takes before validation runs).
        let mut entry = entry_json("a", "x");
        entry["typo"] = json!(1);
        let text = json!({ "apps": [entry] }).to_string();
        let parsed: Result<AppsFileJson, _> = serde_json::from_str(&text);
        assert!(parsed.is_err(), "unknown field must be rejected");

        let broken: Result<AppsFileJson, _> = serde_json::from_str("{not json");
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