//! Demo server configuration loaded from config.yaml.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use harness_agent::auth::validate_secret;

/// Default path of the server config file (relative to the cwd).
pub const DEFAULT_CONFIG_PATH: &str = "config.yaml";

/// Default lifetime of an issued `access_token`: one week.
pub const DEFAULT_JWT_TTL_SECS: u64 = 604_800;

/// What went wrong loading the config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `config.yaml` is mandatory now: it holds the persistent JWT secret.
    #[error("missing config file {}: copy examples/web-demo/config.example.yaml and set jwt_secret", path.display())]
    Missing { path: PathBuf },
    #[error("invalid JWT signing secret: {0}")]
    WeakSecret(String),
    #[error("cannot read config file {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("config file {} is not valid: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_yaml_ng::Error,
    },
}

/// Demo process configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address the HTTP server binds to.
    pub bind_addr: String,
    /// Configured SQLite session-store path (the in-memory demo does not use it).
    #[allow(dead_code)]
    pub db_path: PathBuf,
    /// Persistent HMAC secret used to sign `access_token` JWTs.
    pub jwt_secret: String,
    /// Default lifetime of an issued `access_token` (the demo issues tokens
    /// with `session_ttl_secs`).
    #[allow(dead_code)]
    pub jwt_ttl: Duration,
    /// Lifetime of demo sessions, their in-memory profiles and issued tokens.
    pub session_ttl_secs: u64,
}

impl ServerConfig {
    /// Default config file path.
    pub const DEFAULT_CONFIG_PATH: &'static str = DEFAULT_CONFIG_PATH;

    /// Load from `path`. The file is mandatory: it holds the persistent JWT
    /// secret. A missing or malformed file is a hard error (fail fast).
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let file: ServerConfigFile = match std::fs::read_to_string(path) {
            Ok(text) => serde_yaml_ng::from_str(&text).map_err(|source| ConfigError::Parse {
                path: path.to_path_buf(),
                source,
            })?,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Err(ConfigError::Missing {
                    path: path.to_path_buf(),
                });
            }
            Err(source) => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };
        validate_secret(&file.jwt_secret)
            .map_err(|err| ConfigError::WeakSecret(err.to_string()))?;
        Ok(Self {
            bind_addr: file.bind_addr,
            db_path: file.db_path,
            jwt_secret: file.jwt_secret,
            jwt_ttl: Duration::from_secs(file.jwt_ttl_secs),
            session_ttl_secs: file.session_ttl_secs,
        })
    }
}

/// Wire format of the config file (snake_case, unknown fields rejected).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
struct ServerConfigFile {
    #[serde(default = "default_bind_addr")]
    bind_addr: String,
    #[serde(default = "default_db_path")]
    db_path: PathBuf,
    /// Persistent signing secret. No default value.
    jwt_secret: String,
    #[serde(default = "default_jwt_ttl_secs")]
    jwt_ttl_secs: u64,
    #[serde(default = "default_session_ttl_secs")]
    session_ttl_secs: u64,
}

impl Default for ServerConfigFile {
    fn default() -> Self {
        Self {
            bind_addr: default_bind_addr(),
            db_path: default_db_path(),
            jwt_secret: String::new(),
            jwt_ttl_secs: default_jwt_ttl_secs(),
            session_ttl_secs: default_session_ttl_secs(),
        }
    }
}

fn default_session_ttl_secs() -> u64 {
    2 * 60 * 60
}

fn default_jwt_ttl_secs() -> u64 {
    DEFAULT_JWT_TTL_SECS
}

fn default_bind_addr() -> String {
    "127.0.0.1:8080".to_string()
}

fn default_db_path() -> PathBuf {
    PathBuf::from("data/sessions.db")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let file = ServerConfigFile::default();
        assert_eq!(file.bind_addr, "127.0.0.1:8080");
        assert_eq!(file.jwt_ttl_secs, DEFAULT_JWT_TTL_SECS);
    }

    #[test]
    fn missing_file_is_a_hard_error() {
        assert!(matches!(
            ServerConfig::load(Path::new("/nonexistent/config.yaml")),
            Err(ConfigError::Missing { .. })
        ));
    }

    #[test]
    fn yaml_config_loads_server_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            r#"
# server
bind_addr: 0.0.0.0:9000
jwt_secret: abcdef0123456789abcdef0123456789
jwt_ttl_secs: 3600
"#,
        )
        .unwrap();
        let cfg = ServerConfig::load(&path).unwrap();
        assert_eq!(cfg.bind_addr, "0.0.0.0:9000");
        assert_eq!(cfg.jwt_secret, "abcdef0123456789abcdef0123456789");
        assert_eq!(cfg.jwt_ttl, Duration::from_secs(3600));
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("config.example.yaml");
        let file: ServerConfigFile = serde_yaml_ng::from_str(text).expect("example config");
        assert_eq!(file.bind_addr, "127.0.0.1:8080");
        assert_eq!(file.jwt_ttl_secs, DEFAULT_JWT_TTL_SECS);
        assert!(!file.jwt_secret.is_empty());
    }

    #[test]
    fn weak_jwt_secret_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "jwt_secret: too-short\n").unwrap();
        assert!(matches!(
            ServerConfig::load(&path),
            Err(ConfigError::WeakSecret(_))
        ));
    }

    #[test]
    fn malformed_yaml_is_a_parse_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "bind_addr: [unclosed").unwrap();
        assert!(matches!(
            ServerConfig::load(&path),
            Err(ConfigError::Parse { .. })
        ));
    }
}
