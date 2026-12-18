//! Process configuration file errors.

use std::path::PathBuf;

/// What went wrong loading the config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `config.yaml` is mandatory now: it holds the persistent JWT secret.
    #[error("missing config file {}: copy config.example.yaml and set jwt_secret", path.display())]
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
