//! Command execution backend errors.

/// Failure from an [`crate::execution::ExecutionBackend`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExecutionError {
    /// Execution was cancelled before or during the command.
    #[error("execution cancelled")]
    Cancelled,
    /// The backend could not create a temporary workspace.
    #[error("failed to create workdir: {0}")]
    Workdir(String),
    /// The shell process could not be started.
    #[error("failed to start bash: {0}")]
    Spawn(String),
    /// The child process had no stdout pipe.
    #[error("bash stdout was not piped")]
    MissingStdout,
    /// The child process had no stderr pipe.
    #[error("bash stderr was not piped")]
    MissingStderr,
    /// Reading stdout failed.
    #[error("failed to read bash stdout: {0}")]
    ReadStdout(String),
    /// Reading stderr failed.
    #[error("failed to read bash stderr: {0}")]
    ReadStderr(String),
    /// Waiting for the child process failed.
    #[error("failed to wait for bash: {0}")]
    Wait(String),
}
