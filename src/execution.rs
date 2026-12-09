//! Pluggable command execution backends.
//!
//! The prototype ships with a local subprocess implementation. Production
//! deployments can inject a sandbox or remote execution service by implementing
//! [`ExecutionBackend`]. Implementations own their workspace lifecycle; the
//! default backend creates one temporary directory per call. Implementations
//! should react to cancellation; the default stops its local subprocess group
//! on cancel and timeout.

use std::process::Stdio;

use async_trait::async_trait;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

/// Normalized result of a command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Backend interface for executing a command. Workspace setup is an
/// implementation detail, not part of this interface.
#[async_trait]
pub trait ExecutionBackend: Send + Sync {
    async fn execute(
        &self,
        command: &str,
        cancellation: &CancellationToken,
    ) -> Result<ExecutionOutput, String>;
}

/// Demo backend: runs `bash -c` as a local subprocess.
///
/// This is deliberately not a security sandbox. Replace it with a container,
/// VM, or remote execution backend before serving untrusted tenants.
#[derive(Debug, Default)]
pub struct SubprocessBackend;

#[async_trait]
impl ExecutionBackend for SubprocessBackend {
    async fn execute(
        &self,
        command: &str,
        cancellation: &CancellationToken,
    ) -> Result<ExecutionOutput, String> {
        // One fresh workspace per call, removed on return (including cancel).
        let workdir =
            tempfile::tempdir().map_err(|err| format!("failed to create workdir: {err}"))?;
        let mut command_builder = Command::new("bash");
        command_builder
            .arg("-c")
            .arg(command)
            .current_dir(workdir.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command_builder.process_group(0);
        let mut child = command_builder
            .spawn()
            .map_err(|e| format!("failed to start bash: {e}"))?;
        let process_id = child.id();
        #[cfg(not(unix))]
        let _process_id = process_id;
        let mut stdout = child.stdout.take().ok_or("bash stdout was not piped")?;
        let mut stderr = child.stderr.take().ok_or("bash stderr was not piped")?;
        let stdout_task = tokio::spawn(async move {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).await.map(|_| bytes)
        });
        let stderr_task = tokio::spawn(async move {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes).await.map(|_| bytes)
        });

        let status = tokio::select! {
            result = child.wait() => result.map_err(|e| format!("failed to wait for bash: {e}"))?,
            _ = cancellation.cancelled() => {
                #[cfg(unix)]
                if let Some(pid) = process_id {
                    // SAFETY: signal the process group created for this command.
                    unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
                }
                #[cfg(not(unix))]
                let _ = child.start_kill();
                // Do not release the session turn until the shell has exited.
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                return Err("execution cancelled".into());
            }
        };
        let stdout = stdout_task
            .await
            .map_err(|e| format!("failed to collect bash stdout: {e}"))?
            .map_err(|e| format!("failed to read bash stdout: {e}"))?;
        let stderr = stderr_task
            .await
            .map_err(|e| format!("failed to collect bash stderr: {e}"))?
            .map_err(|e| format!("failed to read bash stderr: {e}"))?;

        Ok(ExecutionOutput {
            exit_code: status.code(),
            stdout: String::from_utf8_lossy(&stdout).into_owned(),
            stderr: String::from_utf8_lossy(&stderr).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn subprocess_backend_creates_a_workspace_per_call() {
        let first = SubprocessBackend
            .execute("pwd -P", &CancellationToken::new())
            .await
            .unwrap();
        let second = SubprocessBackend
            .execute("pwd -P", &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(first.exit_code, Some(0));
        assert_ne!(first.stdout.trim(), second.stdout.trim());
        // The temporary directory is gone once the call has returned.
        assert!(!std::path::Path::new(first.stdout.trim()).exists());
    }

    #[tokio::test]
    async fn subprocess_backend_observes_cancellation() {
        let cancellation = CancellationToken::new();
        let token = cancellation.clone();
        let work =
            tokio::spawn(async move { SubprocessBackend.execute("sleep 30 & wait", &token).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancellation.cancel();
        let result = tokio::time::timeout(Duration::from_secs(2), work)
            .await
            .expect("cancelled subprocess should stop promptly")
            .unwrap();
        assert!(result.unwrap_err().contains("cancelled"));
    }
}
