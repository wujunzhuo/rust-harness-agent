//! Pluggable command execution backends.
//!
//! The prototype ships with a local subprocess implementation. Production
//! deployments can inject a sandbox or remote execution service by implementing
//! [`ExecutionBackend`]. Implementations own their workspace lifecycle; the
//! default backend creates one temporary directory per call. Implementations
//! should react to cancellation; the default stops its local subprocess group
//! on cancel and timeout.

use std::process::Stdio;
use std::time::Duration;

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

#[cfg(unix)]
struct ProcessGroup(Option<u32>);

#[cfg(unix)]
impl ProcessGroup {
    fn kill(&mut self) {
        if let Some(pid) = self.0.take() {
            // SAFETY: bash was started as leader of its own process group.
            unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGKILL) };
        }
    }
}

#[cfg(unix)]
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        self.kill();
    }
}

#[async_trait]
impl ExecutionBackend for SubprocessBackend {
    async fn execute(
        &self,
        command: &str,
        cancellation: &CancellationToken,
    ) -> Result<ExecutionOutput, String> {
        if cancellation.is_cancelled() {
            return Err("execution cancelled".into());
        }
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
        #[cfg(unix)]
        let mut group = ProcessGroup(child.id());
        let mut stdout = child.stdout.take().ok_or("bash stdout was not piped")?;
        let mut stderr = child.stderr.take().ok_or("bash stderr was not piped")?;
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();

        let outcome = tokio::select! {
            biased;
            _ = cancellation.cancelled() => None,
            result = async {
                tokio::try_join!(
                    async {
                        let status = child.wait().await
                            .map_err(|e| format!("failed to wait for bash: {e}"))?;
                        // Background work in this group must not outlive bash,
                        // even if it has already closed its output pipes.
                        #[cfg(unix)]
                        group.kill();
                        Ok(status)
                    },
                    async {
                        stdout.read_to_end(&mut stdout_bytes).await
                            .map_err(|e| format!("failed to read bash stdout: {e}"))
                    },
                    async {
                        stderr.read_to_end(&mut stderr_bytes).await
                            .map_err(|e| format!("failed to read bash stderr: {e}"))
                    },
                )
            } => Some(result),
        };
        let status = match outcome {
            Some(Ok((status, _, _))) => status,
            failed => {
                #[cfg(unix)]
                group.kill();
                let _ = child.start_kill();
                drop((stdout, stderr));
                // Reap the shell when possible without stalling the turn if
                // the OS cannot finish terminating it promptly.
                let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                return Err(match failed {
                    Some(Err(err)) => err,
                    _ => "execution cancelled".into(),
                });
            }
        };

        Ok(ExecutionOutput {
            exit_code: status.code(),
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[cfg(unix)]
    #[tokio::test]
    async fn subprocess_backend_stops_background_work_when_bash_exits() {
        let output = tokio::time::timeout(
            Duration::from_secs(2),
            SubprocessBackend.execute(
                "sleep 30 & echo foreground; echo diagnostic >&2; exit 7",
                &CancellationToken::new(),
            ),
        )
        .await
        .expect("background process must not keep the output pipes open")
        .unwrap();
        assert_eq!(output.exit_code, Some(7));
        assert_eq!(output.stdout, "foreground\n");
        assert_eq!(output.stderr, "diagnostic\n");
    }
}
