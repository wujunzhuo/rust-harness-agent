//! Pluggable command execution backends.
//!
//! The local subprocess implementation is the default. Another backend can be
//! supplied by implementing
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

use crate::error::ExecutionError;

/// Max bytes retained from each captured stream. Producers that write more
/// are stopped early so one command cannot exhaust the shared process's memory;
/// callers still trim the text before sending it to the model.
const MAX_CAPTURE_BYTES: u64 = 256 * 1024;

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
    ) -> Result<ExecutionOutput, ExecutionError>;
}

/// Default backend: runs `bash -c` as a local subprocess.
///
/// This is deliberately not a security sandbox. Replace it with a container,
/// VM, or remote execution backend before running untrusted code.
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
    ) -> Result<ExecutionOutput, ExecutionError> {
        if cancellation.is_cancelled() {
            return Err(ExecutionError::Cancelled);
        }
        // One fresh workspace per call, removed on return (including cancel).
        let workdir =
            tempfile::tempdir().map_err(|err| ExecutionError::Workdir(err.to_string()))?;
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
            .map_err(|e| ExecutionError::Spawn(e.to_string()))?;
        #[cfg(unix)]
        let mut group = ProcessGroup(child.id());
        let mut stdout = child.stdout.take().ok_or(ExecutionError::MissingStdout)?;
        let mut stderr = child.stderr.take().ok_or(ExecutionError::MissingStderr)?;
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();
        // Take at most the cap: a huge producer must not grow these buffers
        // without bound before the tool's character truncation ever runs.
        let mut stdout_take = (&mut stdout).take(MAX_CAPTURE_BYTES);
        let mut stderr_take = (&mut stderr).take(MAX_CAPTURE_BYTES);
        let mut stdout_read = Box::pin(stdout_take.read_to_end(&mut stdout_bytes));
        let mut stderr_read = Box::pin(stderr_take.read_to_end(&mut stderr_bytes));

        let outcome = tokio::select! {
            biased;
            _ = cancellation.cancelled() => None,
            result = async {
                let mut stdout_done = false;
                let mut stderr_done = false;
                let mut capped = false;
                let mut killed_for_cap = false;
                let status = loop {
                    tokio::select! {
                        result = &mut stdout_read, if !stdout_done => {
                            stdout_done = true;
                            match result {
                                Ok(bytes) => capped |= bytes as u64 >= MAX_CAPTURE_BYTES,
                                Err(err) => {
                                    return Some(Err(ExecutionError::ReadStdout(err.to_string())));
                                }
                            }
                        }
                        result = &mut stderr_read, if !stderr_done => {
                            stderr_done = true;
                            match result {
                                Ok(bytes) => capped |= bytes as u64 >= MAX_CAPTURE_BYTES,
                                Err(err) => {
                                    return Some(Err(ExecutionError::ReadStderr(err.to_string())));
                                }
                            }
                        }
                        status = child.wait() => {
                            match status {
                                Ok(status) => break status,
                                Err(err) => {
                                    return Some(Err(ExecutionError::Wait(err.to_string())));
                                }
                            }
                        }
                    }
                    if capped && !killed_for_cap {
                        // A pipe left full would block the writer forever, so
                        // stop the group once either stream reaches its cap.
                        killed_for_cap = true;
                        #[cfg(unix)]
                        group.kill();
                        let _ = child.start_kill();
                    }
                };
                // Background work in this group must not outlive bash, even if
                // it has already closed its output pipes. Killing the group
                // also unblocks the reads below.
                #[cfg(unix)]
                group.kill();
                if !stdout_done && let Err(err) = (&mut stdout_read).await {
                    return Some(Err(ExecutionError::ReadStdout(err.to_string())));
                }
                if !stderr_done && let Err(err) = (&mut stderr_read).await {
                    return Some(Err(ExecutionError::ReadStderr(err.to_string())));
                }
                Some(Ok::<_, ExecutionError>(status))
            } => result,
        };
        let status = match outcome {
            Some(Ok(status)) => status,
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
                    _ => ExecutionError::Cancelled,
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
        assert!(result.unwrap_err().to_string().contains("cancelled"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn capture_is_bounded_for_a_verbose_command() {
        let output = tokio::time::timeout(
            Duration::from_secs(5),
            SubprocessBackend.execute("head -c 400000 /dev/zero", &CancellationToken::new()),
        )
        .await
        .expect("capped output must not stall the writer")
        .unwrap();
        assert_eq!(output.stdout.len(), MAX_CAPTURE_BYTES as usize);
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
