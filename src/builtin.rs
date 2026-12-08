//! Built-in tools: `bash`, the single general-purpose capability.
//!
//! `bash` runs server-side with **no approval flow** and is intentionally
//! unsandboxed for now: commands run as plain subprocesses of the agent
//! process with the agent's own permissions (see README's security notes).
//! Each session gets its own temporary working directory, which is the cwd
//! for its `bash` commands and is removed when the session ends.
//!
//! Following pi, model-facing presentation is embedded in the result text:
//! `bash` returns labeled `exit_code`/`stdout`/`stderr` sections, and
//! oversized output is truncated with a marker.

use std::process::Stdio;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;

use crate::tools::{AppContext, Tool, ToolResult};

/// Per-stream truncation cap for `bash` stdout/stderr.
const MAX_BASH_OUTPUT_CHARS: usize = 30_000;

/// Extract a required string argument.
fn required_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing or invalid '{key}' argument"))
}

/// Truncate to at most `max_chars` characters, marking the cut.
fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("\n[output truncated]");
    out
}

// ---------------------------------------------------------------------------
// bash
// ---------------------------------------------------------------------------

/// Run a command in a bash subprocess (no sandbox — see module docs).
#[derive(Debug, Default)]
pub struct BashTool;

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn description(&self) -> &str {
        "Run a shell command via bash in the session's working directory. \
         Returns the exit code plus stdout and stderr. Commands run directly \
         on the server without sandboxing."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Bash command line to execute"
                }
            },
            "required": ["command"],
        })
    }

    async fn execute(&self, args: Value, ctx: &AppContext) -> Result<ToolResult, String> {
        let command = required_str(&args, "command")?;

        let child = Command::new("bash")
            .arg("-c")
            .arg(&command)
            .current_dir(&ctx.workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Cancellation and the per-tool timeout work by dropping the
            // executing future; this flag makes that kill the child process.
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("failed to start bash: {e}"))?;

        let output = child
            .wait_with_output()
            .await
            .map_err(|e| format!("failed to wait for bash: {e}"))?;

        let stdout = truncate(
            &String::from_utf8_lossy(&output.stdout),
            MAX_BASH_OUTPUT_CHARS,
        );
        let stderr = truncate(
            &String::from_utf8_lossy(&output.stderr),
            MAX_BASH_OUTPUT_CHARS,
        );

        let mut text = match output.status.code() {
            Some(code) => format!("exit_code: {code}"),
            None => "exit_code: null (terminated by signal)".to_string(),
        };
        if !stdout.trim().is_empty() {
            text.push_str(&format!("\nstdout:\n{stdout}"));
        }
        if !stderr.trim().is_empty() {
            text.push_str(&format!("\nstderr:\n{stderr}"));
        }
        Ok(ToolResult::text(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    /// Temporary working directory, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "harness-agent-test-{tag}-{}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn app(&self) -> AppContext {
            let mut registry = crate::tools::ToolRegistry::new();
            registry.register(Arc::new(BashTool));
            AppContext::new(self.0.clone(), Arc::new(registry))
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn app() -> (TempDir, AppContext) {
        let dir = TempDir::new("tool");
        let app = dir.app();
        (dir, app)
    }

    // -- bash ---------------------------------------------------------------

    #[tokio::test]
    async fn bash_reports_exit_code_and_streams() {
        let (_dir, ctx) = app();
        let tool = ctx.tools.get("bash").unwrap();

        let out = tool
            .execute(json!({ "command": "echo hello" }), &ctx)
            .await
            .unwrap();
        assert!(out.text.starts_with("exit_code: 0"), "{}", out.text);
        assert!(out.text.contains("stdout:\nhello"), "{}", out.text);

        let out = tool
            .execute(json!({ "command": "echo oops >&2; exit 3" }), &ctx)
            .await
            .unwrap();
        assert!(out.text.starts_with("exit_code: 3"), "{}", out.text);
        assert!(out.text.contains("stderr:\noops"), "{}", out.text);
    }

    #[tokio::test]
    async fn bash_runs_in_workdir_and_requires_command() {
        let (dir, ctx) = app();
        let tool = ctx.tools.get("bash").unwrap();
        let out = tool
            .execute(json!({ "command": "pwd -P" }), &ctx)
            .await
            .unwrap();
        let reported = PathBuf::from(out.text.lines().last().unwrap().trim());
        assert_eq!(reported, dir.0.canonicalize().unwrap());

        assert!(tool.execute(json!({}), &ctx).await.unwrap_err().contains("command"));
    }

    // -- registry -----------------------------------------------------------

    #[test]
    fn builtins_is_bash_only() {
        let registry = crate::tools::ToolRegistry::with_builtins();
        let names: Vec<String> = registry
            .openai_specs()
            .iter()
            .map(|spec| spec["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["bash"]);
        assert!(registry.get("bash").is_some());
    }
}