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

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::tools::{AppContext, Tool, ToolResult};

/// Per-stream cap for `bash` stdout/stderr. Large results are externalized
/// by the context layer and read back through `tool_result_get`.
const MAX_BASH_OUTPUT_CHARS: usize = 200_000;

/// Default and maximum slice sizes for `tool_result_get`.
const DEFAULT_TOOL_RESULT_SLICE_CHARS: usize = 8_000;
const MAX_TOOL_RESULT_SLICE_CHARS: usize = 16_000;

/// Optional non-negative integer argument.
fn optional_usize(args: &Value, key: &str) -> Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| format!("'{key}' must be a non-negative integer")),
    }
}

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

    async fn execute(
        &self,
        args: Value,
        ctx: &AppContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, String> {
        let command = required_str(&args, "command")?;
        let output = ctx
            .execution
            .execute(&command, &ctx.workdir, cancellation)
            .await?;

        let stdout = truncate(&output.stdout, MAX_BASH_OUTPUT_CHARS);
        let stderr = truncate(&output.stderr, MAX_BASH_OUTPUT_CHARS);

        let mut text = match output.exit_code {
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

// ---------------------------------------------------------------------------
// tool_result_get
// ---------------------------------------------------------------------------

/// Read back a tool result that the context layer externalized.
///
/// Large tool outputs are stored under the session workdir and only a preview
/// is injected into the model context. This tool pages through the full text
/// by `ref`, so no data is lost without consuming the whole context.
#[derive(Debug, Default)]
pub struct ToolResultGetTool;

#[async_trait]
impl Tool for ToolResultGetTool {
    fn name(&self) -> &str {
        "tool_result_get"
    }

    fn description(&self) -> &str {
        "Read the full output of an earlier tool call that was elided from \
         context. Use the ref shown in the tool result preview. Results are \
         returned in character slices; use next_offset to page."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "Reference id from the elided tool result"
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Character offset to start at (default 0)"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TOOL_RESULT_SLICE_CHARS,
                    "description": "Maximum characters to return (default 8000)"
                }
            },
            "required": ["ref"],
        })
    }

    async fn execute(
        &self,
        args: Value,
        ctx: &AppContext,
        _cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, String> {
        let reference = required_str(&args, "ref")?;
        let offset = optional_usize(&args, "offset")?.unwrap_or(0);
        let limit = optional_usize(&args, "limit")?
            .unwrap_or(DEFAULT_TOOL_RESULT_SLICE_CHARS)
            .min(MAX_TOOL_RESULT_SLICE_CHARS);
        let slice = crate::artifacts::load_slice(&ctx.workdir, &reference, offset, limit).await?;

        let mut text = format!(
            "ref: {reference}\ntotal_chars: {}\noffset: {}\nreturned_chars: {}\n",
            slice.total_chars,
            slice.offset,
            slice.text.chars().count()
        );
        match slice.next_offset {
            Some(next) => text.push_str(&format!("next_offset: {next}\n")),
            None => text.push_str("next_offset: none (end of result)\n"),
        }
        text.push_str("\ncontent:\n");
        text.push_str(&slice.text);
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
                uuid::Uuid::now_v7().simple()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn app(&self) -> AppContext {
            let mut registry = crate::tools::ToolRegistry::new();
            registry.register(Arc::new(BashTool));
            registry.register(Arc::new(ToolResultGetTool));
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
            .execute(
                json!({ "command": "echo hello" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(out.text.starts_with("exit_code: 0"), "{}", out.text);
        assert!(out.text.contains("stdout:\nhello"), "{}", out.text);

        let out = tool
            .execute(
                json!({ "command": "echo oops >&2; exit 3" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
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
            .execute(
                json!({ "command": "pwd -P" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let reported = PathBuf::from(out.text.lines().last().unwrap().trim());
        assert_eq!(reported, dir.0.canonicalize().unwrap());

        assert!(
            tool.execute(json!({}), &ctx, &tokio_util::sync::CancellationToken::new(),)
                .await
                .unwrap_err()
                .contains("command")
        );
    }

    // -- registry -----------------------------------------------------------

    #[test]
    fn builtins_are_bash_and_tool_result_get() {
        let registry = crate::tools::ToolRegistry::with_builtins();
        let names: Vec<String> = registry
            .openai_specs()
            .iter()
            .map(|spec| spec["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["bash", "tool_result_get"]);
        assert!(registry.get("bash").is_some());
        assert!(registry.get("tool_result_get").is_some());
    }

    #[tokio::test]
    async fn tool_result_get_pages_a_stored_result() {
        let (dir, ctx) = app();
        let reference = crate::artifacts::new_ref();
        crate::artifacts::store(&dir.0, &reference, "abcdefghij")
            .await
            .unwrap();
        let tool = ctx.tools.get("tool_result_get").unwrap();

        let out = tool
            .execute(
                json!({ "ref": reference, "offset": 0, "limit": 4 }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(out.text.contains("total_chars: 10"), "{}", out.text);
        assert!(out.text.contains("next_offset: 4"), "{}", out.text);
        assert!(out.text.ends_with("abcd"), "{}", out.text);
    }

    #[tokio::test]
    async fn tool_result_get_rejects_unknown_refs() {
        let (_dir, ctx) = app();
        let tool = ctx.tools.get("tool_result_get").unwrap();
        let err = tool
            .execute(
                json!({ "ref": "../escape" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(err.contains("invalid tool result ref"), "{err}");
    }
}
