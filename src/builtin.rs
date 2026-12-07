//! Built-in tools, modeled on pi's minimal set: `read`, `write`, `edit`,
//! `bash`.
//!
//! All tools execute server-side with **no approval flow**. `bash` is
//! intentionally unsandboxed for now: commands run as plain subprocesses of
//! the agent process, in the app's working directory, with the agent's own
//! permissions (see README's security notes).
//!
//! Following pi, model-facing presentation is embedded in the result text:
//! `read` returns numbered lines with a range header, `bash` returns labeled
//! `exit_code`/`stdout`/`stderr` sections, and oversized output is truncated
//! with a marker.

use std::process::Stdio;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;

use crate::tools::{AppContext, Tool, ToolResult};

/// Default page size for `read` when `limit` is omitted.
const MAX_READ_LINES: usize = 2_000;
/// Hard cap on the characters `read` returns (dual cap with lines, first hit
/// wins — same idea as pi's truncation constants).
const MAX_READ_CHARS: usize = 100_000;
/// Refuse to load files larger than this into memory.
const MAX_READ_FILE_BYTES: u64 = 10 * 1024 * 1024;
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
// read
// ---------------------------------------------------------------------------

/// Read a text file with 1-based line numbers and offset/limit pagination.
#[derive(Debug, Default)]
pub struct ReadTool;

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &str {
        "read"
    }

    fn description(&self) -> &str {
        "Read a text file. Returns its content with 1-based line numbers. \
         Use `offset` (0-based first line) and `limit` (max number of lines) \
         to page through large files."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path; relative paths resolve against the working directory"
                },
                "offset": {
                    "type": "integer",
                    "description": "0-based line number to start reading from (default 0)"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to return"
                }
            },
            "required": ["path"],
        })
    }

    async fn execute(&self, args: Value, ctx: &AppContext) -> Result<ToolResult, String> {
        let path = ctx.resolve(&required_str(&args, "path")?);
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let limit = args.get("limit").and_then(Value::as_u64).map(|v| v as usize);

        let meta = std::fs::metadata(&path)
            .map_err(|e| format!("cannot access '{}': {e}", path.display()))?;
        if meta.is_dir() {
            return Err(format!("'{}' is a directory", path.display()));
        }
        if meta.len() > MAX_READ_FILE_BYTES {
            return Err(format!(
                "'{}' is {} bytes, over the {} byte read limit; use bash for large files",
                path.display(),
                meta.len(),
                MAX_READ_FILE_BYTES
            ));
        }
        let bytes =
            std::fs::read(&path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let content = String::from_utf8(bytes)
            .map_err(|_| format!("'{}' is not valid UTF-8 text", path.display()))?;

        let mut lines: Vec<&str> = content.split('\n').collect();
        // A trailing newline produces a final empty element; it is not a line.
        if lines.last() == Some(&"") {
            lines.pop();
        }
        if lines.is_empty() {
            let text = format!("{} (empty file)", path.display());
            return Ok(ToolResult::read(path, text));
        }

        let total = lines.len();
        if offset >= total {
            return Err(format!(
                "offset {offset} is beyond the end of '{}' ({total} lines)",
                path.display()
            ));
        }
        let end = (offset + limit.unwrap_or(MAX_READ_LINES)).min(total);

        let width = end.to_string().len();
        let mut body = String::new();
        let mut truncated = false;
        for (i, line) in lines[offset..end].iter().enumerate() {
            if body.len() > MAX_READ_CHARS {
                truncated = true;
                break;
            }
            body.push_str(&format!("{:>width$}\t{}\n", offset + i + 1, line));
        }

        let mut text = format!(
            "{} (lines {}-{} of {})",
            path.display(),
            offset + 1,
            end,
            total
        );
        if truncated {
            text.push_str(" [truncated: character limit reached]");
        }
        text.push('\n');
        text.push_str(&body);
        Ok(ToolResult::read(path, text))
    }
}

// ---------------------------------------------------------------------------
// write
// ---------------------------------------------------------------------------

/// Write a file, creating parent directories as needed.
#[derive(Debug, Default)]
pub struct WriteTool;

#[async_trait]
impl Tool for WriteTool {
    fn name(&self) -> &str {
        "write"
    }

    fn description(&self) -> &str {
        "Write content to a file, creating parent directories if needed. \
         Existing files are overwritten."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path; relative paths resolve against the working directory"
                },
                "content": {
                    "type": "string",
                    "description": "Full file content to write"
                }
            },
            "required": ["path", "content"],
        })
    }

    async fn execute(&self, args: Value, ctx: &AppContext) -> Result<ToolResult, String> {
        let path = ctx.resolve(&required_str(&args, "path")?);
        let content = required_str(&args, "content")?;

        // Keep the previous content (if any) for the ACP diff rendering.
        let old = std::fs::read_to_string(&path).ok();

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("cannot create directories for '{}': {e}", path.display())
            })?;
        }
        std::fs::write(&path, content.as_bytes())
            .map_err(|e| format!("cannot write '{}': {e}", path.display()))?;

        let verb = if old.is_some() { "Overwrote" } else { "Created" };
        let text = format!("{verb} {} ({} bytes)", path.display(), content.len());
        Ok(ToolResult::modify(path, text, (old, content)))
    }
}

// ---------------------------------------------------------------------------
// edit
// ---------------------------------------------------------------------------

/// Replace one exact text snippet in a file (pi-style `edit`).
#[derive(Debug, Default)]
pub struct EditTool;

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &str {
        "edit"
    }

    fn description(&self) -> &str {
        "Replace an exact text snippet in a file. `old_text` must match \
         exactly one location — include surrounding lines (with exact \
         whitespace) to make it unique."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path; relative paths resolve against the working directory"
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text to replace (must appear exactly once)"
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text"
                }
            },
            "required": ["path", "old_text", "new_text"],
        })
    }

    async fn execute(&self, args: Value, ctx: &AppContext) -> Result<ToolResult, String> {
        let path = ctx.resolve(&required_str(&args, "path")?);
        let old_text = required_str(&args, "old_text")?;
        let new_text = required_str(&args, "new_text")?;
        if old_text.is_empty() {
            return Err("'old_text' must not be empty".to_string());
        }

        let content = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let matches = content.matches(&old_text).count();
        if matches == 0 {
            return Err(format!(
                "old_text not found in '{}' (match must be exact, including whitespace)",
                path.display()
            ));
        }
        if matches > 1 {
            return Err(format!(
                "old_text matches {matches} locations in '{}'; add surrounding context to make it unique",
                path.display()
            ));
        }

        let new_content = content.replacen(&old_text, &new_text, 1);
        std::fs::write(&path, new_content.as_bytes())
            .map_err(|e| format!("cannot write '{}': {e}", path.display()))?;

        let text = format!("Edited {} (replaced 1 occurrence)", path.display());
        Ok(ToolResult::modify(path, text, (Some(old_text), new_text)))
    }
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
        "Run a shell command via bash in the working directory. Returns the \
         exit code plus stdout and stderr. Commands run directly on the \
         server without sandboxing."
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
            registry.register(std::sync::Arc::new(ReadTool));
            registry.register(std::sync::Arc::new(WriteTool));
            registry.register(std::sync::Arc::new(EditTool));
            registry.register(std::sync::Arc::new(BashTool));
            AppContext::new(self.0.clone(), registry)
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

    // -- read ---------------------------------------------------------------

    #[tokio::test]
    async fn read_returns_numbered_lines_with_header() {
        let (dir, ctx) = app();
        std::fs::write(dir.0.join("f.txt"), "alpha\nbeta\n").unwrap();

        let tool = ctx.tools.get("read").unwrap();
        let out = tool
            .execute(json!({ "path": "f.txt" }), &ctx)
            .await
            .unwrap();
        assert!(out.text.contains("(lines 1-2 of 2)"), "{}", out.text);
        assert!(out.text.contains("1\talpha"), "{}", out.text);
        assert!(out.text.contains("2\tbeta"), "{}", out.text);
        let file = out.file.expect("read touches a file");
        assert_eq!(file.path, dir.0.join("f.txt"));
        assert!(file.diff.is_none());
    }

    #[tokio::test]
    async fn read_paginates_with_offset_and_limit() {
        let (dir, ctx) = app();
        std::fs::write(dir.0.join("f.txt"), "l1\nl2\nl3\nl4\n").unwrap();

        let tool = ctx.tools.get("read").unwrap();
        let out = tool
            .execute(json!({ "path": "f.txt", "offset": 1, "limit": 2 }), &ctx)
            .await
            .unwrap();
        assert!(out.text.contains("(lines 2-3 of 4)"), "{}", out.text);
        assert!(out.text.contains("2\tl2"));
        assert!(out.text.contains("3\tl3"));
        assert!(!out.text.contains("l4"));

        // Offset beyond the end is an error, not a panic.
        let err = tool
            .execute(json!({ "path": "f.txt", "offset": 99 }), &ctx)
            .await
            .unwrap_err();
        assert!(err.contains("beyond the end"), "{err}");
    }

    #[tokio::test]
    async fn read_rejects_directories_binary_and_missing() {
        let (dir, ctx) = app();
        std::fs::create_dir(dir.0.join("sub")).unwrap();
        std::fs::write(dir.0.join("bin.dat"), [0xFF, 0xFE, 0xFD]).unwrap();

        let tool = ctx.tools.get("read").unwrap();
        assert!(tool
            .execute(json!({ "path": "sub" }), &ctx)
            .await
            .unwrap_err()
            .contains("directory"));
        assert!(tool
            .execute(json!({ "path": "bin.dat" }), &ctx)
            .await
            .unwrap_err()
            .contains("UTF-8"));
        assert!(tool
            .execute(json!({ "path": "nope.txt" }), &ctx)
            .await
            .unwrap_err()
            .contains("cannot access"));
        assert!(tool.execute(json!({}), &ctx).await.unwrap_err().contains("path"));
    }

    #[tokio::test]
    async fn read_empty_file_is_not_an_error() {
        let (dir, ctx) = app();
        std::fs::write(dir.0.join("empty.txt"), "").unwrap();
        let tool = ctx.tools.get("read").unwrap();
        let out = tool
            .execute(json!({ "path": "empty.txt" }), &ctx)
            .await
            .unwrap();
        assert!(out.text.contains("empty file"), "{}", out.text);
    }

    // -- write --------------------------------------------------------------

    #[tokio::test]
    async fn write_creates_parents_and_reports_diff() {
        let (dir, ctx) = app();
        let tool = ctx.tools.get("write").unwrap();
        let out = tool
            .execute(
                json!({ "path": "a/b/c.txt", "content": "hello" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.0.join("a/b/c.txt")).unwrap(),
            "hello"
        );
        assert!(out.text.starts_with("Created"), "{}", out.text);
        let diff = out.file.unwrap().diff.expect("write carries a diff");
        assert_eq!(diff.0, None, "new file has no old text");
        assert_eq!(diff.1, "hello");

        // Overwriting keeps the old content for the diff.
        let out = tool
            .execute(json!({ "path": "a/b/c.txt", "content": "world" }), &ctx)
            .await
            .unwrap();
        assert!(out.text.starts_with("Overwrote"), "{}", out.text);
        let diff = out.file.unwrap().diff.unwrap();
        assert_eq!(diff.0.as_deref(), Some("hello"));
        assert_eq!(diff.1, "world");
    }

    #[tokio::test]
    async fn write_requires_path_and_content() {
        let (_dir, ctx) = app();
        let tool = ctx.tools.get("write").unwrap();
        assert!(tool.execute(json!({ "content": "x" }), &ctx).await.unwrap_err().contains("path"));
        assert!(tool.execute(json!({ "path": "x" }), &ctx).await.unwrap_err().contains("content"));
    }

    // -- edit ---------------------------------------------------------------

    #[tokio::test]
    async fn edit_replaces_unique_match() {
        let (dir, ctx) = app();
        std::fs::write(dir.0.join("f.txt"), "let x = 1;\nlet y = 2;\n").unwrap();
        let tool = ctx.tools.get("edit").unwrap();
        let out = tool
            .execute(
                json!({ "path": "f.txt", "old_text": "let x = 1;", "new_text": "let x = 42;" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.0.join("f.txt")).unwrap(),
            "let x = 42;\nlet y = 2;\n"
        );
        let diff = out.file.unwrap().diff.unwrap();
        assert_eq!(diff.0.as_deref(), Some("let x = 1;"));
        assert_eq!(diff.1, "let x = 42;");
    }

    #[tokio::test]
    async fn edit_rejects_missing_ambiguous_and_empty() {
        let (dir, ctx) = app();
        std::fs::write(dir.0.join("f.txt"), "aa\naa\n").unwrap();
        let tool = ctx.tools.get("edit").unwrap();

        let err = tool
            .execute(
                json!({ "path": "f.txt", "old_text": "bb", "new_text": "x" }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(err.contains("not found"), "{err}");

        let err = tool
            .execute(
                json!({ "path": "f.txt", "old_text": "aa", "new_text": "x" }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(err.contains("2 locations"), "{err}");

        let err = tool
            .execute(
                json!({ "path": "f.txt", "old_text": "", "new_text": "x" }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(err.contains("empty"), "{err}");

        // The file is untouched after all the failures.
        assert_eq!(std::fs::read_to_string(dir.0.join("f.txt")).unwrap(), "aa\naa\n");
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
    fn builtins_are_the_four_pi_style_tools() {
        let registry = crate::tools::ToolRegistry::with_builtins();
        let names: Vec<String> = registry
            .openai_specs()
            .iter()
            .map(|spec| spec["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["bash", "edit", "read", "write"]);
        for name in ["bash", "edit", "read", "write"] {
            assert!(registry.get(name).is_some(), "{name} registered");
        }
    }
}