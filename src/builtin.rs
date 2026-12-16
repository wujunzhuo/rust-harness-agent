//! Built-in tools: `bash`, the single general-purpose capability.
//!
//! `bash` runs server-side with **no approval flow** and is intentionally
//! unsandboxed for now: commands run as plain subprocesses of the agent
//! process with the agent's own permissions; use only in a trusted environment.
//! Each command runs in a fresh temporary directory created by the execution
//! backend, which is removed when the command finishes.
//!
//! Model-facing presentation is embedded in the result text: `bash` returns
//! labeled `exit_code`/`stdout`/`stderr` sections, and oversized output is
//! truncated with a marker.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::tool::{AgentContext, Tool, ToolFactory, ToolRegistry, ToolResult};

/// Per-stream cap for `bash` stdout/stderr. Oversized output is truncated.
/// 32k chars is already ~8k tokens per stream; larger values mostly burn
/// context budget and make every prompt assembly re-encode a huge string.
const MAX_BASH_OUTPUT_CHARS: usize = 32_000;

impl ToolRegistry {
    /// Registry preloaded with the built-in `bash` tool.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(BashTool));
        registry
    }
}

/// Factory registering the built-in `bash` tool, used by the demo.
#[derive(Debug, Default)]
pub struct BuiltinToolFactory;

#[async_trait::async_trait]
impl ToolFactory for BuiltinToolFactory {
    async fn build(&self, _app: &crate::tool::AgentBinding) -> Result<ToolRegistry, String> {
        Ok(ToolRegistry::with_builtins())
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
        "Run a shell command via bash in a fresh temporary directory. \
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
        ctx: &AgentContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, String> {
        let command = required_str(&args, "command")?;
        // The backend owns its workspace; `bash` has no persistent cwd.
        let output = ctx.execution.execute(&command, cancellation).await?;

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn agent() -> AgentContext {
        let mut registry = crate::tool::ToolRegistry::new();
        registry.register(Arc::new(BashTool));
        AgentContext::new(Arc::new(registry))
    }

    // -- bash ---------------------------------------------------------------

    #[tokio::test]
    async fn bash_reports_exit_code_and_streams() {
        let ctx = agent();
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
    async fn each_bash_call_gets_a_fresh_directory_and_requires_command() {
        let ctx = agent();
        let tool = ctx.tools.get("bash").unwrap();
        let first = tool
            .execute(
                json!({ "command": "pwd -P" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap()
            .text;
        let second = tool
            .execute(
                json!({ "command": "pwd -P" }),
                &ctx,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap()
            .text;
        let first_dir = PathBuf::from(first.lines().last().unwrap().trim());
        let second_dir = PathBuf::from(second.lines().last().unwrap().trim());
        assert_ne!(first_dir, second_dir, "each call has its own workspace");
        assert!(!first_dir.exists(), "workspace is removed after the call");

        assert!(
            tool.execute(json!({}), &ctx, &tokio_util::sync::CancellationToken::new(),)
                .await
                .unwrap_err()
                .contains("command")
        );
    }

    // -- registry -----------------------------------------------------------

    #[tokio::test]
    async fn builtin_factory_produces_isolated_registries() {
        let binding = crate::tool::AgentBinding {
            agent_id: "agent".into(),
            subject_id: "subject".into(),
            config: Arc::new(crate::config::AgentConfig {
                llm_base_url: "http://127.0.0.1:9/v1".into(),
                llm_api_key: String::new(),
                llm_model: Some("m".into()),
                llm_timeout: std::time::Duration::from_secs(120),
                tool_timeout: std::time::Duration::from_secs(120),
                turn_timeout: std::time::Duration::from_secs(600),
                context: crate::context::ContextConfig::default(),
                system_prompt: String::new(),
                max_tool_iterations: 32,
                max_concurrent_tool_calls: 4,
            }),
            auth: crate::auth::AuthContext {
                agent_id: "agent".into(),
                subject_id: "subject".into(),
                model: None,
                llm_base_url: None,
            },
        };
        let first = BuiltinToolFactory.build(&binding).await.unwrap();
        assert!(first.get("bash").is_some());
        let second = BuiltinToolFactory.build(&binding).await.unwrap();
        assert!(!std::ptr::eq(&first, &second));
    }

    #[test]
    fn only_bash_is_builtin() {
        let registry = crate::tool::ToolRegistry::with_builtins();
        let names: Vec<String> = registry
            .openai_specs()
            .iter()
            .map(|spec| spec["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["bash"]);
        assert!(registry.get("bash").is_some());
    }
}
