//! Tool trait, per-app registry, and execution context.
//!
//! Modeled on pi's minimal tool design: a tool is a name, a description, a
//! JSON Schema for its arguments, and an async `execute`. The agent loop
//! feeds registered tools to the LLM (OpenAI function-calling format) and
//! executes the calls the model requests.
//!
//! Each agent instance ("app") owns its own [`ToolRegistry`]: registries are
//! never global or shared between apps, so two connections cannot influence
//! each other's tools. [`AppContext`] (working directory + registry) is what
//! every execution receives.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

/// Per-app execution context handed to every tool call.
#[derive(Clone)]
pub struct AppContext {
    /// Working directory: relative file paths resolve against it and `bash`
    /// commands run with it as cwd.
    pub workdir: PathBuf,
    /// This app's isolated tool registry.
    pub tools: Arc<ToolRegistry>,
}

impl AppContext {
    pub fn new(workdir: impl Into<PathBuf>, tools: ToolRegistry) -> Self {
        Self {
            workdir: workdir.into(),
            tools: Arc::new(tools),
        }
    }

    /// Resolve a tool-supplied path against the working directory. Absolute
    /// paths are returned unchanged.
    pub fn resolve(&self, path: &str) -> PathBuf {
        let path = Path::new(path);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.workdir.join(path)
        }
    }
}

/// Outcome of a successful tool call.
#[derive(Debug, Clone)]
pub struct ToolResult {
    /// Text fed back to the model as the tool result message.
    pub text: String,
    /// The file this call touched, if any: drives ACP `locations`
    /// (follow-along) and diff rendering.
    pub file: Option<TouchedFile>,
}

/// A file a tool call read or modified.
#[derive(Debug, Clone)]
pub struct TouchedFile {
    /// Path of the file (resolved against the app workdir).
    pub path: PathBuf,
    /// `(old_text, new_text)` snippet pair for diff rendering; `None` for
    /// read-only touches.
    pub diff: Option<(Option<String>, String)>,
}

impl ToolResult {
    /// A text-only result (e.g. `bash` output).
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            file: None,
        }
    }

    /// A result that touched `path` without changing it (e.g. `read`).
    pub fn read(path: impl Into<PathBuf>, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            file: Some(TouchedFile {
                path: path.into(),
                diff: None,
            }),
        }
    }

    /// A result that modified `path`. `diff` is `(old_text, new_text)` for
    /// rendering; `old_text: None` means the file did not exist before.
    pub fn modify(
        path: impl Into<PathBuf>,
        text: impl Into<String>,
        diff: (Option<String>, String),
    ) -> Self {
        Self {
            text: text.into(),
            file: Some(TouchedFile {
                path: path.into(),
                diff: Some(diff),
            }),
        }
    }
}

/// A tool the agent loop can execute.
///
/// Failures are plain messages: the loop renders them as `error: ...` tool
/// results the model can react to — a failing tool call is not a protocol
/// error.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Programmatic name (what the LLM calls).
    fn name(&self) -> &str;

    /// What the tool does (shown to the LLM).
    fn description(&self) -> &str;

    /// JSON Schema for the tool's arguments object.
    fn input_schema(&self) -> Value;

    /// Execute with parsed JSON arguments.
    async fn execute(&self, arguments: Value, ctx: &AppContext) -> Result<ToolResult, String>;

    /// Serialize as one OpenAI chat-completions `tools[]` entry.
    fn to_openai(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": self.description(),
                "parameters": self.input_schema(),
            }
        })
    }
}

/// Name-keyed set of available tools. One instance per app (see
/// [`AppContext`]); never shared globally.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolRegistry")
            .field("tools", &self.tools.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl ToolRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry preloaded with the built-in tools (`read`, `write`, `edit`,
    /// `bash` — see [`crate::builtin`]).
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(crate::builtin::ReadTool));
        registry.register(Arc::new(crate::builtin::WriteTool));
        registry.register(Arc::new(crate::builtin::EditTool));
        registry.register(Arc::new(crate::builtin::BashTool));
        registry
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// OpenAI-format `tools[]` entries for the chat-completions request,
    /// sorted by name so the prompt is stable across runs.
    pub fn openai_specs(&self) -> Vec<Value> {
        let mut specs: Vec<Value> = self.tools.values().map(|tool| tool.to_openai()).collect();
        specs.sort_by_key(|spec| {
            spec["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        });
        specs
    }
}

/// Demo tool: echoes its `message` argument back verbatim. Not registered by
/// default; kept as the smallest possible example of a custom tool.
#[derive(Debug, Default)]
pub struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }

    fn description(&self) -> &str {
        "Echo the given message back verbatim."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "message": { "type": "string", "description": "Text to echo" }
            },
            "required": ["message"],
        })
    }

    async fn execute(&self, arguments: Value, _ctx: &AppContext) -> Result<ToolResult, String> {
        let message = arguments
            .get("message")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing or invalid 'message' argument".to_string())?;
        Ok(ToolResult::text(
            serde_json::to_string(&json!({ "echoed": message })).unwrap_or_default(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_app() -> AppContext {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoTool));
        AppContext::new("/work", registry)
    }

    #[tokio::test]
    async fn echo_tool_round_trip() {
        let app = echo_app();
        let tool = app.tools.get("echo").expect("echo registered");
        let out = tool
            .execute(json!({ "message": "hello" }), &app)
            .await
            .expect("echo should succeed");
        assert_eq!(out.text, r#"{"echoed":"hello"}"#);
        assert!(out.file.is_none());

        let err = tool.execute(json!({}), &app).await.unwrap_err();
        assert!(err.contains("message"));
    }

    #[test]
    fn registry_exposes_sorted_openai_specs() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoTool));
        let specs = registry.openai_specs();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0]["type"], json!("function"));
        assert_eq!(specs[0]["function"]["name"], json!("echo"));
        assert_eq!(
            specs[0]["function"]["parameters"]["required"],
            json!(["message"])
        );
        assert!(registry.get("echo").is_some());
        assert!(registry.get("missing").is_none());
    }

    #[test]
    fn app_context_resolves_paths_against_workdir() {
        let app = echo_app();
        assert_eq!(app.resolve("src/main.rs"), PathBuf::from("/work/src/main.rs"));
        assert_eq!(app.resolve("/etc/hosts"), PathBuf::from("/etc/hosts"));
        assert_eq!(app.resolve("./a/../b"), PathBuf::from("/work/a/../b"));
    }
}