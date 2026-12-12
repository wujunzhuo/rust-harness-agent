//! Tool trait, per-app registry, and execution context.
//!
//! A tool is a name, a description, a
//! JSON Schema for its arguments, and an async `execute`. The agent loop
//! feeds registered tools to the LLM (OpenAI function-calling format) and
//! executes the calls the model requests.
//!
//! Each connection owns its own [`ToolRegistry`]: registries are never global
//! or shared, so connections cannot influence each other's tools. Every
//! execution receives an [`AppContext`] carrying the
//! app's tool registry and execution backend. Tools that need a workspace
//! create their own temporary directory for the duration of one call.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::execution::{ExecutionBackend, SubprocessBackend};

/// Creates the tool set for one connection.
///
/// A fresh registry must be produced for every call: registries are per
/// connection and never shared between tenants. Deployments implement this
/// trait to replace the built-in `bash` tool with their own sandboxed or
/// remote runtime tools. Execution itself is independent — see
/// [`ExecutionBackend`].
pub trait ToolFactory: Send + Sync {
    fn build(&self) -> ToolRegistry;
}

/// Default factory with no tools. A deployment must opt in to any capability
/// it wants to expose to the model.
#[derive(Debug, Default)]
pub struct EmptyToolFactory;

impl ToolFactory for EmptyToolFactory {
    fn build(&self) -> ToolRegistry {
        ToolRegistry::new()
    }
}

/// Factory used by the standalone demo: registers the built-in `bash` tool.
#[cfg(feature = "demo")]
#[derive(Debug, Default)]
pub struct BuiltinToolFactory;

#[cfg(feature = "demo")]
impl ToolFactory for BuiltinToolFactory {
    fn build(&self) -> ToolRegistry {
        ToolRegistry::with_builtins()
    }
}

/// Per-app execution context handed to every tool call.
#[derive(Clone)]
pub struct AppContext {
    /// This connection's isolated tool registry.
    pub tools: Arc<ToolRegistry>,
    /// Pluggable command execution implementation.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Process-wide limit for concurrent tool executions belonging to this app.
    pub tool_semaphore: Arc<Semaphore>,
}

impl AppContext {
    pub fn new(tools: Arc<ToolRegistry>) -> Self {
        Self::with_execution(
            tools,
            Arc::new(SubprocessBackend),
            Arc::new(Semaphore::new(
                crate::config::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
            )),
        )
    }

    pub fn with_execution(
        tools: Arc<ToolRegistry>,
        execution: Arc<dyn ExecutionBackend>,
        tool_semaphore: Arc<Semaphore>,
    ) -> Self {
        Self {
            tools,
            execution,
            tool_semaphore,
        }
    }
}

/// Outcome of a successful tool call: text fed back to the model.
#[derive(Debug, Clone)]
pub struct ToolResult {
    /// Text fed back to the model as the tool result message.
    pub text: String,
}

impl ToolResult {
    /// A text result (e.g. `bash` output).
    pub fn text(text: impl Into<String>) -> Self {
        Self { text: text.into() }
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

    /// Execute with parsed JSON arguments and the owning turn's cancellation token.
    async fn execute(
        &self,
        arguments: Value,
        ctx: &AppContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, String>;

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

/// Name-keyed set of available tools. One instance per connection (see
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

    /// Registry preloaded with the built-in `bash` tool (see
    /// [`crate::builtin`]). Demo only.
    #[cfg(feature = "demo")]
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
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

    async fn execute(
        &self,
        arguments: Value,
        _ctx: &AppContext,
        _cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, String> {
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
        AppContext::new(Arc::new(registry))
    }

    #[tokio::test]
    async fn echo_tool_round_trip() {
        let app = echo_app();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let tool = app.tools.get("echo").expect("echo registered");
        let out = tool
            .execute(json!({ "message": "hello" }), &app, &cancellation)
            .await
            .expect("echo should succeed");
        assert_eq!(out.text, r#"{"echoed":"hello"}"#);

        let err = tool
            .execute(json!({}), &app, &cancellation)
            .await
            .unwrap_err();
        assert!(err.contains("message"));
    }

    #[test]
    fn empty_factory_has_no_tools() {
        assert!(EmptyToolFactory.build().openai_specs().is_empty());
    }

    #[cfg(feature = "demo")]
    #[test]
    fn builtin_factory_produces_isolated_registries() {
        let builtin = BuiltinToolFactory.build();
        assert!(builtin.get("bash").is_some());
        let other = BuiltinToolFactory.build();
        assert!(!std::ptr::eq(&builtin, &other));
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
}
