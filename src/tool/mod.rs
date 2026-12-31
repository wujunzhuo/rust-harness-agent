//! Tool trait, per-agent registry, call context and MCP-backed tools.
//!
//! A tool is a name, a description, a JSON Schema for its arguments, and an
//! async `execute`. The agent loop feeds registered tools to the LLM (OpenAI
//! function-calling format) and executes the calls the model requests.
//!
//! Each turn builds its own [`ToolRegistry`]: registries are never global or
//! shared, so turns cannot influence each other's tools. Every execution
//! receives a [`ToolContext`] carrying the turn's tool registry and call
//! metadata.

pub mod mcp;

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::agent::AgentConfig;
use crate::auth::AuthContext;
use crate::error::ToolError;

/// The agent a turn is bound to, passed to [`ToolFactory::build`].
///
/// Owned fields keep the async factory simple: a factory may await a remote
/// tool catalog without borrowing the agent across an await point.
#[derive(Debug, Clone)]
pub struct AgentBinding {
    pub agent_id: String,
    pub subject_id: String,
    pub config: Arc<AgentConfig>,
    /// Full verified context: factories can use token-carried preferences
    /// without a side channel, e.g. to sign per-user tool credentials.
    pub auth: AuthContext,
}

/// Creates the tool set for one turn.
///
/// A fresh registry must be produced for every call: registries are per turn
/// and never shared between turns. Implementations provide their own tools,
/// including MCP-backed ones (see [`mcp`]).
#[async_trait]
pub trait ToolFactory: Send + Sync {
    async fn build(&self, agent: &AgentBinding) -> Result<ToolRegistry, ToolError>;
}

/// Default factory with no tools. Callers opt in to capabilities by supplying
/// the factory they want to expose to the model.
#[derive(Debug, Default)]
pub struct EmptyToolFactory;

#[async_trait]
impl ToolFactory for EmptyToolFactory {
    async fn build(&self, _app: &AgentBinding) -> Result<ToolRegistry, ToolError> {
        Ok(ToolRegistry::new())
    }
}

/// Per-turn context handed to every tool call.
#[derive(Clone)]
pub struct ToolContext {
    /// This turn's isolated tool registry.
    pub tools: Arc<ToolRegistry>,
    /// Process-wide limit for concurrent tool executions of this agent,
    /// shared across turns.
    pub tool_semaphore: Arc<Semaphore>,
    /// Session this tool call belongs to. Remote backends use it to scope
    /// per-session state (e.g. MCP `_meta.session_id`).
    pub session_id: String,
    /// 1-based turn number within the session. Forwarded as MCP
    /// `_meta.turn_id` so remote tool execution can be correlated with local
    /// logs and stored turn history. Zero when a tool runs outside a turn.
    pub turn_id: u64,
    /// Verified end-user id from the access token, available to every tool.
    pub subject_id: String,
    /// Extra `_meta` merged into MCP `tools/call` requests, supplied by
    /// [`crate::agent::ServerCtx::with_tool_metadata`]. Caller keys must be
    /// namespaced; reserved keys `subject_id`, `session_id` and `turn_id` are
    /// written by the engine and cannot be overridden.
    pub metadata: Map<String, Value>,
}

impl ToolContext {
    pub fn new(tools: Arc<ToolRegistry>, tool_semaphore: Arc<Semaphore>) -> Self {
        Self {
            tools,
            tool_semaphore,
            session_id: String::new(),
            turn_id: 0,
            subject_id: String::new(),
            metadata: Map::new(),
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
    /// A text result produced by a tool.
    pub fn text(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// A tool the agent loop can execute.
///
/// Failures are [`ToolError`] values: the loop renders them as `error: ...`
/// tool results the model can react to — a failing tool call is not a protocol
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
        ctx: &ToolContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, ToolError>;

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

/// Name-keyed set of available tools. One instance per turn (see
/// [`ToolContext`]); never shared globally.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    /// Optional server-provided context sections injected into the turn's
    /// system prompt (for example an MCP server's skill index).
    prompt_sections: Vec<String>,
}

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolRegistry")
            .field("tools", &self.tools.keys().collect::<Vec<_>>())
            .field("prompt_sections", &self.prompt_sections.len())
            .finish()
    }
}

impl ToolRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Add a server-provided context section to append to the system prompt.
    pub fn add_prompt_section(&mut self, section: impl Into<String>) {
        let section = section.into();
        if !section.trim().is_empty() {
            self.prompt_sections.push(section);
        }
    }

    /// Read-only view of server-provided prompt sections.
    pub fn prompt_sections(&self) -> &[String] {
        &self.prompt_sections
    }

    /// Combine the agent's configured system prompt with server context.
    pub fn compose_system_prompt(&self, base: &str) -> String {
        if self.prompt_sections.is_empty() {
            base.to_string()
        } else if base.trim().is_empty() {
            self.prompt_sections.join("\n\n")
        } else {
            format!(
                "{}\n\n{}",
                base.trim_end(),
                self.prompt_sections.join("\n\n")
            )
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentConfig;
    use crate::context::ContextPolicy;
    use std::time::Duration;

    #[derive(Debug, Default)]
    struct TestEcho;

    #[async_trait]
    impl Tool for TestEcho {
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
            _ctx: &ToolContext,
            _cancellation: &tokio_util::sync::CancellationToken,
        ) -> Result<ToolResult, ToolError> {
            let message = arguments
                .get("message")
                .and_then(Value::as_str)
                .ok_or_else(|| ToolError::failed("missing or invalid 'message' argument"))?;
            Ok(ToolResult::text(
                serde_json::to_string(&json!({ "echoed": message })).unwrap_or_default(),
            ))
        }
    }

    pub(crate) fn test_binding() -> AgentBinding {
        AgentBinding {
            agent_id: "agent".into(),
            subject_id: "subject".into(),
            config: Arc::new(AgentConfig {
                llm_base_url: "http://127.0.0.1:9/v1".into(),
                llm_api_key: String::new(),
                llm_model: Some("m".into()),
                llm_timeout: Duration::from_secs(120),
                tool_timeout: Duration::from_secs(120),
                turn_timeout: Duration::from_secs(600),
                context: ContextPolicy::default(),
                system_prompt: String::new(),
                max_tool_iterations: 32,
                max_concurrent_tool_calls: 4,
                max_rate_limit_retries: crate::policy::DEFAULT_MAX_RATE_LIMIT_RETRIES,
                rate_limit_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_BACKOFF_MS,
                rate_limit_max_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_MAX_BACKOFF_MS,
                degrade_on_rate_limit: false,
            }),
            auth: AuthContext {
                agent_id: "agent".into(),
                subject_id: "subject".into(),
                model: None,
                llm_base_url: None,
            },
        }
    }

    fn echo_app() -> ToolContext {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(TestEcho));
        ToolContext::new(Arc::new(registry), Arc::new(Semaphore::new(4)))
    }

    #[tokio::test]
    async fn echo_tool_round_trip() {
        let agent = echo_app();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let tool = agent.tools.get("echo").expect("echo registered");
        let out = tool
            .execute(json!({ "message": "hello" }), &agent, &cancellation)
            .await
            .expect("echo should succeed");
        assert_eq!(out.text, r#"{"echoed":"hello"}"#);

        let err = tool
            .execute(json!({}), &agent, &cancellation)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("message"));
    }

    #[tokio::test]
    async fn empty_factory_has_no_tools() {
        let registry = EmptyToolFactory.build(&test_binding()).await.unwrap();
        assert!(registry.openai_specs().is_empty());
    }

    #[test]
    fn registry_exposes_sorted_openai_specs() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(TestEcho));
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
