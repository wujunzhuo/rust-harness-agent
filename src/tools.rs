//! Minimal server-side tool registry.
//!
//! The agent loop exposes registered tools to the LLM (OpenAI function
//! calling format) and executes the calls the model requests. v1 ships a
//! single demo tool ([`EchoTool`]); register more with
//! [`ToolRegistry::register`].

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};

/// Description of one tool, sent to the LLM.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool's arguments object.
    pub parameters: Value,
}

impl ToolSpec {
    /// Serialize as one OpenAI chat-completions `tools[]` entry.
    pub fn to_openai(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        })
    }
}

/// A tool the agent loop can execute.
///
/// Tools are synchronous in v1; long-running work should be offloaded by the
/// tool implementation itself.
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    /// Execute with parsed JSON arguments.
    ///
    /// `Ok(value)` is JSON-serialized into the tool result message;
    /// `Err(message)` becomes an error tool result the model can react to.
    fn execute(&self, arguments: &Value) -> Result<Value, String>;
}

/// Name-keyed set of available tools.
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

    /// Registry preloaded with the built-in demo tools.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(EchoTool));
        registry
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.spec().name.clone(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Specs of all registered tools (unordered).
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.values().map(|tool| tool.spec()).collect()
    }

    /// OpenAI-format `tools[]` entries for the chat-completions request.
    pub fn openai_specs(&self) -> Vec<Value> {
        self.specs().iter().map(ToolSpec::to_openai).collect()
    }
}

/// Demo tool: echoes its `message` argument back verbatim.
#[derive(Debug, Default)]
pub struct EchoTool;

impl Tool for EchoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: "Echo the given message back verbatim.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "message": { "type": "string", "description": "Text to echo" }
                },
                "required": ["message"],
            }),
        }
    }

    fn execute(&self, arguments: &Value) -> Result<Value, String> {
        let message = arguments
            .get("message")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing or invalid 'message' argument".to_string())?;
        Ok(json!({ "echoed": message }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_tool_round_trip() {
        let tool = EchoTool;
        let out = tool
            .execute(&json!({ "message": "hello" }))
            .expect("echo should succeed");
        assert_eq!(out, json!({ "echoed": "hello" }));

        let err = tool.execute(&json!({})).unwrap_err();
        assert!(err.contains("message"));
    }

    #[test]
    fn registry_exposes_openai_specs() {
        let registry = ToolRegistry::with_builtins();
        let specs = registry.openai_specs();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0]["type"], json!("function"));
        assert_eq!(specs[0]["function"]["name"], json!("echo"));
        assert!(registry.get("echo").is_some());
        assert!(registry.get("missing").is_none());
    }
}