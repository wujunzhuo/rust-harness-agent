//! MCP-backed tools.
//!
//! This module is a thin adapter over the official `rmcp` client: it resolves
//! endpoints for each agent, negotiates the modern MCP lifecycle (with legacy
//! `initialize` fallback), caches connections and remote tool catalogs, reads
//! optional server context resources, and exposes each remote tool as a
//! [`super::Tool`]. Endpoint resolution is supplied by the caller through an
//! [`EndpointResolver`]; agent binding and credential lookup live there.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::http::{HeaderName, HeaderValue};
use rmcp::{
    ClientLifecycleMode, ClientServiceExt,
    model::{
        CallToolRequestParams, ClientCapabilities, ClientConfig, ContentBlock, Implementation,
        JsonObject, ProtocolVersion, ReadResourceRequestParams, RequestMetaObject,
        ResourceContents, Tool as McpToolDef,
    },
    service::{RoleClient, RunningService},
    transport::{
        StreamableHttpClientTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::{Value, json};

use crate::error::{McpError, ToolError};

use super::{AgentBinding, Tool, ToolContext, ToolFactory, ToolRegistry, ToolResult};

/// Where an MCP server lives and which credential to present.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpEndpoint {
    pub url: String,
    /// Raw bearer token. `rmcp` adds the `Bearer ` prefix itself.
    pub token: String,
    /// Extra HTTP headers sent with every MCP request, e.g. a trusted
    /// on-behalf-of header for a server-to-server credential. Names and values
    /// are validated when the client connects; invalid ones fail the endpoint.
    pub headers: Vec<(String, String)>,
    /// Optional server-provided context to fetch on connect and append to the
    /// system prompt for the turns using this endpoint.
    pub context: Option<McpContextSource>,
}

/// How to obtain optional server context (for example a skill index) from an
/// MCP endpoint. The engine does not hardcode any server-specific tool name:
/// hosts opt in through [`McpEndpoint::context`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum McpContextSource {
    /// Read a text MCP resource such as `skills://index`.
    Resource { uri: String },
    /// Call a no-argument MCP tool and use its text result (migration fallback
    /// for servers without resource support).
    Tool { name: String },
}

/// Resolves the MCP endpoints for an agent. Implementations do this by
/// looking up their own binding/credential store (typically over HTTP); the
/// agent never sees how that mapping works.
#[async_trait]
pub trait EndpointResolver: Send + Sync {
    async fn resolve(&self, agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError>;
}

/// Keeps simple static/mock resolvers ergonomic: a plain closure still works
/// anywhere an [`EndpointResolver`] is expected.
#[async_trait]
impl<F> EndpointResolver for F
where
    F: Fn(&AgentBinding) -> Result<Vec<McpEndpoint>, McpError> + Send + Sync,
{
    async fn resolve(&self, agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError> {
        self(agent)
    }
}

/// One MCP tool's model-facing shape.
#[derive(Debug, Clone)]
struct ToolSpec {
    name: String,
    description: String,
    input_schema: Value,
}

impl From<&McpToolDef> for ToolSpec {
    fn from(tool: &McpToolDef) -> Self {
        Self {
            name: tool.name.to_string(),
            description: tool
                .description
                .as_deref()
                .or(tool.title.as_deref())
                .unwrap_or_default()
                .to_string(),
            input_schema: tool.schema_as_json_value(),
        }
    }
}

/// A connected MCP client. Shared by all tools created from the same endpoint.
struct McpClient {
    service: RunningService<RoleClient, ClientConfig>,
}

impl McpClient {
    async fn connect(endpoint: &McpEndpoint) -> Result<Self, McpError> {
        let mut custom_headers = HashMap::new();
        for (name, value) in &endpoint.headers {
            let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|err| {
                McpError::InvalidHeaderName {
                    name: name.clone(),
                    message: err.to_string(),
                }
            })?;
            let header_value =
                HeaderValue::from_str(value).map_err(|err| McpError::InvalidHeaderValue {
                    name: header_name.as_str().to_string(),
                    message: err.to_string(),
                })?;
            custom_headers.insert(header_name, header_value);
        }
        let config = StreamableHttpClientTransportConfig::with_uri(endpoint.url.clone())
            .auth_header(endpoint.token.clone())
            .custom_headers(custom_headers);
        let transport = StreamableHttpClientTransport::from_config(config);
        let lifecycle = ClientLifecycleMode::Auto {
            preferred_versions: vec![ProtocolVersion::V_2026_07_28],
            legacy_version: Some(ProtocolVersion::LATEST_WITH_INITIALIZE),
        };
        let service = ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("harness-agent", env!("CARGO_PKG_VERSION")),
        )
        .serve_with_lifecycle(transport, lifecycle)
        .await
        .map_err(|err| McpError::Initialize(err.to_string()))?;
        Ok(Self { service })
    }

    async fn list_tools(&self) -> Result<Vec<ToolSpec>, McpError> {
        let tools = self
            .service
            .list_all_tools()
            .await
            .map_err(|err| McpError::ListTools(err.to_string()))?;
        Ok(tools.iter().map(ToolSpec::from).collect())
    }

    async fn read_context(&self, source: &McpContextSource) -> Result<String, McpError> {
        match source {
            McpContextSource::Resource { uri } => {
                let result = self
                    .service
                    .read_resource(ReadResourceRequestParams::new(uri.clone()))
                    .await
                    .map_err(|err| McpError::CallFailed(err.to_string()))?;
                let parts: Vec<String> = result
                    .contents
                    .into_iter()
                    .filter_map(|content| match content {
                        ResourceContents::TextResourceContents { text, .. } => Some(text),
                        _ => None,
                    })
                    .collect();
                Ok(parts.join("\n\n"))
            }
            McpContextSource::Tool { name } => {
                let result = self
                    .service
                    .call_tool(
                        CallToolRequestParams::new(name.clone()).with_arguments(JsonObject::new()),
                    )
                    .await
                    .map_err(|err| McpError::CallFailed(err.to_string()))?;
                if result.is_error == Some(true) {
                    return Err(McpError::CallFailed(ToolResult::from(result).text));
                }
                Ok(ToolResult::from(result).text)
            }
        }
    }
}

const MAX_MCP_CONTEXT_CHARS: usize = 8_000;

fn truncate_context(text: String) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out: String = trimmed.chars().take(MAX_MCP_CONTEXT_CHARS).collect();
    if trimmed.chars().count() > MAX_MCP_CONTEXT_CHARS {
        out.push('…');
    }
    Some(out)
}

/// One remote MCP tool, exposed through the local [`Tool`] trait.
struct McpTool {
    client: Arc<McpClient>,
    spec: ToolSpec,
    timeout: Duration,
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn description(&self) -> &str {
        &self.spec.description
    }

    fn input_schema(&self) -> Value {
        self.spec.input_schema.clone()
    }

    async fn execute(
        &self,
        arguments: Value,
        ctx: &ToolContext,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        let arguments: JsonObject = match arguments {
            Value::Object(map) => map,
            Value::Null => JsonObject::new(),
            other => {
                let kind = match other {
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Number(_) => "number",
                    Value::Bool(_) => "boolean",
                    Value::Null => "null",
                    _ => "object",
                };
                return Err(McpError::InvalidArguments(kind.to_string()).into());
            }
        };

        let mut meta = RequestMetaObject::new();
        // Supplied metadata first; reserved keys below win so a
        // tool cannot spoof the session, turn or subject identity.
        for (key, value) in &ctx.metadata {
            meta.insert(key.clone(), value.clone());
        }
        if !ctx.subject_id.is_empty() {
            meta.insert("subject_id".to_string(), json!(ctx.subject_id));
        }
        if !ctx.session_id.is_empty() {
            meta.insert("session_id".to_string(), json!(ctx.session_id));
        }
        if ctx.turn_id != 0 {
            meta.insert("turn_id".to_string(), json!(ctx.turn_id));
        }
        let mut params =
            CallToolRequestParams::new(self.spec.name.clone()).with_arguments(arguments);
        params.meta = Some(meta);

        // Dropping this future makes rmcp send `notifications/cancelled`, so
        // remote sandboxes can clean up instead of running to their own timeout.
        let call = self.client.service.call_tool(params);
        let result = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(ToolError::Cancelled),
            res = tokio::time::timeout(self.timeout, call) => {
                match res {
                    Ok(result) => result.map_err(|err| McpError::CallFailed(err.to_string()))?,
                    Err(_) => return Err(McpError::ToolTimeout(self.timeout).into()),
                }
            }
        };
        Ok(result.into())
    }
}

impl From<rmcp::model::CallToolResult> for ToolResult {
    fn from(result: rmcp::model::CallToolResult) -> Self {
        let mut parts: Vec<String> = result
            .content
            .iter()
            .filter_map(ContentBlock::as_text)
            .map(|block| block.text.clone())
            .collect();
        if let Some(structured) = result.structured_content {
            let serialized =
                serde_json::to_string(&structured).unwrap_or_else(|_| structured.to_string());
            // Many MCP servers echo the same payload as both a text content
            // block and `structuredContent`. Keep a single copy so the tool
            // output is not shown twice.
            if !parts.iter().any(|part| part.trim() == serialized.trim()) {
                parts.push(serialized);
            }
        }
        let mut text = parts.join("\n");
        if result.is_error == Some(true) {
            text = format!("error: {text}");
        }
        ToolResult::text(text)
    }
}

#[derive(Clone)]
struct CachedEndpoint {
    fetched: Instant,
    client: Arc<McpClient>,
    specs: Vec<ToolSpec>,
    guidance: Option<String>,
}

type CacheKey = (
    String,
    String,
    Vec<(String, String)>,
    Option<McpContextSource>,
);
type Cache = Arc<Mutex<HashMap<CacheKey, CachedEndpoint>>>;

/// Registers an MCP server's tools as local tools for each agent.
pub struct McpToolFactory {
    resolver: Arc<dyn EndpointResolver>,
    cache: Cache,
    ttl: Duration,
}

impl McpToolFactory {
    pub fn new(resolver: Arc<dyn EndpointResolver>) -> Self {
        Self::with_ttl(resolver, Duration::from_secs(60))
    }

    pub fn with_ttl(resolver: Arc<dyn EndpointResolver>, ttl: Duration) -> Self {
        Self {
            resolver,
            cache: Arc::new(Mutex::new(HashMap::new())),
            ttl,
        }
    }

    async fn cached(&self, endpoint: &McpEndpoint) -> Result<CachedEndpoint, McpError> {
        // Headers can carry per-user identity (on-behalf-of), so they are part
        // of the cache key: two users must never share an MCP client.
        let key = (
            endpoint.url.clone(),
            endpoint.token.clone(),
            endpoint.headers.clone(),
            endpoint.context.clone(),
        );
        if let Some(entry) = self.cache.lock().unwrap().get(&key)
            && entry.fetched.elapsed() < self.ttl
        {
            return Ok(entry.clone());
        }
        let client = Arc::new(McpClient::connect(endpoint).await?);
        let specs = client.list_tools().await?;
        let guidance = match &endpoint.context {
            Some(source) => match client.read_context(source).await {
                Ok(text) => truncate_context(text),
                Err(err) => {
                    tracing::warn!(
                        endpoint = %endpoint.url,
                        error = %err,
                        "failed to load MCP server context"
                    );
                    None
                }
            },
            None => None,
        };
        let entry = CachedEndpoint {
            fetched: Instant::now(),
            client,
            specs,
            guidance,
        };
        self.cache.lock().unwrap().insert(key, entry.clone());
        Ok(entry)
    }
}

#[async_trait]
impl ToolFactory for McpToolFactory {
    async fn build(&self, agent: &AgentBinding) -> Result<ToolRegistry, ToolError> {
        let endpoints = self.resolver.resolve(agent).await?;
        let mut registry = ToolRegistry::new();
        for endpoint in &endpoints {
            let cached = self.cached(endpoint).await?;
            if let Some(guidance) = &cached.guidance {
                registry.add_prompt_section(format!("MCP server context:\n{guidance}"));
            }
            for spec in &cached.specs {
                registry.register(Arc::new(McpTool {
                    client: cached.client.clone(),
                    spec: spec.clone(),
                    timeout: agent.config.tool_timeout,
                }));
            }
        }
        Ok(registry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Json;
    use rmcp::model::{CallToolResult, ContentBlock};

    #[test]
    fn tool_result_deduplicates_text_and_structured_content() {
        let payload = json!({"skills": [{"skill_id": "demo"}]});
        let text = payload.to_string();
        let mut result = CallToolResult::success(vec![ContentBlock::text(text.clone())]);
        result.structured_content = Some(payload);
        let converted: ToolResult = result.into();
        assert_eq!(converted.text, text);
    }

    #[tokio::test]
    async fn invalid_custom_header_fails_before_connecting() {
        let endpoint = McpEndpoint {
            url: "http://127.0.0.1:1/mcp".into(),
            token: "token".into(),
            headers: vec![("bad header".into(), "value".into())],
            context: None,
        };
        let err = match McpClient::connect(&endpoint).await {
            Ok(_) => panic!("invalid header name should fail before connecting"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("invalid MCP header name"),
            "unexpected error: {err}"
        );
    }

    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use serde_json::json;
    use std::time::Duration;
    use tokio::sync::Semaphore;
    use tokio_util::sync::CancellationToken;

    #[derive(Default)]
    struct Recorded {
        requests: Vec<Value>,
        auth: Vec<String>,
    }

    fn tool(name: &str, description: &str) -> Value {
        json!({
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"],
            },
        })
    }

    async fn handler(
        State(recorded): State<Arc<Mutex<Recorded>>>,
        headers: HeaderMap,
        Json(request): Json<Value>,
    ) -> Response {
        {
            let mut recorded = recorded.lock().unwrap();
            recorded.requests.push(request.clone());
            recorded.auth.push(
                headers
                    .get("authorization")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_string(),
            );
        }
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        if method.starts_with("notifications/") {
            return axum::http::StatusCode::ACCEPTED.into_response();
        }
        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2025-11-25",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "mock-mcp", "version": "1.0.0" },
            }),
            "tools/list" => {
                json!({ "tools": [tool("echo", "echo text"), tool("slow", "slow tool"), tool("fail", "failing tool")] })
            }
            "tools/call" => {
                let name = request["params"]["name"].as_str().unwrap_or_default();
                match name {
                    "slow" => {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        json!({ "content": [{ "type": "text", "text": "done" }] })
                    }
                    "fail" => json!({
                        "content": [{ "type": "text", "text": "boom" }],
                        "isError": true,
                    }),
                    _ => {
                        let text = request["params"]["arguments"]["text"]
                            .as_str()
                            .unwrap_or_default();
                        json!({ "content": [{ "type": "text", "text": format!("echo:{text}") }] })
                    }
                }
            }
            _ => {
                return (
                    axum::http::StatusCode::OK,
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": "method not found" },
                    })),
                )
                    .into_response();
            }
        };
        (
            axum::http::StatusCode::OK,
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result,
            })),
        )
            .into_response()
    }

    async fn spawn_mock() -> (String, Arc<Mutex<Recorded>>) {
        let recorded = Arc::new(Mutex::new(Recorded::default()));
        let agent = axum::Router::new()
            .route("/mcp", post(handler))
            .with_state(recorded.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, agent).await.unwrap() });
        (format!("http://{addr}/mcp"), recorded)
    }

    fn binding() -> AgentBinding {
        AgentBinding {
            agent_id: "agent".into(),
            subject_id: "subject".into(),
            config: Arc::new(crate::agent::AgentConfig {
                llm_base_url: "http://127.0.0.1:9/v1".into(),
                llm_api_key: String::new(),
                llm_model: Some("m".into()),
                llm_timeout: Duration::from_secs(5),
                tool_timeout: Duration::from_secs(2),
                turn_timeout: Duration::from_secs(10),
                context: crate::context::ContextPolicy::default(),
                system_prompt: String::new(),
                max_tool_iterations: 4,
                max_concurrent_tool_calls: 2,
                max_rate_limit_retries: crate::policy::DEFAULT_MAX_RATE_LIMIT_RETRIES,
                rate_limit_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_BACKOFF_MS,
                rate_limit_max_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_MAX_BACKOFF_MS,
                degrade_on_rate_limit: false,
            }),
            auth: crate::auth::AuthContext {
                agent_id: "agent".into(),
                subject_id: "subject".into(),
                model: None,
                llm_base_url: None,
            },
        }
    }

    fn context(tools: Arc<ToolRegistry>) -> ToolContext {
        let mut ctx = ToolContext::new(tools, Arc::new(Semaphore::new(2)));
        ctx.session_id = "session-1".into();
        ctx.turn_id = 7;
        ctx.subject_id = "subject-1".into();
        ctx.metadata.insert("acme/context".into(), json!("ctx-1"));
        ctx
    }

    struct AsyncResolver {
        url: String,
    }

    #[async_trait::async_trait]
    impl EndpointResolver for AsyncResolver {
        async fn resolve(&self, agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError> {
            // An implementation awaits its internal HTTP lookup here.
            tokio::time::sleep(Duration::from_millis(1)).await;
            if agent.agent_id == "agent" {
                Ok(vec![McpEndpoint {
                    url: self.url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: None,
                }])
            } else {
                Err(McpError::Resolver(format!(
                    "unknown agent {}",
                    agent.agent_id
                )))
            }
        }
    }

    async fn modern_handler(
        State(recorded): State<Arc<Mutex<Recorded>>>,
        headers: HeaderMap,
        Json(request): Json<Value>,
    ) -> Response {
        {
            let mut recorded = recorded.lock().unwrap();
            recorded.requests.push(request.clone());
            recorded.auth.push(
                headers
                    .get("authorization")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_string(),
            );
        }
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        if method.starts_with("notifications/") {
            return StatusCode::ACCEPTED.into_response();
        }
        let result = match method {
            "server/discover" => json!({
                "resultType": "complete",
                "supportedVersions": ["2026-07-28"],
                "capabilities": {"tools": {}, "resources": {}},
                "_meta": {
                    "io.modelcontextprotocol/serverInfo": {
                        "name": "mock-modern",
                        "version": "1.0.0"
                    }
                },
                "ttlMs": 0,
                "cacheScope": "private"
            }),
            "tools/list" => json!({
                "resultType": "complete",
                "tools": [tool("echo", "echo text"), tool("context_tool", "returns context")],
                "ttlMs": 0,
                "cacheScope": "private"
            }),
            "resources/read" => json!({
                "resultType": "complete",
                "contents": [{
                    "uri": "skills://index",
                    "mimeType": "text/markdown",
                    "text": "# Available Skills\n\n- `demo-skill` — Demo skill"
                }],
                "ttlMs": 0,
                "cacheScope": "private"
            }),
            "tools/call" => {
                let name = request["params"]["name"].as_str().unwrap_or_default();
                let text = if name == "context_tool" {
                    "context returned by tool"
                } else {
                    "echo:ok"
                };
                json!({
                    "resultType": "complete",
                    "content": [{"type": "text", "text": text}],
                    "isError": false
                })
            }
            _ => json!({"resultType": "complete"}),
        };
        (
            StatusCode::OK,
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result,
            })),
        )
            .into_response()
    }

    async fn spawn_modern_mock() -> (String, Arc<Mutex<Recorded>>) {
        let recorded = Arc::new(Mutex::new(Recorded::default()));
        let agent = axum::Router::new()
            .route("/mcp", post(modern_handler))
            .with_state(recorded.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, agent).await.unwrap() });
        (format!("http://{addr}/mcp"), recorded)
    }

    #[tokio::test]
    async fn modern_server_context_resource_is_injected_into_system_prompt() {
        let (url, recorded) = spawn_modern_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: Some(McpContextSource::Resource {
                        uri: "skills://index".into(),
                    }),
                }])
            }),
            Duration::from_secs(60),
        );
        let registry = factory.build(&binding()).await.unwrap();
        assert!(registry.get("echo").is_some());
        assert_eq!(registry.prompt_sections().len(), 1);
        let prompt = registry.compose_system_prompt("base prompt");
        assert!(prompt.starts_with("base prompt\n\nMCP server context:\n"));
        assert!(prompt.contains("demo-skill"));

        let methods: Vec<String> = recorded
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter_map(|request| request["method"].as_str().map(str::to_string))
            .collect();
        assert_eq!(methods.first().map(String::as_str), Some("server/discover"));
        assert!(!methods.iter().any(|method| method == "initialize"));
        assert!(methods.iter().any(|method| method == "resources/read"));
    }

    #[tokio::test]
    async fn modern_server_context_tool_is_supported_as_fallback() {
        let (url, _recorded) = spawn_modern_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: Some(McpContextSource::Tool {
                        name: "context_tool".into(),
                    }),
                }])
            }),
            Duration::from_secs(60),
        );
        let registry = factory.build(&binding()).await.unwrap();
        let prompt = registry.compose_system_prompt("base");
        assert!(prompt.contains("context returned by tool"));
    }

    #[tokio::test]
    async fn auto_lifecycle_falls_back_to_legacy_initialize() {
        let (url, recorded) = spawn_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: None,
                }])
            }),
            Duration::from_secs(60),
        );
        let registry = factory.build(&binding()).await.unwrap();
        assert_eq!(registry.openai_specs().len(), 3);
        let methods: Vec<String> = recorded
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter_map(|request| request["method"].as_str().map(str::to_string))
            .collect();
        assert!(methods.iter().any(|method| method == "server/discover"));
        assert!(methods.iter().any(|method| method == "initialize"));
    }

    #[tokio::test]
    async fn async_endpoint_resolver_is_awaited() {
        let (url, _) = spawn_mock().await;
        let factory = McpToolFactory::new(Arc::new(AsyncResolver { url }));
        let registry = factory.build(&binding()).await.unwrap();
        assert_eq!(registry.openai_specs().len(), 3);
    }

    #[tokio::test]
    async fn lists_and_calls_tools_with_bearer_and_session_meta() {
        // Reserved `_meta` includes session_id, turn_id and subject_id.
        let (url, recorded) = spawn_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: None,
                }])
            }),
            Duration::from_secs(60),
        );
        let registry = factory.build(&binding()).await.unwrap();
        let specs = registry.openai_specs();
        let names: Vec<_> = specs
            .iter()
            .map(|s| s["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["echo", "fail", "slow"]);

        let ctx = context(Arc::new(registry.clone()));
        let tool = registry.get("echo").unwrap();
        let output = tool
            .execute(json!({ "text": "hello" }), &ctx, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(output.text, "echo:hello");

        let recorded = recorded.lock().unwrap();
        assert!(recorded.auth.iter().all(|value| value == "Bearer secret"));
        let call = recorded
            .requests
            .iter()
            .find(|request| request["method"] == "tools/call")
            .expect("tools/call was sent");
        assert_eq!(call["params"]["_meta"]["session_id"], json!("session-1"));
        assert_eq!(call["params"]["_meta"]["turn_id"], json!(7));
        assert_eq!(call["params"]["_meta"]["subject_id"], json!("subject-1"));
        assert_eq!(call["params"]["_meta"]["acme/context"], json!("ctx-1"));
    }

    #[tokio::test]
    async fn caches_tool_catalog_and_maps_error_results() {
        let (url, recorded) = spawn_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: None,
                }])
            }),
            Duration::from_secs(60),
        );
        let first = factory.build(&binding()).await.unwrap();
        let second = factory.build(&binding()).await.unwrap();
        assert_eq!(first.openai_specs().len(), 3);
        assert_eq!(second.openai_specs().len(), 3);
        let lists = recorded
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter(|request| request["method"] == "tools/list")
            .count();
        assert_eq!(lists, 1, "catalog is cached per endpoint");

        let ctx = context(Arc::new(second.clone()));
        let output = second
            .get("fail")
            .unwrap()
            .execute(json!({}), &ctx, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(output.text, "error: boom");
    }

    #[tokio::test]
    async fn cancellation_aborts_a_slow_call() {
        let (url, _) = spawn_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
                    context: None,
                }])
            }),
            Duration::from_secs(60),
        );
        let registry = factory.build(&binding()).await.unwrap();
        let ctx = context(Arc::new(registry.clone()));
        let cancellation = CancellationToken::new();
        let task = cancellation.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            task.cancel();
        });
        let started = Instant::now();
        let err = registry
            .get("slow")
            .unwrap()
            .execute(json!({}), &ctx, &cancellation)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
