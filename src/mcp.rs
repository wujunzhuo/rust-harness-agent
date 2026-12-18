//! MCP-backed tools.
//!
//! This module is a thin adapter over the official `rmcp` client: it resolves
//! an endpoint + credential for each agent, lists the remote tools once per
//! cache window, and exposes each of them as a [`crate::tool::Tool`]. No
//! space, key and skill handling lives here — the caller
//! supplies an [`EndpointResolver`] closure for that.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::http::{HeaderName, HeaderValue};
use rmcp::{
    ClientLifecycleMode, ClientServiceExt,
    model::{
        CallToolRequestParams, ClientCapabilities, ClientConfig, ContentBlock, Implementation,
        JsonObject, RequestMetaObject, Tool as McpToolDef,
    },
    service::{RoleClient, RunningService},
    transport::{
        StreamableHttpClientTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::{Value, json};

use crate::error::{McpError, ToolError};
use crate::tool::{AgentBinding, AgentContext, Tool, ToolFactory, ToolRegistry, ToolResult};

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
}

/// Resolves the MCP endpoint for an agent. Implementations do this by
/// looking up their own binding/credential store (typically over HTTP); the
/// agent never sees how that mapping works.
#[async_trait]
pub trait EndpointResolver: Send + Sync {
    async fn resolve(&self, agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError>;
}

/// Resolver that always returns the same set of endpoints.
#[derive(Clone)]
pub struct StaticEndpoints {
    endpoints: Vec<McpEndpoint>,
}

impl StaticEndpoints {
    pub fn new(endpoints: Vec<McpEndpoint>) -> Self {
        Self { endpoints }
    }
}

#[async_trait]
impl EndpointResolver for StaticEndpoints {
    async fn resolve(&self, _agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError> {
        Ok(self.endpoints.clone())
    }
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
        let service = ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("harness-agent", env!("CARGO_PKG_VERSION")),
        )
        .serve_with_lifecycle(transport, ClientLifecycleMode::Initialize)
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
        ctx: &AgentContext,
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
        // tool cannot spoof the session or subject identity.
        for (key, value) in &ctx.metadata {
            meta.insert(key.clone(), value.clone());
        }
        if !ctx.subject_id.is_empty() {
            meta.insert("subject_id".to_string(), json!(ctx.subject_id));
        }
        if !ctx.session_id.is_empty() {
            meta.insert("session_id".to_string(), json!(ctx.session_id));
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
            parts.push(
                serde_json::to_string(&structured).unwrap_or_else(|_| structured.to_string()),
            );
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
}

/// Registers an MCP server's tools as local tools for each agent.
pub struct McpToolFactory {
    resolver: Arc<dyn EndpointResolver>,
    cache: Arc<Mutex<HashMap<(String, String, Vec<(String, String)>), CachedEndpoint>>>,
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
        );
        if let Some(entry) = self.cache.lock().unwrap().get(&key)
            && entry.fetched.elapsed() < self.ttl
        {
            return Ok(entry.clone());
        }
        let client = Arc::new(McpClient::connect(endpoint).await?);
        let specs = client.list_tools().await?;
        let entry = CachedEndpoint {
            fetched: Instant::now(),
            client,
            specs,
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

    #[tokio::test]
    async fn invalid_custom_header_fails_before_connecting() {
        let endpoint = McpEndpoint {
            url: "http://127.0.0.1:1/mcp".into(),
            token: "token".into(),
            headers: vec![("bad header".into(), "value".into())],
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
    use axum::http::HeaderMap;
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
            config: Arc::new(crate::config::AgentConfig {
                llm_base_url: "http://127.0.0.1:9/v1".into(),
                llm_api_key: String::new(),
                llm_model: Some("m".into()),
                llm_timeout: Duration::from_secs(5),
                tool_timeout: Duration::from_secs(2),
                turn_timeout: Duration::from_secs(10),
                context: crate::context::ContextConfig::default(),
                system_prompt: String::new(),
                max_tool_iterations: 4,
                max_concurrent_tool_calls: 2,
            }),
            auth: crate::auth::AuthContext {
                agent_id: "agent".into(),
                subject_id: "subject".into(),
                model: None,
                llm_base_url: None,
            },
        }
    }

    fn context(tools: Arc<ToolRegistry>) -> AgentContext {
        let mut ctx = AgentContext::with_execution(
            tools,
            Arc::new(crate::execution::SubprocessBackend),
            Arc::new(Semaphore::new(2)),
        );
        ctx.session_id = "session-1".into();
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
                }])
            } else {
                Err(McpError::Resolver(format!(
                    "unknown agent {}",
                    agent.agent_id
                )))
            }
        }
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
        let (url, recorded) = spawn_mock().await;
        let factory = McpToolFactory::with_ttl(
            Arc::new(move |_: &AgentBinding| {
                Ok(vec![McpEndpoint {
                    url: url.clone(),
                    token: "secret".into(),
                    headers: vec![],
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
