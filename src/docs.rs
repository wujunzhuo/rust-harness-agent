//! Public read-only routes for the agent-facing guides. Hosts can mount this
//! router to serve the repository documentation over HTTP.

use axum::Router;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;

const INDEX: &str = include_str!("../docs/index.md");
const CONVENTIONS: &str = include_str!("../docs/conventions.md");
const AG_UI_STREAMING: &str = include_str!("../docs/ag-ui-streaming.md");
const CLIENT_INTEGRATION: &str = include_str!("../docs/client-integration.md");
const DEPLOYMENT: &str = include_str!("../docs/deployment-config.md");
const MCP_BRIDGE: &str = include_str!("../docs/mcp-bridge.md");

/// Routes serving agent guides as `text/markdown`.
pub fn router() -> Router {
    Router::new()
        .route("/docs", get(index))
        .route("/docs/", get(index))
        .route("/docs/index.md", get(index))
        .route("/docs/conventions.md", get(conventions))
        .route("/docs/ag-ui-streaming.md", get(ag_ui_streaming))
        .route("/docs/client-integration.md", get(client_integration))
        .route("/docs/deployment-config.md", get(deployment))
        .route("/docs/mcp-bridge.md", get(mcp_bridge))
}

fn markdown_document(content: &'static str) -> Response {
    (
        [(header::CONTENT_TYPE, "text/markdown; charset=utf-8")],
        content,
    )
        .into_response()
}

async fn index() -> Response {
    markdown_document(INDEX)
}

async fn conventions() -> Response {
    markdown_document(CONVENTIONS)
}

async fn ag_ui_streaming() -> Response {
    markdown_document(AG_UI_STREAMING)
}

async fn client_integration() -> Response {
    markdown_document(CLIENT_INTEGRATION)
}

async fn deployment() -> Response {
    markdown_document(DEPLOYMENT)
}

async fn mcp_bridge() -> Response {
    markdown_document(MCP_BRIDGE)
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use tower::ServiceExt;

    use super::router;

    #[tokio::test]
    async fn docs_routes_serve_markdown() {
        for (path, marker) in [
            ("/docs", "# harness-agent Agent Guides"),
            ("/docs/", "# harness-agent Agent Guides"),
            ("/docs/index.md", "# harness-agent Agent Guides"),
            ("/docs/conventions.md", "# harness-agent Conventions"),
            ("/docs/ag-ui-streaming.md", "# AG-UI Streaming"),
            ("/docs/client-integration.md", "# Client Integration"),
            (
                "/docs/deployment-config.md",
                "# Deployment and Configuration",
            ),
            ("/docs/mcp-bridge.md", "# MCP Bridge"),
        ] {
            let response = router()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(
                response.headers()[header::CONTENT_TYPE],
                "text/markdown; charset=utf-8",
                "{path}"
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(body.contains(marker), "{path}");
        }
    }
}
