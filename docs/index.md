# harness-agent Agent Guides

You are an agent integrating or operating the `harness-agent` engine. These guides are instructions for agents, not a human manual: reuse context, avoid asking for known values, verify changes, and never expose credentials.

The top-level [README](../README.md) remains a human design overview. These docs define contracts, state machines, and stop conditions. Generate commands from the API/type definitions; this guide set is not a script library.

Hosts can mount `harness_agent::docs::router()` to serve these guides as `text/markdown` at `/docs`, `/docs/index.md`, and the per-guide paths. The web demo mounts it automatically.

## Guides

- [Conventions](conventions.md) — read first: terminology, identity, errors, verification, stop conditions, security boundaries.
- [AG-UI streaming](ag-ui-streaming.md) — SSE frame rules, event order, event field contract, heartbeat, limitations of `RUN_ERROR` and `usage`.
- [Client integration](client-integration.md) — mount and call `/v1/turn`, `/v1/turn/cancel`, `/v1/turn/close`; host responsibilities.
- [Deployment and configuration](deployment-config.md) — `config.yaml`, limits, CORS, model/context defaults, library vs demo vs external routes.
- [MCP bridge](mcp-bridge.md) — outbound MCP tools, context injection, reserved metadata, external session-store contract.
- [Root README](../README.md) — architecture and library-use overview.

## Typical flows

- **You are adding the engine to a service:** read Conventions → Client integration → Deployment → MCP bridge as needed.
- **You are building an AG-UI client:** read Conventions → AG-UI streaming → Client integration.
- **You are debugging a turn:** read Conventions § Errors and verification, then AG-UI streaming for stream semantics.
- **You are configuring a host:** read Deployment and MCP bridge. The web demo is an example, not the production contract.

## Scope boundary

The library exposes only `/v1/turn`, `/v1/turn/cancel`, and `/v1/turn/close` through `turn::http::router`. The `web-demo` example adds `/health`, `/`, static assets, and `/api/*`. The HTTP session store protocol in `src/store/http.rs` is a contract that an **external backend** implements for the engine; it is not a route this service serves. Do not mix these three surfaces.
