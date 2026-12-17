# harness-agent

服务端 agent 引擎，Rust 实现。对外是 **AG-UI 1.0 的 HTTP + SSE**；内部用追加式 DSH 事件存储会话历史。

## 设计

- 命名空间：`agent` → `subject` → `session`。JWT 由部署方签发，引擎只验签；`AuthContext` 传给 `AgentProfileResolver` 和工具工厂。
- `AgentProfile` 只描述一个 agent 的 LLM endpoint、模型、system prompt、凭据和会话是否持久；部署方实现 resolver 即可，不绑定存储实现。
- 引擎自带的 store 实现只有 SQLite、Memory、HTTP；Postgres 由部署方在 shim 里实现并通过 trait 接入。
- 上下文窗口和输出上限由 `ModelLimits` 提供，默认 `(128K, 4K)`，可用 `with_model_limits` 注入。
- 工具集和执行后端可替换：`ToolFactory` 生成工具注册表，`ExecutionBackend` 决定命令在哪跑；内置 `bash` 只在 `demo` feature 下编译。
- `mcp` 模块用 `rmcp` client 把 MCP 服务包装成本地工具。

## 接口

- `POST /v1/turn`：Bearer JWT + AG-UI `RunAgentInput`，返回 `text/event-stream` 的 AG-UI 事件流（`RUN_STARTED`、`TEXT_MESSAGE_*`、`REASONING_*`、`TOOL_CALL_*`、`RUN_FINISHED`/`RUN_ERROR`）。`threadId` 即会话 id；空则新建并在 `RUN_STARTED` 回填。
- `POST /v1/turn/close`：释放会话的进程内状态，不删除历史；部署方可通过 hook 清理外部资源。
- `GET /health`：健康检查。
- `POST /api/access_token`：仅 demo，用 agent key + subject 换 JWT。
- `GET /api/agent`、`POST /api/v1/chat/completions`：demo REST，Bearer JWT 鉴权。

## 存储

会话历史是追加事件 `{seq, time, type, data}`，`type` 含 `user/message`、`assistant/message`、`tool/call`、`tool/result`、`system/message`、`compaction/checkpoint`。写入用期望版本做 CAS；读取从最近的 checkpoint 之后开始。AG-UI 事件只是这些事实的流式投影，不是第二套存储格式。

## 扩展

部署方以库方式引用（建议 `default-features = false`）：

1. 实现 `AgentProfileResolver` 和 `TokenVerifier`；
2. 选择 `SessionStore`（SQLite / Memory / HTTP 或自定义）；
3. `ServerCtx::with_stores(...)` 后按需 `with_tool_factory` / `with_execution` / `with_model_limits` / `with_tool_metadata` / `with_session_close_hook`；
4. 调 `server::serve(ctx, bind_addr)`，或用 `server::build_router(ctx)` 自己 merge 路由。

## 运行 standalone demo

```bash
cp config.example.yaml config.yaml
cargo run -- serve
cargo run --bin web-demo -- --agent-key <key> --db-path <path>
```
