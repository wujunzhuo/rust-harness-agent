# harness-agent

多租户服务端 agent，Rust 实现，通过 WebSocket 提供 ACP v1。

## 设计

- 三层命名空间：`agent`（服务端租户）→ `subject`（租户的终端用户，对 Rust 透明的 opaque 身份）→ `session`（会话）
- 身份与配置由租户自己的服务掌管：它用私钥签 JWT（`sub` / `agent_id` / `iss` / `aud`，可附带 `model` 与 `llm_base_url`），agent 只用公钥验签；验签后的 `AuthContext` 会传给 `AgentProfileResolver` 和工具工厂。每个 agent 的 LLM key 永远留在租户服务端，agent 不落自己的 agent 表
- `model` 可省略：省略时不发送 `model` 字段，由 LLM 服务端自选；`llm_base_url` 可指向客户自带 endpoint。`AgentProfile.llm_model` 为 `Option<String>`，空值视为未指定
- 上下文窗口和输出上限不再从 `/v1/models` 探测（标准接口不返回这些字段），统一由 `ModelLimits` 接口提供。默认实现返回 `(128K, 4K)`；部署可通过 `ServerCtx::with_model_limits` 注入按模型的查找表
- 部署时把本项目当库引用并用 `default-features = false`：实现一个 `AgentProfileResolver`（`profile_by_id(&AuthContext)`，调租户服务的内部接口），给 `ServerCtx::with_stores` 显式传入 `AsymmetricVerifier` 和 session store，再调 `server::serve()`。这样编译产物里没有 `api` 模块、HMAC 签发和本地 agent 表，只有 ACP 和 `/health`；`POST /api/access_token` 只属于 standalone demo
- standalone demo 仍用本地 SQLite agent 表和 `create-agent`；浏览器只拿 JWT 连接 ACP
- 一条 WebSocket 可同时拥有多个 session；同一个 session 仍只允许一条连接占用
- 会话按创建顺序展示；agent 行的 `persistent_session` 是布尔值，默认 false（临时会话，内存存储、随连接断开清理），置 true 则会话持久化到 SQLite。远程导出/清理由外部任务处理，不在 agent 内实现
- 工具执行、token 预算、上下文压缩和摘要 checkpoint 都在服务端完成
- 工具集和执行后端都可替换：`ToolFactory` 按连接生成工具注册表，`ExecutionBackend` 决定命令在哪跑。`with_stores` 默认不注册任何工具；内置 bash 只在 `demo` feature 下编译并由 demo 构造器注册。部署侧用 `with_tool_factory` / `with_execution` 注入自己的沙箱或外部运行时
- `mcp` 模块用官方 `rmcp` client 把任意 MCP 服务的工具包装成本地工具：部署侧只需提供 `agent_id → (endpoint, token)` 的 resolver；`tools/list` 按 endpoint 缓存，调用时透传 `session_id` 并响应取消

## 接口

- `/acp`：ACP v1 WebSocket（也支持 HTTP/SSE 与 `DELETE`）
- `/health`：健康检查
- `POST /api/access_token`：demo 专用，用 agent API key + subject 换 JWT；生产环境未启用
- `GET /api/agent`：Bearer JWT 返回 agent 表里的请求模型名、`contextModelWindow`（NULL 表示自动发现）和 `contextMaxOutputTokens`，供页面标题栏展示
- `POST /api/v1/chat/completions`：OpenAI 兼容的无状态透传代理，Bearer JWT 选择 agent；请求体原样转发（仅在缺少 `model` 时补上服务端记录的值），响应含 SSE 原样回传，不写库

浏览器 demo 由 `web-demo` bin 提供（无 Python 依赖）：静态页面、同源的 `/api/config`
（返回 wsUrl）、`/api/access_token`、`/api/agent` 与 `/api/v1/chat/completions`，以及 ACP
端点都在同一个进程里。agent-key 只留在该进程，浏览器通过 cookie subject 换取短期 JWT。

## 功能

- ACP：`initialize`、`authenticate`、`session/new`、`session/list`、`session/load`、
  `session/prompt`、`session/cancel`、`session/delete`
- 流式回复、推理块、工具调用卡片、取消
- 上下文：精确 token 计数，超预算时依次省略旧工具结果、摘要压缩、硬裁剪
- 内置 `bash` 工具，同一消息里的多个工具调用并行执行
- 前端多会话分 pane 渲染；会话标题由一次补全生成并只存本地，空会话显示「新会话」
- 页面自动使用 `/api/config` 返回的 wsUrl 连接，失败每 5 秒重连
- 可在输入框填图片 URL，以 ACP image block 发给模型；URL 存入事件日志并在回放时渲染
- 最新回复下方显示 provider 报告的 model 与 token 用量（标准 ACP `usage` 字段；provider 未返回则不显示）

## 配置与运行

```bash
cp config.example.yaml config.yaml
cargo run -- serve
# 另一个终端（同一个 dbPath；agent-key 由 create-agent 生成）
cargo run --bin web-demo -- --agent-key <API key> --db-path <dbPath>
```

创建 agent 使用 `create-agent` 子命令

## 测试

```bash
cargo test
cargo clippy --all-targets
```

## License

Apache-2.0（见 `LICENSE`；第三方声明见 `THIRD_PARTY_NOTICES.md`）。
