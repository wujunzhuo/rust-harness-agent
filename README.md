# harness-agent

一个最小可用的多租户服务端 agent，Rust 实现，通过 WebSocket 接入
[Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 官方 Rust SDK：`agent-client-protocol` + `agent-client-protocol-http`
- 传输：`/acp`（WebSocket；同一端点也支持 HTTP/SSE 和 `DELETE` 关闭），`/health` 健康检查
- 多租户：一个端点服务多个 app，用 ACP 原生 `authenticate` 绑定 app API key
- 租户 app 和 session 都存在同一个 SQLite 文件里：app 表在每次认证时重读（热加载），
  session 按 `(app_id, session_id)` 隔离，ID 为无连字符的 UUID v7；历史、摘要
  checkpoint 落库，断线和进程重启后（默认 7 天内）都能凭 id 续聊
- 服务端 agent loop：流式 LLM → 并行执行工具 → 结果回灌，直到最终回复
- 工具执行后端通过 `ExecutionBackend` 注入，默认 `SubprocessBackend` 仅供演示；可扩展为容器/远程沙箱服务
- 取消时尽快停止工具执行；turn 未完全退出前 session 仍拒绝新 prompt；turn id 在 session 内单调递增并随每条消息落库
- 精确 token 预算、摘要 checkpoint、大窗口流式请求
- 内置 `bash`

## 协议

标准 ACP v1，不扩展方法。用到的标准方法：

- `initialize` / `authenticate`（`app-api-key`，API key 放在 `_meta.apiKey`）
- `session/new` / `session/prompt` / `session/cancel`

其余方法未注册，SDK 返回 `Method not found`。除 `initialize` / `authenticate`
外的 session 方法在认证前返回 `auth_required`。工具进度使用标准的
`tool_call` / `tool_call_update`；模型推理（`reasoning_content` 等）作为标准
`agent_thought_chunk` 推送，不写入历史；取消以 `stopReason: "cancelled"` 收尾。

错误只使用标准 JSON-RPC/ACP 码，`data.reason` 给出稳定判别子（如
`invalid_api_key`、`session_in_use`、`timeout`、`turn_in_progress`、
`context_overflow`）。

会话同时只属于一个连接，且连接与 session 一一绑定：`authenticate` 可在
`_meta.sessionId` 里请求续用已有 session；若它仍被其他连接占用，返回
`session_in_use`，客户端应改走 `session/new` 新建会话（需要延续上下文时由客户端
自己带上）。绑定后 `session/prompt` / `session/cancel` 必须带同一个 sessionId，
否则分别返回 `session_already_bound` / 被忽略；`session/new` 会显式把绑定换成新
会话并释放旧占用。连接断开会释放占用，之后别的连接才能接管。占用表是进程内的，
服务重启后所有占用自然释放。

## 配置

服务只有一个 YAML 文件 `config.yaml`（示例 `config.example.yaml`）：

- `bindAddr`：监听地址
- `dbPath`：SQLite 文件路径，app 表、会话历史、checkpoint 都在里面；父目录自动创建
- `sessionTtlSecs`：空闲会话的保留期，默认 7 天（604800 秒），GC 每 60 秒清理

`config.yaml` 和 `data/` 已在 `.gitignore` 中忽略。

## 添加 app

app 以 JSON 存在 `dbPath` 指向的数据库的 `apps` 表里，用脚本添加：

```bash
python3 scripts/add_app.py data/sessions.db local dev-api-key \
    https://api.deepseek.com/v1 deepseek-chat --llm-api-key sk-... \
    --context-json '{"modelWindow":131072,"maxOutputTokens":8192}'
```

字段（camelCase，省略即用默认值；未知字段会在加载时报错）：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `id` / `apiKey` | 必填 | 租户标识 / `authenticate` 用的 API key，各自唯一 |
| `llm.baseUrl` / `llm.model` | 必填 | OpenAI 兼容端点（不含 `/chat/completions`）/ 模型名 |
| `llm.apiKey` | 空 | Bearer token |
| `llm.timeoutSecs` | 120 | 单次 LLM 请求的整体截止时间（含建连、响应头、流） |
| `toolTimeoutSecs` | 120 | 单次工具调用超时 |
| `maxToolIterations` | 32 | 一轮内 LLM/工具往返上限 |
| `maxConcurrentToolCalls` | 4 | 单 app 同时执行的工具数 |
| `context.modelWindow` | 32768 | 模型上下文窗口（token） |
| `context.maxOutputTokens` | 4096 | 给回复预留的 token |
| `context.safetyMarginTokens` | 512 | 窗口余量 |
| `context.tokenBudget` | 自动 | 显式历史软预算 |
| `context.maxTurns` | 64 | 保留的用户轮次 |
| `context.compressAtRatio` / `compressAtTokens` | 0.8 / 无 | 压缩触发阈值 |
| `context.summaryTargetRatio` / `summaryMaxTokens` | 0.6 / 1024 | 压缩目标与摘要上限 |
| `context.tokenizer` | `cl100k_base` | 可选 `o200k_base`、`p50k_base`、`r50k_base` |
| `systemPrompt` | 内置通用 agent 提示词（仅有 bash） | 系统提示 |

`--extra-json` 可以合并任意顶层字段（如 `toolTimeoutSecs`），`--system-prompt-file`
从文件读取系统提示。app 表在每次 `authenticate` 时重读，改完下一连接即生效。

## 运行

```bash
cp config.example.yaml config.yaml      # 设置 dbPath 等
python3 scripts/add_app.py ...           # 添加一个 app
cargo run                               # 默认 127.0.0.1:8080
```

客户端连接 `ws://127.0.0.1:8080/acp`，依次 `initialize`、`authenticate`，
然后 `session/new` / `session/prompt`。`GET /health` 返回 `ok`。

## 工具

- `bash`：`bash -c`，每次调用都在自己的临时目录里运行，返回 exit code 和
  stdout/stderr；工作目录调用结束即删除，不跨调用保留。需要跨轮次引用的文件请
  放到客户端自己的 blob 存储

同一条 assistant 消息里的多个工具调用并行执行，最多 `maxConcurrentToolCalls` 个同时执行（app 级配置，默认 4）；单条模型回复最多接受 64 个调用；单轮工具循环上限 `maxToolIterations`（默认 32）。工具无审批、无沙箱，仅适合内网或受信环境。

## 上下文

- `tiktoken-rs` 精确计数，按 app 配置模型窗口和 token 预算
- 超预算时依次：在 prompt 中省略最旧工具结果 → 摘要压缩旧轮次（session 级
  checkpoint）→ 硬裁剪；SQLite 中的原始历史不变
- 系统提示和最新一轮永不被静默截断；放不下时返回 `context_overflow`
- 请求体按消息逐条流式拼装，支持 128k+ 上下文

## 存储

持久化通过 `Store` trait 抽象，`SqliteStore` 是当前唯一实现（单写入线程、
FIFO、退出时 drain）。以后换后端只需实现该 trait，不需要改 session / app 逻辑。

三个表：`apps`（app 配置）、`sessions`（checkpoint + `last_seen_ms`）、`messages`。
`messages` 每行是一条消息，列有 `app_id`、`session_id`、`turn_id`、`seq`、
`role`（`system` / `developer` / `user` / `assistant` / `tool`）、`content`、
`tool_calls`（JSON 数组）、`tool_call_id`、`tool_name`、`created_at`、`model`。
其中 `turn_id` 是 session 内从 1 递增的轮次号，同一轮的用户消息、工具调用、
工具结果和最终回复共用它；`seq` 才是消息顺序号；`created_at` 是 ISO-8601 UTC
文本（如 `2026-12-10T03:04:05.123Z`）。`model` 是这条消息对应的模型名：
user / tool 等请求侧消息记请求的模型名，assistant 消息记 provider 在 SSE 响应中
报告的模型名；未报告或未写入时为 NULL，不做回退。
压缩/裁剪只影响发给模型的 prompt，库里的原始消息不变。

旧版 `messages` 表（只有 `json` 列）不会自动迁移：升级前需手工删除它，
`sessions` / `apps` 表保留。

## Web 演示页

`web/index.html` 是独立的纯前端页（无构建步骤），支持流式 Markdown、可折叠的
推理过程、可展开/收起的工具调用卡片和取消。session id 和轻量 transcript 存在
`sessionStorage`（按标签页隔离，不跨窗口共享），断线自动重连并重新接入原会话；
刷新页面也会自动重接。直接打开，或：

```bash
python3 web/serve.py   # http://localhost:8000，带 /health
```

## 测试

```bash
cargo test
cargo clippy --all-targets
```

端到端测试使用 mock OpenAI SSE 服务器和真实 ACP 客户端，覆盖认证、多租户隔离、
流式、取消、工具并行、摘要压缩、断线续聊和重启恢复。
