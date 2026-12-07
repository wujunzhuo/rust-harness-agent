# harness-agent

一个**最小可用**的服务端通用 agent，使用 Rust 实现，通过 **WebSocket** 接入
[Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 协议栈：[`agent-client-protocol`](https://crates.io/crates/agent-client-protocol) +
  [`agent-client-protocol-http`](https://crates.io/crates/agent-client-protocol-http)（官方 Rust SDK）
- 传输：`/acp` 端点，支持 WebSocket 升级（同时支持 HTTP/SSE，`DELETE` 关闭连接），`/health` 健康检查
- 每个 session 在内存中维护消息历史（user/assistant/tool），支持多轮连续对话
- agent loop 在服务端执行：流式调用 OpenAI 兼容 LLM → 流式回推
  `session/update`（`agent_message_chunk`）→ **并行**执行模型请求的工具 →
  结果作为 tool 消息回灌继续推理，直到无 tool_calls（上限 8 轮）
- 内置 [pi 风格](https://github.com/earendil-works/pi)四工具：`read` / `write` /
  `edit` / `bash`，服务端直接执行，**无权限审批流程**
- 工具进度通过 ACP 标准 `session/update` 的 `tool_call` / `tool_call_update`
  推送（含状态、标题、kind、diff、locations），客户端 SDK 可直接渲染
- `session/cancel` 通过 `tokio_util::sync::CancellationToken` 中断流式请求与
  在途工具（bash 子进程随之被杀），并以 `stopReason: "cancelled"` 收尾
  （ACP 规范要求取消不报错误）

## 方法支持矩阵

| 方法 | 行为 |
|------|------|
| `initialize` | 返回协议版本 `1`；`agentCapabilities`: `loadSession: false`、`promptCapabilities` 全 `false`（image/audio/embeddedContext）、`authMethods: []` |
| `session/new` | 创建内存 session，返回 `sessionId`（UUID v4）；忽略 `cwd`/`mcpServers`（工具工作目录为 app 级 `HARNESS_WORKDIR`） |
| `session/prompt` | 后台任务执行一轮：追加 user 消息 → 按 token 预算裁剪上下文 → 流式 LLM → 逐分片发送 `agent_message_chunk` → （如有工具调用）并行执行、推送 `tool_call`/`tool_call_update`、结果回灌 → 结束返回 `stopReason`（`end_turn` / `cancelled` / `max_turn_requests`）或映射后的 JSON-RPC 错误 |
| `session/cancel` | 触发在途轮次的 CancellationToken；流与在途工具被中断，`session/prompt` 回 `stopReason: "cancelled"` |
| 其他方法 | 未注册，SDK 自动回 `Method not found`（与声明的能力一致） |

## 内置工具（参照 pi 设计）

| 工具 | 参数（JSON Schema） | 行为 |
|------|--------------------|------|
| `read` | `path`（必填）、`offset`、`limit` | 读文本文件，返回带 1-based 行号的内容；行数（默认 2000）/字符（100K）双截断；拒绝目录、二进制与 >10MB 文件 |
| `write` | `path`、`content`（必填） | 写文件，自动创建父目录；覆盖时保留旧内容用于 diff 渲染 |
| `edit` | `path`、`old_text`、`new_text`（必填） | 精确替换：`old_text` 必须**恰好匹配一处**（0 处或多处均报错，不盲改） |
| `bash` | `command`（必填） | `bash -c` 子进程执行，cwd 为工作目录；返回 `exit_code` + 分标签的 stdout/stderr（各 30K 字符截断） |

工具循环：

- 同一条 assistant 消息里的多个 `tool_calls` 相互独立，**并行执行**
  （`join_all` fan-out），结果按调用顺序回灌为 tool 消息，再调 LLM，
  直到无 tool_calls；上限 `MAX_TOOL_ITERATIONS = 8` 轮
- 每个调用受 `TOOL_TIMEOUT_SECS` 约束；超时/取消通过 drop 执行 future 实现，
  bash 子进程经 `kill_on_drop` 被杀
- 工具失败（未知工具、参数错误、超时、命令非零退出）回灌为 `error: ...`
  文本供模型自我修正，**不算协议错误**，轮次继续
- 进度推送：调用开始发 `tool_call`（`in_progress`，含 name/kind/title/
  `raw_input`/`locations`），结束发 `tool_call_update`（`completed`/`failed`，
  内容按结果渲染为 text 或 **diff**，附 `raw_output`）

自定义工具：实现 `tools::Tool`（`name` / `description` / `input_schema` /
`async execute(args, ctx)`）并注册进 `ToolRegistry`。`ToolRegistry` **按 app
隔离**——`build_agent` 为每个连接构造独立的注册表，互不影响；测试与嵌入方可用
`build_agent_with_app` 注入自定义工具集（`EchoTool` 为最小示例）。

> **安全提示**：工具在服务端以 agent 进程自身权限直接执行，无审批、无沙箱。
> `bash` 可执行任意命令；`read`/`write`/`edit` 可触达服务端文件系统任意路径
> （相对路径按 `HARNESS_WORKDIR` 解析）。仅在内网/受信环境运行，对外暴露请
> 自行加容器/权限隔离。

## 错误映射

LLM/超时/限流等错误映射为 JSON-RPC 错误对象；除错误码外，每个错误都携带稳定的
`data.reason` 判别子，客户端 SDK 可据此识别（错误码变化也不影响匹配）：

| 场景 | code | `data.reason` | 附加 data |
|------|------|---------------|-----------|
| 供应商限流（HTTP 429） | `-32020` | `rate_limited` | `retryAfterMs`（如有 `Retry-After` 头） |
| LLM 请求超时 | `-32021` | `timeout` | — |
| 供应商鉴权失败（401/403） | `-32023` | `llm_auth` | — |
| 其他 LLM 错误（5xx/网络/坏流） | `-32022` | `llm_error` | `status`（如有 HTTP 状态码） |
| session 不存在 | `-32002` | `session_not_found` | — |
| prompt 无文本内容 | `-32602` | `empty_prompt` | — |
| 该 session 已有轮次在途 | `-32024` | `turn_in_progress` | — |

## 上下文管理（v1）

- 按 token 预算保留**最近 N 轮**（一轮 = 一条 user 消息及其后续 assistant/tool 消息），
  更旧的轮次**整轮丢弃，不做压缩/摘要**
- 最新一轮无论多大都保留；系统提示词不占 session 历史、不参与裁剪
- token 为估算值（ASCII ≈ 4 字符/token，非 ASCII ≈ 1 字符/token，每条消息 +4 开销），
  v1 不引入分词器依赖

## 配置（环境变量，均有默认值）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HARNESS_BIND_ADDR` | `127.0.0.1:8080` | 监听地址 |
| `HARNESS_WORKDIR` | 进程当前目录 | 工具工作目录：相对路径解析根、bash 的 cwd |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容 API 根地址（自动拼 `/chat/completions`） |
| `LLM_API_KEY` | 空 | Bearer token；为空时调用会收到 `llm_auth` 类错误 |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `LLM_TIMEOUT_SECS` | `120` | 单次流式 LLM 请求的整体截止时间 |
| `TOOL_TIMEOUT_SECS` | `120` | 单次工具调用截止时间（超时杀死调用，bash 子进程一并终止） |
| `CONTEXT_TOKEN_BUDGET` | `8000` | 历史上下文 token 预算 |
| `CONTEXT_MAX_TURNS` | `16` | 最多保留的轮数 |
| `SYSTEM_PROMPT` | 内置编码 agent 提示词 | 系统提示词 |
| `RUST_LOG` | `harness_agent=info,...` | 日志过滤（tracing env-filter 语法） |

## 运行

```bash
cargo run   # 默认监听 127.0.0.1:8080

# 例：指向 DeepSeek / 任意 OpenAI 兼容网关
LLM_BASE_URL=https://api.deepseek.com/v1 \
LLM_API_KEY=sk-... \
LLM_MODEL=deepseek-chat \
cargo run
```

客户端连接 `ws://127.0.0.1:8080`（SDK 自动使用 `/acp` 路径）。任何 ACP 客户端
（如 Zed、官方 `HttpClient`）都可以直接接入。

## 测试

```bash
cargo test            # 47 个单元测试 + 6 个端到端测试
cargo clippy --all-targets
```

端到端测试（`tests/ws_flow.rs`）不依赖外部网络：起一个 mock OpenAI 兼容 SSE
服务器作为 LLM 后端，再用真实 ACP 客户端经 WebSocket 驱动 agent，覆盖
initialize 能力、流式分片、多轮历史、取消、限流错误映射、工具落盘回灌、
`tool_call`/`tool_call_update` 推送与多工具并行 fan-out。

## 目录结构

```
src/
  main.rs     服务入口（axum + AcpHttpServer，优雅退出）
  agent.rs    ACP v1 handler 接线 + AgentState/AppContext（按 app 隔离）
  turn.rs     agent 轮次循环（流式 + 工具并行 fan-out + 取消/超时竞争 + ACP 工具进度推送）
  llm.rs      OpenAI 兼容流式客户端（SSE 解析、错误分类）
  tools.rs    Tool trait（name/description/JSON Schema/execute）+ AppContext + 按 app 隔离的 ToolRegistry
  builtin.rs  内置工具：read / write / edit / bash（pi 风格）
  session.rs  进程内 SessionStore（历史 + CancellationToken）
  context.rs  ChatMessage 模型、token 估算、按预算裁剪
  config.rs   环境变量配置
  error.rs    AgentError → JSON-RPC 错误映射
tests/
  ws_flow.rs  端到端 WebSocket 协议测试
```

## v1 边界（有意不做）

- 无 session 持久化（`loadSession: false`），进程重启即丢失
- 无上下文压缩/摘要，超预算的旧轮次直接丢弃
- 每个 session 同时只允许一轮（并发 prompt 回 `turn_in_progress`）
- 工具无权限审批、无沙箱：bash 直接子进程执行，文件工具无路径限制
  （见上文安全提示）；工作目录为 app 级环境变量，不随 `session/new` 的 `cwd` 变化
- 工具超时为全局统一值（`TOOL_TIMEOUT_SECS`），不支持按调用覆盖
- 无鉴权（`authMethods: []`）；对外暴露请自行加反向代理/认证层
- 取消或失败的轮次不写入部分 assistant 输出（user 消息保留，下一轮可续）