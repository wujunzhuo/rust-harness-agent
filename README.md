# harness-agent

一个**最小可用**的服务端通用 agent，使用 Rust 实现，通过 **WebSocket** 接入
[Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 协议栈：[`agent-client-protocol`](https://crates.io/crates/agent-client-protocol) +
  [`agent-client-protocol-http`](https://crates.io/crates/agent-client-protocol-http)（官方 Rust SDK）
- 传输：`/acp` 端点，支持 WebSocket 升级（同时支持 HTTP/SSE，`DELETE` 关闭连接），`/health` 健康检查
- 每个 session 在内存中维护消息历史（user/assistant/tool），支持多轮连续对话
- agent loop 在服务端执行：流式调用 OpenAI 兼容 LLM → 流式回推
  `session/update`（`agent_message_chunk`）→ 执行模型请求的工具 → 结果回灌继续推理
- `session/cancel` 通过 `tokio_util::sync::CancellationToken` 中断流式请求，
  并以 `stopReason: "cancelled"` 收尾（ACP 规范要求取消不报错误）

## 方法支持矩阵

| 方法 | 行为 |
|------|------|
| `initialize` | 返回协议版本 `1`；`agentCapabilities`: `loadSession: false`、`promptCapabilities` 全 `false`（image/audio/embeddedContext）、`authMethods: []` |
| `session/new` | 创建内存 session，返回 `sessionId`（UUID v4）；忽略 `cwd`/`mcpServers` |
| `session/prompt` | 后台任务执行一轮：追加 user 消息 → 按 token 预算裁剪上下文 → 流式 LLM → 逐分片发送 `agent_message_chunk` → （如有工具调用）执行并回灌 → 结束返回 `stopReason`（`end_turn` / `cancelled` / `max_turn_requests`）或映射后的 JSON-RPC 错误 |
| `session/cancel` | 触发在途轮次的 CancellationToken；流被中断，`session/prompt` 回 `stopReason: "cancelled"` |
| 其他方法 | 未注册，SDK 自动回 `Method not found`（与声明的能力一致） |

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
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容 API 根地址（自动拼 `/chat/completions`） |
| `LLM_API_KEY` | 空 | Bearer token；为空时调用会收到 `llm_auth` 类错误 |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `LLM_TIMEOUT_SECS` | `120` | 单次流式 LLM 请求的整体截止时间 |
| `CONTEXT_TOKEN_BUDGET` | `8000` | 历史上下文 token 预算 |
| `CONTEXT_MAX_TURNS` | `16` | 最多保留的轮数 |
| `SYSTEM_PROMPT` | 内置简洁助手提示词 | 系统提示词 |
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
cargo test            # 31 个单元测试 + 5 个端到端测试
cargo clippy --all-targets
```

端到端测试（`tests/ws_flow.rs`）不依赖外部网络：起一个 mock OpenAI 兼容 SSE
服务器作为 LLM 后端，再用真实 ACP 客户端经 WebSocket 驱动 agent，覆盖
initialize 能力、流式分片、多轮历史、取消、限流错误映射与工具调用回环。

## 目录结构

```
src/
  main.rs     服务入口（axum + AcpHttpServer，优雅退出）
  agent.rs    ACP v1 handler 接线（initialize / session/new / prompt / cancel）
  turn.rs     agent 轮次循环（流式 + 工具回环 + 取消/超时竞争）
  llm.rs      OpenAI 兼容流式客户端（SSE 解析、错误分类）
  tools.rs    Tool trait + 注册表 + echo 演示工具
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
- 工具为同步执行；内置工具仅 `echo` 演示
- 无鉴权（`authMethods: []`）；对外暴露请自行加反向代理/认证层
- 取消或失败的轮次不写入部分 assistant 输出（user 消息保留，下一轮可续）