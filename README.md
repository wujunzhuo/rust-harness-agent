# harness-agent

一个**最小可用**的**多租户**服务端通用 agent，使用 Rust 实现，通过
**WebSocket** 接入 [Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 协议栈：[`agent-client-protocol`](https://crates.io/crates/agent-client-protocol) +
  [`agent-client-protocol-http`](https://crates.io/crates/agent-client-protocol-http)（官方 Rust SDK）
- 传输：`/acp` 端点，支持 WebSocket 升级（同时支持 HTTP/SSE，`DELETE` 关闭连接），`/health` 健康检查
- **多租户**：单个 `/acp` 端点服务多个 app；连接经协议原生 `authenticate`
  方法绑定到某个 app（token 在 `apps.json` 中配置，**每次 authenticate 现读**，
  改文件即热生效）；每个 app 有自己的 LLM、上下文预算、工具超时、
  系统提示词（见[多租户](#多租户appsjson--authenticate)）
- **Session 是隔离单位**：session 按 `(app_id, session_id)` 复合键存放，
  客户端必须带着之前的 `session_id` 重连才能复用——即使同一个 app，不同连接
  之间也相互隔离。进程内注册表，**断开连接后保留 15 分钟**（`config.json` 的
  `sessionTtlSecs`），超时后台 GC 丢弃；重启即全丢（v1 不做持久化）
- 每个 session 在内存中维护消息历史（user/assistant/tool），支持多轮连续对话
- agent loop 在服务端执行：流式调用 OpenAI 兼容 LLM → 流式回推
  `session/update`（`agent_message_chunk`）→ **并行**执行模型请求的工具 →
  结果作为 tool 消息回灌继续推理，直到无 tool_calls（上限为 app 级
  `maxToolIterations`，默认 32）
- **上下文管理与大窗口**：`tiktoken-rs` 精确计数；按 app 配置模型窗口/预算；
  依次「外挂最旧工具结果 → 摘要压缩旧轮次（session 级 checkpoint）→ 硬裁剪」；
  大结果完整落盘、只注入预览，模型可用 `tool_result_get` 按 ref 取回；
  请求体逐条消息流式拼装，支持 128k+ 上下文
- 内置 `bash` 工具（[pi 风格](https://github.com/earendil-works/pi)通用能力）与
  `tool_result_get`（按 ref 取回外挂的完整工具输出），服务端直接执行，
  **无权限审批流程**；每个 session 拥有独立的临时工作目录（bash 的 cwd），随 session 销毁
- 工具进度通过 ACP 标准 `session/update` 的 `tool_call` / `tool_call_update`
  推送（含状态、标题、kind 与工具输出内容），客户端 SDK 可直接渲染
- `session/cancel` 通过 `tokio_util::sync::CancellationToken` 中断流式请求与
  在途工具（bash 子进程随之被杀），并以 `stopReason: "cancelled"` 收尾
  （ACP 规范要求取消不报错误）；连接中途断开由 Drop 守卫触发同一取消路径，
  session 不会卡在"有轮次在途"状态

## 方法支持矩阵

| 方法 | 行为 |
|------|------|
| `initialize` | 返回协议版本 `1`；`agentCapabilities`: `loadSession: false`、`promptCapabilities` 全 `false`（image/audio/embeddedContext）、`authMethods: [app-token]`。**无需认证即可调用**（客户端借此发现认证方式） |
| `authenticate` | `methodId: "app-token"`，共享密钥放 `_meta.token`；服务端现读 `apps.json` 匹配 token，把连接绑定到该 app 的配置（LLM/上下文/工具），响应 `_meta.appId`。每条连接只允许绑定一次 |
| `session/new` | 在绑定 app 名下创建内存 session，返回 `sessionId`（UUID v4）；忽略 `cwd`/`mcpServers`（每个 session 自建临时工作目录作为工具 cwd） |
| `session/prompt` | 后台任务执行一轮：追加 user 消息 → 精确计数并按策略准备上下文（外挂工具结果 / 摘要 checkpoint / 硬裁剪）→ 流式 LLM（请求体逐消息流式发送）→ 逐分片发送 `agent_message_chunk` → （如有工具调用）并行执行、推送 `tool_call`/`tool_call_update`、结果回灌 → 结束返回 `stopReason`（`end_turn` / `cancelled` / `max_turn_requests`）或映射后的 JSON-RPC 错误 |
| `session/cancel` | 触发在途轮次的 CancellationToken；流与在途工具被中断，`session/prompt` 回 `stopReason: "cancelled"`。未认证的连接上是 no-op（没有可取消的轮次） |
| 其他方法 | 未注册，SDK 自动回 `Method not found`（与声明的能力一致） |

除 `initialize` / `authenticate` 外的所有 session 方法在认证前调用一律回
`auth_required`（`-32000`，`data.reason: "unauthenticated"`）。

## 多租户（apps.json + authenticate）

### 认证流程

```text
客户端                                服务端
  │  initialize                         │
  │────────────────────────────────────>│  （无需认证；返回 authMethods: [app-token]）
  │  authenticate                       │
  │  methodId: "app-token"              │
  │  _meta: { "token": "<app 密钥>" }    │
  │────────────────────────────────────>│  现读 apps.json → 匹配 token → 绑定 app 配置
  │  _meta: { "appId": "..." }          │  （token 不匹配/缺失/方法未知 → -32000）
  │  session/new / prompt / cancel ...  │
  │────────────────────────────────────>│
```

- token 比对为常量时间；每条连接一次绑定，重复 `authenticate` 回
  `already_authenticated`
- **热加载**：`apps.json` 在每次 `authenticate` 时重新读取——运维改文件后，
  下一个连接即用新配置，无需重启（服务启动时仍会完整校验一遍，配置坏了
  直接拒绝启动）
- session 与连接解耦：进程级 `SessionRegistry` 按 `(app_id, session_id)`
  复合键存放；断线重连后重新 `authenticate`，再带旧 `session_id` 发
  `session/prompt` 即可续聊（v1 不提供 `session/load`）。`sessionId` 即
  访问凭证（UUID v4），不要泄露给不可信方

### apps.json 格式

```json
{
  "apps": [
    {
      "id": "acme",
      "token": "acme-shared-secret",
      "llm": {
        "baseUrl": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "apiKey": "sk-...",
        "timeoutSecs": 120
      },
      "context": {
        "modelWindow": 131072,
        "maxOutputTokens": 8192,
        "safetyMarginTokens": 1024,
        "maxTurns": 64,
        "compressAtRatio": 0.8,
        "summaryTargetRatio": 0.6,
        "summaryMaxTokens": 1024,
        "toolPreviewTokens": 1024,
        "toolExternalizeTokens": 2048,
        "tokenizer": "cl100k_base"
      },
      "maxToolIterations": 32,
      "toolTimeoutSecs": 120,
      "systemPrompt": "You are a coding agent running on a server. ..."
    }
  ]
}
```

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | app 标识（session 命名空间）；不可重复、不可为空 |
| `token` | 是 | 共享密钥（`authenticate` 时客户端在 `_meta.token` 出示）；非空且唯一，否则拒绝加载 |
| `llm.baseUrl` | 是 | OpenAI 兼容 API 根地址（自动拼 `/chat/completions`） |
| `llm.model` | 是 | 模型名 |
| `llm.apiKey` | 否 | Bearer token；允许为空（调用时回 `llm_auth` 类错误） |
| `llm.timeoutSecs` | 否 | 单次流式 LLM 请求整体截止，默认 `120` |
| `context.modelWindow` | 否 | 模型总上下文窗口（token），默认 `32768`；128k 模型设为 `131072` |
| `context.maxOutputTokens` | 否 | 为回复预留的 token，默认 `4096` |
| `context.safetyMarginTokens` | 否 | 窗口底部安全余量，默认 `512` |
| `context.tokenBudget` | 否 | 显式历史预算（软目标）；缺省时由窗口减去回复预留/安全余量/系统提示/工具定义得出。最新轮次可超过软目标，但不会超过模型窗口硬上限 |
| `context.maxTurns` | 否 | 最多保留的轮数，默认 `64` |
| `context.compressAtRatio` | 否 | 历史达到预算的该比例时触发摘要压缩，默认 `0.8` |
| `context.compressAtTokens` | 否 | 绝对压缩阈值（token）；设置后覆盖比例阈值 |
| `context.summaryTargetRatio` | 否 | 压缩后期望保留的预算占比，默认 `0.6` |
| `context.summaryMaxTokens` | 否 | 单次摘要生成上限，默认 `1024` |
| `context.toolPreviewTokens` | 否 | 外挂工具结果注入的预览 token 数，默认 `1024` |
| `context.toolExternalizeTokens` | 否 | 超过该 token 数的工具结果落盘外挂，默认 `2048` |
| `context.tokenizer` | 否 | `cl100k_base`（默认）/ `o200k_base` / `p50k_base` / `r50k_base` |
| `maxToolIterations` | 否 | 一轮用户消息内的工具循环上限，默认 `32` |
| `toolTimeoutSecs` | 否 | 单次工具调用截止，默认 `120` |
| `systemPrompt` | 否 | 系统提示词，默认内置编码 agent 提示词 |

字段为 camelCase，**未知字段直接报错**（`deny_unknown_fields`）；空 `apps`
数组、重复 `id`、重复/空 token 等都会让加载失败。

> **原型阶段提示**：token 与 apiKey 直接内联在文件里（不再支持环境变量引用）。
> 请自行保管好 `apps.json` 的访问权限；生产环境建议改用密钥管理系统或收紧文件权限。

## 内置工具

内置 `bash`（通用能力：读写文件、运行程序等）与 `tool_result_get`（取回被
外挂的工具结果）：

| 工具 | 参数（JSON Schema） | 行为 |
|------|--------------------|------|
| `bash` | `command`（必填） | `bash -c` 子进程执行，cwd 为**该 session 的临时工作目录**；返回 `exit_code` + 分标签的 stdout/stderr（各 200K 字符截断；更大的结果由上下文层外挂） |
| `tool_result_get` | `ref`（必填）, `offset`, `limit` | 按引用 id 分页读取被外挂的完整工具输出（默认 8000 字符/次，最多 16000），返回 `total_chars` / `next_offset` |

工具循环：

- 同一条 assistant 消息里的多个 `tool_calls` 相互独立，**并行执行**
  （`join_all` fan-out），结果按调用顺序回灌为 tool 消息，再调 LLM，
  直到无 tool_calls；上限为 app 级 `maxToolIterations`（默认 32）
- 每个调用受 app 级 `toolTimeoutSecs` 约束；超时/取消通过 drop 执行 future
  实现，bash 子进程经 `kill_on_drop` 被杀
- 工具失败（未知工具、参数错误、超时、命令非零退出）回灌为 `error: ...`
  文本供模型自我修正，**不算协议错误**，轮次继续
- 进度推送：调用开始发 `tool_call`（`in_progress`，含 name/kind/title/
  `raw_input`），结束发 `tool_call_update`（`completed`/`failed`，
  内容为工具的文本输出，附 `raw_output`）

自定义工具：实现 `tools::Tool`（`name` / `description` / `input_schema` /
`async execute(args, ctx)`）并注册进 `ToolRegistry`。`ToolRegistry` **按 app
隔离**——`build_agent` 为每个连接构造独立的注册表，互不影响。

> **安全提示**：工具在服务端以 agent 进程自身权限直接执行，无审批、无沙箱。
> `bash` 可执行任意命令，cwd 为该 session 的临时目录——但命令仍可触达服务端
> 文件系统的任意路径（甚至离开临时目录）。仅在内网/受信环境运行，对外暴露请
> 自行加容器/权限隔离。session 临时目录只是逻辑隔离，**不是**安全边界。

## 错误映射

只使用**标准 JSON-RPC/ACP 错误码**，不自定义码段；每个错误携带稳定的
`data.reason` 判别子，客户端据此识别（错误码变化也不影响匹配）：

| 场景 | code | `data.reason` | 附加 data |
|------|------|---------------|-----------|
| session 方法未认证 | `-32000` auth_required | `unauthenticated` | — |
| `authenticate` token 错误/缺失/方法未知/重复绑定 | `-32000` auth_required | `invalid_token` / `missing_token` / `unknown_auth_method` / `already_authenticated` | — |
| session 不存在（含跨 app 访问） | `-32002` resource_not_found | `session_not_found` | — |
| prompt 无文本内容 | `-32602` invalid_params | `empty_prompt` | — |
| 供应商限流（HTTP 429） | `-32603` internal_error | `rate_limited` | `retryAfterMs`（如有 `Retry-After` 头） |
| LLM 请求超时 | `-32603` internal_error | `timeout` | — |
| 供应商鉴权失败（401/403） | `-32603` internal_error | `llm_auth` | — |
| 其他 LLM 错误（5xx/网络/坏流） | `-32603` internal_error | `llm_error` | `status`（如有 HTTP 状态码） |
| 该 session 已有轮次在途 | `-32603` internal_error | `turn_in_progress` | — |
| apps.json 读取/校验失败（authenticate 时） | `-32603` internal_error | `apps_file_error` | `message` |
| session 临时工作目录创建失败 | `-32603` internal_error | `session_workdir_error` | `message` |
| 系统提示 + 工具 + 最新轮次 + 回复预留仍超出模型窗口 | `-32603` internal_error | `context_overflow` | `needed` / `available`（token） |

## 上下文管理与大窗口

### Token 计数与预算

- 使用 [`tiktoken-rs`](https://crates.io/crates/tiktoken-rs) 做**精确 BPE 计数**；
  编码按 app 配置（`cl100k_base` 默认，另有 `o200k_base` / `p50k_base` / `r50k_base`）
- 硬上限 = `modelWindow` − `maxOutputTokens` − `safetyMarginTokens` −
  系统提示 − 工具定义；`tokenBudget` 可把**软目标**调得更小（压缩/裁剪按软目标
  进行），但最新一轮可以超过软目标，只要仍在硬上限内
- 128k 模型只需把 `context.modelWindow` 设为 `131072`（并按需调大
  `maxOutputTokens` / `maxTurns`）

### 裁剪/压缩优先级

1. **外挂工具结果**：单条 tool 结果超过 `toolExternalizeTokens` 时，完整文本写入
   `<session workdir>/.harness/tool-results/<ref>.txt`，上下文只注入
   `toolPreviewTokens` 大小的预览 + `ref=...`；模型通过 `tool_result_get` 按 ref
   分页取回。触发压缩时，最旧的工具结果（保留最近 4 条）先被替换成带 ref 的短桩。
2. **摘要压缩旧轮次**：从未被 checkpoint 覆盖的消息里，只保留最新
   `summaryTargetRatio` 预算比例内的轮次；其余交给 LLM 生成/滚动更新摘要，作为一条
   system 消息注入。checkpoint（已覆盖消息数 + 摘要）按 session 存内存，后续轮次复用，
   不会重复摘要。触发条件为 `compressAtRatio × 预算`，或绝对值 `compressAtTokens`。
3. **硬裁剪**：若摘要 + 保留轮次仍超预算，从最旧的保留轮次开始整轮丢弃。

### 预算耗尽的可预测行为

- 系统提示、最新一轮、回复预留**永远不会被静默截断**；若它们本身放不下，
  返回 `context_overflow`（`data.needed` / `data.available`）。
- 摘要请求失败时不会静默丢历史：保留旧 checkpoint，丢弃本次待压缩前缀，并注入
  `[Older conversation was omitted because summary compression failed.]` 标记；
  下一轮会重试压缩（checkpoint 的覆盖位置不前进）。
- 摘要阶段同样响应 `session/cancel`，以 `stopReason: cancelled` 收尾。

### 大窗口请求

- 请求体不再一次性构造完整 `serde_json::Value` / 大 buffer：按消息逐条序列化，
  经 `reqwest::Body::wrap_stream` 以 chunked 方式发送（每条消息一个 chunk）。
- session 历史保持 append-only；checkpoint 只标记前缀，不改写历史。

## 配置

配置全部来自**文件**（原型阶段不再读环境变量），分两层：

### 服务级 `config.json`（可选，缺省即用默认值）

进程启动时从工作目录下的 `config.json` 读取一次；文件不存在则全部用默认值，
存在但格式错误则**启动失败**（fail fast）。

```json
{
  "bindAddr": "127.0.0.1:8080",
  "appsFile": "apps.json",
  "sessionTtlSecs": 900
}
```

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `bindAddr` | `127.0.0.1:8080` | HTTP/WebSocket 监听地址 |
| `appsFile` | `apps.json` | apps 文件路径（相对进程 cwd） |
| `sessionTtlSecs` | `900` | session 空闲保留时长（秒）；GC 每 60s 清扫一次 |

字段为 camelCase，未知字段报错。修改 `bindAddr` / `sessionTtlSecs` 需重启；
`appsFile` 指向的 apps 文件内容则**每次 `authenticate` 现读**（热加载）。

> 日志级别仍走标准的 `RUST_LOG` 环境变量（tracing env-filter 语法），
> 默认 `harness_agent=info,...`。

### App 级 `apps.json`

见上文 [apps.json 格式](#appsjson-格式)。token 与 apiKey **直接内联**在文件里
（原型阶段不再支持 `tokenEnv` / `apiKeyEnv` 环境变量引用）。

## 运行

```bash
# 1. 写 apps.json（必填；密钥直接内联）
cat > apps.json <<'EOF'
{
  "apps": [
    {
      "id": "local",
      "token": "dev-token",
      "llm": {
        "baseUrl": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "apiKey": "sk-..."
      }
    }
  ]
}
EOF

# 2.（可选）写 config.json 覆盖默认监听地址等；不写则用默认值
# 3. 启动（默认监听 127.0.0.1:8080）
cargo run
```

客户端连接 `ws://127.0.0.1:8080/acp`，先 `initialize` 再 `authenticate`
（`methodId: "app-token"`，`_meta.token` 为 app 密钥），然后即可
`session/new` / `session/prompt`。任何 ACP 客户端（如 Zed、官方 `HttpClient`）
都可以直接接入。

## Web 演示页

`web/index.html` 是一个**独立的纯前端演示页**（无构建步骤，与 Rust 服务端
完全隔离，不属于 `src/`）。用浏览器打开后填入 WebSocket 地址（含 `/acp`
路径）与 app token，点“连接”即可直接对话：流式渲染 **Markdown 回复**、
实时展示工具调用（`tool_call` / `tool_call_update`，点击卡片可展开查看
输入 / 输出 / 错误）、支持取消；界面为浅色主题。Markdown 由
[markdown-it](https://github.com/markdown-it/markdown-it) 渲染，已 vendor 到
`web/vendor/`（离线可用，`html: false` 保证模型输出不能注入 HTML）。

```bash
# 方式一：直接双击打开（file:// 也能连，Origin 为 null 同样被允许）
open web/index.html          # macOS

# 方式二：起一个静态服务器（带 /health，可选）
python3 web/serve.py          # 浏览器访问 http://localhost:8000
curl http://localhost:8000/health   # -> {"status": "ok"}
```

> `python3 -m http.server` 没有 `/health`，会返回 404；请改用上面的
> `web/serve.py`。Rust ACP 服务端本身也在 `http://127.0.0.1:8080/health`
> 提供健康检查（由 SDK 默认启用，`main.rs` 中显式保留）。

> 浏览器发起 WebSocket 连接时必定携带 `Origin` 头，而 ACP 服务端默认的 CORS
> 策略会拒绝带 Origin 的请求。因此 `main.rs` 已为演示开启
> `CorsOptions::allow_any_origin()`——**仅限原型/演示**，生产环境请改为白名单。

## 测试

```bash
cargo test            # 78 个单元测试 + 12 个端到端测试
cargo clippy --all-targets
```

端到端测试（`tests/ws_flow.rs`）不依赖外部网络：起一个 mock OpenAI 兼容 SSE
服务器作为 LLM 后端，再用真实 ACP 客户端经 WebSocket 驱动 agent，覆盖
initialize 能力与认证声明、未认证门禁、坏 token/重复绑定、跨 app session
隔离、流式分片、多轮历史、取消、限流错误映射、工具执行与回灌、
`tool_call`/`tool_call_update` 推送、多工具并行 fan-out、断线重连后
session 复用、大工具结果外挂、摘要 checkpoint 压缩。

## 目录结构

```
src/
  main.rs     服务入口（axum + AcpHttpServer + CORS + session GC，优雅退出）
  agent.rs    ACP v1 handler 接线：authenticate 绑定槽 / ServerCtx / BoundApp / TurnGuard
  apps.rs     apps.json 加载、校验、token 匹配（每次 authenticate 现读）
  turn.rs     agent 轮次循环（流式 + 工具并行 fan-out + 取消/超时竞争 + ACP 工具进度推送）
  llm.rs      OpenAI 兼容流式客户端（SSE 解析、逐消息流式请求体、错误分类）
  prompt.rs   上下文准备：预算、工具结果外挂/裁剪、摘要 checkpoint、硬裁剪、overflow
  tokens.rs   tiktoken-rs 精确 token 计数（多种 BPE 编码）
  artifacts.rs 大工具结果的 session 级落盘存储 + 按 ref 分页读取
  tools.rs    Tool trait（name/description/JSON Schema/execute）+ AppContext + 按 app 隔离的 ToolRegistry
  builtin.rs  内置工具：bash（通用能力）+ tool_result_get（按 ref 取回外挂结果）
  session.rs  进程级 SessionRegistry（(app_id, session_id) 复合键 + TTL 淘汰 + 轮次令牌 + summary checkpoint）
  context.rs  ChatMessage 模型、上下文策略配置、工具结果短桩、轮次保留计算
  config.rs   服务级 config.json 加载 + AppConfig（app 级运行时配置）
  error.rs    AgentError → JSON-RPC 错误映射（标准码 + data.reason）
tests/
  ws_flow.rs  端到端 WebSocket 协议测试
web/
  index.html  独立浏览器演示页（纯前端、零依赖，与 src 完全隔离）
config.json   服务级配置（可选，运行时生成或手写）
apps.json     app 注册表（必填，运行时生成或手写）
```

## v1 边界（有意不做）

- 无 session 持久化（`loadSession: false`）：进程重启即丢失，
  `SessionRegistry` 是未来落盘的挂载点；断线后仅保留 `sessionTtlSecs`（默认 15 分钟）
- 摘要 checkpoint 与工具结果外挂文件都只在进程内生命周期内有效：重启即丢，
  session 被 TTL 淘汰时临时目录（含外挂结果）一并删除
- 摘要压缩需要一次额外的 LLM 调用（使用同一个 app 的模型）；失败时按上文降级
- 每个 session 同时只允许一轮（并发 prompt 回 `turn_in_progress`）；
  **没有** per-app 并发/QPS 限制
- 工具无权限审批、无沙箱：bash 直接子进程执行，cwd 为 session 临时目录
  （命令仍可触达服务端任意路径，见上文安全提示），不随 `session/new` 的 `cwd` 变化
- 工具超时为 app 级统一值（`toolTimeoutSecs`），不支持按调用覆盖
- 认证只有 `app-token` 一种方式（apps.json 静态密钥）；无 token 轮换、
  无 per-app 用量计量
- CORS 对演示放开为 `allow_any_origin`（浏览器演示页需要）；生产请改白名单
- 取消或失败的轮次不写入部分 assistant 输出（user 消息保留，下一轮可续）