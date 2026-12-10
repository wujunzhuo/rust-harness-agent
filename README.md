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
- `session/list` / `session/load` / `session/delete`（标准能力，见下文）

其余方法未注册，SDK 返回 `Method not found`。除 `initialize` / `authenticate`
外的 session 方法在认证前返回 `auth_required`。工具进度使用标准的
`tool_call` / `tool_call_update`；模型推理（`reasoning_content` 等）作为标准
`agent_thought_chunk` 推送，不写入历史；取消以 `stopReason: "cancelled"` 收尾。

错误只使用标准 JSON-RPC/ACP 码，`data.reason` 给出稳定判别子（如
`invalid_api_key`、`session_in_use`、`timeout`、`turn_in_progress`、
`context_overflow`）。

LLM 请求在**开始流式输出之前**遇到 429、连接错误或 5xx 时会自动退避重试一次
（429 优先用 `Retry-After`，其余固定 500ms；退避受整轮 LLM 截止时间约束）。
一旦开始输出 delta 就不再重试，避免向客户端重复推送；流中途的异常终止仍按错误返回。

会话同时只属于一个连接，且连接与 session 一一绑定：`authenticate` 可在
`_meta.sessionId` 里请求续用已有 session；若它仍被其他连接占用，返回
`session_in_use`。绑定后 `session/prompt` / `session/cancel` 必须带同一个 sessionId，
否则分别返回 `session_already_bound` / 被忽略。`session/new` 和 `session/load` 都会
显式把绑定换成目标会话并释放旧占用。

`session/list` 列出当前 app 的会话（按最近对话活动倒序，游标分页），只返回元数据；
`session/load` 只读取历史，不更新排序用的活动时间，所以查看/切换会话不会让列表跳动。
`session/load` 在响应前用一串标准 `session/update` 回放已存的历史 transcript，
并把该会话绑定为当前连接唯一的会话。两者都要求先 `authenticate`。
ACP 没有"直接返回历史数据"的方法，transcript 只能通过 `session/load` 的回放取得。

`session/delete` 是**软删除**：只把 `session.deleted_at` 标记为当前时间，消息记录保留，
之后由 TTL GC 物理清理。已删除的会话不出现在 `session/list`，也不能再 `session/load`
或对其开启 turn；删除当前绑定的会话会清空该连接的绑定。

连接断开会释放占用，之后别的连接才能接管。占用表是进程内的，服务重启后自然释放。

## 配置

服务只有一个 YAML 文件 `config.yaml`（示例 `config.example.yaml`）：

- `bindAddr`：监听地址
- `dbPath`：SQLite 文件路径，app 表、会话历史、checkpoint 都在里面；父目录自动创建
- `sessionTtlSecs`：空闲会话的保留期，默认 7 天（604800 秒），GC 每 60 秒清理

`config.yaml` 和 `data/` 已在 `.gitignore` 中忽略。

## 添加 app

app 的每个客户可配置字段都是 `app` 表里的一列，用 CLI 子命令创建。**app id 和
鉴权用的 API key 都由服务端生成并打印，需要自己保存好**：

```bash
cargo run -- create-app
```

数据库路径取自 `config.yaml` 的 `dbPath`。`create-app` 参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model` | `viv-fast` | 模型名 |
| `--base-url` | `https://api.vivgrid.com/v1` | OpenAI 兼容端点（不含 `/chat/completions`） |
| `--llm-api-key` | 空 | provider 的 Bearer token |
| `--system-prompt-file` | 内置通用 agent 提示词（仅有 bash） | 从文件读系统提示 |
| `--model-window` | 131072 | 模型上下文窗口（token，128K） |
| `--max-output-tokens` | 4096 | 给回复预留的 token |

服务端生成的 `id`（UUID）和 `api_key` 打印在命令行，客户端在 `authenticate` 的
`_meta.apiKey` 里使用后者。

其余都是**服务端常量**（`src/config.rs` 的 `ServerLimits`），客户不能配：LLM/tool
超时（120s）、单轮工具往返上限（32）、单 app 并发工具数（4）、安全余量（512）、
历史软预算、保留轮数（64）、压缩阈值（0.8）、摘要比例（0.6）和摘要上限（1024）。
tokenizer 固定 `cl100k_base`，未来按模型自动判断。未来这些限制可以改成服务端配置
或按 free/pro 分级。

app 表在每次 `authenticate` 时重读，改完下一连接即生效。

## 运行

```bash
cp config.example.yaml config.yaml      # 设置 dbPath 等
cargo run -- create-app                 # 添加一个 app（保存输出的 API key）
cargo run -- serve                      # 默认 127.0.0.1:8080；不带子命令等价
```

`serve` / `create-app` 都支持全局 `--config <path>` 指定配置文件（默认 `config.yaml`），
`create-app` 从该配置的 `dbPath` 找到数据库。

客户端连接 `ws://127.0.0.1:8080/acp`，依次 `initialize`、`authenticate`，
然后 `session/new` / `session/prompt`。`GET /health` 返回 `ok`。

## 工具

- `bash`：`bash -c`，每次调用都在自己的临时目录里运行，返回 exit code 和
  stdout/stderr；工作目录调用结束即删除，不跨调用保留。需要跨轮次引用的文件请
  放到客户端自己的 blob 存储

同一条 assistant 消息里的多个工具调用并行执行，最多 4 个同时执行（服务端限制）；单条模型回复最多接受 64 个调用；单轮工具循环上限 32（服务端限制）。工具无审批、无沙箱，仅适合内网或受信环境。

## 上下文

- `tiktoken-rs` 精确计数，按 app 配置模型窗口和 token 预算
- 超预算时依次：在 prompt 中省略最旧工具结果 → 摘要压缩旧轮次（session 级
  checkpoint）→ 硬裁剪；SQLite 中的原始历史不变
- 系统提示和最新一轮永不被静默截断；放不下时返回 `context_overflow`
- 请求体按消息逐条流式拼装，支持 128k+ 上下文

## 存储

持久化拆成两个 trait：`SessionStore` 管 app 配置和 session 元数据（事务性强、
延迟低），`MessageStore` 只做"按 session 追加消息 + 按 session 顺序读消息"，不含
任何聚合查询，以后可以换成日志服务；`Store` 把两者组合起来供服务使用。
`SqliteStore` 同时实现这两个 trait（单写入线程、FIFO、退出时 drain）。

三个表均为单数：`app`（app 配置）、`session`（checkpoint、`last_seen_ms`、
`max_turn_id`、`next_seq`、`deleted_at`）、`message`（消息记录）。`turn_id` 和 `seq` 都由
`session` 行上的计数器原子分配，不再从消息表做 `MAX()`；失败的轮次/写入会留下
号码空洞，只要求单调。`message` 每行是一条消息，列有 `app_id`、`session_id`、
`turn_id`、`seq`、`role`（`system` / `developer` / `user` / `assistant` / `tool`）、
`content`、`tool_calls`（JSON 数组）、`tool_call_id`、`tool_name`、`created_at`、
`model`、`tokens`、`tokenizer`。`created_at` 是 ISO-8601 UTC 文本（如
`2026-12-10T03:04:05.123Z`）；`model` 是这条消息对应的模型名：user / tool 等请求侧消息
记请求的模型名，assistant 消息记 provider 在 SSE 响应中报告的模型名；未报告或未写入时
为 NULL，不做回退。`tokens` 是写入时算一次的精确 token 数（含消息开销和工具调用），
`tokenizer` 用 `u8` 枚举值（0=`cl100k_base`、1=`o200k_base`、2=`p50k_base`、3=`r50k_base`）
记录是哪个 tokenizer 算的；两者不匹配时缓存失效，在阻塞线程上重算并写回。
prompt 装配直接复用有效缓存，不再对整段历史反复做 BPE 编码。压缩/裁剪只影响发给模型的
prompt，库里的原始消息不变。
`bash` 的单流输出上限为 32k 字符，避免大工具输出挤占上下文。

`snapshot()` 先读消息记录再读 checkpoint；写入顺序相反（先消息、后 checkpoint），
因此摘要只会落后于可见历史。checkpoint 带 `turn_id`，只覆盖完整的轮次。

表结构变更不做启动迁移：旧库的 `apps` / `sessions` / `messages` 需要手工改名，
给 `session` 加 `max_turn_id` / `next_seq` / `deleted_at` 三列（前两列从旧消息表回填），并给 `message`
加 `tokens INTEGER` 与 `tokenizer INTEGER` 两列（按现有 tokenizer 回填；
留 NULL 也会在首次装配时补算）。旧版只有 `json` 列的 `messages` 需人工处理。

## Web 演示页

`web/index.html` 是独立的纯前端页（无构建步骤），支持流式 Markdown、可折叠的
推理过程、可展开/收起的工具调用卡片和取消。左侧会话栏用 `session/list` 列出并可
随时切换；切换走**同一条 WebSocket** 上的 `session/load`，不会开第二个连接，
因此仍严格保持"一个连接一个 session"。本地 `sessionStorage` 优先：有 transcript
就用本地回放；有 sessionId 但 transcript 丢失时用 `session/load` 从服务端补回；
**没有本地 sessionId 时先 `session/list` 接入最近的会话，不会凭空新建空会话**。
只有点左侧「＋」才调用 `session/new`；每项右侧的「×」用 `session/delete` 软删除会话。
存储按标签页隔离，不跨窗口共享；
断线自动重连并重新接入原会话。直接打开，或：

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
