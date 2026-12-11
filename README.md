# harness-agent

一个最小可用的多租户服务端 agent，Rust 实现，通过 WebSocket 接入
[Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 官方 Rust SDK：`agent-client-protocol` + `agent-client-protocol-http`
- 传输：`/acp`（WebSocket；同一端点也支持 HTTP/SSE 和 `DELETE` 关闭），`/health` 健康检查
- 业务 REST：`POST /api/access_token`（租户服务端用 app API key 换 JWT）、`POST /api/llm`（无状态 LLM 补全）
- 三层隔离：`app`（服务端租户）→ `subject`（租户的终端用户，对 Rust 透明）→ `session`（会话）
- app 和 session 都存在同一个 SQLite 文件里：app 表在每次认证时重读（热加载），
  session 按 `(app_id, subject_id, session_id)` 隔离，ID 为无连字符的 UUID v7；历史、
  摘要 checkpoint 落库，断线和进程重启后（默认 7 天内）都能凭 id 续聊
- 服务端 agent loop：流式 LLM → 并行执行工具 → 结果回灌，直到最终回复
- 工具执行后端通过 `ExecutionBackend` 注入，默认 `SubprocessBackend` 仅供演示；可扩展为容器/远程沙箱服务
- 取消时尽快停止工具执行；turn 未完全退出前 session 仍拒绝新 prompt；turn id 在 session 内单调递增并随每条消息落库
- 精确 token 预算、摘要 checkpoint、大窗口流式请求
- 内置 `bash`

## 认证与 access token

浏览器**永远拿不到 app API key**。它是租户的服务端密钥，只出现在 Python 进程
（`web/serve.py` 的 `--app-key` / `APP_API_KEY`）。流程：

1. 浏览器打开页面 → `GET /api/access_token`（Python）
2. Python 从 HttpOnly cookie `ha_sub` 取出本终端用户的 `subject`，
   用 app API key 调 Rust `POST /api/access_token`：`{ "appKey": ..., "subject": ... }`
3. Rust 验 app key，用持久化的 `jwtSecret` 签发 JWT
   （claim：`sub` / `app_id` / `iat` / `exp`，默认一周），返回 `{ accessToken, expiresAt }`
4. Python 缓存该 token 到过期前 60 秒，只把 `accessToken` 交给前端
5. 前端 `authenticate` 用 `methodId: "access-token"`、`_meta.accessToken` 连接 `/acp`

`subject` 对 Rust 完全透明：不认识用户、不查用户表，只作为 JWT 里的一个 opaque
字符串，用来给 session 做命名空间。用户身份由租户自己的服务端掌握（cookie ↔
subject 映射只在 Python 侧）。任何持有 app API key 的一方都能替任意 subject 换 token，
所以 app key 的服务端保密是唯一信任边界。

JWT 签名密钥是 `config.yaml` 里的 `jwtSecret`（至少 32 字节，**重启不能变**，
否则已发出的 token 全部失效）。config 文件缺失或密钥过短会直接启动失败。

## 协议

标准 ACP v1，不扩展方法。用到的标准方法：

- `initialize` / `authenticate`（`access-token`，JWT 放在 `_meta.accessToken`）
- `session/new` / `session/prompt` / `session/cancel`
- `session/list` / `session/load` / `session/delete`（标准能力，见下文）

其余方法未注册，SDK 返回 `Method not found`。除 `initialize` / `authenticate`
外的 session 方法在认证前返回 `auth_required`。工具进度使用标准的
`tool_call` / `tool_call_update`；模型推理（`reasoning_content` 等）作为标准
`agent_thought_chunk` 推送，不写入历史；取消以 `stopReason: "cancelled"` 收尾。

错误只使用标准 JSON-RPC/ACP 码，`data.reason` 给出稳定判别子（如
`invalid_access_token`、`session_in_use`、`timeout`、`turn_in_progress`、
`context_overflow`）。

LLM 请求在**开始流式输出之前**遇到 429、连接错误或 5xx 时会自动退避重试一次
（429 优先用 `Retry-After`，其余固定 500ms；退避受整轮 LLM 截止时间约束）。
一旦开始输出 delta 就不再重试，避免向客户端重复推送；流中途的异常终止仍按错误返回。

**一个连接可以管理多个 session**：`session/new` 和 `session/load` 把会话加入本连接的
拥有集合，`session/prompt` / `session/cancel` 只要命名其中任意一个即可。
但**同一个 `(app, subject, session)` 同时只能被一条连接占用**；别的连接 `session/load`
会得到 `session_in_use`，`session/prompt` 命名自己没拥有的会话得到 `session_not_found`。
连接断开会释放它占用的全部 session，之后别的连接才能接管。占用表是进程内的，服务重启后自然释放。

`session/list` 列出当前 `(app, subject)` 的会话，按**创建顺序**（session id 为 UUIDv7，
自带时间序）返回，只返回元数据。没有游标分页，也没有"最近活动"排序字段：服务端不在
prompt 期间改写任何时间戳，所以切换会话或有 prompt 在进行中都不会让列表跳动。客户端
如果要按自己的规则排序，在本地排即可；本演示页按 session id 倒序展示。
`session/load` 在响应前用一串标准 `session/update` 回放已存的历史 transcript；
ACP 没有"直接返回历史数据"的方法，transcript 只能通过 `session/load` 的回放取得。

`session/delete` 是**软删除**：只把 `session.deleted_at` 标记为当前时间，消息记录保留。
已删除的会话不出现在 `session/list`，也不能再 `session/load` 或对其开启 turn；删除后
该会话从连接的拥有集合里移除。这个服务**不管会话过期/物理清理**：真实环境可以把存储
换成 Redis，由它的 key TTL 和外部服务负责回收，本服务只读写当前仍存在的会话。

## 配置

服务只有一个 YAML 文件 `config.yaml`（示例 `config.example.yaml`），**必须存在**：

- `bindAddr`：监听地址
- `dbPath`：SQLite 文件路径，app 表、会话历史、checkpoint 都在里面；父目录自动创建
- `jwtSecret`：持久化 HMAC 签名密钥，至少 32 字节（用 `openssl rand -hex 32` 生成）
- `jwtTtlSecs`：`accessToken` 有效期，默认 7 天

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

服务端生成的 `id`（UUID）和 `api_key` 打印在命令行。**`api_key` 只交给租户自己的
服务端**（即 `web/serve.py`），绝不要写进前端页面或发给终端用户。

其余都是**服务端常量**（`src/config.rs` 的 `ServerLimits`），客户不能配：LLM/tool
超时（120s）、单轮工具往返上限（32）、单 app 并发工具数（4）、安全余量（512）、
历史软预算、保留轮数（64）、压缩阈值（0.8）、摘要比例（0.6）和摘要上限（1024）。
tokenizer 固定 `cl100k_base`，未来按模型自动判断。未来这些限制可以改成服务端配置
或按 free/pro 分级。

app 表在每次 `authenticate` 和每次签发 access token 时重读，改完下一连接即生效。

## 运行

```bash
cp config.example.yaml config.yaml      # 设置 dbPath、生成并填入 jwtSecret
cargo run -- create-app                 # 添加一个 app（保存输出的 API key）
cargo run -- serve                      # 默认 127.0.0.1:8080；不带子命令等价
python3 web/serve.py --app-key <上面保存的 API key>   # http://localhost:8000
```

`serve` / `create-app` 都支持全局 `--config <path>` 指定配置文件（默认 `config.yaml`），
`create-app` 从该配置的 `dbPath` 找到数据库。`web/serve.py` 也支持 `--rust-url`
（默认 `http://127.0.0.1:8080`）、`APP_API_KEY` / `RUST_BASE_URL` 环境变量，位置参数是端口（默认 8000）。

客户端连接 `ws://127.0.0.1:8080/acp`，依次 `initialize`、`authenticate`（用
`accessToken`），然后 `session/new` / `session/prompt`。`GET /health` 返回 `ok`。
`POST /api/access_token` 由租户服务端调用，不面向浏览器。
`POST /api/llm` 是一次普通的、带 `Bearer <accessToken>` 的无状态补全：服务端用 token 选中
app 的 LLM 配置，按调用方给的 `prompt` 返回 `{ "text": ... }`，不写任何库。浏览器不直接调它，
而是请求同源的 Python `POST /api/llm`，由 Python 补上 Authorization 再转发到 Rust —— 这样没有
CORS 预检，浏览器侧也不需要任何凭证。演示页用它给会话起标题，标题只存在浏览器本地。

## 工具

- `bash`：`bash -c`，每次调用都在自己的临时目录里运行，返回 exit code 和
  stdout/stderr；工作目录调用结束即删除，不跨调用保留。需要跨轮次引用的文件请
  放到客户端自己的 blob 存储

同一条 assistant 消息里的多个工具调用并行执行，最多 4 个同时执行（服务端限制）；单条模型回复最多接受 64 个调用；单轮工具循环上限 32（服务端限制）。工具无审批、无沙箱，仅适合内网或受信环境。

## 上下文

- `tiktoken-rs` 精确计数（模块名 `llm_token`，避免和 `accessToken` 混淆），按 app 配置模型窗口和 token 预算
- 超预算时依次：在 prompt 中省略最旧工具结果 → 摘要压缩旧轮次（session 级
  checkpoint）→ 硬裁剪；SQLite 中的原始历史不变
- 系统提示和最新一轮永不被静默截断；放不下时返回 `context_overflow`
- 请求体按消息逐条流式拼装，支持 128k+ 上下文

## 存储

持久化拆成两个 trait：`SessionStore` 管 app 配置和 session 元数据（事务性强、
延迟低），`MessageStore` 只做"按 session 追加消息 + 按 session 顺序读消息"，不含
任何聚合查询，以后可以换成日志服务；`Store` 把两者组合起来供服务使用。
`SqliteStore` 同时实现这两个 trait（单写入线程、FIFO、退出时 drain）。会话的
**生存期不在这里管理**：没有 TTL 配置、没有 GC 任务，也没有"最近活动"时间戳。
换成 Redis 等后端后，空闲会话由存储层的 key TTL / 外部清理服务负责。

三张表均为单数：`app`（app 配置）、`session`（checkpoint、`max_turn_id`、
`next_seq`、`deleted_at`）、`message`（消息记录）。`session` 和
`message` 的主键都带 `subject_id`：`(app_id, subject_id, session_id[, seq])`。
`turn_id` 和 `seq` 都由 `session` 行上的计数器原子分配，不再从消息表做 `MAX()`；
失败的轮次/写入会留下号码空洞，只要求单调。`message` 每行是一条消息，列有
`app_id`、`subject_id`、`session_id`、`turn_id`、`seq`、`role`（`system` /
`developer` / `user` / `assistant` / `tool`）、`content`、`tool_calls`（JSON 数组）、
`tool_call_id`、`tool_name`、`created_at`、`model`、`tokens`、`tokenizer`。`created_at`
是 ISO-8601 UTC 文本（如 `2026-12-10T03:04:05.123Z`）；`model` 是这条消息对应的模型名：
user / tool 等请求侧消息记请求的模型名，assistant 消息记 provider 在 SSE 响应中报告的
模型名；未报告或未写入时为 NULL，不做回退。`tokens` 是写入时算一次的精确 token 数
（含消息开销和工具调用），`tokenizer` 用 `u8` 枚举值（0=`cl100k_base`、1=`o200k_base`、
2=`p50k_base`、3=`r50k_base`）记录是哪个 tokenizer 算的；两者不匹配时缓存失效，在
阻塞线程上重算并写回。prompt 装配直接复用有效缓存，不再对整段历史反复做 BPE 编码。
压缩/裁剪只影响发给模型的 prompt，库里的原始消息不变。
`bash` 的单流输出上限为 32k 字符，避免大工具输出挤占上下文。

`snapshot()` 先读消息记录再读 checkpoint；写入顺序相反（先消息、后 checkpoint），
因此摘要只会落后于可见历史。checkpoint 带 `turn_id`，只覆盖完整的轮次。

**表结构变更不做启动迁移**：直接删除 `dbPath` 指向的 db 文件后重新启动（app 需要重新
`create-app`）。

## Web 演示页

`web/index.html` 是独立的纯前端页（无构建步骤），支持流式 Markdown、可折叠的
推理过程、可展开/收起的工具调用卡片和取消。界面上**没有 app API key 输入框**：
app key 在 `web/serve.py` 启动时指定，浏览器只调用 `/api/access_token` 拿到 JWT。
右上角只是一个连接指示灯（WebSocket 打开即绿灯），不显示会话数、当前会话、Python 交互等文字。

左侧会话栏用 `session/list` 列出当前 subject 的会话；**一条 WebSocket 上可以同时
拥有多个会话**，每个会话在自己的 pane 里独立渲染。点击某项用 `session/load` 把它
加入本连接并切换显示，不会开第二条连接；列表/显示/输入在切换时都可用。有未完成的
prompt 时只把「发送」按钮置灰（取消按钮仍针对正在回复的那个会话），其它操作照常。
本地 `sessionStorage` 保存多个会话各自的 transcript；有 transcript 就本地回放，
没有则通过 `session/load` 从服务端补回；重连时用新的 `accessToken` 重新认证，并对
每个会话重新 claim。只有点左侧「＋」才调用 `session/new`；每项右侧的「×」用
`session/delete` 软删除会话。侧栏**没有刷新按钮**，也不在每次切换/发消息后重新拉列表：
页面自己维护会话列表，按 session id（UUIDv7 创建顺序）在本地排序，新建/删除只更新本地状态。
会话标题由前端在首条消息后经 Python 调用一次 `POST /api/llm` 生成，**只写入 sessionStorage**，不发给 agent 服务保存；
列表优先显示标题，并附 id 末 4 位便于区分（UUIDv7 前缀相同）。

直接打开，或：

```bash
python3 web/serve.py --app-key <API key>   # http://localhost:8000，带 /health 和 /api/access_token
```

前端目前用手写的轻量 JSON-RPC 层（约 30 行），以保持零构建、可 `file://` 直接打开。
**真实项目推荐直接使用官方 `@agentclientprotocol/sdk`**（TypeScript，提供类型安全的
client 与 WebSocket transport）；那需要引入打包步骤，不适合当前这个零依赖演示页。

## 测试

```bash
cargo test
cargo clippy --all-targets
```

端到端测试使用 mock OpenAI SSE 服务器和真实 ACP 客户端，覆盖认证（含
`/api/access_token` 换票）、多租户/多 subject 隔离、流式、取消、工具并行、摘要压缩、
断线续聊和重启恢复。
