# harness-agent

一个最小可用的多租户服务端 agent，Rust 实现，通过 WebSocket 接入
[Agent Client Protocol (ACP) v1](https://agentclientprotocol.com/)。

- 官方 Rust SDK：`agent-client-protocol` + `agent-client-protocol-http`
- 传输：`/acp`（WebSocket；同一端点也支持 HTTP/SSE 和 `DELETE` 关闭），`/health` 健康检查
- 多租户：一个端点服务多个 app，用 ACP 原生 `authenticate` 绑定 app token
- session 按 `(app_id, session_id)` 隔离，ID 为无连字符的 UUID v7；断线后
  `sessionTtlSecs`（默认 900 秒）内可凭 id 续聊
- 服务端 agent loop：流式 LLM → 并行执行工具 → 结果回灌，直到最终回复
- 工具执行后端通过 `ExecutionBackend` 注入，默认 `SubprocessBackend` 仅供演示；可扩展为容器/远程沙箱服务
- 取消时尽快停止工具执行；turn 未完全退出前 session 仍拒绝新 prompt，turn id 单调递增
- 精确 token 预算、摘要 checkpoint、大工具结果外挂、大窗口流式请求
- 内置 `bash` 和 `tool_result_get`

## 协议

标准 ACP v1，不扩展方法。用到的标准方法：

- `initialize` / `authenticate`（`app-token`，token 放在 `_meta.token`）
- `session/new` / `session/prompt` / `session/cancel`

其余方法未注册，SDK 返回 `Method not found`。除 `initialize` / `authenticate`
外的 session 方法在认证前返回 `auth_required`。工具进度使用标准的
`tool_call` / `tool_call_update`；模型推理（`reasoning_content` 等）作为标准
`agent_thought_chunk` 推送，不写入历史；取消以 `stopReason: "cancelled"` 收尾。

错误只使用标准 JSON-RPC/ACP 码，`data.reason` 给出稳定判别子（如
`invalid_token`、`timeout`、`turn_in_progress`、`context_overflow`）。

## 配置

服务配置一个文件，每个 app 一个文件。示例见 `config.example.yaml` 和
`apps/example.yaml`，字段含义与默认值都写在示例注释里。要点：

- `config.yaml`：`bindAddr`、`appsDir`、`sessionTtlSecs`，启动时读取
- `appsDir` 目录下每个 `*.yaml` / `*.yml` 是一个 app（示例模板除外），配置
  自己的 LLM、上下文预算、工具超时、系统提示词；token 和 apiKey 内联
- app 文件在每次 `authenticate` 时重新读取（热加载）

`config.yaml` 和 `apps/` 下的真实 app 文件已在 `.gitignore` 中忽略。

## 运行

```bash
cp config.example.yaml config.yaml           # 设置 appsDir 等
cp apps/example.yaml apps/local.yaml    # 填 token 和 LLM 地址
cargo run                                    # 默认 127.0.0.1:8080
```

客户端连接 `ws://127.0.0.1:8080/acp`，依次 `initialize`、`authenticate`，
然后 `session/new` / `session/prompt`。`GET /health` 返回 `ok`。

## 工具

- `bash`：`bash -c`，cwd 为该 session 的临时工作目录，返回 exit code 和
  stdout/stderr
- `tool_result_get`：按 `ref` 分页读取被外挂的完整工具输出

同一条 assistant 消息里的多个工具调用并行执行，最多 `maxConcurrentToolCalls` 个同时执行（app 级配置，默认 4）；单条模型回复最多接受 64 个调用；单轮工具循环上限 `maxToolIterations`（默认 32）。工具无审批、无沙箱，仅适合内网或受信环境。

## 上下文

- `tiktoken-rs` 精确计数，按 app 配置模型窗口和 token 预算
- 超预算时依次：外挂最旧工具结果 → 摘要压缩旧轮次（session 级 checkpoint）→
  硬裁剪
- 大工具结果完整落盘，只注入预览；模型用 `tool_result_get(ref)` 取回全文
- 系统提示和最新一轮永不被静默截断；放不下时返回 `context_overflow`
- 请求体按消息逐条流式拼装，支持 128k+ 上下文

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
流式、取消、工具并行、摘要压缩、工具结果外挂和断线续聊。
