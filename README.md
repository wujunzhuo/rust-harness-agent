# harness-agent

多租户服务端 agent，Rust 实现，通过 WebSocket 提供 ACP v1。

## 设计

- 三层命名空间：`app`（服务端租户）→ `subject`（租户的终端用户，对 Rust 透明的 opaque 身份）→ `session`（会话）
- app API key 只存在于租户服务端（Python）；浏览器只拿 JWT 连接 ACP
- 一条 WebSocket 可同时拥有多个 session；同一个 session 仍只允许一条连接占用
- 会话按创建顺序展示；不实现 TTL、GC 或"最近活动"排序，生命周期交给存储层
- 工具执行、token 预算、上下文压缩和摘要 checkpoint 都在服务端完成

## 接口

- `/acp`：ACP v1 WebSocket（也支持 HTTP/SSE 与 `DELETE`）
- `/health`：健康检查
- `POST /api/access_token`：租户服务端用 app API key + subject 换 JWT
- `GET /api/app`：Bearer JWT 返回 app 表里的请求模型名、`contextModelWindow`（NULL 表示自动发现）和 `contextMaxOutputTokens`，供页面标题栏展示
- `POST /api/v1/chat/completions`：OpenAI 兼容的无状态透传代理，Bearer JWT 选择 app；请求体原样转发（仅在缺少 `model` 时补上服务端记录的值），响应含 SSE 原样回传，不写库

Python 服务 `web/serve.py` 对外暴露同源的 `/api/config`（返回 wsUrl）、
`/api/access_token`、`/api/app` 与 `/api/v1/chat/completions`；后三者转发到 agent API 服务，浏览器不需要任何凭证。

## 功能

- ACP：`initialize`、`authenticate`、`session/new`、`session/list`、`session/load`、
  `session/prompt`、`session/cancel`、`session/delete`
- 流式回复、推理块、工具调用卡片、取消
- 上下文：精确 token 计数，超预算时依次省略旧工具结果、摘要压缩、硬裁剪
- 内置 `bash` 工具，同一消息里的多个工具调用并行执行
- 前端多会话分 pane 渲染；会话标题由一次补全生成并只存本地，空会话显示「新会话」
- 页面自动使用 Python 返回的 wsUrl 连接，失败每 5 秒重连
- 最新回复下方显示 provider 报告的 model 与 token 用量（标准 ACP `usage` 字段；provider 未返回则不显示）

## 配置与运行

`config.yaml`（必需，示例见 `config.example.yaml`）：监听地址、SQLite 路径、
持久化的 `jwtSecret`（至少 32 字节，重启不可变）、`jwtTtlSecs`。

```bash
cp config.example.yaml config.yaml       # 填入 jwtSecret
cargo run -- create-app                  # 生成 app id 与 API key（可加 --model-window 固定上下文窗口）
cargo run -- serve
# 不传 --model-window 时，ACP 连接在 authenticate 阶段从 provider 的
# /v1/models 读取 max_model_len；失败则回退到内置的 128K。
python3 web/serve.py --app-key <API key> \
  [--host 127.0.0.1] [--port 8000] \
  [--api-url http://127.0.0.1:8080] [--ws-url ws://127.0.0.1:8080/acp]
```

## 测试

```bash
cargo test
cargo clippy --all-targets
```
