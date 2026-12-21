# AG-UI Streaming

You are an agent implementing or debugging an AG-UI 1.0 client for `/v1/turn`. Read [Conventions](conventions.md) first. This document is the single owner of stream semantics; do not duplicate it in other guides.

## Response contract

- Success: HTTP 200, `Content-Type: text/event-stream`.
- Frames use standard `data: <json>\n\n` form via `ag_ui::SseFormatter`.
- A `: ping\n\n` heartbeat is emitted every 15 seconds. Clients must ignore non-`data:` lines; they are not events.
- First event is `RUN_STARTED` carrying the session id (`threadId`) and the client's `runId`.
- A terminal `RUN_FINISHED` or `RUN_ERROR` ends the stream.

## Event mapping

Engine turn events project to AG-UI events as follows:

- `MessageStart` / `Message` / `MessageEnd` → `TEXT_MESSAGE_START` / `TEXT_MESSAGE_CONTENT` / `TEXT_MESSAGE_END`.
- `Thought*` → `REASONING_MESSAGE_START` / `REASONING_MESSAGE_CONTENT` / `REASONING_MESSAGE_END`.
- `ToolCall` → `TOOL_CALL_CHUNK` with id, name, and JSON-string arguments; clients must parse arguments as JSON.
- `ToolResult` → `TOOL_CALL_RESULT` with fixed message id `assistant`.

`RUN_FINISHED` may include `result.model` and `usage: [{model, inputTokens, outputTokens, totalTokens}]`. Usage is a display-only sum for the turn. It is not billing reconciliation data and does not drive context decisions.

## Important limitations

- `RunAgentInput.messages` supplies only the last user text/image for this turn. Do not expect prior turns to be reconstructed from the request body; history comes from the session store.
- `RUN_ERROR` carries `err.to_string()`, not the stable `AgentError::reason()` code. Do not infer retryability from the message text.
- The engine's `TurnOutcome` (`EndTurn`, `Cancelled`, `MaxTurnRequests`) is not exposed as distinct AG-UI event types. A cancelled or budget-limited turn can still end with `RUN_FINISHED`.
- Cancel is request-scoped: `POST /v1/turn/cancel` triggers cancellation for the session in `X-Session-Id`, but the session slot is retained until the turn task reaches `end_turn`.
- Close releases process-local owner/turn state; it does not delete stored history.

## Image input

AG-UI 1.0 image parts use `{type:"image", source:{type:"url", value, mimeType}}`. Legacy `image_url.url` and bare `url` forms are also accepted. Missing MIME type defaults to `image/png`. Empty text with no image returns `400 empty_prompt`.

## Verification and stop conditions

Verify that:

- non-`data:` heartbeat lines are ignored without breaking the parser;
- `RUN_STARTED.threadId` matches the `X-Session-Id` response header;
- `TOOL_CALL_CHUNK.arguments` parses as JSON;
- a terminal event arrives before reporting success.

Stop when the stream ends without a terminal event, `RUN_ERROR` repeats without progress, or a session conflict suggests another owner is using the same thread. Do not treat `usage` as billing data.
