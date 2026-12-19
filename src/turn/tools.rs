//! Tool-call execution and live event emission for one turn.

use futures::future::join_all;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use crate::context::ToolCallRequest;
use crate::error::ToolError;
use crate::tool::{ToolContext, ToolResult};

use super::event::TurnEvent;
use super::run::TurnNotifier;

/// Run every tool call requested by one assistant message.
///
/// Calls within a message are independent and run in parallel (see
/// [`execute_tool_calls`]). Each call emits a [`TurnEvent::ToolCall`] up front
/// and a [`TurnEvent::ToolResult`] when it finishes.
///
/// After cancellation, results are still returned for persistence, with an
/// error for each interrupted call.
pub(super) async fn run_tool_calls(
    notify: &TurnNotifier,
    agent: &ToolContext,
    session_id: &str,
    turn_id: u64,
    calls: &[ToolCallRequest],
    token: &CancellationToken,
    deadline: Instant,
) -> Vec<Result<ToolResult, ToolError>> {
    let session_label = session_id.to_string();
    for call in calls {
        tracing::info!(
            session_id = %session_label,
            turn_id = turn_id,
            call_id = %call.id,
            tool = %call.name,
            "tool call started"
        );
        send_tool_call_started(notify, call);
    }

    // The callback owns clones of the turn notifier and session id, and is
    // cloned into each parallel task — no `Sync` bound needed.
    let notify_cx = notify.clone();
    let on_result = move |call: &ToolCallRequest, result: &Result<ToolResult, ToolError>| {
        match result {
            Ok(result) => tracing::info!(
                session_id = %session_label,
                turn_id = turn_id,
                call_id = %call.id,
                tool = %call.name,
                output_chars = result.text.chars().count(),
                "tool call finished"
            ),
            Err(err) => tracing::warn!(
                session_id = %session_label,
                turn_id = turn_id,
                call_id = %call.id,
                tool = %call.name,
                err = %err,
                "tool call failed"
            ),
        }
        send_tool_call_finished(&notify_cx, call, result);
    };
    execute_tool_calls(agent, calls, token, deadline, on_result).await
}

/// Fan out independent tool calls, bounded by the agent semaphore and racing cancellation.
///
/// Each call is bounded by one absolute `deadline`, including queue time
/// (see [`execute_one`]). `on_result` is invoked per call as it finishes,
/// including interrupted calls, so every announced call receives a terminal
/// update. It is cloned into every task, so it must be `Clone + Send`.
async fn execute_tool_calls<F>(
    agent: &ToolContext,
    calls: &[ToolCallRequest],
    token: &CancellationToken,
    deadline: Instant,
    on_result: F,
) -> Vec<Result<ToolResult, ToolError>>
where
    F: Fn(&ToolCallRequest, &Result<ToolResult, ToolError>) + Clone + Send,
{
    let futures = calls.iter().map(|call| {
        let agent = agent.clone();
        let call = call.clone();
        let token = token.clone();
        let on_result = on_result.clone();
        let span = tracing::info_span!("tool_call", tool = %call.name, call_id = %call.id);
        async move {
            let result = execute_one(&agent, &call, deadline, &token)
                .instrument(span)
                .await;
            on_result(&call, &result);
            result
        }
    });
    join_all(futures).await
}

/// Execute a single tool call under one absolute deadline. The deadline
/// covers both waiting for a concurrency slot and running the tool itself.
/// Timeout and cancellation signal the backend and wait for its cleanup.
async fn execute_one(
    agent: &ToolContext,
    call: &ToolCallRequest,
    deadline: Instant,
    cancellation: &CancellationToken,
) -> Result<ToolResult, ToolError> {
    let arguments = parse_arguments(&call.arguments)?;
    let Some(tool) = agent.tools.get(&call.name) else {
        return Err(ToolError::UnknownTool(call.name.clone()));
    };
    let child_token = cancellation.child_token();
    let timer = tokio::time::sleep_until(deadline);
    tokio::pin!(timer);
    let permit = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(ToolError::Interrupted),
        _ = &mut timer => return Err(tool_timeout_message(call)),
        permit = agent.tool_semaphore.clone().acquire_owned() => {
            permit.map_err(|_| ToolError::ExecutionLimitClosed)?
        }
    };
    let execution = tool.execute(arguments, agent, &child_token);
    tokio::pin!(execution);
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => {
            child_token.cancel();
            let _ = execution.await;
            Err(ToolError::Interrupted)
        }
        result = &mut execution => result,
        _ = &mut timer => {
            child_token.cancel();
            let _ = execution.await;
            Err(tool_timeout_message(call))
        }
    };
    drop(permit);
    result
}

fn tool_timeout_message(call: &ToolCallRequest) -> ToolError {
    ToolError::TimedOut {
        tool: call.name.clone(),
    }
}

/// Parse accumulated argument fragments. Empty arguments mean "no arguments"
/// (valid for argument-less tools); anything else must be JSON.
fn parse_arguments(raw: &str) -> Result<serde_json::Value, ToolError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(serde_json::json!({}));
    }
    serde_json::from_str(trimmed).map_err(|e| ToolError::InvalidArguments(e.to_string()))
}

/// Emit a [`TurnEvent::ToolCall`] announcing a tool call.
fn send_tool_call_started(notify: &TurnNotifier, call: &ToolCallRequest) {
    let arguments = parse_arguments(&call.arguments).unwrap_or_default();
    notify(TurnEvent::ToolCall {
        id: call.id.clone(),
        name: call.name.clone(),
        arguments,
    });
}

/// Emit a [`TurnEvent::ToolResult`] with the output text or an error message.
fn send_tool_call_finished(
    notify: &TurnNotifier,
    call: &ToolCallRequest,
    result: &Result<ToolResult, ToolError>,
) {
    let (result_text, error_text) = match result {
        Ok(tool_result) => (Some(tool_result.text.clone()), None),
        Err(message) => (None, Some(format!("error: {message}"))),
    };
    notify(TurnEvent::ToolResult {
        id: call.id.clone(),
        result: result_text,
        error: error_text,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolRegistry;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn call(id: &str, name: &str, arguments: &str) -> ToolCallRequest {
        ToolCallRequest {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    fn agent_with(tool: impl crate::tool::Tool + 'static) -> ToolContext {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(tool));
        ToolContext::new(
            Arc::new(registry),
            Arc::new(tokio::sync::Semaphore::new(
                crate::policy::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
            )),
        )
    }

    #[derive(Debug, Default)]
    struct TestEcho;

    #[async_trait::async_trait]
    impl crate::tool::Tool for TestEcho {
        fn name(&self) -> &str {
            "echo"
        }
        fn description(&self) -> &str {
            "Echo the given message back verbatim."
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "properties": {
                    "message": { "type": "string", "description": "Text to echo" }
                },
                "required": ["message"],
            })
        }
        async fn execute(
            &self,
            arguments: serde_json::Value,
            _ctx: &ToolContext,
            _cancellation: &CancellationToken,
        ) -> Result<ToolResult, ToolError> {
            let message = arguments
                .get("message")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| ToolError::failed("missing or invalid 'message' argument"))?;
            Ok(ToolResult::text(
                serde_json::to_string(&serde_json::json!({ "echoed": message }))
                    .unwrap_or_default(),
            ))
        }
    }

    /// Tool that sleeps forever unless the timeout drops it.
    struct SleepTool;

    #[async_trait::async_trait]
    impl crate::tool::Tool for SleepTool {
        fn name(&self) -> &str {
            "sleep"
        }
        fn description(&self) -> &str {
            "sleeps"
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }
        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
            cancellation: &CancellationToken,
        ) -> Result<ToolResult, ToolError> {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(30)) => Ok(ToolResult::text("done")),
                _ = cancellation.cancelled() => Err(ToolError::failed("cancelled")),
            }
        }
    }

    /// Tool that only completes when a sibling call runs alongside it.
    struct BarrierTool(Arc<tokio::sync::Barrier>);

    #[async_trait::async_trait]
    impl crate::tool::Tool for BarrierTool {
        fn name(&self) -> &str {
            "barrier"
        }
        fn description(&self) -> &str {
            "waits for its sibling call"
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }
        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
            _cancellation: &CancellationToken,
        ) -> Result<ToolResult, ToolError> {
            tokio::time::timeout(Duration::from_secs(5), self.0.wait())
                .await
                .map_err(|_| {
                    ToolError::failed("barrier never filled: calls did not run in parallel")
                })?;
            Ok(ToolResult::text("released"))
        }
    }

    // -- execute_one ---------------------------------------------------------

    #[tokio::test]
    async fn known_tool_result_is_returned() {
        let agent = agent_with(TestEcho);
        let result = execute_one(
            &agent,
            &call("c1", "echo", r#"{"message":"hi"}"#),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .expect("echo should succeed");
        assert_eq!(result.text, r#"{"echoed":"hi"}"#);
    }

    #[tokio::test]
    async fn unknown_tool_is_an_error() {
        let agent = agent_with(TestEcho);
        let err = execute_one(
            &agent,
            &call("c1", "missing", "{}"),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("unknown tool"), "{err}");
    }

    #[tokio::test]
    async fn argument_parsing_rules() {
        let agent = agent_with(TestEcho);
        // Garbage JSON is an error, not a panic.
        let err = execute_one(
            &agent,
            &call("c1", "echo", "{broken"),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("malformed JSON"), "{err}");
        // Empty arguments mean `{}` (valid for argument-less tools); echo
        // then rejects the missing `message`.
        let err = execute_one(
            &agent,
            &call("c1", "echo", "  "),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("message"), "{err}");
    }

    #[tokio::test]
    async fn tool_timeout_fires_promptly() {
        let agent = agent_with(SleepTool);
        let start = std::time::Instant::now();
        let err = execute_one(
            &agent,
            &call("c1", "sleep", "{}"),
            Instant::now() + Duration::from_millis(100),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    // -- execute_tool_calls fan-out ------------------------------------------

    #[tokio::test]
    async fn tool_fanout_obeys_semaphore_limit() {
        struct ActiveTool(Arc<AtomicUsize>, Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl crate::tool::Tool for ActiveTool {
            fn name(&self) -> &str {
                "active"
            }
            fn description(&self) -> &str {
                "tracks active calls"
            }
            fn input_schema(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            async fn execute(
                &self,
                _args: serde_json::Value,
                _ctx: &ToolContext,
                cancellation: &CancellationToken,
            ) -> Result<ToolResult, ToolError> {
                let active = self.0.fetch_add(1, Ordering::SeqCst) + 1;
                self.1.fetch_max(active, Ordering::SeqCst);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(30)) => {},
                    _ = cancellation.cancelled() => {},
                }
                self.0.fetch_sub(1, Ordering::SeqCst);
                Ok(ToolResult::text("ok"))
            }
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ActiveTool(active, peak.clone())));
        let agent = ToolContext::new(Arc::new(registry), Arc::new(tokio::sync::Semaphore::new(2)));
        let calls: Vec<_> = (0..8)
            .map(|i| call(&format!("c{i}"), "active", "{}"))
            .collect();
        let outcomes = execute_tool_calls(
            &agent,
            &calls,
            &CancellationToken::new(),
            Instant::now() + Duration::from_secs(3),
            |_, _| {},
        )
        .await;
        assert!(outcomes.iter().all(Result::is_ok));
        assert_eq!(peak.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn queue_wait_counts_toward_the_tool_deadline() {
        let base = agent_with(SleepTool);
        // No permits are ever released, so the call can only leave by timeout.
        let agent = ToolContext::new(base.tools.clone(), Arc::new(tokio::sync::Semaphore::new(0)));
        let start = Instant::now();
        let err = execute_one(
            &agent,
            &call("c1", "sleep", "{}"),
            Instant::now() + Duration::from_millis(100),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn cancellation_waits_for_tool_cleanup_before_releasing_slot() {
        struct CleanupTool(Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl crate::tool::Tool for CleanupTool {
            fn name(&self) -> &str {
                "cleanup"
            }
            fn description(&self) -> &str {
                "simulates cancellation cleanup"
            }
            fn input_schema(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            async fn execute(
                &self,
                _args: serde_json::Value,
                _ctx: &ToolContext,
                cancellation: &CancellationToken,
            ) -> Result<ToolResult, ToolError> {
                cancellation.cancelled().await;
                tokio::time::sleep(Duration::from_millis(100)).await;
                self.0.store(1, Ordering::SeqCst);
                Err(ToolError::failed("cancelled after cleanup"))
            }
        }

        let cleaned = Arc::new(AtomicUsize::new(0));
        let base = agent_with(CleanupTool(cleaned.clone()));
        let agent = ToolContext::new(base.tools.clone(), Arc::new(tokio::sync::Semaphore::new(1)));
        let token = CancellationToken::new();
        let task_token = token.clone();
        let task_app = agent.clone();
        let task = tokio::spawn(async move {
            execute_one(
                &task_app,
                &call("c1", "cleanup", "{}"),
                Instant::now() + Duration::from_secs(3),
                &task_token,
            )
            .await
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        token.cancel();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!task.is_finished(), "turn must wait for backend cleanup");
        assert_eq!(cleaned.load(Ordering::SeqCst), 0);
        assert_eq!(agent.tool_semaphore.available_permits(), 0);

        assert!(
            task.await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("cancelled")
        );
        assert_eq!(cleaned.load(Ordering::SeqCst), 1);
        assert_eq!(agent.tool_semaphore.available_permits(), 1);
    }

    #[tokio::test]
    async fn independent_calls_run_in_parallel() {
        // Both calls wait on the same 2-party barrier: they only complete if
        // the loop actually runs them concurrently.
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let agent = agent_with(BarrierTool(barrier));
        let calls = vec![call("c1", "barrier", "{}"), call("c2", "barrier", "{}")];
        let token = CancellationToken::new();
        let outcomes = execute_tool_calls(
            &agent,
            &calls,
            &token,
            Instant::now() + Duration::from_secs(10),
            |_, _| {},
        )
        .await;
        assert!(
            outcomes.iter().all(|outcome| outcome.is_ok()),
            "{outcomes:?}"
        );
    }

    #[tokio::test]
    async fn cancelled_turn_reports_terminal_results_for_announced_calls() {
        let agent = agent_with(SleepTool);
        let calls = vec![call("c1", "sleep", "{}")];
        let token = CancellationToken::new();
        token.cancel();

        let fired = Arc::new(AtomicUsize::new(0));
        let counter = fired.clone();
        let outcomes = execute_tool_calls(
            &agent,
            &calls,
            &token,
            Instant::now() + Duration::from_secs(5),
            move |_, _| {
                counter.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await;

        assert!(outcomes.iter().all(|outcome| outcome.is_err()));
        assert_eq!(fired.load(Ordering::SeqCst), calls.len());
    }
}
