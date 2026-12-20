use super::*;
use super::build::compose_history;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

use crate::agent::config::AgentConfig;
use crate::context::{ChatMessage, ContextPolicy, Role, SummaryCheckpoint};
use crate::error::AgentError;
use crate::llm::TokenizerKind;
use crate::session::SessionRegistry;
use crate::store::TokenCounts;

fn test_llm() -> crate::llm::ChatClient {
    let cfg = AgentConfig {
        llm_base_url: "http://127.0.0.1:9/v1".into(),
        llm_api_key: String::new(),
        llm_model: Some("test-model".into()),
        llm_timeout: Duration::from_secs(5),
        tool_timeout: Duration::from_secs(5),
        turn_timeout: Duration::from_secs(30),
        context: ContextPolicy::default(),
        system_prompt: String::new(),
        max_tool_iterations: 1,
        max_concurrent_tool_calls: crate::policy::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
    };
    crate::llm::ChatClient::new(&cfg)
}

fn test_cfg() -> ContextPolicy {
    ContextPolicy {
        model_window: 8_192,
        max_output_tokens: 512,
        safety_margin_tokens: 64,
        estimation_margin_tokens: 0,
        token_budget: Some(4_000),
        tokenizer: TokenizerKind::Cl100kBase,
        ..ContextPolicy::default()
    }
}

#[tokio::test]
async fn real_prompt_baseline_avoids_unnecessary_compression() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    let long = "word ".repeat(1_000);
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::user(long.clone()),
        )
        .await
        .unwrap();
    let seq = sessions
        .history("agent", "subject", &id)
        .await
        .unwrap()[0]
        .seq;
    sessions
        .record_token_counts(
            "agent",
            "subject",
            &id,
            &TokenCounts {
                covered_seq: seq,
                prompt_tokens: 50,
                completion_tokens: 10,
                last_completion_tokens: 10,
                reasoning_tokens: 0,
                llm_calls: 1,
                estimated: false,
                turn_id: 1,
                time: 0,
            },
        )
        .await
        .unwrap();

    let cfg = ContextPolicy {
        model_window: 8_192,
        max_output_tokens: 512,
        safety_margin_tokens: 64,
        estimation_margin_tokens: 0,
        token_budget: Some(1_000),
        ..test_cfg()
    };
    let prepared = build_prompt(
        &cfg,
        "",
        0,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap();
    let Prepared::Prompt { messages, .. } = prepared else {
        panic!("expected a prompt");
    };
    // The real 50-token baseline wins over the locally over-counted ~1000.
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1].content, long);
}

#[tokio::test]
async fn fast_path_returns_system_plus_history() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    sessions
        .append("agent", "subject", &id, 1, ChatMessage::user("hello"))
        .await
        .unwrap();
    sessions
        .append("agent", "subject", &id, 1, ChatMessage::assistant("hi"))
        .await
        .unwrap();

    let prepared = build_prompt(
        &test_cfg(),
        "sys",
        10,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap();
    let Prepared::Prompt { messages, .. } = prepared else {
        panic!("expected a prompt");
    };
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[1].content, "hello");
    assert_eq!(messages[2].content, "hi");
}

#[tokio::test]
async fn checkpoint_summary_is_prepended_without_resending_covered_messages() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::user("old question"),
        )
        .await
        .unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::assistant("old answer"),
        )
        .await
        .unwrap();
    sessions
        .set_checkpoint(
            "agent",
            "subject",
            &id,
            SummaryCheckpoint {
                covered_messages: 2,
                summary: "the earlier plan".into(),
                turn_id: 1,
            },
        )
        .await
        .unwrap();

    let prepared = build_prompt(
        &test_cfg(),
        "sys",
        10,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap();
    let Prepared::Prompt { messages, .. } = prepared else {
        panic!("expected a prompt");
    };
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].content, "sys");
    assert!(messages[1].content.contains("the earlier plan"));
    assert!(messages[1].content.contains("summary"));
}

#[tokio::test]
async fn checkpoint_summary_is_followed_by_messages_after_the_checkpoint() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::user("old question"),
        )
        .await
        .unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::assistant("old answer"),
        )
        .await
        .unwrap();
    sessions
        .set_checkpoint(
            "agent",
            "subject",
            &id,
            SummaryCheckpoint {
                covered_messages: 2,
                summary: "the earlier plan".into(),
                turn_id: 1,
            },
        )
        .await
        .unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            2,
            ChatMessage::user("new question"),
        )
        .await
        .unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            2,
            ChatMessage::assistant("new answer"),
        )
        .await
        .unwrap();

    let prepared = build_prompt(
        &test_cfg(),
        "sys",
        10,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap();
    let Prepared::Prompt { messages, .. } = prepared else {
        panic!("expected a prompt");
    };
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].content, "sys");
    assert!(messages[1].content.contains("the earlier plan"));
    assert_eq!(messages[2].content, "new question");
    assert_eq!(messages[3].content, "new answer");
}

#[tokio::test]
async fn fixed_parts_that_do_not_fit_are_reported_as_overflow() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    let cfg = ContextPolicy {
        model_window: 100,
        max_output_tokens: 50,
        safety_margin_tokens: 40,
        ..test_cfg()
    };
    let err = build_prompt(
        &cfg,
        "a very long system prompt",
        100,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, AgentError::ContextOverflow { .. }), "{err}");
}

#[tokio::test]
async fn oversized_newest_turn_is_reported_instead_of_truncated() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::user("word ".repeat(3_000)),
        )
        .await
        .unwrap();
    let cfg = ContextPolicy {
        model_window: 2_048,
        max_output_tokens: 256,
        safety_margin_tokens: 64,
        token_budget: Some(300),
        ..test_cfg()
    };
    let err = build_prompt(
        &cfg,
        "sys",
        10,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, AgentError::ContextOverflow { needed, available }
            if needed > available && available == 2_048),
        "{err}"
    );
}

#[tokio::test]
async fn small_explicit_budget_does_not_reject_a_newest_turn_that_fits_the_window() {
    let sessions = SessionRegistry::new();
    let id = sessions.create("agent", "subject").await.unwrap();
    sessions
        .append(
            "agent",
            "subject",
            &id,
            1,
            ChatMessage::user("word ".repeat(1_000)),
        )
        .await
        .unwrap();
    let cfg = ContextPolicy {
        model_window: 4_096,
        max_output_tokens: 256,
        safety_margin_tokens: 64,
        token_budget: Some(300),
        ..test_cfg()
    };
    let prepared = build_prompt(
        &cfg,
        "sys",
        10,
        &test_llm(),
        Duration::from_secs(5),
        &sessions,
        "agent",
        "subject",
        &id,
        &crate::llm::LlmRequestContext::default(),
        &CancellationToken::new(),
        0,
    )
    .await
    .unwrap();
    let Prepared::Prompt { messages, .. } = prepared else {
        panic!("expected a prompt");
    };
    assert_eq!(messages.len(), 2);
    assert!(messages[1].content.starts_with("word word"));
}

#[test]
fn compose_history_places_summary_and_marker_before_the_tail() {
    let tail = vec![ChatMessage::user("new")];
    let with_summary = compose_history("old stuff", false, &tail);
    assert_eq!(with_summary.len(), 2);
    assert!(with_summary[0].content.contains("old stuff"));
    assert_eq!(with_summary[1].content, "new");

    let fallback = compose_history("old stuff", true, &tail);
    assert_eq!(fallback.len(), 3);
    assert!(fallback[1].content.contains("compression failed"));
}
