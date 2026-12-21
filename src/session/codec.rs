//! Conversions between stored DSH events and in-memory chat messages.

use crate::context::{ChatMessage, Role};
use crate::store::{MessageData, MessageKind, StoredMessage, Usage, now_millis};

pub(super) fn stored_message(
    turn_id: u64,
    msg: ChatMessage,
    model: Option<String>,
) -> StoredMessage {
    let kind = match msg.role {
        Role::User => MessageKind::User,
        Role::Assistant => MessageKind::Assistant,
        Role::Tool => MessageKind::ToolResult,
        Role::System | Role::Developer => MessageKind::System,
    };
    StoredMessage {
        seq: 0,
        time: now_millis(),
        kind,
        data: MessageData {
            role: msg.role,
            turn_id,
            content: msg.content,
            images: msg.images,
            tool_calls: msg.tool_calls,
            tool_call_id: msg.tool_call_id,
            tool_name: msg.tool_name,
            model,
        },
        surface_op: Some("append".to_string()),
        ignorable: None,
    }
}

pub(super) fn decode_messages(messages: Vec<StoredMessage>) -> Vec<ChatMessage> {
    messages
        .into_iter()
        .filter(|event| event.kind.is_transcript())
        .map(|event| ChatMessage {
            turn_id: event.data.turn_id,
            seq: event.seq as i64,
            role: event.data.role,
            content: event.data.content,
            images: event.data.images,
            tool_calls: event.data.tool_calls,
            tool_call_id: event.data.tool_call_id,
            tool_name: event.data.tool_name,
        })
        .collect()
}

/// Wrap a usage record as an append-only DSH metadata event.
pub(super) fn usage_event(
    turn_id: u64,
    counts: &Usage,
) -> Result<StoredMessage, serde_json::Error> {
    Ok(StoredMessage {
        seq: 0,
        time: counts.time,
        kind: MessageKind::Usage,
        data: MessageData {
            role: Role::System,
            turn_id,
            content: serde_json::to_string(counts)?,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            model: None,
        },
        surface_op: None,
        ignorable: Some(true),
    })
}

/// Decode a `usage` event, ignoring any other event kind or bad payload.
pub(super) fn decode_usage(event: &StoredMessage) -> Option<Usage> {
    if event.kind != MessageKind::Usage {
        return None;
    }
    serde_json::from_str(&event.data.content).ok()
}

/// A turn that ended without a final answer leaves the history unbalanced.
pub(super) fn interrupted_turn(messages: &[ChatMessage]) -> bool {
    match messages.last() {
        None => false,
        Some(msg) => match msg.role {
            Role::User | Role::Tool => true,
            Role::Assistant => !msg.tool_calls.is_empty(),
            Role::System | Role::Developer => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_round_trip_and_kind_filter() {
        let counts = Usage {
            covered_seq: 42,
            prompt_tokens: 1_234,
            completion_tokens: 56,
            last_completion_tokens: 20,
            reasoning_tokens: 8,
            llm_calls: 2,
            estimated: false,
            turn_id: 7,
            time: 123_456,
        };
        let event = usage_event(7, &counts).unwrap();
        assert_eq!(event.kind, MessageKind::Usage);
        assert_eq!(event.surface_op, None);
        assert_eq!(event.ignorable, Some(true));
        assert!(event.data.content.contains("\"promptTokens\""));
        assert!(!event.data.content.contains("\"prompt_tokens\""));
        assert_eq!(decode_usage(&event), Some(counts));

        let transcript = stored_message(7, ChatMessage::user("hi"), None);
        assert_eq!(transcript.surface_op.as_deref(), Some("append"));
        assert_eq!(transcript.ignorable, None);
        assert_eq!(decode_usage(&transcript), None);
    }
}
