//! Conversions between stored DSH events and in-memory chat messages.

use crate::context::{ChatMessage, Role};
use crate::llm::TokenizerKind;
use crate::store::{MessageData, MessageKind, StoredMessage, now_millis};

pub(super) fn stored_message(turn_id: u64, msg: ChatMessage, model: Option<String>) -> StoredMessage {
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
            tokens: msg.tokens.map(|count| count as i64),
            tokenizer: msg.tokenizer.map(|kind| kind.as_u8() as i64),
            model,
        },
    }
}

pub(super) fn decode_messages(messages: Vec<StoredMessage>) -> Option<Vec<ChatMessage>> {
    Some(
        messages
            .into_iter()
            .filter(|event| event.kind.is_transcript())
            .map(|event| ChatMessage {
                turn_id: event.data.turn_id,
                seq: event.seq as i64,
                tokens: event.data.tokens.map(|count| count as u64),
                tokenizer: event
                    .data
                    .tokenizer
                    .and_then(|value| u8::try_from(value).ok())
                    .and_then(TokenizerKind::from_u8),
                role: event.data.role,
                content: event.data.content,
                images: event.data.images,
                tool_calls: event.data.tool_calls,
                tool_call_id: event.data.tool_call_id,
                tool_name: event.data.tool_name,
            })
            .collect(),
    )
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
