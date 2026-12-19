//! The agent turn loop.
//!
//! One user turn: append the user message, stream the assistant reply as live
//! [`TurnEvent`]s, execute any tool calls the model requests, feed results
//! back, and repeat until the model produces a final answer (or the
//! cancellation / deadline / iteration budget fires).
//!
//! Tool calls within one assistant message are independent and run **in
//! parallel**, each bounded by the per-tool timeout and racing the turn's
//! cancellation token. Progress is emitted as `TOOL_CALL_*` events by the
//! transport adapter, so client SDKs can render tool activity without any
//! agent-specific protocol.

pub mod event;
pub mod http;
mod run;
pub(crate) mod scope;
mod tools;

pub use event::TurnEvent;
pub use run::{TurnNotifier, TurnOutcome, TurnResult, TurnUsage, run_turn};
pub use scope::{TurnScope, current_scope};
