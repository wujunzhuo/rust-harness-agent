//! Prompt/context assembly for one LLM call.
//!
//! The policy is intentionally ordered and observable:
//!
//! 1. **Elide old tool results** — the prompt keeps a stub; the full text
//!    stays in the session store, and longer-lived file storage is the client's job.
//! 2. **Summarize old turns** — everything older than the retained tail is
//!    compressed by an LLM into a rolling per-session checkpoint. The summary
//!    is prepended to the prompt and the raw messages stop being sent.
//! 3. **Hard-trim** — if summary + tail still exceed the budget, drop the
//!    oldest remaining turns, never the system prompt or the newest turn.
//!
//! If system prompt + tools + newest turn + output reservation cannot fit the
//! configured window, the turn fails with `context_overflow` instead of
//! silently truncating key instructions.

mod build;
mod summarize;

#[cfg(test)]
mod tests;

pub use build::{Prepared, build_prompt};
