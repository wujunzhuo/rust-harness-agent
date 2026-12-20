//! Context policy: server defaults, resolved per-agent policy and overrides.

use serde::Deserialize;

use crate::llm::TokenizerKind;

use super::{
    DEFAULT_COMPRESS_AT_RATIO, DEFAULT_ESTIMATION_MARGIN_TOKENS, DEFAULT_MAX_COMPRESSION_RETRIES,
    DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MAX_TURNS, DEFAULT_MODEL_WINDOW,
    DEFAULT_SAFETY_MARGIN_TOKENS, DEFAULT_SUMMARY_MAX_TOKENS, DEFAULT_SUMMARY_TARGET_RATIO,
};

/// Default context policy applied to every agent before per-agent overrides
/// and model-limit lookup.
#[derive(Debug, Clone)]
pub struct ContextDefaults {
    pub safety_margin_tokens: usize,
    /// Conservative headroom added to pre-flight token estimates.
    pub estimation_margin_tokens: usize,
    /// Max stricter-compression retries when the provider reports a
    /// context-length overflow.
    pub max_compression_retries: usize,
    pub token_budget: Option<usize>,
    pub max_turns: usize,
    pub compress_at_ratio: f64,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: f64,
    pub summary_max_tokens: usize,
    pub tokenizer: TokenizerKind,
}

impl Default for ContextDefaults {
    fn default() -> Self {
        Self {
            safety_margin_tokens: DEFAULT_SAFETY_MARGIN_TOKENS,
            estimation_margin_tokens: DEFAULT_ESTIMATION_MARGIN_TOKENS,
            max_compression_retries: DEFAULT_MAX_COMPRESSION_RETRIES,
            token_budget: None,
            max_turns: DEFAULT_MAX_TURNS,
            compress_at_ratio: DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: DEFAULT_SUMMARY_MAX_TOKENS,
            tokenizer: TokenizerKind::default(),
        }
    }
}

/// Optional per-agent overrides for context/compression tuning.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ContextOverrides {
    pub model_window: Option<usize>,
    pub max_output_tokens: Option<usize>,
    pub safety_margin_tokens: Option<usize>,
    pub estimation_margin_tokens: Option<usize>,
    pub max_compression_retries: Option<usize>,
    pub token_budget: Option<usize>,
    pub max_turns: Option<usize>,
    pub compress_at_ratio: Option<f64>,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: Option<f64>,
    pub summary_max_tokens: Option<usize>,
}

/// Context window policy, per agent.
#[derive(Debug, Clone)]
pub struct ContextPolicy {
    /// Model's total context window in tokens (e.g. 131072 for 128k models).
    pub model_window: usize,
    /// Tokens reserved for the model's next reply.
    pub max_output_tokens: usize,
    /// Headroom kept below the theoretical window.
    pub safety_margin_tokens: usize,
    /// Conservative headroom added to pre-flight estimates to absorb tokenizer
    /// differences and server-injected system prompts/tools.
    pub estimation_margin_tokens: usize,
    /// Max retries with a stricter compression target after a context-length 400.
    pub max_compression_retries: usize,
    /// Explicit history budget. When `None`, derived from the model window
    /// minus output reservation, safety margin, system prompt and tool specs.
    pub token_budget: Option<usize>,
    /// Maximum number of recent user turns to retain.
    pub max_turns: usize,
    /// Compress when the history reaches this fraction of the budget.
    pub compress_at_ratio: f64,
    /// Absolute compression trigger in tokens; overrides the ratio when set.
    pub compress_at_tokens: Option<usize>,
    /// Target fill fraction of the budget after compression.
    pub summary_target_ratio: f64,
    /// Maximum tokens in a generated summary.
    pub summary_max_tokens: usize,
    /// BPE encoding used for counting.
    pub tokenizer: TokenizerKind,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self {
            model_window: DEFAULT_MODEL_WINDOW,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            safety_margin_tokens: DEFAULT_SAFETY_MARGIN_TOKENS,
            estimation_margin_tokens: DEFAULT_ESTIMATION_MARGIN_TOKENS,
            max_compression_retries: DEFAULT_MAX_COMPRESSION_RETRIES,
            token_budget: None,
            max_turns: DEFAULT_MAX_TURNS,
            compress_at_ratio: DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: DEFAULT_SUMMARY_MAX_TOKENS,
            tokenizer: TokenizerKind::Cl100kBase,
        }
    }
}

impl ContextPolicy {
    /// Merge server-wide [`ContextDefaults`], per-agent [`ContextOverrides`]
    /// and the model's default limits into one resolved context policy.
    pub fn resolve(
        defaults: &ContextDefaults,
        overrides: ContextOverrides,
        default_model_window: usize,
        default_max_output_tokens: usize,
    ) -> Self {
        let model_window = overrides.model_window.unwrap_or(default_model_window);
        let max_output_tokens = overrides
            .max_output_tokens
            .unwrap_or(default_max_output_tokens);
        let safety_margin_tokens = overrides
            .safety_margin_tokens
            .unwrap_or(defaults.safety_margin_tokens);
        let estimation_margin_tokens = overrides
            .estimation_margin_tokens
            .unwrap_or(defaults.estimation_margin_tokens);
        let max_compression_retries = overrides
            .max_compression_retries
            .unwrap_or(defaults.max_compression_retries);
        let max_turns = overrides
            .max_turns
            .unwrap_or(defaults.max_turns)
            .clamp(1, 1_000);
        let compress_at_ratio = overrides
            .compress_at_ratio
            .unwrap_or(defaults.compress_at_ratio)
            .clamp(0.01, 1.0);
        let summary_target_ratio = overrides
            .summary_target_ratio
            .unwrap_or(defaults.summary_target_ratio)
            .clamp(0.01, 1.0);
        Self {
            model_window,
            max_output_tokens,
            safety_margin_tokens,
            estimation_margin_tokens,
            max_compression_retries,
            token_budget: overrides.token_budget.or(defaults.token_budget),
            max_turns,
            compress_at_ratio,
            compress_at_tokens: overrides.compress_at_tokens.or(defaults.compress_at_tokens),
            summary_target_ratio,
            summary_max_tokens: overrides
                .summary_max_tokens
                .unwrap_or(defaults.summary_max_tokens),
            tokenizer: defaults.tokenizer,
        }
    }

    /// Hard history cap: the model window minus reply/safety reservations and
    /// the system prompt/tool definitions. `None` means the fixed parts alone
    /// do not fit and the turn must fail with `context_overflow`.
    pub fn window_budget(&self, reserved_tokens: usize) -> Option<usize> {
        let available = self
            .model_window
            .checked_sub(self.max_output_tokens)?
            .checked_sub(self.safety_margin_tokens)?
            .checked_sub(reserved_tokens)?;
        (available > 0).then_some(available)
    }

    /// Target history budget used for trimming/compression.
    ///
    /// This is the explicit `token_budget` when set (capped by
    /// [`Self::window_budget`]), otherwise the full hard cap. The hard cap is
    /// still enforced separately so the newest turn may exceed this target
    /// rather than being rejected while the model window has room.
    pub fn history_budget(&self, reserved_tokens: usize) -> Option<usize> {
        let hard = self.window_budget(reserved_tokens)?;
        Some(self.token_budget.unwrap_or(hard).min(hard))
    }

    /// Token count at which compression starts.
    pub fn compress_threshold(&self, budget: usize) -> usize {
        let ratio = (budget as f64 * self.compress_at_ratio).round() as usize;
        self.compress_at_tokens
            .map(|tokens| tokens.min(budget))
            .unwrap_or(ratio)
            .clamp(1, budget.max(1))
    }

    /// How many tokens of recent turns to keep after compression.
    pub fn retained_target(&self, budget: usize) -> usize {
        ((budget as f64 * self.summary_target_ratio).round() as usize).clamp(1, budget.max(1))
    }

    /// Token budget for one summarization request's conversation chunk.
    pub fn summarization_chunk_budget(&self) -> usize {
        self.model_window
            .saturating_sub(self.max_output_tokens)
            .saturating_sub(self.safety_margin_tokens)
            .saturating_sub(self.summary_max_tokens)
            // Room for the summary instruction and message framing.
            .saturating_sub(256)
            .max(1_024)
    }
}
