//! Model context/output limits.
//!
//! `/v1/models` does not report context size in the OpenAI spec. Deployments
//! that know their models provide a lookup; the default is deliberately
//! conservative so unknown models still get a usable budget.

use crate::context::{DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MODEL_WINDOW};

/// Look up `(context_window, max_output_tokens)` for a model id.
pub trait ModelLimits: Send + Sync {
    /// `None` means the provider selects the model.
    fn limits(&self, model: Option<&str>) -> (usize, usize);
}

/// Conservative fallback: 128K context, 4K output for every model.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultModelLimits;

impl ModelLimits for DefaultModelLimits {
    fn limits(&self, _model: Option<&str>) -> (usize, usize) {
        (DEFAULT_MODEL_WINDOW, DEFAULT_MAX_OUTPUT_TOKENS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_are_conservative() {
        let limits = DefaultModelLimits;
        assert_eq!(limits.limits(None), (131_072, 4_096));
        assert_eq!(limits.limits(Some("default-model")), (131_072, 4_096));
    }
}
