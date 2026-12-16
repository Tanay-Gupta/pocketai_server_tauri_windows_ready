//! Exact port of `output_budget_calculator.dart`.

pub const SAFETY_MARGIN: u32 = 16;
pub const MIN_OUTPUT_TOKENS: u32 = 64;
pub const SUMMARY_SOFT_CEILING: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind { General, Chat, Summarization, Hosted }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Budget {
    Valid { max_output_tokens: u32, remaining: u32 },
    Invalid { reason: &'static str, message: String },
}

pub fn calculate(ctx: u32, prompt: u32, requested: Option<u32>, task: TaskKind) -> Budget {
    if ctx == 0 {
        return Budget::Invalid { reason: "invalid_context_length", message: format!("Runtime context length ({ctx}) must be greater than zero.") };
    }
    if requested == Some(0) {
        return Budget::Invalid { reason: "invalid_requested_max_tokens", message: "Requested max_tokens (0) must be greater than zero.".into() };
    }
    let remaining = ctx as i64 - prompt as i64 - SAFETY_MARGIN as i64;
    if prompt >= ctx || remaining <= 0 {
        return Budget::Invalid { reason: "prompt_exceeds_context", message: format!("Your message is too long for the current model context ({prompt} prompt tokens + {SAFETY_MARGIN} safety margin exceeds {ctx} tokens). Please shorten or split it.") };
    }
    let remaining = remaining as u32;
    if let Some(r) = requested {
        if r > remaining {
            return Budget::Invalid { reason: "explicit_max_tokens_exceeds_context", message: format!("Requested max_tokens ({r}) exceeds remaining context capacity ({remaining} tokens remaining after {prompt} prompt tokens and {SAFETY_MARGIN} safety margin in a {ctx}-token context).") };
        }
        return Budget::Valid { max_output_tokens: r, remaining };
    }
    if remaining < MIN_OUTPUT_TOKENS {
        return Budget::Invalid { reason: "insufficient_output_headroom", message: format!("Your message is too long for the current model context: {prompt} prompt tokens leave only {remaining} output tokens after the {SAFETY_MARGIN}-token safety margin (minimum {MIN_OUTPUT_TOKENS} required in {ctx}-token context).") };
    }
    let max = if task == TaskKind::Summarization { remaining.min(SUMMARY_SOFT_CEILING) } else { remaining };
    Budget::Valid { max_output_tokens: max, remaining }
}

/// `deriveMaxOutputTokens` from worker_protocol.dart.
pub fn derive_max_output_tokens(ctx: u32) -> u32 {
    match calculate(ctx, 0, None, TaskKind::Hosted) { Budget::Valid { max_output_tokens, .. } => max_output_tokens, _ => 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_dart() {
        assert_eq!(derive_max_output_tokens(8192), 8176);
        assert_eq!(derive_max_output_tokens(40), 0);
        assert_eq!(calculate(4096, 4000, None, TaskKind::Chat), Budget::Valid { max_output_tokens: 80, remaining: 80 });
        assert!(matches!(calculate(4096, 4050, None, TaskKind::Chat), Budget::Invalid { reason: "insufficient_output_headroom", .. }));
        assert!(matches!(calculate(4096, 100, Some(5000), TaskKind::Hosted), Budget::Invalid { reason: "explicit_max_tokens_exceeds_context", .. }));
        assert_eq!(calculate(4096, 100, None, TaskKind::Summarization), Budget::Valid { max_output_tokens: 512, remaining: 3980 });
        assert!(matches!(calculate(100, 100, None, TaskKind::Chat), Budget::Invalid { reason: "prompt_exceeds_context", .. }));
    }
}
