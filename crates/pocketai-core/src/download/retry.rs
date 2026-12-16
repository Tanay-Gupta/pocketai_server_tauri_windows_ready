//! Retry policy (port of `download_retry_policy.dart`): 3 retries,
//! exponential backoff 1 s → 16 s with full jitter, `Retry-After` honoured
//! up to 30 s, only for transient statuses / transport errors.

use std::time::Duration;

pub const TRANSIENT_STATUSES: [u16; 6] = [408, 429, 500, 502, 503, 504];

#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub base: Duration,
    pub max: Duration,
    pub max_retry_after: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self { max_retries: 3, base: Duration::from_secs(1), max: Duration::from_secs(16), max_retry_after: Duration::from_secs(30) }
    }
}

impl RetryPolicy {
    pub fn is_transient_status(s: u16) -> bool { TRANSIENT_STATUSES.contains(&s) }

    /// Delay before retry number `attempt` (1-based). `jitter` in `[0,1)`.
    pub fn delay(&self, attempt: u32, retry_after: Option<Duration>, jitter: f64) -> Duration {
        if let Some(ra) = retry_after {
            return ra.min(self.max_retry_after);
        }
        let exp = self.base.saturating_mul(1u32 << attempt.saturating_sub(1).min(16));
        let capped = exp.min(self.max);
        // Equal jitter: half fixed, half random — never zero.
        capped / 2 + capped.mul_f64(jitter.clamp(0.0, 1.0) / 2.0)
    }

    pub fn parse_retry_after(v: Option<&str>) -> Option<Duration> {
        v?.trim().parse::<u64>().ok().map(Duration::from_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn backoff() {
        let p = RetryPolicy::default();
        assert_eq!(p.delay(1, None, 0.0), Duration::from_millis(500));
        assert_eq!(p.delay(3, None, 0.999_999_999).as_secs(), 3);
        assert_eq!(p.delay(10, None, 0.0), Duration::from_secs(8));
        assert_eq!(p.delay(1, Some(Duration::from_secs(120)), 0.0), Duration::from_secs(30));
        assert!(RetryPolicy::is_transient_status(503));
        assert!(!RetryPolicy::is_transient_status(404));
        assert_eq!(RetryPolicy::parse_retry_after(Some(" 7 ")), Some(Duration::from_secs(7)));
    }
}
