//! Download URL policy (port of `download_url_policy.dart`).
//!
//! * HTTPS only, port 443, no user-info.
//! * Initial host must be exactly `huggingface.co`.
//! * Redirect hosts: `huggingface.co` plus Hugging Face CDN hosts
//!   (`*.hf.co`, `cdn-lfs*.huggingface.co`). The Flutter build allowed only
//!   `us.aws.cdn.hf.co`; the Hub now also redirects to Xet bridges
//!   (`cas-bridge.xethub.hf.co`), so the rule is widened to the `hf.co`
//!   suffix the Hub controls. Anything else is rejected.
//! * At most 3 redirects, no loops, no fragments.
//! * Credentials are attached only to requests to `huggingface.co` itself.

use url::Url;

pub const MAX_REDIRECTS: usize = 3;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PolicyError {
    #[error("Download URL is not an HTTPS URL on a trusted host.")]
    Untrusted,
    #[error("Redirect target is not an HTTPS URL on a trusted host.")]
    UntrustedRedirect,
    #[error("Too many redirects.")]
    TooManyRedirects,
    #[error("Redirect loop detected.")]
    Loop,
    #[error("Redirect location is missing or malformed.")]
    Malformed,
}

fn base_ok(u: &Url) -> bool {
    u.scheme() == "https"
        && u.username().is_empty()
        && u.password().is_none()
        && u.port().map_or(true, |p| p == 443)
        && u.host_str().map_or(false, |h| !h.is_empty())
}

pub fn is_redirect_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "huggingface.co"
        || h.ends_with(".hf.co")
        || (h.starts_with("cdn-lfs") && h.ends_with(".huggingface.co"))
}

/// `redirect == false` checks an initial URL.
pub fn check_url(u: &Url, redirect: bool) -> Result<(), PolicyError> {
    if !base_ok(u) {
        return Err(if redirect { PolicyError::UntrustedRedirect } else { PolicyError::Untrusted });
    }
    let host = u.host_str().unwrap_or_default();
    let ok = if redirect { is_redirect_host(host) } else { host == "huggingface.co" };
    if ok { Ok(()) } else if redirect { Err(PolicyError::UntrustedRedirect) } else { Err(PolicyError::Untrusted) }
}

pub fn should_send_credentials(u: &Url) -> bool {
    u.host_str() == Some("huggingface.co")
}

pub struct RedirectChain {
    visited: Vec<String>,
    current: Url,
}

impl RedirectChain {
    pub fn new(start: Url) -> Result<Self, PolicyError> {
        check_url(&start, false)?;
        Ok(Self { visited: vec![strip(&start)], current: start })
    }
    pub fn current(&self) -> &Url { &self.current }
    pub fn follow(&mut self, location: Option<&str>) -> Result<&Url, PolicyError> {
        if self.visited.len() > MAX_REDIRECTS {
            return Err(PolicyError::TooManyRedirects);
        }
        let raw = location.ok_or(PolicyError::Malformed)?;
        if raw.is_empty() || raw.len() > 8192 || raw.bytes().any(|b| !(0x21..=0x7e).contains(&b) || b == b'\\') {
            return Err(PolicyError::Malformed);
        }
        let mut next = self.current.join(raw).map_err(|_| PolicyError::Malformed)?;
        next.set_fragment(None);
        check_url(&next, true)?;
        let key = strip(&next);
        if self.visited.contains(&key) {
            return Err(PolicyError::Loop);
        }
        self.visited.push(key);
        self.current = next;
        Ok(&self.current)
    }
}

fn strip(u: &Url) -> String {
    let mut c = u.clone();
    c.set_fragment(None);
    c.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn u(s: &str) -> Url { Url::parse(s).unwrap() }

    #[test]
    fn initial() {
        assert!(check_url(&u("https://huggingface.co/a/b/resolve/x/f.gguf"), false).is_ok());
        assert!(check_url(&u("http://huggingface.co/a"), false).is_err());
        assert!(check_url(&u("https://cdn-lfs.hf.co/a"), false).is_err());
        assert!(check_url(&u("https://huggingface.co:444/a"), false).is_err());
        assert!(check_url(&u("https://x@huggingface.co/a"), false).is_err());
    }

    #[test]
    fn redirects() {
        let mut c = RedirectChain::new(u("https://huggingface.co/o/r/resolve/s/f")).unwrap();
        assert!(c.follow(Some("https://us.aws.cdn.hf.co/x?sig=1")).is_ok());
        assert!(c.follow(Some("https://cas-bridge.xethub.hf.co/y")).is_ok());
        assert_eq!(c.follow(Some("https://us.aws.cdn.hf.co/x?sig=1")), Err(PolicyError::Loop));
        let mut c = RedirectChain::new(u("https://huggingface.co/a")).unwrap();
        assert_eq!(c.follow(Some("https://evil.com/x")).unwrap_err(), PolicyError::UntrustedRedirect);
        assert_eq!(c.follow(Some("https://evilhf.co/x")).unwrap_err(), PolicyError::UntrustedRedirect);
        assert_eq!(c.follow(Some("http://us.aws.cdn.hf.co/x")).unwrap_err(), PolicyError::UntrustedRedirect);
        assert_eq!(c.follow(None).unwrap_err(), PolicyError::Malformed);
        assert_eq!(c.follow(Some("https://x.hf.co/a b")).unwrap_err(), PolicyError::Malformed);
        assert!(should_send_credentials(&u("https://huggingface.co/a")));
        assert!(!should_send_credentials(&u("https://us.aws.cdn.hf.co/a")));
    }

    #[test]
    fn max_redirects() {
        let mut c = RedirectChain::new(u("https://huggingface.co/a")).unwrap();
        for i in 0..3 { c.follow(Some(&format!("https://h{i}.hf.co/x"))).unwrap(); }
        assert_eq!(c.follow(Some("https://h9.hf.co/x")).unwrap_err(), PolicyError::TooManyRedirects);
    }
}
