//! Hugging Face reference parsing and Hub API client.
//!
//! Accepted inputs:
//! * `owner/repo`, `owner/repo@revision`
//! * `https://huggingface.co/owner/repo`
//! * `https://huggingface.co/owner/repo/tree/<rev>[/subdir]`
//! * `https://huggingface.co/owner/repo/blob/<rev>/<path>`
//! * `https://huggingface.co/owner/repo/resolve/<rev>/<path>`
//!
//! Datasets, Spaces, non-HTTPS URLs, user-info, ports and other hosts are
//! rejected with a specific message.

use serde::{Deserialize, Serialize};
use url::Url;

pub const HF_HOST: &str = "huggingface.co";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfReference {
    pub repo_id: String,
    /// `None` = default branch; resolved to a commit SHA during analysis.
    pub revision: Option<String>,
    /// Specific file selected by a blob/resolve URL.
    pub file: Option<String>,
    /// Subdirectory selected by a tree URL.
    pub subdir: Option<String>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum HfParseError {
    #[error("Enter a Hugging Face model URL or a repository ID like owner/model.")]
    Empty,
    #[error("Only https://huggingface.co links are accepted.")]
    NotHuggingFace,
    #[error("Only HTTPS links are accepted.")]
    NotHttps,
    #[error("That link points to a dataset, not a model.")]
    Dataset,
    #[error("That link points to a Space, not a model.")]
    Space,
    #[error("The repository ID is not valid.")]
    InvalidRepo,
    #[error("The file path is not valid.")]
    InvalidPath,
}

fn valid_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && s != "."
        && s != ".."
        && !s.starts_with('-')
        && !s.starts_with('.')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !s.contains("--")
        && !s.contains("..")
}

pub fn valid_repo_id(id: &str) -> bool {
    let parts: Vec<&str> = id.split('/').collect();
    match parts.as_slice() {
        [name] => valid_segment(name),
        [owner, name] => valid_segment(owner) && valid_segment(name),
        _ => false,
    }
}

fn valid_revision(rev: &str) -> bool {
    !rev.is_empty()
        && rev.len() <= 255
        && !rev.contains("..")
        && rev.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
}

pub fn valid_repo_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 1024
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains('\0')
        && path.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

pub fn parse_reference(input: &str) -> Result<HfReference, HfParseError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(HfParseError::Empty);
    }
    if !s.contains("://") && !s.starts_with("huggingface.co") {
        // Bare repo id, optional @revision.
        let (repo, rev) = match s.split_once('@') {
            Some((r, v)) => (r, Some(v.to_string())),
            None => (s, None),
        };
        if repo.starts_with("datasets/") {
            return Err(HfParseError::Dataset);
        }
        if repo.starts_with("spaces/") {
            return Err(HfParseError::Space);
        }
        if !valid_repo_id(repo) {
            return Err(HfParseError::InvalidRepo);
        }
        if let Some(r) = &rev {
            if !valid_revision(r) {
                return Err(HfParseError::InvalidRepo);
            }
        }
        return Ok(HfReference { repo_id: repo.to_string(), revision: rev, file: None, subdir: None });
    }
    let normalized = if s.starts_with("huggingface.co") { format!("https://{s}") } else { s.to_string() };
    let url = Url::parse(&normalized).map_err(|_| HfParseError::NotHuggingFace)?;
    if url.scheme() != "https" {
        return Err(HfParseError::NotHttps);
    }
    let host = url.host_str().unwrap_or_default();
    if host != HF_HOST && host != "www.huggingface.co" {
        return Err(HfParseError::NotHuggingFace);
    }
    if !url.username().is_empty() || url.password().is_some() || url.port().is_some() {
        return Err(HfParseError::NotHuggingFace);
    }
    let segs: Vec<String> = url
        .path_segments()
        .map(|it| it.filter(|p| !p.is_empty()).map(|p| percent_decode(p)).collect())
        .unwrap_or_default();
    if segs.is_empty() {
        return Err(HfParseError::InvalidRepo);
    }
    match segs[0].as_str() {
        "datasets" => return Err(HfParseError::Dataset),
        "spaces" => return Err(HfParseError::Space),
        _ => {}
    }
    if segs.len() < 2 {
        // Single-segment legacy repo like https://huggingface.co/gpt2
        if valid_repo_id(&segs[0]) {
            return Ok(HfReference { repo_id: segs[0].clone(), revision: None, file: None, subdir: None });
        }
        return Err(HfParseError::InvalidRepo);
    }
    let (repo_id, rest) = if matches!(segs[1].as_str(), "tree" | "blob" | "resolve") {
        (segs[0].clone(), &segs[1..])
    } else {
        (format!("{}/{}", segs[0], segs[1]), &segs[2..])
    };
    if !valid_repo_id(&repo_id) {
        return Err(HfParseError::InvalidRepo);
    }
    let mut r = HfReference { repo_id, revision: None, file: None, subdir: None };
    if rest.is_empty() {
        return Ok(r);
    }
    let kind = rest[0].as_str();
    if !matches!(kind, "tree" | "blob" | "resolve") {
        // e.g. /discussions, /commits — treat as plain repo.
        return Ok(r);
    }
    let rev = rest.get(1).ok_or(HfParseError::InvalidRepo)?;
    if !valid_revision(rev) {
        return Err(HfParseError::InvalidRepo);
    }
    r.revision = Some(rev.clone());
    let path = rest[2..].join("/");
    if !path.is_empty() {
        if !valid_repo_path(&path) {
            return Err(HfParseError::InvalidPath);
        }
        if kind == "tree" {
            r.subdir = Some(path);
        } else {
            r.file = Some(path);
        }
    } else if kind != "tree" {
        return Err(HfParseError::InvalidPath);
    }
    Ok(r)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 3 <= bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("zz");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `https://huggingface.co/<repo>/resolve/<sha>/<path>` with each path
/// segment percent-encoded.
pub fn resolve_url(repo_id: &str, revision: &str, path: &str) -> String {
    let enc: Vec<String> = path.split('/').map(encode_segment).collect();
    format!("https://{HF_HOST}/{repo_id}/resolve/{}/{}", encode_segment(revision), enc.join("/"))
}

fn encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

// ------------------------------------------------------------------ Hub API

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubLfs {
    pub sha256: Option<String>,
    pub size: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubSibling {
    pub rfilename: String,
    pub size: Option<u64>,
    pub lfs: Option<HubLfs>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Gated {
    Flag(bool),
    Mode(String),
}

impl Gated {
    pub fn is_gated(&self) -> bool {
        match self {
            Gated::Flag(b) => *b,
            Gated::Mode(m) => !m.is_empty() && m != "false",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubModelInfo {
    pub id: String,
    /// Commit SHA of the resolved revision.
    pub sha: Option<String>,
    #[serde(default)]
    pub siblings: Vec<HubSibling>,
    pub gated: Option<Gated>,
    #[serde(default)]
    pub private: bool,
    pub pipeline_tag: Option<String>,
    pub library_name: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub author: Option<String>,
    #[serde(rename = "usedStorage")]
    pub used_storage: Option<u64>,
}

#[derive(Debug, thiserror::Error)]
pub enum HubError {
    #[error("Repository not found, or it is private and no Hugging Face token is set.")]
    NotFound,
    #[error("This repository is gated. Accept its terms on huggingface.co and add a Hugging Face token in Settings.")]
    GatedNeedsAuth,
    #[error("Hugging Face rejected the token (HTTP {0}).")]
    Unauthorized(u16),
    #[error("Hugging Face is rate-limiting requests. Try again shortly.")]
    RateLimited,
    #[error("Network error: {0}")]
    Network(String),
    #[error("Unexpected response: {0}")]
    Protocol(String),
}

/// Thin Hub client. The token is held only in memory and attached solely to
/// requests whose host is exactly `huggingface.co` (never to CDN redirects).
#[derive(Clone)]
pub struct HubClient {
    http: reqwest::Client,
    token: Option<String>,
}

impl HubClient {
    pub fn new(token: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("PocketAIServer-Windows/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("reqwest client");
        Self { http, token }
    }

    fn auth(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(t) => rb.bearer_auth(t),
            None => rb,
        }
    }

    pub async fn model_info(&self, repo_id: &str, revision: Option<&str>) -> Result<HubModelInfo, HubError> {
        if !valid_repo_id(repo_id) {
            return Err(HubError::NotFound);
        }
        let url = match revision {
            Some(r) => format!("https://{HF_HOST}/api/models/{repo_id}/revision/{}?blobs=true", encode_segment(r)),
            None => format!("https://{HF_HOST}/api/models/{repo_id}?blobs=true"),
        };
        let resp = self.auth(self.http.get(&url)).send().await.map_err(|e| HubError::Network(e.without_url().to_string()))?;
        match resp.status().as_u16() {
            200 => resp.json().await.map_err(|e| HubError::Protocol(e.without_url().to_string())),
            401 if self.token.is_none() => Err(HubError::NotFound),
            401 | 403 => Err(HubError::Unauthorized(resp.status().as_u16())),
            404 => Err(HubError::NotFound),
            429 => Err(HubError::RateLimited),
            s => Err(HubError::Protocol(format!("HTTP {s}"))),
        }
    }

    /// Fetches a small JSON file (config.json, model_index.json, ...). Follows
    /// at most 3 redirects, re-validating each hop and dropping auth off-host.
    pub async fn small_json(&self, repo_id: &str, sha: &str, path: &str) -> Result<Option<serde_json::Value>, HubError> {
        if !valid_repo_path(path) {
            return Ok(None);
        }
        let mut url = Url::parse(&resolve_url(repo_id, sha, path)).map_err(|e| HubError::Protocol(e.to_string()))?;
        for _ in 0..4 {
            let mut rb = self.http.get(url.clone());
            if url.host_str() == Some(HF_HOST) {
                rb = self.auth(rb);
            }
            let resp = rb.send().await.map_err(|e| HubError::Network(e.without_url().to_string()))?;
            let st = resp.status();
            if st.is_redirection() {
                let loc = resp.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).ok_or_else(|| HubError::Protocol("redirect without location".into()))?;
                let next = url.join(loc).map_err(|e| HubError::Protocol(e.to_string()))?;
                crate::download::policy::check_url(&next, true).map_err(|e| HubError::Protocol(e.to_string()))?;
                url = next;
                continue;
            }
            return match st.as_u16() {
                200 => {
                    let bytes = resp.bytes().await.map_err(|e| HubError::Network(e.without_url().to_string()))?;
                    if bytes.len() > 8 * 1024 * 1024 {
                        return Err(HubError::Protocol(format!("{path} is unexpectedly large")));
                    }
                    Ok(serde_json::from_slice(&bytes).ok())
                }
                404 => Ok(None),
                401 | 403 => Err(HubError::GatedNeedsAuth),
                429 => Err(HubError::RateLimited),
                s => Err(HubError::Protocol(format!("HTTP {s} for {path}"))),
            };
        }
        Err(HubError::Protocol("too many redirects".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_ids() {
        let r = parse_reference("Qwen/Qwen2.5-0.5B-Instruct").unwrap();
        assert_eq!(r.repo_id, "Qwen/Qwen2.5-0.5B-Instruct");
        assert_eq!(r.revision, None);
        let r = parse_reference("owner/repo@abc123").unwrap();
        assert_eq!(r.revision.as_deref(), Some("abc123"));
        assert!(parse_reference("gpt2").is_ok());
        assert_eq!(parse_reference("a/b/c"), Err(HfParseError::InvalidRepo));
        assert_eq!(parse_reference("../etc"), Err(HfParseError::InvalidRepo));
        assert_eq!(parse_reference(""), Err(HfParseError::Empty));
        assert_eq!(parse_reference("datasets/x/y"), Err(HfParseError::Dataset));
    }

    #[test]
    fn urls() {
        let r = parse_reference("https://huggingface.co/owner/repository").unwrap();
        assert_eq!(r.repo_id, "owner/repository");
        let r = parse_reference("https://huggingface.co/owner/repository/tree/main").unwrap();
        assert_eq!(r.revision.as_deref(), Some("main"));
        assert_eq!(r.subdir, None);
        let r = parse_reference("https://huggingface.co/owner/repository/blob/main/model.safetensors").unwrap();
        assert_eq!(r.file.as_deref(), Some("model.safetensors"));
        let r = parse_reference("https://huggingface.co/owner/repository/resolve/main/model.gguf?download=true").unwrap();
        assert_eq!(r.file.as_deref(), Some("model.gguf"));
        let r = parse_reference("https://huggingface.co/o/r/tree/main/unet").unwrap();
        assert_eq!(r.subdir.as_deref(), Some("unet"));
        let r = parse_reference("https://huggingface.co/o/r/blob/main/sub%20dir/a.gguf").unwrap();
        assert_eq!(r.file.as_deref(), Some("sub dir/a.gguf"));
    }

    #[test]
    fn rejects() {
        assert_eq!(parse_reference("http://huggingface.co/o/r"), Err(HfParseError::NotHttps));
        assert_eq!(parse_reference("https://evil.com/o/r"), Err(HfParseError::NotHuggingFace));
        assert_eq!(parse_reference("https://huggingface.co.evil.com/o/r"), Err(HfParseError::NotHuggingFace));
        assert_eq!(parse_reference("https://user:pw@huggingface.co/o/r"), Err(HfParseError::NotHuggingFace));
        assert_eq!(parse_reference("https://huggingface.co:8443/o/r"), Err(HfParseError::NotHuggingFace));
        assert_eq!(parse_reference("https://huggingface.co/datasets/o/r"), Err(HfParseError::Dataset));
        assert_eq!(parse_reference("https://huggingface.co/spaces/o/r"), Err(HfParseError::Space));
        assert_eq!(parse_reference("https://huggingface.co/o/r/blob/main"), Err(HfParseError::InvalidPath));
        assert_eq!(parse_reference("https://huggingface.co/o/r/blob/main/%2E%2E/x"), Err(HfParseError::InvalidPath));
    }

    #[test]
    fn resolve_encodes() {
        assert_eq!(
            resolve_url("o/r", "abc", "sub dir/a+b.gguf"),
            "https://huggingface.co/o/r/resolve/abc/sub%20dir/a%2Bb.gguf"
        );
    }
}
