//! Minimal, allocation-bounded GGUF metadata reader (v2/v3).
//!
//! Reads only the key/value header; tensor data is never touched. Arrays are
//! skipped except for the few we need lengths of. All lengths are bounded so a
//! malicious file cannot trigger huge allocations.

use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom};

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING: u64 = 4 * 1024 * 1024; // chat templates can be large
const MAX_KV: u64 = 1_000_000;

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    /// Arrays are summarized: element type id and length.
    Array { elem_type: u32, len: u64 },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub version: u32,
    pub tensor_count: u64,
    pub kv: BTreeMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn architecture(&self) -> Option<&str> {
        self.kv.get("general.architecture").and_then(|v| v.as_str())
    }
    fn arch_u64(&self, key: &str) -> Option<u64> {
        let a = self.architecture()?;
        self.kv.get(&format!("{a}.{key}")).and_then(|v| v.as_u64())
    }
    pub fn context_length(&self) -> Option<u64> { self.arch_u64("context_length") }
    pub fn block_count(&self) -> Option<u64> { self.arch_u64("block_count") }
    pub fn head_count(&self) -> Option<u64> { self.arch_u64("attention.head_count") }
    pub fn head_count_kv(&self) -> Option<u64> { self.arch_u64("attention.head_count_kv").or_else(|| self.head_count()) }
    pub fn embedding_length(&self) -> Option<u64> { self.arch_u64("embedding_length") }
    pub fn key_length(&self) -> Option<u64> {
        self.arch_u64("attention.key_length")
            .or_else(|| Some(self.embedding_length()? / self.head_count()?.max(1)))
    }
    pub fn value_length(&self) -> Option<u64> {
        self.arch_u64("attention.value_length").or_else(|| self.key_length())
    }
    pub fn pooling_type(&self) -> Option<u64> { self.arch_u64("pooling_type") }
    pub fn chat_template(&self) -> Option<&str> {
        self.kv.get("tokenizer.chat_template").and_then(|v| v.as_str())
    }
    pub fn name(&self) -> Option<&str> { self.kv.get("general.name").and_then(|v| v.as_str()) }
    pub fn file_type(&self) -> Option<u64> { self.kv.get("general.file_type").and_then(|v| v.as_u64()) }
    pub fn split_count(&self) -> Option<u64> { self.kv.get("split.count").and_then(|v| v.as_u64()) }
    /// `clip` architecture GGUFs are multimodal projectors (mmproj).
    pub fn is_projector(&self) -> bool {
        matches!(self.architecture(), Some("clip") | Some("mtmd"))
            || self.kv.contains_key("clip.has_vision_encoder")
            || self.kv.contains_key("clip.has_audio_encoder")
    }
}

/// llama.cpp `LLAMA_FTYPE_*` to a display label.
pub fn file_type_label(ft: u64) -> &'static str {
    match ft {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 7 => "Q8_0", 8 => "Q5_0", 9 => "Q5_1",
        10 => "Q2_K", 11 => "Q3_K_S", 12 => "Q3_K_M", 13 => "Q3_K_L", 14 => "Q4_K_S", 15 => "Q4_K_M",
        16 => "Q5_K_S", 17 => "Q5_K_M", 18 => "Q6_K", 19 => "IQ2_XXS", 20 => "IQ2_XS", 21 => "Q2_K_S",
        22 => "IQ3_XS", 23 => "IQ3_XXS", 24 => "IQ1_S", 25 => "IQ4_NL", 26 => "IQ3_S", 27 => "IQ3_M",
        28 => "IQ2_S", 29 => "IQ2_M", 30 => "IQ4_XS", 31 => "IQ1_M", 32 => "BF16",
        36 => "TQ1_0", 37 => "TQ2_0", 38 => "MXFP4",
        _ => "unknown",
    }
}

fn rd<const N: usize, R: Read>(r: &mut R) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn u32le<R: Read>(r: &mut R) -> io::Result<u32> { Ok(u32::from_le_bytes(rd::<4, _>(r)?)) }
fn u64le<R: Read>(r: &mut R) -> io::Result<u64> { Ok(u64::from_le_bytes(rd::<8, _>(r)?)) }

fn bad(msg: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg.to_string()) }

fn read_string<R: Read + Seek>(r: &mut R, keep: bool) -> io::Result<Option<String>> {
    let len = u64le(r)?;
    if len > MAX_STRING {
        if keep { return Err(bad("GGUF string too long")); }
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(None);
    }
    if !keep {
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(None);
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn scalar_size(t: u32) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,  // u8 i8 bool
        2 | 3 => 2,      // u16 i16
        4 | 5 | 6 => 4,  // u32 i32 f32
        10 | 11 | 12 => 8, // u64 i64 f64
        _ => return None,
    })
}

fn read_value<R: Read + Seek>(r: &mut R, t: u32) -> io::Result<GgufValue> {
    Ok(match t {
        0 => GgufValue::U64(rd::<1, _>(r)?[0] as u64),
        1 => GgufValue::I64(rd::<1, _>(r)?[0] as i8 as i64),
        2 => GgufValue::U64(u16::from_le_bytes(rd::<2, _>(r)?) as u64),
        3 => GgufValue::I64(i16::from_le_bytes(rd::<2, _>(r)?) as i64),
        4 => GgufValue::U64(u32le(r)? as u64),
        5 => GgufValue::I64(i32::from_le_bytes(rd::<4, _>(r)?) as i64),
        6 => GgufValue::F64(f32::from_le_bytes(rd::<4, _>(r)?) as f64),
        7 => GgufValue::Bool(rd::<1, _>(r)?[0] != 0),
        8 => GgufValue::Str(read_string(r, true)?.unwrap_or_default()),
        9 => {
            let et = u32le(r)?;
            let len = u64le(r)?;
            if let Some(sz) = scalar_size(et) {
                let skip = sz.checked_mul(len).ok_or_else(|| bad("array overflow"))?;
                r.seek(SeekFrom::Current(i64::try_from(skip).map_err(|_| bad("array too large"))?))?;
            } else if et == 8 {
                for _ in 0..len { read_string(r, false)?; }
            } else {
                return Err(bad("nested GGUF arrays are not supported"));
            }
            GgufValue::Array { elem_type: et, len }
        }
        10 => GgufValue::U64(u64le(r)?),
        11 => GgufValue::I64(i64::from_le_bytes(rd::<8, _>(r)?)),
        12 => GgufValue::F64(f64::from_le_bytes(rd::<8, _>(r)?)),
        _ => return Err(bad("unknown GGUF value type")),
    })
}

pub fn read_metadata<R: Read + Seek>(r: &mut R) -> io::Result<GgufMetadata> {
    let magic = rd::<4, _>(r)?;
    if &magic != MAGIC {
        return Err(bad("not a GGUF file"));
    }
    let version = u32le(r)?;
    if !(2..=3).contains(&version) {
        return Err(bad("unsupported GGUF version"));
    }
    let tensor_count = u64le(r)?;
    let kv_count = u64le(r)?;
    if kv_count > MAX_KV {
        return Err(bad("GGUF header has too many keys"));
    }
    let mut kv = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_string(r, true)?.unwrap_or_default();
        let t = u32le(r)?;
        let v = read_value(r, t)?;
        kv.insert(key, v);
    }
    Ok(GgufMetadata { version, tensor_count, kv })
}

pub fn read_metadata_file(path: &std::path::Path) -> io::Result<GgufMetadata> {
    let f = std::fs::File::open(path)?;
    let mut br = io::BufReader::with_capacity(1 << 16, f);
    read_metadata(&mut br)
}

/// Writes a tiny synthetic GGUF header. Test helper, also used by fixture
/// generation in the frontend test-suite docs.
#[doc(hidden)]
pub fn write_test_header(kvs: &[(&str, GgufValue)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    let ws = |o: &mut Vec<u8>, s: &str| {
        o.extend_from_slice(&(s.len() as u64).to_le_bytes());
        o.extend_from_slice(s.as_bytes());
    };
    for (k, v) in kvs {
        ws(&mut out, k);
        match v {
            GgufValue::U64(x) => { out.extend_from_slice(&4u32.to_le_bytes()); out.extend_from_slice(&(*x as u32).to_le_bytes()); }
            GgufValue::Str(s) => { out.extend_from_slice(&8u32.to_le_bytes()); ws(&mut out, s); }
            GgufValue::Bool(b) => { out.extend_from_slice(&7u32.to_le_bytes()); out.push(*b as u8); }
            GgufValue::Array { len, .. } => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                for i in 0..*len { ws(&mut out, &format!("t{i}")); }
            }
            _ => unimplemented!(),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_header() {
        let bytes = write_test_header(&[
            ("general.architecture", GgufValue::Str("qwen2".into())),
            ("general.name", GgufValue::Str("Qwen2.5 0.5B".into())),
            ("qwen2.context_length", GgufValue::U64(32768)),
            ("qwen2.block_count", GgufValue::U64(24)),
            ("qwen2.attention.head_count", GgufValue::U64(14)),
            ("qwen2.attention.head_count_kv", GgufValue::U64(2)),
            ("qwen2.embedding_length", GgufValue::U64(896)),
            ("general.file_type", GgufValue::U64(15)),
            ("tokenizer.ggml.tokens", GgufValue::Array { elem_type: 8, len: 3 }),
            ("tokenizer.chat_template", GgufValue::Str("{{ messages }}".into())),
        ]);
        let m = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(m.architecture(), Some("qwen2"));
        assert_eq!(m.context_length(), Some(32768));
        assert_eq!(m.block_count(), Some(24));
        assert_eq!(m.head_count_kv(), Some(2));
        assert_eq!(m.key_length(), Some(64));
        assert_eq!(file_type_label(m.file_type().unwrap()), "Q4_K_M");
        assert!(m.chat_template().is_some());
        assert!(!m.is_projector());
    }

    #[test]
    fn detects_projector_and_rejects_garbage() {
        let bytes = write_test_header(&[("general.architecture", GgufValue::Str("clip".into()))]);
        assert!(read_metadata(&mut Cursor::new(bytes)).unwrap().is_projector());
        assert!(read_metadata(&mut Cursor::new(b"PK\x03\x04garbage".to_vec())).is_err());
        let mut huge = write_test_header(&[]);
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read_metadata(&mut Cursor::new(huge)).is_err());
    }
}
