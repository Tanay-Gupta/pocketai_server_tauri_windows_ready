use crate::session::{self, Input, OrtSession};
use async_trait::async_trait;
use pocketai_core::model::*;
use pocketai_core::runtime::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Pooling { Mean, Cls }

struct TextEncoder {
    session: OrtSession,
    tokenizer: tokenizers::Tokenizer,
    pooling: Pooling,
    normalize: bool,
    max_len: usize,
}

struct Classifier {
    session: OrtSession,
    size: (u32, u32),
    mean: [f32; 3],
    std: [f32; 3],
    rescale: f32,
    labels: Vec<String>,
}

enum Kind { Embed(TextEncoder), Rerank(TextEncoder), Classify(Classifier) }

pub struct OnnxModel {
    id: String,
    report: LoadReport,
    kind: Arc<Kind>,
}

fn read_json(p: &Path) -> Option<serde_json::Value> { serde_json::from_slice(&std::fs::read(p).ok()?).ok() }

impl OnnxModel {
    pub fn load(d: &ModelDescriptor, cfg: &LoadConfig, avail: &[ExecutionBackend]) -> RtResult<Self> {
        let t0 = Instant::now();
        let root = PathBuf::from(&d.install_dir);
        let graph = d.files.iter().find(|f| f.role == FileRole::Weights && f.path.ends_with(".onnx")).ok_or_else(|| RuntimeError::Incompatible("no .onnx graph".into()))?;
        let (backend, fell_back) = if avail.contains(&cfg.backend) { (cfg.backend, false) } else { (ExecutionBackend::Cpu, true) };
        let session = session::open(&root.join(&graph.path), backend, cfg.threads)?;
        let config = read_json(&root.join("config.json")).unwrap_or_default();
        let mut notes = vec![];
        if fell_back { notes.push(format!("{} unavailable; running on CPU because CPU fallback is enabled.", cfg.backend.label())); }
        if let Some(r) = &cfg.auto_reason { notes.insert(0, r.clone()); }
        notes.push(format!("Session created with the {} execution provider only (no implicit CPU provider fallback).", backend.label()));

        let kind = if d.tasks.contains(&ModelTask::ImageClassification) {
            let pp = read_json(&root.join("preprocessor_config.json")).ok_or_else(|| RuntimeError::Incompatible("preprocessor_config.json missing".into()))?;
            let size = match pp.get("size") {
                Some(serde_json::Value::Object(m)) => {
                    let h = m.get("height").or(m.get("shortest_edge")).and_then(|v| v.as_u64()).unwrap_or(224) as u32;
                    let w = m.get("width").or(m.get("shortest_edge")).and_then(|v| v.as_u64()).unwrap_or(224) as u32;
                    (w, h)
                }
                Some(v) => { let s = v.as_u64().unwrap_or(224) as u32; (s, s) }
                None => (224, 224),
            };
            let arr3 = |k: &str, dflt: [f32; 3]| pp.get(k).and_then(|v| v.as_array()).filter(|a| a.len() == 3).map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32]).unwrap_or(dflt);
            let mut labels: Vec<(usize, String)> = config.get("id2label").and_then(|m| m.as_object()).map(|m| m.iter().filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_string()))).collect()).unwrap_or_default();
            labels.sort();
            Kind::Classify(Classifier {
                session, size,
                mean: arr3("image_mean", [0.485, 0.456, 0.406]),
                std: arr3("image_std", [0.229, 0.224, 0.225]),
                rescale: pp.get("rescale_factor").and_then(|v| v.as_f64()).unwrap_or(1.0 / 255.0) as f32,
                labels: labels.into_iter().map(|(_, l)| l).collect(),
            })
        } else {
            let mut tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json")).map_err(|e| RuntimeError::Incompatible(format!("tokenizer.json: {e}")))?;
            let max_len = config.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(512).min(8192) as usize;
            let max_len = if config.get("model_type").and_then(|v| v.as_str()) == Some("xlm-roberta") || config.get("model_type").and_then(|v| v.as_str()) == Some("roberta") { max_len.saturating_sub(2) } else { max_len };
            let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams { max_length: max_len, ..Default::default() }));
            tokenizer.with_padding(None);
            let pool_cfg = read_json(&root.join("1_Pooling/config.json"));
            let pooling = match pool_cfg.as_ref() {
                Some(p) if p.get("pooling_mode_cls_token").and_then(|v| v.as_bool()) == Some(true) => Pooling::Cls,
                _ => Pooling::Mean,
            };
            let modules = read_json(&root.join("modules.json"));
            let normalize = modules.as_ref().and_then(|m| m.as_array()).map_or(false, |a| a.iter().any(|x| x.get("type").and_then(|t| t.as_str()).map_or(false, |t| t.ends_with("Normalize"))));
            if pool_cfg.is_none() && d.tasks.contains(&ModelTask::Embedding) {
                notes.push("No sentence-transformers pooling config; using mean pooling.".into());
            }
            let enc = TextEncoder { session, tokenizer, pooling, normalize, max_len };
            if d.tasks.contains(&ModelTask::Reranking) { Kind::Rerank(enc) } else { Kind::Embed(enc) }
        };
        let report = LoadReport {
            runtime: RuntimeId::OnnxRuntime, runtime_version: session::version(), requested_backend: cfg.backend, selected_backend: backend,
            device_name: format!("{} execution provider", backend.label()), fell_back_to_cpu: fell_back,
            fallback_reason: fell_back.then(|| format!("{} is not available in this build or on this machine", cfg.backend.label())),
            // Session built with only this provider + error_on_failure, but node placement is not checked per
            // model load (see session::prove_execution), so GPU execution is not verified here.
            layers_requested: None, layers_offloaded: None, gpu_offload_verified: None,
            gpu_layers: None, context_length: None,
            load_millis: t0.elapsed().as_millis() as u64,
            ignored_settings: ["gpu_layers", "context_length", "kv_cache_type", "flash_attention"].iter().map(|s| s.to_string()).collect(),
            notes,
        };
        Ok(Self { id: d.id.clone(), report, kind: Arc::new(kind) })
    }
}

impl TextEncoder {
    fn encode_batch(&self, pairs: Vec<(String, Option<String>)>) -> RtResult<(Vec<Vec<f32>>, Vec<usize>, u32)> {
        let mut out = vec![];
        let mut dims = vec![];
        let mut total = 0u32;
        // One sequence per run: no padding artefacts, predictable memory.
        for (a, b) in pairs {
            let enc = match b {
                Some(b) => self.tokenizer.encode((a, b), true),
                None => self.tokenizer.encode(a, true),
            }.map_err(|e| RuntimeError::InvalidRequest(e.to_string()))?;
            let ids: Vec<i64> = enc.get_ids().iter().map(|x| *x as i64).collect();
            let n = ids.len().min(self.max_len);
            total += n as u32;
            let mask: Vec<i64> = enc.get_attention_mask().iter().take(n).map(|x| *x as i64).collect();
            let types: Vec<i64> = enc.get_type_ids().iter().take(n).map(|x| *x as i64).collect();
            let mut inputs = vec![Input::I64 { name: "input_ids".into(), shape: vec![1, n], data: ids[..n].to_vec() }];
            if self.session.input_names.iter().any(|s| s == "attention_mask") { inputs.push(Input::I64 { name: "attention_mask".into(), shape: vec![1, n], data: mask.clone() }); }
            if self.session.input_names.iter().any(|s| s == "token_type_ids") { inputs.push(Input::I64 { name: "token_type_ids".into(), shape: vec![1, n], data: types }); }
            let o = self.session.run(inputs, &[])?.remove(0);
            dims.push(n);
            out.push((o.shape().to_vec(), o.into_raw_vec_and_offset().0, mask));
        }
        let vecs = out.into_iter().map(|(shape, data, mask)| {
            if shape.len() == 3 {
                let (seq, hid) = (shape[1], shape[2]);
                match self.pooling {
                    Pooling::Cls => data[..hid].to_vec(),
                    Pooling::Mean => {
                        let mut acc = vec![0f32; hid];
                        let mut cnt = 0f32;
                        for t in 0..seq { if mask.get(t).copied().unwrap_or(1) == 1 { cnt += 1.0; for h in 0..hid { acc[h] += data[t * hid + h]; } } }
                        acc.iter().map(|x| x / cnt.max(1.0)).collect()
                    }
                }
            } else { data }
        }).collect();
        Ok((vecs, dims, total))
    }
}

fn l2(v: &mut [f32]) { let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12); v.iter_mut().for_each(|x| *x /= n); }

#[async_trait]
impl Embedding for OnnxModel {
    fn dimensions(&self) -> usize { 0 }
    async fn embed(&self, inputs: Vec<String>) -> RtResult<EmbeddingOutput> {
        let k = self.kind.clone();
        tokio::task::spawn_blocking(move || {
            let Kind::Embed(enc) = k.as_ref() else { return Err(RuntimeError::InvalidRequest("not an embedding model".into())) };
            let (mut v, _, total) = enc.encode_batch(inputs.into_iter().map(|s| (s, None)).collect())?;
            if enc.normalize { v.iter_mut().for_each(|x| l2(x)); }
            Ok(EmbeddingOutput { dimensions: v.first().map(|x| x.len()).unwrap_or(0), vectors: v, normalized: enc.normalize, prompt_tokens: total })
        }).await.map_err(|e| RuntimeError::Failure(e.to_string()))?
    }
}

#[async_trait]
impl Reranker for OnnxModel {
    async fn rerank(&self, query: String, documents: Vec<String>) -> RtResult<Vec<RerankScore>> {
        let k = self.kind.clone();
        tokio::task::spawn_blocking(move || {
            let Kind::Rerank(enc) = k.as_ref() else { return Err(RuntimeError::InvalidRequest("not a reranker".into())) };
            let (logits, _, _) = enc.encode_batch(documents.into_iter().map(|d| (query.clone(), Some(d))).collect())?;
            let mut s: Vec<RerankScore> = logits.into_iter().enumerate().map(|(i, l)| RerankScore { index: i, score: *l.first().unwrap_or(&f32::NEG_INFINITY) }).collect();
            s.sort_by(|a, b| b.score.total_cmp(&a.score));
            Ok(s)
        }).await.map_err(|e| RuntimeError::Failure(e.to_string()))?
    }
}

#[async_trait]
impl ImageClassifier for OnnxModel {
    async fn classify(&self, image: Vec<u8>, top_k: usize) -> RtResult<Vec<ClassScore>> {
        let k = self.kind.clone();
        tokio::task::spawn_blocking(move || {
            let Kind::Classify(c) = k.as_ref() else { return Err(RuntimeError::InvalidRequest("not an image classifier".into())) };
            let img = image::load_from_memory(&image).map_err(|e| RuntimeError::InvalidRequest(format!("image: {e}")))?.to_rgb8();
            let img = image::imageops::resize(&img, c.size.0, c.size.1, image::imageops::FilterType::CatmullRom);
            let (w, h) = (c.size.0 as usize, c.size.1 as usize);
            let mut data = vec![0f32; 3 * w * h];
            for (x, y, p) in img.enumerate_pixels() {
                for ch in 0..3 { data[ch * w * h + y as usize * w + x as usize] = (p[ch] as f32 * c.rescale - c.mean[ch]) / c.std[ch]; }
            }
            let name = c.session.input_names.first().cloned().unwrap_or_else(|| "pixel_values".into());
            let logits = c.session.run(vec![Input::F32 { name, shape: vec![1, 3, h, w], data }], &[])?.remove(0).into_raw_vec_and_offset().0;
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|x| (x - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let mut s: Vec<ClassScore> = e.iter().enumerate().map(|(i, v)| ClassScore { label: c.labels.get(i).cloned().unwrap_or_else(|| format!("class_{i}")), score: v / z }).collect();
            s.sort_by(|a, b| b.score.total_cmp(&a.score));
            s.truncate(top_k.max(1));
            Ok(s)
        }).await.map_err(|e| RuntimeError::Failure(e.to_string()))?
    }
}

#[async_trait]
impl LoadedModel for OnnxModel {
    fn model_id(&self) -> &str { &self.id }
    fn report(&self) -> &LoadReport { &self.report }
    fn tasks(&self) -> Vec<ModelTask> {
        match self.kind.as_ref() { Kind::Embed(_) => vec![ModelTask::Embedding], Kind::Rerank(_) => vec![ModelTask::Reranking], Kind::Classify(_) => vec![ModelTask::ImageClassification] }
    }
    fn as_embedding(&self) -> Option<&dyn Embedding> { matches!(self.kind.as_ref(), Kind::Embed(_)).then_some(self as &dyn Embedding) }
    fn as_reranker(&self) -> Option<&dyn Reranker> { matches!(self.kind.as_ref(), Kind::Rerank(_)).then_some(self as &dyn Reranker) }
    fn as_image_classifier(&self) -> Option<&dyn ImageClassifier> { matches!(self.kind.as_ref(), Kind::Classify(_)).then_some(self as &dyn ImageClassifier) }
    async fn unload(&self) -> RtResult<()> { Ok(()) }
}
