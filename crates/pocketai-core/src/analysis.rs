//! Repository analysis: turns a Hub file listing + small metadata files into
//! concrete install variants. Pure functions; network access is in
//! [`analyze_repository`] only.
//!
//! Task detection uses, in order: GGUF header metadata, `config.json`
//! (`architectures`, `model_type`, sub-configs), `model_index.json`,
//! sentence-transformers module files, then the Hub `pipeline_tag`. The
//! repository *name* is never used.

use crate::gguf::{self, GgufMetadata};
use crate::hf::{HubClient, HubError, HubModelInfo, HfReference};
use crate::model::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoFile {
    pub path: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
}

/// Small metadata fetched before download.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RepoMetadata {
    pub config: Option<serde_json::Value>,
    pub model_index: Option<serde_json::Value>,
    pub pipeline_tag: Option<String>,
    pub library_name: Option<String>,
    pub tags: Vec<String>,
    /// Parsed GGUF headers keyed by repo path (range-fetched).
    #[serde(skip)]
    pub gguf_headers: BTreeMap<String, GgufMetadata>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallVariant {
    pub key: String,
    pub label: String,
    pub format: ModelFormat,
    pub quantization: Option<String>,
    pub tasks: Vec<ModelTask>,
    pub files: Vec<ModelFile>,
    pub download_bytes: u64,
    pub architecture: ArchitectureInfo,
    pub input_modalities: Vec<Modality>,
    pub warnings: Vec<String>,
    /// Hard blockers independent of runtime (missing files etc.).
    pub blockers: Vec<String>,
    pub requires_trust: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoAnalysis {
    pub repo_id: String,
    pub publisher: Option<String>,
    pub requested_revision: Option<String>,
    pub commit_sha: Option<String>,
    pub gated: bool,
    pub private: bool,
    pub formats_present: Vec<ModelFormat>,
    pub variants: Vec<InstallVariant>,
    pub notes: Vec<String>,
    pub custom_code_files: Vec<String>,
}

// ----------------------------------------------------------- classification

pub fn classify_role(path: &str) -> FileRole {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    let lower = path.to_ascii_lowercase();
    if name.ends_with(".py") {
        return FileRole::CustomCode;
    }
    if name.ends_with(".gguf") {
        if name.contains("mmproj") { return FileRole::Projector; }
        return if shard_info(&name).is_some() { FileRole::WeightsShard } else { FileRole::Weights };
    }
    if name.ends_with(".safetensors.index.json") || name.ends_with(".bin.index.json") || name.ends_with(".pth.index.json") {
        return FileRole::WeightsIndex;
    }
    if name.ends_with(".safetensors") || name.ends_with(".onnx") || name.ends_with(".pt") || name.ends_with(".pth") || name.ends_with(".ckpt") {
        return if shard_info(&name).is_some() { FileRole::WeightsShard } else { FileRole::Weights };
    }
    if name.ends_with(".onnx_data") || name.ends_with(".onnx.data") || (lower.contains("onnx/") && name.ends_with(".data")) {
        return FileRole::ExternalTensorData;
    }
    if name.ends_with(".bin") {
        if name.starts_with("pytorch_model") || name.starts_with("diffusion_pytorch_model") || name == "model.bin" {
            return if shard_info(&name).is_some() { FileRole::WeightsShard } else { FileRole::Weights };
        }
        if name.starts_with("openvino_") { return FileRole::Weights; }
        return FileRole::Other;
    }
    match name.as_str() {
        "config.json" => FileRole::Config,
        "generation_config.json" => FileRole::GenerationConfig,
        "tokenizer.json" | "tokenizer.model" | "vocab.json" | "merges.txt" | "vocab.txt" | "spiece.model" | "sentencepiece.bpe.model" => FileRole::Tokenizer,
        "tokenizer_config.json" | "special_tokens_map.json" | "added_tokens.json" => FileRole::TokenizerConfig,
        "preprocessor_config.json" | "processor_config.json" | "video_preprocessor_config.json" | "feature_extractor_config.json" => FileRole::Processor,
        "chat_template.json" | "chat_template.jinja" => FileRole::ChatTemplate,
        "model_index.json" => FileRole::PipelineIndex,
        "scheduler_config.json" => FileRole::SchedulerConfig,
        "readme.md" => FileRole::Readme,
        "modules.json" | "sentence_bert_config.json" | "config_sentence_transformers.json" => FileRole::Config,
        _ if lower.ends_with("pooling/config.json") || lower.contains("1_pooling/") => FileRole::Config,
        _ if name.ends_with(".xml") && name.starts_with("openvino_") => FileRole::Weights,
        _ => FileRole::Other,
    }
}

/// `model-00001-of-00004.safetensors` / `x-00002-of-00003.gguf`.
pub fn shard_info(name: &str) -> Option<(u32, u32)> {
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    let idx = stem.rfind("-of-")?;
    let total: u32 = stem[idx + 4..].parse().ok()?;
    let before = &stem[..idx];
    let dash = before.rfind('-')?;
    let part: u32 = before[dash + 1..].parse().ok()?;
    if part == 0 || part > total { return None; }
    Some((part, total))
}

fn shard_group(name: &str) -> String {
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    match stem.rfind("-of-").and_then(|i| stem[..i].rfind('-')) {
        Some(d) if shard_info(name).is_some() => stem[..d].to_string(),
        _ => stem.to_string(),
    }
}

const QUANT_TOKENS: &[&str] = &[
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
    "Q2_K_L", "Q2_K_S", "Q2_K", "Q3_K_XL", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q4_K_L", "Q4_K_M", "Q4_K_S", "Q4_0_4_4", "Q4_0", "Q4_1",
    "Q5_K_L", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1", "Q6_K_L", "Q6_K", "Q8_0", "TQ1_0", "TQ2_0", "MXFP4", "BF16", "F16", "FP16", "F32",
];

pub fn quant_from_filename(name: &str) -> Option<String> {
    let up = name.to_ascii_uppercase().replace('-', "_").replace('.', "_");
    QUANT_TOKENS
        .iter()
        .find(|t| {
            let needle = format!("_{t}_");
            format!("_{up}_").contains(&needle)
        })
        .map(|t| if *t == "FP16" { "F16".to_string() } else { t.to_string() })
}

// ----------------------------------------------------------- task detection

pub fn tasks_from_config(cfg: &serde_json::Value) -> (Vec<ModelTask>, ArchitectureInfo) {
    let mut info = ArchitectureInfo::default();
    let model_type = cfg.get("model_type").and_then(|v| v.as_str()).map(|s| s.to_ascii_lowercase());
    let class = cfg.get("architectures").and_then(|v| v.as_array()).and_then(|a| a.first()).and_then(|v| v.as_str()).map(str::to_string);
    info.model_type = model_type.clone();
    info.class_name = class.clone();
    let text_cfg = cfg.get("text_config").unwrap_or(cfg);
    let num = |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_u64());
    info.context_length = num(text_cfg, "max_position_embeddings").or_else(|| num(cfg, "max_position_embeddings"));
    info.block_count = num(text_cfg, "num_hidden_layers").map(|v| v as u32);
    info.attention_heads = num(text_cfg, "num_attention_heads").map(|v| v as u32);
    info.kv_heads = num(text_cfg, "num_key_value_heads").map(|v| v as u32).or(info.attention_heads);
    info.hidden_size = num(text_cfg, "hidden_size").map(|v| v as u32);
    info.head_dim = num(text_cfg, "head_dim").map(|v| v as u32).or_else(|| Some(info.hidden_size? / info.attention_heads?.max(1)));
    info.vocab_size = num(text_cfg, "vocab_size").map(|v| v as u32);
    info.torch_dtype = cfg.get("torch_dtype").or_else(|| cfg.get("dtype")).and_then(|v| v.as_str()).map(str::to_string);
    info.requires_custom_code = cfg.get("auto_map").is_some();
    if let Some(q) = cfg.get("quantization_config") {
        info.quantization = q.get("quant_method").and_then(|v| v.as_str()).map(|m| {
            let bits = q.get("bits").and_then(|b| b.as_u64()).map(|b| format!(" {b}-bit")).unwrap_or_default();
            format!("{m}{bits}")
        });
    }

    let mut tasks = BTreeSet::new();
    let c = class.clone().unwrap_or_default();
    let has_vision = cfg.get("vision_config").is_some() || cfg.get("vision_tower").is_some() || cfg.get("mm_vision_tower").is_some();
    let has_audio = cfg.get("audio_config").is_some();
    if c.ends_with("ForCausalLM") || c.ends_with("LMHeadModel") {
        tasks.insert(ModelTask::TextGeneration);
    }
    if c.ends_with("ForConditionalGeneration") || c.ends_with("ForImageTextToText") {
        if model_type.as_deref().map_or(false, |m| m.starts_with("whisper")) || c.starts_with("Whisper") {
            tasks.insert(ModelTask::SpeechToText);
        } else if has_vision {
            tasks.insert(ModelTask::TextGeneration);
            tasks.insert(ModelTask::VisionLanguage);
        } else if has_audio {
            tasks.insert(ModelTask::TextGeneration);
            tasks.insert(ModelTask::AudioUnderstanding);
        } else {
            tasks.insert(ModelTask::TextGeneration); // T5/BART-style seq2seq
        }
    }
    if c.ends_with("ForSpeechSeq2Seq") || c.ends_with("ForCTC") { tasks.insert(ModelTask::SpeechToText); }
    if c.ends_with("ForTextToSpeech") || c.ends_with("ForTextToWaveform") || model_type.as_deref() == Some("vits") { tasks.insert(ModelTask::TextToSpeech); }
    if c.ends_with("ForImageClassification") { tasks.insert(ModelTask::ImageClassification); }
    if c.ends_with("ForObjectDetection") { tasks.insert(ModelTask::ObjectDetection); }
    if c.ends_with("ForSemanticSegmentation") || c.ends_with("ForInstanceSegmentation") || c.ends_with("ForUniversalSegmentation") || c.ends_with("ForMaskGeneration") { tasks.insert(ModelTask::Segmentation); }
    if c.ends_with("ForSequenceClassification") && num(cfg, "num_labels").unwrap_or_else(|| cfg.get("id2label").and_then(|m| m.as_object()).map(|m| m.len() as u64).unwrap_or(2)) == 1 {
        tasks.insert(ModelTask::Reranking);
    }
    (tasks.into_iter().collect(), info)
}

fn tasks_from_pipeline_tag(tag: &str) -> Vec<ModelTask> {
    match tag {
        "text-generation" | "text2text-generation" => vec![ModelTask::TextGeneration],
        "image-text-to-text" | "visual-question-answering" => vec![ModelTask::TextGeneration, ModelTask::VisionLanguage],
        "feature-extraction" | "sentence-similarity" => vec![ModelTask::Embedding],
        "text-ranking" => vec![ModelTask::Reranking],
        "automatic-speech-recognition" => vec![ModelTask::SpeechToText],
        "text-to-speech" | "text-to-audio" => vec![ModelTask::TextToSpeech],
        "audio-text-to-text" => vec![ModelTask::TextGeneration, ModelTask::AudioUnderstanding],
        "text-to-image" => vec![ModelTask::ImageGeneration],
        "image-classification" => vec![ModelTask::ImageClassification],
        "object-detection" => vec![ModelTask::ObjectDetection],
        "image-segmentation" | "mask-generation" => vec![ModelTask::Segmentation],
        "image-to-text" => vec![ModelTask::Ocr],
        _ => vec![],
    }
}

pub fn tasks_from_gguf(m: &GgufMetadata, has_projector: bool) -> Vec<ModelTask> {
    let arch = m.architecture().unwrap_or("");
    let embedding_arch = matches!(arch, "bert" | "nomic-bert" | "nomic-bert-moe" | "jina-bert-v2" | "jina-bert-v3" | "t5encoder" | "modern-bert" | "neo-bert" | "eurobert");
    let mut t = Vec::new();
    if embedding_arch || m.pooling_type().map_or(false, |p| p > 0) {
        // pooling_type 4 == RANK in llama.cpp.
        if m.pooling_type() == Some(4) { t.push(ModelTask::Reranking); } else { t.push(ModelTask::Embedding); }
        return t;
    }
    t.push(ModelTask::TextGeneration);
    if has_projector { t.push(ModelTask::VisionLanguage); }
    t
}

fn arch_from_gguf(m: &GgufMetadata) -> ArchitectureInfo {
    ArchitectureInfo {
        model_type: m.architecture().map(str::to_string),
        class_name: None,
        parameter_count: None,
        context_length: m.context_length(),
        block_count: m.block_count().map(|v| v as u32),
        attention_heads: m.head_count().map(|v| v as u32),
        kv_heads: m.head_count_kv().map(|v| v as u32),
        head_dim: m.key_length().map(|v| v as u32),
        hidden_size: m.embedding_length().map(|v| v as u32),
        embedding_dim: m.embedding_length().map(|v| v as u32),
        vocab_size: None,
        torch_dtype: None,
        quantization: m.file_type().map(|f| gguf::file_type_label(f).to_string()),
        requires_custom_code: false,
    }
}

fn mf(f: &RepoFile, role: FileRole, component: Option<String>) -> ModelFile {
    ModelFile { path: f.path.clone(), size: f.size, role, publisher_sha256: f.sha256.clone(), component }
}

fn total(files: &[ModelFile]) -> u64 { files.iter().filter_map(|f| f.size).sum() }

fn in_dir<'a>(f: &'a RepoFile, dir: &str) -> bool {
    if dir.is_empty() { !f.path.contains('/') } else { f.path.starts_with(&format!("{dir}/")) && !f.path[dir.len() + 1..].contains('/') }
}

/// Build install variants from a listing. `focus_file` / `subdir` come from a
/// blob/resolve/tree URL and narrow the result.
pub fn build_variants(files: &[RepoFile], meta: &RepoMetadata, focus_file: Option<&str>, subdir: Option<&str>) -> (Vec<InstallVariant>, Vec<String>) {
    let mut notes = Vec::new();
    let mut variants = Vec::new();
    let root = subdir.unwrap_or("");

    let support_files = |dir: &str| -> Vec<ModelFile> {
        files.iter().filter(|f| in_dir(f, dir)).filter_map(|f| {
            let r = classify_role(&f.path);
            matches!(r, FileRole::Config | FileRole::GenerationConfig | FileRole::Tokenizer | FileRole::TokenizerConfig | FileRole::Processor | FileRole::ChatTemplate)
                .then(|| mf(f, r, None))
        }).collect()
    };
    let (cfg_tasks, cfg_arch) = meta.config.as_ref().map(tasks_from_config).unwrap_or_default();
    let tag_tasks = meta.pipeline_tag.as_deref().map(tasks_from_pipeline_tag).unwrap_or_default();
    let is_sentence_transformers = files.iter().any(|f| f.path == "modules.json" || f.path == "sentence_bert_config.json")
        || meta.library_name.as_deref() == Some("sentence-transformers");

    let semantic_tasks = |base: &[ModelTask]| -> Vec<ModelTask> {
        let mut t: BTreeSet<ModelTask> = base.iter().copied().collect();
        if is_sentence_transformers && !t.contains(&ModelTask::Reranking) { t.clear(); t.insert(ModelTask::Embedding); }
        if t.is_empty() { t.extend(tag_tasks.iter().copied()); }
        if t.is_empty() && meta.config.as_ref().and_then(|c| c.get("model_type")).and_then(|v| v.as_str()).map_or(false, |m| matches!(m, "bert" | "xlm-roberta" | "roberta" | "nomic_bert" | "mpnet" | "modernbert")) {
            // Bare encoder with no head: only useful as an embedding model.
            t.insert(ModelTask::Embedding);
        }
        t.into_iter().collect()
    };

    // ---------------- GGUF
    let ggufs: Vec<&RepoFile> = files.iter().filter(|f| f.path.to_ascii_lowercase().ends_with(".gguf")).collect();
    let projectors: Vec<&RepoFile> = ggufs.iter().copied().filter(|f| classify_role(&f.path) == FileRole::Projector).collect();
    let mut groups: BTreeMap<String, Vec<&RepoFile>> = BTreeMap::new();
    for f in ggufs.iter().copied().filter(|f| classify_role(&f.path) != FileRole::Projector) {
        if let Some(ff) = focus_file { if shard_group(ff) != shard_group(&f.path) { continue; } }
        groups.entry(shard_group(&f.path)).or_default().push(f);
    }
    for (group, mut members) in groups {
        members.sort_by_key(|f| shard_info(&f.path.to_ascii_lowercase()).map(|s| s.0).unwrap_or(0));
        let mut blockers = vec![];
        if let Some((_, total_parts)) = shard_info(&members[0].path.to_ascii_lowercase()) {
            if members.len() as u32 != total_parts {
                blockers.push(format!("Only {} of {} GGUF shards are present in the repository.", members.len(), total_parts));
            }
        }
        let first = members[0];
        let header = meta.gguf_headers.get(&first.path);
        let projector = header.map_or(true, |h| !h.is_projector()).then(|| pick_projector(&projectors, &first.path)).flatten();
        let mut mfiles: Vec<ModelFile> = members.iter().map(|f| mf(f, classify_role(&f.path), None)).collect();
        if let Some(p) = projector { mfiles.push(mf(p, FileRole::Projector, None)); }
        let (tasks, arch, mut warnings) = match header {
            Some(h) => (tasks_from_gguf(h, projector.is_some()), arch_from_gguf(h), vec![]),
            None => {
                let mut t = if cfg_tasks.is_empty() { tag_tasks.clone() } else { cfg_tasks.clone() };
                if t.is_empty() { t.push(ModelTask::TextGeneration); }
                if projector.is_some() && !t.contains(&ModelTask::VisionLanguage) { t.push(ModelTask::VisionLanguage); }
                (t, ArchitectureInfo::default(), vec!["GGUF header could not be read before download; architecture will be confirmed after download.".to_string()])
            }
        };
        if tasks.contains(&ModelTask::VisionLanguage) && projector.is_none() {
            warnings.push("Vision model without an mmproj projector file — it will load as text-only.".into());
        }
        let quant = header.and_then(|h| h.file_type()).map(|f| gguf::file_type_label(f).to_string()).filter(|q| q != "unknown").or_else(|| quant_from_filename(&first.path));
        let mods = if projector.is_some() { vec![Modality::Text, Modality::Image] } else { vec![Modality::Text] };
        variants.push(InstallVariant {
            key: format!("gguf:{group}"),
            label: format!("GGUF · {}", quant.clone().unwrap_or_else(|| group.rsplit('/').next().unwrap_or(&group).to_string())),
            format: ModelFormat::Gguf,
            quantization: quant,
            tasks,
            download_bytes: total(&mfiles),
            files: mfiles,
            architecture: ArchitectureInfo { quantization: arch.quantization.clone(), ..arch },
            input_modalities: mods,
            warnings,
            blockers,
            requires_trust: false,
        });
    }

    // ---------------- Diffusers
    if let Some(index) = meta.model_index.as_ref().filter(|_| focus_file.is_none()) {
        variants.extend(diffusers_variants(files, index, &mut notes));
    }

    let st_root: Vec<&RepoFile> = files.iter().filter(|f| in_dir(f, root) && f.path.ends_with(".safetensors")).collect();
    let is_diffusers = meta.model_index.is_some();

    // ---------------- SafeTensors (transformers-style)
    if !st_root.is_empty() && !is_diffusers && focus_file.map_or(true, |f| f.ends_with(".safetensors")) {
        let index = files.iter().find(|f| in_dir(f, root) && f.path.ends_with("model.safetensors.index.json"));
        let mut chosen: Vec<&RepoFile> = st_root.clone();
        // Repos that ship e.g. both `model.safetensors` and `consolidated.safetensors`
        // (Mistral) — prefer the HF-layout file set.
        if chosen.len() > 1 && index.is_none() {
            if let Some(m) = chosen.iter().find(|f| f.path.ends_with("model.safetensors")) { chosen = vec![*m]; }
        }
        let mut mfiles: Vec<ModelFile> = chosen.iter().map(|f| mf(f, classify_role(&f.path), None)).collect();
        if let Some(i) = index { mfiles.push(mf(i, FileRole::WeightsIndex, None)); }
        mfiles.extend(support_files(root));
        if is_sentence_transformers { mfiles.extend(files.iter().filter(|f| f.path.contains("1_Pooling/") || f.path == "modules.json" || f.path == "sentence_bert_config.json").map(|f| mf(f, FileRole::Config, None))); }
        let mut blockers = vec![];
        let tasks = semantic_tasks(&cfg_tasks);
        if meta.config.is_none() { blockers.push("config.json is missing, so the architecture cannot be determined.".into()); }
        if !mfiles.iter().any(|f| f.role == FileRole::Tokenizer) && tasks.iter().any(|t| matches!(t, ModelTask::TextGeneration | ModelTask::Embedding | ModelTask::Reranking)) {
            blockers.push("No tokenizer files were found.".into());
        }
        let mut warnings = vec![];
        if tasks.contains(&ModelTask::VisionLanguage) && !mfiles.iter().any(|f| f.role == FileRole::Processor) {
            blockers.push("Vision model without preprocessor_config.json — refusing to load as text-only.".into());
        }
        if cfg_arch.requires_custom_code { warnings.push("This model declares custom Python code (auto_map). It will not run unless you review and trust it.".into()); }
        let mods = modalities_for(&tasks);
        variants.push(InstallVariant {
            key: format!("safetensors:{root}"),
            label: format!("SafeTensors · {}", cfg_arch.torch_dtype.clone().unwrap_or_else(|| "original".into())),
            format: ModelFormat::SafeTensors,
            quantization: cfg_arch.quantization.clone(),
            tasks,
            download_bytes: total(&mfiles),
            files: dedup(mfiles),
            architecture: cfg_arch.clone(),
            input_modalities: mods,
            warnings,
            blockers,
            requires_trust: cfg_arch.requires_custom_code,
        });
    }

    // ---------------- ONNX
    let onnx: Vec<&RepoFile> = files.iter().filter(|f| f.path.ends_with(".onnx")).filter(|f| focus_file.map_or(true, |ff| ff == f.path)).collect();
    let multi_graph = onnx.iter().any(|f| { let n = f.path.to_ascii_lowercase(); n.contains("decoder") || n.contains("encoder") });
    for f in &onnx {
        let dir = f.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        let stem = f.path.trim_end_matches(".onnx");
        let mut mfiles = vec![mf(f, FileRole::Weights, None)];
        mfiles.extend(files.iter().filter(|x| x.path.starts_with(stem) && classify_role(&x.path) == FileRole::ExternalTensorData).map(|x| mf(x, FileRole::ExternalTensorData, None)));
        mfiles.extend(support_files(""));
        if !dir.is_empty() { mfiles.extend(support_files(dir)); }
        let tasks = semantic_tasks(&cfg_tasks);
        let mut blockers = vec![];
        if multi_graph { blockers.push("Multi-graph ONNX export (encoder/decoder split) — not supported by the current ONNX adapter, which runs single-graph models only.".into()); }
        if tasks.is_empty() { blockers.push("Could not determine the model task from config.json or Hub metadata.".into()); }
        let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_string();
        variants.push(InstallVariant {
            key: format!("onnx:{}", f.path),
            label: format!("ONNX · {name}"),
            format: ModelFormat::Onnx,
            quantization: onnx_quant(&name),
            tasks: tasks.clone(),
            download_bytes: total(&mfiles),
            files: dedup(mfiles),
            architecture: cfg_arch.clone(),
            input_modalities: modalities_for(&tasks),
            warnings: vec![],
            blockers,
            requires_trust: false,
        });
        if multi_graph { break; }
    }

    // ---------------- PyTorch pickle (only when no SafeTensors alternative)
    let pt: Vec<&RepoFile> = files.iter().filter(|f| in_dir(f, root) && matches!(classify_role(&f.path), FileRole::Weights | FileRole::WeightsShard) && (f.path.ends_with(".bin") || f.path.ends_with(".pt") || f.path.ends_with(".pth"))).collect();
    if !pt.is_empty() && st_root.is_empty() && !is_diffusers {
        let mut mfiles: Vec<ModelFile> = pt.iter().map(|f| mf(f, classify_role(&f.path), None)).collect();
        if let Some(i) = files.iter().find(|f| in_dir(f, root) && f.path.ends_with(".bin.index.json")) { mfiles.push(mf(i, FileRole::WeightsIndex, None)); }
        mfiles.extend(support_files(root));
        let tasks = semantic_tasks(&cfg_tasks);
        variants.push(InstallVariant {
            key: format!("pytorch:{root}"),
            label: "PyTorch checkpoint (pickle)".into(),
            format: ModelFormat::PyTorch,
            quantization: None,
            tasks: tasks.clone(),
            download_bytes: total(&mfiles),
            files: dedup(mfiles),
            architecture: cfg_arch.clone(),
            input_modalities: modalities_for(&tasks),
            warnings: vec!["Pickle-based weights can execute code when loaded. They are only loaded by the isolated Transformers runtime with weights_only=True, after you explicitly trust them. Prefer a SafeTensors repository.".into()],
            blockers: vec![],
            requires_trust: true,
        });
    } else if !pt.is_empty() {
        notes.push("Pickle (.bin/.pt) weights are present but ignored because SafeTensors weights are available.".into());
    }

    // ---------------- OpenVINO
    if files.iter().any(|f| f.path.ends_with("openvino_model.xml")) {
        notes.push("OpenVINO IR files found. No OpenVINO runtime is bundled in this build, so they are not offered.".into());
    }
    if files.iter().any(|f| f.path.ends_with(".engine") || f.path.ends_with(".plan")) {
        notes.push("TensorRT engine files found. They are GPU/driver specific and not supported by this build.".into());
    }
    if files.iter().any(|f| f.path.ends_with(".mlmodel") || f.path.ends_with(".mlpackage")) {
        notes.push("Core ML files found. Core ML is Apple-only and cannot run on Windows.".into());
    }
    (variants, notes)
}

fn pick_projector<'a>(projectors: &[&'a RepoFile], _model_path: &str) -> Option<&'a RepoFile> {
    // Prefer F16 / BF16 projectors, then Q8_0, then the first one.
    let rank = |p: &&RepoFile| {
        let n = p.path.to_ascii_lowercase();
        if n.contains("f16") { 0 } else if n.contains("bf16") { 1 } else if n.contains("q8") { 2 } else { 3 }
    };
    projectors.iter().copied().min_by_key(|p| rank(p))
}

fn onnx_quant(name: &str) -> Option<String> {
    let n = name.to_ascii_lowercase();
    ["q4f16", "int8", "uint8", "q4", "quantized", "fp16", "bnb4"].iter().find(|q| n.contains(*q)).map(|q| q.to_string())
}

fn modalities_for(tasks: &[ModelTask]) -> Vec<Modality> {
    let mut m = vec![];
    if tasks.iter().any(|t| matches!(t, ModelTask::TextGeneration | ModelTask::Embedding | ModelTask::Reranking | ModelTask::TextToSpeech | ModelTask::ImageGeneration)) { m.push(Modality::Text); }
    if tasks.iter().any(|t| matches!(t, ModelTask::VisionLanguage | ModelTask::ImageClassification | ModelTask::ObjectDetection | ModelTask::Segmentation | ModelTask::Ocr | ModelTask::PoseEstimation)) { m.push(Modality::Image); }
    if tasks.iter().any(|t| matches!(t, ModelTask::SpeechToText | ModelTask::AudioUnderstanding)) { m.push(Modality::Audio); }
    m
}

fn dedup(mut v: Vec<ModelFile>) -> Vec<ModelFile> {
    let mut seen = BTreeSet::new();
    v.retain(|f| seen.insert(f.path.clone()));
    v
}

fn diffusers_variants(files: &[RepoFile], index: &serde_json::Value, notes: &mut Vec<String>) -> Vec<InstallVariant> {
    let class = index.get("_class_name").and_then(|v| v.as_str()).unwrap_or("DiffusionPipeline").to_string();
    let components: Vec<String> = index.as_object().map(|o| o.iter().filter(|(k, v)| !k.starts_with('_') && v.is_array() && v.as_array().map_or(false, |a| a.iter().all(|x| !x.is_null()))).map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    let mut out = vec![];
    for fp16 in [false, true] {
        let mut mfiles = vec![];
        let mut missing = vec![];
        if let Some(i) = files.iter().find(|f| f.path == "model_index.json") { mfiles.push(mf(i, FileRole::PipelineIndex, None)); }
        for comp in &components {
            let in_comp: Vec<&RepoFile> = files.iter().filter(|f| in_dir(f, comp)).collect();
            for f in &in_comp {
                let r = classify_role(&f.path);
                if !matches!(r, FileRole::Weights | FileRole::WeightsShard | FileRole::WeightsIndex) {
                    if matches!(r, FileRole::Config | FileRole::SchedulerConfig | FileRole::Tokenizer | FileRole::TokenizerConfig | FileRole::Processor) {
                        mfiles.push(mf(f, r, Some(comp.clone())));
                    }
                }
            }
            let weights: Vec<&&RepoFile> = in_comp.iter().filter(|f| (f.path.ends_with(".safetensors") || f.path.ends_with(".safetensors.index.json")) && f.path.contains(".fp16.") == fp16).collect();
            let has_any_weights = in_comp.iter().any(|f| matches!(classify_role(&f.path), FileRole::Weights | FileRole::WeightsShard));
            if weights.is_empty() {
                if has_any_weights { missing.push(comp.clone()); }
            } else {
                for f in weights { mfiles.push(mf(f, classify_role(&f.path), Some(comp.clone()))); }
            }
        }
        let has_weights = mfiles.iter().any(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard));
        if !has_weights { continue; }
        let mut blockers = vec![];
        if !missing.is_empty() {
            blockers.push(format!("No {} SafeTensors weights for component(s): {}.", if fp16 { "fp16" } else { "full-precision" }, missing.join(", ")));
        }
        out.push(InstallVariant {
            key: format!("diffusers:{}", if fp16 { "fp16" } else { "default" }),
            label: format!("Diffusers · {class}{}", if fp16 { " (fp16)" } else { "" }),
            format: ModelFormat::Diffusers,
            quantization: fp16.then(|| "fp16".to_string()),
            tasks: vec![ModelTask::ImageGeneration],
            download_bytes: total(&mfiles),
            files: dedup(mfiles),
            architecture: ArchitectureInfo { model_type: Some(class.clone()), class_name: Some(class.clone()), ..Default::default() },
            input_modalities: vec![Modality::Text],
            warnings: vec![],
            blockers,
            requires_trust: false,
        });
    }
    if out.is_empty() { notes.push("model_index.json found but no SafeTensors component weights; pickle-only Diffusers pipelines are not offered.".into()); }
    out
}

// ----------------------------------------------------------- network

/// Bytes range-fetched from the start of a GGUF to read its header.
pub const GGUF_HEADER_PROBE_BYTES: u64 = 12 * 1024 * 1024;

pub async fn analyze_repository(client: &HubClient, http: &reqwest::Client, token: Option<&str>, r: &HfReference) -> Result<RepoAnalysis, HubError> {
    let info: HubModelInfo = client.model_info(&r.repo_id, r.revision.as_deref()).await?;
    let sha = info.sha.clone().ok_or_else(|| HubError::Protocol("Hub did not return a commit SHA".into()))?;
    let files: Vec<RepoFile> = info.siblings.iter().map(|s| RepoFile {
        path: s.rfilename.clone(),
        size: s.lfs.as_ref().and_then(|l| l.size).or(s.size),
        sha256: s.lfs.as_ref().and_then(|l| l.sha256.clone()),
    }).collect();
    if let Some(f) = &r.file {
        if !files.iter().any(|x| &x.path == f) { return Err(HubError::Protocol(format!("{f} does not exist at this revision"))); }
    }
    let gated = info.gated.as_ref().map_or(false, |g| g.is_gated());
    let cfg_path = match &r.subdir { Some(d) => format!("{d}/config.json"), None => "config.json".into() };
    let mut meta = RepoMetadata {
        pipeline_tag: info.pipeline_tag.clone(),
        library_name: info.library_name.clone(),
        tags: info.tags.clone(),
        ..Default::default()
    };
    if files.iter().any(|f| f.path == cfg_path) { meta.config = client.small_json(&r.repo_id, &sha, &cfg_path).await?; }
    if files.iter().any(|f| f.path == "model_index.json") { meta.model_index = client.small_json(&r.repo_id, &sha, "model_index.json").await?; }

    // Read GGUF headers (first shard of each group, capped at 6 groups).
    let mut seen = BTreeSet::new();
    for f in files.iter().filter(|f| f.path.ends_with(".gguf") && classify_role(&f.path) != FileRole::Projector) {
        if let Some(ff) = &r.file { if shard_group(ff) != shard_group(&f.path) { continue; } }
        if !seen.insert(shard_group(&f.path)) || seen.len() > 6 { continue; }
        if let Ok(h) = crate::download::fetch_prefix_gguf(http, token, &r.repo_id, &sha, &f.path, GGUF_HEADER_PROBE_BYTES).await {
            meta.gguf_headers.insert(f.path.clone(), h);
        }
    }
    let (variants, mut notes) = build_variants(&files, &meta, r.file.as_deref(), r.subdir.as_deref());
    let custom_code_files: Vec<String> = files.iter().filter(|f| f.path.ends_with(".py")).map(|f| f.path.clone()).collect();
    if variants.is_empty() {
        notes.push("No loadable weights were recognised in this repository.".into());
    }
    let mut formats: Vec<ModelFormat> = variants.iter().map(|v| v.format.clone()).collect();
    formats.sort();
    formats.dedup();
    Ok(RepoAnalysis {
        repo_id: info.id.clone(),
        publisher: info.author.clone().or_else(|| r.repo_id.split_once('/').map(|(o, _)| o.to_string())),
        requested_revision: r.revision.clone(),
        commit_sha: Some(sha),
        gated,
        private: info.private,
        formats_present: formats,
        variants,
        notes,
        custom_code_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn f(p: &str, s: u64) -> RepoFile { RepoFile { path: p.into(), size: Some(s), sha256: Some("ab".repeat(32)) } }

    #[test]
    fn shards() {
        assert_eq!(shard_info("model-00001-of-00004.safetensors"), Some((1, 4)));
        assert_eq!(shard_info("qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"), Some((2, 2)));
        assert_eq!(shard_info("model.safetensors"), None);
        assert_eq!(shard_group("x-q4_k_m-00002-of-00002.gguf"), "x-q4_k_m");
    }

    #[test]
    fn quant_names() {
        assert_eq!(quant_from_filename("SmolLM2-135M-Instruct-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_from_filename("model-q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(quant_from_filename("gemma-3-4b-it-IQ4_XS.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(quant_from_filename("x-f16.gguf").as_deref(), Some("F16"));
    }

    #[test]
    fn gguf_repo_with_quants_shards_and_mmproj() {
        let files = vec![
            f("README.md", 10),
            f("m-Q4_K_M.gguf", 100),
            f("m-Q8_0-00001-of-00002.gguf", 100),
            f("m-Q8_0-00002-of-00002.gguf", 50),
            f("mmproj-m-f16.gguf", 20),
            f("mmproj-m-q8_0.gguf", 10),
        ];
        let (v, _) = build_variants(&files, &RepoMetadata::default(), None, None);
        assert_eq!(v.len(), 2);
        let q8 = v.iter().find(|x| x.quantization.as_deref() == Some("Q8_0")).unwrap();
        assert_eq!(q8.files.iter().filter(|f| f.role == FileRole::WeightsShard).count(), 2);
        assert_eq!(q8.projector_path(), Some("mmproj-m-f16.gguf"));
        assert!(q8.tasks.contains(&ModelTask::VisionLanguage));
        assert_eq!(q8.download_bytes, 170);
    }

    #[test]
    fn missing_shard_is_blocked() {
        let files = vec![f("m-00001-of-00003.gguf", 1), f("m-00002-of-00003.gguf", 1)];
        let (v, _) = build_variants(&files, &RepoMetadata::default(), None, None);
        assert!(!v[0].blockers.is_empty());
    }

    #[test]
    fn focus_file_narrows() {
        let files = vec![f("a-Q4_K_M.gguf", 1), f("a-Q8_0.gguf", 1)];
        let (v, _) = build_variants(&files, &RepoMetadata::default(), Some("a-Q8_0.gguf"), None);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].quantization.as_deref(), Some("Q8_0"));
    }

    #[test]
    fn sharded_safetensors_llm() {
        let files = vec![
            f("config.json", 1), f("generation_config.json", 1), f("tokenizer.json", 1), f("tokenizer_config.json", 1),
            f("model-00001-of-00002.safetensors", 10), f("model-00002-of-00002.safetensors", 10),
            f("model.safetensors.index.json", 1), f("pytorch_model.bin", 20),
        ];
        let meta = RepoMetadata { config: Some(json!({"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,"hidden_size":896,"max_position_embeddings":32768,"torch_dtype":"bfloat16"})), ..Default::default() };
        let (v, notes) = build_variants(&files, &meta, None, None);
        assert_eq!(v.len(), 1, "pickle must not be offered next to safetensors");
        assert!(notes.iter().any(|n| n.contains("Pickle")));
        let s = &v[0];
        assert_eq!(s.format, ModelFormat::SafeTensors);
        assert_eq!(s.tasks, vec![ModelTask::TextGeneration]);
        assert_eq!(s.architecture.head_dim, Some(64));
        assert!(s.blockers.is_empty());
        assert!(s.files.iter().any(|f| f.role == FileRole::WeightsIndex));
    }

    #[test]
    fn vlm_without_processor_is_blocked() {
        let files = vec![f("config.json", 1), f("tokenizer.json", 1), f("model.safetensors", 1)];
        let meta = RepoMetadata { config: Some(json!({"architectures":["Qwen2VLForConditionalGeneration"],"model_type":"qwen2_vl","vision_config":{}})), ..Default::default() };
        let (v, _) = build_variants(&files, &meta, None, None);
        assert!(v[0].tasks.contains(&ModelTask::VisionLanguage));
        assert!(!v[0].blockers.is_empty());
    }

    #[test]
    fn embedding_and_reranker_and_whisper() {
        let st = vec![f("config.json", 1), f("tokenizer.json", 1), f("model.safetensors", 1), f("modules.json", 1), f("1_Pooling/config.json", 1)];
        let meta = RepoMetadata { config: Some(json!({"architectures":["BertModel"],"model_type":"bert"})), ..Default::default() };
        assert_eq!(build_variants(&st, &meta, None, None).0[0].tasks, vec![ModelTask::Embedding]);

        let (t, _) = tasks_from_config(&json!({"architectures":["XLMRobertaForSequenceClassification"],"num_labels":1}));
        assert_eq!(t, vec![ModelTask::Reranking]);
        let (t, _) = tasks_from_config(&json!({"architectures":["WhisperForConditionalGeneration"],"model_type":"whisper"}));
        assert_eq!(t, vec![ModelTask::SpeechToText]);
        let (t, a) = tasks_from_config(&json!({"architectures":["Foo"],"auto_map":{"AutoModel":"x.Foo"}}));
        assert!(t.is_empty() && a.requires_custom_code);
    }

    #[test]
    fn onnx_with_external_data() {
        let files = vec![f("config.json", 1), f("tokenizer.json", 1), f("onnx/model.onnx", 5), f("onnx/model.onnx_data", 50), f("onnx/model_quantized.onnx", 3)];
        let meta = RepoMetadata { config: Some(json!({"architectures":["BertModel"],"model_type":"bert"})), pipeline_tag: Some("feature-extraction".into()), ..Default::default() };
        let (v, _) = build_variants(&files, &meta, None, None);
        assert_eq!(v.len(), 2);
        let full = v.iter().find(|x| x.key == "onnx:onnx/model.onnx").unwrap();
        assert!(full.files.iter().any(|f| f.role == FileRole::ExternalTensorData));
        assert_eq!(full.tasks, vec![ModelTask::Embedding]);
    }

    #[test]
    fn diffusers_pipeline() {
        let files = vec![
            f("model_index.json", 1),
            f("unet/config.json", 1), f("unet/diffusion_pytorch_model.safetensors", 100), f("unet/diffusion_pytorch_model.fp16.safetensors", 50),
            f("vae/config.json", 1), f("vae/diffusion_pytorch_model.safetensors", 10),
            f("text_encoder/config.json", 1), f("text_encoder/model.safetensors", 20),
            f("tokenizer/vocab.json", 1), f("tokenizer/merges.txt", 1),
            f("scheduler/scheduler_config.json", 1),
        ];
        let meta = RepoMetadata { model_index: Some(json!({"_class_name":"StableDiffusionPipeline","unet":["diffusers","UNet2DConditionModel"],"vae":["diffusers","AutoencoderKL"],"text_encoder":["transformers","CLIPTextModel"],"tokenizer":["transformers","CLIPTokenizer"],"scheduler":["diffusers","PNDMScheduler"],"safety_checker":[null,null]})), ..Default::default() };
        let (v, _) = build_variants(&files, &meta, None, None);
        let d = v.iter().find(|x| x.key == "diffusers:default").unwrap();
        assert_eq!(d.tasks, vec![ModelTask::ImageGeneration]);
        assert!(d.blockers.is_empty());
        assert!(d.files.iter().any(|f| f.path == "scheduler/scheduler_config.json"));
        assert!(!d.files.iter().any(|f| f.path.contains(".fp16.")));
        let h = v.iter().find(|x| x.key == "diffusers:fp16").unwrap();
        assert!(!h.blockers.is_empty(), "vae/text_encoder have no fp16 weights");
        assert!(!v.iter().any(|x| x.format == ModelFormat::SafeTensors), "diffusers repo must not be an LLM");
    }

    #[test]
    fn pickle_only_requires_trust() {
        let files = vec![f("config.json", 1), f("vocab.txt", 1), f("pytorch_model.bin", 5)];
        let meta = RepoMetadata { config: Some(json!({"architectures":["BertModel"],"model_type":"bert"})), ..Default::default() };
        let (v, _) = build_variants(&files, &meta, None, None);
        assert_eq!(v[0].format, ModelFormat::PyTorch);
        assert!(v[0].requires_trust);
    }
}

impl InstallVariant {
    pub fn projector_path(&self) -> Option<&str> {
        self.files.iter().find(|f| f.role == FileRole::Projector).map(|f| f.path.as_str())
    }
}
