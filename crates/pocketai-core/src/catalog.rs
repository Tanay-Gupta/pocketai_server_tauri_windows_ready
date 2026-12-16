//! Canonical bundled default model catalogue and installer conversion.

use crate::analysis::{InstallVariant, RepoAnalysis};
use crate::install::InstallPlan;
use crate::model::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DefaultCatalog {
    pub schema_version: u32,
    pub models: Vec<CatalogModel>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModel {
    pub id: String,
    pub display_name: String,
    pub architecture: String,
    pub parameter_count: String,
    pub context_length: u32,
    pub category: String,
    pub license: String,
    #[serde(default)]
    pub resources: CatalogResources,
    pub artifacts: Vec<CatalogArtifact>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogResources {
    pub block_count: Option<u32>,
    pub attention_head_count: Option<u32>,
    pub kv_head_count: Option<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub kv_cache_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogArtifact {
    pub id: String,
    pub quantization: String,
    pub format: String,
    pub filename: String,
    pub source: CatalogSource,
    pub expected_size: u64,
    pub expected_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogSource {
    #[serde(rename = "type")]
    pub source_type: String,
    pub repo_id: String,
    pub revision: String,
    pub path: String,
}

impl DefaultCatalog {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let catalog: Self = serde_json::from_str(raw).map_err(|_| "The bundled model catalogue is not valid JSON.".to_string())?;
        catalog.validate()?;
        Ok(catalog)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 { return Err(format!("Unsupported model catalogue schema version {}.", self.schema_version)); }
        let mut model_ids = HashSet::new();
        let mut artifact_ids = HashSet::new();
        for model in &self.models {
            if !valid_id(&model.id) || !model_ids.insert(model.id.as_str()) { return Err("The model catalogue contains an invalid or duplicate model ID.".into()); }
            if model.display_name.trim().is_empty() || model.parameter_count.trim().is_empty() || model.license.trim().is_empty() {
                return Err(format!("Model '{}' is missing display metadata.", model.id));
            }
            if model.context_length == 0 || model.artifacts.is_empty() { return Err(format!("Model '{}' has no usable context or artifact entries.", model.id)); }
            if !matches!(model.category.as_str(), "general" | "coding" | "reasoning") { return Err(format!("Model '{}' has an unsupported category.", model.id)); }
            for artifact in &model.artifacts {
                if artifact.id != format!("{}:{}", model.id, artifact.quantization) || !artifact_ids.insert(artifact.id.as_str()) {
                    return Err(format!("Model '{}' has an invalid or duplicate artifact ID.", model.id));
                }
                if artifact.format != "gguf" || artifact.expected_size == 0 { return Err(format!("Artifact '{}' has an unsupported format or invalid size.", artifact.id)); }
                if artifact.expected_sha256.len() != 64 || !artifact.expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("Artifact '{}' has an invalid SHA-256 checksum.", artifact.id));
                }
                if artifact.source.source_type != "huggingFace" || !valid_repo_id(&artifact.source.repo_id) {
                    return Err(format!("Artifact '{}' has an invalid Hugging Face repository.", artifact.id));
                }
                if artifact.source.revision.len() != 40 || !artifact.source.revision.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("Artifact '{}' does not use a pinned repository revision.", artifact.id));
                }
                if !valid_repo_path(&artifact.source.path) || artifact.filename != artifact.source.path.rsplit('/').next().unwrap_or("") {
                    return Err(format!("Artifact '{}' has an invalid repository path or filename.", artifact.id));
                }
            }
        }
        if self.models.is_empty() { return Err("The bundled model catalogue is empty.".into()); }
        Ok(())
    }

    pub fn model_descriptor(&self, model_id: &str) -> Result<ModelDescriptor, String> {
        let model = self.models.iter().find(|m| m.id == model_id).ok_or("Model was not found in the default catalogue.")?;
        let artifact = model.artifacts.first().ok_or("Model has no downloadable artifact.")?;
        let architecture = ArchitectureInfo {
            model_type: Some(model.architecture.clone()),
            context_length: Some(u64::from(model.context_length)),
            block_count: model.resources.block_count,
            attention_heads: model.resources.attention_head_count,
            kv_heads: model.resources.kv_head_count,
            head_dim: model.resources.key_length,
            quantization: Some(artifact.quantization.clone()),
            ..Default::default()
        };
        Ok(ModelDescriptor {
            id: model.id.clone(),
            display_name: model.display_name.clone(),
            publisher: Some(artifact.source.repo_id.split('/').next().unwrap_or_default().to_string()),
            repository: Some(artifact.source.repo_id.clone()),
            revision: Some(artifact.source.revision.clone()),
            tasks: vec![ModelTask::TextGeneration],
            format: ModelFormat::Gguf,
            architecture,
            files: vec![ModelFile { path: artifact.source.path.clone(), size: Some(artifact.expected_size), role: FileRole::Weights, publisher_sha256: Some(artifact.expected_sha256.clone()), component: None }],
            total_size: artifact.expected_size,
            install_dir: String::new(),
            external: false,
            preferred_runtime: Some(RuntimeId::LlamaCpp),
            integrity: IntegrityStatus::PublisherVerified,
            compatibility: CompatibilityStatus::Experimental,
            input_modalities: vec![Modality::Text],
            trusted_custom_code_hash: None,
            installed_at: chrono::Utc::now(),
        })
    }

    pub fn install_plan(&self, model_id: &str, artifact_id: &str) -> Result<InstallPlan, String> {
        let model = self.models.iter().find(|m| m.id == model_id).ok_or("Model was not found in the default catalogue.")?;
        let artifact = model.artifacts.iter().find(|a| a.id == artifact_id).ok_or("Artifact does not belong to this catalogue model.")?;
        let mut descriptor = self.model_descriptor(model_id)?;
        descriptor.architecture.quantization = Some(artifact.quantization.clone());
        descriptor.repository = Some(artifact.source.repo_id.clone());
        descriptor.revision = Some(artifact.source.revision.clone());
        descriptor.files = vec![ModelFile { path: artifact.source.path.clone(), size: Some(artifact.expected_size), role: FileRole::Weights, publisher_sha256: Some(artifact.expected_sha256.clone()), component: None }];
        descriptor.total_size = artifact.expected_size;

        let variant = InstallVariant {
            key: artifact.id.clone(),
            label: artifact.quantization.clone(),
            format: ModelFormat::Gguf,
            quantization: Some(artifact.quantization.clone()),
            tasks: vec![ModelTask::TextGeneration],
            files: descriptor.files.clone(),
            download_bytes: artifact.expected_size,
            architecture: descriptor.architecture.clone(),
            input_modalities: vec![Modality::Text],
            warnings: vec![],
            blockers: vec![],
            requires_trust: false,
        };
        let analysis = RepoAnalysis {
            repo_id: artifact.source.repo_id.clone(),
            publisher: descriptor.publisher.clone(),
            requested_revision: Some(artifact.source.revision.clone()),
            commit_sha: Some(artifact.source.revision.clone()),
            gated: false,
            private: false,
            formats_present: vec![ModelFormat::Gguf],
            variants: vec![variant.clone()],
            notes: vec![],
            custom_code_files: vec![],
        };
        let mut plan = InstallPlan::new(&analysis, &variant, Some(RuntimeId::LlamaCpp)).ok_or("Catalogue repository revision is missing.")?;
        plan.model_id = model.id.clone();
        plan.display_name = format!("{} · {}", model.display_name, artifact.quantization);
        Ok(plan)
    }
}

fn valid_id(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'.'))
}
fn valid_repo_id(value: &str) -> bool {
    let mut parts = value.split('/');
    matches!((parts.next(), parts.next(), parts.next()), (Some(owner), Some(repo), None) if !owner.is_empty() && !repo.is_empty())
}
fn valid_repo_path(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('/') && !value.contains('\\')
        && value.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical() -> DefaultCatalog { DefaultCatalog::parse(include_str!("../catalog.json")).unwrap() }

    #[test]
    fn canonical_catalogue_has_all_models_and_variants() {
        let catalog = canonical();
        assert_eq!(catalog.schema_version, 1);
        assert_eq!(catalog.models.len(), 19);
        assert_eq!(catalog.models.iter().map(|m| m.artifacts.len()).sum::<usize>(), 70);
        assert!(catalog.models.iter().all(|m| m.artifacts.iter().all(|a| a.id.starts_with(&format!("{}:", m.id)))));
    }

    #[test]
    fn invalid_json_and_unpinned_artifacts_are_rejected() {
        assert!(DefaultCatalog::parse("{").is_err());
        let mut catalog = canonical();
        catalog.models[0].artifacts[0].source.revision = "main".into();
        assert!(catalog.validate().unwrap_err().contains("pinned repository revision"));
    }

    #[test]
    fn catalogue_install_plan_keeps_model_and_artifact_ids_distinct() {
        let catalog = canonical();
        let model = &catalog.models[3];
        let artifact = &model.artifacts[0];
        let plan = catalog.install_plan(&model.id, &artifact.id).unwrap();
        assert_eq!(plan.model_id, "qwen3-0.6b");
        assert_eq!(plan.variant.key, "qwen3-0.6b:Q4_K_M");
        assert_eq!(plan.commit_sha, artifact.source.revision);
        assert_eq!(plan.variant.files[0].path, artifact.source.path);
        assert_eq!(plan.variant.files[0].size, Some(artifact.expected_size));
        assert_eq!(plan.variant.files[0].publisher_sha256.as_deref(), Some(artifact.expected_sha256.as_str()));
    }
}
