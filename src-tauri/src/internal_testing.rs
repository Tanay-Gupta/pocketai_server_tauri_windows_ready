//! Private internal-testing device setup. This module persists only the
//! one-time device and developer credentials returned by the unchanged
//! gateway. It is deliberately excluded from normal release behavior.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[cfg(feature = "internal-testing")]
const BACKEND: &str = "https://api.pocketaiserver.app";
#[cfg(feature = "internal-testing")]
const DEVICE_NAME: &str = "PocketAI Windows";
#[cfg(feature = "internal-testing")]
const API_KEY_LABEL: &str = "Pocket AI Windows";
#[cfg(feature = "internal-testing")]
const DEFAULT_MODEL_ID: &str = "qwen3-0.6b";
const CONFIG_FILE: &str = "internal-testing-device.json";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct TestingDeviceConfig {
    pub device_id: Option<String>,
    pub device_token: Option<String>,
    pub key_id: Option<String>,
    pub developer_api_key: Option<String>,
    pub registration_pending: bool,
    pub registration_name: String,
    pub registration_model_id: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceSetupStatus {
    pub device_configured: bool,
    pub developer_api_key_available: bool,
    pub internal_testing_provisioning: bool,
    pub device_id: Option<String>,
    pub provisioning_pending: bool,
    pub setup_error: Option<String>,
}

#[derive(Debug, Deserialize)]
#[cfg(feature = "internal-testing")]
struct DeviceRecord {
    name: String,
    model_id: String,
    revoked: bool,
}

#[derive(Debug, Deserialize)]
#[cfg(feature = "internal-testing")]
struct KeyRecord {
    key_id: String,
    device_id: String,
    label: String,
    revoked: bool,
}

#[derive(Debug, Deserialize)]
#[cfg(feature = "internal-testing")]
struct RegisteredDevice {
    device_id: String,
    device_token: String,
}

#[derive(Debug, Deserialize)]
#[cfg(feature = "internal-testing")]
struct IssuedKey {
    key_id: String,
    api_key: String,
}

fn config_path(data_dir: &Path) -> PathBuf { data_dir.join(CONFIG_FILE) }

pub fn load(data_dir: &Path) -> Result<Option<TestingDeviceConfig>, String> {
    let path = config_path(data_dir);
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text).map(Some).map_err(|_| "The internal-testing device configuration is unreadable. Use the administrator re-provision option.".to_string()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err("The internal-testing device configuration could not be read.".into()),
    }
}

fn save(data_dir: &Path, config: &TestingDeviceConfig) -> Result<(), String> {
    std::fs::create_dir_all(data_dir).map_err(|_| "The application data folder could not be created.".to_string())?;
    let bytes = serde_json::to_vec(config).map_err(|_| "The internal-testing configuration could not be serialized.".to_string())?;
    std::fs::write(config_path(data_dir), bytes).map_err(|_| "The internal-testing credentials could not be saved to the application data folder.".to_string())
}

pub fn status(data_dir: &Path) -> Result<DeviceSetupStatus, String> {
    let (config, setup_error) = match load(data_dir) {
        Ok(config) => (config.unwrap_or_default(), None),
        Err(error) => (TestingDeviceConfig { registration_pending: true, ..Default::default() }, Some(error)),
    };
    Ok(DeviceSetupStatus {
        device_configured: config.device_id.is_some() && config.device_token.as_deref().is_some_and(|token| token.starts_with("pn_dev_")),
        developer_api_key_available: config.developer_api_key.as_deref().is_some_and(|key| key.starts_with("pn_sk_")),
        internal_testing_provisioning: true,
        device_id: config.device_id,
        provisioning_pending: config.registration_pending,
        setup_error,
    })
}

#[cfg(feature = "internal-testing")]
pub fn device_token(data_dir: &Path) -> Result<Option<String>, String> { Ok(load(data_dir)?.and_then(|config| config.device_token)) }

#[cfg(feature = "internal-testing")]
pub fn developer_api_key(data_dir: &Path) -> Result<Option<String>, String> { Ok(load(data_dir)?.and_then(|config| config.developer_api_key)) }

#[cfg(feature = "internal-testing")]
pub async fn provision<F>(data_dir: &Path, host: &pocketai_core::host::ModelHost, mut progress: F) -> Result<DeviceSetupStatus, String>
where F: FnMut(&'static str) {
    use crate::testing_secrets::TEST_ADMIN_SECRET;
    use reqwest::Client;
    use std::time::Duration;

    fn auth(builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder { builder.header("X-Admin-Key", TEST_ADMIN_SECRET) }
    fn backend_error(status: reqwest::StatusCode, action: &str) -> String {
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            "The gateway rejected the internal-testing Admin Secret. Rebuild with the current owner-provided value.".into()
        } else { format!("The gateway returned HTTP {status} while {action}.") }
    }

    let client = Client::builder().timeout(Duration::from_secs(25)).build().map_err(|_| "The gateway HTTP client could not be initialized.".to_string())?;
    let mut config = load(data_dir)?.unwrap_or_default();

    if config.device_id.is_none() || config.device_token.is_none() {
        if config.registration_pending { progress("Checking whether the previous device registration completed..."); }
        else { progress("Checking for an existing device registration..."); }
        let response = auth(client.get(format!("{BACKEND}/admin/devices"))).send().await
            .map_err(|_| "Could not check the gateway for an existing registration. Retry later; no new device was created.".to_string())?;
        if !response.status().is_success() { return Err(backend_error(response.status(), "checking devices")); }
        let records: Vec<DeviceRecord> = response.json().await.map_err(|_| "The gateway returned an invalid device list.".to_string())?;
        let expected_model = if config.registration_model_id.is_empty() { host.active_id().await.unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()) } else { config.registration_model_id.clone() };
        let possible_duplicate = records.iter().any(|device| !device.revoked && device.name == DEVICE_NAME && device.model_id == expected_model);
        if possible_duplicate {
            return Err("A device with this name and model is already registered, or a previous registration may have succeeded. The backend shows its device token only once. Ask an administrator to revoke the old record before retrying to avoid duplicates.".into());
        }
        config.registration_pending = false;

        config.registration_name = DEVICE_NAME.into();
        config.registration_model_id = expected_model.clone();
        config.registration_pending = true;
        save(data_dir, &config)?;
        progress("Registering device...");

        #[derive(Serialize)]
        struct RegisterBody<'a> { name: &'a str, model_id: &'a str }
        let response = auth(client.post(format!("{BACKEND}/admin/devices")))
            .json(&RegisterBody { name: DEVICE_NAME, model_id: &expected_model })
            .send().await
            .map_err(|_| "Device registration did not return a response. Setup will check gateway state before any retry.".to_string())?;
        if !response.status().is_success() { return Err(backend_error(response.status(), "registering the device")); }
        let registered: RegisteredDevice = response.json().await.map_err(|_| "The gateway created a device but returned an invalid one-time credential response. Contact an administrator before retrying.".to_string())?;
        if !registered.device_token.starts_with("pn_dev_") {
            return Err("The gateway response did not contain a valid device credential.".into());
        }
        config.device_id = Some(registered.device_id);
        config.device_token = Some(registered.device_token);
        config.registration_pending = false;
        progress("Saving device configuration...");
        save(data_dir, &config).map_err(|_| "The device was registered, but its one-time credential could not be saved. Do not retry registration; contact an administrator to revoke and re-provision it.".to_string())?;
    }

    if config.developer_api_key.as_deref().is_none_or(|key| !key.starts_with("pn_sk_")) {
        progress("Creating API key...");
        let device_id = config.device_id.as_deref().ok_or("The saved device ID is missing.")?;
        let response = auth(client.get(format!("{BACKEND}/admin/keys"))).send().await
            .map_err(|_| "Could not check existing API keys. Retry later; no key will be created until the check succeeds.".to_string())?;
        if !response.status().is_success() { return Err(backend_error(response.status(), "checking API keys")); }
        let keys: Vec<KeyRecord> = response.json().await.map_err(|_| "The gateway returned an invalid API-key list.".to_string())?;
        let matching: Vec<&KeyRecord> = keys.iter().filter(|key| key.device_id == device_id && key.label == API_KEY_LABEL && !key.revoked).collect();
        if matching.len() > 1 { return Err("More than one active internal-testing API key exists for this device. Ask an administrator to resolve the duplicate keys before setup.".into()); }

        let issued = if let Some(existing) = matching.first() {
            let response = auth(client.post(format!("{BACKEND}/admin/keys/{}/rotate", existing.key_id))).send().await
                .map_err(|_| "Key rotation did not return a response. Retry later; the existing key will be checked before another operation.".to_string())?;
            if !response.status().is_success() { return Err(backend_error(response.status(), "recovering the one-time API key")); }
            response.json::<IssuedKey>().await.map_err(|_| "The gateway returned an invalid rotated API-key response.".to_string())?
        } else {
            #[derive(Serialize)]
            struct IssueBody<'a> { device_id: &'a str, label: &'a str }
            let response = auth(client.post(format!("{BACKEND}/admin/keys")))
                .json(&IssueBody { device_id, label: API_KEY_LABEL })
                .send().await
                .map_err(|_| "API-key creation did not return a response. Retry later; setup will check backend state before creating another key.".to_string())?;
            if !response.status().is_success() { return Err(backend_error(response.status(), "creating the API key")); }
            response.json::<IssuedKey>().await.map_err(|_| "The gateway returned an invalid one-time API-key response. Retry setup to recover through the admin rotation route.".to_string())?
        };
        if !issued.api_key.starts_with("pn_sk_") { return Err("The gateway response did not contain a valid developer API key.".into()); }
        config.key_id = Some(issued.key_id);
        config.developer_api_key = Some(issued.api_key);
        progress("Saving device configuration...");
        save(data_dir, &config)?;
    }

    progress("Device setup complete.");
    status(data_dir)
}

pub fn clear(data_dir: &Path) -> Result<(), String> {
    let path = config_path(data_dir);
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err("The internal-testing configuration could not be cleared.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_credentials_are_separate_and_status_never_returns_them() {
        let dir = std::env::temp_dir().join(format!("pocketai-test-config-{}", uuid::Uuid::new_v4()));
        let config = TestingDeviceConfig {
            device_id: Some("device-id".into()), device_token: Some("pn_dev_test-token".into()),
            key_id: Some("key-id".into()), developer_api_key: Some("pn_sk_test-key".into()),
            ..Default::default()
        };
        save(&dir, &config).unwrap();
        let loaded = load(&dir).unwrap().unwrap();
        assert_eq!(loaded.device_token.as_deref(), Some("pn_dev_test-token"));
        assert_eq!(loaded.developer_api_key.as_deref(), Some("pn_sk_test-key"));
        let status = serde_json::to_value(status(&dir).unwrap()).unwrap();
        assert_eq!(status["deviceConfigured"], true);
        assert_eq!(status["developerApiKeyAvailable"], true);
        assert!(status.get("deviceToken").is_none());
        assert!(status.get("developerApiKey").is_none());
        clear(&dir).unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }
}
