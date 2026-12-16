//! Windows integrations ported from `windows_system_integration.dart`:
//! HKCU Run key (same value name "PocketAI Server" and `--minimized` arg, so
//! an existing Flutter entry is updated in place), Windows Defender Firewall
//! rule "PocketAI Server (LAN API)" via one elevated `netsh` (single UAC
//! prompt), and secrets in Windows Credential Manager.

pub const STARTUP_APP_NAME: &str = "PocketAI Server";
pub const STARTUP_ARG: &str = "--minimized";
pub const FIREWALL_RULE: &str = "PocketAI Server (LAN API)";
const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const CRED_SERVICE: &str = "PocketAI Server (Windows)";

pub fn startup_command(exe: &std::path::Path) -> String { format!("\"{}\" {STARTUP_ARG}", exe.display()) }

#[cfg(windows)]
pub fn set_launch_at_startup(enabled: bool) -> anyhow::Result<()> {
    use winreg::enums::*;
    let key = winreg::RegKey::predef(HKEY_CURRENT_USER).open_subkey_with_flags(RUN_KEY, KEY_SET_VALUE | KEY_READ)?;
    if enabled { key.set_value(STARTUP_APP_NAME, &startup_command(&std::env::current_exe()?))?; } else { let _ = key.delete_value(STARTUP_APP_NAME); }
    Ok(())
}
#[cfg(windows)]
pub fn launch_at_startup_enabled() -> bool {
    use winreg::enums::*;
    winreg::RegKey::predef(HKEY_CURRENT_USER).open_subkey(RUN_KEY).ok()
        .and_then(|k| k.get_value::<String, _>(STARTUP_APP_NAME).ok())
        .zip(std::env::current_exe().ok())
        .map_or(false, |(v, exe)| v.eq_ignore_ascii_case(&startup_command(&exe)))
}
#[cfg(not(windows))]
pub fn set_launch_at_startup(_: bool) -> anyhow::Result<()> { anyhow::bail!("Windows only") }
#[cfg(not(windows))]
pub fn launch_at_startup_enabled() -> bool { false }

pub fn firewall_rule_present() -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("netsh").args(["advfirewall", "firewall", "show", "rule", &format!("name={FIREWALL_RULE}")])
            .creation_flags(0x0800_0000).output().map_or(false, |o| o.status.success())
    }
    #[cfg(not(windows))]
    { false }
}

/// Adds/removes the inbound TCP rule for `port` (private + domain profiles
/// only — never public networks). Runs one elevated cmd for one UAC prompt.
pub fn set_firewall_rule(enabled: bool, port: u16) -> anyhow::Result<bool> {
    #[cfg(windows)]
    {
        let name = format!("name=\"{FIREWALL_RULE}\"");
        let del = format!("netsh advfirewall firewall delete rule {name}");
        let add = format!("netsh advfirewall firewall add rule {name} dir=in action=allow protocol=TCP localport={port} profile=private,domain");
        let args = if enabled { format!("/c {del} & {add}") } else { format!("/c {del}") };
        let ps = format!("Start-Process -FilePath cmd.exe -ArgumentList '{}' -Verb RunAs -WindowStyle Hidden -Wait", args.replace('\'', "''"));
        use std::os::windows::process::CommandExt;
        std::process::Command::new("powershell.exe").args(["-NoProfile", "-NonInteractive", "-Command", &ps]).creation_flags(0x0800_0000).status()?;
        Ok(firewall_rule_present())
    }
    #[cfg(not(windows))]
    { let _ = (enabled, port); anyhow::bail!("Windows only") }
}

// ------------------------------------------------------------------ secrets

pub mod secrets {
    use super::CRED_SERVICE;
    #[allow(dead_code)] // used by the normal build; internal-testing stores these in its local test config instead
    pub const DEVICE_TOKEN: &str = "controller_device_token";
    #[allow(dead_code)]
    pub const CONTROLLER_API_KEY: &str = "controller_api_key";
    pub const LOCAL_ACCESS_KEY: &str = "local_api_access_key";
    pub const HF_TOKEN: &str = "huggingface_token";

    fn entry(k: &str) -> keyring::Result<keyring::Entry> { keyring::Entry::new(CRED_SERVICE, k) }
    pub fn get(k: &str) -> Option<String> { entry(k).ok()?.get_password().ok() }
    pub fn set(k: &str, v: &str) -> anyhow::Result<()> { entry(k)?.set_password(v)?; Ok(()) }
    pub fn delete(k: &str) { if let Ok(e) = entry(k) { let _ = e.delete_credential(); } }

    /// `pa-` + 40 url-safe chars.
    pub fn new_access_key() -> String {
        use rand::Rng;
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut r = rand::thread_rng();
        format!("pa-{}", (0..40).map(|_| A[r.gen_range(0..A.len())] as char).collect::<String>())
    }
}

/// Non-loopback IPv4 addresses for the LAN URL.
pub fn lan_addresses() -> Vec<String> {
    local_ip_address::list_afinet_netifas().unwrap_or_default().into_iter()
        .filter_map(|(_, ip)| match ip { std::net::IpAddr::V4(v4) if !v4.is_loopback() && !v4.is_link_local() => Some(v4.to_string()), _ => None })
        .collect()
}

#[cfg(test)]
mod credential_provisioning_tests {
    use super::*;

    /// `scripts/provision-device-token.ps1` hard-codes the Credential Manager
    /// target (`<user>.<service>`, the keyring 3.6.3 `windows-native` naming).
    /// If either side changes, a manually provisioned token silently stops
    /// working, so the script text is checked against the constants here.
    #[test]
    fn provisioning_script_matches_the_keyring_target_convention() {
        let script = include_str!("../../scripts/provision-device-token.ps1");
        assert!(script.contains(&format!("$service = '{CRED_SERVICE}'")), "service name drifted from platform.rs");
        assert!(script.contains("$target  = \"$Name.$service\""), "target is not '<user>.<service>'");
        for k in [secrets::DEVICE_TOKEN, secrets::CONTROLLER_API_KEY, secrets::LOCAL_ACCESS_KEY, secrets::HF_TOKEN] {
            assert!(script.contains(&format!("'{k}'")), "script does not offer credential '{k}'");
        }
    }

    #[test]
    fn provisioning_script_never_prints_or_logs_the_secret() {
        let script = include_str!("../../scripts/provision-device-token.ps1");
        for bad in ["Write-Host $secure", "Write-Output $secure", "ConvertFrom-SecureString", "PlainText", "cmdkey"] {
            // `cmdkey` may only appear in the explanatory comment, never in code.
            let in_code = script.lines().filter(|l| !l.trim_start().starts_with('#') && !l.trim_start().starts_with('.') && !l.starts_with("  "))
                .any(|l| l.contains(bad));
            assert!(!in_code, "script handles the secret unsafely via `{bad}`");
        }
    }

    #[test]
    fn full_provisioning_uses_backend_contract_and_separate_credential_names() {
        let script = include_str!("../../scripts/provision-device.ps1");
        assert!(script.contains("$deviceTarget = \"$deviceCredential.$service\""));
        assert!(script.contains("$apiTarget = \"$apiCredential.$service\""));
        assert!(script.contains("'/admin/devices'"));
        assert!(script.contains("@{ name = $DeviceName; model_id = $ModelId }"));
        assert!(script.contains("'/admin/keys'"));
        assert!(script.contains("@{ device_id = $device.device_id; label = $KeyLabel }"));
        assert!(script.contains("'/admin/devices'"));
        assert!(script.contains("Read-Host -Prompt $Prompt -AsSecureString"));
        assert!(script.contains("Persist = 3"), "credential persistence must match keyring's CRED_PERSIST_ENTERPRISE");
        assert!(script.contains("-ImportExisting"));
        assert!(script.contains("-RotateApiKey"));
        assert!(script.contains("$ValidateExisting"));
        assert!(!script.contains("ADMIN_SECRET ="));
        assert!(!script.contains("pn_dev_abcdefghijklmnopqrstuvwxyz"));
        assert!(!script.contains("pn_sk_abcdefghijklmnopqrstuvwxyz"));
    }
}
