//! Backend selection policy shared by the Tauri shell and every adapter.
//!
//! * **Explicit** choice (CPU / CUDA / Vulkan / DirectML): honoured exactly. If
//!   the runtime cannot use it, [`check_explicit`] returns the concrete reason;
//!   the caller fails unless the user enabled CPU fallback — and then reports
//!   the fallback.
//! * **Automatic**: [`resolve_auto`] picks the best backend the runtime
//!   *reports as usable* and returns the reason, which ends up in
//!   `LoadReport::notes`. Auto landing on CPU is not an error and not a
//!   "fallback"; it is stated as a plain fact with the reasons GPUs were skipped.

use crate::model::{ExecutionBackend, RuntimeCapabilities};

/// Preference order for Automatic. CUDA beats Vulkan on NVIDIA hardware for
/// llama.cpp; DirectML is only ever offered by the ONNX adapter.
pub const AUTO_PREFERENCE: &[ExecutionBackend] = &[ExecutionBackend::Cuda, ExecutionBackend::Vulkan, ExecutionBackend::DirectMl, ExecutionBackend::Cpu];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoChoice {
    pub backend: ExecutionBackend,
    pub reason: String,
}

pub fn resolve_auto(caps: &RuntimeCapabilities) -> AutoChoice {
    for b in AUTO_PREFERENCE {
        if *b == ExecutionBackend::Cpu || !caps.supported_backends.contains(b) { continue; }
        let skipped: Vec<String> = AUTO_PREFERENCE.iter().take_while(|x| *x != b).filter(|x| **x != ExecutionBackend::Cpu)
            .filter_map(|x| caps.backend_issue(*x).map(|r| format!("{}: {r}", x.label()))).collect();
        let mut reason = format!("Automatic: {} is available for this runtime.", b.label());
        if !skipped.is_empty() { reason.push_str(&format!(" Not used — {}", skipped.join("; "))); }
        return AutoChoice { backend: *b, reason };
    }
    let why: Vec<String> = caps.unavailable_backends.iter().filter(|i| i.backend != ExecutionBackend::Cpu).map(|i| format!("{}: {}", i.backend.label(), i.reason)).collect();
    let reason = if why.is_empty() { "Automatic: no GPU backend is available for this runtime; using the CPU.".to_string() } else { format!("Automatic: no GPU backend is usable for this runtime; using the CPU. {}", why.join("; ")) };
    AutoChoice { backend: ExecutionBackend::Cpu, reason }
}

/// `Ok` when `backend` can be used by this runtime; otherwise the user-facing
/// reason, naming the runtime so the message makes sense on its own.
pub fn check_explicit(caps: &RuntimeCapabilities, backend: ExecutionBackend) -> Result<(), String> {
    if caps.supported_backends.contains(&backend) { return Ok(()); }
    let who = caps.runtime.label();
    Err(match caps.backend_issue(backend) {
        Some(r) => format!("{} is not available for {who}: {r}", backend.label()),
        None => format!("{} is not supported by {who} in this build.", backend.label()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BackendIssue, RuntimeId};

    fn caps(supported: &[ExecutionBackend], issues: &[(ExecutionBackend, &str)]) -> RuntimeCapabilities {
        let mut c = RuntimeCapabilities::unavailable(RuntimeId::LlamaCpp, "x");
        c.available = true; c.unavailable_reason = None;
        c.supported_backends = supported.to_vec();
        c.unavailable_backends = issues.iter().map(|(b, r)| BackendIssue { backend: *b, reason: r.to_string() }).collect();
        c
    }

    #[test]
    fn auto_prefers_cuda_then_vulkan() {
        use ExecutionBackend::*;
        assert_eq!(resolve_auto(&caps(&[Cpu, Vulkan, Cuda], &[])).backend, Cuda);
        let c = resolve_auto(&caps(&[Cpu, Vulkan], &[(Cuda, "cudart64_12.dll not found")]));
        assert_eq!(c.backend, Vulkan);
        assert!(c.reason.contains("cudart64_12.dll"), "{}", c.reason);
    }

    #[test]
    fn auto_on_cpu_only_machine_is_cpu_with_reasons() {
        use ExecutionBackend::*;
        let c = resolve_auto(&caps(&[Cpu], &[(Vulkan, "no Vulkan driver"), (Cuda, "not compiled into this build")]));
        assert_eq!(c.backend, Cpu);
        assert!(c.reason.contains("no Vulkan driver") && c.reason.contains("not compiled"));
    }

    #[test]
    fn explicit_unavailable_names_runtime_and_reason() {
        use ExecutionBackend::*;
        let c = caps(&[Cpu], &[(Cuda, "NVIDIA driver is not installed")]);
        let e = check_explicit(&c, Cuda).unwrap_err();
        assert!(e.contains("CUDA") && e.contains("llama.cpp") && e.contains("NVIDIA driver"), "{e}");
        assert!(check_explicit(&c, Cpu).is_ok());
        assert!(check_explicit(&c, DirectMl).unwrap_err().contains("not supported"));
    }
}
