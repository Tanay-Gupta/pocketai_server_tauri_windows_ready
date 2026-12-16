//! Every `ort`-version-specific call lives here (pinned to 2.0.0-rc.10).

use ndarray::{ArrayD, IxDyn};
use ort::execution_providers::CPUExecutionProvider;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::Tensor;
use pocketai_core::model::ExecutionBackend;
use pocketai_core::runtime::RuntimeError;
use std::path::Path;

pub fn version() -> String { "ONNX Runtime (ort 2.0.0-rc.10)".into() }
pub fn directml_compiled() -> bool { cfg!(feature = "directml") }
pub fn cuda_compiled() -> bool { cfg!(feature = "cuda") }

/// Whether the loaded ONNX Runtime library was *built with* the named
/// execution provider ("CUDAExecutionProvider", "DmlExecutionProvider", ...).
/// This is stronger than a feature flag (the downloaded binary decides) but
/// weaker than a successful session: the EP may still fail to load its own
/// DLLs (cuDNN, DirectML.dll) at registration time, which [`open`] reports.
pub fn provider_built(backend: ExecutionBackend) -> Result<bool, String> {
    #[allow(unused_imports)]
    use ort::execution_providers::ExecutionProvider;
    match backend {
        ExecutionBackend::Cpu => Ok(true),
        #[cfg(feature = "directml")]
        ExecutionBackend::DirectMl => ort::execution_providers::DirectMLExecutionProvider::default().is_available().map_err(|e| e.to_string()),
        #[cfg(feature = "cuda")]
        ExecutionBackend::Cuda => ort::execution_providers::CUDAExecutionProvider::default().is_available().map_err(|e| e.to_string()),
        _ => Ok(false),
    }
}

/// Name ONNX Runtime reports for the execution provider that ran a node.
fn provider_label(backend: ExecutionBackend) -> Option<&'static str> {
    match backend {
        ExecutionBackend::Cpu => Some("CPUExecutionProvider"),
        ExecutionBackend::Cuda => Some("CUDAExecutionProvider"),
        ExecutionBackend::DirectMl => Some("DmlExecutionProvider"),
        _ => None,
    }
}

// ----------------------------------------------------------- execution proof
//
// Registering a provider only proves its DLLs loaded. It does not prove a graph
// *executes* there: ONNX Runtime assigns each node to the first registered
// provider that supports it and silently leaves the rest on the CPU. So the
// proof builds a one-node graph, runs it with profiling on, checks the numeric
// result, and reads the profile to confirm the node's provider was the one
// requested.

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 { out.push(b); return; }
        out.push(b | 0x80);
    }
}
fn field_varint(tag: u32, v: u64, out: &mut Vec<u8>) { varint((tag as u64) << 3, out); varint(v, out); }
fn field_len(tag: u32, bytes: &[u8], out: &mut Vec<u8>) { varint(((tag as u64) << 3) | 2, out); varint(bytes.len() as u64, out); out.extend_from_slice(bytes); }

/// `Y = MatMul(A, B)` on float `[N, N]`, as an ONNX `ModelProto` (ir 8, opset 13).
fn proof_model(n: u64) -> Vec<u8> {
    let value_info = |name: &str| {
        let mut shape = vec![];
        for _ in 0..2 { let mut dim = vec![]; field_varint(1, n, &mut dim); field_len(1, &dim, &mut shape); }
        let mut tensor = vec![]; field_varint(1, 1, &mut tensor); field_len(2, &shape, &mut tensor); // elem_type = FLOAT
        let mut ty = vec![]; field_len(1, &tensor, &mut ty);
        let mut vi = vec![]; field_len(1, name.as_bytes(), &mut vi); field_len(2, &ty, &mut vi);
        vi
    };
    let mut node = vec![];
    for s in ["A", "B"] { field_len(1, s.as_bytes(), &mut node); }
    field_len(2, b"Y", &mut node); field_len(3, b"proof_matmul", &mut node); field_len(4, b"MatMul", &mut node);
    let mut graph = vec![];
    field_len(1, &node, &mut graph); field_len(2, b"proof", &mut graph);
    for name in ["A", "B"] { field_len(11, &value_info(name), &mut graph); }
    field_len(12, &value_info("Y"), &mut graph);
    let mut opset = vec![]; field_varint(2, 13, &mut opset);
    let mut model = vec![];
    field_varint(1, 8, &mut model); field_len(8, &opset, &mut model); field_len(7, &graph, &mut model);
    model
}

/// (nodes executed, nodes executed by `provider`) from an ONNX Runtime
/// profiling JSON document.
fn nodes_by_provider(profile_json: &str, provider: &str) -> Result<(usize, usize), String> {
    let v: serde_json::Value = serde_json::from_str(profile_json).map_err(|e| format!("unreadable ONNX Runtime profile: {e}"))?;
    let events = v.as_array().ok_or("ONNX Runtime profile is not an event array")?;
    let (mut total, mut on) = (0, 0);
    for e in events {
        if e.get("cat").and_then(|c| c.as_str()) != Some("Node") { continue; }
        let Some(p) = e.get("args").and_then(|a| a.get("provider")).and_then(|p| p.as_str()) else { continue };
        total += 1;
        if p == provider { on += 1; }
    }
    Ok((total, on))
}

/// Proves that `backend` registers **and executes** a graph, returning a
/// one-line description of the evidence. Never falls back: any registration
/// failure, wrong result, or node placed on another provider is an `Err`.
pub fn prove_execution(backend: ExecutionBackend) -> Result<String, String> {
    let label = provider_label(backend).ok_or("not supported by the ONNX adapter")?;
    let n = 4usize;
    let dir = std::env::temp_dir().join(format!("pocketai-ort-proof-{}-{}", std::process::id(), backend.label()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create a scratch directory: {e}"))?;
    let outcome = (|| -> Result<String, String> {
        let prefix = dir.join("profile");
        let b = configure(Session::builder().map_err(|e| e.to_string())?, backend).map_err(|e| e.to_string())?
            .with_profiling(&prefix).map_err(|e| e.to_string())?;
        let mut session = b.commit_from_memory(&proof_model(n as u64)).map_err(|e| format!("could not create a session on {}: {e}", backend.label()))?;
        // A = 0, 0.25, 0.5 …   B = 2·I   ⇒   Y = 2·A
        let a: Vec<f32> = (0..n * n).map(|i| i as f32 * 0.25).collect();
        let mut b2 = vec![0f32; n * n];
        for i in 0..n { b2[i * n + i] = 2.0; }
        let ta = Tensor::from_array((vec![n, n], a.clone().into_boxed_slice())).map_err(|e| e.to_string())?;
        let tb = Tensor::from_array((vec![n, n], b2.into_boxed_slice())).map_err(|e| e.to_string())?;
        let out = session.run(ort::inputs!["A" => ta, "B" => tb]).map_err(|e| format!("graph execution failed on {}: {e}", backend.label()))?;
        let (_, y) = out["Y"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let worst = y.iter().zip(&a).map(|(y, a)| (y - 2.0 * a).abs()).fold(0f32, f32::max);
        if y.len() != n * n || !worst.is_finite() || worst > 1e-3 { return Err(format!("{} returned a wrong result (max error {worst})", backend.label())); }
        drop(out);
        let path = session.end_profiling().map_err(|e| format!("could not read the ONNX Runtime profile: {e}"))?;
        let json = std::fs::read_to_string(&path).map_err(|e| format!("could not read the ONNX Runtime profile: {e}"))?;
        let (total, on) = nodes_by_provider(&json, label)?;
        if total == 0 { return Err("the ONNX Runtime profile recorded no executed nodes".into()); }
        if on == 0 { return Err(format!("{} was registered but the graph ran on a different provider (profile shows 0 of {total} nodes on {label})", backend.label())); }
        Ok(format!("MatMul graph executed on {label} ({on}/{total} nodes) and matched the expected result"))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    outcome
}

/// Registers `backend` on `b` (error on failure, never a silent CPU run).
fn configure(b: SessionBuilder, backend: ExecutionBackend) -> Result<SessionBuilder, RuntimeError> {
    match backend {
        ExecutionBackend::Cpu => b.with_execution_providers([CPUExecutionProvider::default().build().error_on_failure()]).map_err(err),
        #[cfg(feature = "directml")]
        ExecutionBackend::DirectMl => {
            // DirectML requires sequential execution and no memory pattern.
            b.with_memory_pattern(false).map_err(err)?
                .with_parallel_execution(false).map_err(err)?
                .with_execution_providers([ort::execution_providers::DirectMLExecutionProvider::default().build().error_on_failure()])
                .map_err(|e| RuntimeError::BackendUnavailable { requested: backend, reason: ep_error(backend, &e.to_string()) })
        }
        #[cfg(feature = "cuda")]
        ExecutionBackend::Cuda => b.with_execution_providers([ort::execution_providers::CUDAExecutionProvider::default().build().error_on_failure()])
            .map_err(|e| RuntimeError::BackendUnavailable { requested: backend, reason: ep_error(backend, &e.to_string()) }),
        other => Err(RuntimeError::BackendUnavailable { requested: other, reason: "not supported by the ONNX adapter".into() }),
    }
}

/// Turns a raw ORT provider-registration error into advice naming the likely
/// missing piece.
pub fn ep_error(backend: ExecutionBackend, raw: &str) -> String {
    let hint = match backend {
        ExecutionBackend::Cuda => "ONNX Runtime's CUDA provider needs onnxruntime_providers_cuda.dll plus CUDA 12 and cuDNN 9 DLLs (cudart64_12, cublas64_12, cublasLt64_12, cudnn64_9, and their dependencies) next to the app or on PATH, and an NVIDIA driver supporting CUDA 12",
        ExecutionBackend::DirectMl => "the DirectML provider needs DirectML.dll (Windows 10 1903+) and a DirectX 12 GPU",
        _ => "the execution provider could not be registered",
    };
    format!("{} execution provider failed to register: {raw}. {hint}.", backend.label())
}

fn err(e: impl std::fmt::Display) -> RuntimeError { RuntimeError::Failure(e.to_string()) }

pub struct OrtSession {
    inner: std::sync::Mutex<Session>,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
}

/// Creates a session on exactly `backend`. Provider registration failure is
/// an error (never a silent CPU run).
pub fn open(path: &Path, backend: ExecutionBackend, threads: Option<u32>) -> Result<OrtSession, RuntimeError> {
    let mut b = Session::builder().map_err(err)?.with_optimization_level(GraphOptimizationLevel::Level3).map_err(err)?;
    if let Some(t) = threads { b = b.with_intra_threads(t as usize).map_err(err)?; }
    let b = configure(b, backend)?;
    let s = b.commit_from_file(path).map_err(|e| RuntimeError::Failure(format!("ONNX Runtime could not load the model: {e}")))?;
    let input_names = s.inputs.iter().map(|i| i.name.clone()).collect();
    let output_names = s.outputs.iter().map(|o| o.name.clone()).collect();
    Ok(OrtSession { inner: std::sync::Mutex::new(s), input_names, output_names })
}

pub enum Input {
    I64 { name: String, shape: Vec<usize>, data: Vec<i64> },
    F32 { name: String, shape: Vec<usize>, data: Vec<f32> },
}

impl OrtSession {
    /// Runs the graph and returns the named f32 outputs (or the first output
    /// when `want` is empty).
    pub fn run(&self, inputs: Vec<Input>, want: &[&str]) -> Result<Vec<ArrayD<f32>>, RuntimeError> {
        let mut values: Vec<(String, ort::value::DynValue)> = vec![];
        for i in inputs {
            match i {
                Input::I64 { name, shape, data } => values.push((name, Tensor::from_array((shape, data.into_boxed_slice())).map_err(err)?.into_dyn())),
                Input::F32 { name, shape, data } => values.push((name, Tensor::from_array((shape, data.into_boxed_slice())).map_err(err)?.into_dyn())),
            }
        }
        let mut s = self.inner.lock().unwrap();
        let outputs = s.run(values).map_err(|e| RuntimeError::Failure(format!("inference failed: {e}")))?;
        let names: Vec<String> = if want.is_empty() { vec![self.output_names[0].clone()] } else { want.iter().map(|s| s.to_string()).collect() };
        let mut res = vec![];
        for n in names {
            let v = outputs.get(n.as_str()).ok_or_else(|| RuntimeError::Failure(format!("model has no output '{n}'")))?;
            let (shape, data) = v.try_extract_tensor::<f32>().map_err(err)?;
            let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
            res.push(ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec()).map_err(err)?);
        }
        Ok(res)
    }
}

#[cfg(all(test, feature = "cpu-dynamic"))]
#[test]
fn packaged_dynamic_runtime_executes_a_cpu_graph() {
    let dll = std::env::var_os("POCKETAI_ORT_DLL")
        .expect("build-cpu.ps1 must set POCKETAI_ORT_DLL for the packaged CPU runtime test");
    crate::initialize_dynamic_runtime(Path::new(&dll)).expect("initialize packaged ONNX Runtime");
    let proof = prove_execution(ExecutionBackend::Cpu).expect("execute the ONNX CPU proof graph");
    assert!(
        proof.contains("executed on CPUExecutionProvider"),
        "{proof}"
    );
}
