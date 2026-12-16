//! Which directories the application is willing to load NVIDIA runtime DLLs
//! from, besides its own directory and System32.
//!
//! This is the single source of truth for the rule set. It is deliberately a
//! pure function of its inputs (environment values + the file system) so it is
//! unit-tested on every platform; `src-tauri/src/hardware.rs` feeds it the real
//! environment and registers the result with `AddDllDirectory`, and
//! `scripts/diagnose.ps1` implements the identical rules (keep them in sync —
//! docs/CUDA_BUILD.md "DLL search rules").
//!
//! Rules
//! -----
//! * `CUDA_PATH`, `CUDA_PATH_V12*`  → `<root>\bin`, `<root>\bin\x64`
//! * `CUDNN_PATH`                   → `<root>\bin`, `<root>\bin\12*`
//! * `%ProgramFiles%\NVIDIA\CUDNN\<version>` (the official cuDNN 9 installer
//!   layout) is treated exactly like a `CUDNN_PATH` root, for every version.
//! * Every root must be an absolute, local path without `..` components.
//!   UNC / network paths are refused. Only the sub-directories listed above are
//!   ever added; the root itself, the current directory and `%PATH%` never are.
//! * A directory is added only if it exists. Duplicates are removed
//!   (case-insensitively on Windows, where paths are case-insensitive).

use crate::hardware::CudaInfo;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub const CUDNN_MAIN_DLL: &str = "cudnn64_9.dll";

/// Inputs, so tests never touch the real process environment.
#[derive(Debug, Clone)]
pub struct CudaDirInputs {
    /// `(variable name, value)` for `CUDA_PATH` / `CUDA_PATH_V12*`. Case of the
    /// name is irrelevant.
    pub cuda_paths: Vec<(String, OsString)>,
    pub cudnn_path: Option<OsString>,
    pub program_files: Option<OsString>,
    /// Windows path comparison rules (case-insensitive, `/` == `\`).
    pub case_insensitive: bool,
}

impl Default for CudaDirInputs {
    fn default() -> Self {
        Self {
            cuda_paths: Vec::new(),
            cudnn_path: None,
            program_files: None,
            case_insensitive: cfg!(windows),
        }
    }
}

impl CudaDirInputs {
    /// Reads the real process environment.
    pub fn from_env() -> Self {
        let cuda_paths = std::env::vars_os()
            .filter_map(|(k, v)| {
                let k = k.to_string_lossy().to_ascii_uppercase();
                (k == "CUDA_PATH" || k.starts_with("CUDA_PATH_V12")).then_some((k, v))
            })
            .collect();
        Self {
            cuda_paths,
            cudnn_path: std::env::var_os("CUDNN_PATH"),
            program_files: std::env::var_os("ProgramFiles"),
            case_insensitive: cfg!(windows),
        }
    }
}

/// What `CUDNN_PATH` looked like. Reported even when cuDNN was found through
/// another route so the user can tell why their variable is being ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudnnEnv {
    NotSet,
    /// Set but unusable: empty, relative, UNC, contains `..`, missing, not a directory.
    Invalid(String),
    /// A valid directory without the `bin` sub-directory.
    MissingBin(PathBuf),
    /// Valid root with at least a `bin` directory.
    Ok(PathBuf),
}

#[derive(Debug, Clone)]
pub struct CudaDirPlan {
    /// Existing, deduplicated directories, in priority order.
    pub dirs: Vec<PathBuf>,
    /// The subset of `dirs` that belongs to a cuDNN installation.
    pub cudnn_dirs: Vec<PathBuf>,
    pub cudnn_env: CudnnEnv,
    /// Problems with `CUDA_PATH*` values (invalid roots), for diagnostics.
    pub notes: Vec<String>,
}

fn looks_like_unc(p: &Path) -> bool {
    let s = p.to_string_lossy();
    s.starts_with("\\\\") || s.starts_with("//")
}

/// `Err(reason)` unless `root` is an acceptable absolute local directory.
fn check_root(root: &Path) -> Result<(), String> {
    if root.as_os_str().is_empty() { return Err("it is empty".into()); }
    if looks_like_unc(root) { return Err("network (UNC) paths are not trusted for DLL loading".into()); }
    if !root.is_absolute() { return Err("it is not an absolute path (use a full path such as C:\\Program Files\\NVIDIA\\CUDNN\\v9.x)".into()); }
    if root.components().any(|c| matches!(c, std::path::Component::ParentDir)) { return Err("it contains '..' components".into()); }
    if !root.exists() { return Err("the directory does not exist".into()); }
    if !root.is_dir() { return Err("it is not a directory".into()); }
    Ok(())
}

/// Comparison key: Windows paths ignore case and treat `/` as `\`.
fn key(p: &Path, case_insensitive: bool) -> String {
    let s = p.to_string_lossy();
    if !case_insensitive { return s.trim_end_matches(['/']).to_string(); }
    let mut key = s.replace('/', "\\").to_lowercase();

    // Keep a drive root rooted: `C:\\` and drive-relative `C:` are different
    // Windows paths. UNC share roots also retain a canonical trailing slash,
    // so trimming separators never turns one into a server-only path.
    let drive_path = key.len() >= 2
        && key.as_bytes()[0].is_ascii_alphabetic()
        && key.as_bytes()[1] == b':';
    if drive_path && key[2..].chars().all(|ch| ch == '\\') && key.len() > 2 {
        return format!("{}\\", &key[..2]);
    }

    if key.starts_with("\\\\") {
        let components: Vec<_> = key[2..].split('\\').filter(|part| !part.is_empty()).collect();
        if components.len() <= 2 {
            while key.ends_with('\\') { key.pop(); }
            if !key.ends_with('\\') { key.push('\\'); }
            return key;
        }
    }

    key.trim_end_matches('\\').to_string()
}

/// `<root>\bin\12*` sub-directories, sorted so the result is deterministic.
fn bin_12_subdirs(bin: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(bin)
        .map(|rd| rd.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("12") && e.path().is_dir()).map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// `bin` and `bin\12*` of a cuDNN root, existing directories only.
fn cudnn_dirs_of(root: &Path) -> Vec<PathBuf> {
    let bin = root.join("bin");
    if !bin.is_dir() { return vec![]; }
    let mut v = vec![bin.clone()];
    v.extend(bin_12_subdirs(&bin));
    v
}

pub fn plan(inp: &CudaDirInputs) -> CudaDirPlan {
    let mut all: Vec<PathBuf> = Vec::new();
    let mut cudnn_dirs: Vec<PathBuf> = Vec::new();
    let mut notes = Vec::new();

    // CUDA toolkit roots.
    let mut cuda = inp.cuda_paths.clone();
    cuda.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, val) in &cuda {
        let root = PathBuf::from(val);
        match check_root(&root) {
            Ok(()) => for sub in [root.join("bin"), root.join("bin").join("x64")] { if sub.is_dir() { all.push(sub); } },
            Err(why) => notes.push(format!("{name} ignored: {why} ({})", root.display())),
        }
    }

    // CUDNN_PATH.
    let cudnn_env = match &inp.cudnn_path {
        None => CudnnEnv::NotSet,
        Some(v) => {
            let root = PathBuf::from(v);
            match check_root(&root) {
                Err(why) => CudnnEnv::Invalid(format!("CUDNN_PATH ignored: {why} ({})", root.display())),
                Ok(()) => {
                    let d = cudnn_dirs_of(&root);
                    if d.is_empty() { CudnnEnv::MissingBin(root) } else { cudnn_dirs.extend(d); CudnnEnv::Ok(root) }
                }
            }
        }
    };

    // Official installer layout: %ProgramFiles%\NVIDIA\CUDNN\<version>\bin[\12.y]
    if let Some(pf) = &inp.program_files {
        let base = PathBuf::from(pf).join("NVIDIA").join("CUDNN");
        if check_root(Path::new(pf)).is_ok() {
            if let Ok(rd) = std::fs::read_dir(&base) {
                let mut versions: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
                versions.sort();
                for v in versions { cudnn_dirs.extend(cudnn_dirs_of(&v)); }
            }
        }
    }
    all.extend(cudnn_dirs.iter().cloned());

    let mut seen = std::collections::HashSet::new();
    let mut keep = |p: PathBuf| -> Option<PathBuf> { seen.insert(key(&p, inp.case_insensitive)).then_some(p) };
    let dirs: Vec<PathBuf> = all.into_iter().filter_map(&mut keep).collect();
    let mut seen2 = std::collections::HashSet::new();
    let cudnn_dirs: Vec<PathBuf> = cudnn_dirs.into_iter().filter(|p| seen2.insert(key(p, inp.case_insensitive))).collect();
    CudaDirPlan { dirs, cudnn_dirs, cudnn_env, notes }
}

/// Outcome for the cuDNN requirement, built from what actually happened when
/// `cudnn64_9.dll` was loaded — never from a file name alone.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CudnnStatus {
    /// `cudnn64_9.dll` loaded through the secure search (its direct
    /// dependencies resolved too).
    pub usable: bool,
    pub message: String,
}

/// Explains the state of cuDNN 9 from the plan and the probe results.
pub fn diagnose_cudnn(plan: &CudaDirPlan, cuda: &CudaInfo) -> CudnnStatus {
    let env_note = match &plan.cudnn_env {
        CudnnEnv::NotSet => "CUDNN_PATH is not set".to_string(),
        CudnnEnv::Invalid(why) => why.clone(),
        CudnnEnv::MissingBin(root) => format!("CUDNN_PATH ({}) has no 'bin' directory; set it to the cuDNN root such as C:\\Program Files\\NVIDIA\\CUDNN\\v9.x", root.display()),
        CudnnEnv::Ok(root) => format!("CUDNN_PATH = {}", root.display()),
    };
    let probe = cuda.dll_probes.iter().find(|p| p.name.eq_ignore_ascii_case(CUDNN_MAIN_DLL));
    let on_disk = plan.cudnn_dirs.iter().find(|d| d.join(CUDNN_MAIN_DLL).is_file());

    if cuda.has_dll(CUDNN_MAIN_DLL) {
        let from = probe.and_then(|p| p.resolved_path.clone()).unwrap_or_else(|| "(path unknown)".into());
        let missing_sub: Vec<&str> = crate::hardware::dll_requirements::ORT_CUDNN_SUBLIBS.iter()
            .map(|r| r.any_of[0]).filter(|n| !cuda.has_dll(n)).collect();
        let mut m = format!("cuDNN loaded from {from}.");
        if !missing_sub.is_empty() { m.push_str(&format!(" Not found: {} — they are loaded on first use and may still fail.", missing_sub.join(", "))); }
        if matches!(plan.cudnn_env, CudnnEnv::Invalid(_) | CudnnEnv::MissingBin(_)) { m.push_str(&format!(" Note: {env_note}.")); }
        return CudnnStatus { usable: true, message: m };
    }

    let code = probe.and_then(|p| p.win32_error);
    let message = match (code, on_disk) {
        (Some(193), Some(d)) => format!("{CUDNN_MAIN_DLL} found in {} but is not a valid 64-bit image (wrong architecture or corrupt file). Reinstall the 64-bit cuDNN 9 for CUDA 12.", d.display()),
        (Some(193), None) => format!("{CUDNN_MAIN_DLL} was rejected by the loader as a wrong-architecture or corrupt file. Reinstall the 64-bit cuDNN 9 for CUDA 12."),
        (Some(126), Some(d)) => format!("{CUDNN_MAIN_DLL} found in {} but cannot be loaded: one of its dependencies is missing (CUDA 12 runtime DLLs such as cublas64_12.dll / cudart64_12.dll, or the MSVC runtime). Install the CUDA 12 Toolkit and make sure CUDA_PATH points to it.", d.display()),
        (Some(127), Some(d)) => format!("{CUDNN_MAIN_DLL} found in {} but a required function is missing (version mismatch with the CUDA runtime).", d.display()),
        (Some(c), Some(d)) => format!("{CUDNN_MAIN_DLL} found in {} but failed to load ({}).", d.display(), crate::hardware::DllProbe::explain_win32(c)),
        (_, Some(d)) => format!("{CUDNN_MAIN_DLL} exists in {} but was not loaded by the secure search (restart the application if CUDNN_PATH was set after it started).", d.display()),
        (_, None) => match &plan.cudnn_env {
            CudnnEnv::NotSet => format!("{CUDNN_MAIN_DLL} not found and CUDNN_PATH is not set. Install cuDNN 9 for CUDA 12 (default location C:\\Program Files\\NVIDIA\\CUDNN\\v9.x) or set CUDNN_PATH to its root, then restart PocketAI Server."),
            CudnnEnv::Invalid(why) => format!("{CUDNN_MAIN_DLL} not found. {why}."),
            CudnnEnv::MissingBin(_) => format!("{CUDNN_MAIN_DLL} not found. {env_note}."),
            CudnnEnv::Ok(root) => format!("{CUDNN_MAIN_DLL} not found in {0}\\bin or {0}\\bin\\12.x. Install the cuDNN 9 build for CUDA 12 (not 11/13) there.", root.display()),
        },
    };
    CudnnStatus { usable: false, message }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::DllProbe;
    use std::fs;

    fn touch(p: &Path) { fs::create_dir_all(p.parent().unwrap()).unwrap(); fs::write(p, b"MZ").unwrap(); }
    fn inp(cudnn: Option<&Path>) -> CudaDirInputs { CudaDirInputs { cudnn_path: cudnn.map(|p| p.as_os_str().to_owned()), ..Default::default() } }

    #[test]
    fn missing_cudnn_path_is_reported_and_adds_nothing() {
        let p = plan(&inp(None));
        assert_eq!(p.cudnn_env, CudnnEnv::NotSet);
        assert!(p.dirs.is_empty());
    }

    #[test]
    fn valid_cudnn_path_adds_bin() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("CUDNN").join("v9.5");
        fs::create_dir_all(root.join("bin")).unwrap();
        let p = plan(&inp(Some(&root)));
        assert_eq!(p.cudnn_env, CudnnEnv::Ok(root.clone()));
        assert_eq!(p.dirs, vec![root.join("bin")]);
    }

    #[test]
    fn nonexistent_path_is_invalid() {
        let t = tempfile::tempdir().unwrap();
        let p = plan(&inp(Some(&t.path().join("nope"))));
        assert!(matches!(&p.cudnn_env, CudnnEnv::Invalid(w) if w.contains("does not exist")), "{:?}", p.cudnn_env);
        assert!(p.dirs.is_empty());
    }

    #[test]
    fn file_instead_of_directory_is_invalid() {
        let t = tempfile::tempdir().unwrap();
        let f = t.path().join("file.txt"); fs::write(&f, b"x").unwrap();
        assert!(matches!(plan(&inp(Some(&f))).cudnn_env, CudnnEnv::Invalid(w) if w.contains("not a directory")));
    }

    #[test]
    fn relative_path_is_rejected_even_if_it_exists() {
        let t = tempfile::tempdir().unwrap();
        fs::create_dir_all(t.path().join("rel").join("bin")).unwrap();
        let cwd = std::env::current_dir().unwrap();
        let rel = pathdiff(&t.path().join("rel"), &cwd).unwrap_or_else(|| PathBuf::from("rel"));
        assert!(!rel.is_absolute());
        let p = plan(&inp(Some(&rel)));
        assert!(matches!(&p.cudnn_env, CudnnEnv::Invalid(w) if w.contains("not an absolute")), "{:?}", p.cudnn_env);
        assert!(p.dirs.is_empty());
        // The literal case from the docs.
        assert!(matches!(plan(&inp(Some(Path::new("cudnn\\v9")))).cudnn_env, CudnnEnv::Invalid(w) if w.contains("not an absolute")));
        assert!(matches!(plan(&inp(Some(Path::new("")))).cudnn_env, CudnnEnv::Invalid(w) if w.contains("empty")));
    }
    /// Minimal relative-path helper (no extra dependency).
    fn pathdiff(target: &Path, base: &Path) -> Option<PathBuf> {
        let t: Vec<_> = target.components().collect();
        let b: Vec<_> = base.components().collect();
        let common = t.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let mut out = PathBuf::new();
        for _ in common..b.len() { out.push(".."); }
        for c in &t[common..] { out.push(c.as_os_str()); }
        Some(out)
    }

    #[test]
    fn parent_dir_components_and_unc_are_rejected() {
        let t = tempfile::tempdir().unwrap();
        fs::create_dir_all(t.path().join("a").join("bin")).unwrap();
        let sneaky = t.path().join("a").join("..").join("a");
        assert!(matches!(plan(&inp(Some(&sneaky))).cudnn_env, CudnnEnv::Invalid(w) if w.contains("'..'")));
        assert!(matches!(plan(&inp(Some(Path::new("\\\\server\\share\\cudnn")))).cudnn_env, CudnnEnv::Invalid(w) if w.contains("UNC")));
    }

    #[test]
    fn existing_root_without_bin_is_reported() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("v9.5"); fs::create_dir_all(root.join("lib")).unwrap();
        let p = plan(&inp(Some(&root)));
        assert_eq!(p.cudnn_env, CudnnEnv::MissingBin(root));
        assert!(p.dirs.is_empty());
        let s = diagnose_cudnn(&p, &CudaInfo::default());
        assert!(!s.usable && s.message.contains("no 'bin' directory"), "{}", s.message);
    }

    #[test]
    fn nested_cuda_version_directories_are_added_but_others_are_not() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("v9.5");
        for d in ["bin/12.6", "bin/12.9", "bin/11.8", "bin/13.0", "bin/x64"] { fs::create_dir_all(root.join(d)).unwrap(); }
        fs::write(root.join("bin").join("12.file"), b"x").unwrap(); // a file named 12* is not a directory
        let p = plan(&inp(Some(&root)));
        assert_eq!(p.dirs, vec![root.join("bin"), root.join("bin/12.6"), root.join("bin/12.9")]);
    }

    #[test]
    fn program_files_layout_is_supported_for_every_version() {
        let t = tempfile::tempdir().unwrap();
        let pf = t.path().join("Program Files");
        fs::create_dir_all(pf.join("NVIDIA/CUDNN/v9.1/bin/12.4")).unwrap();
        fs::create_dir_all(pf.join("NVIDIA/CUDNN/v9.5/bin")).unwrap();
        let p = plan(&CudaDirInputs { program_files: Some(pf.as_os_str().to_owned()), ..Default::default() });
        assert_eq!(p.dirs, vec![pf.join("NVIDIA/CUDNN/v9.1/bin"), pf.join("NVIDIA/CUDNN/v9.1/bin/12.4"), pf.join("NVIDIA/CUDNN/v9.5/bin")]);
        assert_eq!(p.cudnn_env, CudnnEnv::NotSet);
    }

    #[test]
    fn duplicates_between_cudnn_path_and_program_files_are_removed() {
        let t = tempfile::tempdir().unwrap();
        let pf = t.path().join("PF");
        let root = pf.join("NVIDIA/CUDNN/v9.5");
        fs::create_dir_all(root.join("bin/12.6")).unwrap();
        let p = plan(&CudaDirInputs { cudnn_path: Some(root.as_os_str().to_owned()), program_files: Some(pf.as_os_str().to_owned()), ..Default::default() });
        assert_eq!(p.dirs, vec![root.join("bin"), root.join("bin/12.6")]);
        assert_eq!(p.cudnn_dirs.len(), 2);
    }

    #[test]
    fn windows_case_and_separator_differences_dedupe_only_when_case_insensitive() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("v9.5"); fs::create_dir_all(root.join("bin")).unwrap();
        // A real second spelling of the same directory needs a case-insensitive
        // FS; emulate the comparison rule directly.
        let a = root.join("bin");
        let b = PathBuf::from(a.to_string_lossy().to_uppercase());
        assert_eq!(key(&a, true), key(&b, true));
        assert_ne!(key(&a, false), key(&b, false));
        assert_eq!(key(Path::new("C:\\NVIDIA\\bin\\"), true), key(Path::new("c:/nvidia/BIN"), true));
        // And through plan(): CUDA_PATH and CUDNN_PATH naming the same tree.
        let cuda = t.path().join("CUDA"); fs::create_dir_all(cuda.join("bin")).unwrap();
        let p = plan(&CudaDirInputs {
            cuda_paths: vec![("CUDA_PATH".into(), cuda.as_os_str().to_owned()), ("CUDA_PATH_V12_6".into(), cuda.as_os_str().to_owned())],
            case_insensitive: true,
            ..Default::default()
        });
        assert_eq!(p.dirs, vec![cuda.join("bin")]);
    }

    #[test]
    fn windows_path_key_handles_trailing_separators_and_roots() {
        assert_eq!(key(Path::new("C:\\NVIDIA\\CUDNN\\v9.5\\bin\\"), true), key(Path::new("c:/nvidia/cudnn/V9.5/bin"), true));
        assert_eq!(key(Path::new("C:\\"), true), key(Path::new("c:/"), true));
        assert_eq!(key(Path::new("C:\\\\"), true), key(Path::new("C:/"), true));
        assert_ne!(key(Path::new("C:\\"), true), key(Path::new("C:"), true));
        assert_eq!(key(Path::new("\\\\server\\share\\"), true), key(Path::new("//SERVER/share"), true));
        assert_eq!(key(Path::new("\\\\server\\share\\folder\\"), true), key(Path::new("//server/share/folder"), true));
        assert_ne!(key(Path::new("\\\\server\\share\\"), true), key(Path::new("\\\\server\\share\\folder"), true));
    }

    #[test]
    fn windows_path_key_keeps_nested_cuda_versions_distinct() {
        assert_ne!(key(Path::new("C:\\CUDA\\v12.6\\bin\\"), true), key(Path::new("C:/CUDA/v12.7/bin"), true));
        assert_ne!(key(Path::new("C:\\Program Files\\NVIDIA\\CUDNN\\v9.5\\bin\\12.6"), true), key(Path::new("C:/Program Files/NVIDIA/CUDNN/v9.5/bin/12.7"), true));
        assert_ne!(key(Path::new("C:\\Program Files\\NVIDIA\\CUDNN\\v9.5\\bin"), true), key(Path::new("C:/Program Files/NVIDIA/CUDNN/v9.6/bin"), true));
    }

    #[test]
    fn cuda_path_adds_bin_and_bin_x64_and_notes_invalid_roots() {
        let t = tempfile::tempdir().unwrap();
        let cuda = t.path().join("CUDA/v12.6"); fs::create_dir_all(cuda.join("bin/x64")).unwrap();
        let p = plan(&CudaDirInputs { cuda_paths: vec![("CUDA_PATH".into(), cuda.as_os_str().to_owned()), ("CUDA_PATH_V12_1".into(), "relative".into())], ..Default::default() });
        assert_eq!(p.dirs, vec![cuda.join("bin"), cuda.join("bin/x64")]);
        assert!(p.notes.iter().any(|n| n.contains("CUDA_PATH_V12_1 ignored")), "{:?}", p.notes);
    }

    // ---- diagnosis -------------------------------------------------------
    fn probe_failed(code: u32) -> CudaInfo {
        let mut c = CudaInfo::default();
        c.dll_probes.push(DllProbe { name: CUDNN_MAIN_DLL.into(), loaded: false, win32_error: Some(code), reason: Some(DllProbe::explain_win32(code)), resolved_path: None });
        c
    }
    fn root_with_dll() -> (tempfile::TempDir, PathBuf) {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("v9.5"); touch(&root.join("bin").join(CUDNN_MAIN_DLL));
        (t, root)
    }

    #[test]
    fn diagnosis_not_set() {
        let s = diagnose_cudnn(&plan(&inp(None)), &probe_failed(126));
        assert!(!s.usable && s.message.contains("CUDNN_PATH is not set") && s.message.contains("restart"), "{}", s.message);
    }
    #[test]
    fn diagnosis_invalid_path() {
        let t = tempfile::tempdir().unwrap();
        let s = diagnose_cudnn(&plan(&inp(Some(&t.path().join("x")))), &probe_failed(126));
        assert!(!s.usable && s.message.contains("CUDNN_PATH ignored"), "{}", s.message);
    }
    #[test]
    fn diagnosis_dll_missing_from_valid_root() {
        let t = tempfile::tempdir().unwrap(); fs::create_dir_all(t.path().join("bin")).unwrap();
        let s = diagnose_cudnn(&plan(&inp(Some(t.path()))), &probe_failed(126));
        assert!(!s.usable && s.message.contains("not found in") && s.message.contains("CUDA 12"), "{}", s.message);
    }
    #[test]
    fn diagnosis_dll_present_but_dependency_missing() {
        let (_t, root) = root_with_dll();
        let s = diagnose_cudnn(&plan(&inp(Some(&root))), &probe_failed(126));
        assert!(!s.usable && s.message.contains("found in") && s.message.contains("dependencies is missing"), "{}", s.message);
    }
    #[test]
    fn diagnosis_wrong_architecture() {
        let (_t, root) = root_with_dll();
        let s = diagnose_cudnn(&plan(&inp(Some(&root))), &probe_failed(193));
        assert!(!s.usable && s.message.contains("64-bit"), "{}", s.message);
    }
    #[test]
    fn filename_alone_is_never_usable() {
        let (_t, root) = root_with_dll();
        let s = diagnose_cudnn(&plan(&inp(Some(&root))), &CudaInfo::default()); // nothing probed
        assert!(!s.usable, "{}", s.message);
    }
    #[test]
    fn diagnosis_loaded_lists_missing_sublibs_and_ignored_env() {
        let mut c = CudaInfo::default();
        c.runtime_dlls_found.push(CUDNN_MAIN_DLL.into());
        c.dll_probes.push(DllProbe { name: CUDNN_MAIN_DLL.into(), loaded: true, resolved_path: Some("C:\\x\\cudnn64_9.dll".into()), ..Default::default() });
        let s = diagnose_cudnn(&plan(&inp(Some(Path::new("relative")))), &c);
        assert!(s.usable && s.message.contains("C:\\x\\cudnn64_9.dll") && s.message.contains("cudnn_graph64_9.dll") && s.message.contains("Note: CUDNN_PATH ignored"), "{}", s.message);
    }
}
