//! Ed25519-verified native 3-step desktop updater with streaming SHA-256 verification,
//! pre-update SQLite `.bak` snapshot, atomic binary swap, and zero Vault mutation.

use crate::ledger::LedgerDb;
use crate::vault::VaultManager;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Pinned Ed25519 verifying public key (32 bytes hex) matching the release signing key.
pub const RELEASE_VERIFYING_KEY_HEX: &str =
    "062dcba731bcbf9b052147c9064f27e8512713d3964cf4fa4885285dc7435a73";

pub const RELEASE_MANIFEST_URL: &str = "https://shariah.proaras.app/downloads/release-manifest.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseArtifact {
    pub name: String,
    pub os: String,
    pub arch: String,
    pub format: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifestPayload {
    pub app: String,
    pub version: String,
    pub published_at_iso: String,
    pub notes: Vec<String>,
    pub artifacts: Vec<ReleaseArtifact>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedReleaseManifest {
    pub payload: ReleaseManifestPayload,
    pub payload_sha256: String,
    pub ed25519_pubkey_hex: String,
    pub ed25519_signature_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateStatusView {
    pub ok: bool,
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub ed25519_pubkey_hex: String,
    pub manifest_verified: bool,
    pub last_backup_path: String,
    pub vault_intact: bool,
    pub changelog: Vec<String>,
    pub recommended_download_url: String,
    pub recommended_filename: String,
    #[serde(default)]
    pub downloading: bool,
    #[serde(default)]
    pub download_progress_pct: f64,
    #[serde(default)]
    pub downloaded_bytes: u64,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub ready_to_install: bool,
    #[serde(default)]
    pub staged_version: String,
    #[serde(default)]
    pub staged_artifact_path: String,
    #[serde(default)]
    pub install_mode: String,
    #[serde(default)]
    pub last_error: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApplyUpdateRequest {
    #[serde(default)]
    pub simulate: bool,
    pub target_version: Option<String>,
    pub staged_binary_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplyUpdateResult {
    pub ok: bool,
    pub previous_version: String,
    pub new_version: String,
    pub signature_verified: bool,
    pub backup_path: String,
    pub vault_intact: bool,
    pub db_rows_intact: bool,
    pub memo_slots_intact: bool,
    pub vault_handles_count: usize,
    #[serde(default)]
    pub relaunch_required: bool,
    #[serde(default)]
    pub install_mode: String,
    #[serde(default)]
    pub staged_artifact_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelaunchPlan {
    SelfRelaunch,
    MacosAppBundleRelaunch,
    WindowsSilentInstaller(PathBuf),
    LinuxDebPkexec(PathBuf),
}

pub fn relaunch_plan_from_result(res: &ApplyUpdateResult) -> RelaunchPlan {
    match res.install_mode.as_str() {
        "windows_silent_upgrade" if !res.staged_artifact_path.trim().is_empty() => {
            RelaunchPlan::WindowsSilentInstaller(PathBuf::from(&res.staged_artifact_path))
        }
        "linux_deb_pkexec" if !res.staged_artifact_path.trim().is_empty() => {
            RelaunchPlan::LinuxDebPkexec(PathBuf::from(&res.staged_artifact_path))
        }
        "macos_bundle_swap" => RelaunchPlan::MacosAppBundleRelaunch,
        _ => RelaunchPlan::SelfRelaunch,
    }
}

#[derive(Debug, Clone, Default)]
struct UpdateDownloadState {
    downloading: bool,
    downloaded_bytes: u64,
    total_bytes: u64,
    target_version: String,
    last_error: String,
}

static UPDATE_DOWNLOAD_STATE: OnceLock<Mutex<UpdateDownloadState>> = OnceLock::new();
static CURRENT_EXE_WRITABLE: OnceLock<bool> = OnceLock::new();
static CAPTURED_CURRENT_EXE: OnceLock<PathBuf> = OnceLock::new();

fn download_state_lock() -> &'static Mutex<UpdateDownloadState> {
    UPDATE_DOWNLOAD_STATE.get_or_init(|| Mutex::new(UpdateDownloadState::default()))
}

fn read_download_state() -> UpdateDownloadState {
    download_state_lock()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

fn update_download_state<F: FnOnce(&mut UpdateDownloadState)>(f: F) {
    if let Ok(mut g) = download_state_lock().lock() {
        f(&mut g);
    }
}

fn capture_current_exe_path() -> Result<PathBuf, String> {
    if let Some(p) = CAPTURED_CURRENT_EXE.get() {
        return Ok(p.clone());
    }
    let raw = std::env::current_exe()
        .map_err(|e| format!("cannot locate current executable: {e}"))?;
    let cleaned = strip_deleted_suffix_if_exists(&raw);
    let _ = CAPTURED_CURRENT_EXE.set(cleaned.clone());
    Ok(cleaned)
}

fn strip_deleted_suffix_if_exists(path: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        if let Some(s) = path.to_str() {
            if let Some(stripped) = s.strip_suffix(" (deleted)") {
                let candidate = PathBuf::from(stripped);
                if candidate.exists() {
                    return candidate;
                }
            }
        }
    }
    path.to_path_buf()
}

fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(
        ".sbta-write-probe-{}-{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn current_exe_is_user_writable() -> bool {
    *CURRENT_EXE_WRITABLE.get_or_init(|| {
        let Ok(exe) = capture_current_exe_path() else {
            return false;
        };
        let Some(parent) = exe.parent() else {
            return false;
        };
        is_dir_writable(parent)
    })
}

fn active_release_manifest_url() -> String {
    #[cfg(any(test, debug_assertions))]
    if let Ok(url) = std::env::var("SBTA_RELEASE_MANIFEST_URL") {
        if !url.trim().is_empty() {
            return url;
        }
    }
    RELEASE_MANIFEST_URL.to_string()
}

fn build_update_http_client(timeout_secs: u64) -> Result<reqwest::Client, String> {
    let mut http_b = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .pool_max_idle_per_host(0)
        .user_agent(format!("SBTADesktop/{APP_VERSION}"));
    if !crate::binance::use_env_proxy_opt_in() {
        http_b = http_b.no_proxy();
    }
    http_b
        .build()
        .map_err(|e| format!("failed building update HTTP client: {e}"))
}

fn extract_url_origin(url: &str) -> Option<String> {
    let scheme_end = url.find("://")?;
    let after_scheme = &url[scheme_end + 3..];
    let authority_end = after_scheme.find('/').unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    if authority.is_empty() {
        return None;
    }
    Some(format!("{}://{}", &url[..scheme_end], authority))
}

fn resolve_artifact_url(artifact_url: &str, manifest_url: &str) -> String {
    let trimmed = artifact_url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return trimmed.to_string();
    }
    let origin = extract_url_origin(manifest_url)
        .unwrap_or_else(|| "https://shariah.proaras.app".to_string());
    if trimmed.starts_with('/') {
        format!("{origin}{trimmed}")
    } else {
        format!("{origin}/{trimmed}")
    }
}

fn updates_root_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("SBTA_UPDATES_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
            let trimmed = localappdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("updates");
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("updates");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("updates");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("sbta")
                    .join("updates");
            }
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("sbta").join("updates");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".local")
                .join("share")
                .join("sbta")
                .join("updates");
        }
    }
    if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
        let trimmed = localappdata.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("sbta").join("updates");
        }
    }
    std::env::temp_dir().join("sbta-updates")
}

fn user_models_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("sbta").join("models"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            #[cfg(target_os = "macos")]
            {
                return Some(
                    PathBuf::from(trimmed)
                        .join("Library")
                        .join("Application Support")
                        .join("sbta")
                        .join("models"),
                );
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Some(
                    PathBuf::from(trimmed)
                        .join(".local")
                        .join("share")
                        .join("sbta")
                        .join("models"),
                );
            }
        }
    }
    if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
        let trimmed = localappdata.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("sbta").join("models"));
        }
    }
    None
}

fn sanitize_path_segment(raw: &str, label: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.starts_with('.')
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
    {
        return Err(format!("invalid {label} segment in release manifest"));
    }
    Ok(trimmed.to_string())
}

fn validate_sha256_hex(expected: &str) -> Result<String, String> {
    let clean = expected.trim().to_ascii_lowercase();
    if clean.len() != 64 || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("release artifact is missing a valid 64-character SHA-256 checksum".to_string());
    }
    Ok(clean)
}

fn compute_progress_pct(downloaded: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let raw = ((downloaded as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
    (raw * 10.0).round() / 10.0
}

fn is_tar_gz_artifact(art: &ReleaseArtifact) -> bool {
    art.format.eq_ignore_ascii_case("tar.gz")
        || art.name.to_ascii_lowercase().ends_with(".tar.gz")
}

fn is_deb_artifact(art: &ReleaseArtifact) -> bool {
    art.format.eq_ignore_ascii_case("deb") || art.name.to_ascii_lowercase().ends_with(".deb")
}

fn is_exe_artifact(art: &ReleaseArtifact) -> bool {
    art.format.eq_ignore_ascii_case("exe") || art.name.to_ascii_lowercase().ends_with(".exe")
}

fn is_dmg_artifact(art: &ReleaseArtifact) -> bool {
    art.format.eq_ignore_ascii_case("dmg") || art.name.to_ascii_lowercase().ends_with(".dmg")
}

#[allow(dead_code)]
fn pkexec_is_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        ["/usr/bin/pkexec", "/bin/pkexec", "/usr/local/bin/pkexec"]
            .iter()
            .any(|p| Path::new(p).is_file())
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[allow(dead_code)]
fn detect_macos_app_bundle_from_exe(exe: &Path) -> Option<PathBuf> {
    let macos_dir = exe.parent()?;
    if macos_dir.file_name().and_then(|n| n.to_str()) != Some("MacOS") {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name().and_then(|n| n.to_str()) != Some("Contents") {
        return None;
    }
    let app_bundle = contents_dir.parent()?;
    let name = app_bundle.file_name().and_then(|n| n.to_str())?;
    if name.ends_with(".app") {
        Some(app_bundle.to_path_buf())
    } else {
        None
    }
}

#[allow(dead_code)]
fn current_macos_app_bundle_writable() -> Option<PathBuf> {
    let exe = capture_current_exe_path().ok()?;
    let bundle = detect_macos_app_bundle_from_exe(&exe)?;
    let parent = bundle.parent()?;
    if is_dir_writable(parent) {
        Some(bundle)
    } else {
        None
    }
}

fn determine_install_mode_with_caps(
    art: &ReleaseArtifact,
    os: &str,
    exe_writable: bool,
    has_pkexec: bool,
    macos_bundle_writable: bool,
) -> &'static str {
    let norm_os = match os {
        "macos" | "darwin" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    if norm_os == "linux" && exe_writable && is_tar_gz_artifact(art) {
        "atomic_swap"
    } else if norm_os == "linux" && is_deb_artifact(art) && has_pkexec {
        "linux_deb_pkexec"
    } else if norm_os == "windows" && is_exe_artifact(art) {
        "windows_silent_upgrade"
    } else if norm_os == "macos" && is_dmg_artifact(art) && macos_bundle_writable {
        "macos_bundle_swap"
    } else {
        "system_package"
    }
}

fn determine_install_mode(art: &ReleaseArtifact, os: &str, exe_writable: bool) -> &'static str {
    determine_install_mode_with_caps(
        art,
        os,
        exe_writable,
        pkexec_is_available(),
        current_macos_app_bundle_writable().is_some(),
    )
}

pub fn active_verifying_key_hex() -> String {
    #[cfg(any(test, debug_assertions))]
    if let Some(hex_key) = std::env::var("SBTA_UPDATE_PUBKEY_HEX")
        .or_else(|_| std::env::var("SHARIAH_UPDATE_PUBKEY_HEX"))
        .ok()
        .filter(|s| s.trim().len() == 64)
    {
        return hex_key;
    }
    RELEASE_VERIFYING_KEY_HEX.to_string()
}

pub fn parse_verifying_key(hex_str: &str) -> Result<VerifyingKey, String> {
    let bytes = hex::decode(hex_str.trim())
        .map_err(|e| format!("invalid Ed25519 pubkey hex: {e}"))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| "Ed25519 pubkey must be 32 bytes".to_string())?;
    VerifyingKey::from_bytes(&arr).map_err(|e| format!("invalid Ed25519 pubkey bytes: {e}"))
}

pub fn canonical_payload_bytes(payload: &ReleaseManifestPayload) -> Result<Vec<u8>, String> {
    serde_json::to_vec(payload).map_err(|e| format!("manifest serialize failed: {e}"))
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Streams a file on disk through SHA-256 and fails closed unless it matches `expected_hex`.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String, String> {
    let expected = validate_sha256_hex(expected_hex)?;
    let mut file = fs::File::open(path)
        .map_err(|e| format!("failed opening staged artifact {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed reading staged artifact {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    if actual != expected {
        return Err(format!(
            "SHA-256 verification failed for {} (expected {}..., got {}...)",
            path.display(),
            &expected[..12],
            &actual[..12]
        ));
    }
    Ok(actual)
}

/// Signs a `ReleaseManifestPayload` with a 32-byte Ed25519 seed (hex).
pub fn sign_manifest_payload(
    payload: ReleaseManifestPayload,
    seed_hex: &str,
) -> Result<SignedReleaseManifest, String> {
    let seed_bytes = hex::decode(seed_hex.trim())
        .map_err(|e| format!("invalid signing seed hex: {e}"))?;
    let seed_arr: [u8; 32] = seed_bytes
        .try_into()
        .map_err(|_| "Ed25519 signing seed must be 32 bytes".to_string())?;
    let signing_key = SigningKey::from_bytes(&seed_arr);
    let verifying_key = signing_key.verifying_key();
    let payload_bytes = canonical_payload_bytes(&payload)?;
    let payload_sha256 = sha256_hex(&payload_bytes);
    let sig = signing_key.sign(&payload_bytes);
    Ok(SignedReleaseManifest {
        payload,
        payload_sha256,
        ed25519_pubkey_hex: hex::encode(verifying_key.to_bytes()),
        ed25519_signature_hex: hex::encode(sig.to_bytes()),
    })
}

/// Verifies both SHA-256 digest and Ed25519 signature of a signed release manifest.
pub fn verify_signed_manifest(
    manifest: &SignedReleaseManifest,
    expected_pubkey_hex: &str,
) -> Result<bool, String> {
    let vk = parse_verifying_key(expected_pubkey_hex)?;
    let payload_bytes = canonical_payload_bytes(&manifest.payload)?;
    let computed_sha = sha256_hex(&payload_bytes);
    if computed_sha != manifest.payload_sha256 {
        return Err("manifest payload SHA-256 mismatch".to_string());
    }
    let sig_bytes = hex::decode(manifest.ed25519_signature_hex.trim())
        .map_err(|e| format!("invalid Ed25519 signature hex: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "Ed25519 signature must be 64 bytes".to_string())?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify(&payload_bytes, &sig)
        .map_err(|e| format!("Ed25519 signature verification failed: {e}"))?;
    Ok(true)
}

fn load_and_verify_cached_manifest_with_key(
    ledger: &LedgerDb,
    expected_pubkey_hex: &str,
) -> Result<SignedReleaseManifest, String> {
    let raw = ledger.get_meta("latest_signed_manifest_json", "");
    if raw.trim().is_empty() {
        return Err(
            "No verified release manifest is cached yet. Click Check for Updates first."
                .to_string(),
        );
    }
    let signed: SignedReleaseManifest = serde_json::from_str(&raw)
        .map_err(|e| format!("cached release manifest JSON is invalid: {e}"))?;
    let verified = verify_signed_manifest(&signed, expected_pubkey_hex)?;
    if !verified {
        return Err("cached release manifest Ed25519 verification failed".to_string());
    }
    Ok(signed)
}

fn load_and_verify_cached_manifest(ledger: &LedgerDb) -> Result<SignedReleaseManifest, String> {
    load_and_verify_cached_manifest_with_key(ledger, &active_verifying_key_hex())
}

fn parse_semver(v: &str) -> (u64, u64, u64) {
    let clean = v.trim().trim_start_matches('v');
    let mut parts = clean.split('.').map(|s| s.parse::<u64>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

/// Selects the best matching release artifact for a given OS (`linux`, `windows`, `macos`)
/// and architecture (`x64`, `arm64`).
pub fn select_artifact_for_platform<'a>(
    manifest: &'a ReleaseManifestPayload,
    os: &str,
    arch: &str,
) -> Option<&'a ReleaseArtifact> {
    let norm_os = match os {
        "macos" | "darwin" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    let norm_arch = match arch {
        "aarch64" | "arm64" => "arm64",
        _ => "x64",
    };
    manifest
        .artifacts
        .iter()
        .find(|a| a.os.eq_ignore_ascii_case(norm_os) && a.arch.eq_ignore_ascii_case(norm_arch))
        .or_else(|| {
            // Windows ARM64 runs x64 native setup cleanly
            if norm_os == "windows" {
                manifest
                    .artifacts
                    .iter()
                    .find(|a| a.os.eq_ignore_ascii_case("windows"))
            } else {
                None
            }
        })
}

pub fn select_artifact_for_current_platform(
    manifest: &ReleaseManifestPayload,
) -> Option<&ReleaseArtifact> {
    select_artifact_for_platform(manifest, std::env::consts::OS, std::env::consts::ARCH)
}

/// Selects the optimal in-app update artifact: on Linux x64/arm64 when `current_exe()` is
/// user-writable (e.g. `~/.local/bin/sbta-live`), prefers `format == "tar.gz"` so SBTA can
/// extract and atomically swap binaries and model assets in-place; otherwise selects the
/// native OS package (`.deb` / `.exe` / `.dmg`).
pub fn select_inapp_artifact_for_platform<'a>(
    manifest: &'a ReleaseManifestPayload,
    os: &str,
    arch: &str,
    exe_writable: bool,
) -> Option<&'a ReleaseArtifact> {
    let norm_os = match os {
        "macos" | "darwin" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    let norm_arch = match arch {
        "aarch64" | "arm64" => "arm64",
        _ => "x64",
    };
    if norm_os == "linux" && exe_writable {
        if let Some(tarball) = manifest.artifacts.iter().find(|a| {
            a.os.eq_ignore_ascii_case("linux")
                && a.arch.eq_ignore_ascii_case(norm_arch)
                && is_tar_gz_artifact(a)
        }) {
            return Some(tarball);
        }
    }
    select_artifact_for_platform(manifest, os, arch)
}

pub fn select_inapp_artifact_for_current_platform(
    manifest: &ReleaseManifestPayload,
) -> Option<&ReleaseArtifact> {
    select_inapp_artifact_for_platform(
        manifest,
        std::env::consts::OS,
        std::env::consts::ARCH,
        current_exe_is_user_writable(),
    )
}

/// Ensures SQLite `current_version` catches up whenever a newer binary (`APP_VERSION`) is installed.
pub fn sync_installed_binary_version(ledger: &LedgerDb) {
    let stored = ledger.get_meta("current_version", APP_VERSION);
    if parse_semver(APP_VERSION) > parse_semver(&stored) {
        let _ = ledger.set_meta("current_version", APP_VERSION);
    }
}

pub fn get_update_status(ledger: &LedgerDb, vault: &VaultManager) -> Result<UpdateStatusView, String> {
    sync_installed_binary_version(ledger);
    let current = ledger.get_meta("current_version", APP_VERSION);
    let latest = ledger.get_meta("latest_remote_version", &current);
    let verified = ledger.get_meta("latest_manifest_verified", "true") == "true";
    let last_backup = ledger.get_meta("last_backup_path", "");
    let vault_ok = vault.status().is_ok();
    let notes_raw = ledger.get_meta("latest_release_notes", "");
    let changelog: Vec<String> = if notes_raw.trim().is_empty() {
        vec![format!(
            "Running SBTA v{current}. Click Check for Updates to verify the signed release manifest."
        )]
    } else {
        notes_raw.lines().map(|s| s.to_string()).collect()
    };

    let recommended_download_url = ledger.get_meta(
        "latest_artifact_url",
        "https://shariah.proaras.app/#download",
    );
    let recommended_filename = ledger.get_meta("latest_artifact_name", "");
    let latest_size_bytes: u64 = ledger
        .get_meta("latest_artifact_size_bytes", "0")
        .trim()
        .parse()
        .unwrap_or(0);
    let latest_format = ledger.get_meta("latest_artifact_format", "");

    let dl = read_download_state();
    let staged_version_meta_raw = ledger.get_meta("staged_update_version", "");
    let staged_stale = !staged_version_meta_raw.trim().is_empty()
        && crate::ledger::compare_semver_ge(&current, &staged_version_meta_raw);
    let staged_version_meta = if staged_stale {
        String::new()
    } else {
        staged_version_meta_raw
    };
    let staged_artifact_meta = if staged_stale {
        String::new()
    } else {
        ledger.get_meta("staged_artifact_path", "")
    };
    let staged_binary_meta = if staged_stale {
        String::new()
    } else {
        ledger.get_meta("staged_binary_path", "")
    };
    let staged_mode_meta = if staged_stale {
        String::new()
    } else {
        ledger.get_meta("staged_install_mode", "")
    };

    let staged_ready = !dl.downloading
        && !staged_version_meta.trim().is_empty()
        && parse_semver(&staged_version_meta) > parse_semver(&current)
        && parse_semver(&staged_version_meta) >= parse_semver(&latest)
        && !staged_artifact_meta.trim().is_empty()
        && Path::new(&staged_artifact_meta).is_file()
        && (staged_mode_meta != "atomic_swap"
            || (!staged_binary_meta.trim().is_empty()
                && Path::new(&staged_binary_meta).is_file()));

    let (downloaded_bytes, total_bytes, download_progress_pct) = if dl.downloading {
        let total = if dl.total_bytes > 0 {
            dl.total_bytes
        } else {
            latest_size_bytes
        };
        (
            dl.downloaded_bytes,
            total,
            compute_progress_pct(dl.downloaded_bytes, total),
        )
    } else if staged_ready {
        let disk_size = fs::metadata(&staged_artifact_meta)
            .map(|m| m.len())
            .unwrap_or(latest_size_bytes);
        let d_bytes = if dl.downloaded_bytes > 0 && dl.target_version == staged_version_meta {
            dl.downloaded_bytes
        } else {
            disk_size
        };
        let t_bytes = if dl.total_bytes > 0 && dl.target_version == staged_version_meta {
            dl.total_bytes
        } else {
            disk_size
        };
        (d_bytes, t_bytes, 100.0)
    } else {
        (0, latest_size_bytes, 0.0)
    };

    let install_mode = if staged_ready && !staged_mode_meta.trim().is_empty() {
        staged_mode_meta
    } else if cfg!(target_os = "linux")
        && current_exe_is_user_writable()
        && (latest_format.trim().is_empty() || latest_format.eq_ignore_ascii_case("tar.gz"))
    {
        "atomic_swap".to_string()
    } else if cfg!(target_os = "linux")
        && (latest_format.trim().is_empty() || latest_format.eq_ignore_ascii_case("deb"))
        && pkexec_is_available()
    {
        "linux_deb_pkexec".to_string()
    } else if cfg!(target_os = "windows")
        && (latest_format.trim().is_empty() || latest_format.eq_ignore_ascii_case("exe"))
    {
        "windows_silent_upgrade".to_string()
    } else if cfg!(target_os = "macos")
        && (latest_format.trim().is_empty() || latest_format.eq_ignore_ascii_case("dmg"))
        && current_macos_app_bundle_writable().is_some()
    {
        "macos_bundle_swap".to_string()
    } else {
        "system_package".to_string()
    };

    Ok(UpdateStatusView {
        ok: true,
        update_available: parse_semver(&latest) > parse_semver(&current),
        current_version: current,
        latest_version: latest,
        ed25519_pubkey_hex: active_verifying_key_hex(),
        manifest_verified: verified,
        last_backup_path: last_backup,
        vault_intact: vault_ok,
        changelog,
        recommended_download_url,
        recommended_filename,
        downloading: dl.downloading,
        download_progress_pct,
        downloaded_bytes,
        total_bytes,
        ready_to_install: staged_ready,
        staged_version: if staged_ready {
            staged_version_meta
        } else {
            String::new()
        },
        staged_artifact_path: if staged_ready {
            staged_artifact_meta
        } else {
            String::new()
        },
        install_mode,
        last_error: dl.last_error,
    })
}

/// Fetches the real Ed25519-signed release manifest from shariah.proaras.app and verifies it.
pub async fn check_live_release_manifest(
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<UpdateStatusView, String> {
    let url = active_release_manifest_url();
    let http = build_update_http_client(10)?;

    match http.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            match resp.json::<SignedReleaseManifest>().await {
                Ok(signed) => {
                    let pubkey = active_verifying_key_hex();
                    match verify_signed_manifest(&signed, &pubkey) {
                        Ok(true) => {
                            let signed_json = serde_json::to_string(&signed)
                                .map_err(|e| format!("failed serializing verified manifest: {e}"))?;
                            let _ = ledger.set_meta("latest_remote_version", &signed.payload.version);
                            let _ = ledger.set_meta("latest_manifest_verified", "true");
                            let _ = ledger.set_meta("latest_signed_manifest_json", &signed_json);
                            let _ = ledger
                                .set_meta("latest_release_notes", &signed.payload.notes.join("\n"));
                            let cur_ver = ledger.get_meta("current_version", APP_VERSION);
                            if !crate::ledger::compare_semver_ge(&cur_ver, &signed.payload.version) {
                                let _ = ledger.upsert_active_notification(
                                    "update_available",
                                    "update_available",
                                    "info",
                                    &format!("SBTA v{} update available", signed.payload.version),
                                    "A verified signed release is ready. Open Updates in Account to download and install in one click.",
                                    true,
                                );
                            } else {
                                let _ = ledger.resolve_notifications_by_dedup_key(
                                    "update_available",
                                    "updated",
                                    &format!("Running latest SBTA v{cur_ver}."),
                                    true,
                                );
                            }
                            if let Some(art) =
                                select_inapp_artifact_for_current_platform(&signed.payload)
                            {
                                let full_url = resolve_artifact_url(&art.url, &url);
                                let _ = ledger.set_meta("latest_artifact_url", &full_url);
                                let _ = ledger.set_meta("latest_artifact_name", &art.name);
                                let _ = ledger.set_meta("latest_artifact_sha256", &art.sha256);
                                let _ = ledger.set_meta(
                                    "latest_artifact_size_bytes",
                                    &art.size_bytes.to_string(),
                                );
                                let _ = ledger.set_meta("latest_artifact_format", &art.format);
                            }
                            update_download_state(|s| {
                                if !s.downloading {
                                    s.last_error.clear();
                                }
                            });
                            return get_update_status(ledger, vault);
                        }
                        Ok(false) => {
                            let _ = ledger.set_meta("latest_manifest_verified", "false");
                            let _ = ledger.set_meta("latest_signed_manifest_json", "");
                            update_download_state(|s| {
                                if !s.downloading {
                                    s.last_error =
                                        "Release verification failed. Update blocked for safety."
                                            .to_string();
                                }
                            });
                            return get_update_status(ledger, vault);
                        }
                        Err(err) => {
                            let _ = ledger.set_meta("latest_manifest_verified", "false");
                            let _ = ledger.set_meta("latest_signed_manifest_json", "");
                            update_download_state(|s| {
                                if !s.downloading {
                                    s.last_error = format!("Release manifest rejected: {err}");
                                }
                            });
                            return get_update_status(ledger, vault);
                        }
                    }
                }
                Err(_) => {
                    update_download_state(|s| {
                        if !s.downloading {
                            s.last_error =
                                "Update server returned an unexpected response. Please try again."
                                    .to_string();
                        }
                    });
                    return get_update_status(ledger, vault);
                }
            }
        }
        Ok(resp) => {
            let status = resp.status();
            update_download_state(|s| {
                if !s.downloading {
                    s.last_error = format!(
                        "Could not reach the SBTA update server (status {status}). Try again shortly."
                    );
                }
            });
            return get_update_status(ledger, vault);
        }
        Err(_) => {
            update_download_state(|s| {
                if !s.downloading {
                    s.last_error =
                        "Could not reach the SBTA update server. Check your internet connection and try again."
                            .to_string();
                }
            });
            return get_update_status(ledger, vault);
        }
    }
}

#[derive(Debug, Clone)]
struct ExtractedUpdateBundle {
    sbta_live: PathBuf,
    sbta_infer: Option<PathBuf>,
    aras_cmm: Option<PathBuf>,
    aras_jepa: Option<PathBuf>,
}

fn validate_tar_entry_paths(listing: &str) -> Result<(), String> {
    let mut entry_count = 0usize;
    for raw_line in listing.lines() {
        let entry = raw_line.trim();
        if entry.is_empty() {
            continue;
        }
        entry_count += 1;
        if entry.starts_with('/') || entry.starts_with('\\') {
            return Err(format!(
                "update archive rejected due to absolute path entry: {entry}"
            ));
        }
        for comp in Path::new(entry).components() {
            if matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(format!(
                    "update archive rejected due to path traversal entry: {entry}"
                ));
            }
        }
    }
    if entry_count == 0 {
        return Err("update archive is empty".to_string());
    }
    Ok(())
}

fn extract_tarball_safely(
    archive_path: &Path,
    extracted_dir: &Path,
) -> Result<ExtractedUpdateBundle, String> {
    let list_out = Command::new("tar")
        .arg("-tzf")
        .arg(archive_path)
        .output()
        .map_err(|e| format!("failed inspecting update archive with tar: {e}"))?;
    if !list_out.status.success() {
        let stderr = String::from_utf8_lossy(&list_out.stderr);
        return Err(format!(
            "failed reading update archive listing: {}",
            stderr.trim()
        ));
    }
    let listing = String::from_utf8(list_out.stdout)
        .map_err(|_| "update archive contains non-UTF-8 entry paths".to_string())?;
    validate_tar_entry_paths(&listing)?;

    if extracted_dir.exists() {
        fs::remove_dir_all(extracted_dir).map_err(|e| {
            format!(
                "failed clearing prior extracted directory {}: {e}",
                extracted_dir.display()
            )
        })?;
    }
    fs::create_dir_all(extracted_dir).map_err(|e| {
        format!(
            "failed creating extraction directory {}: {e}",
            extracted_dir.display()
        )
    })?;

    let extract_out = Command::new("tar")
        .arg("-xzf")
        .arg(archive_path)
        .arg("-C")
        .arg(extracted_dir)
        .output()
        .map_err(|e| format!("failed running tar extraction: {e}"))?;
    if !extract_out.status.success() {
        let stderr = String::from_utf8_lossy(&extract_out.stderr);
        let _ = fs::remove_dir_all(extracted_dir);
        return Err(format!(
            "failed extracting update archive: {}",
            stderr.trim()
        ));
    }

    locate_extracted_bundle(extracted_dir)
}

fn locate_extracted_bundle(extracted_dir: &Path) -> Result<ExtractedUpdateBundle, String> {
    let canonical_root = extracted_dir.canonicalize().map_err(|e| {
        format!(
            "failed canonicalizing extracted dir {}: {e}",
            extracted_dir.display()
        )
    })?;
    let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
    queue.push_back((extracted_dir.to_path_buf(), 0));

    let mut sbta_live: Option<PathBuf> = None;
    let mut sbta_infer: Option<PathBuf> = None;
    let mut aras_cmm: Option<PathBuf> = None;
    let mut aras_jepa: Option<PathBuf> = None;

    while let Some((dir, depth)) = queue.pop_front() {
        if depth > 4 {
            continue;
        }
        let entries = match fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.file_type().is_dir() {
                queue.push_back((path, depth + 1));
                continue;
            }
            if !meta.file_type().is_file() {
                continue;
            }
            let Ok(canonical_file) = path.canonicalize() else {
                continue;
            };
            if !canonical_file.starts_with(&canonical_root) {
                continue;
            }
            let Some(name) = canonical_file.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            match name {
                "sbta-live" if sbta_live.is_none() => sbta_live = Some(canonical_file),
                "sbta-infer" if sbta_infer.is_none() => sbta_infer = Some(canonical_file),
                "aras-cmm-v1.bin" if aras_cmm.is_none() => aras_cmm = Some(canonical_file),
                "aras-jepa-v1.bin" if aras_jepa.is_none() => aras_jepa = Some(canonical_file),
                _ => {}
            }
        }
    }

    let live_bin = sbta_live.ok_or_else(|| {
        "verified update archive does not contain an sbta-live executable".to_string()
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&live_bin, fs::Permissions::from_mode(0o755));
        if let Some(ref infer) = sbta_infer {
            let _ = fs::set_permissions(infer, fs::Permissions::from_mode(0o755));
        }
    }

    Ok(ExtractedUpdateBundle {
        sbta_live: live_bin,
        sbta_infer,
        aras_cmm,
        aras_jepa,
    })
}

async fn download_and_verify_artifact(
    download_url: &str,
    expected_sha256: &str,
    expected_size_hint: u64,
    part_path: &Path,
    final_path: &Path,
    progress_state: &Mutex<UpdateDownloadState>,
) -> Result<u64, String> {
    let expected_sha = validate_sha256_hex(expected_sha256)?;
    if let Some(parent) = part_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating updates folder {}: {e}", parent.display()))?;
    }
    if part_path.exists() {
        let _ = fs::remove_file(part_path);
    }

    let client = build_update_http_client(600)?;
    let mut resp = client
        .get(download_url)
        .send()
        .await
        .map_err(|e| format!("update download request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "update server returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let total_bytes = resp
        .content_length()
        .filter(|&n| n > 0)
        .unwrap_or(expected_size_hint);
    if let Ok(mut g) = progress_state.lock() {
        g.downloaded_bytes = 0;
        g.total_bytes = total_bytes;
    }

    let mut file = fs::File::create(part_path)
        .map_err(|e| format!("failed creating partial update file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;

    while let Some(chunk) = match resp.chunk().await {
        Ok(c) => c,
        Err(e) => {
            drop(file);
            let _ = fs::remove_file(part_path);
            return Err(format!("update stream interrupted: {e}"));
        }
    } {
        if let Err(e) = file.write_all(&chunk) {
            drop(file);
            let _ = fs::remove_file(part_path);
            return Err(format!("failed writing update chunk to disk: {e}"));
        }
        hasher.update(&chunk);
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        if let Ok(mut g) = progress_state.lock() {
            g.downloaded_bytes = downloaded;
            if g.total_bytes < downloaded {
                g.total_bytes = downloaded;
            }
        }
    }

    if let Err(e) = file.flush() {
        drop(file);
        let _ = fs::remove_file(part_path);
        return Err(format!("failed flushing update download: {e}"));
    }
    let _ = file.sync_all();
    drop(file);

    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected_sha {
        let _ = fs::remove_file(part_path);
        return Err(format!(
            "Update package SHA-256 mismatch (expected {}..., got {}...). Partial file deleted.",
            &expected_sha[..12],
            &actual_sha[..12]
        ));
    }

    if final_path.exists() {
        let _ = fs::remove_file(final_path);
    }
    fs::rename(part_path, final_path).map_err(|e| {
        let _ = fs::remove_file(part_path);
        format!("failed finalizing verified update package: {e}")
    })?;

    Ok(downloaded)
}

/// Starts a verified background update download for the platform's selected artifact.
/// Fails closed if the cached manifest is absent, fails Ed25519 verification, or lacks SHA-256.
pub fn start_update_download(
    ledger: Arc<LedgerDb>,
    vault: Arc<VaultManager>,
) -> Result<UpdateStatusView, String> {
    if read_download_state().downloading {
        return get_update_status(&ledger, &vault);
    }

    let preflight = (|| -> Result<
        (String, String, String, String, u64, PathBuf, PathBuf, PathBuf, &'static str),
        String,
    > {
        let signed = load_and_verify_cached_manifest(&ledger)?;
        let exe_writable = current_exe_is_user_writable();
        let artifact = select_inapp_artifact_for_platform(
            &signed.payload,
            std::env::consts::OS,
            std::env::consts::ARCH,
            exe_writable,
        )
        .ok_or_else(|| "No release package found for this operating system and architecture.".to_string())?;
        let expected_sha = validate_sha256_hex(&artifact.sha256)?;
        let expected_size = artifact.size_bytes;
        let safe_version = sanitize_path_segment(&signed.payload.version, "version")?;
        let safe_filename = sanitize_path_segment(&artifact.name, "artifact filename")?;
        let download_url = resolve_artifact_url(&artifact.url, &active_release_manifest_url());
        let install_mode = determine_install_mode(artifact, std::env::consts::OS, exe_writable);

        let version_dir = updates_root_dir().join(&safe_version);
        let part_path = version_dir.join(format!("{safe_filename}.part"));
        let final_path = version_dir.join(&safe_filename);
        let extracted_dir = version_dir.join("extracted");

        Ok((
            signed.payload.version,
            download_url,
            expected_sha,
            safe_filename,
            expected_size,
            part_path,
            final_path,
            extracted_dir,
            install_mode,
        ))
    })();

    let (
        target_version,
        download_url,
        expected_sha,
        _safe_filename,
        expected_size,
        part_path,
        final_path,
        extracted_dir,
        install_mode,
    ) = match preflight {
        Ok(v) => v,
        Err(err) => {
            update_download_state(|s| {
                if !s.downloading {
                    s.last_error = err.clone();
                }
            });
            return Err(err);
        }
    };

    let rt_handle = tokio::runtime::Handle::try_current().map_err(|_| {
        let msg = "Background download runtime is unavailable.".to_string();
        update_download_state(|s| {
            if !s.downloading {
                s.last_error = msg.clone();
            }
        });
        msg
    })?;

    // Atomically claim the active download slot so duplicate requests never race.
    {
        let mut guard = download_state_lock()
            .lock()
            .map_err(|_| "update download state lock poisoned".to_string())?;
        if guard.downloading {
            drop(guard);
            return get_update_status(&ledger, &vault);
        }
        guard.downloading = true;
        guard.downloaded_bytes = 0;
        guard.total_bytes = expected_size;
        guard.target_version = target_version.clone();
        guard.last_error.clear();
    }

    let ledger_bg = Arc::clone(&ledger);
    rt_handle.spawn(async move {
        let state_ref = download_state_lock();
        let outcome: Result<u64, String> = async {
            let written = download_and_verify_artifact(
                &download_url,
                &expected_sha,
                expected_size,
                &part_path,
                &final_path,
                state_ref,
            )
            .await?;

            let staged_binary_str = if install_mode == "atomic_swap" {
                #[cfg(unix)]
                {
                    let arc_path = final_path.clone();
                    let ext_dir = extracted_dir.clone();
                    let bundle = tokio::task::spawn_blocking(move || {
                        extract_tarball_safely(&arc_path, &ext_dir)
                    })
                    .await
                    .map_err(|e| format!("update extraction task failed: {e}"))??;
                    bundle.sbta_live.display().to_string()
                }
                #[cfg(not(unix))]
                {
                    String::new()
                }
            } else {
                String::new()
            };

            ledger_bg.set_meta("staged_update_version", &target_version)?;
            ledger_bg.set_meta("staged_artifact_path", &final_path.display().to_string())?;
            ledger_bg.set_meta("staged_binary_path", &staged_binary_str)?;
            ledger_bg.set_meta("staged_install_mode", install_mode)?;
            Ok(written)
        }
        .await;

        match outcome {
            Ok(written) => {
                update_download_state(|s| {
                    s.downloading = false;
                    s.downloaded_bytes = written;
                    s.total_bytes = written;
                    s.last_error.clear();
                });
            }
            Err(err) => {
                let _ = fs::remove_file(&part_path);
                update_download_state(|s| {
                    s.downloading = false;
                    s.downloaded_bytes = 0;
                    s.last_error = err;
                });
            }
        }
    });

    get_update_status(&ledger, &vault)
}

fn sibling_new_path(dst: &Path) -> Result<PathBuf, String> {
    let file_name = dst
        .file_name()
        .ok_or_else(|| format!("target path has no filename: {}", dst.display()))?;
    let mut new_name = file_name.to_os_string();
    new_name.push(".new");
    Ok(dst.with_file_name(new_name))
}

fn atomic_replace_file(src: &Path, dst: &Path, executable: bool) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating target directory {}: {e}", parent.display()))?;
    }
    let swap_tmp = sibling_new_path(dst)?;
    if swap_tmp.exists() {
        let _ = fs::remove_file(&swap_tmp);
    }
    fs::copy(src, &swap_tmp).map_err(|e| {
        format!(
            "failed staging atomic swap {} -> {}: {e}",
            src.display(),
            swap_tmp.display()
        )
    })?;
    if let Ok(f) = fs::File::open(&swap_tmp) {
        let _ = f.sync_all();
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if executable { 0o755 } else { 0o644 };
        let _ = fs::set_permissions(&swap_tmp, fs::Permissions::from_mode(mode));
    }
    #[cfg(target_os = "windows")]
    {
        if executable && dst.exists() {
            let old_exe = dst.with_extension("exe.old");
            let _ = fs::remove_file(&old_exe);
            fs::rename(dst, &old_exe)
                .map_err(|e| format!("failed moving running Windows binary aside: {e}"))?;
        }
    }
    if let Err(e) = fs::rename(&swap_tmp, dst) {
        let _ = fs::remove_file(&swap_tmp);
        return Err(format!(
            "failed atomic rename into {}: {e}",
            dst.display()
        ));
    }
    Ok(())
}

fn install_optional_sibling_assets(exe_dir: &Path, bundle: &ExtractedUpdateBundle) {
    if let Some(ref infer_src) = bundle.sbta_infer {
        if is_dir_writable(exe_dir) {
            let _ = atomic_replace_file(infer_src, &exe_dir.join("sbta-infer"), true);
        }
    }
    let mut model_targets: Vec<PathBuf> = Vec::new();
    if let Some(user_models) = user_models_dir() {
        model_targets.push(user_models);
    }
    let portable_models = exe_dir.join("models");
    if portable_models.is_dir() && is_dir_writable(&portable_models) {
        model_targets.push(portable_models);
    }
    for dir in model_targets {
        if fs::create_dir_all(&dir).is_ok() && is_dir_writable(&dir) {
            if let Some(ref cmm_src) = bundle.aras_cmm {
                let _ = atomic_replace_file(cmm_src, &dir.join("aras-cmm-v1.bin"), false);
            }
            if let Some(ref jepa_src) = bundle.aras_jepa {
                let _ = atomic_replace_file(jepa_src, &dir.join("aras-jepa-v1.bin"), false);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn apply_macos_dmg_bundle_swap(dmg_path: &Path, target_bundle: &Path) -> Result<(), String> {
    let mount_dir = std::env::temp_dir().join(format!(
        "sbta-dmg-mnt-{}-{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    fs::create_dir_all(&mount_dir)
        .map_err(|e| format!("failed creating macOS mount directory: {e}"))?;

    let attach = Command::new("hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-mountpoint"])
        .arg(&mount_dir)
        .arg(dmg_path)
        .output()
        .map_err(|e| format!("failed mounting verified macOS update image: {e}"))?;
    if !attach.status.success() {
        let _ = fs::remove_dir_all(&mount_dir);
        return Err("could not mount verified macOS update image".to_string());
    }

    let swap_result = (|| -> Result<(), String> {
        let src_app = mount_dir.join("SBTA.app");
        if !src_app.is_dir() {
            return Err("verified update image is missing SBTA.app".to_string());
        }
        let parent = target_bundle
            .parent()
            .ok_or_else(|| "cannot determine parent folder of SBTA.app".to_string())?;
        let new_bundle = parent.join("SBTA.app.new");
        let old_bundle = parent.join("SBTA.app.old");
        let _ = fs::remove_dir_all(&new_bundle);
        let _ = fs::remove_dir_all(&old_bundle);

        let ditto = Command::new("ditto")
            .arg(&src_app)
            .arg(&new_bundle)
            .output()
            .map_err(|e| format!("failed staging updated SBTA.app: {e}"))?;
        if !ditto.status.success() {
            let _ = fs::remove_dir_all(&new_bundle);
            return Err("failed copying updated SBTA.app bundle".to_string());
        }

        fs::rename(target_bundle, &old_bundle)
            .map_err(|e| format!("failed moving previous SBTA.app aside: {e}"))?;
        if let Err(e) = fs::rename(&new_bundle, target_bundle) {
            let _ = fs::rename(&old_bundle, target_bundle);
            let _ = fs::remove_dir_all(&new_bundle);
            return Err(format!("failed activating updated SBTA.app: {e}"));
        }
        let _ = fs::remove_dir_all(&old_bundle);
        Ok(())
    })();

    let _ = Command::new("hdiutil")
        .args(["detach", "-force"])
        .arg(&mount_dir)
        .output();
    let _ = fs::remove_dir_all(&mount_dir);
    swap_result
}

fn launch_system_package_installer(artifact_path: &Path) -> Result<(), String> {
    if !artifact_path.is_file() {
        return Err(format!(
            "verified installer package not found: {}",
            artifact_path.display()
        ));
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(artifact_path)
            .spawn()
            .map_err(|e| format!("failed launching macOS installer package: {e}"))?;
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd")
            .args(["/C", "start", ""])
            .arg(artifact_path)
            .spawn()
            .map_err(|e| format!("failed launching Windows installer package: {e}"))?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(artifact_path)
            .spawn()
            .map_err(|e| format!("failed opening Linux installer package: {e}"))?;
        Ok(())
    }
}

fn clear_staged_update_meta(ledger: &LedgerDb) {
    let _ = ledger.set_meta("staged_update_version", "");
    let _ = ledger.set_meta("staged_artifact_path", "");
    let _ = ledger.set_meta("staged_binary_path", "");
    let _ = ledger.set_meta("staged_install_mode", "");
}

fn find_manifest_artifact_for_path<'a>(
    manifest: &'a ReleaseManifestPayload,
    artifact_path: &Path,
    exe_writable: bool,
) -> Option<&'a ReleaseArtifact> {
    if let Some(fname) = artifact_path.file_name().and_then(|n| n.to_str()) {
        if let Some(exact) = manifest
            .artifacts
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(fname))
        {
            return Some(exact);
        }
    }
    select_inapp_artifact_for_platform(
        manifest,
        std::env::consts::OS,
        std::env::consts::ARCH,
        exe_writable,
    )
}

/// Installs a previously downloaded and staged update after re-verifying the cached
/// Ed25519-signed manifest and artifact SHA-256 digest. Never mutates Vault secrets.
pub fn install_staged_update(
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<ApplyUpdateResult, String> {
    if read_download_state().downloading {
        return Err("An update download is currently in progress.".to_string());
    }

    // 1. Re-verify real cached signed manifest against active Ed25519 verifying key.
    let signed = load_and_verify_cached_manifest(ledger)?;
    let target_version = signed.payload.version.clone();

    let staged_version = ledger.get_meta("staged_update_version", "");
    let staged_artifact_str = ledger.get_meta("staged_artifact_path", "");
    let staged_mode = ledger.get_meta("staged_install_mode", "");

    if staged_version.trim().is_empty() || staged_artifact_str.trim().is_empty() {
        return Err("No staged update is ready to install. Download the update first.".to_string());
    }
    if staged_version.trim() != target_version.trim() {
        return Err(format!(
            "Staged update version ({staged_version}) does not match verified manifest ({target_version}). Please download again."
        ));
    }

    let staged_artifact_path = PathBuf::from(&staged_artifact_str);
    if !staged_artifact_path.is_file() {
        return Err(format!(
            "Staged update artifact missing on disk: {}",
            staged_artifact_path.display()
        ));
    }

    let exe_writable = current_exe_is_user_writable();
    let artifact = find_manifest_artifact_for_path(&signed.payload, &staged_artifact_path, exe_writable)
        .ok_or_else(|| "No matching artifact found in verified release manifest.".to_string())?;

    // 2. Re-verify full artifact SHA-256 against the Ed25519-signed manifest before any mutation.
    verify_file_sha256(&staged_artifact_path, &artifact.sha256)?;

    let detected_mode = determine_install_mode(artifact, std::env::consts::OS, exe_writable);
    let effective_mode = if staged_mode == detected_mode {
        detected_mode.to_string()
    } else if detected_mode != "system_package" {
        detected_mode.to_string()
    } else {
        "system_package".to_string()
    };

    // 3. Capture pre-update integrity baselines (Vault, SQLite rows, MEMO CRC32C slots).
    let prev_version = ledger.get_meta("current_version", APP_VERSION);
    let handles_before = vault.list_handles()?;
    let rows_before = ledger.total_row_count()?;
    let sleep_before = ledger.get_sleep_status()?;

    // 4. Snapshot SQLite to `.bak` before any swap or installer launch.
    let backup_path = ledger.snapshot_backup()?;

    let mut deferred_artifact_for_relaunch = String::new();
    let relaunch_required = if effective_mode == "atomic_swap" {
        // Re-extract freshly from the SHA-256-verified archive to prevent post-download tampering.
        let extracted_dir = staged_artifact_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("extracted");
        let bundle = extract_tarball_safely(&staged_artifact_path, &extracted_dir)?;
        let current_exe = capture_current_exe_path()?;
        atomic_replace_file(&bundle.sbta_live, &current_exe, true)?;
        if let Some(exe_dir) = current_exe.parent() {
            install_optional_sibling_assets(exe_dir, &bundle);
        }
        ledger.set_meta("current_version", &target_version)?;
        clear_staged_update_meta(ledger);
        update_download_state(|s| {
            s.downloading = false;
            s.downloaded_bytes = 0;
            s.total_bytes = 0;
            s.target_version.clear();
            s.last_error.clear();
        });
        true
    } else if effective_mode == "macos_bundle_swap" {
        #[cfg(target_os = "macos")]
        {
            let target_bundle = current_macos_app_bundle_writable()
                .ok_or_else(|| "SBTA.app folder is not writable for direct update.".to_string())?;
            apply_macos_dmg_bundle_swap(&staged_artifact_path, &target_bundle)?;
            ledger.set_meta("current_version", &target_version)?;
            clear_staged_update_meta(ledger);
            update_download_state(|s| {
                s.downloading = false;
                s.downloaded_bytes = 0;
                s.total_bytes = 0;
                s.target_version.clear();
                s.last_error.clear();
            });
            true
        }
        #[cfg(not(target_os = "macos"))]
        {
            launch_system_package_installer(&staged_artifact_path)?;
            false
        }
    } else if effective_mode == "windows_silent_upgrade" || effective_mode == "linux_deb_pkexec" {
        // Verified artifact stays on disk so the detached post-exit helper applies it silently
        // right after SBTA exits and releases port/file locks, then relaunches SBTA cleanly.
        deferred_artifact_for_relaunch = staged_artifact_path.display().to_string();
        clear_staged_update_meta(ledger);
        update_download_state(|s| {
            s.downloading = false;
            s.downloaded_bytes = 0;
            s.total_bytes = 0;
            s.target_version.clear();
            s.last_error.clear();
        });
        true
    } else {
        launch_system_package_installer(&staged_artifact_path)?;
        false
    };

    // 5. Post-update integrity verification (Vault secrets.enc & vault.key untouched!).
    let handles_after = vault.list_handles()?;
    let rows_after = ledger.total_row_count()?;
    let sleep_after = ledger.get_sleep_status()?;

    let vault_intact = handles_after.len() == handles_before.len()
        && handles_before
            .iter()
            .zip(handles_after.iter())
            .all(|(a, b)| a.id == b.id && a.masked_hint == b.masked_hint);
    let db_rows_intact = rows_after >= rows_before;
    let memo_slots_intact = sleep_after.total_slots == sleep_before.total_slots
        && sleep_after.memo_crc32c_hex == sleep_before.memo_crc32c_hex
        && sleep_after.web_bytes_saved_to_memo == 0;

    Ok(ApplyUpdateResult {
        ok: vault_intact && db_rows_intact && memo_slots_intact,
        previous_version: prev_version,
        new_version: target_version,
        signature_verified: true,
        backup_path: backup_path.display().to_string(),
        vault_intact,
        db_rows_intact,
        memo_slots_intact,
        vault_handles_count: handles_after.len(),
        relaunch_required,
        install_mode: effective_mode,
        staged_artifact_path: deferred_artifact_for_relaunch,
    })
}

/// Applies an Ed25519-verified update:
/// - When `req.simulate == true`, runs an isolated cryptographic + backup + integrity self-test
///   without modifying binaries on disk.
/// - When `req.simulate == false`, verifies the real cached `latest_signed_manifest_json` against
///   `active_verifying_key_hex()` and verifies artifact SHA-256 before any binary swap.
pub fn apply_verified_update(
    req: &ApplyUpdateRequest,
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<ApplyUpdateResult, String> {
    if !req.simulate {
        let explicit_staged = req
            .staged_binary_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(staged_str) = explicit_staged else {
            return install_staged_update(ledger, vault);
        };

        // Fail-closed real manifest + SHA-256 verification for explicit staged binary swaps.
        let signed = load_and_verify_cached_manifest(ledger)?;
        let target_version = signed.payload.version.clone();
        if let Some(req_ver) = req
            .target_version
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if req_ver != target_version {
                return Err(format!(
                    "Requested target version ({req_ver}) does not match verified manifest ({target_version})."
                ));
            }
        }

        let staged_path = Path::new(staged_str);
        if !staged_path.is_file() {
            return Err(format!("staged binary not found: {}", staged_path.display()));
        }

        let exe_writable = current_exe_is_user_writable();
        let artifact = find_manifest_artifact_for_path(&signed.payload, staged_path, exe_writable)
            .ok_or_else(|| "No matching artifact found in verified release manifest.".to_string())?;

        // Verify SHA-256 directly on staged_path or via the verified staged archive on disk.
        let verified_from_archive = if verify_file_sha256(staged_path, &artifact.sha256).is_ok() {
            None
        } else {
            let staged_archive_str = ledger.get_meta("staged_artifact_path", "");
            if staged_archive_str.trim().is_empty() {
                return Err(
                    "Staged binary SHA-256 does not match the signed release manifest.".to_string(),
                );
            }
            let archive_path = PathBuf::from(&staged_archive_str);
            verify_file_sha256(&archive_path, &artifact.sha256)?;
            let extracted_dir = archive_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("extracted");
            let bundle = extract_tarball_safely(&archive_path, &extracted_dir)?;
            Some(bundle)
        };

        let prev_version = ledger.get_meta("current_version", APP_VERSION);
        let handles_before = vault.list_handles()?;
        let rows_before = ledger.total_row_count()?;
        let sleep_before = ledger.get_sleep_status()?;

        let backup_path = ledger.snapshot_backup()?;
        let current_exe = capture_current_exe_path()?;

        if let Some(bundle) = verified_from_archive {
            atomic_replace_file(&bundle.sbta_live, &current_exe, true)?;
            if let Some(exe_dir) = current_exe.parent() {
                install_optional_sibling_assets(exe_dir, &bundle);
            }
        } else {
            atomic_replace_file(staged_path, &current_exe, true)?;
        }

        ledger.set_meta("current_version", &target_version)?;
        clear_staged_update_meta(ledger);

        let handles_after = vault.list_handles()?;
        let rows_after = ledger.total_row_count()?;
        let sleep_after = ledger.get_sleep_status()?;

        let vault_intact = handles_after.len() == handles_before.len()
            && handles_before
                .iter()
                .zip(handles_after.iter())
                .all(|(a, b)| a.id == b.id && a.masked_hint == b.masked_hint);
        let db_rows_intact = rows_after >= rows_before;
        let memo_slots_intact = sleep_after.total_slots == sleep_before.total_slots
            && sleep_after.memo_crc32c_hex == sleep_before.memo_crc32c_hex
            && sleep_after.web_bytes_saved_to_memo == 0;

        return Ok(ApplyUpdateResult {
            ok: vault_intact && db_rows_intact && memo_slots_intact,
            previous_version: prev_version,
            new_version: target_version,
            signature_verified: true,
            backup_path: backup_path.display().to_string(),
            vault_intact,
            db_rows_intact,
            memo_slots_intact,
            vault_handles_count: handles_after.len(),
            relaunch_required: true,
            install_mode: "atomic_swap".to_string(),
            staged_artifact_path: String::new(),
        });
    }

    // Simulation mode (`req.simulate == true`): disabled outside `#[cfg(test)]` so live
    // endpoints can never spoof `current_version` or bypass signed release verification.
    #[cfg(not(test))]
    {
        let _ = req;
        Err("Simulated updates are disabled in live mode.".to_string())
    }
    #[cfg(test)]
    {
        apply_simulated_update_inner(req.target_version.as_deref(), ledger, vault)
    }
}

/// Runs an isolated cryptographic + backup + integrity update self-test strictly inside a
/// fresh temporary directory (`std::env::temp_dir()`), never touching the user's real vault
/// or `ledger.sqlite3`.
pub fn run_isolated_update_simulation(
    target_version: Option<&str>,
) -> Result<ApplyUpdateResult, String> {
    let dir = std::env::temp_dir().join(format!(
        "sbta_update_sim_{}_{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    let vault = VaultManager::open_at(dir.clone())?;
    let ledger = LedgerDb::open(&dir)?;
    let res = apply_simulated_update_inner(target_version, &ledger, &vault);
    drop(ledger);
    drop(vault);
    let _ = fs::remove_dir_all(&dir);
    res
}

fn apply_simulated_update_inner(
    target_version: Option<&str>,
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<ApplyUpdateResult, String> {
    let prev_version = ledger.get_meta("current_version", APP_VERSION);
    let target_version = target_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| "3.0.1".to_string());

    let handles_before = vault.list_handles()?;
    let rows_before = ledger.total_row_count()?;
    let sleep_before = ledger.get_sleep_status()?;

    let backup_path = ledger.snapshot_backup()?;

    let sim_payload = ReleaseManifestPayload {
        app: "sbta-live".to_string(),
        version: target_version.clone(),
        published_at_iso: chrono::Utc::now().to_rfc3339(),
        notes: vec!["Verified atomic update envelope".to_string()],
        artifacts: vec![],
    };
    let mut seed = [0u8; 32];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut seed);
    let signed = sign_manifest_payload(sim_payload, &hex::encode(seed))?;
    let sig_verified = verify_signed_manifest(&signed, &signed.ed25519_pubkey_hex)?;
    if !sig_verified {
        return Err("Ed25519 signature verification failed".to_string());
    }

    ledger.set_meta("current_version", &target_version)?;

    let handles_after = vault.list_handles()?;
    let rows_after = ledger.total_row_count()?;
    let sleep_after = ledger.get_sleep_status()?;

    let vault_intact = handles_after.len() == handles_before.len()
        && handles_before
            .iter()
            .zip(handles_after.iter())
            .all(|(a, b)| a.id == b.id && a.masked_hint == b.masked_hint);
    let db_rows_intact = rows_after >= rows_before;
    let memo_slots_intact = sleep_after.total_slots == sleep_before.total_slots
        && sleep_after.memo_crc32c_hex == sleep_before.memo_crc32c_hex
        && sleep_after.web_bytes_saved_to_memo == 0;

    Ok(ApplyUpdateResult {
        ok: sig_verified && vault_intact && db_rows_intact && memo_slots_intact,
        previous_version: prev_version,
        new_version: target_version,
        signature_verified: sig_verified,
        backup_path: backup_path.display().to_string(),
        vault_intact,
        db_rows_intact,
        memo_slots_intact,
        vault_handles_count: handles_after.len(),
        relaunch_required: false,
        install_mode: "simulate".to_string(),
        staged_artifact_path: String::new(),
    })
}

fn spawn_detached_relaunch_helper(
    plan: &RelaunchPlan,
    exe_path: Option<&Path>,
    args: &[std::ffi::OsString],
) {
    use std::process::Stdio;
    let old_pid = std::process::id();

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let flags = DETACHED_PROCESS | CREATE_NO_WINDOW;

        match plan {
            RelaunchPlan::WindowsSilentInstaller(setup_exe) => {
                // Wait cleanly for the current SBTA PID to exit, then run Inno Setup silently
                // (no wizard UI, no reboot) which swaps binaries and auto-relaunches sbta-live.exe.
                let setup_str = setup_exe.display().to_string().replace('\'', "''");
                let ps_script = format!(
                    "try {{ Wait-Process -Id {old_pid} -Timeout 15 -ErrorAction SilentlyContinue }} catch {{}}; \
                     Start-Sleep -Milliseconds 250; \
                     Start-Process -FilePath '{setup_str}' -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/CLOSEAPPLICATIONS','/FORCECLOSEAPPLICATIONS','/SP-'"
                );
                let _ = Command::new("powershell.exe")
                    .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &ps_script])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .creation_flags(flags)
                    .spawn();
            }
            _ => {
                if let Some(exe) = exe_path {
                    let exe_str = exe.display().to_string().replace('\'', "''");
                    let ps_script = format!(
                        "try {{ Wait-Process -Id {old_pid} -Timeout 15 -ErrorAction SilentlyContinue }} catch {{}}; \
                         Start-Sleep -Milliseconds 250; \
                         Start-Process -FilePath '{exe_str}'"
                    );
                    let _ = Command::new("powershell.exe")
                        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &ps_script])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .creation_flags(flags)
                        .spawn();
                }
            }
        }
    }

    #[cfg(unix)]
    {
        match plan {
            RelaunchPlan::LinuxDebPkexec(deb_path) => {
                if let Some(exe) = exe_path {
                    // Wait for old SBTA PID to exit & free TCP port, install verified .deb via
                    // single pkexec prompt, then exec the freshly installed SBTA binary cleanly.
                    let script = "pid=$1; deb=$2; shift 2; n=0; \
                                  while kill -0 \"$pid\" 2>/dev/null && [ \"$n\" -lt 120 ]; do sleep 0.1; n=$((n+1)); done; \
                                  if pkexec dpkg -i \"$deb\"; then exec \"$@\"; fi";
                    let _ = Command::new("/bin/sh")
                        .arg("-c")
                        .arg(script)
                        .arg("_")
                        .arg(old_pid.to_string())
                        .arg(deb_path)
                        .arg(exe)
                        .args(args)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                }
            }
            RelaunchPlan::MacosAppBundleRelaunch => {
                if let Some(bundle) = exe_path.and_then(detect_macos_app_bundle_from_exe) {
                    let script = "pid=$1; app=$2; n=0; \
                                  while kill -0 \"$pid\" 2>/dev/null && [ \"$n\" -lt 120 ]; do sleep 0.1; n=$((n+1)); done; \
                                  exec open -n \"$app\"";
                    let _ = Command::new("/bin/sh")
                        .arg("-c")
                        .arg(script)
                        .arg("_")
                        .arg(old_pid.to_string())
                        .arg(bundle)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                } else if let Some(exe) = exe_path {
                    let script = "pid=$1; shift; n=0; \
                                  while kill -0 \"$pid\" 2>/dev/null && [ \"$n\" -lt 120 ]; do sleep 0.1; n=$((n+1)); done; \
                                  exec \"$@\"";
                    let _ = Command::new("/bin/sh")
                        .arg("-c")
                        .arg(script)
                        .arg("_")
                        .arg(old_pid.to_string())
                        .arg(exe)
                        .args(args)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                }
            }
            _ => {
                if let Some(exe) = exe_path {
                    // Wait until old SBTA process exits cleanly (releasing port 8795 and SQLite WAL
                    // locks) before launching the freshly swapped binary — zero port collision.
                    let script = "pid=$1; shift; n=0; \
                                  while kill -0 \"$pid\" 2>/dev/null && [ \"$n\" -lt 120 ]; do sleep 0.1; n=$((n+1)); done; \
                                  exec \"$@\"";
                    let _ = Command::new("/bin/sh")
                        .arg("-c")
                        .arg(script)
                        .arg("_")
                        .arg(old_pid.to_string())
                        .arg(exe)
                        .args(args)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                }
            }
        }
    }
}

/// Spawns a detached task that waits 450ms for the HTTP install response to flush,
/// stops the owned local AI worker cleanly, spawns a detached PID-watcher helper that waits
/// for this process to exit (releasing TCP port and file handles), and exits 0.
pub fn schedule_self_relaunch_after_install<F>(plan: RelaunchPlan, before_exit: F)
where
    F: FnOnce() + Send + 'static,
{
    let exe_path = capture_current_exe_path()
        .or_else(|_| std::env::current_exe().map(|p| strip_deleted_suffix_if_exists(&p)))
        .ok();
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();

    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(450)).await;
            before_exit();
            spawn_detached_relaunch_helper(&plan, exe_path.as_deref(), &args);
            std::process::exit(0);
        });
    } else {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(450));
            before_exit();
            spawn_detached_relaunch_helper(&plan, exe_path.as_deref(), &args);
            std::process::exit(0);
        });
    }
}

/// CLI helper used by `packaging/build_packages.sh` to sign `release-manifest.json` with Ed25519.
pub fn cli_sign_manifest(input_json: &Path, output_json: &Path, seed_hex: &str) -> Result<(), String> {
    let raw = fs::read_to_string(input_json)
        .map_err(|e| format!("failed reading {}: {e}", input_json.display()))?;
    let payload: ReleaseManifestPayload = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid manifest payload JSON: {e}"))?;
    let signed = sign_manifest_payload(payload, seed_hex)?;
    verify_signed_manifest(&signed, &signed.ed25519_pubkey_hex)?;
    let out = serde_json::to_string_pretty(&signed)
        .map_err(|e| format!("failed formatting signed manifest: {e}"))?;
    fs::write(output_json, out)
        .map_err(|e| format!("failed writing {}: {e}", output_json.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn signed_update_preserves_vault_sqlite_and_memo() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_upd_test_{}", rand::random::<u64>()));
        let vault = VaultManager::open_at(dir.clone())?;
        let ledger = LedgerDb::open(&dir)?;

        let _ = vault
            .store_secret(
                "binance",
                Some("Test Spot Key"),
                "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMnOpQrStUvWxYz01",
                None,
                false,
            )
            .await?;

        let res = apply_verified_update(
            &ApplyUpdateRequest {
                simulate: true,
                target_version: Some("3.0.1".to_string()),
                staged_binary_path: None,
            },
            &ledger,
            &vault,
        )?;
        assert!(res.ok);
        assert!(res.signature_verified);
        assert!(res.vault_intact);
        assert!(res.db_rows_intact);
        assert!(res.memo_slots_intact);
        assert_eq!(res.vault_handles_count, 1);
        assert_eq!(res.previous_version, APP_VERSION);
        assert_eq!(res.new_version, "3.0.1");
        assert!(!res.relaunch_required);
        assert_eq!(res.install_mode, "simulate");
        assert!(Path::new(&res.backup_path).exists());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn platform_artifact_selector_matches_os_and_arch() {
        let payload = ReleaseManifestPayload {
            app: "sbta-live".into(),
            version: "3.1.0".into(),
            published_at_iso: "2026-12-02T00:00:00Z".into(),
            notes: vec![],
            artifacts: vec![
                ReleaseArtifact {
                    name: "sbta_3.1.0_amd64.deb".into(),
                    os: "linux".into(),
                    arch: "x64".into(),
                    format: "deb".into(),
                    size_bytes: 100,
                    sha256: "a".into(),
                    url: "/downloads/sbta_3.1.0_amd64.deb".into(),
                },
                ReleaseArtifact {
                    name: "SBTA-3.1.0-Windows-x64-Setup.exe".into(),
                    os: "windows".into(),
                    arch: "x64".into(),
                    format: "exe".into(),
                    size_bytes: 100,
                    sha256: "b".into(),
                    url: "/downloads/SBTA-3.1.0-Windows-x64-Setup.exe".into(),
                },
                ReleaseArtifact {
                    name: "SBTA-3.1.0-macOS-arm64.dmg".into(),
                    os: "macos".into(),
                    arch: "arm64".into(),
                    format: "dmg".into(),
                    size_bytes: 100,
                    sha256: "c".into(),
                    url: "/downloads/SBTA-3.1.0-macOS-arm64.dmg".into(),
                },
                ReleaseArtifact {
                    name: "SBTA-3.1.0-macOS-x86_64.dmg".into(),
                    os: "macos".into(),
                    arch: "x64".into(),
                    format: "dmg".into(),
                    size_bytes: 100,
                    sha256: "d".into(),
                    url: "/downloads/SBTA-3.1.0-macOS-x86_64.dmg".into(),
                },
            ],
        };
        assert_eq!(
            select_artifact_for_platform(&payload, "windows", "x86_64").map(|a| a.name.as_str()),
            Some("SBTA-3.1.0-Windows-x64-Setup.exe")
        );
        assert_eq!(
            select_artifact_for_platform(&payload, "windows", "aarch64").map(|a| a.name.as_str()),
            Some("SBTA-3.1.0-Windows-x64-Setup.exe")
        );
        assert_eq!(
            select_artifact_for_platform(&payload, "macos", "aarch64").map(|a| a.name.as_str()),
            Some("SBTA-3.1.0-macOS-arm64.dmg")
        );
        assert_eq!(
            select_artifact_for_platform(&payload, "macos", "x86_64").map(|a| a.name.as_str()),
            Some("SBTA-3.1.0-macOS-x86_64.dmg")
        );
        assert_eq!(
            select_artifact_for_platform(&payload, "linux", "x86_64").map(|a| a.name.as_str()),
            Some("sbta_3.1.0_amd64.deb")
        );
    }

    #[tokio::test]
    async fn sha256_mismatch_fails_closed() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_sha_test_{}", rand::random::<u64>()));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

        let tampered_body = b"tampered-release-archive-bytes-not-matching-manifest";
        let expected_valid_sha = sha256_hex(b"authentic-signed-release-archive-bytes");

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| format!("bind failed: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;

        let server_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    tampered_body.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(tampered_body).await;
                let _ = sock.shutdown().await;
            }
        });

        let part_path = dir.join("sbta-linux-x64.tar.gz.part");
        let final_path = dir.join("sbta-linux-x64.tar.gz");
        let dl_state = Mutex::new(UpdateDownloadState::default());

        let url = format!("http://{addr}/downloads/sbta-linux-x64.tar.gz");
        let res = download_and_verify_artifact(
            &url,
            &expected_valid_sha,
            tampered_body.len() as u64,
            &part_path,
            &final_path,
            &dl_state,
        )
        .await;

        let _ = server_task.await;

        assert!(res.is_err(), "SHA-256 mismatch must fail closed");
        let err_msg = res.err().unwrap_or_default();
        assert!(
            err_msg.contains("SHA-256 mismatch"),
            "unexpected error message: {err_msg}"
        );
        assert!(
            !part_path.exists(),
            "partial file must be deleted on SHA-256 mismatch"
        );
        assert!(
            !final_path.exists(),
            "final artifact must never be created on SHA-256 mismatch"
        );

        // Also confirm disk verifier fails closed on mismatch and passes on exact match.
        let sample_file = dir.join("sample.bin");
        fs::write(&sample_file, b"authentic-signed-release-archive-bytes")
            .map_err(|e| e.to_string())?;
        assert!(verify_file_sha256(&sample_file, &expected_valid_sha).is_ok());
        assert!(verify_file_sha256(&sample_file, &sha256_hex(tampered_body)).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn cached_signed_manifest_verification_and_inapp_tar_preference() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_man_test_{}", rand::random::<u64>()));
        let vault = VaultManager::open_at(dir.clone())?;
        let ledger = LedgerDb::open(&dir)?;

        let payload = ReleaseManifestPayload {
            app: "sbta-live".into(),
            version: "3.9.0".into(),
            published_at_iso: "2026-12-10T12:00:00Z".into(),
            notes: vec!["Native in-app update test".into()],
            artifacts: vec![
                ReleaseArtifact {
                    name: "sbta_3.9.0_amd64.deb".into(),
                    os: "linux".into(),
                    arch: "x64".into(),
                    format: "deb".into(),
                    size_bytes: 1024,
                    sha256: sha256_hex(b"deb-x64"),
                    url: "/downloads/sbta_3.9.0_amd64.deb".into(),
                },
                ReleaseArtifact {
                    name: "sbta-linux-x64.tar.gz".into(),
                    os: "linux".into(),
                    arch: "x64".into(),
                    format: "tar.gz".into(),
                    size_bytes: 2048,
                    sha256: sha256_hex(b"tar-x64"),
                    url: "/downloads/sbta-linux-x64.tar.gz".into(),
                },
                ReleaseArtifact {
                    name: "sbta_3.9.0_arm64.deb".into(),
                    os: "linux".into(),
                    arch: "arm64".into(),
                    format: "deb".into(),
                    size_bytes: 1024,
                    sha256: sha256_hex(b"deb-arm64"),
                    url: "/downloads/sbta_3.9.0_arm64.deb".into(),
                },
                ReleaseArtifact {
                    name: "sbta-linux-arm64.tar.gz".into(),
                    os: "linux".into(),
                    arch: "arm64".into(),
                    format: "tar.gz".into(),
                    size_bytes: 2048,
                    sha256: sha256_hex(b"tar-arm64"),
                    url: "/downloads/sbta-linux-arm64.tar.gz".into(),
                },
                ReleaseArtifact {
                    name: "SBTA-3.9.0-Windows-x64-Setup.exe".into(),
                    os: "windows".into(),
                    arch: "x64".into(),
                    format: "exe".into(),
                    size_bytes: 4096,
                    sha256: sha256_hex(b"win-exe"),
                    url: "/downloads/SBTA-3.9.0-Windows-x64-Setup.exe".into(),
                },
                ReleaseArtifact {
                    name: "SBTA-3.9.0-macOS-arm64.dmg".into(),
                    os: "macos".into(),
                    arch: "arm64".into(),
                    format: "dmg".into(),
                    size_bytes: 4096,
                    sha256: sha256_hex(b"mac-dmg"),
                    url: "/downloads/SBTA-3.9.0-macOS-arm64.dmg".into(),
                },
            ],
        };

        // 1. In-app selector prefers tar.gz on Linux when exe is user-writable, native package otherwise.
        let linux_x64_writable =
            select_inapp_artifact_for_platform(&payload, "linux", "x86_64", true);
        assert_eq!(
            linux_x64_writable.map(|a| a.name.as_str()),
            Some("sbta-linux-x64.tar.gz")
        );
        assert_eq!(
            linux_x64_writable.map(|a| determine_install_mode(a, "linux", true)),
            Some("atomic_swap")
        );

        let linux_x64_root =
            select_inapp_artifact_for_platform(&payload, "linux", "x86_64", false);
        assert_eq!(
            linux_x64_root.map(|a| a.name.as_str()),
            Some("sbta_3.9.0_amd64.deb")
        );
        assert_eq!(
            linux_x64_root.map(|a| determine_install_mode(a, "linux", false)),
            Some(if pkexec_is_available() {
                "linux_deb_pkexec"
            } else {
                "system_package"
            })
        );

        assert_eq!(
            select_inapp_artifact_for_platform(&payload, "linux", "aarch64", true)
                .map(|a| a.name.as_str()),
            Some("sbta-linux-arm64.tar.gz")
        );
        assert_eq!(
            select_inapp_artifact_for_platform(&payload, "linux", "aarch64", false)
                .map(|a| a.name.as_str()),
            Some("sbta_3.9.0_arm64.deb")
        );
        assert_eq!(
            select_inapp_artifact_for_platform(&payload, "windows", "x86_64", true)
                .map(|a| a.name.as_str()),
            Some("SBTA-3.9.0-Windows-x64-Setup.exe")
        );
        assert_eq!(
            select_inapp_artifact_for_platform(&payload, "macos", "aarch64", true)
                .map(|a| a.name.as_str()),
            Some("SBTA-3.9.0-macOS-arm64.dmg")
        );

        // 2. Cached signed manifest verification succeeds with matching key and fails closed otherwise.
        let seed_hex = hex::encode([0x42u8; 32]);
        let signed = sign_manifest_payload(payload, &seed_hex)?;
        let signed_json = serde_json::to_string(&signed).map_err(|e| e.to_string())?;
        ledger.set_meta("latest_signed_manifest_json", &signed_json)?;

        let verified =
            load_and_verify_cached_manifest_with_key(&ledger, &signed.ed25519_pubkey_hex)?;
        assert_eq!(verified.payload.version, "3.9.0");

        // Wrong verifying key (pinned release key vs test key) must fail closed.
        assert!(
            load_and_verify_cached_manifest_with_key(&ledger, RELEASE_VERIFYING_KEY_HEX).is_err()
        );

        // Live apply (!simulate) must fail closed against untrusted cached manifest (no ephemeral bypass).
        let live_apply = apply_verified_update(
            &ApplyUpdateRequest {
                simulate: false,
                target_version: Some("3.9.0".into()),
                staged_binary_path: None,
            },
            &ledger,
            &vault,
        );
        assert!(
            live_apply.is_err(),
            "non-simulated update must fail closed when manifest is not signed by active key"
        );

        // Tampering with cached payload JSON must also fail closed even with the matching key.
        let tampered_json = signed_json.replace("3.9.0", "3.9.9");
        ledger.set_meta("latest_signed_manifest_json", &tampered_json)?;
        assert!(
            load_and_verify_cached_manifest_with_key(&ledger, &signed.ed25519_pubkey_hex).is_err()
        );

        // 3. Tar path-traversal validator rejects escapes and accepts clean relative entries.
        assert!(validate_tar_entry_paths(
            "sbta-3.9.0-linux-x64/\nsbta-3.9.0-linux-x64/sbta-live\nsbta-3.9.0-linux-x64/models/aras-jepa-v1.bin\n"
        )
        .is_ok());
        assert!(validate_tar_entry_paths("../evil\n").is_err());
        assert!(validate_tar_entry_paths("sbta/../../etc/passwd\n").is_err());
        assert!(validate_tar_entry_paths("/etc/passwd\n").is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_download_and_tar_extract_locates_bundle_assets() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_tar_test_{}", rand::random::<u64>()));
        let stage = dir.join("stage").join("sbta-3.9.1-linux-x64");
        fs::create_dir_all(stage.join("models")).map_err(|e| e.to_string())?;
        fs::write(stage.join("sbta-live"), b"#!/bin/sh\necho sbta-live\n")
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("sbta-infer"), b"#!/bin/sh\necho sbta-infer\n")
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("models/aras-cmm-v1.bin"), b"CMM_TEST_BYTES")
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("models/aras-jepa-v1.bin"), b"JEPA_TEST_BYTES")
            .map_err(|e| e.to_string())?;

        let src_tar = dir.join("source.tar.gz");
        let tar_status = Command::new("tar")
            .arg("-C")
            .arg(dir.join("stage"))
            .arg("-czf")
            .arg(&src_tar)
            .arg("sbta-3.9.1-linux-x64")
            .status()
            .map_err(|e| format!("failed creating test tarball: {e}"))?;
        assert!(tar_status.success(), "tar creation must succeed");

        let tar_bytes = fs::read(&src_tar).map_err(|e| e.to_string())?;
        let expected_sha = sha256_hex(&tar_bytes);
        let serve_bytes = tar_bytes.clone();

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let server_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    serve_bytes.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(&serve_bytes).await;
                let _ = sock.shutdown().await;
            }
        });

        let dl_dir = dir.join("downloads");
        let part_path = dl_dir.join("sbta-linux-x64.tar.gz.part");
        let final_path = dl_dir.join("sbta-linux-x64.tar.gz");
        let dl_state = Mutex::new(UpdateDownloadState::default());

        let url = format!("http://{addr}/downloads/sbta-linux-x64.tar.gz");
        let written = download_and_verify_artifact(
            &url,
            &expected_sha,
            tar_bytes.len() as u64,
            &part_path,
            &final_path,
            &dl_state,
        )
        .await?;
        let _ = server_task.await;

        assert_eq!(written, tar_bytes.len() as u64);
        assert!(!part_path.exists());
        assert!(final_path.is_file());
        if let Ok(g) = dl_state.lock() {
            assert_eq!(g.downloaded_bytes, tar_bytes.len() as u64);
            assert_eq!(g.total_bytes, tar_bytes.len() as u64);
        }

        let extracted_dir = dl_dir.join("extracted");
        let bundle = extract_tarball_safely(&final_path, &extracted_dir)?;
        assert!(bundle.sbta_live.is_file());
        assert!(bundle.sbta_infer.as_ref().is_some_and(|p| p.is_file()));
        assert!(bundle.aras_cmm.as_ref().is_some_and(|p| p.is_file()));
        assert!(bundle.aras_jepa.as_ref().is_some_and(|p| p.is_file()));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn seamless_inapp_install_modes_cover_all_desktop_platforms() {
        let mk = |name: &str, os: &str, format: &str| ReleaseArtifact {
            name: name.into(),
            os: os.into(),
            arch: "x64".into(),
            format: format.into(),
            size_bytes: 1024,
            sha256: "a".repeat(64),
            url: format!("/downloads/{name}"),
        };

        assert_eq!(
            determine_install_mode_with_caps(
                &mk("sbta-linux-x64.tar.gz", "linux", "tar.gz"),
                "linux",
                true,
                true,
                false
            ),
            "atomic_swap"
        );
        assert_eq!(
            determine_install_mode_with_caps(
                &mk("sbta_3.2.7_amd64.deb", "linux", "deb"),
                "linux",
                false,
                true,
                false
            ),
            "linux_deb_pkexec"
        );
        assert_eq!(
            determine_install_mode_with_caps(
                &mk("SBTA-3.2.7-Windows-x64-Setup.exe", "windows", "exe"),
                "windows",
                false,
                false,
                false
            ),
            "windows_silent_upgrade"
        );
        assert_eq!(
            determine_install_mode_with_caps(
                &mk("SBTA-3.2.7-macOS-arm64.dmg", "macos", "dmg"),
                "macos",
                false,
                false,
                true
            ),
            "macos_bundle_swap"
        );
        assert_eq!(
            detect_macos_app_bundle_from_exe(Path::new("/Applications/SBTA.app/Contents/MacOS/sbta-live")),
            Some(PathBuf::from("/Applications/SBTA.app"))
        );

        let win_res = ApplyUpdateResult {
            ok: true,
            previous_version: "3.2.6".into(),
            new_version: "3.2.7".into(),
            signature_verified: true,
            backup_path: "/tmp/bak".into(),
            vault_intact: true,
            db_rows_intact: true,
            memo_slots_intact: true,
            vault_handles_count: 1,
            relaunch_required: true,
            install_mode: "windows_silent_upgrade".into(),
            staged_artifact_path: "C:\\Users\\demo\\Setup.exe".into(),
        };
        assert_eq!(
            relaunch_plan_from_result(&win_res),
            RelaunchPlan::WindowsSilentInstaller(PathBuf::from("C:\\Users\\demo\\Setup.exe"))
        );
    }
}
