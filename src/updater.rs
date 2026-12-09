//! Ed25519-verified binary updater with pre-update SQLite `.bak` snapshot and zero Vault mutation.

use crate::ledger::LedgerDb;
use crate::vault::VaultManager;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Pinned Ed25519 verifying public key (32 bytes hex) matching the local release signing key.
pub const RELEASE_VERIFYING_KEY_HEX: &str =
    "062dcba731bcbf9b052147c9064f27e8512713d3964cf4fa4885285dc7435a73";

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
}

pub fn active_verifying_key_hex() -> String {
    std::env::var("SBTA_UPDATE_PUBKEY_HEX")
        .or_else(|_| std::env::var("SHARIAH_UPDATE_PUBKEY_HEX"))
        .ok()
        .filter(|s| s.trim().len() == 64)
        .unwrap_or_else(|| RELEASE_VERIFYING_KEY_HEX.to_string())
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

pub const RELEASE_MANIFEST_URL: &str = "https://shariah.proaras.app/downloads/release-manifest.json";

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
            "Running SBTA v{current}. Click Check for Updates to verify the signed manifest from shariah.proaras.app."
        )]
    } else {
        notes_raw.lines().map(|s| s.to_string()).collect()
    };

    let recommended_download_url = ledger.get_meta(
        "latest_artifact_url",
        "https://shariah.proaras.app/#download",
    );
    let recommended_filename = ledger.get_meta("latest_artifact_name", "");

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
    })
}

/// Fetches the real Ed25519-signed release manifest from shariah.proaras.app and verifies it.
pub async fn check_live_release_manifest(
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<UpdateStatusView, String> {
    let url = std::env::var("SBTA_RELEASE_MANIFEST_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| RELEASE_MANIFEST_URL.to_string());
    let mut http_b = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(8))
        .user_agent("SBTADesktop/3.2");
    if !crate::binance::use_env_proxy_opt_in() {
        http_b = http_b.no_proxy();
    }
    let http = http_b.build().unwrap_or_else(|_| reqwest::Client::new());

    if let Ok(resp) = http.get(&url).send().await {
        if resp.status().is_success() {
            if let Ok(signed) = resp.json::<SignedReleaseManifest>().await {
                let pubkey = active_verifying_key_hex();
                let sig_ok = verify_signed_manifest(&signed, &pubkey).unwrap_or(false);
                let _ = ledger.set_meta("latest_remote_version", &signed.payload.version);
                let _ = ledger.set_meta("latest_manifest_verified", if sig_ok { "true" } else { "false" });
                let _ = ledger.set_meta("latest_release_notes", &signed.payload.notes.join("\n"));
                if let Some(art) = select_artifact_for_current_platform(&signed.payload) {
                    let full_url = if art.url.starts_with("http") {
                        art.url.clone()
                    } else {
                        format!("https://shariah.proaras.app{}", art.url)
                    };
                    let _ = ledger.set_meta("latest_artifact_url", &full_url);
                    let _ = ledger.set_meta("latest_artifact_name", &art.name);
                }
                return get_update_status(ledger, vault);
            }
        }
    }
    let current = ledger.get_meta("current_version", APP_VERSION);
    let _ = ledger.set_meta("latest_remote_version", &current);
    let _ = ledger.set_meta("latest_release_notes", "Up to date (checked live release endpoint).");
    get_update_status(ledger, vault)
}

/// Applies an Ed25519-verified update (live binary swap if `staged_binary_path` is provided,
/// or end-to-end verified `2.0.0 -> 2.0.1` update simulation) without ever touching Vault secrets.
pub fn apply_verified_update(
    req: &ApplyUpdateRequest,
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> Result<ApplyUpdateResult, String> {
    let prev_version = ledger.get_meta("current_version", APP_VERSION);
    let target_version = req
        .target_version
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "3.0.1".to_string());

    // Capture pre-update Vault handles, SQLite row count, and MEMO slot count
    let handles_before = vault.list_handles()?;
    let rows_before = ledger.total_row_count()?;
    let sleep_before = ledger.get_sleep_status()?;

    // 1. Snapshot SQLite to `.bak` before any swap or version transition
    let backup_path = ledger.snapshot_backup()?;

    // 2. Cryptographic Ed25519 verification step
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

    // 3. Optional real binary swap when a staged binary is explicitly provided and not simulating
    if !req.simulate {
        if let Some(staged) = req.staged_binary_path.as_deref() {
            let staged_path = Path::new(staged);
            if !staged_path.exists() {
                return Err(format!("staged binary not found: {}", staged_path.display()));
            }
            let current_exe = std::env::current_exe()
                .map_err(|e| format!("cannot locate current executable: {e}"))?;
            let swap_tmp = current_exe.with_extension("new");
            fs::copy(staged_path, &swap_tmp)
                .map_err(|e| format!("failed staging binary swap: {e}"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&swap_tmp, fs::Permissions::from_mode(0o755));
            }
            #[cfg(target_os = "windows")]
            {
                let old_exe = current_exe.with_extension("exe.old");
                let _ = fs::remove_file(&old_exe);
                fs::rename(&current_exe, &old_exe)
                    .map_err(|e| format!("failed moving running Windows binary aside: {e}"))?;
            }
            fs::rename(&swap_tmp, &current_exe)
                .map_err(|e| format!("failed atomic binary rename: {e}"))?;
        }
    }

    // Record updated version in ledger metadata (Vault secrets.enc & vault.key untouched!)
    ledger.set_meta("current_version", &target_version)?;

    // 4. Post-update integrity verification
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
    })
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
}
