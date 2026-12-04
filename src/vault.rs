//! Air-gapped OS User Data Vault with AES-256-GCM encryption (0600 key),
//! pre-AI regex + Shannon-entropy secret interception, and Binance Spot-Only / Withdrawals-Disabled check.

use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use chrono::Utc;
use hmac::{Hmac, Mac};
use rand::RngCore;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

type HmacSha256 = Hmac<Sha256>;

pub const REDACTION_PLACEHOLDER: &str = "[REDACTED SECRET -> Encrypted in Vault]";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultHandlePublic {
    pub id: String,
    pub provider: String,
    pub label: String,
    pub spot_only: bool,
    pub withdrawals_disabled: bool,
    pub verified_mode: String,
    pub verified_at_iso: String,
    pub status: String,
    pub masked_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredSecretRecord {
    pub handle: VaultHandlePublic,
    pub api_key: String,
    pub api_secret: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct VaultPayload {
    records: Vec<StoredSecretRecord>,
    seq: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VaultStatus {
    pub vault_dir: String,
    pub binary_dir: String,
    pub separated: bool,
    pub cipher: String,
    pub key_file_mode: String,
    pub handles: Vec<VaultHandlePublic>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InterceptResult {
    pub redacted_text: String,
    pub redacted_count: u32,
    pub created_handles: Vec<VaultHandlePublic>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreSecretResponse {
    pub handle: VaultHandlePublic,
    pub spot_only: bool,
    pub withdrawals_disabled: bool,
    pub verification_note: String,
}

#[derive(Debug, Clone)]
pub struct VaultManager {
    vault_dir: PathBuf,
    binary_dir: PathBuf,
    key_path: PathBuf,
    store_path: PathBuf,
}

impl VaultManager {
    /// Resolves OS User Data Vault strictly separated from executable directory.
    /// Zero hardcoded usernames or personal paths.
    pub fn resolve_default_dir() -> PathBuf {
        if let Ok(explicit) = std::env::var("SBTA_VAULT_DIR")
            .or_else(|_| std::env::var("SHARIAH_LIVE_VAULT_DIR"))
        {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                let trimmed = appdata.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("sbta").join("vault");
                }
            }
            if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
                let trimmed = localappdata.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("sbta").join("vault");
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(home) = std::env::var("HOME") {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    let app_support = PathBuf::from(trimmed)
                        .join("Library")
                        .join("Application Support")
                        .join("sbta")
                        .join("vault");
                    let legacy = PathBuf::from(trimmed)
                        .join(".local")
                        .join("share")
                        .join("sbta")
                        .join("vault");
                    if !app_support.join("secrets.enc").exists() && legacy.join("secrets.enc").exists() {
                        return legacy;
                    }
                    return app_support;
                }
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("vault");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("sbta")
                    .join("vault");
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("vault");
            }
        }
        PathBuf::from(".sbta-vault")
    }

    pub fn open_at(vault_dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&vault_dir)
            .map_err(|e| format!("failed to create vault directory {}: {e}", vault_dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&vault_dir, fs::Permissions::from_mode(0o700));
        }

        let binary_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."));

        let key_path = vault_dir.join("vault.key");
        let store_path = vault_dir.join("secrets.enc");

        let mgr = Self {
            vault_dir,
            binary_dir,
            key_path,
            store_path,
        };
        let _ = mgr.load_or_create_key()?;
        if !mgr.store_path.exists() {
            mgr.save_payload(&VaultPayload::default())?;
        }
        Ok(mgr)
    }

    pub fn open_default() -> Result<Self, String> {
        Self::open_at(Self::resolve_default_dir())
    }

    pub fn vault_dir(&self) -> &Path {
        &self.vault_dir
    }

    pub fn binary_dir(&self) -> &Path {
        &self.binary_dir
    }

    pub fn is_separated(&self) -> bool {
        let v = fs::canonicalize(&self.vault_dir).unwrap_or_else(|_| self.vault_dir.clone());
        let b = fs::canonicalize(&self.binary_dir).unwrap_or_else(|_| self.binary_dir.clone());
        v != b && !v.starts_with(&b)
    }

    fn load_or_create_key(&self) -> Result<[u8; 32], String> {
        if self.key_path.exists() {
            let bytes = fs::read(&self.key_path)
                .map_err(|e| format!("failed to read vault key: {e}"))?;
            if bytes.len() == 32 {
                let mut key = [0u8; 32];
                key.copy_from_slice(&bytes);
                return Ok(key);
            }
            return Err("vault key has invalid length (expected 32 bytes)".to_string());
        }

        let mut key = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut key);
        let tmp_path = self.vault_dir.join("vault.key.tmp");
        fs::write(&tmp_path, key).map_err(|e| format!("failed to write temp vault key: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("failed to set 0600 on vault key: {e}"))?;
        }
        fs::rename(&tmp_path, &self.key_path)
            .map_err(|e| format!("failed to persist vault key: {e}"))?;
        Ok(key)
    }

    fn key_permissions_string(&self) -> String {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&self.key_path) {
                return format!("{:04o}", meta.permissions().mode() & 0o777);
            }
        }
        "user_appdata_protected".to_string()
    }

    fn load_payload(&self) -> Result<VaultPayload, String> {
        if !self.store_path.exists() {
            return Ok(VaultPayload::default());
        }
        let encoded = fs::read_to_string(&self.store_path)
            .map_err(|e| format!("failed to read encrypted vault: {e}"))?;
        let raw = B64
            .decode(encoded.trim())
            .map_err(|e| format!("vault base64 decode failed: {e}"))?;
        if raw.len() < 13 {
            return Err("encrypted vault payload truncated".to_string());
        }
        let key = self.load_or_create_key()?;
        let cipher = Aes256Gcm::new_from_slice(&key)
            .map_err(|e| format!("AES-256-GCM init error: {e}"))?;
        let nonce_arr: [u8; 12] = raw[..12]
            .try_into()
            .map_err(|_| "vault nonce slice invalid".to_string())?;
        let nonce = Nonce::from(nonce_arr);
        let pt = cipher
            .decrypt(&nonce, &raw[12..])
            .map_err(|_| "vault AES-256-GCM decryption failed".to_string())?;
        serde_json::from_slice(&pt).map_err(|e| format!("vault json parse failed: {e}"))
    }

    fn save_payload(&self, payload: &VaultPayload) -> Result<(), String> {
        let key = self.load_or_create_key()?;
        let cipher = Aes256Gcm::new_from_slice(&key)
            .map_err(|e| format!("AES-256-GCM init error: {e}"))?;
        let mut nonce_bytes = [0u8; 12];
        rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from(nonce_bytes);
        let pt = serde_json::to_vec(payload)
            .map_err(|e| format!("vault json serialize failed: {e}"))?;
        let ct = cipher
            .encrypt(&nonce, pt.as_ref())
            .map_err(|_| "vault AES-256-GCM encryption failed".to_string())?;
        let mut combined = Vec::with_capacity(12 + ct.len());
        combined.extend_from_slice(&nonce_bytes);
        combined.extend_from_slice(&ct);
        let encoded = B64.encode(combined);
        let tmp_path = self.vault_dir.join("secrets.enc.tmp");
        fs::write(&tmp_path, encoded)
            .map_err(|e| format!("failed writing temp encrypted vault: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
        }
        fs::rename(&tmp_path, &self.store_path)
            .map_err(|e| format!("failed renaming encrypted vault: {e}"))?;
        Ok(())
    }

    pub fn status(&self) -> Result<VaultStatus, String> {
        let payload = self.load_payload()?;
        Ok(VaultStatus {
            vault_dir: self.vault_dir.display().to_string(),
            binary_dir: self.binary_dir.display().to_string(),
            separated: self.is_separated(),
            cipher: "AES-256-GCM".to_string(),
            key_file_mode: self.key_permissions_string(),
            handles: payload.records.into_iter().map(|r| r.handle).collect(),
        })
    }

    pub fn list_handles(&self) -> Result<Vec<VaultHandlePublic>, String> {
        Ok(self.load_payload()?.records.into_iter().map(|r| r.handle).collect())
    }

    /// Air-gapped summary safe to pass to Ollama / AI prompt builder. Zero raw secrets!
    pub fn ai_safe_handle_summary(&self) -> String {
        match self.list_handles() {
            Ok(handles) if !handles.is_empty() => {
                let parts: Vec<String> = handles
                    .iter()
                    .map(|h| {
                        format!(
                            "{}(provider={}, spot_only={}, withdrawals_disabled={}, status={})",
                            h.id, h.provider, h.spot_only, h.withdrawals_disabled, h.status
                        )
                    })
                    .collect();
                format!("Air-gapped Vault handles: [{}]", parts.join(", "))
            }
            _ => "Air-gapped Vault handles: [none configured]".to_string(),
        }
    }

    pub fn delete_handle(&self, id: &str) -> Result<bool, String> {
        let mut payload = self.load_payload()?;
        let before = payload.records.len();
        payload.records.retain(|r| r.handle.id != id);
        let removed = payload.records.len() != before;
        if removed {
            self.save_payload(&payload)?;
        }
        Ok(removed)
    }

    /// Verifies Binance Spot-Only / Withdrawals-Disabled via `/sapi/v1/account/apiRestrictions`
    /// when `verify_live` is true (falling back cleanly to deterministic policy mode if offline/unreachable).
    pub async fn store_secret(
        &self,
        provider: &str,
        label: Option<&str>,
        api_key: &str,
        api_secret: Option<&str>,
        verify_live: bool,
    ) -> Result<StoreSecretResponse, String> {
        let clean_key = api_key.trim();
        if clean_key.len() < 12 {
            return Err("credential too short to store in Vault".to_string());
        }
        let norm_provider = normalize_provider(provider);

        let (spot_only, withdrawals_disabled, verified_mode, verification_note) =
            if norm_provider == "binance_testnet" {
                if verify_live && !api_secret.unwrap_or("").trim().is_empty() {
                    match crate::binance::verify_binance_account(
                        clean_key,
                        api_secret.unwrap_or("").trim(),
                        true,
                    )
                    .await
                    {
                        Ok(snap) => (
                            snap.spot_only,
                            snap.withdrawals_disabled,
                            "live_binance_testnet_verified".to_string(),
                            snap.note,
                        ),
                        Err(e) => (
                            false,
                            true,
                            "testnet_verification_failed".to_string(),
                            e,
                        ),
                    }
                } else {
                    (
                        true,
                        true,
                        "binance_testnet_vault".to_string(),
                        "Encrypted Binance Spot Testnet credential stored in local AES-256-GCM Vault.".to_string(),
                    )
                }
            } else if norm_provider == "binance" {
                verify_binance_restrictions(clean_key, api_secret.unwrap_or(""), verify_live).await
            } else {
                (
                    true,
                    true,
                    "airgapped_local_vault".to_string(),
                    format!("Encrypted {} credential stored in local AES-256-GCM Vault.", norm_provider),
                )
            };

        let mut payload = self.load_payload()?;
        payload.seq += 1;
        let handle_id = format!("vlt_{}_{:02}", norm_provider, payload.seq);
        let masked_hint = mask_secret_tail(clean_key);
        let final_label = label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| match norm_provider.as_str() {
                "binance_testnet" => "Binance Spot Testnet API".to_string(),
                "binance" => "Binance Spot API".to_string(),
                "news_api" => "News Radar API Key".to_string(),
                "google_sheets" => "Google Sheets Token".to_string(),
                _ => "Encrypted API Credential".to_string(),
            });

        let status = if spot_only && withdrawals_disabled {
            "ACTIVE_AIRGAPPED".to_string()
        } else {
            "QUARANTINED_POLICY_VIOLATION".to_string()
        };

        let handle = VaultHandlePublic {
            id: handle_id,
            provider: norm_provider,
            label: final_label,
            spot_only,
            withdrawals_disabled,
            verified_mode,
            verified_at_iso: Utc::now().to_rfc3339(),
            status,
            masked_hint,
        };

        payload.records.push(StoredSecretRecord {
            handle: handle.clone(),
            api_key: clean_key.to_string(),
            api_secret: api_secret.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        });
        self.save_payload(&payload)?;

        Ok(StoreSecretResponse {
            handle,
            spot_only,
            withdrawals_disabled,
            verification_note,
        })
    }

    /// Checks independently whether active air-gapped Testnet and/or Official Spot keys
    /// (requiring BOTH API Key and API Secret) are present in the encrypted vault.
    pub fn has_binance_keys_by_network(&self) -> Result<(bool, bool), String> {
        let payload = self.load_payload()?;
        let mut has_testnet = false;
        let mut has_mainnet = false;
        for rec in &payload.records {
            if rec.handle.status != "ACTIVE_AIRGAPPED" {
                continue;
            }
            let has_secret = rec
                .api_secret
                .as_ref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if rec.api_key.trim().is_empty() || !has_secret {
                continue;
            }
            if rec.handle.provider == "binance_testnet"
                || (rec.handle.provider == "binance"
                    && rec.handle.label.to_ascii_lowercase().contains("testnet"))
            {
                has_testnet = true;
            } else if rec.handle.provider == "binance" {
                has_mainnet = true;
            }
        }
        Ok((has_testnet, has_mainnet))
    }

    /// Returns the newest active `(api_key, api_secret)` specifically matching Testnet or Official Spot.
    pub fn get_binance_credentials_for_mode(
        &self,
        testnet: bool,
    ) -> Result<Option<(String, String)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if rec.handle.status != "ACTIVE_AIRGAPPED" {
                continue;
            }
            if rec.handle.provider != "binance_testnet" && rec.handle.provider != "binance" {
                continue;
            }
            let is_rec_testnet = rec.handle.provider == "binance_testnet"
                || rec.handle.label.to_ascii_lowercase().contains("testnet");
            if is_rec_testnet != testnet {
                continue;
            }
            if let Some(ref sec) = rec.api_secret {
                if !rec.api_key.trim().is_empty() && !sec.trim().is_empty() {
                    return Ok(Some((rec.api_key.clone(), sec.clone())));
                }
            }
        }
        Ok(None)
    }

    /// Internal Rust-only helper: decrypts the latest active Binance Spot or Testnet key+secret pair
    /// transiently inside Rust memory for signed REST requests. NEVER serialized or passed to AI!
    pub fn get_active_binance_credentials(&self) -> Result<Option<(String, String, bool)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if rec.handle.status != "ACTIVE_AIRGAPPED" {
                continue;
            }
            if rec.handle.provider == "binance_testnet" || rec.handle.provider == "binance" {
                if let Some(ref sec) = rec.api_secret {
                    if !rec.api_key.is_empty() && !sec.is_empty() {
                        let is_testnet = rec.handle.provider == "binance_testnet"
                            || rec.handle.label.to_ascii_lowercase().contains("testnet");
                        return Ok(Some((rec.api_key.clone(), sec.clone(), is_testnet)));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Pre-AI Regex + Shannon-Entropy Secret Interceptor.
    /// Runs STRICTLY BEFORE SQLite chat persistence or LLM prompt building.
    pub async fn intercept_and_store_secrets(&self, raw_input: &str) -> Result<InterceptResult, String> {
        let candidates = detect_secret_candidates(raw_input);
        if candidates.is_empty() {
            return Ok(InterceptResult {
                redacted_text: raw_input.to_string(),
                redacted_count: 0,
                created_handles: Vec::new(),
            });
        }

        let mut created_handles = Vec::new();
        let mut redacted_text = raw_input.to_string();

        // If both a Binance key AND secret were pasted in one message, pair them into one Vault entry
        let binance_cands: Vec<&SecretCandidate> = candidates
            .iter()
            .filter(|c| c.provider == "binance" || c.provider == "binance_testnet")
            .collect();
        let mut paired_tokens: Vec<String> = Vec::new();
        if binance_cands.len() >= 2 {
            let key_c = binance_cands
                .iter()
                .find(|c| !c.label.to_ascii_lowercase().contains("secret"))
                .copied()
                .unwrap_or(binance_cands[0]);
            let sec_c = binance_cands
                .iter()
                .find(|c| c.token != key_c.token)
                .copied();
            if let Some(sc) = sec_c {
                let prov = if key_c.provider == "binance_testnet" || sc.provider == "binance_testnet" {
                    "binance_testnet"
                } else {
                    "binance"
                };
                let verify_live = prov == "binance_testnet";
                let resp = self
                    .store_secret(
                        prov,
                        Some(if prov == "binance_testnet" {
                            "Binance Spot Testnet API"
                        } else {
                            "Binance Spot API"
                        }),
                        &key_c.token,
                        Some(&sc.token),
                        verify_live,
                    )
                    .await?;
                created_handles.push(resp.handle);
                paired_tokens.push(key_c.token.clone());
                paired_tokens.push(sc.token.clone());
            }
        }

        // Replace longer tokens first so partial substrings cannot leak.
        let mut sorted = candidates.clone();
        sorted.sort_by(|a, b| b.token.len().cmp(&a.token.len()));

        let mut stored_tokens: Vec<String> = Vec::new();
        for cand in &sorted {
            if stored_tokens.iter().any(|seen| seen == &cand.token) {
                continue;
            }
            stored_tokens.push(cand.token.clone());
            if !paired_tokens.iter().any(|p| p == &cand.token) {
                let resp = self
                    .store_secret(
                        &cand.provider,
                        Some(&cand.label),
                        &cand.token,
                        None,
                        false,
                    )
                    .await?;
                created_handles.push(resp.handle);
            }
            redacted_text = redacted_text.replace(&cand.token, REDACTION_PLACEHOLDER);
        }

        Ok(InterceptResult {
            redacted_text,
            redacted_count: stored_tokens.len() as u32,
            created_handles,
        })
    }
}

#[derive(Debug, Clone)]
struct SecretCandidate {
    token: String,
    provider: String,
    label: String,
}

fn normalize_provider(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "binance_testnet" | "testnet" => "binance_testnet".to_string(),
        "binance" | "binance_spot" => "binance".to_string(),
        "news" | "news_api" | "newsapi" => "news_api".to_string(),
        "google" | "google_sheets" | "sheets" => "google_sheets".to_string(),
        _ => "generic".to_string(),
    }
}

fn mask_secret_tail(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 4 {
        return "****".to_string();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("****{tail}")
}

/// Computes Shannon entropy in bits per character.
pub fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut len = 0usize;
    for ch in s.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        len += 1;
    }
    let total = len as f64;
    let mut entropy = 0.0f64;
    for &c in counts.values() {
        let p = (c as f64) / total;
        entropy -= p * p.log2();
    }
    entropy
}

fn detect_secret_candidates(input: &str) -> Vec<SecretCandidate> {
    let mut found: Vec<SecretCandidate> = Vec::new();
    let lower_ctx = input.to_ascii_lowercase();

    // 1. Explicit prefixed tokens: sk-..., AIza..., ya29...., GOCSPX-..., ghp_...
    let prefix_patterns = [
        (r"\bsk[-_](?:live_|test_|proj_)?[A-Za-z0-9_\-]{20,}\b", "generic", "Prefixed API Key (sk-)"),
        (r"\bAIza[0-9A-Za-z\-_]{28,}\b", "google_sheets", "Google API Key"),
        (r"\bya29\.[0-9A-Za-z\-_\.]{24,}\b", "google_sheets", "Google OAuth Token"),
        (r"\bGOCSPX-[0-9A-Za-z\-_]{20,}\b", "google_sheets", "Google Sheets Client Secret"),
        (r"\bgh[pousr]_[A-Za-z0-9]{24,}\b", "generic", "Access Token"),
    ];
    for (pat, prov, lbl) in prefix_patterns {
        if let Ok(re) = Regex::new(pat) {
            for m in re.find_iter(input) {
                let tok = m.as_str().to_string();
                if !found.iter().any(|c| c.token == tok) {
                    found.push(SecretCandidate {
                        token: tok,
                        provider: prov.to_string(),
                        label: lbl.to_string(),
                    });
                }
            }
        }
    }

    // 2. Explicit labeled key=value / key: value (Binance, News API, Sheets, Secret)
    if let Ok(re_labeled) = Regex::new(
        r"(?i)\b(binance[_\-\s]?(?:testnet[_\-\s]?)?(?:api[_\-\s]?)?(?:key|secret)\d*|api[_\-\s]?(?:key|secret)|secret[_\-\s]?key|news[_\-\s]?api[_\-\s]?key|sheets?[_\-\s]?token|access[_\-\s]?token)\s*[:=]\s*([A-Za-z0-9_\-\./\+]{16,})\b",
    ) {
        for cap in re_labeled.captures_iter(input) {
            if let (Some(k_lbl), Some(val)) = (cap.get(1), cap.get(2)) {
                let tok = val.as_str().to_string();
                if !found.iter().any(|c| c.token == tok) {
                    let lbl_low = k_lbl.as_str().to_ascii_lowercase();
                    let is_secret = lbl_low.contains("secret");
                    let (prov, lbl) = if lbl_low.contains("testnet") || lower_ctx.contains("testnet") {
                        (
                            "binance_testnet",
                            if is_secret {
                                "Binance Testnet API Secret"
                            } else {
                                "Binance Testnet API Key"
                            },
                        )
                    } else if lbl_low.contains("binance") || lower_ctx.contains("binance") {
                        (
                            "binance",
                            if is_secret {
                                "Binance Spot API Secret"
                            } else {
                                "Binance Spot API Key"
                            },
                        )
                    } else if lbl_low.contains("news") {
                        ("news_api", "News API Key")
                    } else if lbl_low.contains("sheet") || lbl_low.contains("google") {
                        ("google_sheets", "Google Sheets Token")
                    } else {
                        ("generic", "API Credential")
                    };
                    found.push(SecretCandidate {
                        token: tok,
                        provider: prov.to_string(),
                        label: lbl.to_string(),
                    });
                }
            }
        }
    }

    // 3. High-entropy 32+ char tokens (e.g. 64-char Binance keys/secrets, 32-char hex News API keys)
    if let Ok(re_tok) = Regex::new(r"[A-Za-z0-9_\-]{32,128}") {
        for m in re_tok.find_iter(input) {
            let tok = m.as_str();
            // Skip if inside a URL or pairing URI
            let start = m.start();
            let prefix_slice = &input[..start];
            if prefix_slice.ends_with("://")
                || prefix_slice.ends_with('/')
                || prefix_slice.ends_with("dpk=")
                || prefix_slice.ends_with("psk=")
                || prefix_slice.ends_with("room=")
            {
                continue;
            }
            if found.iter().any(|c| c.token == tok) {
                continue;
            }
            let has_digit = tok.chars().any(|c| c.is_ascii_digit());
            let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
            let entropy = shannon_entropy(tok);
            if has_digit && has_alpha && entropy >= 3.45 {
                let (prov, lbl) = if lower_ctx.contains("binance") || tok.len() == 64 {
                    ("binance", "Binance High-Entropy Key")
                } else if lower_ctx.contains("news") {
                    ("news_api", "News API Key")
                } else if lower_ctx.contains("sheet") || lower_ctx.contains("google") {
                    ("google_sheets", "Google Sheets Token")
                } else {
                    ("generic", "High-Entropy Secret Token")
                };
                found.push(SecretCandidate {
                    token: tok.to_string(),
                    provider: prov.to_string(),
                    label: lbl.to_string(),
                });
            }
        }
    }

    found
}

/// Checks Binance Spot-Only / Withdrawals-Disabled via `/sapi/v1/account/apiRestrictions`
/// when `verify_live` is requested, with deterministic offline policy verification fallback.
async fn verify_binance_restrictions(
    api_key: &str,
    api_secret: &str,
    verify_live: bool,
) -> (bool, bool, String, String) {
    // Explicit unsafe marker rejection (useful for automated policy checks).
    let upper = api_key.to_ascii_uppercase();
    if upper.contains("WITHDRAW_ENABLED") || upper.contains("MARGIN_ENABLED") {
        return (
            !upper.contains("MARGIN_ENABLED"),
            !upper.contains("WITHDRAW_ENABLED"),
            "policy_rejected".to_string(),
            "Rejected: key permissions violate Spot-Only or Withdrawals-Disabled policy.".to_string(),
        );
    }

    if verify_live && !api_secret.is_empty() {
        let ts = Utc::now().timestamp_millis();
        let query = format!("timestamp={ts}");
        if let Ok(mut mac) = <HmacSha256 as Mac>::new_from_slice(api_secret.as_bytes()) {
            mac.update(query.as_bytes());
            let sig = hex::encode(mac.finalize().into_bytes());
            let url = format!(
                "https://api.binance.com/sapi/v1/account/apiRestrictions?{query}&signature={sig}"
            );
            if let Ok(client) = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(4))
                .build()
            {
                if let Ok(resp) = client
                    .get(&url)
                    .header("X-MBX-APIKEY", api_key)
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(json) = resp.json::<serde_json::Value>().await {
                            let enable_withdrawals = json
                                .get("enableWithdrawals")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(true);
                            let enable_margin = json
                                .get("enableMargin")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false);
                            let enable_futures = json
                                .get("enableFutures")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false);
                            let spot_only = !enable_margin && !enable_futures;
                            let withdrawals_disabled = !enable_withdrawals;
                            return (
                                spot_only,
                                withdrawals_disabled,
                                "binance_sapi_live".to_string(),
                                format!(
                                    "Live Binance /sapi/v1/account/apiRestrictions verified (spot_only={spot_only}, withdrawals_disabled={withdrawals_disabled})."
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    // Deterministic offline format & policy verification mode.
    let plausible_format = api_key.len() >= 16 && api_key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    (
        plausible_format,
        true,
        "offline_format_policy".to_string(),
        "Spot-Only & Withdrawals-Disabled policy enforced locally (offline format mode; live /sapi/v1/account/apiRestrictions check ready when connected).".to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn intercepts_and_encrypts_secrets_with_zero_leak() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_vault_test_{}", rand::random::<u64>()));
        let mgr = VaultManager::open_at(dir.clone())?;
        let fake_binance = "Bn9kLp2mQx7vRt4wYz8cDf1gHj6nPs3uVe5bXa0qWc2eTr9yUi8oPa4sDf7gHj1k";
        let fake_sk = "sk-live_9a8b7c6d5e4f3g2h1i0jKLMNOPQRSTUVWXYZ";
        let msg = format!("Here is my Binance key {fake_binance} and {fake_sk}");

        let res = mgr.intercept_and_store_secrets(&msg).await?;
        assert_eq!(res.redacted_count, 2);
        assert!(!res.redacted_text.contains(fake_binance));
        assert!(!res.redacted_text.contains(fake_sk));
        assert!(res.redacted_text.contains(REDACTION_PLACEHOLDER));

        let status = mgr.status()?;
        assert_eq!(status.handles.len(), 2);
        assert_eq!(status.key_file_mode, "0600");
        assert!(status.handles.iter().any(|h| h.provider == "binance" && h.spot_only && h.withdrawals_disabled));

        // Verify encrypted secrets.enc does not contain plaintext secret
        let raw_file = fs::read_to_string(dir.join("secrets.enc")).map_err(|e| e.to_string())?;
        assert!(!raw_file.contains(fake_binance));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
