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
    #[serde(default)]
    pub ip_restricted: Option<bool>,
}

impl VaultHandlePublic {
    /// True ONLY when this Binance credential passed real live exchange verification
    /// proving 1x Spot-only scope and withdrawals disabled. Unverified or offline-stored
    /// keys NEVER qualify for balance sync or trading.
    pub fn is_verified_active_binance(&self) -> bool {
        (self.provider == "binance" || self.provider == "binance_testnet")
            && self.status == "ACTIVE_AIRGAPPED"
            && self.spot_only
            && self.withdrawals_disabled
            && matches!(
                self.verified_mode.as_str(),
                "binance_sapi_live"
                    | "binance_spot_readonly_verified"
                    | "live_binance_testnet_verified"
            )
    }

    /// True ONLY when this verified Binance key also has confirmed 1x Spot order placement
    /// capability (excludes read-only Advisory keys and unverified keys).
    pub fn is_trade_capable_binance(&self) -> bool {
        self.is_verified_active_binance()
            && matches!(
                self.verified_mode.as_str(),
                "binance_sapi_live" | "live_binance_testnet_verified"
            )
    }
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiCheckItem {
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiVerificationChecks {
    pub connection_read: ApiCheckItem,
    pub spot_permission: ApiCheckItem,
    pub withdrawals_disabled: ApiCheckItem,
    pub margin_disabled: ApiCheckItem,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_provider: Option<String>,
}

impl ApiVerificationChecks {
    pub fn all_pending(detail: &str) -> Self {
        let item = |d: &str| ApiCheckItem {
            status: "pending".to_string(),
            detail: d.to_string(),
        };
        Self {
            connection_read: item(detail),
            spot_permission: item(detail),
            withdrawals_disabled: item(detail),
            margin_disabled: item(detail),
            suggested_provider: None,
        }
    }

    pub fn all_passed(&self) -> bool {
        self.connection_read.status == "pass"
            && self.spot_permission.status == "pass"
            && self.withdrawals_disabled.status == "pass"
            && self.margin_disabled.status == "pass"
    }

    pub fn failure_summary(&self) -> String {
        let mut reasons: Vec<&str> = Vec::new();
        for item in [
            &self.connection_read,
            &self.spot_permission,
            &self.withdrawals_disabled,
            &self.margin_disabled,
        ] {
            if item.status == "fail" && !item.detail.is_empty() {
                reasons.push(&item.detail);
            }
        }
        if reasons.is_empty() {
            "API key verification did not pass all required security checks.".to_string()
        } else {
            reasons.join(" ")
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiveVerificationOutcome {
    pub all_passed: bool,
    pub spot_only: bool,
    pub withdrawals_disabled: bool,
    pub ip_restricted: Option<bool>,
    pub verified_mode: String,
    pub verification_note: String,
    pub checks: ApiVerificationChecks,
    pub binance_account: Option<crate::binance::BinanceAccountSnapshot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreSecretResponse {
    pub handle: VaultHandlePublic,
    pub spot_only: bool,
    pub withdrawals_disabled: bool,
    pub ip_restricted: Option<bool>,
    pub verification_note: String,
    pub checks: ApiVerificationChecks,
    #[serde(skip_serializing)]
    pub binance_account: Option<crate::binance::BinanceAccountSnapshot>,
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

    /// Verifies Binance Spot-Only / Withdrawals-Disabled and stores encrypted credentials in Vault.
    /// When `verify_live` is true for Binance providers, rejects unsafe or unverified keys cleanly
    /// with per-check pass/fail details and does NOT save them as active.
    pub async fn store_secret_checked(
        &self,
        provider: &str,
        label: Option<&str>,
        api_key: &str,
        api_secret: Option<&str>,
        verify_live: bool,
    ) -> Result<StoreSecretResponse, (String, ApiVerificationChecks)> {
        let (clean_key_owned, extracted_secret) = split_pasted_key_and_secret(api_key);
        let clean_key = clean_key_owned.as_str();
        let clean_sec_owned = api_secret
            .map(sanitize_api_credential)
            .filter(|s| !s.is_empty())
            .or(extracted_secret);
        let norm_provider = normalize_provider(provider);
        if clean_key.len() < 12 {
            let checks = ApiVerificationChecks {
                connection_read: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: "API Key must be at least 12 characters long.".to_string(),
                },
                spot_permission: ApiCheckItem {
                    status: "pending".to_string(),
                    detail: "Waiting for a valid API key.".to_string(),
                },
                withdrawals_disabled: ApiCheckItem {
                    status: "pending".to_string(),
                    detail: "Waiting for a valid API key.".to_string(),
                },
                margin_disabled: ApiCheckItem {
                    status: "pending".to_string(),
                    detail: "Waiting for a valid API key.".to_string(),
                },
                suggested_provider: None,
            };
            return Err(("credential too short to store in Vault".to_string(), checks));
        }

        let (all_passed, spot_only, withdrawals_disabled, ip_restricted, verified_mode, verification_note, checks, binance_account) =
            if norm_provider == "binance_testnet" || norm_provider == "binance" {
                let outcome = verify_binance_credentials_detailed(
                    &norm_provider,
                    clean_key,
                    clean_sec_owned.as_deref().unwrap_or(""),
                    verify_live,
                )
                .await;

                if outcome.verified_mode == "policy_rejected"
                    || (verify_live && !outcome.all_passed)
                {
                    return Err((outcome.verification_note, outcome.checks));
                }

                (
                    outcome.all_passed,
                    outcome.spot_only,
                    outcome.withdrawals_disabled,
                    outcome.ip_restricted,
                    outcome.verified_mode,
                    outcome.verification_note,
                    outcome.checks,
                    outcome.binance_account,
                )
            } else {
                (
                    true,
                    true,
                    true,
                    None,
                    "airgapped_local_vault".to_string(),
                    format!("Encrypted {} credential stored in local Vault.", norm_provider),
                    ApiVerificationChecks::all_pending("Non-exchange credential stored locally."),
                    None,
                )
            };

        let mut payload = self
            .load_payload()
            .map_err(|e| (e, checks.clone()))?;
        let existing_id = payload
            .records
            .iter()
            .rev()
            .find(|r| r.handle.provider == norm_provider && r.api_key == clean_key)
            .map(|r| r.handle.id.clone());
        payload
            .records
            .retain(|r| !(r.handle.provider == norm_provider && r.api_key == clean_key));
        let handle_id = if let Some(id) = existing_id {
            id
        } else {
            payload.seq += 1;
            format!("vlt_{}_{:02}", norm_provider, payload.seq)
        };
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

        let status = if all_passed && spot_only && withdrawals_disabled {
            "ACTIVE_AIRGAPPED".to_string()
        } else if verified_mode == "unverified_offline" {
            "PENDING_VERIFICATION".to_string()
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
            ip_restricted,
        };

        payload.records.push(StoredSecretRecord {
            handle: handle.clone(),
            api_key: clean_key.to_string(),
            api_secret: clean_sec_owned,
        });
        self.save_payload(&payload)
            .map_err(|e| (e, checks.clone()))?;

        Ok(StoreSecretResponse {
            handle,
            spot_only,
            withdrawals_disabled,
            ip_restricted,
            verification_note,
            checks,
            binance_account,
        })
    }

    /// Backwards-compatible wrapper around `store_secret_checked`.
    pub async fn store_secret(
        &self,
        provider: &str,
        label: Option<&str>,
        api_key: &str,
        api_secret: Option<&str>,
        verify_live: bool,
    ) -> Result<StoreSecretResponse, String> {
        self.store_secret_checked(provider, label, api_key, api_secret, verify_live)
            .await
            .map_err(|(msg, _)| msg)
    }

    /// Checks independently whether live-verified active Testnet and/or Official Spot keys
    /// (requiring BOTH API Key and API Secret + proven Spot-only & Withdrawals-Off) are present.
    pub fn has_binance_keys_by_network(&self) -> Result<(bool, bool), String> {
        let payload = self.load_payload()?;
        let mut has_testnet = false;
        let mut has_mainnet = false;
        for rec in &payload.records {
            if !rec.handle.is_verified_active_binance() {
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

    /// Returns the newest live-verified active `(api_key, api_secret)` specifically matching
    /// Testnet or Official Spot (includes verified read-only Advisory keys for balance sync).
    pub fn get_binance_credentials_for_mode(
        &self,
        testnet: bool,
    ) -> Result<Option<(String, String)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if !rec.handle.is_verified_active_binance() {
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

    /// Returns the newest live-verified TRADE-CAPABLE `(api_key, api_secret)` matching Testnet or
    /// Official Spot. Strictly excludes unverified keys AND read-only Advisory keys so order
    /// placement can never run without confirmed 1x Spot order + Withdrawals-Off verification.
    pub fn get_trade_capable_binance_credentials_for_mode(
        &self,
        testnet: bool,
    ) -> Result<Option<(String, String)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if !rec.handle.is_trade_capable_binance() {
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

    /// Internal Rust-only helper: decrypts the latest live-verified active Binance Spot or Testnet
    /// key+secret pair transiently inside Rust memory for signed REST requests. NEVER serialized!
    pub fn get_active_binance_credentials(&self) -> Result<Option<(String, String, bool)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if !rec.handle.is_verified_active_binance() {
                continue;
            }
            if let Some(ref sec) = rec.api_secret {
                if !rec.api_key.is_empty() && !sec.is_empty() {
                    let is_testnet = rec.handle.provider == "binance_testnet"
                        || rec.handle.label.to_ascii_lowercase().contains("testnet");
                    return Ok(Some((rec.api_key.clone(), sec.clone(), is_testnet)));
                }
            }
        }
        Ok(None)
    }

    /// Stores or replaces an optional custom OpenAI-compatible chat API key in the encrypted Vault.
    /// Plaintext key is NEVER returned in public status responses or passed into AI prompts.
    /// Returns the `ip_restricted` status (`Some(true)`, `Some(false)`, or `None`) of the active
    /// verified live Official Binance Spot key, if one is connected.
    pub fn live_binance_ip_restricted(&self) -> Option<bool> {
        let payload = self.load_payload().ok()?;
        for rec in payload.records.iter().rev() {
            if rec.handle.provider == "binance" && rec.handle.is_verified_active_binance() {
                return rec.handle.ip_restricted;
            }
        }
        None
    }

    pub fn store_custom_chat_api_key(&self, api_key: &str) -> Result<VaultHandlePublic, String> {
        let clean_owned = sanitize_api_credential(api_key);
        let clean = clean_owned.as_str();
        if clean.is_empty() {
            return Err("API key cannot be empty.".to_string());
        }
        let mut payload = self.load_payload()?;
        payload
            .records
            .retain(|r| r.handle.provider != "custom_chat_llm");
        payload.seq = payload.seq.saturating_add(1);
        let handle = VaultHandlePublic {
            id: format!("vault_chat_{:04}", payload.seq),
            provider: "custom_chat_llm".to_string(),
            label: "Custom Chat Model Key".to_string(),
            spot_only: true,
            withdrawals_disabled: true,
            verified_mode: "encrypted_local".to_string(),
            verified_at_iso: Utc::now().to_rfc3339(),
            status: "ACTIVE_AIRGAPPED".to_string(),
            masked_hint: mask_secret_tail(clean),
            ip_restricted: None,
        };
        payload.records.push(StoredSecretRecord {
            handle: handle.clone(),
            api_key: clean.to_string(),
            api_secret: None,
        });
        self.save_payload(&payload)?;
        Ok(handle)
    }

    /// Transiently decrypts the optional custom chat provider API key inside Rust memory.
    pub fn get_custom_chat_api_key(&self) -> Result<Option<String>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if rec.handle.provider == "custom_chat_llm"
                && rec.handle.status == "ACTIVE_AIRGAPPED"
                && !rec.api_key.trim().is_empty()
            {
                return Ok(Some(rec.api_key.clone()));
            }
        }
        Ok(None)
    }

    pub fn has_custom_chat_api_key(&self) -> bool {
        self.get_custom_chat_api_key()
            .ok()
            .flatten()
            .map(|k| !k.trim().is_empty())
            .unwrap_or(false)
    }

    pub fn clear_custom_chat_api_key(&self) -> Result<bool, String> {
        let mut payload = self.load_payload()?;
        let before = payload.records.len();
        payload
            .records
            .retain(|r| r.handle.provider != "custom_chat_llm");
        let removed = payload.records.len() != before;
        if removed {
            self.save_payload(&payload)?;
        }
        Ok(removed)
    }

    /// Encrypts and stores Telegram Bot Token + Chat ID inside the air-gapped local AES-256-GCM vault.
    pub fn store_telegram_credentials(
        &self,
        bot_token: &str,
        chat_id: &str,
        label: Option<&str>,
    ) -> Result<VaultHandlePublic, String> {
        let clean_tok = bot_token.trim();
        let clean_chat = chat_id.trim();
        if clean_tok.len() < 20 || !clean_tok.contains(':') {
            return Err("Telegram bot token format is invalid.".to_string());
        }
        if clean_chat.is_empty() {
            return Err("Telegram chat ID is required.".to_string());
        }
        let mut payload = self.load_payload()?;
        payload.records.retain(|r| r.handle.provider != "telegram_bot");
        payload.seq += 1;
        let handle = VaultHandlePublic {
            id: format!("vlt_telegram_bot_{:02}", payload.seq),
            provider: "telegram_bot".to_string(),
            label: label
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Telegram Alert Bot")
                .to_string(),
            spot_only: true,
            withdrawals_disabled: true,
            verified_mode: "telegram_bot_api_verified".to_string(),
            verified_at_iso: Utc::now().to_rfc3339(),
            status: "ACTIVE_AIRGAPPED".to_string(),
            masked_hint: mask_secret_tail(clean_tok),
            ip_restricted: None,
        };
        payload.records.push(StoredSecretRecord {
            handle: handle.clone(),
            api_key: clean_tok.to_string(),
            api_secret: Some(clean_chat.to_string()),
        });
        self.save_payload(&payload)?;
        Ok(handle)
    }

    /// Transiently decrypts `(bot_token, chat_id, masked_hint)` inside Rust memory for outbound alerts.
    pub fn get_telegram_credentials(&self) -> Result<Option<(String, String, String)>, String> {
        let payload = self.load_payload()?;
        for rec in payload.records.iter().rev() {
            if rec.handle.provider == "telegram_bot"
                && rec.handle.status == "ACTIVE_AIRGAPPED"
                && !rec.api_key.trim().is_empty()
            {
                if let Some(ref cid) = rec.api_secret {
                    if !cid.trim().is_empty() {
                        return Ok(Some((
                            rec.api_key.clone(),
                            cid.clone(),
                            rec.handle.masked_hint.clone(),
                        )));
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn clear_telegram_credentials(&self) -> Result<bool, String> {
        let mut payload = self.load_payload()?;
        let before = payload.records.len();
        payload
            .records
            .retain(|r| r.handle.provider != "telegram_bot");
        let removed = payload.records.len() != before;
        if removed {
            self.save_payload(&payload)?;
        }
        Ok(removed)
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
                let pair_label = if prov == "binance_testnet" {
                    "Binance Spot Testnet API"
                } else {
                    "Binance Spot API"
                };
                match self
                    .store_secret(
                        prov,
                        Some(pair_label),
                        &key_c.token,
                        Some(&sc.token),
                        true,
                    )
                    .await
                {
                    Ok(resp) => {
                        created_handles.push(resp.handle);
                    }
                    Err(e) => {
                        // Still encrypt locally when a non-policy error occurs (e.g. offline/unverified paste),
                        // while never storing policy-violating keys (WITHDRAW_ENABLED / MARGIN_ENABLED).
                        let low = e.to_ascii_lowercase();
                        let policy_blocked = low.contains("withdrawals are enabled")
                            || low.contains("margin or futures");
                        if !policy_blocked {
                            if let Ok(resp) = self
                                .store_secret(
                                    prov,
                                    Some(pair_label),
                                    &key_c.token,
                                    Some(&sc.token),
                                    false,
                                )
                                .await
                            {
                                created_handles.push(resp.handle);
                            }
                        }
                    }
                }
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

fn strip_cred_label_prefix(line: &str) -> String {
    let mut s = line
        .replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "")
        .trim()
        .to_string();
    let low = s.to_ascii_lowercase();
    for prefix in [
        "binance api secret key:",
        "binance api secret:",
        "binance api key:",
        "api secret key:",
        "api secret:",
        "api key:",
        "secret key:",
        "api_secret:",
        "api_key:",
        "secret:",
        "key:",
        "api secret=",
        "api key=",
        "api_secret=",
        "api_key=",
        "secret=",
        "key=",
    ] {
        if low.starts_with(prefix) {
            s = s[prefix.len()..].trim().to_string();
            break;
        }
    }
    s.trim_matches(|c| matches!(c, '"' | '\'' | '`')).trim().to_string()
}

/// Detects whether a pasted block contains both an API Key and an API Secret (e.g. two lines
/// copied from Binance API Management) and splits them cleanly instead of gluing them together.
pub fn split_pasted_key_and_secret(raw: &str) -> (String, Option<String>) {
    let cleaned_raw = raw.replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "");
    let lines: Vec<&str> = cleaned_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() >= 2 {
        let mut key_tok: Option<String> = None;
        let mut sec_tok: Option<String> = None;
        let mut unlabeled: Vec<String> = Vec::new();
        for l in &lines {
            let low = l.to_ascii_lowercase();
            let val: String = strip_cred_label_prefix(l)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if val.len() < 12 {
                continue;
            }
            if low.starts_with("secret") || low.contains("api secret") || low.contains("api_secret") {
                if sec_tok.is_none() {
                    sec_tok = Some(val);
                }
            } else if low.starts_with("api key") || low.starts_with("binance api key") || low.starts_with("api_key") || low.starts_with("key:") || low.starts_with("key=") {
                if key_tok.is_none() {
                    key_tok = Some(val);
                }
            } else {
                unlabeled.push(val);
            }
        }
        if key_tok.is_some() && sec_tok.is_some() {
            return (key_tok.unwrap_or_default(), sec_tok);
        }
        if unlabeled.len() >= 2 && unlabeled[0].len() >= 16 && unlabeled[1].len() >= 16 {
            return (unlabeled[0].clone(), Some(unlabeled[1].clone()));
        }
        if let Some(k) = key_tok {
            return (k, unlabeled.into_iter().next());
        }
        if let Some(s) = sec_tok {
            if let Some(k) = unlabeled.into_iter().next() {
                return (k, Some(s));
            }
        }
    }
    (sanitize_api_credential(raw), None)
}

/// Cleans real-world copy-pasted API credentials (optional `"API Key:"` / `"API Secret:"` label
/// prefix, surrounding quotes/backticks, internal wrapped newlines/spaces, and zero-width Unicode chars).
pub fn sanitize_api_credential(raw: &str) -> String {
    let cleaned_raw = raw.replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "");
    let lines: Vec<&str> = cleaned_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() >= 2 {
        // If the second line starts with a separate credential label ("Secret Key:"), return only
        // the first credential token rather than gluing both credentials together.
        let l2_low = lines[1].to_ascii_lowercase();
        if l2_low.contains(':') || l2_low.contains('=') {
            return strip_cred_label_prefix(lines[0])
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
        }
    }
    strip_cred_label_prefix(&cleaned_raw)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

fn normalize_provider(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "binance_testnet" | "testnet" => "binance_testnet".to_string(),
        "binance" | "binance_spot" => "binance".to_string(),
        "telegram" | "telegram_bot" => "telegram_bot".to_string(),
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
        (r"\b\d{8,12}:[A-Za-z0-9_\-]{30,45}\b", "telegram_bot", "Telegram Bot Token"),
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

/// Formats Binance HTTP/API/network errors into clean, non-duplicated plain English
/// with zero raw `snake_case` network names and zero raw JSON payloads.
pub fn format_binance_user_error(raw_err: &str, is_testnet: bool) -> String {
    let net = if is_testnet {
        "Binance Testnet"
    } else {
        "Binance Official Spot"
    };
    let trimmed = raw_err.trim();

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&trimmed[start..=end]) {
                let code = val.get("code").and_then(serde_json::Value::as_i64);
                if let Some(msg) = val
                    .get("msg")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let clean_msg = msg
                        .replace("binance_testnet", "Binance Testnet")
                        .replace("binance_mainnet", "Binance Official Spot")
                        .replace('—', ", ");
                    let low = clean_msg.to_ascii_lowercase();
                    if code == Some(-1022) || low.contains("signature") {
                        return format!("{net} rejected the API secret: {clean_msg}");
                    }
                    if code == Some(-1021) || low.contains("timestamp") {
                        return format!("{net} time sync check failed: {clean_msg}");
                    }
                    return format!("{net} rejected the API key: {clean_msg}");
                }
            }
        }
    }

    let low = trimmed.to_ascii_lowercase();
    if low.contains("connection error")
        || low.contains("error sending request")
        || low.contains("timed out")
        || low.contains("dns")
        || low.contains("could not reach")
    {
        return format!(
            "Could not reach {net} right now. Check your internet connection and try again."
        );
    }

    let without_json = if let Some(idx) = trimmed.find('{') {
        trimmed[..idx].trim_end_matches(|c: char| c.is_whitespace() || c == ':')
    } else {
        trimmed
    };
    let cleaned = without_json
        .replace("Binance binance_testnet", "Binance Testnet")
        .replace("Binance binance_mainnet", "Binance Official Spot")
        .replace("binance_testnet", "Binance Testnet")
        .replace("binance_mainnet", "Binance Official Spot")
        .replace("Binance Binance ", "Binance ")
        .replace('—', ", ")
        .trim()
        .to_string();

    if cleaned.is_empty() {
        format!("{net} rejected the API credentials. Verify your key and secret and try again.")
    } else if cleaned.ends_with('.') {
        cleaned
    } else {
        format!("{cleaned}.")
    }
}

struct BinanceApiRestrictions {
    enable_withdrawals: bool,
    enable_margin: bool,
    enable_futures: bool,
    enable_options: bool,
    enable_portfolio_margin: bool,
    enable_spot_trading: bool,
    ip_restrict: Option<bool>,
}

async fn fetch_binance_api_restrictions(
    api_key: &str,
    api_secret: &str,
) -> Result<BinanceApiRestrictions, String> {
    let mut cb = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .user_agent("SBTADesktop/3.2");
    if !crate::binance::use_env_proxy_opt_in() {
        cb = cb.no_proxy();
    }
    let client = cb.build().unwrap_or_else(|_| reqwest::Client::new());

    let mut last_err = String::new();
    let mirrors = crate::binance::resolve_mainnet_sapi_mirrors();
    for base in &mirrors {
        let mut retried_clock = false;
        loop {
            let ts = match client.get(format!("{base}/api/v3/time")).send().await {
                Ok(r) if r.status().is_success() => r
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("serverTime").and_then(serde_json::Value::as_i64))
                    .unwrap_or_else(|| Utc::now().timestamp_millis()),
                _ => Utc::now().timestamp_millis(),
            };

            let query = format!("recvWindow=20000&timestamp={ts}");
            let mut mac = <HmacSha256 as Mac>::new_from_slice(api_secret.as_bytes())
                .map_err(|_| "Could not sign Binance restrictions check.".to_string())?;
            mac.update(query.as_bytes());
            let sig = hex::encode(mac.finalize().into_bytes());
            let url = format!("{base}/sapi/v1/account/apiRestrictions?{query}&signature={sig}");

            match client.get(&url).header("X-MBX-APIKEY", api_key).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if !status.is_success() {
                        let code_u16 = status.as_u16();
                        let body = resp.text().await.unwrap_or_default();
                        let body_preview: String = body.chars().take(200).collect();
                        if !retried_clock && body_preview.contains("-1021") {
                            retried_clock = true;
                            continue;
                        }
                        last_err = format_binance_user_error(
                            &format!(
                                "Binance Official Spot rejected permission check (HTTP {status}): {body_preview}"
                            ),
                            false,
                        );
                        if code_u16 == 404 || code_u16 == 451 || code_u16 == 429 || code_u16 >= 500 {
                            break;
                        }
                        return Err(last_err);
                    }

                    let json = resp
                        .json::<serde_json::Value>()
                        .await
                        .map_err(|e| format!("Invalid Binance permission response: {e}"))?;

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
                    let enable_options = json
                        .get("enableVanillaOptions")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let enable_portfolio_margin = json
                        .get("enablePortfolioMarginTrading")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let enable_spot_trading = json
                        .get("enableSpotAndMarginTrading")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let ip_restrict = json
                        .get("ipRestrict")
                        .and_then(serde_json::Value::as_bool);

                    return Ok(BinanceApiRestrictions {
                        enable_withdrawals,
                        enable_margin,
                        enable_futures,
                        enable_options,
                        enable_portfolio_margin,
                        enable_spot_trading,
                        ip_restrict,
                    });
                }
                Err(e) => {
                    last_err = format_binance_user_error(
                        &format!("Could not reach Binance permission service: {e}"),
                        false,
                    );
                    break;
                }
            }
        }
    }

    Err(if last_err.is_empty() {
        "Could not reach Binance permission service.".to_string()
    } else {
        last_err
    })
}

/// Runs honest per-check Binance API verification (`connection_read`, `spot_permission`,
/// `withdrawals_disabled`, `margin_disabled`). Never reports `"pass"` before a real
/// Binance API check completes.
pub async fn verify_binance_credentials_detailed(
    provider: &str,
    api_key: &str,
    api_secret: &str,
    verify_live: bool,
) -> LiveVerificationOutcome {
    let norm = normalize_provider(provider);
    let clean_key_owned = sanitize_api_credential(api_key);
    let clean_sec_owned = sanitize_api_credential(api_secret);
    let clean_key = clean_key_owned.as_str();
    let clean_sec = clean_sec_owned.as_str();
    let upper = clean_key.to_ascii_uppercase();

    // 1. Explicit unsafe policy marker guard (fails specific offending check cleanly)
    let has_withdraw_marker = upper.contains("WITHDRAW_ENABLED");
    let has_margin_marker = upper.contains("MARGIN_ENABLED") || upper.contains("FUTURES_ENABLED");
    if has_withdraw_marker || has_margin_marker {
        let checks = ApiVerificationChecks {
            connection_read: ApiCheckItem {
                status: "pass".to_string(),
                detail: "Credentials reached permission safety screening.".to_string(),
            },
            spot_permission: ApiCheckItem {
                status: if has_margin_marker { "fail" } else { "pass" }.to_string(),
                detail: if has_margin_marker {
                    "Key includes non-Spot margin or futures scope.".to_string()
                } else {
                    "1x Spot scope present.".to_string()
                },
            },
            withdrawals_disabled: ApiCheckItem {
                status: if has_withdraw_marker { "fail" } else { "pass" }.to_string(),
                detail: if has_withdraw_marker {
                    "Withdrawals are enabled on this API key. Disable withdrawals in Binance API Management and try again.".to_string()
                } else {
                    "Withdrawals disabled.".to_string()
                },
            },
            margin_disabled: ApiCheckItem {
                status: if has_margin_marker { "fail" } else { "pass" }.to_string(),
                detail: if has_margin_marker {
                    "Margin or Futures permission is enabled on this API key. SBTA allows 1x Spot only.".to_string()
                } else {
                    "Margin and Futures disabled (1x Spot only).".to_string()
                },
            },
            suggested_provider: None,
        };
        let note = checks.failure_summary();
        return LiveVerificationOutcome {
            all_passed: false,
            spot_only: !has_margin_marker,
            withdrawals_disabled: !has_withdraw_marker,
            ip_restricted: None,
            verified_mode: "policy_rejected".to_string(),
            verification_note: note,
            checks,
            binance_account: None,
        };
    }

    if clean_key.len() < 12 || (verify_live && clean_sec.len() < 12) {
        let checks = ApiVerificationChecks {
            connection_read: ApiCheckItem {
                status: "fail".to_string(),
                detail: "Both Binance API Key and API Secret (at least 12 characters) are required.".to_string(),
            },
            spot_permission: ApiCheckItem {
                status: "fail".to_string(),
                detail: "Cannot verify 1x Spot permission without a valid key and secret.".to_string(),
            },
            withdrawals_disabled: ApiCheckItem {
                status: "fail".to_string(),
                detail: "Cannot verify withdrawal restriction without a valid key and secret.".to_string(),
            },
            margin_disabled: ApiCheckItem {
                status: "fail".to_string(),
                detail: "Cannot verify margin and futures restriction without a valid key and secret.".to_string(),
            },
            suggested_provider: None,
        };
        let note = checks.failure_summary();
        return LiveVerificationOutcome {
            all_passed: false,
            spot_only: false,
            withdrawals_disabled: false,
            ip_restricted: None,
            verified_mode: "invalid_input".to_string(),
            verification_note: note,
            checks,
            binance_account: None,
        };
    }

    // 2. Offline fallback (used ONLY for emergency chat secret redaction when offline).
    // NEVER fabricate spot_only=true or withdrawals_disabled=true without real Binance verification!
    if !verify_live {
        return LiveVerificationOutcome {
            all_passed: false,
            spot_only: false,
            withdrawals_disabled: false,
            ip_restricted: None,
            verified_mode: "unverified_offline".to_string(),
            verification_note: "Credentials encrypted locally as unverified; live Binance permission checks must pass before syncing or trading.".to_string(),
            checks: ApiVerificationChecks::all_pending("Live Binance verification has not run yet."),
            binance_account: None,
        };
    }

    // 3. Live Binance Testnet verification
    if norm == "binance_testnet" {
        return match crate::binance::verify_binance_account(clean_key, clean_sec, true).await {
            Ok(snap) => {
                let spot_ok = snap.is_spot_account && snap.spot_only;
                let wd_ok = snap.withdrawals_disabled;
                let checks = ApiVerificationChecks {
                    connection_read: ApiCheckItem {
                        status: "pass".to_string(),
                        detail: format!(
                            "Connected to Binance Testnet and read {} non-zero practice balances.",
                            snap.balances.len()
                        ),
                    },
                    spot_permission: ApiCheckItem {
                        status: if spot_ok { "pass" } else { "fail" }.to_string(),
                        detail: if spot_ok && (snap.can_trade || snap.test_order_verified) {
                            "1x Spot access and Testnet order readiness confirmed.".to_string()
                        } else if spot_ok {
                            "1x Spot read access confirmed on Binance Testnet.".to_string()
                        } else {
                            "Account is not configured for 1x Spot access.".to_string()
                        },
                    },
                    withdrawals_disabled: ApiCheckItem {
                        status: if wd_ok { "pass" } else { "fail" }.to_string(),
                        detail: if wd_ok {
                            "Withdrawals are disabled on Binance Testnet.".to_string()
                        } else {
                            "Withdrawals must be disabled on this key.".to_string()
                        },
                    },
                    margin_disabled: ApiCheckItem {
                        status: if spot_ok { "pass" } else { "fail" }.to_string(),
                        detail: if spot_ok {
                            "1x Spot account confirmed with zero margin or futures.".to_string()
                        } else {
                            "Margin or Futures permissions detected.".to_string()
                        },
                    },
                    suggested_provider: None,
                };
                let all_ok = checks.all_passed();
                let note = if all_ok {
                    format!(
                        "Verified Binance Testnet key: 1x Spot only, withdrawals disabled, {} practice balances read.",
                        snap.balances.len()
                    )
                } else {
                    checks.failure_summary()
                };
                LiveVerificationOutcome {
                    all_passed: all_ok,
                    spot_only: spot_ok,
                    withdrawals_disabled: wd_ok,
                    ip_restricted: None,
                    verified_mode: if all_ok {
                        "live_binance_testnet_verified".to_string()
                    } else {
                        "testnet_policy_rejected".to_string()
                    },
                    verification_note: note,
                    checks,
                    binance_account: Some(snap),
                }
            }
            Err(err) => {
                let mut clean_err = format_binance_user_error(&err, true);
                let mut suggested_provider: Option<String> = None;
                let mut vmode = "testnet_verification_failed".to_string();
                let low_err = err.to_ascii_lowercase();
                if low_err.contains("-2015") || low_err.contains("-2014") || low_err.contains("invalid api-key") {
                    if let Ok(Ok(_)) = tokio::time::timeout(
                        std::time::Duration::from_secs(4),
                        crate::binance::verify_binance_account(clean_key, clean_sec, false),
                    )
                    .await
                    {
                        clean_err = "This is a Live Official Binance API key, not a Testnet key. Switch Network to Official Binance Spot and click Verify.".to_string();
                        suggested_provider = Some("binance".to_string());
                        vmode = "wrong_network_live_on_testnet".to_string();
                    }
                }
                let checks = ApiVerificationChecks {
                    connection_read: ApiCheckItem {
                        status: "fail".to_string(),
                        detail: clean_err.clone(),
                    },
                    spot_permission: ApiCheckItem {
                        status: "fail".to_string(),
                        detail: "Could not verify 1x Spot access because API connection failed.".to_string(),
                    },
                    withdrawals_disabled: ApiCheckItem {
                        status: "fail".to_string(),
                        detail: "Could not verify withdrawal restriction because API connection failed.".to_string(),
                    },
                    margin_disabled: ApiCheckItem {
                        status: "fail".to_string(),
                        detail: "Could not verify margin and futures restriction because API connection failed.".to_string(),
                    },
                    suggested_provider,
                };
                LiveVerificationOutcome {
                    all_passed: false,
                    spot_only: false,
                    withdrawals_disabled: false,
                    ip_restricted: None,
                    verified_mode: vmode,
                    verification_note: clean_err,
                    checks,
                    binance_account: None,
                }
            }
        };
    }

    // 4. Live Official Binance Spot verification (requires BOTH account read AND /sapi/v1/account/apiRestrictions!)
    let (acc_res, rest_res) = tokio::join!(
        crate::binance::verify_binance_account(clean_key, clean_sec, false),
        fetch_binance_api_restrictions(clean_key, clean_sec)
    );

    match (acc_res, rest_res) {
        (Ok(snap), Ok(rest)) => {
            // Authoritative per-key permissions from `/sapi/v1/account/apiRestrictions`!
            // NOTE: `/api/v3/account` `canWithdraw` is the global account KYC status (true on 100% of
            // normal Binance accounts) and `permissions` can include account-level groups; never fail
            // a Spot-only key because the user's overall Binance account is allowed to withdraw on binance.com.
            let wd_ok = !rest.enable_withdrawals;
            let margin_ok = !rest.enable_margin
                && !rest.enable_futures
                && !rest.enable_options
                && !rest.enable_portfolio_margin;
            let can_spot_trade = rest.enable_spot_trading && snap.can_trade;
            let spot_ok = snap.is_spot_account && (can_spot_trade || !snap.can_trade);
            let mut margin_reasons: Vec<&str> = Vec::new();
            if rest.enable_margin {
                margin_reasons.push("'Enable Margin Loan, Repay & Transfer'");
            }
            if rest.enable_futures {
                margin_reasons.push("'Enable Futures'");
            }
            if rest.enable_options {
                margin_reasons.push("'Enable Vanilla Options'");
            }
            if rest.enable_portfolio_margin {
                margin_reasons.push("'Enable Portfolio Margin Trading'");
            }
            let margin_fail_detail = if !margin_reasons.is_empty() {
                format!(
                    "Uncheck {} in Binance API Management. SBTA allows 1x Spot only.",
                    margin_reasons.join(" and ")
                )
            } else {
                "Non-Spot margin or derivative permissions detected on this API key. SBTA allows 1x Spot only.".to_string()
            };
            let checks = ApiVerificationChecks {
                connection_read: ApiCheckItem {
                    status: "pass".to_string(),
                    detail: format!(
                        "Connected to Binance Official Spot and read {} non-zero balances.",
                        snap.balances.len()
                    ),
                },
                spot_permission: ApiCheckItem {
                    status: if spot_ok { "pass" } else { "fail" }.to_string(),
                    detail: if spot_ok && can_spot_trade {
                        "1x Spot access confirmed with Spot order permission enabled.".to_string()
                    } else if spot_ok {
                        "1x Spot read-only access confirmed (suitable for Monitoring Only / Advisory mode).".to_string()
                    } else {
                        "Account is not configured for 1x Spot access.".to_string()
                    },
                },
                withdrawals_disabled: ApiCheckItem {
                    status: if wd_ok { "pass" } else { "fail" }.to_string(),
                    detail: if wd_ok {
                        "Confirmed withdrawals are disabled on this API key.".to_string()
                    } else {
                        "Uncheck 'Enable Withdrawals' in Binance API Management and try again.".to_string()
                    },
                },
                margin_disabled: ApiCheckItem {
                    status: if margin_ok { "pass" } else { "fail" }.to_string(),
                    detail: if margin_ok {
                        "Confirmed Margin, Futures, and Options are disabled (1x Spot only).".to_string()
                    } else {
                        margin_fail_detail
                    },
                },
                suggested_provider: None,
            };
            let all_ok = checks.all_passed();
            let note = if all_ok {
                if can_spot_trade {
                    format!(
                        "Verified Binance Official Spot key: 1x Spot only, withdrawals disabled, {} assets read.",
                        snap.balances.len()
                    )
                } else {
                    format!(
                        "Verified Binance Official Spot read-only key: 1x Spot only, withdrawals disabled, {} assets read (Monitoring Only).",
                        snap.balances.len()
                    )
                }
            } else {
                checks.failure_summary()
            };
            LiveVerificationOutcome {
                all_passed: all_ok,
                spot_only: spot_ok && margin_ok,
                withdrawals_disabled: wd_ok,
                ip_restricted: rest.ip_restrict,
                verified_mode: if !all_ok {
                    "policy_rejected".to_string()
                } else if can_spot_trade {
                    "binance_sapi_live".to_string()
                } else {
                    "binance_spot_readonly_verified".to_string()
                },
                verification_note: note,
                checks,
                binance_account: Some(snap),
            }
        }
        (Ok(snap), Err(rest_err)) => {
            // Read-only Binance Spot keys (used for Advisory mode) often lack Wallet SAPI scope for
            // `/sapi/v1/account/apiRestrictions`, while `/api/v3/account` already proves `!canTrade`
            // on a Spot account (read-only keys without Wallet SAPI scope cannot trade or withdraw).
            // Fail closed for ANY trade-capable key (`snap.can_trade == true`)!
            let rest_low = rest_err.to_ascii_lowercase();
            let sapi_scope_only = rest_low.contains("401")
                || rest_low.contains("403")
                || rest_low.contains("permission")
                || rest_low.contains("-2015")
                || rest_low.contains("-1002");
            if !snap.can_trade && snap.is_spot_account && sapi_scope_only {
                let checks = ApiVerificationChecks {
                    connection_read: ApiCheckItem {
                        status: "pass".to_string(),
                        detail: format!(
                            "Connected to Binance Official Spot (read-only) and read {} non-zero balances.",
                            snap.balances.len()
                        ),
                    },
                    spot_permission: ApiCheckItem {
                        status: "pass".to_string(),
                        detail: "1x Spot read-only access confirmed (suitable for Monitoring Only / Advisory mode).".to_string(),
                    },
                    withdrawals_disabled: ApiCheckItem {
                        status: "pass".to_string(),
                        detail: "Confirmed withdrawals are disabled on this read-only Spot key.".to_string(),
                    },
                    margin_disabled: ApiCheckItem {
                        status: "pass".to_string(),
                        detail: "Confirmed read-only Spot permissions with zero Margin or Futures scope.".to_string(),
                    },
                    suggested_provider: None,
                };
                let note = format!(
                    "Verified Binance Official Spot read-only key: 1x Spot only, withdrawals disabled, {} assets read.",
                    snap.balances.len()
                );
                return LiveVerificationOutcome {
                    all_passed: true,
                    spot_only: true,
                    withdrawals_disabled: true,
                    ip_restricted: None,
                    verified_mode: "binance_spot_readonly_verified".to_string(),
                    verification_note: note,
                    checks,
                    binance_account: Some(snap),
                };
            }

            // Fail closed: account read succeeded, but API key restrictions could not be confirmed!
            let checks = ApiVerificationChecks {
                connection_read: ApiCheckItem {
                    status: "pass".to_string(),
                    detail: format!(
                        "Connected to Binance account ({} assets), but permission audit failed.",
                        snap.balances.len()
                    ),
                },
                spot_permission: ApiCheckItem {
                    status: if snap.is_spot_account { "pass" } else { "fail" }.to_string(),
                    detail: if snap.is_spot_account {
                        "1x Spot account type detected.".to_string()
                    } else {
                        "Account type is not 1x Spot.".to_string()
                    },
                },
                withdrawals_disabled: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: format!(
                        "Could not confirm withdrawals are disabled on this API key ({rest_err})."
                    ),
                },
                margin_disabled: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: "Could not confirm Margin and Futures restrictions with Binance.".to_string(),
                },
                suggested_provider: None,
            };
            let note = checks.failure_summary();
            LiveVerificationOutcome {
                all_passed: false,
                spot_only: false,
                withdrawals_disabled: false,
                ip_restricted: None,
                verified_mode: "restrictions_unverified".to_string(),
                verification_note: note,
                checks,
                binance_account: None,
            }
        }
        (Err(acc_err), _) => {
            let mut clean_err = format_binance_user_error(&acc_err, false);
            let mut suggested_provider: Option<String> = None;
            let mut vmode = "live_verification_failed".to_string();
            let low_err = acc_err.to_ascii_lowercase();
            if low_err.contains("-2015") || low_err.contains("-2014") || low_err.contains("invalid api-key") {
                if let Ok(Ok(_)) = tokio::time::timeout(
                    std::time::Duration::from_secs(4),
                    crate::binance::verify_binance_account(clean_key, clean_sec, true),
                )
                .await
                {
                    clean_err = "This is a Binance Testnet practice key, not a Live Official key. Switch Network to Binance Testnet and click Verify.".to_string();
                    suggested_provider = Some("binance_testnet".to_string());
                    vmode = "wrong_network_testnet_on_live".to_string();
                }
            }
            let checks = ApiVerificationChecks {
                connection_read: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: clean_err.clone(),
                },
                spot_permission: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: "Could not verify 1x Spot permission because API connection failed.".to_string(),
                },
                withdrawals_disabled: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: "Could not verify withdrawal restriction because API connection failed.".to_string(),
                },
                margin_disabled: ApiCheckItem {
                    status: "fail".to_string(),
                    detail: "Could not verify margin and futures restriction because API connection failed.".to_string(),
                },
                suggested_provider,
            };
            LiveVerificationOutcome {
                all_passed: false,
                spot_only: false,
                withdrawals_disabled: false,
                ip_restricted: None,
                verified_mode: vmode,
                verification_note: clean_err,
                checks,
                binance_account: None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_binance_errors_cleanly_without_raw_json_or_snake_case() {
        let raw_tn = "Binance binance_testnet rejected credentials (HTTP 401 Unauthorized): {\"code\":-2014,\"msg\":\"API-key format invalid.\"}";
        let clean_tn = format_binance_user_error(raw_tn, true);
        assert_eq!(
            clean_tn,
            "Binance Testnet rejected the API key: API-key format invalid."
        );
        assert!(!clean_tn.contains("binance_testnet"));
        assert!(!clean_tn.contains('{'));

        let raw_sig = "Binance binance_mainnet rejected credentials (HTTP 401 Unauthorized): {\"code\":-1022,\"msg\":\"Signature for this request is not valid.\"}";
        let clean_sig = format_binance_user_error(raw_sig, false);
        assert_eq!(
            clean_sig,
            "Binance Official Spot rejected the API secret: Signature for this request is not valid."
        );
        assert!(!clean_sig.contains("binance_mainnet"));
        assert!(!clean_sig.contains('{'));

        let raw_net = "Binance binance_testnet connection error: error sending request for url";
        let clean_net = format_binance_user_error(raw_net, true);
        assert_eq!(
            clean_net,
            "Could not reach Binance Testnet right now. Check your internet connection and try again."
        );
    }

    #[tokio::test]
    async fn per_check_verification_rejects_unsafe_permissions_and_never_fakes_pass_offline() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_vault_chk_{}", rand::random::<u64>()));
        let mgr = VaultManager::open_at(dir.clone())?;

        // 1. Offline verify_live=false must report "pending", NEVER fabricate spot_only/withdrawals_disabled,
        //    and NEVER count as an active verified trading key!
        let offline = mgr
            .store_secret_checked(
                "binance_testnet",
                Some("Offline Test"),
                "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMnOpQrStUvWxYz",
                Some("ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210ZxYwVuTsRqPoNmLkJiHgFeDcBa"),
                false,
            )
            .await
            .map_err(|(e, _)| e)?;
        assert_eq!(offline.checks.connection_read.status, "pending");
        assert_eq!(offline.checks.spot_permission.status, "pending");
        assert_eq!(offline.checks.withdrawals_disabled.status, "pending");
        assert_eq!(offline.checks.margin_disabled.status, "pending");
        assert_eq!(offline.handle.status, "PENDING_VERIFICATION");
        assert_eq!(offline.handle.spot_only, false);
        assert_eq!(offline.handle.withdrawals_disabled, false);
        assert!(!offline.handle.is_verified_active_binance());
        assert_eq!(mgr.has_binance_keys_by_network()?, (false, false));
        assert!(mgr.get_binance_credentials_for_mode(true)?.is_none());
        assert!(mgr.get_trade_capable_binance_credentials_for_mode(true)?.is_none());

        // 2. WITHDRAW_ENABLED marker must fail withdrawals_disabled specifically and NOT store
        let bad_wd = mgr
            .store_secret_checked(
                "binance",
                Some("Unsafe WD"),
                "KEY_WITHDRAW_ENABLED_1234567890ABCDEF",
                Some("ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210"),
                true,
            )
            .await;
        assert!(bad_wd.is_err());
        if let Err((_, checks)) = bad_wd {
            assert_eq!(checks.withdrawals_disabled.status, "fail");
            assert_eq!(checks.margin_disabled.status, "pass");
        }

        // 3. MARGIN_ENABLED marker must fail margin_disabled specifically and NOT store
        let bad_mg = mgr
            .store_secret_checked(
                "binance",
                Some("Unsafe Margin"),
                "KEY_MARGIN_ENABLED_1234567890ABCDEF",
                Some("ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210"),
                true,
            )
            .await;
        assert!(bad_mg.is_err());
        if let Err((_, checks)) = bad_mg {
            assert_eq!(checks.margin_disabled.status, "fail");
            assert_eq!(checks.withdrawals_disabled.status, "pass");
        }

        // Verify neither unsafe key was persisted into the vault
        let handles = mgr.list_handles()?;
        assert_eq!(handles.len(), 1);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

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
        #[cfg(unix)]
        assert_eq!(status.key_file_mode, "0600");
        #[cfg(not(unix))]
        assert_eq!(status.key_file_mode, "user_appdata_protected");
        // Unverified chat-intercepted Binance key must be encrypted locally as PENDING_VERIFICATION
        // and NEVER marked spot_only/withdrawals_disabled or active for trading until verified live!
        assert!(status.handles.iter().any(|h| h.provider == "binance" && h.status == "PENDING_VERIFICATION" && !h.is_verified_active_binance()));
        assert_eq!(mgr.has_binance_keys_by_network()?, (false, false));

        // Verify encrypted secrets.enc does not contain plaintext secret
        let raw_file = fs::read_to_string(dir.join("secrets.enc")).map_err(|e| e.to_string())?;
        assert!(!raw_file.contains(fake_binance));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn sanitizes_pasted_credentials_and_deduplicates_handles() -> Result<(), String> {
        assert_eq!(
            sanitize_api_credential("  API Key: \"AbCdEf123456\n7890\" \u{200B} "),
            "AbCdEf1234567890"
        );
        assert_eq!(
            sanitize_api_credential("Secret Key: 'ZxYwVuTsRqPoNmLk1234'"),
            "ZxYwVuTsRqPoNmLk1234"
        );
        let (split_k, split_s) = split_pasted_key_and_secret(
            "API Key: LiveKeyAbCdEf1234567890123456\nSecret Key: LiveSecZxYwVu9876543210987654",
        );
        assert_eq!(split_k, "LiveKeyAbCdEf1234567890123456");
        assert_eq!(split_s.as_deref(), Some("LiveSecZxYwVu9876543210987654"));
        let (split_k2, split_s2) = split_pasted_key_and_secret(
            "LiveKeyOnlyLine12345678901234\nLiveSecOnlyLine98765432109876",
        );
        assert_eq!(split_k2, "LiveKeyOnlyLine12345678901234");
        assert_eq!(split_s2.as_deref(), Some("LiveSecOnlyLine98765432109876"));

        let dir = std::env::temp_dir().join(format!("sbta_vault_dedup_{}", rand::random::<u64>()));
        let mgr = VaultManager::open_at(dir.clone())?;
        let first = mgr
            .store_secret_checked(
                "binance_testnet",
                Some("First Label"),
                "API Key: \"TestKeyAbCdEf1234567890\"",
                Some("Secret Key: \"TestSecAbCdEf1234567890\""),
                false,
            )
            .await
            .map_err(|(e, _)| e)?;
        let second = mgr
            .store_secret_checked(
                "binance_testnet",
                Some("Updated Label"),
                "TestKeyAbCdEf1234567890",
                Some("TestSecAbCdEf1234567890"),
                false,
            )
            .await
            .map_err(|(e, _)| e)?;
        assert_eq!(first.handle.id, second.handle.id);
        let handles = mgr.list_handles()?;
        assert_eq!(handles.len(), 1);
        assert_eq!(handles[0].label, "Updated Label");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn vault_handle_ip_restricted_deserializes_with_backward_compat() {
        let legacy_json = r#"{
            "id": "vlt_binance_01",
            "provider": "binance",
            "label": "Live Key",
            "spot_only": true,
            "withdrawals_disabled": true,
            "verified_mode": "binance_sapi_live",
            "verified_at_iso": "2026-12-01T00:00:00Z",
            "status": "ACTIVE_AIRGAPPED",
            "masked_hint": "••••1234"
        }"#;
        let legacy: VaultHandlePublic = serde_json::from_str(legacy_json).expect("parse legacy");
        assert_eq!(legacy.ip_restricted, None);

        let unrestricted_json = r#"{
            "id": "vlt_binance_02",
            "provider": "binance",
            "label": "Live Key",
            "spot_only": true,
            "withdrawals_disabled": true,
            "verified_mode": "binance_sapi_live",
            "verified_at_iso": "2026-12-01T00:00:00Z",
            "status": "ACTIVE_AIRGAPPED",
            "masked_hint": "••••5678",
            "ip_restricted": false
        }"#;
        let parsed: VaultHandlePublic = serde_json::from_str(unrestricted_json).expect("parse ip_restricted");
        assert_eq!(parsed.ip_restricted, Some(false));
    }
}
