//! Custom Native Rust Inference Harness for Aras AI (Zero Ollama).
//!
//! Coordinates a single shared, loopback-only `sbta-infer` (`llama.cpp` server) worker
//! across GUI `sbta-live` and `sbta-testnet-lab.service` via an atomic
//! `infer_endpoint.json` registry (`~/.local/share/sbta/vault/infer_endpoint.json`), with:
//! - Cross-process lockfile coordination so only ONE healthy 4.5 GB `sbta-infer` runs
//! - Prompt KV cache reuse (`"cache_prompt": true`, `--parallel 2`, `--flash-attn on`)
//! - True token-by-token streaming via `chat_complete_stream(...)` + `<think>` tag filtering
//! - Optional additive LoRA adapter hot-loading (`--lora`)
//! - JSON-Schema grammar-constrained decoding for typed trading plans & news classification
//! - Exact microsecond prefill/decode tok/s, TTFT, and live RSS MB telemetry
//! - Strict memory isolation (`#![forbid(unsafe_code)]`, zero `.unwrap()`, zero Vault keys exposed)

use crate::ledger::LedgerDb;
use crate::system_guard::configure_no_window;
use crate::vault::VaultManager;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore};

const ARAS_DISPLAY_NAME: &str = "Aras AI";
const ARAS_PREPARING_NAME: &str = "Aras AI (Preparing)";

const MODEL_CANDIDATES: &[&str] = &["Nanbeige4.3-3B-Q4_K_M.gguf"];
pub const DEFAULT_MODEL_FILENAME: &str = "Nanbeige4.3-3B-Q4_K_M.gguf";
pub const DEFAULT_MODEL_DOWNLOAD_URL: &str =
    "https://shariah.proaras.app/downloads/Nanbeige4.3-3B-Q4_K_M.gguf";
pub const DEFAULT_MODEL_FALLBACK_URL: &str =
    "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf";
pub const DEFAULT_MODEL_SHA256: &str =
    "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8";
const LORA_CANDIDATES: &[&str] = &["aras-ai-lora.gguf"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMode {
    Fast,
    Deep,
}

impl Default for ThinkingMode {
    fn default() -> Self {
        Self::Fast
    }
}

impl ThinkingMode {
    pub fn from_opt_str(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("deep" | "thinking" | "reason" | "reasoning") => Self::Deep,
            _ => Self::Fast,
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamChunk {
    Answer(String),
    Thinking(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufHeaderMeta {
    pub version: u32,
    pub architecture: String,
    pub name: String,
    pub num_loops: u32,
    pub file_type: u32,
    pub file_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalAiModelCard {
    pub id: String,
    pub display_title: String,
    pub display_subtitle: String,
    pub approx_size_label: String,
    pub installed: bool,
    pub active: bool,
    pub recommended: bool,
    pub supports_thinking: bool,
    pub size_bytes: u64,
    pub downloading: bool,
    pub download_progress_pct: f64,
    #[serde(skip_serializing)]
    pub resolved_path: Option<PathBuf>,
    #[serde(skip_serializing)]
    pub download_url: String,
    #[serde(skip_serializing)]
    pub target_filename: String,
    #[serde(skip_serializing)]
    pub kv_k: String,
    #[serde(skip_serializing)]
    pub kv_v: String,
    #[serde(skip_serializing)]
    pub default_temp: f64,
    #[serde(skip_serializing)]
    pub default_top_p: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessModelCatalogResponse {
    pub active_model_id: String,
    pub active_display_title: String,
    pub thinking_supported: bool,
    pub infer_binary_present: bool,
    pub downloading_model_id: Option<String>,
    pub models: Vec<LocalAiModelCard>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedInferEndpoint {
    pub pid: u32,
    pub port: u16,
    pub model_path: String,
    #[serde(default)]
    pub lora_path: Option<String>,
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub started_by_pid: u32,
    #[serde(default)]
    pub started_at_unix: u64,
    #[serde(default)]
    pub api_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradePlanJson {
    pub action: String,
    pub alloc_bps: i64,
    #[serde(default = "default_target_reserve_bps")]
    pub target_reserve_bps: i64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub next_move_if_up: String,
    pub next_move_if_down: String,
    pub rationale: String,
}

fn default_target_reserve_bps() -> i64 {
    2000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionDecisionJson {
    pub action: String,
    pub trim_pct: i64,
    pub new_stop_loss_bps: i64,
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsClassificationJson {
    pub news_type: String,
    pub intensity: u8,
    pub decay_hours: u16,
    pub direction: String,
    pub action_bias: String,
    pub reasoning: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AmbientPulseJson {
    #[serde(default)]
    pub state_posture: String,
    #[serde(default)]
    pub overview_headline: String,
    #[serde(default)]
    pub overview_reasoning: String,
    #[serde(default)]
    pub trades_insight: String,
    #[serde(default)]
    pub screening_insight: String,
    #[serde(default)]
    pub performance_critique: String,
    #[serde(default)]
    pub activity_insight: String,
    #[serde(default)]
    pub statement_insight: String,
    #[serde(default)]
    pub account_insight: String,
    #[serde(default)]
    pub notifications_insight: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoinBriefJson {
    #[serde(default)]
    pub verdict_label: String,
    #[serde(default)]
    pub thesis: String,
    #[serde(default)]
    pub risk_watch: String,
}

/// GBNF grammar forcing strict typed Spot algorithm JSON.
pub const ALGO_PROPOSAL_GBNF: &str = r#"root ::= "{" ws "\"algo_family\"" ws ":" ws family "," ws "\"entry_bps\"" ws ":" ws int "," ws "\"stop_loss_bps\"" ws ":" ws int "," ws "\"take_profit_bps\"" ws ":" ws int "," ws "\"max_alloc_bps\"" ws ":" ws int "," ws "\"rationale\"" ws ":" ws string ws "}"
family ::= "\"ema_ribbon_breakout\"" | "\"vwap_spot_pullback\"" | "\"donchian_trend_follow\"" | "\"atr_mean_reversion\"" | "\"vol_squeeze_long\""
int ::= [1-9] [0-9]{1,3}
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt]))* "\""
ws ::= [ \t\n]*
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessStatus {
    pub connected: bool,
    pub engine: String,
    pub model: String,
    pub model_path: String,
    pub lora_active: bool,
    pub endpoint: String,
    pub mode: String,
    pub threads: usize,
    pub rss_mb: f64,
    pub last_prefill_tok_s: f64,
    pub last_decode_tok_s: f64,
    pub last_ttft_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSetupStatus {
    pub model_present: bool,
    pub infer_binary_present: bool,
    pub model_path: String,
    pub target_dir: String,
    pub download_url: String,
    pub downloading: bool,
    pub progress_pct: f64,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub last_error: String,
    pub ready_for_local_ai: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessCompletion {
    pub text: String,
    pub model_used: String,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub rss_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgoProposalJson {
    pub algo_family: String,
    pub entry_bps: i64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub max_alloc_bps: i64,
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessBenchmark {
    pub ok: bool,
    pub model: String,
    pub engine: String,
    pub threads: usize,
    pub rss_mb: f64,
    pub chat_prefill_tok_s: f64,
    pub chat_decode_tok_s: f64,
    pub chat_ttft_ms: f64,
    pub chat_tokens: u64,
    pub chat_sample: String,
    pub grammar_valid: bool,
    pub grammar_decode_tok_s: f64,
    pub grammar_proposal: Option<AlgoProposalJson>,
}

struct OwnedWorker {
    child: Child,
    port: u16,
    pid: u32,
    model_path: PathBuf,
    lora_path: Option<PathBuf>,
    threads: usize,
    endpoint_path: PathBuf,
    is_shared_default: bool,
    api_key: String,
}

struct AttachedWorker {
    port: u16,
    pid: u32,
    model_path: PathBuf,
    lora_path: Option<PathBuf>,
    threads: usize,
    started_by_pid: u32,
    endpoint_path: PathBuf,
    is_shared_default: bool,
    api_key: String,
}

enum WorkerHandle {
    Owned(OwnedWorker),
    Attached(AttachedWorker),
}

impl WorkerHandle {
    fn info(&self) -> (u16, u32, PathBuf, bool, usize) {
        match self {
            WorkerHandle::Owned(w) => (
                w.port,
                w.pid,
                w.model_path.clone(),
                w.lora_path.is_some(),
                w.threads,
            ),
            WorkerHandle::Attached(w) => (
                w.port,
                w.pid,
                w.model_path.clone(),
                w.lora_path.is_some(),
                w.threads,
            ),
        }
    }

    fn api_key(&self) -> &str {
        match self {
            WorkerHandle::Owned(w) => w.api_key.as_str(),
            WorkerHandle::Attached(w) => w.api_key.as_str(),
        }
    }

    fn matches_model(&self, model: &Path, lora: Option<&Path>) -> bool {
        let (cur_model, cur_lora) = match self {
            WorkerHandle::Owned(w) => (w.model_path.as_path(), w.lora_path.as_deref()),
            WorkerHandle::Attached(w) => (w.model_path.as_path(), w.lora_path.as_deref()),
        };
        canonical_string(cur_model) == canonical_string(model)
            && cur_lora.map(canonical_string) == lora.map(canonical_string)
    }

    fn is_process_alive(&mut self) -> bool {
        match self {
            WorkerHandle::Owned(w) => w.child.try_wait().ok().flatten().is_none(),
            WorkerHandle::Attached(w) => is_sbta_infer_pid_alive(w.pid),
        }
    }
}

struct SpawnLockGuard {
    lock_path: PathBuf,
}

impl Drop for SpawnLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

#[derive(Debug, Clone, Default)]
struct LastTimings {
    prefill_tok_s: f64,
    decode_tok_s: f64,
    ttft_ms: f64,
}

#[derive(Debug, Clone, Default)]
struct ModelDownloadProgress {
    downloading: bool,
    model_id: String,
    target_filename: String,
    downloaded_bytes: u64,
    total_bytes: u64,
    last_error: String,
}

pub struct QwenHarness {
    worker: Mutex<Option<WorkerHandle>>,
    active_model_override: RwLock<Option<String>>,
    spawn_gate: AsyncMutex<()>,
    infer_slot: Arc<Semaphore>,
    interactive_waiters: Arc<AtomicUsize>,
    timings: Mutex<LastTimings>,
    model_dl: Arc<Mutex<ModelDownloadProgress>>,
    download_cancel: Arc<AtomicBool>,
    infer_api_key: String,
    http: reqwest::Client,
}

struct InteractiveGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for InteractiveGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Drop for QwenHarness {
    fn drop(&mut self) {
        let handle = match self.worker.lock() {
            Ok(mut guard) => guard.take(),
            Err(_) => None,
        };
        let Some(handle) = handle else {
            return;
        };
        let my_pid = std::process::id();
        match handle {
            WorkerHandle::Owned(mut w) => {
                // If this worker is shared via the canonical vault endpoint and another
                // `sbta-live` process (e.g. testnet daemon or GUI) is alive, leave `sbta-infer`
                // running seamlessly so the peer doesn't suffer an interruption or reload.
                if w.is_shared_default
                    && current_process_is_sbta_live()
                    && other_sbta_live_running(my_pid)
                {
                    return;
                }
                let _ = w.child.kill();
                let _ = w.child.wait();
                remove_endpoint_if_pid_matches(&w.endpoint_path, w.pid);
            }
            WorkerHandle::Attached(a) => {
                // Only clean up an attached shared worker if WE are the very last `sbta-live`
                // process exiting AND the original spawner has already exited (preventing orphans).
                if a.is_shared_default
                    && current_process_is_sbta_live()
                    && !other_sbta_live_running(my_pid)
                    && (a.started_by_pid == 0 || !pid_exists(a.started_by_pid))
                {
                    terminate_sbta_infer_pid(a.pid);
                    remove_endpoint_if_pid_matches(&a.endpoint_path, a.pid);
                }
            }
        }
    }
}

impl QwenHarness {
    pub fn new() -> Self {
        let mut key_bytes = [0u8; 32];
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut key_bytes);
        let infer_api_key = hex::encode(key_bytes);
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(180))
            .user_agent("SBTAHarness/3.0")
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            worker: Mutex::new(None),
            active_model_override: RwLock::new(None),
            spawn_gate: AsyncMutex::new(()),
            infer_slot: Arc::new(Semaphore::new(1)),
            interactive_waiters: Arc::new(AtomicUsize::new(0)),
            timings: Mutex::new(LastTimings::default()),
            model_dl: Arc::new(Mutex::new(ModelDownloadProgress::default())),
            download_cancel: Arc::new(AtomicBool::new(false)),
            infer_api_key,
            http,
        }
    }

    fn active_worker_api_key(&self) -> String {
        if let Ok(guard) = self.worker.lock() {
            if let Some(w) = guard.as_ref() {
                let k = w.api_key();
                if !k.is_empty() {
                    return k.to_string();
                }
            }
        }
        self.infer_api_key.clone()
    }

    pub fn hydrate_active_model_id(&self, model_id: &str) {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(mut w) = self.active_model_override.write() {
            *w = Some(trimmed.to_string());
        }
    }

    /// Stops any owned or sole-client local `sbta-infer` worker cleanly before an in-app update
    /// binary swap and restart so executable handles and RAM are freed cleanly.
    pub fn stop_worker_for_update_restart(&self) {
        let handle = match self.worker.lock() {
            Ok(mut guard) => guard.take(),
            Err(_) => None,
        };
        let Some(handle) = handle else {
            return;
        };
        let my_pid = std::process::id();
        match handle {
            WorkerHandle::Owned(mut w) => {
                if w.is_shared_default
                    && current_process_is_sbta_live()
                    && other_sbta_live_running(my_pid)
                {
                    return;
                }
                let _ = w.child.kill();
                let _ = w.child.wait();
                remove_endpoint_if_pid_matches(&w.endpoint_path, w.pid);
            }
            WorkerHandle::Attached(a) => {
                if a.is_shared_default
                    && current_process_is_sbta_live()
                    && !other_sbta_live_running(my_pid)
                {
                    terminate_sbta_infer_pid(a.pid);
                    remove_endpoint_if_pid_matches(&a.endpoint_path, a.pid);
                }
            }
        }
    }

    async fn acquire_slot(&self, interactive: bool) -> Result<OwnedSemaphorePermit, String> {
        if interactive {
            self.interactive_waiters.fetch_add(1, Ordering::SeqCst);
            let _guard = InteractiveGuard {
                counter: Arc::clone(&self.interactive_waiters),
            };
            self.infer_slot
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| "inference slot closed".to_string())
        } else {
            // Yield to interactive user chat whenever a user turn is waiting
            for _ in 0..80 {
                if self.interactive_waiters.load(Ordering::SeqCst) == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            self.infer_slot
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| "inference slot closed".to_string())
        }
    }

    pub fn resolve_infer_binary() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("SBTA_INFER_BIN") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let bin_name = if cfg!(target_os = "windows") {
            "sbta-infer.exe"
        } else {
            "sbta-infer"
        };
        let fallback_name = if cfg!(target_os = "windows") {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                for name in [bin_name, fallback_name] {
                    let sibling = dir.join(name);
                    if sibling.is_file() {
                        return Some(sibling);
                    }
                }
            }
        }
        #[cfg(target_os = "windows")]
        if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
            let p = PathBuf::from(localappdata.trim())
                .join("Programs")
                .join("SBTA")
                .join(bin_name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let p = PathBuf::from(home.trim()).join(".local/bin/sbta-infer");
            if p.is_file() {
                return Some(p);
            }
        }
        let usr = PathBuf::from("/usr/bin/sbta-infer");
        if usr.is_file() {
            return Some(usr);
        }
        None
    }

    pub fn primary_models_dir() -> PathBuf {
        if let Ok(explicit_dir) = std::env::var("SBTA_MODELS_DIR") {
            let trimmed = explicit_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
                let trimmed = localappdata.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("sbta").join("models");
                }
            }
            if let Ok(appdata) = std::env::var("APPDATA") {
                let trimmed = appdata.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("sbta").join("models");
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(home) = std::env::var("HOME") {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed)
                        .join("Library")
                        .join("Application Support")
                        .join("sbta")
                        .join("models");
                }
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("sbta").join("models");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("sbta")
                    .join("models");
            }
        }
        PathBuf::from(".sbta-models")
    }

    pub fn model_setup_status(&self) -> ModelSetupStatus {
        let model_path_opt = self.resolve_active_model_path();
        let infer_binary_present = Self::resolve_infer_binary().is_some();
        let model_present = model_path_opt.is_some();
        let target_dir = Self::primary_models_dir();
        let dl = self
            .model_dl
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let part_fname = if dl.target_filename.is_empty() {
            DEFAULT_MODEL_FILENAME
        } else {
            dl.target_filename.as_str()
        };
        let part_path = target_dir.join(format!("{part_fname}.part"));
        let part_bytes = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let downloaded_bytes = if dl.downloading {
            dl.downloaded_bytes
        } else if model_present {
            model_path_opt
                .as_ref()
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0)
        } else {
            part_bytes
        };
        let total_bytes = if dl.downloading {
            dl.total_bytes
        } else if model_present {
            downloaded_bytes
        } else {
            dl.total_bytes
        };
        let progress_pct = if dl.downloading {
            if total_bytes > 0 {
                ((downloaded_bytes as f64 / total_bytes as f64) * 100.0).clamp(0.0, 99.9)
            } else {
                0.0
            }
        } else if model_present {
            100.0
        } else if total_bytes > 0 {
            ((downloaded_bytes as f64 / total_bytes as f64) * 100.0).clamp(0.0, 99.9)
        } else {
            0.0
        };
        let download_url = std::env::var("SBTA_MODEL_DOWNLOAD_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL_DOWNLOAD_URL.to_string());
        ModelSetupStatus {
            model_present,
            infer_binary_present,
            model_path: model_path_opt
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            target_dir: target_dir.display().to_string(),
            download_url,
            downloading: dl.downloading,
            progress_pct: round1(progress_pct),
            downloaded_bytes,
            total_bytes,
            last_error: dl.last_error,
            ready_for_local_ai: model_present && infer_binary_present,
        }
    }

    pub fn cancel_model_download(&self) -> ModelSetupStatus {
        self.download_cancel.store(true, Ordering::SeqCst);
        if let Ok(mut g) = self.model_dl.lock() {
            g.downloading = false;
            g.last_error = "Download paused (resumable anytime)".to_string();
        }
        self.model_setup_status()
    }

    pub fn start_model_download(&self, url_override: Option<String>) -> ModelSetupStatus {
        self.start_model_download_for(None, url_override)
    }

    pub fn start_model_download_for(
        &self,
        model_id: Option<&str>,
        url_override: Option<String>,
    ) -> ModelSetupStatus {
        let catalog = self.list_local_models();
        let chosen = model_id
            .map(|id| id.trim().to_ascii_lowercase())
            .and_then(|id| catalog.models.iter().find(|m| m.id == id).cloned())
            .or_else(|| catalog.models.iter().find(|m| !m.installed).cloned())
            .unwrap_or_else(|| LocalAiModelCard {
                id: "aras-ai-3b".to_string(),
                display_title: ARAS_DISPLAY_NAME.to_string(),
                display_subtitle: String::new(),
                approx_size_label: "2.7 GB".to_string(),
                installed: false,
                active: false,
                recommended: true,
                supports_thinking: false,
                size_bytes: 0,
                downloading: false,
                download_progress_pct: 0.0,
                resolved_path: None,
                download_url: DEFAULT_MODEL_DOWNLOAD_URL.to_string(),
                target_filename: DEFAULT_MODEL_FILENAME.to_string(),
                kv_k: "f16".to_string(),
                kv_v: "f16".to_string(),
                default_temp: 0.45,
                default_top_p: 0.90,
            });
        if chosen.installed && model_id.is_none() {
            return self.model_setup_status();
        }
        let target_dir = Self::primary_models_dir();
        let target_filename = if chosen.target_filename.is_empty() {
            DEFAULT_MODEL_FILENAME.to_string()
        } else {
            chosen.target_filename.clone()
        };
        let target_id = chosen.id.clone();
        let url = url_override
            .map(|s| s.trim().to_string())
            .filter(|s| s.starts_with("https://") || s.starts_with("http://"))
            .or_else(|| {
                if !chosen.download_url.is_empty() {
                    Some(chosen.download_url.clone())
                } else {
                    None
                }
            })
            .or_else(|| {
                std::env::var("SBTA_MODEL_DOWNLOAD_URL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| DEFAULT_MODEL_DOWNLOAD_URL.to_string());

        {
            let Ok(mut g) = self.model_dl.lock() else {
                return self.model_setup_status();
            };
            if g.downloading {
                return self.model_setup_status();
            }
            self.download_cancel.store(false, Ordering::SeqCst);
            g.downloading = true;
            g.model_id = target_id;
            g.target_filename = target_filename.clone();
            g.downloaded_bytes = 0;
            g.total_bytes = 0;
            g.last_error.clear();
        }

        let dl_state = Arc::clone(&self.model_dl);
        let cancel_flag = Arc::clone(&self.download_cancel);
        tokio::spawn(async move {
            let final_path = target_dir.join(&target_filename);
            let part_path = target_dir.join(format!("{target_filename}.part"));
            let res: Result<(), String> = async {
                fs::create_dir_all(&target_dir).map_err(|e| {
                    format!(
                        "Could not create AI models folder ({}): {e}",
                        target_dir.display()
                    )
                })?;
                let mut existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                let mut dl_builder = reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(20))
                    .user_agent("SBTA-Model-Setup/3.2");
                if !crate::binance::use_env_proxy_opt_in() {
                    dl_builder = dl_builder.no_proxy();
                }
                let client = dl_builder
                    .build()
                    .map_err(|e| format!("HTTP client error: {e}"))?;

                let candidate_urls: Vec<String> = if url == DEFAULT_MODEL_DOWNLOAD_URL {
                    vec![url.clone(), DEFAULT_MODEL_FALLBACK_URL.to_string()]
                } else {
                    vec![url.clone()]
                };
                let mut selected_resp: Option<reqwest::Response> = None;
                let mut last_err = String::new();
                for cand_url in &candidate_urls {
                    let mut req = client.get(cand_url);
                    if existing > 0 {
                        req = req.header("Range", format!("bytes={existing}-"));
                    }
                    match req.send().await {
                        Ok(mut r) => {
                            let status = r.status();
                            if existing > 0 && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
                                let _ = fs::remove_file(&part_path);
                                existing = 0;
                                match client.get(cand_url).send().await {
                                    Ok(r2) => r = r2,
                                    Err(e) => {
                                        last_err = format!("Download retry error: {e}");
                                        continue;
                                    }
                                }
                            }
                            if r.status().is_success() {
                                selected_resp = Some(r);
                                break;
                            } else {
                                last_err = format!(
                                    "Model server returned HTTP {}",
                                    r.status().as_u16()
                                );
                            }
                        }
                        Err(e) => {
                            last_err = format!("Download connection error: {e}");
                        }
                    }
                }
                let mut resp = selected_resp.ok_or_else(|| {
                    if last_err.is_empty() {
                        "Model download server unavailable".to_string()
                    } else {
                        last_err
                    }
                })?;
                let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
                let append_mode = existing > 0 && is_partial;
                let content_len = resp.content_length().unwrap_or(0);
                let total_expected = if append_mode {
                    existing.saturating_add(content_len)
                } else {
                    existing = 0;
                    content_len
                };
                if let Ok(mut g) = dl_state.lock() {
                    g.downloaded_bytes = existing;
                    g.total_bytes = total_expected;
                }

                let mut file = if append_mode {
                    OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&part_path)
                        .map_err(|e| format!("Failed opening partial file: {e}"))?
                } else {
                    OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(&part_path)
                        .map_err(|e| format!("Failed creating model file: {e}"))?
                };

                let mut written = existing;
                while let Some(chunk) = resp
                    .chunk()
                    .await
                    .map_err(|e| format!("Stream interrupted cleanly (resumable): {e}"))?
                {
                    if cancel_flag.load(Ordering::SeqCst) {
                        return Err("Download paused (resumable anytime)".to_string());
                    }
                    file.write_all(&chunk)
                        .map_err(|e| format!("Disk write failed: {e}"))?;
                    written = written.saturating_add(chunk.len() as u64);
                    if let Ok(mut g) = dl_state.lock() {
                        g.downloaded_bytes = written;
                        if g.total_bytes < written {
                            g.total_bytes = total_expected;
                        }
                    }
                }
                file.flush().map_err(|e| format!("Disk flush failed: {e}"))?;
                drop(file);

                if total_expected > 0 && written < total_expected {
                    return Err(format!(
                        "Download ended early ({written} of {total_expected} bytes)"
                    ));
                }
                if target_filename.eq_ignore_ascii_case(DEFAULT_MODEL_FILENAME) {
                    let verify_path = part_path.clone();
                    let sha_res = tokio::task::spawn_blocking(move || {
                        crate::updater::verify_file_sha256(&verify_path, DEFAULT_MODEL_SHA256)
                    })
                    .await
                    .map_err(|e| format!("Model integrity check task failed: {e}"))?;
                    if let Err(err) = sha_res {
                        let _ = fs::remove_file(&part_path);
                        return Err(format!(
                            "AI model integrity check failed and partial file was removed: {err}"
                        ));
                    }
                }
                if final_path.exists() {
                    let _ = fs::remove_file(&final_path);
                }
                fs::rename(&part_path, &final_path)
                    .map_err(|e| format!("Failed finalizing AI model file: {e}"))?;
                Ok(())
            }
            .await;

            if let Ok(mut g) = dl_state.lock() {
                g.downloading = false;
                match res {
                    Ok(()) => {
                        g.last_error.clear();
                    }
                    Err(err) => {
                        g.last_error = err;
                    }
                }
            }
        });

        self.model_setup_status()
    }

    fn model_search_dirs() -> Vec<PathBuf> {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        search_dirs.push(Self::primary_models_dir());
        if let Ok(explicit_dir) = std::env::var("SBTA_MODELS_DIR") {
            let trimmed = explicit_dir.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if !search_dirs.contains(&p) {
                    search_dirs.push(p);
                }
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                search_dirs.push(PathBuf::from(trimmed).join("sbta/models"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                search_dirs.push(PathBuf::from(trimmed).join(".local/share/sbta/models"));
                search_dirs.push(PathBuf::from(trimmed).join("Library/Application Support/sbta/models"));
                search_dirs.push(PathBuf::from(trimmed).join("Downloads"));
            }
        }
        if let Ok(userprofile) = std::env::var("USERPROFILE") {
            let trimmed = userprofile.trim();
            if !trimmed.is_empty() {
                search_dirs.push(PathBuf::from(trimmed).join("Downloads"));
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                search_dirs.push(PathBuf::from(trimmed).join("sbta").join("models"));
            }
        }
        if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
            let trimmed = localappdata.trim();
            if !trimmed.is_empty() {
                search_dirs.push(PathBuf::from(trimmed).join("sbta").join("models"));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                search_dirs.push(dir.join("models"));
                if let Some(parent) = dir.parent() {
                    search_dirs.push(parent.join("share/sbta/models"));
                    search_dirs.push(parent.join("Resources/models"));
                }
            }
        }
        search_dirs
    }

    pub fn resolve_model_path() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("SBTA_MODEL_PATH") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let search_dirs = Self::model_search_dirs();
        for fname in MODEL_CANDIDATES {
            for dir in &search_dirs {
                let p = dir.join(fname);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        None
    }

    pub fn list_local_models(&self) -> HarnessModelCatalogResponse {
        let search_dirs = Self::model_search_dirs();
        let find_any = |names: &[&str]| -> Option<PathBuf> {
            for fname in names {
                for dir in &search_dirs {
                    let p = dir.join(fname);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
            None
        };
        let dl = self
            .model_dl
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let dl_pct = if dl.downloading && dl.total_bytes > 0 {
            round1(((dl.downloaded_bytes as f64 / dl.total_bytes as f64) * 100.0).clamp(0.0, 99.9))
        } else {
            0.0
        };

        let env_path = std::env::var("SBTA_MODEL_PATH")
            .ok()
            .map(|s| PathBuf::from(s.trim()))
            .filter(|p| p.is_file());
        let found = env_path.or_else(|| find_any(MODEL_CANDIDATES));
        let size_bytes = found
            .as_ref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let installed = found.is_some();
        let is_dl = dl.downloading && (dl.model_id == "aras-ai-3b" || dl.model_id.is_empty());

        let mut models: Vec<LocalAiModelCard> = vec![LocalAiModelCard {
            id: "aras-ai-3b".to_string(),
            display_title: ARAS_DISPLAY_NAME.to_string(),
            display_subtitle:
                "Fast private on-device Spot, Shariah screening, and Zakat intelligence."
                    .to_string(),
            approx_size_label: "2.7 GB".to_string(),
            installed,
            active: installed,
            recommended: true,
            supports_thinking: false,
            size_bytes,
            downloading: is_dl,
            download_progress_pct: if is_dl {
                dl_pct
            } else if installed {
                100.0
            } else {
                0.0
            },
            resolved_path: found,
            download_url: DEFAULT_MODEL_DOWNLOAD_URL.to_string(),
            target_filename: DEFAULT_MODEL_FILENAME.to_string(),
            kv_k: "f16".to_string(),
            kv_v: "f16".to_string(),
            default_temp: 0.45,
            default_top_p: 0.90,
        }];

        let (active_model_id, active_display_title, thinking_supported) = if installed {
            models[0].active = true;
            ("aras-ai-3b".to_string(), ARAS_DISPLAY_NAME.to_string(), false)
        } else {
            (String::new(), ARAS_PREPARING_NAME.to_string(), false)
        };

        HarnessModelCatalogResponse {
            active_model_id,
            active_display_title,
            thinking_supported,
            infer_binary_present: Self::resolve_infer_binary().is_some(),
            downloading_model_id: if dl.downloading && !dl.model_id.is_empty() {
                Some(dl.model_id)
            } else {
                None
            },
            models,
        }
    }

    pub fn resolve_active_model_card(&self) -> Option<LocalAiModelCard> {
        let cat = self.list_local_models();
        cat.models.into_iter().find(|m| m.active && m.installed)
    }

    pub fn resolve_active_model_path(&self) -> Option<PathBuf> {
        if let Some(card) = self.resolve_active_model_card() {
            if let Some(p) = card.resolved_path {
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        Self::resolve_model_path()
    }

    /// Zero-restart live hot-swap between installed local AI brains under `infer_slot` + `spawn_gate`.
    pub async fn switch_active_model(
        &self,
        ledger: &LedgerDb,
        target_id: &str,
    ) -> Result<HarnessModelCatalogResponse, String> {
        let target_norm = target_id.trim().to_ascii_lowercase();
        let cat = self.list_local_models();
        let target = cat
            .models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(&target_norm))
            .ok_or_else(|| format!("Unknown local AI model '{target_id}'."))?
            .clone();
        if !target.installed || target.resolved_path.is_none() {
            return Err(format!(
                "{} is not downloaded on this computer yet. Download it first.",
                target.display_title
            ));
        }

        let _permit = self.acquire_slot(true).await?;
        {
            let _in_proc_guard = self.spawn_gate.lock().await;
            let (primary_ep_path, _, _) = Self::resolve_endpoint_paths();
            let _file_lock = acquire_spawn_lock(&primary_ep_path).await?;

            ledger.set_meta("active_local_model_id", &target.id)?;
            if let Ok(mut w) = self.active_model_override.write() {
                *w = Some(target.id.clone());
            }

            {
                if let Ok(mut guard) = self.worker.lock() {
                    if let Some(prev) = guard.take() {
                        match prev {
                            WorkerHandle::Owned(mut old) => {
                                let _ = old.child.kill();
                                let _ = old.child.wait();
                                remove_endpoint_if_pid_matches(&old.endpoint_path, old.pid);
                            }
                            WorkerHandle::Attached(att) => {
                                terminate_sbta_infer_pid(att.pid);
                                remove_endpoint_if_pid_matches(&att.endpoint_path, att.pid);
                            }
                        }
                    }
                }
            }
            if let Some(stale) = read_endpoint_file(&primary_ep_path) {
                if is_sbta_infer_pid_alive(stale.pid) {
                    terminate_sbta_infer_pid(stale.pid);
                }
                let _ = fs::remove_file(&primary_ep_path);
            }
        }

        let _ = self.ensure_ready().await?;
        Ok(self.list_local_models())
    }

    pub fn resolve_lora_path() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("SBTA_LORA_PATH") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let search_dirs = Self::model_search_dirs();
        for fname in LORA_CANDIDATES {
            for dir in &search_dirs {
                let p = dir.join(fname);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Resolves `(primary_write_path, optional_readonly_shared_fallback, is_shared_default)`.
    ///
    /// - Normally writes & reads `~/.local/share/sbta/vault/infer_endpoint.json`.
    /// - When `SBTA_VAULT_DIR` is isolated (e.g. headless verification), never writes to
    ///   `~/.local/share/sbta/vault`, but still checks it read-only to reuse an already-healthy
    ///   matching `sbta-infer` instead of spawning a duplicate 4.5 GB process.
    /// - When `SBTA_INFER_ENDPOINT_FILE` is set explicitly, isolates completely for tests.
    pub fn resolve_endpoint_paths() -> (PathBuf, Option<PathBuf>, bool) {
        if let Ok(explicit) = std::env::var("SBTA_INFER_ENDPOINT_FILE") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return (PathBuf::from(trimmed), None, false);
            }
        }
        let shared_default = canonical_home_vault_dir().join("infer_endpoint.json");
        if !current_process_is_sbta_live() {
            // Test harnesses (`cargo test`) never write to the user's live vault registry,
            // though they may still attach read-only to an already-healthy matching worker.
            let isolated = std::env::temp_dir()
                .join(format!("sbta_infer_ep_{}.json", std::process::id()));
            return (isolated, Some(shared_default), false);
        }
        let primary = VaultManager::resolve_default_dir().join("infer_endpoint.json");
        if primary == shared_default {
            (primary, None, true)
        } else {
            (primary, Some(shared_default), false)
        }
    }

    fn optimal_threads() -> usize {
        if let Ok(raw) = std::env::var("SBTA_INFER_THREADS") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if (1..=32).contains(&n) {
                    return n;
                }
            }
        }
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        // Physical cores (half of SMT) avoid cache thrashing for 4B Q4_K_M memory-bound decode
        (logical / 2).clamp(4, 8)
    }

    async fn try_attach_from_file(
        &self,
        path: &Path,
        model_path: &Path,
        lora_path: Option<&Path>,
        is_shared_default: bool,
    ) -> Option<(u16, u32, PathBuf, bool, usize)> {
        let ep = read_endpoint_file(path)?;
        if ep.api_key.trim().is_empty() {
            return None;
        }
        if !endpoint_matches_target(&ep, model_path, lora_path) {
            return None;
        }
        if !is_sbta_infer_pid_alive(ep.pid) {
            return None;
        }
        if !self.health_check(ep.port, &ep.api_key).await {
            return None;
        }
        let threads = if ep.threads > 0 {
            ep.threads
        } else {
            Self::optimal_threads()
        };
        let lora_active = lora_path.is_some();
        if let Ok(mut guard) = self.worker.lock() {
            // Never overwrite an already-live Owned worker handle with Attached (prevents child handle leak)
            let keep_existing = match guard.as_mut() {
                Some(WorkerHandle::Owned(w)) => w.child.try_wait().ok().flatten().is_none(),
                _ => false,
            };
            if !keep_existing {
                *guard = Some(WorkerHandle::Attached(AttachedWorker {
                    port: ep.port,
                    pid: ep.pid,
                    model_path: model_path.to_path_buf(),
                    lora_path: lora_path.map(Path::to_path_buf),
                    threads,
                    started_by_pid: ep.started_by_pid,
                    endpoint_path: path.to_path_buf(),
                    is_shared_default,
                    api_key: ep.api_key,
                }));
            }
        }
        Some((ep.port, ep.pid, model_path.to_path_buf(), lora_active, threads))
    }

    /// Lazily attaches to an already-healthy shared `sbta-infer` worker or spawns a single
    /// shared loopback worker under a cross-process lockfile.
    pub async fn ensure_ready(&self) -> Result<(u16, u32, PathBuf, bool, usize), String> {
        let active_card = self.resolve_active_model_card();
        let model_path = active_card
            .as_ref()
            .and_then(|c| c.resolved_path.clone())
            .or_else(|| self.resolve_active_model_path())
            .ok_or_else(|| {
                "No local Aras AI model found. Download an On-Device AI Brain in Setup or Account."
                    .to_string()
            })?;
        let lora_path = Self::resolve_lora_path();
        let (primary_ep_path, readonly_shared_path, is_shared_default) =
            Self::resolve_endpoint_paths();

        // Fast path 1: check our current in-memory handle (owned or attached)
        let existing = {
            let mut guard = self
                .worker
                .lock()
                .map_err(|_| "harness mutex poisoned".to_string())?;
            if let Some(w) = guard.as_mut() {
                if w.matches_model(&model_path, lora_path.as_deref()) && w.is_process_alive() {
                    Some(w.info())
                } else {
                    if let Some(WorkerHandle::Owned(mut old)) = guard.take() {
                        let _ = old.child.kill();
                        let _ = old.child.wait();
                    }
                    None
                }
            } else {
                None
            }
        };
        if let Some(info) = existing {
            // Process is already verified alive and model-matched in this process.
            // Never spawn a duplicate worker just because CPU prefill delayed `/health` > 800ms.
            return Ok(info);
        }

        // Fast path 2: check existing shared endpoint file(s) without acquiring spawn lock
        if let Some(info) = self
            .try_attach_from_file(
                &primary_ep_path,
                &model_path,
                lora_path.as_deref(),
                is_shared_default,
            )
            .await
        {
            return Ok(info);
        }
        if let Some(ref shared_ro) = readonly_shared_path {
            if let Some(info) = self
                .try_attach_from_file(shared_ro, &model_path, lora_path.as_deref(), false)
                .await
            {
                return Ok(info);
            }
        }

        // Slow path: serialize within this process AND across processes via lockfile
        let _in_proc_guard = self.spawn_gate.lock().await;

        // Re-check our in-memory worker AFTER acquiring `spawn_gate` (another request in this
        // same process may have just finished spawning while we waited!)
        {
            let mut guard = self
                .worker
                .lock()
                .map_err(|_| "harness mutex poisoned".to_string())?;
            if let Some(w) = guard.as_mut() {
                if w.matches_model(&model_path, lora_path.as_deref()) && w.is_process_alive() {
                    return Ok(w.info());
                }
            }
        }

        let _file_lock = acquire_spawn_lock(&primary_ep_path).await?;

        // Re-check endpoint file(s) AFTER acquiring locks (another process may have just finished spawning)
        if let Some(info) = self
            .try_attach_from_file(
                &primary_ep_path,
                &model_path,
                lora_path.as_deref(),
                is_shared_default,
            )
            .await
        {
            return Ok(info);
        }
        if let Some(ref shared_ro) = readonly_shared_path {
            if let Some(info) = self
                .try_attach_from_file(shared_ro, &model_path, lora_path.as_deref(), false)
                .await
            {
                return Ok(info);
            }
        }

        // Clean up any stale/hung/orphaned worker referenced by our primary endpoint file
        if let Some(stale) = read_endpoint_file(&primary_ep_path) {
            if is_sbta_infer_pid_alive(stale.pid) {
                let healthy = !stale.api_key.trim().is_empty()
                    && self.health_check(stale.port, &stale.api_key).await;
                if !healthy || !other_sbta_live_running(std::process::id()) {
                    terminate_sbta_infer_pid(stale.pid);
                }
            }
            let _ = fs::remove_file(&primary_ep_path);
        }

        // In shared default mode, gracefully shut down any orphaned `sbta-infer` workers whose
        // parent `sbta-live` already exited (prevents 4.5 GB RAM / CPU leaks after GUI close).
        if is_shared_default {
            reap_orphaned_sbta_infer_workers(None);
        }

        // Clean up any dead/unhealthy owned child handle in this process
        {
            let mut guard = self
                .worker
                .lock()
                .map_err(|_| "harness mutex poisoned".to_string())?;
            if let Some(WorkerHandle::Owned(mut old)) = guard.take() {
                let _ = old.child.kill();
                let _ = old.child.wait();
            }
        }

        let bin = Self::resolve_infer_binary()
            .ok_or_else(|| "sbta-infer native binary not found".to_string())?;
        let threads = Self::optimal_threads();
        let threads_batch = threads;

        // Reserve a free ephemeral loopback port
        let port = {
            let sock = TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("failed binding ephemeral harness port: {e}"))?;
            sock.local_addr()
                .map_err(|e| format!("failed reading ephemeral port: {e}"))?
                .port()
        };

        let ctx_size = std::env::var("SBTA_INFER_CTX")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v.clamp(1536, 8192))
            .unwrap_or(4096);
        let idle_sleep_secs = std::env::var("SBTA_INFER_IDLE_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .map(|v| v.clamp(60, 86_400))
            .unwrap_or(600);

        let (kv_k, kv_v) = active_card
            .as_ref()
            .map(|c| (c.kv_k.as_str(), c.kv_v.as_str()))
            .unwrap_or(("f16", "f16"));

        let mut cmd = Command::new(&bin);
        cmd.arg("-m")
            .arg(&model_path)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--ctx-size",
                &ctx_size.to_string(),
                "--threads",
                &threads.to_string(),
                "--threads-batch",
                &threads_batch.to_string(),
                "--batch-size",
                "512",
                "--ubatch-size",
                "512",
                "--cache-type-k",
                kv_k,
                "--cache-type-v",
                kv_v,
                "--flash-attn",
                "off",
                "--load-mode",
                "none",
                "--parallel",
                "1",
                "--cache-prompt",
                "--slot-prompt-similarity",
                "0.5",
                "--sleep-idle-seconds",
                &idle_sleep_secs.to_string(),
                "--no-webui",
                "--api-key",
                &self.infer_api_key,
                "--jinja",
                "--reasoning",
                "off",
                "--reasoning-format",
                "none",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        configure_no_window(&mut cmd);

        if let Some(ref lp) = lora_path {
            cmd.arg("--lora").arg(lp);
        }

        struct SpawnChildGuard(Option<Child>);
        impl Drop for SpawnChildGuard {
            fn drop(&mut self) {
                if let Some(mut c) = self.0.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }

        let child = cmd
            .spawn()
            .map_err(|e| format!("failed spawning sbta-infer ({}): {e}", bin.display()))?;
        let pid = child.id();
        let mut child_guard = SpawnChildGuard(Some(child));
        let lora_active = lora_path.is_some();

        // Wait up to 45s for 3B/4B weights to map into memory on CPU; fail fast if process exits.
        // If this future is cancelled mid-wait (e.g. client timeout), `child_guard` kills the
        // abandoned process on Drop so duplicate 3 GB `sbta-infer` workers can never accumulate.
        let mut ready = false;
        for _ in 0..450 {
            if let Some(ref mut c) = child_guard.0 {
                if let Ok(Some(status)) = c.try_wait() {
                    child_guard.0 = None;
                    return Err(format!("sbta-infer exited early with status {status}"));
                }
            }
            if self.health_check(port, &self.infer_api_key).await {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        if !ready {
            return Err("sbta-infer did not become healthy within 45s".to_string());
        }

        let Some(child) = child_guard.0.take() else {
            return Err("sbta-infer child handle missing after health check".to_string());
        };

        let record = SharedInferEndpoint {
            pid,
            port,
            model_path: canonical_string(&model_path),
            lora_path: lora_path.as_deref().map(canonical_string),
            threads,
            started_by_pid: std::process::id(),
            started_at_unix: unix_now_secs(),
            api_key: self.infer_api_key.clone(),
        };
        let _ = write_endpoint_file_atomic(&primary_ep_path, &record);

        {
            let mut guard = self
                .worker
                .lock()
                .map_err(|_| "harness mutex poisoned".to_string())?;
            *guard = Some(WorkerHandle::Owned(OwnedWorker {
                child,
                port,
                pid,
                model_path: model_path.clone(),
                lora_path,
                threads,
                endpoint_path: primary_ep_path,
                is_shared_default,
                api_key: self.infer_api_key.clone(),
            }));
        }

        Ok((port, pid, model_path, lora_active, threads))
    }

    async fn health_check(&self, port: u16, api_key: &str) -> bool {
        let url = format!("http://127.0.0.1:{port}/health");
        let mut req = self.http.get(&url).timeout(Duration::from_millis(2500));
        if !api_key.is_empty() {
            req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
        match req.send().await {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }

    pub async fn status(&self) -> HarnessStatus {
        let last = self
            .timings
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        match self.ensure_ready().await {
            Ok((port, pid, model_path, lora_active, threads)) => {
                let model_label = ARAS_DISPLAY_NAME.to_string();
                let mode = if lora_active {
                    "aras-ai-lora".to_string()
                } else {
                    "aras-ai-local".to_string()
                };
                HarnessStatus {
                    connected: true,
                    engine: "sbta-local-ai".to_string(),
                    model: model_label,
                    model_path: model_path.display().to_string(),
                    lora_active,
                    endpoint: format!("http://127.0.0.1:{port}/v1/chat/completions"),
                    mode,
                    threads,
                    rss_mb: read_process_rss_mb(pid),
                    last_prefill_tok_s: round1(last.prefill_tok_s),
                    last_decode_tok_s: round1(last.decode_tok_s),
                    last_ttft_ms: round1(last.ttft_ms),
                }
            }
            Err(_) => HarnessStatus {
                connected: false,
                engine: "deterministic-fallback".to_string(),
                model: ARAS_PREPARING_NAME.to_string(),
                model_path: Self::resolve_model_path()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                lora_active: false,
                endpoint: String::new(),
                mode: "deterministic_fallback".to_string(),
                threads: Self::optimal_threads(),
                rss_mb: 0.0,
                last_prefill_tok_s: 0.0,
                last_decode_tok_s: 0.0,
                last_ttft_ms: 0.0,
            },
        }
    }

    /// Runs a single-turn natural-language chat completion via the shared loopback harness.
    pub async fn chat_complete(
        &self,
        system: &str,
        user: &str,
        max_tokens: u32,
        enable_thinking: bool,
    ) -> Result<HarnessCompletion, String> {
        let turns = vec![("user".to_string(), user.to_string())];
        self.chat_complete_history(system, &turns, max_tokens, enable_thinking, 0.45)
            .await
    }

    /// Runs a multi-turn natural-language chat completion preserving conversation context & KV cache.
    pub async fn chat_complete_history(
        &self,
        system: &str,
        history: &[(String, String)],
        max_tokens: u32,
        enable_thinking: bool,
        temperature: f64,
    ) -> Result<HarnessCompletion, String> {
        let _permit = self.acquire_slot(true).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let active_card = self.resolve_active_model_card();
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();
        let top_p = active_card.as_ref().map(|c| c.default_top_p).unwrap_or(0.92);
        let eff_temp = if enable_thinking {
            active_card.as_ref().map(|c| c.default_temp).unwrap_or(0.60)
        } else {
            temperature
        };

        let payload = build_chat_payload_v2(
            &model_label,
            system,
            history,
            max_tokens,
            enable_thinking,
            eff_temp,
            top_p,
            false,
        );
        self.execute_completion(&url, pid, &model_label, &payload).await
    }

    /// Streams a multi-turn natural-language chat completion token-by-token from `sbta-infer`,
    /// forwarding clean `<think>`-stripped, em-dash-sanitized text deltas into `delta_tx`.
    pub async fn chat_complete_stream(
        &self,
        system: &str,
        history: &[(String, String)],
        max_tokens: u32,
        enable_thinking: bool,
        temperature: f64,
        delta_tx: mpsc::Sender<String>,
    ) -> Result<HarnessCompletion, String> {
        let (chunk_tx, mut chunk_rx) = mpsc::channel::<StreamChunk>(64);
        let fwd = tokio::spawn(async move {
            while let Some(chunk) = chunk_rx.recv().await {
                if let StreamChunk::Answer(s) = chunk {
                    if delta_tx.send(s).await.is_err() {
                        break;
                    }
                }
            }
        });
        let mode = if enable_thinking {
            ThinkingMode::Deep
        } else {
            ThinkingMode::Fast
        };
        let res = self
            .chat_complete_stream_v2(system, history, max_tokens, mode, temperature, chunk_tx)
            .await;
        let _ = fwd.await;
        res
    }

    /// Streams both optional deep-reasoning deltas (`StreamChunk::Thinking`) and final answer deltas
    /// (`StreamChunk::Answer`) with zero chain-of-thought leakage into the main reply.
    pub async fn chat_complete_stream_v2(
        &self,
        system: &str,
        history: &[(String, String)],
        max_tokens: u32,
        thinking_mode: ThinkingMode,
        temperature: f64,
        chunk_tx: mpsc::Sender<StreamChunk>,
    ) -> Result<HarnessCompletion, String> {
        let _permit = self.acquire_slot(true).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let active_card = self.resolve_active_model_card();
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();
        let enable_thinking = thinking_mode == ThinkingMode::Deep;
        let top_p = active_card.as_ref().map(|c| c.default_top_p).unwrap_or(0.92);
        let eff_temp = if enable_thinking {
            active_card.as_ref().map(|c| c.default_temp).unwrap_or(0.60)
        } else {
            temperature
        };

        let payload = build_chat_payload_v2(
            &model_label,
            system,
            history,
            max_tokens,
            enable_thinking,
            eff_temp,
            top_p,
            true,
        );

        let t0 = Instant::now();
        let api_key = self.active_worker_api_key();
        let mut req = self.http.post(&url).json(&payload);
        if !api_key.is_empty() {
            req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let mut resp = req
            .send()
            .await
            .map_err(|e| format!("harness stream request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "harness HTTP {status}: {}",
                &body[..body.len().min(200)]
            ));
        }

        let mut line_buf = String::new();
        let mut utf8_carry: Vec<u8> = Vec::new();
        let mut filter = if enable_thinking {
            StreamThinkFilter::new_with_prefill_guard()
        } else {
            StreamThinkFilter::new()
        };
        let mut full_text = String::new();
        let mut first_token_ms: Option<f64> = None;
        let mut streamed_chunks: u64 = 0;
        let mut prefill_tok_s = 0.0;
        let mut decode_tok_s = 0.0;
        let mut prompt_ms: Option<f64> = None;
        let mut prompt_tokens: u64 = 0;
        let mut completion_tokens: u64 = 0;
        let mut done = false;

        while !done {
            let maybe_chunk = resp
                .chunk()
                .await
                .map_err(|e| format!("harness stream chunk error: {e}"))?;
            let Some(bytes) = maybe_chunk else {
                break;
            };
            utf8_carry.extend_from_slice(&bytes);
            let valid_len = match std::str::from_utf8(&utf8_carry) {
                Ok(_) => utf8_carry.len(),
                Err(err) => err.valid_up_to(),
            };
            if valid_len > 0 {
                if let Ok(s) = std::str::from_utf8(&utf8_carry[..valid_len]) {
                    line_buf.push_str(s);
                }
                utf8_carry.drain(..valid_len);
            }

            while let Some(nl) = line_buf.find('\n') {
                let raw_line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);

                let Some(data) = raw_line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    done = true;
                    break;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };

                let delta_obj = val
                    .get("choices")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|c| c.get("delta"));

                if enable_thinking {
                    if let Some(reason_str) = delta_obj
                        .and_then(|d| d.get("reasoning_content"))
                        .and_then(serde_json::Value::as_str)
                    {
                        if !reason_str.is_empty() {
                            let clean_r = reason_str.replace('—', " - ");
                            let _ = chunk_tx.send(StreamChunk::Thinking(clean_r)).await;
                        }
                    }
                }

                if let Some(delta_str) = delta_obj
                    .and_then(|d| d.get("content"))
                    .and_then(serde_json::Value::as_str)
                {
                    if !delta_str.is_empty() {
                        streamed_chunks += 1;
                        let clean = filter.push(delta_str);
                        if !clean.is_empty() {
                            if first_token_ms.is_none() {
                                first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            full_text.push_str(&clean);
                            let _ = chunk_tx.send(StreamChunk::Answer(clean)).await;
                        }
                    }
                }

                if let Some(t) = val.get("timings") {
                    if let Some(v) = t.get("prompt_per_second").and_then(serde_json::Value::as_f64)
                    {
                        prefill_tok_s = v;
                    }
                    if let Some(v) = t
                        .get("predicted_per_second")
                        .and_then(serde_json::Value::as_f64)
                    {
                        decode_tok_s = v;
                    }
                    if let Some(v) = t.get("prompt_ms").and_then(serde_json::Value::as_f64) {
                        prompt_ms = Some(v);
                    }
                    if let Some(v) = t.get("prompt_n").and_then(serde_json::Value::as_u64) {
                        prompt_tokens = v;
                    }
                    if let Some(v) = t.get("predicted_n").and_then(serde_json::Value::as_u64) {
                        completion_tokens = v;
                    }
                }
                if let Some(u) = val.get("usage") {
                    if prompt_tokens == 0 {
                        if let Some(v) = u.get("prompt_tokens").and_then(serde_json::Value::as_u64)
                        {
                            prompt_tokens = v;
                        }
                    }
                    if completion_tokens == 0 {
                        if let Some(v) =
                            u.get("completion_tokens").and_then(serde_json::Value::as_u64)
                        {
                            completion_tokens = v;
                        }
                    }
                }
            }
        }

        let tail = filter.finish();
        if !tail.is_empty() {
            if first_token_ms.is_none() {
                first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
            full_text.push_str(&tail);
            let _ = chunk_tx.send(StreamChunk::Answer(tail)).await;
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = prompt_ms.or(first_token_ms).unwrap_or(total_ms);
        if completion_tokens == 0 {
            completion_tokens = streamed_chunks;
        }
        if decode_tok_s <= 0.0 && completion_tokens > 0 {
            let decode_secs = ((total_ms - ttft_ms).max(1.0)) / 1000.0;
            decode_tok_s = completion_tokens as f64 / decode_secs;
        }
        if prefill_tok_s <= 0.0 && prompt_tokens > 0 && ttft_ms > 0.0 {
            prefill_tok_s = prompt_tokens as f64 / (ttft_ms / 1000.0);
        }

        if let Ok(mut g) = self.timings.lock() {
            g.prefill_tok_s = prefill_tok_s;
            g.decode_tok_s = decode_tok_s;
            g.ttft_ms = ttft_ms;
        }

        Ok(HarnessCompletion {
            text: full_text.trim().to_string(),
            model_used: model_label,
            prefill_tok_s: round1(prefill_tok_s),
            decode_tok_s: round1(decode_tok_s),
            ttft_ms: round1(ttft_ms),
            total_ms: round1(total_ms),
            prompt_tokens,
            completion_tokens,
            rss_mb: read_process_rss_mb(pid),
        })
    }

    /// Runs JSON-Schema grammar-constrained generation forcing Aras AI 4B to emit valid typed JSON
    /// for a Spot-only trading algorithm genome (0% parse failures).
    pub async fn propose_algorithm_json(
        &self,
        system: &str,
        user: &str,
    ) -> Result<(AlgoProposalJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(false).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let schema = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["algo_family", "entry_bps", "stop_loss_bps", "take_profit_bps", "max_alloc_bps", "rationale"],
            "properties": {
                "algo_family": {
                    "type": "string",
                    "enum": [
                        "ema_ribbon_breakout",
                        "vwap_spot_pullback",
                        "donchian_trend_follow",
                        "atr_mean_reversion",
                        "vol_squeeze_long"
                    ]
                },
                "entry_bps": { "type": "integer", "minimum": 20, "maximum": 140 },
                "stop_loss_bps": { "type": "integer", "minimum": 110, "maximum": 450 },
                "take_profit_bps": { "type": "integer", "minimum": 260, "maximum": 1500 },
                "max_alloc_bps": { "type": "integer", "minimum": 400, "maximum": 1800 },
                "rationale": {
                    "type": "string",
                    "minLength": 12,
                    "maxLength": 110,
                    "pattern": "^[A-Za-z][A-Za-z0-9 ,./-]{11,109}$"
                }
            }
        });

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": 180,
            "temperature": 0.2,
            "top_p": 0.85,
            "top_k": 20,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "algo_proposal",
                    "strict": true,
                    "schema": schema
                }
            },
            "reasoning_budget": 0,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let parsed: AlgoProposalJson = serde_json::from_str(comp.text.trim())
            .map_err(|e| format!("JSON-Schema parse error: {e} | raw={}", comp.text))?;
        Ok((parsed, comp))
    }

    /// Strict JSON-Schema constrained multi-move autonomous 1x Spot trade plan (zero invalid actions).
    pub async fn propose_trade_plan_json(
        &self,
        system: &str,
        user: &str,
        max_cap_bps: i64,
    ) -> Result<(TradePlanJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(false).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let schema = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "required": [
                "action", "alloc_bps", "target_reserve_bps", "stop_loss_bps", "take_profit_bps",
                "next_move_if_up", "next_move_if_down", "rationale"
            ],
            "properties": {
                "action": { "type": "string", "enum": ["BUY_SPOT", "WAIT_CASH", "EXIT_SPOT"] },
                "alloc_bps": { "type": "integer", "minimum": 0, "maximum": max_cap_bps.clamp(200, 5000) },
                "target_reserve_bps": { "type": "integer", "minimum": 500, "maximum": 9000 },
                "stop_loss_bps": { "type": "integer", "minimum": 0, "maximum": 800 },
                "take_profit_bps": { "type": "integer", "minimum": 0, "maximum": 2500 },
                "next_move_if_up": { "type": "string", "minLength": 8, "maxLength": 140 },
                "next_move_if_down": { "type": "string", "minLength": 8, "maxLength": 140 },
                "rationale": { "type": "string", "minLength": 10, "maxLength": 160 }
            }
        });

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": 240,
            "temperature": 0.15,
            "top_p": 0.85,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "trade_plan",
                    "strict": true,
                    "schema": schema
                }
            },
            "reasoning_budget": 0,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let parsed: TradePlanJson = serde_json::from_str(comp.text.trim())
            .map_err(|e| format!("TradePlan JSON parse error: {e} | raw={}", comp.text))?;
        Ok((parsed, comp))
    }

    /// Strict JSON-Schema constrained active position review (HOLD / TRIM / EXIT_SPOT / TRAIL_TIGHT).
    pub async fn propose_position_decision_json(
        &self,
        system: &str,
        user: &str,
    ) -> Result<(PositionDecisionJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(false).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let schema = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["action", "trim_pct", "new_stop_loss_bps", "rationale"],
            "properties": {
                "action": { "type": "string", "enum": ["HOLD", "TRIM", "EXIT_SPOT", "TRAIL_TIGHT"] },
                "trim_pct": { "type": "integer", "minimum": 0, "maximum": 100 },
                "new_stop_loss_bps": { "type": "integer", "minimum": -500, "maximum": 800 },
                "rationale": { "type": "string", "minLength": 10, "maxLength": 160 }
            }
        });

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": 180,
            "temperature": 0.15,
            "top_p": 0.85,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "position_decision",
                    "strict": true,
                    "schema": schema
                }
            },
            "reasoning_budget": 0,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let parsed: PositionDecisionJson = serde_json::from_str(comp.text.trim())
            .map_err(|e| format!("PositionDecision JSON parse error: {e} | raw={}", comp.text))?;
        Ok((parsed, comp))
    }

    /// Strict JSON-Schema news-type, intensity (0-10), direction & Shariah impact classifier.
    pub async fn classify_news_json(
        &self,
        symbol: &str,
        headline: &str,
    ) -> Result<(NewsClassificationJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(false).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let schema = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["news_type", "intensity", "decay_hours", "direction", "action_bias", "reasoning"],
            "properties": {
                "news_type": {
                    "type": "string",
                    "enum": ["macro_rates", "exchange_hack", "coin_catalyst", "regulatory_legal", "shariah_riba_shift", "market_noise"]
                },
                "intensity": { "type": "integer", "minimum": 0, "maximum": 10 },
                "decay_hours": { "type": "integer", "minimum": 1, "maximum": 336 },
                "direction": { "type": "string", "enum": ["bullish", "bearish", "neutral", "caution_shariah"] },
                "action_bias": {
                    "type": "string",
                    "enum": ["trade_with_plan", "widen_stop_reduce_size", "stay_in_cash", "block_coin_shariah"]
                },
                "reasoning": { "type": "string", "minLength": 10, "maxLength": 160 }
            }
        });

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": 180,
            "temperature": 0.1,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "news_classification",
                    "strict": true,
                    "schema": schema
                }
            },
            "reasoning_budget": 0,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                {
                    "role": "system",
                    "content": "You are Aras AI classifying live crypto headlines for Halal 1x Spot risk in strict JSON.\n\
Rubric:\n\
- news_type: 'exchange_hack' for hacks/breaches/exploits/outages; 'shariah_riba_shift' ONLY for confirmed interest-bearing lending, gambling, or haram business pivots (NEVER data breaches or geopolitics); 'regulatory_legal' for laws/SEC/court actions; 'macro_rates' for Fed/CPI/rates; 'coin_catalyst' for upgrades/ETFs/adoption; 'market_noise' for routine price chatter or opinion.\n\
- intensity: 0-3 routine noise, 4-6 moderate event, 7-8 major shock, 9-10 existential hack/insolvency/delisting.\n\
- action_bias: 'trade_with_plan' for any intensity <= 4 non-Shariah news; 'widen_stop_reduce_size' for intensity 5-6 bearish; 'stay_in_cash' ONLY for intensity >= 7 bearish shocks; 'block_coin_shariah' ONLY for confirmed shariah_riba_shift with intensity >= 6."
                },
                {
                    "role": "user",
                    "content": format!("Classify this live headline for {symbol}: \"{headline}\"")
                }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let parsed: NewsClassificationJson = serde_json::from_str(comp.text.trim())
            .map_err(|e| format!("NewsClassification JSON parse error: {e} | raw={}", comp.text))?;
        let parsed = normalize_news_classification(parsed, headline);
        Ok((parsed, comp))
    }

    /// Fast ambient executive intelligence synthesis (non-interactive slot).
    /// Focuses the LLM on the 6 core executive narrative slots (`POSTURE`, `HEADLINE`,
    /// `REASONING`, `TRADES`, `PERFORMANCE`, `ALERTS`) with `max_tokens: 155` headroom so it
    /// finishes cleanly in <9.5s on CPU without mid-number truncation.
    pub async fn synthesize_ambient_pulse_json(
        &self,
        sys: &str,
        compact_state: &str,
    ) -> Result<(AmbientPulseJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(false).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();
        let max_tokens: u32 = 155;

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": max_tokens,
            "temperature": 0.25,
            "top_p": 0.88,
            "top_k": 20,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": sys },
                { "role": "user", "content": compact_state }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let hit_cap = comp.completion_tokens >= max_tokens as u64;
        let parsed = parse_ambient_pulse_output(&comp.text, hit_cap)
            .map_err(|e| format!("AmbientPulse parse error: {e} | raw={}", comp.text))?;
        Ok((parsed, comp))
    }

    /// Compact coin-specific thesis synthesis (interactive priority slot).
    /// Omits `response_format`/`reasoning_budget` for `sbta-infer --reasoning off` compatibility.
    pub async fn synthesize_coin_brief_json(
        &self,
        sys: &str,
        compact_coin_state: &str,
    ) -> Result<(CoinBriefJson, HarnessCompletion), String> {
        let _permit = self.acquire_slot(true).await?;
        let (port, pid, _model_path, _, _) = self.ensure_ready().await?;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let payload = serde_json::json!({
            "model": &model_label,
            "stream": false,
            "cache_prompt": true,
            "max_tokens": 95,
            "temperature": 0.25,
            "top_p": 0.85,
            "top_k": 20,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": sys },
                { "role": "user", "content": compact_coin_state }
            ]
        });

        let comp = self.execute_completion(&url, pid, &model_label, &payload).await?;
        let parsed = parse_coin_brief_output(&comp.text)
            .map_err(|e| format!("CoinBrief parse error: {e} | raw={}", comp.text))?;
        Ok((parsed, comp))
    }

    async fn execute_completion(
        &self,
        url: &str,
        pid: u32,
        model_label: &str,
        payload: &serde_json::Value,
    ) -> Result<HarnessCompletion, String> {
        let t0 = Instant::now();
        let api_key = self.active_worker_api_key();
        let mut req = self.http.post(url).json(payload);
        if !api_key.is_empty() {
            req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("harness request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "harness HTTP {status}: {}",
                &body[..body.len().min(200)]
            ));
        }
        let val: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| format!("harness JSON decode failed: {e}"))?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let raw_content = val
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let text = strip_think_tags(raw_content);

        let timings = val.get("timings");
        let prefill_tok_s = timings
            .and_then(|t| t.get("prompt_per_second"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let decode_tok_s = timings
            .and_then(|t| t.get("predicted_per_second"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let prompt_ms = timings
            .and_then(|t| t.get("prompt_ms"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(total_ms);
        let prompt_tokens = timings
            .and_then(|t| t.get("prompt_n"))
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                val.get("usage")
                    .and_then(|u| u.get("prompt_tokens"))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0);
        let completion_tokens = timings
            .and_then(|t| t.get("predicted_n"))
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                val.get("usage")
                    .and_then(|u| u.get("completion_tokens"))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0);

        if let Ok(mut g) = self.timings.lock() {
            g.prefill_tok_s = prefill_tok_s;
            g.decode_tok_s = decode_tok_s;
            g.ttft_ms = prompt_ms;
        }

        Ok(HarnessCompletion {
            text,
            model_used: model_label.to_string(),
            prefill_tok_s: round1(prefill_tok_s),
            decode_tok_s: round1(decode_tok_s),
            ttft_ms: round1(prompt_ms),
            total_ms: round1(total_ms),
            prompt_tokens,
            completion_tokens,
            rss_mb: read_process_rss_mb(pid),
        })
    }

    /// Runs an end-to-end speed + GBNF grammar validity benchmark on the active local Aras AI model.
    pub async fn run_benchmark(&self) -> Result<HarnessBenchmark, String> {
        let (_, pid, _model_path, _, threads) = self.ensure_ready().await?;
        let model_label = ARAS_DISPLAY_NAME.to_string();

        let chat = self
            .chat_complete(
                "You are Aras AI, SBTA's local Finance & Shariah Companion. Domain rules: (1) Two-Layer Accounting separates personal Binance Card outflows from Trading Capital and Pure Spot P&L so personal spending never shows as a fake trading loss. (2) Spot-only trading buys real underlying coins directly with zero leverage, zero shorting, and zero riba. Use ONLY these verified facts. Reply in 2 crisp sentences.",
                "Explain why personal Binance Card spending must be separated from Trading Capital and how Spot-only eliminates riba.",
                110,
                false,
            )
            .await?;

        let (proposal, grammar_comp) = match self
            .propose_algorithm_json(
                "You are a quantitative Spot-only algorithm proposer. Emit valid JSON matching the schema with a concise plain-English rationale phrase.",
                "Propose a conservative Halal Spot algorithm for BTCUSDT on 4h horizon during bullish_macro news.",
            )
            .await
        {
            Ok((p, c)) => (Some(p), Some(c)),
            Err(_) => (None, None),
        };

        Ok(HarnessBenchmark {
            ok: true,
            model: model_label,
            engine: "sbta-rust-native-harness".to_string(),
            threads,
            rss_mb: read_process_rss_mb(pid),
            chat_prefill_tok_s: chat.prefill_tok_s,
            chat_decode_tok_s: chat.decode_tok_s,
            chat_ttft_ms: chat.ttft_ms,
            chat_tokens: chat.completion_tokens,
            chat_sample: chat.text,
            grammar_valid: proposal.is_some(),
            grammar_decode_tok_s: grammar_comp.map(|c| c.decode_tok_s).unwrap_or(0.0),
            grammar_proposal: proposal,
        })
    }
}

#[cfg(test)]
fn build_chat_payload(
    model_label: &str,
    system: &str,
    history: &[(String, String)],
    max_tokens: u32,
    enable_thinking: bool,
    temperature: f64,
    stream: bool,
) -> serde_json::Value {
    build_chat_payload_v2(
        model_label,
        system,
        history,
        max_tokens,
        enable_thinking,
        temperature,
        0.92,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_chat_payload_v2(
    model_label: &str,
    system: &str,
    history: &[(String, String)],
    max_tokens: u32,
    enable_thinking: bool,
    temperature: f64,
    top_p: f64,
    stream: bool,
) -> serde_json::Value {
    let mut messages = Vec::with_capacity(history.len() + 1);
    messages.push(serde_json::json!({ "role": "system", "content": system }));
    for (role, content) in history {
        let r = if role == "assistant" { "assistant" } else { "user" };
        messages.push(serde_json::json!({ "role": r, "content": content }));
    }

    let reasoning_budget: i32 = if enable_thinking { 1024 } else { 0 };
    let mut payload = serde_json::json!({
        "model": model_label,
        "stream": stream,
        "cache_prompt": true,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "reasoning_budget": reasoning_budget,
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "preserve_thinking": false
        },
        "messages": messages
    });
    if stream {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "stream_options".to_string(),
                serde_json::json!({ "include_usage": true }),
            );
        }
    }
    payload
}

/// Stateful incremental filter that strips `<think>...</think>` blocks and sanitizes em-dashes
/// across arbitrary streaming token chunk boundaries.
struct StreamThinkFilter {
    in_think: bool,
    prefill_check_pending: bool,
    pending: String,
    emitted_any: bool,
}

impl StreamThinkFilter {
    fn new() -> Self {
        Self {
            in_think: false,
            prefill_check_pending: false,
            pending: String::new(),
            emitted_any: false,
        }
    }

    /// Use when a chat template may have prefilled `<think>\n` in the prompt so any leading
    /// text before an orphan `</think>` is held back and stripped if `</think>` arrives.
    fn new_with_prefill_guard() -> Self {
        Self {
            in_think: false,
            prefill_check_pending: true,
            pending: String::new(),
            emitted_any: false,
        }
    }

    fn push(&mut self, chunk: &str) -> String {
        self.pending.push_str(chunk);
        let mut out = String::new();

        if self.prefill_check_pending {
            if let Some(orphan_end) = self.pending.find("</think>") {
                let has_open = self.pending[..orphan_end].contains("<think>");
                if !has_open {
                    self.pending.drain(..orphan_end + "</think>".len());
                    self.prefill_check_pending = false;
                } else {
                    self.prefill_check_pending = false;
                }
            } else if self.pending.contains("<think>") {
                self.prefill_check_pending = false;
            } else if self.pending.len() < 4096 {
                return String::new();
            } else {
                // Exceeded plausible prefilled thought without seeing `</think>` — release cleanly
                self.prefill_check_pending = false;
            }
        }

        loop {
            if self.in_think {
                if let Some(end_idx) = self.pending.find("</think>") {
                    self.pending.drain(..end_idx + "</think>".len());
                    self.in_think = false;
                } else {
                    // Keep only up to the tail length of "</think>" so we don't miss split tags
                    let keep = "</think>".len().saturating_sub(1);
                    if self.pending.len() > keep {
                        let mut cut = self.pending.len() - keep;
                        while cut < self.pending.len() && !self.pending.is_char_boundary(cut) {
                            cut += 1;
                        }
                        self.pending.drain(..cut);
                    }
                    break;
                }
            } else if let Some(start_idx) = self.pending.find("<think>") {
                let prefix = self.pending[..start_idx].to_string();
                self.pending.drain(..start_idx + "<think>".len());
                self.in_think = true;
                out.push_str(&prefix);
            } else if let Some(orphan_end) = self.pending.find("</think>") {
                // Defense-in-depth for prefilled `<think>\n` templates (e.g. Nanbeige) if any
                // closing tag appears without an opening tag: strip everything before `</think>`.
                self.pending.drain(..orphan_end + "</think>".len());
                if !self.emitted_any {
                    out.clear();
                }
            } else {
                // Hold back any trailing prefix that could start "<think>" or "</think>"
                let hold = trailing_tag_prefix_len(&self.pending, "<think>")
                    .max(trailing_tag_prefix_len(&self.pending, "</think>"));
                let emit_len = self.pending.len().saturating_sub(hold);
                if emit_len > 0 {
                    out.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            }
        }

        let sanitized = out.replace('—', " - ");
        if !self.emitted_any {
            let trimmed = sanitized.trim_start();
            if trimmed.is_empty() {
                String::new()
            } else {
                self.emitted_any = true;
                trimmed.to_string()
            }
        } else {
            sanitized
        }
    }

    fn finish(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            return String::new();
        }
        let rem = std::mem::take(&mut self.pending).replace('—', " - ");
        if !self.emitted_any {
            rem.trim_start().to_string()
        } else {
            rem
        }
    }
}

fn trailing_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max_k = tag.len().saturating_sub(1).min(s.len());
    for k in (1..=max_k).rev() {
        let start = s.len() - k;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return k;
        }
    }
    0
}

fn canonical_home_vault_dir() -> PathBuf {
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        VaultManager::resolve_default_dir()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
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
        VaultManager::resolve_default_dir()
    }
}

fn canonical_string(p: &Path) -> String {
    fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .display()
        .to_string()
}

fn endpoint_matches_target(
    ep: &SharedInferEndpoint,
    model_path: &Path,
    lora_path: Option<&Path>,
) -> bool {
    let target_model = canonical_string(model_path);
    let ep_model = canonical_string(Path::new(&ep.model_path));
    if ep_model != target_model {
        return false;
    }
    let target_lora = lora_path.map(canonical_string);
    let ep_lora = ep.lora_path.as_deref().map(|p| canonical_string(Path::new(p)));
    ep_lora == target_lora
}

fn read_endpoint_file(path: &Path) -> Option<SharedInferEndpoint> {
    let txt = fs::read_to_string(path).ok()?;
    serde_json::from_str::<SharedInferEndpoint>(&txt).ok()
}

fn write_endpoint_file_atomic(path: &Path, ep: &SharedInferEndpoint) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating endpoint dir {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(ep)
        .map_err(|e| format!("failed serializing endpoint record: {e}"))?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| format!("failed creating temp endpoint file: {e}"))?;
        file.write_all(json.as_bytes())
            .map_err(|e| format!("failed writing temp endpoint file: {e}"))?;
        file.flush()
            .map_err(|e| format!("failed flushing temp endpoint file: {e}"))?;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        fs::write(&tmp, json.as_bytes())
            .map_err(|e| format!("failed writing temp endpoint file: {e}"))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("failed renaming endpoint file: {e}"))
}

fn remove_endpoint_if_pid_matches(path: &Path, pid: u32) {
    if let Some(ep) = read_endpoint_file(path) {
        if ep.pid == pid {
            let _ = fs::remove_file(path);
        }
    }
}

async fn acquire_spawn_lock(endpoint_path: &Path) -> Result<SpawnLockGuard, String> {
    if let Some(parent) = endpoint_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let lock_path = endpoint_path.with_extension("lock");
    let deadline = Instant::now() + Duration::from_secs(50);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = write!(f, "{}:{}", std::process::id(), unix_now_secs());
                return Ok(SpawnLockGuard { lock_path });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = fs::remove_file(&lock_path);
                    continue;
                }
                if Instant::now() >= deadline {
                    return Err("timed out waiting for shared sbta-infer spawn lock".to_string());
                }
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            Err(e) => {
                return Err(format!("failed creating infer lockfile: {e}"));
            }
        }
    }
}

fn is_lock_stale(lock_path: &Path) -> bool {
    let Ok(txt) = fs::read_to_string(lock_path) else {
        return true;
    };
    let mut parts = txt.trim().split(':');
    let holder_pid = parts.next().and_then(|s| s.parse::<u32>().ok());
    let created_ts = parts.next().and_then(|s| s.parse::<u64>().ok());

    if let Some(pid) = holder_pid {
        if !pid_exists(pid) {
            return true;
        }
    }
    if let Some(ts) = created_ts {
        if unix_now_secs().saturating_sub(ts) > 60 {
            return true;
        }
    }
    false
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn pid_exists(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let stat_path = Path::new("/proc").join(pid.to_string()).join("stat");
        let Ok(stat) = fs::read_to_string(stat_path) else {
            return false;
        };
        if let Some(rparen) = stat.rfind(')') {
            let after = stat[rparen + 1..].trim_start();
            if after.starts_with('Z') {
                return false;
            }
        }
        true
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("tasklist");
        cmd.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        configure_no_window(&mut cmd);
        cmd.output()
            .ok()
            .map(|o| {
                let out = String::from_utf8_lossy(&o.stdout);
                out.contains(&format!(",{pid},")) || out.contains(&format!("\"{pid}\""))
            })
            .unwrap_or(false)
    }
}

#[cfg(target_os = "linux")]
fn read_proc_cmdline_joined(pid: u32) -> Option<String> {
    let raw = fs::read(Path::new("/proc").join(pid.to_string()).join("cmdline")).ok()?;
    if raw.is_empty() {
        return None;
    }
    let parts: Vec<String> = raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn is_sbta_infer_pid_alive(pid: u32) -> bool {
    if !pid_exists(pid) {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let Some(cmd) = read_proc_cmdline_joined(pid) else {
            return false;
        };
        let first = cmd.split_whitespace().next().unwrap_or("");
        return first.ends_with("/sbta-infer") || first == "sbta-infer";
    }
    #[cfg(target_os = "macos")]
    {
        let Ok(out) = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        else {
            return false;
        };
        let s = String::from_utf8_lossy(&out.stdout);
        return s.trim().contains("sbta-infer") || s.trim().contains("llama-server");
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("tasklist");
        cmd.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        configure_no_window(&mut cmd);
        return cmd
            .output()
            .ok()
            .map(|o| {
                let out = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
                out.contains("sbta-infer") || out.contains("llama-server")
            })
            .unwrap_or(false);
    }
}

#[cfg(target_os = "linux")]
fn is_sbta_live_pid(pid: u32) -> bool {
    if !pid_exists(pid) {
        return false;
    }
    let Some(cmd) = read_proc_cmdline_joined(pid) else {
        return false;
    };
    let first = cmd.split_whitespace().next().unwrap_or("");
    first.ends_with("/sbta-live") || first == "sbta-live"
}

#[cfg(target_os = "linux")]
fn read_proc_ppid(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat")).ok()?;
    let rparen = stat.rfind(')')?;
    let after = stat[rparen + 1..].trim_start();
    // Fields after ')': state(0), ppid(1), ...
    after.split_whitespace().nth(1)?.parse::<u32>().ok()
}

/// Gracefully shuts down orphaned `sbta-infer` processes whose parent is no longer a live
/// `sbta-live` process (e.g. reparented to PID 1 or `systemd --user` after GUI exit/crash).
fn reap_orphaned_sbta_infer_workers(keep_pid: Option<u32>) {
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = fs::read_dir("/proc") else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Ok(pid) = name_str.parse::<u32>() else {
                continue;
            };
            if keep_pid == Some(pid) || !is_sbta_infer_pid_alive(pid) {
                continue;
            }
            let parent_is_sbta_live = read_proc_ppid(pid).map(is_sbta_live_pid).unwrap_or(false);
            if !parent_is_sbta_live {
                terminate_sbta_infer_pid(pid);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = keep_pid;
    }
}

fn current_process_is_sbta_live() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().to_ascii_lowercase()))
        .map(|stem| stem == "sbta-live")
        .unwrap_or(false)
}

fn other_sbta_live_running(my_pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = fs::read_dir("/proc") else {
            return false;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Ok(pid) = name_str.parse::<u32>() else {
                continue;
            };
            if pid == my_pid {
                continue;
            }
            if is_sbta_live_pid(pid) {
                return true;
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = my_pid;
        false
    }
}

fn terminate_sbta_infer_pid(pid: u32) {
    if !is_sbta_infer_pid_alive(pid) {
        return;
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..30 {
            if !is_sbta_infer_pid_alive(pid) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if is_sbta_infer_pid_alive(pid) {
            let _ = Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_no_window(&mut cmd);
        let _ = cmd.status();
    }
}

fn extract_json_object_str(raw: &str) -> &str {
    let trimmed = raw.trim();
    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);
    let unfenced = unfenced.strip_suffix("```").map(str::trim).unwrap_or(unfenced);
    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if end >= start {
            return &unfenced[start..=end];
        }
    }
    unfenced
}

fn strip_line_value(raw: &str) -> String {
    let mut val = raw
        .trim()
        .trim_start_matches(':')
        .trim_start_matches('-')
        .trim()
        .trim_matches('"')
        .trim()
        .to_string();
    for sub in [
        "stance:",
        "posture:",
        "state_posture:",
        "headline:",
        "overview:",
        "reasoning:",
        "trades:",
        "screening:",
        "performance:",
        "activity:",
        "statement:",
        "account:",
    ] {
        if val.to_ascii_lowercase().starts_with(sub) {
            val = val[sub.len()..].trim().trim_matches('"').trim().to_string();
            break;
        }
    }
    val
}

fn looks_truncated_tail(val: &str) -> bool {
    let t = val.trim();
    if t.is_empty() {
        return true;
    }
    t.ends_with('/')
        || t.ends_with(',')
        || t.ends_with(':')
        || t.ends_with('-')
        || t.ends_with('(')
        || t.ends_with(" and")
        || t.ends_with(" with")
        || t.ends_with(" in")
        || t.ends_with(" of")
}

/// Enforces logical consistency on 3B news classifications so low-intensity routine news
/// never emits spurious `stay_in_cash` biases and non-Shariah breach/war headlines are never
/// misfiled under `shariah_riba_shift`.
pub fn normalize_news_classification(
    mut cls: NewsClassificationJson,
    headline: &str,
) -> NewsClassificationJson {
    let low = headline.to_ascii_lowercase();
    let has_shariah_kw = [
        "riba",
        "interest-bearing",
        "interest yield",
        "usury",
        "gambling",
        "casino",
        "betting",
        "margin lending",
        "perpetual futures",
        "shariah",
        "haram",
        "liquor",
        "alcohol",
        "pork",
        "weapons",
    ]
    .iter()
    .any(|kw| low.contains(kw));
    let has_hack_kw = ["hack", "breach", "exploit", "drained", "stolen", "vulnerability", "cyberattack"]
        .iter()
        .any(|kw| low.contains(kw));

    if cls.news_type == "shariah_riba_shift" && !has_shariah_kw {
        if has_hack_kw {
            cls.news_type = "exchange_hack".to_string();
        } else {
            cls.news_type = "market_noise".to_string();
        }
        if cls.action_bias == "block_coin_shariah" {
            cls.action_bias = if cls.intensity >= 7 && cls.direction == "bearish" {
                "stay_in_cash".to_string()
            } else {
                "trade_with_plan".to_string()
            };
        }
    }

    if cls.intensity <= 3 && cls.news_type != "shariah_riba_shift" {
        cls.action_bias = "trade_with_plan".to_string();
    } else if cls.intensity <= 6 && cls.action_bias == "stay_in_cash" {
        cls.action_bias = if cls.direction == "bearish" && cls.intensity >= 5 {
            "widen_stop_reduce_size".to_string()
        } else {
            "trade_with_plan".to_string()
        };
    }
    cls
}

fn parse_ambient_pulse_output(raw: &str, hit_token_cap: bool) -> Result<AmbientPulseJson, String> {
    let cleaned = strip_think_tags(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err("empty ambient pulse response".to_string());
    }
    let candidate_json = extract_json_object_str(trimmed);
    if candidate_json.starts_with('{') && candidate_json.ends_with('}') {
        if let Ok(parsed) = serde_json::from_str::<AmbientPulseJson>(candidate_json) {
            let filled = [
                &parsed.state_posture,
                &parsed.overview_headline,
                &parsed.overview_reasoning,
                &parsed.trades_insight,
                &parsed.screening_insight,
                &parsed.performance_critique,
                &parsed.activity_insight,
                &parsed.statement_insight,
                &parsed.account_insight,
                &parsed.notifications_insight,
            ]
            .iter()
            .filter(|s| !s.trim().is_empty())
            .count();
            if filled >= 3 {
                return Ok(parsed);
            }
        }
    }

    let mut out = AmbientPulseJson::default();
    let mut filled: usize = 0;
    let mut last_slot: Option<usize> = None;

    for raw_line in trimmed.lines() {
        let line = raw_line
            .trim()
            .trim_start_matches(|c: char| c == '-' || c == '*' || c == '•')
            .trim();
        if line.is_empty() {
            continue;
        }
        let line_clean = line.replace("**", "");
        let lower = line_clean.to_ascii_lowercase();

        let mut matched_slot: Option<(usize, String)> = None;
        let named_prefixes: [(&str, usize); 15] = [
            ("posture:", 1),
            ("state_posture:", 1),
            ("stance:", 1),
            ("headline:", 2),
            ("overview:", 2),
            ("reasoning:", 3),
            ("trades:", 4),
            ("screening:", 5),
            ("performance:", 6),
            ("activity:", 7),
            ("statement:", 8),
            ("account:", 9),
            ("alerts:", 10),
            ("notifications:", 10),
            ("triage:", 10),
        ];
        for (pfx, slot) in named_prefixes {
            if lower.starts_with(pfx) {
                matched_slot = Some((slot, strip_line_value(&line_clean[pfx.len()..])));
                break;
            }
        }
        if matched_slot.is_none() {
            let mut chars = line_clean.chars();
            if let Some(d) = chars.next() {
                if ('1'..='9').contains(&d) {
                    let rest = chars.as_str();
                    if let Some(next_ch) = rest.chars().next() {
                        if next_ch == ':' || next_ch == '.' || next_ch == ')' || next_ch == ' ' {
                            let val_raw = &rest[next_ch.len_utf8()..];
                            let val = strip_line_value(val_raw);
                            let slot = (d as u8 - b'0') as usize;
                            matched_slot = Some((slot, val));
                        }
                    }
                }
            }
        }

        if let Some((slot, val)) = matched_slot {
            if val.is_empty() {
                continue;
            }
            let target = match slot {
                1 => &mut out.state_posture,
                2 => &mut out.overview_headline,
                3 => &mut out.overview_reasoning,
                4 => &mut out.trades_insight,
                5 => &mut out.screening_insight,
                6 => &mut out.performance_critique,
                7 => &mut out.activity_insight,
                8 => &mut out.statement_insight,
                9 => &mut out.account_insight,
                10 => &mut out.notifications_insight,
                _ => continue,
            };
            if target.is_empty() {
                filled += 1;
            }
            *target = val;
            last_slot = Some(slot);
        }
    }

    // Never surface a mid-word or mid-number truncated final line (falls back cleanly to grounded slot).
    if let Some(slot) = last_slot {
        let tail = match slot {
            1 => &mut out.state_posture,
            2 => &mut out.overview_headline,
            3 => &mut out.overview_reasoning,
            4 => &mut out.trades_insight,
            5 => &mut out.screening_insight,
            6 => &mut out.performance_critique,
            7 => &mut out.activity_insight,
            8 => &mut out.statement_insight,
            9 => &mut out.account_insight,
            10 => &mut out.notifications_insight,
            _ => &mut out.account_insight,
        };
        let ends_clean = tail.ends_with('.') || tail.ends_with('!') || tail.ends_with('?');
        if looks_truncated_tail(tail) || (hit_token_cap && !ends_clean) {
            tail.clear();
            filled = filled.saturating_sub(1);
        }
    }

    if filled >= 3 {
        Ok(out)
    } else {
        Err(format!("parsed only {filled} ambient lines"))
    }
}

fn parse_coin_brief_output(raw: &str) -> Result<CoinBriefJson, String> {
    let cleaned = strip_think_tags(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err("empty coin brief response".to_string());
    }
    let json_str = extract_json_object_str(trimmed);
    if json_str.starts_with('{') && json_str.ends_with('}') {
        if let Ok(parsed) = serde_json::from_str::<CoinBriefJson>(json_str) {
            if !parsed.thesis.trim().is_empty() && !parsed.risk_watch.trim().is_empty() {
                return Ok(parsed);
            }
        }
    }

    let mut out = CoinBriefJson::default();
    for raw_line in trimmed.lines() {
        let line = raw_line
            .trim()
            .trim_start_matches(|c: char| c == '-' || c == '*' || c == '•')
            .trim()
            .replace("**", "");
        let lower = line.to_ascii_lowercase();
        for pfx in ["verdict_label:", "verdict:"] {
            if lower.starts_with(pfx) {
                out.verdict_label = strip_line_value(&line[pfx.len()..]);
            }
        }
        if lower.starts_with("thesis:") {
            out.thesis = strip_line_value(&line["thesis:".len()..]);
        }
        for pfx in ["risk_watch:", "risk watch:", "risk:"] {
            if lower.starts_with(pfx) {
                out.risk_watch = strip_line_value(&line[pfx.len()..]);
            }
        }
    }
    if !out.thesis.is_empty() && !out.risk_watch.is_empty() {
        Ok(out)
    } else {
        Err("could not parse coin brief JSON or labeled lines".to_string())
    }
}

fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // Defense-in-depth: if a prefilled `<think>\n` template leaves an orphan closing `</think>`
    // before any `<think>`, drop the pre-answer chain-of-thought cleanly.
    if let Some(close_idx) = s.find("</think>") {
        let has_earlier_open = s[..close_idx].contains("<think>");
        if !has_earlier_open {
            s.drain(..close_idx + "</think>".len());
        }
    }
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    s.trim().to_string()
}

/// Safe, bounded pure-Rust GGUF v2/v3 header reader (`#![forbid(unsafe_code)]`).
/// Reads at most the first 512 KB of a GGUF file to inspect `general.architecture`,
/// `general.name`, `general.file_type`, and looped-transformer `nanbeige.num_loops`.
pub fn inspect_gguf_header(path: &Path) -> Option<GgufHeaderMeta> {
    let file_bytes = fs::metadata(path).ok()?.len();
    let f = File::open(path).ok()?;
    let mut r = BufReader::new(f.take(512 * 1024));

    let read_u32 = |r: &mut BufReader<std::io::Take<File>>| -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut BufReader<std::io::Take<File>>| -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    };
    let read_str = |r: &mut BufReader<std::io::Take<File>>, max_len: usize| -> Option<String> {
        let len = read_u64(r)? as usize;
        if len > max_len {
            let mut to_skip = len;
            let mut scratch = [0u8; 4096];
            while to_skip > 0 {
                let n = to_skip.min(scratch.len());
                r.read_exact(&mut scratch[..n]).ok()?;
                to_skip -= n;
            }
            return Some(String::new());
        }
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).ok()?;
        Some(String::from_utf8_lossy(&buf).into_owned())
    };
    let skip_bytes = |r: &mut BufReader<std::io::Take<File>>, mut n: usize| -> Option<()> {
        let mut scratch = [0u8; 4096];
        while n > 0 {
            let k = n.min(scratch.len());
            r.read_exact(&mut scratch[..k]).ok()?;
            n -= k;
        }
        Some(())
    };
    let scalar_size = |vtype: u32| -> Option<usize> {
        match vtype {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        }
    };

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut architecture = String::new();
    let mut name = String::new();
    let mut num_loops: u32 = 1;
    let mut file_type: u32 = 0;

    let max_kv = kv_count.min(256);
    for _ in 0..max_kv {
        let key = match read_str(&mut r, 256) {
            Some(k) => k,
            None => break,
        };
        let vtype = match read_u32(&mut r) {
            Some(t) => t,
            None => break,
        };
        match vtype {
            8 => {
                let val = match read_str(&mut r, 4096) {
                    Some(v) => v,
                    None => break,
                };
                if key == "general.architecture" {
                    architecture = val;
                } else if key == "general.name" {
                    name = val;
                }
            }
            4 | 5 => {
                let Some(val) = read_u32(&mut r) else { break };
                if key == "general.file_type" {
                    file_type = val;
                } else if key.ends_with(".num_loops") && val > 0 {
                    num_loops = val;
                }
            }
            9 => {
                let Some(elem_type) = read_u32(&mut r) else { break };
                let Some(arr_len) = read_u64(&mut r) else { break };
                if arr_len > 200_000 {
                    break;
                }
                if let Some(es) = scalar_size(elem_type) {
                    if skip_bytes(&mut r, (arr_len as usize).saturating_mul(es)).is_none() {
                        break;
                    }
                } else if elem_type == 8 {
                    let mut ok = true;
                    for _ in 0..arr_len {
                        if read_str(&mut r, 4096).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                } else {
                    break;
                }
            }
            other => {
                let Some(sz) = scalar_size(other) else { break };
                if skip_bytes(&mut r, sz).is_none() {
                    break;
                }
            }
        }
        if !architecture.is_empty()
            && !name.is_empty()
            && (!architecture.eq_ignore_ascii_case("nanbeige") || num_loops > 1)
            && file_type > 0
        {
            break;
        }
    }

    Some(GgufHeaderMeta {
        version,
        architecture,
        name,
        num_loops,
        file_type,
        file_bytes,
    })
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn read_process_rss_mb(pid: u32) -> f64 {
    #[cfg(target_os = "linux")]
    {
        let path = Path::new("/proc").join(pid.to_string()).join("status");
        let Ok(txt) = std::fs::read_to_string(path) else {
            return 0.0;
        };
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return round1(kb / 1024.0);
                    }
                }
            }
        }
        return 0.0;
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        {
            if let Ok(kb) = String::from_utf8_lossy(&out.stdout).trim().parse::<f64>() {
                return round1(kb / 1024.0);
            }
        }
        return 0.0;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = pid;
        return 0.0;
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = pid;
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_tags_removes_reasoning_blocks_cleanly() {
        let raw = "<think>checking numbers</think>\nSpot trading owns the underlying coin directly.";
        assert_eq!(
            strip_think_tags(raw),
            "Spot trading owns the underlying coin directly."
        );
    }

    #[test]
    fn stream_think_filter_handles_split_tags_and_em_dashes() {
        let mut f = StreamThinkFilter::new();
        let mut collected = String::new();
        for piece in ["<thi", "nk>secret ", "plan</th", "ink>\n\nHey ", "User—Spot", " only."] {
            collected.push_str(&f.push(piece));
        }
        collected.push_str(&f.finish());
        assert_eq!(collected, "Hey User - Spot only.");
    }

    #[test]
    fn shared_endpoint_roundtrip_atomic_write() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_ep_test_{}", rand::random::<u64>()));
        let path = dir.join("infer_endpoint.json");
        let rec = SharedInferEndpoint {
            pid: 424242,
            port: 39991,
            model_path: "/tmp/models/Nanbeige4.3-3B-Q4_K_M.gguf".to_string(),
            lora_path: None,
            threads: 8,
            started_by_pid: 11111,
            started_at_unix: 1_700_000_000,
            api_key: "deadbeef0123456789abcdef0123456789abcdef0123456789abcdef01234567".to_string(),
        };
        write_endpoint_file_atomic(&path, &rec)?;
        let loaded = read_endpoint_file(&path)
            .ok_or_else(|| "failed to read written endpoint file".to_string())?;
        assert_eq!(loaded.pid, 424242);
        assert_eq!(loaded.port, 39991);
        assert_eq!(loaded.threads, 8);
        assert_eq!(loaded.api_key, rec.api_key);
        remove_endpoint_if_pid_matches(&path, 424242);
        assert!(read_endpoint_file(&path).is_none());
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn chat_payload_enables_kv_cache_and_stream_options() {
        let hist = vec![("user".to_string(), "Hey Aras".to_string())];
        let p = build_chat_payload("Qwen3-4B", "Sys", &hist, 220, false, 0.6, true);
        assert_eq!(p["cache_prompt"], true);
        assert_eq!(p["stream"], true);
        assert_eq!(p["stream_options"]["include_usage"], true);
        assert_eq!(p["reasoning_budget"], 0);
        let p_deep = build_chat_payload("Nanbeige", "Sys", &hist, 1200, true, 0.6, true);
        assert_eq!(p_deep["reasoning_budget"], 1024);
        assert_eq!(p_deep["chat_template_kwargs"]["enable_thinking"], true);
    }

    #[test]
    fn strip_think_and_stream_filter_handle_orphan_closing_think_tag() {
        let raw = "internal prefilled chain of thought</think>\nFinal clean Halal answer.";
        assert_eq!(strip_think_tags(raw), "Final clean Halal answer.");

        let mut f = StreamThinkFilter::new_with_prefill_guard();
        let mut out = String::new();
        for piece in ["step 1 thinking</th", "ink>\n\nClean reply."] {
            out.push_str(&f.push(piece));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "Clean reply.");
    }

    #[test]
    fn gguf_header_inspector_parses_nanbeige_and_rejects_bad_magic() {
        let bad = std::env::temp_dir().join(format!("sbta_bad_gguf_{}.bin", rand::random::<u64>()));
        let _ = fs::write(&bad, b"NOT_GGUF_HEADER_DATA");
        assert!(inspect_gguf_header(&bad).is_none());
        let _ = fs::remove_file(&bad);

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "nanbeige");
        push_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "Nanbeige 4.3");
        push_str(&mut buf, "nanbeige.num_loops");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        push_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&15u32.to_le_bytes());

        let synth =
            std::env::temp_dir().join(format!("sbta_synth_nanbeige_{}.gguf", rand::random::<u64>()));
        fs::write(&synth, &buf).expect("write synthetic gguf");
        let meta = inspect_gguf_header(&synth).expect("synthetic Nanbeige GGUF header must parse");
        assert_eq!(meta.version, 3);
        assert_eq!(meta.architecture, "nanbeige");
        assert_eq!(meta.name, "Nanbeige 4.3");
        assert_eq!(meta.num_loops, 2);
        assert_eq!(meta.file_type, 15);
        assert_eq!(meta.file_bytes, buf.len() as u64);
        let _ = fs::remove_file(&synth);
    }

    #[test]
    fn extract_json_object_strips_fences_and_model_priority_locks_single_3b_model() {
        assert_eq!(MODEL_CANDIDATES, &["Nanbeige4.3-3B-Q4_K_M.gguf"]);
        assert_eq!(DEFAULT_MODEL_FILENAME, "Nanbeige4.3-3B-Q4_K_M.gguf");
        assert_eq!(
            DEFAULT_MODEL_DOWNLOAD_URL,
            "https://shariah.proaras.app/downloads/Nanbeige4.3-3B-Q4_K_M.gguf"
        );
        let harness = QwenHarness::new();
        assert_eq!(harness.infer_api_key.len(), 64);
        let catalog = harness.list_local_models();
        assert_eq!(catalog.models.len(), 1);
        assert_eq!(catalog.models[0].id, "aras-ai-3b");
        assert_eq!(catalog.models[0].display_title, "Aras AI");
        assert!(catalog.models[0].recommended);
        assert!(!catalog.models[0].supports_thinking);

        let fenced = "```json\n{\"verdict_label\":\"Halal Watch\",\"thesis\":\"Clean 1x Spot setup.\",\"risk_watch\":\"Watch volatility.\"}\n```";
        let parsed = parse_coin_brief_output(fenced).expect("parse coin brief json");
        assert_eq!(parsed.verdict_label, "Halal Watch");
        assert_eq!(parsed.thesis, "Clean 1x Spot setup.");

        let numbered_no_colon = "<think>\n</think>\n\n1 stance: Defensive cash\n2 Cash reserve dominates stress\n3 Strict caps protect balance\n4 Fee hurdle gates buys\n5 Zero RED positions held\n6 JEPA Gen 4, 1120/1";
        let amb = parse_ambient_pulse_output(numbered_no_colon, true).expect("parse ambient lines");
        assert_eq!(amb.state_posture, "Defensive cash");
        assert_eq!(amb.overview_headline, "Cash reserve dominates stress");
        assert_eq!(amb.screening_insight, "Zero RED positions held");
        assert!(amb.performance_critique.is_empty(), "truncated tail must be discarded");

        let five_slot = "POSTURE: Defensive Cash\nHEADLINE: Strong cash reserve in range regime.\nREASONING: High cash buffer protects open Spot holdings.\nTRADES: Strict 20bp fee hurdle filters entries.\nPERFORMANCE: JEPA Gen 3 calibrating with steady episodes.";
        let amb2 = parse_ambient_pulse_output(five_slot, false).expect("parse 5-slot ambient");
        assert_eq!(amb2.state_posture, "Defensive Cash");
        assert_eq!(amb2.overview_headline, "Strong cash reserve in range regime.");
        assert_eq!(amb2.performance_critique, "JEPA Gen 3 calibrating with steady episodes.");
        assert!(amb2.statement_insight.is_empty());
    }

    #[test]
    fn news_classification_normalizer_prevents_false_cash_bias_and_shariah_mislabels() {
        let noisy = NewsClassificationJson {
            news_type: "market_noise".into(),
            intensity: 2,
            decay_hours: 12,
            direction: "neutral".into(),
            action_bias: "stay_in_cash".into(),
            reasoning: "Routine commentary headline.".into(),
        };
        let n1 = normalize_news_classification(noisy, "Analyst comments on weekly BTC range");
        assert_eq!(n1.action_bias, "trade_with_plan");

        let breach_mislabeled = NewsClassificationJson {
            news_type: "shariah_riba_shift".into(),
            intensity: 2,
            decay_hours: 24,
            direction: "neutral".into(),
            action_bias: "block_coin_shariah".into(),
            reasoning: "Data breach reported at a third-party vendor.".into(),
        };
        let n2 = normalize_news_classification(
            breach_mislabeled,
            "Vendor reports customer data breach incident",
        );
        assert_eq!(n2.news_type, "exchange_hack");
        assert_eq!(n2.action_bias, "trade_with_plan");

        let real_riba = NewsClassificationJson {
            news_type: "shariah_riba_shift".into(),
            intensity: 8,
            decay_hours: 72,
            direction: "caution_shariah".into(),
            action_bias: "block_coin_shariah".into(),
            reasoning: "Protocol pivoted to interest-bearing margin lending.".into(),
        };
        let n3 = normalize_news_classification(
            real_riba,
            "Token protocol launches interest-bearing margin lending desk",
        );
        assert_eq!(n3.news_type, "shariah_riba_shift");
        assert_eq!(n3.action_bias, "block_coin_shariah");

        let real_shock = NewsClassificationJson {
            news_type: "exchange_hack".into(),
            intensity: 9,
            decay_hours: 48,
            direction: "bearish".into(),
            action_bias: "stay_in_cash".into(),
            reasoning: "Major exchange hot wallet drained.".into(),
        };
        let n4 = normalize_news_classification(real_shock, "Major exchange hot wallet drained in hack");
        assert_eq!(n4.action_bias, "stay_in_cash");
    }
}
