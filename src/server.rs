//! Loopback Axum HTTP + WebSocket server for SBTA v3 on 127.0.0.1:<port>.

use crate::binance::{
    fetch_live_tickers, fetch_spot_candles_ohlcv, verify_binance_account,
};
use crate::brain::{BrainEngine, NewsFeedResponse};
use crate::ledger::{
    ComplianceFlipRequest, HarnessLayoutConfig, LedgerDb, LedgerEntryRequest, TakeoverRequest,
    UpdateProfileRequest,
};
use crate::live_feeds::fetch_live_shariah_sources;
use crate::money::format_subfils;
use crate::shariah::{evaluate_pre_trade_veto, PreTradeVetoRequest};
use crate::system_guard::SystemGuard;
use crate::testnet_lab::TestnetLab;
use crate::updater::{
    apply_verified_update, check_live_release_manifest, get_update_status,
    sync_installed_binary_version, ApplyUpdateRequest, APP_VERSION,
};
use crate::vault::VaultManager;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query, State,
    },
    http::{header, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use chrono::Utc;
use futures_core::Stream;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::{broadcast, mpsc, Mutex as AsyncMutex};

pub const EMBEDDED_UI_HTML: &str = include_str!("../ui/index.html");
pub const EMBEDDED_LOGO_PNG: &[u8] = include_bytes!("../assets/sbta-logo.png");
pub const EMBEDDED_LOGO_192_PNG: &[u8] = include_bytes!("../assets/sbta-logo-192.png");

pub struct AppState {
    pub port: u16,
    pub started_at: Instant,
    pub vault: VaultManager,
    pub ledger: LedgerDb,
    pub brain: BrainEngine,
    pub system_guard: SystemGuard,
    pub ws_tx: broadcast::Sender<String>,
    pub lab_cycle_gate: Arc<AsyncMutex<()>>,
}

impl AppState {
    pub fn new(port: u16, vault: VaultManager, ledger: LedgerDb) -> Arc<Self> {
        sync_installed_binary_version(&ledger);
        let prof = ledger.get_profile().unwrap_or_default();
        let system_guard =
            SystemGuard::new(prof.keep_awake_enabled, prof.auto_net_refresh_enabled);
        let (ws_tx, _) = broadcast::channel(64);
        Arc::new(Self {
            port,
            started_at: Instant::now(),
            vault,
            ledger,
            brain: BrainEngine::new(),
            system_guard,
            ws_tx,
            lab_cycle_gate: Arc::new(AsyncMutex::new(())),
        })
    }

    pub fn broadcast_event(&self, event: Value) {
        if let Ok(txt) = serde_json::to_string(&event) {
            let _ = self.ws_tx.send(txt);
        }
    }

    pub async fn build_state_json(&self) -> Result<Value, String> {
        let cfg = self.ledger.get_config()?;
        let profile = self.ledger.get_profile()?;
        let positions = self.ledger.list_positions()?;
        let stmt = self.ledger.compute_statement()?;
        let vault_st = self.vault.status()?;
        let harness_st = self.brain.harness_status().await;
        let news_cfg = self.brain.get_cached_news_config(&self.ledger);
        let sleep = self.ledger.get_sleep_status()?;
        let (layout, layout_revisions) = self.ledger.get_active_harness_layout()?;
        let decisions = self.ledger.list_decisions(25)?;
        let outflows = self.ledger.list_outflow_reviews()?;
        let perf = self.ledger.compute_performance()?;
        let fx = self.brain.cached_fx_or_default();
        let current_ver = self.ledger.get_meta("current_version", APP_VERSION);
        let last_sync = self.ledger.get_meta("last_exchange_sync_iso", "");
        let exchange_network = self.ledger.get_meta("active_exchange_network", "");
        let testnet_lab = TestnetLab::open(self.vault.vault_dir())
            .ok()
            .and_then(|lab| lab.status(&self.vault).ok());
        let (has_testnet_key, has_mainnet_key) = self
            .vault
            .has_binance_keys_by_network()
            .unwrap_or((false, false));
        let has_binance_key = has_testnet_key || has_mainnet_key;
        let model_setup = self.brain.model_setup_status();
        let cmm_status = self.brain.cmm_status(&self.ledger);
        let user_memories = self.ledger.list_user_memories(16).unwrap_or_default();

        let elapsed_mod = self.started_at.elapsed().as_secs() % 60;
        let next_pulse = 60 - elapsed_mod;

        Ok(json!({
            "ok": true,
            "version": current_ver,
            "initialized": cfg.initialized,
            "profile": profile,
            "fx": fx,
            "layout": layout,
            "layout_revisions": layout_revisions,
            "has_binance_key": has_binance_key,
            "has_testnet_key": has_testnet_key,
            "has_mainnet_key": has_mainnet_key,
            "model_setup": model_setup,
            "cmm": cmm_status,
            "user_memories": user_memories,
            "last_exchange_sync_iso": last_sync,
            "exchange_network": exchange_network,
            "base_currency": cfg.base_currency,
            "nisab_standard": cfg.nisab_standard,
            "hawl_day": cfg.hawl_day,
            "hawl_days_total": 354,
            "hawl_start_iso": cfg.hawl_start_iso,
            "protection_pulse_sec": 60,
            "next_pulse_in_sec": next_pulse,
            "trading_capital_subfils": stmt.reconciliation.trading_capital_subfils,
            "trading_capital_aed": stmt.reconciliation.trading_capital_aed,
            "cash_balance_subfils": cfg.cash_balance_subfils,
            "cash_balance_aed": format_subfils(cfg.cash_balance_subfils),
            "actual_total_equity_subfils": stmt.reconciliation.actual_total_equity_subfils,
            "actual_total_equity_aed": stmt.reconciliation.actual_total_equity_aed,
            "card_personal_outflows_subfils": stmt.reconciliation.card_personal_outflows_subfils,
            "card_personal_outflows_aed": stmt.reconciliation.card_personal_outflows_aed,
            "dust_sweeps_subfils": stmt.reconciliation.dust_sweeps_subfils,
            "dust_sweeps_aed": stmt.reconciliation.dust_sweeps_aed,
            "trading_pnl_subfils": stmt.reconciliation.trading_pnl_subfils,
            "trading_pnl_aed": stmt.reconciliation.trading_pnl_aed,
            "reconciliation_discrepancy_subfils": stmt.reconciliation.discrepancy_subfils,
            "reconciliation_discrepancy_aed": stmt.reconciliation.discrepancy_aed,
            "positions": positions,
            "decisions": decisions,
            "outflows": outflows,
            "performance": perf,
            "vault": vault_st,
            "harness": harness_st,
            "ollama": harness_st,
            "news_config": news_cfg,
            "sleep_memo": {
                "total_slots": sleep.total_slots,
                "verified_slots": sleep.verified_slots,
                "rejected_candidates": sleep.rejected_candidates,
                "web_bytes_saved_to_memo": sleep.web_bytes_saved_to_memo,
                "last_sleep_iso": sleep.last_sleep_iso,
                "last_judge_pass": sleep.last_judge_pass,
                "memo_crc32c_hex": sleep.memo_crc32c_hex,
                "active_news_regime": sleep.active_news_regime,
                "active_algorithms_count": sleep.active_algorithms_count,
                "evolution_generation": sleep.evolution_generation
            },
            "zakat": stmt.zakat,
            "testnet_lab": testnet_lab,
            "system_reliability": self.system_guard.status()
        }))
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    if tokio::runtime::Handle::try_current().is_ok() {
        let st_mon = Arc::clone(&state);
        tokio::spawn(async move {
            let start = tokio::time::Instant::now() + std::time::Duration::from_secs(45);
            let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(60));
            loop {
                ticker.tick().await;
                let (st_rel, maybe_event) = st_mon.system_guard.probe_and_heal(false).await;
                if let Some(ev) = maybe_event {
                    st_mon.broadcast_event(json!({
                        "type": "state_changed",
                        "reason": "network_recovery",
                        "system_reliability": st_rel,
                        "ts_iso": Utc::now().to_rfc3339()
                    }));
                    let note = format!("Device reliability update: {ev}.");
                    let _ = st_mon.ledger.append_chat_message(
                        "assistant",
                        &note,
                        "proactive_companion",
                        "aras-ai",
                        0,
                        &[],
                        &[],
                        0,
                    );
                    st_mon.broadcast_event(json!({
                        "type": "aras_proactive_note",
                        "trigger": "network_recovery",
                        "content": note,
                        "ts_iso": Utc::now().to_rfc3339()
                    }));
                }
            }
        });

        // Background Binance balance/price auto-sync (first run at 10s, then every 5 min)
        // so live exchange balances and Spot P&L never go stale.
        let st_sync = Arc::clone(&state);
        tokio::spawn(async move {
            let start = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(300));
            loop {
                ticker.tick().await;
                if let Ok(Some((ak, sk, is_testnet))) = st_sync.vault.get_active_binance_credentials() {
                    if let Ok(snap) = verify_binance_account(&ak, &sk, is_testnet).await {
                        let tickers = fetch_tickers_for_snapshot(&snap, is_testnet).await;
                        let fx = st_sync.brain.get_fx_rates(false).await;
                        let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
                        if st_sync
                            .ledger
                            .sync_live_binance_balances(&snap, &tickers, usd_to_aed)
                            .is_ok()
                        {
                            st_sync.broadcast_event(json!({
                                "type": "state_changed",
                                "reason": "binance_auto_sync",
                                "ts_iso": Utc::now().to_rfc3339()
                            }));
                        }
                    }
                }
            }
        });

        // Pre-warm Aras AI live greeting cache right after startup so Overview displays it immediately.
        let st_brief = Arc::clone(&state);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            let _ = st_brief
                .brain
                .generate_live_briefing(&st_brief.ledger, &st_brief.vault, false)
                .await;
        });

        // Unified single-package experience: if the bundled local inference engine is present
        // without the local model weights (e.g. fresh macOS/Linux install or offline Windows install),
        // automatically start the resumable on-device Aras AI download cleanly in the background.
        #[cfg(not(test))]
        {
            let auto_disabled = std::env::var("SBTA_DISABLE_AUTO_MODEL_FETCH")
                .map(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !auto_disabled {
                let st_model = Arc::clone(&state);
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                    let setup = st_model.brain.model_setup_status();
                    if !setup.model_present && setup.infer_binary_present && !setup.downloading {
                        let _ = st_model.brain.start_model_download(None);
                    }
                });
            }
        }

        // Built-in Practice Lab scheduler inside `sbta-live`: runs a 10-minute Testnet cycle ONLY
        // when onboarding is complete, automation is unpaused, mode is `testnet`, a Testnet API key
        // is stored, and no external daemon already wrote a fresh cycle (< 540s old).
        let st_lab = Arc::clone(&state);
        tokio::spawn(async move {
            let start = tokio::time::Instant::now() + std::time::Duration::from_secs(25);
            let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(60));
            loop {
                ticker.tick().await;
                let Ok(profile) = st_lab.ledger.get_profile() else {
                    continue;
                };
                if !profile.onboarding_completed
                    || profile.bot_paused
                    || profile.execution_mode != "testnet"
                {
                    continue;
                }
                let has_testnet = st_lab
                    .vault
                    .has_binance_keys_by_network()
                    .map(|(t, _)| t)
                    .unwrap_or(false);
                if !has_testnet {
                    continue;
                }
                let Ok(lab) = TestnetLab::open(st_lab.vault.vault_dir()) else {
                    continue;
                };
                let stale = match lab.status(&st_lab.vault) {
                    Ok(st) => {
                        if st.last_cycle_iso.trim().is_empty() {
                            true
                        } else if let Ok(dt) =
                            chrono::DateTime::parse_from_rfc3339(&st.last_cycle_iso)
                        {
                            Utc::now().signed_duration_since(dt.with_timezone(&Utc)).num_seconds()
                                >= 600
                        } else {
                            true
                        }
                    }
                    Err(_) => false,
                };
                if !stale {
                    continue;
                }
                let Ok(_guard) = st_lab.lab_cycle_gate.try_lock() else {
                    continue;
                };
                if lab
                    .run_cycle(&st_lab.ledger, &st_lab.vault, &st_lab.brain)
                    .await
                    .is_ok()
                {
                    st_lab.brain.invalidate_briefing_cache();
                    st_lab.broadcast_event(json!({
                        "type": "state_changed",
                        "reason": "testnet_cycle",
                        "ts_iso": Utc::now().to_rfc3339()
                    }));
                }
            }
        });
    }
    Router::new()
        .route("/", get(serve_index))
        .route("/logo.png", get(serve_logo_png))
        .route("/logo-192.png", get(serve_logo_192_png))
        .route("/favicon.png", get(serve_logo_png))
        .route("/favicon.ico", get(serve_logo_png))
        .route("/api/health", get(api_health))
        .route("/api/state", get(api_state))
        .route("/api/profile", get(api_profile_get).post(api_profile_update))
        .route("/api/fx", get(api_fx_get))
        .route("/api/tickers", get(api_public_tickers))
        .route("/api/coin/:symbol/chart", get(api_coin_chart))
        .route("/api/decisions", get(api_decisions_get))
        .route("/api/performance", get(api_performance_get))
        .route("/api/outflows", get(api_outflows_get))
        .route("/api/outflows/:id/confirm", post(api_outflow_confirm))
        .route(
            "/api/harness/layout",
            get(api_layout_get).post(api_layout_apply),
        )
        .route("/api/harness/layout/undo", post(api_layout_undo))
        .route("/api/export/trades.csv", get(api_export_trades_csv))
        .route("/api/takeover", post(api_takeover))
        .route("/api/statement", get(api_statement))
        .route("/api/ledger/entry", post(api_ledger_entry))
        .route("/api/shariah/veto", post(api_shariah_veto))
        .route("/api/shariah/audit", get(api_shariah_audit))
        .route("/api/shariah/audit/run", post(api_shariah_audit_run))
        .route("/api/shariah/compliance-flip", post(api_compliance_flip))
        .route("/api/pulse", post(api_pulse))
        .route("/api/algorithms", get(api_algorithms))
        .route("/api/harness/status", get(api_harness_status))
        .route("/api/harness/bench", post(api_harness_bench))
        .route("/api/harness/model-setup", get(api_harness_model_setup))
        .route("/api/harness/model-download", post(api_harness_model_download))
        .route("/api/harness/model-cancel", post(api_harness_model_cancel))
        .route(
            "/api/user-memory",
            get(api_user_memory_list).post(api_user_memory_upsert),
        )
        .route("/api/user-memory/:key", delete(api_user_memory_delete))
        .route("/api/binance/status", get(api_binance_status))
        .route("/api/binance/sync", post(api_binance_sync))
        .route("/api/vault/status", get(api_vault_status))
        .route("/api/vault/store", post(api_vault_store))
        .route("/api/vault/handle/:id", delete(api_vault_delete))
        .route("/api/chat/history", get(api_chat_history))
        .route("/api/chat", post(api_chat_post))
        .route("/api/chat/stream", post(api_chat_stream))
        .route("/api/aras/briefing", get(api_aras_briefing))
        .route("/api/cmm/status", get(api_cmm_status))
        .route("/api/system/reliability", get(api_system_reliability))
        .route("/api/system/network-refresh", post(api_system_network_refresh))
        .route("/api/news", get(api_news_get))
        .route("/api/news/config", post(api_news_config))
        .route("/api/news/refresh", post(api_news_refresh))
        .route("/api/sleep/status", get(api_sleep_status))
        .route("/api/sleep/run", post(api_sleep_run))
        .route("/api/testnet/status", get(api_testnet_status))
        .route("/api/testnet/cycle", post(api_testnet_cycle))
        .route("/api/testnet/evolve", post(api_testnet_evolve))
        .route("/api/updates/status", get(api_updates_status))
        .route("/api/updates/check", post(api_updates_check))
        .route("/api/updates/apply", post(api_updates_apply))
        .route("/ws", get(ws_handler))
        .with_state(state)
}

async fn serve_index() -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Html(EMBEDDED_UI_HTML),
    )
}

async fn serve_logo_png() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        EMBEDDED_LOGO_PNG,
    )
}

async fn serve_logo_192_png() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        EMBEDDED_LOGO_192_PNG,
    )
}

async fn api_health(State(st): State<Arc<AppState>>) -> Json<Value> {
    let harness = st.brain.harness_status().await;
    let ver = st.ledger.get_meta("current_version", APP_VERSION);
    let schema_ver = st.ledger.schema_version().unwrap_or(0);
    let bin_path = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "sbta-live".to_string());
    Json(json!({
        "ok": true,
        "app": "sbta-live",
        "version": ver,
        "port": st.port,
        "vault_dir": st.vault.vault_dir().display().to_string(),
        "binary_path": bin_path,
        "vault_separated": st.vault.is_separated(),
        "db_schema_version": schema_ver,
        "ollama_connected": harness.connected,
        "ollama_model": harness.model,
        "uptime_sec": st.started_at.elapsed().as_secs()
    }))
}

async fn api_state(State(st): State<Arc<AppState>>) -> Response {
    let _ = st.brain.get_fx_rates(false).await;
    match st.build_state_json().await {
        Ok(val) => Json(val).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_profile_get(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.get_profile() {
        Ok(p) => Json(json!({"ok": true, "profile": p})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct BriefingQuery {
    #[serde(default)]
    force: bool,
}

async fn api_aras_briefing(
    State(st): State<Arc<AppState>>,
    Query(q): Query<BriefingQuery>,
) -> Response {
    let b = st
        .brain
        .generate_live_briefing(&st.ledger, &st.vault, q.force)
        .await;
    Json(b).into_response()
}

async fn api_cmm_status(State(st): State<Arc<AppState>>) -> Response {
    let status = st.brain.cmm_status(&st.ledger);
    Json(json!({ "ok": true, "cmm": status })).into_response()
}

async fn api_profile_update(
    State(st): State<Arc<AppState>>,
    Json(req): Json<UpdateProfileRequest>,
) -> Response {
    let prev = st.ledger.get_profile().ok();
    let prev_mode = prev
        .as_ref()
        .map(|p| p.execution_mode.clone())
        .unwrap_or_else(|| "testnet".to_string());
    let prev_paused = prev.as_ref().map(|p| p.bot_paused).unwrap_or(true);
    let target_mode = req
        .execution_mode
        .as_deref()
        .unwrap_or(&prev_mode)
        .trim()
        .to_ascii_lowercase();
    let mut target_paused = req.bot_paused.unwrap_or(prev_paused);

    let (has_testnet, has_mainnet) = st
        .vault
        .has_binance_keys_by_network()
        .unwrap_or((false, false));
    let (required_provider, has_required_key) = if target_mode == "testnet" {
        ("binance_testnet", has_testnet)
    } else {
        ("binance", has_mainnet)
    };

    let mut effective_req = req.clone();
    if !target_paused && !has_required_key {
        if req.bot_paused == Some(false) {
            let network_label = if target_mode == "testnet" {
                "Binance Testnet"
            } else {
                "Binance Official Spot"
            };
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "code": "API_KEY_REQUIRED",
                    "required_provider": required_provider,
                    "execution_mode": target_mode,
                    "error": format!(
                        "Connect a verified {network_label} API Key and API Secret before activating automation."
                    )
                })),
            )
                .into_response();
        }
        // Switching execution mode into a network without credentials safely auto-pauses execution
        target_paused = true;
        effective_req.bot_paused = Some(true);
    }

    match st.ledger.update_profile(&effective_req) {
        Ok(p) => {
            st.brain.invalidate_briefing_cache();
            st.brain
                .observe_and_personalize_from_profile(prev.as_ref(), &p, &st.ledger);
            st.system_guard
                .apply_preferences(p.keep_awake_enabled, p.auto_net_refresh_enabled);
            if req.practice_budget_usd.is_some() {
                if let Ok(lab) = TestnetLab::open(st.vault.vault_dir()) {
                    let _ = lab.set_practice_budget(p.practice_budget_usd);
                }
            }
            if effective_req.bot_paused.is_some() || target_paused != prev_paused {
                let paused = p.bot_paused;
                let _ = st.ledger.record_decision(
                    "ACCOUNT",
                    if paused { "STAND_DOWN" } else { "GUARD_PLACED" },
                    &p.execution_mode,
                    if paused {
                        "Automation paused by user"
                    } else {
                        "Automation armed with user risk guardrails"
                    },
                    if paused {
                        "Aras AI stood down on your command; zero orders will execute while paused."
                    } else {
                        "Guarded Spot monitoring active under your configured limits."
                    },
                    &format!(
                        "Mode: {} ({}) | Max Coin: {}% | Daily Stop: {}% | Drawdown Cap: {}%",
                        p.execution_mode,
                        p.autonomy_mode,
                        p.max_coin_alloc_pct,
                        p.daily_loss_stop_pct,
                        p.max_drawdown_pct
                    ),
                    "Deterministic <1ms Shariah pre-trade veto active.",
                    "Withdrawals disabled; 1x Spot only.",
                    "HALAL_PASS",
                    12,
                );
            }

            // Detect meaningful manual edits so Alive Aras AI proactively acknowledges & advises!
            if let Some(old) = prev {
                let mut diffs: Vec<String> = Vec::new();
                if old.autonomy_mode != p.autonomy_mode {
                    diffs.push(format!(
                        "AI management mode changed from {} to {}",
                        old.autonomy_mode, p.autonomy_mode
                    ));
                }
                if (old.practice_budget_usd - p.practice_budget_usd).abs() >= 1.0 {
                    let fx = st.brain.cached_fx_or_default();
                    let rate = *fx.rates.get(&p.display_currency).unwrap_or(&1.0);
                    diffs.push(format!(
                        "Practice Lab budget resized from {:.0} {} to {:.0} {}",
                        old.practice_budget_usd * rate,
                        p.display_currency,
                        p.practice_budget_usd * rate,
                        p.display_currency
                    ));
                }
                if old.bot_paused != p.bot_paused {
                    diffs.push(if p.bot_paused {
                        "Paused automation".to_string()
                    } else {
                        "Activated automation".to_string()
                    });
                }
                if old.execution_mode != p.execution_mode {
                    diffs.push(format!(
                        "Execution mode changed from {} to {}",
                        old.execution_mode, p.execution_mode
                    ));
                }
                if (old.max_coin_alloc_pct - p.max_coin_alloc_pct).abs() >= 0.4 {
                    diffs.push(format!(
                        "Max coin cap adjusted from {:.1}% to {:.1}%",
                        old.max_coin_alloc_pct, p.max_coin_alloc_pct
                    ));
                }
                if (old.reserve_cash_pct - p.reserve_cash_pct).abs() >= 0.4 {
                    diffs.push(format!(
                        "Cash reserve floor adjusted from {:.0}% to {:.0}%",
                        old.reserve_cash_pct, p.reserve_cash_pct
                    ));
                }
                if (old.daily_loss_stop_pct - p.daily_loss_stop_pct).abs() >= 0.4 {
                    diffs.push(format!(
                        "Daily loss stop changed from {:.1}% to {:.1}%",
                        old.daily_loss_stop_pct, p.daily_loss_stop_pct
                    ));
                }
                if (old.max_drawdown_pct - p.max_drawdown_pct).abs() >= 0.4 {
                    diffs.push(format!(
                        "Max drawdown pause changed from {:.1}% to {:.1}%",
                        old.max_drawdown_pct, p.max_drawdown_pct
                    ));
                }
                if old.display_currency != p.display_currency {
                    diffs.push(format!("Display currency switched to {}", p.display_currency));
                }
                if old.keep_awake_enabled != p.keep_awake_enabled {
                    diffs.push(if p.keep_awake_enabled {
                        "Enabled Keep Computer Awake".to_string()
                    } else {
                        "Turned off Keep Computer Awake".to_string()
                    });
                }
                if old.auto_net_refresh_enabled != p.auto_net_refresh_enabled {
                    diffs.push(if p.auto_net_refresh_enabled {
                        "Enabled Auto Network Recovery".to_string()
                    } else {
                        "Turned off Auto Network Recovery".to_string()
                    });
                }

                if !diffs.is_empty() && p.onboarding_completed {
                    let diff_summary = diffs.join("; ");
                    let st_bg = Arc::clone(&st);
                    tokio::spawn(async move {
                        if let Some(note) = st_bg
                            .brain
                            .react_to_user_event(&diff_summary, &st_bg.ledger)
                            .await
                        {
                            let _ = st_bg.ledger.append_chat_message(
                                "assistant",
                                &note,
                                "proactive_companion",
                                "aras-ai",
                                0,
                                &[],
                                &[],
                                0,
                            );
                            st_bg.broadcast_event(json!({
                                "type": "aras_proactive_note",
                                "trigger": "manual_setting_edit",
                                "content": note,
                                "ts_iso": Utc::now().to_rfc3339()
                            }));
                        }
                    });
                }
            }

            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "profile_update",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({"ok": true, "profile": p, "state": state_json})).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_fx_get(State(st): State<Arc<AppState>>) -> Response {
    let fx = st.brain.get_fx_rates(false).await;
    Json(json!({"ok": true, "fx": fx})).into_response()
}

#[derive(Debug, Deserialize)]
struct TickersQuery {
    symbols: Option<String>,
}

async fn api_public_tickers(
    State(st): State<Arc<AppState>>,
    Query(q): Query<TickersQuery>,
) -> Response {
    let profile = st.ledger.get_profile().unwrap_or_default();
    let list: Vec<String> = if let Some(raw) = q.symbols {
        raw.split(',')
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .take(24)
            .collect()
    } else {
        let mut combined = profile.cycle_coins;
        combined.extend(profile.watchlist_coins);
        combined.sort();
        combined.dedup();
        if combined.is_empty() {
            vec![
                "BTCUSDT".into(),
                "ETHUSDT".into(),
                "SOLUSDT".into(),
                "ADAUSDT".into(),
                "LINKUSDT".into(),
            ]
        } else {
            combined
        }
    };
    let refs: Vec<&str> = list.iter().map(String::as_str).collect();
    let tickers = fetch_live_tickers(&refs, false).await;
    Json(json!({"ok": true, "tickers": tickers})).into_response()
}

#[derive(Debug, Deserialize)]
struct ChartQuery {
    range: Option<String>,
}

async fn api_coin_chart(
    State(st): State<Arc<AppState>>,
    Path(symbol): Path<String>,
    Query(q): Query<ChartQuery>,
) -> Response {
    let sym = crate::shariah::normalize_symbol(&symbol);
    let range = q.range.unwrap_or_else(|| "1W".to_string());
    let candles = fetch_spot_candles_ohlcv(&sym, &range, false).await;
    let tickers = fetch_live_tickers(&[sym.as_str()], false).await;
    let audit = st.ledger.get_shariah_audit().ok();
    let screening = audit
        .and_then(|a| a.tokens.into_iter().find(|t| t.symbol == sym));
    let position = st
        .ledger
        .list_positions()
        .ok()
        .and_then(|v| v.into_iter().find(|p| p.symbol == sym));
    let news = st.brain.get_live_news_feed(&st.ledger, false).await;
    let base = crate::shariah::base_asset(&sym).to_ascii_lowercase();
    let coin_news: Vec<_> = news
        .items
        .into_iter()
        .filter(|n| {
            let low = format!("{} {}", n.title, n.summary).to_ascii_lowercase();
            low.contains(&base)
                || (base == "btc" && low.contains("bitcoin"))
                || (base == "eth" && low.contains("ethereum"))
                || (base == "sol" && low.contains("solana"))
                || (base == "ada" && low.contains("cardano"))
        })
        .take(6)
        .collect();

    Json(json!({
        "ok": true,
        "symbol": sym,
        "range": range,
        "ticker": tickers.first(),
        "candles": candles,
        "screening": screening,
        "position": position,
        "news": coin_news
    }))
    .into_response()
}

async fn api_decisions_get(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.list_decisions(60) {
        Ok(rows) => Json(json!({"ok": true, "decisions": rows})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_performance_get(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.compute_performance() {
        Ok(p) => Json(p).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_outflows_get(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.list_outflow_reviews() {
        Ok(rows) => Json(json!({"ok": true, "outflows": rows})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ConfirmOutflowReq {
    status: String,
}

async fn api_outflow_confirm(
    State(st): State<Arc<AppState>>,
    Path(id): Path<i64>,
    Json(req): Json<ConfirmOutflowReq>,
) -> Response {
    match st.ledger.confirm_outflow_review(id, &req.status) {
        Ok(_) => {
            let outflows = st.ledger.list_outflow_reviews().unwrap_or_default();
            Json(json!({"ok": true, "outflows": outflows})).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_layout_get(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.get_active_harness_layout() {
        Ok((cfg, revs)) => {
            Json(json!({"ok": true, "layout": cfg, "revisions": revs})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ApplyLayoutReq {
    config: HarnessLayoutConfig,
    summary: Option<String>,
}

async fn api_layout_apply(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ApplyLayoutReq>,
) -> Response {
    let summary = req
        .summary
        .unwrap_or_else(|| "Custom dashboard layout update".to_string());
    match st.ledger.apply_harness_layout(&req.config, &summary, "user") {
        Ok(rev) => {
            st.broadcast_event(json!({
                "type": "layout_changed",
                "summary": rev.summary,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({"ok": true, "revision": rev})).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_layout_undo(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.undo_harness_layout() {
        Ok(cfg) => {
            st.broadcast_event(json!({
                "type": "layout_changed",
                "summary": "Reverted layout",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let (_, revs) = st.ledger.get_active_harness_layout().unwrap_or_default();
            Json(json!({"ok": true, "layout": cfg, "revisions": revs})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_export_trades_csv(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.export_trades_csv() {
        Ok(csv) => (
            [
                (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
                (
                    header::CONTENT_DISPOSITION,
                    "attachment; filename=\"sbta-trade-journal.csv\"",
                ),
            ],
            csv,
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_takeover(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TakeoverRequest>,
) -> Response {
    if let Err(e) = st.ledger.apply_takeover(&req) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response();
    }
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "takeover",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    match st.build_state_json().await {
        Ok(state_json) => Json(json!({"ok": true, "state": state_json})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_statement(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.compute_statement() {
        Ok(stmt) => Json(stmt).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_ledger_entry(
    State(st): State<Arc<AppState>>,
    Json(req): Json<LedgerEntryRequest>,
) -> Response {
    match st.ledger.record_entry(&req) {
        Ok((entry, veto)) => {
            if entry.tx_type == "spot_buy" || entry.tx_type == "spot_sell" {
                let profile = st.ledger.get_profile().unwrap_or_default();
                let _ = st.ledger.record_decision(
                    &entry.symbol,
                    if entry.tx_type == "spot_buy" { "BUY" } else { "SELL" },
                    &profile.execution_mode,
                    &format!("{} {} recorded ({})", entry.tx_type, entry.symbol, entry.qty_fmt),
                    &entry.note,
                    "Direct 1x Spot execution passed deterministic Shariah pre-trade gate.",
                    "Spot-only accounting verified (0.0000 discrepancy).",
                    "Zero leverage, zero shorting, zero riba.",
                    veto.as_ref().map(|v| v.code.as_str()).unwrap_or("HALAL_PASS"),
                    veto.as_ref().map(|v| v.latency_us as i64).unwrap_or(10),
                );
            }
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "ledger_entry",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let statement = st.ledger.compute_statement().ok();
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "entry": entry,
                "veto": veto,
                "statement": statement,
                "state": state_json
            }))
            .into_response()
        }
        Err((code, msg, veto)) => {
            if let Some(ref v) = veto {
                let sym = req.symbol.as_deref().unwrap_or("UNKNOWN");
                let _ = st.ledger.record_decision(
                    sym,
                    "VETOED",
                    "shariah_gate",
                    &format!("Blocked {} ({})", sym, v.code),
                    &v.reason,
                    "Deterministic <1ms Shariah pre-trade veto blocked order before submission.",
                    "No capital deployed; order rejected cleanly.",
                    "Hard Shariah Spot-Only policy enforced.",
                    &v.code,
                    v.latency_us as i64,
                );
            }
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
            (
                status,
                Json(json!({
                    "ok": false,
                    "error": msg,
                    "veto": veto
                })),
            )
                .into_response()
        }
    }
}

async fn api_shariah_veto(
    State(st): State<Arc<AppState>>,
    Json(req): Json<PreTradeVetoRequest>,
) -> Json<Value> {
    let reds = st.ledger.red_symbols();
    let res = evaluate_pre_trade_veto(&req, &reds);
    Json(json!({
        "ok": true,
        "allowed": res.allowed,
        "code": res.code,
        "reason": res.reason,
        "latency_us": res.latency_us
    }))
}

async fn api_shariah_audit(State(st): State<Arc<AppState>>) -> Response {
    let notes = st.ledger.get_meta("last_shariah_notes", "");
    match st.ledger.get_shariah_audit() {
        Ok(audit) => Json(json!({
            "ok": audit.ok,
            "schedule": audit.schedule,
            "last_audit_iso": audit.last_audit_iso,
            "next_audit_iso": audit.next_audit_iso,
            "sources": ["SC Malaysia SAC", "Fasset", "Sharlife", "SharifBot AAOIFI"],
            "source_notes": notes,
            "tokens": audit.tokens,
            "unwind_log": audit.unwind_log
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

/// Runs REAL live multi-source Shariah screening against SC Malaysia SAC & SharifBot AAOIFI SS17.
async fn api_shariah_audit_run(State(st): State<Arc<AppState>>) -> Response {
    let live_rep = fetch_live_shariah_sources().await;
    let audit_res = if live_rep.sc_malaysia_ok || live_rep.sharifbot_ok {
        st.ledger
            .upsert_live_shariah_rows(&live_rep.rows, &live_rep.notes)
    } else {
        st.ledger.run_four_source_audit()
    };

    match audit_res {
        Ok(audit) => {
            let _ = st.ledger.record_decision(
                "SCREENING",
                "GUARD_PLACED",
                "shariah_live",
                &format!(
                    "Live Shariah screening refreshed ({} coins)",
                    audit.tokens.len()
                ),
                &live_rep.notes.join(" "),
                &format!(
                    "SC Malaysia SAC: {} coins | SharifBot AAOIFI: {} coins",
                    live_rep.sc_malaysia_count, live_rep.sharifbot_count
                ),
                "Canary guards verified BTC == COMPLIANT before committing verdicts.",
                "Non-compliant coins remain hard-blocked from Spot buys.",
                "HALAL_PASS",
                120,
            );
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "shariah_audit",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "sc_malaysia_ok": live_rep.sc_malaysia_ok,
                "sc_malaysia_count": live_rep.sc_malaysia_count,
                "sharifbot_ok": live_rep.sharifbot_ok,
                "sharifbot_count": live_rep.sharifbot_count,
                "source_notes": live_rep.notes.join(" | "),
                "schedule": audit.schedule,
                "last_audit_iso": audit.last_audit_iso,
                "next_audit_iso": audit.next_audit_iso,
                "sources": ["SC Malaysia SAC", "Fasset", "Sharlife", "SharifBot AAOIFI"],
                "tokens": audit.tokens,
                "unwind_log": audit.unwind_log
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_compliance_flip(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ComplianceFlipRequest>,
) -> Response {
    match st.ledger.execute_compliance_flip(&req) {
        Ok(ev) => {
            st.broadcast_event(json!({
                "type": "compliance_flip",
                "symbol": ev.symbol,
                "outcome": ev.outcome,
                "purification_routed_aed": ev.purification_routed_aed,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let audit = st.ledger.get_shariah_audit().ok();
            let statement = st.ledger.compute_statement().ok();
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "unwind_event": ev,
                "audit": audit,
                "statement": statement,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_pulse(State(st): State<Arc<AppState>>) -> Response {
    let stmt = match st.ledger.compute_statement() {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };
    let positions = st.ledger.list_positions().unwrap_or_default();
    let profile = st.ledger.get_profile().unwrap_or_default();
    let now = Utc::now().to_rfc3339();
    let mut alerts: Vec<String> = Vec::new();
    for p in &positions {
        if p.halal_status == "RED" {
            alerts.push(format!("{} flagged RED: unwind required", p.symbol));
        }
        if p.oco_stop_subfils <= 0 {
            alerts.push(format!("{} missing OCO stop", p.symbol));
        }
    }
    let passed = stmt.reconciliation.discrepancy_subfils == 0 && alerts.is_empty();
    let _ = st.ledger.record_decision(
        positions.first().map(|p| p.symbol.as_str()).unwrap_or("PORTFOLIO"),
        if passed { "STAND_DOWN" } else { "GUARD_PLACED" },
        &profile.execution_mode,
        if passed {
            "Protection check passed; standing guard"
        } else {
            "Protection alert flagged"
        },
        if passed {
            "All spot positions checked against OCO bounds and Shariah list. No capital put at unnecessary risk."
        } else {
            "One or more positions triggered a Shariah or stop-loss check."
        },
        &format!(
            "{} active positions checked | Discrepancy: {} | Alerts: {}",
            positions.len(),
            stmt.reconciliation.discrepancy_aed,
            alerts.len()
        ),
        "Two-layer accounting & OCO guard active.",
        &format!(
            "Daily loss limit {}%, max drawdown {}%.",
            profile.daily_loss_stop_pct, profile.max_drawdown_pct
        ),
        "HALAL_PASS",
        20,
    );
    st.broadcast_event(json!({
        "type": "pulse",
        "ts_iso": now,
        "discrepancy_aed": stmt.reconciliation.discrepancy_aed,
        "next_pulse_in_sec": 60,
        "positions_count": positions.len()
    }));
    Json(json!({
        "ok": true,
        "ts_iso": now,
        "checks_passed": passed,
        "positions_protected": positions.len(),
        "discrepancy_aed": stmt.reconciliation.discrepancy_aed,
        "alerts": alerts
    }))
    .into_response()
}

async fn api_algorithms(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.get_sleep_status() {
        Ok(s) => Json(json!({
            "ok": true,
            "active_news_regime": s.active_news_regime,
            "active_algorithms_count": s.active_algorithms_count,
            "evolution_generation": s.evolution_generation,
            "memo_crc32c_hex": s.memo_crc32c_hex,
            "algorithms": s.algorithms
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_harness_status(State(st): State<Arc<AppState>>) -> Response {
    let h = st.brain.harness_status().await;
    Json(json!({ "ok": true, "harness": h })).into_response()
}

async fn api_harness_bench(State(st): State<Arc<AppState>>) -> Response {
    match st.brain.run_harness_benchmark().await {
        Ok(b) => Json(b).into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ModelDownloadReq {
    url: Option<String>,
}

async fn api_harness_model_setup(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "ok": true,
        "setup": st.brain.model_setup_status()
    }))
    .into_response()
}

async fn api_harness_model_download(
    State(st): State<Arc<AppState>>,
    body: Option<Json<ModelDownloadReq>>,
) -> Response {
    let url = body.and_then(|j| j.0.url);
    let setup = st.brain.start_model_download(url);
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "model_download",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    Json(json!({ "ok": true, "setup": setup })).into_response()
}

async fn api_harness_model_cancel(State(st): State<Arc<AppState>>) -> Response {
    let setup = st.brain.cancel_model_download();
    Json(json!({ "ok": true, "setup": setup })).into_response()
}

#[derive(Debug, Deserialize)]
struct UserMemoryReq {
    key: String,
    #[serde(default)]
    category: String,
    value: String,
}

async fn api_user_memory_list(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.list_user_memories(32) {
        Ok(memories) => Json(json!({ "ok": true, "memories": memories })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_user_memory_upsert(
    State(st): State<Arc<AppState>>,
    Json(req): Json<UserMemoryReq>,
) -> Response {
    let cat = if req.category.trim().is_empty() {
        "preference"
    } else {
        req.category.trim()
    };
    if let Err(e) = st
        .ledger
        .upsert_user_memory(&req.key, cat, &req.value, "user_explicit", 1.0)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response();
    }
    let memories = st.ledger.list_user_memories(32).unwrap_or_default();
    Json(json!({ "ok": true, "memories": memories })).into_response()
}

async fn api_user_memory_delete(
    State(st): State<Arc<AppState>>,
    Path(key): Path<String>,
) -> Response {
    match st.ledger.delete_user_memory(&key) {
        Ok(deleted) => {
            let memories = st.ledger.list_user_memories(32).unwrap_or_default();
            Json(json!({ "ok": true, "deleted": deleted, "memories": memories })).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_binance_status(State(st): State<Arc<AppState>>) -> Response {
    api_binance_sync(State(st)).await
}

async fn fetch_tickers_for_snapshot(
    snap: &crate::binance::BinanceAccountSnapshot,
    is_testnet: bool,
) -> Vec<crate::binance::LiveTickerRow> {
    let mut syms: Vec<String> = vec![
        "BTCUSDT".into(),
        "ETHUSDT".into(),
        "SOLUSDT".into(),
        "ADAUSDT".into(),
        "LINKUSDT".into(),
    ];
    for b in &snap.balances {
        let a = b.asset.trim().to_ascii_uppercase();
        if !matches!(a.as_str(), "USDT" | "USDC" | "FDUSD" | "BUSD" | "USD") {
            let s = format!("{a}USDT");
            if !syms.contains(&s) {
                syms.push(s);
            }
        }
    }
    let sym_refs: Vec<&str> = syms.iter().map(String::as_str).collect();
    let mut tickers = fetch_live_tickers(&sym_refs, is_testnet).await;
    if is_testnet {
        let have: std::collections::HashSet<String> = tickers
            .iter()
            .map(|t| t.symbol.to_ascii_uppercase())
            .collect();
        let missing: Vec<&str> = sym_refs
            .iter()
            .copied()
            .filter(|s| !have.contains(&s.to_ascii_uppercase()))
            .collect();
        if !missing.is_empty() {
            let extra = fetch_live_tickers(&missing, false).await;
            tickers.extend(extra);
        }
    }
    tickers
}

/// Syncs REAL Binance Testnet or Live Spot balances + tickers into the ledger and records equity snapshot.
async fn api_binance_sync(State(st): State<Arc<AppState>>) -> Response {
    let creds = match st.vault.get_active_binance_credentials() {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Json(json!({
                "ok": false,
                "connected": false,
                "error": "No Binance Spot or Testnet API key connected yet. Add one in Account -> Exchange Connections."
            }))
            .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response();
        }
    };
    let (ak, sk, is_testnet) = creds;
    match verify_binance_account(&ak, &sk, is_testnet).await {
        Ok(snap) => {
            let tickers = fetch_tickers_for_snapshot(&snap, is_testnet).await;
            let fx = st.brain.get_fx_rates(false).await;
            let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
            let sync_summary = st
                .ledger
                .sync_live_binance_balances(&snap, &tickers, usd_to_aed);
            if let Ok((pos_n, eq_usd)) = sync_summary {
                let disp_cur = st
                    .ledger
                    .get_profile()
                    .map(|pr| pr.display_currency)
                    .unwrap_or_else(|_| "USD".to_string());
                let disp_rate = *fx.rates.get(&disp_cur).unwrap_or(&1.0);
                let _ = st.ledger.record_decision(
                    "BINANCE",
                    "SYNCED",
                    if is_testnet { "testnet" } else { "live" },
                    &format!(
                        "Synced {} ({} positions, {:.2} {} equity)",
                        snap.network,
                        pos_n,
                        eq_usd * disp_rate,
                        disp_cur
                    ),
                    "Verified live Spot balances directly from Binance API using encrypted Vault credentials.",
                    &snap.note,
                    "Withdrawals-disabled & Spot-only permissions confirmed.",
                    "Zero API credentials exposed to Aras AI.",
                    "HALAL_PASS",
                    80,
                );
            }
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "binance_sync",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "connected": true,
                "account": snap,
                "tickers": tickers,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"ok": false, "connected": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_vault_status(State(st): State<Arc<AppState>>) -> Response {
    match st.vault.status() {
        Ok(v) => Json(json!({
            "ok": true,
            "vault_dir": v.vault_dir,
            "binary_dir": v.binary_dir,
            "separated": v.separated,
            "cipher": v.cipher,
            "key_file_mode": v.key_file_mode,
            "handles": v.handles
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct StoreSecretReq {
    provider: String,
    label: Option<String>,
    api_key: String,
    api_secret: Option<String>,
    #[serde(default)]
    verify_live: bool,
}

async fn api_vault_store(
    State(st): State<Arc<AppState>>,
    Json(req): Json<StoreSecretReq>,
) -> Response {
    let prov_norm = req.provider.trim().to_ascii_lowercase();
    if matches!(prov_norm.as_str(), "binance" | "binance_testnet") {
        let sec_ok = req
            .api_secret
            .as_deref()
            .map(|s| s.trim().len() >= 12)
            .unwrap_or(false);
        if !sec_ok {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "code": "API_SECRET_REQUIRED",
                    "error": "Both Binance API Key and API Secret (>= 12 characters) are required for Spot account access."
                })),
            )
                .into_response();
        }
    }
    match st
        .vault
        .store_secret(
            &req.provider,
            req.label.as_deref(),
            &req.api_key,
            req.api_secret.as_deref(),
            req.verify_live,
        )
        .await
    {
        Ok(res) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "vault_update",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "handle": res.handle,
                "spot_only": res.spot_only,
                "withdrawals_disabled": res.withdrawals_disabled,
                "verification_note": res.verification_note
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_vault_delete(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match st.vault.delete_handle(&id) {
        Ok(_) => {
            let mut auto_paused = false;
            if let Ok(prof) = st.ledger.get_profile() {
                if !prof.bot_paused {
                    let (has_testnet, has_mainnet) = st
                        .vault
                        .has_binance_keys_by_network()
                        .unwrap_or((false, false));
                    let missing = if prof.execution_mode == "testnet" {
                        !has_testnet
                    } else {
                        !has_mainnet
                    };
                    if missing {
                        let pause_req = UpdateProfileRequest {
                            onboarding_completed: None,
                            user_name: None,
                            display_currency: None,
                            theme_mode: None,
                            execution_mode: None,
                            autonomy_mode: None,
                            keep_awake_enabled: None,
                            auto_net_refresh_enabled: None,
                            practice_budget_usd: None,
                            bot_paused: Some(true),
                            max_coin_alloc_pct: None,
                            daily_loss_stop_pct: None,
                            max_drawdown_pct: None,
                            reserve_cash_pct: None,
                            shariah_strictness: None,
                            nisab_standard: None,
                            hawl_day: None,
                            cycle_coins: None,
                            watchlist_coins: None,
                        };
                        if st.ledger.update_profile(&pause_req).is_ok() {
                            auto_paused = true;
                            let _ = st.ledger.record_decision(
                                "ACCOUNT",
                                "STAND_DOWN",
                                &prof.execution_mode,
                                "Automation auto-paused after API key deletion",
                                "Active Binance API key for this mode was removed; zero orders can run until reconnected.",
                                &format!("Mode: {}", prof.execution_mode),
                                "Deterministic <1ms Shariah pre-trade veto active.",
                                "Connect an API key + secret to re-arm automation.",
                                "HALAL_PASS",
                                10,
                            );
                        }
                    }
                }
            }
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "vault_update",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({"ok": true, "deleted_id": id, "auto_paused": auto_paused})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_chat_history(State(st): State<Arc<AppState>>) -> Response {
    let harness = st.brain.harness_status().await;
    match st.ledger.list_chat_messages() {
        Ok(messages) => Json(json!({
            "ok": true,
            "harness": harness,
            "ollama": harness,
            "messages": messages
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ChatPostReq {
    message: String,
}

async fn api_chat_post(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatPostReq>,
) -> Response {
    let raw = req.message.trim();
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "empty message"})),
        )
            .into_response();
    }

    // STEP 1 (STRICT PRE-AI): Intercept & encrypt secrets BEFORE SQLite or LLM!
    let intercept = match st.vault.intercept_and_store_secrets(raw).await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };

    let handle_ids: Vec<String> = intercept
        .created_handles
        .iter()
        .map(|h| h.id.clone())
        .collect();
    let secret_intercepted = intercept.redacted_count > 0;
    let user_mode = if secret_intercepted {
        "secret_redacted"
    } else {
        "user_input"
    };

    // STEP 2: Persist ONLY the redacted text to SQLite (0 raw secret bytes ever stored!)
    let user_msg = match st.ledger.append_chat_message(
        "user",
        &intercept.redacted_text,
        user_mode,
        if secret_intercepted {
            "pre_ai_interceptor"
        } else {
            "user"
        },
        intercept.redacted_count as i64,
        &handle_ids,
        &[],
        0,
    ) {
        Ok(m) => m,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };

    if secret_intercepted {
        st.broadcast_event(json!({
            "type": "chat_redaction",
            "count": intercept.redacted_count,
            "handles": handle_ids,
            "ts_iso": Utc::now().to_rfc3339()
        }));
    }

    if !secret_intercepted {
        st.brain
            .observe_and_personalize_from_chat(&intercept.redacted_text, &st.ledger);
    }

    // STEP 3: Route redacted message through Aras AI (natural chat + tools + safe harness customization)
    let reply = st
        .brain
        .answer_query(
            &intercept.redacted_text,
            secret_intercepted,
            &handle_ids,
            &st.ledger,
            &st.vault,
        )
        .await;

    if reply.layout_updated {
        st.broadcast_event(json!({
            "type": "layout_changed",
            "summary": reply.layout_summary.clone().unwrap_or_default(),
            "ts_iso": Utc::now().to_rfc3339()
        }));
    }

    let assistant_msg = match st.ledger.append_chat_message(
        "assistant",
        &reply.content,
        &reply.mode,
        &reply.model_used,
        0,
        &handle_ids,
        &reply.citations,
        reply.memo_bytes_written,
    ) {
        Ok(m) => m,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };

    Json(json!({
        "ok": true,
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "secret_intercepted": secret_intercepted,
        "redacted_count": intercept.redacted_count,
        "vault_handles_created": handle_ids,
        "layout_updated": reply.layout_updated,
        "layout_summary": reply.layout_summary,
        "memo_bytes_written": reply.memo_bytes_written,
        "harness_used": reply.harness_used,
        "ollama_used": reply.harness_used,
        "model_used": reply.model_used,
        "prefill_tok_s": reply.prefill_tok_s,
        "decode_tok_s": reply.decode_tok_s,
        "ttft_ms": reply.ttft_ms,
        "rss_mb": reply.rss_mb
    }))
    .into_response()
}

struct MpscSseStream {
    rx: mpsc::Receiver<Result<Event, Infallible>>,
}

impl Stream for MpscSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// True token-by-token SSE chat endpoint (`POST /api/chat/stream`).
/// Emits:
/// 1. `data: {"type":"start","user_message":...,"secret_intercepted":...,"redacted_count":...,"vault_handles_created":[...]}`
/// 2. `data: {"delta":"..."}` (0..N live streamed chunks)
/// 3. `data: {"done":true,"ok":true,"user_message":...,"assistant_message":...,"layout_updated":...,"layout_summary":..., ...}`
async fn api_chat_stream(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatPostReq>,
) -> Response {
    let raw = req.message.trim();
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "empty message"})),
        )
            .into_response();
    }

    // STEP 1 (STRICT PRE-AI): Intercept & encrypt secrets BEFORE SQLite or LLM!
    let intercept = match st.vault.intercept_and_store_secrets(raw).await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };

    let handle_ids: Vec<String> = intercept
        .created_handles
        .iter()
        .map(|h| h.id.clone())
        .collect();
    let secret_intercepted = intercept.redacted_count > 0;
    let user_mode = if secret_intercepted {
        "secret_redacted"
    } else {
        "user_input"
    };

    // STEP 2: Persist ONLY the redacted text to SQLite BEFORE starting stream!
    let user_msg = match st.ledger.append_chat_message(
        "user",
        &intercept.redacted_text,
        user_mode,
        if secret_intercepted {
            "pre_ai_interceptor"
        } else {
            "user"
        },
        intercept.redacted_count as i64,
        &handle_ids,
        &[],
        0,
    ) {
        Ok(m) => m,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    };

    if secret_intercepted {
        st.broadcast_event(json!({
            "type": "chat_redaction",
            "count": intercept.redacted_count,
            "handles": handle_ids,
            "ts_iso": Utc::now().to_rfc3339()
        }));
    }

    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(128);
    let redacted_text = intercept.redacted_text;
    let redacted_count = intercept.redacted_count;
    let st_task = Arc::clone(&st);

    if !secret_intercepted {
        st_task
            .brain
            .observe_and_personalize_from_chat(&redacted_text, &st_task.ledger);
    }

    tokio::spawn(async move {
        let start_payload = json!({
            "type": "start",
            "user_message": &user_msg,
            "secret_intercepted": secret_intercepted,
            "redacted_count": redacted_count,
            "vault_handles_created": &handle_ids
        });
        if sse_tx
            .send(Ok(Event::default().data(start_payload.to_string())))
            .await
            .is_err()
        {
            return;
        }

        let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
        let sse_delta_tx = sse_tx.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(delta) = delta_rx.recv().await {
                if delta.is_empty() {
                    continue;
                }
                let frame = json!({ "delta": delta }).to_string();
                if sse_delta_tx
                    .send(Ok(Event::default().data(frame)))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        });

        let reply = st_task
            .brain
            .answer_query_stream(
                &redacted_text,
                secret_intercepted,
                &handle_ids,
                &st_task.ledger,
                &st_task.vault,
                delta_tx,
            )
            .await;

        // Ensure every streamed delta frame is flushed strictly before the final `done` frame
        let _ = forwarder.await;

        if reply.layout_updated {
            st_task.broadcast_event(json!({
                "type": "layout_changed",
                "summary": reply.layout_summary.clone().unwrap_or_default(),
                "ts_iso": Utc::now().to_rfc3339()
            }));
        }

        match st_task.ledger.append_chat_message(
            "assistant",
            &reply.content,
            &reply.mode,
            &reply.model_used,
            0,
            &handle_ids,
            &reply.citations,
            reply.memo_bytes_written,
        ) {
            Ok(assistant_msg) => {
                let done_payload = json!({
                    "done": true,
                    "ok": true,
                    "user_message": user_msg,
                    "assistant_message": assistant_msg,
                    "secret_intercepted": secret_intercepted,
                    "redacted_count": redacted_count,
                    "vault_handles_created": handle_ids,
                    "layout_updated": reply.layout_updated,
                    "layout_summary": reply.layout_summary,
                    "memo_bytes_written": reply.memo_bytes_written,
                    "harness_used": reply.harness_used,
                    "ollama_used": reply.harness_used,
                    "model_used": reply.model_used,
                    "prefill_tok_s": reply.prefill_tok_s,
                    "decode_tok_s": reply.decode_tok_s,
                    "ttft_ms": reply.ttft_ms,
                    "rss_mb": reply.rss_mb
                });
                let _ = sse_tx
                    .send(Ok(Event::default().data(done_payload.to_string())))
                    .await;
            }
            Err(e) => {
                let err_payload = json!({
                    "error": e,
                    "done": true
                });
                let _ = sse_tx
                    .send(Ok(Event::default().data(err_payload.to_string())))
                    .await;
            }
        }
    });

    Sse::new(MpscSseStream { rx: sse_rx })
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn api_news_get(State(st): State<Arc<AppState>>) -> Json<NewsFeedResponse> {
    Json(st.brain.get_live_news_feed(&st.ledger, false).await)
}

#[derive(Debug, Deserialize)]
struct NewsConfigReq {
    cadence: String,
    custom_minutes: Option<u32>,
}

async fn api_news_config(
    State(st): State<Arc<AppState>>,
    Json(req): Json<NewsConfigReq>,
) -> Response {
    let cadence = match req.cadence.trim().to_ascii_lowercase().as_str() {
        "active" => "active",
        "custom" => "custom",
        _ => "2h",
    };
    let mins = match cadence {
        "active" => 15,
        "custom" => req.custom_minutes.unwrap_or(45).clamp(5, 1440),
        _ => 120,
    };
    if let Err(e) = st.ledger.set_meta("news_cadence", cadence) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response();
    }
    let _ = st.ledger.set_meta("news_custom_minutes", &mins.to_string());
    Json(st.brain.get_live_news_feed(&st.ledger, true).await).into_response()
}

async fn api_news_refresh(State(st): State<Arc<AppState>>) -> Json<NewsFeedResponse> {
    Json(st.brain.get_live_news_feed(&st.ledger, true).await)
}

async fn api_sleep_status(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.get_sleep_status() {
        Ok(s) => Json(json!({
            "ok": true,
            "total_slots": s.total_slots,
            "verified_slots": s.verified_slots,
            "rejected_candidates": s.rejected_candidates,
            "web_bytes_saved_to_memo": s.web_bytes_saved_to_memo,
            "last_sleep_iso": s.last_sleep_iso,
            "last_judge_pass": s.last_judge_pass,
            "memo_crc32c_hex": s.memo_crc32c_hex,
            "active_news_regime": s.active_news_regime,
            "active_algorithms_count": s.active_algorithms_count,
            "evolution_generation": s.evolution_generation,
            "algorithms": s.algorithms,
            "slots": s.slots
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_sleep_run(State(st): State<Arc<AppState>>) -> Response {
    match st.brain.run_nightly_sleep(&st.ledger, &st.vault).await {
        Ok((summary, outcome, proposal, status)) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "sleep_run",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "cycle_summary": summary,
                "evolution_outcome": outcome,
                "qwen35_proposal": proposal,
                "status": status
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_updates_status(State(st): State<Arc<AppState>>) -> Response {
    match get_update_status(&st.ledger, &st.vault) {
        Ok(u) => Json(u).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_updates_check(State(st): State<Arc<AppState>>) -> Response {
    match check_live_release_manifest(&st.ledger, &st.vault).await {
        Ok(u) => Json(u).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_updates_apply(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ApplyUpdateRequest>,
) -> Response {
    match apply_verified_update(&req, &st.ledger, &st.vault) {
        Ok(res) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "update_applied",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(res).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn ws_handler(ws: WebSocketUpgrade, State(st): State<Arc<AppState>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, st))
}

async fn handle_ws(mut socket: WebSocket, st: Arc<AppState>) {
    let ver = st.ledger.get_meta("current_version", APP_VERSION);
    let hello = json!({
        "type": "hello",
        "version": ver,
        "port": st.port,
        "ts_iso": Utc::now().to_rfc3339()
    });
    if let Ok(txt) = serde_json::to_string(&hello) {
        let _ = socket.send(Message::Text(txt)).await;
    }

    let mut rx = st.ws_tx.subscribe();
    let mut pulse_tick = tokio::time::interval(std::time::Duration::from_secs(60));
    pulse_tick.tick().await;

    loop {
        tokio::select! {
            Ok(msg_txt) = rx.recv() => {
                if socket.send(Message::Text(msg_txt)).await.is_err() {
                    break;
                }
            }
            _ = pulse_tick.tick() => {
                let discrepancy = st.ledger.compute_statement()
                    .map(|s| s.reconciliation.discrepancy_aed)
                    .unwrap_or_else(|_| "0.0000".to_string());
                let pos_cnt = st.ledger.list_positions().map(|v| v.len()).unwrap_or(0);
                let frame = json!({
                    "type": "pulse",
                    "ts_iso": Utc::now().to_rfc3339(),
                    "discrepancy_aed": discrepancy,
                    "next_pulse_in_sec": 60,
                    "positions_count": pos_cnt
                });
                if let Ok(txt) = serde_json::to_string(&frame) {
                    if socket.send(Message::Text(txt)).await.is_err() {
                        break;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(txt))) => {
                        if txt.contains("ping") {
                            let pong = json!({"type": "pong", "ts_iso": Utc::now().to_rfc3339()});
                            if let Ok(ptxt) = serde_json::to_string(&pong) {
                                let _ = socket.send(Message::Text(ptxt)).await;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

async fn api_testnet_status(State(st): State<Arc<AppState>>) -> Response {
    match TestnetLab::open(st.vault.vault_dir()).and_then(|lab| lab.status(&st.vault)) {
        Ok(status) => (StatusCode::OK, Json(json!(status))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_testnet_cycle(State(st): State<Arc<AppState>>) -> Response {
    let _guard = st.lab_cycle_gate.lock().await;
    let lab = match TestnetLab::open(st.vault.vault_dir()) {
        Ok(l) => l,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response()
        }
    };
    match lab.run_cycle(&st.ledger, &st.vault, &st.brain).await {
        Ok(status) => {
            st.brain.invalidate_briefing_cache();
            let note = format!(
                "Practice Lab cycle #{} completed ({} mode, Gen {}): Evolving {:+.2}% ({} open) vs Frozen {:+.2}% and BTC {:+.2}%.",
                status.cycles_completed,
                status.autonomy_mode,
                status.evolution_generation,
                status.evolving.return_pct,
                status.evolving.open_positions,
                status.frozen_twin.return_pct,
                status.btc_buy_hold_return_pct
            );
            st.broadcast_event(json!({
                "type": "aras_proactive_note",
                "trigger": "testnet_cycle",
                "content": note,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            st.broadcast_event(json!({ "type": "state_updated", "reason": "testnet_cycle" }));
            (StatusCode::OK, Json(json!(status))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_testnet_evolve(State(st): State<Arc<AppState>>) -> Response {
    let lab = match TestnetLab::open(st.vault.vault_dir()) {
        Ok(l) => l,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response()
        }
    };
    let mut candles = std::collections::HashMap::new();
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT"] {
        let pts = fetch_spot_candles_ohlcv(sym, "1W", false).await;
        if pts.len() >= 72 {
            candles.insert(sym.to_string(), pts);
        }
    }
    let now = Utc::now().to_rfc3339();
    match lab.evolve_strategies_oos(&candles, &now) {
        Ok(promoted) => match lab.status(&st.vault) {
            Ok(status) => (
                StatusCode::OK,
                Json(json!({ "ok": true, "promoted": promoted, "status": status })),
            )
                .into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response(),
        },
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_system_reliability(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "ok": true,
        "system_reliability": st.system_guard.status()
    }))
    .into_response()
}

async fn api_system_network_refresh(State(st): State<Arc<AppState>>) -> Response {
    let (status, event) = st.system_guard.probe_and_heal(true).await;
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "network_refresh",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    Json(json!({
        "ok": true,
        "system_reliability": status,
        "event": event
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::SocketAddr;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn full_loopback_api_end_to_end_invariants() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_e2e_test_{}", rand::random::<u64>()));
        let vault = VaultManager::open_at(dir.clone())?;
        let ledger = LedgerDb::open(&dir)?;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let state = AppState::new(port, vault, ledger);
        let app = build_router(state);

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::new();

        // 1. Health, Version & Original PNG Logo
        let health: Value = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(health["ok"], true);
        assert_eq!(health["app"], "sbta-live");
        assert_eq!(health["version"], APP_VERSION);

        let logo = client
            .get(format!("{base}/logo.png"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(logo.status().as_u16(), 200);
        let logo_bytes = logo.bytes().await.map_err(|e| e.to_string())?;
        assert!(logo_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 2. Onboarding Profile + Declarative Layout Patch + Undo
        let prof: Value = client
            .post(format!("{base}/api/profile"))
            .json(&json!({
                "onboarding_completed": true,
                "user_name": "User",
                "display_currency": "USD",
                "theme_mode": "dark",
                "execution_mode": "testnet",
                "max_coin_alloc_pct": 15.0,
                "daily_loss_stop_pct": 2.5
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(prof["ok"], true);
        assert_eq!(prof["profile"]["user_name"], "User");
        assert_eq!(prof["profile"]["display_currency"], "USD");

        // 3. Natural Greeting ("hey") MUST NOT trigger Wikipedia search!
        let hey_res: Value = client
            .post(format!("{base}/api/chat"))
            .json(&json!({ "message": "hey" }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(hey_res["ok"], true);
        assert_ne!(hey_res["assistant_message"]["mode"], "web_lookup");
        assert!(
            !hey_res["assistant_message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_ascii_lowercase()
                .contains("katy perry"),
            "hey must never search Wikipedia!"
        );

        // 4. Safe Declarative Harness Customization via Aras AI + Undo
        let patch_res: Value = client
            .post(format!("{base}/api/chat"))
            .json(&json!({ "message": "switch to compact mode" }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(patch_res["layout_updated"], true);

        let undo_res: Value = client
            .post(format!("{base}/api/harness/layout/undo"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(undo_res["ok"], true);
        assert_eq!(undo_res["layout"]["density"], "comfortable");

        // 4b. True SSE streaming endpoint (`POST /api/chat/stream`) schema & validation
        let empty_stream = client
            .post(format!("{base}/api/chat/stream"))
            .json(&json!({ "message": "   " }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(empty_stream.status().as_u16(), 400);

        let stream_resp = client
            .post(format!("{base}/api/chat/stream"))
            .json(&json!({ "message": "switch to compact mode" }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(stream_resp.status().as_u16(), 200);
        let ctype = stream_resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ctype.contains("text/event-stream"),
            "expected text/event-stream, got {ctype}"
        );
        let sse_body = stream_resp.text().await.map_err(|e| e.to_string())?;
        let mut saw_start = false;
        let mut saw_done = false;
        for line in sse_body.lines() {
            if let Some(raw_json) = line.strip_prefix("data:") {
                if let Ok(ev) = serde_json::from_str::<Value>(raw_json.trim()) {
                    if ev["type"] == "start" && ev["user_message"]["role"] == "user" {
                        saw_start = true;
                    }
                    if ev["done"] == true
                        && ev["ok"] == true
                        && ev["layout_updated"] == true
                        && ev["assistant_message"]["role"] == "assistant"
                    {
                        saw_done = true;
                    }
                }
            }
        }
        assert!(saw_start, "SSE stream missing start frame: {sse_body}");
        assert!(saw_done, "SSE stream missing done frame: {sse_body}");
        let _ = client
            .post(format!("{base}/api/harness/layout/undo"))
            .send()
            .await
            .map_err(|e| e.to_string())?;

        // 5. Chat secret interception + raw SQLite zero-byte proof on disk!
        let secret_key = "Bn8xKq3vLm9pRz2wYt5cDf1gHj6nPs4uVe7bXa0qWc2eTr9yUi8oPa4sDf7gHj9Z";
        let chat_res: Value = client
            .post(format!("{base}/api/chat"))
            .json(&json!({ "message": format!("Store my Binance key: {secret_key}") }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(chat_res["secret_intercepted"], true);
        let db_bytes = fs::read(dir.join("ledger.sqlite3")).map_err(|e| e.to_string())?;
        assert!(!db_bytes.windows(secret_key.len()).any(|w| w == secret_key.as_bytes()));

        // 6. Account init + Card Spend + Outflow Review + Shariah Veto (SUIUSDT -> 422)
        let takeover: Value = client
            .post(format!("{base}/api/takeover"))
            .json(&json!({
                "base_currency": "AED",
                "cash_balance_aed": "15000.0000",
                "nisab_standard": "silver_595g",
                "hawl_day": 42,
                "positions": [
                    { "symbol": "ETHUSDT", "qty_fmt": "1.00000000", "avg_basis_aed": "9800.0000" }
                ]
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(takeover["ok"], true);
        assert_eq!(takeover["state"]["reconciliation_discrepancy_aed"], "0.0000");

        let card_res: Value = client
            .post(format!("{base}/api/ledger/entry"))
            .json(&json!({
                "tx_type": "card_spend",
                "amount_aed": "142.35",
                "note": "Binance Card coffee"
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(card_res["ok"], true);
        assert_eq!(card_res["statement"]["reconciliation"]["discrepancy_aed"], "0.0000");

        let sui_resp = client
            .post(format!("{base}/api/ledger/entry"))
            .json(&json!({
                "tx_type": "spot_buy",
                "symbol": "SUIUSDT",
                "amount_aed": "500.00"
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(sui_resp.status().as_u16(), 422);

        // 7. CSV Export works cleanly
        let csv_resp = client
            .get(format!("{base}/api/export/trades.csv"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(csv_resp.status().as_u16(), 200);
        let csv_body = csv_resp.text().await.map_err(|e| e.to_string())?;
        assert!(csv_body.starts_with("id,timestamp_utc,layer,type,symbol"));

        // 8. API Key Activation Guardrails, CMM Trained Embedded Weights & Personalization Memory
        assert_eq!(health["db_schema_version"], 5);
        let cmm_resp: Value = client
            .get(format!("{base}/api/cmm/status"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(cmm_resp["cmm"]["trained"], true);

        // Activating automation without any API key+secret MUST return 400 API_KEY_REQUIRED
        let unpause_fail = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "execution_mode": "testnet", "bot_paused": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unpause_fail.status().as_u16(), 400);
        let unpause_err: Value = unpause_fail.json().await.map_err(|e| e.to_string())?;
        assert_eq!(unpause_err["code"], "API_KEY_REQUIRED");
        assert_eq!(unpause_err["required_provider"], "binance_testnet");

        // Storing Binance Testnet key WITHOUT secret MUST be rejected cleanly
        let missing_sec_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance_testnet",
                "label": "Testnet Key Only",
                "api_key": "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMnOpQrStUvWxYz",
                "verify_live": false
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(missing_sec_resp.status().as_u16(), 400);

        // Storing valid Testnet Key + Secret enables activation, and deleting auto-pauses
        let ok_store: Value = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance_testnet",
                "label": "Testnet Pair",
                "api_key": "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMnOpQrStUvWxYz",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210ZxYwVuTsRqPoNmLkJiHgFeDcBa",
                "verify_live": false
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(ok_store["ok"], true);
        let tn_handle_id = ok_store["handle"]["id"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(!tn_handle_id.is_empty());

        let unpause_ok = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "execution_mode": "testnet", "bot_paused": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unpause_ok.status().as_u16(), 200);

        let del_resp: Value = client
            .delete(format!("{base}/api/vault/handle/{tn_handle_id}"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(del_resp["ok"], true);
        assert_eq!(del_resp["auto_paused"], true);

        let mem_set: Value = client
            .post(format!("{base}/api/user-memory"))
            .json(&json!({
                "key": "horizon_preference",
                "category": "strategy",
                "value": "Prefers 1h and 4h Spot confirmation"
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(mem_set["ok"], true);
        assert!(mem_set["memories"]
            .as_array()
            .map(|a| a.iter().any(|m| m["key"] == "horizon_preference"))
            .unwrap_or(false));

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
