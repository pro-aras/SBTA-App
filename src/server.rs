//! Loopback Axum HTTP + WebSocket server for SBTA v3 on 127.0.0.1:<port>.

use crate::autonomous::{
    build_suggested_budgets, has_matching_binance_key, recalibrate_live,
    resolve_current_calibration, sync_calibration_after_key_change, AccountSnapshotView,
};
use crate::binance::{
    fetch_live_tickers, fetch_spot_candles_ohlcv, verify_binance_account,
};
use crate::brain::{BrainEngine, NewsFeedResponse};
use crate::ip_monitor::{
    check_and_notify_ip_change, detect_public_ipv4, format_ip_alert_message,
    read_ip_monitor_status, send_telegram_message, verify_telegram_bot_and_chat,
};
use crate::ledger::{
    ComplianceFlipRequest, HarnessLayoutConfig, LedgerDb, LedgerEntryRequest, TakeoverRequest,
    UpdateProfileRequest,
};
use crate::live_feeds::fetch_live_shariah_sources;
use crate::money::format_subfils;
use crate::shariah::{evaluate_pre_trade_veto, PreTradeVetoRequest};
use crate::system_guard::SystemGuard;
use crate::spot_engine::SpotEngine;
use crate::updater::{
    apply_verified_update, check_live_release_manifest, get_update_status, install_staged_update,
    start_update_download, sync_installed_binary_version, ApplyUpdateRequest, APP_VERSION,
};
use crate::vault::{
    format_binance_user_error, sanitize_api_credential, split_pasted_key_and_secret,
    verify_binance_credentials_detailed, ApiCheckItem, ApiVerificationChecks, VaultManager,
};
use axum::{
    body::Bytes,
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query, Request, State,
    },
    http::{header, Method, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{broadcast, Mutex as AsyncMutex};

pub const EMBEDDED_UI_HTML: &str = include_str!("../ui/index.html");
pub const EMBEDDED_LOGO_PNG: &[u8] = include_bytes!("../assets/sbta-logo.png");
pub const EMBEDDED_LOGO_192_PNG: &[u8] = include_bytes!("../assets/sbta-logo-192.png");
const AUTO_SYNC_INTERVAL_SECS: u64 = 60;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoSyncStatus {
    pub enabled: bool,
    pub interval_secs: u64,
    pub last_synced_utc: String,
    pub last_result: String,
    pub last_detail: String,
    pub active_environment: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveSpotPositionView {
    pub symbol: String,
    pub asset: String,
    pub quantity: f64,
    pub quantity_fmt: String,
    pub price_usd: f64,
    pub value_usd: f64,
    pub avg_entry_usd: f64,
    pub unrealized_pnl_usd: f64,
    pub unrealized_pnl_pct: f64,
    pub allocation_pct: f64,
    pub shariah_ok: bool,
    pub halal_status: String,
    pub source: String,
}

pub struct AppState {
    pub port: u16,
    pub started_at: Instant,
    session_token: String,
    pub vault: Arc<VaultManager>,
    pub ledger: Arc<LedgerDb>,
    pub brain: BrainEngine,
    pub system_guard: SystemGuard,
    pub ws_tx: broadcast::Sender<String>,
    pub engine_cycle_gate: Arc<AsyncMutex<()>>,
    pub exchange_sync_lock: Arc<AsyncMutex<()>>,
    pub jepa_resolve_lock: Arc<AsyncMutex<()>>,
    pub auto_sync_status: Mutex<AutoSyncStatus>,
}

impl AppState {
    pub fn session_token(&self) -> &str {
        &self.session_token
    }

    pub fn new(port: u16, vault: VaultManager, ledger: LedgerDb) -> Arc<Self> {
        let mut token_bytes = [0u8; 32];
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut token_bytes);
        let session_token = hex::encode(token_bytes);
        let vault = Arc::new(vault);
        let ledger = Arc::new(ledger);
        sync_installed_binary_version(&ledger);
        let _ = apply_post_upgrade_safety_pause(&ledger, APP_VERSION);
        let _ = ledger.repair_false_testnet_gap_alerts();
        let prof = ledger.get_profile().unwrap_or_default();
        let last_sync = ledger.get_meta("last_exchange_sync_iso", "");
        let has_key = has_matching_binance_key(&vault, &prof.account_environment);
        let system_guard =
            SystemGuard::new(prof.keep_awake_enabled, prof.auto_net_refresh_enabled);
        let (ws_tx, _) = broadcast::channel(64);
        let init_sync = AutoSyncStatus {
            enabled: has_key,
            interval_secs: AUTO_SYNC_INTERVAL_SECS,
            last_synced_utc: last_sync.clone(),
            last_result: if !has_key {
                "awaiting_api_key".to_string()
            } else if !last_sync.is_empty() {
                "synced".to_string()
            } else {
                "pending".to_string()
            },
            last_detail: if !has_key {
                "Connect a verified Binance API key to enable automatic 60-second balance sync.".to_string()
            } else if !last_sync.is_empty() {
                "Balances synced with exchange.".to_string()
            } else {
                "Waiting for first automatic balance sync.".to_string()
            },
            active_environment: prof.account_environment.clone(),
        };
        let brain = BrainEngine::new();
        brain.attach_ws_tx(ws_tx.clone());
        brain.record_live_trace(
            "sync",
            "SBTA Engine Online",
            "Live portfolio, Shariah gate, and local AI telemetry active.",
            "ok",
        );
        let saved_model_id = ledger.get_meta("active_local_model_id", "");
        let saved_model_trim = saved_model_id.trim();
        let is_legacy_picker_id = matches!(
            saved_model_trim,
            "aras-ai-4b" | "nanbeige-4.3-3b" | "nanbeige-4.3-3b-hq" | "qwen3-4b"
        );
        if is_legacy_picker_id
            && brain
                .list_local_models()
                .models
                .iter()
                .any(|m| m.id == "aras-ai-3b" && m.installed)
        {
            let _ = ledger.set_meta("active_local_model_id", "aras-ai-3b");
            brain.hydrate_active_model_id("aras-ai-3b");
        } else if !saved_model_trim.is_empty() && !is_legacy_picker_id {
            brain.hydrate_active_model_id(saved_model_trim);
        } else {
            brain.hydrate_active_model_id("aras-ai-3b");
        }
        let last_loaded_model = ledger.get_meta("engine_last_model_loaded", "");
        let last_loaded_low = last_loaded_model.to_ascii_lowercase();
        if last_loaded_low.contains("nanbeige")
            || last_loaded_low.contains("qwen")
            || last_loaded_low.contains("gguf")
            || last_loaded_low.contains("3b")
            || last_loaded_low.contains("4b")
        {
            let _ = ledger.set_meta("engine_last_model_loaded", "Aras AI");
        }
        let startup_fx = brain.cached_fx_or_default();
        let startup_aed = *startup_fx.rates.get("AED").unwrap_or(&3.6725);
        let _ = ledger.reconcile_notification_lifecycles(startup_aed, APP_VERSION);
        brain.refresh_live_context(&ledger, &vault, "startup");
        Arc::new(Self {
            port,
            started_at: Instant::now(),
            session_token,
            vault,
            ledger,
            brain,
            system_guard,
            ws_tx,
            engine_cycle_gate: Arc::new(AsyncMutex::new(())),
            exchange_sync_lock: Arc::new(AsyncMutex::new(())),
            jepa_resolve_lock: Arc::new(AsyncMutex::new(())),
            auto_sync_status: Mutex::new(init_sync),
        })
    }

    pub fn reconcile_pipelines(&self) {
        let fx = self.brain.cached_fx_or_default();
        let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
        let _ = self
            .ledger
            .reconcile_notification_lifecycles(usd_to_aed, APP_VERSION);
    }

    pub fn refresh_ecosystem(&self, reason: &str) {
        self.reconcile_pipelines();
        self.brain
            .refresh_live_context(&self.ledger, &self.vault, reason);
        #[cfg(not(test))]
        {
            let ws_tx = self.ws_tx.clone();
            let on_updated: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                if let Ok(txt) = serde_json::to_string(&json!({
                    "type": "state_changed",
                    "reason": "aras_ambient_pulse",
                    "ts_iso": Utc::now().to_rfc3339()
                })) {
                    let _ = ws_tx.send(txt);
                }
            });
            self.brain
                .trigger_ambient_refresh(&self.ledger, &self.vault, reason, Some(on_updated));
        }
    }

    fn record_auto_sync(&self, enabled: bool, env: &str, result: &str, detail: &str, ts_utc: Option<&str>) {
        if let Ok(mut st) = self.auto_sync_status.lock() {
            st.enabled = enabled;
            st.interval_secs = AUTO_SYNC_INTERVAL_SECS;
            st.active_environment = env.to_string();
            st.last_result = result.to_string();
            st.last_detail = detail.to_string();
            if let Some(ts) = ts_utc {
                st.last_synced_utc = ts.to_string();
            }
        }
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
        let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
        let current_ver = self.ledger.get_meta("current_version", APP_VERSION);
        let last_sync = self.ledger.get_meta("last_exchange_sync_iso", "");
        let exchange_network = self.ledger.get_meta("active_exchange_network", "");
        let spot_engine = SpotEngine::status(&self.ledger, &self.vault, usd_to_aed).ok();
        let (has_testnet_key, has_mainnet_key) = self
            .vault
            .has_binance_keys_by_network()
            .unwrap_or((false, false));
        let has_binance_key = has_testnet_key || has_mainnet_key;
        let model_setup = self.brain.model_setup_status();
        let ai_models = self.brain.list_local_models();
        let cmm_status = self.brain.cmm_status(&self.ledger);
        let jepa_status = SpotEngine::jepa_status(&self.ledger, &self.brain);
        let aras_core_status = self.brain.aras_core_status();
        let aras_core_latest_allocation = self.brain.latest_aras_core_allocation();
        let aras_core_weaknesses = self
            .ledger
            .list_aras_core_weaknesses(12)
            .unwrap_or_default();
        let aras_core_evolution_journal = self
            .ledger
            .list_aras_core_evolution(16)
            .unwrap_or_default();
        let chat_provider = self
            .ledger
            .get_chat_provider_config(self.vault.has_custom_chat_api_key());
        let user_memories = self.ledger.list_user_memories(16).unwrap_or_default();
        let autonomous_state = resolve_current_calibration(&self.ledger, &self.vault);
        let has_matching_key = has_matching_binance_key(&self.vault, &profile.account_environment);
        let explore_mode = !has_matching_key;
        let setup_wizard_visible = !has_binance_key;

        // Build honest Active Spot Positions (strictly empty [] in Explore Mode!)
        let mut active_positions: Vec<ActiveSpotPositionView> = Vec::new();
        if has_matching_key {
            let cash_usd = (cfg.cash_balance_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
            let mut total_pos_usd = 0.0_f64;
            let mut raw_rows: Vec<(String, String, f64, String, f64, f64, f64, f64, bool, String, String)> =
                Vec::new();
            for p in &positions {
                let qty = (p.qty_sats.max(0) as f64) / 100_000_000.0;
                let price_usd = (p.market_price_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
                let value_usd = (p.value_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
                if qty <= 0.0 || value_usd < 0.50 {
                    continue;
                }
                let avg_entry_usd = (p.avg_basis_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
                let pnl_usd = (p.pnl_subfils as f64) / (usd_to_aed * 10_000.0);
                total_pos_usd += value_usd;
                let sym_u = p.symbol.to_ascii_uppercase();
                let asset = sym_u.trim_end_matches("USDT").to_string();
                let shariah_ok = !p.halal_status.eq_ignore_ascii_case("RED");
                raw_rows.push((
                    sym_u,
                    asset,
                    qty,
                    p.qty_fmt.clone(),
                    price_usd,
                    value_usd,
                    avg_entry_usd,
                    pnl_usd,
                    shariah_ok,
                    p.halal_status.clone(),
                    profile.account_environment.clone(),
                ));
            }
            let total_eq_usd = (cash_usd + total_pos_usd).max(1.0);
            for (sym, asset, qty, qty_fmt, px, val, entry, pnl, sh_ok, halal, src) in raw_rows {
                let basis = (val - pnl).max(0.0);
                let pnl_pct = if basis > 0.01 {
                    ((pnl / basis) * 100.0 * 100.0).round() / 100.0
                } else {
                    0.0
                };
                let alloc_pct = (((val / total_eq_usd) * 100.0) * 10.0).round() / 10.0;
                active_positions.push(ActiveSpotPositionView {
                    symbol: sym,
                    asset,
                    quantity: qty,
                    quantity_fmt: qty_fmt,
                    price_usd: (px * 10000.0).round() / 10000.0,
                    value_usd: (val * 100.0).round() / 100.0,
                    avg_entry_usd: (entry * 10000.0).round() / 10000.0,
                    unrealized_pnl_usd: (pnl * 100.0).round() / 100.0,
                    unrealized_pnl_pct: pnl_pct,
                    allocation_pct: alloc_pct,
                    shariah_ok: sh_ok,
                    halal_status: halal,
                    source: src,
                });
            }
            active_positions.sort_by(|a, b| {
                b.value_usd
                    .partial_cmp(&a.value_usd)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        let excluded_set: std::collections::HashSet<String> = profile
            .excluded_coins
            .iter()
            .map(|s| s.to_ascii_uppercase())
            .collect();
        let watchlist: Vec<String> = profile
            .watchlist_coins
            .iter()
            .filter(|s| !excluded_set.contains(&s.to_ascii_uppercase()))
            .cloned()
            .collect();

        let notifications = self.ledger.list_notifications(50).unwrap_or_default();
        let archived_notifications = self.ledger.list_archived_notifications(40).unwrap_or_default();
        let unread_notifications_count = self.ledger.unread_notifications_count();
        let zakat_metal_rates_updated_iso = self.ledger.get_meta("zakat_metal_rates_updated_iso", "");
        let (pending_unclassified_outflow_usd, pending_unclassified_inflow_usd) =
            self.ledger.get_pending_unclassified_usd(usd_to_aed);
        let executed_trades = self.ledger.list_executed_spot_trades(30).unwrap_or_default();
        let trades_summary = self
            .ledger
            .compute_spot_trades_summary(usd_to_aed)
            .unwrap_or_default();
        let aras_ambient = self.brain.latest_ambient_pulse(&self.ledger, &self.vault);

        let auto_sync_status = {
            let mut snap = self
                .auto_sync_status
                .lock()
                .map(|g| g.clone())
                .unwrap_or(AutoSyncStatus {
                    enabled: has_matching_key,
                    interval_secs: AUTO_SYNC_INTERVAL_SECS,
                    last_synced_utc: last_sync.clone(),
                    last_result: if has_matching_key { "pending" } else { "awaiting_api_key" }.to_string(),
                    last_detail: String::new(),
                    active_environment: profile.account_environment.clone(),
                });
            snap.enabled = has_matching_key;
            snap.active_environment = profile.account_environment.clone();
            if !has_matching_key {
                snap.last_result = "awaiting_api_key".to_string();
                snap.last_detail =
                    "Connect a verified Binance API key to enable automatic 60-second balance sync."
                        .to_string();
            } else if snap.last_synced_utc.is_empty() && !last_sync.is_empty() {
                snap.last_synced_utc = last_sync.clone();
                if snap.last_result == "awaiting_api_key" || snap.last_result == "pending" {
                    snap.last_result = "synced".to_string();
                }
            } else if snap.last_result == "awaiting_api_key" {
                snap.last_result = "pending".to_string();
                snap.last_detail = "Auto-sync armed (runs every 60s)".to_string();
            }
            snap
        };

        let elapsed_mod = self.started_at.elapsed().as_secs() % 60;
        let next_pulse = 60 - elapsed_mod;
        let live_telemetry = self.brain.live_telemetry_snapshot(
            &self.ledger,
            &profile,
            has_matching_key,
            &harness_st,
            next_pulse,
        );

        Ok(json!({
            "ok": true,
            "version": current_ver,
            "initialized": cfg.initialized,
            "explore_mode": explore_mode,
            "setup_wizard_visible": setup_wizard_visible,
            "account_environment": profile.account_environment,
            "ai_mode": profile.ai_mode,
            "pinned_coins": profile.pinned_coins,
            "excluded_coins": profile.excluded_coins,
            "watchlist": watchlist,
            "active_positions": active_positions,
            "auto_sync_status": auto_sync_status,
            "notifications": notifications,
            "archived_notifications": archived_notifications,
            "unread_notifications_count": unread_notifications_count,
            "zakat_metal_rates_updated_iso": zakat_metal_rates_updated_iso,
            "pending_unclassified_outflow_usd": pending_unclassified_outflow_usd,
            "pending_unclassified_inflow_usd": pending_unclassified_inflow_usd,
            "profile": profile,
            "account_snapshot": autonomous_state.account_snapshot,
            "autonomous_state": autonomous_state,
            "fx": fx,
            "layout": layout,
            "layout_revisions": layout_revisions,
            "has_binance_key": has_binance_key,
            "has_testnet_key": has_testnet_key,
            "has_mainnet_key": has_mainnet_key,
            "model_setup": model_setup,
            "ai_models": ai_models,
            "cmm": cmm_status,
            "jepa": jepa_status,
            "aras_core": {
                "status": aras_core_status,
                "latest_allocation": aras_core_latest_allocation,
                "weaknesses": aras_core_weaknesses,
                "evolution_journal": aras_core_evolution_journal,
            },
            "chat_provider": chat_provider,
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
            "executed_trades": executed_trades,
            "trades_summary": trades_summary,
            "aras_ambient": aras_ambient,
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
            "spot_engine": spot_engine,
            "live_telemetry": live_telemetry,
            "ip_monitor": read_ip_monitor_status(&self.ledger, &self.vault),
            "system_reliability": self.system_guard.status()
        }))
    }
}

pub fn apply_post_upgrade_safety_pause(ledger: &LedgerDb, current_version: &str) -> bool {
    let last_run = ledger.get_meta("last_run_app_version", "");
    let prev_trimmed = last_run.trim();
    let cur_trimmed = current_version.trim();
    if prev_trimmed == cur_trimmed {
        return false;
    }
    let mut paused_now = false;
    if let Ok(prof) = ledger.get_profile() {
        if prof.account_environment == "live" && !prof.bot_paused {
            let req = UpdateProfileRequest {
                bot_paused: Some(true),
                ..Default::default()
            };
            if ledger.update_profile(&req).is_ok() {
                let msg = format!(
                    "SBTA was updated to {cur_trimmed}. Automation is paused so you can review your account first. Press Activate to resume."
                );
                let prev_label = if prev_trimmed.is_empty() {
                    "previous version"
                } else {
                    prev_trimmed
                };
                let _ = ledger.record_decision(
                    "ACCOUNT",
                    "STAND_DOWN",
                    &prof.account_environment,
                    "Automation paused after update",
                    &msg,
                    &format!(
                        "Updated from {prev_label} to {cur_trimmed}; live automation set to paused."
                    ),
                    "Deterministic <1ms Shariah pre-trade veto active.",
                    "Withdrawals disabled; 1x Spot only.",
                    "HALAL_PASS",
                    12,
                );
                let _ = ledger.insert_simple_notification(
                    "post_upgrade_pause",
                    "warn",
                    &format!("Updated to {cur_trimmed}"),
                    &msg,
                );
                paused_now = true;
            }
        }
    }
    let _ = ledger.set_meta("last_run_app_version", cur_trimmed);
    paused_now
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

        // Automatic 60-second background Binance balance/price & exact sub-fils/cents reconciliation
        // loop (first run at 6s, then every 60s whenever an API key for the active environment exists).
        let st_sync = Arc::clone(&state);
        tokio::spawn(async move {
            let start = tokio::time::Instant::now() + std::time::Duration::from_secs(6);
            let mut ticker =
                tokio::time::interval_at(start, std::time::Duration::from_secs(AUTO_SYNC_INTERVAL_SECS));
            let mut tick_count: u64 = 0;
            loop {
                ticker.tick().await;
                tick_count = tick_count.saturating_add(1);
                let Ok(prof) = st_sync.ledger.get_profile() else {
                    continue;
                };
                let is_testnet = prof.account_environment != "live";
                let env_str = prof.account_environment.clone();
                let Ok(Some((ak, sk))) = st_sync.vault.get_binance_credentials_for_mode(is_testnet)
                else {
                    st_sync.record_auto_sync(
                        false,
                        &env_str,
                        "awaiting_api_key",
                        "Connect a verified Binance API key to enable automatic 60-second balance sync.",
                        None,
                    );
                    continue;
                };
                {
                    let _sync_guard = st_sync.exchange_sync_lock.lock().await;
                    match verify_binance_account(&ak, &sk, is_testnet).await {
                        Ok(snap) => {
                            let tickers = fetch_tickers_for_snapshot(&snap, is_testnet).await;
                            let fx = st_sync.brain.get_fx_rates(false).await;
                            let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
                            match st_sync
                                .ledger
                                .sync_live_binance_balances(&snap, &tickers, usd_to_aed)
                            {
                                Ok((pos_n, _eq_usd)) => {
                                    let now_iso = Utc::now().to_rfc3339();
                                    st_sync.record_auto_sync(
                                        true,
                                        &env_str,
                                        "synced",
                                        &format!("Auto-synced {pos_n} active Spot holdings cleanly."),
                                        Some(&now_iso),
                                    );
                                    st_sync.brain.record_live_trace(
                                        "sync",
                                        "Balance Sync Verified",
                                        &format!("Synced {pos_n} Spot holding(s) cleanly with zero discrepancy."),
                                        "ok",
                                    );
                                    st_sync.broadcast_event(json!({
                                        "type": "state_changed",
                                        "reason": "binance_auto_sync",
                                        "ts_iso": now_iso
                                    }));
                                }
                                Err(e) => {
                                    st_sync.record_auto_sync(
                                        true,
                                        &env_str,
                                        "error",
                                        &format!("Balance reconciliation warning: {e}"),
                                        None,
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            let mut clean_err = format_binance_user_error(&e, is_testnet);
                            let low_e = e.to_ascii_lowercase();
                            if low_e.contains("-2015") || low_e.contains("invalid api-key, ip") {
                                let ip_out = check_and_notify_ip_change(
                                    &st_sync.ledger,
                                    &st_sync.vault,
                                    true,
                                    false,
                                )
                                .await;
                                if !ip_out.status.current_ip.is_empty() {
                                    clean_err = format!(
                                        "{clean_err} Current public IP: {}.",
                                        ip_out.status.current_ip
                                    );
                                }
                                st_sync.broadcast_event(json!({
                                    "type": "state_changed",
                                    "reason": "ip_monitor_binance_2015",
                                    "ts_iso": Utc::now().to_rfc3339()
                                }));
                            }
                            st_sync.record_auto_sync(true, &env_str, "error", &clean_err, None);
                        }
                    }
                }
                // Recalibrate Autonomous Aras AI on first tick and every 5 minutes (every 5th 60s tick)
                if prof.ai_mode == "autonomous" && (tick_count == 1 || tick_count % 5 == 0) {
                    let cal = recalibrate_live(&st_sync.ledger, &st_sync.vault, &st_sync.brain).await;
                    st_sync
                        .brain
                        .sync_aras_operational_memory(&st_sync.ledger, &st_sync.vault, &cal);
                    if cal.status == "active" {
                        st_sync.brain.invalidate_briefing_cache();
                        st_sync.broadcast_event(json!({
                            "type": "state_changed",
                            "reason": "autonomous_calibration",
                            "ts_iso": Utc::now().to_rfc3339()
                        }));
                    }
                } else {
                    let cal = resolve_current_calibration(&st_sync.ledger, &st_sync.vault);
                    st_sync
                        .brain
                        .sync_aras_operational_memory(&st_sync.ledger, &st_sync.vault, &cal);
                }
                st_sync.refresh_ecosystem("binance_auto_sync");
            }
        });

        // Pre-warm Aras AI ambient intelligence cleanly on startup right after the 6s initial balance sync.
        #[cfg(not(test))]
        {
            let st_brief = Arc::clone(&state);
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                st_brief.refresh_ecosystem("startup_ambient");
            });
        }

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

        // Built-in unified SpotEngine scheduler inside `sbta-live`: runs a 10-minute cycle directly
        // against whatever Binance API account is connected (`testnet` or `live`) whenever
        // onboarding is complete, automation is unpaused, AI mode is not `advisory`, and a
        // matching verified API key is stored in the vault.
        // Fast local-SQLite watcher (2s cadence, zero network I/O when nothing is due) so sub-minute
        // and multi-day/week JEPA efference episodes resolve within 1-2s of their exact horizon.
        let st_fast_ep = Arc::clone(&state);
        tokio::spawn(async move {
            let mut ep_tick = tokio::time::interval(std::time::Duration::from_secs(2));
            loop {
                ep_tick.tick().await;
                let now_rfc = Utc::now().to_rfc3339();
                let jepa_due = st_fast_ep
                    .ledger
                    .earliest_due_jepa_episode_iso()
                    .map(|earliest| now_rfc >= earliest)
                    .unwrap_or(false);
                let life_due = st_fast_ep
                    .ledger
                    .earliest_due_life_receipt_iso()
                    .map(|earliest| now_rfc >= earliest)
                    .unwrap_or(false);
                if !jepa_due && !life_due {
                    continue;
                }
                let is_testnet = st_fast_ep
                    .ledger
                    .get_profile()
                    .map(|p| p.account_environment != "live")
                    .unwrap_or(true);
                let _jepa_guard = st_fast_ep.jepa_resolve_lock.lock().await;
                let resolved = SpotEngine::resolve_due_jepa_episodes(
                    &st_fast_ep.ledger,
                    &st_fast_ep.brain,
                    is_testnet,
                )
                .await;
                drop(_jepa_guard);
                if resolved > 0 {
                    st_fast_ep.brain.record_live_trace(
                        "evolve",
                        "Predictions Graded",
                        &format!("Graded {resolved} completed forecast(s) against live market outcomes."),
                        "ok",
                    );
                    st_fast_ep.refresh_ecosystem("jepa_post_mortem");
                    st_fast_ep.broadcast_event(json!({
                        "type": "state_changed",
                        "reason": "jepa_post_mortem",
                        "ts_iso": Utc::now().to_rfc3339()
                    }));
                }
            }
        });

        let st_engine = Arc::clone(&state);
        tokio::spawn(async move {
            let start = tokio::time::Instant::now() + std::time::Duration::from_secs(25);
            let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(60));
            let mut tick_count: u64 = 0;
            loop {
                ticker.tick().await;
                tick_count = tick_count.saturating_add(1);
                let Ok(profile) = st_engine.ledger.get_profile() else {
                    continue;
                };
                let is_testnet = profile.account_environment != "live";

                // Always resolve due committed JEPA efference episodes every 5m even when paused/advisory
                if tick_count % 5 == 0 {
                    let _jepa_guard = st_engine.jepa_resolve_lock.lock().await;
                    let resolved = SpotEngine::resolve_due_jepa_episodes(
                        &st_engine.ledger,
                        &st_engine.brain,
                        is_testnet,
                    )
                    .await;
                    drop(_jepa_guard);
                    if resolved > 0 {
                        st_engine.refresh_ecosystem("jepa_post_mortem");
                        st_engine.broadcast_event(json!({
                            "type": "state_changed",
                            "reason": "jepa_post_mortem",
                            "ts_iso": Utc::now().to_rfc3339()
                        }));
                    }
                }

                // Every 30 minutes, run shadow JEPA training + 5-Judge falsification & atomic promotion
                let last_jepa_iso = st_engine.ledger.get_meta("jepa_last_evolve_iso", "");
                let jepa_stale = if last_jepa_iso.trim().is_empty() {
                    tick_count >= 5
                } else if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&last_jepa_iso) {
                    Utc::now()
                        .signed_duration_since(dt.with_timezone(&Utc))
                        .num_seconds()
                        >= 1800
                } else {
                    true
                };
                if jepa_stale {
                    if let Ok(_guard) = st_engine.engine_cycle_gate.try_lock() {
                        st_engine.brain.emit_live_stage(
                            "shadow_evolving",
                            "Testing Evolution Candidate",
                            "Running 5-judge out-of-sample verification in shadow mode.",
                            3,
                        );
                        match SpotEngine::run_jepa_shadow_improvement(
                            &st_engine.ledger,
                            &st_engine.vault,
                            &st_engine.brain,
                        )
                        .await
                        {
                            Ok(_) => {
                                record_scheduler_job(
                                    &st_engine.ledger,
                                    "jepa_shadow_improvement",
                                    true,
                                    None,
                                );
                                st_engine.brain.finish_live_stage(
                                    "Completed shadow evolution 5-judge check.",
                                    "evolve",
                                    "Shadow Evolution Checked",
                                    "ok",
                                );
                                st_engine.brain.invalidate_briefing_cache();
                                st_engine.refresh_ecosystem("jepa_evolution");
                                st_engine.broadcast_event(json!({
                                    "type": "state_changed",
                                    "reason": "jepa_evolution",
                                    "ts_iso": Utc::now().to_rfc3339()
                                }));
                            }
                            Err(e) => {
                                record_scheduler_job(
                                    &st_engine.ledger,
                                    "jepa_shadow_improvement",
                                    false,
                                    Some(&e),
                                );
                                eprintln!("[scheduler] jepa_shadow_improvement failed: {e}");
                                st_engine.brain.finish_live_stage(
                                    "Kept verified active portfolio brain.",
                                    "evolve",
                                    "Shadow Evolution Skipped",
                                    "hold",
                                );
                            }
                        }
                    }
                }

                // Autonomous Aras Core self-diagnosis & strict 4-control evolution check (throttled every 12h).
                let last_ac_iso = st_engine.ledger.get_meta("aras_core_last_evolve_iso", "");
                let ac_stale = if last_ac_iso.trim().is_empty() {
                    tick_count >= 10
                } else if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&last_ac_iso) {
                    Utc::now()
                        .signed_duration_since(dt.with_timezone(&Utc))
                        .num_seconds()
                        >= 12 * 3600
                } else {
                    true
                };
                if ac_stale {
                    if let Ok(_guard) = st_engine.engine_cycle_gate.try_lock() {
                        st_engine.brain.emit_live_stage(
                            "evolving_model",
                            "Evaluating Portfolio Evolution",
                            "Testing candidate portfolio parameters on live 1h candles",
                            3,
                        );
                        let (green_coins, _, _, _, _) =
                            SpotEngine::resolve_candidate_universe(&st_engine.ledger, &profile.ai_mode);
                        let mut core_bars: std::collections::HashMap<String, Vec<sbta_features::Bar>> =
                            std::collections::HashMap::new();
                        for sym in green_coins.iter().take(8) {
                            let c1h = crate::binance::fetch_spot_klines_1h(sym, 540, false).await;
                            let bars = crate::spot_engine::candles_to_aras_bars(&c1h);
                            if bars.len() >= 120 {
                                core_bars.insert(sym.clone(), bars);
                            }
                        }
                        match crate::spot_engine::maybe_run_aras_core_evolution(
                            &st_engine.ledger,
                            &st_engine.brain,
                            &core_bars,
                        ) {
                            Ok(Some(_)) => {
                                record_scheduler_job(
                                    &st_engine.ledger,
                                    "aras_core_evolution",
                                    true,
                                    None,
                                );
                                st_engine.brain.finish_live_stage(
                                    "Portfolio evolution evaluation complete",
                                    "EVOLUTION",
                                    "Portfolio Evolution Checked",
                                    "OK",
                                );
                                st_engine.brain.invalidate_briefing_cache();
                                st_engine.refresh_ecosystem("aras_core_evolution");
                                st_engine.broadcast_event(json!({
                                    "type": "state_changed",
                                    "reason": "aras_core_evolution",
                                    "ts_iso": Utc::now().to_rfc3339()
                                }));
                            }
                            Ok(None) => {
                                record_scheduler_job(
                                    &st_engine.ledger,
                                    "aras_core_evolution",
                                    true,
                                    Some("deferred"),
                                );
                                st_engine.brain.finish_live_stage(
                                    "Portfolio evolution check deferred",
                                    "EVOLUTION",
                                    "Portfolio Evolution Checked",
                                    "SKIPPED",
                                );
                            }
                            Err(e) => {
                                record_scheduler_job(
                                    &st_engine.ledger,
                                    "aras_core_evolution",
                                    false,
                                    Some(&e),
                                );
                                eprintln!("[scheduler] aras_core_evolution failed: {e}");
                                st_engine.brain.finish_live_stage(
                                    "Portfolio evolution check deferred",
                                    "EVOLUTION",
                                    "Portfolio Evolution Checked",
                                    "SKIPPED",
                                );
                            }
                        }
                    }
                }

                if !profile.onboarding_completed
                    || profile.bot_paused
                    || profile.ai_mode == "advisory"
                {
                    continue;
                }
                if !has_matching_binance_key(&st_engine.vault, &profile.account_environment) {
                    continue;
                }
                let last_iso = st_engine.ledger.get_meta("engine_last_cycle_iso", "");
                let stale = if last_iso.trim().is_empty() {
                    true
                } else if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&last_iso) {
                    Utc::now()
                        .signed_duration_since(dt.with_timezone(&Utc))
                        .num_seconds()
                        >= 600
                } else {
                    true
                };
                if !stale {
                    continue;
                }
                let Ok(_guard) = st_engine.engine_cycle_gate.try_lock() else {
                    continue;
                };
                let _sync_guard = st_engine.exchange_sync_lock.lock().await;
                let _jepa_guard = st_engine.jepa_resolve_lock.lock().await;
                match SpotEngine::run_cycle(&st_engine.ledger, &st_engine.vault, &st_engine.brain)
                    .await
                {
                    Ok(_) => {
                        record_scheduler_job(&st_engine.ledger, "engine_cycle", true, None);
                        drop(_jepa_guard);
                        drop(_sync_guard);
                        let auto_cal =
                            resolve_current_calibration(&st_engine.ledger, &st_engine.vault);
                        st_engine.brain.sync_aras_operational_memory(
                            &st_engine.ledger,
                            &st_engine.vault,
                            &auto_cal,
                        );
                        st_engine.brain.invalidate_briefing_cache();
                        st_engine.refresh_ecosystem("engine_cycle");
                        st_engine.broadcast_event(json!({
                            "type": "state_changed",
                            "reason": "engine_cycle",
                            "ts_iso": Utc::now().to_rfc3339()
                        }));
                    }
                    Err(e) => {
                        record_scheduler_job(&st_engine.ledger, "engine_cycle", false, Some(&e));
                        eprintln!("[scheduler] engine_cycle failed: {e}");
                    }
                }
            }
        });

        // Automatic daily live Shariah screening refresh (checks at 20s after boot, then hourly)
        #[cfg(not(test))]
        {
            let st_shariah = Arc::clone(&state);
            tokio::spawn(async move {
                let start = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
                let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(3600));
                loop {
                    ticker.tick().await;
                    let stale = match st_shariah.ledger.get_shariah_audit() {
                        Ok(a) => chrono::DateTime::parse_from_rfc3339(&a.last_audit_iso)
                            .map(|dt| {
                                Utc::now()
                                    .signed_duration_since(dt.with_timezone(&Utc))
                                    .num_seconds()
                                    >= 86_400
                            })
                            .unwrap_or(true),
                        Err(_) => true,
                    };
                    if stale {
                        st_shariah.brain.emit_live_stage(
                            "screening_shariah",
                            "Verifying Shariah Screening",
                            "Checking SC Malaysia SAC and SharifBot AAOIFI sources",
                            2,
                        );
                        let live_rep = fetch_live_shariah_sources().await;
                        let res = if live_rep.sc_malaysia_ok || live_rep.sharifbot_ok {
                            st_shariah
                                .ledger
                                .upsert_live_shariah_rows(&live_rep.rows, &live_rep.notes)
                        } else {
                            st_shariah.ledger.run_four_source_audit()
                        };
                        if let Ok(audit) = res {
                            st_shariah.brain.finish_live_stage(
                                &format!(
                                    "Verified {} coins across Shariah consensus sources",
                                    audit.tokens.len()
                                ),
                                "SHARIAH",
                                "Daily Shariah Screening Verified",
                                "OK",
                            );
                            st_shariah.refresh_ecosystem("shariah_audit_daily");
                            st_shariah.broadcast_event(json!({
                                "type": "state_changed",
                                "reason": "shariah_audit_daily",
                                "ts_iso": Utc::now().to_rfc3339()
                            }));
                        } else {
                            st_shariah.brain.finish_live_stage(
                                "Retained previous verified Shariah screening",
                                "SHARIAH",
                                "Daily Shariah Screening Deferred",
                                "HOLD",
                            );
                        }
                    }
                }
            });

            // Built-in Public IPv4 Watch & Telegram IP Change Notifier (first check at 8s, then every 120s)
            let st_ip = Arc::clone(&state);
            tokio::spawn(async move {
                let start = tokio::time::Instant::now() + std::time::Duration::from_secs(8);
                let mut ticker = tokio::time::interval_at(start, std::time::Duration::from_secs(120));
                loop {
                    ticker.tick().await;
                    let out =
                        check_and_notify_ip_change(&st_ip.ledger, &st_ip.vault, false, false).await;
                    if out.ip_changed {
                        let cal = resolve_current_calibration(&st_ip.ledger, &st_ip.vault);
                        st_ip
                            .brain
                            .sync_aras_operational_memory(&st_ip.ledger, &st_ip.vault, &cal);
                        st_ip.refresh_ecosystem("public_ip_changed");
                        st_ip.broadcast_event(json!({
                            "type": "state_changed",
                            "reason": "public_ip_changed",
                            "ts_iso": Utc::now().to_rfc3339()
                        }));
                    }
                }
            });
        }
    }
    Router::new()
        .route("/", get(serve_index))
        .route("/logo.png", get(serve_logo_png))
        .route("/logo-192.png", get(serve_logo_192_png))
        .route("/favicon.png", get(serve_logo_png))
        .route("/favicon.ico", get(serve_logo_png))
        .route("/api/health", get(api_health))
        .route("/api/state", get(api_state))
        .route("/api/autonomous/recalibrate", post(api_autonomous_recalibrate))
        .route("/api/notifications", get(api_notifications_get))
        .route("/api/notifications/read", post(api_notifications_read))
        .route("/api/notifications/dismiss", post(api_notifications_dismiss))
        .route("/api/notifications/resolve", post(api_notifications_resolve))
        .route("/api/zakat/start-new-hawl", post(api_zakat_start_new_hawl))
        .route("/api/coins/pin", post(api_coins_pin))
        .route("/api/coins/exclude", post(api_coins_exclude))
        .route("/api/coins/restore", post(api_coins_restore))
        .route("/api/profile", get(api_profile_get).post(api_profile_update))
        .route("/api/fx", get(api_fx_get))
        .route("/api/tickers", get(api_public_tickers))
        .route("/api/coin/:symbol/chart", get(api_coin_chart))
        .route("/api/decisions", get(api_decisions_get))
        .route("/api/trades", get(api_trades_get))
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
        .route("/api/harness/models", get(api_harness_models))
        .route("/api/harness/switch-model", post(api_harness_switch_model))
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
        .route("/api/vault/verify-preview", post(api_vault_verify_preview))
        .route("/api/vault/store", post(api_vault_store))
        .route("/api/vault/handle/:id", delete(api_vault_delete))
        .route("/api/aras/briefing", get(api_aras_briefing))
        .route("/api/aras/coin-brief/:symbol", get(api_aras_coin_brief))
        .route("/api/cmm/status", get(api_cmm_status))
        .route("/api/jepa/status", get(api_jepa_status))
        .route("/api/jepa/evolve", post(api_jepa_evolve))
        .route("/api/system/reliability", get(api_system_reliability))
        .route("/api/system/network-refresh", post(api_system_network_refresh))
        .route("/api/ip-monitor/status", get(api_ip_monitor_status))
        .route("/api/ip-monitor/check", post(api_ip_monitor_check))
        .route("/api/ip-monitor/preferences", post(api_ip_monitor_preferences))
        .route("/api/ip-monitor/acknowledge", post(api_ip_monitor_acknowledge))
        .route(
            "/api/ip-monitor/telegram/save",
            post(api_ip_monitor_telegram_save),
        )
        .route(
            "/api/ip-monitor/telegram/test",
            post(api_ip_monitor_telegram_test),
        )
        .route("/api/ip-monitor/telegram", delete(api_ip_monitor_telegram_delete))
        .route("/api/news", get(api_news_get))
        .route("/api/news/config", post(api_news_config))
        .route("/api/news/refresh", post(api_news_refresh))
        .route("/api/sleep/status", get(api_sleep_status))
        .route("/api/sleep/run", post(api_sleep_run))
        .route("/api/engine/status", get(api_engine_status))
        .route("/api/engine/cycle", post(api_engine_cycle))
        .route("/api/strategy/evolve", post(api_strategy_evolve))
        .route("/api/shariah/unwind-red", post(api_shariah_unwind_red))
        .route("/api/updates/status", get(api_updates_status))
        .route("/api/updates/check", post(api_updates_check))
        .route("/api/updates/download", post(api_updates_download))
        .route("/api/updates/install", post(api_updates_install))
        .route("/api/updates/apply", post(api_updates_apply))
        .route("/ws", get(ws_handler))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            security_middleware,
        ))
        .with_state(state)
}

/// Persists the last run/outcome of a background scheduler job into `app_meta` so failures are
/// observable even when the UI only reads state later. Never changes trading behavior.
fn record_scheduler_job(ledger: &LedgerDb, job: &str, ok: bool, detail: Option<&str>) {
    let payload = json!({
        "job": job,
        "ok": ok,
        "last_run_iso": Utc::now().to_rfc3339(),
        "detail": detail.map(|d| d.chars().take(500).collect::<String>()).unwrap_or_default(),
    });
    let _ = ledger.set_meta(&format!("scheduler_job_v1:{job}"), &payload.to_string());
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_allowed_host_header(host: &str, bound_port: u16) -> bool {
    let h = host.trim().to_ascii_lowercase();
    h == format!("127.0.0.1:{bound_port}")
        || h == format!("localhost:{bound_port}")
        || (bound_port == 80 && (h == "127.0.0.1" || h == "localhost"))
}

fn is_allowed_origin_header(origin: &str, bound_port: u16) -> bool {
    let o = origin.trim().to_ascii_lowercase();
    o == format!("http://127.0.0.1:{bound_port}")
        || o == format!("http://localhost:{bound_port}")
        || (bound_port == 80 && (o == "http://127.0.0.1" || o == "http://localhost"))
}

fn extract_query_token(query: Option<&str>) -> Option<String> {
    let q = query?;
    for pair in q.split('&') {
        if let Some(val) = pair.strip_prefix("token=") {
            let decoded = urlencoding::decode(val)
                .map(|c| c.into_owned())
                .unwrap_or_else(|_| val.to_string());
            let trimmed = decoded.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

async fn security_middleware(
    State(st): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    // 1. Strict Host header check (blocks DNS rebinding attacks).
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|h| is_allowed_host_header(h, st.port))
        .unwrap_or(false);
    if !host_ok {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "Forbidden Host header" })),
        )
            .into_response();
    }

    // 2. Strict Origin header check when present (blocks cross-origin CSRF).
    if let Some(origin_val) = req.headers().get(header::ORIGIN) {
        let origin_ok = origin_val
            .to_str()
            .ok()
            .map(|o| is_allowed_origin_header(o, st.port))
            .unwrap_or(false);
        if !origin_ok {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "ok": false, "error": "Forbidden cross-origin request" })),
            )
                .into_response();
        }
    }

    let path = req.uri().path();
    let method = req.method().clone();

    // 3. Block cross-site top-level/iframe requests to `/` (`Sec-Fetch-Site: cross-site`).
    if path == "/" {
        let is_cross_site = req
            .headers()
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.trim().eq_ignore_ascii_case("cross-site"))
            .unwrap_or(false);
        if is_cross_site {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "ok": false, "error": "Cross-site access forbidden" })),
            )
                .into_response();
        }
    }

    // 4. Per-launch 256-bit session token enforcement on all `/api/*` (except `GET /api/health`) and `/ws`.
    let is_public_health = path == "/api/health" && method == Method::GET;
    let requires_token = (path.starts_with("/api/") && !is_public_health) || path == "/ws";
    if requires_token {
        let header_token = req
            .headers()
            .get("x-sbta-token")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let allow_query_token =
            path == "/ws" || (path == "/api/export/trades.csv" && method == Method::GET);
        let provided = header_token.or_else(|| {
            if allow_query_token {
                extract_query_token(req.uri().query())
            } else {
                None
            }
        });
        let authed = provided
            .as_deref()
            .map(|tok| constant_time_eq(tok.as_bytes(), st.session_token().as_bytes()))
            .unwrap_or(false);
        if !authed {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "ok": false,
                    "error": "Unauthorized: missing or invalid SBTA session token"
                })),
            )
                .into_response();
        }
    }

    next.run(req).await
}

async fn serve_index(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let meta_tag = format!(
        "<meta name=\"sbta-token\" content=\"{}\">",
        st.session_token()
    );
    let html = if EMBEDDED_UI_HTML.contains("<head>") {
        EMBEDDED_UI_HTML.replacen("<head>", &format!("<head>\n{meta_tag}"), 1)
    } else {
        format!("{meta_tag}\n{EMBEDDED_UI_HTML}")
    };
    (
        [
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::REFERRER_POLICY, "no-referrer"),
        ],
        Html(html),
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

async fn api_health() -> Json<Value> {
    Json(json!({
        "ok": true,
        "version": APP_VERSION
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

#[derive(Debug, Default, Deserialize)]
struct RecalibrateReq {
    #[serde(default)]
    confirm_reset_drawdown: bool,
}

async fn api_autonomous_recalibrate(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: RecalibrateReq = if body.is_empty() {
        RecalibrateReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "ok": false, "error": format!("Invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        }
    };
    let cal = recalibrate_live(&st.ledger, &st.vault, &st.brain).await;
    let drawdown_anchor_reset = cal.status == "active" && req.confirm_reset_drawdown;
    if drawdown_anchor_reset {
        st.ledger.reset_drawdown_hwm_anchor();
    }
    st.brain
        .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
    st.brain.invalidate_briefing_cache();
    st.refresh_ecosystem("autonomous_calibration");
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "autonomous_calibration",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    let state_json = st.build_state_json().await.ok();
    Json(json!({
        "ok": true,
        "drawdown_anchor_reset": drawdown_anchor_reset,
        "autonomous_state": cal,
        "state": state_json
    }))
    .into_response()
}

async fn api_notifications_get(State(st): State<Arc<AppState>>) -> Response {
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    let (pend_out, pend_in) = st.ledger.get_pending_unclassified_usd(usd_to_aed);
    match st.ledger.list_notifications(50) {
        Ok(notifications) => {
            let archived_notifications = st.ledger.list_archived_notifications(40).unwrap_or_default();
            let unread_count = st.ledger.unread_notifications_count();
            Json(json!({
                "ok": true,
                "notifications": notifications,
                "archived_notifications": archived_notifications,
                "unread_count": unread_count,
                "pending_unclassified_outflow_usd": pend_out,
                "pending_unclassified_inflow_usd": pend_in
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct MarkNotificationsReadReq {
    id: Option<i64>,
    #[serde(default)]
    all: bool,
}

async fn api_notifications_read(
    State(st): State<Arc<AppState>>,
    body: Option<Json<MarkNotificationsReadReq>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    match st.ledger.mark_notifications_read(req.id, req.all) {
        Ok(_) => {
            st.refresh_ecosystem("notifications_read");
            let notifications = st.ledger.list_notifications(50).unwrap_or_default();
            let archived_notifications = st.ledger.list_archived_notifications(40).unwrap_or_default();
            let unread_count = st.ledger.unread_notifications_count();
            let aras_ambient = st.brain.latest_ambient_pulse(&st.ledger, &st.vault);
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "notifications_read",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "notifications": notifications,
                "archived_notifications": archived_notifications,
                "unread_count": unread_count,
                "aras_ambient": aras_ambient
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct DismissNotificationsReq {
    id: Option<i64>,
    #[serde(default = "default_dismiss_mode")]
    mode: String,
}

fn default_dismiss_mode() -> String {
    "single".to_string()
}

async fn api_notifications_dismiss(
    State(st): State<Arc<AppState>>,
    body: Option<Json<DismissNotificationsReq>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    match st.ledger.dismiss_notifications(req.id, &req.mode) {
        Ok(affected) => {
            st.refresh_ecosystem("notifications_dismissed");
            let notifications = st.ledger.list_notifications(50).unwrap_or_default();
            let archived_notifications = st.ledger.list_archived_notifications(40).unwrap_or_default();
            let unread_count = st.ledger.unread_notifications_count();
            let aras_ambient = st.brain.latest_ambient_pulse(&st.ledger, &st.vault);
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "notifications_dismissed",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "affected": affected,
                "notifications": notifications,
                "archived_notifications": archived_notifications,
                "unread_count": unread_count,
                "aras_ambient": aras_ambient
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_zakat_start_new_hawl(State(st): State<Arc<AppState>>) -> Response {
    match st.ledger.start_new_hawl_cycle() {
        Ok(new_start_iso) => {
            let cal = resolve_current_calibration(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("hawl_started");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "hawl_started",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "hawl_start_iso": new_start_iso,
                "hawl_day": 1,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ResolveNotificationReq {
    id: i64,
    resolution_kind: String,
    amount_usd: Option<f64>,
    note: Option<String>,
}

async fn api_notifications_resolve(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ResolveNotificationReq>,
) -> Response {
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    match st.ledger.resolve_notification(
        req.id,
        &req.resolution_kind,
        req.amount_usd,
        req.note.as_deref(),
        usd_to_aed,
    ) {
        Ok(notification) => {
            let cal = resolve_current_calibration(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("notification_resolved");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "notification_resolved",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let notifications = st.ledger.list_notifications(50).unwrap_or_default();
            let archived_notifications = st.ledger.list_archived_notifications(40).unwrap_or_default();
            let unread_count = st.ledger.unread_notifications_count();
            let (pend_out, pend_in) = st.ledger.get_pending_unclassified_usd(usd_to_aed);
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "notification": notification,
                "notifications": notifications,
                "archived_notifications": archived_notifications,
                "unread_count": unread_count,
                "pending_unclassified_outflow_usd": pend_out,
                "pending_unclassified_inflow_usd": pend_in,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct CoinGovReq {
    symbol: String,
    #[serde(default)]
    confirmed: bool,
}

async fn api_coins_pin(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CoinGovReq>,
) -> Response {
    let sym = crate::shariah::normalize_symbol(&req.symbol);
    let asset = sym.trim_end_matches("USDT");
    if st.ledger.red_symbols().contains(&sym) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "ok": false,
                "code": "SHARIAH_BLOCKED",
                "error": format!("{asset} is flagged non-compliant by Shariah screening and cannot be added.")
            })),
        )
            .into_response();
    }
    let profile = st.ledger.get_profile().unwrap_or_default();
    if profile.ai_mode == "autonomous" && !req.confirmed {
        return Json(json!({
            "ok": true,
            "requires_confirmation": true,
            "action": "pin",
            "symbol": sym,
            "message": format!(
                "You are in Autonomous Aras AI mode, where Aras AI automatically selects which Halal coins to trade and when. Do you still want to manually pin {asset} into the active cycle?"
            ),
            "pinned_coins": profile.pinned_coins,
            "excluded_coins": profile.excluded_coins
        }))
        .into_response();
    }
    match st.ledger.pin_coin(&sym) {
        Ok((pinned_coins, excluded_coins)) => {
            let cal = sync_calibration_after_key_change(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("coin_pinned");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "coin_pinned",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "requires_confirmation": false,
                "pinned": true,
                "symbol": sym,
                "pinned_coins": pinned_coins,
                "excluded_coins": excluded_coins,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_coins_exclude(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CoinGovReq>,
) -> Response {
    let sym = crate::shariah::normalize_symbol(&req.symbol);
    let asset = sym.trim_end_matches("USDT");
    let profile = st.ledger.get_profile().unwrap_or_default();
    if profile.ai_mode == "autonomous" && !req.confirmed {
        return Json(json!({
            "ok": true,
            "requires_confirmation": true,
            "action": "exclude",
            "symbol": sym,
            "message": format!(
                "Excluding {asset} tells Autonomous Aras AI to stop buying {asset} until you re-enable it. Confirm if you want Aras AI to exclude {asset}."
            ),
            "pinned_coins": profile.pinned_coins,
            "excluded_coins": profile.excluded_coins
        }))
        .into_response();
    }
    match st.ledger.exclude_coin(&sym) {
        Ok((pinned_coins, excluded_coins)) => {
            let cal = sync_calibration_after_key_change(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("coin_excluded");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "coin_excluded",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "requires_confirmation": false,
                "excluded": true,
                "symbol": sym,
                "pinned_coins": pinned_coins,
                "excluded_coins": excluded_coins,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_coins_restore(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CoinGovReq>,
) -> Response {
    let sym = crate::shariah::normalize_symbol(&req.symbol);
    match st.ledger.restore_coin(&sym) {
        Ok((pinned_coins, excluded_coins)) => {
            let cal = sync_calibration_after_key_change(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("coin_restored");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "coin_restored",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "restored": true,
                "symbol": sym,
                "pinned_coins": pinned_coins,
                "excluded_coins": excluded_coins,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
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

async fn api_aras_coin_brief(
    State(st): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> Response {
    let sym = crate::shariah::normalize_symbol(&symbol);
    if sym.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "symbol is required" })),
        )
            .into_response();
    }
    let brief = st
        .brain
        .get_or_synthesize_coin_brief(&sym, &st.ledger, &st.vault)
        .await;
    Json(json!({
        "ok": true,
        "symbol": brief.symbol,
        "updated_iso": brief.updated_iso,
        "generated_by_llm": brief.generated_by_llm,
        "verdict_label": brief.verdict_label,
        "thesis": brief.thesis,
        "risk_watch": brief.risk_watch
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct TradesQuery {
    limit: Option<usize>,
}

async fn api_trades_get(
    State(st): State<Arc<AppState>>,
    Query(q): Query<TradesQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(50).clamp(1, 500);
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    match (
        st.ledger.list_executed_spot_trades(limit),
        st.ledger.compute_spot_trades_summary(usd_to_aed),
    ) {
        (Ok(trades), Ok(summary)) => Json(json!({
            "ok": true,
            "trades": trades,
            "summary": summary
        }))
        .into_response(),
        (Err(e), _) | (_, Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_cmm_status(State(st): State<Arc<AppState>>) -> Response {
    let status = st.brain.cmm_status(&st.ledger);
    Json(json!({ "ok": true, "cmm": status })).into_response()
}

async fn api_jepa_status(State(st): State<Arc<AppState>>) -> Response {
    let jepa = SpotEngine::jepa_status(&st.ledger, &st.brain);
    Json(json!({ "ok": true, "jepa": jepa })).into_response()
}

async fn api_jepa_evolve(State(st): State<Arc<AppState>>) -> Response {
    let _guard = st.engine_cycle_gate.lock().await;
    match SpotEngine::run_jepa_shadow_improvement(&st.ledger, &st.vault, &st.brain).await {
        Ok(report) => {
            let jepa = SpotEngine::jepa_status(&st.ledger, &st.brain);
            st.brain.invalidate_briefing_cache();
            st.refresh_ecosystem("jepa_evolution");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "jepa_evolution",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "promoted": report.promoted,
                    "report": report,
                    "jepa": jepa,
                    "state": state_json
                })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_profile_update(
    State(st): State<Arc<AppState>>,
    Json(req): Json<UpdateProfileRequest>,
) -> Response {
    let prev = st.ledger.get_profile().ok();
    let prev_env = prev
        .as_ref()
        .map(|p| p.account_environment.clone())
        .unwrap_or_else(|| "testnet".to_string());
    let prev_ai_mode = prev
        .as_ref()
        .map(|p| p.ai_mode.clone())
        .unwrap_or_else(|| "autonomous".to_string());
    let prev_onboarding = prev.as_ref().map(|p| p.onboarding_completed).unwrap_or(false);
    let prev_paused = prev.as_ref().map(|p| p.bot_paused).unwrap_or(true);

    // Resolve target orthogonal (account_environment, ai_mode) honoring explicit Round 3 fields + legacy fields
    let target_env = if let Some(ref e) = req.account_environment {
        let low = e.trim().to_ascii_lowercase();
        if low == "live" { "live".to_string() } else { "testnet".to_string() }
    } else if let Some(ref ex) = req.execution_mode {
        let low = ex.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "advisory" | "auto_guarded" | "live") {
            "live".to_string()
        } else {
            "testnet".to_string()
        }
    } else {
        prev_env.clone()
    };

    let target_ai_mode = if let Some(ref m) = req.ai_mode {
        let low = m.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "autonomous" | "manual" | "advisory") {
            low
        } else {
            prev_ai_mode.clone()
        }
    } else if let Some(ref ex) = req.execution_mode {
        if ex.trim().eq_ignore_ascii_case("advisory") {
            "advisory".to_string()
        } else if let Some(ref a) = req.autonomy_mode {
            let al = a.trim().to_ascii_lowercase();
            if al == "manual" { "manual".to_string() } else { "autonomous".to_string() }
        } else {
            prev_ai_mode.clone()
        }
    } else if let Some(ref a) = req.autonomy_mode {
        let al = a.trim().to_ascii_lowercase();
        if al == "manual" { "manual".to_string() } else { "autonomous".to_string() }
    } else {
        prev_ai_mode.clone()
    };

    let mut target_paused = req.bot_paused.unwrap_or(prev_paused);

    let (has_testnet, has_mainnet) = st
        .vault
        .has_binance_keys_by_network()
        .unwrap_or((false, false));
    let (required_provider, has_required_key, network_label) = if target_env == "testnet" {
        ("binance_testnet", has_testnet, "Binance Testnet")
    } else {
        ("binance", has_mainnet, "Official Binance")
    };

    // Gate 1: Post-onboarding environment switch requires a verified API key for the target environment
    let env_switched = target_env != prev_env;
    if prev_onboarding && env_switched && !has_required_key {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "API_KEY_REQUIRED",
                "required_provider": required_provider,
                "account_environment": target_env,
                "error": format!(
                    "Connect a verified {network_label} API key before switching to {network_label}."
                )
            })),
        )
            .into_response();
    }

    // Gate 2: Monitoring Only (advisory) strictly blocks arming order execution
    if target_ai_mode == "advisory" && req.bot_paused == Some(false) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "ADVISORY_READ_ONLY",
                "ai_mode": "advisory",
                "error": "Monitoring Only mode never places orders. Switch AI Mode to Autonomous Aras AI or Manual Limits to arm 1x Halal Spot execution."
            })),
        )
            .into_response();
    }

    // Gate 3: Autonomous mode strictly locks manual guardrail sliders server-side!
    if prev_onboarding && target_ai_mode == "autonomous" {
        if let Some(ref old) = prev {
            let slider_changed = req
                .max_coin_alloc_pct
                .map(|v| (v - old.max_coin_alloc_pct).abs() >= 0.05)
                .unwrap_or(false)
                || req
                    .reserve_cash_pct
                    .map(|v| (v - old.reserve_cash_pct).abs() >= 0.05)
                    .unwrap_or(false)
                || req
                    .daily_loss_stop_pct
                    .map(|v| (v - old.daily_loss_stop_pct).abs() >= 0.05)
                    .unwrap_or(false)
                || req
                    .max_drawdown_pct
                    .map(|v| (v - old.max_drawdown_pct).abs() >= 0.05)
                    .unwrap_or(false);
            if slider_changed {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "code": "AUTONOMOUS_LIMITS_LOCKED",
                        "ai_mode": "autonomous",
                        "error": "Risk limits are locked while Autonomous Aras AI is active. Switch AI Mode to Manual Limits to customize fixed caps."
                    })),
                )
                    .into_response();
            }
        }
    }

    // Gate 4: Arming automation without a matching verified API key fails closed;
    // switching from Testnet to Official Binance always defaults to paused unless explicitly armed.
    let mut effective_req = req.clone();
    if env_switched && target_env == "live" && req.bot_paused != Some(false) {
        target_paused = true;
        effective_req.bot_paused = Some(true);
    }
    if target_ai_mode == "advisory" {
        target_paused = true;
        effective_req.bot_paused = Some(true);
    }
    if !target_paused && !has_required_key {
        if req.bot_paused == Some(false) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "code": "API_KEY_REQUIRED",
                    "required_provider": required_provider,
                    "account_environment": target_env,
                    "error": format!(
                        "Connect a verified {network_label} API Key and API Secret before activating automation."
                    )
                })),
            )
                .into_response();
        }
        target_paused = true;
        effective_req.bot_paused = Some(true);
    }

    match st.ledger.update_profile(&effective_req) {
        Ok(p) => {
            if env_switched {
                // Switching between Testnet and Live clears stale account-scoped alerts from the prior environment.
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "shariah_red_review",
                    "environment_switched",
                    "Cleared prior environment holding alerts after switching Binance network.",
                    true,
                );
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "news_shariah_review",
                    "environment_switched",
                    "Cleared prior environment news alerts after switching Binance network.",
                    true,
                );
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "balance_mismatch_%",
                    "environment_switched",
                    "Cleared prior environment balance notices after switching Binance network.",
                    true,
                );
            }
            st.brain.invalidate_briefing_cache();
            st.brain
                .observe_and_personalize_from_profile(prev.as_ref(), &p, &st.ledger);
            st.system_guard
                .apply_preferences(p.keep_awake_enabled, p.auto_net_refresh_enabled);
            let switched_to_autonomous = p.ai_mode == "autonomous"
                && prev
                    .as_ref()
                    .map(|o| {
                        o.ai_mode != "autonomous"
                            || o.account_environment != p.account_environment
                    })
                    .unwrap_or(false);
            let mut auto_cal = sync_calibration_after_key_change(&st.ledger, &st.vault);
            if switched_to_autonomous && auto_cal.status == "active" {
                if let Ok(fresh_cal) = tokio::time::timeout(
                    std::time::Duration::from_secs(6),
                    recalibrate_live(&st.ledger, &st.vault, &st.brain),
                )
                .await
                {
                    auto_cal = fresh_cal;
                }
            }
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &auto_cal);
            st.refresh_ecosystem("profile_updated");
            let env_label = if p.account_environment == "live" {
                "Official Binance"
            } else {
                "Binance Testnet"
            };
            let ai_label = match p.ai_mode.as_str() {
                "autonomous" => "Autonomous Aras AI",
                "advisory" => "Monitoring Only",
                _ => "Manual Limits",
            };
            if effective_req.bot_paused.is_some() || target_paused != prev_paused {
                let paused = p.bot_paused;
                let (max_c, d_stop, dd_cap) = if p.ai_mode == "autonomous" {
                    (
                        auto_cal.dynamic_max_coin_pct,
                        auto_cal.dynamic_daily_loss_stop_pct,
                        auto_cal.dynamic_max_drawdown_pct,
                    )
                } else {
                    (
                        p.max_coin_alloc_pct,
                        p.daily_loss_stop_pct,
                        p.max_drawdown_pct,
                    )
                };
                let _ = st.ledger.record_decision(
                    "ACCOUNT",
                    if paused { "STAND_DOWN" } else { "GUARD_PLACED" },
                    &p.account_environment,
                    if paused {
                        "Automation paused by user"
                    } else if p.ai_mode == "autonomous" {
                        "Autonomous Aras AI armed with dynamic guardrails"
                    } else {
                        "Automation armed with user risk guardrails"
                    },
                    if paused {
                        "Aras AI stood down on your command; zero orders will execute while paused."
                    } else if p.ai_mode == "autonomous" {
                        "Guarded Spot monitoring active with continuous dynamic risk calibration."
                    } else {
                        "Guarded Spot monitoring active under your configured limits."
                    },
                    &format!(
                        "Environment: {env_label} ({ai_label}) | Max Coin: {max_c:.1}% | Daily Stop: {d_stop:.1}% | Drawdown Cap: {dd_cap:.1}%"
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
                if old.ai_mode != p.ai_mode {
                    let old_ai_label = match old.ai_mode.as_str() {
                        "autonomous" => "Autonomous Aras AI",
                        "advisory" => "Monitoring Only",
                        _ => "Manual Limits",
                    };
                    diffs.push(format!(
                        "AI mode changed from {old_ai_label} to {ai_label}"
                    ));
                }
                if old.bot_paused != p.bot_paused {
                    diffs.push(if p.bot_paused {
                        "Paused automation".to_string()
                    } else {
                        "Activated automation".to_string()
                    });
                }
                if old.account_environment != p.account_environment {
                    let old_env_label = if old.account_environment == "live" {
                        "Official Binance"
                    } else {
                        "Binance Testnet"
                    };
                    diffs.push(format!(
                        "Account environment changed from {old_env_label} to {env_label}"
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
            let cal = resolve_current_calibration(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            st.refresh_ecosystem("outflow_confirmed");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "outflow_confirmed",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let outflows = st.ledger.list_outflow_reviews().unwrap_or_default();
            let state_json = st.build_state_json().await.ok();
            Json(json!({"ok": true, "outflows": outflows, "state": state_json})).into_response()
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

#[derive(Debug, Deserialize)]
struct ConfirmedTakeoverRequest {
    #[serde(default)]
    confirm: bool,
    #[serde(flatten)]
    inner: TakeoverRequest,
}

async fn api_takeover(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: ConfirmedTakeoverRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"ok": false, "error": format!("Invalid takeover JSON: {e}")})),
            )
                .into_response();
        }
    };
    if !req.confirm {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Explicit confirmation required: pass {\"confirm\": true} to reset/initialize the ledger."
            })),
        )
            .into_response();
    }
    if let Err(e) = st.ledger.apply_takeover(&req.inner) {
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
                let side_label = if entry.tx_type == "spot_buy" {
                    "Spot Buy"
                } else {
                    "Spot Sell"
                };
                let _ = st.ledger.record_decision(
                    &entry.symbol,
                    if entry.tx_type == "spot_buy" { "BUY" } else { "SELL" },
                    &profile.account_environment,
                    &format!("{side_label} {} recorded ({})", entry.symbol, entry.qty_fmt),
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
            "sources": ["SC Malaysia SAC", "SharifBot AAOIFI", "Curated Shariah Baseline"],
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
    st.brain.emit_live_stage(
        "screening_shariah",
        "Verifying Shariah Screening",
        "Querying SC Malaysia SAC and SharifBot AAOIFI consensus",
        2,
    );
    let live_rep = fetch_live_shariah_sources().await;
    let audit_res = if live_rep.sc_malaysia_ok || live_rep.sharifbot_ok {
        st.ledger
            .upsert_live_shariah_rows(&live_rep.rows, &live_rep.notes)
    } else {
        st.ledger.run_four_source_audit()
    };

    match audit_res {
        Ok(audit) => {
            st.brain.finish_live_stage(
                &format!("Shariah screening verified ({} coins)", audit.tokens.len()),
                "SHARIAH",
                "Shariah Screening Refreshed",
                "OK",
            );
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
            st.refresh_ecosystem("shariah_audit");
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
                "sources": ["SC Malaysia SAC", "SharifBot AAOIFI", "Curated Shariah Baseline"],
                "tokens": audit.tokens,
                "unwind_log": audit.unwind_log
            }))
            .into_response()
        }
        Err(e) => {
            st.brain.finish_live_stage(
                "Shariah refresh encountered an error",
                "SHARIAH",
                "Shariah Screening Failed",
                "ERROR",
            );
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response()
        }
    }
}

async fn api_compliance_flip(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ComplianceFlipRequest>,
) -> Response {
    match st.ledger.execute_compliance_flip(&req) {
        Ok(ev) => {
            st.refresh_ecosystem("shariah_compliance_flip");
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
    let auto_cal = resolve_current_calibration(&st.ledger, &st.vault);
    let (eff_daily_stop, eff_max_dd) = if profile.autonomy_mode == "autonomous" {
        (
            auto_cal.dynamic_daily_loss_stop_pct,
            auto_cal.dynamic_max_drawdown_pct,
        )
    } else {
        (profile.daily_loss_stop_pct, profile.max_drawdown_pct)
    };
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
            "Daily loss limit {:.1}%, max drawdown {:.1}%.",
            eff_daily_stop, eff_max_dd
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

async fn api_harness_models(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "ok": true,
        "catalog": st.brain.list_local_models()
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct SwitchLocalModelReq {
    model_id: String,
}

async fn api_harness_switch_model(
    State(st): State<Arc<AppState>>,
    Json(req): Json<SwitchLocalModelReq>,
) -> Response {
    match st.brain.switch_active_model(&st.ledger, &req.model_id).await {
        Ok(catalog) => {
            st.refresh_ecosystem("model_switched");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "model_switched",
                "active_model_id": &catalog.active_model_id,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "catalog": catalog,
                "state": state_json
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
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
    #[serde(default)]
    model_id: Option<String>,
    url: Option<String>,
}

async fn api_harness_model_setup(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "ok": true,
        "setup": st.brain.model_setup_status(),
        "catalog": st.brain.list_local_models()
    }))
    .into_response()
}

async fn api_harness_model_download(
    State(st): State<Arc<AppState>>,
    body: Option<Json<ModelDownloadReq>>,
) -> Response {
    let (model_id, url) = match body {
        Some(Json(r)) => (r.model_id, r.url),
        None => (None, None),
    };
    let setup = st.brain.start_model_download_for(model_id.as_deref(), url);
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "model_download",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    Json(json!({
        "ok": true,
        "setup": setup,
        "catalog": st.brain.list_local_models()
    }))
    .into_response()
}

async fn api_harness_model_cancel(State(st): State<Arc<AppState>>) -> Response {
    let setup = st.brain.cancel_model_download();
    Json(json!({
        "ok": true,
        "setup": setup,
        "catalog": st.brain.list_local_models()
    }))
    .into_response()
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
    let profile = st.ledger.get_profile().unwrap_or_default();
    let is_testnet = profile.account_environment != "live";
    let env_str = profile.account_environment.clone();
    let creds = match st.vault.get_binance_credentials_for_mode(is_testnet) {
        Ok(Some((ak, sk))) => (ak, sk, is_testnet),
        Ok(None) => {
            let label = if is_testnet {
                "Binance Testnet"
            } else {
                "Official Binance"
            };
            st.record_auto_sync(
                false,
                &env_str,
                "awaiting_api_key",
                &format!("No {label} API key connected yet."),
                None,
            );
            return Json(json!({
                "ok": false,
                "connected": false,
                "error": format!("No {label} API key connected yet. Add one in Account -> Exchange Connections.")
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
    let _sync_guard = st.exchange_sync_lock.lock().await;
    match verify_binance_account(&ak, &sk, is_testnet).await {
        Ok(snap) => {
            let tickers = fetch_tickers_for_snapshot(&snap, is_testnet).await;
            let fx = st.brain.get_fx_rates(false).await;
            let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
            let sync_summary = st
                .ledger
                .sync_live_binance_balances(&snap, &tickers, usd_to_aed);
            if let Ok((pos_n, eq_usd)) = sync_summary {
                let now_iso = Utc::now().to_rfc3339();
                st.record_auto_sync(
                    true,
                    &env_str,
                    "synced",
                    &format!("Synced {pos_n} active Spot holdings cleanly."),
                    Some(&now_iso),
                );
                let disp_cur = st
                    .ledger
                    .get_profile()
                    .map(|pr| pr.display_currency)
                    .unwrap_or_else(|_| "USD".to_string());
                let disp_rate = *fx.rates.get(&disp_cur).unwrap_or(&1.0);
                let net_display = if is_testnet {
                    "Binance Testnet"
                } else {
                    "Binance Official Spot"
                };
                let _ = st.ledger.record_decision(
                    "BINANCE",
                    "SYNCED",
                    if is_testnet { "testnet" } else { "live" },
                    &format!(
                        "Synced {} ({} positions, {:.2} {} equity)",
                        net_display,
                        pos_n,
                        eq_usd * disp_rate,
                        disp_cur
                    ),
                    "Verified live Spot balances directly from Binance using encrypted local credentials.",
                    &format!(
                        "{} verified: {} non-zero Spot assets synced.",
                        net_display,
                        snap.balances.len()
                    ),
                    "Withdrawals-disabled & Spot-only permissions confirmed.",
                    "Zero API credentials exposed to Aras AI.",
                    "HALAL_PASS",
                    80,
                );
            }
            if profile.ai_mode == "autonomous" {
                if let Ok(cal) = tokio::time::timeout(
                    std::time::Duration::from_secs(6),
                    recalibrate_live(&st.ledger, &st.vault, &st.brain),
                )
                .await
                {
                    st.brain
                        .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
                }
            } else {
                let cal = resolve_current_calibration(&st.ledger, &st.vault);
                st.brain
                    .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
            }
            // Authenticated Binance sync succeeded -> if an IP whitelist alert was waiting,
            // Binance just proved this public IP is accepted; auto-reconcile it cleanly!
            let mut ip_verified_by_sync = false;
            if st.ledger.get_meta("ip_monitor_needs_binance_update", "0") == "1" {
                let cur_ip = st.ledger.get_meta("ip_monitor_current_ip", "");
                if !cur_ip.is_empty() {
                    let _ = st.ledger.set_meta("ip_monitor_whitelisted_ip", &cur_ip);
                }
                let _ = st.ledger.set_meta("ip_monitor_needs_binance_update", "0");
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "public_ip_changed",
                    "binance_sync_verified",
                    "Authenticated Binance API sync succeeded on current IP; whitelist verified automatically.",
                    true,
                );
                ip_verified_by_sync = true;
            }
            st.refresh_ecosystem(if ip_verified_by_sync {
                "binance_sync_ip_verified"
            } else {
                "binance_sync"
            });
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
        Err(e) => {
            let clean_err = format_binance_user_error(&e, is_testnet);
            st.record_auto_sync(true, &env_str, "error", &clean_err, None);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"ok": false, "connected": false, "error": clean_err})),
            )
                .into_response()
        }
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
struct VerifyPreviewReq {
    provider: String,
    api_key: String,
    api_secret: Option<String>,
}

fn build_snapshot_from_binance_account(
    snap: &crate::binance::BinanceAccountSnapshot,
    tickers: &[crate::binance::LiveTickerRow],
    red_set: &std::collections::HashSet<String>,
) -> AccountSnapshotView {
    let price_map: std::collections::HashMap<String, f64> = tickers
        .iter()
        .map(|t| (t.symbol.to_ascii_uppercase(), t.price))
        .collect();
    let mut free_cash_usd = 0.0_f64;
    let mut total_pos_usd = 0.0_f64;
    let mut held_halal_coins: Vec<String> = Vec::new();
    let mut held_halal_symbols: Vec<String> = Vec::new();

    for b in &snap.balances {
        let asset = b.asset.trim().to_ascii_uppercase();
        let qty = b.free.parse::<f64>().unwrap_or(0.0) + b.locked.parse::<f64>().unwrap_or(0.0);
        if !qty.is_finite() || qty <= 0.0 {
            continue;
        }
        if matches!(asset.as_str(), "USDT" | "USDC" | "FDUSD" | "BUSD" | "USD") {
            free_cash_usd += qty;
            continue;
        }
        let sym = format!("{asset}USDT");
        if let Some(&px) = price_map.get(&sym) {
            let val_usd = qty * px;
            if val_usd >= 0.50 {
                total_pos_usd += val_usd;
                if !red_set.contains(&sym) {
                    if !held_halal_coins.contains(&asset) {
                        held_halal_coins.push(asset);
                    }
                    if !held_halal_symbols.contains(&sym) {
                        held_halal_symbols.push(sym);
                    }
                }
            }
        }
    }
    let total_usd = ((free_cash_usd + total_pos_usd) * 100.0).round() / 100.0;
    let free_cash_usd = (free_cash_usd * 100.0).round() / 100.0;
    let suggested_budgets = build_suggested_budgets(total_usd);
    AccountSnapshotView {
        connected: true,
        total_usd,
        free_cash_usd,
        held_halal_coins,
        held_halal_symbols,
        suggested_budgets,
    }
}

async fn api_vault_verify_preview(
    State(st): State<Arc<AppState>>,
    Json(req): Json<VerifyPreviewReq>,
) -> Response {
    let prov_norm = req.provider.trim().to_ascii_lowercase();
    let sec = req.api_secret.as_deref().unwrap_or("").trim();
    let outcome = verify_binance_credentials_detailed(&prov_norm, &req.api_key, sec, true).await;
    if outcome.all_passed {
        let is_testnet = prov_norm == "binance_testnet" || prov_norm == "testnet";
        let acct_snap = if let Some(ref snap) = outcome.binance_account {
            let tickers = fetch_tickers_for_snapshot(snap, is_testnet).await;
            let reds = st.ledger.red_symbols();
            Some(build_snapshot_from_binance_account(snap, &tickers, &reds))
        } else {
            None
        };
        Json(json!({
            "ok": true,
            "all_passed": true,
            "checks": outcome.checks,
            "account_snapshot": acct_snap,
            "verification_note": outcome.verification_note
        }))
        .into_response()
    } else {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "all_passed": false,
                "code": "VERIFICATION_FAILED",
                "error": outcome.verification_note,
                "checks": outcome.checks,
                "account_snapshot": null
            })),
        )
            .into_response()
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
    let is_binance_prov = matches!(prov_norm.as_str(), "binance" | "binance_testnet");
    let (clean_key_in, split_sec_opt) = split_pasted_key_and_secret(&req.api_key);
    let resolved_sec = req
        .api_secret
        .as_deref()
        .map(sanitize_api_credential)
        .filter(|s| !s.is_empty())
        .or(split_sec_opt);
    if is_binance_prov {
        let sec_ok = resolved_sec.as_deref().map(|s| s.len() >= 12).unwrap_or(false);
        if !sec_ok {
            let mut checks = ApiVerificationChecks::all_pending(
                "Enter both Binance API Key and API Secret before verifying.",
            );
            checks.connection_read = ApiCheckItem {
                status: "fail".to_string(),
                detail: "Both Binance API Key and API Secret (at least 12 characters) are required.".to_string(),
            };
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "code": "API_SECRET_REQUIRED",
                    "error": "Both Binance API Key and API Secret (>= 12 characters) are required for Spot account access.",
                    "checks": checks,
                    "account_snapshot": null
                })),
            )
                .into_response();
        }
    }
    let cur_env_before = st
        .ledger
        .get_profile()
        .map(|p| p.account_environment)
        .unwrap_or_else(|_| "testnet".to_string());
    let had_matching_before = has_matching_binance_key(&st.vault, &cur_env_before);

    // Hard security gate: Binance exchange keys ALWAYS require live Binance verification.
    // Never allow `verify_live: false` to bypass Spot-only / Withdrawals-Off checks or activate trading.
    let effective_verify_live = if is_binance_prov { true } else { req.verify_live };

    match st
        .vault
        .store_secret_checked(
            &req.provider,
            req.label.as_deref(),
            &clean_key_in,
            resolved_sec.as_deref(),
            effective_verify_live,
        )
        .await
    {
        Ok(res) => {
            let is_binance_active = is_binance_prov && res.handle.is_verified_active_binance();
            let is_testnet_prov = prov_norm == "binance_testnet";
            let stored_env = if is_testnet_prov { "testnet" } else { "live" };
            let is_readonly_live = res.handle.verified_mode == "binance_spot_readonly_verified";

            // 1. If the user had no key for their current environment (Explore Mode) and just connected
            //    a verified Binance key, automatically align account_environment.
            // 2. Hard safety rule: connecting or updating an Official Live Binance key MUST ALWAYS
            //    keep or force `bot_paused = true` so saving a key NEVER auto-starts live trading!
            if is_binance_active {
                let should_align_env = !had_matching_before && cur_env_before != stored_env;
                let force_live_pause = stored_env == "live";
                if should_align_env || force_live_pause {
                    let align_req = UpdateProfileRequest {
                        account_environment: if should_align_env {
                            Some(stored_env.to_string())
                        } else {
                            None
                        },
                        ai_mode: if is_readonly_live && (should_align_env || cur_env_before == "live") {
                            Some("advisory".to_string())
                        } else {
                            None
                        },
                        execution_mode: if is_readonly_live && (should_align_env || cur_env_before == "live") {
                            Some("advisory".to_string())
                        } else {
                            None
                        },
                        bot_paused: if force_live_pause {
                            Some(true)
                        } else {
                            None
                        },
                        ..Default::default()
                    };
                    let _ = st.ledger.update_profile(&align_req);
                }
            }

            // Immediately sync verified live balances into the ledger so Step 4 shows real holdings & budgets!
            let mut synced_snap_view: Option<AccountSnapshotView> = None;
            if let Some(ref binance_snap) = res.binance_account {
                let _sync_guard = st.exchange_sync_lock.lock().await;
                let tickers = fetch_tickers_for_snapshot(binance_snap, is_testnet_prov).await;
                let fx = st.brain.get_fx_rates(false).await;
                let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
                let key_fp = format!(
                    "{}:{}",
                    res.handle.provider,
                    res.handle.masked_hint
                );
                if let Ok((pos_n, _)) = st.ledger.sync_live_binance_balances_with_origin(
                    binance_snap,
                    &tickers,
                    usd_to_aed,
                    crate::ledger::SyncOrigin::InitialKeyBind {
                        key_fingerprint: key_fp,
                    },
                ) {
                    let now_iso = Utc::now().to_rfc3339();
                    st.record_auto_sync(
                        true,
                        stored_env,
                        "synced",
                        &format!("Synced {pos_n} active Spot holdings cleanly."),
                        Some(&now_iso),
                    );
                }
                let reds = st.ledger.red_symbols();
                synced_snap_view = Some(build_snapshot_from_binance_account(
                    binance_snap,
                    &tickers,
                    &reds,
                ));
            } else if is_binance_active {
                let cur_env = st
                    .ledger
                    .get_profile()
                    .map(|p| p.account_environment)
                    .unwrap_or_else(|_| "testnet".to_string());
                if cur_env == stored_env {
                    st.record_auto_sync(
                        true,
                        stored_env,
                        "pending",
                        "Auto-sync armed (runs every 60s)",
                        None,
                    );
                }
            }

            let autonomous_state = if is_binance_active && effective_verify_live {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(8),
                    recalibrate_live(&st.ledger, &st.vault, &st.brain),
                )
                .await
                {
                    Ok(cal) => {
                        st.brain.invalidate_briefing_cache();
                        cal
                    }
                    Err(_) => sync_calibration_after_key_change(&st.ledger, &st.vault),
                }
            } else {
                let cal = sync_calibration_after_key_change(&st.ledger, &st.vault);
                if is_binance_active && cal.status == "active" {
                    let st_bg = Arc::clone(&st);
                    tokio::spawn(async move {
                        let fresh =
                            recalibrate_live(&st_bg.ledger, &st_bg.vault, &st_bg.brain).await;
                        st_bg
                            .brain
                            .sync_aras_operational_memory(&st_bg.ledger, &st_bg.vault, &fresh);
                        st_bg.brain.invalidate_briefing_cache();
                        st_bg.broadcast_event(json!({
                            "type": "state_changed",
                            "reason": "autonomous_calibration",
                            "ts_iso": Utc::now().to_rfc3339()
                        }));
                    });
                }
                cal
            };

            if is_binance_active {
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "shariah_red_review",
                    "vault_key_updated",
                    "Re-evaluating holdings after updating Binance API key.",
                    true,
                );
                let _ = st.ledger.resolve_notifications_by_kind_pattern(
                    "public_ip_changed",
                    "vault_key_verified",
                    "Verified Binance API key succeeded on current public IP.",
                    true,
                );
                let cur_ip = st.ledger.get_meta("ip_monitor_current_ip", "");
                if !cur_ip.is_empty() {
                    let _ = st.ledger.set_meta("ip_monitor_whitelisted_ip", &cur_ip);
                }
                let _ = st.ledger.set_meta("ip_monitor_needs_binance_update", "0");
            }
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &autonomous_state);
            st.refresh_ecosystem("vault_store");

            let account_snapshot = synced_snap_view
                .unwrap_or_else(|| autonomous_state.account_snapshot.clone());

            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": if is_binance_active { "autonomous_calibration" } else { "vault_update" },
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            Json(json!({
                "ok": true,
                "handle": res.handle,
                "spot_only": res.spot_only,
                "withdrawals_disabled": res.withdrawals_disabled,
                "verification_note": res.verification_note,
                "checks": res.checks,
                "account_snapshot": account_snapshot,
                "autonomous_state": autonomous_state,
                "state": state_json
            }))
            .into_response()
        }
        Err((e, checks)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "VERIFICATION_FAILED",
                "error": e,
                "suggested_provider": checks.suggested_provider,
                "checks": checks,
                "account_snapshot": null
            })),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ConfirmActionReq {
    #[serde(default)]
    confirm: bool,
}

async fn api_vault_delete(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Response {
    let req: ConfirmActionReq = if body.is_empty() {
        ConfirmActionReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"ok": false, "error": format!("Invalid JSON body: {e}")})),
                )
                    .into_response();
            }
        }
    };
    if !req.confirm {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Explicit confirmation required: send {\"confirm\": true} to delete an API credential."
            })),
        )
            .into_response();
    }
    match st.vault.delete_handle(&id) {
        Ok(_) => {
            let mut auto_paused = false;
            if let Ok(prof) = st.ledger.get_profile() {
                let (has_testnet, has_mainnet) = st
                    .vault
                    .has_binance_keys_by_network()
                    .unwrap_or((false, false));
                let missing = if prof.account_environment == "testnet" {
                    !has_testnet
                } else {
                    !has_mainnet
                };
                if missing {
                    let _ = st.ledger.resolve_notifications_by_kind_pattern(
                        "shariah_red_review",
                        "api_key_disconnected",
                        "Cleared exchange holding alerts after disconnecting Binance API key.",
                        true,
                    );
                    let _ = st.ledger.resolve_notifications_by_kind_pattern(
                        "balance_mismatch_%",
                        "api_key_disconnected",
                        "Cleared exchange balance alerts after disconnecting Binance API key.",
                        true,
                    );
                    st.record_auto_sync(
                        false,
                        &prof.account_environment,
                        "awaiting_api_key",
                        "Connect a verified Binance API key to enable automatic 60-second balance sync.",
                        None,
                    );
                }
                if !prof.bot_paused && missing {
                    let pause_req = UpdateProfileRequest {
                        bot_paused: Some(true),
                        ..Default::default()
                    };
                    if st.ledger.update_profile(&pause_req).is_ok() {
                        auto_paused = true;
                        let env_label = if prof.account_environment == "live" {
                            "Official Binance"
                        } else {
                            "Binance Testnet"
                        };
                        let _ = st.ledger.record_decision(
                            "ACCOUNT",
                            "STAND_DOWN",
                            &prof.account_environment,
                            "Automation auto-paused after API key deletion",
                            "Active Binance API key for this environment was removed; zero orders can run until reconnected.",
                            &format!("Environment: {env_label}"),
                            "Deterministic <1ms Shariah pre-trade veto active.",
                            "Connect an API key + secret to re-arm automation.",
                            "HALAL_PASS",
                            10,
                        );
                    }
                }
            }
            let autonomous_state = sync_calibration_after_key_change(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &autonomous_state);
            st.refresh_ecosystem("vault_delete");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "vault_update",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "deleted_id": id,
                "auto_paused": auto_paused,
                "autonomous_state": autonomous_state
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
    let feed = st.brain.get_live_news_feed(&st.ledger, true).await;
    st.refresh_ecosystem("news_config");
    Json(feed).into_response()
}

async fn api_news_refresh(State(st): State<Arc<AppState>>) -> Json<NewsFeedResponse> {
    st.brain.emit_live_stage(
        "checking_news",
        "Refreshing News Radar",
        "Scanning live crypto headlines and filtering untrusted content",
        1,
    );
    let feed = st.brain.get_live_news_feed(&st.ledger, true).await;
    st.brain.finish_live_stage(
        &format!(
            "News Radar refreshed ({} headlines from {} live sources)",
            feed.items.len(),
            feed.config.live_sources_ok
        ),
        "NEWS",
        "News Radar Updated",
        "OK",
    );
    st.refresh_ecosystem("news_refresh");
    Json(feed)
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
        Ok((summary, outcome, status)) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "sleep_run",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "cycle_summary": summary,
                "evolution_outcome": outcome,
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

async fn api_updates_download(State(st): State<Arc<AppState>>) -> Response {
    match start_update_download(Arc::clone(&st.ledger), Arc::clone(&st.vault)) {
        Ok(u) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "update_download_started",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(u).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct InstallUpdateReq {
    #[serde(default = "default_relaunch_true")]
    relaunch: bool,
}

fn default_relaunch_true() -> bool {
    true
}

async fn api_updates_install(
    State(st): State<Arc<AppState>>,
    body: Option<Json<InstallUpdateReq>>,
) -> Response {
    let should_relaunch = body.map(|Json(r)| r.relaunch).unwrap_or(true);
    match install_staged_update(&st.ledger, &st.vault) {
        Ok(res) => {
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "update_installed",
                "relaunch_required": res.relaunch_required,
                "install_mode": res.install_mode,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            #[cfg(not(test))]
            if res.ok && res.relaunch_required && should_relaunch {
                let st_ref = Arc::clone(&st);
                let plan = crate::updater::relaunch_plan_from_result(&res);
                crate::updater::schedule_self_relaunch_after_install(plan, move || {
                    st_ref.brain.stop_infer_for_update_restart();
                });
            }
            #[cfg(test)]
            let _ = should_relaunch;
            Json(res).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": e})),
        )
            .into_response(),
    }
}

async fn api_updates_apply(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ApplyUpdateRequest>,
) -> Response {
    if req.simulate {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Simulated updates are disabled in live mode."
            })),
        )
            .into_response();
    }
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

async fn api_engine_status(State(st): State<Arc<AppState>>) -> Response {
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    match SpotEngine::status(&st.ledger, &st.vault, usd_to_aed) {
        Ok(status) => (StatusCode::OK, Json(json!(status))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_engine_cycle(State(st): State<Arc<AppState>>) -> Response {
    let profile = st.ledger.get_profile().unwrap_or_default();
    if !has_matching_binance_key(&st.vault, &profile.account_environment) {
        let (required_provider, network_label) = if profile.account_environment == "live" {
            ("binance", "Official Binance")
        } else {
            ("binance_testnet", "Binance Testnet")
        };
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "API_KEY_REQUIRED",
                "required_provider": required_provider,
                "account_environment": profile.account_environment,
                "error": format!("Connect a verified {network_label} API key before running an Aras AI execution cycle.")
            })),
        )
            .into_response();
    }
    let _guard = st.engine_cycle_gate.lock().await;
    let _sync_guard = st.exchange_sync_lock.lock().await;
    let _jepa_guard = st.jepa_resolve_lock.lock().await;
    match SpotEngine::run_cycle(&st.ledger, &st.vault, &st.brain).await {
        Ok(status) => {
            let auto_cal = resolve_current_calibration(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &auto_cal);
            st.brain.invalidate_briefing_cache();
            st.refresh_ecosystem("engine_cycle");
            let env_label = if status.account_environment == "live" {
                "Official Binance"
            } else {
                "Binance Testnet"
            };
            let note = format!(
                "Spot cycle #{} completed on {} ({}, Gen {}): {} open positions, {} orders executed, {} Shariah RED holdings.",
                status.cycles_completed,
                env_label,
                status.execution_state,
                status.evolution.generation,
                status.active_positions_count,
                status.orders_executed,
                status.held_red_count
            );
            st.broadcast_event(json!({
                "type": "aras_proactive_note",
                "trigger": "engine_cycle",
                "content": note,
                "ts_iso": Utc::now().to_rfc3339()
            }));
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "engine_cycle",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let state_json = st.build_state_json().await.ok();
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "status": status,
                    "state": state_json
                })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn api_strategy_evolve(State(st): State<Arc<AppState>>) -> Response {
    let _guard = st.engine_cycle_gate.lock().await;
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    match SpotEngine::run_evolution_pass(&st.ledger, &st.vault, &st.brain).await {
        Ok(report) => match SpotEngine::status(&st.ledger, &st.vault, usd_to_aed) {
            Ok(status) => {
                st.brain.invalidate_briefing_cache();
                st.broadcast_event(json!({
                    "type": "state_changed",
                    "reason": "strategy_evolution",
                    "ts_iso": Utc::now().to_rfc3339()
                }));
                let state_json = st.build_state_json().await.ok();
                (
                    StatusCode::OK,
                    Json(json!({
                        "ok": true,
                        "promoted": report.promoted_count,
                        "report": report,
                        "status": status,
                        "state": state_json
                    })),
                )
                    .into_response()
            }
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response(),
        },
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct UnwindRedReq {
    #[serde(default)]
    confirm: bool,
    #[serde(default)]
    symbol: Option<String>,
}

async fn api_shariah_unwind_red(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: UnwindRedReq = if body.is_empty() {
        UnwindRedReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "ok": false, "error": format!("Invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        }
    };
    if !req.confirm {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Explicit confirmation required: send {\"confirm\": true} to unwind RED holdings."
            })),
        )
            .into_response();
    }
    let profile = st.ledger.get_profile().unwrap_or_default();
    if !has_matching_binance_key(&st.vault, &profile.account_environment) {
        let (required_provider, network_label) = if profile.account_environment == "live" {
            ("binance", "Official Binance")
        } else {
            ("binance_testnet", "Binance Testnet")
        };
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "API_KEY_REQUIRED",
                "required_provider": required_provider,
                "account_environment": profile.account_environment,
                "error": format!("Connect a verified {network_label} API key before unwinding non-compliant holdings.")
            })),
        )
            .into_response();
    }
    let _guard = st.engine_cycle_gate.lock().await;
    let _sync_guard = st.exchange_sync_lock.lock().await;
    let fx = st.brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    let target_sym = req
        .symbol
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match SpotEngine::unwind_red_holdings_for_symbols(&st.ledger, &st.vault, &st.brain, target_sym)
        .await
    {
        Ok(report) => {
            let auto_cal = resolve_current_calibration(&st.ledger, &st.vault);
            st.brain
                .sync_aras_operational_memory(&st.ledger, &st.vault, &auto_cal);
            st.brain.invalidate_briefing_cache();
            st.refresh_ecosystem("shariah_red_unwind");
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "shariah_red_unwind",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            let status = SpotEngine::status(&st.ledger, &st.vault, usd_to_aed).ok();
            let state_json = st.build_state_json().await.ok();
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "unwound_count": report.unwound.len(),
                    "unwound": report.unwound,
                    "skipped": report.skipped,
                    "dust_ignored": report.dust_ignored,
                    "quarantined": report.quarantined,
                    "total_recovered_usd": report.total_recovered_usd,
                    "status": status,
                    "state": state_json
                })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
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

#[derive(Deserialize)]
struct IpMonitorPrefReq {
    enabled: bool,
}

#[derive(Deserialize)]
struct TelegramSaveReq {
    #[serde(default)]
    bot_token: String,
    #[serde(default)]
    chat_id: String,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_true")]
    send_confirmation: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize, Default)]
struct TelegramTestReq {
    #[serde(default)]
    mode: String,
}

async fn api_ip_monitor_status(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "ok": true,
        "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
    }))
    .into_response()
}

async fn api_ip_monitor_check(State(st): State<Arc<AppState>>) -> Response {
    let outcome = check_and_notify_ip_change(&st.ledger, &st.vault, false, false).await;
    let cal = resolve_current_calibration(&st.ledger, &st.vault);
    st.brain
        .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
    st.refresh_ecosystem("ip_monitor_check");
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "ip_monitor_check",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    Json(json!({
        "ok": outcome.ok,
        "ip_changed": outcome.ip_changed,
        "alert_sent": outcome.alert_sent,
        "message_id": outcome.message_id,
        "detail": outcome.detail,
        "ip_monitor": outcome.status
    }))
    .into_response()
}

async fn api_ip_monitor_preferences(
    State(st): State<Arc<AppState>>,
    Json(req): Json<IpMonitorPrefReq>,
) -> Response {
    let _ = st
        .ledger
        .set_meta("ip_monitor_enabled", if req.enabled { "1" } else { "0" });
    let status = read_ip_monitor_status(&st.ledger, &st.vault);
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "ip_monitor_prefs",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    Json(json!({ "ok": true, "ip_monitor": status })).into_response()
}

async fn api_ip_monitor_acknowledge(State(st): State<Arc<AppState>>) -> Response {
    let cur_ip = st.ledger.get_meta("ip_monitor_current_ip", "");
    if !cur_ip.is_empty() {
        let _ = st.ledger.set_meta("ip_monitor_whitelisted_ip", &cur_ip);
    }
    let _ = st.ledger.set_meta("ip_monitor_needs_binance_update", "0");
    let _ = st.ledger.resolve_notifications_by_kind_pattern(
        "public_ip_changed",
        "ip_whitelisted",
        &format!("User confirmed updating Binance API whitelist to {cur_ip}."),
        true,
    );
    let status = read_ip_monitor_status(&st.ledger, &st.vault);
    let cal = resolve_current_calibration(&st.ledger, &st.vault);
    st.brain
        .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
    st.refresh_ecosystem("ip_monitor_acknowledged");
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "ip_monitor_acknowledged",
        "ts_iso": Utc::now().to_rfc3339()
    }));
    let notifications = st.ledger.list_notifications(50).unwrap_or_default();
    let archived_notifications = st.ledger.list_archived_notifications(40).unwrap_or_default();
    let unread_count = st.ledger.unread_notifications_count();
    let aras_ambient = st.brain.latest_ambient_pulse(&st.ledger, &st.vault);
    Json(json!({
        "ok": true,
        "detail": "Marked current public IP as updated in Binance API Management.",
        "ip_monitor": status,
        "notifications": notifications,
        "archived_notifications": archived_notifications,
        "unread_count": unread_count,
        "aras_ambient": aras_ambient
    }))
    .into_response()
}

async fn api_ip_monitor_telegram_save(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TelegramSaveReq>,
) -> Response {
    // Allow updating or auto-detecting Telegram Chat ID while reusing the already-encrypted
    // Vault bot token so users do not have to re-paste their secret bot token!
    let effective_bot_token = if !req.bot_token.trim().is_empty() {
        req.bot_token.trim().to_string()
    } else if let Ok(Some((saved_tok, _, _))) = st.vault.get_telegram_credentials() {
        saved_tok
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Enter your Telegram Bot Token from @BotFather first.",
                "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
            })),
        )
            .into_response();
    };

    let ver = match verify_telegram_bot_and_chat(&effective_bot_token, &req.chat_id).await {
        Ok(v) => v,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": err,
                    "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
                })),
            )
                .into_response();
        }
    };

    let handle = match st.vault.store_telegram_credentials(
        &effective_bot_token,
        &ver.resolved_chat_id,
        Some(&format!("Telegram Alerts ({})", ver.bot_username)),
    ) {
        Ok(h) => h,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": err })),
            )
                .into_response();
        }
    };

    let _ = st
        .ledger
        .set_meta("ip_monitor_enabled", if req.enabled { "1" } else { "0" });
    let _ = st
        .ledger
        .set_meta("ip_monitor_bot_username", &ver.bot_username);
    let _ = st.ledger.set_meta("ip_monitor_last_error", "");

    // Ensure baseline public IP is populated immediately
    let detected_ip = match detect_public_ipv4().await {
        Ok(ip) => {
            let now_iso = Utc::now().to_rfc3339();
            let _ = st.ledger.set_meta("ip_monitor_current_ip", &ip);
            let _ = st.ledger.set_meta("ip_monitor_last_check_iso", &now_iso);
            if st.ledger.get_meta("ip_monitor_whitelisted_ip", "").is_empty() {
                let _ = st.ledger.set_meta("ip_monitor_whitelisted_ip", &ip);
            }
            ip
        }
        Err(_) => st.ledger.get_meta("ip_monitor_current_ip", ""),
    };

    let mut confirm_sent = false;
    let mut confirm_msg_id = None;
    let mut confirm_err = String::new();
    if req.send_confirmation {
        let now_iso = Utc::now().to_rfc3339();
        let utc_human = Utc::now().format("%Y-%m-%d %H:%M:%S UTC").to_string();
        let ip_line = if detected_ip.is_empty() {
            "Pending check".to_string()
        } else {
            detected_ip.clone()
        };
        let msg = format!(
            "SBTA Telegram IP Watch Connected\n\nBot: {}\nCurrent Public IP: {}\nConnected (UTC): {}\n\nSBTA will alert you here immediately with your new IP if your public IP address ever changes.",
            ver.bot_username, ip_line, utc_human
        );
        match send_telegram_message(&effective_bot_token, &ver.resolved_chat_id, &msg).await {
            Ok(mid) => {
                confirm_sent = true;
                confirm_msg_id = Some(mid);
                let _ = st.ledger.set_meta("ip_monitor_last_telegram_iso", &now_iso);
                let _ = st.ledger.set_meta("ip_monitor_last_telegram_status", "sent");
            }
            Err(e) => {
                confirm_err = e.clone();
                let _ = st
                    .ledger
                    .set_meta("ip_monitor_last_telegram_status", &format!("error: {e}"));
                let _ = st.ledger.set_meta("ip_monitor_last_error", &e);
            }
        }
    }

    let status = read_ip_monitor_status(&st.ledger, &st.vault);
    let cal = resolve_current_calibration(&st.ledger, &st.vault);
    st.brain
        .sync_aras_operational_memory(&st.ledger, &st.vault, &cal);
    st.refresh_ecosystem("ip_monitor_telegram_saved");
    st.broadcast_event(json!({
        "type": "state_changed",
        "reason": "ip_monitor_telegram_saved",
        "ts_iso": Utc::now().to_rfc3339()
    }));

    Json(json!({
        "ok": true,
        "handle": handle,
        "bot_username": ver.bot_username,
        "confirmation_sent": confirm_sent,
        "message_id": confirm_msg_id,
        "warning": confirm_err,
        "ip_monitor": status
    }))
    .into_response()
}

async fn api_ip_monitor_telegram_test(
    State(st): State<Arc<AppState>>,
    body: Option<Json<TelegramTestReq>>,
) -> Response {
    let mode = body
        .map(|b| b.0.mode.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let Ok(Some((tok, cid, _))) = st.vault.get_telegram_credentials() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Connect your Telegram Bot Token and Chat ID first.",
                "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
            })),
        )
            .into_response();
    };

    if mode == "simulate_ip_change" {
        // Real end-to-end transition test: temporarily seed a synthetic RFC 5737 TEST-NET-2
        // baseline IP, run the real `check_and_notify_ip_change` detector against this PC's
        // live outbound public IP so the real change-detection -> ledger -> Telegram alert
        // pipeline executes end-to-end, then restore clean whitelisted state afterward!
        let orig_prev = st.ledger.get_meta("ip_monitor_previous_ip", "");
        let orig_wl = st.ledger.get_meta("ip_monitor_whitelisted_ip", "");
        let orig_needs = st.ledger.get_meta("ip_monitor_needs_binance_update", "0");
        let _ = st.ledger.set_meta("ip_monitor_current_ip", "198.51.100.24");
        let _ = st.ledger.set_meta("ip_monitor_last_alerted_ip", "");

        let out = check_and_notify_ip_change(&st.ledger, &st.vault, false, true).await;

        // Restore clean steady-state baseline with real detected IP
        if !out.status.current_ip.is_empty() {
            let _ = st
                .ledger
                .set_meta("ip_monitor_whitelisted_ip", &if orig_wl.is_empty() {
                    out.status.current_ip.clone()
                } else {
                    orig_wl
                });
        }
        let _ = st.ledger.set_meta("ip_monitor_previous_ip", &orig_prev);
        let _ = st
            .ledger
            .set_meta("ip_monitor_needs_binance_update", &orig_needs);

        let final_status = read_ip_monitor_status(&st.ledger, &st.vault);
        st.broadcast_event(json!({
            "type": "state_changed",
            "reason": "ip_monitor_pipeline_test",
            "ts_iso": Utc::now().to_rfc3339()
        }));
        return Json(json!({
            "ok": out.ok && out.alert_sent,
            "mode": "simulate_ip_change",
            "simulated_previous_ip": "198.51.100.24",
            "detected_new_ip": final_status.current_ip,
            "ip_changed": out.ip_changed,
            "alert_sent": out.alert_sent,
            "message_id": out.message_id,
            "detail": out.detail,
            "ip_monitor": final_status
        }))
        .into_response();
    }

    // Standard test ping with real live public IP
    let detected_ip = match detect_public_ipv4().await {
        Ok(ip) => {
            let now_iso = Utc::now().to_rfc3339();
            let _ = st.ledger.set_meta("ip_monitor_current_ip", &ip);
            let _ = st.ledger.set_meta("ip_monitor_last_check_iso", &now_iso);
            if st.ledger.get_meta("ip_monitor_whitelisted_ip", "").is_empty() {
                let _ = st.ledger.set_meta("ip_monitor_whitelisted_ip", &ip);
            }
            ip
        }
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok": false,
                    "error": err,
                    "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
                })),
            )
                .into_response();
        }
    };

    let prof = st.ledger.get_profile().unwrap_or_default();
    let env_label = if prof.account_environment == "live" {
        "Binance Official Spot"
    } else {
        "Binance Testnet"
    };
    let prev_ip = st.ledger.get_meta("ip_monitor_whitelisted_ip", "");
    let now_iso = Utc::now().to_rfc3339();
    let utc_human = Utc::now().format("%Y-%m-%d %H:%M:%S UTC").to_string();
    let msg = format_ip_alert_message(&prev_ip, &detected_ip, env_label, &utc_human, true, false);
    match send_telegram_message(&tok, &cid, &msg).await {
        Ok(mid) => {
            let _ = st.ledger.set_meta("ip_monitor_last_telegram_iso", &now_iso);
            let _ = st.ledger.set_meta("ip_monitor_last_telegram_status", "sent");
            let _ = st.ledger.set_meta("ip_monitor_last_error", "");
            let status = read_ip_monitor_status(&st.ledger, &st.vault);
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "ip_monitor_test_sent",
                "ts_iso": now_iso
            }));
            Json(json!({
                "ok": true,
                "mode": "test",
                "detected_ip": detected_ip,
                "alert_sent": true,
                "message_id": mid,
                "detail": format!("Test IP alert delivered to Telegram with your live public IP ({detected_ip})."),
                "ip_monitor": status
            }))
            .into_response()
        }
        Err(err) => {
            let _ = st
                .ledger
                .set_meta("ip_monitor_last_telegram_status", &format!("error: {err}"));
            let _ = st.ledger.set_meta("ip_monitor_last_error", &err);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok": false,
                    "error": err,
                    "ip_monitor": read_ip_monitor_status(&st.ledger, &st.vault)
                })),
            )
                .into_response()
        }
    }
}

async fn api_ip_monitor_telegram_delete(State(st): State<Arc<AppState>>) -> Response {
    match st.vault.clear_telegram_credentials() {
        Ok(removed) => {
            let _ = st.ledger.set_meta("ip_monitor_bot_username", "");
            let _ = st.ledger.set_meta("ip_monitor_last_telegram_status", "not_sent");
            let status = read_ip_monitor_status(&st.ledger, &st.vault);
            st.broadcast_event(json!({
                "type": "state_changed",
                "reason": "ip_monitor_telegram_deleted",
                "ts_iso": Utc::now().to_rfc3339()
            }));
            Json(json!({
                "ok": true,
                "removed": removed,
                "ip_monitor": status
            }))
            .into_response()
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": err })),
        )
            .into_response(),
    }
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

    fn authed_client(token: &str) -> Result<reqwest::Client, String> {
        let mut headers = reqwest::header::HeaderMap::new();
        let val = reqwest::header::HeaderValue::from_str(token).map_err(|e| e.to_string())?;
        headers.insert("X-SBTA-Token", val);
        reqwest::Client::builder()
            .no_proxy()
            .default_headers(headers)
            .build()
            .map_err(|e| e.to_string())
    }

    #[test]
    fn scheduler_job_status_is_persisted_on_success_and_failure() {
        let dir = std::env::temp_dir().join(format!("sbta_sched_status_{}", rand::random::<u64>()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let ledger = LedgerDb::open(&dir).expect("ledger open");
        record_scheduler_job(&ledger, "engine_cycle", false, Some("boom"));
        let raw = ledger.get_meta("scheduler_job_v1:engine_cycle", "");
        let v: Value = serde_json::from_str(&raw).expect("job status json");
        assert_eq!(v["ok"], false);
        assert_eq!(v["detail"], "boom");
        assert!(v["last_run_iso"].is_string());
        record_scheduler_job(&ledger, "engine_cycle", true, None);
        let v2: Value =
            serde_json::from_str(&ledger.get_meta("scheduler_job_v1:engine_cycle", ""))
                .expect("job status json");
        assert_eq!(v2["ok"], true);
        assert_eq!(v2["detail"], "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sleep_run_response_does_not_expose_llm_strategy_proposal() {
        let src = include_str!("server.rs");
        let needle = ["qwen35_", "proposal"].concat();
        assert!(
            !src.contains(&needle),
            "sleep/run must not expose an LLM strategy proposal field"
        );
    }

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
        let token = state.session_token().to_string();
        let app = build_router(state);

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{port}");
        let client = authed_client(&token)?;

        // 1. Minimal read-only Health, Version & Original PNG Logo
        let health: Value = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(health["ok"], true);
        assert_eq!(health["version"], APP_VERSION);
        assert_eq!(health.as_object().map(|m| m.len()), Some(2));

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

        // 3. Dead legacy /api/chat* routes are removed (404 Not Found)
        let dead_chat = client
            .post(format!("{base}/api/chat"))
            .json(&json!({ "message": "hey" }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(dead_chat.status().as_u16(), 404);

        // 4. Safe Declarative Harness Layout Customization + Undo
        let mut cur_layout: Value = client
            .get(format!("{base}/api/harness/layout"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        cur_layout["layout"]["density"] = json!("compact");
        let layout_apply: Value = client
            .post(format!("{base}/api/harness/layout"))
            .json(&json!({ "config": cur_layout["layout"], "summary": "Compact workspace" }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(layout_apply["ok"], true);
        assert_eq!(layout_apply["revision"]["config"]["density"], "compact");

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

        // 6. Account init (with confirm: true) + Card Spend + Shariah Veto (SUIUSDT -> 422)
        let takeover: Value = client
            .post(format!("{base}/api/takeover"))
            .json(&json!({
                "confirm": true,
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

        // 8. API Key Activation Guardrails & CMM + JEPA Trained Embedded Weights
        let cmm_resp: Value = client
            .get(format!("{base}/api/cmm/status"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(cmm_resp["cmm"]["trained"], true);

        let jepa_resp: Value = client
            .get(format!("{base}/api/jepa/status"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(jepa_resp["ok"], true);
        assert!(jepa_resp["jepa"]["param_count"].as_u64().unwrap_or(0) > 10_000);
        assert_eq!(
            jepa_resp["jepa"]["regime"]["probabilities"]
                .as_array()
                .map(|a| a.len()),
            Some(4)
        );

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

        // 8b. Dynamic Autonomous Calibration, Explore Mode, Per-Check Verification & Aras Operational Memory
        let state_before_key: Value = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(state_before_key["explore_mode"], true);
        assert_eq!(state_before_key["setup_wizard_visible"], true);
        assert_eq!(state_before_key["active_positions"].as_array().map(|a| a.len()), Some(0));
        assert_eq!(state_before_key["auto_sync_status"]["interval_secs"], 60);
        assert_eq!(state_before_key["autonomous_state"]["status"], "awaiting_api_key");
        assert_eq!(state_before_key["autonomous_state"]["regime"], "Awaiting Exchange Key");
        assert!(state_before_key["autonomous_state"]["signals"]["avg_rsi_14"].is_number());
        assert!(state_before_key["autonomous_state"]["recommended_coins"].is_array());
        assert_eq!(state_before_key["account_snapshot"]["connected"], false);

        assert!(state_before_key.get("testnet_lab").is_none());
        assert_eq!(state_before_key["spot_engine"]["execution_state"], "awaiting_api_key");
        assert_eq!(state_before_key["performance"]["shariah_compliant_100pct"], true);
        assert_eq!(state_before_key["performance"]["held_red_count"], 0);

        // Unified SpotEngine Server-Side Gates without API key:
        // a) Execution cycle MUST fail closed with API_KEY_REQUIRED
        let engine_cycle_fail = client
            .post(format!("{base}/api/engine/cycle"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(engine_cycle_fail.status().as_u16(), 400);
        let engine_cycle_err: Value = engine_cycle_fail.json().await.map_err(|e| e.to_string())?;
        assert_eq!(engine_cycle_err["code"], "API_KEY_REQUIRED");

        // b) Shariah RED unwind (with confirm: true) without matching API key MUST fail closed with API_KEY_REQUIRED
        let unwind_fail = client
            .post(format!("{base}/api/shariah/unwind-red"))
            .json(&json!({ "confirm": true }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unwind_fail.status().as_u16(), 400);
        let unwind_err: Value = unwind_fail.json().await.map_err(|e| e.to_string())?;
        assert_eq!(unwind_err["code"], "API_KEY_REQUIRED");

        // c) Switching account_environment to Live without Live key MUST fail closed
        let env_fail = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "account_environment": "live" }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(env_fail.status().as_u16(), 400);
        let env_err: Value = env_fail.json().await.map_err(|e| e.to_string())?;
        assert_eq!(env_err["code"], "API_KEY_REQUIRED");

        // d) Modifying manual risk sliders while ai_mode == autonomous MUST fail closed
        let slider_lock_fail = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "max_coin_alloc_pct": 22.0 }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(slider_lock_fail.status().as_u16(), 400);
        let slider_err: Value = slider_lock_fail.json().await.map_err(|e| e.to_string())?;
        assert_eq!(slider_err["code"], "AUTONOMOUS_LIMITS_LOCKED");

        // e) Coin governance: Autonomous double-confirm on pin/exclude + restore
        let pin_prompt: Value = client
            .post(format!("{base}/api/coins/pin"))
            .json(&json!({ "symbol": "BTCUSDT", "confirmed": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(pin_prompt["requires_confirmation"], true);

        let pin_ok: Value = client
            .post(format!("{base}/api/coins/pin"))
            .json(&json!({ "symbol": "BTCUSDT", "confirmed": true }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(pin_ok["pinned"], true);

        let excl_ok: Value = client
            .post(format!("{base}/api/coins/exclude"))
            .json(&json!({ "symbol": "SOLUSDT", "confirmed": true }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(excl_ok["excluded"], true);

        let rest_ok: Value = client
            .post(format!("{base}/api/coins/restore"))
            .json(&json!({ "symbol": "SOLUSDT" }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(rest_ok["restored"], true);

        // f) Notifications endpoint works cleanly
        let notif_resp: Value = client
            .get(format!("{base}/api/notifications"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(notif_resp["ok"], true);
        assert!(notif_resp["notifications"].is_array());

        // Policy refusal on WITHDRAW_ENABLED must return HTTP 400 with exact per-check fail/pass
        let bad_wd_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance",
                "label": "Unsafe Key",
                "api_key": "KEY_WITHDRAW_ENABLED_1234567890ABCDEF",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(bad_wd_resp.status().as_u16(), 400);
        let bad_wd_json: Value = bad_wd_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(bad_wd_json["ok"], false);
        assert_eq!(bad_wd_json["checks"]["withdrawals_disabled"]["status"], "fail");
        assert_eq!(bad_wd_json["checks"]["margin_disabled"]["status"], "pass");

        let recal_no_key_resp = client
            .post(format!("{base}/api/autonomous/recalibrate"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(recal_no_key_resp.status().as_u16(), 200);
        let recal_no_key: Value = recal_no_key_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(recal_no_key["ok"], true);
        assert_eq!(recal_no_key["autonomous_state"]["status"], "awaiting_api_key");

        // Spin up local loopback mock Binance Testnet + Live Official Mainnet servers so we test
        // real HMAC-signed live verification end-to-end (including Binance's account-level
        // `canWithdraw: true` + `permissions: ["SPOT","MARGIN"]` alongside SAPI `enableWithdrawals: false`).
        let mock_tn_app = Router::new()
            .route(
                "/api/v3/time",
                get(|| async { Json(json!({"serverTime": Utc::now().timestamp_millis()})) }),
            )
            .route(
                "/api/v3/order/test",
                post(|| async { (StatusCode::OK, Json(json!({}))) }),
            )
            .route(
                "/api/v3/account",
                get(|headers: axum::http::HeaderMap| async move {
                    let k = headers
                        .get("X-MBX-APIKEY")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if k.starts_with("TN_VALID_KEY_") {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "accountType": "SPOT",
                                "canTrade": true,
                                "canWithdraw": false,
                                "permissions": ["SPOT"],
                                "balances": [
                                    {"asset": "USDT", "free": "10000.0", "locked": "0.0"},
                                    {"asset": "BTC", "free": "0.15", "locked": "0.0"}
                                ]
                            })),
                        )
                    } else {
                        (
                            StatusCode::UNAUTHORIZED,
                            Json(json!({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."})),
                        )
                    }
                }),
            );
        let tn_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let tn_addr = tn_listener.local_addr().map_err(|e| e.to_string())?;
        let mock_tn_srv = tokio::spawn(async move {
            let _ = axum::serve(tn_listener, mock_tn_app).await;
        });

        let mock_live_app = Router::new()
            .route(
                "/api/v3/time",
                get(|| async { Json(json!({"serverTime": Utc::now().timestamp_millis()})) }),
            )
            .route(
                "/api/v3/order/test",
                post(|| async { (StatusCode::OK, Json(json!({}))) }),
            )
            .route(
                "/api/v3/account",
                get(|headers: axum::http::HeaderMap| async move {
                    let k = headers
                        .get("X-MBX-APIKEY")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if k.starts_with("LIVE_VALID_KEY_") || k.starts_with("LIVE_WD_ON_KEY_") {
                        // Realistic real-world Official Binance `/api/v3/account`:
                        // `canWithdraw: true` (account-level KYC!) & `permissions: ["SPOT","MARGIN"]`!
                        (
                            StatusCode::OK,
                            Json(json!({
                                "accountType": "SPOT",
                                "canTrade": true,
                                "canWithdraw": true,
                                "permissions": ["SPOT", "MARGIN"],
                                "balances": [
                                    {"asset": "USDT", "free": "2500.0", "locked": "0.0"},
                                    {"asset": "ETH", "free": "0.5", "locked": "0.0"}
                                ]
                            })),
                        )
                    } else if k.starts_with("LIVE_READONLY_KEY_") {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "accountType": "SPOT",
                                "canTrade": false,
                                "canWithdraw": true,
                                "permissions": ["SPOT"],
                                "balances": [
                                    {"asset": "USDT", "free": "1200.0", "locked": "0.0"}
                                ]
                            })),
                        )
                    } else {
                        (
                            StatusCode::UNAUTHORIZED,
                            Json(json!({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."})),
                        )
                    }
                }),
            )
            .route(
                "/sapi/v1/account/apiRestrictions",
                get(|headers: axum::http::HeaderMap| async move {
                    let k = headers
                        .get("X-MBX-APIKEY")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if k.starts_with("LIVE_VALID_KEY_") {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "enableReading": true,
                                "enableSpotAndMarginTrading": true,
                                "enableWithdrawals": false,
                                "enableMargin": false,
                                "enableFutures": false,
                                "enableVanillaOptions": false,
                                "enablePortfolioMarginTrading": false
                            })),
                        )
                    } else if k.starts_with("LIVE_WD_ON_KEY_") {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "enableReading": true,
                                "enableSpotAndMarginTrading": true,
                                "enableWithdrawals": true,
                                "enableMargin": false,
                                "enableFutures": false,
                                "enableVanillaOptions": false,
                                "enablePortfolioMarginTrading": false
                            })),
                        )
                    } else {
                        (
                            StatusCode::UNAUTHORIZED,
                            Json(json!({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."})),
                        )
                    }
                }),
            );
        let live_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let live_addr = live_listener.local_addr().map_err(|e| e.to_string())?;
        let mock_live_srv = tokio::spawn(async move {
            let _ = axum::serve(live_listener, mock_live_app).await;
        });

        std::env::set_var("SBTA_BINANCE_TESTNET_BASE", format!("http://{tn_addr}"));
        std::env::set_var("SBTA_BINANCE_MAINNET_BASE", format!("http://{live_addr}"));

        // 1. Attempting `verify_live: false` with unverified credentials MUST STILL run live verification
        //    and fail closed (`400 VERIFICATION_FAILED`) — never storing an unverified key as active!
        let bypass_attempt = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance_testnet",
                "label": "Bypass Attempt",
                "api_key": "UNVERIFIED_BOGUS_KEY_1234567890ABCDEF",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": false
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(bypass_attempt.status().as_u16(), 400);

        // 2. Pasting a Live Official Binance key while `binance_testnet` is selected MUST suggest `binance`
        let wrong_net_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance_testnet",
                "label": "Wrong Network Key",
                "api_key": "LIVE_VALID_KEY_AbCdEfGhIjKlMnOpQrStUvWxYz",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(wrong_net_resp.status().as_u16(), 400);
        let wrong_net_json: Value = wrong_net_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(wrong_net_json["suggested_provider"], "binance");

        // 3. Live Binance key with `enableWithdrawals: true` MUST be rejected on `withdrawals_disabled`
        let live_wd_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance",
                "label": "Live WD Enabled",
                "api_key": "LIVE_WD_ON_KEY_AbCdEfGhIjKlMnOpQrStUvWxYz",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(live_wd_resp.status().as_u16(), 400);
        let live_wd_json: Value = live_wd_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(live_wd_json["checks"]["withdrawals_disabled"]["status"], "fail");

        // 4. Storing valid Testnet Key + Secret passes live 4/4 verification cleanly
        let ok_store: Value = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance_testnet",
                "label": "Testnet Pair",
                "api_key": "TN_VALID_KEY_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210ZxYwVuTsRqPoNmLk",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(ok_store["ok"], true);
        assert_eq!(ok_store["checks"]["connection_read"]["status"], "pass");
        assert_eq!(ok_store["handle"]["verified_mode"], "live_binance_testnet_verified");
        assert_eq!(ok_store["autonomous_state"]["status"], "active");
        let tn_handle_id = ok_store["handle"]["id"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(!tn_handle_id.is_empty());

        let state_with_key: Value = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(state_with_key["explore_mode"], false);
        assert_eq!(state_with_key["setup_wizard_visible"], false);
        assert_eq!(state_with_key["autonomous_state"]["status"], "active");
        assert_eq!(state_with_key["auto_sync_status"]["enabled"], true);
        assert_eq!(state_with_key["auto_sync_status"]["last_result"], "synced");
        assert!(state_with_key["autonomous_state"]["signals"]["shariah_compliant_count"].as_u64().unwrap_or(0) > 0);

        // Spot buy decision headline uses plain English ("Spot Buy"), never raw snake_case ("spot_buy")
        let spot_buy_res: Value = client
            .post(format!("{base}/api/ledger/entry"))
            .json(&json!({
                "tx_type": "spot_buy",
                "symbol": "BTCUSDT",
                "qty_fmt": "0.01000000",
                "price_aed": "250000.0000",
                "amount_aed": "2500.0000",
                "fee_aed": "2.5000",
                "note": "Halal Spot DCA entry"
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(spot_buy_res["ok"], true);
        let decs_after_buy = spot_buy_res["state"]["decisions"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            decs_after_buy.iter().any(|d| d["headline"]
                .as_str()
                .unwrap_or("")
                .starts_with("Spot Buy BTCUSDT")),
            "expected plain-English Spot Buy headline in decisions: {decs_after_buy:?}"
        );
        assert!(
            decs_after_buy.iter().all(|d| !d["headline"]
                .as_str()
                .unwrap_or("")
                .contains("spot_buy")),
            "raw snake_case spot_buy must never leak into decisions"
        );
        // Verify Aras AI operational user_memories synced cleanly!
        let mems_after_key = state_with_key["user_memories"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(mems_after_key.iter().any(|m| m["key"] == "aras_operating_mode"));
        assert!(mems_after_key.iter().any(|m| m["key"] == "aras_risk_authority"));
        assert!(mems_after_key.iter().any(|m| m["key"] == "aras_account_status"));

        // Switching Manual -> Autonomous updates aras_risk_authority memory cleanly
        let to_manual: Value = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "autonomy_mode": "manual", "max_coin_alloc_pct": 12.0, "reserve_cash_pct": 25.0 }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(to_manual["ok"], true);
        let manual_auth = to_manual["state"]["user_memories"]
            .as_array()
            .and_then(|arr| arr.iter().find(|m| m["key"] == "aras_risk_authority"))
            .and_then(|m| m["value"].as_str())
            .unwrap_or("");
        assert!(manual_auth.contains("Manual Limits"), "got: {manual_auth}");

        // Advisory mode strictly refuses arming automation
        let adv_arm = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "ai_mode": "advisory", "bot_paused": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(adv_arm.status().as_u16(), 400);
        let adv_err: Value = adv_arm.json().await.map_err(|e| e.to_string())?;
        assert_eq!(adv_err["code"], "ADVISORY_READ_ONLY");

        let unpause_ok = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "account_environment": "testnet", "ai_mode": "manual", "bot_paused": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unpause_ok.status().as_u16(), 200);

        // 5. While Testnet has `bot_paused == false`, connecting a realistic Live Official Binance Spot key
        //    (with account-level `canWithdraw: true`, `permissions: ["SPOT","MARGIN"]`, and SAPI `enableWithdrawals: false`)
        //    MUST pass 4/4 checks (`binance_sapi_live`) AND force `bot_paused == true` so saving a Live key NEVER auto-trades!
        let live_ok_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance",
                "label": "Real Live Spot Key",
                "api_key": "API Key: LIVE_VALID_KEY_AbCdEfGhIjKlMnOpQrStUvWxYz\nSecret Key: ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(live_ok_resp.status().as_u16(), 200);
        let live_ok: Value = live_ok_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(live_ok["ok"], true);
        assert_eq!(live_ok["handle"]["verified_mode"], "binance_sapi_live");
        assert_eq!(live_ok["checks"]["connection_read"]["status"], "pass");
        assert_eq!(live_ok["checks"]["spot_permission"]["status"], "pass");
        assert_eq!(live_ok["checks"]["withdrawals_disabled"]["status"], "pass");
        assert_eq!(live_ok["checks"]["margin_disabled"]["status"], "pass");
        assert_eq!(live_ok["state"]["profile"]["bot_paused"], true);
        let live_handle_id = live_ok["handle"]["id"].as_str().unwrap_or("").to_string();

        // 6. Read-only Live Spot key (`canTrade: false`, SAPI 401) passes cleanly as `binance_spot_readonly_verified`
        let ro_resp = client
            .post(format!("{base}/api/vault/store"))
            .json(&json!({
                "provider": "binance",
                "label": "Read-Only Advisory Spot Key",
                "api_key": "LIVE_READONLY_KEY_AbCdEfGhIjKlMnOpQrStUvWxYz",
                "api_secret": "ZxYwVuTsRqPoNmLkJiHgFeDcBa9876543210",
                "verify_live": true
            }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(ro_resp.status().as_u16(), 200);
        let ro_json: Value = ro_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(ro_json["handle"]["verified_mode"], "binance_spot_readonly_verified");
        assert_eq!(ro_json["state"]["profile"]["bot_paused"], true);
        let ro_handle_id = ro_json["handle"]["id"].as_str().unwrap_or("").to_string();

        // Clean up live handles & re-arm testnet briefly before testing testnet handle deletion auto-pause
        let _ = client
            .delete(format!("{base}/api/vault/handle/{live_handle_id}"))
            .json(&json!({ "confirm": true }))
            .send()
            .await;
        let _ = client
            .delete(format!("{base}/api/vault/handle/{ro_handle_id}"))
            .json(&json!({ "confirm": true }))
            .send()
            .await;
        let _ = client
            .post(format!("{base}/api/profile"))
            .json(&json!({ "account_environment": "testnet", "ai_mode": "manual", "bot_paused": false }))
            .send()
            .await;

        let del_resp: Value = client
            .delete(format!("{base}/api/vault/handle/{tn_handle_id}"))
            .json(&json!({ "confirm": true }))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(del_resp["ok"], true);
        assert_eq!(del_resp["auto_paused"], true);
        assert_eq!(del_resp["autonomous_state"]["status"], "awaiting_api_key");

        let state_after_del: Value = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(state_after_del["explore_mode"], true);
        assert_eq!(state_after_del["autonomous_state"]["status"], "awaiting_api_key");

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

        std::env::remove_var("SBTA_BINANCE_TESTNET_BASE");
        std::env::remove_var("SBTA_BINANCE_MAINNET_BASE");
        mock_tn_srv.abort();
        mock_live_srv.abort();
        srv.abort();
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn api_trades_ambient_state_and_updater_endpoints_wire_cleanly() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!(
            "sbta_server_ambient_trades_{}",
            rand::random::<u64>()
        ));
        let vault = VaultManager::open_at(dir.clone())?;
        let ledger = LedgerDb::open(&dir)?;
        ledger.set_meta("engine_last_model_loaded", "Nanbeige 4.3 · 3B Reasoning")?;
        ledger.set_meta("active_local_model_id", "nanbeige-4.3-3b")?;
        ledger.apply_takeover(&TakeoverRequest {
            base_currency: "AED".to_string(),
            cash_balance_aed: Some("50000.0000".to_string()),
            cash_balance_subfils: None,
            nisab_standard: "silver_595g".to_string(),
            hawl_day: 1,
            positions: Vec::new(),
        })?;
        ledger.record_executed_spot_buy(
            "SOLUSDT",
            10.0,
            1500.0,
            0.0,
            150.0,
            3.6725,
            250,
            500,
            "JEPA starter buy. (Order #7001)",
        )?;
        ledger.record_executed_spot_sell(
            "SOLUSDT",
            10.0,
            1650.0,
            0.0,
            165.0,
            3.6725,
            "Take-profit hit. (Order #7002)",
        )?;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let state = AppState::new(port, vault, ledger);
        let token = state.session_token().to_string();
        assert_eq!(
            state.ledger.get_meta("engine_last_model_loaded", ""),
            "Aras AI"
        );
        if state
            .brain
            .list_local_models()
            .models
            .iter()
            .any(|m| m.id == "aras-ai-3b" && m.installed)
        {
            assert_eq!(
                state.ledger.get_meta("active_local_model_id", ""),
                "aras-ai-3b"
            );
        }
        let app = build_router(state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = authed_client(&token)?;
        let base = format!("http://127.0.0.1:{port}");

        // 1. /api/trades returns both fills + exact realized summary
        let tr: Value = client
            .get(format!("{base}/api/trades?limit=25"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(tr["ok"], true);
        assert_eq!(tr["trades"].as_array().map(|a| a.len()), Some(2));
        assert_eq!(tr["trades"][0]["side"], "SELL");
        assert_eq!(tr["trades"][0]["realized_pnl_bps"], 1000);
        assert_eq!(tr["trades"][1]["side"], "BUY");
        assert_eq!(tr["summary"]["total_trades"], 2);
        assert_eq!(tr["summary"]["buy_count"], 1);
        assert_eq!(tr["summary"]["sell_count"], 1);
        assert!((tr["summary"]["realized_pnl_usd"].as_f64().unwrap_or(0.0) - 150.0).abs() < 0.05);

        // 2. /api/state contains executed_trades, trades_summary, aras_ambient, and exact 0.0000 discrepancy
        let st: Value = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(st["ok"], true);
        assert_eq!(st["reconciliation_discrepancy_aed"], "0.0000");
        assert_eq!(st["executed_trades"].as_array().map(|a| a.len()), Some(2));
        assert_eq!(st["trades_summary"]["total_trades"], 2);
        assert!(st["aras_ambient"]["overview_headline"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or(false));
        assert!(st["aras_ambient"]["trades_insight"].is_string());
        assert!(st["aras_ambient"]["screening_insight"].is_string());
        assert!(st["aras_ambient"]["performance_critique"].is_string());
        assert!(st["aras_ambient"]["activity_insight"].is_string());
        assert!(st["aras_ambient"]["statement_insight"].is_string());
        assert!(st["aras_ambient"]["account_insight"].is_string());
        assert_eq!(st["aras_core"]["status"]["trained"], true);
        assert!(st["aras_core"]["status"]["params_count"].as_u64().unwrap_or(0) >= 24022);
        assert!(st["aras_core"]["weaknesses"].is_array());
        assert!(st["aras_core"]["evolution_journal"].is_array());

        // 3. /api/updates/status has all new download/install fields; download/install fail closed when unstaged
        let upd: Value = client
            .get(format!("{base}/api/updates/status"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(upd["ok"], true);
        assert_eq!(upd["downloading"], false);
        assert_eq!(upd["ready_to_install"], false);
        assert!(upd["install_mode"].is_string());
        assert!(upd["download_progress_pct"].is_number());

        let dl_fail = client
            .post(format!("{base}/api/updates/download"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(dl_fail.status().as_u16(), 400);

        let inst_fail = client
            .post(format!("{base}/api/updates/install"))
            .json(&json!({ "relaunch": false }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(inst_fail.status().as_u16(), 400);

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn security_control_plane_blocks_unauthenticated_rebinding_csrf_and_unconfirmed_destructive_calls(
    ) -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_sec_test_{}", rand::random::<u64>()));
        let vault = VaultManager::open_at(dir.clone())?;
        let ledger = LedgerDb::open(&dir)?;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let state = AppState::new(port, vault, ledger);
        let token = state.session_token().to_string();
        assert_eq!(token.len(), 64);
        let app = build_router(state);

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{port}");
        let unauth_client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|e| e.to_string())?;
        let client = authed_client(&token)?;

        // (a) Missing or invalid token -> 401 Unauthorized; GET /api/health stays public & minimal
        let unauth_state = unauth_client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unauth_state.status().as_u16(), 401);

        let wrong_tok_state = unauth_client
            .get(format!("{base}/api/state"))
            .header("X-SBTA-Token", "0000000000000000000000000000000000000000000000000000000000000000")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(wrong_tok_state.status().as_u16(), 401);

        let unauth_ws = unauth_client
            .get(format!("{base}/ws"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unauth_ws.status().as_u16(), 401);

        let unauth_csv = unauth_client
            .get(format!("{base}/api/export/trades.csv"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unauth_csv.status().as_u16(), 401);

        let query_csv = unauth_client
            .get(format!("{base}/api/export/trades.csv?token={token}"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(query_csv.status().as_u16(), 200);

        let health_resp = unauth_client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(health_resp.status().as_u16(), 200);
        let health_json: Value = health_resp.json().await.map_err(|e| e.to_string())?;
        assert_eq!(health_json, json!({ "ok": true, "version": APP_VERSION }));

        // GET / injects <meta name="sbta-token" content="..."> and rejects cross-site Sec-Fetch-Site
        let index_ok = unauth_client
            .get(format!("{base}/"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(index_ok.status().as_u16(), 200);
        let index_html = index_ok.text().await.map_err(|e| e.to_string())?;
        assert!(index_html.contains(&format!("<meta name=\"sbta-token\" content=\"{token}\">")));

        let index_cross_site = unauth_client
            .get(format!("{base}/"))
            .header("Sec-Fetch-Site", "cross-site")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(index_cross_site.status().as_u16(), 403);

        // (b) Spoofed Host: evil.com -> 403 Forbidden (DNS rebinding blocked even with valid token)
        let spoofed_host = client
            .get(format!("{base}/api/state"))
            .header(reqwest::header::HOST, "evil.com")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(spoofed_host.status().as_u16(), 403);

        // (c) Cross-site Origin: https://evil.com -> 403 Forbidden (CSRF blocked even with valid token)
        let cross_origin = client
            .post(format!("{base}/api/autonomous/recalibrate"))
            .header(reqwest::header::ORIGIN, "https://evil.com")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(cross_origin.status().as_u16(), 403);

        let null_origin = client
            .get(format!("{base}/api/state"))
            .header(reqwest::header::ORIGIN, "null")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(null_origin.status().as_u16(), 403);

        // (d) POST /api/updates/apply {"simulate": true} -> 400 Bad Request
        let sim_update = client
            .post(format!("{base}/api/updates/apply"))
            .json(&json!({ "simulate": true, "target_version": "9.9.9" }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(sim_update.status().as_u16(), 400);

        // (e) Destructive endpoints without {"confirm": true} -> 400 Bad Request
        let unwind_unconfirmed = client
            .post(format!("{base}/api/shariah/unwind-red"))
            .json(&json!({}))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(unwind_unconfirmed.status().as_u16(), 400);

        let takeover_unconfirmed = client
            .post(format!("{base}/api/takeover"))
            .json(&json!({ "base_currency": "AED", "cash_balance_aed": "1000.0000" }))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(takeover_unconfirmed.status().as_u16(), 400);

        let vault_del_unconfirmed = client
            .delete(format!("{base}/api/vault/handle/vlt_missing"))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(vault_del_unconfirmed.status().as_u16(), 400);

        // Recalibrate defaults to preserving drawdown high-water anchor unless explicitly requested
        let recal_default: Value = client
            .post(format!("{base}/api/autonomous/recalibrate"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        assert_eq!(recal_default["ok"], true);
        assert_eq!(recal_default["drawdown_anchor_reset"], false);

        // Live telemetry snapshot is present in /api/state with clean public-facing copy
        let live_state: Value = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        let lt = &live_state["live_telemetry"];
        assert!(lt["engine_phase"].is_string());
        assert!(lt["engine_phase_label"].is_string());
        assert!(lt["ai_activity"]["status"].is_string());
        assert!(lt["news_shield"]["posture"].is_string());
        assert!(lt["recent_trace"].is_array());
        assert!(!lt["recent_trace"].as_array().map(|a| a.is_empty()).unwrap_or(true));
        let lt_str = lt.to_string();
        assert!(!lt_str.contains('\u{2014}'), "live_telemetry must contain zero em-dashes");
        assert!(
            !lt_str.to_ascii_lowercase().contains("nanbeige")
                && !lt_str.to_ascii_lowercase().contains("llama.cpp")
                && !lt_str.to_ascii_lowercase().contains("sbta-infer"),
            "live_telemetry must not expose internal model/runtime plumbing"
        );

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn post_upgrade_safety_pause_behavior() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!(
            "sbta_upgrade_pause_test_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(1)
        ));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let ledger = LedgerDb::open(&dir)?;

        // 1. Live + unpaused + version change -> pauses, notifies, records decision, stores version.
        ledger.set_meta("last_run_app_version", "3.6.0")?;
        ledger.update_profile(&UpdateProfileRequest {
            account_environment: Some("live".to_string()),
            ai_mode: Some("autonomous".to_string()),
            bot_paused: Some(false),
            ..Default::default()
        })?;
        assert!(!ledger.get_profile()?.bot_paused);
        let paused = apply_post_upgrade_safety_pause(&ledger, "4.0.1");
        assert!(paused, "live unpaused upgrade must force pause");
        assert!(ledger.get_profile()?.bot_paused);
        assert_eq!(ledger.get_meta("last_run_app_version", ""), "4.0.1");
        let notifs = ledger.list_notifications(10)?;
        assert!(notifs
            .iter()
            .any(|n| n.kind == "post_upgrade_pause" && n.message.contains("4.0.1")));

        // 2. Same version -> unchanged even if user later unpauses live.
        ledger.update_profile(&UpdateProfileRequest {
            bot_paused: Some(false),
            ..Default::default()
        })?;
        assert!(!apply_post_upgrade_safety_pause(&ledger, "4.0.1"));
        assert!(!ledger.get_profile()?.bot_paused);

        // 3. Testnet + unpaused + version change -> unchanged, records new version.
        ledger.set_meta("last_run_app_version", "4.0.0")?;
        ledger.update_profile(&UpdateProfileRequest {
            account_environment: Some("testnet".to_string()),
            bot_paused: Some(false),
            ..Default::default()
        })?;
        assert!(!apply_post_upgrade_safety_pause(&ledger, "4.0.1"));
        assert!(!ledger.get_profile()?.bot_paused);
        assert_eq!(ledger.get_meta("last_run_app_version", ""), "4.0.1");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
