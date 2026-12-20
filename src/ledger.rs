//! SQLite WAL Ledger with PRAGMA user_version migrations + .bak pre-migration snapshots,
//! exact i64 minor units (10^-8 crypto satoshis, 10^-4 AED sub-fils), First-Run Account Takeover,
//! and Two-Layer Reconciler (exact 0.0000 AED discrepancy).

use crate::algo_evo::{compute_genome_crc32c, default_seed_genomes, AlgoGenome, EvolutionArchive};
use crate::binance::{BinanceAccountSnapshot, LiveTickerRow};
use crate::cmm::CmmRecurrentState;
use crate::jepa_core::{CausalHypothesis, JepaEvolutionReport, JepaRecurrentState};
use crate::money::{
    div_value_by_qty_subfils, format_sats, format_subfils, mul_qty_price_subfils,
    parse_aed_to_subfils, parse_qty_to_sats, SATS_PER_UNIT,
};
use crate::shariah::{
    base_asset, compute_zakat_with_options, default_four_source_seed, evaluate_pre_trade_veto,
    normalize_symbol, HalalTokenRow, PreTradeVetoRequest, PreTradeVetoResult, SeedAuditRow,
    UnwindEvent, ZakatSummary, DEFAULT_GOLD_AED_PER_G, DEFAULT_SILVER_AED_PER_G, HAWL_LUNAR_DAYS,
};
use chrono::{DateTime, Duration, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const TARGET_SCHEMA_VERSION: i32 = 16;
const RAW_CASH_ASSET_KEY: &str = "__CASH_USD__";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PendingFlowCandidate {
    network: String,
    sign: i8,
    usd: f64,
    first_seen_iso: String,
}

fn adjust_raw_exchange_balance_locked(
    tx: &rusqlite::Transaction<'_>,
    base_asset_name: &str,
    base_delta_sats: i64,
    cash_delta_usd: f64,
    now_iso: &str,
) {
    let active_net: String = tx
        .query_row(
            "SELECT v FROM app_meta WHERE k = 'active_exchange_network'",
            [],
            |r| r.get(0),
        )
        .optional()
        .ok()
        .flatten()
        .unwrap_or_default();
    if active_net.is_empty() {
        return;
    }
    let seeded_cnt: i64 = tx
        .query_row(
            "SELECT COUNT(*) FROM exchange_raw_balances WHERE network = ?1",
            params![active_net],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if seeded_cnt == 0 {
        return;
    }
    let asset_u = base_asset_name.trim().to_ascii_uppercase();
    if !asset_u.is_empty() && base_delta_sats != 0 {
        let cur: i64 = tx
            .query_row(
                "SELECT qty_sats FROM exchange_raw_balances WHERE network = ?1 AND asset = ?2",
                params![active_net, asset_u],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or(0);
        let next = cur.saturating_add(base_delta_sats).max(0);
        let _ = tx.execute(
            "INSERT INTO exchange_raw_balances(network, asset, qty_sats, updated_iso)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(network, asset) DO UPDATE SET qty_sats = excluded.qty_sats, updated_iso = excluded.updated_iso",
            params![active_net, asset_u, next, now_iso],
        );
    }
    let cash_delta_sats = (cash_delta_usd * SATS_PER_UNIT as f64).round() as i64;
    if cash_delta_sats != 0 {
        let cur_cash: i64 = tx
            .query_row(
                "SELECT qty_sats FROM exchange_raw_balances WHERE network = ?1 AND asset = ?2",
                params![active_net, RAW_CASH_ASSET_KEY],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or(0);
        let next_cash = cur_cash.saturating_add(cash_delta_sats).max(0);
        let _ = tx.execute(
            "INSERT INTO exchange_raw_balances(network, asset, qty_sats, updated_iso)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(network, asset) DO UPDATE SET qty_sats = excluded.qty_sats, updated_iso = excluded.updated_iso",
            params![active_net, RAW_CASH_ASSET_KEY, next_cash, now_iso],
        );
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatProviderConfig {
    pub mode: String,         // "builtin" | "custom"
    pub endpoint_url: String, // e.g. "http://127.0.0.1:11434/v1" or OpenAI-compatible base URL
    pub model_name: String,   // e.g. "llama3.1:8b"
    pub has_api_key: bool,    // true when encrypted custom_chat_llm key exists in Vault
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewJepaEfferenceEpisode {
    pub committed_iso: String,
    pub due_iso: String,
    pub symbol: String,
    pub horizon_sec: i64,
    pub horizon_hours: i64,
    pub chosen_action: String,
    pub entry_px_usd: f64,
    pub btc_entry_px_usd: f64,
    pub obs_json: String,
    pub regime_idx: i64,
    pub regime_label: String,
    pub pred_ret_bps: i64,
    pub pred_dd_bps: i64,
    pub pred_sigma_bps: i64,
    pub branches_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaEfferenceEpisodeRow {
    pub id: i64,
    pub committed_iso: String,
    pub due_iso: String,
    pub symbol: String,
    pub horizon_sec: i64,
    pub horizon_hours: i64,
    pub chosen_action: String,
    pub entry_px_usd: f64,
    pub btc_entry_px_usd: f64,
    pub obs_json: String,
    pub regime_idx: i64,
    pub regime_label: String,
    pub pred_ret_bps: i64,
    pub pred_dd_bps: i64,
    pub pred_sigma_bps: i64,
    pub branches_json: String,
    pub resolved: bool,
    pub resolved_iso: String,
    pub exit_px_usd: f64,
    pub btc_exit_px_usd: f64,
    pub realized_net_bps: i64,
    pub realized_dd_bps: i64,
    pub primary_mistake_factor: String,
    pub counterfactual_best_action: String,
    pub counterfactual_gain_bps: i64,
    pub plain_lesson: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaEvolutionLogRow {
    pub id: i64,
    pub ts_iso: String,
    pub generation: u64,
    pub promoted: bool,
    pub oos_net_bps: i64,
    pub incumbent_oos_bps: i64,
    pub passive_bh_bps: i64,
    pub skill_alpha_bps: i64,
    pub p_holm: f64,
    pub pairs_improved_pct: f64,
    pub latent_mse_before: f64,
    pub latent_mse_after: f64,
    pub summary_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotificationRow {
    pub id: i64,
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub message: String,
    pub amount_usd: f64,
    pub created_utc: String,
    pub read: bool,
    pub resolved: bool,
    pub resolution_kind: String,
    pub resolution_note: String,
    pub requires_prompt: bool,
    #[serde(default)]
    pub dedup_key: String,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub resolved_utc: String,
    #[serde(default)]
    pub updated_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserMemoryItem {
    pub id: i64,
    pub key: String,
    pub category: String,
    pub value: String,
    pub source: String,
    pub confidence: f64,
    pub updated_iso: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionView {
    pub symbol: String,
    pub qty_sats: i64,
    pub qty_fmt: String,
    pub avg_basis_subfils: i64,
    pub avg_basis_aed: String,
    pub market_price_subfils: i64,
    pub market_price_aed: String,
    pub value_subfils: i64,
    pub value_aed: String,
    pub pnl_subfils: i64,
    pub pnl_aed: String,
    pub oco_stop_subfils: i64,
    pub oco_stop_aed: String,
    pub oco_target_subfils: i64,
    pub oco_target_aed: String,
    pub open_buys_count: i64,
    pub halal_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerEntryView {
    pub id: i64,
    pub ts_iso: String,
    pub layer: String,
    pub tx_type: String,
    pub symbol: String,
    pub qty_sats: i64,
    pub qty_fmt: String,
    pub amount_subfils: i64,
    pub amount_aed: String,
    pub fee_subfils: i64,
    pub fee_aed: String,
    pub pnl_impact_subfils: i64,
    pub pnl_impact_aed: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationView {
    pub starting_capital_subfils: i64,
    pub starting_capital_aed: String,
    pub net_deposits_subfils: i64,
    pub net_deposits_aed: String,
    pub trading_pnl_subfils: i64,
    pub trading_pnl_aed: String,
    pub trading_capital_subfils: i64,
    pub trading_capital_aed: String,
    pub card_personal_outflows_subfils: i64,
    pub card_personal_outflows_aed: String,
    pub dust_sweeps_subfils: i64,
    pub dust_sweeps_aed: String,
    pub purification_owed_subfils: i64,
    pub purification_owed_aed: String,
    #[serde(default)]
    pub pending_unclassified_outflow_subfils: i64,
    #[serde(default)]
    pub pending_unclassified_outflow_aed: String,
    #[serde(default)]
    pub pending_unclassified_inflow_subfils: i64,
    #[serde(default)]
    pub pending_unclassified_inflow_aed: String,
    pub expected_total_equity_subfils: i64,
    pub expected_total_equity_aed: String,
    pub actual_total_equity_subfils: i64,
    pub actual_total_equity_aed: String,
    #[serde(default)]
    pub unreconciled_drift_subfils: i64,
    #[serde(default)]
    pub unreconciled_drift_aed: String,
    pub discrepancy_subfils: i64,
    pub discrepancy_aed: String,
    pub exact_match: bool,
    pub card_excluded_from_trading_pnl: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatementResponse {
    pub ok: bool,
    pub reconciliation: ReconciliationView,
    pub zakat: ZakatSummary,
    pub entries: Vec<LedgerEntryView>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageRow {
    pub id: i64,
    pub ts_iso: String,
    pub role: String,
    pub content: String,
    pub mode: String,
    pub model_used: String,
    pub redacted_secret_count: i64,
    pub vault_handles_created: Vec<String>,
    pub citations: Vec<Citation>,
    pub memo_bytes_written: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoSlotRow {
    pub slot_id: i64,
    pub ts_iso: String,
    pub rule_summary: String,
    pub umolt_iterations: i64,
    pub judge_score_bps: i64,
    pub crc32c_hex: String,
    pub verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepStatusView {
    pub total_slots: u64,
    pub verified_slots: u64,
    pub rejected_candidates: u64,
    pub web_bytes_saved_to_memo: u64,
    pub last_sleep_iso: String,
    pub last_judge_pass: bool,
    pub memo_crc32c_hex: String,
    pub active_news_regime: String,
    pub active_algorithms_count: u64,
    pub evolution_generation: i64,
    pub algorithms: Vec<AlgoGenome>,
    pub slots: Vec<MemoSlotRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditResponse {
    pub ok: bool,
    pub schedule: String,
    pub last_audit_iso: String,
    pub next_audit_iso: String,
    pub sources: Vec<String>,
    pub tokens: Vec<HalalTokenRow>,
    pub unwind_log: Vec<UnwindEvent>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TakeoverPositionInput {
    pub symbol: String,
    pub qty_fmt: Option<String>,
    pub qty_sats: Option<i64>,
    pub avg_basis_aed: Option<String>,
    pub avg_basis_subfils: Option<i64>,
    pub oco_stop_aed: Option<String>,
    pub oco_stop_subfils: Option<i64>,
    pub oco_target_aed: Option<String>,
    pub oco_target_subfils: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TakeoverRequest {
    #[serde(default = "default_currency")]
    pub base_currency: String,
    pub cash_balance_aed: Option<String>,
    pub cash_balance_subfils: Option<i64>,
    #[serde(default = "default_nisab")]
    pub nisab_standard: String,
    #[serde(default = "default_hawl_day")]
    pub hawl_day: u32,
    #[serde(default)]
    pub positions: Vec<TakeoverPositionInput>,
}

fn default_currency() -> String {
    "AED".to_string()
}
fn default_nisab() -> String {
    "silver_595g".to_string()
}
fn default_hawl_day() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct LedgerEntryRequest {
    pub tx_type: String,
    pub symbol: Option<String>,
    pub qty_fmt: Option<String>,
    pub qty_sats: Option<i64>,
    pub amount_aed: Option<String>,
    pub amount_subfils: Option<i64>,
    pub price_aed: Option<String>,
    pub price_subfils: Option<i64>,
    pub fee_aed: Option<String>,
    pub fee_subfils: Option<i64>,
    pub note: Option<String>,
    pub leverage: Option<f64>,
    pub is_short: Option<bool>,
    pub uses_riba: Option<bool>,
    pub price_drop_24h_pct: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ComplianceFlipRequest {
    pub symbol: String,
    pub simulated_exit_price_aed: Option<String>,
    pub simulated_exit_price_subfils: Option<i64>,
    pub mode: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AccountConfigRow {
    pub initialized: bool,
    pub base_currency: String,
    pub nisab_standard: String,
    pub hawl_day: u32,
    pub hawl_start_iso: String,
    pub starting_capital_subfils: i64,
    pub cash_balance_subfils: i64,
    pub purification_owed_subfils: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserProfile {
    pub onboarding_completed: bool,
    pub user_name: String,
    pub display_currency: String,
    pub theme_mode: String,
    pub execution_mode: String,
    #[serde(default = "default_autonomy_mode")]
    pub autonomy_mode: String,
    #[serde(default = "default_account_environment")]
    pub account_environment: String,
    #[serde(default = "default_ai_mode")]
    pub ai_mode: String,
    #[serde(default)]
    pub keep_awake_enabled: bool,
    #[serde(default = "default_auto_net_refresh")]
    pub auto_net_refresh_enabled: bool,
    pub bot_paused: bool,
    pub max_coin_alloc_pct: f64,
    pub daily_loss_stop_pct: f64,
    pub max_drawdown_pct: f64,
    pub reserve_cash_pct: f64,
    pub shariah_strictness: String,
    pub cycle_coins: Vec<String>,
    pub watchlist_coins: Vec<String>,
    #[serde(default)]
    pub pinned_coins: Vec<String>,
    #[serde(default)]
    pub excluded_coins: Vec<String>,
    #[serde(default)]
    pub manage_existing_holdings: bool,
    #[serde(default = "default_zakat_silver_aed_per_g")]
    pub zakat_silver_aed_per_g: f64,
    #[serde(default = "default_zakat_gold_aed_per_g")]
    pub zakat_gold_aed_per_g: f64,
    pub updated_iso: String,
}

fn default_zakat_silver_aed_per_g() -> f64 {
    DEFAULT_SILVER_AED_PER_G
}

fn default_zakat_gold_aed_per_g() -> f64 {
    DEFAULT_GOLD_AED_PER_G
}

fn default_autonomy_mode() -> String {
    "autonomous".to_string()
}

fn default_account_environment() -> String {
    "testnet".to_string()
}

fn default_ai_mode() -> String {
    "autonomous".to_string()
}

fn default_auto_net_refresh() -> bool {
    true
}

impl Default for UserProfile {
    fn default() -> Self {
        Self {
            onboarding_completed: false,
            user_name: String::new(),
            display_currency: "USD".to_string(),
            theme_mode: "dark".to_string(),
            execution_mode: "testnet".to_string(),
            autonomy_mode: "autonomous".to_string(),
            account_environment: "testnet".to_string(),
            ai_mode: "autonomous".to_string(),
            keep_awake_enabled: false,
            auto_net_refresh_enabled: true,
            bot_paused: true,
            max_coin_alloc_pct: 15.0,
            daily_loss_stop_pct: 2.5,
            max_drawdown_pct: 8.0,
            reserve_cash_pct: 20.0,
            shariah_strictness: "strict".to_string(),
            cycle_coins: vec![
                "BTCUSDT".to_string(),
                "ETHUSDT".to_string(),
                "SOLUSDT".to_string(),
                "ADAUSDT".to_string(),
            ],
            watchlist_coins: vec![
                "LINKUSDT".to_string(),
                "AVAXUSDT".to_string(),
                "DOTUSDT".to_string(),
                "HBARUSDT".to_string(),
            ],
            pinned_coins: Vec::new(),
            excluded_coins: Vec::new(),
            manage_existing_holdings: false,
            zakat_silver_aed_per_g: DEFAULT_SILVER_AED_PER_G,
            zakat_gold_aed_per_g: DEFAULT_GOLD_AED_PER_G,
            updated_iso: Utc::now().to_rfc3339(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct UpdateProfileRequest {
    pub onboarding_completed: Option<bool>,
    pub user_name: Option<String>,
    pub display_currency: Option<String>,
    pub theme_mode: Option<String>,
    pub execution_mode: Option<String>,
    pub autonomy_mode: Option<String>,
    pub account_environment: Option<String>,
    pub ai_mode: Option<String>,
    pub keep_awake_enabled: Option<bool>,
    pub auto_net_refresh_enabled: Option<bool>,
    pub bot_paused: Option<bool>,
    pub max_coin_alloc_pct: Option<f64>,
    pub daily_loss_stop_pct: Option<f64>,
    pub max_drawdown_pct: Option<f64>,
    pub reserve_cash_pct: Option<f64>,
    pub shariah_strictness: Option<String>,
    pub nisab_standard: Option<String>,
    pub hawl_day: Option<u32>,
    pub manage_existing_holdings: Option<bool>,
    pub zakat_silver_aed_per_g: Option<f64>,
    pub zakat_gold_aed_per_g: Option<f64>,
    pub cycle_coins: Option<Vec<String>>,
    pub watchlist_coins: Option<Vec<String>>,
    pub pinned_coins: Option<Vec<String>>,
    pub excluded_coins: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRow {
    pub id: i64,
    pub ts_iso: String,
    pub symbol: String,
    pub action: String,
    pub mode: String,
    pub headline: String,
    pub why_acted: String,
    pub what_aras_saw: String,
    pub guard_placed: String,
    pub risk_note: String,
    pub veto_code: String,
    pub latency_us: i64,
}

/// Input for one append-only unified life-log event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewLifeLogEvent {
    pub ts_iso: String,
    pub cycle_id: String,
    /// `decision_receipt` | `outcome` | `action` | `legacy_decision`
    pub kind: String,
    pub symbol: String,
    /// Canonical HOLD/SELL/BUY for receipts; action code (e.g. SPOT_BUY) for actions.
    pub action: String,
    pub model_version: String,
    pub parent_id: Option<i64>,
    /// ISO horizon maturity for decision receipts; empty otherwise.
    pub due_iso: String,
    /// Observed price at decision/outcome time (USD).
    pub price_usd: f64,
    pub payload_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifeLogEvent {
    pub id: i64,
    pub ts_iso: String,
    pub cycle_id: String,
    pub kind: String,
    pub symbol: String,
    pub action: String,
    pub model_version: String,
    pub parent_id: Option<i64>,
    pub due_iso: String,
    pub price_usd: f64,
    pub payload_json: String,
}

/// One `decision_receipt` event joined with its latest child `outcome` event (if resolved).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifeLogReceiptOutcome {
    pub receipt: LifeLogEvent,
    pub outcome: Option<LifeLogEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutedSpotTradeRow {
    pub id: i64,
    pub ts_iso: String,
    pub symbol: String,
    pub side: String,
    pub action_kind: String,
    pub qty: f64,
    pub qty_fmt: String,
    pub fill_price_usd: f64,
    pub notional_usd: f64,
    pub notional_subfils: i64,
    pub fee_usd: f64,
    pub realized_pnl_usd: Option<f64>,
    pub realized_pnl_bps: Option<i64>,
    pub halal_status: String,
    pub rationale: String,
    pub order_ref: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpotTradesSummary {
    pub total_trades: usize,
    pub buy_count: usize,
    pub sell_count: usize,
    pub realized_pnl_usd: f64,
    pub open_unrealized_pnl_usd: f64,
    pub net_total_pnl_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessLayoutConfig {
    pub overview_order: Vec<String>,
    pub hidden_cards: Vec<String>,
    pub density: String,
    pub accent_style: String,
    pub show_sparklines: bool,
    pub default_chart_range: String,
}

impl Default for HarnessLayoutConfig {
    fn default() -> Self {
        Self {
            overview_order: vec![
                "hero".to_string(),
                "capital_split".to_string(),
                "trades".to_string(),
                "positions".to_string(),
                "recent_decisions".to_string(),
            ],
            hidden_cards: Vec::new(),
            density: "comfortable".to_string(),
            accent_style: "minimal".to_string(),
            show_sparklines: true,
            default_chart_range: "1W".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessLayoutRevision {
    pub id: i64,
    pub ts_iso: String,
    pub summary: String,
    pub applied_by: String,
    pub config: HarnessLayoutConfig,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutflowReviewRow {
    pub id: i64,
    pub ledger_entry_id: i64,
    pub ts_iso: String,
    pub amount_subfils: i64,
    pub amount_aed: String,
    pub note: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquitySnapshotRow {
    pub id: i64,
    pub ts_iso: String,
    pub equity_usd: f64,
    pub btc_price_usd: f64,
    pub net_flow_usd: f64,
}

#[derive(Debug, Clone)]
pub enum SyncOrigin {
    PeriodicPoll,
    InitialKeyBind { key_fingerprint: String },
    PostInternalExecution { reason: &'static str },
}

#[derive(Debug, Clone, Default)]
struct LedgerFlowTotals {
    net_deposits: i64,
    card_outflows: i64,
    dust_sweeps: i64,
    realized_trading_pnl: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceSummary {
    pub ok: bool,
    pub has_history: bool,
    pub twr_pct: f64,
    pub btc_benchmark_pct: f64,
    pub max_drawdown_pct: f64,
    #[serde(default)]
    pub active_drawdown_pct: f64,
    pub total_decisions: i64,
    pub total_trades: i64,
    pub blocked_risks: i64,
    pub shariah_compliant_100pct: bool,
    #[serde(default)]
    pub held_red_count: i64,
    #[serde(default)]
    pub tradable_held_red_count: i64,
    #[serde(default)]
    pub quarantined_or_dust_red_count: i64,
    pub snapshots: Vec<EquitySnapshotRow>,
    pub weekly_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionMetaRow {
    pub symbol: String,
    pub anchor_px_usd: f64,
    pub peak_px_usd: f64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub scaled_half: bool,
    pub entry_btc_px: f64,
    pub algo_family: String,
    pub news_regime: String,
    pub next_move_if_up: String,
    pub next_move_if_down: String,
    pub opened_iso: String,
    pub updated_iso: String,
    #[serde(default)]
    pub sbta_managed_qty: f64,
    #[serde(default)]
    pub user_opted_in: bool,
    /// Execution sleeve assigned to this managed slice (`core` = longer holds / larger tickets,
    /// `fast` = fast-mover rotation / smaller tickets); empty = legacy adopted holding.
    #[serde(default)]
    pub sleeve: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceLesson {
    pub id: i64,
    pub ts_iso: String,
    pub symbol: String,
    pub news_regime: String,
    pub algo_family: String,
    pub trade_net_bps: i64,
    pub btc_beta_bps: i64,
    pub skill_alpha_bps: i64,
    pub verdict: String,
    pub lesson: String,
    #[serde(default)]
    pub sleeve: String,
    #[serde(default)]
    pub tag: String,
}

/// Recency-weighted realized skill prior for one coin x sleeve (or fallback bucket).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoinSkillPrior {
    pub samples: usize,
    pub weighted_alpha_bps: f64,
    pub win_rate: f64,
    /// Bounded conviction score in [-1, 1] consumed by sleeve ranking & sizing.
    pub score: f64,
}

/// Persistent learned coin priors derived from tagged `trade_experience` rows.
#[derive(Debug, Clone, Default)]
pub struct CoinLearningBook {
    pub by_symbol_sleeve: HashMap<(String, String), CoinSkillPrior>,
    pub by_symbol: HashMap<String, CoinSkillPrior>,
    pub by_sleeve: HashMap<String, CoinSkillPrior>,
}

impl CoinLearningBook {
    /// Uses symbol+sleeve prior when observed, else symbol-wide, else sleeve-wide, else neutral.
    pub fn prior_for(&self, symbol: &str, sleeve: &str) -> CoinSkillPrior {
        let sym = normalize_symbol(symbol);
        let slv = sleeve.trim().to_ascii_lowercase();
        self.by_symbol_sleeve
            .get(&(sym.clone(), slv.clone()))
            .or_else(|| self.by_symbol.get(&sym))
            .cloned()
            .or_else(|| self.by_sleeve.get(&slv).cloned())
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Default)]
struct CoinPriorAccum {
    weight_sum: f64,
    alpha_weighted_sum: f64,
    win_weighted_sum: f64,
    samples: usize,
}

impl CoinPriorAccum {
    fn add(&mut self, alpha_bps: f64, weight: f64) {
        if !(alpha_bps.is_finite() && weight.is_finite() && weight > 0.0) {
            return;
        }
        self.weight_sum += weight;
        self.alpha_weighted_sum += alpha_bps * weight;
        if alpha_bps > 0.0 {
            self.win_weighted_sum += weight;
        }
        self.samples += 1;
    }

    fn finish(&self) -> CoinSkillPrior {
        if self.weight_sum <= 1e-12 || self.samples == 0 {
            return CoinSkillPrior::default();
        }
        let mean_alpha = self.alpha_weighted_sum / self.weight_sum;
        let win_rate = (self.win_weighted_sum / self.weight_sum).clamp(0.0, 1.0);
        let score = (mean_alpha / 120.0).tanh().clamp(-1.0, 1.0);
        CoinSkillPrior {
            samples: self.samples,
            weighted_alpha_bps: mean_alpha,
            win_rate,
            score,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArasCoreWeaknessRow {
    pub id: i64,
    pub ts_iso: String,
    pub regime_label: String,
    pub slice_key: String,
    pub primary_cause: String,
    pub ev_gap_bps: f64,
    pub p_holm: f64,
    pub status: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArasCoreEvolutionRow {
    pub id: i64,
    pub ts_iso: String,
    pub generation: u32,
    pub candidate_name: String,
    pub loss_cause: String,
    pub promoted: bool,
    pub probation_active: bool,
    pub oos_delta_bps_day: f64,
    pub max_dd_delta_pct: f64,
    pub p_holm_max: f64,
    pub journal_entry: String,
}

pub struct LedgerDb {
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl LedgerDb {
    pub fn open(vault_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(vault_dir)
            .map_err(|e| format!("failed to ensure vault dir: {e}"))?;
        let db_path = vault_dir.join("ledger.sqlite3");
        let existed = db_path.exists()
            && fs::metadata(&db_path).map(|m| m.len() > 0).unwrap_or(false);

        let conn = Connection::open(&db_path)
            .map_err(|e| format!("failed to open SQLite ledger {}: {e}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| format!("failed to configure SQLite WAL: {e}"))?;

        let current_ver: i32 = conn
            .query_row("PRAGMA user_version;", [], |row| row.get(0))
            .map_err(|e| format!("failed to read PRAGMA user_version: {e}"))?;

        if current_ver < TARGET_SCHEMA_VERSION {
            if existed && current_ver > 0 {
                let bak = vault_dir.join("ledger.sqlite3.bak");
                let _ = rotate_and_copy_backup(&conn, &db_path, &bak);
            }
            run_migrations(&conn, current_ver)?;
        }

        let db = Self {
            db_path,
            conn: Mutex::new(conn),
        };
        db.seed_defaults_if_empty()?;
        db.repair_full_ledger_sums_if_needed()?;
        db.backfill_executed_spot_trades_if_empty()?;
        db.backfill_life_log_from_decisions_if_empty()?;
        Ok(db)
    }

    /// Idempotent one-time reconciliation upgrade when switching statement/sync sums from
    /// legacy `LIMIT 200` to full-history SQL aggregation across all `ledger_entries`.
    /// Preserves exact `0.0000` discrepancy immediately on existing databases and seeds
    /// `dd_hwm_anchor_ts_iso` for active-era drawdown tracking.
    fn repair_full_ledger_sums_if_needed(&self) -> Result<(), String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();

        let existing_anchor: Option<String> = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'dd_hwm_anchor_ts_iso'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .filter(|s: &String| !s.trim().is_empty());
        if existing_anchor.is_none() {
            // Anchor active drawdown tracking to the latest calibration or most recent snapshot
            // so legacy pre-arming drawdowns do not permanently lock live risk breakers.
            let default_anchor: String = guard
                .query_row(
                    "SELECT v FROM app_meta WHERE k = 'autonomous_calibration_json'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .and_then(|v| {
                    v.get("updated_at_iso")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                })
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| now.clone());
            let _ = guard.execute(
                "INSERT INTO app_meta(k, v) VALUES('dd_hwm_anchor_ts_iso', ?1)
                 ON CONFLICT(k) DO NOTHING",
                params![default_anchor],
            );
        }

        let already_done: String = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'repaired_full_ledger_sums_v1'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();
        if already_done == "1" {
            return Ok(());
        }

        let tx = guard
            .transaction()
            .map_err(|e| format!("full ledger sum migration tx failed: {e}"))?;
        let cfg = read_config_locked(&tx)?;
        if cfg.initialized {
            let entry_cnt: i64 = tx
                .query_row("SELECT COUNT(*) FROM ledger_entries", [], |r| r.get(0))
                .unwrap_or(0);
            if entry_cnt > 200 {
                let totals = sum_all_ledger_totals_locked(&tx)?;
                let total_basis_subfils: i64 = tx
                    .query_row(
                        "SELECT COALESCE(SUM(cost_basis_total_subfils), 0) FROM positions",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);
                let pending_out: i64 = tx
                    .query_row(
                        "SELECT v FROM app_meta WHERE k = 'pending_unclassified_outflow_subfils'",
                        [],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0)
                    .max(0);
                let pending_in: i64 = tx
                    .query_row(
                        "SELECT v FROM app_meta WHERE k = 'pending_unclassified_inflow_subfils'",
                        [],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0)
                    .max(0);

                let lhs_after = cfg
                    .cash_balance_subfils
                    .saturating_add(total_basis_subfils)
                    .saturating_sub(cfg.purification_owed_subfils);
                let rhs_full = cfg
                    .starting_capital_subfils
                    .saturating_add(totals.net_deposits)
                    .saturating_add(totals.realized_trading_pnl)
                    .saturating_sub(totals.card_outflows)
                    .saturating_sub(pending_out)
                    .saturating_add(pending_in)
                    .saturating_add(totals.dust_sweeps);
                let delta = lhs_after.saturating_sub(rhs_full);
                if delta != 0 {
                    let next_start = cfg.starting_capital_subfils.saturating_add(delta).max(0);
                    let _ = tx.execute(
                        "UPDATE account_config SET starting_capital_subfils = ?1 WHERE id = 1",
                        params![next_start],
                    );
                }
            }
        }
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('repaired_full_ledger_sums_v1', '1')
             ON CONFLICT(k) DO UPDATE SET v = '1'",
            [],
        );
        tx.commit()
            .map_err(|e| format!("full ledger sum migration commit failed: {e}"))?;
        Ok(())
    }

    pub fn reset_drawdown_hwm_anchor(&self) {
        let now = Utc::now().to_rfc3339();
        let _ = self.set_meta("dd_hwm_anchor_ts_iso", &now);
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn schema_version(&self) -> Result<i32, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .query_row("PRAGMA user_version;", [], |r| r.get(0))
            .map_err(|e| format!("schema version query failed: {e}"))
    }

    /// Creates a consistent SQLite `.bak` snapshot (checkpointing WAL first and rotating prior `.bak` -> `.bak.prev`).
    pub fn snapshot_backup(&self) -> Result<PathBuf, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let bak_path = self.db_path.with_extension("sqlite3.bak");
        rotate_and_copy_backup(&guard, &self.db_path, &bak_path)?;
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_backup_path', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v;",
            params![bak_path.display().to_string()],
        );
        Ok(bak_path)
    }

    pub fn total_row_count(&self) -> Result<i64, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let entries: i64 = guard
            .query_row("SELECT COUNT(*) FROM ledger_entries", [], |r| r.get(0))
            .unwrap_or(0);
        let chats: i64 = guard
            .query_row("SELECT COUNT(*) FROM chat_messages", [], |r| r.get(0))
            .unwrap_or(0);
        let positions: i64 = guard
            .query_row("SELECT COUNT(*) FROM positions", [], |r| r.get(0))
            .unwrap_or(0);
        let memos: i64 = guard
            .query_row("SELECT COUNT(*) FROM memo_slots", [], |r| r.get(0))
            .unwrap_or(0);
        Ok(entries + chats + positions + memos)
    }

    pub fn get_meta(&self, key: &str, default_val: &str) -> String {
        let Ok(guard) = self.conn.lock() else {
            return default_val.to_string();
        };
        guard
            .query_row("SELECT v FROM app_meta WHERE k = ?1", params![key], |r| {
                r.get::<_, String>(0)
            })
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| default_val.to_string())
    }

    pub fn set_meta(&self, key: &str, val: &str) -> Result<(), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO app_meta(k, v) VALUES(?1, ?2)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v;",
                params![key, val],
            )
            .map_err(|e| format!("failed setting meta {key}: {e}"))?;
        Ok(())
    }

    fn seed_defaults_if_empty(&self) -> Result<(), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;

        let now = Utc::now().to_rfc3339();

        let cfg_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM account_config", [], |r| r.get(0))
            .map_err(|e| format!("account_config count failed: {e}"))?;

        if cfg_count == 0 {
            // Start cleanly with 0.0000 balance (no fake demo numbers!) until Onboarding or Exchange Sync.
            guard
                .execute(
                    "INSERT INTO account_config(
                        id, initialized, base_currency, nisab_standard, hawl_day, hawl_start_iso,
                        starting_capital_subfils, cash_balance_subfils, purification_owed_subfils
                    ) VALUES (1, 0, 'USD', 'silver_595g', 1, ?1, 0, 0, 0)",
                    params![now],
                )
                .map_err(|e| format!("failed seeding clean account_config: {e}"))?;
        }

        let prof_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM user_profile", [], |r| r.get(0))
            .unwrap_or(0);
        if prof_count == 0 {
            let def = UserProfile::default();
            let cyc = serde_json::to_string(&def.cycle_coins).unwrap_or_else(|_| "[]".into());
            let wl = serde_json::to_string(&def.watchlist_coins).unwrap_or_else(|_| "[]".into());
            let _ = guard.execute(
                "INSERT INTO user_profile(
                    id, onboarding_completed, user_name, display_currency, theme_mode,
                    execution_mode, bot_paused, max_coin_alloc_pct, daily_loss_stop_pct,
                    max_drawdown_pct, reserve_cash_pct, shariah_strictness,
                    cycle_coins_json, watchlist_coins_json, updated_iso
                ) VALUES (1, 0, '', ?1, ?2, ?3, 1, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    def.display_currency,
                    def.theme_mode,
                    def.execution_mode,
                    def.max_coin_alloc_pct,
                    def.daily_loss_stop_pct,
                    def.max_drawdown_pct,
                    def.reserve_cash_pct,
                    def.shariah_strictness,
                    cyc,
                    wl,
                    now
                ],
            );
        }

        let layout_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM harness_layout", [], |r| r.get(0))
            .unwrap_or(0);
        if layout_count == 0 {
            let def_layout =
                serde_json::to_string(&HarnessLayoutConfig::default()).unwrap_or_else(|_| "{}".into());
            let _ = guard.execute(
                "INSERT INTO harness_layout(ts_iso, summary, applied_by, layout_json, active)
                 VALUES (?1, 'Default minimal obsidian layout', 'system', ?2, 1)",
                params![now, def_layout],
            );
        }

        let audit_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM shariah_audit", [], |r| r.get(0))
            .map_err(|e| format!("shariah_audit count failed: {e}"))?;
        if audit_count == 0 {
            for row in default_four_source_seed() {
                guard
                    .execute(
                        "INSERT INTO shariah_audit(
                            symbol, name, consensus, ifg, cryptohalal, musaffa, aaoifi, rationale, last_checked_iso
                        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                        params![
                            row.symbol,
                            row.name,
                            row.consensus,
                            row.ifg,
                            row.cryptohalal,
                            row.musaffa,
                            row.aaoifi,
                            row.rationale,
                            now
                        ],
                    )
                    .map_err(|e| format!("failed seeding shariah_audit: {e}"))?;
            }
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('last_audit_iso', ?1)",
                params![now],
            );
        }

        let memo_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM memo_slots", [], |r| r.get(0))
            .map_err(|e| format!("memo_slots count failed: {e}"))?;
        if memo_count == 0 {
            let rule1 = "Baseline Algo Evolution Matrix seeded across Halal GREEN Spot coins x 4 horizons (15m/1h/4h/1d) x 4 news regimes; 0 web bytes admitted.";
            let crc1 = format!("{:08x}", crc32c::crc32c(rule1.as_bytes()));
            guard
                .execute(
                    "INSERT INTO memo_slots(ts_iso, rule_summary, umolt_iterations, judge_score_bps, crc32c_hex, verified)
                     VALUES (?1, ?2, 3, 9450, ?3, 1)",
                    params![now, rule1, crc1],
                )
                .map_err(|e| format!("failed seeding memo_slots: {e}"))?;
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('web_bytes_saved_to_memo', '0')",
                [],
            );
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('last_sleep_iso', ?1)",
                params![now],
            );
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('rejected_candidates', '1')",
                [],
            );
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('algo_cycle_step', '0')",
                [],
            );
            let _ = guard.execute(
                "INSERT OR IGNORE INTO app_meta(k, v) VALUES('active_news_regime', 'bullish_macro')",
                [],
            );
        }

        let algo_count: i64 = guard
            .query_row("SELECT COUNT(*) FROM algo_genomes", [], |r| r.get(0))
            .map_err(|e| format!("algo_genomes count failed: {e}"))?;
        if algo_count == 0 {
            let mut green_syms = Vec::new();
            {
                let mut st = guard
                    .prepare("SELECT symbol FROM shariah_audit WHERE consensus = 'GREEN' ORDER BY symbol ASC")
                    .map_err(|e| format!("prepare green audit symbols failed: {e}"))?;
                let iter = st
                    .query_map([], |r| r.get::<_, String>(0))
                    .map_err(|e| format!("query green audit symbols failed: {e}"))?;
                for sym in iter.flatten() {
                    green_syms.push(sym);
                }
            }
            for g in default_seed_genomes(&green_syms) {
                guard
                    .execute(
                        "INSERT OR IGNORE INTO algo_genomes(
                            symbol, horizon, news_regime, algo_family,
                            entry_bps, stop_loss_bps, take_profit_bps, max_alloc_bps,
                            generation, oos_net_return_bps, oos_sharpe_bps, max_drawdown_bps,
                            win_rate_bps, sample_trades, crc32c_hex, status, updated_iso
                        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
                        params![
                            g.symbol,
                            g.horizon,
                            g.news_regime,
                            g.algo_family,
                            g.entry_bps,
                            g.stop_loss_bps,
                            g.take_profit_bps,
                            g.max_alloc_bps,
                            g.generation,
                            g.oos_net_return_bps,
                            g.oos_sharpe_bps,
                            g.max_drawdown_bps,
                            g.win_rate_bps,
                            g.sample_trades,
                            g.crc32c_hex,
                            g.status,
                            g.updated_iso
                        ],
                    )
                    .map_err(|e| format!("failed seeding algo_genomes: {e}"))?;
            }
        }

        let _ = guard.execute(
            "INSERT OR IGNORE INTO app_meta(k, v) VALUES('news_cadence', '2h')",
            [],
        );
        let _ = guard.execute(
            "INSERT OR IGNORE INTO app_meta(k, v) VALUES('news_custom_minutes', '120')",
            [],
        );

        Ok(())
    }

    pub fn get_config(&self) -> Result<AccountConfigRow, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        read_config_locked(&guard)
    }

    pub fn list_positions(&self) -> Result<Vec<PositionView>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        read_positions_locked(&guard)
    }

    pub fn red_symbols(&self) -> HashSet<String> {
        let Ok(guard) = self.conn.lock() else {
            return HashSet::new();
        };
        let mut set = HashSet::new();
        if let Ok(mut stmt) =
            guard.prepare("SELECT symbol FROM shariah_audit WHERE consensus = 'RED'")
        {
            if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                for sym in rows.flatten() {
                    set.insert(sym);
                }
            }
        }
        set
    }

    /// First-Run Graceful Account Takeover (atomic reset/onboarding preserving exact 0.0000 AED).
    pub fn apply_takeover(&self, req: &TakeoverRequest) -> Result<(), String> {
        let cash_subfils = match (req.cash_balance_subfils, req.cash_balance_aed.as_deref()) {
            (Some(v), _) => v,
            (None, Some(s)) => parse_aed_to_subfils(s)?,
            (None, None) => 100_000_000, // default 10,000.0000 AED
        };
        if cash_subfils < 0 {
            return Err("starting cash balance cannot be negative".to_string());
        }
        let currency = match req.base_currency.trim().to_ascii_uppercase().as_str() {
            "USD" => "USD",
            "USDT" => "USDT",
            _ => "AED",
        };
        let nisab = if req.nisab_standard == "gold_85g" {
            "gold_85g"
        } else {
            "silver_595g"
        };
        let hawl_day = req.hawl_day.clamp(1, HAWL_LUNAR_DAYS);
        let hawl_start = (Utc::now() - Duration::days((hawl_day.saturating_sub(1)) as i64)).to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("failed starting takeover transaction: {e}"))?;

        let mut total_pos_cost = 0_i64;
        if !req.positions.is_empty() {
            tx.execute("DELETE FROM positions", [])
                .map_err(|e| format!("failed clearing positions: {e}"))?;
            for p in &req.positions {
                let sym = normalize_symbol(&p.symbol);
                let qty_sats = match (p.qty_sats, p.qty_fmt.as_deref()) {
                    (Some(q), _) => q,
                    (None, Some(s)) => parse_qty_to_sats(s)?,
                    (None, None) => 0,
                };
                if qty_sats <= 0 {
                    continue;
                }
                let avg_basis_unit = match (p.avg_basis_subfils, p.avg_basis_aed.as_deref()) {
                    (Some(v), _) => v,
                    (None, Some(s)) => parse_aed_to_subfils(s)?,
                    (None, None) => default_market_price_subfils(&sym),
                };
                let oco_stop = match (p.oco_stop_subfils, p.oco_stop_aed.as_deref()) {
                    (Some(v), _) => v,
                    (None, Some(s)) => parse_aed_to_subfils(s)?,
                    (None, None) => (avg_basis_unit as i128 * 92 / 100) as i64,
                };
                let oco_target = match (p.oco_target_subfils, p.oco_target_aed.as_deref()) {
                    (Some(v), _) => v,
                    (None, Some(s)) => parse_aed_to_subfils(s)?,
                    (None, None) => (avg_basis_unit as i128 * 115 / 100) as i64,
                };
                let cost_total = mul_qty_price_subfils(qty_sats, avg_basis_unit);
                total_pos_cost = total_pos_cost.saturating_add(cost_total);
                let market_price = default_market_price_subfils(&sym).max(avg_basis_unit);
                let halal: String = tx
                    .query_row(
                        "SELECT consensus FROM shariah_audit WHERE symbol = ?1",
                        params![sym],
                        |r| r.get(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| "GREEN".to_string());
                tx.execute(
                    "INSERT INTO positions(
                        symbol, qty_sats, cost_basis_total_subfils, market_price_subfils,
                        oco_stop_subfils, oco_target_subfils, open_buys_count, halal_status
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, ?7)",
                    params![sym, qty_sats, cost_total, market_price, oco_stop, oco_target, halal],
                )
                .map_err(|e| format!("failed inserting takeover position {sym}: {e}"))?;
            }
        } else {
            // Keep existing positions and sum their basis for starting capital
            total_pos_cost = tx
                .query_row(
                    "SELECT COALESCE(SUM(cost_basis_total_subfils), 0) FROM positions",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or(0);
        }

        // Clear ledger entries, executed spot trades & unclassified suspense buckets on fresh takeover so reconciliation starts exact
        tx.execute("DELETE FROM ledger_entries", [])
            .map_err(|e| format!("failed resetting ledger entries: {e}"))?;
        let _ = tx.execute("DELETE FROM executed_spot_trades", []);
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_outflow_subfils', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_inflow_subfils', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('unreconciled_drift_subfils', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        // P0-4: NEVER zero purification_owed_subfils on ledger reset/takeover!
        let existing_purif: i64 = tx
            .query_row(
                "SELECT purification_owed_subfils FROM account_config WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0)
            .max(0);
        let starting_capital = cash_subfils
            .saturating_add(total_pos_cost)
            .saturating_sub(existing_purif)
            .max(0);
        tx.execute(
            "UPDATE account_config
             SET initialized = 1,
                 base_currency = ?1,
                 nisab_standard = ?2,
                 hawl_day = ?3,
                 hawl_start_iso = ?4,
                 starting_capital_subfils = ?5,
                 cash_balance_subfils = ?6
             WHERE id = 1",
            params![
                currency,
                nisab,
                hawl_day,
                hawl_start,
                starting_capital,
                cash_subfils
            ],
        )
        .map_err(|e| format!("failed updating account_config on takeover: {e}"))?;

        tx.commit()
            .map_err(|e| format!("failed committing takeover transaction: {e}"))?;
        Ok(())
    }

    /// Computes Two-Layer Reconciliation + Zakat + full ledger entries.
    pub fn compute_statement(&self) -> Result<StatementResponse, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let cfg = read_config_locked(&guard)?;
        let positions = read_positions_locked(&guard)?;
        let entries = read_entries_locked(&guard)?;
        let totals = sum_all_ledger_totals_locked(&guard)?;

        let net_deposits = totals.net_deposits;
        let card_outflows = totals.card_outflows;
        let dust_sweeps = totals.dust_sweeps;
        let realized_trading_pnl = totals.realized_trading_pnl;

        let pending_outflow: i64 = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'pending_unclassified_outflow_subfils'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0)
            .max(0);
        let pending_inflow: i64 = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'pending_unclassified_inflow_subfils'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0)
            .max(0);

        let unreconciled_drift: i64 = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'unreconciled_drift_subfils'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        let zakat_silver_rate: f64 = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'zakat_silver_aed_per_g'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.1)
            .unwrap_or(DEFAULT_SILVER_AED_PER_G);
        let zakat_gold_rate: f64 = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'zakat_gold_aed_per_g'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or(DEFAULT_GOLD_AED_PER_G);
        let acct_env_meta: String = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'account_environment'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();
        let is_testnet = match acct_env_meta.trim().to_ascii_lowercase().as_str() {
            "live" => false,
            "testnet" => true,
            _ => {
                let exec_mode: String = guard
                    .query_row(
                        "SELECT execution_mode FROM user_profile WHERE id = 1",
                        [],
                        |r| r.get(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| "testnet".to_string());
                exec_mode.eq_ignore_ascii_case("testnet")
            }
        };

        let mut total_pos_value = 0_i64;
        let mut total_unrealized_pnl = 0_i64;
        for p in &positions {
            total_pos_value = total_pos_value.saturating_add(p.value_subfils);
            total_unrealized_pnl = total_unrealized_pnl.saturating_add(p.pnl_subfils);
        }

        let trading_pnl = realized_trading_pnl.saturating_add(total_unrealized_pnl);
        let trading_capital = cfg
            .starting_capital_subfils
            .saturating_add(net_deposits)
            .saturating_add(trading_pnl);

        // Two-layer exact accounting identity (with unclassified suspense isolation):
        // expected_total_equity = trading_capital - card_personal_outflows - pending_outflow + pending_inflow + dust_sweeps
        // actual_total_equity   = cash_balance + total_positions_value - purification_owed
        let expected_total = trading_capital
            .saturating_sub(card_outflows)
            .saturating_sub(pending_outflow)
            .saturating_add(pending_inflow)
            .saturating_add(dust_sweeps);
        let actual_total = cfg
            .cash_balance_subfils
            .saturating_add(total_pos_value)
            .saturating_sub(cfg.purification_owed_subfils);
        let discrepancy = actual_total.saturating_sub(expected_total);
        let effective_drift = if discrepancy != 0 {
            discrepancy
        } else {
            unreconciled_drift
        };

        let zakat = compute_zakat_with_options(
            &cfg.nisab_standard,
            actual_total,
            cfg.hawl_day,
            cfg.purification_owed_subfils,
            zakat_silver_rate,
            zakat_gold_rate,
            is_testnet,
        );

        let recon = ReconciliationView {
            starting_capital_subfils: cfg.starting_capital_subfils,
            starting_capital_aed: format_subfils(cfg.starting_capital_subfils),
            net_deposits_subfils: net_deposits,
            net_deposits_aed: format_subfils(net_deposits),
            trading_pnl_subfils: trading_pnl,
            trading_pnl_aed: format_subfils(trading_pnl),
            trading_capital_subfils: trading_capital,
            trading_capital_aed: format_subfils(trading_capital),
            card_personal_outflows_subfils: card_outflows,
            card_personal_outflows_aed: format_subfils(card_outflows),
            dust_sweeps_subfils: dust_sweeps,
            dust_sweeps_aed: format_subfils(dust_sweeps),
            purification_owed_subfils: cfg.purification_owed_subfils,
            purification_owed_aed: format_subfils(cfg.purification_owed_subfils),
            pending_unclassified_outflow_subfils: pending_outflow,
            pending_unclassified_outflow_aed: format_subfils(pending_outflow),
            pending_unclassified_inflow_subfils: pending_inflow,
            pending_unclassified_inflow_aed: format_subfils(pending_inflow),
            expected_total_equity_subfils: expected_total,
            expected_total_equity_aed: format_subfils(expected_total),
            actual_total_equity_subfils: actual_total,
            actual_total_equity_aed: format_subfils(actual_total),
            unreconciled_drift_subfils: effective_drift,
            unreconciled_drift_aed: format_subfils(effective_drift),
            discrepancy_subfils: discrepancy,
            discrepancy_aed: format_subfils(discrepancy),
            exact_match: discrepancy == 0,
            card_excluded_from_trading_pnl: true,
        };

        Ok(StatementResponse {
            ok: true,
            reconciliation: recon,
            zakat,
            entries,
        })
    }

    /// Records a Card Spend, Deposit, Dust Sweep, Spot Buy, or Spot Sell with exact 0.0000 AED accounting.
    /// Spot trades pass through deterministic `<1ms` Shariah pre-trade veto first.
    pub fn record_entry(
        &self,
        req: &LedgerEntryRequest,
    ) -> Result<(LedgerEntryView, Option<PreTradeVetoResult>), (u16, String, Option<PreTradeVetoResult>)>
    {
        let tx_type = req.tx_type.trim().to_ascii_lowercase();
        let now = Utc::now().to_rfc3339();
        let note = req.note.clone().unwrap_or_default();

        let fee_subfils = match (req.fee_subfils, req.fee_aed.as_deref()) {
            (Some(v), _) => v.max(0),
            (None, Some(s)) => parse_aed_to_subfils(s).map_err(|e| (400, e, None))?.max(0),
            (None, None) => 0,
        };

        // Pre-trade Shariah veto for spot trades
        let veto_res = if tx_type == "spot_buy" || tx_type == "spot_sell" {
            let sym = normalize_symbol(req.symbol.as_deref().unwrap_or("BTCUSDT"));
            let side = if tx_type == "spot_buy" { "BUY" } else { "SELL" };
            let reds = self.red_symbols();
            let v = evaluate_pre_trade_veto(
                &PreTradeVetoRequest {
                    symbol: sym,
                    side: side.to_string(),
                    leverage: req.leverage.unwrap_or(1.0),
                    is_short: req.is_short.unwrap_or(false),
                    uses_riba: req.uses_riba.unwrap_or(false),
                    price_drop_24h_pct: req.price_drop_24h_pct.unwrap_or(0.0),
                },
                &reds,
            );
            if !v.allowed {
                return Err((422, v.reason.clone(), Some(v)));
            }
            Some(v)
        } else {
            None
        };

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| (500, "ledger mutex poisoned".to_string(), None))?;
        let tx = guard
            .transaction()
            .map_err(|e| (500, format!("tx start failed: {e}"), None))?;

        let cfg = read_config_locked(&tx).map_err(|e| (500, e, None))?;

        let (layer, symbol, qty_sats, amount_subfils, pnl_impact_subfils, new_cash) =
            match tx_type.as_str() {
                "card_spend" => {
                    let amt = resolve_amount_subfils(req).map_err(|e| (400, e, None))?;
                    if amt <= 0 {
                        return Err((400, "card_spend amount must be > 0".to_string(), None));
                    }
                    (
                        "personal_card".to_string(),
                        "AED".to_string(),
                        0_i64,
                        amt,
                        0_i64, // STRICTLY excluded from Trading P&L
                        cfg.cash_balance_subfils.saturating_sub(amt),
                    )
                }
                "deposit" => {
                    let amt = resolve_amount_subfils(req).map_err(|e| (400, e, None))?;
                    if amt <= 0 {
                        return Err((400, "deposit amount must be > 0".to_string(), None));
                    }
                    (
                        "trading".to_string(),
                        "AED".to_string(),
                        0_i64,
                        amt,
                        0_i64,
                        cfg.cash_balance_subfils.saturating_add(amt),
                    )
                }
                "dust_sweep" => {
                    let amt = resolve_amount_subfils(req).map_err(|e| (400, e, None))?;
                    if amt <= 0 {
                        return Err((400, "dust_sweep amount must be > 0".to_string(), None));
                    }
                    (
                        "dust_sweep".to_string(),
                        "AED".to_string(),
                        0_i64,
                        amt,
                        0_i64,
                        cfg.cash_balance_subfils.saturating_add(amt),
                    )
                }
                "spot_buy" => {
                    let sym = normalize_symbol(req.symbol.as_deref().unwrap_or("BTCUSDT"));
                    let price_unit = match (req.price_subfils, req.price_aed.as_deref()) {
                        (Some(v), _) if v > 0 => v,
                        (None, Some(s)) if !s.trim().is_empty() => {
                            parse_aed_to_subfils(s).map_err(|e| (400, e, None))?
                        }
                        _ => default_market_price_subfils(&sym),
                    };
                    let (qty, amt) = resolve_spot_qty_and_amount(req, price_unit)
                        .map_err(|e| (400, e, None))?;
                    if qty <= 0 || amt <= 0 {
                        return Err((400, "spot_buy requires positive quantity/amount".to_string(), None));
                    }
                    let existing: Option<(i64, i64)> = tx
                        .query_row(
                            "SELECT qty_sats, cost_basis_total_subfils FROM positions WHERE symbol = ?1",
                            params![sym],
                            |r| Ok((r.get(0)?, r.get(1)?)),
                        )
                        .optional()
                        .map_err(|e| (500, e.to_string(), None))?;

                    if let Some((old_qty, old_cost)) = existing {
                        let new_qty = old_qty.saturating_add(qty);
                        let new_cost = old_cost.saturating_add(amt);
                        tx.execute(
                            "UPDATE positions SET qty_sats = ?1, cost_basis_total_subfils = ?2, market_price_subfils = ?3 WHERE symbol = ?4",
                            params![new_qty, new_cost, price_unit, sym],
                        )
                        .map_err(|e| (500, e.to_string(), None))?;
                    } else {
                        let oco_stop = (price_unit as i128 * 92 / 100) as i64;
                        let oco_target = (price_unit as i128 * 115 / 100) as i64;
                        tx.execute(
                            "INSERT INTO positions(symbol, qty_sats, cost_basis_total_subfils, market_price_subfils, oco_stop_subfils, oco_target_subfils, open_buys_count, halal_status)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, 'GREEN')",
                            params![sym, qty, amt, price_unit, oco_stop, oco_target],
                        )
                        .map_err(|e| (500, e.to_string(), None))?;
                    }
                    (
                        "trading".to_string(),
                        sym,
                        qty,
                        amt,
                        -fee_subfils,
                        cfg.cash_balance_subfils.saturating_sub(amt).saturating_sub(fee_subfils),
                    )
                }
                "spot_sell" => {
                    let sym = normalize_symbol(req.symbol.as_deref().unwrap_or("BTCUSDT"));
                    let existing: Option<(i64, i64, i64)> = tx
                        .query_row(
                            "SELECT qty_sats, cost_basis_total_subfils, market_price_subfils FROM positions WHERE symbol = ?1",
                            params![sym],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                        )
                        .optional()
                        .map_err(|e| (500, e.to_string(), None))?;
                    let (old_qty, old_cost, mkt_price) = existing.ok_or_else(|| {
                        (400, format!("no spot position held for {sym}"), None)
                    })?;
                    let price_unit = match (req.price_subfils, req.price_aed.as_deref()) {
                        (Some(v), _) if v > 0 => v,
                        (None, Some(s)) if !s.trim().is_empty() => {
                            parse_aed_to_subfils(s).map_err(|e| (400, e, None))?
                        }
                        _ => mkt_price,
                    };
                    let (mut qty, mut proceeds) = resolve_spot_qty_and_amount(req, price_unit)
                        .map_err(|e| (400, e, None))?;
                    if qty > old_qty {
                        qty = old_qty;
                        proceeds = mul_qty_price_subfils(qty, price_unit);
                    }
                    if qty <= 0 {
                        return Err((400, "spot_sell quantity must be > 0".to_string(), None));
                    }
                    let basis_sold = if qty == old_qty {
                        old_cost
                    } else {
                        ((old_cost as i128 * qty as i128) / old_qty as i128) as i64
                    };
                    let new_qty = old_qty.saturating_sub(qty);
                    let new_cost = old_cost.saturating_sub(basis_sold);
                    if new_qty == 0 {
                        tx.execute("DELETE FROM positions WHERE symbol = ?1", params![sym])
                            .map_err(|e| (500, e.to_string(), None))?;
                    } else {
                        tx.execute(
                            "UPDATE positions SET qty_sats = ?1, cost_basis_total_subfils = ?2, market_price_subfils = ?3 WHERE symbol = ?4",
                            params![new_qty, new_cost, price_unit, sym],
                        )
                        .map_err(|e| (500, e.to_string(), None))?;
                    }
                    let realized = proceeds.saturating_sub(basis_sold).saturating_sub(fee_subfils);
                    (
                        "trading".to_string(),
                        sym,
                        qty,
                        proceeds,
                        realized,
                        cfg.cash_balance_subfils.saturating_add(proceeds).saturating_sub(fee_subfils),
                    )
                }
                other => {
                    return Err((
                        400,
                        format!("unsupported tx_type '{other}' (expected card_spend, deposit, spot_buy, spot_sell, dust_sweep)"),
                        None,
                    ));
                }
            };

        tx.execute(
            "UPDATE account_config SET cash_balance_subfils = ?1 WHERE id = 1",
            params![new_cash],
        )
        .map_err(|e| (500, e.to_string(), None))?;

        tx.execute(
            "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                now,
                layer,
                tx_type,
                symbol,
                qty_sats,
                amount_subfils,
                fee_subfils,
                pnl_impact_subfils,
                note
            ],
        )
        .map_err(|e| (500, e.to_string(), None))?;
        let id = tx.last_insert_rowid();
        if tx_type == "card_spend" {
            let _ = tx.execute(
                "INSERT INTO outflow_reviews(ledger_entry_id, ts_iso, amount_subfils, note, status)
                 VALUES (?1, ?2, ?3, ?4, 'pending')",
                params![id, now, amount_subfils, note],
            );
        }

        tx.commit().map_err(|e| (500, e.to_string(), None))?;

        let view = LedgerEntryView {
            id,
            ts_iso: now,
            layer,
            tx_type,
            symbol,
            qty_sats,
            qty_fmt: format_sats(qty_sats),
            amount_subfils,
            amount_aed: format_subfils(amount_subfils),
            fee_subfils,
            fee_aed: format_subfils(fee_subfils),
            pnl_impact_subfils,
            pnl_impact_aed: format_subfils(pnl_impact_subfils),
            note,
        };
        Ok((view, veto_res))
    }

    /// Returns live Halal screening matrix (SC Malaysia SAC & SharifBot + curated baseline) and unwind audit log.
    pub fn get_shariah_audit(&self) -> Result<AuditResponse, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let last_audit = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'last_audit_iso'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| Utc::now().to_rfc3339());
        let next_audit = chrono::DateTime::parse_from_rfc3339(&last_audit)
            .map(|dt| (dt.with_timezone(&Utc) + Duration::hours(24)).to_rfc3339())
            .unwrap_or_else(|_| (Utc::now() + Duration::hours(24)).to_rfc3339());

        let mut stmt = guard
            .prepare(
                "SELECT a.symbol, a.name, a.consensus, a.ifg, a.cryptohalal, a.musaffa, a.aaoifi,
                        COALESCE(p.qty_sats, 0), COALESCE(p.open_buys_count, 0),
                        a.rationale, a.last_checked_iso
                 FROM shariah_audit a
                 LEFT JOIN positions p ON p.symbol = a.symbol
                 ORDER BY CASE a.consensus WHEN 'RED' THEN 0 WHEN 'AMBER' THEN 1 ELSE 2 END, a.symbol ASC",
            )
            .map_err(|e| format!("prepare audit failed: {e}"))?;

        let tokens = stmt
            .query_map([], |r| {
                let qty: i64 = r.get(7)?;
                Ok(HalalTokenRow {
                    symbol: r.get(0)?,
                    name: r.get(1)?,
                    consensus: r.get(2)?,
                    ifg: r.get(3)?,
                    cryptohalal: r.get(4)?,
                    musaffa: r.get(5)?,
                    aaoifi: r.get(6)?,
                    held_qty_sats: qty,
                    held_qty_fmt: format_sats(qty),
                    open_buys_count: r.get(8)?,
                    rationale: r.get(9)?,
                    last_checked_iso: r.get(10)?,
                })
            })
            .map_err(|e| format!("query audit failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect audit failed: {e}"))?;

        let mut ustmt = guard
            .prepare(
                "SELECT id, ts_iso, symbol, open_buys_cancelled, exited_qty_sats,
                        cost_basis_subfils, exit_proceeds_subfils, net_delta_subfils,
                        outcome, purification_routed_subfils, summary
                 FROM unwind_events ORDER BY id DESC LIMIT 50",
            )
            .map_err(|e| format!("prepare unwind_events failed: {e}"))?;

        let unwind_log = ustmt
            .query_map([], |r| {
                let exited: i64 = r.get(4)?;
                let basis: i64 = r.get(5)?;
                let proceeds: i64 = r.get(6)?;
                let delta: i64 = r.get(7)?;
                let purif: i64 = r.get(9)?;
                Ok(UnwindEvent {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    symbol: r.get(2)?,
                    open_buys_cancelled: r.get(3)?,
                    exited_qty_sats: exited,
                    exited_qty_fmt: format_sats(exited),
                    cost_basis_subfils: basis,
                    cost_basis_aed: format_subfils(basis),
                    exit_proceeds_subfils: proceeds,
                    exit_proceeds_aed: format_subfils(proceeds),
                    net_delta_subfils: delta,
                    net_delta_aed: format_subfils(delta),
                    outcome: r.get(8)?,
                    purification_routed_subfils: purif,
                    purification_routed_aed: format_subfils(purif),
                    summary: r.get(10)?,
                })
            })
            .map_err(|e| format!("query unwind_events failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect unwind_events failed: {e}"))?;

        Ok(AuditResponse {
            ok: true,
            schedule: "once_daily".to_string(),
            last_audit_iso: last_audit,
            next_audit_iso: next_audit,
            sources: vec![
                "SC Malaysia SAC".to_string(),
                "SharifBot AAOIFI".to_string(),
                "Curated Shariah Baseline".to_string(),
            ],
            tokens,
            unwind_log,
        })
    }

    pub fn run_four_source_audit(&self) -> Result<AuditResponse, String> {
        let now = Utc::now().to_rfc3339();
        {
            let guard = self
                .conn
                .lock()
                .map_err(|_| "ledger mutex poisoned".to_string())?;
            guard
                .execute("UPDATE shariah_audit SET last_checked_iso = ?1", params![now])
                .map_err(|e| format!("failed updating audit timestamps: {e}"))?;
            guard
                .execute(
                    "INSERT INTO app_meta(k, v) VALUES('last_audit_iso', ?1)
                     ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                    params![now],
                )
                .map_err(|e| format!("failed updating last_audit_iso: {e}"))?;
        }
        self.get_shariah_audit()
    }

    /// Executes Compliance-Flip RED unwind:
    /// 1. Marks token RED across the Halal screening matrix.
    /// 2. Cancels all open buy orders for that symbol.
    /// 3. Exits 100% of spot holdings.
    /// 4. Accepts capital loss cleanly (purification=0) OR moves 100% impure post-flip profit
    ///    into `purification_owed_subfils`, preserving exact 0.0000 AED reconciliation!
    pub fn execute_compliance_flip(&self, req: &ComplianceFlipRequest) -> Result<UnwindEvent, String> {
        let sym = normalize_symbol(&req.symbol);
        let now = Utc::now().to_rfc3339();
        let mode = req
            .mode
            .as_deref()
            .unwrap_or("market")
            .trim()
            .to_ascii_lowercase();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("failed starting compliance-flip tx: {e}"))?;

        // Mark RED across Halal screener
        tx.execute(
            "INSERT INTO shariah_audit(symbol, name, consensus, ifg, cryptohalal, musaffa, aaoifi, rationale, last_checked_iso)
             VALUES (?1, ?1, 'RED', 'NOT_HALAL', 'NOT_HALAL', 'NON_COMPLIANT', 'EXCLUDED', 'Compliance flip detected: immediately unwound.', ?2)
             ON CONFLICT(symbol) DO UPDATE SET
               consensus = 'RED',
               ifg = 'NOT_HALAL',
               cryptohalal = 'NOT_HALAL',
               musaffa = 'NON_COMPLIANT',
               aaoifi = 'EXCLUDED',
               rationale = 'Compliance flipped to RED on audit: open buys cancelled & spot unwound.',
               last_checked_iso = excluded.last_checked_iso",
            params![sym, now],
        )
        .map_err(|e| format!("failed updating shariah_audit RED: {e}"))?;

        // Immediately deactivate any active trading algorithm genomes for this newly RED coin
        let _ = tx.execute(
            "UPDATE algo_genomes SET status = 'QUARANTINED', updated_iso = ?2 WHERE symbol = ?1",
            params![sym, now],
        );

        let pos: Option<(i64, i64, i64, i64)> = tx
            .query_row(
                "SELECT qty_sats, cost_basis_total_subfils, market_price_subfils, open_buys_count
                 FROM positions WHERE symbol = ?1",
                params![sym],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .map_err(|e| format!("failed reading position for compliance flip: {e}"))?;

        let (qty_sats, cost_basis, mkt_price, open_buys) =
            pos.unwrap_or((0, 0, default_market_price_subfils(&sym), 0));

        let open_buys_cancelled = open_buys.max(1);
        let exit_proceeds = if qty_sats > 0 {
            if let Some(p) = req.simulated_exit_price_subfils {
                mul_qty_price_subfils(qty_sats, p)
            } else if let Some(s) = req.simulated_exit_price_aed.as_deref() {
                let p = parse_aed_to_subfils(s)?;
                mul_qty_price_subfils(qty_sats, p)
            } else if mode == "loss" {
                // Exit 4% below basis to cleanly demonstrate capital loss acceptance
                ((cost_basis as i128 * 96) / 100) as i64
            } else if mode == "impure_gain" {
                // Exit 4% above basis to cleanly demonstrate 100% impure profit purification routing
                ((cost_basis as i128 * 104) / 100) as i64
            } else {
                mul_qty_price_subfils(qty_sats, mkt_price)
            }
        } else {
            0
        };

        let net_delta = exit_proceeds.saturating_sub(cost_basis);
        let (outcome, purification_routed, trading_pnl_impact, summary) = if net_delta > 0 {
            (
                "impure_gain_purified".to_string(),
                net_delta,
                0_i64, // 100% of impure post-flip profit excluded from Halal Trading P&L
                format!(
                    "Compliance flipped RED on {sym}: cancelled {open_buys_cancelled} open buy order(s), exited {} spot at {} AED (basis {} AED), routed 100% impure post-flip gain ({} AED) to purification_owed_subfils.",
                    format_sats(qty_sats),
                    format_subfils(exit_proceeds),
                    format_subfils(cost_basis),
                    format_subfils(net_delta)
                ),
            )
        } else {
            (
                "capital_loss_accepted".to_string(),
                0_i64,
                net_delta, // Capital loss accepted cleanly without purification obligation
                format!(
                    "Compliance flipped RED on {sym}: cancelled {open_buys_cancelled} open buy order(s), exited {} spot at {} AED (basis {} AED), accepted capital loss ({} AED) cleanly with 0.0000 AED purification owed.",
                    format_sats(qty_sats),
                    format_subfils(exit_proceeds),
                    format_subfils(cost_basis),
                    format_subfils(net_delta)
                ),
            )
        };

        if qty_sats > 0 {
            tx.execute("DELETE FROM positions WHERE symbol = ?1", params![sym])
                .map_err(|e| format!("failed removing unwound position: {e}"))?;
            tx.execute(
                "UPDATE account_config
                 SET cash_balance_subfils = cash_balance_subfils + ?1,
                     purification_owed_subfils = purification_owed_subfils + ?2
                 WHERE id = 1",
                params![exit_proceeds, purification_routed],
            )
            .map_err(|e| format!("failed updating cash/purification on unwind: {e}"))?;

            tx.execute(
                "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
                 VALUES (?1, 'trading', 'compliance_unwind', ?2, ?3, ?4, 0, ?5, ?6)",
                params![
                    now,
                    sym,
                    qty_sats,
                    exit_proceeds,
                    trading_pnl_impact,
                    summary
                ],
            )
            .map_err(|e| format!("failed recording compliance_unwind ledger entry: {e}"))?;
        }

        tx.execute(
            "INSERT INTO unwind_events(
                ts_iso, symbol, open_buys_cancelled, exited_qty_sats,
                cost_basis_subfils, exit_proceeds_subfils, net_delta_subfils,
                outcome, purification_routed_subfils, summary
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                now,
                sym,
                open_buys_cancelled,
                qty_sats,
                cost_basis,
                exit_proceeds,
                net_delta,
                outcome,
                purification_routed,
                summary
            ],
        )
        .map_err(|e| format!("failed recording unwind_event: {e}"))?;
        let id = tx.last_insert_rowid();

        tx.commit()
            .map_err(|e| format!("failed committing compliance-flip tx: {e}"))?;

        Ok(UnwindEvent {
            id,
            ts_iso: now,
            symbol: sym,
            open_buys_cancelled,
            exited_qty_sats: qty_sats,
            exited_qty_fmt: format_sats(qty_sats),
            cost_basis_subfils: cost_basis,
            cost_basis_aed: format_subfils(cost_basis),
            exit_proceeds_subfils: exit_proceeds,
            exit_proceeds_aed: format_subfils(exit_proceeds),
            net_delta_subfils: net_delta,
            net_delta_aed: format_subfils(net_delta),
            outcome,
            purification_routed_subfils: purification_routed,
            purification_routed_aed: format_subfils(purification_routed),
            summary,
        })
    }

    pub fn append_chat_message(
        &self,
        role: &str,
        content: &str,
        mode: &str,
        model_used: &str,
        redacted_secret_count: i64,
        vault_handles_created: &[String],
        citations: &[Citation],
        memo_bytes_written: i64,
    ) -> Result<ChatMessageRow, String> {
        let now = Utc::now().to_rfc3339();
        let handles_json = serde_json::to_string(vault_handles_created)
            .unwrap_or_else(|_| "[]".to_string());
        let citations_json = serde_json::to_string(citations).unwrap_or_else(|_| "[]".to_string());
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO chat_messages(
                    ts_iso, role, content, mode, model_used, redacted_secret_count,
                    vault_handles_json, citations_json, memo_bytes_written
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    now,
                    role,
                    content,
                    mode,
                    model_used,
                    redacted_secret_count,
                    handles_json,
                    citations_json,
                    memo_bytes_written
                ],
            )
            .map_err(|e| format!("failed inserting chat message: {e}"))?;
        let id = guard.last_insert_rowid();
        Ok(ChatMessageRow {
            id,
            ts_iso: now,
            role: role.to_string(),
            content: content.to_string(),
            mode: mode.to_string(),
            model_used: model_used.to_string(),
            redacted_secret_count,
            vault_handles_created: vault_handles_created.to_vec(),
            citations: citations.to_vec(),
            memo_bytes_written,
        })
    }

    pub fn list_chat_messages(&self) -> Result<Vec<ChatMessageRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, role, content, mode, model_used, redacted_secret_count,
                        vault_handles_json, citations_json, memo_bytes_written
                 FROM chat_messages ORDER BY id ASC LIMIT 200",
            )
            .map_err(|e| format!("prepare chat_messages failed: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                let hj: String = r.get(7)?;
                let cj: String = r.get(8)?;
                Ok(ChatMessageRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    role: r.get(2)?,
                    content: r.get(3)?,
                    mode: r.get(4)?,
                    model_used: r.get(5)?,
                    redacted_secret_count: r.get(6)?,
                    vault_handles_created: serde_json::from_str(&hj).unwrap_or_default(),
                    citations: serde_json::from_str(&cj).unwrap_or_default(),
                    memo_bytes_written: r.get(9)?,
                })
            })
            .map_err(|e| format!("query chat_messages failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect chat_messages failed: {e}"))?;
        Ok(rows)
    }

    pub fn get_sleep_status(&self) -> Result<SleepStatusView, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT slot_id, ts_iso, rule_summary, umolt_iterations, judge_score_bps, crc32c_hex, verified
                 FROM memo_slots ORDER BY slot_id DESC LIMIT 50",
            )
            .map_err(|e| format!("prepare memo_slots failed: {e}"))?;
        let slots = stmt
            .query_map([], |r| {
                let ver: i64 = r.get(6)?;
                Ok(MemoSlotRow {
                    slot_id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    rule_summary: r.get(2)?,
                    umolt_iterations: r.get(3)?,
                    judge_score_bps: r.get(4)?,
                    crc32c_hex: r.get(5)?,
                    verified: ver != 0,
                })
            })
            .map_err(|e| format!("query memo_slots failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect memo_slots failed: {e}"))?;

        let mut algo_stmt = guard
            .prepare(
                "SELECT symbol, horizon, news_regime, algo_family,
                        entry_bps, stop_loss_bps, take_profit_bps, max_alloc_bps,
                        generation, oos_net_return_bps, oos_sharpe_bps, max_drawdown_bps,
                        win_rate_bps, sample_trades, crc32c_hex, status, updated_iso
                 FROM algo_genomes
                 WHERE status = 'CHAMPION'
                 ORDER BY symbol ASC, horizon ASC, news_regime ASC",
            )
            .map_err(|e| format!("prepare algo_genomes failed: {e}"))?;
        let algorithms = algo_stmt
            .query_map([], |r| {
                Ok(AlgoGenome {
                    symbol: r.get(0)?,
                    horizon: r.get(1)?,
                    news_regime: r.get(2)?,
                    algo_family: r.get(3)?,
                    entry_bps: r.get(4)?,
                    stop_loss_bps: r.get(5)?,
                    take_profit_bps: r.get(6)?,
                    max_alloc_bps: r.get(7)?,
                    generation: r.get(8)?,
                    oos_net_return_bps: r.get(9)?,
                    oos_sharpe_bps: r.get(10)?,
                    max_drawdown_bps: r.get(11)?,
                    win_rate_bps: r.get(12)?,
                    sample_trades: r.get(13)?,
                    crc32c_hex: r.get(14)?,
                    status: r.get(15)?,
                    updated_iso: r.get(16)?,
                })
            })
            .map_err(|e| format!("query algo_genomes failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect algo_genomes failed: {e}"))?;

        let total_slots = slots.len() as u64;
        let verified_slots = slots.iter().filter(|s| s.verified).count() as u64;
        let mut crc_acc = 0u32;
        for s in &slots {
            crc_acc = crc32c::crc32c_append(crc_acc, s.rule_summary.as_bytes());
        }
        for g in &algorithms {
            crc_acc = crc32c::crc32c_append(crc_acc, compute_genome_crc32c(g).as_bytes());
        }
        let rejected = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'rejected_candidates'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let web_bytes = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'web_bytes_saved_to_memo'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let last_sleep = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'last_sleep_iso'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| Utc::now().to_rfc3339());
        let active_news_regime = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'active_news_regime'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| "bullish_macro".to_string());
        let evolution_generation = algorithms
            .iter()
            .map(|g| g.generation)
            .max()
            .unwrap_or(1);
        let active_algorithms_count = algorithms.len() as u64;

        Ok(SleepStatusView {
            total_slots,
            verified_slots,
            rejected_candidates: rejected,
            web_bytes_saved_to_memo: web_bytes,
            last_sleep_iso: last_sleep,
            last_judge_pass: verified_slots > 0,
            memo_crc32c_hex: format!("{crc_acc:08x}"),
            active_news_regime,
            active_algorithms_count,
            evolution_generation,
            algorithms,
            slots,
        })
    }

    pub fn list_algo_genomes(&self) -> Result<Vec<AlgoGenome>, String> {
        let s = self.get_sleep_status()?;
        Ok(s.algorithms)
    }

    pub fn upsert_algo_genomes(
        &self,
        genomes: &[AlgoGenome],
        active_news_regime: &str,
    ) -> Result<(), String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("failed starting algo_genomes tx: {e}"))?;
        for g in genomes {
            tx.execute(
                "INSERT INTO algo_genomes(
                    symbol, horizon, news_regime, algo_family,
                    entry_bps, stop_loss_bps, take_profit_bps, max_alloc_bps,
                    generation, oos_net_return_bps, oos_sharpe_bps, max_drawdown_bps,
                    win_rate_bps, sample_trades, crc32c_hex, status, updated_iso
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
                ON CONFLICT(symbol, horizon, news_regime) DO UPDATE SET
                    algo_family = excluded.algo_family,
                    entry_bps = excluded.entry_bps,
                    stop_loss_bps = excluded.stop_loss_bps,
                    take_profit_bps = excluded.take_profit_bps,
                    max_alloc_bps = excluded.max_alloc_bps,
                    generation = excluded.generation,
                    oos_net_return_bps = excluded.oos_net_return_bps,
                    oos_sharpe_bps = excluded.oos_sharpe_bps,
                    max_drawdown_bps = excluded.max_drawdown_bps,
                    win_rate_bps = excluded.win_rate_bps,
                    sample_trades = excluded.sample_trades,
                    crc32c_hex = excluded.crc32c_hex,
                    status = excluded.status,
                    updated_iso = excluded.updated_iso",
                params![
                    g.symbol,
                    g.horizon,
                    g.news_regime,
                    g.algo_family,
                    g.entry_bps,
                    g.stop_loss_bps,
                    g.take_profit_bps,
                    g.max_alloc_bps,
                    g.generation,
                    g.oos_net_return_bps,
                    g.oos_sharpe_bps,
                    g.max_drawdown_bps,
                    g.win_rate_bps,
                    g.sample_trades,
                    g.crc32c_hex,
                    g.status,
                    g.updated_iso
                ],
            )
            .map_err(|e| format!("failed upserting algo genome: {e}"))?;
        }
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('active_news_regime', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![active_news_regime],
        );
        tx.commit()
            .map_err(|e| format!("failed committing algo_genomes tx: {e}"))?;
        Ok(())
    }

    pub fn append_memo_slot(
        &self,
        rule_summary: &str,
        umolt_iterations: i64,
        judge_score_bps: i64,
        rejected_inc: u64,
    ) -> Result<MemoSlotRow, String> {
        let now = Utc::now().to_rfc3339();
        let crc_hex = format!("{:08x}", crc32c::crc32c(rule_summary.as_bytes()));
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO memo_slots(ts_iso, rule_summary, umolt_iterations, judge_score_bps, crc32c_hex, verified)
                 VALUES (?1, ?2, ?3, ?4, ?5, 1)",
                params![now, rule_summary, umolt_iterations, judge_score_bps, crc_hex],
            )
            .map_err(|e| format!("failed inserting memo slot: {e}"))?;
        let slot_id = guard.last_insert_rowid();
        let cur_rej = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'rejected_candidates'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('rejected_candidates', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![(cur_rej + rejected_inc).to_string()],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_sleep_iso', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![now],
        );
        // Strictly preserve 0-byte web isolation invariant
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('web_bytes_saved_to_memo', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        Ok(MemoSlotRow {
            slot_id,
            ts_iso: now,
            rule_summary: rule_summary.to_string(),
            umolt_iterations,
            judge_score_bps,
            crc32c_hex: crc_hex,
            verified: true,
        })
    }

    pub fn get_profile(&self) -> Result<UserProfile, String> {
        let autonomy_mode_meta = self.get_meta("autonomy_mode", "autonomous");
        let account_env_meta = self.get_meta("account_environment", "");
        let ai_mode_meta = self.get_meta("ai_mode", "");
        let pinned_coins: Vec<String> = serde_json::from_str(&self.get_meta("pinned_coins_json", "[]"))
            .unwrap_or_default();
        let excluded_coins: Vec<String> = serde_json::from_str(&self.get_meta("excluded_coins_json", "[]"))
            .unwrap_or_default();
        let keep_awake_enabled = self.get_meta("keep_awake_enabled", "0") == "1";
        let auto_net_refresh_enabled = self.get_meta("auto_net_refresh_enabled", "1") != "0";
        let manage_existing_holdings = self.get_meta("manage_existing_holdings", "0") == "1";
        let zakat_silver_aed_per_g = self
            .get_meta("zakat_silver_aed_per_g", "")
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.1)
            .unwrap_or(DEFAULT_SILVER_AED_PER_G);
        let zakat_gold_aed_per_g = self
            .get_meta("zakat_gold_aed_per_g", "")
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or(DEFAULT_GOLD_AED_PER_G);
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let row = guard
            .query_row(
                "SELECT onboarding_completed, user_name, display_currency, theme_mode,
                        execution_mode, bot_paused, max_coin_alloc_pct, daily_loss_stop_pct,
                        max_drawdown_pct, reserve_cash_pct, shariah_strictness,
                        cycle_coins_json, watchlist_coins_json, updated_iso
                 FROM user_profile WHERE id = 1",
                [],
                |r| {
                    let ob: i64 = r.get(0)?;
                    let bp: i64 = r.get(5)?;
                    let cyc_s: String = r.get(11)?;
                    let wl_s: String = r.get(12)?;
                    Ok(UserProfile {
                        onboarding_completed: ob != 0,
                        user_name: r.get(1)?,
                        display_currency: r.get(2)?,
                        theme_mode: r.get(3)?,
                        execution_mode: r.get(4)?,
                        autonomy_mode: autonomy_mode_meta.clone(),
                        account_environment: String::new(),
                        ai_mode: String::new(),
                        keep_awake_enabled,
                        auto_net_refresh_enabled,
                        bot_paused: bp != 0,
                        max_coin_alloc_pct: r.get(6)?,
                        daily_loss_stop_pct: r.get(7)?,
                        max_drawdown_pct: r.get(8)?,
                        reserve_cash_pct: r.get(9)?,
                        shariah_strictness: r.get(10)?,
                        cycle_coins: serde_json::from_str(&cyc_s).unwrap_or_default(),
                        watchlist_coins: serde_json::from_str(&wl_s).unwrap_or_default(),
                        pinned_coins: pinned_coins.clone(),
                        excluded_coins: excluded_coins.clone(),
                        manage_existing_holdings,
                        zakat_silver_aed_per_g,
                        zakat_gold_aed_per_g,
                        updated_iso: r.get(13)?,
                    })
                },
            )
            .optional()
            .map_err(|e| format!("failed reading user_profile: {e}"))?;
        let mut out = row.unwrap_or_default();

        let env = match account_env_meta.trim().to_ascii_lowercase().as_str() {
            "live" => "live".to_string(),
            "testnet" => "testnet".to_string(),
            _ => {
                if out.execution_mode.eq_ignore_ascii_case("testnet") {
                    "testnet".to_string()
                } else {
                    "live".to_string()
                }
            }
        };
        let ai_mode = match ai_mode_meta.trim().to_ascii_lowercase().as_str() {
            "autonomous" => "autonomous".to_string(),
            "manual" => "manual".to_string(),
            "advisory" => "advisory".to_string(),
            _ => {
                if out.execution_mode.eq_ignore_ascii_case("advisory") {
                    "advisory".to_string()
                } else if autonomy_mode_meta == "manual" {
                    "manual".to_string()
                } else {
                    "autonomous".to_string()
                }
            }
        };

        out.account_environment = env;
        out.ai_mode = ai_mode.clone();
        out.autonomy_mode = if ai_mode == "manual" {
            "manual".to_string()
        } else {
            "autonomous".to_string()
        };
        out.execution_mode = if out.account_environment == "testnet" {
            "testnet".to_string()
        } else if out.ai_mode == "advisory" {
            "advisory".to_string()
        } else {
            "auto_guarded".to_string()
        };
        out.pinned_coins = pinned_coins;
        out.excluded_coins = excluded_coins;
        out.keep_awake_enabled = keep_awake_enabled;
        out.auto_net_refresh_enabled = auto_net_refresh_enabled;
        out.manage_existing_holdings = manage_existing_holdings;
        out.zakat_silver_aed_per_g = zakat_silver_aed_per_g;
        out.zakat_gold_aed_per_g = zakat_gold_aed_per_g;
        Ok(out)
    }

    pub fn update_profile(&self, req: &UpdateProfileRequest) -> Result<UserProfile, String> {
        let mut p = self.get_profile()?;
        if let Some(v) = req.onboarding_completed {
            p.onboarding_completed = v;
        }
        if let Some(ref v) = req.user_name {
            p.user_name = v.trim().chars().take(48).collect();
        }
        if let Some(ref v) = req.display_currency {
            let c = v.trim().to_ascii_uppercase();
            if matches!(
                c.as_str(),
                "USD" | "AED" | "SAR" | "EUR" | "GBP" | "USDT" | "MYR" | "PKR" | "INR" | "TRY"
            ) {
                p.display_currency = c;
            }
        }
        if let Some(ref v) = req.theme_mode {
            let t = v.trim().to_ascii_lowercase();
            if matches!(t.as_str(), "auto" | "light" | "dark") {
                p.theme_mode = t;
            }
        }
        // Legacy fields map cleanly into orthogonal (account_environment, ai_mode)
        if let Some(ref v) = req.execution_mode {
            let m = v.trim().to_ascii_lowercase();
            if m == "testnet" {
                if req.account_environment.is_none() {
                    p.account_environment = "testnet".to_string();
                }
            } else if m == "advisory" {
                if req.account_environment.is_none() {
                    p.account_environment = "live".to_string();
                }
                if req.ai_mode.is_none() {
                    p.ai_mode = "advisory".to_string();
                }
            } else if m == "auto_guarded" || m == "live" {
                if req.account_environment.is_none() {
                    p.account_environment = "live".to_string();
                }
                if req.ai_mode.is_none() && p.ai_mode == "advisory" {
                    p.ai_mode = p.autonomy_mode.clone();
                }
            }
        }
        if let Some(ref v) = req.autonomy_mode {
            let a = v.trim().to_ascii_lowercase();
            if matches!(a.as_str(), "autonomous" | "manual") && req.ai_mode.is_none() {
                p.ai_mode = a;
            }
        }
        // Explicit divided Round 3 fields take precedence
        if let Some(ref v) = req.account_environment {
            let e = v.trim().to_ascii_lowercase();
            if matches!(e.as_str(), "testnet" | "live") {
                p.account_environment = e;
            }
        }
        if let Some(ref v) = req.ai_mode {
            let m = v.trim().to_ascii_lowercase();
            if matches!(m.as_str(), "autonomous" | "manual" | "advisory") {
                p.ai_mode = m;
            }
        }
        // Canonical bidirectional sync
        p.autonomy_mode = if p.ai_mode == "manual" {
            "manual".to_string()
        } else {
            "autonomous".to_string()
        };
        p.execution_mode = if p.account_environment == "testnet" {
            "testnet".to_string()
        } else if p.ai_mode == "advisory" {
            "advisory".to_string()
        } else {
            "auto_guarded".to_string()
        };
        if let Some(v) = req.keep_awake_enabled {
            p.keep_awake_enabled = v;
        }
        if let Some(v) = req.auto_net_refresh_enabled {
            p.auto_net_refresh_enabled = v;
        }
        if let Some(v) = req.manage_existing_holdings {
            p.manage_existing_holdings = v;
        }
        if let Some(v) = req.zakat_silver_aed_per_g {
            if v.is_finite() && v > 0.1 {
                p.zakat_silver_aed_per_g = ((v.clamp(0.5, 500.0)) * 100.0).round() / 100.0;
            }
        }
        if let Some(v) = req.zakat_gold_aed_per_g {
            if v.is_finite() && v > 1.0 {
                p.zakat_gold_aed_per_g = ((v.clamp(10.0, 10_000.0)) * 100.0).round() / 100.0;
            }
        }
        if let Some(v) = req.bot_paused {
            p.bot_paused = v;
        }
        // Monitoring Only (advisory) strictly blocks active execution
        if p.ai_mode == "advisory" {
            p.bot_paused = true;
        }
        if let Some(v) = req.max_coin_alloc_pct {
            if v.is_finite() {
                p.max_coin_alloc_pct = v.clamp(2.0, 50.0);
            }
        }
        if let Some(v) = req.daily_loss_stop_pct {
            if v.is_finite() {
                p.daily_loss_stop_pct = v.clamp(0.5, 15.0);
            }
        }
        if let Some(v) = req.max_drawdown_pct {
            if v.is_finite() {
                p.max_drawdown_pct = v.clamp(2.0, 35.0);
            }
        }
        if let Some(v) = req.reserve_cash_pct {
            if v.is_finite() {
                p.reserve_cash_pct = v.clamp(0.0, 80.0);
            }
        }
        if let Some(ref v) = req.shariah_strictness {
            let s = v.trim().to_ascii_lowercase();
            if s == "strict" {
                p.shariah_strictness = "strict".to_string();
            } else if matches!(s.as_str(), "balanced" | "majority") {
                p.shariah_strictness = "balanced".to_string();
            }
        }
        if let Some(ref coins) = req.cycle_coins {
            p.cycle_coins = coins
                .iter()
                .map(|s| normalize_symbol(s))
                .collect::<Vec<_>>();
            p.cycle_coins.sort();
            p.cycle_coins.dedup();
        }
        if let Some(ref coins) = req.watchlist_coins {
            p.watchlist_coins = coins
                .iter()
                .map(|s| normalize_symbol(s))
                .collect::<Vec<_>>();
            p.watchlist_coins.sort();
            p.watchlist_coins.dedup();
        }
        if let Some(ref coins) = req.pinned_coins {
            p.pinned_coins = coins
                .iter()
                .map(|s| normalize_symbol(s))
                .collect::<Vec<_>>();
            p.pinned_coins.sort();
            p.pinned_coins.dedup();
        }
        if let Some(ref coins) = req.excluded_coins {
            p.excluded_coins = coins
                .iter()
                .map(|s| normalize_symbol(s))
                .collect::<Vec<_>>();
            p.excluded_coins.sort();
            p.excluded_coins.dedup();
        }
        p.updated_iso = Utc::now().to_rfc3339();

        let cyc_json = serde_json::to_string(&p.cycle_coins).unwrap_or_else(|_| "[]".into());
        let wl_json = serde_json::to_string(&p.watchlist_coins).unwrap_or_else(|_| "[]".into());
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO user_profile(
                    id, onboarding_completed, user_name, display_currency, theme_mode,
                    execution_mode, bot_paused, max_coin_alloc_pct, daily_loss_stop_pct,
                    max_drawdown_pct, reserve_cash_pct, shariah_strictness,
                    cycle_coins_json, watchlist_coins_json, updated_iso
                ) VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                ON CONFLICT(id) DO UPDATE SET
                    onboarding_completed = excluded.onboarding_completed,
                    user_name = excluded.user_name,
                    display_currency = excluded.display_currency,
                    theme_mode = excluded.theme_mode,
                    execution_mode = excluded.execution_mode,
                    bot_paused = excluded.bot_paused,
                    max_coin_alloc_pct = excluded.max_coin_alloc_pct,
                    daily_loss_stop_pct = excluded.daily_loss_stop_pct,
                    max_drawdown_pct = excluded.max_drawdown_pct,
                    reserve_cash_pct = excluded.reserve_cash_pct,
                    shariah_strictness = excluded.shariah_strictness,
                    cycle_coins_json = excluded.cycle_coins_json,
                    watchlist_coins_json = excluded.watchlist_coins_json,
                    updated_iso = excluded.updated_iso",
                params![
                    if p.onboarding_completed { 1_i64 } else { 0_i64 },
                    p.user_name,
                    p.display_currency,
                    p.theme_mode,
                    p.execution_mode,
                    if p.bot_paused { 1_i64 } else { 0_i64 },
                    p.max_coin_alloc_pct,
                    p.daily_loss_stop_pct,
                    p.max_drawdown_pct,
                    p.reserve_cash_pct,
                    p.shariah_strictness,
                    cyc_json,
                    wl_json,
                    p.updated_iso
                ],
            )
            .map_err(|e| format!("failed updating user_profile: {e}"))?;

        if let Some(ref nisab) = req.nisab_standard {
            let norm = if nisab == "gold_85g" { "gold_85g" } else { "silver_595g" };
            let _ = guard.execute(
                "UPDATE account_config SET nisab_standard = ?1 WHERE id = 1",
                params![norm],
            );
        }
        if let Some(hawl) = req.hawl_day {
            let clamped = hawl.clamp(1, HAWL_LUNAR_DAYS);
            let start = (Utc::now() - Duration::days((clamped.saturating_sub(1)) as i64)).to_rfc3339();
            let _ = guard.execute(
                "UPDATE account_config SET hawl_day = ?1, hawl_start_iso = ?2 WHERE id = 1",
                params![clamped, start],
            );
        }
        if req.onboarding_completed == Some(true) {
            let _ = guard.execute(
                "UPDATE account_config SET initialized = 1, base_currency = ?1 WHERE id = 1",
                params![p.display_currency],
            );
        }
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('autonomy_mode', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![p.autonomy_mode],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('account_environment', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![p.account_environment],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('ai_mode', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![p.ai_mode],
        );
        let pin_json = serde_json::to_string(&p.pinned_coins).unwrap_or_else(|_| "[]".into());
        let excl_json = serde_json::to_string(&p.excluded_coins).unwrap_or_else(|_| "[]".into());
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('pinned_coins_json', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![pin_json],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('excluded_coins_json', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![excl_json],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('keep_awake_enabled', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![if p.keep_awake_enabled { "1" } else { "0" }],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('auto_net_refresh_enabled', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![if p.auto_net_refresh_enabled { "1" } else { "0" }],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('manage_existing_holdings', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![if p.manage_existing_holdings { "1" } else { "0" }],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('zakat_silver_aed_per_g', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![format!("{:.2}", p.zakat_silver_aed_per_g)],
        );
        let _ = guard.execute(
            "INSERT INTO app_meta(k, v) VALUES('zakat_gold_aed_per_g', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![format!("{:.2}", p.zakat_gold_aed_per_g)],
        );
        if req.zakat_silver_aed_per_g.is_some() || req.zakat_gold_aed_per_g.is_some() {
            let rate_now = Utc::now().to_rfc3339();
            let _ = guard.execute(
                "INSERT INTO app_meta(k, v) VALUES('zakat_metal_rates_updated_iso', ?1)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![rate_now],
            );
        }
        Ok(p)
    }

    /// Returns user-pinned Halal coins (`*USDT`), prioritizing them across screening and autonomous Spot cycles.
    pub fn get_pinned_coins(&self) -> Vec<String> {
        serde_json::from_str(&self.get_meta("pinned_coins_json", "[]")).unwrap_or_default()
    }

    /// Returns user-excluded coins (`*USDT`); Autonomous Aras AI strictly never buys excluded coins.
    pub fn get_excluded_coins(&self) -> Vec<String> {
        serde_json::from_str(&self.get_meta("excluded_coins_json", "[]")).unwrap_or_default()
    }

    /// Pins a Shariah-compliant coin into `pinned_coins` & `cycle_coins`, removing it from `excluded_coins`.
    pub fn pin_coin(&self, symbol: &str) -> Result<(Vec<String>, Vec<String>), String> {
        let sym = normalize_symbol(symbol);
        if self.red_symbols().contains(&sym) {
            return Err(format!(
                "Cannot pin {sym}: it is flagged non-compliant by Shariah screening."
            ));
        }
        let mut prof = self.get_profile()?;
        if !prof.pinned_coins.contains(&sym) {
            prof.pinned_coins.push(sym.clone());
            prof.pinned_coins.sort();
            prof.pinned_coins.dedup();
        }
        prof.excluded_coins.retain(|c| c != &sym);
        if !prof.cycle_coins.contains(&sym) {
            prof.cycle_coins.push(sym.clone());
            prof.cycle_coins.sort();
            prof.cycle_coins.dedup();
        }
        let req = UpdateProfileRequest {
            cycle_coins: Some(prof.cycle_coins),
            pinned_coins: Some(prof.pinned_coins),
            excluded_coins: Some(prof.excluded_coins),
            ..Default::default()
        };
        let updated = self.update_profile(&req)?;
        Ok((updated.pinned_coins, updated.excluded_coins))
    }

    /// Excludes a coin from Autonomous/Lab purchases and removes it from active cycle, pins, and watchlist.
    pub fn exclude_coin(&self, symbol: &str) -> Result<(Vec<String>, Vec<String>), String> {
        let sym = normalize_symbol(symbol);
        let mut prof = self.get_profile()?;
        if !prof.excluded_coins.contains(&sym) {
            prof.excluded_coins.push(sym.clone());
            prof.excluded_coins.sort();
            prof.excluded_coins.dedup();
        }
        prof.pinned_coins.retain(|c| c != &sym);
        prof.cycle_coins.retain(|c| c != &sym);
        prof.watchlist_coins.retain(|c| c != &sym);
        let req = UpdateProfileRequest {
            cycle_coins: Some(prof.cycle_coins),
            watchlist_coins: Some(prof.watchlist_coins),
            pinned_coins: Some(prof.pinned_coins),
            excluded_coins: Some(prof.excluded_coins),
            ..Default::default()
        };
        let updated = self.update_profile(&req)?;
        Ok((updated.pinned_coins, updated.excluded_coins))
    }

    /// Re-enables a previously excluded coin so Aras AI may consider it again.
    pub fn restore_coin(&self, symbol: &str) -> Result<(Vec<String>, Vec<String>), String> {
        let sym = normalize_symbol(symbol);
        let mut prof = self.get_profile()?;
        prof.excluded_coins.retain(|c| c != &sym);
        let req = UpdateProfileRequest {
            excluded_coins: Some(prof.excluded_coins),
            ..Default::default()
        };
        let updated = self.update_profile(&req)?;
        Ok((updated.pinned_coins, updated.excluded_coins))
    }

    /// Returns total real synced account equity in USD from SQLite ledger (`cash + positions`).
    pub fn get_synced_account_total_usd(&self, usd_to_aed: f64) -> f64 {
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let cash_sub = self
            .get_config()
            .map(|c| c.cash_balance_subfils.max(0))
            .unwrap_or(0);
        let pos_sub: i64 = self
            .list_positions()
            .unwrap_or_default()
            .iter()
            .map(|p| p.value_subfils.max(0))
            .sum();
        let total_sub = cash_sub.saturating_add(pos_sub);
        ((total_sub as f64 / (fx * 10_000.0)) * 100.0).round() / 100.0
    }

    /// Returns `(pending_unclassified_outflow_usd, pending_unclassified_inflow_usd)` suspense totals.
    pub fn get_pending_unclassified_usd(&self, usd_to_aed: f64) -> (f64, f64) {
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let out_sub = self
            .get_meta("pending_unclassified_outflow_subfils", "0")
            .parse::<i64>()
            .unwrap_or(0)
            .max(0);
        let in_sub = self
            .get_meta("pending_unclassified_inflow_subfils", "0")
            .parse::<i64>()
            .unwrap_or(0)
            .max(0);
        let out_usd = ((out_sub as f64 / (fx * 10_000.0)) * 100.0).round() / 100.0;
        let in_usd = ((in_sub as f64 / (fx * 10_000.0)) * 100.0).round() / 100.0;
        (out_usd, in_usd)
    }

    fn map_notification_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<NotificationRow> {
        Ok(NotificationRow {
            id: r.get(0)?,
            kind: r.get(1)?,
            severity: r.get(2)?,
            title: r.get(3)?,
            message: r.get(4)?,
            amount_usd: r.get(5)?,
            created_utc: r.get(6)?,
            read: r.get::<_, i64>(7)? != 0,
            resolved: r.get::<_, i64>(8)? != 0,
            resolution_kind: r.get(9)?,
            resolution_note: r.get(10)?,
            requires_prompt: r.get::<_, i64>(11)? != 0,
            dedup_key: r.get::<_, String>(12).unwrap_or_default(),
            archived: r.get::<_, i64>(13).unwrap_or(0) != 0,
            resolved_utc: r.get::<_, String>(14).unwrap_or_default(),
            updated_utc: r.get::<_, String>(15).unwrap_or_default(),
        })
    }

    /// Returns active (un-archived) notifications for the live inbox.
    pub fn list_notifications(&self, limit: usize) -> Result<Vec<NotificationRow>, String> {
        self.list_notifications_filtered(limit, false)
    }

    /// Returns active notifications (`include_archived == false`) or full inbox + history (`true`).
    pub fn list_notifications_filtered(
        &self,
        limit: usize,
        include_archived: bool,
    ) -> Result<Vec<NotificationRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let sql = if include_archived {
            "SELECT id, kind, severity, title, message, amount_usd, created_utc,
                    read, resolved, resolution_kind, resolution_note, requires_prompt,
                    dedup_key, archived, resolved_utc, updated_utc
             FROM notifications
             ORDER BY archived ASC, resolved ASC, id DESC LIMIT ?1"
        } else {
            "SELECT id, kind, severity, title, message, amount_usd, created_utc,
                    read, resolved, resolution_kind, resolution_note, requires_prompt,
                    dedup_key, archived, resolved_utc, updated_utc
             FROM notifications
             WHERE archived = 0
             ORDER BY resolved ASC, read ASC, id DESC LIMIT ?1"
        };
        let mut stmt = guard
            .prepare(sql)
            .map_err(|e| format!("prepare notifications failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 120) as i64], Self::map_notification_row)
            .map_err(|e| format!("query notifications failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect notifications failed: {e}"))?;
        Ok(rows)
    }

    /// Returns resolved/dismissed history rows (`archived = 1`) ordered newest first.
    pub fn list_archived_notifications(&self, limit: usize) -> Result<Vec<NotificationRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, kind, severity, title, message, amount_usd, created_utc,
                        read, resolved, resolution_kind, resolution_note, requires_prompt,
                        dedup_key, archived, resolved_utc, updated_utc
                 FROM notifications
                 WHERE archived = 1
                 ORDER BY CASE WHEN resolved_utc != '' THEN resolved_utc ELSE created_utc END DESC, id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("prepare archived notifications failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], Self::map_notification_row)
            .map_err(|e| format!("query archived notifications failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect archived notifications failed: {e}"))?;
        Ok(rows)
    }

    pub fn unread_notifications_count(&self) -> usize {
        let Ok(guard) = self.conn.lock() else {
            return 0;
        };
        guard
            .query_row(
                "SELECT COUNT(*) FROM notifications
                 WHERE archived = 0
                   AND read = 0
                   AND resolved = 0
                   AND (
                     requires_prompt = 1
                     OR lower(severity) IN ('warn', 'warning', 'danger', 'error')
                     OR lower(kind) LIKE '%ip_change%'
                     OR lower(kind) LIKE '%shariah%'
                     OR lower(kind) LIKE '%gap%'
                     OR lower(kind) LIKE '%mismatch%'
                     OR lower(kind) LIKE '%drawdown%'
                     OR lower(kind) LIKE '%hawl%'
                   )",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            .max(0) as usize
    }

    pub fn insert_simple_notification(
        &self,
        kind: &str,
        severity: &str,
        title: &str,
        message: &str,
    ) -> Result<i64, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();
        guard
            .execute(
                "INSERT INTO notifications(
                    kind, severity, title, message, amount_usd, amount_subfils,
                    created_utc, read, resolved, resolution_kind, resolution_note, requires_prompt,
                    dedup_key, archived, resolved_utc, updated_utc
                 ) VALUES (?1, ?2, ?3, ?4, 0.0, 0, ?5, 0, 0, '', '', 0, '', 0, '', ?5)",
                params![kind, severity, title, message, now],
            )
            .map_err(|e| format!("insert notification failed: {e}"))?;
        Ok(guard.last_insert_rowid())
    }

    /// Idempotent active-alert upsert keyed by deterministic `dedup_key`.
    /// - If an active unresolved row with `dedup_key` exists: updates it in-place (never stacks duplicates).
    /// - If `reopen_if_changed` is true and the message materially changed (e.g. a brand-new IP hop),
    ///   re-marks it unread so the user sees the new condition.
    /// - If the user explicitly dismissed the exact same non-blocking notice earlier and `reopen_if_changed`
    ///   is false (e.g. pre-existing unmanaged RED holding), respects the dismissal without re-spamming.
    pub fn upsert_active_notification(
        &self,
        dedup_key: &str,
        kind: &str,
        severity: &str,
        title: &str,
        message: &str,
        reopen_if_changed: bool,
    ) -> Result<Option<i64>, String> {
        let clean_key = dedup_key.trim();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();

        if !clean_key.is_empty() {
            let active: Option<(i64, String, String)> = guard
                .query_row(
                    "SELECT id, title, message FROM notifications
                     WHERE dedup_key = ?1 AND resolved = 0 AND archived = 0
                     ORDER BY id DESC LIMIT 1",
                    params![clean_key],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()
                .map_err(|e| format!("upsert active notification lookup failed: {e}"))?;

            if let Some((eid, old_title, old_msg)) = active {
                let changed = old_title != title || old_msg != message;
                if reopen_if_changed && changed {
                    guard
                        .execute(
                            "UPDATE notifications
                             SET kind = ?1, severity = ?2, title = ?3, message = ?4,
                                 read = 0, updated_utc = ?5
                             WHERE id = ?6",
                            params![kind, severity, title, message, now, eid],
                        )
                        .map_err(|e| format!("update active notification failed: {e}"))?;
                    return Ok(Some(eid));
                }
                if changed {
                    let _ = guard.execute(
                        "UPDATE notifications
                         SET severity = ?1, title = ?2, message = ?3, updated_utc = ?4
                         WHERE id = ?5",
                        params![severity, title, message, now, eid],
                    );
                }
                return Ok(None);
            }

            if !reopen_if_changed {
                let prev_dismissed: Option<String> = guard
                    .query_row(
                        "SELECT resolution_kind FROM notifications
                         WHERE dedup_key = ?1
                         ORDER BY id DESC LIMIT 1",
                        params![clean_key],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(|e| format!("check dismissed notification failed: {e}"))?;
                if matches!(
                    prev_dismissed.as_deref(),
                    Some("dismissed_by_user") | Some("acknowledged_preexisting")
                ) {
                    return Ok(None);
                }
            }
        }

        guard
            .execute(
                "INSERT INTO notifications(
                    kind, severity, title, message, amount_usd, amount_subfils,
                    created_utc, read, resolved, resolution_kind, resolution_note, requires_prompt,
                    dedup_key, archived, resolved_utc, updated_utc
                 ) VALUES (?1, ?2, ?3, ?4, 0.0, 0, ?5, 0, 0, '', '', 0, ?6, 0, '', ?5)",
                params![kind, severity, title, message, now, clean_key],
            )
            .map_err(|e| format!("insert active notification failed: {e}"))?;
        Ok(Some(guard.last_insert_rowid()))
    }

    /// Backwards-compatible dedup wrapper delegating to `upsert_active_notification`.
    pub fn insert_dedup_notification(
        &self,
        kind: &str,
        severity: &str,
        title: &str,
        message: &str,
        _dedup_window_secs: i64,
    ) -> Result<Option<i64>, String> {
        let sym = extract_usdt_symbol(title).or_else(|| extract_usdt_symbol(message));
        let key = match sym {
            Some(s) => format!("{kind}:{s}"),
            None => format!("{kind}:{}", title.trim()),
        };
        self.upsert_active_notification(&key, kind, severity, title, message, false)
    }

    pub fn mark_notifications_read(&self, id: Option<i64>, all: bool) -> Result<usize, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        if all || id.is_none() {
            let n = guard
                .execute(
                    "UPDATE notifications SET read = 1 WHERE archived = 0 AND read = 0",
                    [],
                )
                .map_err(|e| format!("mark all notifications read failed: {e}"))?;
            Ok(n)
        } else if let Some(nid) = id {
            let n = guard
                .execute("UPDATE notifications SET read = 1 WHERE id = ?1", params![nid])
                .map_err(|e| format!("mark notification read failed: {e}"))?;
            Ok(n)
        } else {
            Ok(0)
        }
    }

    /// Dismisses/archives notifications cleanly so handled items leave Active views and stay in History.
    /// `mode`: `"single"` (requires `id`), `"read_and_resolved"`, or `"all"`.
    pub fn dismiss_notifications(&self, id: Option<i64>, mode: &str) -> Result<usize, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();
        match mode.trim().to_ascii_lowercase().as_str() {
            "single" => {
                let Some(nid) = id else {
                    return Err("Notification id is required for single dismiss.".to_string());
                };
                let row: Option<(i64, i64)> = guard
                    .query_row(
                        "SELECT requires_prompt, resolved FROM notifications WHERE id = ?1",
                        params![nid],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()
                    .map_err(|e| format!("dismiss lookup failed: {e}"))?;
                let Some((req_prompt, is_resolved)) = row else {
                    return Ok(0);
                };
                let n = if req_prompt != 0 && is_resolved == 0 {
                    // Preserve accounting suspense guard: snooze out of active inbox without fabricating a classification.
                    guard
                        .execute(
                            "UPDATE notifications
                             SET read = 1, archived = 1, resolution_kind = 'dismiss_remind_later',
                                 resolution_note = 'Snoozed by user from Notification Center',
                                 updated_utc = ?1
                             WHERE id = ?2",
                            params![now, nid],
                        )
                        .map_err(|e| format!("snooze prompt notification failed: {e}"))?
                } else {
                    guard
                        .execute(
                            "UPDATE notifications
                             SET read = 1, archived = 1, resolved = 1,
                                 resolution_kind = CASE WHEN resolved = 0 OR resolution_kind = '' THEN 'dismissed_by_user' ELSE resolution_kind END,
                                 resolved_utc = CASE WHEN resolved_utc = '' THEN ?1 ELSE resolved_utc END,
                                 updated_utc = ?1
                             WHERE id = ?2",
                            params![now, nid],
                        )
                        .map_err(|e| format!("dismiss notification failed: {e}"))?
                };
                Ok(n)
            }
            "read_and_resolved" => {
                let n = guard
                    .execute(
                        "UPDATE notifications
                         SET archived = 1,
                             resolved = CASE WHEN requires_prompt = 0 THEN 1 ELSE resolved END,
                             resolution_kind = CASE
                                 WHEN resolved = 0 AND requires_prompt = 0 AND resolution_kind = '' THEN 'dismissed_by_user'
                                 ELSE resolution_kind
                             END,
                             resolved_utc = CASE WHEN resolved_utc = '' THEN ?1 ELSE resolved_utc END,
                             updated_utc = ?1
                         WHERE archived = 0
                           AND (resolved = 1 OR (read = 1 AND requires_prompt = 0))",
                        params![now],
                    )
                    .map_err(|e| format!("clear read/resolved notifications failed: {e}"))?;
                Ok(n)
            }
            "all" => {
                let n = guard
                    .execute(
                        "UPDATE notifications
                         SET read = 1,
                             archived = 1,
                             resolved = 1,
                             resolution_kind = CASE WHEN resolved = 0 OR resolution_kind = '' THEN 'dismissed_by_user' ELSE resolution_kind END,
                             resolved_utc = CASE WHEN resolved_utc = '' THEN ?1 ELSE resolved_utc END,
                             updated_utc = ?1
                         WHERE archived = 0 AND (requires_prompt = 0 OR resolved = 1)",
                        params![now],
                    )
                    .map_err(|e| format!("dismiss all notifications failed: {e}"))?;
                Ok(n)
            }
            other => Err(format!("Unsupported dismiss mode '{other}'.")),
        }
    }

    /// Resolves & optionally archives all active notifications matching an exact `dedup_key`.
    pub fn resolve_notifications_by_dedup_key(
        &self,
        dedup_key: &str,
        resolution_kind: &str,
        resolution_note: &str,
        auto_archive: bool,
    ) -> Result<usize, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();
        let arch = if auto_archive { 1i64 } else { 0i64 };
        let n = guard
            .execute(
                "UPDATE notifications
                 SET read = 1, resolved = 1, archived = MAX(archived, ?1), requires_prompt = 0,
                     resolution_kind = ?2, resolution_note = ?3,
                     resolved_utc = ?4, updated_utc = ?4
                 WHERE dedup_key = ?5 AND (resolved = 0 OR archived = 0)",
                params![arch, resolution_kind, resolution_note, now, dedup_key],
            )
            .map_err(|e| format!("resolve notifications by dedup_key failed: {e}"))?;
        Ok(n)
    }

    /// Resolves & optionally archives all active notifications whose `kind` matches `kind_pattern` (SQL LIKE).
    pub fn resolve_notifications_by_kind_pattern(
        &self,
        kind_pattern: &str,
        resolution_kind: &str,
        resolution_note: &str,
        auto_archive: bool,
    ) -> Result<usize, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let now = Utc::now().to_rfc3339();
        let arch = if auto_archive { 1i64 } else { 0i64 };
        let n = guard
            .execute(
                "UPDATE notifications
                 SET read = 1, resolved = 1, archived = MAX(archived, ?1), requires_prompt = 0,
                     resolution_kind = ?2, resolution_note = ?3,
                     resolved_utc = ?4, updated_utc = ?4
                 WHERE kind LIKE ?5 AND (resolved = 0 OR archived = 0)",
                params![arch, resolution_kind, resolution_note, now, kind_pattern],
            )
            .map_err(|e| format!("resolve notifications by kind failed: {e}"))?;
        Ok(n)
    }

    /// Deterministic bidirectional lifecycle reconciler across IP Monitor, Shariah RED holdings,
    /// balance reconciliation suspense, software updater, and Lunar Hawl Day 354 completion.
    /// Self-heals any drift between internal subsystem truth and active notifications.
    pub fn reconcile_notification_lifecycles(
        &self,
        usd_to_aed: f64,
        current_app_version: &str,
    ) -> Result<usize, String> {
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let mut changed_total = 0usize;

        // 1. IP Monitor <-> public_ip_changed notifications
        let cur_ip = self.get_meta("ip_monitor_current_ip", "");
        let wl_ip = self.get_meta("ip_monitor_whitelisted_ip", "");
        let needs_ip_upd = self.get_meta("ip_monitor_needs_binance_update", "0") == "1";
        let ip_matches = !cur_ip.is_empty() && !wl_ip.is_empty() && cur_ip == wl_ip;
        if ip_matches && needs_ip_upd {
            let _ = self.set_meta("ip_monitor_needs_binance_update", "0");
        }
        if !needs_ip_upd || ip_matches {
            changed_total += self
                .resolve_notifications_by_kind_pattern(
                    "public_ip_changed",
                    "ip_reconciled",
                    "Current public IP matches whitelisted Binance API IP.",
                    true,
                )
                .unwrap_or(0);
        }

        // 2. Shariah RED holdings <-> shariah_red_review:<SYM> notifications
        let live_positions = self.list_positions().unwrap_or_default();
        let red_set = self.red_symbols();
        let mut active_red_syms: std::collections::HashSet<String> = std::collections::HashSet::new();
        for p in &live_positions {
            let sym_u = p.symbol.to_ascii_uppercase();
            let val_usd = (p.value_subfils.max(0) as f64) / (fx * 10_000.0);
            let is_red = red_set.contains(&sym_u) || p.halal_status.eq_ignore_ascii_case("RED");
            if is_red && p.qty_sats > 0 && val_usd >= 10.0 {
                active_red_syms.insert(sym_u);
            }
        }
        let open_notifs = self.list_notifications(100).unwrap_or_default();
        for n in &open_notifs {
            if n.kind == "shariah_red_review" && !n.resolved {
                let sym = n
                    .dedup_key
                    .strip_prefix("shariah_red_review:")
                    .map(|s| s.to_ascii_uppercase())
                    .or_else(|| extract_usdt_symbol(&n.title))
                    .or_else(|| extract_usdt_symbol(&n.message));
                let still_red = sym
                    .as_ref()
                    .map(|s| active_red_syms.contains(s))
                    .unwrap_or(false);
                if !still_red {
                    let key = if !n.dedup_key.is_empty() {
                        n.dedup_key.clone()
                    } else if let Some(s) = sym {
                        format!("shariah_red_review:{s}")
                    } else {
                        String::new()
                    };
                    if !key.is_empty() {
                        changed_total += self
                            .resolve_notifications_by_dedup_key(
                                &key,
                                "shariah_cleared",
                                "Holding was unwound, dropped below dust, or is now compliant.",
                                true,
                            )
                            .unwrap_or(0);
                    } else {
                        changed_total += self.dismiss_notifications(Some(n.id), "single").unwrap_or(0);
                    }
                }
            }
        }

        // 3. Balance mismatch suspense <-> balance_mismatch_* notifications
        let pend_out: i64 = self
            .get_meta("pending_unclassified_outflow_subfils", "0")
            .parse::<i64>()
            .unwrap_or(0)
            .max(0);
        let pend_in: i64 = self
            .get_meta("pending_unclassified_inflow_subfils", "0")
            .parse::<i64>()
            .unwrap_or(0)
            .max(0);
        if pend_out == 0 {
            changed_total += self
                .resolve_notifications_by_kind_pattern(
                    "balance_mismatch_outflow",
                    "auto_reconciled",
                    "Balance discrepancy reconciled to zero.",
                    true,
                )
                .unwrap_or(0);
        }
        if pend_in == 0 {
            changed_total += self
                .resolve_notifications_by_kind_pattern(
                    "balance_mismatch_inflow",
                    "auto_reconciled",
                    "Balance discrepancy reconciled to zero.",
                    true,
                )
                .unwrap_or(0);
        }

        // 4. Updater <-> update_available notifications + stale staged update cleanup
        let latest_remote = self.get_meta("latest_remote_version", current_app_version);
        if compare_semver_ge(current_app_version, &latest_remote) {
            changed_total += self
                .resolve_notifications_by_dedup_key(
                    "update_available",
                    "updated",
                    &format!("Running latest SBTA v{current_app_version}."),
                    true,
                )
                .unwrap_or(0);
        }
        let staged_ver = self.get_meta("staged_update_version", "");
        if !staged_ver.trim().is_empty() && compare_semver_ge(current_app_version, &staged_ver) {
            let _ = self.set_meta("staged_update_version", "");
            let _ = self.set_meta("staged_artifact_path", "");
            let _ = self.set_meta("staged_binary_path", "");
            let _ = self.set_meta("staged_install_mode", "");
        }

        // 5. Lunar Hawl Day 354 completion notification (never silently wrap without alerting!)
        if let Ok(cfg) = self.get_config() {
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&cfg.hawl_start_iso) {
                let days_elapsed = (Utc::now() - dt.with_timezone(&Utc)).num_days().max(0);
                if days_elapsed >= HAWL_LUNAR_DAYS as i64 {
                    let cycle_num = days_elapsed / (HAWL_LUNAR_DAYS as i64);
                    let dedup = format!("hawl_complete:{cycle_num}");
                    let _ = self.upsert_active_notification(
                        &dedup,
                        "hawl_complete",
                        "warn",
                        "Lunar Hawl complete: Zakat review ready",
                        "354 lunar days have elapsed since your Hawl start date. Open Statement & Zakat to verify Gold/Silver rates, review your Zakat calculation, and start the next Hawl cycle.",
                        false,
                    );
                }
            }
        }

        // 6. Auto-archive any resolved rows that somehow remained un-archived
        if let Ok(guard) = self.conn.lock() {
            let now = Utc::now().to_rfc3339();
            let archived_now = guard
                .execute(
                    "UPDATE notifications
                     SET archived = 1,
                         resolved_utc = CASE WHEN resolved_utc = '' THEN ?1 ELSE resolved_utc END
                     WHERE resolved = 1 AND archived = 0",
                    params![now],
                )
                .unwrap_or(0);
            changed_total += archived_now;
        }

        Ok(changed_total)
    }

    /// Starts a fresh Lunar Hawl cycle (Day 1 = today UTC) and auto-resolves any pending Hawl-complete alerts.
    pub fn start_new_hawl_cycle(&self) -> Result<String, String> {
        let now = Utc::now().to_rfc3339();
        {
            let guard = self
                .conn
                .lock()
                .map_err(|_| "ledger mutex poisoned".to_string())?;
            guard
                .execute(
                    "UPDATE account_config SET hawl_day = 1, hawl_start_iso = ?1 WHERE id = 1",
                    params![now],
                )
                .map_err(|e| format!("failed updating hawl_start_iso: {e}"))?;
        }
        let _ = self.resolve_notifications_by_kind_pattern(
            "hawl_complete",
            "hawl_rolled",
            "New 354-day Lunar Hawl cycle started after Zakat review.",
            true,
        );
        Ok(now)
    }

    /// Resolves a balance-mismatch notification atomically, moving funds cleanly from the
    /// unclassified suspense bucket into the Two-Layer Ledger while keeping exact 0.0000 discrepancy.
    pub fn resolve_notification(
        &self,
        id: i64,
        resolution_kind: &str,
        override_amount_usd: Option<f64>,
        note: Option<&str>,
        usd_to_aed: f64,
    ) -> Result<NotificationRow, String> {
        let clean_kind = match resolution_kind.trim().to_ascii_lowercase().as_str() {
            "personal_card_spend" => "personal_card_spend",
            "cash_withdrawal" => "cash_withdrawal",
            "external_transfer" => "external_transfer",
            "external_deposit" => "external_deposit",
            "dismiss_remind_later" => "dismiss_remind_later",
            other => {
                return Err(format!(
                    "Unsupported resolution choice '{other}'. Choose Card Spend, Cash Withdrawal, External Transfer, External Deposit, or Remind Me Later."
                ));
            }
        };
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let clean_note: String = note.unwrap_or("").trim().chars().take(200).collect();
        let now = Utc::now().to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("resolve notification tx failed: {e}"))?;

        let existing: Option<(String, i64, f64, i64)> = tx
            .query_row(
                "SELECT kind, amount_subfils, amount_usd, resolved FROM notifications WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .map_err(|e| format!("lookup notification failed: {e}"))?;

        let (notif_kind, stored_subfils, stored_usd, already_resolved) = existing
            .ok_or_else(|| "Notification not found.".to_string())?;

        if clean_kind == "dismiss_remind_later" {
            tx.execute(
                "UPDATE notifications
                 SET read = 1, archived = 1, requires_prompt = 0,
                     resolution_kind = 'dismiss_remind_later', resolution_note = ?1,
                     updated_utc = ?2
                 WHERE id = ?3",
                params![clean_note, now, id],
            )
            .map_err(|e| format!("snooze notification failed: {e}"))?;
        } else if already_resolved == 0 {
            let eff_subfils = if let Some(amt_u) = override_amount_usd.filter(|v| v.is_finite() && *v > 0.0) {
                (amt_u * fx * 10_000.0).round() as i64
            } else if stored_subfils > 0 {
                stored_subfils
            } else {
                (stored_usd.max(0.0) * fx * 10_000.0).round() as i64
            };

            let (layer, tx_type, meta_key, default_note) = match clean_kind {
                "personal_card_spend" => (
                    "personal",
                    "card_spend",
                    "pending_unclassified_outflow_subfils",
                    "Confirmed personal Binance Card spend (excluded from trading P&L)",
                ),
                "cash_withdrawal" => (
                    "personal",
                    "cash_withdrawal",
                    "pending_unclassified_outflow_subfils",
                    "Confirmed personal cash withdrawal (excluded from trading P&L)",
                ),
                "external_transfer" => (
                    "personal",
                    "external_transfer",
                    "pending_unclassified_outflow_subfils",
                    "Confirmed external transfer out (excluded from trading P&L)",
                ),
                _ => (
                    "funding",
                    "deposit",
                    "pending_unclassified_inflow_subfils",
                    "Confirmed external deposit into exchange balance",
                ),
            };

            // Only adjust suspense bucket matching direction; keep exact 0.0000 discrepancy!
            let is_inflow_notif = notif_kind == "balance_mismatch_inflow";
            let bucket_key = if is_inflow_notif && clean_kind == "external_deposit" {
                "pending_unclassified_inflow_subfils"
            } else {
                meta_key
            };
            let cur_pending: i64 = tx
                .query_row(
                    "SELECT v FROM app_meta WHERE k = ?1",
                    params![bucket_key],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
                .max(0);
            let cleared = eff_subfils.min(cur_pending);
            let remaining = cur_pending.saturating_sub(cleared);
            tx.execute(
                "INSERT INTO app_meta(k, v) VALUES(?1, ?2)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![bucket_key, remaining.to_string()],
            )
            .map_err(|e| format!("update suspense bucket failed: {e}"))?;

            if cleared > 0 {
                let entry_note = if clean_note.is_empty() {
                    default_note.to_string()
                } else {
                    clean_note.clone()
                };
                tx.execute(
                    "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
                     VALUES (?1, ?2, ?3, 'CASH', 0, ?4, 0, 0, ?5)",
                    params![now, layer, tx_type, cleared, entry_note],
                )
                .map_err(|e| format!("insert resolved classification entry failed: {e}"))?;
            }

            tx.execute(
                "UPDATE notifications
                 SET read = 1, resolved = 1, archived = 1, requires_prompt = 0,
                     resolution_kind = ?1, resolution_note = ?2,
                     resolved_utc = ?3, updated_utc = ?3
                 WHERE id = ?4",
                params![clean_kind, clean_note, now, id],
            )
            .map_err(|e| format!("mark notification resolved failed: {e}"))?;
        }

        let updated = tx
            .query_row(
                "SELECT id, kind, severity, title, message, amount_usd, created_utc,
                        read, resolved, resolution_kind, resolution_note, requires_prompt,
                        dedup_key, archived, resolved_utc, updated_utc
                 FROM notifications WHERE id = ?1",
                params![id],
                Self::map_notification_row,
            )
            .map_err(|e| format!("read resolved notification failed: {e}"))?;

        tx.commit()
            .map_err(|e| format!("commit notification resolution failed: {e}"))?;
        Ok(updated)
    }

    pub fn upsert_user_memory(
        &self,
        key: &str,
        category: &str,
        value: &str,
        source: &str,
        confidence: f64,
    ) -> Result<(), String> {
        let clean_key: String = key.trim().chars().take(64).collect();
        let clean_val: String = value.trim().chars().take(240).collect();
        if clean_key.is_empty() || clean_val.is_empty() {
            return Ok(());
        }
        let clean_cat = if category.trim().is_empty() {
            "preference".to_string()
        } else {
            category.trim().chars().take(32).collect()
        };
        let clean_src = if source.trim().is_empty() {
            "observed".to_string()
        } else {
            source.trim().chars().take(32).collect()
        };
        let conf = confidence.clamp(0.1, 1.0);
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO user_memories(key, category, value, source, confidence, updated_iso)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(key) DO UPDATE SET
                    category = excluded.category,
                    value = excluded.value,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_iso = excluded.updated_iso",
                params![clean_key, clean_cat, clean_val, clean_src, conf, now],
            )
            .map_err(|e| format!("failed upserting user_memory: {e}"))?;
        Ok(())
    }

    pub fn list_user_memories(&self, limit: usize) -> Result<Vec<UserMemoryItem>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, key, category, value, source, confidence, updated_iso
                 FROM user_memories
                 ORDER BY confidence DESC, updated_iso DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("failed preparing user_memories query: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |r| {
                Ok(UserMemoryItem {
                    id: r.get(0)?,
                    key: r.get(1)?,
                    category: r.get(2)?,
                    value: r.get(3)?,
                    source: r.get(4)?,
                    confidence: r.get(5)?,
                    updated_iso: r.get(6)?,
                })
            })
            .map_err(|e| format!("failed querying user_memories: {e}"))?;
        Ok(rows.flatten().collect())
    }

    pub fn delete_user_memory(&self, key: &str) -> Result<bool, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let n = guard
            .execute("DELETE FROM user_memories WHERE key = ?1", params![key.trim()])
            .map_err(|e| format!("failed deleting user_memory: {e}"))?;
        Ok(n > 0)
    }

    pub fn load_cmm_states(&self) -> Result<HashMap<String, CmmRecurrentState>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare("SELECT symbol, state_json FROM cmm_states")
            .map_err(|e| format!("failed preparing cmm_states query: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| format!("failed reading cmm_states: {e}"))?;
        let mut out = HashMap::new();
        for (sym, raw) in rows.flatten() {
            if let Ok(st) = serde_json::from_str::<CmmRecurrentState>(&raw) {
                out.insert(sym.to_ascii_uppercase(), st);
            }
        }
        Ok(out)
    }

    pub fn save_cmm_states(&self, states: &HashMap<String, CmmRecurrentState>) -> Result<(), String> {
        let now = Utc::now().to_rfc3339();
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("failed starting cmm_states tx: {e}"))?;
        for (sym, st) in states {
            let json = serde_json::to_string(st)
                .map_err(|e| format!("failed serializing cmm state: {e}"))?;
            tx.execute(
                "INSERT INTO cmm_states(symbol, state_json, step_count, updated_iso)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(symbol) DO UPDATE SET
                    state_json = excluded.state_json,
                    step_count = excluded.step_count,
                    updated_iso = excluded.updated_iso",
                params![sym.to_ascii_uppercase(), json, st.step_count as i64, now],
            )
            .map_err(|e| format!("failed saving cmm_state {sym}: {e}"))?;
        }
        tx.commit()
            .map_err(|e| format!("failed committing cmm_states tx: {e}"))
    }

    pub fn upsert_live_shariah_rows(
        &self,
        rows: &[SeedAuditRow],
        source_notes: &[String],
    ) -> Result<AuditResponse, String> {
        let now = Utc::now().to_rfc3339();
        {
            let mut guard = self
                .conn
                .lock()
                .map_err(|_| "ledger mutex poisoned".to_string())?;
            let tx = guard
                .transaction()
                .map_err(|e| format!("failed starting shariah upsert tx: {e}"))?;
            for row in rows {
                tx.execute(
                    "INSERT INTO shariah_audit(
                        symbol, name, consensus, ifg, cryptohalal, musaffa, aaoifi, rationale, last_checked_iso
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                    ON CONFLICT(symbol) DO UPDATE SET
                        name = excluded.name,
                        consensus = excluded.consensus,
                        ifg = excluded.ifg,
                        cryptohalal = excluded.cryptohalal,
                        musaffa = excluded.musaffa,
                        aaoifi = excluded.aaoifi,
                        rationale = excluded.rationale,
                        last_checked_iso = excluded.last_checked_iso",
                    params![
                        row.symbol,
                        row.name,
                        row.consensus,
                        row.ifg,
                        row.cryptohalal,
                        row.musaffa,
                        row.aaoifi,
                        row.rationale,
                        now
                    ],
                )
                .map_err(|e| format!("failed upserting shariah row {}: {e}", row.symbol))?;
            }
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('last_audit_iso', ?1)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![now],
            );
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('last_shariah_notes', ?1)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![source_notes.join(" | ")],
            );
            tx.commit()
                .map_err(|e| format!("failed committing shariah upsert tx: {e}"))?;
        }
        self.get_shariah_audit()
    }

    pub fn record_decision(
        &self,
        symbol: &str,
        action: &str,
        mode: &str,
        headline: &str,
        why_acted: &str,
        what_aras_saw: &str,
        guard_placed: &str,
        risk_note: &str,
        veto_code: &str,
        latency_us: i64,
    ) -> Result<DecisionRow, String> {
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO decisions(
                    ts_iso, symbol, action, mode, headline, why_acted,
                    what_aras_saw, guard_placed, risk_note, veto_code, latency_us
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    now,
                    symbol,
                    action,
                    mode,
                    headline,
                    why_acted,
                    what_aras_saw,
                    guard_placed,
                    risk_note,
                    veto_code,
                    latency_us
                ],
            )
            .map_err(|e| format!("failed recording decision: {e}"))?;
        let id = guard.last_insert_rowid();
        // Mirror every recorded decision/action into the unified append-only life log.
        let mirror_payload = serde_json::json!({
            "source": "decisions",
            "decision_id": id,
            "mode": mode,
            "headline": headline,
            "why_acted": why_acted,
            "what_aras_saw": what_aras_saw,
            "guard_placed": guard_placed,
            "risk_note": risk_note,
            "veto_code": veto_code,
            "latency_us": latency_us,
        })
        .to_string();
        let mirror_symbol = if symbol.trim().is_empty() {
            String::new()
        } else {
            normalize_symbol(symbol)
        };
        let _ = guard.execute(
            "INSERT INTO life_log(
                ts_iso, cycle_id, kind, symbol, action, model_version,
                parent_id, due_iso, price_usd, payload_json
             ) VALUES (?1, '', 'action', ?2, ?3, 'action_record_v1', NULL, '', 0.0, ?4)",
            params![now, mirror_symbol, action, mirror_payload],
        );
        Ok(DecisionRow {
            id,
            ts_iso: now,
            symbol: symbol.to_string(),
            action: action.to_string(),
            mode: mode.to_string(),
            headline: headline.to_string(),
            why_acted: why_acted.to_string(),
            what_aras_saw: what_aras_saw.to_string(),
            guard_placed: guard_placed.to_string(),
            risk_note: risk_note.to_string(),
            veto_code: veto_code.to_string(),
            latency_us,
        })
    }

    pub fn list_decisions(&self, limit: i64) -> Result<Vec<DecisionRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, symbol, action, mode, headline, why_acted,
                        what_aras_saw, guard_placed, risk_note, veto_code, latency_us
                 FROM decisions ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare decisions failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200)], |r| {
                Ok(DecisionRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    symbol: r.get(2)?,
                    action: r.get(3)?,
                    mode: r.get(4)?,
                    headline: r.get(5)?,
                    why_acted: r.get(6)?,
                    what_aras_saw: r.get(7)?,
                    guard_placed: r.get(8)?,
                    risk_note: r.get(9)?,
                    veto_code: r.get(10)?,
                    latency_us: r.get(11)?,
                })
            })
            .map_err(|e| format!("query decisions failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect decisions failed: {e}"))?;
        Ok(rows)
    }

    pub fn get_active_harness_layout(&self) -> Result<(HarnessLayoutConfig, Vec<HarnessLayoutRevision>), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, summary, applied_by, layout_json, active
                 FROM harness_layout ORDER BY id DESC LIMIT 20",
            )
            .map_err(|e| format!("prepare harness_layout failed: {e}"))?;
        let revs = stmt
            .query_map([], |r| {
                let raw: String = r.get(4)?;
                let act: i64 = r.get(5)?;
                Ok(HarnessLayoutRevision {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    summary: r.get(2)?,
                    applied_by: r.get(3)?,
                    config: serde_json::from_str(&raw).unwrap_or_default(),
                    active: act != 0,
                })
            })
            .map_err(|e| format!("query harness_layout failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect harness_layout failed: {e}"))?;

        let mut active_cfg = revs
            .iter()
            .find(|r| r.active)
            .or_else(|| revs.first())
            .map(|r| r.config.clone())
            .unwrap_or_default();
        if !active_cfg.overview_order.iter().any(|k| k == "trades") {
            if let Some(pos) = active_cfg
                .overview_order
                .iter()
                .position(|k| k == "capital_split")
            {
                active_cfg.overview_order.insert(pos + 1, "trades".to_string());
            } else {
                active_cfg.overview_order.push("trades".to_string());
            }
        }
        Ok((active_cfg, revs))
    }

    pub fn apply_harness_layout(
        &self,
        cfg: &HarnessLayoutConfig,
        summary: &str,
        applied_by: &str,
    ) -> Result<HarnessLayoutRevision, String> {
        // Strict allowlist validation on declarative layout keys
        let allowed_cards = ["hero", "capital_split", "trades", "positions", "recent_decisions"];
        let mut order: Vec<String> = cfg
            .overview_order
            .iter()
            .filter(|k| allowed_cards.contains(&k.as_str()))
            .cloned()
            .collect();
        for c in allowed_cards {
            if !order.iter().any(|x| x == c) {
                order.push(c.to_string());
            }
        }
        let hidden: Vec<String> = cfg
            .hidden_cards
            .iter()
            .filter(|k| allowed_cards.contains(&k.as_str()))
            .cloned()
            .collect();
        let density = if cfg.density == "compact" {
            "compact".to_string()
        } else {
            "comfortable".to_string()
        };
        let accent_style = match cfg.accent_style.as_str() {
            "ocean" | "amber" | "violet" => cfg.accent_style.clone(),
            _ => "minimal".to_string(),
        };
        let range = match cfg.default_chart_range.as_str() {
            "1D" | "1W" | "1M" | "3M" | "1Y" => cfg.default_chart_range.clone(),
            _ => "1W".to_string(),
        };
        let clean = HarnessLayoutConfig {
            overview_order: order,
            hidden_cards: hidden,
            density,
            accent_style,
            show_sparklines: cfg.show_sparklines,
            default_chart_range: range,
        };
        let json_str = serde_json::to_string(&clean).map_err(|e| format!("layout json: {e}"))?;
        let now = Utc::now().to_rfc3339();
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("layout tx failed: {e}"))?;
        let _ = tx.execute("UPDATE harness_layout SET active = 0", []);
        tx.execute(
            "INSERT INTO harness_layout(ts_iso, summary, applied_by, layout_json, active)
             VALUES (?1, ?2, ?3, ?4, 1)",
            params![now, summary, applied_by, json_str],
        )
        .map_err(|e| format!("insert harness_layout failed: {e}"))?;
        let id = tx.last_insert_rowid();
        tx.commit().map_err(|e| format!("commit layout failed: {e}"))?;
        Ok(HarnessLayoutRevision {
            id,
            ts_iso: now,
            summary: summary.to_string(),
            applied_by: applied_by.to_string(),
            config: clean,
            active: true,
        })
    }

    pub fn undo_harness_layout(&self) -> Result<HarnessLayoutConfig, String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let cur_id: Option<i64> = guard
            .query_row("SELECT id FROM harness_layout WHERE active = 1 ORDER BY id DESC LIMIT 1", [], |r| r.get(0))
            .optional()
            .unwrap_or(None);
        let Some(active_id) = cur_id else {
            return Ok(HarnessLayoutConfig::default());
        };
        let prev: Option<(i64, String)> = guard
            .query_row(
                "SELECT id, layout_json FROM harness_layout WHERE id < ?1 ORDER BY id DESC LIMIT 1",
                params![active_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .unwrap_or(None);
        if let Some((prev_id, raw)) = prev {
            let tx = guard.transaction().map_err(|e| format!("undo tx failed: {e}"))?;
            let _ = tx.execute("UPDATE harness_layout SET active = 0", []);
            let _ = tx.execute("UPDATE harness_layout SET active = 1 WHERE id = ?1", params![prev_id]);
            tx.commit().map_err(|e| format!("undo commit failed: {e}"))?;
            Ok(serde_json::from_str(&raw).unwrap_or_default())
        } else {
            Ok(HarnessLayoutConfig::default())
        }
    }

    pub fn list_outflow_reviews(&self) -> Result<Vec<OutflowReviewRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ledger_entry_id, ts_iso, amount_subfils, note, status
                 FROM outflow_reviews ORDER BY id DESC LIMIT 100",
            )
            .map_err(|e| format!("prepare outflow_reviews failed: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                let amt: i64 = r.get(3)?;
                Ok(OutflowReviewRow {
                    id: r.get(0)?,
                    ledger_entry_id: r.get(1)?,
                    ts_iso: r.get(2)?,
                    amount_subfils: amt,
                    amount_aed: format_subfils(amt),
                    note: r.get(4)?,
                    status: r.get(5)?,
                })
            })
            .map_err(|e| format!("query outflow_reviews failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect outflow_reviews failed: {e}"))?;
        Ok(rows)
    }

    pub fn confirm_outflow_review(&self, id: i64, status: &str) -> Result<(), String> {
        let clean = match status.trim().to_ascii_lowercase().as_str() {
            "confirmed_me" | "yes" => "confirmed_me",
            "flagged_not_me" | "no" | "not_me" => "flagged_not_me",
            _ => return Err("status must be confirmed_me or flagged_not_me".to_string()),
        };
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "UPDATE outflow_reviews SET status = ?1 WHERE id = ?2",
                params![clean, id],
            )
            .map_err(|e| format!("update outflow_reviews failed: {e}"))?;
        Ok(())
    }

    pub fn sync_live_binance_balances(
        &self,
        snap: &BinanceAccountSnapshot,
        tickers: &[LiveTickerRow],
        usd_to_aed: f64,
    ) -> Result<(usize, f64), String> {
        self.sync_live_binance_balances_with_origin(snap, tickers, usd_to_aed, SyncOrigin::PeriodicPoll)
    }

    pub fn sync_live_binance_balances_with_origin(
        &self,
        snap: &BinanceAccountSnapshot,
        tickers: &[LiveTickerRow],
        usd_to_aed: f64,
        origin: SyncOrigin,
    ) -> Result<(usize, f64), String> {
        let price_map: HashMap<String, f64> = tickers
            .iter()
            .map(|t| (t.symbol.to_ascii_uppercase(), t.price))
            .collect();
        let btc_usd = *price_map.get("BTCUSDT").unwrap_or(&0.0);
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };

        let now = Utc::now().to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("binance sync tx failed: {e}"))?;

        let prev_network: String = tx
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'active_exchange_network'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();

        let (prev_init, prev_start_subfils, _prev_cash_subfils): (bool, i64, i64) = tx
            .query_row(
                "SELECT initialized, starting_capital_subfils, cash_balance_subfils
                 FROM account_config WHERE id = 1",
                [],
                |r| Ok((r.get::<_, i64>(0)? != 0, r.get(1)?, r.get(2)?)),
            )
            .unwrap_or((false, 0, 0));

        let mut prev_positions: HashMap<String, (i64, i64, i64)> = HashMap::new();
        {
            let mut ps = tx
                .prepare(
                    "SELECT symbol, qty_sats, cost_basis_total_subfils, market_price_subfils
                     FROM positions",
                )
                .map_err(|e| format!("read prior positions failed: {e}"))?;
            let rows = ps
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                    ))
                })
                .map_err(|e| format!("query prior positions failed: {e}"))?;
            for row in rows.flatten() {
                prev_positions.insert(row.0, (row.1, row.2, row.3));
            }
        }

        let same_network = prev_init && !prev_network.is_empty() && prev_network == snap.network;

        let mut prev_raw_assets: HashMap<String, i64> = HashMap::new();
        if same_network {
            let mut rs = tx
                .prepare("SELECT asset, qty_sats FROM exchange_raw_balances WHERE network = ?1")
                .map_err(|e| format!("read prior raw balances failed: {e}"))?;
            let rows = rs
                .query_map(params![snap.network], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                })
                .map_err(|e| format!("query prior raw balances failed: {e}"))?;
            for row in rows.flatten() {
                prev_raw_assets.insert(row.0, row.1);
            }
        }

        let mut cash_usd = 0.0_f64;
        let mut cur_raw_assets: HashMap<String, i64> = HashMap::new();
        let mut held_assets_all: HashSet<String> = HashSet::new();
        let mut synced_positions: Vec<(String, i64, i64, i64, f64)> = Vec::new();
        let mut total_pos_usd = 0.0_f64;

        for b in &snap.balances {
            let asset = b.asset.trim().to_ascii_uppercase();
            let qty = b.free.parse::<f64>().unwrap_or(0.0) + b.locked.parse::<f64>().unwrap_or(0.0);
            if !qty.is_finite() || qty <= 0.0 {
                continue;
            }
            if matches!(asset.as_str(), "USDT" | "USDC" | "FDUSD" | "BUSD" | "USD") {
                cash_usd += qty;
                continue;
            }
            let qty_sats = (qty * SATS_PER_UNIT as f64).round() as i64;
            if qty_sats <= 0 {
                continue;
            }
            held_assets_all.insert(asset.clone());
            *cur_raw_assets.entry(asset.clone()).or_insert(0) += qty_sats;

            let sym = format!("{asset}USDT");
            let prev_entry = prev_positions.get(&sym).copied();
            let px_usd_opt = price_map
                .get(&sym)
                .copied()
                .filter(|p| p.is_finite() && *p > 0.0)
                .or_else(|| {
                    prev_entry
                        .map(|(_, _, old_px_sub)| (old_px_sub as f64) / (fx * 10_000.0))
                        .filter(|p| p.is_finite() && *p > 0.0)
                });
            if let Some(px_usd) = px_usd_opt {
                let pos_usd = qty * px_usd;
                let dust_floor = if prev_entry.is_some() { 0.15 } else { 0.50 };
                if pos_usd < dust_floor {
                    continue;
                }
                total_pos_usd += pos_usd;
                let px_subfils = (px_usd * fx * 10_000.0).round() as i64;
                let mkt_subfils = mul_qty_price_subfils(qty_sats, px_subfils);
                synced_positions.push((sym, qty_sats, mkt_subfils, px_subfils, px_usd));
            }
        }
        let cur_cash_sats = (cash_usd * SATS_PER_UNIT as f64).round() as i64;
        cur_raw_assets.insert(RAW_CASH_ASSET_KEY.to_string(), cur_cash_sats);

        let cash_subfils = (cash_usd * fx * 10_000.0).round() as i64;
        let total_equity_usd = cash_usd + total_pos_usd;

        if !same_network && !prev_network.is_empty() && prev_network != snap.network {
            let _ = tx.execute("DELETE FROM equity_snapshots", []);
            let _ = tx.execute(
                "DELETE FROM exchange_raw_balances WHERE network = ?1",
                params![snap.network],
            );
            let _ = tx.execute(
                "DELETE FROM app_meta WHERE k = 'pending_flow_candidate_json'",
                [],
            );
        }

        tx.execute("DELETE FROM positions", [])
            .map_err(|e| format!("clear positions failed: {e}"))?;

        let mut seen_syms: HashSet<String> = HashSet::new();
        let mut total_basis_subfils = 0_i64;

        for (sym, qty_sats, mkt_subfils, px_subfils, _px_usd) in &synced_positions {
            seen_syms.insert(sym.clone());
            let cost_subfils = if same_network {
                if let Some(&(old_qty, old_cost, _old_px)) = prev_positions.get(sym) {
                    if *qty_sats == old_qty {
                        old_cost
                    } else if *qty_sats > old_qty {
                        let delta_q = qty_sats.saturating_sub(old_qty);
                        let delta_v = mul_qty_price_subfils(delta_q, *px_subfils);
                        old_cost.saturating_add(delta_v)
                    } else if old_qty > 0 {
                        ((old_cost as i128 * *qty_sats as i128) / (old_qty as i128)) as i64
                    } else {
                        *mkt_subfils
                    }
                } else {
                    *mkt_subfils
                }
            } else {
                *mkt_subfils
            };

            total_basis_subfils = total_basis_subfils.saturating_add(cost_subfils);
            let halal: String = tx
                .query_row(
                    "SELECT consensus FROM shariah_audit WHERE symbol = ?1",
                    params![sym],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    let veto = evaluate_pre_trade_veto(
                        &PreTradeVetoRequest {
                            symbol: sym.clone(),
                            side: "BUY".to_string(),
                            leverage: 1.0,
                            is_short: false,
                            uses_riba: false,
                            price_drop_24h_pct: 0.0,
                        },
                        &HashSet::new(),
                    );
                    if !veto.allowed {
                        "RED".to_string()
                    } else {
                        "AMBER".to_string()
                    }
                });
            let oco_stop = (*px_subfils as i128 * 94 / 100) as i64;
            let oco_target = (*px_subfils as i128 * 112 / 100) as i64;
            tx.execute(
                "INSERT INTO positions(
                    symbol, qty_sats, cost_basis_total_subfils, market_price_subfils,
                    oco_stop_subfils, oco_target_subfils, open_buys_count, halal_status
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7)",
                params![sym, qty_sats, cost_subfils, px_subfils, oco_stop, oco_target, halal],
            )
            .map_err(|e| format!("insert synced position {sym}: {e}"))?;
        }

        if same_network {
            for (old_sym, (old_qty, _old_cost, _old_px)) in &prev_positions {
                let asset_base = base_asset(old_sym);
                if !seen_syms.contains(old_sym) && !held_assets_all.contains(&asset_base) && *old_qty > 0 {
                    let _ = tx.execute("DELETE FROM position_meta WHERE symbol = ?1", params![old_sym]);
                }
            }
        } else {
            let _ = tx.execute("DELETE FROM position_meta", []);
        }

        let mut raw_net_flow_usd = 0.0_f64;
        let mut any_unpriced_delta = false;
        let is_post_internal = matches!(origin, SyncOrigin::PostInternalExecution { .. });
        let is_key_bind_rebaseline = match &origin {
            SyncOrigin::InitialKeyBind { key_fingerprint } => {
                let prev_fp: String = tx
                    .query_row(
                        "SELECT v FROM app_meta WHERE k = 'active_key_fingerprint'",
                        [],
                        |r| r.get(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                let _ = tx.execute(
                    "INSERT INTO app_meta(k, v) VALUES('active_key_fingerprint', ?1)
                     ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                    params![key_fingerprint],
                );
                !same_network || (!key_fingerprint.is_empty() && prev_fp != *key_fingerprint)
            }
            _ => false,
        };
        let within_recent_internal_exec = {
            let last_exec_s: String = tx
                .query_row(
                    "SELECT v FROM app_meta WHERE k = 'last_internal_exec_iso'",
                    [],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
                .unwrap_or_default();
            chrono::DateTime::parse_from_rfc3339(&last_exec_s)
                .ok()
                .map(|dt| (Utc::now() - dt.with_timezone(&Utc)).num_seconds().abs() <= 180)
                .unwrap_or(false)
        };

        if same_network && !prev_raw_assets.is_empty() && !is_post_internal && !is_key_bind_rebaseline {
            let prev_cash_sats = *prev_raw_assets.get(RAW_CASH_ASSET_KEY).unwrap_or(&0);
            let delta_cash_usd =
                ((cur_cash_sats.saturating_sub(prev_cash_sats)) as f64) / (SATS_PER_UNIT as f64);

            let mut all_asset_keys: HashSet<&String> = HashSet::new();
            for k in cur_raw_assets.keys() {
                if k != RAW_CASH_ASSET_KEY {
                    all_asset_keys.insert(k);
                }
            }
            for k in prev_raw_assets.keys() {
                if k != RAW_CASH_ASSET_KEY {
                    all_asset_keys.insert(k);
                }
            }

            let mut sum_coin_delta_usd = 0.0_f64;
            for asset in all_asset_keys {
                let cur_q = *cur_raw_assets.get(asset).unwrap_or(&0);
                let prev_q = *prev_raw_assets.get(asset).unwrap_or(&0);
                let dq = cur_q.saturating_sub(prev_q);
                if dq == 0 {
                    continue;
                }
                let sym = format!("{asset}USDT");
                let px_usd = price_map
                    .get(&sym)
                    .copied()
                    .filter(|p| p.is_finite() && *p > 0.0)
                    .or_else(|| {
                        prev_positions
                            .get(&sym)
                            .map(|(_, _, old_px_sub)| (*old_px_sub as f64) / (fx * 10_000.0))
                            .filter(|p| p.is_finite() && *p > 0.0)
                    })
                    .unwrap_or(0.0);
                if px_usd > 0.0 {
                    sum_coin_delta_usd += ((dq as f64) / (SATS_PER_UNIT as f64)) * px_usd;
                } else {
                    any_unpriced_delta = true;
                }
            }

            let trade_slippage_tol = if within_recent_internal_exec { 0.14 } else { 0.035 };
            let trade_flat_tol = if within_recent_internal_exec { 12.0 } else { 1.50 };
            let is_internal_trade = delta_cash_usd != 0.0
                && sum_coin_delta_usd != 0.0
                && (delta_cash_usd * sum_coin_delta_usd) < 0.0
                && (delta_cash_usd + sum_coin_delta_usd).abs()
                    <= trade_slippage_tol * delta_cash_usd.abs().max(sum_coin_delta_usd.abs()) + trade_flat_tol;

            let net_candidate = delta_cash_usd + sum_coin_delta_usd;
            let recent_exec_residual = within_recent_internal_exec && net_candidate.abs() <= 25.0;

            if !any_unpriced_delta && !is_internal_trade && !recent_exec_residual {
                raw_net_flow_usd = net_candidate;
            }
        }

        let mut confirmed_flow_usd = 0.0_f64;
        let mut awaiting_flow_confirmation = false;
        let mut should_commit_raw_balances = !any_unpriced_delta;

        if same_network
            && !prev_raw_assets.is_empty()
            && !is_post_internal
            && !is_key_bind_rebaseline
            && !any_unpriced_delta
            && raw_net_flow_usd.abs() >= 1.00
        {
            let cur_sign: i8 = if raw_net_flow_usd < 0.0 { -1 } else { 1 };
            let prev_cand: Option<PendingFlowCandidate> = tx
                .query_row(
                    "SELECT v FROM app_meta WHERE k = 'pending_flow_candidate_json'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|s| serde_json::from_str::<PendingFlowCandidate>(&s).ok());

            let mag_consistent = prev_cand
                .as_ref()
                .map(|c| {
                    c.network == snap.network
                        && c.sign == cur_sign
                        && (raw_net_flow_usd - c.usd).abs() <= (0.25 * c.usd.abs()).max(2.50)
                })
                .unwrap_or(false);

            if mag_consistent {
                confirmed_flow_usd = raw_net_flow_usd;
                let _ = tx.execute(
                    "DELETE FROM app_meta WHERE k = 'pending_flow_candidate_json'",
                    [],
                );
            } else {
                let next_cand = PendingFlowCandidate {
                    network: snap.network.clone(),
                    sign: cur_sign,
                    usd: (raw_net_flow_usd * 100.0).round() / 100.0,
                    first_seen_iso: now.clone(),
                };
                if let Ok(js) = serde_json::to_string(&next_cand) {
                    let _ = tx.execute(
                        "INSERT INTO app_meta(k, v) VALUES('pending_flow_candidate_json', ?1)
                         ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                        params![js],
                    );
                }
                awaiting_flow_confirmation = true;
                should_commit_raw_balances = false;
            }
        } else if !any_unpriced_delta {
            let _ = tx.execute(
                "DELETE FROM app_meta WHERE k = 'pending_flow_candidate_json'",
                [],
            );
        }

        if is_key_bind_rebaseline {
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('dd_hwm_anchor_ts_iso', ?1)
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![now],
            );
        }

        if should_commit_raw_balances {
            let _ = tx.execute(
                "DELETE FROM exchange_raw_balances WHERE network = ?1",
                params![snap.network],
            );
            for (asset, qty_sats) in &cur_raw_assets {
                let _ = tx.execute(
                    "INSERT INTO exchange_raw_balances(network, asset, qty_sats, updated_iso)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![snap.network, asset, qty_sats, now],
                );
            }
        }

        let confirmed_flow_subfils = (confirmed_flow_usd * fx * 10_000.0).round() as i64;

        let starting_cap = if same_network {
            prev_start_subfils
        } else {
            cash_subfils.saturating_add(total_basis_subfils)
        };

        if !same_network {
            tx.execute("DELETE FROM ledger_entries", [])
                .map_err(|e| format!("reset entries on network switch: {e}"))?;
            let _ = tx.execute("DELETE FROM executed_spot_trades", []);
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_outflow_subfils', '0')
                 ON CONFLICT(k) DO UPDATE SET v = '0'",
                [],
            );
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_inflow_subfils', '0')
                 ON CONFLICT(k) DO UPDATE SET v = '0'",
                [],
            );
            let _ = tx.execute(
                "INSERT INTO app_meta(k, v) VALUES('unreconciled_drift_subfils', '0')
                 ON CONFLICT(k) DO UPDATE SET v = '0'",
                [],
            );
        } else {
            let prev_purif: i64 = tx
                .query_row(
                    "SELECT purification_owed_subfils FROM account_config WHERE id = 1",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let totals = sum_all_ledger_totals_locked(&tx).unwrap_or_default();
            let e_net_dep = totals.net_deposits;
            let e_card_out = totals.card_outflows;
            let e_dust = totals.dust_sweeps;
            let e_realized = totals.realized_trading_pnl;
            let cur_out: i64 = tx
                .query_row(
                    "SELECT v FROM app_meta WHERE k = 'pending_unclassified_outflow_subfils'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
                .max(0);
            let cur_in: i64 = tx
                .query_row(
                    "SELECT v FROM app_meta WHERE k = 'pending_unclassified_inflow_subfils'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
                .max(0);

            let rhs_before = prev_start_subfils
                .saturating_add(e_net_dep)
                .saturating_add(e_realized)
                .saturating_sub(e_card_out)
                .saturating_sub(cur_out)
                .saturating_add(cur_in)
                .saturating_add(e_dust);
            let lhs_after = cash_subfils
                .saturating_add(total_basis_subfils)
                .saturating_sub(prev_purif);
            let exact_gap = lhs_after.saturating_sub(rhs_before);

            if confirmed_flow_usd.abs() >= 1.00 {
                // Self-healing transient bounce guard: if an unresolved opposite-sign mismatch of
                // matching magnitude arrived within the last 30 minutes, auto-cancel both cleanly
                // instead of showing contradictory drop + deposit alerts.
                let opp_kind = if confirmed_flow_subfils < 0 {
                    "balance_mismatch_inflow"
                } else {
                    "balance_mismatch_outflow"
                };
                let opp_match: Option<(i64, f64, i64, String)> = tx
                    .query_row(
                        "SELECT id, amount_usd, amount_subfils, created_utc
                         FROM notifications
                         WHERE kind = ?1 AND resolved = 0
                         ORDER BY id DESC LIMIT 1",
                        params![opp_kind],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                    )
                    .optional()
                    .ok()
                    .flatten();
                let bounced_pair = opp_match.and_then(|(nid, n_usd, n_sub, n_iso)| {
                    let recent = chrono::DateTime::parse_from_rfc3339(&n_iso)
                        .ok()
                        .map(|dt| (Utc::now() - dt.with_timezone(&Utc)).num_seconds().abs() <= 1800)
                        .unwrap_or(false);
                    let mag_match =
                        (confirmed_flow_usd.abs() - n_usd.abs()).abs() <= (0.25 * n_usd.abs()).max(2.50);
                    if recent && mag_match {
                        Some((nid, n_sub))
                    } else {
                        None
                    }
                });

                if let Some((opp_id, opp_sub)) = bounced_pair {
                    let _ = tx.execute(
                        "UPDATE notifications
                         SET resolved = 1, read = 1, archived = 1, requires_prompt = 0,
                             resolution_kind = 'auto_reconciled_transient_bounce',
                             resolution_note = 'Self-healed equal-and-opposite exchange snapshot bounce automatically.',
                             resolved_utc = ?1, updated_utc = ?1
                         WHERE id = ?2",
                        params![now, opp_id],
                    );
                    let residual_gap = if confirmed_flow_subfils < 0 {
                        let next_in = cur_in.saturating_sub(opp_sub).max(0);
                        let _ = tx.execute(
                            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_inflow_subfils', ?1)
                             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                            params![next_in.to_string()],
                        );
                        exact_gap.saturating_add(cur_in.saturating_sub(next_in))
                    } else {
                        let next_out = cur_out.saturating_sub(opp_sub).max(0);
                        let _ = tx.execute(
                            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_outflow_subfils', ?1)
                             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                            params![next_out.to_string()],
                        );
                        exact_gap.saturating_sub(cur_out.saturating_sub(next_out))
                    };
                    let _ = tx.execute(
                        "INSERT INTO app_meta(k, v) VALUES('unreconciled_drift_subfils', ?1)
                         ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                        params![residual_gap.to_string()],
                    );
                } else {
                let abs_sub = confirmed_flow_subfils.abs();
                let abs_usd = (confirmed_flow_usd.abs() * 100.0).round() / 100.0;
                let residual_gap = if confirmed_flow_subfils < 0 {
                    let next_out = cur_out.saturating_add(abs_sub);
                    let _ = tx.execute(
                        "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_outflow_subfils', ?1)
                         ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                        params![next_out.to_string()],
                    );
                    let msg = format!(
                        "Your synced Binance balance dropped by ${abs_usd:.2} outside recorded SBTA Spot trades. Did you spend or withdraw these funds? Until you confirm, Pure Spot Trading P&L stays protected and Aras AI scales to your real remaining balance."
                    );
                    let _ = tx.execute(
                        "INSERT INTO notifications(
                            kind, severity, title, message, amount_usd, amount_subfils,
                            created_utc, read, resolved, resolution_kind, resolution_note, requires_prompt
                         ) VALUES ('balance_mismatch_outflow', 'info', 'Unexplained balance drop detected', ?1, ?2, ?3, ?4, 0, 0, '', '', 1)",
                        params![msg, abs_usd, abs_sub, now],
                    );
                    exact_gap.saturating_add(abs_sub)
                } else {
                    let next_in = cur_in.saturating_add(abs_sub);
                    let _ = tx.execute(
                        "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_inflow_subfils', ?1)
                         ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                        params![next_in.to_string()],
                    );
                    let msg = format!(
                        "Your synced Binance balance increased by ${abs_usd:.2} outside recorded SBTA Spot trades. Was this an external deposit or transfer? Until you confirm, your Spot trading return stays accurate and Aras AI scales to your updated balance."
                    );
                    let _ = tx.execute(
                        "INSERT INTO notifications(
                            kind, severity, title, message, amount_usd, amount_subfils,
                            created_utc, read, resolved, resolution_kind, resolution_note, requires_prompt
                         ) VALUES ('balance_mismatch_inflow', 'info', 'New external funds detected', ?1, ?2, ?3, ?4, 0, 0, '', '', 1)",
                        params![msg, abs_usd, abs_sub, now],
                    );
                    exact_gap.saturating_sub(abs_sub)
                };
                // P0-3: Never silently fold residual gaps into starting_capital_subfils; record honest drift!
                let _ = tx.execute(
                    "INSERT INTO app_meta(k, v) VALUES('unreconciled_drift_subfils', ?1)
                     ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                    params![residual_gap.to_string()],
                );
                }
            } else {
                // P0-3: Never silently rewrite starting_capital_subfils to mask exchange discrepancies!
                // Record genuine unclassified discrepancy honestly in unreconciled_drift_subfils.
                let _ = tx.execute(
                    "INSERT INTO app_meta(k, v) VALUES('unreconciled_drift_subfils', ?1)
                     ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                    params![exact_gap.to_string()],
                );
            }
        }
        tx.execute(
            "UPDATE account_config
             SET initialized = 1,
                 starting_capital_subfils = ?1,
                 cash_balance_subfils = ?2
             WHERE id = 1",
            params![starting_cap, cash_subfils],
        )
        .map_err(|e| format!("update account_config on live sync: {e}"))?;

        if total_equity_usd > 0.0 && !awaiting_flow_confirmation {
            let last_snap: Option<(String, f64)> = tx
                .query_row(
                    "SELECT ts_iso, equity_usd FROM equity_snapshots ORDER BY id DESC LIMIT 1",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()
                .ok()
                .flatten();
            let should_insert = match last_snap {
                None => true,
                Some((ts_s, prev_eq)) => {
                    let secs = chrono::DateTime::parse_from_rfc3339(&ts_s)
                        .ok()
                        .map(|dt| (Utc::now() - dt.with_timezone(&Utc)).num_seconds())
                        .unwrap_or(999);
                    secs >= 60
                        || (total_equity_usd - prev_eq).abs() >= 0.50
                        || confirmed_flow_usd.abs() >= 1.0
                }
            };
            if should_insert {
                let _ = tx.execute(
                    "INSERT INTO equity_snapshots(ts_iso, equity_usd, btc_price_usd, net_flow_usd)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![now, total_equity_usd, btc_usd, confirmed_flow_usd],
                );
            }
        }

        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_exchange_sync_iso', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![now],
        );
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('active_exchange_network', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![snap.network],
        );

        tx.commit().map_err(|e| format!("commit sync tx failed: {e}"))?;
        Ok((synced_positions.len(), total_equity_usd))
    }

    /// Idempotent startup cleanup for legacy false-positive Testnet balance-gap alerts caused by
    /// FX drift or transient missing-ticker drops prior to quantity-exact raw balance tracking.
    pub fn repair_false_testnet_gap_alerts(&self) -> Result<usize, String> {
        let bak_path = self.db_path.with_file_name("ledger.sqlite3.pre-gap-fix.bak");
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;

        let already_done: String = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'repaired_legacy_testnet_gap_alerts_v1'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();
        if already_done == "1" {
            return Ok(0);
        }

        let active_net: String = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'active_exchange_network'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();
        let outflows_cnt: i64 = guard
            .query_row("SELECT COUNT(*) FROM outflow_reviews", [], |r| r.get(0))
            .unwrap_or(0);
        let unresolved_cnt: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM notifications
                 WHERE kind IN ('balance_mismatch_outflow', 'balance_mismatch_inflow')
                   AND resolved = 0",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);

        if active_net != "binance_testnet" || outflows_cnt > 0 || unresolved_cnt == 0 {
            let _ = guard.execute(
                "INSERT INTO app_meta(k, v) VALUES('repaired_legacy_testnet_gap_alerts_v1', '1')
                 ON CONFLICT(k) DO UPDATE SET v = '1'",
                [],
            );
            return Ok(0);
        }

        if !bak_path.exists() && self.db_path.exists() {
            let _ = fs::copy(&self.db_path, &bak_path);
        }

        let tx = guard
            .transaction()
            .map_err(|e| format!("gap repair tx failed: {e}"))?;

        let cur_out: i64 = tx
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'pending_unclassified_outflow_subfils'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        let cur_in: i64 = tx
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'pending_unclassified_inflow_subfils'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);

        let repair_now = Utc::now().to_rfc3339();
        let cleared = tx
            .execute(
                "UPDATE notifications
                 SET resolved = 1,
                     read = 1,
                     archived = 1,
                     requires_prompt = 0,
                     resolution_kind = 'auto_reconciled_sync_glitch',
                     resolution_note = 'Cleared legacy FX/ticker-drop sync glitch after upgrade to quantity-exact reconciliation.',
                     resolved_utc = ?1,
                     updated_utc = ?1
                 WHERE kind IN ('balance_mismatch_outflow', 'balance_mismatch_inflow')
                   AND resolved = 0",
                params![repair_now],
            )
            .map_err(|e| format!("clear false mismatch notifications failed: {e}"))?;

        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_outflow_subfils', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('pending_unclassified_inflow_subfils', '0')
             ON CONFLICT(k) DO UPDATE SET v = '0'",
            [],
        );
        let net_suspense = cur_in.saturating_sub(cur_out);
        if net_suspense != 0 {
            let _ = tx.execute(
                "UPDATE account_config
                 SET starting_capital_subfils = MAX(0, starting_capital_subfils + ?1)
                 WHERE id = 1",
                params![net_suspense],
            );
        }
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('repaired_legacy_testnet_gap_alerts_v1', '1')
             ON CONFLICT(k) DO UPDATE SET v = '1'",
            [],
        );
        let _ = tx.execute(
            "DELETE FROM user_memories WHERE key = 'aras_pending_balance_gap'",
            [],
        );

        tx.commit().map_err(|e| format!("gap repair commit failed: {e}"))?;
        Ok(cleared)
    }

    pub fn compute_performance(&self) -> Result<PerformanceSummary, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, equity_usd, btc_price_usd, net_flow_usd
                 FROM equity_snapshots ORDER BY id ASC",
            )
            .map_err(|e| format!("prepare equity_snapshots failed: {e}"))?;
        let all_snapshots = stmt
            .query_map([], |r| {
                Ok(EquitySnapshotRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    equity_usd: r.get(2)?,
                    btc_price_usd: r.get(3)?,
                    net_flow_usd: r.get(4)?,
                })
            })
            .map_err(|e| format!("query equity_snapshots failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect equity_snapshots failed: {e}"))?;

        let total_decisions: i64 = guard
            .query_row("SELECT COUNT(*) FROM decisions", [], |r| r.get(0))
            .unwrap_or(0);
        let blocked_risks: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM decisions WHERE action IN ('VETOED', 'STAND_DOWN')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let total_trades: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM ledger_entries WHERE tx_type IN ('spot_buy', 'spot_sell', 'compliance_unwind')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let now_iso = Utc::now().to_rfc3339();
        let total_red_rows: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM positions WHERE qty_sats > 0 AND UPPER(halal_status) = 'RED'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let tradable_held_red_count: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM positions p
                 WHERE p.qty_sats > 0
                   AND UPPER(p.halal_status) = 'RED'
                   AND ((CAST(p.qty_sats AS REAL) * CAST(p.market_price_subfils AS REAL)) / 100000000.0) >= 180000.0
                   AND NOT EXISTS (
                       SELECT 1 FROM symbol_cooldowns c
                       WHERE c.symbol = p.symbol
                         AND c.cooldown_until_iso > ?1
                         AND (c.reason LIKE '%SYMBOL_NOT_TRADING%' OR c.reason LIKE '%BELOW_MIN%' OR c.reason LIKE '%LOT_SIZE%' OR c.reason LIKE '%NOTIONAL%')
                   )",
                params![now_iso],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let quarantined_or_dust_red_count = (total_red_rows - tradable_held_red_count).max(0);
        let held_red_count = tradable_held_red_count;
        let shariah_compliant_100pct = held_red_count == 0;

        let anchor_iso: String = guard
            .query_row(
                "SELECT v FROM app_meta WHERE k = 'dd_hwm_anchor_ts_iso'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_default();

        let mut twr_mult = 1.0_f64;
        let mut peak_mult = 1.0_f64;
        let mut max_dd = 0.0_f64;
        let mut active_peak_mult: Option<f64> = None;
        let mut active_dd = 0.0_f64;
        for w in all_snapshots.windows(2) {
            let prev_eq = w[0].equity_usd;
            if prev_eq > 0.0 {
                let step_r = (w[1].equity_usd - w[1].net_flow_usd) / prev_eq;
                if step_r.is_finite() && step_r > 0.0 {
                    twr_mult *= step_r;
                    if twr_mult > peak_mult {
                        peak_mult = twr_mult;
                    }
                    let dd = (peak_mult - twr_mult) / peak_mult * 100.0;
                    if dd > max_dd {
                        max_dd = dd;
                    }
                    if anchor_iso.is_empty() || w[1].ts_iso >= anchor_iso {
                        let ap = active_peak_mult.map(|p| p.max(twr_mult)).unwrap_or(twr_mult);
                        active_peak_mult = Some(ap);
                        active_dd = ((ap - twr_mult) / ap * 100.0).max(0.0);
                    }
                }
            }
        }
        let twr_pct = (twr_mult - 1.0) * 100.0;
        let btc_benchmark_pct = if all_snapshots.len() >= 2
            && all_snapshots[0].btc_price_usd > 0.0
            && all_snapshots[all_snapshots.len() - 1].btc_price_usd > 0.0
        {
            ((all_snapshots[all_snapshots.len() - 1].btc_price_usd / all_snapshots[0].btc_price_usd)
                - 1.0)
                * 100.0
        } else {
            0.0
        };

        let total_snap_count = all_snapshots.len();
        let has_history = total_snap_count >= 2;
        let snapshots = downsample_equity_snapshots(&all_snapshots, 360);
        let compliance_phrase = if shariah_compliant_100pct {
            if quarantined_or_dust_red_count > 0 {
                format!(
                    "100% Spot-only Shariah compliant ({quarantined_or_dust_red_count} sub-$5/halted dust excluded)"
                )
            } else {
                "100% Spot-only Shariah compliant".to_string()
            }
        } else {
            format!("{held_red_count} non-compliant holding(s) pending unwind")
        };
        let weekly_summary = if !has_history {
            "Connect Binance Testnet or Live Spot and run sync cycles to build verified flow-adjusted Time-Weighted Returns vs holding BTC. SBTA never fabricates historical performance curves."
                .to_string()
        } else {
            format!(
                "Verified flow-adjusted return is {:+.2}% vs BTC {:+.2}% across {} snapshots (max drawdown {:.2}%, active drawdown {:.2}%, {} decisions logged, {}).",
                twr_pct,
                btc_benchmark_pct,
                total_snap_count,
                max_dd,
                active_dd,
                total_decisions,
                compliance_phrase
            )
        };

        Ok(PerformanceSummary {
            ok: true,
            has_history,
            twr_pct: (twr_pct * 100.0).round() / 100.0,
            btc_benchmark_pct: (btc_benchmark_pct * 100.0).round() / 100.0,
            max_drawdown_pct: (max_dd * 100.0).round() / 100.0,
            active_drawdown_pct: (active_dd * 100.0).round() / 100.0,
            total_decisions,
            total_trades,
            blocked_risks,
            shariah_compliant_100pct,
            held_red_count,
            tradable_held_red_count,
            quarantined_or_dust_red_count,
            snapshots,
            weekly_summary,
        })
    }

    pub fn load_evolution_archive(&self) -> Result<EvolutionArchive, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        EvolutionArchive::load_from_conn(&guard)
    }

    pub fn save_evolution_archive(&self, archive: &EvolutionArchive) -> Result<(), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        archive.save_to_conn(&guard)
    }

    pub fn get_position_meta(&self, symbol: &str) -> Result<Option<PositionMetaRow>, String> {
        let sym = normalize_symbol(symbol);
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .query_row(
                "SELECT symbol, anchor_px_usd, peak_px_usd, stop_loss_bps, take_profit_bps,
                        scaled_half, entry_btc_px, algo_family, news_regime,
                        next_move_if_up, next_move_if_down, opened_iso, updated_iso,
                        sbta_managed_qty, user_opted_in, sleeve
                 FROM position_meta WHERE symbol = ?1",
                params![sym],
                |r| {
                    Ok(PositionMetaRow {
                        symbol: r.get(0)?,
                        anchor_px_usd: r.get(1)?,
                        peak_px_usd: r.get(2)?,
                        stop_loss_bps: r.get(3)?,
                        take_profit_bps: r.get(4)?,
                        scaled_half: r.get::<_, i64>(5)? != 0,
                        entry_btc_px: r.get(6)?,
                        algo_family: r.get(7)?,
                        news_regime: r.get(8)?,
                        next_move_if_up: r.get(9)?,
                        next_move_if_down: r.get(10)?,
                        opened_iso: r.get(11)?,
                        updated_iso: r.get(12)?,
                        sbta_managed_qty: r.get::<_, f64>(13).unwrap_or(0.0).max(0.0),
                        user_opted_in: r.get::<_, i64>(14).unwrap_or(0) != 0,
                        sleeve: r.get::<_, String>(15).unwrap_or_default(),
                    })
                },
            )
            .optional()
            .map_err(|e| format!("read position_meta failed: {e}"))
    }

    pub fn upsert_position_meta(&self, meta: &PositionMetaRow) -> Result<(), String> {
        let sym = normalize_symbol(&meta.symbol);
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let managed_qty = if meta.sbta_managed_qty.is_finite() {
            meta.sbta_managed_qty.max(0.0)
        } else {
            0.0
        };
        guard
            .execute(
                "INSERT INTO position_meta(
                    symbol, anchor_px_usd, peak_px_usd, stop_loss_bps, take_profit_bps,
                    scaled_half, entry_btc_px, algo_family, news_regime,
                    next_move_if_up, next_move_if_down, opened_iso, updated_iso,
                    sbta_managed_qty, user_opted_in, sleeve
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)
                 ON CONFLICT(symbol) DO UPDATE SET
                    anchor_px_usd = excluded.anchor_px_usd,
                    peak_px_usd = excluded.peak_px_usd,
                    stop_loss_bps = excluded.stop_loss_bps,
                    take_profit_bps = excluded.take_profit_bps,
                    scaled_half = excluded.scaled_half,
                    entry_btc_px = excluded.entry_btc_px,
                    algo_family = excluded.algo_family,
                    news_regime = excluded.news_regime,
                    next_move_if_up = excluded.next_move_if_up,
                    next_move_if_down = excluded.next_move_if_down,
                    opened_iso = excluded.opened_iso,
                    updated_iso = excluded.updated_iso,
                    sbta_managed_qty = excluded.sbta_managed_qty,
                    user_opted_in = excluded.user_opted_in,
                    sleeve = excluded.sleeve",
                params![
                    sym,
                    meta.anchor_px_usd,
                    meta.peak_px_usd,
                    meta.stop_loss_bps,
                    meta.take_profit_bps,
                    if meta.scaled_half { 1_i64 } else { 0_i64 },
                    meta.entry_btc_px,
                    meta.algo_family,
                    meta.news_regime,
                    meta.next_move_if_up,
                    meta.next_move_if_down,
                    meta.opened_iso,
                    meta.updated_iso,
                    managed_qty,
                    if meta.user_opted_in { 1_i64 } else { 0_i64 },
                    meta.sleeve.trim().to_ascii_lowercase(),
                ],
            )
            .map_err(|e| format!("upsert position_meta failed: {e}"))?;
        Ok(())
    }

    pub fn delete_position_meta(&self, symbol: &str) -> Result<(), String> {
        let sym = normalize_symbol(symbol);
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let _ = guard.execute("DELETE FROM position_meta WHERE symbol = ?1", params![sym]);
        Ok(())
    }

    pub fn is_symbol_on_cooldown(&self, symbol: &str, now: DateTime<Utc>) -> bool {
        let sym = normalize_symbol(symbol);
        let Ok(guard) = self.conn.lock() else {
            return false;
        };
        let until_str: Option<String> = guard
            .query_row(
                "SELECT cooldown_until_iso FROM symbol_cooldowns WHERE symbol = ?1",
                params![sym],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        until_str
            .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
            .map(|dt| now < dt.with_timezone(&Utc))
            .unwrap_or(false)
    }

    pub fn set_symbol_cooldown(
        &self,
        symbol: &str,
        duration_secs: i64,
        reason: &str,
    ) -> Result<(), String> {
        let sym = normalize_symbol(symbol);
        let now = Utc::now();
        let until = now + Duration::seconds(duration_secs.max(60));
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO symbol_cooldowns(symbol, last_exit_iso, cooldown_until_iso, reason)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(symbol) DO UPDATE SET
                    last_exit_iso = excluded.last_exit_iso,
                    cooldown_until_iso = excluded.cooldown_until_iso,
                    reason = excluded.reason",
                params![sym, now.to_rfc3339(), until.to_rfc3339(), reason],
            )
            .map_err(|e| format!("set symbol_cooldown failed: {e}"))?;
        Ok(())
    }

    pub fn list_active_cooldown_symbols(&self, now: DateTime<Utc>) -> Vec<String> {
        let Ok(guard) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) =
            guard.prepare("SELECT symbol, cooldown_until_iso FROM symbol_cooldowns ORDER BY symbol ASC")
        else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (sym, until_s) in rows.flatten() {
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&until_s) {
                if now < dt.with_timezone(&Utc) {
                    out.push(sym);
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_trade_experience(
        &self,
        symbol: &str,
        news_regime: &str,
        algo_family: &str,
        trade_net_bps: i64,
        btc_beta_bps: i64,
        skill_alpha_bps: i64,
        verdict: &str,
        lesson: &str,
    ) -> Result<(), String> {
        self.insert_trade_experience_tagged(
            symbol,
            news_regime,
            algo_family,
            "",
            "",
            trade_net_bps,
            btc_beta_bps,
            skill_alpha_bps,
            verdict,
            lesson,
        )
    }

    /// Tagged trade experience write used by the dual-sleeve hold policy so coin learning
    /// persists which sleeve and which exit rule (`hard_stop`, `day6_profit`, etc.) produced it.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_trade_experience_tagged(
        &self,
        symbol: &str,
        news_regime: &str,
        algo_family: &str,
        sleeve: &str,
        tag: &str,
        trade_net_bps: i64,
        btc_beta_bps: i64,
        skill_alpha_bps: i64,
        verdict: &str,
        lesson: &str,
    ) -> Result<(), String> {
        let sym = normalize_symbol(symbol);
        let now = Utc::now().to_rfc3339();
        let sleeve_norm = sleeve.trim().to_ascii_lowercase();
        let tag_norm = tag.trim().to_ascii_lowercase();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO trade_experience(
                    ts_iso, symbol, news_regime, algo_family,
                    trade_net_bps, btc_beta_bps, skill_alpha_bps, verdict, lesson,
                    sleeve, tag
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
                params![
                    now,
                    sym,
                    news_regime,
                    algo_family,
                    trade_net_bps,
                    btc_beta_bps,
                    skill_alpha_bps,
                    verdict,
                    lesson,
                    sleeve_norm,
                    tag_norm
                ],
            )
            .map_err(|e| format!("insert trade_experience failed: {e}"))?;
        Ok(())
    }

    pub fn recent_trade_experience(&self, limit: usize) -> Result<Vec<ExperienceLesson>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, symbol, news_regime, algo_family,
                        trade_net_bps, btc_beta_bps, skill_alpha_bps, verdict, lesson,
                        sleeve, tag
                 FROM trade_experience ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare trade_experience failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 120) as i64], |r| {
                Ok(ExperienceLesson {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    symbol: r.get(2)?,
                    news_regime: r.get(3)?,
                    algo_family: r.get(4)?,
                    trade_net_bps: r.get(5)?,
                    btc_beta_bps: r.get(6)?,
                    skill_alpha_bps: r.get(7)?,
                    verdict: r.get(8)?,
                    lesson: r.get(9)?,
                    sleeve: r.get::<_, String>(10).unwrap_or_default(),
                    tag: r.get::<_, String>(11).unwrap_or_default(),
                })
            })
            .map_err(|e| format!("query trade_experience failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    /// Builds recency-weighted per-coin / per-sleeve skill priors from persistent tagged
    /// `trade_experience` rows (30-day decay constant; bounded score in [-1, 1]).
    pub fn coin_learning_book(&self, max_rows: usize) -> Result<CoinLearningBook, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT symbol, sleeve, skill_alpha_bps, ts_iso
                 FROM trade_experience ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare coin_learning_book failed: {e}"))?;
        let limit = max_rows.clamp(1, 1000) as i64;
        let rows = stmt
            .query_map(params![limit], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1).unwrap_or_default(),
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3).unwrap_or_default(),
                ))
            })
            .map_err(|e| format!("query coin_learning_book failed: {e}"))?;
        let now = Utc::now();
        let mut by_sym_sleeve: HashMap<(String, String), CoinPriorAccum> = HashMap::new();
        let mut by_sym: HashMap<String, CoinPriorAccum> = HashMap::new();
        let mut by_slv: HashMap<String, CoinPriorAccum> = HashMap::new();
        for (row_idx, row) in rows.flatten().enumerate() {
            let (symbol, sleeve, alpha_bps, ts_iso) = row;
            let sym = normalize_symbol(&symbol);
            let slv = sleeve.trim().to_ascii_lowercase();
            let age_days = DateTime::parse_from_rfc3339(ts_iso.trim())
                .map(|dt| (now - dt.with_timezone(&Utc)).num_seconds() as f64 / 86_400.0)
                .ok()
                .filter(|d| d.is_finite() && *d >= 0.0)
                .unwrap_or(row_idx as f64);
            // 30-day exponential decay, floor 0.02 so sparse history still informs gently.
            let weight = (-age_days / 30.0).exp().clamp(0.02, 1.0);
            let alpha = alpha_bps as f64;
            by_sym_sleeve
                .entry((sym.clone(), slv.clone()))
                .or_default()
                .add(alpha, weight);
            by_sym.entry(sym).or_default().add(alpha, weight);
            if !slv.is_empty() {
                by_slv.entry(slv).or_default().add(alpha, weight);
            }
        }
        Ok(CoinLearningBook {
            by_symbol_sleeve: by_sym_sleeve
                .iter()
                .map(|(k, v)| (k.clone(), v.finish()))
                .collect(),
            by_symbol: by_sym.iter().map(|(k, v)| (k.clone(), v.finish())).collect(),
            by_sleeve: by_slv.iter().map(|(k, v)| (k.clone(), v.finish())).collect(),
        })
    }

    /// VALET signed-valence dual-polarity lesson retrieval for Aras AI prompts.
    pub fn relevant_valet_lessons(
        &self,
        symbol: &str,
        news_regime: &str,
        pos_limit: usize,
        neg_limit: usize,
    ) -> Result<(Vec<ExperienceLesson>, Vec<ExperienceLesson>), String> {
        let rows = self.recent_trade_experience(120)?;
        let mut pos_scored: Vec<(f64, ExperienceLesson)> = Vec::new();
        let mut neg_scored: Vec<(f64, ExperienceLesson)> = Vec::new();
        for (rank, lesson) in rows.into_iter().enumerate() {
            let v = (lesson.skill_alpha_bps as f64 / 150.0).tanh();
            let salience = v.abs();
            if salience < 0.08 {
                continue;
            }
            let sym_boost = if lesson.symbol.eq_ignore_ascii_case(symbol) {
                1.6
            } else {
                0.8
            };
            let reg_boost = if lesson.news_regime.eq_ignore_ascii_case(news_regime) {
                1.35
            } else {
                0.85
            };
            let recency = 1.0 / (1.0 + (rank as f64) * 0.03);
            let score = (0.35 + salience) * sym_boost * reg_boost * recency;
            if v >= 0.0 {
                pos_scored.push((score, lesson));
            } else {
                neg_scored.push((score, lesson));
            }
        }
        pos_scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        neg_scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok((
            pos_scored.into_iter().take(pos_limit).map(|(_, l)| l).collect(),
            neg_scored.into_iter().take(neg_limit).map(|(_, l)| l).collect(),
        ))
    }

    /// Atomically records an executed Binance Spot BUY fill in `ledger_entries` + `positions` +
    /// `account_config.cash_balance_subfils`, preserving exact 0.0000 AED reconciliation.
    #[allow(clippy::too_many_arguments)]
    pub fn record_executed_spot_buy(
        &self,
        symbol: &str,
        net_base_qty: f64,
        spent_quote_usd: f64,
        fee_usd: f64,
        fill_px_usd: f64,
        usd_to_aed: f64,
        stop_bps: i64,
        tp_bps: i64,
        note: &str,
    ) -> Result<LedgerEntryView, String> {
        let sym = normalize_symbol(symbol);
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let qty_sats = (net_base_qty.max(0.0) * SATS_PER_UNIT as f64).round() as i64;
        let fee_subfils = (fee_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let gross_quote_subfils = (spent_quote_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let cost_basis_subfils = gross_quote_subfils.saturating_sub(fee_subfils).max(1);
        let px_subfils = (fill_px_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let oco_stop = ((px_subfils as i128 * (10_000 - stop_bps.clamp(50, 2000)) as i128) / 10_000) as i64;
        let oco_target = ((px_subfils as i128 * (10_000 + tp_bps.clamp(100, 4000)) as i128) / 10_000) as i64;
        let now = Utc::now().to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("spot_buy tx failed: {e}"))?;
        let cfg = read_config_locked(&tx)?;

        let existing: Option<(i64, i64)> = tx
            .query_row(
                "SELECT qty_sats, cost_basis_total_subfils FROM positions WHERE symbol = ?1",
                params![sym],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let halal: String = tx
            .query_row(
                "SELECT consensus FROM shariah_audit WHERE symbol = ?1",
                params![sym],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| "GREEN".to_string());

        if let Some((old_qty, old_cost)) = existing {
            tx.execute(
                "UPDATE positions
                 SET qty_sats = ?1, cost_basis_total_subfils = ?2, market_price_subfils = ?3,
                     oco_stop_subfils = ?4, oco_target_subfils = ?5
                 WHERE symbol = ?6",
                params![
                    old_qty.saturating_add(qty_sats),
                    old_cost.saturating_add(cost_basis_subfils),
                    px_subfils,
                    oco_stop,
                    oco_target,
                    sym
                ],
            )
            .map_err(|e| e.to_string())?;
        } else {
            tx.execute(
                "INSERT INTO positions(
                    symbol, qty_sats, cost_basis_total_subfils, market_price_subfils,
                    oco_stop_subfils, oco_target_subfils, open_buys_count, halal_status
                 ) VALUES (?1,?2,?3,?4,?5,?6,0,?7)",
                params![sym, qty_sats, cost_basis_subfils, px_subfils, oco_stop, oco_target, halal],
            )
            .map_err(|e| e.to_string())?;
        }

        let new_cash = cfg
            .cash_balance_subfils
            .saturating_sub(cost_basis_subfils)
            .saturating_sub(fee_subfils);
        tx.execute(
            "UPDATE account_config SET cash_balance_subfils = ?1 WHERE id = 1",
            params![new_cash],
        )
        .map_err(|e| e.to_string())?;

        let pnl_impact = -fee_subfils;
        tx.execute(
            "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
             VALUES (?1, 'trading', 'spot_buy', ?2, ?3, ?4, ?5, ?6, ?7)",
            params![now, sym, qty_sats, cost_basis_subfils, fee_subfils, pnl_impact, note],
        )
        .map_err(|e| e.to_string())?;
        let id = tx.last_insert_rowid();

        let trade_qty = (qty_sats.max(0) as f64) / (SATS_PER_UNIT as f64);
        let trade_qty_fmt = format_sats(qty_sats);
        let trade_notional_usd = if spent_quote_usd.is_finite() && spent_quote_usd > 0.0 {
            spent_quote_usd
        } else {
            (gross_quote_subfils.max(0) as f64) / (fx * 10_000.0)
        };
        let trade_fill_px = if fill_px_usd.is_finite() && fill_px_usd > 0.0 {
            fill_px_usd
        } else if trade_qty > 0.0 {
            trade_notional_usd / trade_qty
        } else {
            0.0
        };
        let (clean_rationale, order_ref) = extract_order_ref_and_rationale(note);
        tx.execute(
            "INSERT INTO executed_spot_trades(
                ts_iso, symbol, side, action_kind, qty, qty_fmt,
                fill_price_usd, notional_usd, notional_subfils, fee_usd,
                realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
             ) VALUES (?1, ?2, 'BUY', 'SPOT_BUY', ?3, ?4, ?5, ?6, ?7, ?8, NULL, NULL, ?9, ?10, ?11)",
            params![
                now,
                sym,
                trade_qty,
                trade_qty_fmt,
                trade_fill_px,
                trade_notional_usd,
                gross_quote_subfils,
                fee_usd.max(0.0),
                halal,
                clean_rationale,
                order_ref
            ],
        )
        .map_err(|e| format!("insert executed_spot_trades buy failed: {e}"))?;

        let _ = tx.execute(
            "UPDATE position_meta
             SET sbta_managed_qty = MAX(0.0, sbta_managed_qty) + ?1,
                 updated_iso = ?2
             WHERE symbol = ?3",
            params![net_base_qty.max(0.0), now, sym],
        );
        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_internal_exec_iso', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![now],
        );
        adjust_raw_exchange_balance_locked(&tx, &base_asset(&sym), qty_sats, -spent_quote_usd.max(0.0), &now);
        tx.commit().map_err(|e| e.to_string())?;

        Ok(LedgerEntryView {
            id,
            ts_iso: now,
            layer: "trading".to_string(),
            tx_type: "spot_buy".to_string(),
            symbol: sym,
            qty_sats,
            qty_fmt: format_sats(qty_sats),
            amount_subfils: cost_basis_subfils,
            amount_aed: format_subfils(cost_basis_subfils),
            fee_subfils,
            fee_aed: format_subfils(fee_subfils),
            pnl_impact_subfils: pnl_impact,
            pnl_impact_aed: format_subfils(pnl_impact),
            note: note.to_string(),
        })
    }

    /// Atomically records an executed Binance Spot SELL fill in `ledger_entries` + `positions` +
    /// `account_config.cash_balance_subfils`, preserving exact 0.0000 AED reconciliation.
    #[allow(clippy::too_many_arguments)]
    pub fn record_executed_spot_sell(
        &self,
        symbol: &str,
        sold_base_qty: f64,
        net_quote_usd: f64,
        fee_usd: f64,
        fill_px_usd: f64,
        usd_to_aed: f64,
        note: &str,
    ) -> Result<LedgerEntryView, String> {
        let sym = normalize_symbol(symbol);
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let req_qty_sats = (sold_base_qty.max(0.0) * SATS_PER_UNIT as f64).round() as i64;
        let fee_subfils = (fee_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let net_proceeds_subfils = (net_quote_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let gross_proceeds_subfils = net_proceeds_subfils.saturating_add(fee_subfils);
        let px_subfils = (fill_px_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let now = Utc::now().to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("spot_sell tx failed: {e}"))?;
        let cfg = read_config_locked(&tx)?;

        let existing: Option<(i64, i64, String)> = tx
            .query_row(
                "SELECT qty_sats, cost_basis_total_subfils, halal_status FROM positions WHERE symbol = ?1",
                params![sym],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let (old_qty, old_cost, pos_halal) =
            existing.unwrap_or_else(|| (req_qty_sats.max(1), net_proceeds_subfils, String::new()));
        let halal = if !pos_halal.trim().is_empty() {
            pos_halal
        } else {
            tx.query_row(
                "SELECT consensus FROM shariah_audit WHERE symbol = ?1",
                params![sym],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
            .unwrap_or_else(|| "GREEN".to_string())
        };
        let pre_sell_avg_basis_subfils = div_value_by_qty_subfils(old_cost, old_qty);
        let qty_sold = req_qty_sats.min(old_qty).max(0);
        let basis_sold = if qty_sold >= old_qty || old_qty <= 0 {
            old_cost
        } else {
            ((old_cost as i128 * qty_sold as i128) / (old_qty as i128)) as i64
        };
        let new_qty = old_qty.saturating_sub(qty_sold);
        let new_cost = old_cost.saturating_sub(basis_sold);

        if new_qty == 0 {
            tx.execute("DELETE FROM positions WHERE symbol = ?1", params![sym])
                .map_err(|e| e.to_string())?;
            let _ = tx.execute("DELETE FROM position_meta WHERE symbol = ?1", params![sym]);
        } else {
            tx.execute(
                "UPDATE positions SET qty_sats = ?1, cost_basis_total_subfils = ?2, market_price_subfils = ?3 WHERE symbol = ?4",
                params![new_qty, new_cost, px_subfils, sym],
            )
            .map_err(|e| e.to_string())?;
            let _ = tx.execute(
                "UPDATE position_meta
                 SET sbta_managed_qty = MAX(0.0, sbta_managed_qty - ?1),
                     updated_iso = ?2
                 WHERE symbol = ?3",
                params![sold_base_qty.max(0.0), now, sym],
            );
        }

        let realized = gross_proceeds_subfils
            .saturating_sub(basis_sold)
            .saturating_sub(fee_subfils);
        let new_cash = cfg.cash_balance_subfils.saturating_add(net_proceeds_subfils);
        tx.execute(
            "UPDATE account_config SET cash_balance_subfils = ?1 WHERE id = 1",
            params![new_cash],
        )
        .map_err(|e| e.to_string())?;

        tx.execute(
            "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
             VALUES (?1, 'trading', 'spot_sell', ?2, ?3, ?4, ?5, ?6, ?7)",
            params![now, sym, qty_sold, gross_proceeds_subfils, fee_subfils, realized, note],
        )
        .map_err(|e| e.to_string())?;
        let id = tx.last_insert_rowid();

        let trade_qty = (qty_sold.max(0) as f64) / (SATS_PER_UNIT as f64);
        let trade_qty_fmt = format_sats(qty_sold);
        let trade_notional_usd = (gross_proceeds_subfils.max(0) as f64) / (fx * 10_000.0);
        let trade_fill_px = if fill_px_usd.is_finite() && fill_px_usd > 0.0 {
            fill_px_usd
        } else if trade_qty > 0.0 {
            trade_notional_usd / trade_qty
        } else {
            0.0
        };
        let realized_pnl_usd = (((realized as f64) / (fx * 10_000.0)) * 10_000.0).round() / 10_000.0;
        let basis_for_bps = if basis_sold > 0 {
            basis_sold
        } else {
            mul_qty_price_subfils(qty_sold, pre_sell_avg_basis_subfils)
        };
        let realized_pnl_bps = if basis_for_bps > 0 {
            (((realized as f64) / (basis_for_bps as f64)) * 10_000.0).round() as i64
        } else {
            0
        };
        let action_kind = classify_sell_action_kind("spot_sell", None, note, new_qty > 0);
        let (clean_rationale, order_ref) = extract_order_ref_and_rationale(note);
        tx.execute(
            "INSERT INTO executed_spot_trades(
                ts_iso, symbol, side, action_kind, qty, qty_fmt,
                fill_price_usd, notional_usd, notional_subfils, fee_usd,
                realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
             ) VALUES (?1, ?2, 'SELL', ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                now,
                sym,
                action_kind,
                trade_qty,
                trade_qty_fmt,
                trade_fill_px,
                trade_notional_usd,
                gross_proceeds_subfils,
                fee_usd.max(0.0),
                realized_pnl_usd,
                realized_pnl_bps,
                halal,
                clean_rationale,
                order_ref
            ],
        )
        .map_err(|e| format!("insert executed_spot_trades sell failed: {e}"))?;

        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_internal_exec_iso', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![now],
        );
        adjust_raw_exchange_balance_locked(&tx, &base_asset(&sym), -qty_sold, net_quote_usd.max(0.0), &now);
        tx.commit().map_err(|e| e.to_string())?;

        Ok(LedgerEntryView {
            id,
            ts_iso: now,
            layer: "trading".to_string(),
            tx_type: "spot_sell".to_string(),
            symbol: sym,
            qty_sats: qty_sold,
            qty_fmt: format_sats(qty_sold),
            amount_subfils: gross_proceeds_subfils,
            amount_aed: format_subfils(gross_proceeds_subfils),
            fee_subfils,
            fee_aed: format_subfils(fee_subfils),
            pnl_impact_subfils: realized,
            pnl_impact_aed: format_subfils(realized),
            note: note.to_string(),
        })
    }

    /// Atomically records an executed live Shariah RED compliance unwind fill on the exchange,
    /// routing any impure profit above basis to `purification_owed_subfils` and accepting capital
    /// losses cleanly with 0.0000 AED discrepancy.
    pub fn record_executed_compliance_unwind(
        &self,
        symbol: &str,
        sold_base_qty: f64,
        net_quote_usd: f64,
        usd_to_aed: f64,
        reason: &str,
    ) -> Result<UnwindEvent, String> {
        let sym = normalize_symbol(symbol);
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let exit_proceeds = (net_quote_usd.max(0.0) * fx * 10_000.0).round() as i64;
        let now = Utc::now().to_rfc3339();

        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("compliance unwind tx failed: {e}"))?;
        let pos: Option<(i64, i64)> = tx
            .query_row(
                "SELECT qty_sats, cost_basis_total_subfils FROM positions WHERE symbol = ?1",
                params![sym],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let req_qty_sats = (sold_base_qty.max(0.0) * SATS_PER_UNIT as f64).round() as i64;
        let (old_qty, old_cost) = pos.unwrap_or((req_qty_sats.max(1), exit_proceeds));
        let qty_sold = if req_qty_sats > 0 {
            req_qty_sats.min(old_qty).max(0)
        } else {
            old_qty
        };
        let basis_sold = if qty_sold >= old_qty || old_qty <= 0 {
            old_cost
        } else {
            ((old_cost as i128 * qty_sold as i128) / (old_qty as i128)) as i64
        };
        let new_qty = old_qty.saturating_sub(qty_sold);
        let new_cost = old_cost.saturating_sub(basis_sold);
        let net_delta = exit_proceeds.saturating_sub(basis_sold);
        let (outcome, purification_routed, trading_pnl_impact, summary) = if net_delta > 0 {
            (
                "impure_gain_purified".to_string(),
                net_delta,
                0_i64,
                format!(
                    "Unwound non-compliant {sym} ({}) for {} AED (basis {} AED); routed {} AED impure gain to purification. {}",
                    format_sats(qty_sold),
                    format_subfils(exit_proceeds),
                    format_subfils(basis_sold),
                    format_subfils(net_delta),
                    reason
                ),
            )
        } else {
            (
                "capital_loss_accepted".to_string(),
                0_i64,
                net_delta,
                format!(
                    "Unwound non-compliant {sym} ({}) for {} AED (basis {} AED); accepted capital loss ({} AED) with 0.0000 AED purification owed. {}",
                    format_sats(qty_sold),
                    format_subfils(exit_proceeds),
                    format_subfils(basis_sold),
                    format_subfils(net_delta),
                    reason
                ),
            )
        };

        if new_qty == 0 {
            tx.execute("DELETE FROM positions WHERE symbol = ?1", params![sym])
                .map_err(|e| e.to_string())?;
            let _ = tx.execute("DELETE FROM position_meta WHERE symbol = ?1", params![sym]);
        } else {
            tx.execute(
                "UPDATE positions SET qty_sats = ?1, cost_basis_total_subfils = ?2 WHERE symbol = ?3",
                params![new_qty, new_cost, sym],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.execute(
            "UPDATE account_config
             SET cash_balance_subfils = cash_balance_subfils + ?1,
                 purification_owed_subfils = purification_owed_subfils + ?2
             WHERE id = 1",
            params![exit_proceeds, purification_routed],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO ledger_entries(ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note)
             VALUES (?1, 'trading', 'compliance_unwind', ?2, ?3, ?4, 0, ?5, ?6)",
            params![now, sym, qty_sold, exit_proceeds, trading_pnl_impact, summary],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO unwind_events(
                ts_iso, symbol, open_buys_cancelled, exited_qty_sats,
                cost_basis_subfils, exit_proceeds_subfils, net_delta_subfils,
                outcome, purification_routed_subfils, summary
             ) VALUES (?1,?2,0,?3,?4,?5,?6,?7,?8,?9)",
            params![
                now,
                sym,
                qty_sold,
                basis_sold,
                exit_proceeds,
                net_delta,
                outcome,
                purification_routed,
                summary
            ],
        )
        .map_err(|e| e.to_string())?;
        let id = tx.last_insert_rowid();

        let uw_qty = (qty_sold.max(0) as f64) / (SATS_PER_UNIT as f64);
        let uw_notional_usd = (exit_proceeds.max(0) as f64) / (fx * 10_000.0);
        let uw_fill_px = if uw_qty > 0.0 { uw_notional_usd / uw_qty } else { 0.0 };
        let uw_pnl_usd = (((trading_pnl_impact as f64) / (fx * 10_000.0)) * 10_000.0).round() / 10_000.0;
        let uw_pnl_bps = if trading_pnl_impact == 0 {
            0
        } else if basis_sold > 0 {
            (((trading_pnl_impact as f64) / (basis_sold as f64)) * 10_000.0).round() as i64
        } else {
            0
        };
        let (clean_rationale, order_ref) = extract_order_ref_and_rationale(&summary);
        tx.execute(
            "INSERT INTO executed_spot_trades(
                ts_iso, symbol, side, action_kind, qty, qty_fmt,
                fill_price_usd, notional_usd, notional_subfils, fee_usd,
                realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
             ) VALUES (?1, ?2, 'SELL', 'SHARIAH_UNWIND', ?3, ?4, ?5, ?6, ?7, 0.0, ?8, ?9, 'RED', ?10, ?11)",
            params![
                now,
                sym,
                uw_qty,
                format_sats(qty_sold),
                uw_fill_px,
                uw_notional_usd,
                exit_proceeds,
                uw_pnl_usd,
                uw_pnl_bps,
                clean_rationale,
                order_ref
            ],
        )
        .map_err(|e| format!("insert executed_spot_trades unwind failed: {e}"))?;

        let _ = tx.execute(
            "INSERT INTO app_meta(k, v) VALUES('last_internal_exec_iso', ?1)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![now],
        );
        adjust_raw_exchange_balance_locked(&tx, &base_asset(&sym), -qty_sold, net_quote_usd.max(0.0), &now);
        tx.commit().map_err(|e| e.to_string())?;

        Ok(UnwindEvent {
            id,
            ts_iso: now,
            symbol: sym,
            open_buys_cancelled: 0,
            exited_qty_sats: qty_sold,
            exited_qty_fmt: format_sats(qty_sold),
            cost_basis_subfils: basis_sold,
            cost_basis_aed: format_subfils(basis_sold),
            exit_proceeds_subfils: exit_proceeds,
            exit_proceeds_aed: format_subfils(exit_proceeds),
            net_delta_subfils: net_delta,
            net_delta_aed: format_subfils(net_delta),
            outcome,
            purification_routed_subfils: purification_routed,
            purification_routed_aed: format_subfils(purification_routed),
            summary,
        })
    }

    /// One-time idempotent backfill populating `executed_spot_trades` from existing `ledger_entries`
    /// and/or `decisions` when `executed_spot_trades` is empty (so live accounts show past trades).
    pub fn backfill_executed_spot_trades_if_empty(&self) -> Result<usize, String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let existing_cnt: i64 = guard
            .query_row("SELECT COUNT(*) FROM executed_spot_trades", [], |r| r.get(0))
            .unwrap_or(0);
        if existing_cnt > 0 {
            return Ok(0);
        }

        let ledger_trade_cnt: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM ledger_entries
                 WHERE LOWER(tx_type) IN ('spot_buy','spot_sell','compliance_unwind','trade_buy','trade_sell','shariah_unwind')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let dec_trade_cnt: i64 = guard
            .query_row(
                "SELECT COUNT(*) FROM decisions
                 WHERE UPPER(action) IN ('SPOT_BUY','SPOT_SELL','SPOT_TRIM','SPOT_EXIT','SHARIAH_UNWIND','UNWOUND')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if ledger_trade_cnt == 0 && dec_trade_cnt == 0 {
            return Ok(0);
        }

        let tx = guard
            .transaction()
            .map_err(|e| format!("backfill executed_spot_trades tx failed: {e}"))?;

        let mut halal_map: HashMap<String, String> = HashMap::new();
        {
            let mut hstmt = tx
                .prepare("SELECT symbol, consensus FROM shariah_audit")
                .map_err(|e| format!("prepare shariah_audit for backfill failed: {e}"))?;
            let hrows = hstmt
                .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                .map_err(|e| format!("query shariah_audit for backfill failed: {e}"))?;
            for row in hrows.flatten() {
                halal_map.insert(normalize_symbol(&row.0), row.1);
            }
        }

        struct HistDecision {
            ts_iso: String,
            ts_ms: Option<i64>,
            symbol: String,
            action: String,
            why_acted: String,
            what_aras_saw: String,
        }
        let mut hist_decisions: Vec<HistDecision> = Vec::new();
        {
            let mut dstmt = tx
                .prepare(
                    "SELECT ts_iso, symbol, action, why_acted, what_aras_saw
                     FROM decisions
                     WHERE UPPER(action) IN ('SPOT_BUY','SPOT_SELL','SPOT_TRIM','SPOT_EXIT','SHARIAH_UNWIND','UNWOUND')
                     ORDER BY id ASC",
                )
                .map_err(|e| format!("prepare decisions for backfill failed: {e}"))?;
            let drows = dstmt
                .query_map([], |r| {
                    let ts_iso: String = r.get(0)?;
                    let symbol: String = r.get(1)?;
                    let action: String = r.get(2)?;
                    let why_acted: String = r.get(3)?;
                    let what_aras_saw: String = r.get(4)?;
                    let ts_ms = DateTime::parse_from_rfc3339(&ts_iso)
                        .ok()
                        .map(|d| d.timestamp_millis());
                    Ok(HistDecision {
                        ts_iso,
                        ts_ms,
                        symbol: normalize_symbol(&symbol),
                        action: action.to_ascii_uppercase(),
                        why_acted,
                        what_aras_saw,
                    })
                })
                .map_err(|e| format!("query decisions for backfill failed: {e}"))?;
            for row in drows.flatten() {
                hist_decisions.push(row);
            }
        }

        let mut inserted: usize = 0;
        const FX_DEFAULT: f64 = 3.6725;

        if ledger_trade_cnt > 0 {
            let mut used_dec = vec![false; hist_decisions.len()];
            struct HistLedger {
                ts_iso: String,
                tx_type: String,
                symbol: String,
                qty_sats: i64,
                amount_subfils: i64,
                fee_subfils: i64,
                pnl_impact_subfils: i64,
                note: String,
            }
            let mut ledger_rows: Vec<HistLedger> = Vec::new();
            {
                let mut lstmt = tx
                    .prepare(
                        "SELECT ts_iso, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note
                         FROM ledger_entries
                         WHERE LOWER(tx_type) IN ('spot_buy','spot_sell','compliance_unwind','trade_buy','trade_sell','shariah_unwind')
                         ORDER BY id ASC",
                    )
                    .map_err(|e| format!("prepare ledger_entries for backfill failed: {e}"))?;
                let lrows = lstmt
                    .query_map([], |r| {
                        Ok(HistLedger {
                            ts_iso: r.get(0)?,
                            tx_type: r.get(1)?,
                            symbol: normalize_symbol(&r.get::<_, String>(2)?),
                            qty_sats: r.get(3)?,
                            amount_subfils: r.get(4)?,
                            fee_subfils: r.get(5)?,
                            pnl_impact_subfils: r.get(6)?,
                            note: r.get(7)?,
                        })
                    })
                    .map_err(|e| format!("query ledger_entries for backfill failed: {e}"))?;
                for row in lrows.flatten() {
                    ledger_rows.push(row);
                }
            }

            for lr in &ledger_rows {
                let tx_low = lr.tx_type.to_ascii_lowercase();
                let is_buy = tx_low == "spot_buy" || tx_low == "trade_buy";
                let is_unwind = tx_low == "compliance_unwind" || tx_low == "shariah_unwind";
                let lr_ms = DateTime::parse_from_rfc3339(&lr.ts_iso)
                    .ok()
                    .map(|d| d.timestamp_millis());

                let mut matched_idx: Option<usize> = None;
                for (idx, hd) in hist_decisions.iter().enumerate() {
                    if used_dec[idx] || hd.symbol != lr.symbol {
                        continue;
                    }
                    let dec_is_buy = hd.action == "SPOT_BUY";
                    let dec_is_unwind = hd.action == "UNWOUND" || hd.action == "SHARIAH_UNWIND";
                    if is_buy != dec_is_buy || is_unwind != dec_is_unwind {
                        continue;
                    }
                    let close_ts = match (lr_ms, hd.ts_ms) {
                        (Some(a), Some(b)) => (a - b).abs() <= 15_000,
                        _ => hd.ts_iso == lr.ts_iso,
                    };
                    if close_ts {
                        matched_idx = Some(idx);
                        break;
                    }
                }
                let matched_dec = matched_idx.map(|i| {
                    used_dec[i] = true;
                    &hist_decisions[i]
                });

                let qty = (lr.qty_sats.max(0) as f64) / (SATS_PER_UNIT as f64);
                let qty_fmt = format_sats(lr.qty_sats);
                let fee_usd = (lr.fee_subfils.max(0) as f64) / (FX_DEFAULT * 10_000.0);
                let notional_subfils = if is_buy {
                    lr.amount_subfils.saturating_add(lr.fee_subfils).max(0)
                } else {
                    lr.amount_subfils.max(0)
                };
                let notional_usd = (notional_subfils as f64) / (FX_DEFAULT * 10_000.0);
                let parsed_px = matched_dec
                    .and_then(|d| parse_dollar_after(&d.what_aras_saw, "at $"))
                    .filter(|v| v.is_finite() && *v > 0.0);
                let fill_price_usd = parsed_px.unwrap_or_else(|| {
                    if qty > 0.0 {
                        notional_usd / qty
                    } else {
                        0.0
                    }
                });

                let side = if is_buy { "BUY" } else { "SELL" };
                let action_kind = if is_buy {
                    "SPOT_BUY"
                } else {
                    classify_sell_action_kind(
                        &tx_low,
                        matched_dec.map(|d| d.action.as_str()),
                        &lr.note,
                        false,
                    )
                };

                let (realized_pnl_usd, realized_pnl_bps): (Option<f64>, Option<i64>) = if is_buy {
                    (None, None)
                } else {
                    let pnl_u = (((lr.pnl_impact_subfils as f64) / (FX_DEFAULT * 10_000.0))
                        * 10_000.0)
                        .round()
                        / 10_000.0;
                    let basis_sold = lr
                        .amount_subfils
                        .saturating_sub(lr.fee_subfils)
                        .saturating_sub(lr.pnl_impact_subfils);
                    let bps = if is_unwind && lr.pnl_impact_subfils == 0 {
                        0
                    } else if basis_sold > 0 {
                        (((lr.pnl_impact_subfils as f64) / (basis_sold as f64)) * 10_000.0).round()
                            as i64
                    } else {
                        matched_dec
                            .and_then(|d| parse_signed_bps(&d.what_aras_saw))
                            .unwrap_or(0)
                    };
                    (Some(pnl_u), Some(bps))
                };

                let halal_status = if is_unwind {
                    "RED".to_string()
                } else {
                    halal_map
                        .get(&lr.symbol)
                        .cloned()
                        .unwrap_or_else(|| "GREEN".to_string())
                };
                let (mut rationale, order_ref) = extract_order_ref_and_rationale(&lr.note);
                if rationale.is_empty() {
                    if let Some(d) = matched_dec {
                        rationale = d.why_acted.trim().to_string();
                    }
                }

                tx.execute(
                    "INSERT INTO executed_spot_trades(
                        ts_iso, symbol, side, action_kind, qty, qty_fmt,
                        fill_price_usd, notional_usd, notional_subfils, fee_usd,
                        realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                    params![
                        lr.ts_iso,
                        lr.symbol,
                        side,
                        action_kind,
                        qty,
                        qty_fmt,
                        fill_price_usd,
                        notional_usd,
                        notional_subfils,
                        fee_usd,
                        realized_pnl_usd,
                        realized_pnl_bps,
                        halal_status,
                        rationale,
                        order_ref
                    ],
                )
                .map_err(|e| format!("backfill insert from ledger failed: {e}"))?;
                inserted += 1;
            }
        } else {
            for hd in &hist_decisions {
                let is_buy = hd.action == "SPOT_BUY";
                let is_unwind = hd.action == "UNWOUND" || hd.action == "SHARIAH_UNWIND";
                let side = if is_buy { "BUY" } else { "SELL" };
                let action_kind = if is_buy {
                    "SPOT_BUY"
                } else {
                    classify_sell_action_kind("", Some(hd.action.as_str()), &hd.why_acted, false)
                };
                let qty = parse_filled_qty(&hd.what_aras_saw).unwrap_or(0.0);
                let qty_sats = (qty.max(0.0) * SATS_PER_UNIT as f64).round() as i64;
                let qty_fmt = format_sats(qty_sats);
                let mut fill_px = parse_dollar_after(&hd.what_aras_saw, "at $").unwrap_or(0.0);
                let mut notional_usd = parse_dollar_after(&hd.what_aras_saw, "($")
                    .or_else(|| parse_dollar_after(&hd.what_aras_saw, "for $"))
                    .unwrap_or(0.0);
                if notional_usd <= 0.0 && qty > 0.0 && fill_px > 0.0 {
                    notional_usd = qty * fill_px;
                }
                if fill_px <= 0.0 && qty > 0.0 && notional_usd > 0.0 {
                    fill_px = notional_usd / qty;
                }
                let notional_subfils = (notional_usd.max(0.0) * FX_DEFAULT * 10_000.0).round() as i64;
                let (realized_pnl_usd, realized_pnl_bps): (Option<f64>, Option<i64>) = if is_buy {
                    (None, None)
                } else {
                    let bps = parse_signed_bps(&hd.what_aras_saw).unwrap_or(0);
                    let denom = 1.0 + (bps as f64) / 10_000.0;
                    let pnl_u = if notional_usd > 0.0 && denom > 0.01 {
                        let basis = notional_usd / denom;
                        (((notional_usd - basis) * 10_000.0).round()) / 10_000.0
                    } else {
                        0.0
                    };
                    (Some(pnl_u), Some(bps))
                };
                let halal_status = if is_unwind {
                    "RED".to_string()
                } else {
                    halal_map
                        .get(&hd.symbol)
                        .cloned()
                        .unwrap_or_else(|| "GREEN".to_string())
                };
                let (rationale, order_ref) = extract_order_ref_and_rationale(&hd.why_acted);
                tx.execute(
                    "INSERT INTO executed_spot_trades(
                        ts_iso, symbol, side, action_kind, qty, qty_fmt,
                        fill_price_usd, notional_usd, notional_subfils, fee_usd,
                        realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0.0, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        hd.ts_iso,
                        hd.symbol,
                        side,
                        action_kind,
                        qty,
                        qty_fmt,
                        fill_px,
                        notional_usd,
                        notional_subfils,
                        realized_pnl_usd,
                        realized_pnl_bps,
                        halal_status,
                        rationale,
                        order_ref
                    ],
                )
                .map_err(|e| format!("backfill insert from decisions failed: {e}"))?;
                inserted += 1;
            }
        }

        tx.commit()
            .map_err(|e| format!("commit executed_spot_trades backfill failed: {e}"))?;
        Ok(inserted)
    }

    pub fn list_executed_spot_trades(&self, limit: usize) -> Result<Vec<ExecutedSpotTradeRow>, String> {
        let lim = limit.clamp(1, 500) as i64;
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, symbol, side, action_kind, qty, qty_fmt,
                        fill_price_usd, notional_usd, notional_subfils, fee_usd,
                        realized_pnl_usd, realized_pnl_bps, halal_status, rationale, order_ref
                 FROM executed_spot_trades
                 ORDER BY ts_iso DESC, id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("prepare list_executed_spot_trades failed: {e}"))?;
        let rows = stmt
            .query_map(params![lim], |r| {
                Ok(ExecutedSpotTradeRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    symbol: r.get(2)?,
                    side: r.get(3)?,
                    action_kind: r.get(4)?,
                    qty: r.get(5)?,
                    qty_fmt: r.get(6)?,
                    fill_price_usd: r.get(7)?,
                    notional_usd: r.get(8)?,
                    notional_subfils: r.get(9)?,
                    fee_usd: r.get(10)?,
                    realized_pnl_usd: r.get(11)?,
                    realized_pnl_bps: r.get(12)?,
                    halal_status: r.get(13)?,
                    rationale: r.get(14)?,
                    order_ref: r.get(15)?,
                })
            })
            .map_err(|e| format!("query list_executed_spot_trades failed: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect list_executed_spot_trades failed: {e}"))?;
        Ok(rows)
    }

    pub fn compute_spot_trades_summary(&self, usd_to_aed: f64) -> Result<SpotTradesSummary, String> {
        let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
            usd_to_aed
        } else {
            3.6725
        };
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let (total_trades, buy_count, sell_count, realized_sum, buy_fees_sum): (i64, i64, i64, f64, f64) = guard
            .query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(CASE WHEN UPPER(side) = 'BUY' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN UPPER(side) = 'SELL' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN realized_pnl_usd IS NOT NULL THEN realized_pnl_usd ELSE 0.0 END), 0.0),
                        COALESCE(SUM(CASE WHEN UPPER(side) = 'BUY' THEN fee_usd ELSE 0.0 END), 0.0)
                 FROM executed_spot_trades",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .map_err(|e| format!("query executed_spot_trades summary failed: {e}"))?;

        let positions = read_positions_locked(&guard)?;
        let open_unrealized_subfils: i64 = positions
            .iter()
            .fold(0_i64, |acc, p| acc.saturating_add(p.pnl_subfils));
        let open_unrealized_pnl_usd = (open_unrealized_subfils as f64) / (fx * 10_000.0);
        let realized_pnl_usd = realized_sum - buy_fees_sum;
        let net_total_pnl_usd = realized_pnl_usd + open_unrealized_pnl_usd;

        Ok(SpotTradesSummary {
            total_trades: total_trades.max(0) as usize,
            buy_count: buy_count.max(0) as usize,
            sell_count: sell_count.max(0) as usize,
            realized_pnl_usd: (realized_pnl_usd * 100.0).round() / 100.0,
            open_unrealized_pnl_usd: (open_unrealized_pnl_usd * 100.0).round() / 100.0,
            net_total_pnl_usd: (net_total_pnl_usd * 100.0).round() / 100.0,
        })
    }

    pub fn load_jepa_states(&self) -> Result<HashMap<String, JepaRecurrentState>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare("SELECT symbol, state_blob FROM jepa_states")
            .map_err(|e| format!("failed preparing jepa_states query: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            })
            .map_err(|e| format!("failed reading jepa_states: {e}"))?;
        let mut out = HashMap::new();
        for (sym, blob) in rows.flatten() {
            if let Ok(st) = serde_json::from_slice::<JepaRecurrentState>(&blob) {
                out.insert(sym.to_ascii_uppercase(), st);
            }
        }
        Ok(out)
    }

    pub fn save_jepa_states(&self, states: &HashMap<String, JepaRecurrentState>) -> Result<(), String> {
        let now = Utc::now().to_rfc3339();
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let tx = guard
            .transaction()
            .map_err(|e| format!("failed starting jepa_states tx: {e}"))?;
        for (sym, st) in states {
            let blob = serde_json::to_vec(st)
                .map_err(|e| format!("failed serializing jepa state: {e}"))?;
            tx.execute(
                "INSERT INTO jepa_states(symbol, state_blob, updated_iso)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(symbol) DO UPDATE SET
                    state_blob = excluded.state_blob,
                    updated_iso = excluded.updated_iso",
                params![sym.to_ascii_uppercase(), blob, now],
            )
            .map_err(|e| format!("failed saving jepa_state {sym}: {e}"))?;
        }
        tx.commit()
            .map_err(|e| format!("failed committing jepa_states tx: {e}"))
    }

    pub fn insert_jepa_efference_episode(&self, ep: &NewJepaEfferenceEpisode) -> Result<i64, String> {
        let sym = normalize_symbol(&ep.symbol);
        let h_sec = if ep.horizon_sec > 0 {
            ep.horizon_sec
        } else {
            (ep.horizon_hours.max(1)) * 3_600
        };
        let h_hrs = ((h_sec + 1800) / 3600).max(0);
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO jepa_efference_episodes(
                    committed_iso, due_iso, symbol, horizon_hours, horizon_sec, chosen_action,
                    entry_px_usd, btc_entry_px_usd, obs_json, regime_idx, regime_label,
                    pred_ret_bps, pred_dd_bps, pred_sigma_bps, branches_json
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
                params![
                    ep.committed_iso,
                    ep.due_iso,
                    sym,
                    h_hrs,
                    h_sec,
                    ep.chosen_action,
                    ep.entry_px_usd,
                    ep.btc_entry_px_usd,
                    ep.obs_json,
                    ep.regime_idx,
                    ep.regime_label,
                    ep.pred_ret_bps,
                    ep.pred_dd_bps,
                    ep.pred_sigma_bps,
                    ep.branches_json,
                ],
            )
            .map_err(|e| format!("insert jepa_efference_episodes failed: {e}"))?;
        Ok(guard.last_insert_rowid())
    }

    pub fn has_recent_jepa_episode(&self, symbol: &str, action: &str, within_secs: i64) -> bool {
        let sym = normalize_symbol(symbol);
        let cutoff = (Utc::now() - Duration::seconds(within_secs.max(15))).to_rfc3339();
        let Ok(guard) = self.conn.lock() else {
            return false;
        };
        let cnt: i64 = guard
            .query_row(
                "SELECT COUNT(1) FROM jepa_efference_episodes
                 WHERE symbol = ?1 AND chosen_action = ?2 AND committed_iso >= ?3",
                params![sym, action, cutoff],
                |r| r.get(0),
            )
            .unwrap_or(0);
        cnt > 0
    }

    /// Fast indexed check (`idx_jepa_ep_due`) returning the earliest unresolved episode due timestamp.
    pub fn earliest_due_jepa_episode_iso(&self) -> Option<String> {
        let guard = self.conn.lock().ok()?;
        guard
            .query_row(
                "SELECT due_iso FROM jepa_efference_episodes
                 WHERE resolved = 0
                 ORDER BY due_iso ASC LIMIT 1",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn list_due_jepa_episodes(
        &self,
        now_iso: &str,
        limit: usize,
    ) -> Result<Vec<JepaEfferenceEpisodeRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, committed_iso, due_iso, symbol, horizon_hours, horizon_sec, chosen_action,
                        entry_px_usd, btc_entry_px_usd, obs_json, regime_idx, regime_label,
                        pred_ret_bps, pred_dd_bps, pred_sigma_bps, branches_json,
                        resolved, resolved_iso, exit_px_usd, btc_exit_px_usd,
                        realized_net_bps, realized_dd_bps, primary_mistake_factor,
                        counterfactual_best_action, counterfactual_gain_bps, plain_lesson
                 FROM jepa_efference_episodes
                 WHERE resolved = 0 AND due_iso <= ?1
                 ORDER BY due_iso ASC LIMIT ?2",
            )
            .map_err(|e| format!("prepare due jepa episodes failed: {e}"))?;
        let rows = stmt
            .query_map(params![now_iso, limit.clamp(1, 100) as i64], |r| {
                Ok(JepaEfferenceEpisodeRow {
                    id: r.get(0)?,
                    committed_iso: r.get(1)?,
                    due_iso: r.get(2)?,
                    symbol: r.get(3)?,
                    horizon_hours: r.get(4)?,
                    horizon_sec: r.get(5)?,
                    chosen_action: r.get(6)?,
                    entry_px_usd: r.get(7)?,
                    btc_entry_px_usd: r.get(8)?,
                    obs_json: r.get(9)?,
                    regime_idx: r.get(10)?,
                    regime_label: r.get(11)?,
                    pred_ret_bps: r.get(12)?,
                    pred_dd_bps: r.get(13)?,
                    pred_sigma_bps: r.get(14)?,
                    branches_json: r.get(15)?,
                    resolved: r.get::<_, i64>(16)? != 0,
                    resolved_iso: r.get(17)?,
                    exit_px_usd: r.get(18)?,
                    btc_exit_px_usd: r.get(19)?,
                    realized_net_bps: r.get(20)?,
                    realized_dd_bps: r.get(21)?,
                    primary_mistake_factor: r.get(22)?,
                    counterfactual_best_action: r.get(23)?,
                    counterfactual_gain_bps: r.get(24)?,
                    plain_lesson: r.get(25)?,
                })
            })
            .map_err(|e| format!("query due jepa episodes failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_jepa_episode(
        &self,
        id: i64,
        resolved_iso: &str,
        exit_px_usd: f64,
        btc_exit_px_usd: f64,
        realized_net_bps: i64,
        realized_dd_bps: i64,
        primary_mistake_factor: &str,
        counterfactual_best_action: &str,
        counterfactual_gain_bps: i64,
        plain_lesson: &str,
    ) -> Result<bool, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let rows = guard
            .execute(
                "UPDATE jepa_efference_episodes
                 SET resolved = 1,
                     resolved_iso = ?1,
                     exit_px_usd = ?2,
                     btc_exit_px_usd = ?3,
                     realized_net_bps = ?4,
                     realized_dd_bps = ?5,
                     primary_mistake_factor = ?6,
                     counterfactual_best_action = ?7,
                     counterfactual_gain_bps = ?8,
                     plain_lesson = ?9
                 WHERE id = ?10 AND resolved = 0",
                params![
                    resolved_iso,
                    exit_px_usd,
                    btc_exit_px_usd,
                    realized_net_bps,
                    realized_dd_bps,
                    primary_mistake_factor,
                    counterfactual_best_action,
                    counterfactual_gain_bps,
                    plain_lesson,
                    id,
                ],
            )
            .map_err(|e| format!("resolve jepa episode {id} failed: {e}"))?;
        Ok(rows > 0)
    }

    pub fn list_recent_jepa_episodes(
        &self,
        limit: usize,
        only_resolved: bool,
    ) -> Result<Vec<JepaEfferenceEpisodeRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let sql = if only_resolved {
            "SELECT id, committed_iso, due_iso, symbol, horizon_hours, horizon_sec, chosen_action,
                    entry_px_usd, btc_entry_px_usd, obs_json, regime_idx, regime_label,
                    pred_ret_bps, pred_dd_bps, pred_sigma_bps, branches_json,
                    resolved, resolved_iso, exit_px_usd, btc_exit_px_usd,
                    realized_net_bps, realized_dd_bps, primary_mistake_factor,
                    counterfactual_best_action, counterfactual_gain_bps, plain_lesson
             FROM jepa_efference_episodes
             WHERE resolved = 1
             ORDER BY id DESC LIMIT ?1"
        } else {
            "SELECT id, committed_iso, due_iso, symbol, horizon_hours, horizon_sec, chosen_action,
                    entry_px_usd, btc_entry_px_usd, obs_json, regime_idx, regime_label,
                    pred_ret_bps, pred_dd_bps, pred_sigma_bps, branches_json,
                    resolved, resolved_iso, exit_px_usd, btc_exit_px_usd,
                    realized_net_bps, realized_dd_bps, primary_mistake_factor,
                    counterfactual_best_action, counterfactual_gain_bps, plain_lesson
             FROM jepa_efference_episodes
             ORDER BY id DESC LIMIT ?1"
        };
        let mut stmt = guard
            .prepare(sql)
            .map_err(|e| format!("prepare recent jepa episodes failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], |r| {
                Ok(JepaEfferenceEpisodeRow {
                    id: r.get(0)?,
                    committed_iso: r.get(1)?,
                    due_iso: r.get(2)?,
                    symbol: r.get(3)?,
                    horizon_hours: r.get(4)?,
                    horizon_sec: r.get(5)?,
                    chosen_action: r.get(6)?,
                    entry_px_usd: r.get(7)?,
                    btc_entry_px_usd: r.get(8)?,
                    obs_json: r.get(9)?,
                    regime_idx: r.get(10)?,
                    regime_label: r.get(11)?,
                    pred_ret_bps: r.get(12)?,
                    pred_dd_bps: r.get(13)?,
                    pred_sigma_bps: r.get(14)?,
                    branches_json: r.get(15)?,
                    resolved: r.get::<_, i64>(16)? != 0,
                    resolved_iso: r.get(17)?,
                    exit_px_usd: r.get(18)?,
                    btc_exit_px_usd: r.get(19)?,
                    realized_net_bps: r.get(20)?,
                    realized_dd_bps: r.get(21)?,
                    primary_mistake_factor: r.get(22)?,
                    counterfactual_best_action: r.get(23)?,
                    counterfactual_gain_bps: r.get(24)?,
                    plain_lesson: r.get(25)?,
                })
            })
            .map_err(|e| format!("query recent jepa episodes failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    pub fn count_jepa_episodes(&self) -> (usize, usize) {
        let Ok(guard) = self.conn.lock() else {
            return (0, 0);
        };
        let total: i64 = guard
            .query_row("SELECT COUNT(1) FROM jepa_efference_episodes", [], |r| r.get(0))
            .unwrap_or(0);
        let resolved: i64 = guard
            .query_row(
                "SELECT COUNT(1) FROM jepa_efference_episodes WHERE resolved = 1",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        (total.max(0) as usize, resolved.max(0) as usize)
    }

    /// Appends one immutable event to the unified life log. Returns the row id.
    pub fn append_life_log(&self, ev: &NewLifeLogEvent) -> Result<i64, String> {
        let sym = if ev.symbol.trim().is_empty() {
            String::new()
        } else {
            normalize_symbol(&ev.symbol)
        };
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO life_log(
                    ts_iso, cycle_id, kind, symbol, action, model_version,
                    parent_id, due_iso, price_usd, payload_json
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                params![
                    ev.ts_iso,
                    ev.cycle_id,
                    ev.kind,
                    sym,
                    ev.action,
                    ev.model_version,
                    ev.parent_id,
                    ev.due_iso,
                    ev.price_usd,
                    ev.payload_json,
                ],
            )
            .map_err(|e| format!("insert life_log failed: {e}"))?;
        Ok(guard.last_insert_rowid())
    }

    pub fn list_life_log(&self, limit: usize) -> Result<Vec<LifeLogEvent>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, cycle_id, kind, symbol, action, model_version,
                        parent_id, due_iso, price_usd, payload_json
                 FROM life_log ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare life_log failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 5000) as i64], |r| {
                Ok(LifeLogEvent {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    cycle_id: r.get(2)?,
                    kind: r.get(3)?,
                    symbol: r.get(4)?,
                    action: r.get(5)?,
                    model_version: r.get(6)?,
                    parent_id: r.get(7)?,
                    due_iso: r.get(8)?,
                    price_usd: r.get(9)?,
                    payload_json: r.get(10)?,
                })
            })
            .map_err(|e| format!("query life_log failed: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect life_log failed: {e}"))
    }

    pub fn list_life_log_by_kind(
        &self,
        kind: &str,
        limit: usize,
    ) -> Result<Vec<LifeLogEvent>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, cycle_id, kind, symbol, action, model_version,
                        parent_id, due_iso, price_usd, payload_json
                 FROM life_log WHERE kind = ?1 ORDER BY id DESC LIMIT ?2",
            )
            .map_err(|e| format!("prepare life_log by kind failed: {e}"))?;
        let rows = stmt
            .query_map(params![kind, limit.clamp(1, 5000) as i64], |r| {
                Ok(LifeLogEvent {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    cycle_id: r.get(2)?,
                    kind: r.get(3)?,
                    symbol: r.get(4)?,
                    action: r.get(5)?,
                    model_version: r.get(6)?,
                    parent_id: r.get(7)?,
                    due_iso: r.get(8)?,
                    price_usd: r.get(9)?,
                    payload_json: r.get(10)?,
                })
            })
            .map_err(|e| format!("query life_log by kind failed: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect life_log by kind failed: {e}"))
    }

    /// Decision receipts whose horizon has matured and which still have no `outcome` child.
    pub fn list_due_life_receipts(
        &self,
        now_iso: &str,
        limit: usize,
    ) -> Result<Vec<LifeLogEvent>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT l.id, l.ts_iso, l.cycle_id, l.kind, l.symbol, l.action, l.model_version,
                        l.parent_id, l.due_iso, l.price_usd, l.payload_json
                 FROM life_log l
                 WHERE l.kind = 'decision_receipt'
                   AND l.due_iso != ''
                   AND l.due_iso <= ?1
                   AND NOT EXISTS (
                       SELECT 1 FROM life_log o
                       WHERE o.kind = 'outcome' AND o.parent_id = l.id
                   )
                 ORDER BY l.due_iso ASC, l.id ASC
                 LIMIT ?2",
            )
            .map_err(|e| format!("prepare due life receipts failed: {e}"))?;
        let rows = stmt
            .query_map(params![now_iso, limit.clamp(1, 100) as i64], |r| {
                Ok(LifeLogEvent {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    cycle_id: r.get(2)?,
                    kind: r.get(3)?,
                    symbol: r.get(4)?,
                    action: r.get(5)?,
                    model_version: r.get(6)?,
                    parent_id: r.get(7)?,
                    due_iso: r.get(8)?,
                    price_usd: r.get(9)?,
                    payload_json: r.get(10)?,
                })
            })
            .map_err(|e| format!("query due life receipts failed: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect due life receipts failed: {e}"))
    }

    /// Fast indexed lookup so the 2s watcher can resolve matured receipts without network I/O.
    pub fn earliest_due_life_receipt_iso(&self) -> Option<String> {
        let guard = self.conn.lock().ok()?;
        guard
            .query_row(
                "SELECT l.due_iso FROM life_log l
                 WHERE l.kind = 'decision_receipt'
                   AND l.due_iso != ''
                   AND NOT EXISTS (
                       SELECT 1 FROM life_log o
                       WHERE o.kind = 'outcome' AND o.parent_id = l.id
                   )
                 ORDER BY l.due_iso ASC, l.id ASC LIMIT 1",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn has_recent_life_receipt(&self, symbol: &str, action: &str, within_secs: i64) -> bool {
        let sym = normalize_symbol(symbol);
        let cutoff = (Utc::now() - Duration::seconds(within_secs.max(15))).to_rfc3339();
        let Ok(guard) = self.conn.lock() else {
            return false;
        };
        let cnt: i64 = guard
            .query_row(
                "SELECT COUNT(1) FROM life_log
                 WHERE kind = 'decision_receipt' AND symbol = ?1 AND action = ?2 AND ts_iso >= ?3",
                params![sym, action, cutoff],
                |r| r.get(0),
            )
            .unwrap_or(0);
        cnt > 0
    }

    pub fn life_log_count(&self, kind: Option<&str>) -> Result<i64, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        match kind {
            Some(k) => guard.query_row(
                "SELECT COUNT(1) FROM life_log WHERE kind = ?1",
                params![k],
                |r| r.get(0),
            ),
            None => guard.query_row("SELECT COUNT(1) FROM life_log", [], |r| r.get(0)),
        }
        .map_err(|e| format!("count life_log failed: {e}"))
    }

    /// Decision receipts joined with their latest child `outcome` (if any), newest receipt
    /// first and bounded to `limit`. Read-only; standard SQL (no dialect-only functions or
    /// float comparisons). Used by the read-only life-log scorecard.
    pub fn list_life_log_receipt_outcomes(
        &self,
        limit: usize,
    ) -> Result<Vec<LifeLogReceiptOutcome>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT r.id, r.ts_iso, r.cycle_id, r.kind, r.symbol, r.action, r.model_version,
                        r.parent_id, r.due_iso, r.price_usd, r.payload_json,
                        o.id, o.ts_iso, o.cycle_id, o.kind, o.symbol, o.action, o.model_version,
                        o.parent_id, o.due_iso, o.price_usd, o.payload_json
                 FROM life_log r
                 LEFT JOIN life_log o
                   ON o.id = (
                       SELECT MAX(o2.id) FROM life_log o2
                       WHERE o2.kind = 'outcome' AND o2.parent_id = r.id
                   )
                 WHERE r.kind = 'decision_receipt'
                 ORDER BY r.id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("prepare life_log receipt/outcome failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 5000) as i64], |r| {
                let receipt = LifeLogEvent {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    cycle_id: r.get(2)?,
                    kind: r.get(3)?,
                    symbol: r.get(4)?,
                    action: r.get(5)?,
                    model_version: r.get(6)?,
                    parent_id: r.get(7)?,
                    due_iso: r.get(8)?,
                    price_usd: r.get(9)?,
                    payload_json: r.get(10)?,
                };
                let outcome_id: Option<i64> = r.get(11)?;
                let outcome = match outcome_id {
                    Some(id) => Some(LifeLogEvent {
                        id,
                        ts_iso: r.get(12)?,
                        cycle_id: r.get(13)?,
                        kind: r.get(14)?,
                        symbol: r.get(15)?,
                        action: r.get(16)?,
                        model_version: r.get(17)?,
                        parent_id: r.get(18)?,
                        due_iso: r.get(19)?,
                        price_usd: r.get(20)?,
                        payload_json: r.get(21)?,
                    }),
                    None => None,
                };
                Ok(LifeLogReceiptOutcome { receipt, outcome })
            })
            .map_err(|e| format!("query life_log receipt/outcome failed: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("collect life_log receipt/outcome failed: {e}"))
    }

    pub fn upsert_jepa_hypothesis(&self, hyp: &CausalHypothesis) -> Result<(), String> {
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let existing_id: Option<i64> = guard
            .query_row(
                "SELECT id FROM jepa_hypotheses
                 WHERE factor = ?1 AND regime_idx = ?2 AND op = ?3
                 LIMIT 1",
                params![hyp.factor, hyp.regime_idx, hyp.op],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("lookup jepa_hypotheses failed: {e}"))?;

        if let Some(id) = existing_id {
            guard
                .execute(
                    "UPDATE jepa_hypotheses
                     SET threshold = ?1,
                         action_mask = ?2,
                         oos_gain_bps = ?3,
                         p_holm = ?4,
                         status = ?5,
                         live_trials = ?6,
                         live_err_ratio = ?7,
                         plain_rule = ?8
                     WHERE id = ?9",
                    params![
                        hyp.threshold,
                        hyp.action_bias_bps,
                        hyp.oos_gain_bps,
                        hyp.p_holm,
                        hyp.status,
                        hyp.live_trials,
                        hyp.live_err_ratio,
                        hyp.description,
                        id,
                    ],
                )
                .map_err(|e| format!("update jepa_hypothesis failed: {e}"))?;
        } else {
            guard
                .execute(
                    "INSERT INTO jepa_hypotheses(
                        created_iso, factor, regime_idx, op, threshold, action_mask,
                        oos_gain_bps, p_holm, status, live_trials, live_err_ratio, plain_rule
                     ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                    params![
                        now,
                        hyp.factor,
                        hyp.regime_idx,
                        hyp.op,
                        hyp.threshold,
                        hyp.action_bias_bps,
                        hyp.oos_gain_bps,
                        hyp.p_holm,
                        hyp.status,
                        hyp.live_trials,
                        hyp.live_err_ratio,
                        hyp.description,
                    ],
                )
                .map_err(|e| format!("insert jepa_hypothesis failed: {e}"))?;
        }
        Ok(())
    }

    pub fn list_jepa_hypotheses(&self, limit: usize) -> Result<Vec<CausalHypothesis>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, factor, regime_idx, op, threshold, action_mask,
                        oos_gain_bps, p_holm, status, live_trials, live_err_ratio, plain_rule
                 FROM jepa_hypotheses
                 ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'candidate' THEN 1 ELSE 2 END,
                          oos_gain_bps DESC, id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("prepare jepa_hypotheses failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], |r| {
                Ok(CausalHypothesis {
                    id: r.get(0)?,
                    factor: r.get(1)?,
                    regime_idx: r.get(2)?,
                    op: r.get(3)?,
                    threshold: r.get(4)?,
                    action_bias_bps: r.get(5)?,
                    oos_gain_bps: r.get(6)?,
                    p_holm: r.get(7)?,
                    status: r.get(8)?,
                    live_trials: r.get(9)?,
                    live_err_ratio: r.get(10)?,
                    description: r.get(11)?,
                })
            })
            .map_err(|e| format!("query jepa_hypotheses failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    pub fn update_jepa_hypothesis_probation(
        &self,
        id: i64,
        live_trials: i64,
        live_err_ratio: f64,
        status: &str,
    ) -> Result<(), String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "UPDATE jepa_hypotheses
                 SET live_trials = ?1, live_err_ratio = ?2, status = ?3
                 WHERE id = ?4",
                params![live_trials, live_err_ratio, status, id],
            )
            .map_err(|e| format!("update jepa_hypothesis probation failed: {e}"))?;
        Ok(())
    }

    pub fn insert_jepa_evolution_log(&self, rep: &JepaEvolutionReport) -> Result<(), String> {
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO jepa_evolution_log(
                    ts_iso, generation, promoted, oos_net_bps, incumbent_oos_bps,
                    passive_bh_bps, skill_alpha_bps, p_holm, pairs_improved_pct,
                    latent_mse_before, latent_mse_after, summary_note
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                params![
                    now,
                    rep.generation as i64,
                    if rep.promoted { 1_i64 } else { 0_i64 },
                    rep.oos_net_bps,
                    rep.incumbent_oos_bps,
                    rep.passive_bh_bps,
                    rep.skill_alpha_bps,
                    rep.p_holm,
                    rep.pairs_improved_pct,
                    rep.latent_mse_before,
                    rep.latent_mse_after,
                    rep.summary_note,
                ],
            )
            .map_err(|e| format!("insert jepa_evolution_log failed: {e}"))?;
        Ok(())
    }

    pub fn list_jepa_evolution_log(&self, limit: usize) -> Result<Vec<JepaEvolutionLogRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, generation, promoted, oos_net_bps, incumbent_oos_bps,
                        passive_bh_bps, skill_alpha_bps, p_holm, pairs_improved_pct,
                        latent_mse_before, latent_mse_after, summary_note
                 FROM jepa_evolution_log
                 ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare jepa_evolution_log failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 60) as i64], |r| {
                Ok(JepaEvolutionLogRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    generation: r.get::<_, i64>(2)?.max(0) as u64,
                    promoted: r.get::<_, i64>(3)? != 0,
                    oos_net_bps: r.get(4)?,
                    incumbent_oos_bps: r.get(5)?,
                    passive_bh_bps: r.get(6)?,
                    skill_alpha_bps: r.get(7)?,
                    p_holm: r.get(8)?,
                    pairs_improved_pct: r.get(9)?,
                    latent_mse_before: r.get(10)?,
                    latent_mse_after: r.get(11)?,
                    summary_note: r.get(12)?,
                })
            })
            .map_err(|e| format!("query jepa_evolution_log failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_aras_core_weakness(
        &self,
        regime_label: &str,
        slice_key: &str,
        primary_cause: &str,
        ev_gap_bps: f64,
        p_holm: f64,
        status: &str,
        summary: &str,
    ) -> Result<i64, String> {
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO aras_core_weakness_map(
                    ts_iso, regime_label, slice_key, primary_cause,
                    ev_gap_bps, p_holm, status, summary
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    now,
                    regime_label,
                    slice_key,
                    primary_cause,
                    if ev_gap_bps.is_finite() { ev_gap_bps } else { 0.0 },
                    if p_holm.is_finite() { p_holm.clamp(0.0, 1.0) } else { 1.0 },
                    status,
                    summary,
                ],
            )
            .map_err(|e| format!("insert aras_core_weakness_map failed: {e}"))?;
        Ok(guard.last_insert_rowid())
    }

    pub fn list_aras_core_weaknesses(&self, limit: usize) -> Result<Vec<ArasCoreWeaknessRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, regime_label, slice_key, primary_cause,
                        ev_gap_bps, p_holm, status, summary
                 FROM aras_core_weakness_map
                 ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare aras_core_weakness_map failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], |r| {
                Ok(ArasCoreWeaknessRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    regime_label: r.get(2)?,
                    slice_key: r.get(3)?,
                    primary_cause: r.get(4)?,
                    ev_gap_bps: r.get(5)?,
                    p_holm: r.get(6)?,
                    status: r.get(7)?,
                    summary: r.get(8)?,
                })
            })
            .map_err(|e| format!("query aras_core_weakness_map failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_aras_core_evolution(
        &self,
        generation: u32,
        candidate_name: &str,
        loss_cause: &str,
        promoted: bool,
        probation_active: bool,
        oos_delta_bps_day: f64,
        max_dd_delta_pct: f64,
        p_holm_max: f64,
        journal_entry: &str,
    ) -> Result<i64, String> {
        let now = Utc::now().to_rfc3339();
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        guard
            .execute(
                "INSERT INTO aras_core_evolution_log(
                    ts_iso, generation, candidate_name, loss_cause,
                    promoted, probation_active, oos_delta_bps_day,
                    max_dd_delta_pct, p_holm_max, journal_entry
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    now,
                    generation as i64,
                    candidate_name,
                    loss_cause,
                    if promoted { 1_i64 } else { 0_i64 },
                    if probation_active { 1_i64 } else { 0_i64 },
                    if oos_delta_bps_day.is_finite() { oos_delta_bps_day } else { 0.0 },
                    if max_dd_delta_pct.is_finite() { max_dd_delta_pct } else { 0.0 },
                    if p_holm_max.is_finite() { p_holm_max.clamp(0.0, 1.0) } else { 1.0 },
                    journal_entry,
                ],
            )
            .map_err(|e| format!("insert aras_core_evolution_log failed: {e}"))?;
        Ok(guard.last_insert_rowid())
    }

    pub fn list_aras_core_evolution(&self, limit: usize) -> Result<Vec<ArasCoreEvolutionRow>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, ts_iso, generation, candidate_name, loss_cause,
                        promoted, probation_active, oos_delta_bps_day,
                        max_dd_delta_pct, p_holm_max, journal_entry
                 FROM aras_core_evolution_log
                 ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| format!("prepare aras_core_evolution_log failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], |r| {
                Ok(ArasCoreEvolutionRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    generation: r.get::<_, i64>(2)?.max(0) as u32,
                    candidate_name: r.get(3)?,
                    loss_cause: r.get(4)?,
                    promoted: r.get::<_, i64>(5)? != 0,
                    probation_active: r.get::<_, i64>(6)? != 0,
                    oos_delta_bps_day: r.get(7)?,
                    max_dd_delta_pct: r.get(8)?,
                    p_holm_max: r.get(9)?,
                    journal_entry: r.get(10)?,
                })
            })
            .map_err(|e| format!("query aras_core_evolution_log failed: {e}"))?;
        Ok(rows.flatten().collect())
    }

    pub fn get_chat_provider_config(&self, has_api_key: bool) -> ChatProviderConfig {
        let mode = match self.get_meta("chat_provider_mode", "builtin").as_str() {
            "custom" => "custom".to_string(),
            _ => "builtin".to_string(),
        };
        ChatProviderConfig {
            mode,
            endpoint_url: self.get_meta("chat_provider_endpoint", ""),
            model_name: self.get_meta("chat_provider_model", ""),
            has_api_key,
        }
    }

    pub fn set_chat_provider_config(
        &self,
        mode: &str,
        endpoint_url: &str,
        model_name: &str,
    ) -> Result<(), String> {
        let norm_mode = if mode.eq_ignore_ascii_case("custom") {
            "custom"
        } else {
            "builtin"
        };
        self.set_meta("chat_provider_mode", norm_mode)?;
        self.set_meta("chat_provider_endpoint", endpoint_url.trim())?;
        self.set_meta("chat_provider_model", model_name.trim())?;
        Ok(())
    }

    pub fn export_trades_csv(&self) -> Result<String, String> {
        let stmt = self.compute_statement()?;
        let mut out = String::from("id,timestamp_utc,layer,type,symbol,quantity,amount_aed,fee_aed,pnl_impact_aed,note\n");
        for e in stmt.entries {
            let safe_note = e.note.replace('"', "\"\"");
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},\"{}\"\n",
                e.id,
                e.ts_iso,
                e.layer,
                e.tx_type,
                e.symbol,
                e.qty_fmt,
                e.amount_aed,
                e.fee_aed,
                e.pnl_impact_aed,
                safe_note
            ));
        }
        Ok(out)
    }
}

fn run_migrations(conn: &Connection, current_ver: i32) -> Result<(), String> {
    if current_ver < 1 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS account_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initialized INTEGER NOT NULL DEFAULT 0,
                base_currency TEXT NOT NULL DEFAULT 'AED',
                nisab_standard TEXT NOT NULL DEFAULT 'silver_595g',
                hawl_day INTEGER NOT NULL DEFAULT 1,
                hawl_start_iso TEXT NOT NULL,
                starting_capital_subfils INTEGER NOT NULL DEFAULT 0,
                cash_balance_subfils INTEGER NOT NULL DEFAULT 0,
                purification_owed_subfils INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                qty_sats INTEGER NOT NULL,
                cost_basis_total_subfils INTEGER NOT NULL,
                market_price_subfils INTEGER NOT NULL,
                oco_stop_subfils INTEGER NOT NULL,
                oco_target_subfils INTEGER NOT NULL,
                open_buys_count INTEGER NOT NULL DEFAULT 0,
                halal_status TEXT NOT NULL DEFAULT 'GREEN'
            );
            CREATE TABLE IF NOT EXISTS ledger_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                layer TEXT NOT NULL,
                tx_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                qty_sats INTEGER NOT NULL DEFAULT 0,
                amount_subfils INTEGER NOT NULL DEFAULT 0,
                fee_subfils INTEGER NOT NULL DEFAULT 0,
                pnl_impact_subfils INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                mode TEXT NOT NULL,
                model_used TEXT NOT NULL,
                redacted_secret_count INTEGER NOT NULL DEFAULT 0,
                vault_handles_json TEXT NOT NULL DEFAULT '[]',
                citations_json TEXT NOT NULL DEFAULT '[]',
                memo_bytes_written INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS app_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            PRAGMA user_version = 1;",
        )
        .map_err(|e| format!("migration v0->v1 failed: {e}"))?;
    }
    if current_ver < 2 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS shariah_audit (
                symbol TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                consensus TEXT NOT NULL,
                ifg TEXT NOT NULL,
                cryptohalal TEXT NOT NULL,
                musaffa TEXT NOT NULL,
                aaoifi TEXT NOT NULL,
                rationale TEXT NOT NULL,
                last_checked_iso TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS unwind_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                symbol TEXT NOT NULL,
                open_buys_cancelled INTEGER NOT NULL,
                exited_qty_sats INTEGER NOT NULL,
                cost_basis_subfils INTEGER NOT NULL,
                exit_proceeds_subfils INTEGER NOT NULL,
                net_delta_subfils INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                purification_routed_subfils INTEGER NOT NULL,
                summary TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memo_slots (
                slot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                rule_summary TEXT NOT NULL,
                umolt_iterations INTEGER NOT NULL,
                judge_score_bps INTEGER NOT NULL,
                crc32c_hex TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 1
            );
            PRAGMA user_version = 2;",
        )
        .map_err(|e| format!("migration v1->v2 failed: {e}"))?;
    }
    if current_ver < 3 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS algo_genomes (
                symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                news_regime TEXT NOT NULL,
                algo_family TEXT NOT NULL,
                entry_bps INTEGER NOT NULL,
                stop_loss_bps INTEGER NOT NULL,
                take_profit_bps INTEGER NOT NULL,
                max_alloc_bps INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                oos_net_return_bps INTEGER NOT NULL,
                oos_sharpe_bps INTEGER NOT NULL,
                max_drawdown_bps INTEGER NOT NULL,
                win_rate_bps INTEGER NOT NULL,
                sample_trades INTEGER NOT NULL,
                crc32c_hex TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'CHAMPION',
                updated_iso TEXT NOT NULL,
                PRIMARY KEY (symbol, horizon, news_regime)
            );
            PRAGMA user_version = 3;",
        )
        .map_err(|e| format!("migration v2->v3 failed: {e}"))?;
    }
    if current_ver < 4 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                onboarding_completed INTEGER NOT NULL DEFAULT 0,
                user_name TEXT NOT NULL DEFAULT '',
                display_currency TEXT NOT NULL DEFAULT 'USD',
                theme_mode TEXT NOT NULL DEFAULT 'dark',
                execution_mode TEXT NOT NULL DEFAULT 'testnet',
                bot_paused INTEGER NOT NULL DEFAULT 1,
                max_coin_alloc_pct REAL NOT NULL DEFAULT 15.0,
                daily_loss_stop_pct REAL NOT NULL DEFAULT 2.5,
                max_drawdown_pct REAL NOT NULL DEFAULT 8.0,
                reserve_cash_pct REAL NOT NULL DEFAULT 20.0,
                shariah_strictness TEXT NOT NULL DEFAULT 'strict',
                cycle_coins_json TEXT NOT NULL DEFAULT '[\"BTCUSDT\",\"ETHUSDT\",\"SOLUSDT\",\"ADAUSDT\"]',
                watchlist_coins_json TEXT NOT NULL DEFAULT '[\"LINKUSDT\",\"AVAXUSDT\",\"DOTUSDT\",\"HBARUSDT\"]',
                updated_iso TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                mode TEXT NOT NULL,
                headline TEXT NOT NULL,
                why_acted TEXT NOT NULL,
                what_aras_saw TEXT NOT NULL,
                guard_placed TEXT NOT NULL,
                risk_note TEXT NOT NULL,
                veto_code TEXT NOT NULL,
                latency_us INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS outflow_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ledger_entry_id INTEGER NOT NULL,
                ts_iso TEXT NOT NULL,
                amount_subfils INTEGER NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending'
            );
            CREATE TABLE IF NOT EXISTS harness_layout (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                summary TEXT NOT NULL,
                applied_by TEXT NOT NULL,
                layout_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                equity_usd REAL NOT NULL,
                btc_price_usd REAL NOT NULL,
                net_flow_usd REAL NOT NULL DEFAULT 0.0
            );
            PRAGMA user_version = 4;",
        )
        .map_err(|e| format!("migration v3->v4 failed: {e}"))?;
    }
    if current_ver < 5 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS user_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.8,
                updated_iso TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cmm_states (
                symbol TEXT PRIMARY KEY,
                state_json TEXT NOT NULL,
                step_count INTEGER NOT NULL DEFAULT 0,
                updated_iso TEXT NOT NULL
            );
            PRAGMA user_version = 5;",
        )
        .map_err(|e| format!("migration v4->v5 failed: {e}"))?;
    }
    if current_ver < 6 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                amount_usd REAL NOT NULL DEFAULT 0.0,
                amount_subfils INTEGER NOT NULL DEFAULT 0,
                created_utc TEXT NOT NULL,
                read INTEGER NOT NULL DEFAULT 0,
                resolved INTEGER NOT NULL DEFAULT 0,
                resolution_kind TEXT NOT NULL DEFAULT '',
                resolution_note TEXT NOT NULL DEFAULT '',
                requires_prompt INTEGER NOT NULL DEFAULT 0
            );
            PRAGMA user_version = 6;",
        )
        .map_err(|e| format!("migration v5->v6 failed: {e}"))?;
    }
    if current_ver < 7 {
        EvolutionArchive::init_tables(conn)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS position_meta (
                symbol TEXT PRIMARY KEY,
                anchor_px_usd REAL NOT NULL,
                peak_px_usd REAL NOT NULL,
                stop_loss_bps INTEGER NOT NULL,
                take_profit_bps INTEGER NOT NULL,
                scaled_half INTEGER NOT NULL DEFAULT 0,
                entry_btc_px REAL NOT NULL DEFAULT 0.0,
                algo_family TEXT NOT NULL DEFAULT 'adopted_holding',
                news_regime TEXT NOT NULL DEFAULT 'neutral_range',
                next_move_if_up TEXT NOT NULL DEFAULT '',
                next_move_if_down TEXT NOT NULL DEFAULT '',
                opened_iso TEXT NOT NULL,
                updated_iso TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS symbol_cooldowns (
                symbol TEXT PRIMARY KEY,
                last_exit_iso TEXT NOT NULL,
                cooldown_until_iso TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trade_experience (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                symbol TEXT NOT NULL,
                news_regime TEXT NOT NULL,
                algo_family TEXT NOT NULL,
                trade_net_bps INTEGER NOT NULL,
                btc_beta_bps INTEGER NOT NULL,
                skill_alpha_bps INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                lesson TEXT NOT NULL
            );
            PRAGMA user_version = 7;",
        )
        .map_err(|e| format!("migration v6->v7 failed: {e}"))?;
    }
    if current_ver < 8 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS jepa_states (
                symbol TEXT PRIMARY KEY,
                state_blob BLOB NOT NULL,
                updated_iso TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jepa_efference_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                committed_iso TEXT NOT NULL,
                due_iso TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_hours INTEGER NOT NULL,
                chosen_action TEXT NOT NULL,
                entry_px_usd REAL NOT NULL,
                btc_entry_px_usd REAL NOT NULL,
                obs_json TEXT NOT NULL,
                regime_idx INTEGER NOT NULL,
                regime_label TEXT NOT NULL,
                pred_ret_bps INTEGER NOT NULL,
                pred_dd_bps INTEGER NOT NULL,
                pred_sigma_bps INTEGER NOT NULL,
                branches_json TEXT NOT NULL,
                resolved INTEGER NOT NULL DEFAULT 0,
                resolved_iso TEXT NOT NULL DEFAULT '',
                exit_px_usd REAL NOT NULL DEFAULT 0.0,
                btc_exit_px_usd REAL NOT NULL DEFAULT 0.0,
                realized_net_bps INTEGER NOT NULL DEFAULT 0,
                realized_dd_bps INTEGER NOT NULL DEFAULT 0,
                primary_mistake_factor TEXT NOT NULL DEFAULT '',
                counterfactual_best_action TEXT NOT NULL DEFAULT '',
                counterfactual_gain_bps INTEGER NOT NULL DEFAULT 0,
                plain_lesson TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_jepa_ep_due
                ON jepa_efference_episodes(resolved, due_iso);
            CREATE TABLE IF NOT EXISTS jepa_hypotheses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_iso TEXT NOT NULL,
                factor TEXT NOT NULL,
                regime_idx INTEGER NOT NULL,
                op TEXT NOT NULL,
                threshold REAL NOT NULL,
                action_mask INTEGER NOT NULL,
                oos_gain_bps INTEGER NOT NULL,
                p_holm REAL NOT NULL,
                status TEXT NOT NULL,
                live_trials INTEGER NOT NULL DEFAULT 0,
                live_err_ratio REAL NOT NULL DEFAULT 1.0,
                plain_rule TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jepa_evolution_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                generation INTEGER NOT NULL,
                promoted INTEGER NOT NULL,
                oos_net_bps INTEGER NOT NULL,
                incumbent_oos_bps INTEGER NOT NULL,
                passive_bh_bps INTEGER NOT NULL,
                skill_alpha_bps INTEGER NOT NULL,
                p_holm REAL NOT NULL,
                pairs_improved_pct REAL NOT NULL,
                latent_mse_before REAL NOT NULL,
                latent_mse_after REAL NOT NULL,
                summary_note TEXT NOT NULL
            );
            PRAGMA user_version = 8;",
        )
        .map_err(|e| format!("migration v7->v8 failed: {e}"))?;
    }
    if current_ver < 9 {
        conn.execute_batch(
            "ALTER TABLE jepa_efference_episodes
                ADD COLUMN horizon_sec INTEGER NOT NULL DEFAULT 3600;
            UPDATE jepa_efference_episodes
                SET horizon_sec = CASE WHEN horizon_hours > 0 THEN horizon_hours * 3600 ELSE 3600 END;
            PRAGMA user_version = 9;",
        )
        .map_err(|e| format!("migration v8->v9 failed: {e}"))?;
    }
    if current_ver < 10 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS exchange_raw_balances (
                network TEXT NOT NULL,
                asset TEXT NOT NULL,
                qty_sats INTEGER NOT NULL,
                updated_iso TEXT NOT NULL,
                PRIMARY KEY (network, asset)
            );
            PRAGMA user_version = 10;",
        )
        .map_err(|e| format!("migration v9->v10 failed: {e}"))?;
    }
    if current_ver < 11 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS executed_spot_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                qty REAL NOT NULL,
                qty_fmt TEXT NOT NULL,
                fill_price_usd REAL NOT NULL,
                notional_usd REAL NOT NULL,
                notional_subfils INTEGER NOT NULL,
                fee_usd REAL NOT NULL DEFAULT 0.0,
                realized_pnl_usd REAL,
                realized_pnl_bps INTEGER,
                halal_status TEXT NOT NULL DEFAULT 'GREEN',
                rationale TEXT NOT NULL DEFAULT '',
                order_ref TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_executed_spot_trades_ts
                ON executed_spot_trades(ts_iso DESC, id DESC);
            PRAGMA user_version = 11;",
        )
        .map_err(|e| format!("migration v10->v11 failed: {e}"))?;
    }
    if current_ver < 12 {
        let has_col = |col_name: &str| -> bool {
            conn.prepare("PRAGMA table_info(position_meta)")
                .and_then(|mut s| {
                    let names: Vec<String> = s
                        .query_map([], |r| r.get::<_, String>(1))?
                        .flatten()
                        .collect();
                    Ok(names.iter().any(|n| n == col_name))
                })
                .unwrap_or(false)
        };
        if !has_col("sbta_managed_qty") {
            conn.execute(
                "ALTER TABLE position_meta ADD COLUMN sbta_managed_qty REAL NOT NULL DEFAULT 0.0",
                [],
            )
            .map_err(|e| format!("migration v11->v12 add sbta_managed_qty failed: {e}"))?;
        }
        if !has_col("user_opted_in") {
            conn.execute(
                "ALTER TABLE position_meta ADD COLUMN user_opted_in INTEGER NOT NULL DEFAULT 0",
                [],
            )
            .map_err(|e| format!("migration v11->v12 add user_opted_in failed: {e}"))?;
        }
        conn.execute_batch(
            "UPDATE position_meta
             SET sbta_managed_qty = COALESCE(
                 (SELECT CAST(p.qty_sats AS REAL) / 100000000.0
                  FROM positions p WHERE p.symbol = position_meta.symbol),
                 0.0
             )
             WHERE algo_family != 'adopted_holding' AND sbta_managed_qty <= 0.0;
             PRAGMA user_version = 12;",
        )
        .map_err(|e| format!("migration v11->v12 backfill failed: {e}"))?;
    }
    if current_ver < 13 {
        let has_notif_col = |col_name: &str| -> bool {
            conn.prepare("PRAGMA table_info(notifications)")
                .and_then(|mut s| {
                    let names: Vec<String> = s
                        .query_map([], |r| r.get::<_, String>(1))?
                        .flatten()
                        .collect();
                    Ok(names.iter().any(|n| n == col_name))
                })
                .unwrap_or(false)
        };
        for (col, ddl) in [
            ("dedup_key", "ALTER TABLE notifications ADD COLUMN dedup_key TEXT NOT NULL DEFAULT ''"),
            ("archived", "ALTER TABLE notifications ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"),
            ("resolved_utc", "ALTER TABLE notifications ADD COLUMN resolved_utc TEXT NOT NULL DEFAULT ''"),
            ("updated_utc", "ALTER TABLE notifications ADD COLUMN updated_utc TEXT NOT NULL DEFAULT ''"),
        ] {
            if !has_notif_col(col) {
                conn.execute(ddl, [])
                    .map_err(|e| format!("migration v12->v13 add notifications.{col} failed: {e}"))?;
            }
        }

        // Backfill deterministic dedup_key on existing rows and self-heal legacy duplicates.
        let now_mig = Utc::now().to_rfc3339();
        let existing_rows: Vec<(i64, String, String, String)> = conn
            .prepare("SELECT id, kind, title, message FROM notifications WHERE dedup_key = ''")
            .and_then(|mut st| {
                let list = st
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                    .flatten()
                    .collect();
                Ok(list)
            })
            .unwrap_or_default();
        for (nid, kind, title, msg) in existing_rows {
            let dk = if kind == "public_ip_changed" {
                "public_ip_changed".to_string()
            } else if kind == "shariah_red_review" || kind == "news_shariah_review" {
                match extract_usdt_symbol(&title).or_else(|| extract_usdt_symbol(&msg)) {
                    Some(sym) => format!("{kind}:{sym}"),
                    None => format!("{kind}:{}", title.trim()),
                }
            } else if kind == "update_available" {
                "update_available".to_string()
            } else {
                String::new()
            };
            if !dk.is_empty() {
                let _ = conn.execute(
                    "UPDATE notifications SET dedup_key = ?1, updated_utc = CASE WHEN updated_utc = '' THEN created_utc ELSE updated_utc END WHERE id = ?2",
                    params![dk, nid],
                );
            }
        }

        // Supersede older duplicate rows sharing the same dedup_key, keeping ONLY MAX(id) active.
        let _ = conn.execute(
            "UPDATE notifications
             SET read = 1, resolved = 1, archived = 1, requires_prompt = 0,
                 resolution_kind = CASE WHEN resolution_kind = '' THEN 'superseded' ELSE resolution_kind END,
                 resolved_utc = CASE WHEN resolved_utc = '' THEN ?1 ELSE resolved_utc END,
                 updated_utc = ?1
             WHERE dedup_key != ''
               AND id NOT IN (
                   SELECT MAX(id) FROM notifications WHERE dedup_key != '' GROUP BY dedup_key
               )",
            params![now_mig],
        );

        // Move already-resolved historical rows out of the active inbox into History.
        let _ = conn.execute(
            "UPDATE notifications
             SET archived = 1,
                 resolved_utc = CASE WHEN resolved_utc = '' THEN created_utc ELSE resolved_utc END,
                 updated_utc = CASE WHEN updated_utc = '' THEN created_utc ELSE updated_utc END
             WHERE resolved = 1 AND archived = 0",
            [],
        );

        // Reconcile v11->v12 sbta_managed_qty accurately from net executed_spot_trades (never over-claiming pre-existing wallet balances).
        let _ = conn.execute_batch(
            "UPDATE position_meta
             SET sbta_managed_qty = MIN(
                 COALESCE((SELECT CAST(p.qty_sats AS REAL) / 100000000.0 FROM positions p WHERE p.symbol = position_meta.symbol), 0.0),
                 MAX(0.0, COALESCE((
                     SELECT SUM(CASE WHEN upper(side) = 'BUY' THEN qty ELSE -qty END)
                     FROM executed_spot_trades t WHERE upper(t.symbol) = upper(position_meta.symbol)
                 ), 0.0))
             )
             WHERE algo_family != 'adopted_holding';
             CREATE INDEX IF NOT EXISTS idx_notifications_dedup ON notifications(dedup_key, archived, resolved);
             PRAGMA user_version = 13;",
        )
        .map_err(|e| format!("migration v12->v13 finalize failed: {e}"))?;
    }
    if current_ver < 14 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS aras_core_weakness_map (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                regime_label TEXT NOT NULL,
                slice_key TEXT NOT NULL,
                primary_cause TEXT NOT NULL,
                ev_gap_bps REAL NOT NULL,
                p_holm REAL NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_aras_core_weakness_ts
                ON aras_core_weakness_map(ts_iso DESC, id DESC);
            CREATE TABLE IF NOT EXISTS aras_core_evolution_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                generation INTEGER NOT NULL,
                candidate_name TEXT NOT NULL,
                loss_cause TEXT NOT NULL,
                promoted INTEGER NOT NULL,
                probation_active INTEGER NOT NULL,
                oos_delta_bps_day REAL NOT NULL,
                max_dd_delta_pct REAL NOT NULL,
                p_holm_max REAL NOT NULL,
                journal_entry TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_aras_core_evo_ts
                ON aras_core_evolution_log(ts_iso DESC, id DESC);
            PRAGMA user_version = 14;",
        )
        .map_err(|e| format!("migration v13->v14 failed: {e}"))?;
    }
    if current_ver < 15 {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS life_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                cycle_id TEXT NOT NULL DEFAULT '',
                kind TEXT NOT NULL,
                symbol TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL DEFAULT '',
                model_version TEXT NOT NULL DEFAULT '',
                parent_id INTEGER,
                due_iso TEXT NOT NULL DEFAULT '',
                price_usd REAL NOT NULL DEFAULT 0.0,
                payload_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_life_log_ts
                ON life_log(ts_iso DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_life_log_symbol_ts
                ON life_log(symbol, ts_iso DESC);
            CREATE INDEX IF NOT EXISTS idx_life_log_kind_due
                ON life_log(kind, due_iso);
            CREATE INDEX IF NOT EXISTS idx_life_log_parent
                ON life_log(parent_id);
            PRAGMA user_version = 15;",
        )
        .map_err(|e| format!("migration v14->v15 failed: {e}"))?;
    }
    if current_ver < 16 {
        let table_has_col = |table: &str, col_name: &str| -> bool {
            conn.prepare(&format!("PRAGMA table_info({table})"))
                .and_then(|mut s| {
                    let names: Vec<String> = s
                        .query_map([], |r| r.get::<_, String>(1))?
                        .flatten()
                        .collect();
                    Ok(names.iter().any(|n| n == col_name))
                })
                .unwrap_or(false)
        };
        if !table_has_col("position_meta", "sleeve") {
            conn.execute(
                "ALTER TABLE position_meta ADD COLUMN sleeve TEXT NOT NULL DEFAULT ''",
                [],
            )
            .map_err(|e| format!("migration v15->v16 add position_meta.sleeve failed: {e}"))?;
        }
        if !table_has_col("trade_experience", "sleeve") {
            conn.execute(
                "ALTER TABLE trade_experience ADD COLUMN sleeve TEXT NOT NULL DEFAULT ''",
                [],
            )
            .map_err(|e| {
                format!("migration v15->v16 add trade_experience.sleeve failed: {e}")
            })?;
        }
        if !table_has_col("trade_experience", "tag") {
            conn.execute(
                "ALTER TABLE trade_experience ADD COLUMN tag TEXT NOT NULL DEFAULT ''",
                [],
            )
            .map_err(|e| format!("migration v15->v16 add trade_experience.tag failed: {e}"))?;
        }
        conn.execute_batch("PRAGMA user_version = 16;")
            .map_err(|e| format!("migration v15->v16 finalize failed: {e}"))?;
    }
    Ok(())
}

/// One-time continuity backfill: when `life_log` is empty but legacy `decisions` exist,
/// import every recorded decision as an append-only `legacy_decision` event so the
/// unified life memory begins from the first recorded action.
impl LedgerDb {
    fn backfill_life_log_from_decisions_if_empty(&self) -> Result<(), String> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| "ledger mutex poisoned".to_string())?;
        let life_count: i64 = guard
            .query_row("SELECT COUNT(1) FROM life_log", [], |r| r.get(0))
            .map_err(|e| format!("count life_log failed: {e}"))?;
        if life_count > 0 {
            return Ok(());
        }
        let rows: Vec<DecisionRow> = {
            let mut stmt = guard
                .prepare(
                    "SELECT id, ts_iso, symbol, action, mode, headline, why_acted,
                            what_aras_saw, guard_placed, risk_note, veto_code, latency_us
                     FROM decisions ORDER BY id ASC",
                )
                .map_err(|e| format!("prepare legacy decisions for life_log failed: {e}"))?;
            let mapped = stmt
                .query_map([], |r| {
                    Ok(DecisionRow {
                        id: r.get(0)?,
                        ts_iso: r.get(1)?,
                        symbol: r.get(2)?,
                        action: r.get(3)?,
                        mode: r.get(4)?,
                        headline: r.get(5)?,
                        why_acted: r.get(6)?,
                        what_aras_saw: r.get(7)?,
                        guard_placed: r.get(8)?,
                        risk_note: r.get(9)?,
                        veto_code: r.get(10)?,
                        latency_us: r.get(11)?,
                    })
                })
                .map_err(|e| format!("query legacy decisions for life_log failed: {e}"))?;
            mapped
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("collect legacy decisions for life_log failed: {e}"))?
        };
        if rows.is_empty() {
            return Ok(());
        }
        let tx = guard
            .transaction()
            .map_err(|e| format!("start life_log backfill tx failed: {e}"))?;
        for row in rows {
            let payload = serde_json::json!({
                "source": "decisions",
                "decision_id": row.id,
                "mode": row.mode,
                "headline": row.headline,
                "why_acted": row.why_acted,
                "what_aras_saw": row.what_aras_saw,
                "guard_placed": row.guard_placed,
                "risk_note": row.risk_note,
                "veto_code": row.veto_code,
                "latency_us": row.latency_us,
            })
            .to_string();
            let sym = if row.symbol.trim().is_empty() {
                String::new()
            } else {
                normalize_symbol(&row.symbol)
            };
            tx.execute(
                "INSERT INTO life_log(
                    ts_iso, cycle_id, kind, symbol, action, model_version,
                    parent_id, due_iso, price_usd, payload_json
                 ) VALUES (?1, '', 'legacy_decision', ?2, ?3, 'legacy_decisions_v1',
                           NULL, '', 0.0, ?4)",
                params![row.ts_iso, sym, row.action, payload],
            )
            .map_err(|e| format!("backfill life_log failed: {e}"))?;
        }
        tx.commit()
            .map_err(|e| format!("commit life_log backfill failed: {e}"))
    }
}

/// Extracts the first `*USDT` symbol token (e.g. `SPYBUSDT`, `BTCUSDT`) from free text.
pub fn extract_usdt_symbol(text: &str) -> Option<String> {
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.len() >= 6 && raw.len() <= 16 && raw.ends_with("USDT") && raw.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) {
            return Some(raw.to_string());
        }
    }
    None
}

/// Semver comparison returning true when `a >= b` (handles optional leading `v`).
pub fn compare_semver_ge(a: &str, b: &str) -> bool {
    let parse = |s: &str| -> (u32, u32, u32) {
        let mut parts = s.trim().trim_start_matches(['v', 'V']).split('.');
        let maj = parts.next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
        let min = parts.next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
        let pat = parts
            .next()
            .and_then(|x| x.split(['-', '+']).next())
            .and_then(|x| x.parse::<u32>().ok())
            .unwrap_or(0);
        (maj, min, pat)
    };
    parse(a) >= parse(b)
}

/// P1-6: Checkpoints WAL (`TRUNCATE`), rotates any previous `.bak` -> `.bak.prev`, then copies `db_path` -> `bak_path`.
fn rotate_and_copy_backup(conn: &Connection, db_path: &Path, bak_path: &Path) -> Result<(), String> {
    let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    if bak_path.exists() {
        let mut prev_os = bak_path.as_os_str().to_os_string();
        prev_os.push(".prev");
        let prev_path = PathBuf::from(prev_os);
        if fs::rename(bak_path, &prev_path).is_err() {
            let _ = fs::copy(bak_path, &prev_path);
        }
    }
    fs::copy(db_path, bak_path)
        .map_err(|e| format!("failed creating SQLite backup {}: {e}", bak_path.display()))?;
    Ok(())
}

/// P0-4: Dynamically derives live lunar Hawl day (`1..=354`) from `hawl_start_iso`.
pub fn derive_live_hawl_day(hawl_start_iso: &str, fallback_day: u32) -> u32 {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(hawl_start_iso) {
        let days_elapsed = (Utc::now() - dt.with_timezone(&Utc)).num_days().max(0);
        ((days_elapsed % (HAWL_LUNAR_DAYS as i64)) + 1) as u32
    } else {
        fallback_day.clamp(1, HAWL_LUNAR_DAYS)
    }
}

fn extract_order_ref_and_rationale(note: &str) -> (String, String) {
    let trimmed = note.trim();
    if let Some(idx) = trimmed.rfind("(Order #") {
        let before = trimmed[..idx].trim();
        let after = &trimmed[idx + 1..];
        let order_ref = after
            .find(')')
            .map(|end| after[..end].trim().to_string())
            .unwrap_or_else(|| after.trim().to_string());
        return (before.to_string(), order_ref);
    }
    if let Some(idx) = trimmed.rfind("Order #") {
        let rest = &trimmed[idx..];
        let token_len = rest
            .char_indices()
            .skip(7)
            .find(|(_, c)| !c.is_ascii_alphanumeric() && *c != '_' && *c != '-')
            .map(|(i, _)| i)
            .unwrap_or(rest.len());
        let order_ref = rest[..token_len].trim().to_string();
        let before = trimmed[..idx]
            .trim()
            .trim_end_matches("Executed live Spot unwind")
            .trim()
            .to_string();
        return (before, order_ref);
    }
    (trimmed.to_string(), String::new())
}

fn classify_sell_action_kind(
    tx_type: &str,
    decision_action: Option<&str>,
    note: &str,
    partial_remaining: bool,
) -> &'static str {
    let tx_low = tx_type.to_ascii_lowercase();
    if tx_low == "compliance_unwind" || tx_low == "shariah_unwind" {
        return "SHARIAH_UNWIND";
    }
    if let Some(act) = decision_action {
        let a = act.to_ascii_uppercase();
        if a == "UNWOUND" || a == "SHARIAH_UNWIND" {
            return "SHARIAH_UNWIND";
        }
        if a == "SPOT_TRIM" {
            return "SPOT_TRIM";
        }
        if a == "SPOT_EXIT" {
            return "SPOT_EXIT";
        }
    }
    let low = note.to_ascii_lowercase();
    if partial_remaining || low.contains("trim") || low.contains("scaled out") {
        return "SPOT_TRIM";
    }
    if low.contains("stop-loss")
        || low.contains("protective exit")
        || low.contains("take-profit")
        || low.contains("evolved exit")
    {
        return "SPOT_EXIT";
    }
    "SPOT_SELL"
}

fn parse_leading_f64(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut seen_digit = false;
    let mut seen_dot = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            seen_digit = true;
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        return None;
    }
    s[start..i].parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_dollar_after(text: &str, marker: &str) -> Option<f64> {
    let idx = text.find(marker)?;
    parse_leading_f64(&text[idx + marker.len()..])
}

fn parse_filled_qty(text: &str) -> Option<f64> {
    for marker in ["Filled ", "Sold ", "Bought "] {
        if let Some(idx) = text.find(marker) {
            if let Some(v) = parse_leading_f64(&text[idx + marker.len()..]) {
                return Some(v);
            }
        }
    }
    None
}

fn parse_signed_bps(text: &str) -> Option<i64> {
    for marker in ["net ", "Net "] {
        if let Some(idx) = text.find(marker) {
            let tail = &text[idx + marker.len()..];
            if let Some(v) = parse_leading_f64(tail) {
                return Some(v.round() as i64);
            }
        }
    }
    None
}

fn read_config_locked(conn: &Connection) -> Result<AccountConfigRow, String> {
    conn.query_row(
        "SELECT initialized, base_currency, nisab_standard, hawl_day, hawl_start_iso,
                starting_capital_subfils, cash_balance_subfils, purification_owed_subfils
         FROM account_config WHERE id = 1",
        [],
        |r| {
            let init_i: i64 = r.get(0)?;
            let hawl_i: i64 = r.get(3)?;
            let hawl_start_iso: String = r.get(4)?;
            let stored_day = hawl_i.clamp(1, HAWL_LUNAR_DAYS as i64) as u32;
            let live_hawl_day = derive_live_hawl_day(&hawl_start_iso, stored_day);
            Ok(AccountConfigRow {
                initialized: init_i != 0,
                base_currency: r.get(1)?,
                nisab_standard: r.get(2)?,
                hawl_day: live_hawl_day,
                hawl_start_iso,
                starting_capital_subfils: r.get(5)?,
                cash_balance_subfils: r.get(6)?,
                purification_owed_subfils: r.get(7)?,
            })
        },
    )
    .map_err(|e| format!("failed reading account_config: {e}"))
}

fn read_positions_locked(conn: &Connection) -> Result<Vec<PositionView>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT symbol, qty_sats, cost_basis_total_subfils, market_price_subfils,
                    oco_stop_subfils, oco_target_subfils, open_buys_count, halal_status
             FROM positions ORDER BY symbol ASC",
        )
        .map_err(|e| format!("prepare positions failed: {e}"))?;
    let mut rows = stmt
        .query_map([], |r| {
            let symbol: String = r.get(0)?;
            let qty_sats: i64 = r.get(1)?;
            let cost_total: i64 = r.get(2)?;
            let mkt_price: i64 = r.get(3)?;
            let oco_stop: i64 = r.get(4)?;
            let oco_target: i64 = r.get(5)?;
            let open_buys: i64 = r.get(6)?;
            let halal: String = r.get(7)?;
            let avg_basis = div_value_by_qty_subfils(cost_total, qty_sats);
            let value = mul_qty_price_subfils(qty_sats, mkt_price);
            let pnl = value.saturating_sub(cost_total);
            Ok(PositionView {
                symbol,
                qty_sats,
                qty_fmt: format_sats(qty_sats),
                avg_basis_subfils: avg_basis,
                avg_basis_aed: format_subfils(avg_basis),
                market_price_subfils: mkt_price,
                market_price_aed: format_subfils(mkt_price),
                value_subfils: value,
                value_aed: format_subfils(value),
                pnl_subfils: pnl,
                pnl_aed: format_subfils(pnl),
                oco_stop_subfils: oco_stop,
                oco_stop_aed: format_subfils(oco_stop),
                oco_target_subfils: oco_target,
                oco_target_aed: format_subfils(oco_target),
                open_buys_count: open_buys,
                halal_status: halal,
            })
        })
        .map_err(|e| format!("query positions failed: {e}"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("collect positions failed: {e}"))?;
    rows.sort_by(|a, b| b.value_subfils.cmp(&a.value_subfils).then_with(|| a.symbol.cmp(&b.symbol)));
    Ok(rows)
}

fn read_entries_locked(conn: &Connection) -> Result<Vec<LedgerEntryView>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id, ts_iso, layer, tx_type, symbol, qty_sats, amount_subfils, fee_subfils, pnl_impact_subfils, note
             FROM ledger_entries ORDER BY id DESC LIMIT 200",
        )
        .map_err(|e| format!("prepare ledger_entries failed: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            let qty: i64 = r.get(5)?;
            let amt: i64 = r.get(6)?;
            let fee: i64 = r.get(7)?;
            let pnl: i64 = r.get(8)?;
            Ok(LedgerEntryView {
                id: r.get(0)?,
                ts_iso: r.get(1)?,
                layer: r.get(2)?,
                tx_type: r.get(3)?,
                symbol: r.get(4)?,
                qty_sats: qty,
                qty_fmt: format_sats(qty),
                amount_subfils: amt,
                amount_aed: format_subfils(amt),
                fee_subfils: fee,
                fee_aed: format_subfils(fee),
                pnl_impact_subfils: pnl,
                pnl_impact_aed: format_subfils(pnl),
                note: r.get(9)?,
            })
        })
        .map_err(|e| format!("query ledger_entries failed: {e}"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("collect ledger_entries failed: {e}"))?;
    Ok(rows)
}

fn sum_all_ledger_totals_locked(conn: &Connection) -> Result<LedgerFlowTotals, String> {
    let mut stmt = conn
        .prepare(
            "SELECT tx_type, layer, COALESCE(SUM(amount_subfils), 0), COALESCE(SUM(pnl_impact_subfils), 0)
             FROM ledger_entries
             GROUP BY tx_type, layer",
        )
        .map_err(|e| format!("prepare ledger_entries sum failed: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })
        .map_err(|e| format!("query ledger_entries sum failed: {e}"))?;

    let mut out = LedgerFlowTotals::default();
    for row in rows.flatten() {
        let (tx_type, layer, sum_amt, sum_pnl) = row;
        match tx_type.as_str() {
            "deposit" => out.net_deposits = out.net_deposits.saturating_add(sum_amt),
            "card_spend" | "cash_withdrawal" | "external_transfer" => {
                out.card_outflows = out.card_outflows.saturating_add(sum_amt)
            }
            "dust_sweep" => out.dust_sweeps = out.dust_sweeps.saturating_add(sum_amt),
            _ => {}
        }
        if layer == "trading" {
            out.realized_trading_pnl = out.realized_trading_pnl.saturating_add(sum_pnl);
        }
    }
    Ok(out)
}

fn downsample_equity_snapshots(
    all: &[EquitySnapshotRow],
    max_points: usize,
) -> Vec<EquitySnapshotRow> {
    let n = all.len();
    if n <= max_points || max_points < 4 {
        return all.to_vec();
    }
    let mut keep = std::collections::BTreeSet::new();
    keep.insert(0usize);
    keep.insert(n - 1);
    let mut max_idx = 0usize;
    let mut min_idx = 0usize;
    for (i, s) in all.iter().enumerate() {
        if s.equity_usd > all[max_idx].equity_usd {
            max_idx = i;
        }
        if s.equity_usd < all[min_idx].equity_usd {
            min_idx = i;
        }
    }
    keep.insert(max_idx);
    keep.insert(min_idx);
    let step = (n - 1) as f64 / (max_points.saturating_sub(4).max(2) as f64);
    let mut pos = 0.0_f64;
    while (pos.round() as usize) < n {
        keep.insert(pos.round() as usize);
        pos += step;
    }
    keep.into_iter().map(|i| all[i].clone()).collect()
}

fn resolve_amount_subfils(req: &LedgerEntryRequest) -> Result<i64, String> {
    match (req.amount_subfils, req.amount_aed.as_deref()) {
        (Some(v), _) => Ok(v),
        (None, Some(s)) if !s.trim().is_empty() => parse_aed_to_subfils(s),
        _ => Err("amount_aed or amount_subfils is required".to_string()),
    }
}

fn resolve_spot_qty_and_amount(
    req: &LedgerEntryRequest,
    price_unit_subfils: i64,
) -> Result<(i64, i64), String> {
    let explicit_qty = match (req.qty_sats, req.qty_fmt.as_deref()) {
        (Some(q), _) if q > 0 => Some(q),
        (None, Some(s)) if !s.trim().is_empty() => {
            let parsed = parse_qty_to_sats(s)?;
            if parsed > 0 { Some(parsed) } else { None }
        }
        _ => None,
    };
    let explicit_amt = match (req.amount_subfils, req.amount_aed.as_deref()) {
        (Some(a), _) if a > 0 => Some(a),
        (None, Some(s)) if !s.trim().is_empty() => {
            let parsed = parse_aed_to_subfils(s)?;
            if parsed > 0 { Some(parsed) } else { None }
        }
        _ => None,
    };

    match (explicit_qty, explicit_amt) {
        (Some(q), Some(a)) => Ok((q, a)),
        (Some(q), None) => Ok((q, mul_qty_price_subfils(q, price_unit_subfils))),
        (None, Some(a)) => {
            if price_unit_subfils <= 0 {
                return Err("price must be > 0 to derive quantity".to_string());
            }
            let q = ((a as i128 * SATS_PER_UNIT as i128) / price_unit_subfils as i128) as i64;
            Ok((q, a))
        }
        (None, None) => Err("provide qty_fmt/qty_sats or amount_aed/amount_subfils".to_string()),
    }
}

pub fn default_market_price_subfils(symbol: &str) -> i64 {
    match normalize_symbol(symbol).as_str() {
        "BTCUSDT" => 3_333_333_333, // 333,333.3333 AED
        "ETHUSDT" => 100_000_000,   // 10,000.0000 AED
        "SOLUSDT" => 6_500_000,     // 650.0000 AED
        "ADAUSDT" => 25_000,        // 2.5000 AED
        "LINKUSDT" => 550_000,      // 55.0000 AED
        _ => 1_000_000,             // 100.0000 AED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_layer_reconciler_holds_exact_zero_discrepancy() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_ledger_test_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        assert_eq!(db.schema_version()?, TARGET_SCHEMA_VERSION);

        // Fresh DB starts cleanly at 0.0000 with no fake demo balances
        let fresh = db.compute_statement()?;
        assert_eq!(fresh.reconciliation.discrepancy_subfils, 0);
        assert_eq!(fresh.reconciliation.actual_total_equity_subfils, 0);

        // Explicitly initialize a test account via onboarding/takeover
        db.apply_takeover(&TakeoverRequest {
            base_currency: "AED".to_string(),
            cash_balance_aed: Some("10000.0000".to_string()),
            cash_balance_subfils: None,
            nisab_standard: "silver_595g".to_string(),
            hawl_day: 1,
            positions: vec![TakeoverPositionInput {
                symbol: "ETHUSDT".to_string(),
                qty_fmt: Some("1.25000000".to_string()),
                qty_sats: None,
                avg_basis_aed: Some("9800.0000".to_string()),
                avg_basis_subfils: None,
                oco_stop_aed: Some("8900.0000".to_string()),
                oco_stop_subfils: None,
                oco_target_aed: Some("11500.0000".to_string()),
                oco_target_subfils: None,
            }],
        })?;

        let before = db.compute_statement()?;
        assert_eq!(before.reconciliation.discrepancy_subfils, 0);
        assert_eq!(before.reconciliation.discrepancy_aed, "0.0000");
        let pnl_before = before.reconciliation.trading_pnl_subfils;

        // Record Binance Card spend of AED 142.35
        let card_req = LedgerEntryRequest {
            tx_type: "card_spend".to_string(),
            symbol: None,
            qty_fmt: None,
            qty_sats: None,
            amount_aed: Some("142.35".to_string()),
            amount_subfils: None,
            price_aed: None,
            price_subfils: None,
            fee_aed: None,
            fee_subfils: None,
            note: Some("Binance Card lunch".to_string()),
            leverage: None,
            is_short: None,
            uses_riba: None,
            price_drop_24h_pct: None,
        };
        db.record_entry(&card_req).map_err(|(_, m, _)| m)?;

        let after_card = db.compute_statement()?;
        assert_eq!(after_card.reconciliation.discrepancy_subfils, 0);
        assert_eq!(after_card.reconciliation.card_personal_outflows_aed, "142.3500");
        assert_eq!(
            after_card.reconciliation.trading_pnl_subfils, pnl_before,
            "Card spend must NEVER affect Trading P&L"
        );

        // Record spot buy of BTCUSDT
        let buy_req = LedgerEntryRequest {
            tx_type: "spot_buy".to_string(),
            symbol: Some("BTCUSDT".to_string()),
            qty_fmt: Some("0.01000000".to_string()),
            qty_sats: None,
            amount_aed: None,
            amount_subfils: None,
            price_aed: Some("333333.3333".to_string()),
            price_subfils: None,
            fee_aed: Some("3.3333".to_string()),
            fee_subfils: None,
            note: Some("Spot fill".to_string()),
            leverage: Some(1.0),
            is_short: Some(false),
            uses_riba: Some(false),
            price_drop_24h_pct: Some(0.0),
        };
        db.record_entry(&buy_req).map_err(|(_, m, _)| m)?;
        let after_buy = db.compute_statement()?;
        assert_eq!(after_buy.reconciliation.discrepancy_subfils, 0);

        // Compliance flip with impure gain -> 100% routed to purification_owed_subfils, 0 discrepancy
        let flip = db.execute_compliance_flip(&ComplianceFlipRequest {
            symbol: "ETHUSDT".to_string(),
            simulated_exit_price_aed: None,
            simulated_exit_price_subfils: None,
            mode: Some("impure_gain".to_string()),
        })?;
        assert_eq!(flip.outcome, "impure_gain_purified");
        assert!(flip.purification_routed_subfils > 0);
        let after_flip = db.compute_statement()?;
        assert_eq!(after_flip.reconciliation.discrepancy_subfils, 0);
        assert_eq!(
            after_flip.reconciliation.purification_owed_subfils,
            flip.purification_routed_subfils
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn sync_live_binance_preserves_cost_basis_and_strips_faucet_inflows_from_twr() -> Result<(), String> {
        use crate::binance::{BinanceAccountSnapshot, BinanceBalanceRow, LiveTickerRow};

        let dir = std::env::temp_dir().join(format!("sbta_sync_flow_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        let mk_snap = |bals: Vec<(&str, &str)>| BinanceAccountSnapshot {
            ok: true,
            network: "binance_testnet".to_string(),
            base_url: "https://testnet.binance.vision".to_string(),
            can_trade: true,
            account_type: "SPOT".to_string(),
            is_spot_account: true,
            spot_only: true,
            withdrawals_disabled: true,
            test_order_verified: true,
            server_time_ms: 1_764_690_000_000,
            balances: bals
                .into_iter()
                .map(|(a, f)| BinanceBalanceRow {
                    asset: a.to_string(),
                    free: f.to_string(),
                    locked: "0.0".to_string(),
                })
                .collect(),
            note: "test".to_string(),
        };
        let mk_tick = |sym: &str, px: f64| LiveTickerRow {
            symbol: sym.to_string(),
            price: px,
            change_24h_pct: 0.0,
        };

        // Sync 1: 1 BTC @ $60,000 + $10,000 USDT = $70,000 baseline
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "10000.0")]),
            &[mk_tick("BTCUSDT", 60_000.0)],
            3.6725,
        )?;
        let st1 = db.compute_statement()?;
        assert_eq!(st1.reconciliation.trading_pnl_subfils, 0);

        // Sync 2: BTC rises to $63,000 (no qty change) -> +$3,000 real P&L & +4.29% TWR
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "10000.0")]),
            &[mk_tick("BTCUSDT", 63_000.0)],
            3.6725,
        )?;
        let st2 = db.compute_statement()?;
        let pos2 = db.list_positions()?;
        assert_eq!(pos2.len(), 1);
        assert!(pos2[0].pnl_subfils > 0, "BTC P&L must be positive after price rise");
        assert!(st2.reconciliation.trading_pnl_subfils > 0);
        assert_eq!(st2.reconciliation.discrepancy_subfils, 0);
        let perf2 = db.compute_performance()?;
        assert!((perf2.twr_pct - 4.2857).abs() < 0.05, "got twr={}", perf2.twr_pct);

        // Sync 3 (2-sync confirmation): External faucet drops +$50,000 MOCKUSDT while BTC stays $63,000 -> TWR MUST NOT SPIKE!
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "10000.0"), ("MOCK", "50000.0")]),
            &[mk_tick("BTCUSDT", 63_000.0), mk_tick("MOCKUSDT", 1.0)],
            3.6725,
        )?;
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "10000.0"), ("MOCK", "50000.0")]),
            &[mk_tick("BTCUSDT", 63_000.0), mk_tick("MOCKUSDT", 1.0)],
            3.6725,
        )?;
        let perf3 = db.compute_performance()?;
        assert!(
            (perf3.twr_pct - perf2.twr_pct).abs() < 0.05,
            "external faucet drop must NOT fabricate profit: before={} after={}",
            perf2.twr_pct,
            perf3.twr_pct
        );
        let st3 = db.compute_statement()?;
        assert_eq!(st3.reconciliation.discrepancy_subfils, 0);

        // Sync 4 (2-sync confirmation): Unexplained $250 cash spend outside SBTA -> isolates in suspense, creates notification,
        // keeps Trading P&L untouched and discrepancy == 0.0000; resolving as personal_card_spend clears suspense cleanly!
        let pnl_before_spend = st3.reconciliation.trading_pnl_subfils;
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "9750.0"), ("MOCK", "50000.0")]),
            &[mk_tick("BTCUSDT", 63_000.0), mk_tick("MOCKUSDT", 1.0)],
            3.6725,
        )?;
        db.sync_live_binance_balances(
            &mk_snap(vec![("BTC", "1.0"), ("USDT", "9750.0"), ("MOCK", "50000.0")]),
            &[mk_tick("BTCUSDT", 63_000.0), mk_tick("MOCKUSDT", 1.0)],
            3.6725,
        )?;
        let st4 = db.compute_statement()?;
        assert_eq!(st4.reconciliation.discrepancy_subfils, 0);
        assert_eq!(st4.reconciliation.trading_pnl_subfils, pnl_before_spend);
        let (pend_out, pend_in) = db.get_pending_unclassified_usd(3.6725);
        assert!((pend_out - 250.0).abs() < 0.05, "pend_out={pend_out}");
        assert!(pend_in > 49_000.0, "pend_in={pend_in}");

        let notifs = db.list_notifications(10)?;
        let out_notif = notifs
            .iter()
            .find(|n| n.kind == "balance_mismatch_outflow" && !n.resolved)
            .expect("expected outflow mismatch notification");
        assert!(out_notif.requires_prompt);
        let resolved = db.resolve_notification(
            out_notif.id,
            "personal_card_spend",
            None,
            Some("Groceries on Binance Card"),
            3.6725,
        )?;
        assert!(resolved.resolved);
        assert!(!resolved.requires_prompt);
        let (pend_out_after, _) = db.get_pending_unclassified_usd(3.6725);
        assert!(pend_out_after < 0.01, "suspense should be cleared, got {pend_out_after}");
        let st5 = db.compute_statement()?;
        assert_eq!(st5.reconciliation.discrepancy_subfils, 0);
        assert_eq!(st5.reconciliation.trading_pnl_subfils, pnl_before_spend);
        assert!(st5.reconciliation.card_personal_outflows_subfils > 0);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn quantity_exact_sync_blocks_false_fx_missing_ticker_dust_and_single_tick_glitch_alerts() -> Result<(), String> {
        use crate::binance::{BinanceAccountSnapshot, BinanceBalanceRow, LiveTickerRow};

        let dir = std::env::temp_dir().join(format!("sbta_no_false_gap_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        let mk_snap = |bals: Vec<(&str, &str)>| BinanceAccountSnapshot {
            ok: true,
            network: "binance_testnet".to_string(),
            base_url: "https://testnet.binance.vision".to_string(),
            can_trade: true,
            account_type: "SPOT".to_string(),
            is_spot_account: true,
            spot_only: true,
            withdrawals_disabled: true,
            test_order_verified: true,
            server_time_ms: 1_764_690_000_000,
            balances: bals
                .into_iter()
                .map(|(a, f)| BinanceBalanceRow {
                    asset: a.to_string(),
                    free: f.to_string(),
                    locked: "0.0".to_string(),
                })
                .collect(),
            note: "test".to_string(),
        };
        let mk_tick = |sym: &str, px: f64| LiveTickerRow {
            symbol: sym.to_string(),
            price: px,
            change_24h_pct: 0.0,
        };

        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "303077.90"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("LINKUSDT", 0.8765), mk_tick("SMALLUSDT", 0.052)],
            3.6725,
        )?;

        // FX rate ticks must produce zero gap alerts
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "303077.90"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("LINKUSDT", 0.8765), mk_tick("SMALLUSDT", 0.052)],
            3.6733,
        )?;
        assert!(db.list_notifications(10)?.is_empty(), "FX drift must NEVER trigger gap alert");

        // Missing ticker + dust dip must preserve positions & trigger zero alerts
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "303077.90"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("SMALLUSDT", 0.046)],
            3.6725,
        )?;
        assert_eq!(db.list_positions()?.len(), 2, "Missing ticker & dust dip must keep both held non-cash positions");
        assert!(db.list_notifications(10)?.is_empty(), "Missing ticker/dust must NEVER trigger gap alert");

        // 1-tick transient drop that self-recovers next tick must produce zero alerts
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "302990.25"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("LINKUSDT", 0.8765), mk_tick("SMALLUSDT", 0.052)],
            3.6725,
        )?;
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "303077.90"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("LINKUSDT", 0.8765), mk_tick("SMALLUSDT", 0.052)],
            3.6725,
        )?;
        assert!(db.list_notifications(10)?.is_empty(), "1-tick transient drop must self-cancel");
        let (po, pi) = db.get_pending_unclassified_usd(3.6725);
        assert_eq!(po, 0.0);
        assert_eq!(pi, 0.0);

        // Internal Spot buy fill (cash -$1000, BTC +$996) must not trigger external gap notification,
        // and any unrecorded -$4 fee/slippage drift must be surfaced honestly instead of mutating starting_capital.
        let start_cap_before_fill = db.compute_statement()?.reconciliation.starting_capital_subfils;
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "302077.90"), ("BTC", "0.0166"), ("LINK", "100.0"), ("SMALL", "10.0")]),
            &[mk_tick("BTCUSDT", 60_000.0), mk_tick("LINKUSDT", 0.8765), mk_tick("SMALLUSDT", 0.052)],
            3.6725,
        )?;
        assert!(db.list_notifications(10)?.is_empty(), "Internal Spot fill must NEVER trigger external gap");
        let st_after_unrecorded = db.compute_statement()?;
        assert_eq!(
            st_after_unrecorded.reconciliation.starting_capital_subfils,
            start_cap_before_fill,
            "starting_capital must never be silently rewritten to hide unrecorded slippage"
        );
        assert!(
            st_after_unrecorded.reconciliation.discrepancy_subfils < 0,
            "unrecorded -$4 slippage must be reported honestly as negative discrepancy"
        );
        assert_eq!(
            st_after_unrecorded.reconciliation.unreconciled_drift_subfils,
            st_after_unrecorded.reconciliation.discrepancy_subfils
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn coin_governance_pin_exclude_restore_and_mode_split_work_cleanly() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_coin_gov_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        let (pins, excls) = db.pin_coin("btc")?;
        assert!(pins.contains(&"BTCUSDT".to_string()));
        assert!(excls.is_empty());

        let (pins2, excls2) = db.exclude_coin("BTCUSDT")?;
        assert!(!pins2.contains(&"BTCUSDT".to_string()));
        assert!(excls2.contains(&"BTCUSDT".to_string()));
        assert_eq!(db.get_excluded_coins(), vec!["BTCUSDT".to_string()]);

        let (_, excls3) = db.restore_coin("BTCUSDT")?;
        assert!(excls3.is_empty());

        let p = db.update_profile(&UpdateProfileRequest {
            account_environment: Some("live".to_string()),
            ai_mode: Some("advisory".to_string()),
            bot_paused: Some(false),
            ..Default::default()
        })?;
        assert_eq!(p.account_environment, "live");
        assert_eq!(p.ai_mode, "advisory");
        assert_eq!(p.execution_mode, "advisory");
        assert!(p.bot_paused, "advisory mode must always keep bot_paused=true");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn held_red_coin_marks_shariah_compliant_false() -> Result<(), String> {
        use crate::binance::{BinanceAccountSnapshot, BinanceBalanceRow, LiveTickerRow};

        let dir = std::env::temp_dir().join(format!("sbta_red_honest_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        let perf0 = db.compute_performance()?;
        assert!(perf0.shariah_compliant_100pct);
        assert_eq!(perf0.held_red_count, 0);

        let snap = BinanceAccountSnapshot {
            ok: true,
            network: "binance_testnet".to_string(),
            base_url: "https://testnet.binance.vision".to_string(),
            can_trade: true,
            account_type: "SPOT".to_string(),
            is_spot_account: true,
            spot_only: true,
            withdrawals_disabled: true,
            test_order_verified: true,
            server_time_ms: 1_764_690_000_000,
            balances: vec![
                BinanceBalanceRow {
                    asset: "USDT".to_string(),
                    free: "5000.0".to_string(),
                    locked: "0.0".to_string(),
                },
                BinanceBalanceRow {
                    asset: "DOGE".to_string(),
                    free: "1000.0".to_string(),
                    locked: "0.0".to_string(),
                },
            ],
            note: "test".to_string(),
        };
        let ticks = vec![LiveTickerRow {
            symbol: "DOGEUSDT".to_string(),
            price: 0.25,
            change_24h_pct: 0.0,
        }];
        db.sync_live_binance_balances(&snap, &ticks, 3.6725)?;
        let perf1 = db.compute_performance()?;
        assert!(!perf1.shariah_compliant_100pct);
        assert_eq!(perf1.held_red_count, 1);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn v7_to_v8_migration_and_jepa_crud_roundtrip() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_v9_jepa_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        assert_eq!(db.schema_version()?, TARGET_SCHEMA_VERSION);

        // ChatProviderConfig round-trip
        db.set_chat_provider_config("custom", "http://127.0.0.1:11434/v1", "llama3.1:8b")?;
        let cfg = db.get_chat_provider_config(true);
        assert_eq!(cfg.mode, "custom");
        assert_eq!(cfg.endpoint_url, "http://127.0.0.1:11434/v1");
        assert_eq!(cfg.model_name, "llama3.1:8b");
        assert!(cfg.has_api_key);

        // JEPA state persistence
        let mut st_map = HashMap::new();
        let mut st = JepaRecurrentState::default();
        st.step_count = 7;
        st.h[0] = 0.42;
        st_map.insert("BTCUSDT".to_string(), st);
        db.save_jepa_states(&st_map)?;
        let loaded = db.load_jepa_states()?;
        assert_eq!(loaded.get("BTCUSDT").map(|s| s.step_count), Some(7));

        // Efference episode insert (sub-minute 15s & multi-week 2w) -> earliest due -> resolve
        let ep_id = db.insert_jepa_efference_episode(&NewJepaEfferenceEpisode {
            committed_iso: "2026-12-07T08:00:00+00:00".to_string(),
            due_iso: "2026-12-07T08:00:15+00:00".to_string(),
            symbol: "ETHUSDT".to_string(),
            horizon_sec: 15,
            horizon_hours: 0,
            chosen_action: "BUY_SMALL".to_string(),
            entry_px_usd: 2500.0,
            btc_entry_px_usd: 48000.0,
            obs_json: "[0.0]".to_string(),
            regime_idx: 2,
            regime_label: "High-Volatility Stress".to_string(),
            pred_ret_bps: 45,
            pred_dd_bps: 80,
            pred_sigma_bps: 120,
            branches_json: "[]".to_string(),
        })?;
        assert!(ep_id > 0);
        assert_eq!(
            db.earliest_due_jepa_episode_iso().as_deref(),
            Some("2026-12-07T08:00:15+00:00")
        );
        let due = db.list_due_jepa_episodes("2026-12-07T08:00:20+00:00", 10)?;
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].symbol, "ETHUSDT");
        assert_eq!(due[0].horizon_sec, 15);

        assert!(db.resolve_jepa_episode(
            ep_id,
            "2026-12-07T12:05:00+00:00",
            2450.0,
            47800.0,
            -220,
            230,
            "volatility_spike",
            "WAIT_CASH",
            220,
            "Waiting in cash avoided a 2.2% stress drawdown.",
        )?);
        // P1-7: Duplicate resolution on the same episode must return Ok(false) (atomic AND resolved = 0 guard)
        assert!(!db.resolve_jepa_episode(
            ep_id,
            "2026-12-07T12:06:00+00:00",
            2450.0,
            47800.0,
            -220,
            230,
            "volatility_spike",
            "WAIT_CASH",
            220,
            "Duplicate resolve should be a no-op.",
        )?);
        let due_after = db.list_due_jepa_episodes("2026-12-07T12:05:00+00:00", 10)?;
        assert!(due_after.is_empty());
        let resolved = db.list_recent_jepa_episodes(10, true)?;
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].primary_mistake_factor, "volatility_spike");

        // Hypothesis upsert + probation demotion
        db.upsert_jepa_hypothesis(&CausalHypothesis {
            id: 0,
            factor: "volatility_spike".to_string(),
            regime_idx: 2,
            op: "gt".to_string(),
            threshold: 0.9,
            action_bias_bps: -45,
            description: "Avoid buying during volatility spikes under stress.".to_string(),
            status: "candidate".to_string(),
            oos_gain_bps: 85,
            p_holm: 0.02,
            live_trials: 0,
            live_err_ratio: 1.0,
        })?;
        let hyps = db.list_jepa_hypotheses(10)?;
        assert_eq!(hyps.len(), 1);
        db.update_jepa_hypothesis_probation(hyps[0].id, 12, 1.75, "demoted")?;
        let hyps2 = db.list_jepa_hypotheses(10)?;
        assert_eq!(hyps2[0].status, "demoted");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn full_history_sums_partial_red_unwind_and_post_exec_sync_stay_zero_discrepancy() -> Result<(), String> {
        use crate::binance::{BinanceAccountSnapshot, BinanceBalanceRow, LiveTickerRow};

        let dir = std::env::temp_dir().join(format!("sbta_stage1_integrity_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        let mk_snap = |bals: Vec<(&str, &str)>| BinanceAccountSnapshot {
            ok: true,
            network: "binance_testnet".to_string(),
            base_url: "https://testnet.binance.vision".to_string(),
            can_trade: true,
            account_type: "SPOT".to_string(),
            is_spot_account: true,
            spot_only: true,
            withdrawals_disabled: true,
            test_order_verified: true,
            server_time_ms: 1_764_690_000_000,
            balances: bals
                .into_iter()
                .map(|(a, f)| BinanceBalanceRow {
                    asset: a.to_string(),
                    free: f.to_string(),
                    locked: "0.0".to_string(),
                })
                .collect(),
            note: "test".to_string(),
        };
        let mk_tick = |sym: &str, px: f64| LiveTickerRow {
            symbol: sym.to_string(),
            price: px,
            change_24h_pct: 0.0,
        };

        // 1. Bind key with USDT + a RED coin (AAVE)
        db.sync_live_binance_balances_with_origin(
            &mk_snap(vec![("USDT", "10000.0"), ("AAVE", "10.35")]),
            &[mk_tick("AAVEUSDT", 100.0)],
            3.6725,
            SyncOrigin::InitialKeyBind {
                key_fingerprint: "binance_testnet:abcd...1234".to_string(),
            },
        )?;
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 2. Partial lot-size RED unwind (sells 10.0 out of 10.35, leaving 0.35 dust on Binance, with 5% slippage)
        let ev = db.record_executed_compliance_unwind("AAVEUSDT", 10.0, 950.0, 3.6725, "test unwind")?;
        assert_eq!(ev.exited_qty_sats, 10 * SATS_PER_UNIT);
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 3. Post-execution sync sees exact remaining 0.35 AAVE dust + 10950 USDT -> ZERO false mismatch alerts!
        db.sync_live_binance_balances_with_origin(
            &mk_snap(vec![("USDT", "10950.0"), ("AAVE", "0.35")]),
            &[mk_tick("AAVEUSDT", 100.0)],
            3.6725,
            SyncOrigin::PostInternalExecution {
                reason: "shariah_red_unwind",
            },
        )?;
        // Follow-up periodic polls must ALSO stay clean (0 false gap notifications)
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "10950.0"), ("AAVE", "0.35")]),
            &[mk_tick("AAVEUSDT", 100.0)],
            3.6725,
        )?;
        db.sync_live_binance_balances(
            &mk_snap(vec![("USDT", "10950.0"), ("AAVE", "0.35")]),
            &[mk_tick("AAVEUSDT", 100.0)],
            3.6725,
        )?;
        assert!(
            db.list_notifications(10)?.is_empty(),
            "Partial lot-size RED unwind followed by sync must NEVER trigger false balance alerts"
        );
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 4. Verify >220 ledger entries still sum across ALL rows (no LIMIT 200 truncation)
        for i in 0..220 {
            let _ = db.record_executed_spot_buy(
                "BTCUSDT",
                0.001,
                100.0,
                0.10,
                100_000.0,
                3.6725,
                200,
                400,
                &format!("buy {i}"),
            )?;
            let _ = db.record_executed_spot_sell(
                "BTCUSDT",
                0.001,
                101.0,
                0.10,
                101_000.0,
                3.6725,
                &format!("sell {i}"),
            )?;
        }
        let st_many = db.compute_statement()?;
        assert_eq!(st_many.reconciliation.discrepancy_subfils, 0);
        // Net realized across 220 * +$0.80 (~2.938 AED) - $50 unwind loss (~-183.6 AED) = ~+462 AED (> 400 AED)
        assert!(
            st_many.reconciliation.trading_pnl_subfils > 4_000_000,
            "Expected full 440-entry realized P&L without LIMIT 200 truncation, got {}",
            st_many.reconciliation.trading_pnl_aed
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn executed_spot_trades_buy_sell_records_exact_pnl_and_zero_discrepancy() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_exec_trades_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        assert_eq!(db.schema_version()?, TARGET_SCHEMA_VERSION);

        db.apply_takeover(&TakeoverRequest {
            base_currency: "AED".to_string(),
            cash_balance_aed: Some("100000.0000".to_string()),
            cash_balance_subfils: None,
            nisab_standard: "silver_595g".to_string(),
            hawl_day: 1,
            positions: Vec::new(),
        })?;

        let fx = 3.6725;
        // 1. Buy 2.0 ETH @ $2,000 ($4,000 spent, $0 fee)
        db.record_executed_spot_buy(
            "ETHUSDT",
            2.0,
            4000.0,
            0.0,
            2000.0,
            fx,
            250,
            500,
            "JEPA starter entry. (Order #10001)",
        )?;
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 2. Partial trim 1.0 ETH @ $2,100 ($2,100 net, $0 fee) -> +$100 (+500 bps)
        db.record_executed_spot_sell(
            "ETHUSDT",
            1.0,
            2100.0,
            0.0,
            2100.0,
            fx,
            "Scaled out 50% at halfway target. (Order #10002)",
        )?;
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 3. Final exit 1.0 ETH @ $1,900 ($1,900 net, $0 fee) -> -$100 (-500 bps)
        db.record_executed_spot_sell(
            "ETHUSDT",
            1.0,
            1900.0,
            0.0,
            1900.0,
            fx,
            "Hard Spot stop-loss respected to protect capital. (Order #10003)",
        )?;
        let stmt = db.compute_statement()?;
        assert_eq!(stmt.reconciliation.discrepancy_subfils, 0);
        assert_eq!(stmt.reconciliation.discrepancy_aed, "0.0000");

        let rows = db.list_executed_spot_trades(20)?;
        assert_eq!(rows.len(), 3);
        // Ordered newest first (ts_iso DESC, id DESC)
        assert_eq!(rows[0].side, "SELL");
        assert_eq!(rows[0].action_kind, "SPOT_EXIT");
        assert_eq!(rows[0].order_ref, "Order #10003");
        assert_eq!(rows[0].realized_pnl_usd, Some(-100.0));
        assert_eq!(rows[0].realized_pnl_bps, Some(-500));

        assert_eq!(rows[1].side, "SELL");
        assert_eq!(rows[1].action_kind, "SPOT_TRIM");
        assert_eq!(rows[1].order_ref, "Order #10002");
        assert_eq!(rows[1].realized_pnl_usd, Some(100.0));
        assert_eq!(rows[1].realized_pnl_bps, Some(500));

        assert_eq!(rows[2].side, "BUY");
        assert_eq!(rows[2].action_kind, "SPOT_BUY");
        assert_eq!(rows[2].order_ref, "Order #10001");
        assert_eq!(rows[2].realized_pnl_usd, None);
        assert_eq!(rows[2].realized_pnl_bps, None);

        let sum = db.compute_spot_trades_summary(fx)?;
        assert_eq!(sum.total_trades, 3);
        assert_eq!(sum.buy_count, 1);
        assert_eq!(sum.sell_count, 2);
        assert!((sum.realized_pnl_usd - 0.0).abs() < 0.01);
        assert!((sum.open_unrealized_pnl_usd - 0.0).abs() < 0.01);
        assert!((sum.net_total_pnl_usd - 0.0).abs() < 0.01);

        // 4. Buy 1.0 BTC @ $50,000 then sell @ $52,500 (+$2,500, +500 bps)
        db.record_executed_spot_buy(
            "BTCUSDT",
            1.0,
            50_000.0,
            0.0,
            50_000.0,
            fx,
            300,
            600,
            "Momentum breakout buy. (Order #10004)",
        )?;
        db.record_executed_spot_sell(
            "BTCUSDT",
            1.0,
            52_500.0,
            0.0,
            52_500.0,
            fx,
            "Full take-profit target reached. (Order #10005)",
        )?;
        let sum2 = db.compute_spot_trades_summary(fx)?;
        assert_eq!(sum2.total_trades, 5);
        assert_eq!(sum2.buy_count, 2);
        assert_eq!(sum2.sell_count, 3);
        assert!((sum2.realized_pnl_usd - 2500.0).abs() < 0.05);
        assert_eq!(db.compute_statement()?.reconciliation.discrepancy_subfils, 0);

        // 5. Verify idempotent backfill from historical ledger_entries when executed_spot_trades is empty
        {
            let guard = db.conn.lock().map_err(|_| "lock poisoned".to_string())?;
            guard
                .execute("DELETE FROM executed_spot_trades", [])
                .map_err(|e| e.to_string())?;
        }
        assert!(db.list_executed_spot_trades(10)?.is_empty());
        let bf_count = db.backfill_executed_spot_trades_if_empty()?;
        assert_eq!(bf_count, 5);
        assert_eq!(db.backfill_executed_spot_trades_if_empty()?, 0);
        let rows_after_bf = db.list_executed_spot_trades(20)?;
        assert_eq!(rows_after_bf.len(), 5);
        assert_eq!(rows_after_bf[0].symbol, "BTCUSDT");
        assert_eq!(rows_after_bf[0].side, "SELL");
        assert_eq!(rows_after_bf[0].realized_pnl_bps, Some(500));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn hawl_advances_automatically_from_start_iso_and_takeover_preserves_purification() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_hawl_purif_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        // Set hawl_start_iso to 4 days ago -> live hawl_day MUST be 5 without any manual write!
        let four_days_ago = (Utc::now() - Duration::days(4)).to_rfc3339();
        {
            let guard = db.conn.lock().map_err(|_| "lock poisoned".to_string())?;
            guard
                .execute(
                    "UPDATE account_config SET hawl_day = 1, hawl_start_iso = ?1, purification_owed_subfils = 500000 WHERE id = 1",
                    params![four_days_ago],
                )
                .map_err(|e| e.to_string())?;
        }
        let stmt_before = db.compute_statement()?;
        assert_eq!(stmt_before.zakat.hawl_day, 5, "4 days elapsed must return hawl_day == 5");
        assert!(stmt_before.zakat.is_estimate);
        assert!(stmt_before.zakat.is_testnet, "default testnet profile must mark is_testnet=true");
        assert_eq!(stmt_before.zakat.zakat_due_lunar_subfils, 0);
        assert_eq!(stmt_before.zakat.purification_owed_subfils, 500_000);

        // Perform takeover -> purification_owed_subfils MUST NOT be erased!
        db.apply_takeover(&TakeoverRequest {
            base_currency: "AED".to_string(),
            cash_balance_aed: Some("10000.0000".to_string()),
            cash_balance_subfils: None,
            nisab_standard: "silver_595g".to_string(),
            hawl_day: 5,
            positions: vec![],
        })?;
        let stmt_after = db.compute_statement()?;
        assert_eq!(
            stmt_after.reconciliation.purification_owed_subfils, 500_000,
            "apply_takeover must preserve purification_owed_subfils"
        );
        assert_eq!(stmt_after.reconciliation.discrepancy_subfils, 0);

        // Switching to live + custom silver rate reflects live Zakat due
        db.update_profile(&UpdateProfileRequest {
            account_environment: Some("live".to_string()),
            zakat_silver_aed_per_g: Some(5.0),
            zakat_gold_aed_per_g: Some(380.0),
            ..Default::default()
        })?;
        let stmt_live = db.compute_statement()?;
        assert!(!stmt_live.zakat.is_testnet);
        assert_eq!(stmt_live.zakat.silver_aed_per_g, 5.0);
        assert_eq!(stmt_live.zakat.gold_aed_per_g, 380.0);
        assert!(stmt_live.zakat.zakat_due_lunar_subfils > 0);

        // Verify snapshot_backup rotates .bak -> .bak.prev after WAL checkpoint
        let bak1 = db.snapshot_backup()?;
        assert!(bak1.exists());
        let bak2 = db.snapshot_backup()?;
        assert!(bak2.exists());
        let prev = dir.join("ledger.sqlite3.bak.prev");
        assert!(prev.exists(), "second backup must rotate prior .bak to .bak.prev");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn notification_full_lifecycle_dedup_dismiss_reconcile_and_hawl_rollover() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!(
            "sbta_notif_lifecycle_{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let db = LedgerDb::open(&dir)?;

        // 1. IP change upsert: second hop updates in-place (never stacks duplicates!)
        db.set_meta("ip_monitor_current_ip", "2.51.34.124")?;
        db.set_meta("ip_monitor_whitelisted_ip", "2.49.67.118")?;
        db.set_meta("ip_monitor_needs_binance_update", "1")?;
        db.upsert_active_notification(
            "public_ip_changed",
            "public_ip_changed",
            "warn",
            "Public IP changed: update Binance API whitelist",
            "IP changed from 2.49.67.118 to 2.49.70.8.",
            true,
        )?;
        db.upsert_active_notification(
            "public_ip_changed",
            "public_ip_changed",
            "warn",
            "Public IP changed: update Binance API whitelist",
            "IP changed from 2.49.70.8 to 2.51.34.124.",
            true,
        )?;
        let active = db.list_notifications(50)?;
        assert_eq!(active.iter().filter(|n| n.kind == "public_ip_changed").count(), 1);
        assert!(active[0].message.contains("2.51.34.124"));
        assert_eq!(db.unread_notifications_count(), 1);

        // 2. IP acknowledged / matched -> reconciler auto-resolves & archives to History
        db.set_meta("ip_monitor_whitelisted_ip", "2.51.34.124")?;
        db.reconcile_notification_lifecycles(3.6725, "3.2.7")?;
        assert_eq!(db.list_notifications(50)?.len(), 0);
        assert_eq!(db.unread_notifications_count(), 0);
        assert_eq!(db.list_archived_notifications(20)?.len(), 1);
        assert_eq!(db.get_meta("ip_monitor_needs_binance_update", "1"), "0");

        // 3. Shariah RED alert: repeated upsert stays single row; dismissing stops spam; clearing auto-resolves
        db.upsert_active_notification(
            "shariah_red_review:SPYBUSDT",
            "shariah_red_review",
            "warn",
            "Action needed: SPYBUSDT flagged non-compliant",
            "SPYBUSDT ($700.00) flagged non-compliant.",
            false,
        )?;
        db.upsert_active_notification(
            "shariah_red_review:SPYBUSDT",
            "shariah_red_review",
            "warn",
            "Action needed: SPYBUSDT flagged non-compliant",
            "SPYBUSDT ($705.00) flagged non-compliant.",
            false,
        )?;
        assert_eq!(db.list_notifications(50)?.len(), 1);
        let spyb_id = db.list_notifications(50)?[0].id;
        // User dismisses -> disappears from Active, enters History, and next cycle does NOT re-spam
        db.dismiss_notifications(Some(spyb_id), "single")?;
        assert_eq!(db.list_notifications(50)?.len(), 0);
        let res_again = db.upsert_active_notification(
            "shariah_red_review:SPYBUSDT",
            "shariah_red_review",
            "warn",
            "Action needed: SPYBUSDT flagged non-compliant",
            "SPYBUSDT ($706.00) flagged non-compliant.",
            false,
        )?;
        assert!(res_again.is_none(), "dismissed pre-existing RED alert must not re-spam");

        // Another RED holding alert where position is NOT held -> reconciler auto-clears it
        db.upsert_active_notification(
            "shariah_red_review:TRXUSDT",
            "shariah_red_review",
            "warn",
            "Action needed: TRXUSDT flagged non-compliant",
            "TRXUSDT ($250.00) flagged non-compliant.",
            false,
        )?;
        assert_eq!(db.list_notifications(50)?.len(), 1);
        db.reconcile_notification_lifecycles(3.6725, "3.2.7")?;
        assert_eq!(db.list_notifications(50)?.len(), 0, "unheld RED coin alert must auto-resolve");

        // 4. Updater alert + stale staged meta auto-clear when current_version catches up
        db.set_meta("latest_remote_version", "3.2.7")?;
        db.set_meta("staged_update_version", "3.2.7")?;
        db.upsert_active_notification(
            "update_available",
            "update_available",
            "info",
            "SBTA v3.2.7 update available",
            "Update available.",
            true,
        )?;
        db.reconcile_notification_lifecycles(3.6725, "3.2.7")?;
        assert_eq!(db.list_notifications(50)?.len(), 0);
        assert_eq!(db.get_meta("staged_update_version", "stale"), "");

        // 5. Lunar Hawl Day 354 completion emits alert, and start_new_hawl_cycle clears it
        {
            let guard = db.conn.lock().map_err(|_| "lock poisoned".to_string())?;
            let old_hawl = (Utc::now() - chrono::Duration::days(356)).to_rfc3339();
            guard
                .execute(
                    "UPDATE account_config SET hawl_start_iso = ?1 WHERE id = 1",
                    params![old_hawl],
                )
                .map_err(|e| format!("{e}"))?;
        }
        db.reconcile_notification_lifecycles(3.6725, "3.2.7")?;
        let hawl_notifs = db.list_notifications(50)?;
        assert_eq!(hawl_notifs.iter().filter(|n| n.kind == "hawl_complete").count(), 1);
        db.start_new_hawl_cycle()?;
        assert_eq!(db.list_notifications(50)?.len(), 0);
        assert_eq!(db.get_config()?.hawl_day, 1);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn v12_to_v14_lossless_migration_and_aras_core_crud() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_v12_v13_mig_{}", rand::random::<u64>()));
        // 1. Create a v12 database with real existing portfolio rows & trades.
        {
            let db = LedgerDb::open(&dir)?;
            db.apply_takeover(&TakeoverRequest {
                base_currency: "AED".to_string(),
                cash_balance_aed: Some("25000.0000".to_string()),
                cash_balance_subfils: None,
                nisab_standard: "silver_595g".to_string(),
                hawl_day: 12,
                positions: vec![],
            })?;
            db.record_executed_spot_buy(
                "ETHUSDT",
                2.0,
                5000.0,
                5.0,
                2500.0,
                3.6725,
                250,
                500,
                "Pre-migration Spot buy. (Order #9901)",
            )?;
            // Simulate a v12 DB before v13 migration ran.
            let guard = db.conn.lock().map_err(|_| "lock poisoned".to_string())?;
            guard
                .execute_batch(
                    "DROP TABLE IF EXISTS aras_core_weakness_map;
                     DROP TABLE IF EXISTS aras_core_evolution_log;
                     PRAGMA user_version = 12;",
                )
                .map_err(|e| e.to_string())?;
        }

        // 2. Re-open: triggers lossless v12 -> v13 -> v14 migration with .bak safety copy.
        let migrated = LedgerDb::open(&dir)?;
        assert_eq!(migrated.schema_version()?, TARGET_SCHEMA_VERSION);
        assert!(dir.join("ledger.sqlite3.bak").exists());

        // 3. Verify all pre-existing data survived identically.
        let stmt = migrated.compute_statement()?;
        assert_eq!(stmt.reconciliation.discrepancy_subfils, 0);
        let trades = migrated.list_executed_spot_trades(10)?;
        assert_eq!(trades.len(), 1);
        assert_eq!(trades[0].symbol, "ETHUSDT");
        let positions = migrated.list_positions()?;
        assert!(positions.iter().any(|p| p.symbol == "ETHUSDT" && p.qty_sats > 0));

        // 4. Verify full CRUD on aras_core_weakness_map & aras_core_evolution_log.
        let w_id = migrated.record_aras_core_weakness(
            "drawdown_crash",
            "drawdown_crash|major|high_vol|short",
            "regime_beta_crash",
            -145.5,
            0.012,
            "flagged",
            "Elevated market drawdown stress reduced short-term returns.",
        )?;
        assert!(w_id > 0);
        let weaknesses = migrated.list_aras_core_weaknesses(10)?;
        assert_eq!(weaknesses.len(), 1);
        assert_eq!(weaknesses[0].id, w_id);
        assert_eq!(weaknesses[0].primary_cause, "regime_beta_crash");
        assert!((weaknesses[0].ev_gap_bps - (-145.5)).abs() < 1e-6);

        let e_id = migrated.record_aras_core_evolution(
            2,
            "gen2_regime_beta_crash_0",
            "regime_beta_crash",
            true,
            true,
            18.4,
            -2.1,
            0.018,
            "Tightened defensive risk reduction during market downturns and entered 25% supervised probation.",
        )?;
        assert!(e_id > 0);
        let evo_rows = migrated.list_aras_core_evolution(10)?;
        assert_eq!(evo_rows.len(), 1);
        assert_eq!(evo_rows[0].id, e_id);
        assert_eq!(evo_rows[0].generation, 2);
        assert!(evo_rows[0].promoted);
        assert!(evo_rows[0].probation_active);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn v14_to_v15_migration_creates_life_log_and_backfills_legacy_decisions() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_v15_life_log_{}", rand::random::<u64>()));
        {
            let db = LedgerDb::open(&dir)?;
            db.record_decision(
                "BTCUSDT",
                "SPOT_BUY",
                "live",
                "Spot Buy BTCUSDT",
                "Aras Core increased target.",
                "Saw q50 positive.",
                "1x spot only.",
                "Bounded size.",
                "HALAL_PASS",
                55,
            )?;
            // Simulate a v14 database before the v15 migration existed.
            let guard = db
                .conn
                .lock()
                .map_err(|_| "ledger mutex poisoned".to_string())?;
            guard
                .execute_batch(
                    "DROP TABLE life_log;
                     PRAGMA user_version = 14;",
                )
                .map_err(|e| e.to_string())?;
        }
        let migrated = LedgerDb::open(&dir)?;
        assert_eq!(migrated.schema_version()?, TARGET_SCHEMA_VERSION);
        let rows = migrated.list_life_log(10)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kind, "legacy_decision");
        assert_eq!(rows[0].symbol, "BTCUSDT");
        assert_eq!(rows[0].action, "SPOT_BUY");
        assert_eq!(rows[0].model_version, "legacy_decisions_v1");
        let payload: serde_json::Value =
            serde_json::from_str(&rows[0].payload_json).map_err(|e| e.to_string())?;
        assert_eq!(payload["decision_id"], 1);
        assert_eq!(payload["veto_code"], "HALAL_PASS");
        drop(migrated);

        // Re-open is idempotent: backfill never duplicates existing memory.
        let reopened = LedgerDb::open(&dir)?;
        assert_eq!(reopened.list_life_log(10)?.len(), 1);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn life_log_appends_receipts_and_resolves_due_outcomes_once() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_life_log_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        assert_eq!(db.schema_version()?, TARGET_SCHEMA_VERSION);
        assert_eq!(db.life_log_count(None)?, 0);

        let rec_ts = Utc::now().to_rfc3339();
        let due_iso = (Utc::now() + Duration::hours(4)).to_rfc3339();
        let rec_id = db.append_life_log(&NewLifeLogEvent {
            ts_iso: rec_ts,
            cycle_id: "cycle-1".to_string(),
            kind: "decision_receipt".to_string(),
            symbol: "ethusdt".to_string(),
            action: "BUY".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: None,
            due_iso: due_iso.clone(),
            price_usd: 2500.0,
            payload_json:
                r#"{"scorer":"jepa_predictor_v1","chosen_action":"BUY","shadow_action":"BUY","scores_bps":{"hold":4,"sell":-10,"buy":8},"seen":{"holding":false}}"#
                    .to_string(),
        })?;
        assert!(rec_id > 0);
        let rows = db.list_life_log(10)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].symbol, "ETHUSDT");
        assert_eq!(rows[0].kind, "decision_receipt");
        assert!(db.has_recent_life_receipt("ETHUSDT", "BUY", 3600));
        assert!(!db.has_recent_life_receipt("ETHUSDT", "HOLD", 3600));
        assert_eq!(db.earliest_due_life_receipt_iso().as_deref(), Some(due_iso.as_str()));
        assert!(db.list_due_life_receipts("2000-01-01T00:00:00+00:00", 10)?.is_empty());
        assert_eq!(db.list_due_life_receipts(&due_iso, 10)?.len(), 1);

        let out_id = db.append_life_log(&NewLifeLogEvent {
            ts_iso: (Utc::now() + Duration::seconds(1)).to_rfc3339(),
            cycle_id: "cycle-1".to_string(),
            kind: "outcome".to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "BUY".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: Some(rec_id),
            due_iso: String::new(),
            price_usd: 2600.0,
            payload_json: r#"{"market_ret_bps":400,"shadow_was_best":true}"#.to_string(),
        })?;
        assert!(out_id > rec_id);
        assert!(
            db.list_due_life_receipts(&(Utc::now() + Duration::hours(2)).to_rfc3339(), 10)?
                .is_empty(),
            "resolved receipt must not be graded twice"
        );
        assert_eq!(db.earliest_due_life_receipt_iso(), None);
        assert_eq!(db.life_log_count(Some("outcome"))?, 1);

        // Append-only: parent receipt is preserved unchanged after outcome append.
        let receipts = db.list_life_log_by_kind("decision_receipt", 10)?;
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].id, rec_id);
        assert_eq!(receipts[0].action, "BUY");

        // record_decision mirrors every action into the life log.
        db.record_decision(
            "SOLUSDT",
            "SPOT_BUY",
            "testnet",
            "Spot Buy SOLUSDT",
            "why",
            "saw",
            "guard",
            "risk",
            "HALAL_PASS",
            42,
        )?;
        let mirror = db.list_life_log_by_kind("action", 10)?;
        assert_eq!(mirror.len(), 1);
        assert_eq!(mirror[0].symbol, "SOLUSDT");
        assert_eq!(mirror[0].action, "SPOT_BUY");
        let mp: serde_json::Value =
            serde_json::from_str(&mirror[0].payload_json).map_err(|e| e.to_string())?;
        assert_eq!(mp["source"], "decisions");
        assert_eq!(mp["veto_code"], "HALAL_PASS");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn life_log_receipt_outcome_query_joins_latest_outcome_and_bounds_limit() -> Result<(), String>
    {
        let dir =
            std::env::temp_dir().join(format!("sbta_life_log_pairs_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;

        let mk_receipt = |idx: i64| NewLifeLogEvent {
            ts_iso: "2026-12-18T10:00:00+00:00".to_string(),
            cycle_id: format!("cycle-{idx}"),
            kind: "decision_receipt".to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "HOLD".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: None,
            due_iso: "2026-12-18T14:00:00+00:00".to_string(),
            price_usd: 100.0,
            payload_json: format!(
                r#"{{"scorer":"jepa_predictor_v1","chosen_action":"HOLD","shadow_action":"SELL","scores_bps":{{"hold":1,"sell":2,"buy":0}},"seen":{{"holding":true,"regime":"TrendUp"}},"n":{idx}}}"#
            ),
        };
        let mk_outcome = |parent: i64, regret: i64| NewLifeLogEvent {
            ts_iso: "2026-12-18T14:00:05+00:00".to_string(),
            cycle_id: format!("cycle-{parent}"),
            kind: "outcome".to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "SELL".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: Some(parent),
            due_iso: String::new(),
            price_usd: 90.0,
            payload_json: format!(
                r#"{{"chosen_was_best":false,"chosen_regret_bps":{regret},"shadow_was_best":true,"shadow_regret_bps":0}}"#
            ),
        };

        let r1 = db.append_life_log(&mk_receipt(1))?;
        let r2 = db.append_life_log(&mk_receipt(2))?;
        let r3 = db.append_life_log(&mk_receipt(3))?;
        let r4 = db.append_life_log(&mk_receipt(4))?;
        let o1 = db.append_life_log(&mk_outcome(r1, 100))?;
        let o3_first = db.append_life_log(&mk_outcome(r3, 40))?;
        let o3_latest = db.append_life_log(&mk_outcome(r3, 41))?;
        assert!(o3_latest > o3_first);
        // Non-receipt events and orphan outcomes must never appear in the joined window.
        db.append_life_log(&NewLifeLogEvent {
            ts_iso: "2026-12-18T14:00:06+00:00".to_string(),
            cycle_id: "cycle-x".to_string(),
            kind: "action".to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "SPOT_BUY".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: None,
            due_iso: String::new(),
            price_usd: 100.0,
            payload_json: "{}".to_string(),
        })?;
        db.append_life_log(&NewLifeLogEvent {
            ts_iso: "2026-12-18T14:00:07+00:00".to_string(),
            cycle_id: "cycle-y".to_string(),
            kind: "outcome".to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "SELL".to_string(),
            model_version: "orphan".to_string(),
            parent_id: None,
            due_iso: String::new(),
            price_usd: 90.0,
            payload_json: "{}".to_string(),
        })?;

        let rows = db.list_life_log_receipt_outcomes(10)?;
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows.iter().map(|x| x.receipt.id).collect::<Vec<_>>(),
            vec![r4, r3, r2, r1]
        );
        assert!(rows[0].outcome.is_none());
        let o3 = rows[1].outcome.as_ref().expect("latest outcome for r3");
        assert_eq!(o3.id, o3_latest);
        assert_eq!(o3.parent_id, Some(r3));
        assert!(o3.payload_json.contains("\"chosen_regret_bps\":41"));
        assert!(rows[2].outcome.is_none());
        let o1_row = rows[3].outcome.as_ref().expect("outcome for r1");
        assert_eq!(o1_row.id, o1);
        assert_eq!(o1_row.parent_id, Some(r1));

        let bounded = db.list_life_log_receipt_outcomes(2)?;
        assert_eq!(bounded.len(), 2);
        assert_eq!(bounded[0].receipt.id, r4);
        assert_eq!(bounded[1].receipt.id, r3);
        assert_eq!(
            db.list_life_log_receipt_outcomes(0)?.len(),
            1,
            "zero limit clamps to one row like other bounded life-log queries"
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn v15_to_v16_migration_adds_sleeve_and_tag_columns_idempotently() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_v15_v16_{}", rand::random::<u64>()));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join("ledger.sqlite3");
        {
            let conn = Connection::open(&path).map_err(|e| e.to_string())?;
            conn.execute_batch(
                "CREATE TABLE position_meta (symbol TEXT PRIMARY KEY, anchor_px_usd REAL NOT NULL);
                 CREATE TABLE trade_experience (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL);
                 INSERT INTO position_meta(symbol, anchor_px_usd) VALUES ('BTCUSDT', 60000.0);
                 INSERT INTO trade_experience(symbol) VALUES ('BTCUSDT');
                 PRAGMA user_version = 15;",
            )
            .map_err(|e| e.to_string())?;
            run_migrations(&conn, 15)?;
            // Idempotent guard: re-running v15->v16 must not fail on existing columns.
            run_migrations(&conn, 15)?;
            let ver: i32 = conn
                .query_row("PRAGMA user_version;", [], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            assert_eq!(ver, 16);
            let pm_cols: Vec<String> = conn
                .prepare("PRAGMA table_info(position_meta)")
                .map_err(|e| e.to_string())?
                .query_map([], |r| r.get::<_, String>(1))
                .map_err(|e| e.to_string())?
                .flatten()
                .collect();
            assert!(pm_cols.contains(&"sleeve".to_string()), "position_meta.sleeve missing");
            let te_cols: Vec<String> = conn
                .prepare("PRAGMA table_info(trade_experience)")
                .map_err(|e| e.to_string())?
                .query_map([], |r| r.get::<_, String>(1))
                .map_err(|e| e.to_string())?
                .flatten()
                .collect();
            assert!(te_cols.contains(&"sleeve".to_string()), "trade_experience.sleeve missing");
            assert!(te_cols.contains(&"tag".to_string()), "trade_experience.tag missing");
            let sleeve: String = conn
                .query_row("SELECT sleeve FROM position_meta WHERE symbol='BTCUSDT'", [], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            assert_eq!(sleeve, "");
            let tag: String = conn
                .query_row("SELECT tag FROM trade_experience WHERE symbol='BTCUSDT'", [], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            assert_eq!(tag, "");
        }
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn coin_learning_book_tracks_sleeve_tags_recency_and_persists() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_coin_learning_{}", rand::random::<u64>()));
        let db = LedgerDb::open(&dir)?;
        db.insert_trade_experience_tagged(
            "WINUSDT", "neutral_range", "aras_core_gen_4", "fast", "day6_profit",
            120, 5, 115, "GENUINE_EDGE", "fast win",
        )?;
        db.insert_trade_experience_tagged(
            "LOSEUSDT", "neutral_range", "aras_core_gen_4", "fast", "hard_stop",
            -180, 0, -180, "STRATEGY_FLAW", "fast loss",
        )?;
        db.insert_trade_experience_tagged(
            "WINUSDT", "neutral_range", "aras_core_gen_4", "core", "day6_breakeven",
            65, 5, 60, "GENUINE_EDGE", "core breakeven+",
        )?;
        // Legacy untagged write remains compatible.
        db.insert_trade_experience(
            "OLDUSDT", "neutral_range", "aras_core_gen_3", 8, 0, 8, "MARKET_BETA_NOISE", "legacy",
        )?;

        let book = db.coin_learning_book(120)?;
        let win_fast = book.prior_for("WINUSDT", "fast");
        assert_eq!(win_fast.samples, 1);
        assert!(win_fast.weighted_alpha_bps > 100.0);
        assert!(win_fast.score > 0.5, "winning coin must carry positive prior: {win_fast:?}");
        let lose_fast = book.prior_for("LOSEUSDT", "fast");
        assert_eq!(lose_fast.samples, 1);
        assert!(lose_fast.score < -0.7, "losing coin must carry negative prior: {lose_fast:?}");
        let win_core = book.prior_for("WINUSDT", "core");
        assert_eq!(win_core.samples, 1);
        assert!((win_core.weighted_alpha_bps - 60.0).abs() < 1e-6);
        // Symbol fallback aggregates both sleeves when exact sleeve has no rows.
        let win_fallback = book.prior_for("WINUSDT", "unknown_sleeve");
        assert_eq!(win_fallback.samples, 2);
        // Sleeve fallback when symbol unseen.
        let unknown_fast = book.prior_for("NEWUSDT", "fast");
        assert_eq!(unknown_fast.samples, 2);

        // Recency weighting: age the old fast win 150 days, add a fresh fast loss; prior flips negative.
        {
            let guard = db.conn.lock().map_err(|_| "poisoned".to_string())?;
            let old_iso = (Utc::now() - Duration::days(150)).to_rfc3339();
            guard
                .execute(
                    "UPDATE trade_experience SET ts_iso = ?1 WHERE symbol='WINUSDT' AND sleeve='fast'",
                    params![old_iso],
                )
                .map_err(|e| e.to_string())?;
        }
        db.insert_trade_experience_tagged(
            "WINUSDT", "neutral_range", "aras_core_gen_4", "fast", "hard_stop",
            -200, 0, -200, "STRATEGY_FLAW", "fresh fast loss",
        )?;
        let book_after = db.coin_learning_book(120)?;
        let win_fast_after = book_after.prior_for("WINUSDT", "fast");
        assert_eq!(win_fast_after.samples, 2);
        assert!(
            win_fast_after.score < 0.0,
            "fresh loss must outweigh 150-day-old win: {win_fast_after:?}"
        );
        let recent = db.recent_trade_experience(10)?;
        let legacy = recent.iter().find(|r| r.symbol == "OLDUSDT").expect("legacy row");
        assert!(legacy.sleeve.is_empty() && legacy.tag.is_empty());

        drop(db);
        let reopened = LedgerDb::open(&dir)?;
        let persisted = reopened.coin_learning_book(120)?.prior_for("LOSEUSDT", "fast");
        assert_eq!(persisted.samples, 1);
        assert!(persisted.score < -0.7);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
