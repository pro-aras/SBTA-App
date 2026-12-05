//! Pure-Rust Autonomous Self-Evolving Binance Spot Practice Lab (`#![forbid(unsafe_code)]`).
//!
//! Strictly isolated to `https://testnet.binance.vision` (physically impossible to touch real funds).
//! Enforces strict real-world operational honesty:
//!   - **API-Key Gate**: Practice Lab order execution and capital allocation require a verified
//!     Binance Testnet API key (`testnet_key_connected`). Without a verified Testnet key, execution
//!     and budget allocation pause cleanly (`awaiting_testnet_key: true`) with zero fake trades or
//!     invented capital budgets, while read-only out-of-sample market research remains inspectable.
//!   - **Synced Capital Scope**: Capital allocation clamps strictly to synced Testnet equity.
//!   - **Coin & Mode Governance**: Strictly honors user `excluded_coins` (never buys excluded coins),
//!     prioritizes Shariah-compliant `pinned_coins`, and honors `ai_mode` (`advisory` = signals only
//!     with zero order execution; `manual` = user risk ceilings; `autonomous` = dynamic guardrails).
//!   - **Causal Benchmarks**: Tracks live Testnet forward performance alongside the immutable Gen-1
//!     Frozen Baseline Twin and passive Spot BTC Buy-and-Hold, driven by the GP + multi-regime
//!     quality-diversity evolution engine in `crate::algo_evo`.

use crate::algo_evo::{
    classify_market_regime, compute_causal_features, evolve_archive_on_bundles,
    frozen_baseline_genome, CoinMarketBundle, DeterministicRng, EvolutionArchive,
    EvolutionArchiveSummary, EvolutionConfig, EvolutionRunReport, StrategyGenome,
    MIN_REAL_BARS_FOR_WF,
};
use crate::autonomous::{
    build_suggested_budgets, calibrate_from_cycle_data, read_synced_account_snapshot,
    SuggestedBudgetOption,
};
use crate::binance::{
    fetch_live_tickers, fetch_spot_candles_ohlcv, place_testnet_spot_order, CandlePoint,
    MAINNET_BASE,
};
use crate::brain::BrainEngine;
use crate::cmm::CmmStepSignal;
use crate::fact_math_guard::{
    aggregate_news_for_symbol, compute_risk_capped_spot_size, compute_skill_alpha_bps,
    compute_spot_ev, NewsSignal, SPOT_ROUNDTRIP_FEE_BPS,
};
use crate::ledger::LedgerDb;
use crate::shariah::{evaluate_pre_trade_veto, PreTradeVetoRequest};
use crate::vault::VaultManager;
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

const START_EQUITY_USD: f64 = 2000.0;
const RESERVE_FLOOR_PCT: f64 = 20.0;
const MAX_COIN_ALLOC_PCT: f64 = 15.0;
const MAX_DRAWDOWN_PAUSE_PCT: f64 = 8.0;
const MIN_TRADE_USD: f64 = 20.0;
const DEFAULT_COINS: [&str; 8] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT",
];

fn default_horizon() -> String {
    "1h".to_string()
}
fn default_min_rel_btc_bps() -> i64 {
    -25
}
fn default_min_vol_z_bps() -> i64 {
    -50
}
fn default_max_atr_bps() -> i64 {
    450
}
fn default_htf_req() -> bool {
    true
}
fn default_start_equity() -> f64 {
    0.0
}
fn default_lab_autonomy() -> String {
    "autonomous".to_string()
}
fn default_ai_mode() -> String {
    "autonomous".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposableStrategy {
    pub symbol: String,
    pub family: String,
    #[serde(default = "default_horizon")]
    pub horizon: String,
    pub min_trend_4h_bps: i64,
    pub min_mom_1h_bps: i64,
    pub rsi_low: i64,
    pub rsi_high: i64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub max_bear_news_intensity: u8,
    #[serde(default = "default_min_rel_btc_bps")]
    pub min_rel_btc_bps: i64,
    #[serde(default = "default_min_vol_z_bps")]
    pub min_vol_z_bps: i64,
    #[serde(default = "default_max_atr_bps")]
    pub max_atr_bps: i64,
    #[serde(default = "default_htf_req")]
    pub htf_alignment_required: bool,
    pub alloc_bps: i64,
    pub generation: i64,
    pub oos_net_bps: i64,
    pub oos_max_dd_bps: i64,
    pub oos_win_rate_bps: i64,
    pub crc32c_hex: String,
    pub updated_iso: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantSnapshot {
    pub symbol: String,
    pub price: f64,
    pub change_24h_pct: f64,
    pub trend_4h_bps: i64,
    pub mom_1h_bps: i64,
    #[serde(default)]
    pub mom_15m_bps: i64,
    #[serde(default)]
    pub trend_1d_bps: i64,
    pub rsi_14: f64,
    pub atr_14_bps: i64,
    pub rel_btc_bps: i64,
    #[serde(default)]
    pub vol_z_bps: i64,
    #[serde(default)]
    pub wick_demand_bps: i64,
    pub est_win_prob: f64,
    pub net_edge_bps: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabPosition {
    pub track: String,
    pub symbol: String,
    pub qty: f64,
    pub entry_px: f64,
    pub current_px: f64,
    pub cost_usd: f64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub scaled_half: bool,
    pub entry_btc_px: f64,
    pub algo_family: String,
    pub news_regime: String,
    pub next_move_if_up: String,
    pub next_move_if_down: String,
    pub opened_iso: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabTradeRow {
    pub id: i64,
    pub ts_iso: String,
    pub track: String,
    pub symbol: String,
    pub side: String,
    pub qty: f64,
    pub price: f64,
    pub notional_usd: f64,
    pub net_bps: i64,
    pub btc_beta_bps: i64,
    pub skill_alpha_bps: i64,
    pub execution_mode: String,
    pub exchange_order_id: String,
    pub rationale: String,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackSummary {
    pub cash_usd: f64,
    pub holdings_usd: f64,
    pub equity_usd: f64,
    pub return_pct: f64,
    pub peak_equity_usd: f64,
    pub drawdown_pct: f64,
    pub open_positions: usize,
    pub total_trades: i64,
    pub mean_skill_alpha_bps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestnetLabStatus {
    pub ok: bool,
    pub testnet_only: bool,
    pub testnet_key_connected: bool,
    #[serde(default)]
    pub awaiting_testnet_key: bool,
    pub execution_backend: String,
    pub model_loaded: String,
    #[serde(default = "default_lab_autonomy")]
    pub autonomy_mode: String,
    #[serde(default = "default_ai_mode")]
    pub ai_mode: String,
    #[serde(default)]
    pub cmm_trained: bool,
    #[serde(default = "default_start_equity")]
    pub start_equity_usd: f64,
    #[serde(default)]
    pub synced_testnet_equity_usd: f64,
    #[serde(default)]
    pub synced_testnet_free_cash_usd: f64,
    #[serde(default)]
    pub suggested_budgets: Vec<SuggestedBudgetOption>,
    #[serde(default)]
    pub excluded_coins: Vec<String>,
    #[serde(default)]
    pub pinned_coins: Vec<String>,
    pub cycles_completed: i64,
    pub evolution_generation: i64,
    pub real_testnet_orders: i64,
    pub last_cycle_iso: String,
    pub paused_by_drawdown: bool,
    pub evolving: TrackSummary,
    pub frozen_twin: TrackSummary,
    pub btc_buy_hold_return_pct: f64,
    pub evolution_alpha_vs_frozen_pct: f64,
    pub active_positions: Vec<LabPosition>,
    pub recent_trades: Vec<LabTradeRow>,
    pub recent_lessons: Vec<ExperienceLesson>,
    pub strategies: Vec<ComposableStrategy>,
    pub evolution: EvolutionArchiveSummary,
}

pub struct TestnetLab {
    db_path: PathBuf,
    status_path: PathBuf,
}

impl TestnetLab {
    pub fn open(vault_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(vault_dir)
            .map_err(|e| format!("failed creating testnet lab dir: {e}"))?;
        let db_path = vault_dir.join("testnet_lab.sqlite3");
        let status_path = vault_dir.join("testnet_lab_status.json");
        let lab = Self {
            db_path,
            status_path,
        };
        lab.init_schema()?;
        Ok(lab)
    }

    fn conn(&self) -> Result<Connection, String> {
        let c = Connection::open(&self.db_path)
            .map_err(|e| format!("failed opening testnet_lab.sqlite3: {e}"))?;
        let _ = c.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;",
        );
        Ok(c)
    }

    fn init_schema(&self) -> Result<(), String> {
        let c = self.conn()?;
        c.execute_batch(
            "CREATE TABLE IF NOT EXISTS lab_meta (
                key TEXT PRIMARY KEY,
                val TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lab_positions (
                track TEXT NOT NULL,
                symbol TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_px REAL NOT NULL,
                current_px REAL NOT NULL,
                cost_usd REAL NOT NULL,
                stop_loss_bps INTEGER NOT NULL,
                take_profit_bps INTEGER NOT NULL,
                scaled_half INTEGER NOT NULL DEFAULT 0,
                entry_btc_px REAL NOT NULL,
                algo_family TEXT NOT NULL,
                news_regime TEXT NOT NULL,
                next_move_if_up TEXT NOT NULL,
                next_move_if_down TEXT NOT NULL,
                opened_iso TEXT NOT NULL,
                PRIMARY KEY (track, symbol)
            );
            CREATE TABLE IF NOT EXISTS lab_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_iso TEXT NOT NULL,
                track TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                notional_usd REAL NOT NULL,
                net_bps INTEGER NOT NULL,
                btc_beta_bps INTEGER NOT NULL,
                skill_alpha_bps INTEGER NOT NULL,
                execution_mode TEXT NOT NULL,
                exchange_order_id TEXT NOT NULL,
                rationale TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lab_experience (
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
            CREATE TABLE IF NOT EXISTS lab_strategies (
                symbol TEXT PRIMARY KEY,
                family TEXT NOT NULL,
                horizon TEXT NOT NULL DEFAULT '1h',
                min_trend_4h_bps INTEGER NOT NULL,
                min_mom_1h_bps INTEGER NOT NULL,
                rsi_low INTEGER NOT NULL,
                rsi_high INTEGER NOT NULL,
                stop_loss_bps INTEGER NOT NULL,
                take_profit_bps INTEGER NOT NULL,
                max_bear_news_intensity INTEGER NOT NULL,
                min_rel_btc_bps INTEGER NOT NULL DEFAULT -25,
                min_vol_z_bps INTEGER NOT NULL DEFAULT -50,
                max_atr_bps INTEGER NOT NULL DEFAULT 450,
                htf_alignment_required INTEGER NOT NULL DEFAULT 1,
                alloc_bps INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                oos_net_bps INTEGER NOT NULL,
                oos_max_dd_bps INTEGER NOT NULL,
                oos_win_rate_bps INTEGER NOT NULL,
                crc32c_hex TEXT NOT NULL,
                updated_iso TEXT NOT NULL
            );",
        )
        .map_err(|e| format!("failed initializing testnet_lab schema: {e}"))?;

        EvolutionArchive::init_tables(&c)?;

        for alter in [
            "ALTER TABLE lab_strategies ADD COLUMN horizon TEXT NOT NULL DEFAULT '1h'",
            "ALTER TABLE lab_strategies ADD COLUMN min_rel_btc_bps INTEGER NOT NULL DEFAULT -25",
            "ALTER TABLE lab_strategies ADD COLUMN min_vol_z_bps INTEGER NOT NULL DEFAULT -50",
            "ALTER TABLE lab_strategies ADD COLUMN max_atr_bps INTEGER NOT NULL DEFAULT 450",
            "ALTER TABLE lab_strategies ADD COLUMN htf_alignment_required INTEGER NOT NULL DEFAULT 1",
        ] {
            let _ = c.execute(alter, []);
        }

        let defaults = [
            ("start_equity_usd", format!("{START_EQUITY_USD:.4}")),
            ("evolving_cash_usd", format!("{START_EQUITY_USD:.4}")),
            ("evolving_peak_usd", format!("{START_EQUITY_USD:.4}")),
            ("frozen_cash_usd", format!("{START_EQUITY_USD:.4}")),
            ("frozen_peak_usd", format!("{START_EQUITY_USD:.4}")),
            ("synced_testnet_equity_usd", "0.0000".to_string()),
            ("synced_testnet_free_cash_usd", "0.0000".to_string()),
            ("btc_start_px", "0.0".to_string()),
            ("btc_last_px", "0.0".to_string()),
            ("cycles_completed", "0".to_string()),
            ("evolution_generation", "1".to_string()),
            ("real_testnet_orders", "0".to_string()),
            ("last_cycle_iso", String::new()),
            ("last_model_loaded", "Aras AI".to_string()),
            ("last_execution_backend", "awaiting_testnet_key".to_string()),
            ("last_autonomy_mode", "autonomous".to_string()),
            ("last_ai_mode", "autonomous".to_string()),
            ("last_cmm_trained", "false".to_string()),
            ("last_excluded_coins_json", "[]".to_string()),
            ("last_pinned_coins_json", "[]".to_string()),
        ];
        for (k, v) in defaults {
            let _ = c.execute(
                "INSERT OR IGNORE INTO lab_meta (key, val) VALUES (?1, ?2)",
                params![k, v],
            );
        }

        let now = Utc::now().to_rfc3339();
        for (idx, sym) in DEFAULT_COINS.iter().enumerate() {
            let s = default_strategy_for(sym, idx, &now);
            let _ = c.execute(
                "INSERT OR IGNORE INTO lab_strategies
                 (symbol, family, horizon, min_trend_4h_bps, min_mom_1h_bps, rsi_low, rsi_high,
                  stop_loss_bps, take_profit_bps, max_bear_news_intensity, min_rel_btc_bps,
                  min_vol_z_bps, max_atr_bps, htf_alignment_required, alloc_bps,
                  generation, oos_net_bps, oos_max_dd_bps, oos_win_rate_bps, crc32c_hex, updated_iso)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)",
                params![
                    s.symbol,
                    s.family,
                    s.horizon,
                    s.min_trend_4h_bps,
                    s.min_mom_1h_bps,
                    s.rsi_low,
                    s.rsi_high,
                    s.stop_loss_bps,
                    s.take_profit_bps,
                    s.max_bear_news_intensity as i64,
                    s.min_rel_btc_bps,
                    s.min_vol_z_bps,
                    s.max_atr_bps,
                    if s.htf_alignment_required { 1_i64 } else { 0_i64 },
                    s.alloc_bps,
                    s.generation,
                    s.oos_net_bps,
                    s.oos_max_dd_bps,
                    s.oos_win_rate_bps,
                    s.crc32c_hex,
                    s.updated_iso
                ],
            );
        }
        Ok(())
    }

    fn get_meta_f64(&self, c: &Connection, key: &str, default: f64) -> f64 {
        c.query_row("SELECT val FROM lab_meta WHERE key = ?1", params![key], |r| {
            r.get::<_, String>(0)
        })
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default)
    }

    fn get_meta_i64(&self, c: &Connection, key: &str, default: i64) -> i64 {
        c.query_row("SELECT val FROM lab_meta WHERE key = ?1", params![key], |r| {
            r.get::<_, String>(0)
        })
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(default)
    }

    fn get_meta_str(&self, c: &Connection, key: &str, default: &str) -> String {
        c.query_row("SELECT val FROM lab_meta WHERE key = ?1", params![key], |r| {
            r.get::<_, String>(0)
        })
        .unwrap_or_else(|_| default.to_string())
    }

    fn set_meta(&self, c: &Connection, key: &str, val: &str) {
        let _ = c.execute(
            "INSERT OR REPLACE INTO lab_meta (key, val) VALUES (?1, ?2)",
            params![key, val],
        );
    }

    /// Resolves strictly TESTNET credentials (Vault testnet handle or explicit TESTNET env vars).
    /// NEVER reads live mainnet keys.
    pub fn resolve_testnet_keys(vault: &VaultManager) -> Option<(String, String)> {
        if let Ok(Some((k, s))) = vault.get_binance_credentials_for_mode(true) {
            return Some((k, s));
        }
        let k = std::env::var("BINANCE_TESTNET_API_KEY").ok()?;
        let s = std::env::var("BINANCE_TESTNET_API_SECRET").ok()?;
        if !k.trim().is_empty() && !s.trim().is_empty() {
            return Some((k.trim().to_string(), s.trim().to_string()));
        }
        None
    }

    /// Builds the Halal Spot candidate universe, strictly removing `excluded_coins` and any
    /// Shariah RED coin, and prioritizing `pinned_coins` first.
    pub fn resolve_candidate_universe(
        ledger: &LedgerDb,
        ai_mode: &str,
    ) -> (Vec<String>, HashSet<String>, Vec<String>, Vec<String>, usize) {
        let profile = ledger.get_profile().unwrap_or_default();
        let excluded_list: Vec<String> = ledger
            .get_excluded_coins()
            .into_iter()
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect();
        let excluded_set: HashSet<String> = excluded_list.iter().cloned().collect();

        let pinned_list: Vec<String> = ledger
            .get_pinned_coins()
            .into_iter()
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty() && !excluded_set.contains(s))
            .collect();

        let manual_cycle_set: HashSet<String> = profile
            .cycle_coins
            .iter()
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !excluded_set.contains(s))
            .collect();

        let strict_shariah =
            profile.shariah_strictness != "balanced" && profile.shariah_strictness != "majority";
        let audit = ledger.get_shariah_audit().ok();

        let mut red_set: HashSet<String> = HashSet::new();
        let mut all_green: Vec<String> = Vec::new();
        let mut total_shariah_green_count = 0usize;

        if let Some(a) = &audit {
            for t in &a.tokens {
                let sym_u = t.symbol.to_ascii_uppercase();
                let any_source_red = [
                    t.ifg.as_str(),
                    t.cryptohalal.as_str(),
                    t.musaffa.as_str(),
                    t.aaoifi.as_str(),
                ]
                .iter()
                .any(|v| {
                    let u = v.trim().to_ascii_uppercase();
                    u == "RED" || u == "HARAM" || u == "NON-COMPLIANT"
                });
                if t.consensus.eq_ignore_ascii_case("RED") || (strict_shariah && any_source_red) {
                    red_set.insert(sym_u);
                } else if t.consensus.eq_ignore_ascii_case("GREEN") && sym_u.ends_with("USDT") {
                    total_shariah_green_count += 1;
                    all_green.push(sym_u);
                }
            }
        }

        let mut candidates: Vec<String> = Vec::new();
        let push_if_allowed = |list: &mut Vec<String>, sym: &str, max_len: usize| {
            if list.len() >= max_len {
                return;
            }
            let u = sym.trim().to_ascii_uppercase();
            if u.is_empty()
                || !u.ends_with("USDT")
                || red_set.contains(&u)
                || excluded_set.contains(&u)
                || list.contains(&u)
            {
                return;
            }
            let veto = evaluate_pre_trade_veto(
                &PreTradeVetoRequest {
                    symbol: u.clone(),
                    side: "BUY".to_string(),
                    leverage: 1.0,
                    is_short: false,
                    uses_riba: false,
                    price_drop_24h_pct: 0.0,
                },
                &red_set,
            );
            if veto.allowed {
                list.push(u);
            }
        };

        // 1. Prioritize user-pinned Shariah-compliant coins FIRST
        for p in &pinned_list {
            if all_green.is_empty() || all_green.contains(p) || DEFAULT_COINS.contains(&p.as_str()) {
                push_if_allowed(&mut candidates, p, 14);
            }
        }

        // 2. Fill remaining slots according to AI mode (never admitting excluded or RED coins)
        if ai_mode == "manual" {
            for sym in &all_green {
                if manual_cycle_set.is_empty()
                    || manual_cycle_set.contains(sym)
                    || DEFAULT_COINS.contains(&sym.as_str())
                {
                    push_if_allowed(&mut candidates, sym, 14);
                }
            }
        } else {
            for sym in &all_green {
                push_if_allowed(&mut candidates, sym, 12);
            }
        }

        // 3. Ensure core liquid Halal defaults (strictly excluding user-excluded and RED coins!)
        for sym in DEFAULT_COINS {
            push_if_allowed(&mut candidates, sym, 12);
        }

        (
            candidates,
            red_set,
            excluded_list,
            pinned_list,
            total_shariah_green_count,
        )
    }

    /// Runs one complete Practice Lab cycle on live Binance quotes & Testnet:
    /// - Strictly gated on a verified Binance Testnet API key (`awaiting_testnet_key: true` when absent,
    ///   zero fake orders, zero fabricated capital budgets).
    /// - Respects `excluded_coins`, prioritizes `pinned_coins`, and honors `ai_mode`
    ///   (`advisory` = signals only with zero order execution; `manual` = manual limits;
    ///   `autonomous` = dynamic autonomous guardrails).
    /// - Evaluates the active regime's evolved StrategyGenome from SQLite alongside the Frozen Baseline Twin.
    pub async fn run_cycle(
        &self,
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<TestnetLabStatus, String> {
        let now_iso = Utc::now().to_rfc3339();
        let fx_now = brain.cached_fx_or_default();
        let usd_to_aed = *fx_now.rates.get("AED").unwrap_or(&3.6725);
        let testnet_keys = Self::resolve_testnet_keys(vault);
        let profile = ledger.get_profile().unwrap_or_default();
        let ai_mode =
            normalize_ai_mode(&profile.ai_mode, &profile.autonomy_mode, &profile.execution_mode);
        let is_autonomous = ai_mode == "autonomous";
        let is_advisory = ai_mode == "advisory";
        let cmm_trained = brain.cmm_status(ledger).trained;
        let harness_st = brain.harness_status().await;

        let (green_coins, red_set, excluded_list, pinned_list, total_shariah_green_count) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        let excluded_set: HashSet<String> = excluded_list.iter().cloned().collect();

        // Persist latest mode & governance metadata cleanly
        {
            let c = self.conn()?;
            self.set_meta(&c, "last_model_loaded", &harness_st.model);
            self.set_meta(&c, "last_autonomy_mode", &profile.autonomy_mode);
            self.set_meta(&c, "last_ai_mode", &ai_mode);
            self.set_meta(
                &c,
                "last_cmm_trained",
                if cmm_trained { "true" } else { "false" },
            );
            self.set_meta(
                &c,
                "last_excluded_coins_json",
                &serde_json::to_string(&excluded_list).unwrap_or_else(|_| "[]".to_string()),
            );
            self.set_meta(
                &c,
                "last_pinned_coins_json",
                &serde_json::to_string(&pinned_list).unwrap_or_else(|_| "[]".to_string()),
            );
            if testnet_keys.is_none() {
                self.set_meta(&c, "last_execution_backend", "awaiting_testnet_key");
                self.set_meta(&c, "synced_testnet_equity_usd", "0.0000");
                self.set_meta(&c, "synced_testnet_free_cash_usd", "0.0000");
            }
        }

        // Strict API-Key Gate: NEVER trade or invent fake budgets without a verified Testnet key
        if testnet_keys.is_none() {
            let status = self.status_with_context(ledger, vault, usd_to_aed)?;
            let _ = self.persist_status_json(&status);
            return Ok(status);
        }

        // Sync real Testnet capital ceiling from ledger snapshot (never exceed real Testnet equity)
        let synced_total_usd = ledger.get_synced_account_total_usd(usd_to_aed);
        let (acct_snap, _) = read_synced_account_snapshot(ledger, true, usd_to_aed);
        if profile.account_environment.eq_ignore_ascii_case("testnet") && acct_snap.total_usd > 0.0 {
            let c = self.conn()?;
            self.set_meta(
                &c,
                "synced_testnet_equity_usd",
                &format!("{:.4}", acct_snap.total_usd),
            );
            self.set_meta(
                &c,
                "synced_testnet_free_cash_usd",
                &format!("{:.4}", acct_snap.free_cash_usd),
            );
        }
        if synced_total_usd >= MIN_TRADE_USD
            && profile.account_environment.eq_ignore_ascii_case("testnet")
        {
            let clamped_budget = profile
                .practice_budget_usd
                .min(synced_total_usd)
                .max(MIN_TRADE_USD.min(synced_total_usd));
            let _ = self.set_practice_budget_inner(clamped_budget, MIN_TRADE_USD.min(synced_total_usd));
        }

        // 1. Fetch real Binance Spot tickers & multi-timeframe OHLCV candles
        let sym_refs: Vec<&str> = green_coins.iter().map(String::as_str).collect();
        let tickers = fetch_live_tickers(&sym_refs, false).await;
        let ticker_map: HashMap<String, (f64, f64)> = tickers
            .into_iter()
            .map(|t| (t.symbol, (t.price, t.change_24h_pct)))
            .collect();

        let btc_px = ticker_map.get("BTCUSDT").map(|x| x.0).unwrap_or(0.0);
        let btc_candles_1h = fetch_real_1h_klines("BTCUSDT", 240).await;
        let btc_mom_1h_bps = compute_return_bps(&btc_candles_1h, 4);

        // 2. Live sanitized News Radar
        let news = brain.get_live_news_feed(ledger, false).await;

        let mut candles_1h_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        let mut quants: Vec<(QuantSnapshot, NewsSignal)> = Vec::new();
        for sym in &green_coins {
            if excluded_set.contains(sym) || red_set.contains(sym) {
                continue;
            }
            let c1h = if sym == "BTCUSDT" {
                btc_candles_1h.clone()
            } else {
                fetch_real_1h_klines(sym, 240).await
            };
            if c1h.len() < 24 {
                continue;
            }
            let (px, chg24) = ticker_map
                .get(sym)
                .copied()
                .unwrap_or_else(|| (c1h.last().map(|p| p.close).unwrap_or(0.0), 0.0));
            if px <= 0.0 {
                continue;
            }
            let snap = compute_quant_snapshot(sym, px, chg24, &c1h, btc_mom_1h_bps);
            let mut news_sig = aggregate_news_for_symbol(sym, &news.items);
            if news_sig.intensity >= 6 && brain.harness_connected().await {
                if let Ok((cls, _)) = brain
                    .classify_headline_with_4b(sym, &news_sig.headline)
                    .await
                {
                    news_sig.news_type = cls.news_type;
                    news_sig.intensity = cls.intensity;
                    news_sig.decay_hours = cls.decay_hours;
                    news_sig.direction = cls.direction;
                    news_sig.action_bias = cls.action_bias;
                    news_sig.shariah_alert = news_sig.news_type == "shariah_riba_shift"
                        || news_sig.action_bias == "block_coin_shariah";
                    news_sig.reasoning = cls.reasoning;
                }
            }
            candles_1h_map.insert(sym.clone(), c1h);
            quants.push((snap, news_sig));
        }

        // 3. Record cycle heartbeat & BTC buy-and-hold reference
        {
            let c = self.conn()?;
            if btc_px > 0.0 {
                if self.get_meta_f64(&c, "btc_start_px", 0.0) <= 0.0 {
                    self.set_meta(&c, "btc_start_px", &format!("{btc_px:.6}"));
                }
                self.set_meta(&c, "btc_last_px", &format!("{btc_px:.6}"));
            }
            self.set_meta(&c, "last_cycle_iso", &now_iso);
            let cycles = self.get_meta_i64(&c, "cycles_completed", 0) + 1;
            self.set_meta(&c, "cycles_completed", &cycles.to_string());
        }

        let price_lookup: HashMap<String, f64> =
            quants.iter().map(|(q, _)| (q.symbol.clone(), q.price)).collect();
        let snap_lookup: HashMap<String, QuantSnapshot> =
            quants.iter().map(|(q, _)| (q.symbol.clone(), q.clone())).collect();
        let news_lookup: HashMap<String, NewsSignal> =
            quants.iter().map(|(q, n)| (q.symbol.clone(), n.clone())).collect();

        // Compute trained Market Memory (CMM) signals
        let mut cmm_lookup: HashMap<String, CmmStepSignal> = HashMap::new();
        if cmm_trained {
            for (snap, _news_sig) in &quants {
                if let Some(c1h) = candles_1h_map.get(&snap.symbol) {
                    let obs_seq = build_cmm_obs_seq(c1h, &btc_candles_1h);
                    if let Some(sig) = brain.step_cmm_symbol_bars(ledger, &snap.symbol, &obs_seq) {
                        cmm_lookup.insert(snap.symbol.clone(), sig);
                    }
                }
            }
        }

        // Dynamic autonomous risk calibration
        let autonomous_cal = calibrate_from_cycle_data(
            ledger,
            vault,
            &profile.execution_mode,
            total_shariah_green_count.max(green_coins.len()),
            &candles_1h_map,
            &news.items,
            &cmm_lookup,
            usd_to_aed,
        );
        let active_max_coin_pct = if is_autonomous {
            autonomous_cal.dynamic_max_coin_pct.clamp(8.0, 24.0)
        } else {
            profile.max_coin_alloc_pct.clamp(2.0, 50.0)
        };
        let active_reserve_floor_pct = if is_autonomous {
            autonomous_cal.dynamic_cash_reserve_pct.clamp(12.0, 45.0)
        } else {
            profile.reserve_cash_pct.clamp(0.0, 80.0)
        };
        let active_daily_loss_stop_pct = if is_autonomous {
            autonomous_cal.dynamic_daily_loss_stop_pct.clamp(1.5, 4.0)
        } else {
            profile.daily_loss_stop_pct.clamp(0.5, 15.0)
        };
        let active_drawdown_pause_pct = if is_autonomous {
            autonomous_cal.dynamic_max_drawdown_pct.clamp(5.0, 12.0)
        } else {
            profile.max_drawdown_pct.clamp(2.0, 35.0)
        };

        {
            let c = self.conn()?;
            self.set_meta(
                &c,
                "active_drawdown_pause_pct",
                &format!("{active_drawdown_pause_pct:.2}"),
            );
            self.set_meta(
                &c,
                "last_execution_backend",
                if is_advisory {
                    "advisory_signals_only"
                } else {
                    "binance_testnet_live_orders"
                },
            );
        }

        // Load evolved MAP-Elites StrategyGenome archive from SQLite
        let archive = {
            let c = self.conn()?;
            EvolutionArchive::load_from_conn(&c).unwrap_or_default()
        };
        let btc_feats = if !btc_candles_1h.is_empty() {
            compute_causal_features(&CoinMarketBundle {
                symbol: "BTCUSDT".to_string(),
                horizon: "1h".to_string(),
                bars_1h: btc_candles_1h.clone(),
                bars_15m: Vec::new(),
                bars_4h: Vec::new(),
                btc_bars_1h: btc_candles_1h.clone(),
                news_sentiment_score: 0.0,
                cmm_signal: cmm_lookup.get("BTCUSDT").cloned(),
            })
        } else {
            Vec::new()
        };
        let live_regime = classify_market_regime(&btc_feats);
        let active_genome: StrategyGenome = archive
            .niches
            .get(&live_regime)
            .or_else(|| archive.active_champion())
            .map(|c| c.genome.clone())
            .unwrap_or_else(|| frozen_baseline_genome("BTCUSDT", "1h"));
        let frozen_genome = frozen_baseline_genome("BTCUSDT", "1h");

        // Precompute causal live bar evaluation per symbol using evolved genome & frozen twin
        let mut evo_signal_map: HashMap<String, (bool, bool, f64)> = HashMap::new();
        let mut frozen_signal_map: HashMap<String, (bool, bool, f64)> = HashMap::new();
        for (snap, news_sig) in &quants {
            if let Some(c1h) = candles_1h_map.get(&snap.symbol) {
                let b = CoinMarketBundle {
                    symbol: snap.symbol.clone(),
                    horizon: "1h".to_string(),
                    bars_1h: c1h.clone(),
                    bars_15m: Vec::new(),
                    bars_4h: Vec::new(),
                    btc_bars_1h: btc_candles_1h.clone(),
                    news_sentiment_score: news_signal_to_score(news_sig),
                    cmm_signal: cmm_lookup.get(&snap.symbol).cloned(),
                };
                let feats = compute_causal_features(&b);
                if let Some(last_feat) = feats.last() {
                    evo_signal_map.insert(snap.symbol.clone(), active_genome.evaluate_bar(last_feat));
                    frozen_signal_map
                        .insert(snap.symbol.clone(), frozen_genome.evaluate_bar(last_feat));
                }
            }
        }

        // 4. Mark open positions to live market (in advisory mode, mark prices only - zero execution!)
        if !is_advisory {
            self.manage_open_positions(
                &price_lookup,
                &snap_lookup,
                &news_lookup,
                &evo_signal_map,
                btc_px,
                testnet_keys.as_ref(),
                brain,
                is_autonomous && harness_st.connected,
                &now_iso,
            )
            .await?;
        } else {
            let c = self.conn()?;
            for (sym, px) in &price_lookup {
                if *px > 0.0 {
                    let _ = c.execute(
                        "UPDATE lab_positions SET current_px = ?1 WHERE symbol = ?2",
                        params![px, sym],
                    );
                }
            }
        }

        // 5. Evaluate fresh Spot entries (strictly skipped in advisory mode or when paused/daily-stopped)
        let today_utc = Utc::now().format("%Y-%m-%d").to_string();
        let (evo_cash_now, evo_eq_now, evo_open_cnt, daily_stop_hit) = {
            let c = self.conn()?;
            let sum = self.build_track_summary(&c, "evolving")?;
            let eq = sum.equity_usd.max(1.0);
            let stored_day = self.get_meta_str(&c, "evolving_day_utc", "");
            let day_start = if stored_day != today_utc {
                self.set_meta(&c, "evolving_day_utc", &today_utc);
                self.set_meta(&c, "evolving_day_start_usd", &format!("{eq:.4}"));
                eq
            } else {
                self.get_meta_f64(&c, "evolving_day_start_usd", eq).max(1.0)
            };
            let day_loss_pct = ((day_start - eq) / day_start) * 100.0;
            (
                sum.cash_usd,
                eq,
                sum.open_positions,
                day_loss_pct >= active_daily_loss_stop_pct,
            )
        };

        // Prioritize pinned coins, then highest fee-adjusted net edge
        let pinned_set: HashSet<String> = pinned_list.iter().cloned().collect();
        quants.sort_by(|a, b| {
            let pa = pinned_set.contains(&a.0.symbol);
            let pb = pinned_set.contains(&b.0.symbol);
            pb.cmp(&pa).then_with(|| b.0.net_edge_bps.cmp(&a.0.net_edge_bps))
        });

        let mut llm_evals_this_cycle = 0usize;
        if !is_advisory {
            for (snap, news_sig) in &quants {
                // Hard user exclusion check: NEVER buy excluded coins!
                if excluded_set.contains(&snap.symbol) {
                    continue;
                }
                // Layer 1 immutable Shariah Pre-Trade Veto
                let veto = evaluate_pre_trade_veto(
                    &PreTradeVetoRequest {
                        symbol: snap.symbol.clone(),
                        side: "BUY".to_string(),
                        leverage: 1.0,
                        is_short: false,
                        uses_riba: false,
                        price_drop_24h_pct: snap.change_24h_pct,
                    },
                    &red_set,
                );
                if !veto.allowed {
                    continue;
                }

                // Track 1: Frozen Baseline Twin (immutable Gen-1 expression tree, zero evolution)
                let (frozen_fires, _, frozen_size_frac) = frozen_signal_map
                    .get(&snap.symbol)
                    .copied()
                    .unwrap_or((false, false, 0.5));
                if DEFAULT_COINS.contains(&snap.symbol.as_str()) && frozen_fires {
                    let f_sl = ((snap.atr_14_bps as f64) * frozen_genome.risk.stop_loss_atr_mult)
                        .clamp(100.0, 500.0)
                        .round() as i64;
                    let f_tp = ((snap.atr_14_bps as f64) * frozen_genome.risk.trailing_tp_atr_mult)
                        .max((f_sl as f64) * 1.4)
                        .clamp(200.0, 1400.0)
                        .round() as i64;
                    let f_alloc =
                        ((frozen_genome.risk.max_alloc_bps as f64) * frozen_size_frac).round() as i64;
                    self.try_open_position(
                        "frozen",
                        snap,
                        "frozen_gen1_baseline",
                        "neutral_range",
                        f_alloc.clamp(400, 1400),
                        f_sl,
                        f_tp,
                        RESERVE_FLOOR_PCT,
                        MAX_COIN_ALLOC_PCT,
                        MAX_DRAWDOWN_PAUSE_PCT,
                        false,
                        "Scale out 50% at halfway target and trail stop above breakeven.",
                        "Exit cleanly at hard Spot stop-loss.",
                        "Static Gen-1 baseline rule (null control).",
                        btc_px,
                        None,
                        &now_iso,
                    )
                    .await?;
                }

                // Track 2: Self-Evolving Spot Strategy + Aras AI
                if profile.bot_paused || daily_stop_hit {
                    continue;
                }
                if news_sig.shariah_alert || news_sig.action_bias == "block_coin_shariah" {
                    continue;
                }
                let cmm_sig = cmm_lookup.get(&snap.symbol);
                if cmm_sig
                    .map(|cs| cs.trained && cs.risk_off_score >= 0.68)
                    .unwrap_or(false)
                {
                    continue;
                }

                let (evo_entry_fires, _, evo_size_frac) = evo_signal_map
                    .get(&snap.symbol)
                    .copied()
                    .unwrap_or((false, false, 0.5));
                let cmm_bull_confirm = cmm_sig
                    .map(|cs| {
                        cs.trained
                            && cs.bull_edge_prob >= 0.64
                            && cs.risk_off_score < 0.30
                            && snap.net_edge_bps >= 20
                    })
                    .unwrap_or(false);

                if !evo_entry_fires && !cmm_bull_confirm {
                    continue;
                }

                let evo_sl_bps = ((snap.atr_14_bps as f64) * active_genome.risk.stop_loss_atr_mult)
                    .clamp(100.0, 550.0)
                    .round() as i64;
                let evo_tp_bps = ((snap.atr_14_bps as f64) * active_genome.risk.trailing_tp_atr_mult)
                    .max((evo_sl_bps as f64) * 1.4)
                    .clamp(220.0, 1600.0)
                    .round() as i64;
                let evo_alloc_bps = ((active_genome.risk.max_alloc_bps as f64) * evo_size_frac)
                    .round() as i64;

                let (pos_lessons, neg_lessons) =
                    self.relevant_valet_lessons(&snap.symbol, &news_sig.news_type, 2, 2)?;
                let lesson_ctx = format_valet_lessons_context(&pos_lessons, &neg_lessons);
                let cmm_ctx = match cmm_lookup.get(&snap.symbol) {
                    Some(cs) => format!(
                        " | MarketMemory(bull={:.2}, vol={:.2}, risk_off={:.2}, conv={:+.2})",
                        cs.bull_edge_prob, cs.vol_regime, cs.risk_off_score, cs.conviction
                    ),
                    None => String::new(),
                };

                let max_cap_pct = active_max_coin_pct;
                let dd_cap_pct = active_drawdown_pause_pct;

                let (should_buy, alloc_bps, reserve_floor_pct, sl_bps, tp_bps, up_plan, down_plan, rationale) =
                    if harness_st.connected && llm_evals_this_cycle < 4 {
                        llm_evals_this_cycle += 1;
                        let cash_pct_now = (evo_cash_now / evo_eq_now) * 100.0;
                        let prompt = format!(
                            "[LIVE_CONTEXT: mode={}, regime={}, symbol={}, price={:.4}, shariah=COMPLIANT, \
                             portfolio_equity=${:.2}, free_cash=${:.2} ({:.1}%), open_positions={}, \
                             evolved_rule_gen={}, quant_net_edge_bps={}, trend_1d_bps={}, trend_4h_bps={}, \
                             mom_1h_bps={}, rsi_14={:.1}, atr_14_bps={}, rel_btc_bps={}, \
                             spot_fee_bps=20, news_type={}, news_direction={}, news_intensity={}/10, \
                             max_coin_cap_bps={}, min_cash_reserve_bps={}{}]\n\
                             Lessons: {}\n\
                             Decide BUY_SPOT or WAIT_CASH, target_reserve_bps, alloc_bps, stop_loss_bps, take_profit_bps, and next moves.",
                            if is_autonomous { "AUTONOMOUS_MANAGER" } else { "MANUAL_LIMITS" },
                            autonomous_cal.regime,
                            snap.symbol,
                            snap.price,
                            evo_eq_now,
                            evo_cash_now,
                            cash_pct_now,
                            evo_open_cnt,
                            active_genome.generation,
                            snap.net_edge_bps,
                            snap.trend_1d_bps,
                            snap.trend_4h_bps,
                            snap.mom_1h_bps,
                            snap.rsi_14,
                            snap.atr_14_bps,
                            snap.rel_btc_bps,
                            news_sig.news_type,
                            news_sig.direction,
                            news_sig.intensity,
                            (max_cap_pct * 100.0) as i64,
                            (active_reserve_floor_pct * 100.0) as i64,
                            cmm_ctx,
                            lesson_ctx
                        );
                        match brain
                            .propose_trade_plan_with_4b(&prompt, (max_cap_pct * 100.0) as i64)
                            .await
                        {
                            Ok(plan) => {
                                let buy = plan.action == "BUY_SPOT" && plan.alloc_bps >= 300;
                                let sl = plan.stop_loss_bps.clamp(100, 650);
                                let tp = plan.take_profit_bps.max(sl + 120).clamp(240, 2000);
                                let alloc = plan.alloc_bps.clamp(300, (max_cap_pct * 100.0) as i64);
                                let res_pct = if is_autonomous {
                                    ((plan.target_reserve_bps as f64) / 100.0)
                                        .clamp(12.0, 90.0)
                                        .max(active_reserve_floor_pct)
                                } else {
                                    active_reserve_floor_pct
                                };
                                (
                                    buy,
                                    alloc,
                                    res_pct,
                                    sl,
                                    tp,
                                    plan.next_move_if_up,
                                    plan.next_move_if_down,
                                    format!(
                                        "[Aras {} Gen {}] {}",
                                        if is_autonomous { "Autonomous" } else { "Manual-Capped" },
                                        active_genome.generation,
                                        plan.rationale
                                    ),
                                )
                            }
                            Err(_) => (
                                evo_entry_fires,
                                evo_alloc_bps.clamp(350, (max_cap_pct * 100.0) as i64),
                                active_reserve_floor_pct,
                                evo_sl_bps,
                                evo_tp_bps,
                                "Scale out 50% at halfway target and trail stop above breakeven."
                                    .to_string(),
                                "Exit cleanly at adaptive volatility stop-loss.".to_string(),
                                format!(
                                    "Evolved Gen {} {} rule triggered on live Spot candles ({} regime).",
                                    active_genome.generation,
                                    snap.symbol,
                                    live_regime.display_label()
                                ),
                            ),
                        }
                    } else {
                        (
                            evo_entry_fires,
                            evo_alloc_bps.clamp(350, (max_cap_pct * 100.0) as i64),
                            active_reserve_floor_pct,
                            evo_sl_bps,
                            evo_tp_bps,
                            "Scale out 50% at halfway target and trail stop above breakeven."
                                .to_string(),
                            "Exit cleanly at adaptive volatility stop-loss.".to_string(),
                            format!(
                                "Evolved Gen {} {} rule triggered on live Spot candles ({} regime).",
                                active_genome.generation,
                                snap.symbol,
                                live_regime.display_label()
                            ),
                        )
                    };

                if should_buy {
                    self.try_open_position(
                        "evolving",
                        snap,
                        &format!("evolved_gen_{}", active_genome.generation),
                        &news_sig.news_type,
                        alloc_bps,
                        sl_bps,
                        tp_bps,
                        reserve_floor_pct,
                        max_cap_pct,
                        dd_cap_pct,
                        is_autonomous,
                        &up_plan,
                        &down_plan,
                        &rationale,
                        btc_px,
                        testnet_keys.as_ref(),
                        &now_iso,
                    )
                    .await?;
                }
            }
        }

        // 6. Periodic real purged walk-forward GP + MAP-Elites evolution (first cycle or every 12 cycles)
        let cycles_now = {
            let c = self.conn()?;
            self.get_meta_i64(&c, "cycles_completed", 0)
        };
        if cycles_now == 1 || cycles_now % 12 == 0 {
            let _ = self
                .run_evolution_on_fetched_candles(
                    &candles_1h_map,
                    &btc_candles_1h,
                    &news_lookup,
                    &cmm_lookup,
                    &red_set,
                    &excluded_set,
                )
                .await;
        }

        let status = self.status_with_context(ledger, vault, usd_to_aed)?;
        let _ = self.persist_status_json(&status);
        Ok(status)
    }

    /// Runs a complete real-data multi-timeframe evolution pass (read-only market research, safe
    /// even before connecting a Testnet key, zero synthetic candles fabricated if offline).
    pub async fn run_evolution_pass(
        &self,
        ledger: &LedgerDb,
        _vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<EvolutionRunReport, String> {
        let profile = ledger.get_profile().unwrap_or_default();
        let ai_mode =
            normalize_ai_mode(&profile.ai_mode, &profile.autonomy_mode, &profile.execution_mode);
        let (green_coins, red_set, excluded_list, _pinned_list, _) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        let excluded_set: HashSet<String> = excluded_list.into_iter().collect();

        let news = brain.get_live_news_feed(ledger, false).await;
        let btc_1h = fetch_real_1h_klines("BTCUSDT", 240).await;
        let cmm_trained = brain.cmm_status(ledger).trained;

        let mut bundles: Vec<CoinMarketBundle> = Vec::new();
        for sym in green_coins.iter().take(6) {
            if excluded_set.contains(sym) || red_set.contains(sym) {
                continue;
            }
            let bars_1h = if sym == "BTCUSDT" {
                btc_1h.clone()
            } else {
                fetch_real_1h_klines(sym, 240).await
            };
            if bars_1h.len() < MIN_REAL_BARS_FOR_WF {
                continue;
            }
            let bars_15m = fetch_spot_candles_ohlcv(sym, "1D", false).await;
            let bars_4h = fetch_spot_candles_ohlcv(sym, "1M", false).await;
            let news_sig = aggregate_news_for_symbol(sym, &news.items);
            let cmm_sig = if cmm_trained {
                let obs = build_cmm_obs_seq(&bars_1h, &btc_1h);
                brain.step_cmm_symbol_bars(ledger, sym, &obs)
            } else {
                None
            };
            bundles.push(CoinMarketBundle {
                symbol: sym.clone(),
                horizon: "1h".to_string(),
                bars_1h,
                bars_15m,
                bars_4h,
                btc_bars_1h: btc_1h.clone(),
                news_sentiment_score: news_signal_to_score(&news_sig),
                cmm_signal: cmm_sig,
            });
        }

        let c = self.conn()?;
        let mut archive = EvolutionArchive::load_from_conn(&c)?;
        let salt = (archive.generation as u64)
            .wrapping_mul(31)
            .wrapping_add(bundles.len() as u64);
        let mut rng = DeterministicRng::from_entropy(salt);
        let cfg = EvolutionConfig::default();
        let report = evolve_archive_on_bundles(&mut archive, &bundles, &red_set, &cfg, &mut rng);

        archive.save_to_conn(&c)?;
        self.set_meta(&c, "evolution_generation", &archive.generation.to_string());
        self.sync_legacy_strategies_from_archive(&c, &archive);
        Ok(report)
    }

    async fn run_evolution_on_fetched_candles(
        &self,
        candles_1h_map: &HashMap<String, Vec<CandlePoint>>,
        btc_1h: &[CandlePoint],
        news_lookup: &HashMap<String, NewsSignal>,
        cmm_lookup: &HashMap<String, CmmStepSignal>,
        red_set: &HashSet<String>,
        excluded_set: &HashSet<String>,
    ) -> Result<EvolutionRunReport, String> {
        let mut bundles: Vec<CoinMarketBundle> = Vec::new();
        for (sym, bars_1h) in candles_1h_map {
            if excluded_set.contains(sym) || red_set.contains(sym) || bars_1h.len() < MIN_REAL_BARS_FOR_WF {
                continue;
            }
            if bundles.len() >= 6 {
                break;
            }
            let news_score = news_lookup
                .get(sym)
                .map(news_signal_to_score)
                .unwrap_or(0.0);
            bundles.push(CoinMarketBundle {
                symbol: sym.clone(),
                horizon: "1h".to_string(),
                bars_1h: bars_1h.clone(),
                bars_15m: Vec::new(),
                bars_4h: Vec::new(),
                btc_bars_1h: btc_1h.to_vec(),
                news_sentiment_score: news_score,
                cmm_signal: cmm_lookup.get(sym).cloned(),
            });
        }

        let c = self.conn()?;
        let mut archive = EvolutionArchive::load_from_conn(&c)?;
        let mut rng = DeterministicRng::from_entropy((archive.generation as u64).wrapping_add(17));
        let cfg = EvolutionConfig::default();
        let report = evolve_archive_on_bundles(&mut archive, &bundles, red_set, &cfg, &mut rng);
        archive.save_to_conn(&c)?;
        self.set_meta(&c, "evolution_generation", &archive.generation.to_string());
        self.sync_legacy_strategies_from_archive(&c, &archive);
        Ok(report)
    }

    fn sync_legacy_strategies_from_archive(&self, c: &Connection, archive: &EvolutionArchive) {
        let Some(champ) = archive.active_champion() else {
            return;
        };
        let now = Utc::now().to_rfc3339();
        let sl_bps = (champ.genome.risk.stop_loss_atr_mult * 100.0).clamp(100.0, 500.0) as i64;
        let tp_bps = (champ.genome.risk.trailing_tp_atr_mult * 100.0)
            .max((sl_bps as f64) * 1.4)
            .clamp(200.0, 1600.0) as i64;
        let _ = c.execute(
            "UPDATE lab_strategies SET family=?1, horizon=?2, stop_loss_bps=?3, take_profit_bps=?4,
             alloc_bps=?5, generation=?6, oos_net_bps=?7, oos_max_dd_bps=?8, oos_win_rate_bps=?9,
             crc32c_hex=?10, updated_iso=?11",
            params![
                format!("evolved_{}", champ.niche.key()),
                champ.genome.horizon,
                sl_bps,
                tp_bps,
                champ.genome.risk.max_alloc_bps,
                champ.genome.generation,
                champ.metrics.oos_net_return_bps,
                champ.metrics.max_drawdown_bps,
                champ.metrics.win_rate_bps,
                champ.crc32c_hex,
                now
            ],
        );
    }

    /// Backward-compatible OOS strategy evolution entrypoint delegating directly to the real
    /// GP + 3x3 regime archive + purged walk-forward + shuffled-signal null control engine.
    pub fn evolve_strategies_oos(
        &self,
        candles_by_sym: &HashMap<String, Vec<CandlePoint>>,
        _now_iso: &str,
    ) -> Result<u64, String> {
        let btc_bars = candles_by_sym.get("BTCUSDT").cloned().unwrap_or_default();
        let mut bundles: Vec<CoinMarketBundle> = Vec::new();
        for (sym, bars) in candles_by_sym {
            if bars.len() < MIN_REAL_BARS_FOR_WF {
                continue;
            }
            bundles.push(CoinMarketBundle {
                symbol: sym.clone(),
                horizon: "1h".to_string(),
                bars_1h: bars.clone(),
                bars_15m: Vec::new(),
                bars_4h: Vec::new(),
                btc_bars_1h: if btc_bars.is_empty() {
                    bars.clone()
                } else {
                    btc_bars.clone()
                },
                news_sentiment_score: 0.0,
                cmm_signal: None,
            });
        }
        let c = self.conn()?;
        let mut archive = EvolutionArchive::load_from_conn(&c)?;
        let mut rng = DeterministicRng::from_entropy((archive.generation as u64).wrapping_add(29));
        let cfg = EvolutionConfig::default();
        let report =
            evolve_archive_on_bundles(&mut archive, &bundles, &HashSet::new(), &cfg, &mut rng);
        archive.save_to_conn(&c)?;
        self.set_meta(&c, "evolution_generation", &archive.generation.to_string());
        self.sync_legacy_strategies_from_archive(&c, &archive);
        Ok(report.promoted_count)
    }

    #[allow(clippy::too_many_arguments)]
    async fn manage_open_positions(
        &self,
        prices: &HashMap<String, f64>,
        snaps: &HashMap<String, QuantSnapshot>,
        news_map: &HashMap<String, NewsSignal>,
        evo_signals: &HashMap<String, (bool, bool, f64)>,
        btc_px: f64,
        testnet_keys: Option<&(String, String)>,
        brain: &BrainEngine,
        autonomous_ai_active: bool,
        now_iso: &str,
    ) -> Result<(), String> {
        let positions = self.list_positions(None)?;
        for pos in positions {
            let Some(&cur_px) = prices.get(&pos.symbol) else {
                continue;
            };
            if cur_px <= 0.0 || pos.entry_px <= 0.0 {
                continue;
            }

            {
                let c = self.conn()?;
                let _ = c.execute(
                    "UPDATE lab_positions SET current_px = ?1 WHERE track = ?2 AND symbol = ?3",
                    params![cur_px, pos.track, pos.symbol],
                );
            }

            let gross_bps = (((cur_px - pos.entry_px) / pos.entry_px) * 10_000.0).round() as i64;
            let net_bps = gross_bps - SPOT_ROUNDTRIP_FEE_BPS;
            let btc_beta_bps = if pos.entry_btc_px > 0.0 && btc_px > 0.0 {
                (((btc_px - pos.entry_btc_px) / pos.entry_btc_px) * 10_000.0).round() as i64
            } else {
                0
            };

            let news_exit = pos.track == "evolving"
                && news_map
                    .get(&pos.symbol)
                    .map(|n| n.shariah_alert || (n.direction == "bearish" && n.intensity >= 9))
                    .unwrap_or(false);
            let evo_early_exit = pos.track == "evolving"
                && evo_signals
                    .get(&pos.symbol)
                    .map(|&(_, exit_fires, _)| exit_fires)
                    .unwrap_or(false)
                && gross_bps > 30;

            let mut ai_force_exit_reason: Option<String> = None;
            let mut ai_trim_pct: Option<(i64, String)> = None;
            if pos.track == "evolving" && autonomous_ai_active && !news_exit {
                let snap_line = snaps
                    .get(&pos.symbol)
                    .map(|s| {
                        format!(
                            "trend_4h={}bps, mom_1h={}bps, rsi={:.1}, rel_btc={}bps",
                            s.trend_4h_bps, s.mom_1h_bps, s.rsi_14, s.rel_btc_bps
                        )
                    })
                    .unwrap_or_else(|| "quant=unavailable".to_string());
                let news_line = news_map
                    .get(&pos.symbol)
                    .map(|n| format!("{}({}/10 {})", n.news_type, n.intensity, n.direction))
                    .unwrap_or_else(|| "calm".to_string());
                let (pos_l, neg_l) = self
                    .relevant_valet_lessons(&pos.symbol, &pos.news_regime, 1, 1)
                    .unwrap_or_default();
                let mem_line = format_valet_lessons_context(&pos_l, &neg_l);
                let prompt = format!(
                    "[OPEN_SPOT_POSITION: symbol={}, entry={:.4}, current={:.4}, gross_bps={:+}, \
                     net_bps={:+}, btc_beta_bps={:+}, stop_loss_bps={}, take_profit_bps={}, \
                     scaled_half={}, {}, news={}]\n\
                     Lessons: {}\n\
                     Decide HOLD, TRIM (with trim_pct 20..75), EXIT_SPOT, or TRAIL_TIGHT (new_stop_loss_bps).",
                    pos.symbol,
                    pos.entry_px,
                    cur_px,
                    gross_bps,
                    net_bps,
                    btc_beta_bps,
                    pos.stop_loss_bps,
                    pos.take_profit_bps,
                    pos.scaled_half,
                    snap_line,
                    news_line,
                    mem_line
                );
                if let Ok(dec) = brain.propose_position_decision_with_4b(&prompt).await {
                    match dec.action.as_str() {
                        "EXIT_SPOT" => {
                            ai_force_exit_reason =
                                Some(format!("[Aras Autonomous Exit] {}", dec.rationale));
                        }
                        "TRIM" if !pos.scaled_half && dec.trim_pct >= 20 && dec.trim_pct <= 75 => {
                            ai_trim_pct = Some((
                                dec.trim_pct,
                                format!("[Aras Autonomous Trim {}%] {}", dec.trim_pct, dec.rationale),
                            ));
                        }
                        "TRAIL_TIGHT" => {
                            let new_sl = dec.new_stop_loss_bps.clamp(-400, pos.stop_loss_bps);
                            if let Ok(c) = self.conn() {
                                let _ = c.execute(
                                    "UPDATE lab_positions SET stop_loss_bps = ?1 WHERE track = ?2 AND symbol = ?3",
                                    params![new_sl, pos.track, pos.symbol],
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }

            let trigger_trim = if let Some((pct, ref rsn)) = ai_trim_pct {
                Some(((pct as f64 / 100.0).clamp(0.2, 0.75), rsn.clone()))
            } else if (!autonomous_ai_active || pos.track != "evolving")
                && !pos.scaled_half
                && gross_bps >= (pos.take_profit_bps * 55) / 100
                && pos.qty > 0.0
            {
                Some((
                    0.5,
                    "Scaled out 50% at halfway target and moved stop to breakeven (+25 bps)."
                        .to_string(),
                ))
            } else {
                None
            };

            if let Some((trim_frac, trim_reason)) = trigger_trim {
                let sell_qty = pos.qty * trim_frac;
                let proceeds =
                    sell_qty * cur_px * (1.0 - (SPOT_ROUNDTRIP_FEE_BPS as f64 / 20_000.0));
                let (exec_mode, order_id) = if pos.track == "evolving" {
                    self.submit_testnet_if_ready(
                        testnet_keys,
                        &pos.symbol,
                        "SELL",
                        None,
                        Some(sell_qty),
                        "SBTA_SCALE",
                    )
                    .await
                } else {
                    ("frozen_sim".to_string(), format!("FRZ-{}", Utc::now().timestamp()))
                };

                let c = self.conn()?;
                let cash_key = if pos.track == "evolving" {
                    "evolving_cash_usd"
                } else {
                    "frozen_cash_usd"
                };
                let cash = self.get_meta_f64(&c, cash_key, START_EQUITY_USD) + proceeds;
                self.set_meta(&c, cash_key, &format!("{cash:.4}"));
                let _ = c.execute(
                    "UPDATE lab_positions SET qty = ?1, cost_usd = ?2, scaled_half = 1, stop_loss_bps = -25
                     WHERE track = ?3 AND symbol = ?4",
                    params![
                        pos.qty - sell_qty,
                        pos.cost_usd * (1.0 - trim_frac),
                        pos.track,
                        pos.symbol
                    ],
                );
                let (alpha_bps, _) = compute_skill_alpha_bps(net_bps, btc_beta_bps);
                let _ = c.execute(
                    "INSERT INTO lab_trades (ts_iso, track, symbol, side, qty, price, notional_usd,
                     net_bps, btc_beta_bps, skill_alpha_bps, execution_mode, exchange_order_id, rationale)
                     VALUES (?1,?2,?3,'SELL_50',?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                    params![
                        now_iso,
                        pos.track,
                        pos.symbol,
                        sell_qty,
                        cur_px,
                        proceeds,
                        net_bps,
                        btc_beta_bps,
                        alpha_bps,
                        exec_mode,
                        order_id,
                        trim_reason
                    ],
                );
                continue;
            }

            let hit_stop = gross_bps <= -pos.stop_loss_bps;
            let hit_tp = gross_bps >= pos.take_profit_bps;
            if hit_stop || hit_tp || news_exit || evo_early_exit || ai_force_exit_reason.is_some() {
                let exit_reason = if news_exit {
                    "Protective exit triggered by Shariah or high-impact negative news shock."
                        .to_string()
                } else if let Some(rsn) = ai_force_exit_reason {
                    rsn
                } else if evo_early_exit {
                    "Evolved exit rule locked in gains as momentum cooled.".to_string()
                } else if hit_tp {
                    "Full take-profit target reached net of 20 bps Binance Spot fees.".to_string()
                } else {
                    "Hard Spot stop-loss respected to protect capital.".to_string()
                };
                let proceeds =
                    pos.qty * cur_px * (1.0 - (SPOT_ROUNDTRIP_FEE_BPS as f64 / 20_000.0));
                let (exec_mode, order_id) = if pos.track == "evolving" {
                    self.submit_testnet_if_ready(
                        testnet_keys,
                        &pos.symbol,
                        "SELL",
                        None,
                        Some(pos.qty),
                        "SBTA_EXIT",
                    )
                    .await
                } else {
                    ("frozen_sim".to_string(), format!("FRZ-{}", Utc::now().timestamp()))
                };

                let (alpha_bps, verdict) = compute_skill_alpha_bps(net_bps, btc_beta_bps);
                let c = self.conn()?;
                let cash_key = if pos.track == "evolving" {
                    "evolving_cash_usd"
                } else {
                    "frozen_cash_usd"
                };
                let cash = self.get_meta_f64(&c, cash_key, START_EQUITY_USD) + proceeds;
                self.set_meta(&c, cash_key, &format!("{cash:.4}"));
                let _ = c.execute(
                    "DELETE FROM lab_positions WHERE track = ?1 AND symbol = ?2",
                    params![pos.track, pos.symbol],
                );
                let _ = c.execute(
                    "INSERT INTO lab_trades (ts_iso, track, symbol, side, qty, price, notional_usd,
                     net_bps, btc_beta_bps, skill_alpha_bps, execution_mode, exchange_order_id, rationale)
                     VALUES (?1,?2,?3,'SELL',?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                    params![
                        now_iso,
                        pos.track,
                        pos.symbol,
                        pos.qty,
                        cur_px,
                        proceeds,
                        net_bps,
                        btc_beta_bps,
                        alpha_bps,
                        exec_mode,
                        order_id,
                        exit_reason
                    ],
                );

                if pos.track == "evolving" {
                    let lesson = match verdict {
                        "GENUINE_EDGE" => format!(
                            "{} beat BTC by {:+}bps under {}; preserve entry confirmation.",
                            pos.symbol, alpha_bps, pos.news_regime
                        ),
                        "STRATEGY_FLAW" => format!(
                            "{} lagged BTC by {}bps under {}; tighten volatility and news gate.",
                            pos.symbol, alpha_bps, pos.news_regime
                        ),
                        _ => format!(
                            "{} move ({:+}bps) tracked BTC ({:+}bps); avoid overfitting to broad market beta.",
                            pos.symbol, net_bps, btc_beta_bps
                        ),
                    };
                    let _ = c.execute(
                        "INSERT INTO lab_experience (ts_iso, symbol, news_regime, algo_family,
                         trade_net_bps, btc_beta_bps, skill_alpha_bps, verdict, lesson)
                         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                        params![
                            now_iso,
                            pos.symbol,
                            pos.news_regime,
                            pos.algo_family,
                            net_bps,
                            btc_beta_bps,
                            alpha_bps,
                            verdict,
                            lesson
                        ],
                    );
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_open_position(
        &self,
        track: &str,
        snap: &QuantSnapshot,
        family: &str,
        news_regime: &str,
        alloc_bps: i64,
        stop_loss_bps: i64,
        take_profit_bps: i64,
        reserve_floor_pct: f64,
        max_coin_alloc_pct: f64,
        max_drawdown_pause_pct: f64,
        use_direct_alloc: bool,
        next_up: &str,
        next_down: &str,
        rationale: &str,
        btc_px: f64,
        testnet_keys: Option<&(String, String)>,
        now_iso: &str,
    ) -> Result<(), String> {
        let (cash, equity, peak, already_open) = {
            let c = self.conn()?;
            let cash_key = if track == "evolving" {
                "evolving_cash_usd"
            } else {
                "frozen_cash_usd"
            };
            let peak_key = if track == "evolving" {
                "evolving_peak_usd"
            } else {
                "frozen_peak_usd"
            };
            let cash = self.get_meta_f64(&c, cash_key, START_EQUITY_USD);
            let peak = self.get_meta_f64(&c, peak_key, START_EQUITY_USD);
            let exists: i64 = c
                .query_row(
                    "SELECT COUNT(*) FROM lab_positions WHERE track = ?1 AND symbol = ?2",
                    params![track, snap.symbol],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let holdings: f64 = c
                .query_row(
                    "SELECT COALESCE(SUM(qty * current_px), 0.0) FROM lab_positions WHERE track = ?1",
                    params![track],
                    |r| r.get(0),
                )
                .unwrap_or(0.0);
            let eq = cash + holdings;
            if eq > peak {
                self.set_meta(&c, peak_key, &format!("{eq:.4}"));
            }
            (cash, eq, peak.max(eq), exists > 0)
        };

        if already_open || snap.price <= 0.0 {
            return Ok(());
        }

        let dd_pct = if peak > 0.0 {
            ((peak - equity) / peak) * 100.0
        } else {
            0.0
        };
        if dd_pct >= max_drawdown_pause_pct {
            return Ok(());
        }

        let reserve_min = equity * (reserve_floor_pct.clamp(0.0, 90.0) / 100.0);
        let spendable = (cash - reserve_min).max(0.0);
        let cap_pct = ((alloc_bps as f64) / 100.0).clamp(3.0, max_coin_alloc_pct.clamp(3.0, 50.0));
        let desired_size = if use_direct_alloc {
            ((equity * (cap_pct / 100.0)) * 100.0).round() / 100.0
        } else {
            let sized = compute_risk_capped_spot_size(
                equity,
                1.0,
                (stop_loss_bps as f64) / 100.0,
                cap_pct,
            );
            sized.final_spot_size
        };
        let notional = desired_size.min(spendable);
        if notional < MIN_TRADE_USD {
            return Ok(());
        }

        let (exec_mode, order_id, fill_px, fill_qty, spent_usd) = if track == "evolving" {
            let Some((ak, sk)) = testnet_keys else {
                // Hard fail-closed API-key gate: never execute or fake fills without Testnet key
                return Ok(());
            };
            let cid = format!("SBTA_BUY_{}", Utc::now().timestamp_millis() % 1_000_000);
            match place_testnet_spot_order(ak, sk, &snap.symbol, "BUY", Some(notional), None, &cid)
                .await
            {
                Ok(rec) if rec.ok && rec.executed_qty > 0.0 => {
                    let c = self.conn()?;
                    let n = self.get_meta_i64(&c, "real_testnet_orders", 0) + 1;
                    self.set_meta(&c, "real_testnet_orders", &n.to_string());
                    (
                        "binance_testnet_real".to_string(),
                        format!("TESTNET-{}", rec.order_id),
                        if rec.avg_fill_price > 0.0 {
                            rec.avg_fill_price
                        } else {
                            snap.price
                        },
                        rec.executed_qty,
                        if rec.cummulative_quote_qty > 0.0 {
                            rec.cummulative_quote_qty
                        } else {
                            notional
                        },
                    )
                }
                _ => {
                    // Testnet order rejected or temporarily unreachable: do NOT invent fake fill
                    return Ok(());
                }
            }
        } else {
            let fee_mult = 1.0 - (SPOT_ROUNDTRIP_FEE_BPS as f64 / 20_000.0);
            (
                "frozen_sim".to_string(),
                format!("FRZ-{}", Utc::now().timestamp()),
                snap.price,
                (notional * fee_mult) / snap.price,
                notional,
            )
        };

        let c = self.conn()?;
        let cash_key = if track == "evolving" {
            "evolving_cash_usd"
        } else {
            "frozen_cash_usd"
        };
        let new_cash = (cash - spent_usd).max(0.0);
        self.set_meta(&c, cash_key, &format!("{new_cash:.4}"));
        let _ = c.execute(
            "INSERT OR REPLACE INTO lab_positions
             (track, symbol, qty, entry_px, current_px, cost_usd, stop_loss_bps, take_profit_bps,
              scaled_half, entry_btc_px, algo_family, news_regime, next_move_if_up, next_move_if_down, opened_iso)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,0,?9,?10,?11,?12,?13,?14)",
            params![
                track,
                snap.symbol,
                fill_qty,
                fill_px,
                fill_px,
                spent_usd,
                stop_loss_bps,
                take_profit_bps,
                btc_px,
                family,
                news_regime,
                next_up,
                next_down,
                now_iso
            ],
        );
        let _ = c.execute(
            "INSERT INTO lab_trades (ts_iso, track, symbol, side, qty, price, notional_usd,
             net_bps, btc_beta_bps, skill_alpha_bps, execution_mode, exchange_order_id, rationale)
             VALUES (?1,?2,?3,'BUY',?4,?5,?6,0,0,0,?7,?8,?9)",
            params![
                now_iso,
                track,
                snap.symbol,
                fill_qty,
                fill_px,
                spent_usd,
                exec_mode,
                order_id,
                rationale
            ],
        );
        Ok(())
    }

    async fn submit_testnet_if_ready(
        &self,
        keys: Option<&(String, String)>,
        symbol: &str,
        side: &str,
        quote_qty: Option<f64>,
        base_qty: Option<f64>,
        prefix: &str,
    ) -> (String, String) {
        if let Some((ak, sk)) = keys {
            let cid = format!("{prefix}_{}", Utc::now().timestamp_millis() % 1_000_000);
            if let Ok(rec) =
                place_testnet_spot_order(ak, sk, symbol, side, quote_qty, base_qty, &cid).await
            {
                if rec.ok {
                    if let Ok(c) = self.conn() {
                        let n = self.get_meta_i64(&c, "real_testnet_orders", 0) + 1;
                        self.set_meta(&c, "real_testnet_orders", &n.to_string());
                    }
                    return (
                        "binance_testnet_real".to_string(),
                        format!("TESTNET-{}", rec.order_id),
                    );
                }
            }
        }
        (
            "testnet_order_pending".to_string(),
            format!("PEND-{}", Utc::now().timestamp()),
        )
    }

    pub fn list_positions(&self, track_filter: Option<&str>) -> Result<Vec<LabPosition>, String> {
        let c = self.conn()?;
        let sql = match track_filter {
            Some(_) => "SELECT track, symbol, qty, entry_px, current_px, cost_usd, stop_loss_bps,
                        take_profit_bps, scaled_half, entry_btc_px, algo_family, news_regime,
                        next_move_if_up, next_move_if_down, opened_iso
                        FROM lab_positions WHERE track = ?1 ORDER BY symbol ASC",
            None => "SELECT track, symbol, qty, entry_px, current_px, cost_usd, stop_loss_bps,
                     take_profit_bps, scaled_half, entry_btc_px, algo_family, news_regime,
                     next_move_if_up, next_move_if_down, opened_iso
                     FROM lab_positions ORDER BY track ASC, symbol ASC",
        };
        let mut stmt = c.prepare(sql).map_err(|e| e.to_string())?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<LabPosition> {
            Ok(LabPosition {
                track: r.get(0)?,
                symbol: r.get(1)?,
                qty: r.get(2)?,
                entry_px: r.get(3)?,
                current_px: r.get(4)?,
                cost_usd: r.get(5)?,
                stop_loss_bps: r.get(6)?,
                take_profit_bps: r.get(7)?,
                scaled_half: r.get::<_, i64>(8)? != 0,
                entry_btc_px: r.get(9)?,
                algo_family: r.get(10)?,
                news_regime: r.get(11)?,
                next_move_if_up: r.get(12)?,
                next_move_if_down: r.get(13)?,
                opened_iso: r.get(14)?,
            })
        };
        let mut out = Vec::new();
        if let Some(t) = track_filter {
            let rows = stmt
                .query_map(params![t], map_row)
                .map_err(|e| e.to_string())?;
            for r in rows.flatten() {
                out.push(r);
            }
        } else {
            let rows = stmt.query_map([], map_row).map_err(|e| e.to_string())?;
            for r in rows.flatten() {
                out.push(r);
            }
        }
        Ok(out)
    }

    pub fn list_strategies(&self) -> Result<Vec<ComposableStrategy>, String> {
        let c = self.conn()?;
        let mut stmt = c
            .prepare(
                "SELECT symbol, family, horizon, min_trend_4h_bps, min_mom_1h_bps, rsi_low, rsi_high,
                 stop_loss_bps, take_profit_bps, max_bear_news_intensity, min_rel_btc_bps,
                 min_vol_z_bps, max_atr_bps, htf_alignment_required, alloc_bps,
                 generation, oos_net_bps, oos_max_dd_bps, oos_win_rate_bps, crc32c_hex, updated_iso
                 FROM lab_strategies ORDER BY symbol ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ComposableStrategy {
                    symbol: r.get(0)?,
                    family: r.get(1)?,
                    horizon: r.get(2)?,
                    min_trend_4h_bps: r.get(3)?,
                    min_mom_1h_bps: r.get(4)?,
                    rsi_low: r.get(5)?,
                    rsi_high: r.get(6)?,
                    stop_loss_bps: r.get(7)?,
                    take_profit_bps: r.get(8)?,
                    max_bear_news_intensity: r.get::<_, i64>(9)?.clamp(0, 10) as u8,
                    min_rel_btc_bps: r.get(10)?,
                    min_vol_z_bps: r.get(11)?,
                    max_atr_bps: r.get(12)?,
                    htf_alignment_required: r.get::<_, i64>(13)? != 0,
                    alloc_bps: r.get(14)?,
                    generation: r.get(15)?,
                    oos_net_bps: r.get(16)?,
                    oos_max_dd_bps: r.get(17)?,
                    oos_win_rate_bps: r.get(18)?,
                    crc32c_hex: r.get(19)?,
                    updated_iso: r.get(20)?,
                })
            })
            .map_err(|e| e.to_string())?;
        Ok(rows.flatten().collect())
    }

    /// VALET Signed-Valence Dual-Polarity Retrieval: retrieves both highest-salience positive
    /// setups (`+v`) and negative hazards (`-v`) so flat trades never bury critical lessons.
    pub fn relevant_valet_lessons(
        &self,
        symbol: &str,
        news_regime: &str,
        pos_limit: usize,
        neg_limit: usize,
    ) -> Result<(Vec<ExperienceLesson>, Vec<ExperienceLesson>), String> {
        let c = self.conn()?;
        let mut stmt = c
            .prepare(
                "SELECT id, ts_iso, symbol, news_regime, algo_family, trade_net_bps,
                 btc_beta_bps, skill_alpha_bps, verdict, lesson
                 FROM lab_experience
                 ORDER BY id DESC LIMIT 120",
            )
            .map_err(|e| e.to_string())?;
        let rows: Vec<ExperienceLesson> = stmt
            .query_map([], |r| {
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
                })
            })
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();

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

        let pos = pos_scored.into_iter().take(pos_limit).map(|(_, l)| l).collect();
        let neg = neg_scored.into_iter().take(neg_limit).map(|(_, l)| l).collect();
        Ok((pos, neg))
    }

    pub fn relevant_lessons(
        &self,
        symbol: &str,
        news_regime: &str,
        limit: usize,
    ) -> Result<Vec<ExperienceLesson>, String> {
        let half = (limit + 1) / 2;
        let (mut pos, neg) = self.relevant_valet_lessons(symbol, news_regime, half, limit - half)?;
        pos.extend(neg);
        Ok(pos)
    }

    pub fn status(&self, vault: &VaultManager) -> Result<TestnetLabStatus, String> {
        let c = self.conn()?;
        let testnet_key_connected = Self::resolve_testnet_keys(vault).is_some();
        let awaiting_testnet_key = !testnet_key_connected;
        let cycles_completed = self.get_meta_i64(&c, "cycles_completed", 0);
        let mut evolving = self.build_track_summary(&c, "evolving")?;
        let mut frozen_twin = self.build_track_summary(&c, "frozen")?;

        // Never present fabricated $2,000 paper equity when no Testnet key is connected and no real cycles ran
        if awaiting_testnet_key && cycles_completed == 0 && evolving.total_trades == 0 {
            evolving = zero_track_summary();
            frozen_twin = zero_track_summary();
        }

        let btc_start = self.get_meta_f64(&c, "btc_start_px", 0.0);
        let btc_last = self.get_meta_f64(&c, "btc_last_px", 0.0);
        let btc_ret = if btc_start > 0.0 && btc_last > 0.0 {
            round2(((btc_last - btc_start) / btc_start) * 100.0)
        } else {
            0.0
        };

        let active_positions = self.list_positions(Some("evolving"))?;
        let strategies = self.list_strategies()?;
        let archive = EvolutionArchive::load_from_conn(&c).unwrap_or_default();
        let evolution = archive.to_summary();

        let mut tstmt = c
            .prepare(
                "SELECT id, ts_iso, track, symbol, side, qty, price, notional_usd, net_bps,
                 btc_beta_bps, skill_alpha_bps, execution_mode, exchange_order_id, rationale
                 FROM lab_trades WHERE track = 'evolving' ORDER BY id DESC LIMIT 15",
            )
            .map_err(|e| e.to_string())?;
        let recent_trades: Vec<LabTradeRow> = tstmt
            .query_map([], |r| {
                Ok(LabTradeRow {
                    id: r.get(0)?,
                    ts_iso: r.get(1)?,
                    track: r.get(2)?,
                    symbol: r.get(3)?,
                    side: r.get(4)?,
                    qty: r.get(5)?,
                    price: r.get(6)?,
                    notional_usd: r.get(7)?,
                    net_bps: r.get(8)?,
                    btc_beta_bps: r.get(9)?,
                    skill_alpha_bps: r.get(10)?,
                    execution_mode: r.get(11)?,
                    exchange_order_id: r.get(12)?,
                    rationale: r.get(13)?,
                })
            })
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();

        let mut lstmt = c
            .prepare(
                "SELECT id, ts_iso, symbol, news_regime, algo_family, trade_net_bps,
                 btc_beta_bps, skill_alpha_bps, verdict, lesson
                 FROM lab_experience ORDER BY id DESC LIMIT 10",
            )
            .map_err(|e| e.to_string())?;
        let recent_lessons: Vec<ExperienceLesson> = lstmt
            .query_map([], |r| {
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
                })
            })
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();

        let active_dd_cap = self
            .get_meta_f64(&c, "active_drawdown_pause_pct", MAX_DRAWDOWN_PAUSE_PCT)
            .clamp(2.0, 35.0);
        let paused_by_drawdown = evolving.drawdown_pct >= active_dd_cap;
        let alpha_vs_frozen = round2(evolving.return_pct - frozen_twin.return_pct);

        let synced_eq = if testnet_key_connected {
            round2(self.get_meta_f64(&c, "synced_testnet_equity_usd", 0.0).max(0.0))
        } else {
            0.0
        };
        let synced_free = if testnet_key_connected {
            round2(self.get_meta_f64(&c, "synced_testnet_free_cash_usd", 0.0).max(0.0))
        } else {
            0.0
        };
        let suggested_budgets = if testnet_key_connected && synced_eq > 0.0 {
            build_suggested_budgets(synced_eq)
        } else {
            Vec::new()
        };
        let stored_start = round2(self.get_meta_f64(&c, "start_equity_usd", START_EQUITY_USD).max(0.0));
        let start_equity_usd = if awaiting_testnet_key && cycles_completed == 0 {
            0.0
        } else if synced_eq > 0.0 {
            round2(stored_start.min(synced_eq))
        } else {
            stored_start
        };

        let excluded_coins: Vec<String> = serde_json::from_str(
            &self.get_meta_str(&c, "last_excluded_coins_json", "[]"),
        )
        .unwrap_or_default();
        let pinned_coins: Vec<String> = serde_json::from_str(
            &self.get_meta_str(&c, "last_pinned_coins_json", "[]"),
        )
        .unwrap_or_default();

        let ai_mode = self.get_meta_str(&c, "last_ai_mode", "autonomous");
        let execution_backend = if awaiting_testnet_key {
            "awaiting_testnet_key".to_string()
        } else if ai_mode == "advisory" {
            "advisory_signals_only".to_string()
        } else {
            self.get_meta_str(&c, "last_execution_backend", "binance_testnet_live_orders")
        };

        let evo_gen = archive
            .generation
            .max(self.get_meta_i64(&c, "evolution_generation", 1));

        Ok(TestnetLabStatus {
            ok: true,
            testnet_only: true,
            testnet_key_connected,
            awaiting_testnet_key,
            execution_backend,
            model_loaded: self.get_meta_str(&c, "last_model_loaded", "Aras AI"),
            autonomy_mode: self.get_meta_str(&c, "last_autonomy_mode", "autonomous"),
            ai_mode,
            cmm_trained: self.get_meta_str(&c, "last_cmm_trained", "false") == "true",
            start_equity_usd,
            synced_testnet_equity_usd: synced_eq,
            synced_testnet_free_cash_usd: synced_free,
            suggested_budgets,
            excluded_coins,
            pinned_coins,
            cycles_completed,
            evolution_generation: evo_gen,
            real_testnet_orders: self.get_meta_i64(&c, "real_testnet_orders", 0),
            last_cycle_iso: self.get_meta_str(&c, "last_cycle_iso", ""),
            paused_by_drawdown,
            evolving,
            frozen_twin,
            btc_buy_hold_return_pct: btc_ret,
            evolution_alpha_vs_frozen_pct: alpha_vs_frozen,
            active_positions,
            recent_trades,
            recent_lessons,
            strategies,
            evolution,
        })
    }

    /// Context-enriched status reading live `LedgerDb` governance (`ai_mode`, `excluded_coins`,
    /// `pinned_coins`, and real synced Testnet account equity & budget presets).
    pub fn status_with_context(
        &self,
        ledger: &LedgerDb,
        vault: &VaultManager,
        usd_to_aed: f64,
    ) -> Result<TestnetLabStatus, String> {
        let mut st = self.status(vault)?;
        let profile = ledger.get_profile().unwrap_or_default();
        let ai_mode =
            normalize_ai_mode(&profile.ai_mode, &profile.autonomy_mode, &profile.execution_mode);
        st.ai_mode = ai_mode.clone();
        st.autonomy_mode = profile.autonomy_mode.clone();
        st.excluded_coins = ledger.get_excluded_coins();
        st.pinned_coins = ledger.get_pinned_coins();

        if st.testnet_key_connected {
            st.awaiting_testnet_key = false;
            let (acct_snap, _) = read_synced_account_snapshot(ledger, true, usd_to_aed);
            if profile.account_environment.eq_ignore_ascii_case("testnet") && acct_snap.total_usd > 0.0 {
                st.synced_testnet_equity_usd = round2(acct_snap.total_usd);
                st.synced_testnet_free_cash_usd = round2(acct_snap.free_cash_usd);
                st.suggested_budgets = build_suggested_budgets(st.synced_testnet_equity_usd);
                if st.start_equity_usd > st.synced_testnet_equity_usd {
                    st.start_equity_usd = st.synced_testnet_equity_usd;
                }
                if let Ok(c) = self.conn() {
                    self.set_meta(
                        &c,
                        "synced_testnet_equity_usd",
                        &format!("{:.4}", st.synced_testnet_equity_usd),
                    );
                    self.set_meta(
                        &c,
                        "synced_testnet_free_cash_usd",
                        &format!("{:.4}", st.synced_testnet_free_cash_usd),
                    );
                }
            }
            if ai_mode == "advisory" {
                st.execution_backend = "advisory_signals_only".to_string();
            } else if st.execution_backend == "awaiting_testnet_key" {
                st.execution_backend = "binance_testnet_live_orders".to_string();
            }
        } else {
            st.awaiting_testnet_key = true;
            st.execution_backend = "awaiting_testnet_key".to_string();
            st.synced_testnet_equity_usd = 0.0;
            st.synced_testnet_free_cash_usd = 0.0;
            st.suggested_budgets = Vec::new();
            if st.cycles_completed == 0 && st.evolving.total_trades == 0 {
                st.start_equity_usd = 0.0;
                st.evolving = zero_track_summary();
                st.frozen_twin = zero_track_summary();
            }
        }
        Ok(st)
    }

    /// Account-gated Practice Lab budget setter: requires a verified Binance Testnet API key
    /// and strictly clamps the Practice Lab budget to the real synced Testnet account equity.
    pub fn set_practice_budget_for_account(
        &self,
        vault: &VaultManager,
        ledger: &LedgerDb,
        new_budget_usd: f64,
        usd_to_aed: f64,
    ) -> Result<f64, String> {
        if Self::resolve_testnet_keys(vault).is_none() {
            return Err(
                "Connect a verified Binance Testnet API key before setting a Practice Lab capital budget."
                    .to_string(),
            );
        }
        if !new_budget_usd.is_finite() || new_budget_usd <= 0.0 {
            return Err("Enter a positive Practice Lab capital budget.".to_string());
        }
        let synced_total = ledger.get_synced_account_total_usd(usd_to_aed);
        let stored_testnet_eq = self
            .conn()
            .ok()
            .map(|c| self.get_meta_f64(&c, "synced_testnet_equity_usd", 0.0))
            .unwrap_or(0.0);
        let profile = ledger.get_profile().unwrap_or_default();
        let equity_cap = if profile.account_environment.eq_ignore_ascii_case("testnet") && synced_total > 0.0 {
            synced_total
        } else {
            stored_testnet_eq
        };

        if equity_cap <= 0.0 {
            return Err(
                "Sync your Binance Testnet balance first so Practice Lab capital stays strictly within your real Testnet equity."
                    .to_string(),
            );
        }

        let min_floor = MIN_TRADE_USD.min(equity_cap);
        let clamped = new_budget_usd.clamp(min_floor, equity_cap);
        self.set_practice_budget_inner(clamped, min_floor)
    }

    /// Resizes Practice Lab capital budget preserving learned strategies and history.
    pub fn set_practice_budget(&self, new_budget_usd: f64) -> Result<f64, String> {
        self.set_practice_budget_inner(new_budget_usd, 100.0)
    }

    fn set_practice_budget_inner(&self, new_budget_usd: f64, min_floor: f64) -> Result<f64, String> {
        let floor = min_floor.max(1.0);
        let target = (new_budget_usd.clamp(floor, 10_000_000.0) * 100.0).round() / 100.0;
        let c = self.conn()?;
        let old_start = self
            .get_meta_f64(&c, "start_equity_usd", START_EQUITY_USD)
            .max(1.0);
        if (target - old_start).abs() < 0.01 {
            return Ok(round2(old_start));
        }
        let delta = target - old_start;
        for (track, cash_key, peak_key) in [
            ("evolving", "evolving_cash_usd", "evolving_peak_usd"),
            ("frozen", "frozen_cash_usd", "frozen_peak_usd"),
        ] {
            let old_cash = self.get_meta_f64(&c, cash_key, old_start);
            let holdings: f64 = c
                .query_row(
                    "SELECT COALESCE(SUM(qty * current_px), 0.0) FROM lab_positions WHERE track = ?1",
                    params![track],
                    |r| r.get(0),
                )
                .unwrap_or(0.0);
            let new_cash = (old_cash + delta).max(0.0);
            let new_eq = new_cash + holdings;
            let new_peak = new_eq.max(target);
            self.set_meta(&c, cash_key, &format!("{new_cash:.4}"));
            self.set_meta(&c, peak_key, &format!("{new_peak:.4}"));
        }
        self.set_meta(&c, "start_equity_usd", &format!("{target:.4}"));
        let old_day_start = self.get_meta_f64(&c, "evolving_day_start_usd", 0.0);
        if old_day_start > 0.0 {
            self.set_meta(
                &c,
                "evolving_day_start_usd",
                &format!("{:.4}", (old_day_start + delta).max(1.0)),
            );
        }
        Ok(round2(target))
    }

    fn build_track_summary(&self, c: &Connection, track: &str) -> Result<TrackSummary, String> {
        let start_eq = self
            .get_meta_f64(c, "start_equity_usd", START_EQUITY_USD)
            .max(1.0);
        let cash_key = if track == "evolving" {
            "evolving_cash_usd"
        } else {
            "frozen_cash_usd"
        };
        let peak_key = if track == "evolving" {
            "evolving_peak_usd"
        } else {
            "frozen_peak_usd"
        };
        let cash = self.get_meta_f64(c, cash_key, start_eq);
        let peak = self.get_meta_f64(c, peak_key, start_eq);
        let holdings: f64 = c
            .query_row(
                "SELECT COALESCE(SUM(qty * current_px), 0.0) FROM lab_positions WHERE track = ?1",
                params![track],
                |r| r.get(0),
            )
            .unwrap_or(0.0);
        let open_positions: i64 = c
            .query_row(
                "SELECT COUNT(*) FROM lab_positions WHERE track = ?1",
                params![track],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let total_trades: i64 = c
            .query_row(
                "SELECT COUNT(*) FROM lab_trades WHERE track = ?1",
                params![track],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let mean_alpha: f64 = c
            .query_row(
                "SELECT COALESCE(AVG(skill_alpha_bps), 0.0) FROM lab_trades WHERE track = ?1 AND side LIKE 'SELL%'",
                params![track],
                |r| r.get(0),
            )
            .unwrap_or(0.0);

        let eq = cash + holdings;
        let peak_now = peak.max(eq);
        let dd_pct = if peak_now > 0.0 {
            ((peak_now - eq) / peak_now) * 100.0
        } else {
            0.0
        };
        let ret_pct = ((eq - start_eq) / start_eq) * 100.0;
        Ok(TrackSummary {
            cash_usd: round2(cash),
            holdings_usd: round2(holdings),
            equity_usd: round2(eq),
            return_pct: round2(ret_pct),
            peak_equity_usd: round2(peak_now),
            drawdown_pct: round2(dd_pct),
            open_positions: open_positions.max(0) as usize,
            total_trades,
            mean_skill_alpha_bps: round2(mean_alpha),
        })
    }

    fn persist_status_json(&self, st: &TestnetLabStatus) -> Result<(), String> {
        let tmp = self.status_path.with_extension("json.tmp");
        let payload = serde_json::to_string_pretty(st).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, payload).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &self.status_path).map_err(|e| e.to_string())
    }
}

fn zero_track_summary() -> TrackSummary {
    TrackSummary {
        cash_usd: 0.0,
        holdings_usd: 0.0,
        equity_usd: 0.0,
        return_pct: 0.0,
        peak_equity_usd: 0.0,
        drawdown_pct: 0.0,
        open_positions: 0,
        total_trades: 0,
        mean_skill_alpha_bps: 0.0,
    }
}

fn normalize_ai_mode(ai_mode: &str, autonomy_mode: &str, execution_mode: &str) -> String {
    match ai_mode.trim().to_ascii_lowercase().as_str() {
        "advisory" | "monitoring" => "advisory".to_string(),
        "manual" => "manual".to_string(),
        "autonomous" => "autonomous".to_string(),
        _ => {
            if execution_mode.eq_ignore_ascii_case("advisory") {
                "advisory".to_string()
            } else if autonomy_mode.eq_ignore_ascii_case("manual") {
                "manual".to_string()
            } else {
                "autonomous".to_string()
            }
        }
    }
}

fn news_signal_to_score(sig: &NewsSignal) -> f64 {
    if sig.shariah_alert || sig.action_bias == "block_coin_shariah" {
        return -1.0;
    }
    let mag = (sig.intensity as f64 / 10.0).clamp(0.0, 1.0);
    match sig.direction.as_str() {
        "bullish" => mag,
        "bearish" | "caution_shariah" => -mag,
        _ => 0.0,
    }
}

/// Fetches real Binance Spot 1h historical candles (up to `limit`, e.g. 240 = 10 days) for
/// rigorous 3-fold purged walk-forward evolution; falls back to `fetch_spot_candles_ohlcv("1W")`.
/// Never fabricates synthetic bars if Binance is unreachable.
async fn fetch_real_1h_klines(symbol: &str, limit: usize) -> Vec<CandlePoint> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("SBTADesktop/3.2")
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let url = format!(
        "{MAINNET_BASE}/api/v3/klines?symbol={}&interval=1h&limit={}",
        symbol.to_ascii_uppercase(),
        limit.clamp(120, 500)
    );
    if let Ok(resp) = client.get(&url).send().await {
        if resp.status().is_success() {
            if let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await {
                let mut pts = Vec::with_capacity(arr.len());
                for row in arr {
                    let ts_ms = row.get(0).and_then(serde_json::Value::as_i64).unwrap_or(0);
                    let pf = |i: usize| -> f64 {
                        row.get(i)
                            .and_then(serde_json::Value::as_str)
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0)
                    };
                    let close = pf(4);
                    if ts_ms > 0 && close > 0.0 {
                        pts.push(CandlePoint {
                            ts_ms,
                            open: pf(1),
                            high: pf(2),
                            low: pf(3),
                            close,
                            volume: pf(5),
                        });
                    }
                }
                if pts.len() >= MIN_REAL_BARS_FOR_WF {
                    return pts;
                }
            }
        }
    }
    fetch_spot_candles_ohlcv(symbol, "1W", false).await
}

fn format_valet_lessons_context(
    pos: &[ExperienceLesson],
    neg: &[ExperienceLesson],
) -> String {
    let mut parts = Vec::new();
    for l in pos {
        let v = (l.skill_alpha_bps as f64 / 150.0).tanh();
        parts.push(format!(
            "[+WIN v={:+.2} {} alpha={:+}bps: {}]",
            v, l.symbol, l.skill_alpha_bps, l.lesson
        ));
    }
    for l in neg {
        let v = (l.skill_alpha_bps as f64 / 150.0).tanh();
        parts.push(format!(
            "[-HAZARD v={:+.2} {} alpha={:+}bps: {}]",
            v, l.symbol, l.skill_alpha_bps, l.lesson
        ));
    }
    if parts.is_empty() {
        "No high-salience closed trades yet.".to_string()
    } else {
        parts.join(" ")
    }
}

fn default_strategy_for(symbol: &str, idx: usize, now_iso: &str) -> ComposableStrategy {
    let fams = [
        "ema_ribbon_breakout",
        "vwap_spot_pullback",
        "donchian_trend_follow",
        "atr_mean_reversion",
        "vol_squeeze_long",
    ];
    let mut s = ComposableStrategy {
        symbol: symbol.to_string(),
        family: fams[idx % fams.len()].to_string(),
        horizon: "1h".to_string(),
        min_trend_4h_bps: 15,
        min_mom_1h_bps: 20,
        rsi_low: 36,
        rsi_high: 70,
        stop_loss_bps: 180,
        take_profit_bps: 420,
        max_bear_news_intensity: 7,
        min_rel_btc_bps: -25,
        min_vol_z_bps: -50,
        max_atr_bps: 450,
        htf_alignment_required: true,
        alloc_bps: 1200,
        generation: 1,
        oos_net_bps: 0,
        oos_max_dd_bps: 0,
        oos_win_rate_bps: 0,
        crc32c_hex: String::new(),
        updated_iso: now_iso.to_string(),
    };
    s.crc32c_hex = strategy_crc(&s);
    s
}

fn strategy_crc(s: &ComposableStrategy) -> String {
    let canon = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        s.symbol,
        s.family,
        s.horizon,
        s.min_trend_4h_bps,
        s.min_mom_1h_bps,
        s.min_rel_btc_bps,
        s.min_vol_z_bps,
        s.rsi_low,
        s.rsi_high,
        s.stop_loss_bps,
        s.take_profit_bps,
        s.generation.saturating_add(s.oos_net_bps)
    );
    format!("{:08x}", crc32c::crc32c(canon.as_bytes()))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub(crate) fn compute_return_bps(bars: &[CandlePoint], lookback: usize) -> i64 {
    if bars.len() <= lookback {
        return 0;
    }
    let prev = bars[bars.len() - 1 - lookback].close;
    let cur = bars[bars.len() - 1].close;
    if prev <= 0.0 {
        return 0;
    }
    (((cur - prev) / prev) * 10_000.0).round() as i64
}

pub(crate) fn compute_rsi_14(bars: &[CandlePoint]) -> f64 {
    if bars.len() < 16 {
        return 50.0;
    }
    let slice = &bars[bars.len() - 15..];
    let mut gains = 0.0;
    let mut losses = 0.0;
    for w in slice.windows(2) {
        let d = w[1].close - w[0].close;
        if d > 0.0 {
            gains += d;
        } else {
            losses += -d;
        }
    }
    if losses <= 1e-12 {
        return 80.0;
    }
    let rs = (gains / 14.0) / (losses / 14.0);
    100.0 - (100.0 / (1.0 + rs))
}

pub(crate) fn compute_atr_bps(bars: &[CandlePoint]) -> i64 {
    if bars.len() < 15 {
        return 120;
    }
    let slice = &bars[bars.len() - 14..];
    let mut sum_bps = 0.0;
    for b in slice {
        if b.close > 0.0 {
            sum_bps += ((b.high - b.low).max(0.0) / b.close) * 10_000.0;
        }
    }
    (sum_bps / slice.len() as f64).round() as i64
}

fn compute_vol_z_bps(bars: &[CandlePoint]) -> i64 {
    if bars.len() < 12 {
        return 0;
    }
    let slice = &bars[bars.len().saturating_sub(25)..];
    let n = slice.len() as f64;
    let mean = slice.iter().map(|b| b.volume).sum::<f64>() / n;
    let var = slice
        .iter()
        .map(|b| (b.volume - mean) * (b.volume - mean))
        .sum::<f64>()
        / n;
    let std = var.sqrt() + 1e-6;
    let cur = slice.last().map(|b| b.volume).unwrap_or(mean);
    let z = ((cur - mean) / std).clamp(-5.0, 5.0);
    (z * 100.0).round() as i64
}

fn compute_wick_demand_bps(bars: &[CandlePoint]) -> i64 {
    let Some(last) = bars.last() else {
        return 0;
    };
    if last.close <= 0.0 {
        return 0;
    }
    let body_low = last.open.min(last.close);
    let wick = (body_low - last.low).max(0.0);
    ((wick / last.close) * 10_000.0).round() as i64
}

/// Builds exact 12-dim normalized observation vectors matching `training/train_cmm.py`.
pub(crate) fn build_cmm_obs_seq(bars: &[CandlePoint], btc_bars: &[CandlePoint]) -> Vec<[f32; 12]> {
    if bars.is_empty() {
        return Vec::new();
    }
    let start_idx = bars.len().saturating_sub(96);
    let btc_offset = btc_bars.len().saturating_sub(bars.len());
    let mut seq = Vec::with_capacity(bars.len() - start_idx);
    for i in start_idx..bars.len() {
        let c = bars[i].close.max(1e-9);
        let c1 = bars[i.saturating_sub(1)].close.max(1e-9);
        let c4 = bars[i.saturating_sub(4)].close.max(1e-9);
        let c16 = bars[i.saturating_sub(16)].close.max(1e-9);
        let c48 = bars[i.saturating_sub(48)].close.max(1e-9);

        let r1 = (c / c1).ln() * 100.0;
        let r4 = (c / c4).ln() * 100.0;
        let r16 = (c / c16).ln() * 100.0;
        let r48 = (c / c48).ln() * 100.0;

        let btc_i = i + btc_offset;
        let btc_r4 = if btc_i < btc_bars.len() {
            let bc = btc_bars[btc_i].close.max(1e-9);
            let bc4 = btc_bars[btc_i.saturating_sub(4)].close.max(1e-9);
            (bc / bc4).ln() * 100.0
        } else {
            r4
        };
        let rel_btc = r4 - btc_r4;

        let w_atr = &bars[i.saturating_sub(14)..=i];
        let atr = (w_atr
            .iter()
            .map(|b| (b.high - b.low).max(0.0) / b.close.max(1e-9))
            .sum::<f64>()
            / w_atr.len() as f64)
            * 100.0;

        let w_vol = &bars[i.saturating_sub(24)..=i];
        let v_mean = w_vol.iter().map(|b| b.volume).sum::<f64>() / w_vol.len() as f64;
        let v_var = w_vol
            .iter()
            .map(|b| (b.volume - v_mean) * (b.volume - v_mean))
            .sum::<f64>()
            / w_vol.len() as f64;
        let vol_z = (bars[i].volume - v_mean) / (v_var.sqrt() + 1e-6);

        let rsi = compute_rsi_14(&bars[..=i]);
        let rsi_norm = (rsi - 50.0) / 25.0;

        let hi24 = w_vol
            .iter()
            .map(|b| b.high)
            .fold(f64::NEG_INFINITY, f64::max);
        let lo24 = w_vol.iter().map(|b| b.low).fold(f64::INFINITY, f64::min);
        let pos24 = if (hi24 - lo24).abs() < 1e-9 {
            0.0
        } else {
            2.0 * (c - lo24) / (hi24 - lo24) - 1.0
        };

        let w_dd = &bars[i.saturating_sub(48)..=i];
        let max48 = w_dd.iter().map(|b| b.close).fold(c, f64::max).max(1e-9);
        let dd48 = (c / max48 - 1.0) * 100.0;
        let bar_body = ((bars[i].close - bars[i].open) / c) * 100.0;
        let hour = ((bars[i].ts_ms / 3_600_000).rem_euclid(24)) as f64;
        let sin_h = (2.0 * std::f64::consts::PI * hour / 24.0).sin();

        seq.push([
            r1.clamp(-8.0, 8.0) as f32,
            r4.clamp(-10.0, 10.0) as f32,
            r16.clamp(-15.0, 15.0) as f32,
            r48.clamp(-20.0, 20.0) as f32,
            rel_btc.clamp(-10.0, 10.0) as f32,
            atr.clamp(0.0, 10.0) as f32,
            vol_z.clamp(-5.0, 5.0) as f32,
            rsi_norm as f32,
            pos24 as f32,
            (dd48.clamp(-20.0, 0.0) / 5.0) as f32,
            bar_body.clamp(-8.0, 8.0) as f32,
            sin_h as f32,
        ]);
    }
    seq
}

fn compute_quant_snapshot(
    symbol: &str,
    price: f64,
    chg24: f64,
    bars_1h: &[CandlePoint],
    btc_mom_1h_bps: i64,
) -> QuantSnapshot {
    let trend_4h_bps = compute_return_bps(bars_1h, 16);
    let mom_1h_bps = compute_return_bps(bars_1h, 4);
    let mom_15m_bps = compute_return_bps(bars_1h, 1);
    let trend_1d_bps = compute_return_bps(bars_1h, 24);
    let rsi_14 = compute_rsi_14(bars_1h);
    let atr_14_bps = compute_atr_bps(bars_1h);
    let rel_btc_bps = mom_1h_bps - btc_mom_1h_bps;
    let vol_z_bps = compute_vol_z_bps(bars_1h);
    let wick_demand_bps = compute_wick_demand_bps(bars_1h);

    let mut p = 0.46f64;
    if trend_4h_bps > 25 {
        p += 0.06;
    } else if trend_4h_bps < -80 {
        p -= 0.06;
    }
    if trend_1d_bps > 40 {
        p += 0.03;
    }
    if mom_1h_bps > 20 && rsi_14 < 68.0 {
        p += 0.05;
    }
    if (26.0..=38.0).contains(&rsi_14) && trend_4h_bps > -60 {
        p += 0.06;
    }
    if rel_btc_bps > 25 {
        p += 0.03;
    }
    if vol_z_bps > 25 && wick_demand_bps > 15 {
        p += 0.02;
    }
    let est_win_prob = p.clamp(0.32, 0.68);
    let ev = compute_spot_ev(est_win_prob, 360, 180);

    QuantSnapshot {
        symbol: symbol.to_string(),
        price,
        change_24h_pct: chg24,
        trend_4h_bps,
        mom_1h_bps,
        mom_15m_bps,
        trend_1d_bps,
        rsi_14: round2(rsi_14),
        atr_14_bps,
        rel_btc_bps,
        vol_z_bps,
        wick_demand_bps,
        est_win_prob: round2(est_win_prob),
        net_edge_bps: ev.net_ev_bps.round() as i64,
    }
}

fn strategy_signal_fires(
    snap: &QuantSnapshot,
    strat: &ComposableStrategy,
    news: Option<&NewsSignal>,
) -> bool {
    if let Some(n) = news {
        if n.shariah_alert || n.action_bias == "stay_in_cash" || n.action_bias == "block_coin_shariah"
        {
            return false;
        }
        if n.direction == "bearish" && n.intensity >= strat.max_bear_news_intensity {
            return false;
        }
    }
    if snap.net_edge_bps < 20 {
        return false;
    }
    if snap.atr_14_bps > strat.max_atr_bps {
        return false;
    }
    if snap.rel_btc_bps < strat.min_rel_btc_bps || snap.vol_z_bps < strat.min_vol_z_bps {
        return false;
    }
    if strat.htf_alignment_required && snap.trend_1d_bps < -120 {
        return false;
    }
    let rsi_ok = snap.rsi_14 >= strat.rsi_low as f64 && snap.rsi_14 <= strat.rsi_high as f64;
    if !rsi_ok {
        return false;
    }
    if strat.family == "atr_mean_reversion" || strat.family == "vwap_spot_pullback" {
        snap.trend_4h_bps >= strat.min_trend_4h_bps && snap.rsi_14 <= 52.0
    } else if strat.horizon == "15m" {
        snap.trend_4h_bps >= strat.min_trend_4h_bps
            && (snap.mom_1h_bps >= strat.min_mom_1h_bps || snap.mom_15m_bps >= strat.min_mom_1h_bps)
    } else {
        snap.trend_4h_bps >= strat.min_trend_4h_bps && snap.mom_1h_bps >= strat.min_mom_1h_bps
    }
}

/// Strictly out-of-sample walk-forward evaluation on the holdout half (`bars[45%..]`) net of 25 bps fee+slippage.
pub fn backtest_composable_oos(
    strat: &ComposableStrategy,
    bars: &[CandlePoint],
) -> (i64, i64, i64, i64) {
    let hold_bars = match strat.horizon.as_str() {
        "15m" => 3usize,
        "4h" => 12usize,
        "1d" => 24usize,
        _ => 6usize,
    };
    if bars.len() < (hold_bars + 28).max(48) {
        return (0, 0, 0, 0);
    }
    let start = (bars.len() * 45) / 100;
    let mut eq_bps = 0i64;
    let mut peak = 0i64;
    let mut max_dd = 0i64;
    let mut trades = 0i64;
    let mut wins = 0i64;
    let fee_and_slip_bps = SPOT_ROUNDTRIP_FEE_BPS + 5;

    let mut i = start.max(20);
    while i + hold_bars < bars.len() {
        let slice = &bars[..=i];
        let snap = compute_quant_snapshot(&strat.symbol, bars[i].close, 0.0, slice, 0);
        if strategy_signal_fires(&snap, strat, None) {
            let entry = bars[i].close;
            let mut exit_bps =
                (((bars[i + hold_bars].close - entry) / entry) * 10_000.0).round() as i64;
            for step in 1..=hold_bars {
                let hi_bps = (((bars[i + step].high - entry) / entry) * 10_000.0).round() as i64;
                let lo_bps = (((bars[i + step].low - entry) / entry) * 10_000.0).round() as i64;
                if lo_bps <= -strat.stop_loss_bps {
                    exit_bps = -strat.stop_loss_bps;
                    break;
                }
                if hi_bps >= strat.take_profit_bps {
                    exit_bps = strat.take_profit_bps;
                    break;
                }
            }
            let net = ((exit_bps - fee_and_slip_bps) * strat.alloc_bps) / 10_000;
            eq_bps += net;
            if eq_bps > peak {
                peak = eq_bps;
            }
            max_dd = max_dd.max(peak - eq_bps);
            trades += 1;
            if net > 0 {
                wins += 1;
            }
            i += hold_bars;
        } else {
            i += 1;
        }
    }
    let wr = if trades > 0 {
        (wins * 10_000) / trades
    } else {
        0
    };
    (eq_bps, max_dd, wr, trades)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{TakeoverRequest, UpdateProfileRequest};

    #[test]
    fn oos_backtest_respects_fees_and_generates_deterministic_crc() {
        let strat = default_strategy_for("BTCUSDT", 0, "2026-11-30T00:00:00Z");
        assert_eq!(strat.crc32c_hex.len(), 8);
        let mut bars = Vec::new();
        let mut px = 60000.0;
        for i in 0..96 {
            px *= match i % 5 {
                0 | 3 => 0.995,
                _ => 1.0055,
            };
            bars.push(CandlePoint {
                ts_ms: i * 3_600_000,
                open: px * 0.999,
                high: px * 1.009,
                low: px * 0.993,
                close: px,
                volume: 100.0,
            });
        }
        let (_net, dd, _wr, trades) = backtest_composable_oos(&strat, &bars);
        assert!(trades >= 1);
        assert!(dd <= 650);
    }

    #[test]
    fn valet_dual_polarity_prioritizes_high_salience_wins_and_hazards_over_noise() {
        let dir = std::env::temp_dir().join(format!("sbta_valet_test_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let lab = TestnetLab::open(&dir).expect("open lab");
        let c = lab.conn().expect("conn");
        let rows = [
            (
                "BTCUSDT",
                "coin_catalyst",
                "ema_ribbon_breakout",
                280i64,
                "GENUINE_EDGE",
                "Strong BTC breakout",
            ),
            (
                "BTCUSDT",
                "macro_rates",
                "ema_ribbon_breakout",
                -260i64,
                "STRATEGY_FLAW",
                "Late entry into macro dump",
            ),
            (
                "BTCUSDT",
                "market_noise",
                "ema_ribbon_breakout",
                3i64,
                "MARKET_BETA_NOISE",
                "Flat noise 1",
            ),
            (
                "BTCUSDT",
                "market_noise",
                "ema_ribbon_breakout",
                -2i64,
                "MARKET_BETA_NOISE",
                "Flat noise 2",
            ),
        ];
        for (sym, reg, fam, alpha, verd, les) in rows {
            c.execute(
                "INSERT INTO lab_experience (ts_iso, symbol, news_regime, algo_family,
                 trade_net_bps, btc_beta_bps, skill_alpha_bps, verdict, lesson)
                 VALUES ('2026-12-01T00:00:00Z', ?1, ?2, ?3, ?4, 0, ?4, ?5, ?6)",
                params![sym, reg, fam, alpha, verd, les],
            )
            .expect("insert");
        }
        drop(c);
        let (pos, neg) = lab
            .relevant_valet_lessons("BTCUSDT", "macro_rates", 1, 1)
            .expect("valet");
        assert_eq!(pos.len(), 1);
        assert_eq!(neg.len(), 1);
        assert_eq!(pos[0].skill_alpha_bps, 280);
        assert_eq!(neg[0].skill_alpha_bps, -260);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn practice_budget_resizes_up_and_down_preserving_history() {
        let dir = std::env::temp_dir().join(format!("sbta_budget_test_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let lab = TestnetLab::open(&dir).expect("open lab");
        {
            let c = lab.conn().expect("conn");
            lab.set_meta(&c, "evolving_cash_usd", "2022.3700");
        }
        assert_eq!(
            lab.set_practice_budget(10_000.0).expect("scale up"),
            10_000.0
        );
        {
            let c = lab.conn().expect("conn");
            let s = lab.build_track_summary(&c, "evolving").expect("summary");
            assert!((s.equity_usd - 10_022.37).abs() < 0.02, "eq={}", s.equity_usd);
            assert!(s.drawdown_pct == 0.0);
        }
        assert_eq!(lab.set_practice_budget(500.0).expect("scale down"), 500.0);
        {
            let c = lab.conn().expect("conn");
            let s = lab.build_track_summary(&c, "evolving").expect("summary");
            assert!((s.equity_usd - 522.37).abs() < 0.02, "eq={}", s.equity_usd);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn testnet_key_gate_blocks_budget_and_reports_awaiting_without_fake_capital() {
        let dir = std::env::temp_dir().join(format!("sbta_lab_gate_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = VaultManager::open_at(dir.clone()).expect("vault");
        let ledger = LedgerDb::open(&dir).expect("ledger");
        let lab = TestnetLab::open(&dir).expect("lab");

        let st = lab
            .status_with_context(&ledger, &vault, 3.6725)
            .expect("status");
        assert!(!st.testnet_key_connected);
        assert!(st.awaiting_testnet_key);
        assert_eq!(st.execution_backend, "awaiting_testnet_key");
        assert_eq!(st.synced_testnet_equity_usd, 0.0);
        assert!(st.suggested_budgets.is_empty());
        assert_eq!(st.start_equity_usd, 0.0);

        let budget_err = lab
            .set_practice_budget_for_account(&vault, &ledger, 500.0, 3.6725)
            .expect_err("must block budget without testnet key");
        assert!(budget_err.contains("Binance Testnet API key"));

        // Connect Testnet key + sync $1,200 cash -> budget must clamp strictly to $1,200
        vault
            .store_secret_checked(
                "binance_testnet",
                None,
                "test_api_key_demo_123456",
                Some("test_secret_demo_123456"),
                false,
            )
            .await
            .expect("store testnet key");
        ledger
            .apply_takeover(&TakeoverRequest {
                base_currency: "AED".to_string(),
                cash_balance_aed: None,
                cash_balance_subfils: Some((1200.0_f64 * 3.6725 * 10_000.0).round() as i64),
                nisab_standard: "silver_595g".to_string(),
                hawl_day: 1,
                positions: Vec::new(),
            })
            .expect("takeover");

        let st_conn = lab
            .status_with_context(&ledger, &vault, 3.6725)
            .expect("connected status");
        assert!(st_conn.testnet_key_connected);
        assert!(!st_conn.awaiting_testnet_key);
        assert!((st_conn.synced_testnet_equity_usd - 1200.0).abs() < 0.05);
        assert!(!st_conn.suggested_budgets.is_empty());

        let clamped = lab
            .set_practice_budget_for_account(&vault, &ledger, 99_999.0, 3.6725)
            .expect("clamped budget");
        assert!((clamped - 1200.0).abs() < 0.05);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn candidate_universe_strictly_excludes_excluded_coins_and_prioritizes_pinned_halal_coins() {
        let dir = std::env::temp_dir().join(format!("sbta_lab_coins_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let ledger = LedgerDb::open(&dir).expect("ledger");

        ledger.exclude_coin("SOLUSDT").expect("exclude sol");
        ledger.pin_coin("ETHUSDT").expect("pin eth");

        let (candidates, _red, excluded, pinned, _) =
            TestnetLab::resolve_candidate_universe(&ledger, "autonomous");
        assert!(excluded.contains(&"SOLUSDT".to_string()));
        assert!(pinned.contains(&"ETHUSDT".to_string()));
        assert!(!candidates.contains(&"SOLUSDT".to_string()), "excluded coin must never enter universe");
        assert!(!candidates.contains(&"SUIUSDT".to_string()), "RED coin must never enter universe");
        assert_eq!(candidates.first().map(String::as_str), Some("ETHUSDT"), "pinned Halal coin must be prioritized first");

        // Advisory mode sets execution_backend to advisory_signals_only
        let vault = VaultManager::open_at(dir.clone()).expect("vault");
        vault
            .store_secret_checked(
                "binance_testnet",
                None,
                "test_api_key_demo_123456",
                Some("test_secret_demo_123456"),
                false,
            )
            .await
            .expect("store key");
        ledger
            .update_profile(&UpdateProfileRequest {
                ai_mode: Some("advisory".to_string()),
                ..Default::default()
            })
            .expect("set advisory");
        let lab = TestnetLab::open(&dir).expect("lab");
        let st = lab
            .status_with_context(&ledger, &vault, 3.6725)
            .expect("status");
        assert_eq!(st.ai_mode, "advisory");
        assert_eq!(st.execution_backend, "advisory_signals_only");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
