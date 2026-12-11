//! Unified 1x Halal Spot Execution & Self-Evolving Strategy Engine (`#![forbid(unsafe_code)]`).
//!
//! Operates directly on whatever Binance API account the user connected (`testnet` or `live`),
//! recording every executed Spot buy, Spot sell, and Shariah compliance unwind directly into
//! `LedgerDb` with exact `0.0000` Two-Layer Reconciliation and zero separate virtual sleeves:
//! - Strict API-key and mode gating (`awaiting_api_key`, `advisory_only`, `paused`, `active_guarded`).
//! - Automatic Shariah RED compliance unwind when armed (plus 1-click user unwind endpoint).
//! - Venue-consistent pricing and exact `fills` receipt accounting (`TESTNET_BASE` vs `MAINNET_BASE`).
//! - Guarded underwater trims (never inverts stop-loss to `-25` while underwater).
//! - Persisted per-symbol exit cooldowns (`>= 3h`, `6h` after news shock) preventing same-cycle wash churn.
//! - Symmetric news gate (`bearish` intensity `>= 7` blocks entry; `>= 9` triggers protective exit).
//! - Multi-regime `720`-bar (`30d`) purged walk-forward strategy evolution persisted in `ledger.sqlite3`.

use crate::algo_evo::{
    build_cmm_obs_seq, classify_market_regime, compute_atr_bps, compute_causal_features,
    compute_return_bps, compute_rsi_14, evolve_archive_on_bundles, frozen_baseline_genome,
    CoinMarketBundle, DeterministicRng, EvolutionArchiveSummary, EvolutionConfig,
    EvolutionRunReport, StrategyGenome, MIN_REAL_BARS_FOR_WF,
};
use crate::autonomous::{calibrate_from_cycle_data, read_synced_account_snapshot};
use crate::binance::{
    fetch_live_tickers, fetch_spot_candles_ohlcv, fetch_spot_klines_1h,
    fetch_spot_klines_1h_paginated, fetch_spot_klines_interval_before, generate_client_order_id,
    place_spot_order, verify_binance_account, BinanceAccountSnapshot, CandlePoint,
};
use crate::brain::BrainEngine;
use crate::cmm::CmmStepSignal;
use crate::fact_math_guard::{
    aggregate_news_for_symbol, compute_risk_capped_spot_size, compute_skill_alpha_bps,
    compute_spot_ev, NewsSignal, SPOT_ROUNDTRIP_FEE_BPS,
};
use crate::jepa_core::{
    build_market_regime_obs, compute_realized_action_net_bps, default_live_jepa_path,
    run_single_factor_post_mortem, save_jepa_atomic, verify_shadow_and_promote_multiscale,
    ActionPrimitive, CausalHypothesis, CounterfactualDecision, JepaEvolutionReport,
    JepaTrainingSample, MarkovRegimeView, MultiScaleBars, MultiScaleTrainSeries,
    PositionObsContext, JEPA_NUM_REGIMES, JEPA_OBS_DIM,
};
use crate::ledger::{
    ExperienceLesson, JepaEfferenceEpisodeRow, JepaEvolutionLogRow, LedgerDb,
    NewJepaEfferenceEpisode, PositionMetaRow, SyncOrigin,
};
use crate::shariah::{
    evaluate_pre_trade_veto, normalize_symbol, PreTradeVetoRequest, UnwindEvent,
};
use crate::vault::VaultManager;
use chrono::{Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

const MIN_TRADE_USD: f64 = 20.0;
const MIN_UNWIND_USD: f64 = 5.0;
const MAX_NEW_ENTRIES_PER_CYCLE: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UnwindDustItem {
    pub symbol: String,
    pub value_usd: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UnwindBatchReport {
    pub unwound: Vec<UnwindEvent>,
    pub skipped: Vec<String>,
    pub dust_ignored: Vec<UnwindDustItem>,
    pub quarantined: Vec<UnwindDustItem>,
    pub total_recovered_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaStatusSummary {
    pub ok: bool,
    pub generation: u64,
    pub trained: bool,
    pub param_count: usize,
    pub oos_net_bps: i64,
    pub skill_alpha_bps: i64,
    pub p_holm: f64,
    pub latent_mse: f64,
    pub live_pred_rmse_bps: f64,
    pub updated_iso: String,
    pub weights_path: String,
    pub tracked_symbols: usize,
    pub regime: MarkovRegimeView,
    pub latest_decision: Option<CounterfactualDecision>,
    pub episodes_total: usize,
    pub episodes_resolved: usize,
    pub recent_post_mortems: Vec<JepaEfferenceEpisodeRow>,
    pub hypotheses: Vec<CausalHypothesis>,
    pub evolution_log: Vec<JepaEvolutionLogRow>,
}

const DEFAULT_COINS: [&str; 8] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantSnapshot {
    pub symbol: String,
    pub price: f64,
    pub change_24h_pct: f64,
    pub trend_4h_bps: i64,
    pub mom_1h_bps: i64,
    pub mom_15m_bps: i64,
    pub trend_1d_bps: i64,
    pub rsi_14: f64,
    pub atr_14_bps: i64,
    pub rel_btc_bps: i64,
    pub vol_z_bps: i64,
    pub wick_demand_bps: i64,
    pub est_win_prob: f64,
    pub net_edge_bps: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotEngineStatus {
    pub ok: bool,
    pub account_environment: String,
    pub exchange_network: String,
    pub api_key_connected: bool,
    pub ai_mode: String,
    pub bot_paused: bool,
    pub execution_state: String,
    pub model_loaded: String,
    pub cmm_trained: bool,
    pub cycles_completed: i64,
    pub orders_executed: i64,
    pub red_unwound_count: i64,
    pub held_red_count: i64,
    pub last_cycle_iso: String,
    pub account_equity_usd: f64,
    pub free_cash_usd: f64,
    pub active_positions_count: usize,
    pub cooldown_symbols: Vec<String>,
    pub recent_lessons: Vec<ExperienceLesson>,
    pub evolution: EvolutionArchiveSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrimGuardDecision {
    AllowProfitLock { trim_pct: i64, new_stop_loss_bps: i64 },
    AllowDefensiveCut { trim_pct: i64, preserved_stop_loss_bps: i64 },
    BlockNoiseTrim,
}

/// Deterministic guardrail preventing underwater micro-trims from poisoning `stop_loss_bps = -25`.
pub fn evaluate_trim_guardrail(
    gross_bps: i64,
    current_stop_loss_bps: i64,
    trend_4h_bps: i64,
    already_scaled_half: bool,
    requested_trim_pct: i64,
) -> TrimGuardDecision {
    if already_scaled_half || !(20..=75).contains(&requested_trim_pct) {
        return TrimGuardDecision::BlockNoiseTrim;
    }
    if gross_bps >= 80 {
        // Meaningfully in profit: lock partial gain and arm breakeven +25 bps trailing floor
        TrimGuardDecision::AllowProfitLock {
            trim_pct: requested_trim_pct,
            new_stop_loss_bps: -25,
        }
    } else {
        let stop_floor = current_stop_loss_bps.max(120);
        if gross_bps <= -(stop_floor / 2) && trend_4h_bps < 0 {
            // Genuine trend breakdown: allow defensive reduction while keeping positive stop intact
            TrimGuardDecision::AllowDefensiveCut {
                trim_pct: requested_trim_pct,
                preserved_stop_loss_bps: stop_floor,
            }
        } else {
            TrimGuardDecision::BlockNoiseTrim
        }
    }
}

/// Ensures `TRAIL_TIGHT` never sets a negative `stop_loss_bps` (profit-lock above entry) when a
/// position is underwater or near breakeven.
pub fn clamp_trail_stop_bps(
    gross_bps: i64,
    current_stop_loss_bps: i64,
    requested_new_sl: i64,
) -> i64 {
    if gross_bps >= 60 {
        let max_lock = -(gross_bps - 35).max(15);
        requested_new_sl.clamp(max_lock.min(-25), current_stop_loss_bps)
    } else {
        let upper = current_stop_loss_bps.max(80);
        requested_new_sl.clamp(80, upper)
    }
}

/// Symmetric entry news filter with hysteresis against the `intensity >= 9` emergency exit gate.
pub fn entry_blocked_by_news(news: &NewsSignal) -> bool {
    news.shariah_alert
        || news.action_bias == "block_coin_shariah"
        || news.action_bias == "stay_in_cash"
        || (news.direction == "bearish" && news.intensity >= 7)
}

/// Sanitizes 4B LLM news classifications so low-intensity market noise (`intensity < 7`) or
/// non-Shariah headlines on verified GREEN Halal pairs cannot hallucinate `shariah_riba_shift`
/// or `stay_in_cash` and freeze entries.
pub fn sanitize_llm_news_override(mut sig: NewsSignal, is_verified_green: bool) -> NewsSignal {
    let hl = sig.headline.to_ascii_lowercase();
    let has_riba_term = hl.contains("riba")
        || hl.contains("interest")
        || hl.contains("lending")
        || hl.contains("fixed apr")
        || hl.contains("shariah")
        || hl.contains("haram")
        || hl.contains("aaoifi");
    if sig.intensity < 7 || (!has_riba_term && is_verified_green) {
        sig.shariah_alert = false;
        if sig.news_type == "shariah_riba_shift" {
            sig.news_type = "market_noise".to_string();
        }
        if sig.action_bias == "block_coin_shariah" {
            sig.action_bias = "trade_with_plan".to_string();
        }
    }
    if sig.intensity < 7 && sig.action_bias == "stay_in_cash" {
        sig.action_bias = "trade_with_plan".to_string();
    }
    sig
}

/// Checks whether a headline actually references `symbol` (word-bounded ticker or canonical name)
/// or indicates a systemic Binance exchange halt/insolvency, so unrelated headlines never trigger
/// panic exits on held Spot assets (e.g. gold-backed `PAXG`/`XAUT` or `BTC`).
pub fn headline_mentions_symbol(symbol: &str, headline: &str) -> bool {
    let text = headline.to_ascii_lowercase();
    if text.trim().is_empty() {
        return false;
    }
    if text.contains("binance")
        && (text.contains("halts withdrawal")
            || text.contains("withdrawal halt")
            || text.contains("insolvent")
            || text.contains("bankrupt"))
    {
        return true;
    }
    let base = symbol
        .trim()
        .to_ascii_uppercase()
        .trim_end_matches("USDT")
        .to_ascii_lowercase();
    if base.is_empty() {
        return false;
    }
    let padded = format!(
        " {} ",
        text.chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
            .collect::<String>()
    );
    if padded.contains(&format!(" {base} ")) {
        return true;
    }
    match base.as_str() {
        "btc" => text.contains("bitcoin"),
        "eth" | "wbeth" => text.contains("ethereum"),
        "sol" => text.contains("solana"),
        "ada" => text.contains("cardano"),
        "link" => text.contains("chainlink"),
        "avax" => text.contains("avalanche"),
        "dot" => text.contains("polkadot"),
        "hbar" => text.contains("hedera"),
        "paxg" => text.contains("pax gold") || text.contains("paxos"),
        "xaut" => text.contains("tether gold"),
        "ltc" => text.contains("litecoin"),
        "xrp" => text.contains("ripple"),
        "bnb" => text.contains("binance coin"),
        "arb" => text.contains("arbitrum"),
        "op" => text.contains("optimism"),
        "near" => text.contains("near protocol"),
        "atom" => text.contains("cosmos"),
        "algo" => text.contains("algorand"),
        "xlm" => text.contains("stellar"),
        "vet" => text.contains("vechain"),
        _ => false,
    }
}

/// P0-2: Returns `true` ONLY when SBTA is permitted to manage (trail/trim/exit) a held Spot coin.
/// Pre-existing wallet holdings remain 100% untouched unless `manage_existing_holdings` is enabled,
/// the user explicitly opted the coin in (`user_opted_in`), or SBTA itself bought a managed slice
/// (`sbta_managed_qty > 1e-10`).
pub fn should_manage_holding(
    manage_existing_holdings: bool,
    meta: Option<&PositionMetaRow>,
) -> bool {
    if manage_existing_holdings {
        return true;
    }
    match meta {
        Some(m) => m.sbta_managed_qty > 1e-10 || m.user_opted_in,
        None => false,
    }
}

/// P0-2: Caps any automated sell/trim quantity strictly to `sbta_managed_qty.min(free_qty)`
/// unless `manage_existing_holdings || meta.user_opted_in` is true.
pub fn capped_sellable_qty(
    free_qty: f64,
    manage_existing_holdings: bool,
    meta: Option<&PositionMetaRow>,
) -> f64 {
    let free = if free_qty.is_finite() && free_qty > 0.0 {
        free_qty
    } else {
        0.0
    };
    if manage_existing_holdings || meta.map(|m| m.user_opted_in).unwrap_or(false) {
        return free;
    }
    let managed = meta
        .map(|m| {
            if m.sbta_managed_qty.is_finite() {
                m.sbta_managed_qty.max(0.0)
            } else {
                0.0
            }
        })
        .unwrap_or(0.0);
    managed.min(free)
}

/// P1-4: LLM-only RSS `shariah_alert` classifications must NEVER trigger automatic market sells.
/// Only severe non-Shariah bearish news shocks (`intensity >= 9` mentioning the symbol) can exit.
pub fn should_trigger_news_exit(symbol: &str, news: &NewsSignal) -> bool {
    if news.shariah_alert {
        return false;
    }
    headline_mentions_symbol(symbol, &news.headline)
        && news.direction == "bearish"
        && news.intensity >= 9
}

/// P0-5: Computes flow-free daily trading loss % purely from Spot Trading P&L delta,
/// excluding external deposits, withdrawals, and card spend.
pub fn compute_flow_free_daily_loss_pct(
    day_start_trading_pnl_usd: f64,
    current_trading_pnl_usd: f64,
    day_start_equity_usd: f64,
) -> f64 {
    if !day_start_trading_pnl_usd.is_finite()
        || !current_trading_pnl_usd.is_finite()
        || !day_start_equity_usd.is_finite()
        || day_start_equity_usd <= 0.0
    {
        return 0.0;
    }
    let pnl_delta = current_trading_pnl_usd - day_start_trading_pnl_usd;
    ((-pnl_delta).max(0.0) / day_start_equity_usd) * 100.0
}

pub struct SpotEngine;

impl SpotEngine {
    /// Builds the Halal `GREEN` candidate universe, strictly excluding Shariah `RED` coins and
    /// user `excluded_coins`, and prioritizing `pinned_coins` and `cycle_coins`.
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
                    u == "RED" || u == "HARAM" || u == "NON-COMPLIANT" || u == "NOT_HALAL"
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

        // 1. Pinned Halal coins first
        for p in &pinned_list {
            if all_green.is_empty() || all_green.contains(p) || DEFAULT_COINS.contains(&p.as_str()) {
                push_if_allowed(&mut candidates, p, 14);
            }
        }
        // 2. Core liquid Halal majors next so evolution & entries prioritize deep books
        for sym in DEFAULT_COINS {
            if all_green.is_empty() || all_green.contains(&sym.to_string()) {
                push_if_allowed(&mut candidates, sym, 12);
            }
        }
        // 3. Remaining user focus / Halal GREEN pairs
        if ai_mode == "manual" {
            for sym in &all_green {
                if manual_cycle_set.is_empty() || manual_cycle_set.contains(sym) {
                    push_if_allowed(&mut candidates, sym, 14);
                }
            }
        } else {
            for sym in &all_green {
                push_if_allowed(&mut candidates, sym, 12);
            }
        }

        (
            candidates,
            red_set,
            excluded_list,
            pinned_list,
            total_shariah_green_count,
        )
    }

    /// Reads current unified engine status directly from `LedgerDb` and `VaultManager`.
    pub fn status(
        ledger: &LedgerDb,
        vault: &VaultManager,
        usd_to_aed: f64,
    ) -> Result<SpotEngineStatus, String> {
        let profile = ledger.get_profile().unwrap_or_default();
        let is_testnet = profile.account_environment != "live";
        let api_key_connected = vault
            .get_binance_credentials_for_mode(is_testnet)
            .ok()
            .flatten()
            .is_some();
        let ai_mode = normalize_ai_mode(
            &profile.ai_mode,
            &profile.autonomy_mode,
            &profile.execution_mode,
        );
        let (acct_snap, _) = read_synced_account_snapshot(ledger, api_key_connected, usd_to_aed);
        let perf = ledger.compute_performance().ok();
        let held_red_count = perf.as_ref().map(|p| p.held_red_count).unwrap_or(0);
        let positions_cnt = ledger
            .list_positions()
            .map(|ps| {
                ps.into_iter()
                    .filter(|p| p.qty_sats > 0 && p.value_subfils >= 5000)
                    .count()
            })
            .unwrap_or(0);
        let archive = ledger.load_evolution_archive().unwrap_or_default();
        let recent_lessons = ledger.recent_trade_experience(10).unwrap_or_default();
        let cooldown_symbols = ledger.list_active_cooldown_symbols(Utc::now());

        let cycles_completed = ledger
            .get_meta("engine_cycles_completed", "0")
            .parse::<i64>()
            .unwrap_or(0);
        let orders_executed = ledger
            .get_meta("engine_orders_executed", "0")
            .parse::<i64>()
            .unwrap_or(0);
        let red_unwound_count = ledger
            .get_meta("engine_red_unwound_count", "0")
            .parse::<i64>()
            .unwrap_or(0);
        let last_cycle_iso = ledger.get_meta("engine_last_cycle_iso", "");
        let model_loaded = ledger.get_meta("engine_last_model_loaded", "Aras AI");
        let cmm_trained = ledger.get_meta("engine_last_cmm_trained", "false") == "true";
        let daily_stop_hit = ledger.get_meta("engine_daily_stop_hit", "0") == "1";
        let dd_pause_hit = ledger.get_meta("engine_dd_pause_hit", "0") == "1";

        let execution_state = if !api_key_connected {
            "awaiting_api_key".to_string()
        } else if ai_mode == "advisory" {
            "advisory_only".to_string()
        } else if profile.bot_paused || !profile.onboarding_completed {
            "paused".to_string()
        } else if daily_stop_hit {
            "daily_stop_paused".to_string()
        } else if dd_pause_hit {
            "drawdown_paused".to_string()
        } else {
            "active_guarded".to_string()
        };

        let exchange_network = if api_key_connected {
            if is_testnet {
                "binance_testnet".to_string()
            } else {
                "binance_mainnet".to_string()
            }
        } else {
            String::new()
        };

        Ok(SpotEngineStatus {
            ok: true,
            account_environment: profile.account_environment,
            exchange_network,
            api_key_connected,
            ai_mode,
            bot_paused: profile.bot_paused,
            execution_state,
            model_loaded,
            cmm_trained,
            cycles_completed,
            orders_executed,
            red_unwound_count,
            held_red_count,
            last_cycle_iso,
            account_equity_usd: round2(acct_snap.total_usd),
            free_cash_usd: round2(acct_snap.free_cash_usd),
            active_positions_count: positions_cnt,
            cooldown_symbols,
            recent_lessons,
            evolution: archive.to_summary(),
        })
    }

    /// Returns live Aras JEPA-Core status, Markov regime odds, latest counterfactual branch scores,
    /// causal post-mortem lessons, verified hypotheses, and shadow evolution log.
    pub fn jepa_status(ledger: &LedgerDb, brain: &BrainEngine) -> JepaStatusSummary {
        let (
            generation,
            trained,
            param_count,
            oos_net_bps,
            skill_alpha_bps,
            p_holm,
            latent_mse,
            live_pred_rmse_bps,
            updated_iso,
            weights_path,
            tracked_symbols,
        ) = brain.jepa_weights_meta(ledger);
        let regime = brain.jepa_regime_view();
        let latest_decision = {
            let raw = ledger.get_meta("jepa_latest_decision_json", "");
            if raw.trim().is_empty() {
                None
            } else {
                serde_json::from_str::<CounterfactualDecision>(&raw).ok()
            }
        };
        let (episodes_total, episodes_resolved) = ledger.count_jepa_episodes();
        let recent_post_mortems = ledger
            .list_recent_jepa_episodes(8, true)
            .unwrap_or_default();
        let hypotheses: Vec<CausalHypothesis> = ledger
            .list_jepa_hypotheses(24)
            .unwrap_or_default()
            .into_iter()
            .filter(|h| h.status != "demoted" && h.is_domain_valid())
            .take(12)
            .collect();
        let evolution_log = ledger.list_jepa_evolution_log(8).unwrap_or_default();

        JepaStatusSummary {
            ok: true,
            generation,
            trained,
            param_count,
            oos_net_bps,
            skill_alpha_bps,
            p_holm,
            latent_mse,
            live_pred_rmse_bps: (live_pred_rmse_bps * 10.0).round() / 10.0,
            updated_iso,
            weights_path,
            tracked_symbols,
            regime,
            latest_decision,
            episodes_total,
            episodes_resolved,
            recent_post_mortems,
            hypotheses,
            evolution_log,
        }
    }

    /// Resolves any due committed JEPA efference episodes against live exchange prices, runs
    /// single-factor causal post-mortems, stores candidate rules, and enforces hypothesis probation.
    pub async fn resolve_due_jepa_episodes(
        ledger: &LedgerDb,
        brain: &BrainEngine,
        is_testnet: bool,
    ) -> usize {
        let now_iso = Utc::now().to_rfc3339();
        let due = match ledger.list_due_jepa_episodes(&now_iso, 24) {
            Ok(v) if !v.is_empty() => v,
            _ => return 0,
        };
        let mut syms: Vec<String> = vec!["BTCUSDT".to_string()];
        for ep in &due {
            let s = ep.symbol.to_ascii_uppercase();
            if !syms.contains(&s) {
                syms.push(s);
            }
        }
        let sym_refs: Vec<&str> = syms.iter().map(String::as_str).collect();
        let tickers = fetch_live_tickers(&sym_refs, is_testnet).await;
        let px_map: HashMap<String, f64> = tickers
            .into_iter()
            .filter(|t| t.price > 0.0)
            .map(|t| (t.symbol.to_ascii_uppercase(), t.price))
            .collect();
        let btc_exit_px = px_map.get("BTCUSDT").copied().unwrap_or(0.0);
        let weights = brain.jepa_weights_snapshot();
        let active_hyps = ledger
            .list_jepa_hypotheses(32)
            .unwrap_or_default()
            .into_iter()
            .filter(|h| h.status == "active")
            .collect::<Vec<_>>();

        let mut resolved_cnt = 0usize;
        for ep in due {
            let Some(&exit_px) = px_map.get(&ep.symbol.to_ascii_uppercase()) else {
                continue;
            };
            if ep.entry_px_usd <= 0.0 || exit_px <= 0.0 {
                continue;
            }
            let mkt_ret_bps = (((exit_px - ep.entry_px_usd) / ep.entry_px_usd) * 10_000.0).round() as i64;
            let btc_ret_bps = if ep.btc_entry_px_usd > 0.0 && btc_exit_px > 0.0 {
                (((btc_exit_px - ep.btc_entry_px_usd) / ep.btc_entry_px_usd) * 10_000.0).round() as i64
            } else {
                0
            };
            let realized_dd_bps = (-mkt_ret_bps).max(0);
            let obs_vec: Vec<f32> = serde_json::from_str(&ep.obs_json).unwrap_or_default();
            let mut obs = [0.0_f32; JEPA_OBS_DIM];
            for (i, v) in obs_vec.into_iter().take(JEPA_OBS_DIM).enumerate() {
                obs[i] = v;
            }
            let chosen_act = ActionPrimitive::from_code(&ep.chosen_action);
            let realized_action_net_bps =
                compute_realized_action_net_bps(chosen_act, mkt_ret_bps, realized_dd_bps);
            let h_sec = if ep.horizon_sec > 0 {
                ep.horizon_sec as u64
            } else {
                (ep.horizon_hours.max(1) as u64) * 3_600
            };
            let pm = run_single_factor_post_mortem(
                &weights,
                &ep.symbol,
                &obs,
                ep.regime_idx.max(0) as usize,
                &ep.chosen_action,
                h_sec,
                ep.pred_ret_bps,
                realized_action_net_bps,
                mkt_ret_bps,
                btc_ret_bps,
            );
            brain.update_jepa_live_rmse(pm.pred_err_bps as f64);

            if ledger
                .resolve_jepa_episode(
                    ep.id,
                    &now_iso,
                    exit_px,
                    btc_exit_px,
                    pm.realized_net_bps,
                    realized_dd_bps,
                    &pm.root_cause_factor,
                    &pm.counterfactual_best_action,
                    pm.counterfactual_saved_bps,
                    &pm.plain_english_lesson,
                )
                == Ok(true)
            {
                resolved_cnt += 1;
                if pm.counterfactual_saved_bps >= 35 {
                    if let Some(cand) = pm.candidate_hypothesis {
                        let _ = ledger.upsert_jepa_hypothesis(&cand);
                    }
                }
                // Live probation check for active causal hypotheses
                let expected_sigma = (ep.pred_sigma_bps.abs().max(80)) as f64;
                let err_ratio_now = (pm.pred_err_bps as f64) / expected_sigma;
                for h in &active_hyps {
                    if h.matches(&obs, ep.regime_idx.max(0) as usize) {
                        let next_trials = h.live_trials.saturating_add(1);
                        let next_ratio = 0.85 * h.live_err_ratio + 0.15 * err_ratio_now;
                        let next_status = if next_trials >= 10 && next_ratio > 1.5 {
                            "demoted"
                        } else {
                            "active"
                        };
                        let _ = ledger.update_jepa_hypothesis_probation(
                            h.id,
                            next_trials,
                            (next_ratio * 100.0).round() / 100.0,
                            next_status,
                        );
                    }
                }
            }
        }
        resolved_cnt
    }

    /// Runs live shadow JEPA training + 5-Judge Sealed Holdout Falsifier on real 1h Binance Spot
    /// history, atomically promoting new weights & causal hypotheses only when all 5 judges pass.
    pub async fn run_jepa_shadow_improvement(
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<JepaEvolutionReport, String> {
        let profile = ledger.get_profile().unwrap_or_default();
        let is_testnet = profile.account_environment != "live";
        let _ = Self::resolve_due_jepa_episodes(ledger, brain, is_testnet).await;

        let ai_mode = normalize_ai_mode(
            &profile.ai_mode,
            &profile.autonomy_mode,
            &profile.execution_mode,
        );
        let (green_coins, red_set, excluded_list, _pinned, _) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        let excluded_set: HashSet<String> = excluded_list.into_iter().collect();

        // Anchor on the 8 liquid Halal core Spot pairs first (excluding RED/excluded coins),
        // then append up to 4 backup screened green coins so Testnet-only tickers returning 0
        // Mainnet klines can never starve the 8-pair panel.
        let mut train_syms: Vec<String> = vec!["BTCUSDT".to_string()];
        for &def in &DEFAULT_COINS {
            let s = def.to_string();
            if !red_set.contains(&s) && !excluded_set.contains(&s) && !train_syms.contains(&s) {
                train_syms.push(s);
            }
        }
        for sym in green_coins {
            if train_syms.len() >= 12 {
                break;
            }
            if !excluded_set.contains(&sym) && !red_set.contains(&sym) && !train_syms.contains(&sym)
            {
                train_syms.push(sym);
            }
        }

        // Fetch 2,400 chronological 1h bars concurrently across candidates and keep the first
        // 8 liquid Halal pairs with >= 400 bars so the sealed 30% holdout has full 8-pair power.
        let mut join_set = tokio::task::JoinSet::new();
        for sym in train_syms.clone() {
            join_set.spawn(async move {
                let bars = fetch_spot_klines_1h_paginated(&sym, 2400).await;
                (sym, bars)
            });
        }
        let mut fetched_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        while let Some(res) = join_set.join_next().await {
            if let Ok((sym, bars)) = res {
                fetched_map.insert(sym, bars);
            }
        }

        let mut panel: Vec<(String, Vec<CandlePoint>)> = Vec::new();
        let mut btc_bars: Vec<CandlePoint> = Vec::new();
        for sym in &train_syms {
            if let Some(bars) = fetched_map.remove(sym) {
                if sym == "BTCUSDT" {
                    btc_bars = bars.clone();
                }
                if bars.len() >= 400 && panel.len() < 8 {
                    panel.push((sym.clone(), bars));
                }
            }
        }
        let min_len = panel
            .iter()
            .map(|(_, b)| b.len())
            .min()
            .unwrap_or(0)
            .min(btc_bars.len());
        let btc_aligned = if min_len > 0 {
            btc_bars[btc_bars.len() - min_len..].to_vec()
        } else {
            Vec::new()
        };
        let panel_aligned: Vec<(String, Vec<CandlePoint>)> = if min_len > 0 {
            panel
                .into_iter()
                .map(|(s, b)| {
                    let st = b.len() - min_len;
                    (s, b[st..].to_vec())
                })
                .collect()
        } else {
            Vec::new()
        };

        // Concurrently fetch causally-clamped multi-regime 1s/1m (4 checkpoints) and 1d streams
        // strictly `<= train_end_ts_ms` so shadow training spans 1s..4w with zero sealed-holdout leak.
        let mut aux_multiscale: Vec<MultiScaleTrainSeries> = Vec::new();
        let train_end_ts_ms = if min_len >= 260 && btc_aligned.len() == min_len {
            let train_end = ((min_len as f64) * 0.68).round() as usize;
            let end_ts = btc_aligned[train_end.saturating_sub(1)].ts_ms;
            let ckpt_ts = [
                btc_aligned[(train_end / 4).max(60)].ts_ms,
                btc_aligned[(train_end / 2).max(60)].ts_ms,
                btc_aligned[((train_end * 3) / 4).max(60)].ts_ms,
                end_ts,
            ];
            let mut ms_jobs = tokio::task::JoinSet::new();
            for (sym, _) in &panel_aligned {
                let s = sym.clone();
                ms_jobs.spawn(async move {
                    let (s1_a, s1_b, s1_c, s1_d, m1_a, m1_b, m1_c, m1_d, b1d) = tokio::join!(
                        fetch_spot_klines_interval_before(&s, "1s", 250, Some(ckpt_ts[0]), false),
                        fetch_spot_klines_interval_before(&s, "1s", 250, Some(ckpt_ts[1]), false),
                        fetch_spot_klines_interval_before(&s, "1s", 250, Some(ckpt_ts[2]), false),
                        fetch_spot_klines_interval_before(&s, "1s", 250, Some(ckpt_ts[3]), false),
                        fetch_spot_klines_interval_before(&s, "1m", 250, Some(ckpt_ts[0]), false),
                        fetch_spot_klines_interval_before(&s, "1m", 250, Some(ckpt_ts[1]), false),
                        fetch_spot_klines_interval_before(&s, "1m", 250, Some(ckpt_ts[2]), false),
                        fetch_spot_klines_interval_before(&s, "1m", 250, Some(ckpt_ts[3]), false),
                        fetch_spot_klines_interval_before(&s, "1d", 365, Some(end_ts), false),
                    );
                    let mut b1s = Vec::with_capacity(1000);
                    b1s.extend(s1_a);
                    b1s.extend(s1_b);
                    b1s.extend(s1_c);
                    b1s.extend(s1_d);
                    let mut b1m = Vec::with_capacity(1000);
                    b1m.extend(m1_a);
                    b1m.extend(m1_b);
                    b1m.extend(m1_c);
                    b1m.extend(m1_d);
                    MultiScaleTrainSeries {
                        symbol: s,
                        bars_1s: b1s,
                        bars_1m: b1m,
                        bars_1d: b1d,
                    }
                });
            }
            while let Some(res) = ms_jobs.join_next().await {
                if let Ok(ms) = res {
                    aux_multiscale.push(ms);
                }
            }
            end_ts
        } else {
            0
        };

        // Build live-experience replay samples from resolved efference episodes strictly older
        // than `train_end_ts_ms` (zero sealed-holdout temporal leakage!) with winsorized targets
        // so single-tick thin-orderbook Testnet wicks cannot corrupt shadow training.
        let resolved_eps = ledger
            .list_recent_jepa_episodes(100, true)
            .unwrap_or_default();
        let mut replay_samples: Vec<JepaTrainingSample> = Vec::with_capacity(resolved_eps.len());
        if train_end_ts_ms > 0 {
            for ep in resolved_eps {
                let committed_ts_ms = chrono::DateTime::parse_from_rfc3339(&ep.committed_iso)
                    .map(|dt| dt.timestamp_millis())
                    .unwrap_or(i64::MAX);
                if committed_ts_ms > train_end_ts_ms {
                    continue;
                }
                let obs_vec: Vec<f32> = serde_json::from_str(&ep.obs_json).unwrap_or_default();
                if obs_vec.len() < 12 {
                    continue;
                }
                let mut obs_t = [0.0_f32; JEPA_OBS_DIM];
                for (i, v) in obs_vec.into_iter().take(JEPA_OBS_DIM).enumerate() {
                    obs_t[i] = if v.is_finite() { v } else { 0.0 };
                }
                let mut reg_probs = [0.05_f32; JEPA_NUM_REGIMES];
                let r_idx = (ep.regime_idx.max(0) as usize).min(JEPA_NUM_REGIMES - 1);
                reg_probs[r_idx] = 0.85;
                let h_sec = if ep.horizon_sec > 0 {
                    ep.horizon_sec as u64
                } else {
                    (ep.horizon_hours.max(1) as u64) * 3_600
                };
                replay_samples.push(JepaTrainingSample {
                    obs_prev2: obs_t,
                    obs_prev1: obs_t,
                    obs_t,
                    obs_next: obs_t,
                    has_latent_target: false,
                    regime_probs: reg_probs,
                    action: ActionPrimitive::from_code(&ep.chosen_action),
                    horizon_sec: h_sec,
                    target_ret_bps: (ep.realized_net_bps as f32).clamp(-450.0, 450.0),
                    target_dd_bps: (ep.realized_dd_bps.max(0) as f32).clamp(0.0, 450.0),
                });
            }
        }

        let all_hyps = ledger.list_jepa_hypotheses(40).unwrap_or_default();
        for h in &all_hyps {
            if (h.status == "candidate" || h.status == "active") && !h.is_domain_valid() {
                let _ = ledger.update_jepa_hypothesis_probation(
                    h.id,
                    h.live_trials,
                    h.live_err_ratio,
                    "demoted",
                );
            }
        }
        let active_hyps: Vec<CausalHypothesis> = all_hyps
            .iter()
            .filter(|h| h.status == "active" && h.is_domain_valid())
            .cloned()
            .collect();
        let candidate_hyps: Vec<CausalHypothesis> = all_hyps
            .iter()
            .filter(|h| h.status == "candidate" && h.is_domain_valid())
            .cloned()
            .collect();

        let incumbent = brain.jepa_weights_snapshot();
        let (final_weights, final_hyps, report) = tokio::task::spawn_blocking(move || {
            verify_shadow_and_promote_multiscale(
                &incumbent,
                &panel_aligned,
                &btc_aligned,
                &aux_multiscale,
                &active_hyps,
                &candidate_hyps,
                &replay_samples,
                6,
                1.5e-3,
            )
        })
        .await
        .map_err(|e| format!("JEPA shadow training task failed: {e}"))?;

        let now_iso = Utc::now().to_rfc3339();
        let _ = ledger.set_meta("jepa_last_evolve_iso", &now_iso);
        let _ = ledger.insert_jepa_evolution_log(&report);

        if report.promoted {
            let live_path = default_live_jepa_path();
            if save_jepa_atomic(&final_weights, &live_path).is_ok() {
                brain.reload_jepa_weights(final_weights, live_path);
            }
            for h in &final_hyps {
                let _ = ledger.upsert_jepa_hypothesis(h);
            }
            let _ = ledger.record_decision(
                "PORTFOLIO",
                "GUARD_PLACED",
                &profile.account_environment,
                &format!("Aras AI Model Upgraded to Gen {}", report.generation),
                &report.summary_note,
                "Passed all 5 out-of-sample verification checks net of exchange fees.",
                "Sealed temporal holdout + random-shift null control + cross-pair stability + lesion check.",
                "Previous checkpoint preserved safely for instant fallback.",
                "HALAL_PASS",
                60,
            );
        }
        brain.refresh_live_context(ledger, vault, "jepa_evolution");
        Ok(report)
    }

    /// Runs a complete 720-bar (`30d`) purged 3-fold walk-forward GP + 3x3 regime evolution pass
    /// on live Binance candles and persists results directly into `ledger.sqlite3`.
    pub async fn run_evolution_pass(
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<EvolutionRunReport, String> {
        let profile = ledger.get_profile().unwrap_or_default();
        let is_testnet = profile.account_environment != "live";
        let ai_mode = normalize_ai_mode(
            &profile.ai_mode,
            &profile.autonomy_mode,
            &profile.execution_mode,
        );
        let (green_coins, red_set, excluded_list, _pinned, _) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        let excluded_set: HashSet<String> = excluded_list.into_iter().collect();

        let news = brain.get_live_news_feed(ledger, false).await;
        let _ = is_testnet;
        // Always source 720h walk-forward research candles from Mainnet public Spot OHLCV
        // (matching `run_jepa_shadow_improvement`), because Testnet klines reset frequently.
        let btc_1h = fetch_spot_klines_1h_paginated("BTCUSDT", 720).await;
        let cmm_trained = brain.cmm_status(ledger).trained;

        let mut bundles: Vec<CoinMarketBundle> = Vec::new();
        for sym in green_coins.iter().take(6) {
            if excluded_set.contains(sym) || red_set.contains(sym) {
                continue;
            }
            let bars_1h = if sym == "BTCUSDT" {
                btc_1h.clone()
            } else {
                fetch_spot_klines_1h_paginated(sym, 720).await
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

        let mut archive = ledger.load_evolution_archive().unwrap_or_default();
        let salt = (archive.generation as u64)
            .wrapping_mul(31)
            .wrapping_add(bundles.len() as u64);
        let mut rng = DeterministicRng::from_entropy(salt);
        let cfg = EvolutionConfig::default();
        let report = evolve_archive_on_bundles(&mut archive, &bundles, &red_set, &cfg, &mut rng);
        ledger.save_evolution_archive(&archive)?;
        let _ = ledger.set_meta("engine_last_cmm_trained", if cmm_trained { "true" } else { "false" });
        let _ = ledger.record_decision(
            "PORTFOLIO",
            "GUARD_PLACED",
            &profile.account_environment,
            &format!(
                "Strategy evolution Gen {} ({})",
                report.generation, report.active_regime_label
            ),
            &report.summary_note,
            &format!(
                "Evaluated {} candidates across {} Halal Spot coins (720h walk-forward history).",
                report.candidates_evaluated,
                bundles.len()
            ),
            "3-fold purged out-of-sample walk-forward + 99 circular shifts (p_holm < 0.05).",
            "Baseline safely retained whenever no challenger passes every causal gate.",
            "HALAL_PASS",
            60,
        );
        brain.refresh_live_context(ledger, vault, "strategy_evolution");
        Ok(report)
    }

    /// Explicitly unwinds all held Shariah `RED` positions on the connected Binance API account.
    pub async fn unwind_all_red_holdings(
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<UnwindBatchReport, String> {
        Self::unwind_red_holdings_for_symbols(ledger, vault, brain, None).await
    }

    /// Explicitly unwinds either a single user-confirmed Shariah `RED` symbol (`Some("XYZUSDT")`)
    /// or all held `RED` positions (`None`) on the connected Binance API account.
    pub async fn unwind_red_holdings_for_symbols(
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
        target_symbol: Option<&str>,
    ) -> Result<UnwindBatchReport, String> {
        let profile = ledger.get_profile().unwrap_or_default();
        let is_testnet = profile.account_environment != "live";
        let Some((ak, sk)) = vault
            .get_trade_capable_binance_credentials_for_mode(is_testnet)
            .map_err(|e| format!("vault read error: {e}"))?
        else {
            return Err("Connect a verified trade-capable 1x Spot Binance API key before unwinding holdings.".to_string());
        };
        let fx = brain.cached_fx_or_default();
        let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
        let (_, red_set, _, _, _) = Self::resolve_candidate_universe(ledger, &profile.ai_mode);
        let normalized_target = target_symbol
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_symbol);
        let mut exited_set = HashSet::new();
        let report = Self::unwind_red_holdings_inner(
            ledger,
            &ak,
            &sk,
            is_testnet,
            &red_set,
            normalized_target.as_deref(),
            usd_to_aed,
            &profile.account_environment,
            100,
            &mut exited_set,
        )
        .await;
        if !report.unwound.is_empty() || !report.quarantined.is_empty() {
            let _ = Self::sync_account_now_with_origin(
                ledger,
                &ak,
                &sk,
                is_testnet,
                usd_to_aed,
                SyncOrigin::PostInternalExecution {
                    reason: "shariah_red_unwind",
                },
            )
            .await;
        }
        brain.refresh_live_context(ledger, vault, "shariah_red_unwind");
        Ok(report)
    }

    /// Runs one complete unified Spot cycle directly on the connected Binance API account.
    pub async fn run_cycle(
        ledger: &LedgerDb,
        vault: &VaultManager,
        brain: &BrainEngine,
    ) -> Result<SpotEngineStatus, String> {
        let now_iso = Utc::now().to_rfc3339();
        let fx_now = brain.cached_fx_or_default();
        let usd_to_aed = *fx_now.rates.get("AED").unwrap_or(&3.6725);
        let profile = ledger.get_profile().unwrap_or_default();
        let is_testnet = profile.account_environment != "live";
        let ai_mode = normalize_ai_mode(
            &profile.ai_mode,
            &profile.autonomy_mode,
            &profile.execution_mode,
        );
        let is_autonomous = ai_mode == "autonomous";
        let is_advisory = ai_mode == "advisory";
        let cmm_trained = brain.cmm_status(ledger).trained;
        let harness_st = brain.harness_status().await;

        let _ = ledger.set_meta("engine_last_model_loaded", &harness_st.model);
        let _ = ledger.set_meta(
            "engine_last_cmm_trained",
            if cmm_trained { "true" } else { "false" },
        );

        let Some((ak, sk)) = vault
            .get_binance_credentials_for_mode(is_testnet)
            .ok()
            .flatten()
        else {
            return Self::status(ledger, vault, usd_to_aed);
        };

        // 1. Sync real connected API balances & venue-consistent prices first, and resolve any due JEPA episodes
        let synced_tickers = Self::sync_account_now(ledger, &ak, &sk, is_testnet, usd_to_aed)
            .await
            .unwrap_or_default();
        let _ = Self::resolve_due_jepa_episodes(ledger, brain, is_testnet).await;

        let (green_coins, red_set, excluded_list, pinned_list, total_shariah_green_count) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        let excluded_set: HashSet<String> = excluded_list.iter().cloned().collect();

        // Reuse venue-consistent live prices from sync_account_now, only fetching any missing green candidate symbols
        let held_positions = ledger.list_positions().unwrap_or_default();
        let mut ticker_map: HashMap<String, (f64, f64)> = synced_tickers
            .into_iter()
            .map(|t| (t.symbol, (t.price, t.change_24h_pct)))
            .collect();
        let mut missing_syms: Vec<String> = Vec::new();
        for s in green_coins.iter().chain(std::iter::once(&"BTCUSDT".to_string())) {
            if !ticker_map.contains_key(s) && !missing_syms.contains(s) {
                missing_syms.push(s.clone());
            }
        }
        if !missing_syms.is_empty() {
            let sym_refs: Vec<&str> = missing_syms.iter().map(String::as_str).collect();
            for t in fetch_live_tickers(&sym_refs, is_testnet).await {
                ticker_map.insert(t.symbol, (t.price, t.change_24h_pct));
            }
        }

        // Build candle set for candidate universe + top 6 GREEN & top 4 AMBER non-RED held positions
        let mut scan_syms: Vec<String> = green_coins.clone();
        if !scan_syms.iter().any(|s| s == "BTCUSDT") {
            scan_syms.push("BTCUSDT".to_string());
        }
        let mut sorted_held = held_positions.clone();
        sorted_held.sort_by(|a, b| b.value_subfils.cmp(&a.value_subfils));
        for p in sorted_held
            .iter()
            .filter(|p| {
                p.qty_sats > 0
                    && p.halal_status.eq_ignore_ascii_case("GREEN")
                    && !red_set.contains(&p.symbol.to_ascii_uppercase())
            })
            .take(6)
        {
            let su = p.symbol.to_ascii_uppercase();
            if !scan_syms.contains(&su) {
                scan_syms.push(su);
            }
        }
        for p in sorted_held
            .iter()
            .filter(|p| {
                p.qty_sats > 0
                    && !p.halal_status.eq_ignore_ascii_case("GREEN")
                    && !p.halal_status.eq_ignore_ascii_case("RED")
                    && !red_set.contains(&p.symbol.to_ascii_uppercase())
            })
            .take(4)
        {
            let su = p.symbol.to_ascii_uppercase();
            if !scan_syms.contains(&su) {
                scan_syms.push(su);
            }
        }

        let mut kline_jobs = tokio::task::JoinSet::new();
        for (idx_s, sym) in scan_syms.iter().enumerate() {
            if red_set.contains(sym) && sym != "BTCUSDT" {
                continue;
            }
            let s_owned = sym.clone();
            let fetch_micro = idx_s < 10 || sym == "BTCUSDT";
            kline_jobs.spawn(async move {
                if fetch_micro {
                    let (bars_1h, bars_1s, bars_1m) = tokio::join!(
                        fetch_spot_klines_1h(&s_owned, 540, is_testnet),
                        fetch_spot_klines_interval_before(&s_owned, "1s", 30, None, is_testnet),
                        fetch_spot_klines_interval_before(&s_owned, "1m", 16, None, is_testnet),
                    );
                    (s_owned, bars_1h, bars_1s, bars_1m)
                } else {
                    let bars_1h = fetch_spot_klines_1h(&s_owned, 540, is_testnet).await;
                    (s_owned, bars_1h, Vec::new(), Vec::new())
                }
            });
        }
        // Fetch live sanitized News Radar concurrently while kline HTTP requests are in flight
        let news = brain.get_live_news_feed(ledger, false).await;
        let mut fetched_kline_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        let mut candles_1s_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        let mut candles_1m_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        while let Some(res) = kline_jobs.join_next().await {
            if let Ok((s_owned, bars_1h, bars_1s, bars_1m)) = res {
                if !bars_1s.is_empty() {
                    candles_1s_map.insert(s_owned.clone(), bars_1s);
                }
                if !bars_1m.is_empty() {
                    candles_1m_map.insert(s_owned.clone(), bars_1m);
                }
                fetched_kline_map.insert(s_owned, bars_1h);
            }
        }
        let btc_candles_1h = fetched_kline_map
            .get("BTCUSDT")
            .cloned()
            .unwrap_or_default();
        let btc_px = ticker_map
            .get("BTCUSDT")
            .map(|x| x.0)
            .or_else(|| btc_candles_1h.last().map(|b| b.close))
            .unwrap_or(0.0);
        let btc_mom_1h_bps = compute_return_bps(&btc_candles_1h, 1);

        let mut candles_1h_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        let mut quants: Vec<(QuantSnapshot, NewsSignal)> = Vec::new();
        let mut llm_news_reviews = 0usize;
        for sym in &scan_syms {
            if red_set.contains(sym) {
                continue;
            }
            let Some(c1h) = fetched_kline_map.remove(sym) else {
                continue;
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
            let snap = compute_quant_snapshot(
                sym,
                px,
                chg24,
                &c1h,
                candles_1m_map.get(sym).map(Vec::as_slice),
                btc_mom_1h_bps,
            );
            let mut news_sig = aggregate_news_for_symbol(sym, &news.items);
            if news_sig.intensity >= 6 && headline_mentions_symbol(sym, &news_sig.headline) {
                let cache_key = format!(
                    "news_cls_v1:{}:{}",
                    sym,
                    headline_hash_prefix(&news_sig.headline)
                );
                let cached_raw = ledger.get_meta(&cache_key, "");
                if let Ok(cls) = serde_json::from_str::<crate::harness::NewsClassificationJson>(&cached_raw) {
                    news_sig.news_type = cls.news_type;
                    news_sig.intensity = cls.intensity;
                    news_sig.decay_hours = cls.decay_hours;
                    news_sig.direction = cls.direction;
                    news_sig.action_bias = cls.action_bias;
                    news_sig.shariah_alert = news_sig.news_type == "shariah_riba_shift"
                        || news_sig.action_bias == "block_coin_shariah";
                    news_sig.reasoning = cls.reasoning;
                    news_sig = sanitize_llm_news_override(news_sig, green_coins.contains(sym));
                } else if llm_news_reviews < 1 && brain.harness_connected().await {
                    llm_news_reviews += 1;
                    if let Ok((cls, _)) = brain
                        .classify_headline_with_4b(sym, &news_sig.headline)
                        .await
                    {
                        if let Ok(s_json) = serde_json::to_string(&cls) {
                            let _ = ledger.set_meta(&cache_key, &s_json);
                        }
                        news_sig.news_type = cls.news_type;
                        news_sig.intensity = cls.intensity;
                        news_sig.decay_hours = cls.decay_hours;
                        news_sig.direction = cls.direction;
                        news_sig.action_bias = cls.action_bias;
                        news_sig.shariah_alert = news_sig.news_type == "shariah_riba_shift"
                            || news_sig.action_bias == "block_coin_shariah";
                        news_sig.reasoning = cls.reasoning;
                        news_sig = sanitize_llm_news_override(news_sig, green_coins.contains(sym));
                    }
                }
            }
            candles_1h_map.insert(sym.clone(), c1h);
            quants.push((snap, news_sig));
        }

        let cycles = ledger
            .get_meta("engine_cycles_completed", "0")
            .parse::<i64>()
            .unwrap_or(0)
            + 1;
        let _ = ledger.set_meta("engine_cycles_completed", &cycles.to_string());
        let _ = ledger.set_meta("engine_last_cycle_iso", &now_iso);

        let snap_lookup: HashMap<String, QuantSnapshot> = quants
            .iter()
            .map(|(q, _)| (q.symbol.clone(), q.clone()))
            .collect();
        let news_lookup: HashMap<String, NewsSignal> = quants
            .iter()
            .map(|(q, n)| (q.symbol.clone(), n.clone()))
            .collect();

        // Step Aras JEPA-Core Online Learned 4-State Markov Regime Filter + Active Hypotheses
        let active_jepa_hyps: Vec<CausalHypothesis> = ledger
            .list_jepa_hypotheses(32)
            .unwrap_or_default()
            .into_iter()
            .filter(|h| h.status == "active")
            .collect();
        if btc_candles_1h.len() >= 24 {
            let panel_refs: Vec<(&str, &[CandlePoint])> = candles_1h_map
                .iter()
                .map(|(s, b)| (s.as_str(), b.as_slice()))
                .collect();
            let last_btc_idx = btc_candles_1h.len() - 1;
            let m_obs = build_market_regime_obs(&btc_candles_1h, &panel_refs, last_btc_idx);
            let _ = brain.step_jepa_market_regime(&m_obs, btc_candles_1h[last_btc_idx].ts_ms);
        }

        // Compute trained Market Memory (CMM) signals (bar-timestamp deduplicated: 1 step per closed 1h bar)
        let mut cmm_lookup: HashMap<String, CmmStepSignal> = HashMap::new();
        if cmm_trained {
            for (snap, _) in &quants {
                if let Some(c1h) = candles_1h_map.get(&snap.symbol) {
                    let obs_seq = build_cmm_obs_seq(c1h, &btc_candles_1h);
                    let latest_ts = c1h.last().map(|b| b.ts_ms).unwrap_or(0);
                    if let Some(sig) =
                        brain.step_cmm_symbol_bars_dedup(ledger, &snap.symbol, &obs_seq, latest_ts)
                    {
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
        brain.sync_aras_operational_memory(ledger, vault, &autonomous_cal);

        // P0-5: User profile risk limits act as hard upper ceilings / reserve floors even in Autonomous mode.
        let user_max_coin_pct = profile.max_coin_alloc_pct.clamp(2.0, 50.0);
        let user_reserve_floor_pct = profile.reserve_cash_pct.clamp(0.0, 80.0);
        let user_daily_loss_stop_pct = profile.daily_loss_stop_pct.clamp(0.5, 15.0);
        let user_drawdown_pause_pct = profile.max_drawdown_pct.clamp(2.0, 35.0);

        let active_max_coin_pct = if is_autonomous {
            autonomous_cal
                .dynamic_max_coin_pct
                .clamp(2.0, 24.0)
                .min(user_max_coin_pct)
        } else {
            user_max_coin_pct
        };
        let active_reserve_floor_pct = if is_autonomous {
            autonomous_cal
                .dynamic_cash_reserve_pct
                .clamp(12.0, 80.0)
                .max(user_reserve_floor_pct)
        } else {
            user_reserve_floor_pct
        };
        let active_daily_loss_stop_pct = if is_autonomous {
            autonomous_cal
                .dynamic_daily_loss_stop_pct
                .clamp(0.5, 4.0)
                .min(user_daily_loss_stop_pct)
        } else {
            user_daily_loss_stop_pct
        };
        let active_drawdown_pause_pct = if is_autonomous {
            autonomous_cal
                .dynamic_max_drawdown_pct
                .clamp(2.0, 12.0)
                .min(user_drawdown_pause_pct)
        } else {
            user_drawdown_pause_pct
        };

        // Load evolved MAP-Elites StrategyGenome archive from ledger.sqlite3
        let archive = ledger.load_evolution_archive().unwrap_or_default();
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
        let promoted_champ = archive
            .niches
            .get(&live_regime)
            .or_else(|| archive.active_champion());
        let has_promoted_evo_champion = promoted_champ.is_some();
        let active_genome: StrategyGenome = promoted_champ
            .map(|c| c.genome.clone())
            .unwrap_or_else(|| frozen_baseline_genome("BTCUSDT", "1h"));

        // Never let unpromoted `frozen_baseline_genome` initiate live buys — it is strictly a
        // benchmark null control until an AlgoEvo champion passes out-of-sample promotion gates.
        let mut evo_signal_map: HashMap<String, (bool, bool, f64)> = HashMap::new();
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
                    let (raw_en, raw_ex, sz) = active_genome.evaluate_bar(last_feat);
                    evo_signal_map.insert(
                        snap.symbol.clone(),
                        (has_promoted_evo_champion && raw_en, raw_ex, sz),
                    );
                }
            }
        }

        let mut cycle_blocks: HashMap<String, String> = HashMap::new();

        // Strict fail-closed execution gate: advisory, paused, or read-only/unverified keys NEVER place orders
        let has_trade_capable_key = vault
            .get_trade_capable_binance_credentials_for_mode(is_testnet)
            .ok()
            .flatten()
            .is_some();
        let execution_armed =
            profile.onboarding_completed && !profile.bot_paused && !is_advisory && has_trade_capable_key;
        let mut any_order_placed = false;

        if execution_armed {
            let mut exited_this_cycle: HashSet<String> = HashSet::new();

            // Phase A (P0-2): NEVER auto-market-sell pre-existing RED coins autonomously!
            // Block all new buys into RED coins (enforced in Phase C + veto) and emit a non-duplicate
            // high-priority review notification leaving liquidation strictly to explicit user confirmation.
            let all_live_positions = ledger.list_positions().unwrap_or_default();
            for pos in &all_live_positions {
                let sym_u = pos.symbol.to_ascii_uppercase();
                let is_red = red_set.contains(&sym_u) || pos.halal_status.eq_ignore_ascii_case("RED");
                let val_usd = (pos.value_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
                if is_red && pos.qty_sats > 0 && val_usd >= MIN_UNWIND_USD {
                    let title = format!("Action needed: {sym_u} flagged non-compliant");
                    let msg = format!(
                        "{sym_u} (${val_usd:.2}) is flagged non-compliant under live Shariah screening. All new buys are blocked automatically; review and confirm liquidation manually from the Shariah tab if you wish to sell."
                    );
                    let dedup = format!("shariah_red_review:{sym_u}");
                    let _ = ledger.upsert_active_notification(
                        &dedup,
                        "shariah_red_review",
                        "warn",
                        &title,
                        &msg,
                        false,
                    );
                }
            }
            // Auto-resolve any stale Shariah RED notifications whose holding was unwound, fell below dust, or flipped GREEN.
            let _ = ledger.reconcile_notification_lifecycles(usd_to_aed, crate::updater::APP_VERSION);

            // Phase B (P0-2): Protect & manage ONLY SBTA-managed or user-opted-in non-RED Spot positions.
            // Pre-existing wallet holdings remain 100% untouched unless `profile.manage_existing_holdings`
            // or `meta.user_opted_in` is enabled!
            let live_positions = all_live_positions;
            let total_eq_subfils_once = ledger
                .compute_statement()
                .map(|st| st.reconciliation.actual_total_equity_subfils.max(1))
                .unwrap_or(1);
            let mut best_phase_b_decision: Option<CounterfactualDecision> = None;
            let mut best_phase_b_is_eligible = false;
            let mut phase_b_episodes_logged = 0usize;
            let mut managed_candidates: Vec<_> = live_positions
                .into_iter()
                .filter(|p| {
                    let sym_u = p.symbol.to_ascii_uppercase();
                    let val_usd = (p.value_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
                    let is_green = p.halal_status.eq_ignore_ascii_case("GREEN");
                    let existing_meta = ledger.get_position_meta(&sym_u).ok().flatten();
                    let allowed_to_manage =
                        should_manage_holding(profile.manage_existing_holdings, existing_meta.as_ref());
                    let sbta_opened = existing_meta
                        .as_ref()
                        .map(|m| m.sbta_managed_qty > 1e-10 || m.algo_family != "adopted_holding")
                        .unwrap_or(false);
                    p.qty_sats > 0
                        && val_usd >= 15.0
                        && !red_set.contains(&sym_u)
                        && !p.halal_status.eq_ignore_ascii_case("RED")
                        && allowed_to_manage
                        && (is_green || sbta_opened)
                })
                .collect();
            managed_candidates.sort_by(|a, b| {
                let ga = a.halal_status.eq_ignore_ascii_case("GREEN");
                let gb = b.halal_status.eq_ignore_ascii_case("GREEN");
                gb.cmp(&ga).then_with(|| b.value_subfils.cmp(&a.value_subfils))
            });

            for pos in managed_candidates {
                let sym = pos.symbol.to_ascii_uppercase();
                let cur_px = ticker_map
                    .get(&sym)
                    .map(|x| x.0)
                    .filter(|p| *p > 0.0)
                    .unwrap_or_else(|| (pos.market_price_subfils.max(0) as f64) / (usd_to_aed * 10_000.0));
                if cur_px <= 0.0 {
                    continue;
                }
                let qty = (pos.qty_sats as f64) / 100_000_000.0;
                if qty <= 0.0 {
                    continue;
                }

                let snap_opt = snap_lookup.get(&sym);
                let atr_bps = snap_opt.map(|s| s.atr_14_bps).unwrap_or(180);
                let default_sl = ((atr_bps as f64) * active_genome.risk.stop_loss_atr_mult)
                    .clamp(140.0, 500.0)
                    .round() as i64;
                let default_tp = ((atr_bps as f64) * active_genome.risk.trailing_tp_atr_mult)
                    .max((default_sl as f64) * 1.4)
                    .clamp(260.0, 1400.0)
                    .round() as i64;

                let mut meta = match ledger.get_position_meta(&sym).ok().flatten() {
                    Some(m) => m,
                    None => {
                        if !profile.manage_existing_holdings {
                            // P0-2 safety double-check: never adopt unmanaged pre-existing holdings.
                            continue;
                        }
                        // Only adopt pre-existing API holdings when user explicitly enabled `manage_existing_holdings`.
                        let adopted = PositionMetaRow {
                            symbol: sym.clone(),
                            anchor_px_usd: cur_px,
                            peak_px_usd: cur_px,
                            stop_loss_bps: default_sl,
                            take_profit_bps: default_tp,
                            scaled_half: false,
                            entry_btc_px: btc_px,
                            algo_family: "adopted_holding".to_string(),
                            news_regime: news_lookup
                                .get(&sym)
                                .map(|n| n.news_type.clone())
                                .unwrap_or_else(|| "neutral_range".to_string()),
                            next_move_if_up: "Trail stop above breakeven at halfway profit target."
                                .to_string(),
                            next_move_if_down: "Protect capital at volatility stop-loss.".to_string(),
                            opened_iso: now_iso.clone(),
                            updated_iso: now_iso.clone(),
                            sbta_managed_qty: 0.0,
                            user_opted_in: false,
                        };
                        let _ = ledger.upsert_position_meta(&adopted);
                        adopted
                    }
                };
                let sellable_qty =
                    capped_sellable_qty(qty, profile.manage_existing_holdings, Some(&meta));
                if sellable_qty <= 1e-10 {
                    continue;
                }

                if cur_px > meta.peak_px_usd {
                    meta.peak_px_usd = cur_px;
                }
                meta.updated_iso = now_iso.clone();

                let gross_bps = if meta.anchor_px_usd > 0.0 {
                    (((cur_px - meta.anchor_px_usd) / meta.anchor_px_usd) * 10_000.0).round() as i64
                } else {
                    0
                };
                let net_bps = gross_bps - SPOT_ROUNDTRIP_FEE_BPS;
                let btc_beta_bps = if meta.entry_btc_px > 0.0 && btc_px > 0.0 {
                    (((btc_px - meta.entry_btc_px) / meta.entry_btc_px) * 10_000.0).round() as i64
                } else {
                    0
                };

                // Profit trailing arm: move stop to +25 bps lock ONLY when deeply in profit
                if gross_bps >= (meta.take_profit_bps * 55) / 100 && meta.stop_loss_bps > -25 {
                    meta.stop_loss_bps = -25;
                }

                let news_sig_opt = news_lookup.get(&sym);
                // P1-4: Never allow LLM-only RSS `shariah_alert` classification to trigger automatic
                // market sells (`news_exit`); record an Important notification for user review instead.
                if let Some(n) = news_sig_opt {
                    if headline_mentions_symbol(&sym, &n.headline) && n.shariah_alert {
                        let alert_msg = format!(
                            "News headline on {sym} flagged for Shariah review: \"{}\". {} No automatic market sell was placed; please review in Shariah & News.",
                            n.headline.trim(),
                            n.reasoning.trim()
                        );
                        let news_dedup = format!("news_shariah_review:{sym}");
                        let _ = ledger.upsert_active_notification(
                            &news_dedup,
                            "news_shariah_review",
                            "warn",
                            &format!("Shariah news headline flagged on {sym}"),
                            &alert_msg,
                            false,
                        );
                    }
                }
                let news_exit = news_sig_opt
                    .map(|n| should_trigger_news_exit(&sym, n))
                    .unwrap_or(false);
                let evo_early_exit = evo_signal_map
                    .get(&sym)
                    .map(|&(_, exit_fires, _)| exit_fires)
                    .unwrap_or(false)
                    && gross_bps >= 40;

                let mut ai_force_exit_reason: Option<String> = None;
                let mut trim_plan: Option<(f64, i64, String)> = None;

                if !news_exit {
                    if let (Some(s), Some(c1h)) = (snap_opt, candles_1h_map.get(&sym)) {
                        let cur_alloc_bps = if pos.value_subfils > 0 {
                            ((pos.value_subfils as f64 / total_eq_subfils_once as f64) * 10_000.0)
                                .round() as i64
                        } else {
                            0
                        };
                        let real_bars_held = chrono::DateTime::parse_from_rfc3339(&meta.opened_iso)
                            .map(|dt| {
                                ((Utc::now() - dt.with_timezone(&Utc)).num_seconds().max(0) as f32)
                                    / 3600.0
                            })
                            .unwrap_or(4.0)
                            .clamp(0.0, 720.0);
                        let pos_ctx = PositionObsContext {
                            held_alloc_frac: (cur_alloc_bps as f32 / (active_max_coin_pct as f32 * 100.0).max(100.0)).clamp(0.0, 1.0),
                            unrealized_bps: gross_bps as f32,
                            bars_held: real_bars_held,
                            cooldown_active: false,
                        };
                        let ms_pos = MultiScaleBars {
                            bars_1s: candles_1s_map.get(&sym).map(Vec::as_slice).unwrap_or(&[]),
                            bars_1m: candles_1m_map.get(&sym).map(Vec::as_slice).unwrap_or(&[]),
                            bars_1d: &[],
                        };
                        if let Some((obs_pos, z_pos)) = brain.step_jepa_symbol_multiscale(
                            ledger,
                            &sym,
                            c1h,
                            &btc_candles_1h,
                            Some(&ms_pos),
                            news_sig_opt,
                            Some(&pos_ctx),
                        ) {
                            if let Some(jdec) = brain.plan_jepa_counterfactual(
                                &sym,
                                &obs_pos,
                                &z_pos,
                                true,
                                cur_alloc_bps,
                                (active_max_coin_pct * 100.0) as i64,
                                s.atr_14_bps,
                                &active_jepa_hyps,
                            ) {
                                let recent_bar_moved = c1h
                                    .iter()
                                    .rev()
                                    .take(4)
                                    .any(|b| b.close > 0.0 && (b.high - b.low) > b.close * 0.0003);
                                let eligible_for_efference = s.atr_14_bps >= 15 && recent_bar_moved;
                                let replace_phase_b = if best_phase_b_decision.is_none() {
                                    true
                                } else if eligible_for_efference && !best_phase_b_is_eligible {
                                    true
                                } else if eligible_for_efference == best_phase_b_is_eligible {
                                    jdec.bellman_edge_bps
                                        > best_phase_b_decision
                                            .as_ref()
                                            .map(|d| d.bellman_edge_bps)
                                            .unwrap_or(i64::MIN)
                                } else {
                                    false
                                };
                                if replace_phase_b {
                                    best_phase_b_decision = Some(jdec.clone());
                                    best_phase_b_is_eligible = eligible_for_efference;
                                }
                                let mut executed_planned_action = true;
                                match jdec.chosen_action {
                                    ActionPrimitive::ExitSpot => {
                                        if jepa_allows_protective_exit(
                                            &jdec,
                                            gross_bps,
                                            meta.stop_loss_bps,
                                        ) {
                                            ai_force_exit_reason = Some(format!(
                                                "Aras AI protective exit: {}",
                                                jdec.rationale
                                            ));
                                        } else {
                                            executed_planned_action = false;
                                        }
                                    }
                                    ActionPrimitive::Trim35 | ActionPrimitive::Trim50 => {
                                        let req_pct = if jdec.chosen_action == ActionPrimitive::Trim50 { 50 } else { 35 };
                                        match evaluate_trim_guardrail(
                                            gross_bps,
                                            meta.stop_loss_bps,
                                            s.trend_4h_bps,
                                            meta.scaled_half,
                                            req_pct,
                                        ) {
                                            TrimGuardDecision::AllowProfitLock {
                                                trim_pct,
                                                new_stop_loss_bps,
                                            } => {
                                                trim_plan = Some((
                                                    (trim_pct as f64) / 100.0,
                                                    new_stop_loss_bps,
                                                    format!(
                                                        "Aras AI Profit Trim {}%: {}",
                                                        trim_pct, jdec.rationale
                                                    ),
                                                ));
                                            }
                                            TrimGuardDecision::AllowDefensiveCut {
                                                trim_pct,
                                                preserved_stop_loss_bps,
                                            } => {
                                                trim_plan = Some((
                                                    (trim_pct as f64) / 100.0,
                                                    preserved_stop_loss_bps,
                                                    format!(
                                                        "Aras AI Defensive Trim {}%: {}",
                                                        trim_pct, jdec.rationale
                                                    ),
                                                ));
                                            }
                                            TrimGuardDecision::BlockNoiseTrim => {
                                                executed_planned_action = false;
                                            }
                                        }
                                    }
                                    ActionPrimitive::TrailTight => {
                                        meta.stop_loss_bps = clamp_trail_stop_bps(
                                            gross_bps,
                                            meta.stop_loss_bps,
                                            jdec.stop_loss_bps,
                                        );
                                    }
                                    _ => {}
                                }
                                let (eff_action_code, h_sec, eff_pred_ret, eff_pred_dd, eff_pred_sig) =
                                    if executed_planned_action {
                                        (
                                            jdec.chosen_action.code(),
                                            jdec.chosen_horizon_sec.max(1) as i64,
                                            jdec.pred_net_bps,
                                            jdec.pred_dd_bps,
                                            jdec.pred_sigma_bps,
                                        )
                                    } else if let Some(hb) = jdec
                                        .branches
                                        .iter()
                                        .find(|b| b.action == ActionPrimitive::Hold.code())
                                    {
                                        (
                                            ActionPrimitive::Hold.code(),
                                            hb.horizon_sec.max(1) as i64,
                                            hb.pred_net_bps,
                                            hb.pred_dd_bps,
                                            hb.pred_sigma_bps,
                                        )
                                    } else {
                                        (
                                            ActionPrimitive::Hold.code(),
                                            jdec.chosen_horizon_sec.clamp(60, 86_400) as i64,
                                            0,
                                            0,
                                            0,
                                        )
                                    };
                                let dedup_sec = h_sec.clamp(30, 3600);
                                if eligible_for_efference
                                    && phase_b_episodes_logged < 3
                                    && !ledger.has_recent_jepa_episode(
                                        &sym,
                                        eff_action_code,
                                        dedup_sec,
                                    )
                                {
                                    let h_hrs = ((h_sec + 1800) / 3600).max(0);
                                    let due_iso =
                                        (Utc::now() + ChronoDuration::seconds(h_sec)).to_rfc3339();
                                    let _ = ledger.insert_jepa_efference_episode(
                                        &NewJepaEfferenceEpisode {
                                            committed_iso: now_iso.clone(),
                                            due_iso,
                                            symbol: sym.clone(),
                                            horizon_sec: h_sec,
                                            horizon_hours: h_hrs,
                                            chosen_action: eff_action_code.to_string(),
                                            entry_px_usd: cur_px,
                                            btc_entry_px_usd: btc_px,
                                            obs_json: serde_json::to_string(&obs_pos.to_vec())
                                                .unwrap_or_else(|_| "[]".to_string()),
                                            regime_idx: jdec.regime.dominant_idx as i64,
                                            regime_label: jdec.regime.dominant_label.clone(),
                                            pred_ret_bps: eff_pred_ret,
                                            pred_dd_bps: eff_pred_dd,
                                            pred_sigma_bps: eff_pred_sig,
                                            branches_json: serde_json::to_string(&jdec.branches)
                                                .unwrap_or_else(|_| "[]".to_string()),
                                        },
                                    );
                                    phase_b_episodes_logged += 1;
                                }
                            }
                        }
                    }
                }

                let true_avg_basis_usd = if pos.avg_basis_subfils > 0 {
                    (pos.avg_basis_subfils as f64) / (usd_to_aed * 10_000.0)
                } else {
                    0.0
                };
                let true_basis_profitable =
                    true_avg_basis_usd <= 0.0 || cur_px >= true_avg_basis_usd * 1.003;

                // Deterministic profit scale-out at halfway target (ONLY when genuinely above true cost basis + fees!)
                if trim_plan.is_none()
                    && !meta.scaled_half
                    && true_basis_profitable
                    && gross_bps >= (meta.take_profit_bps * 55) / 100
                    && gross_bps >= 80
                {
                    trim_plan = Some((
                        0.5,
                        -25,
                        "Scaled out 50% at halfway target and locked breakeven stop (+25 bps)."
                            .to_string(),
                    ));
                }

                if let Some((trim_frac, next_sl_bps, trim_reason)) = trim_plan {
                    let sell_qty = (sellable_qty * trim_frac.clamp(0.2, 0.75)).min(sellable_qty);
                    if sell_qty * cur_px >= MIN_TRADE_USD {
                        let cid = generate_client_order_id();
                        match place_spot_order(
                            &ak,
                            &sk,
                            &sym,
                            "SELL",
                            None,
                            Some(sell_qty),
                            &cid,
                            is_testnet,
                        )
                        .await
                        {
                            Ok(rec) if rec.ok && rec.executed_qty > 0.0 => {
                                any_order_placed = true;
                                Self::bump_orders_executed(ledger);
                                let fill_px = if rec.avg_fill_price > 0.0 {
                                    rec.avg_fill_price
                                } else {
                                    cur_px
                                };
                                let _ = ledger.record_executed_spot_sell(
                                    &sym,
                                    rec.executed_qty,
                                    rec.net_quote_qty,
                                    rec.fee_quote_usd,
                                    fill_px,
                                    usd_to_aed,
                                    &format!("{} (Order #{})", trim_reason, rec.order_id),
                                );
                                meta.sbta_managed_qty =
                                    (meta.sbta_managed_qty - rec.executed_qty).max(0.0);
                                meta.scaled_half = true;
                                meta.stop_loss_bps = next_sl_bps;
                                let _ = ledger.upsert_position_meta(&meta);
                                let _ = ledger.set_symbol_cooldown(&sym, 2 * 3600, "Partial Spot trim");
                                let _ = ledger.record_decision(
                                    &sym,
                                    "SPOT_TRIM",
                                    &profile.account_environment,
                                    &format!("Spot Trim {} ({:.0}%)", sym, trim_frac * 100.0),
                                    &trim_reason,
                                    &format!(
                                        "Filled {:.6} {} at ${:.4} (net {:+} bps vs anchor).",
                                        rec.executed_qty, sym, fill_px, net_bps
                                    ),
                                    &format!(
                                        "Updated protective stop floor to {} bps; 2h re-entry cooldown active.",
                                        next_sl_bps
                                    ),
                                    "1x Spot only; zero leverage.",
                                    "HALAL_PASS",
                                    40,
                                );
                                continue;
                            }
                            Ok(_) => {
                                let _ = ledger.record_decision(
                                    &sym,
                                    "VETOED",
                                    &profile.account_environment,
                                    &format!("Spot Trim {} Returned Zero Fill", sym),
                                    &trim_reason,
                                    &format!("Exchange returned zero executed quantity for order {cid}."),
                                    "Position unchanged; balances will reconcile on next sync.",
                                    "No duplicate retry submitted.",
                                    "ORDER_ZERO_FILL",
                                    30,
                                );
                            }
                            Err(err) => {
                                if err.contains("unconfirmed") || err.contains("not re-sent") {
                                    any_order_placed = true;
                                }
                                let _ = ledger.record_decision(
                                    &sym,
                                    "VETOED",
                                    &profile.account_environment,
                                    &format!("Spot Trim {} Order Error", sym),
                                    &format!("Order {cid} failed or requires reconciliation: {err}"),
                                    "Did not blindly re-submit to prevent duplicate fills.",
                                    "Exchange balance sync will reconcile any confirmed fill.",
                                    "1x Spot only; zero leverage.",
                                    "ORDER_ERROR",
                                    30,
                                );
                            }
                        }
                    }
                }

                let _ = ledger.upsert_position_meta(&meta);

                let hit_stop = gross_bps <= -meta.stop_loss_bps;
                let hit_tp = true_basis_profitable && gross_bps >= meta.take_profit_bps;
                let safe_evo_early_exit = true_basis_profitable && evo_early_exit;
                if (hit_stop
                    || hit_tp
                    || news_exit
                    || safe_evo_early_exit
                    || ai_force_exit_reason.is_some())
                    && sellable_qty * cur_px >= MIN_TRADE_USD
                {
                    let exit_reason = if news_exit {
                        "Protective exit triggered by high-impact negative news shock."
                            .to_string()
                    } else if let Some(rsn) = ai_force_exit_reason {
                        rsn
                    } else if safe_evo_early_exit {
                        "Evolved exit rule locked in gains as momentum cooled.".to_string()
                    } else if hit_tp {
                        "Full take-profit target reached net of Binance Spot fees.".to_string()
                    } else {
                        "Hard Spot stop-loss respected to protect capital.".to_string()
                    };

                    let cid = generate_client_order_id();
                    match place_spot_order(
                        &ak,
                        &sk,
                        &sym,
                        "SELL",
                        None,
                        Some(sellable_qty),
                        &cid,
                        is_testnet,
                    )
                    .await
                    {
                        Ok(rec) if rec.ok && rec.executed_qty > 0.0 => {
                            any_order_placed = true;
                            Self::bump_orders_executed(ledger);
                            exited_this_cycle.insert(sym.clone());
                            let fill_px = if rec.avg_fill_price > 0.0 {
                                rec.avg_fill_price
                            } else {
                                cur_px
                            };
                            let realized_gross_bps = if meta.anchor_px_usd > 0.0 {
                                (((fill_px - meta.anchor_px_usd) / meta.anchor_px_usd) * 10_000.0)
                                    .round() as i64
                            } else {
                                gross_bps
                            };
                            let realized_net_bps = realized_gross_bps - SPOT_ROUNDTRIP_FEE_BPS;
                            let _ = ledger.record_executed_spot_sell(
                                &sym,
                                rec.executed_qty,
                                rec.net_quote_qty,
                                rec.fee_quote_usd,
                                fill_px,
                                usd_to_aed,
                                &format!("{} (Order #{})", exit_reason, rec.order_id),
                            );
                            let remaining_managed =
                                (meta.sbta_managed_qty - rec.executed_qty).max(0.0);
                            if remaining_managed <= 1e-10 {
                                let _ = ledger.delete_position_meta(&sym);
                            } else {
                                meta.sbta_managed_qty = remaining_managed;
                                let _ = ledger.upsert_position_meta(&meta);
                            }
                            let cooldown_secs = if news_exit {
                                6 * 3600
                            } else {
                                (active_genome.risk.cooldown_bars.max(3) as i64) * 3600
                            };
                            let _ = ledger.set_symbol_cooldown(&sym, cooldown_secs, &exit_reason);

                            let (alpha_bps, verdict) =
                                compute_skill_alpha_bps(realized_net_bps, btc_beta_bps);
                            let lesson = match verdict {
                                "GENUINE_EDGE" => format!(
                                    "{} beat BTC by {:+}bps under {}; preserve entry confirmation.",
                                    sym, alpha_bps, meta.news_regime
                                ),
                                "STRATEGY_FLAW" => format!(
                                    "{} lagged BTC by {}bps under {}; tighten volatility and news gate.",
                                    sym, alpha_bps, meta.news_regime
                                ),
                                _ => format!(
                                    "{} move ({:+}bps) tracked BTC ({:+}bps); avoid overfitting to broad market beta.",
                                    sym, realized_net_bps, btc_beta_bps
                                ),
                            };
                            let _ = ledger.insert_trade_experience(
                                &sym,
                                &meta.news_regime,
                                &meta.algo_family,
                                realized_net_bps,
                                btc_beta_bps,
                                alpha_bps,
                                verdict,
                                &lesson,
                            );
                            let _ = ledger.record_decision(
                                &sym,
                                "SPOT_SELL",
                                &profile.account_environment,
                                &format!("Spot Sell {}", sym),
                                &exit_reason,
                                &format!(
                                    "Filled {:.6} {} at ${:.4} (net {:+} bps, alpha {:+} bps vs BTC).",
                                    rec.executed_qty, sym, fill_px, realized_net_bps, alpha_bps
                                ),
                                &format!(
                                    "Enforced {}h symbol cooldown so Aras AI never wash-rebuys immediately.",
                                    cooldown_secs / 3600
                                ),
                                &format!("Post-trade verdict: {}.", verdict.replace('_', " ")),
                                "HALAL_PASS",
                                45,
                            );
                        }
                        Ok(_) => {
                            let _ = ledger.record_decision(
                                &sym,
                                "VETOED",
                                &profile.account_environment,
                                &format!("Spot Exit {} Returned Zero Fill", sym),
                                &exit_reason,
                                &format!("Exchange returned zero executed quantity for order {cid}."),
                                "Position retained; balances will reconcile on next sync.",
                                "No duplicate retry submitted.",
                                "ORDER_ZERO_FILL",
                                30,
                            );
                        }
                        Err(err) => {
                            if err.contains("unconfirmed") || err.contains("not re-sent") {
                                any_order_placed = true;
                            }
                            let _ = ledger.record_decision(
                                &sym,
                                "VETOED",
                                &profile.account_environment,
                                &format!("Spot Exit {} Order Error", sym),
                                &format!("Order {cid} failed or requires reconciliation: {err}"),
                                "Did not blindly re-submit to prevent duplicate fills.",
                                "Exchange balance sync will reconcile any confirmed fill.",
                                "1x Spot only; zero leverage.",
                                "ORDER_ERROR",
                                30,
                            );
                        }
                    }
                }
            }

            // Phase C: Evaluate fresh 1x Halal GREEN Spot entries directly from connected API cash
            let (acct_snap_now, held_usd_map) =
                read_synced_account_snapshot(ledger, true, usd_to_aed);
            let total_eq_usd = acct_snap_now.total_usd.max(1.0);
            let mut free_cash_usd = acct_snap_now.free_cash_usd.max(0.0);

            // P0-5: Measure daily loss strictly from Pure Spot Trading P&L delta
            // (excluding external deposits, withdrawals, and card spend).
            let current_trading_pnl_usd = ledger
                .compute_statement()
                .map(|st| (st.reconciliation.trading_pnl_subfils as f64) / (usd_to_aed * 10_000.0))
                .unwrap_or(0.0);
            let today_utc = Utc::now().format("%Y-%m-%d").to_string();
            let stored_day = ledger.get_meta("engine_day_utc", "");
            let (day_start_usd, day_start_trading_pnl_usd) = if stored_day != today_utc {
                let _ = ledger.set_meta("engine_day_utc", &today_utc);
                let _ = ledger.set_meta("engine_day_start_usd", &format!("{total_eq_usd:.4}"));
                let _ = ledger.set_meta(
                    "engine_day_start_trading_pnl_usd",
                    &format!("{current_trading_pnl_usd:.4}"),
                );
                (total_eq_usd, current_trading_pnl_usd)
            } else {
                let start_eq = ledger
                    .get_meta("engine_day_start_usd", "")
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(total_eq_usd);
                let start_pnl = ledger
                    .get_meta("engine_day_start_trading_pnl_usd", "")
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .unwrap_or_else(|| {
                        let _ = ledger.set_meta(
                            "engine_day_start_trading_pnl_usd",
                            &format!("{current_trading_pnl_usd:.4}"),
                        );
                        current_trading_pnl_usd
                    });
                (start_eq, start_pnl)
            };
            let day_loss_pct = compute_flow_free_daily_loss_pct(
                day_start_trading_pnl_usd,
                current_trading_pnl_usd,
                day_start_usd,
            );
            let daily_stop_hit = day_loss_pct >= active_daily_loss_stop_pct;
            let perf_now = ledger.compute_performance().ok();
            let dd_pause_hit = perf_now
                .as_ref()
                .map(|p| p.active_drawdown_pct >= active_drawdown_pause_pct)
                .unwrap_or(false);
            let _ = ledger.set_meta("engine_daily_stop_hit", if daily_stop_hit { "1" } else { "0" });
            let _ = ledger.set_meta("engine_dd_pause_hit", if dd_pause_hit { "1" } else { "0" });

            if daily_stop_hit {
                cycle_blocks.insert(
                    "_GLOBAL".to_string(),
                    format!(
                        "Daily loss stop active ({day_loss_pct:.2}% >= {active_daily_loss_stop_pct:.1}%)"
                    ),
                );
            } else if dd_pause_hit {
                let active_dd = perf_now.as_ref().map(|p| p.active_drawdown_pct).unwrap_or(0.0);
                cycle_blocks.insert(
                    "_GLOBAL".to_string(),
                    format!(
                        "Active drawdown pause triggered ({active_dd:.2}% >= {active_drawdown_pause_pct:.1}%)"
                    ),
                );
            }

            if let Some(ref bdec) = best_phase_b_decision {
                if let Ok(js) = serde_json::to_string(bdec) {
                    let _ = ledger.set_meta("jepa_latest_decision_json", &js);
                }
            }

            if !daily_stop_hit && !dd_pause_hit {
                let pinned_set: HashSet<String> = pinned_list.iter().cloned().collect();
                let green_set: HashSet<String> = green_coins.iter().cloned().collect();
                quants.sort_by(|a, b| {
                    let pa = pinned_set.contains(&a.0.symbol);
                    let pb = pinned_set.contains(&b.0.symbol);
                    pb.cmp(&pa)
                        .then_with(|| b.0.net_edge_bps.cmp(&a.0.net_edge_bps))
                });

                let mut new_entries_placed = 0usize;
                let mut wait_episodes_logged = 0usize;
                let mut best_cycle_jepa_decision: Option<CounterfactualDecision> =
                    best_phase_b_decision;

                for (snap, news_sig) in &quants {
                    if new_entries_placed >= MAX_NEW_ENTRIES_PER_CYCLE {
                        break;
                    }
                    let sym = &snap.symbol;
                    if red_set.contains(sym) {
                        cycle_blocks.insert(sym.clone(), "Shariah RED veto (non-compliant)".to_string());
                        continue;
                    }
                    if excluded_set.contains(sym) {
                        cycle_blocks.insert(sym.clone(), "User-excluded coin".to_string());
                        continue;
                    }
                    if !green_set.contains(sym) {
                        cycle_blocks.insert(sym.clone(), "Not in verified GREEN Shariah universe".to_string());
                        continue;
                    }
                    if exited_this_cycle.contains(sym) {
                        cycle_blocks.insert(sym.clone(), "Exited earlier in this cycle".to_string());
                        continue;
                    }
                    if ledger.is_symbol_on_cooldown(sym, Utc::now()) {
                        cycle_blocks.insert(sym.clone(), "Active post-exit cooldown".to_string());
                        continue;
                    }
                    // Skip symbols already held in the API account
                    if held_usd_map.get(sym).copied().unwrap_or(0.0) >= 15.0 {
                        cycle_blocks.insert(sym.clone(), "Already held in Spot portfolio".to_string());
                        continue;
                    }
                    // Layer 1 immutable Shariah Pre-Trade Veto
                    let veto = evaluate_pre_trade_veto(
                        &PreTradeVetoRequest {
                            symbol: sym.clone(),
                            side: "BUY".to_string(),
                            leverage: 1.0,
                            is_short: false,
                            uses_riba: false,
                            price_drop_24h_pct: snap.change_24h_pct,
                        },
                        &red_set,
                    );
                    if !veto.allowed {
                        cycle_blocks.insert(sym.clone(), format!("Pre-trade veto: {}", veto.reason));
                        continue;
                    }

                    let cmm_sig = cmm_lookup.get(sym);
                    let news_blocked = entry_blocked_by_news(news_sig);
                    let cmm_risk_blocked = cmm_sig
                        .map(|cs| cs.trained && cs.risk_off_score >= 0.52 && cs.conviction <= -0.12)
                        .unwrap_or(false);
                    let entry_blocked_external = news_blocked || cmm_risk_blocked;

                    // Pure-Rust Aras JEPA-Core 2-step counterfactual branching & Fractional Kelly (0 LLM calls!)
                    // Always step perception & counterfactual planning on moving GREEN pairs even when
                    // news/CMM blocks buying so STM/LTM and WAIT_CASH calibration never go blind.
                    let jepa_eval = candles_1h_map.get(sym).and_then(|c1h| {
                        let ms_c = MultiScaleBars {
                            bars_1s: candles_1s_map.get(sym).map(Vec::as_slice).unwrap_or(&[]),
                            bars_1m: candles_1m_map.get(sym).map(Vec::as_slice).unwrap_or(&[]),
                            bars_1d: &[],
                        };
                        let (obs_e, z_e) = brain.step_jepa_symbol_multiscale(
                            ledger,
                            sym,
                            c1h,
                            &btc_candles_1h,
                            Some(&ms_c),
                            Some(news_sig),
                            None,
                        )?;
                        let dec = brain.plan_jepa_counterfactual(
                            sym,
                            &obs_e,
                            &z_e,
                            false,
                            0,
                            (active_max_coin_pct * 100.0) as i64,
                            snap.atr_14_bps,
                            &active_jepa_hyps,
                        )?;
                        Some((obs_e, dec))
                    });

                    if let Some((ref obs_e, ref jdec)) = jepa_eval {
                        brain.record_jepa_symbol_decision(jdec);
                        let should_replace = best_cycle_jepa_decision
                            .as_ref()
                            .map(|prev| {
                                !best_phase_b_is_eligible
                                    || jdec.bellman_edge_bps > prev.bellman_edge_bps
                            })
                            .unwrap_or(true);
                        if should_replace && snap.atr_14_bps >= 15 {
                            best_cycle_jepa_decision = Some(jdec.clone());
                            best_phase_b_is_eligible = true;
                        }
                        // Record rate-limited counterfactual WAIT_CASH episodes so skipped opportunities are audited too
                        let log_as_wait = jdec.chosen_action == ActionPrimitive::WaitCash
                            || entry_blocked_external;
                        let h_sec = if jdec.chosen_action == ActionPrimitive::WaitCash {
                            jdec.chosen_horizon_sec.max(1) as i64
                        } else {
                            3_600
                        };
                        let (w_pred_ret, w_pred_dd, w_pred_sig) =
                            if jdec.chosen_action == ActionPrimitive::WaitCash {
                                (jdec.pred_net_bps, jdec.pred_dd_bps, jdec.pred_sigma_bps)
                            } else {
                                (0, 0, 0)
                            };
                        let dedup_sec = h_sec.clamp(30, 3600);
                        if log_as_wait
                            && snap.atr_14_bps >= 15
                            && wait_episodes_logged < 3
                            && !ledger.has_recent_jepa_episode(sym, "WAIT_CASH", dedup_sec)
                        {
                            let h_hrs = ((h_sec + 1800) / 3600).max(0);
                            let due_iso = (Utc::now() + ChronoDuration::seconds(h_sec)).to_rfc3339();
                            let _ = ledger.insert_jepa_efference_episode(&NewJepaEfferenceEpisode {
                                committed_iso: now_iso.clone(),
                                due_iso,
                                symbol: sym.clone(),
                                horizon_sec: h_sec,
                                horizon_hours: h_hrs,
                                chosen_action: "WAIT_CASH".to_string(),
                                entry_px_usd: snap.price,
                                btc_entry_px_usd: btc_px,
                                obs_json: serde_json::to_string(&obs_e.to_vec()).unwrap_or_else(|_| "[]".to_string()),
                                regime_idx: jdec.regime.dominant_idx as i64,
                                regime_label: jdec.regime.dominant_label.clone(),
                                pred_ret_bps: w_pred_ret,
                                pred_dd_bps: w_pred_dd,
                                pred_sigma_bps: w_pred_sig,
                                branches_json: serde_json::to_string(&jdec.branches).unwrap_or_else(|_| "[]".to_string()),
                            });
                            wait_episodes_logged += 1;
                        }
                    }

                    if entry_blocked_external {
                        let reason = if news_blocked {
                            format!(
                                "Bearish news shock gate (intensity {}/10)",
                                news_sig.intensity
                            )
                        } else {
                            let ro = cmm_sig.map(|c| c.risk_off_score * 100.0).unwrap_or(0.0);
                            format!("Market Memory defensive risk-off ({ro:.0}%)")
                        };
                        cycle_blocks.insert(sym.clone(), reason);
                        continue;
                    }

                    let (evo_entry_fires, _, evo_size_frac) = evo_signal_map
                        .get(sym)
                        .copied()
                        .unwrap_or((false, false, 0.5));
                    let cmm_bull_confirm = cmm_sig
                        .map(|cs| {
                            cs.trained
                                && cs.bull_edge_prob >= 0.50
                                && cs.conviction >= 0.12
                                && cs.risk_off_score < 0.28
                                && snap.net_edge_bps >= 24
                        })
                        .unwrap_or(false);
                    let jepa_buy_fires = jepa_eval
                        .as_ref()
                        .map(|(_, d)| {
                            matches!(
                                d.chosen_action,
                                ActionPrimitive::BuySmall | ActionPrimitive::BuyFull
                            ) && d.target_alloc_bps >= 200
                        })
                        .unwrap_or(false);
                    let jepa_blocked = jepa_eval
                        .as_ref()
                        .map(|(_, d)| jepa_vetoes_fallback_entry(d, snap.trend_4h_bps))
                        .unwrap_or(false);

                    if !jepa_buy_fires && ((!evo_entry_fires && !cmm_bull_confirm) || jepa_blocked) {
                        let reason = if let Some((_, ref jd)) = jepa_eval {
                            if jd.blocked_by_no_trade_zone {
                                format!(
                                    "JEPA Bellman fee hurdle (edge {:+} bps over {}, staying WAIT_CASH)",
                                    jd.bellman_edge_bps, jd.chosen_horizon_label
                                )
                            } else {
                                format!(
                                    "JEPA chose {} ({}, pred {:+} bps, {} regime)",
                                    jd.chosen_action.label(),
                                    jd.chosen_horizon_label,
                                    jd.pred_net_bps,
                                    jd.regime.dominant_label
                                )
                            }
                        } else {
                            "No validated entry signal fired".to_string()
                        };
                        cycle_blocks.insert(sym.clone(), reason);
                        continue;
                    }

                    let evo_sl_bps =
                        ((snap.atr_14_bps as f64) * active_genome.risk.stop_loss_atr_mult)
                            .clamp(120.0, 550.0)
                            .round() as i64;
                    let evo_tp_bps =
                        ((snap.atr_14_bps as f64) * active_genome.risk.trailing_tp_atr_mult)
                            .max((evo_sl_bps as f64) * 1.4)
                            .clamp(240.0, 1600.0)
                            .round() as i64;
                    let evo_alloc_bps = ((active_genome.risk.max_alloc_bps as f64) * evo_size_frac)
                        .round() as i64;

                    let jepa_gen_now = brain.jepa_weights_meta(ledger).0;
                    let has_evo_promotions = archive.total_promotions > 0;
                    let evo_rule_label = if has_evo_promotions {
                        format!("Verified Gen {} {} rule", active_genome.generation, sym)
                    } else {
                        format!("Baseline Spot Rule (Unpromoted) on {}", sym)
                    };
                    let evo_fam_label = if has_evo_promotions {
                        format!("evolved_gen_{}", active_genome.generation)
                    } else {
                        "baseline_spot_rule_unpromoted".to_string()
                    };
                    let (
                        should_buy,
                        alloc_bps,
                        reserve_floor_pct,
                        sl_bps,
                        tp_bps,
                        up_plan,
                        down_plan,
                        rationale,
                        entry_algo_family,
                    ) = if let Some((_, ref jdec)) = jepa_eval {
                        if jepa_buy_fires {
                            let sl_cap = if jdec.chosen_horizon_sec <= 14_400 {
                                600
                            } else if jdec.chosen_horizon_sec <= 86_400 {
                                780
                            } else {
                                950
                            };
                            let sl = jdec.stop_loss_bps.clamp(120, sl_cap);
                            let tp = jdec.take_profit_bps.max(sl + 120).clamp(240, 2400);
                            let alloc = jdec
                                .target_alloc_bps
                                .clamp(250, (active_max_coin_pct * 100.0) as i64);
                            (
                                true,
                                alloc,
                                active_reserve_floor_pct,
                                sl,
                                tp,
                                "Scale out 50% at halfway target and trail stop above breakeven."
                                    .to_string(),
                                "Exit cleanly at adaptive volatility stop-loss.".to_string(),
                                jdec.rationale.clone(),
                                format!("aras_jepa_gen_{jepa_gen_now}"),
                            )
                        } else {
                            let fam = if evo_entry_fires {
                                evo_fam_label.clone()
                            } else {
                                "aras_cmm_v1".to_string()
                            };
                            (
                                evo_entry_fires || cmm_bull_confirm,
                                evo_alloc_bps.clamp(350, (active_max_coin_pct * 100.0) as i64),
                                active_reserve_floor_pct,
                                evo_sl_bps,
                                evo_tp_bps,
                                "Scale out 50% at halfway target and trail stop above breakeven."
                                    .to_string(),
                                "Exit cleanly at adaptive volatility stop-loss.".to_string(),
                                if evo_entry_fires {
                                    format!(
                                        "{} triggered under {} regime.",
                                        evo_rule_label, jdec.regime.dominant_label
                                    )
                                } else {
                                    format!(
                                        "Market Memory bullish edge confirmation on {} under {} regime.",
                                        sym, jdec.regime.dominant_label
                                    )
                                },
                                fam,
                            )
                        }
                    } else {
                        let fam = if evo_entry_fires {
                            evo_fam_label
                        } else {
                            "aras_cmm_v1".to_string()
                        };
                        (
                            evo_entry_fires || cmm_bull_confirm,
                            evo_alloc_bps.clamp(350, (active_max_coin_pct * 100.0) as i64),
                            active_reserve_floor_pct,
                            evo_sl_bps,
                            evo_tp_bps,
                            "Scale out 50% at halfway target and trail stop above breakeven."
                                .to_string(),
                            "Exit cleanly at adaptive volatility stop-loss.".to_string(),
                            if evo_entry_fires {
                                format!(
                                    "{} triggered on live Spot candles ({} regime).",
                                    evo_rule_label,
                                    live_regime.display_label()
                                )
                            } else {
                                format!(
                                    "Market Memory bullish edge confirmation on {} ({} regime).",
                                    sym,
                                    live_regime.display_label()
                                )
                            },
                            fam,
                        )
                    };

                    if !should_buy {
                        continue;
                    }

                    // Size directly against real API free cash & total equity respecting cash reserve
                    let reserve_min_usd = total_eq_usd * (reserve_floor_pct.clamp(0.0, 90.0) / 100.0);
                    let spendable = (free_cash_usd - reserve_min_usd).max(0.0);
                    let cap_pct = ((alloc_bps as f64) / 100.0)
                        .clamp(3.0, active_max_coin_pct.clamp(3.0, 50.0));
                    let desired = if is_autonomous {
                        ((total_eq_usd * (cap_pct / 100.0)) * 100.0).round() / 100.0
                    } else {
                        compute_risk_capped_spot_size(
                            total_eq_usd,
                            1.0,
                            (sl_bps as f64) / 100.0,
                            cap_pct,
                        )
                        .final_spot_size
                    };
                    let notional = desired.min(spendable);
                    if notional < MIN_TRADE_USD {
                        cycle_blocks.insert(
                            sym.clone(),
                            format!(
                                "Cash reserve floor protection ({reserve_floor_pct:.1}% floor leaves ${spendable:.2} spendable < ${MIN_TRADE_USD:.0})"
                            ),
                        );
                        continue;
                    }

                    let cid = generate_client_order_id();
                    match place_spot_order(
                        &ak,
                        &sk,
                        sym,
                        "BUY",
                        Some(notional),
                        None,
                        &cid,
                        is_testnet,
                    )
                    .await
                    {
                        Ok(rec) if rec.ok && rec.net_base_qty > 0.0 => {
                            any_order_placed = true;
                            new_entries_placed += 1;
                            Self::bump_orders_executed(ledger);
                            free_cash_usd = (free_cash_usd - rec.net_quote_qty).max(0.0);
                            let fill_px = if rec.avg_fill_price > 0.0 {
                                rec.avg_fill_price
                            } else {
                                snap.price
                            };
                            let prev_meta = ledger.get_position_meta(sym).ok().flatten();
                            let prev_managed = prev_meta
                                .as_ref()
                                .map(|m| m.sbta_managed_qty.max(0.0))
                                .unwrap_or(0.0);
                            let prev_opted_in = prev_meta
                                .as_ref()
                                .map(|m| m.user_opted_in)
                                .unwrap_or(false);
                            let _ = ledger.record_executed_spot_buy(
                                sym,
                                rec.net_base_qty,
                                rec.net_quote_qty,
                                rec.fee_quote_usd,
                                fill_px,
                                usd_to_aed,
                                sl_bps,
                                tp_bps,
                                &format!("{} (Order #{})", rationale, rec.order_id),
                            );
                            let _ = ledger.upsert_position_meta(&PositionMetaRow {
                                symbol: sym.clone(),
                                anchor_px_usd: fill_px,
                                peak_px_usd: fill_px,
                                stop_loss_bps: sl_bps,
                                take_profit_bps: tp_bps,
                                scaled_half: false,
                                entry_btc_px: btc_px,
                                algo_family: entry_algo_family,
                                news_regime: news_sig.news_type.clone(),
                                next_move_if_up: up_plan,
                                next_move_if_down: down_plan,
                                opened_iso: now_iso.clone(),
                                updated_iso: now_iso.clone(),
                                sbta_managed_qty: prev_managed + rec.net_base_qty,
                                user_opted_in: prev_opted_in,
                            });
                            let _ = ledger.record_decision(
                                sym,
                                "SPOT_BUY",
                                &profile.account_environment,
                                &format!("Spot Buy {}", sym),
                                &rationale,
                                &format!(
                                    "Filled {:.6} {} at ${:.4} (${:.2} notional, RSI {:.1}, 4h trend {:+} bps).",
                                    rec.net_base_qty,
                                    sym,
                                    fill_px,
                                    rec.net_quote_qty,
                                    snap.rsi_14,
                                    snap.trend_4h_bps
                                ),
                                &format!(
                                    "Adaptive stop {} bps, target {} bps, reserve floor {:.1}%.",
                                    sl_bps, tp_bps, reserve_floor_pct
                                ),
                                "1x Halal Spot verified via live Shariah screening (SC Malaysia SAC & SharifBot + curated baseline).",
                                "HALAL_PASS",
                                45,
                            );
                            if let Some((ref obs_e, ref jdec)) = jepa_eval {
                                let h_sec = jdec.chosen_horizon_sec.max(1) as i64;
                                let h_hrs = ((h_sec + 1800) / 3600).max(0);
                                let due_iso = (Utc::now() + ChronoDuration::seconds(h_sec)).to_rfc3339();
                                let _ = ledger.insert_jepa_efference_episode(&NewJepaEfferenceEpisode {
                                    committed_iso: now_iso.clone(),
                                    due_iso,
                                    symbol: sym.clone(),
                                    horizon_sec: h_sec,
                                    horizon_hours: h_hrs,
                                    chosen_action: jdec.chosen_action.code().to_string(),
                                    entry_px_usd: fill_px,
                                    btc_entry_px_usd: btc_px,
                                    obs_json: serde_json::to_string(&obs_e.to_vec()).unwrap_or_else(|_| "[]".to_string()),
                                    regime_idx: jdec.regime.dominant_idx as i64,
                                    regime_label: jdec.regime.dominant_label.clone(),
                                    pred_ret_bps: jdec.pred_net_bps,
                                    pred_dd_bps: jdec.pred_dd_bps,
                                    pred_sigma_bps: jdec.pred_sigma_bps,
                                    branches_json: serde_json::to_string(&jdec.branches).unwrap_or_else(|_| "[]".to_string()),
                                });
                            }
                        }
                        Ok(_) => {
                            let _ = ledger.record_decision(
                                sym,
                                "VETOED",
                                &profile.account_environment,
                                &format!("Spot Buy {} Returned Zero Fill", sym),
                                &rationale,
                                &format!("Exchange returned zero base quantity for order {cid}."),
                                "No duplicate buy submitted; balances will reconcile on next sync.",
                                "1x Spot only; zero leverage.",
                                "ORDER_ZERO_FILL",
                                30,
                            );
                        }
                        Err(err) => {
                            if err.contains("unconfirmed") || err.contains("not re-sent") {
                                any_order_placed = true;
                            }
                            let _ = ledger.record_decision(
                                sym,
                                "VETOED",
                                &profile.account_environment,
                                &format!("Spot Buy {} Order Error", sym),
                                &format!("Order {cid} failed or requires reconciliation: {err}"),
                                "Did not blindly re-submit to prevent duplicate fills.",
                                "Exchange balance sync will reconcile any confirmed fill.",
                                "1x Spot only; zero leverage.",
                                "ORDER_ERROR",
                                30,
                            );
                        }
                    }
                }
                if let Some(ref bdec) = best_cycle_jepa_decision {
                    if let Ok(js) = serde_json::to_string(bdec) {
                        let _ = ledger.set_meta("jepa_latest_decision_json", &js);
                    }
                }
            }

            // Phase D: Re-sync live API balances right after order execution to guarantee 0.0000 match
            if any_order_placed {
                let _ = Self::sync_account_now_with_origin(
                    ledger,
                    &ak,
                    &sk,
                    is_testnet,
                    usd_to_aed,
                    SyncOrigin::PostInternalExecution {
                        reason: "spot_engine_cycle",
                    },
                )
                .await;
            }
        } else {
            cycle_blocks.insert(
                "_GLOBAL".to_string(),
                if profile.bot_paused {
                    "Execution is paused by user".to_string()
                } else if is_advisory {
                    "Monitoring Only (Advisory) mode active".to_string()
                } else {
                    "Awaiting trade-capable Spot API key".to_string()
                },
            );
            // Even when paused or advisory, still evaluate top Halal pairs with JEPA for live telemetry
            // and rate-limited counterfactual episode tracking (zero exchange orders placed!)
            let mut logged_paused_ep = false;
            for (snap, news_sig) in quants.iter().take(6) {
                if let Some(c1h) = candles_1h_map.get(&snap.symbol) {
                    let ms_p = MultiScaleBars {
                        bars_1s: candles_1s_map.get(&snap.symbol).map(Vec::as_slice).unwrap_or(&[]),
                        bars_1m: candles_1m_map.get(&snap.symbol).map(Vec::as_slice).unwrap_or(&[]),
                        bars_1d: &[],
                    };
                    if let Some((obs_e, z_e)) = brain.step_jepa_symbol_multiscale(
                        ledger,
                        &snap.symbol,
                        c1h,
                        &btc_candles_1h,
                        Some(&ms_p),
                        Some(news_sig),
                        None,
                    ) {
                        if let Some(jdec) = brain.plan_jepa_counterfactual(
                            &snap.symbol,
                            &obs_e,
                            &z_e,
                            false,
                            0,
                            (active_max_coin_pct * 100.0) as i64,
                            snap.atr_14_bps,
                            &active_jepa_hyps,
                        ) {
                            brain.record_jepa_symbol_decision(&jdec);
                            if jdec.blocked_by_no_trade_zone {
                                cycle_blocks.insert(
                                    snap.symbol.clone(),
                                    format!(
                                        "JEPA Bellman fee hurdle (edge {:+} bps over {})",
                                        jdec.bellman_edge_bps, jdec.chosen_horizon_label
                                    ),
                                );
                            }
                            if !logged_paused_ep {
                                if let Ok(js) = serde_json::to_string(&jdec) {
                                    let _ = ledger.set_meta("jepa_latest_decision_json", &js);
                                }
                                let h_sec = jdec.chosen_horizon_sec.max(1) as i64;
                                let dedup_sec = h_sec.clamp(30, 3600);
                                if !ledger.has_recent_jepa_episode(&snap.symbol, jdec.chosen_action.code(), dedup_sec) {
                                    let h_hrs = ((h_sec + 1800) / 3600).max(0);
                                    let due_iso = (Utc::now() + ChronoDuration::seconds(h_sec)).to_rfc3339();
                                    let _ = ledger.insert_jepa_efference_episode(&NewJepaEfferenceEpisode {
                                        committed_iso: now_iso.clone(),
                                        due_iso,
                                        symbol: snap.symbol.clone(),
                                        horizon_sec: h_sec,
                                        horizon_hours: h_hrs,
                                        chosen_action: jdec.chosen_action.code().to_string(),
                                        entry_px_usd: snap.price,
                                        btc_entry_px_usd: btc_px,
                                        obs_json: serde_json::to_string(&obs_e.to_vec()).unwrap_or_else(|_| "[]".to_string()),
                                        regime_idx: jdec.regime.dominant_idx as i64,
                                        regime_label: jdec.regime.dominant_label.clone(),
                                        pred_ret_bps: jdec.pred_net_bps,
                                        pred_dd_bps: jdec.pred_dd_bps,
                                        pred_sigma_bps: jdec.pred_sigma_bps,
                                        branches_json: serde_json::to_string(&jdec.branches).unwrap_or_else(|_| "[]".to_string()),
                                    });
                                }
                                logged_paused_ep = true;
                            }
                        }
                    }
                }
            }
        }
        brain.replace_cycle_block_reasons(cycle_blocks);

        // Periodic 720-bar strategy evolution (first run when empty, or every 12 cycles)
        if (cycles == 1 && archive.niches.is_empty()) || cycles % 12 == 0 {
            let _ = Self::run_evolution_pass(ledger, vault, brain).await;
        }

        brain.refresh_live_context(ledger, vault, "spot_engine_cycle");
        Self::status(ledger, vault, usd_to_aed)
    }

    #[allow(clippy::too_many_arguments)]
    async fn unwind_red_holdings_inner(
        ledger: &LedgerDb,
        ak: &str,
        sk: &str,
        is_testnet: bool,
        red_set: &HashSet<String>,
        target_symbol: Option<&str>,
        usd_to_aed: f64,
        env_label: &str,
        max_orders: usize,
        exited_this_cycle: &mut HashSet<String>,
    ) -> UnwindBatchReport {
        let mut report = UnwindBatchReport::default();
        let positions = ledger.list_positions().unwrap_or_default();
        let now = Utc::now();

        for pos in positions {
            if report.unwound.len() >= max_orders {
                break;
            }
            let sym = pos.symbol.to_ascii_uppercase();
            if let Some(target) = target_symbol {
                if sym != target {
                    continue;
                }
            }
            let is_red = red_set.contains(&sym) || pos.halal_status.eq_ignore_ascii_case("RED");
            if !is_red || pos.qty_sats <= 0 {
                continue;
            }
            let val_usd = (pos.value_subfils.max(0) as f64) / (usd_to_aed * 10_000.0);
            if val_usd < MIN_UNWIND_USD {
                report.dust_ignored.push(UnwindDustItem {
                    symbol: sym,
                    value_usd: (val_usd * 100.0).round() / 100.0,
                    reason: format!(
                        "Below ${MIN_UNWIND_USD:.2} Binance Spot minimum; automatically quarantined and excluded."
                    ),
                });
                continue;
            }
            if target_symbol.is_none() && ledger.is_symbol_on_cooldown(&sym, now) {
                report.quarantined.push(UnwindDustItem {
                    symbol: sym,
                    value_usd: (val_usd * 100.0).round() / 100.0,
                    reason: "Exchange market halted or non-tradable; quarantined for 24h and blocked from new buys.".to_string(),
                });
                continue;
            }
            let qty = (pos.qty_sats as f64) / 100_000_000.0;
            let cid = generate_client_order_id();
            match place_spot_order(ak, sk, &sym, "SELL", None, Some(qty), &cid, is_testnet).await {
                Ok(rec) if rec.ok && rec.executed_qty > 0.0 => {
                    Self::bump_orders_executed(ledger);
                    let cur_red = ledger
                        .get_meta("engine_red_unwound_count", "0")
                        .parse::<i64>()
                        .unwrap_or(0)
                        + 1;
                    let _ = ledger.set_meta("engine_red_unwound_count", &cur_red.to_string());
                    exited_this_cycle.insert(sym.clone());
                    let _ = ledger.set_symbol_cooldown(&sym, 86_400, "Shariah RED compliance unwind");
                    report.total_recovered_usd += rec.net_quote_qty.max(0.0);
                    if let Ok(ev) = ledger.record_executed_compliance_unwind(
                        &sym,
                        rec.executed_qty,
                        rec.net_quote_qty,
                        usd_to_aed,
                        &format!("Executed live Spot unwind Order #{}", rec.order_id),
                    ) {
                        let _ = ledger.record_decision(
                            &sym,
                            "UNWOUND",
                            env_label,
                            &format!("Unwound Non-Compliant {}", sym),
                            &ev.summary,
                            &format!(
                                "Sold {:.6} {} for ${:.2} on {}.",
                                rec.executed_qty, sym, rec.net_quote_qty, rec.network
                            ),
                            "Permanent Shariah pre-trade veto remains locked on this coin.",
                            "Impure gains routed to charity purification; capital losses accepted cleanly.",
                            "HARAM_UNWOUND",
                            50,
                        );
                        report.unwound.push(ev);
                    }
                }
                Ok(_) => {
                    let msg = format!("{sym}: zero fill returned by exchange");
                    report.skipped.push(msg);
                    report.quarantined.push(UnwindDustItem {
                        symbol: sym.clone(),
                        value_usd: (val_usd * 100.0).round() / 100.0,
                        reason: "Exchange returned zero fill; quarantined.".to_string(),
                    });
                    let _ = ledger.set_symbol_cooldown(&sym, 3600, "Exchange returned zero fill");
                }
                Err(err) => {
                    let msg = format!("{sym}: {err}");
                    report.skipped.push(msg);
                    let cool = if err.contains("SYMBOL_NOT_TRADING")
                        || err.contains("BELOW_MIN")
                        || err.contains("LOT_SIZE")
                        || err.contains("NOTIONAL")
                    {
                        86_400
                    } else {
                        1800
                    };
                    let _ = ledger.set_symbol_cooldown(&sym, cool, &err);
                    report.quarantined.push(UnwindDustItem {
                        symbol: sym.clone(),
                        value_usd: (val_usd * 100.0).round() / 100.0,
                        reason: format!("Non-tradable on exchange ({err}); quarantined and blocked from buys."),
                    });
                    let _ = ledger.record_decision(
                        &sym,
                        "VETOED",
                        env_label,
                        &format!("Quarantined Non-Tradable RED Coin {}", sym),
                        &format!(
                            "Could not auto-unwind {} on exchange ({}). New buys remain permanently blocked.",
                            sym, err
                        ),
                        "Exchange symbol filter prevented market sell (delisted, halted, or below minimum lot).",
                        "Quarantined for 24h to prevent repeated failed order attempts.",
                        "Zero impact on other Halal Spot positions.",
                        "HARAM_QUARANTINED",
                        30,
                    );
                }
            }
        }
        report.total_recovered_usd = (report.total_recovered_usd * 100.0).round() / 100.0;
        report
    }

    async fn sync_account_now(
        ledger: &LedgerDb,
        ak: &str,
        sk: &str,
        is_testnet: bool,
        usd_to_aed: f64,
    ) -> Result<Vec<crate::binance::LiveTickerRow>, String> {
        Self::sync_account_now_with_origin(
            ledger,
            ak,
            sk,
            is_testnet,
            usd_to_aed,
            SyncOrigin::PeriodicPoll,
        )
        .await
    }

    async fn sync_account_now_with_origin(
        ledger: &LedgerDb,
        ak: &str,
        sk: &str,
        is_testnet: bool,
        usd_to_aed: f64,
        origin: SyncOrigin,
    ) -> Result<Vec<crate::binance::LiveTickerRow>, String> {
        let snap: BinanceAccountSnapshot = verify_binance_account(ak, sk, is_testnet).await?;
        let mut syms: Vec<String> = vec!["BTCUSDT".to_string()];
        for b in &snap.balances {
            let a = b.asset.trim().to_ascii_uppercase();
            if a.is_empty() || matches!(a.as_str(), "USDT" | "USDC" | "FDUSD" | "BUSD" | "USD") {
                continue;
            }
            let s = format!("{a}USDT");
            if !syms.contains(&s) {
                syms.push(s);
            }
        }
        let refs: Vec<&str> = syms.iter().map(String::as_str).collect();
        let tickers = fetch_live_tickers(&refs, is_testnet).await;
        let _ = ledger.sync_live_binance_balances_with_origin(&snap, &tickers, usd_to_aed, origin)?;
        Ok(tickers)
    }

    fn bump_orders_executed(ledger: &LedgerDb) {
        let n = ledger
            .get_meta("engine_orders_executed", "0")
            .parse::<i64>()
            .unwrap_or(0)
            + 1;
        let _ = ledger.set_meta("engine_orders_executed", &n.to_string());
    }
}

fn jepa_vetoes_fallback_entry(dec: &CounterfactualDecision, trend_4h_bps: i64) -> bool {
    if matches!(
        dec.chosen_action,
        ActionPrimitive::BuySmall | ActionPrimitive::BuyFull
    ) {
        return false;
    }
    // If WaitCash won outright (every buy branch had <= 0 utility), always veto fallback buys.
    if !dec.blocked_by_no_trade_zone {
        return true;
    }
    // If a buy branch was blocked by the Bellman No-Trade Zone, only allow fallback confirmation
    // when JEPA still sees >= +12 bps positive edge, stress < 40%, and 4h trend >= -50 bps.
    dec.bellman_edge_bps < 12 || dec.regime.probabilities[2] >= 0.40 || trend_4h_bps < -50
}

fn jepa_allows_protective_exit(
    dec: &CounterfactualDecision,
    gross_bps: i64,
    stop_loss_bps: i64,
) -> bool {
    if dec.chosen_action != ActionPrimitive::ExitSpot || (gross_bps < 95 && gross_bps > -90) {
        return false;
    }
    // Prevent multi-day/4w variance exits from dumping positions when any <= 24h Hold branch
    // predicts positive net return (> 0 bps) outside High-Volatility Stress and above stop-loss.
    if dec.chosen_horizon_sec > 86_400
        && dec.regime.probabilities[2] < 0.55
        && gross_bps > -(stop_loss_bps.max(120) * 75) / 100
    {
        let near_hold_positive = dec
            .branches
            .iter()
            .any(|b| b.action == "HOLD" && b.horizon_sec <= 86_400 && b.pred_net_bps > 0);
        if near_hold_positive {
            return false;
        }
    }
    true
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

fn headline_hash_prefix(headline: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(headline.trim().as_bytes());
    let hex_str = hex::encode(hasher.finalize());
    hex_str.chars().take(16).collect()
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

fn compute_quant_snapshot(
    symbol: &str,
    price: f64,
    chg24: f64,
    bars_1h: &[CandlePoint],
    bars_1m: Option<&[CandlePoint]>,
    btc_mom_1h_bps: i64,
) -> QuantSnapshot {
    // P1-9: Exact honest bar windows matching field names (4 bars = 4h, 24 bars = 1d, 1 bar = 1h, 15x1m = 15m).
    let trend_4h_bps = compute_return_bps(bars_1h, 4.min(bars_1h.len().saturating_sub(1)));
    let trend_1d_bps = compute_return_bps(bars_1h, 24.min(bars_1h.len().saturating_sub(1)));
    let mom_1h_bps = compute_return_bps(bars_1h, 1.min(bars_1h.len().saturating_sub(1)));
    let mom_15m_bps = bars_1m
        .filter(|b| b.len() >= 2)
        .map(|b| compute_return_bps(b, 15.min(b.len().saturating_sub(1))))
        .unwrap_or(0);
    let rsi_14 = compute_rsi_14(bars_1h);
    let atr_14_bps = compute_atr_bps(bars_1h).clamp(40, 900);
    let rel_btc_bps = mom_1h_bps - btc_mom_1h_bps;
    let vol_z_bps = compute_vol_z_bps(bars_1h);
    let wick_demand_bps = compute_wick_demand_bps(bars_1h);

    let mut prob = 0.48_f64;
    if trend_4h_bps > 15 {
        prob += 0.05;
    }
    if trend_1d_bps > 20 {
        prob += 0.03;
    }
    if mom_1h_bps > 15 {
        prob += 0.04;
    }
    if rel_btc_bps > 10 {
        prob += 0.03;
    }
    if vol_z_bps > 30 {
        prob += 0.02;
    }
    if (38.0..=68.0).contains(&rsi_14) {
        prob += 0.03;
    } else if rsi_14 > 75.0 {
        prob -= 0.06;
    }
    if trend_4h_bps < -40 {
        prob -= 0.07;
    }
    let est_win_prob = prob.clamp(0.25, 0.78);
    let ev = compute_spot_ev(est_win_prob, (atr_14_bps * 2).max(240), atr_14_bps.max(120));

    QuantSnapshot {
        symbol: symbol.to_string(),
        price,
        change_24h_pct: chg24,
        trend_4h_bps,
        mom_1h_bps,
        mom_15m_bps,
        trend_1d_bps,
        rsi_14: (rsi_14 * 10.0).round() / 10.0,
        atr_14_bps,
        rel_btc_bps,
        vol_z_bps,
        wick_demand_bps,
        est_win_prob: (est_win_prob * 1000.0).round() / 1000.0,
        net_edge_bps: ev.net_ev_bps.round() as i64,
    }
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        let p = std::env::temp_dir().join(format!("sbta_spot_engine_{tag}_{nanos}"));
        let _ = std::fs::create_dir_all(&p);
        p
    }

    #[test]
    fn underwater_trim_never_sets_inverted_breakeven_stop() {
        // Small underwater noise (-27 bps): must be blocked completely
        assert_eq!(
            evaluate_trim_guardrail(-27, 376, -50, false, 50),
            TrimGuardDecision::BlockNoiseTrim
        );
        // Deep deterioration (-210 bps <= -376/2) in downtrend: allowed, preserves positive stop 376
        assert_eq!(
            evaluate_trim_guardrail(-210, 376, -120, false, 50),
            TrimGuardDecision::AllowDefensiveCut {
                trim_pct: 50,
                preserved_stop_loss_bps: 376
            }
        );
        // Deeply profitable (+140 bps): allowed and moves stop to -25 (+25 bps profit lock)
        assert_eq!(
            evaluate_trim_guardrail(140, 300, 90, false, 50),
            TrimGuardDecision::AllowProfitLock {
                trim_pct: 50,
                new_stop_loss_bps: -25
            }
        );
    }

    #[test]
    fn trail_tight_never_inverts_stop_while_underwater() {
        assert_eq!(clamp_trail_stop_bps(-30, 300, -25), 80);
        assert_eq!(clamp_trail_stop_bps(20, 300, -50), 80);
        assert!(clamp_trail_stop_bps(120, 300, -40) <= -25);
    }

    #[test]
    fn symmetric_news_gate_blocks_bearish_intensity_7_plus() {
        let mut sig = NewsSignal {
            symbol: "APTUSDT".to_string(),
            news_type: "regulatory_legal".to_string(),
            intensity: 7,
            decay_hours: 72,
            direction: "bearish".to_string(),
            action_bias: "widen_stop_reduce_size".to_string(),
            shariah_alert: false,
            headline: "Regulatory warning".to_string(),
            reasoning: "Test".to_string(),
        };
        assert!(entry_blocked_by_news(&sig));
        sig.intensity = 6;
        assert!(!entry_blocked_by_news(&sig));
        sig.shariah_alert = true;
        assert!(entry_blocked_by_news(&sig));
    }

    #[test]
    fn symbol_cooldown_blocks_immediate_rebuy() {
        let dir = tmp_dir("cooldown");
        let ledger = LedgerDb::open(&dir).expect("open ledger");
        assert!(!ledger.is_symbol_on_cooldown("ARBUSDT", Utc::now()));
        ledger
            .set_symbol_cooldown("ARBUSDT", 3 * 3600, "Hard Spot stop-loss")
            .expect("set cooldown");
        assert!(ledger.is_symbol_on_cooldown("ARBUSDT", Utc::now()));
        let active = ledger.list_active_cooldown_symbols(Utc::now());
        assert!(active.contains(&"ARBUSDT".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_spot_buy_and_sell_preserve_exact_zero_discrepancy() {
        let dir = tmp_dir("recon");
        let ledger = LedgerDb::open(&dir).expect("open ledger");
        ledger
            .apply_takeover(&crate::ledger::TakeoverRequest {
                base_currency: "USD".to_string(),
                cash_balance_aed: Some("36725.0000".to_string()),
                cash_balance_subfils: None,
                nisab_standard: "silver_595g".to_string(),
                hawl_day: 1,
                positions: vec![],
            })
            .expect("takeover");
        ledger
            .record_executed_spot_buy(
                "BTCUSDT",
                0.01,
                500.0,
                0.50,
                50000.0,
                3.6725,
                250,
                500,
                "Test fill buy",
            )
            .expect("buy");
        let stmt1 = ledger.compute_statement().expect("stmt1");
        assert_eq!(stmt1.reconciliation.discrepancy_subfils, 0);

        ledger
            .record_executed_spot_sell(
                "BTCUSDT",
                0.01,
                520.0,
                0.52,
                52000.0,
                3.6725,
                "Test fill sell",
            )
            .expect("sell");
        let stmt2 = ledger.compute_statement().expect("stmt2");
        assert_eq!(stmt2.reconciliation.discrepancy_subfils, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coin_specific_headline_matcher_blocks_unrelated_panic_exits() {
        let tornado =
            "Tornado Cash Users Told to 'Calmly' Withdraw Funds as Ethereum Foundation Flags BN254 Flaw";
        assert!(!headline_mentions_symbol("PAXGUSDT", tornado));
        assert!(!headline_mentions_symbol("XAUTUSDT", tornado));
        assert!(!headline_mentions_symbol("BTCUSDT", tornado));
        assert!(headline_mentions_symbol("ETHUSDT", tornado));
        assert!(headline_mentions_symbol(
            "BTCUSDT",
            "Binance halts withdrawal across Spot markets amid solvency probe"
        ));
    }

    #[test]
    fn jepa_outright_wait_cash_and_positive_near_hold_guards_block_bad_fallback_trades() {
        let mk_regime = |stress: f64| MarkovRegimeView {
            dominant_idx: if stress >= 0.5 { 2 } else { 1 },
            dominant_label: "Range Mean-Reversion".to_string(),
            probabilities: [0.10, (1.0 - stress - 0.15).max(0.05), stress, 0.05],
            labels: [
                "Trend Expansion".to_string(),
                "Range Mean-Reversion".to_string(),
                "High-Volatility Stress".to_string(),
                "Post-Shock Recovery".to_string(),
            ],
            next_step_probs: [0.10, 0.70, stress, 0.10],
            transition_risk: 0.30,
            updates: 100,
        };
        let mk_dec = |act: ActionPrimitive,
                      h_sec: u64,
                      edge: i64,
                      blocked: bool,
                      stress: f64,
                      hold_pred: i64| CounterfactualDecision {
            symbol: "BTCUSDT".to_string(),
            chosen_action: act,
            chosen_horizon_sec: h_sec,
            chosen_horizon_label: "4w".to_string(),
            chosen_horizon_hours: (h_sec / 3600) as usize,
            target_alloc_bps: 0,
            stop_loss_bps: 240,
            take_profit_bps: 450,
            pred_net_bps: -10,
            pred_dd_bps: 0,
            pred_sigma_bps: 0,
            bellman_edge_bps: edge,
            blocked_by_no_trade_zone: blocked,
            regime: mk_regime(stress),
            branches: vec![crate::jepa_core::CounterfactualBranch {
                action: "HOLD".to_string(),
                action_label: "Hold Spot Position".to_string(),
                horizon_sec: 5_760,
                horizon_label: "1.6h".to_string(),
                horizon_hours: 2,
                pred_net_bps: hold_pred,
                pred_dd_bps: 18,
                pred_sigma_bps: 42,
                switch_cost_bps: 0,
                hypothesis_adj_bps: 0,
                bellman_score_bps: hold_pred,
                kelly_weight_pct: 5.0,
            }],
            rationale: String::new(),
        };

        // Outright WaitCash (blocked_by_no_trade_zone == false) must always veto fallback buys
        let outright_wait = mk_dec(ActionPrimitive::WaitCash, 3_600, -15, false, 0.08, 0);
        assert!(jepa_vetoes_fallback_entry(&outright_wait, 35));

        // Near-hurdle WaitCash in crashing 4h trend (-281 bps) must veto fallback buys
        let crash_wait = mk_dec(ActionPrimitive::WaitCash, 3_600, 18, true, 0.08, 0);
        assert!(jepa_vetoes_fallback_entry(&crash_wait, -281));

        // Near-hurdle WaitCash with positive edge (+16 bps), low stress (0.10), uptrend (+45 bps) allows confirmation
        let benign_wait = mk_dec(ActionPrimitive::WaitCash, 3_600, 16, true, 0.10, 0);
        assert!(!jepa_vetoes_fallback_entry(&benign_wait, 45));

        // 4w ExitSpot outside stress while short-horizon (94s) Hold predicts +2 bps (> 0) is blocked
        let mut exit_4w_pos_hold = mk_dec(ActionPrimitive::ExitSpot, 2_419_200, 80, false, 0.08, 2);
        exit_4w_pos_hold.branches[0].horizon_sec = 94;
        exit_4w_pos_hold.branches[0].horizon_label = "1.6m".to_string();
        assert!(!jepa_allows_protective_exit(&exit_4w_pos_hold, -110, 240));
        assert!(!jepa_allows_protective_exit(&exit_4w_pos_hold, 140, 240));

        // Micro-profit (+45 bps gross, < 95 bps floor) must never dump 100% of a fresh position
        let exit_15h_neg_hold = mk_dec(ActionPrimitive::ExitSpot, 55_091, 80, false, 0.08, -25);
        assert!(!jepa_allows_protective_exit(&exit_15h_neg_hold, 45, 240));
        // Meaningful profit lock (+140 bps gross) or defensive cut (-110 bps gross) with negative Hold IS allowed
        assert!(jepa_allows_protective_exit(&exit_15h_neg_hold, 140, 240));
        assert!(jepa_allows_protective_exit(&exit_15h_neg_hold, -110, 240));

        // 4w ExitSpot IS allowed when near-term Hold is negative OR stress >= 0.55
        let exit_4w_neg_hold = mk_dec(ActionPrimitive::ExitSpot, 2_419_200, 80, false, 0.08, -25);
        assert!(jepa_allows_protective_exit(&exit_4w_neg_hold, -110, 240));
        assert!(jepa_allows_protective_exit(&exit_4w_neg_hold, 140, 240));
        let exit_4w_stress = mk_dec(ActionPrimitive::ExitSpot, 2_419_200, 80, false, 0.62, 15);
        assert!(jepa_allows_protective_exit(&exit_4w_stress, -110, 240));
    }

    #[test]
    fn sanitize_llm_news_override_strips_hallucinated_low_intensity_blocks() {
        let hallucinated_shariah = NewsSignal {
            symbol: "BTCUSDT".to_string(),
            news_type: "shariah_riba_shift".to_string(),
            intensity: 0,
            decay_hours: 24,
            direction: "neutral".to_string(),
            action_bias: "stay_in_cash".to_string(),
            shariah_alert: true,
            headline: "Hackers demand Bitcoin or Monero after breach".to_string(),
            reasoning: "Hallucinated LLM tag".to_string(),
        };
        let cleaned = sanitize_llm_news_override(hallucinated_shariah, true);
        assert!(!cleaned.shariah_alert);
        assert_eq!(cleaned.news_type, "market_noise");
        assert_eq!(cleaned.action_bias, "trade_with_plan");
        assert!(!entry_blocked_by_news(&cleaned));

        let low_noise_cash = NewsSignal {
            symbol: "BTCUSDT".to_string(),
            news_type: "market_noise".to_string(),
            intensity: 2,
            decay_hours: 4,
            direction: "bearish".to_string(),
            action_bias: "stay_in_cash".to_string(),
            shariah_alert: false,
            headline: "Routine ETF commentary".to_string(),
            reasoning: "Low intensity".to_string(),
        };
        let cleaned_noise = sanitize_llm_news_override(low_noise_cash, true);
        assert_eq!(cleaned_noise.action_bias, "trade_with_plan");
        assert!(!entry_blocked_by_news(&cleaned_noise));

        let genuine_riba = NewsSignal {
            symbol: "ADAUSDT".to_string(),
            news_type: "shariah_riba_shift".to_string(),
            intensity: 8,
            decay_hours: 168,
            direction: "caution_shariah".to_string(),
            action_bias: "block_coin_shariah".to_string(),
            shariah_alert: true,
            headline: "Protocol approves fixed APR interest lending system".to_string(),
            reasoning: "Real riba governance shift".to_string(),
        };
        let preserved = sanitize_llm_news_override(genuine_riba, true);
        assert!(preserved.shariah_alert);
        assert!(entry_blocked_by_news(&preserved));
    }

    #[test]
    fn pre_existing_holdings_stay_untouched_when_manage_existing_is_false() {
        use crate::binance::{BinanceAccountSnapshot, BinanceBalanceRow, LiveTickerRow};

        let dir = tmp_dir("hands_off_preexisting");
        let ledger = LedgerDb::open(&dir).expect("open ledger");
        let profile = ledger.get_profile().expect("profile");
        assert!(!profile.manage_existing_holdings, "manage_existing_holdings must default to false");

        // Connect a wallet containing pre-existing BTC & ETH
        let snap = BinanceAccountSnapshot {
            ok: true,
            network: "binance_mainnet".to_string(),
            base_url: "https://api.binance.com".to_string(),
            can_trade: true,
            account_type: "SPOT".to_string(),
            is_spot_account: true,
            spot_only: true,
            withdrawals_disabled: true,
            test_order_verified: true,
            server_time_ms: 1_764_690_000_000,
            balances: vec![
                BinanceBalanceRow { asset: "USDT".into(), free: "5000.0".into(), locked: "0.0".into() },
                BinanceBalanceRow { asset: "BTC".into(), free: "1.0".into(), locked: "0.0".into() },
                BinanceBalanceRow { asset: "ETH".into(), free: "10.0".into(), locked: "0.0".into() },
            ],
            note: "preexisting".into(),
        };
        let ticks = vec![
            LiveTickerRow { symbol: "BTCUSDT".into(), price: 60_000.0, change_24h_pct: 0.0 },
            LiveTickerRow { symbol: "ETHUSDT".into(), price: 3_000.0, change_24h_pct: 0.0 },
        ];
        ledger
            .sync_live_binance_balances(&snap, &ticks, 3.6725)
            .expect("sync");

        // Neither BTC nor ETH has position_meta -> zero adopted stops, zero sellable qty!
        for (sym, free_qty) in [("BTCUSDT", 1.0_f64), ("ETHUSDT", 10.0_f64)] {
            let meta = ledger.get_position_meta(sym).expect("meta");
            assert!(meta.is_none(), "{sym} must NOT have adopted stops");
            assert!(!should_manage_holding(profile.manage_existing_holdings, meta.as_ref()));
            assert_eq!(capped_sellable_qty(free_qty, profile.manage_existing_holdings, meta.as_ref()), 0.0);
        }

        // Now SBTA buys 0.25 BTC -> ONLY the 0.25 BTC slice is sellable; user's 1.0 BTC stays untouched!
        ledger
            .record_executed_spot_buy("BTCUSDT", 0.25, 15_000.0, 15.0, 60_000.0, 3.6725, 250, 500, "test buy")
            .expect("buy");
        ledger
            .upsert_position_meta(&PositionMetaRow {
                symbol: "BTCUSDT".into(),
                anchor_px_usd: 60_000.0,
                peak_px_usd: 60_000.0,
                stop_loss_bps: 250,
                take_profit_bps: 500,
                scaled_half: false,
                entry_btc_px: 60_000.0,
                algo_family: "aras_jepa_gen_1".into(),
                news_regime: "neutral_range".into(),
                next_move_if_up: String::new(),
                next_move_if_down: String::new(),
                opened_iso: Utc::now().to_rfc3339(),
                updated_iso: Utc::now().to_rfc3339(),
                sbta_managed_qty: 0.25,
                user_opted_in: false,
            })
            .expect("upsert meta");
        let btc_meta = ledger.get_position_meta("BTCUSDT").expect("meta");
        assert!(should_manage_holding(false, btc_meta.as_ref()));
        assert!((capped_sellable_qty(1.25, false, btc_meta.as_ref()) - 0.25).abs() < 1e-9);
        // ETH remains completely unmanaged with 0 sellable qty
        let eth_meta = ledger.get_position_meta("ETHUSDT").expect("meta");
        assert!(!should_manage_holding(false, eth_meta.as_ref()));
        assert_eq!(capped_sellable_qty(10.0, false, eth_meta.as_ref()), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flow_free_daily_loss_stop_ignores_external_withdrawals() {
        // Pure Spot Trading P&L unchanged (+$50 -> +$50) despite a $2,000 external withdrawal -> 0.0% daily loss
        let after_withdrawal = compute_flow_free_daily_loss_pct(50.0, 50.0, 10_000.0);
        assert_eq!(after_withdrawal, 0.0);

        // Actual Spot trading loss of -$300 on $10,000 start equity -> 3.0% daily loss
        let trading_loss = compute_flow_free_daily_loss_pct(50.0, -250.0, 10_000.0);
        assert!((trading_loss - 3.0).abs() < 1e-9);
    }

    #[test]
    fn llm_shariah_news_alert_never_triggers_auto_market_sell() {
        let shariah_sig = NewsSignal {
            symbol: "ETHUSDT".to_string(),
            news_type: "shariah_riba_shift".to_string(),
            intensity: 10,
            decay_hours: 72,
            direction: "bearish".to_string(),
            action_bias: "block_coin_shariah".to_string(),
            shariah_alert: true,
            headline: "Ethereum staking lending discussion sparks Shariah review".to_string(),
            reasoning: "LLM classified shariah_alert".to_string(),
        };
        assert!(!should_trigger_news_exit("ETHUSDT", &shariah_sig));

        let non_shariah_shock = NewsSignal {
            symbol: "ETHUSDT".to_string(),
            news_type: "protocol_exploit".to_string(),
            intensity: 9,
            decay_hours: 24,
            direction: "bearish".to_string(),
            action_bias: "exit_position".to_string(),
            shariah_alert: false,
            headline: "Ethereum critical consensus exploit halts mainnet".to_string(),
            reasoning: "Severe non-Shariah shock".to_string(),
        };
        assert!(should_trigger_news_exit("ETHUSDT", &non_shariah_shock));
    }

    #[test]
    fn feature_windows_match_honest_4h_1h_1d_and_15m_bars_and_cid_is_unique() {
        let mut bars_1h = Vec::new();
        for i in 0..30 {
            let close = if i == 29 {
                110.0
            } else if i == 28 {
                100.0 // 1h return = +1000 bps
            } else if i == 25 {
                105.0 // 4h return = (110-105)/105 = +476 bps
            } else if i == 5 {
                100.0 // 24h return = +1000 bps
            } else {
                102.0
            };
            bars_1h.push(CandlePoint {
                ts_ms: (i as i64) * 3_600_000,
                open: close,
                high: close + 1.0,
                low: close - 1.0,
                close,
                volume: 100.0,
            });
        }
        let mut bars_1m = Vec::new();
        for i in 0..16 {
            let close = if i == 0 { 100.0 } else if i == 15 { 102.0 } else { 101.0 };
            bars_1m.push(CandlePoint {
                ts_ms: (i as i64) * 60_000,
                open: close,
                high: close,
                low: close,
                close,
                volume: 10.0,
            });
        }
        let snap = compute_quant_snapshot("BTCUSDT", 110.0, 10.0, &bars_1h, Some(&bars_1m), 0);
        assert_eq!(snap.mom_1h_bps, 1000);
        assert_eq!(snap.trend_4h_bps, 476);
        assert_eq!(snap.trend_1d_bps, 1000);
        assert_eq!(snap.mom_15m_bps, 200);

        let c1 = generate_client_order_id();
        let c2 = generate_client_order_id();
        assert!(c1.starts_with("sbta_"));
        assert!(c1.len() <= 30, "cid length {} > 30", c1.len());
        assert_ne!(c1, c2);
    }
}
