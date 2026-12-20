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
    build_cmm_obs_seq, compute_atr_bps, compute_return_bps, compute_rsi_14,
    evolve_archive_on_bundles, CoinMarketBundle, DeterministicRng, EvolutionArchiveSummary,
    EvolutionConfig, EvolutionRunReport, MIN_REAL_BARS_FOR_WF,
};
use crate::aras_core::{ArasCoreAllocationDecision, ArasCoreSymbolDecision, HardRiskConstraints};
use crate::autonomous::{
    calibrate_from_cycle_data, preview_calibration_from_cycle_data, read_synced_account_snapshot,
};
use crate::binance::{
    fetch_live_tickers, fetch_spot_candles_ohlcv, fetch_spot_klines_1h,
    fetch_spot_klines_1h_paginated, fetch_spot_klines_interval_before, generate_client_order_id,
    place_spot_order, verify_binance_account, BinanceAccountSnapshot, CandlePoint,
};
use crate::brain::BrainEngine;
use crate::cmm::CmmStepSignal;
use crate::fact_math_guard::{
    aggregate_news_for_symbol, compute_skill_alpha_bps, compute_spot_ev, NewsSignal,
    SPOT_ROUNDTRIP_FEE_BPS,
};
use crate::jepa_core::{
    compute_realized_action_net_bps, default_live_jepa_path, run_single_factor_post_mortem,
    save_jepa_atomic, score_three_actions, verify_shadow_and_promote_multiscale, ActionPrimitive,
    CausalHypothesis, CounterfactualDecision, JepaEvolutionReport, JepaTrainingSample,
    MarkovRegimeView, MultiScaleTrainSeries, ThreeActionScore, JEPA_NUM_REGIMES, JEPA_OBS_DIM,
};
use crate::ledger::{
    CoinLearningBook, CoinSkillPrior, ExperienceLesson, JepaEfferenceEpisodeRow,
    JepaEvolutionLogRow, LedgerDb, PositionMetaRow, SyncOrigin,
};
use crate::life_log::{
    chosen_three_action, outcome_event, receipt_event, ReceiptDraft, LIFE_LOG_RECEIPT_HORIZON_SEC,
    LIFE_LOG_RECEIPT_THROTTLE_SECS,
};
use crate::shadow_bridge::{
    evaluate_cmm_shadow_calibration, evaluate_gp_qd_shadow_sleeves, shadow_bridge_event,
    GpQdShadowEvaluation,
};
use crate::shariah::{
    evaluate_pre_trade_veto, normalize_symbol, PreTradeVetoRequest, UnwindEvent,
};
use crate::vault::VaultManager;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

const MIN_TRADE_USD: f64 = 11.0;
const MIN_UNWIND_USD: f64 = 5.0;
const MAX_NEW_ENTRIES_PER_CYCLE: usize = 3;

/// Dual-sleeve systematic portfolio split: fewer larger "core" hold tickets and more smaller
/// "fast" mover tickets, with every non-stop exit gated by the approved day-6 net hold policy.
pub const SLEEVE_FAST: &str = "fast";
pub const SLEEVE_CORE: &str = "core";
pub const HOLD_POLICY_MIN_HOLD_DAYS: f64 = 6.0;
pub const HOLD_POLICY_MIN_HOLD_HOURS: f64 = HOLD_POLICY_MIN_HOLD_DAYS * 24.0;
pub const CORE_SLEEVE_SLOTS: usize = 2;
pub const FAST_SLEEVE_SLOTS: usize = 6;
const FAST_SLEEVE_TARGET_FRAC: f64 = 0.015;
const CORE_SLEEVE_TARGET_FRAC: f64 = 0.075;
const DEFAULT_STOP_LOSS_BPS: i64 = 500;
const DEFAULT_SPREAD_BPS: f64 = 10.0;

/// Approved exit policy: day-6+ net (fees + spread) breakeven-or-profit conclusion, never a
/// losing time-sell; the hard protective stop is the only per-position loss exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldPolicyAction {
    Hold,
    HardStop,
    DaySixNetBreakevenOrProfit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ManagedExitDecision {
    Hold { reason: String },
    Sell {
        tag: &'static str,
        priority: u8,
        rationale: String,
    },
}

#[derive(Debug, Clone)]
pub struct SleeveBuyIntent {
    pub symbol: String,
    pub sleeve: &'static str,
    pub score: f64,
    pub pinned: bool,
    pub prior: CoinSkillPrior,
    pub rationale: String,
}

#[derive(Debug, Clone)]
struct HoldSellPlan {
    symbol: String,
    rationale: String,
    tag: String,
    priority: u8,
    spread_bps: f64,
}

pub fn normalize_sleeve(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case(SLEEVE_FAST) {
        SLEEVE_FAST
    } else {
        SLEEVE_CORE
    }
}

pub fn effective_stop_loss_bps(stop_loss_bps: i64) -> i64 {
    if stop_loss_bps > 0 {
        stop_loss_bps.clamp(50, 5000)
    } else {
        DEFAULT_STOP_LOSS_BPS
    }
}

pub fn hard_stop_price_usd(anchor_px_usd: f64, stop_loss_bps: i64) -> f64 {
    if !(anchor_px_usd.is_finite() && anchor_px_usd > 0.0) {
        return 0.0;
    }
    let bps = effective_stop_loss_bps(stop_loss_bps) as f64;
    anchor_px_usd * (1.0 - bps / 10_000.0)
}

/// Net exit basis in bps after round-trip fees and the causal spread estimate.
pub fn spot_net_exit_bps(anchor_px_usd: f64, cur_px_usd: f64, spread_bps: f64) -> Option<f64> {
    if !(anchor_px_usd.is_finite()
        && anchor_px_usd > 0.0
        && cur_px_usd.is_finite()
        && cur_px_usd > 0.0)
    {
        return None;
    }
    let spread = if spread_bps.is_finite() && spread_bps > 0.0 {
        spread_bps
    } else {
        0.0
    };
    let gross_bps = (cur_px_usd / anchor_px_usd - 1.0) * 10_000.0;
    Some(gross_bps - SPOT_ROUNDTRIP_FEE_BPS as f64 - spread)
}

pub fn evaluate_hold_policy(
    anchor_px_usd: f64,
    cur_px_usd: f64,
    stop_loss_bps: i64,
    spread_bps: f64,
    held_hours: f64,
) -> HoldPolicyAction {
    if !(anchor_px_usd.is_finite()
        && anchor_px_usd > 0.0
        && cur_px_usd.is_finite()
        && cur_px_usd > 0.0)
    {
        return HoldPolicyAction::Hold;
    }
    let stop_px = hard_stop_price_usd(anchor_px_usd, stop_loss_bps);
    if stop_px > 0.0 && cur_px_usd <= stop_px + 1e-12 {
        return HoldPolicyAction::HardStop;
    }
    let held = if held_hours.is_finite() && held_hours > 0.0 {
        held_hours
    } else {
        0.0
    };
    if held >= HOLD_POLICY_MIN_HOLD_HOURS {
        if let Some(net_bps) = spot_net_exit_bps(anchor_px_usd, cur_px_usd, spread_bps) {
            if net_bps >= -1e-8 {
                return HoldPolicyAction::DaySixNetBreakevenOrProfit;
            }
        }
    }
    HoldPolicyAction::Hold
}

pub fn held_hours_since_iso(opened_iso: &str, now: chrono::DateTime<Utc>) -> f64 {
    chrono::DateTime::parse_from_rfc3339(opened_iso.trim())
        .ok()
        .map(|dt| (now - dt.with_timezone(&Utc)).num_seconds() as f64 / 3600.0)
        .filter(|h| h.is_finite() && *h >= 0.0)
        .unwrap_or(0.0)
}

/// Pure managed-position exit gate used by Phase B. Blocks losing/early strategy exits while
/// preserving the hard protective stop, portfolio hard risk stop, Shariah exit, and day-6+ net
/// breakeven-or-profit conclusion.
#[allow(clippy::too_many_arguments)]
pub fn decide_managed_holding_exit(
    anchor_px_usd: f64,
    cur_px_usd: f64,
    stop_loss_bps: i64,
    spread_bps: f64,
    held_hours: f64,
    allocator_wants_exit: bool,
    hard_risk_stop: bool,
    shariah_non_green: bool,
) -> ManagedExitDecision {
    let action = evaluate_hold_policy(
        anchor_px_usd,
        cur_px_usd,
        stop_loss_bps,
        spread_bps,
        held_hours,
    );
    let net_bps = spot_net_exit_bps(anchor_px_usd, cur_px_usd, spread_bps).unwrap_or(-10_000.0);
    let held_days = held_hours.max(0.0) / 24.0;
    let stop_bps = effective_stop_loss_bps(stop_loss_bps);
    let stop_px = hard_stop_price_usd(anchor_px_usd, stop_bps);
    match action {
        HoldPolicyAction::HardStop => ManagedExitDecision::Sell {
            tag: "hard_stop",
            priority: 0,
            rationale: format!(
                "Hard protective stop hit: ${cur_px_usd:.4} <= ${stop_px:.4} (anchor ${anchor_px_usd:.4}, stop {stop_bps} bps, net {net_bps:+.0} bps)."
            ),
        },
        HoldPolicyAction::DaySixNetBreakevenOrProfit => {
            let tag = if net_bps > 0.0 {
                "day6_profit"
            } else {
                "day6_breakeven"
            };
            ManagedExitDecision::Sell {
                tag,
                priority: 2,
                rationale: format!(
                    "Day-6 net breakeven/profit conclusion: held {held_days:.1} days, net {net_bps:+.0} bps after {} bps fees + {:.1} bps spread.",
                    SPOT_ROUNDTRIP_FEE_BPS,
                    spread_bps.max(0.0)
                ),
            }
        }
        HoldPolicyAction::Hold => {
            if hard_risk_stop {
                ManagedExitDecision::Sell {
                    tag: "risk_stop",
                    priority: 1,
                    rationale: format!(
                        "Portfolio hard risk stop active — protecting capital (net {net_bps:+.0} bps)."
                    ),
                }
            } else if shariah_non_green {
                ManagedExitDecision::Sell {
                    tag: "shariah_exit",
                    priority: 3,
                    rationale: format!("Shariah compliance filter exit (net {net_bps:+.0} bps)."),
                }
            } else if allocator_wants_exit {
                ManagedExitDecision::Hold {
                    reason: format!(
                        "Hold policy: held {held_days:.1}/{HOLD_POLICY_MIN_HOLD_DAYS:.0} days, net {net_bps:+.0} bps after fees+spread — no loss/early exit; hard stop ${stop_px:.4} is the only loss exit."
                    ),
                }
            } else {
                ManagedExitDecision::Hold {
                    reason: String::new(),
                }
            }
        }
    }
}

/// Capital-scaled per-order target fraction: fast-mover sleeve uses small ~1.5% of equity
/// tickets, core hold sleeve uses larger ~7.5% tickets, both clamped by exchange minimum ticket
/// and the user/autonomous per-coin cap (zero hardcoded dollar tiers).
pub fn sleeve_target_fraction(
    equity_usd: f64,
    min_order_usd: f64,
    max_coin_pct_frac: f64,
    sleeve: &str,
) -> f64 {
    if !(equity_usd.is_finite()
        && equity_usd > 0.0
        && min_order_usd.is_finite()
        && min_order_usd > 0.0)
    {
        return 0.0;
    }
    let max_frac = if max_coin_pct_frac.is_finite() {
        max_coin_pct_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if max_frac <= 0.0 {
        return 0.0;
    }
    let min_frac = (min_order_usd / equity_usd).clamp(0.0, 1.0);
    if min_frac > max_frac + 1e-12 {
        return 0.0;
    }
    let raw = if normalize_sleeve(sleeve) == SLEEVE_FAST {
        FAST_SLEEVE_TARGET_FRAC
    } else {
        CORE_SLEEVE_TARGET_FRAC
    };
    raw.max(min_frac).min(max_frac)
}

pub fn prior_size_factor(score: f64) -> f64 {
    if !score.is_finite() {
        return 1.0;
    }
    (1.0 + 0.35 * score.clamp(-1.0, 1.0)).clamp(0.65, 1.35)
}

pub fn merge_cost_basis(
    prev_qty: f64,
    prev_anchor_px_usd: f64,
    add_qty: f64,
    add_px_usd: f64,
) -> f64 {
    let q0 = if prev_qty.is_finite() && prev_qty > 0.0 {
        prev_qty
    } else {
        0.0
    };
    let q1 = if add_qty.is_finite() && add_qty > 0.0 {
        add_qty
    } else {
        0.0
    };
    if q1 <= 1e-12 {
        return prev_anchor_px_usd;
    }
    if !(add_px_usd.is_finite() && add_px_usd > 0.0) {
        return prev_anchor_px_usd;
    }
    if q0 <= 1e-12 || !(prev_anchor_px_usd.is_finite() && prev_anchor_px_usd > 0.0) {
        return add_px_usd;
    }
    (q0 * prev_anchor_px_usd + q1 * add_px_usd) / (q0 + q1)
}

pub fn fast_candidate_score(
    dec: &ArasCoreSymbolDecision,
    q: &QuantSnapshot,
    prior_score: f64,
) -> Option<f64> {
    if !(dec.q50_24h.is_finite() && q.atr_14_bps > 0) {
        return None;
    }
    let cost_bps = SPOT_ROUNDTRIP_FEE_BPS as f64 + dec.spread_bps.max(0.0);
    let edge_bps = dec.q50_24h * 10_000.0 - cost_bps;
    if edge_bps <= 0.0 {
        return None;
    }
    let fast_mom = q.mom_1h_bps as f64 + 0.5 * q.mom_15m_bps as f64;
    let trend_4h = q.trend_4h_bps as f64;
    if fast_mom <= 0.0 && trend_4h <= 0.0 {
        return None;
    }
    if q.rsi_14 > 84.0 {
        return None;
    }
    let mom_norm = ((fast_mom + 0.5 * trend_4h) / (q.atr_14_bps as f64 * 2.0)).clamp(-3.0, 3.0);
    let edge_norm = (edge_bps / 50.0).clamp(-3.0, 6.0);
    let score = 0.50 * mom_norm
        + 0.30 * edge_norm
        + 0.20 * dec.relative_strength_rank.clamp(-2.0, 2.0)
        - 0.60 * dec.p_dd_24h.max(0.0)
        + 0.25 * prior_score.clamp(-1.0, 1.0);
    Some(score)
}

pub fn core_candidate_score(
    dec: &ArasCoreSymbolDecision,
    q: &QuantSnapshot,
    prior_score: f64,
) -> Option<f64> {
    if !(dec.q50_24h.is_finite() && q.atr_14_bps > 0) {
        return None;
    }
    let cost_bps = SPOT_ROUNDTRIP_FEE_BPS as f64 + dec.spread_bps.max(0.0);
    let edge_bps = dec.q50_24h * 10_000.0 - cost_bps;
    if edge_bps <= 0.0 {
        return None;
    }
    if q.trend_1d_bps <= 0 || q.trend_4h_bps < -30 {
        return None;
    }
    let trend_norm =
        ((q.trend_1d_bps as f64 + 0.5 * q.trend_4h_bps as f64) / (q.atr_14_bps as f64 * 3.0))
            .clamp(-3.0, 3.0);
    let edge_norm = (edge_bps / 50.0).clamp(-3.0, 6.0);
    let quality = (1.0 - (q.atr_14_bps as f64 / 500.0)).clamp(0.0, 1.0);
    let score = 0.50 * trend_norm
        + 0.30 * edge_norm
        + 0.15 * dec.relative_strength_rank.clamp(-2.0, 2.0)
        + 0.15 * quality
        - 0.50 * dec.p_dd_24h.max(0.0)
        + 0.25 * prior_score.clamp(-1.0, 1.0);
    Some(score)
}

/// Selects fresh-entry buy intents split systematically into core (few large) and fast
/// (more small) sleeves, honoring Aras Core positive-raw-target eligibility, exclusions, and
/// learned coin priors. Returns pinned-first then score-descending intents.
pub fn select_sleeve_intents(
    decisions: &[ArasCoreSymbolDecision],
    quants: &HashMap<String, QuantSnapshot>,
    learning: &CoinLearningBook,
    exclude: &HashSet<String>,
    pinned: &HashSet<String>,
    existing_core: usize,
    existing_fast: usize,
) -> Vec<SleeveBuyIntent> {
    let rem_core = CORE_SLEEVE_SLOTS.saturating_sub(existing_core);
    let rem_fast = FAST_SLEEVE_SLOTS.saturating_sub(existing_fast);
    if rem_core == 0 && rem_fast == 0 {
        return Vec::new();
    }
    let mut core_pool: Vec<SleeveBuyIntent> = Vec::new();
    let mut fast_pool: Vec<SleeveBuyIntent> = Vec::new();
    for dec in decisions {
        let sym = dec.symbol.to_ascii_uppercase();
        if exclude.contains(&sym) || dec.raw_target_weight <= 1e-9 {
            continue;
        }
        if matches!(
            dec.blocked_reason.as_deref(),
            Some("aras_core_untrained")
                | Some("warming_up_causal_features")
                | Some("adverse_entry_spike_guard")
                | Some("liquidity_spread_cap")
                | Some("whipsaw_reentry_cooldown")
                | Some("insufficient_q50_edge_over_cost")
                | Some("min_hold_stability_guard")
        ) {
            continue;
        }
        let Some(q) = quants.get(&sym) else {
            continue;
        };
        let is_pinned = pinned.contains(&sym);
        let prior_core = learning.prior_for(&sym, SLEEVE_CORE);
        if let Some(score) = core_candidate_score(dec, q, prior_core.score) {
            core_pool.push(SleeveBuyIntent {
                symbol: sym.clone(),
                sleeve: SLEEVE_CORE,
                score,
                pinned: is_pinned,
                prior: prior_core.clone(),
                rationale: format!(
                    "Core hold candidate: 24h q50 {:+.2}%, 1d trend {:+} bps, 4h {:+} bps, RS {:+.2}, dd hazard {:.0}%, learned prior {:+.2} ({})",
                    dec.q50_24h * 100.0,
                    q.trend_1d_bps,
                    q.trend_4h_bps,
                    dec.relative_strength_rank,
                    dec.p_dd_24h * 100.0,
                    prior_core.score,
                    prior_core.samples
                ),
            });
        }
        let prior_fast = learning.prior_for(&sym, SLEEVE_FAST);
        if let Some(score) = fast_candidate_score(dec, q, prior_fast.score) {
            fast_pool.push(SleeveBuyIntent {
                symbol: sym,
                sleeve: SLEEVE_FAST,
                score,
                pinned: is_pinned,
                prior: prior_fast.clone(),
                rationale: format!(
                    "Fast-mover candidate: 1h mom {:+} bps, 4h {:+} bps, ATR {} bps, 24h q50 {:+.2}%, learned prior {:+.2} ({})",
                    q.mom_1h_bps,
                    q.trend_4h_bps,
                    q.atr_14_bps,
                    dec.q50_24h * 100.0,
                    prior_fast.score,
                    prior_fast.samples
                ),
            });
        }
    }
    let sort_pool = |pool: &mut Vec<SleeveBuyIntent>| {
        pool.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
    };
    sort_pool(&mut core_pool);
    sort_pool(&mut fast_pool);
    let mut chosen: Vec<SleeveBuyIntent> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    for intent in core_pool {
        if chosen.len() >= rem_core {
            break;
        }
        if used.insert(intent.symbol.clone()) {
            chosen.push(intent);
        }
    }
    for intent in fast_pool {
        if chosen.iter().filter(|i| i.sleeve == SLEEVE_FAST).count() >= rem_fast {
            break;
        }
        if used.insert(intent.symbol.clone()) {
            chosen.push(intent);
        }
    }
    chosen.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    chosen
}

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

/// Converts Binance Spot `CandlePoint` history into unified causal `sbta_features::Bar` slices.
pub fn candles_to_aras_bars(candles: &[CandlePoint]) -> Vec<sbta_features::Bar> {
    candles
        .iter()
        .filter(|c| c.open > 0.0 && c.high > 0.0 && c.low > 0.0 && c.close > 0.0)
        .map(|c| sbta_features::Bar {
            open_time_ms: c.ts_ms,
            open: c.open,
            high: c.high,
            low: c.low,
            close: c.close,
            volume: c.volume.max(0.0),
        })
        .collect()
}

/// Maps 3B LLM News Radar severity strictly to an optional exposure caution cap `news_caution_cap`.
/// Only lowers target exposure `E` during severe bearish news — never raises risk and never
/// triggers automatic market sells.
pub fn compute_news_caution_cap(news_lookup: &HashMap<String, NewsSignal>) -> Option<f64> {
    let mut max_bearish_intensity: u8 = 0;
    for sig in news_lookup.values() {
        if sig.shariah_alert {
            continue;
        }
        if sig.direction.eq_ignore_ascii_case("bearish") {
            max_bearish_intensity = max_bearish_intensity.max(sig.intensity);
        }
    }
    if max_bearish_intensity >= 9 {
        Some(0.35)
    } else if max_bearish_intensity >= 7 {
        Some(0.60)
    } else {
        None
    }
}

/// Throttled autonomous Aras Core self-diagnosis & strict 4-control evolution scheduler
/// (runs at most once every 12 hours via `app_meta`, zero manual buttons).
pub fn maybe_run_aras_core_evolution(
    ledger: &LedgerDb,
    brain: &BrainEngine,
    bars_by_sym: &HashMap<String, Vec<sbta_features::Bar>>,
) -> Result<Option<String>, String> {
    const ARAS_CORE_EVOLVE_INTERVAL_SECS: i64 = 12 * 3600;
    let last_iso = ledger.get_meta("aras_core_last_evolve_iso", "");
    if !last_iso.trim().is_empty() {
        if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&last_iso) {
            let elapsed = Utc::now()
                .signed_duration_since(dt.with_timezone(&Utc))
                .num_seconds();
            if elapsed < ARAS_CORE_EVOLVE_INTERVAL_SECS {
                return Ok(None);
            }
        }
    }
    let res = brain.run_aras_core_evolution_pass(ledger, bars_by_sym)?;
    if res.is_some() {
        let _ = ledger.set_meta("aras_core_last_evolve_iso", &Utc::now().to_rfc3339());
    }
    Ok(res)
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
        let _ = Self::resolve_due_life_receipts(ledger, is_testnet).await;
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

    /// Resolves matured life-log decision receipts by appending realized `outcome` events.
    /// Shadow-first memory: never changes allocation, sizing, or execution gates.
    pub async fn resolve_due_life_receipts(ledger: &LedgerDb, is_testnet: bool) -> usize {
        let now_iso = Utc::now().to_rfc3339();
        let due = match ledger.list_due_life_receipts(&now_iso, 32) {
            Ok(v) if !v.is_empty() => v,
            _ => return 0,
        };
        let mut syms: Vec<String> = vec!["BTCUSDT".to_string()];
        for rec in &due {
            let s = rec.symbol.to_ascii_uppercase();
            if !s.is_empty() && !syms.contains(&s) {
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
        let mut resolved_cnt = 0usize;
        for rec in due {
            let Some(&exit_px) = px_map.get(&rec.symbol.to_ascii_uppercase()) else {
                continue;
            };
            if rec.price_usd <= 0.0 || exit_px <= 0.0 {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&rec.payload_json) else {
                continue;
            };
            let shadow_action = parsed
                .get("shadow_action")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let holding = parsed
                .pointer("/seen/holding")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let btc_entry_px = parsed
                .pointer("/seen/btc_price_usd")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let Some(comp) = crate::life_log::compute_outcome(
                &rec.action,
                shadow_action.as_deref(),
                holding,
                rec.price_usd,
                exit_px,
                btc_entry_px,
                btc_exit_px,
            ) else {
                continue;
            };
            let late_by_sec = chrono::DateTime::parse_from_rfc3339(&rec.due_iso)
                .map(|d| (Utc::now() - d.with_timezone(&Utc)).num_seconds().max(0))
                .unwrap_or(0);
            let ev = outcome_event(
                &rec,
                &comp,
                &Utc::now().to_rfc3339(),
                exit_px,
                late_by_sec,
            );
            if ledger.append_life_log(&ev).is_ok() {
                resolved_cnt += 1;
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
        let (final_weights, final_hyps, mut report) = tokio::task::spawn_blocking(move || {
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

        if report.promoted {
            let live_path = default_live_jepa_path();
            match save_jepa_atomic(&final_weights, &live_path) {
                Ok(_) => {
                    brain.reload_jepa_weights(final_weights, live_path);
                    for h in &final_hyps {
                        let _ = ledger.upsert_jepa_hypothesis(h);
                    }
                    let _ = ledger.set_meta("jepa_last_persist_error", "");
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
                Err(e) => {
                    // Fail closed: never reload, record a promotion, or report success when the
                    // new checkpoint could not be persisted atomically. The old live checkpoint
                    // remains active and `.prev` is untouched.
                    report.promoted = false;
                    report.ok = false;
                    report.summary_note = format!(
                        "Promotion aborted: shadow-verified checkpoint could not be persisted atomically ({e}); previous active checkpoint retained."
                    );
                    let _ = ledger.set_meta("jepa_last_persist_error", &e);
                    let _ = ledger.insert_jepa_evolution_log(&report);
                    return Err(format!("JEPA promotion persistence failed: {e}"));
                }
            }
        }
        let _ = ledger.insert_jepa_evolution_log(&report);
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
        brain.emit_live_stage(
            "syncing_market",
            "Syncing Market",
            "Refreshing live Binance Spot prices and balances.",
            1,
        );
        let synced_tickers = Self::sync_account_now(ledger, &ak, &sk, is_testnet, usd_to_aed)
            .await
            .unwrap_or_default();
        let _ = Self::resolve_due_jepa_episodes(ledger, brain, is_testnet).await;

        let (green_coins, red_set, excluded_list, pinned_list, total_shariah_green_count) =
            Self::resolve_candidate_universe(ledger, &ai_mode);
        brain.emit_live_stage(
            "screening_shariah",
            "Checking Shariah Gate",
            &format!(
                "Verified {} compliant coins ({} excluded pre-trade).",
                green_coins.len(),
                red_set.len() + excluded_list.len()
            ),
            2,
        );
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
                    let (bars_1h, bars_1m) = tokio::join!(
                        fetch_spot_klines_1h(&s_owned, 540, is_testnet),
                        fetch_spot_klines_interval_before(&s_owned, "1m", 16, None, is_testnet),
                    );
                    (s_owned, bars_1h, bars_1m)
                } else {
                    let bars_1h = fetch_spot_klines_1h(&s_owned, 540, is_testnet).await;
                    (s_owned, bars_1h, Vec::new())
                }
            });
        }
        // Fetch live sanitized News Radar concurrently while kline HTTP requests are in flight
        let news = brain.get_live_news_feed(ledger, false).await;
        let mut fetched_kline_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        let mut candles_1m_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
        while let Some(res) = kline_jobs.join_next().await {
            if let Ok((s_owned, bars_1h, bars_1m)) = res {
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
                    "news_cls_v2:{}:{}",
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

        // Dynamic autonomous risk calibration (CMM runtime vetoing retired in v3.3.0; Aras Core unifies allocation)
        let empty_cmm_lookup: HashMap<String, CmmStepSignal> = HashMap::new();
        let autonomous_cal = calibrate_from_cycle_data(
            ledger,
            vault,
            &profile.execution_mode,
            total_shariah_green_count.max(green_coins.len()),
            &candles_1h_map,
            &news.items,
            &empty_cmm_lookup,
            usd_to_aed,
        );
        brain.sync_aras_operational_memory(ledger, vault, &autonomous_cal);

        // Step 2 shadow bridge (CMM): real CMM step signals + in-memory calibration preview.
        // Shadow-only: `autonomous_cal`, `active_*`, `aras_constraints`, sizing, and orders
        // above/below remain driven exclusively by the live empty CMM map until approved.
        let cmm_shadow_lookup = collect_live_cmm_signals(
            ledger,
            brain,
            &candles_1h_map,
            &btc_candles_1h,
            cmm_trained,
        );
        let cmm_shadow_eval = if cmm_shadow_lookup.is_empty() {
            None
        } else {
            let preview_cal = preview_calibration_from_cycle_data(
                ledger,
                vault,
                &profile.execution_mode,
                total_shariah_green_count.max(green_coins.len()),
                &candles_1h_map,
                &news.items,
                &cmm_shadow_lookup,
                usd_to_aed,
                Utc::now(),
            );
            Some(evaluate_cmm_shadow_calibration(
                &autonomous_cal,
                &preview_cal,
                &cmm_shadow_lookup,
            ))
        };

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

        // Read synced portfolio balances and compute P0-5 flow-free daily loss & active drawdown stops.
        let (acct_snap_now, held_usd_map) =
            read_synced_account_snapshot(ledger, true, usd_to_aed);
        let total_eq_usd = acct_snap_now.total_usd.max(1.0);
        let mut free_cash_usd = acct_snap_now.free_cash_usd.max(0.0);
        let free_cash_frac = (free_cash_usd / total_eq_usd).clamp(0.0, 1.0);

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

        // P1-4: Surface any LLM Shariah headline review alert (never triggers automatic market sells).
        for (sym, n) in &news_lookup {
            if headline_mentions_symbol(sym, &n.headline) && n.shariah_alert {
                let alert_msg = format!(
                    "News headline on {sym} flagged for Shariah review: \"{}\". {} No automatic market sell was placed; please review in Shariah & News.",
                    n.headline.trim(),
                    n.reasoning.trim()
                );
                let _ = ledger.insert_dedup_notification(
                    "news_shariah_review",
                    "warn",
                    "Important: Shariah news headline requires review",
                    &alert_msg,
                    12 * 3600,
                );
            }
        }

        // Build unified Aras Core inputs (bar panel, managed weights, P0 hard filter maps).
        let aras_bars: HashMap<String, Vec<sbta_features::Bar>> = candles_1h_map
            .iter()
            .map(|(sym, c1h)| (sym.clone(), candles_to_aras_bars(c1h)))
            .collect();

        let all_live_positions = ledger.list_positions().unwrap_or_default();
        let pos_lookup: HashMap<String, _> = all_live_positions
            .iter()
            .map(|p| (p.symbol.to_ascii_uppercase(), p.clone()))
            .collect();
        let green_set: HashSet<String> = green_coins.iter().cloned().collect();
        let pinned_set: HashSet<String> = pinned_list.iter().cloned().collect();

        let mut universe_syms: HashSet<String> = aras_bars.keys().cloned().collect();
        for sym in pos_lookup.keys() {
            universe_syms.insert(sym.clone());
        }

        let mut current_weights: HashMap<String, f64> = HashMap::new();
        let mut shariah_green_map: HashMap<String, bool> = HashMap::new();
        let mut managed_allowed_map: HashMap<String, bool> = HashMap::new();

        for sym in &universe_syms {
            let pos_opt = pos_lookup.get(sym);
            let is_red = red_set.contains(sym)
                || pos_opt
                    .map(|p| p.halal_status.eq_ignore_ascii_case("RED"))
                    .unwrap_or(false);
            let is_green = !is_red && !excluded_set.contains(sym) && green_set.contains(sym);
            shariah_green_map.insert(sym.clone(), is_green);

            if let Some(pos) = pos_opt.filter(|p| p.qty_sats > 0) {
                let qty = (pos.qty_sats as f64) / 100_000_000.0;
                let cur_px = ticker_map
                    .get(sym)
                    .map(|x| x.0)
                    .filter(|p| *p > 0.0)
                    .unwrap_or_else(|| {
                        (pos.market_price_subfils.max(0) as f64) / (usd_to_aed * 10_000.0)
                    });
                let val_usd = qty * cur_px;
                let meta_opt = ledger.get_position_meta(sym).ok().flatten();
                let managed_ok = !is_red
                    && val_usd >= MIN_TRADE_USD
                    && should_manage_holding(profile.manage_existing_holdings, meta_opt.as_ref());
                let sellable_qty = if managed_ok {
                    capped_sellable_qty(qty, profile.manage_existing_holdings, meta_opt.as_ref())
                } else {
                    0.0
                };
                // Unmanaged pre-existing holdings and RED positions keep weight 0.0 in the allocator
                // so Aras Core never schedules an automatic liquidation on them.
                let managed_w = if managed_ok && sellable_qty > 1e-10 {
                    ((sellable_qty * cur_px) / total_eq_usd).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                current_weights.insert(sym.clone(), managed_w);
                managed_allowed_map.insert(sym.clone(), managed_ok || (val_usd < MIN_TRADE_USD && is_green));
            } else {
                current_weights.insert(sym.clone(), 0.0);
                managed_allowed_map.insert(sym.clone(), is_green);
            }
        }

        let aras_constraints = HardRiskConstraints {
            max_coin_pct: (active_max_coin_pct / 100.0).clamp(0.02, 0.50),
            user_reserve_floor: (active_reserve_floor_pct / 100.0).clamp(0.0, 0.90),
            daily_loss_stop_hit: daily_stop_hit,
            drawdown_pause_hit: dd_pause_hit,
            fee_bps_roundtrip: SPOT_ROUNDTRIP_FEE_BPS as f64,
            total_equity_usd: total_eq_usd,
            min_order_usd: MIN_TRADE_USD,
        };
        // Severe bearish news from News Radar lowers target exposure E only; never raises risk or auto-sells.
        let news_caution_cap = compute_news_caution_cap(&news_lookup);
        {
            let mut active_shocks = 0usize;
            let mut max_int: u8 = 0;
            let mut top_hl = String::new();
            let mut max_decay_hrs: f64 = 0.0;
            for sig in news_lookup.values() {
                let inten = sig.intensity.min(10);
                if inten >= 5 {
                    active_shocks += 1;
                }
                if inten >= max_int {
                    max_int = inten;
                    top_hl = sig.headline.clone();
                    max_decay_hrs = f64::from(sig.decay_hours);
                }
            }
            let (posture, label) = if max_int >= 9 {
                ("protective", format!("Protective Shield · Intensity {max_int}/10"))
            } else if news_caution_cap.is_some() || max_int >= 7 {
                ("caution", format!("Caution Active · Intensity {max_int}/10"))
            } else {
                ("calm", format!("Calm · {active_shocks} elevated signals"))
            };
            let decays_at_iso = if max_int >= 5 && max_decay_hrs > 0.1 {
                let matched_ts = news
                    .items
                    .iter()
                    .find(|it| it.title == top_hl)
                    .and_then(|it| chrono::DateTime::parse_from_rfc3339(it.ts_iso.trim()).ok())
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or_else(Utc::now);
                let target = matched_ts + chrono::Duration::minutes((max_decay_hrs * 60.0) as i64);
                if target > Utc::now() {
                    target.to_rfc3339()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            brain.update_news_shield(crate::brain::NewsShieldSummary {
                posture: posture.to_string(),
                label,
                active_shock_count: active_shocks,
                max_intensity: max_int,
                exposure_cap_pct: news_caution_cap.map(|c| (c * 1000.0).round() / 10.0),
                top_headline: crate::brain::clean_ambient_prose(&top_hl),
                decays_at_iso,
                total_scored_count: news_lookup.len(),
            });
        }

        brain.emit_live_stage(
            "scoring_portfolio",
            "Scoring Portfolio",
            &format!(
                "Evaluating {} Halal coins for ${:.0} account.",
                aras_bars.len(),
                total_eq_usd
            ),
            3,
        );

        // Single unified Aras Core portfolio allocation (capital-aware + persistent online learning).
        let aras_decision = brain.step_aras_core_allocation_persisted(
            ledger,
            &aras_bars,
            &current_weights,
            free_cash_frac,
            &aras_constraints,
            news_caution_cap,
            Some(&shariah_green_map),
            Some(&managed_allowed_map),
        );
        let live_postures = crate::brain::build_coin_postures_from_allocation(
            &aras_decision,
            Some(&red_set),
            Some(&shariah_green_map),
        );
        brain.update_coin_postures(live_postures);

        // Step 2 shadow bridge (GP/QD archive): archived champions evaluated as shadow
        // expert sleeves on the same causal features, logged append-only. Read-only with
        // respect to `aras_decision`, target weights, sizing, risk gates, and orders.
        let gp_qd_shadow_eval = evaluate_live_gp_qd_shadow(
            ledger,
            brain,
            &aras_decision,
            &candles_1h_map,
            &btc_candles_1h,
            &news_lookup,
            &cmm_shadow_lookup,
        );
        {
            let cycle_id = format!("cycle-{}-{}", cycles, now_iso);
            if let Some(ev) = shadow_bridge_event(
                &now_iso,
                &cycle_id,
                cmm_shadow_eval.as_ref(),
                gp_qd_shadow_eval.as_ref(),
            ) {
                let _ = ledger.append_life_log(&ev);
            }
        }

        // Record live 4h Aras Core prediction receipts into `jepa_efference_episodes`
        // (strictly throttled per coin per hour) so Open Prediction Receipts grade against real outcomes.
        // Every receipt stores its causal observation vector and JEPA counterfactual branches so
        // post-mortems and replay training have reproducible provenance (no empty placeholders).
        {
            let now_dt = Utc::now();
            let due_4h = (now_dt + chrono::Duration::hours(4)).to_rfc3339();
            let reg_idx = aras_decision.predicted_regime.index() as i64;
            let reg_lbl = aras_decision.predicted_regime.label().to_string();
            let active_jepa_hyps: Vec<CausalHypothesis> = ledger
                .list_jepa_hypotheses(32)
                .unwrap_or_default()
                .into_iter()
                .filter(|h| h.status == "active" && h.is_domain_valid())
                .collect();
            let max_coin_alloc_bps =
                (aras_constraints.max_coin_pct.clamp(0.0, 1.0) * 10_000.0).round() as i64;
            let mut logged_receipts = 0usize;
            for dec in &aras_decision.decisions {
                if logged_receipts >= 6 {
                    break;
                }
                if !shariah_green_map.get(&dec.symbol).copied().unwrap_or(false) {
                    continue;
                }
                if dec.blocked_reason.as_deref() == Some("warming_up_causal_features") {
                    continue;
                }
                let entry_px = ticker_map
                    .get(&dec.symbol)
                    .map(|x| x.0)
                    .unwrap_or(0.0);
                if entry_px <= 0.0 || btc_px <= 0.0 {
                    continue;
                }
                // A receipt is only reproducible when its causal input bars exist.
                let Some(bars_1h) = candles_1h_map.get(&dec.symbol) else {
                    continue;
                };
                if bars_1h.len() < 16 || btc_candles_1h.len() < 5 {
                    continue;
                }
                let action_code = canonical_episode_action(
                    dec.should_trade,
                    dec.trade_delta,
                    dec.executable_weight,
                    dec.current_weight,
                );
                if ledger.has_recent_jepa_episode(&dec.symbol, action_code, 3_600) {
                    continue;
                }
                let news_sig = news_lookup.get(&dec.symbol);
                // Steps (or warm-starts) the JEPA recurrent state once per new 1h bar and returns
                // the causal observation vector plus the latent used for the counterfactual plan.
                let Some((obs_vec, z_t)) = brain.step_jepa_symbol_bars(
                    ledger,
                    &dec.symbol,
                    bars_1h,
                    &btc_candles_1h,
                    news_sig,
                    None,
                ) else {
                    continue;
                };
                let Ok(obs_json) = serde_json::to_string(&obs_vec.to_vec()) else {
                    continue;
                };
                let Some(cf) = brain.plan_jepa_counterfactual(
                    &dec.symbol,
                    &obs_vec,
                    &z_t,
                    dec.current_weight > 0.005,
                    (dec.current_weight.clamp(0.0, 1.0) * 10_000.0).round() as i64,
                    max_coin_alloc_bps,
                    compute_atr_bps(bars_1h),
                    &active_jepa_hyps,
                ) else {
                    continue;
                };
                let Ok(branches_json) = serde_json::to_string(&cf.branches) else {
                    continue;
                };
                let ep = crate::ledger::NewJepaEfferenceEpisode {
                    committed_iso: now_iso.clone(),
                    due_iso: due_4h.clone(),
                    symbol: dec.symbol.clone(),
                    horizon_sec: 14_400,
                    horizon_hours: 4,
                    chosen_action: action_code.to_string(),
                    entry_px_usd: entry_px,
                    btc_entry_px_usd: btc_px,
                    obs_json,
                    regime_idx: reg_idx,
                    regime_label: reg_lbl.clone(),
                    pred_ret_bps: (dec.q50_24h * 10_000.0).round() as i64,
                    pred_dd_bps: (dec.p_dd_24h * 10_000.0).round() as i64,
                    pred_sigma_bps: (dec.realized_vol_24h * 24.0_f64.sqrt() * 10_000.0).round() as i64,
                    branches_json,
                };
                if ledger.insert_jepa_efference_episode(&ep).is_ok() {
                    logged_receipts += 1;
                }
            }
        }

        let mut cycle_blocks: HashMap<String, String> = HashMap::new();
        for dec in &aras_decision.decisions {
            if !dec.should_trade {
                if let Some(ref reason) = dec.blocked_reason {
                    cycle_blocks.insert(dec.symbol.clone(), reason.clone());
                }
            }
        }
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

        // Strict fail-closed execution gate: advisory, paused, or read-only/unverified keys NEVER place orders.
        let has_trade_capable_key = vault
            .get_trade_capable_binance_credentials_for_mode(is_testnet)
            .ok()
            .flatten()
            .is_some();
        let execution_armed =
            profile.onboarding_completed && !profile.bot_paused && !is_advisory && has_trade_capable_key;

        // Append one causal decision receipt per symbol to the unified append-only life log.
        // Shadow-only: JEPA scores HOLD/SELL/BUY deterministically from the current latent state;
        // this never changes Aras Core's chosen action, sizing, risk gates, or execution.
        {
            let jepa_weights = brain.jepa_weights_snapshot();
            let model_version = format!(
                "aras_core.gen{}.jepa.gen{}.shadow.v1",
                aras_decision.generation, jepa_weights.generation
            );
            let due_iso_life = (Utc::now()
                + chrono::Duration::seconds(LIFE_LOG_RECEIPT_HORIZON_SEC as i64))
            .to_rfc3339();
            let cycle_id = format!("cycle-{}-{}", cycles, now_iso);
            for dec in &aras_decision.decisions {
                let chosen = chosen_three_action(dec.should_trade, dec.trade_delta);
                if ledger.has_recent_life_receipt(
                    &dec.symbol,
                    chosen.code(),
                    LIFE_LOG_RECEIPT_THROTTLE_SECS,
                ) {
                    continue;
                }
                let holding = dec.current_weight > 0.005;
                let entry_px = ticker_map.get(&dec.symbol).map(|x| x.0).unwrap_or(0.0);
                let news_seen = news_lookup.get(&dec.symbol).map(|n| {
                    serde_json::json!({
                        "news_type": n.news_type,
                        "intensity": n.intensity,
                        "decay_hours": n.decay_hours,
                        "direction": n.direction,
                        "action_bias": n.action_bias,
                        "shariah_alert": n.shariah_alert,
                    })
                });
                let mut seen = serde_json::json!({
                    "price_usd": entry_px,
                    "btc_price_usd": btc_px,
                    "holding": holding,
                    "current_weight": dec.current_weight,
                    "raw_target_weight": dec.raw_target_weight,
                    "executable_weight": dec.executable_weight,
                    "q50_24h": dec.q50_24h,
                    "q10_24h": dec.q10_24h,
                    "q90_24h": dec.q90_24h,
                    "p_dd_24h": dec.p_dd_24h,
                    "relative_strength_rank": dec.relative_strength_rank,
                    "realized_vol_24h": dec.realized_vol_24h,
                    "spread_bps": dec.spread_bps,
                    "exposure_governor": aras_decision.exposure_governor,
                    "cash_weight": aras_decision.cash_weight,
                    "free_cash_frac": aras_decision.free_cash_frac,
                    "market_dd_hazard_ema": aras_decision.market_dd_hazard_ema,
                    "regime": aras_decision.predicted_regime.label(),
                    "regime_probs": aras_decision.regime_probs,
                    "news": news_seen,
                });
                let mut scores: Option<ThreeActionScore> = None;
                if entry_px > 0.0 {
                    if let Some(bars_1h) = candles_1h_map.get(&dec.symbol) {
                        if bars_1h.len() >= 16 && btc_candles_1h.len() >= 5 {
                            if let Some((obs_vec, z_t)) = brain.step_jepa_symbol_bars(
                                ledger,
                                &dec.symbol,
                                bars_1h,
                                &btc_candles_1h,
                                news_lookup.get(&dec.symbol),
                                None,
                            ) {
                                if let Some(obj) = seen.as_object_mut() {
                                    obj.insert(
                                        "jepa_obs".to_string(),
                                        serde_json::json!(obs_vec.to_vec()),
                                    );
                                    if let Some(last) = bars_1h.last() {
                                        obj.insert(
                                            "bars_last_ts_ms".to_string(),
                                            serde_json::json!(last.ts_ms),
                                        );
                                    }
                                }
                                scores = Some(score_three_actions(
                                    &jepa_weights,
                                    &z_t,
                                    LIFE_LOG_RECEIPT_HORIZON_SEC,
                                    holding,
                                ));
                            }
                        }
                    }
                }
                let size_usd = if dec.should_trade {
                    dec.trade_delta.abs() * total_eq_usd
                } else {
                    0.0
                };
                let draft = ReceiptDraft {
                    symbol: &dec.symbol,
                    cycle_id: &cycle_id,
                    ts_iso: &now_iso,
                    due_iso: &due_iso_life,
                    model_version: &model_version,
                    chosen,
                    chosen_action_code: canonical_episode_action(
                        dec.should_trade,
                        dec.trade_delta,
                        dec.executable_weight,
                        dec.current_weight,
                    ),
                    scores,
                    entry_px_usd: entry_px,
                    size_usd,
                    size_weight_delta: dec.trade_delta,
                    execution_armed,
                    blocked_reason: dec.blocked_reason.as_deref(),
                    rationale: &dec.rationale,
                    seen,
                };
                let _ = ledger.append_life_log(&receipt_event(&draft));
            }
        }

        let mut any_order_placed = false;

        if execution_armed {
            if !aras_decision.executable_trades.is_empty() {
                brain.emit_live_stage(
                    "executing_spot",
                    "Executing 1x Spot",
                    &format!(
                        "Staging {} compliant 1x Spot order(s).",
                        aras_decision.executable_trades.len()
                    ),
                    5,
                );
            }
            let mut exited_this_cycle: HashSet<String> = HashSet::new();

            // Phase A (P0-2): NEVER auto-market-sell pre-existing RED coins autonomously.
            // Block all new buys into RED coins and emit a deduped review notification only.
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

            let now_dt = Utc::now();
            let hard_risk_stop = daily_stop_hit || dd_pause_hit;
            let mut meta_by_sym: HashMap<String, PositionMetaRow> = HashMap::new();
            for pos in &all_live_positions {
                let sym = pos.symbol.to_ascii_uppercase();
                if let Ok(Some(m)) = ledger.get_position_meta(&sym) {
                    meta_by_sym.insert(sym, m);
                }
            }
            let decision_by_sym: HashMap<String, &ArasCoreSymbolDecision> = aras_decision
                .decisions
                .iter()
                .map(|d| (d.symbol.to_ascii_uppercase(), d))
                .collect();
            let coin_learning = ledger.coin_learning_book(240).unwrap_or_default();

            // Phase B (dual-sleeve hold policy): evaluate EVERY managed holding for the hard
            // protective stop and the approved day-6+ net (fees + spread) breakeven-or-profit
            // conclusion. Losing/early allocator trims & exits are blocked so the hard stop is
            // the only per-position loss exit; underwater holds may exceed 6 days.
            let mut sell_plans: Vec<HoldSellPlan> = Vec::new();
            for pos in &all_live_positions {
                let sym = pos.symbol.to_ascii_uppercase();
                if pos.qty_sats <= 0 {
                    continue;
                }
                let Some(meta) = meta_by_sym.get(&sym) else {
                    continue;
                };
                if red_set.contains(&sym) || pos.halal_status.eq_ignore_ascii_case("RED") {
                    continue;
                }
                if !should_manage_holding(profile.manage_existing_holdings, Some(meta)) {
                    continue;
                }
                let free_qty = (pos.qty_sats as f64) / 100_000_000.0;
                let sellable_qty =
                    capped_sellable_qty(free_qty, profile.manage_existing_holdings, Some(meta));
                if sellable_qty <= 1e-10 {
                    continue;
                }
                let cur_px = ticker_map
                    .get(&sym)
                    .map(|x| x.0)
                    .filter(|p| *p > 0.0)
                    .unwrap_or_else(|| {
                        (pos.market_price_subfils.max(0) as f64) / (usd_to_aed * 10_000.0)
                    });
                if cur_px <= 0.0 {
                    continue;
                }
                let dec_opt = decision_by_sym.get(&sym);
                let spread_bps = dec_opt
                    .map(|d| d.spread_bps)
                    .unwrap_or(DEFAULT_SPREAD_BPS)
                    .max(0.0);
                let held_hours = held_hours_since_iso(&meta.opened_iso, now_dt);
                let allocator_wants_exit = dec_opt
                    .map(|d| d.trade_delta < -1e-6)
                    .unwrap_or(false);
                let non_green = !shariah_green_map.get(&sym).copied().unwrap_or(true);
                let decision = decide_managed_holding_exit(
                    meta.anchor_px_usd,
                    cur_px,
                    meta.stop_loss_bps,
                    spread_bps,
                    held_hours,
                    allocator_wants_exit,
                    hard_risk_stop,
                    non_green,
                );
                match decision {
                    ManagedExitDecision::Sell {
                        tag,
                        priority,
                        rationale,
                    } => {
                        sell_plans.push(HoldSellPlan {
                            symbol: sym,
                            rationale,
                            tag: tag.to_string(),
                            priority,
                            spread_bps,
                        });
                    }
                    ManagedExitDecision::Hold { reason } => {
                        if !reason.is_empty() {
                            cycle_blocks.insert(sym, reason);
                        }
                    }
                }
            }
            // Hard stops first, then portfolio risk stops, day-6 conclusions, and compliance exits.
            sell_plans.sort_by(|a, b| {
                a.priority
                    .cmp(&b.priority)
                    .then_with(|| a.symbol.cmp(&b.symbol))
            });

            for plan in sell_plans {
                let sym = plan.symbol.to_ascii_uppercase();
                if red_set.contains(&sym) {
                    continue;
                }
                let Some(pos) = pos_lookup.get(&sym) else {
                    continue;
                };
                if pos.qty_sats <= 0 || pos.halal_status.eq_ignore_ascii_case("RED") {
                    continue;
                }
                let free_qty = (pos.qty_sats as f64) / 100_000_000.0;
                let cur_px = ticker_map
                    .get(&sym)
                    .map(|x| x.0)
                    .filter(|p| *p > 0.0)
                    .unwrap_or_else(|| {
                        (pos.market_price_subfils.max(0) as f64) / (usd_to_aed * 10_000.0)
                    });
                if free_qty <= 0.0 || cur_px <= 0.0 {
                    continue;
                }
                // P0-2 hands-off invariant: strictly enforce managed eligibility and capped_sellable_qty.
                let meta_opt = ledger.get_position_meta(&sym).ok().flatten();
                let Some(meta) = meta_opt else {
                    continue;
                };
                if !should_manage_holding(profile.manage_existing_holdings, Some(&meta)) {
                    continue;
                }
                let sellable_qty =
                    capped_sellable_qty(free_qty, profile.manage_existing_holdings, Some(&meta));
                if sellable_qty <= 1e-10 {
                    continue;
                }
                let exec_sell_qty = sellable_qty;
                if exec_sell_qty * cur_px < MIN_TRADE_USD {
                    cycle_blocks.insert(
                        sym.clone(),
                        format!(
                            "Hold policy exit cash value ${:.2} is below ${MIN_TRADE_USD:.0} minimum; retained.",
                            exec_sell_qty * cur_px
                        ),
                    );
                    continue;
                }

                let cid = generate_client_order_id();
                match place_spot_order(
                    &ak,
                    &sk,
                    &sym,
                    "SELL",
                    None,
                    Some(exec_sell_qty),
                    &cid,
                    is_testnet,
                )
                .await
                {
                    Ok(rec) if rec.ok && rec.executed_qty > 0.0 => {
                        any_order_placed = true;
                        Self::bump_orders_executed(ledger);
                        free_cash_usd += rec.net_quote_qty;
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
                            &format!("{} (Order #{})", plan.rationale, rec.order_id),
                        );

                        let gross_bps = if meta.anchor_px_usd > 0.0 {
                            (((fill_px - meta.anchor_px_usd) / meta.anchor_px_usd) * 10_000.0)
                                .round() as i64
                        } else {
                            0
                        };
                        let realized_net_bps = spot_net_exit_bps(
                            meta.anchor_px_usd,
                            fill_px,
                            plan.spread_bps,
                        )
                        .map(|v| v.round() as i64)
                        .unwrap_or(gross_bps - SPOT_ROUNDTRIP_FEE_BPS);
                        let btc_beta_bps = if meta.entry_btc_px > 0.0 && btc_px > 0.0 {
                            (((btc_px - meta.entry_btc_px) / meta.entry_btc_px) * 10_000.0).round()
                                as i64
                        } else {
                            0
                        };
                        let sleeve = normalize_sleeve(&meta.sleeve);
                        let remaining_managed =
                            (meta.sbta_managed_qty - rec.executed_qty).max(0.0);
                        let full_exit = remaining_managed <= 1e-10 || free_qty <= rec.executed_qty + 1e-10;
                        if full_exit {
                            let _ = ledger.delete_position_meta(&sym);
                            meta_by_sym.remove(&sym);
                        } else {
                            let mut updated = meta.clone();
                            updated.sbta_managed_qty = remaining_managed;
                            updated.updated_iso = now_iso.clone();
                            let _ = ledger.upsert_position_meta(&updated);
                            meta_by_sym.insert(sym.clone(), updated);
                        }
                        if full_exit {
                            let (alpha_bps, verdict) =
                                compute_skill_alpha_bps(realized_net_bps, btc_beta_bps);
                            let lesson = format!(
                                "Aras Core Gen {} [{} sleeve] exited {} via {} ({:+} bps net vs {:+} bps BTC).",
                                aras_decision.generation,
                                sleeve,
                                sym,
                                plan.tag,
                                realized_net_bps,
                                btc_beta_bps
                            );
                            let _ = ledger.insert_trade_experience_tagged(
                                &sym,
                                aras_decision.predicted_regime.label(),
                                &format!("aras_core_gen_{}", aras_decision.generation),
                                sleeve,
                                &plan.tag,
                                realized_net_bps,
                                btc_beta_bps,
                                alpha_bps,
                                verdict,
                                &lesson,
                            );
                            exited_this_cycle.insert(sym.clone());
                            let cooldown_secs = if sleeve == SLEEVE_FAST {
                                3600
                            } else {
                                3 * 3600
                            };
                            let _ = ledger.set_symbol_cooldown(
                                &sym,
                                cooldown_secs,
                                &format!("Dual-sleeve {sleeve} exit: {}", plan.tag),
                            );
                        } else {
                            let _ = ledger.set_symbol_cooldown(
                                &sym,
                                2 * 3600,
                                "Aras Core target weight trim",
                            );
                        }
                        let action_code = if full_exit { "SPOT_SELL" } else { "SPOT_TRIM" };
                        let headline = if full_exit {
                            format!("Spot Sell {}", sym)
                        } else {
                            format!("Spot Trim {}", sym)
                        };
                        let _ = ledger.record_decision(
                            &sym,
                            action_code,
                            &profile.account_environment,
                            &headline,
                            &plan.rationale,
                            &format!(
                                "Filled {:.6} {} at ${:.4} via Aras Core Gen {} [{} sleeve, {}] ({:+} bps net after fees+spread).",
                                rec.executed_qty,
                                sym,
                                fill_px,
                                aras_decision.generation,
                                sleeve,
                                plan.tag,
                                realized_net_bps
                            ),
                            &format!(
                                "Portfolio target exposure set to {:.1}% (crash risk {:.0}%).",
                                aras_decision.exposure_governor * 100.0,
                                aras_decision.market_dd_hazard_ema * 100.0
                            ),
                            "1x Spot only; zero leverage; hands-off pre-existing holdings respected.",
                            "HALAL_PASS",
                            45,
                        );
                    }
                    Ok(_) => {
                        let _ = ledger.record_decision(
                            &sym,
                            "VETOED",
                            &profile.account_environment,
                            &format!("Spot Sell {} Returned Zero Fill", sym),
                            &plan.rationale,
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
                            &format!("Spot Sell {} Order Error", sym),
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


            // Phase C (dual-sleeve systematic entries): each cycle ranks eligible Aras Core
            // candidates into core (few large hold tickets) vs fast (more small mover tickets),
            // sizing by capital, exposure governor, and learned coin priors.
            if !daily_stop_hit && !dd_pause_hit {
                let mut existing_core = 0usize;
                let mut existing_fast = 0usize;
                for (sym, m) in &meta_by_sym {
                    if exited_this_cycle.contains(sym) {
                        continue;
                    }
                    if !should_manage_holding(profile.manage_existing_holdings, Some(m)) {
                        continue;
                    }
                    if m.sbta_managed_qty <= 1e-10 {
                        continue;
                    }
                    let held_now = pos_lookup
                        .get(sym)
                        .map(|p| p.qty_sats > 0)
                        .unwrap_or(false);
                    if !held_now {
                        continue;
                    }
                    if m.sleeve.trim().eq_ignore_ascii_case(SLEEVE_FAST) {
                        existing_fast += 1;
                    } else {
                        existing_core += 1;
                    }
                }
                let mut sleeve_exclude: HashSet<String> = HashSet::new();
                for (sym, pos) in &pos_lookup {
                    if pos.qty_sats > 0 {
                        sleeve_exclude.insert(sym.to_ascii_uppercase());
                    }
                }
                for sym in &exited_this_cycle {
                    sleeve_exclude.insert(sym.to_ascii_uppercase());
                }
                for sym in &red_set {
                    sleeve_exclude.insert(sym.to_ascii_uppercase());
                }
                for sym in &excluded_set {
                    sleeve_exclude.insert(sym.to_ascii_uppercase());
                }
                for dec in &aras_decision.decisions {
                    let su = dec.symbol.to_ascii_uppercase();
                    if !green_set.contains(&su) {
                        sleeve_exclude.insert(su);
                    }
                }
                for sym in ledger.list_active_cooldown_symbols(now_dt) {
                    sleeve_exclude.insert(sym.to_ascii_uppercase());
                }
                let buy_intents = select_sleeve_intents(
                    &aras_decision.decisions,
                    &snap_lookup,
                    &coin_learning,
                    &sleeve_exclude,
                    &pinned_set,
                    existing_core,
                    existing_fast,
                );

                let mut new_entries_placed = 0usize;
                for intent in buy_intents {
                    if new_entries_placed >= MAX_NEW_ENTRIES_PER_CYCLE {
                        break;
                    }
                    let sym = intent.symbol.to_ascii_uppercase();
                    if red_set.contains(&sym) {
                        cycle_blocks.insert(
                            sym.clone(),
                            "Shariah RED veto (non-compliant)".to_string(),
                        );
                        continue;
                    }
                    if excluded_set.contains(&sym) {
                        cycle_blocks.insert(sym.clone(), "User-excluded coin".to_string());
                        continue;
                    }
                    if !green_set.contains(&sym) {
                        cycle_blocks.insert(
                            sym.clone(),
                            "Not in verified GREEN Shariah universe".to_string(),
                        );
                        continue;
                    }
                    if exited_this_cycle.contains(&sym) {
                        cycle_blocks
                            .insert(sym.clone(), "Exited earlier in this cycle".to_string());
                        continue;
                    }
                    if ledger.is_symbol_on_cooldown(&sym, now_dt) {
                        cycle_blocks
                            .insert(sym.clone(), "Active post-exit cooldown".to_string());
                        continue;
                    }

                    let snap_opt = snap_lookup.get(&sym);
                    let cur_px = ticker_map
                        .get(&sym)
                        .map(|x| x.0)
                        .filter(|p| *p > 0.0)
                        .or_else(|| snap_opt.map(|s| s.price))
                        .unwrap_or(0.0);
                    if cur_px <= 0.0 {
                        continue;
                    }
                    let chg24 = snap_opt.map(|s| s.change_24h_pct).unwrap_or(0.0);

                    // Layer 1 immutable Shariah Pre-Trade Veto
                    let veto = evaluate_pre_trade_veto(
                        &PreTradeVetoRequest {
                            symbol: sym.clone(),
                            side: "BUY".to_string(),
                            leverage: 1.0,
                            is_short: false,
                            uses_riba: false,
                            price_drop_24h_pct: chg24,
                        },
                        &red_set,
                    );
                    if !veto.allowed {
                        cycle_blocks
                            .insert(sym.clone(), format!("Pre-trade veto: {}", veto.reason));
                        continue;
                    }

                    // Capital-aware sleeve ticket scaled by equity, exposure governor, and learned prior.
                    let equity_frac = sleeve_target_fraction(
                        total_eq_usd,
                        MIN_TRADE_USD,
                        active_max_coin_pct / 100.0,
                        intent.sleeve,
                    );
                    if equity_frac <= 0.0 {
                        cycle_blocks.insert(
                            sym.clone(),
                            format!(
                                "{} sleeve target ${:.0} below exchange minimum/coin cap on ${:.0} equity",
                                intent.sleeve,
                                total_eq_usd * 0.015,
                                total_eq_usd
                            ),
                        );
                        continue;
                    }
                    let prior_factor = prior_size_factor(intent.prior.score);
                    let desired_usd = total_eq_usd
                        * equity_frac
                        * aras_decision.exposure_governor.clamp(0.0, 1.0)
                        * prior_factor;

                    // Enforce total per-coin ceiling (including pre-existing holdings) and reserve cash floor.
                    let already_held_usd = held_usd_map.get(&sym).copied().unwrap_or(0.0);
                    let max_coin_usd = total_eq_usd * (active_max_coin_pct / 100.0);
                    let room_usd = (max_coin_usd - already_held_usd).max(0.0);
                    let reserve_min_usd =
                        total_eq_usd * (active_reserve_floor_pct.clamp(0.0, 90.0) / 100.0);
                    let spendable = (free_cash_usd - reserve_min_usd).max(0.0);
                    let notional =
                        ((desired_usd.min(room_usd).min(spendable)) * 100.0).round() / 100.0;

                    if notional < MIN_TRADE_USD {
                        cycle_blocks.insert(
                            sym.clone(),
                            format!(
                                "{} sleeve order ${notional:.2} below ${MIN_TRADE_USD:.0} minimum / cash & cap room",
                                intent.sleeve
                            ),
                        );
                        continue;
                    }

                    let atr_bps = snap_opt.map(|s| s.atr_14_bps).unwrap_or(180);
                    let (sl_bps, tp_bps) = if intent.sleeve == SLEEVE_FAST {
                        let sl = (atr_bps * 3 / 2).clamp(120, 450);
                        (sl, (sl * 2).clamp(240, 900))
                    } else {
                        let sl = (atr_bps * 2).clamp(150, 600);
                        (sl, (sl * 2).clamp(300, 1400))
                    };
                    let rationale = format!(
                        "{} sleeve (score {:+.2}, learned prior {:+.2} from {} trades, size factor {:.2}): {}",
                        intent.sleeve,
                        intent.score,
                        intent.prior.score,
                        intent.prior.samples,
                        prior_factor,
                        intent.rationale
                    );
                    let cid = generate_client_order_id();
                    match place_spot_order(
                        &ak,
                        &sk,
                        &sym,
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
                                cur_px
                            };
                            let prev_live = pos_lookup
                                .get(&sym)
                                .map(|p| p.qty_sats > 0)
                                .unwrap_or(false);
                            let prev_meta = if prev_live {
                                meta_by_sym
                                    .get(&sym)
                                    .cloned()
                                    .or_else(|| ledger.get_position_meta(&sym).ok().flatten())
                            } else {
                                None
                            };
                            let prev_managed = prev_meta
                                .as_ref()
                                .map(|m| m.sbta_managed_qty.max(0.0))
                                .unwrap_or(0.0);
                            let prev_opted_in = prev_meta
                                .as_ref()
                                .map(|m| m.user_opted_in)
                                .unwrap_or(false);
                            let new_managed = prev_managed + rec.net_base_qty;
                            let anchor_px = prev_meta
                                .as_ref()
                                .map(|m| {
                                    merge_cost_basis(
                                        prev_managed,
                                        m.anchor_px_usd,
                                        rec.net_base_qty,
                                        fill_px,
                                    )
                                })
                                .unwrap_or(fill_px);
                            let peak_px = prev_meta
                                .as_ref()
                                .map(|m| m.peak_px_usd.max(fill_px))
                                .unwrap_or(fill_px);
                            let opened_iso = prev_meta
                                .as_ref()
                                .map(|m| m.opened_iso.clone())
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or_else(|| now_iso.clone());
                            let sleeve_saved = prev_meta
                                .as_ref()
                                .map(|m| m.sleeve.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| intent.sleeve.to_string());
                            let _ = ledger.record_executed_spot_buy(
                                &sym,
                                rec.net_base_qty,
                                rec.net_quote_qty,
                                rec.fee_quote_usd,
                                fill_px,
                                usd_to_aed,
                                sl_bps,
                                tp_bps,
                                &format!("{} (Order #{})", rationale, rec.order_id),
                            );
                            let next_up = if intent.sleeve == SLEEVE_FAST {
                                "Rotate to the next eligible fast-mover candidate on day-6 net breakeven/profit or hard stop."
                                    .to_string()
                            } else {
                                "Hold toward the day-6 net breakeven/profit conclusion; hard stop protects capital."
                                    .to_string()
                            };
                            let next_down = format!(
                                "Hard protective stop at -{} bps. Never time-sell at a loss; underwater positions may exceed 6 days.",
                                sl_bps
                            );
                            let meta_row = PositionMetaRow {
                                symbol: sym.clone(),
                                anchor_px_usd: anchor_px,
                                peak_px_usd: peak_px,
                                stop_loss_bps: sl_bps,
                                take_profit_bps: tp_bps,
                                scaled_half: false,
                                entry_btc_px: btc_px,
                                algo_family: format!("aras_core_gen_{}", aras_decision.generation),
                                news_regime: news_lookup
                                    .get(&sym)
                                    .map(|n| n.news_type.clone())
                                    .unwrap_or_else(|| "neutral_range".to_string()),
                                next_move_if_up: next_up,
                                next_move_if_down: next_down,
                                opened_iso,
                                updated_iso: now_iso.clone(),
                                sbta_managed_qty: new_managed,
                                user_opted_in: prev_opted_in,
                                sleeve: sleeve_saved,
                            };
                            let _ = ledger.upsert_position_meta(&meta_row);
                            meta_by_sym.insert(sym.clone(), meta_row);
                            let _ = ledger.record_decision(
                                &sym,
                                "SPOT_BUY",
                                &profile.account_environment,
                                &format!("Spot Buy {} ({})", sym, intent.sleeve),
                                &rationale,
                                &format!(
                                    "Filled {:.6} {} at ${:.4} (${:.2} notional) under Aras Core Gen {} [{} sleeve].",
                                    rec.net_base_qty,
                                    sym,
                                    fill_px,
                                    rec.net_quote_qty,
                                    aras_decision.generation,
                                    intent.sleeve
                                ),
                                &format!(
                                    "Target sleeve ticket ${:.2} ({:.2}% of equity), exposure governor {:.1}%, coin ceiling {:.1}%, cash floor {:.1}%, hard stop -{} bps.",
                                    desired_usd,
                                    equity_frac * 100.0,
                                    aras_decision.exposure_governor * 100.0,
                                    active_max_coin_pct,
                                    active_reserve_floor_pct,
                                    sl_bps
                                ),
                                "1x Halal Spot verified via live Shariah screening.",
                                "HALAL_PASS",
                                45,
                            );
                        }
                        Ok(_) => {
                            let _ = ledger.record_decision(
                                &sym,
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
                                &sym,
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
            }

            // Phase D: Re-sync live API balances right after order execution to guarantee 0.0000 match.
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
        }
        brain.replace_cycle_block_reasons(cycle_blocks);

        // Throttled autonomous Aras Core self-diagnosis & evolution journal pass (at most every 12h).
        let _ = maybe_run_aras_core_evolution(ledger, brain, &aras_bars);

        brain.refresh_live_context(ledger, vault, "spot_engine_cycle");
        let cash_pct_now = (aras_decision.cash_weight * 100.0).round();
        let cycle_summary = if any_order_placed {
            format!(
                "Executed 1x Spot update in {} regime ({cash_pct_now:.0}% liquid reserve).",
                aras_decision.predicted_regime.label()
            )
        } else if !execution_armed {
            format!(
                "Analyzed {} Halal coins cleanly ({cash_pct_now:.0}% target reserve, execution paused).",
                aras_decision.decisions.len()
            )
        } else {
            format!(
                "Held calmly across {} coins in {} ({cash_pct_now:.0}% liquid reserve).",
                aras_decision.decisions.len(),
                aras_decision.predicted_regime.label()
            )
        };
        brain.finish_live_stage(
            &cycle_summary,
            if any_order_placed { "trade" } else { "portfolio" },
            if any_order_placed {
                "1x Spot Trade Executed"
            } else {
                "Portfolio Cycle Evaluated"
            },
            if any_order_placed { "ok" } else { "hold" },
        );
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

        #[allow(dead_code)]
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

#[allow(dead_code)]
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

/// Step 2 shadow bridge (CMM): computes real causal CMM step signals on the cycle's closed
/// 1h bars using the bar-timestamp-dedup persistent CMM state. Shadow-only: the returned map
/// is used exclusively for read-only calibration preview and `life_log`, never for live caps.
fn collect_live_cmm_signals(
    ledger: &LedgerDb,
    brain: &BrainEngine,
    candles_1h_map: &HashMap<String, Vec<CandlePoint>>,
    btc_candles_1h: &[CandlePoint],
    cmm_trained: bool,
) -> HashMap<String, CmmStepSignal> {
    if !cmm_trained || btc_candles_1h.len() < 5 {
        return HashMap::new();
    }
    let mut syms: Vec<&String> = candles_1h_map.keys().collect();
    syms.sort();
    let mut out = HashMap::new();
    for sym in syms {
        let Some(bars) = candles_1h_map.get(sym) else {
            continue;
        };
        if bars.len() < 16 {
            continue;
        }
        let obs_seq = build_cmm_obs_seq(bars, btc_candles_1h);
        if obs_seq.is_empty() {
            continue;
        }
        let latest_bar_ts_ms = bars.last().map(|b| b.ts_ms).unwrap_or(0);
        if let Some(sig) =
            brain.step_cmm_symbol_bars_dedup(ledger, sym, &obs_seq, latest_bar_ts_ms)
        {
            if sig.trained {
                out.insert(sym.clone(), sig);
            }
        }
    }
    out
}

/// Step 2 shadow bridge (GP/QD): loads the archive read-only (via the existing ledger
/// loader) and evaluates archived champions as shadow expert sleeves on the cycle's causal
/// features. Returns `None` on empty/malformed archive or when no sleeve pick exists.
fn evaluate_live_gp_qd_shadow(
    ledger: &LedgerDb,
    brain: &BrainEngine,
    aras_decision: &ArasCoreAllocationDecision,
    candles_1h_map: &HashMap<String, Vec<CandlePoint>>,
    btc_candles_1h: &[CandlePoint],
    news_lookup: &HashMap<String, NewsSignal>,
    cmm_lookup: &HashMap<String, CmmStepSignal>,
) -> Option<GpQdShadowEvaluation> {
    let archive = ledger.load_evolution_archive().ok()?;
    if archive.niches.is_empty() {
        return None;
    }
    let mut holding_by_symbol: HashMap<String, bool> = HashMap::new();
    let mut chosen_by_symbol: HashMap<String, crate::jepa_core::ThreeAction> = HashMap::new();
    for dec in &aras_decision.decisions {
        holding_by_symbol.insert(dec.symbol.clone(), dec.current_weight > 0.005);
        chosen_by_symbol.insert(
            dec.symbol.clone(),
            chosen_three_action(dec.should_trade, dec.trade_delta),
        );
    }
    let mut syms: Vec<&String> = candles_1h_map.keys().collect();
    syms.sort();
    let bundles: Vec<CoinMarketBundle> = syms
        .into_iter()
        .filter_map(|sym| {
            let bars = candles_1h_map.get(sym)?;
            if bars.len() < 16 {
                return None;
            }
            let news_score = news_lookup
                .get(sym)
                .map(news_signal_to_score)
                .unwrap_or(0.0);
            Some(CoinMarketBundle {
                symbol: sym.clone(),
                horizon: "1h".to_string(),
                bars_1h: bars.clone(),
                bars_15m: Vec::new(),
                bars_4h: Vec::new(),
                btc_bars_1h: btc_candles_1h.to_vec(),
                news_sentiment_score: news_score,
                cmm_signal: cmm_lookup.get(sym).cloned(),
            })
        })
        .collect();
    if bundles.is_empty() {
        return None;
    }
    let stance_weights = brain.aras_core_status().online_stance_weights;
    let eval = evaluate_gp_qd_shadow_sleeves(
        &archive,
        &bundles,
        &holding_by_symbol,
        &chosen_by_symbol,
        stance_weights,
    );
    if eval.picks.is_empty() {
        None
    } else {
        Some(eval)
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

/// Maps an Aras Core allocation decision to the canonical `ActionPrimitive` code stored in
/// `jepa_efference_episodes.chosen_action`, so the resolver's `from_code` decoding is exact.
fn canonical_episode_action(
    should_trade: bool,
    trade_delta: f64,
    executable_weight: f64,
    current_weight: f64,
) -> &'static str {
    let action = if should_trade && trade_delta > 0.005 {
        if trade_delta >= 0.10 {
            ActionPrimitive::BuyFull
        } else {
            ActionPrimitive::BuySmall
        }
    } else if should_trade && trade_delta < -0.005 {
        if executable_weight <= 1e-6 {
            ActionPrimitive::ExitSpot
        } else {
            ActionPrimitive::Trim50
        }
    } else if current_weight > 0.005 {
        ActionPrimitive::Hold
    } else {
        ActionPrimitive::WaitCash
    };
    action.code()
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
    fn canonical_episode_action_codes_roundtrip_through_jepa_action_decoder() {
        let cases = [
            (canonical_episode_action(true, 0.02, 0.02, 0.0), "BUY_SMALL"),
            (canonical_episode_action(true, 0.25, 0.25, 0.0), "BUY_FULL"),
            (canonical_episode_action(true, -0.05, 0.20, 0.25), "TRIM_50"),
            (canonical_episode_action(true, -0.20, 0.0, 0.20), "EXIT_SPOT"),
            (canonical_episode_action(false, 0.0, 0.0, 0.30), "HOLD"),
            (canonical_episode_action(false, 0.0, 0.0, 0.0), "WAIT_CASH"),
        ];
        for (label, expected) in cases {
            assert_eq!(label, expected);
            assert_eq!(ActionPrimitive::from_code(label).code(), expected);
        }
    }

    #[test]
    fn promotion_persistence_is_fail_closed_in_jepa_and_aras_core() {
        let jepa_src = include_str!("spot_engine.rs");
        let aras_src = include_str!("brain.rs");
        assert!(
            jepa_src.contains("return Err(format!(\"JEPA promotion persistence failed"),
            "JEPA must abort promotion when checkpoint persistence fails"
        );
        assert!(
            aras_src.contains("return Err(format!(\"Aras Core promotion persistence failed"),
            "Aras Core must abort promotion when checkpoint persistence fails"
        );
        assert!(
            aras_src.contains("guard.probation.state = prev_probation;"),
            "Aras Core must roll back in-memory probation if persistence fails"
        );
    }

    #[test]
    fn jepa_episode_provenance_is_non_empty_from_causal_bars() {
        let dir = tmp_dir("prov");
        let ledger = match LedgerDb::open(&dir) {
            Ok(l) => l,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                panic!("ledger open failed: {e}");
            }
        };
        let brain = crate::brain::BrainEngine::new();
        let mk = |base: f64, drift: f64| -> Vec<CandlePoint> {
            (0..80)
                .map(|i| {
                    let open = base * (1.0 + drift * i as f64);
                    let close = open * (1.0 + if i % 2 == 0 { 0.003 } else { -0.001 });
                    CandlePoint {
                        ts_ms: 1_760_000_000_000 + i * 3_600_000,
                        open,
                        high: open.max(close) * 1.002,
                        low: open.min(close) * 0.998,
                        close,
                        volume: 1000.0 + i as f64 * 5.0,
                    }
                })
                .collect()
        };
        let bars = mk(2000.0, 0.0005);
        let btc = mk(50_000.0, 0.0002);
        let (obs, z) = brain
            .step_jepa_symbol_bars(&ledger, "ETHUSDT", &bars, &btc, None, None)
            .expect("jepa step must succeed on causal bars");
        let obs_json = serde_json::to_string(&obs.to_vec()).expect("obs json");
        let parsed: Vec<f32> = serde_json::from_str(&obs_json).expect("parse obs");
        assert!(parsed.len() >= 12, "observation must cover the causal feature set");
        assert!(
            parsed.iter().any(|v| v.is_finite() && v.abs() > 1e-6),
            "observation must not be an all-zero placeholder"
        );
        let cf = brain
            .plan_jepa_counterfactual("ETHUSDT", &obs, &z, false, 0, 1000, 180, &[])
            .expect("counterfactual plan");
        let branches_json = serde_json::to_string(&cf.branches).expect("branches json");
        let branches: Vec<serde_json::Value> =
            serde_json::from_str(&branches_json).expect("parse branches");
        assert!(!branches.is_empty(), "counterfactual branches must be recorded");
        assert!(
            branches[0].get("horizon_sec").is_some(),
            "branch provenance must include horizon_sec"
        );
        let _ = std::fs::remove_dir_all(&dir);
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
                sleeve: "core".into(),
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

    #[test]
    fn aras_core_allocator_respects_p0_hands_off_shariah_red_user_caps_and_news_cap() {
        use crate::aras_core::{ArasCoreEngine, HardRiskConstraints, load_embedded_aras_core};

        // 1. Build 96 chronological hourly bars for 3 symbols: BTCUSDT (GREEN), ETHUSDT (GREEN),
        //    and AAVEUSDT (Shariah RED).
        let mut bars_by_sym: HashMap<String, Vec<sbta_features::Bar>> = HashMap::new();
        let t0 = 1_700_000_000_000i64;
        for (idx, sym) in ["BTCUSDT", "ETHUSDT", "AAVEUSDT"].iter().enumerate() {
            let mut v = Vec::with_capacity(96);
            let mut px = 100.0 * (idx as f64 + 1.0);
            for t in 0..96 {
                let open = px;
                let close = px * (1.0 + 0.0012 * ((t + idx) as f64 * 0.15).sin() + 0.0006);
                let high = open.max(close) * 1.003;
                let low = open.min(close) * 0.997;
                v.push(sbta_features::Bar {
                    open_time_ms: t0 + (t as i64) * 3_600_000,
                    open,
                    high,
                    low,
                    close,
                    volume: 1500.0 + (t as f64) * 5.0,
                });
                px = close;
            }
            bars_by_sym.insert((*sym).to_string(), v);
        }

        // Load real embedded trained v4 StepJEPA weights (28,775 params) and ensure positive q50/trend for deterministic cap check.
        let mut weights = load_embedded_aras_core().expect("embedded aras-core-v1.bin must decode");
        assert!(weights.is_trained);
        assert_eq!(weights.model_version, 4);
        assert_eq!(weights.param_count(), 28775);
        weights.quantile_b[4] = 0.04;
        weights.quantile_b[10] = 0.06;
        weights.dd_hazard_b[1] = -2.2;
        weights.dd_hazard_b[3] = -2.2;

        let mut eng = ArasCoreEngine::from_weights(weights.clone(), None, None, false);

        // 2. Hard filters: AAVEUSDT is Shariah RED (`shariah_green = false`);
        //    BTCUSDT has pre-existing unmanaged holding (`manage_existing_holdings = false`, `meta = None`)
        //    -> `capped_sellable_qty` is 0.0 and `managed_allowed = false`.
        let mut current_weights = HashMap::new();
        current_weights.insert("BTCUSDT".to_string(), 0.0);
        current_weights.insert("ETHUSDT".to_string(), 0.0);
        current_weights.insert("AAVEUSDT".to_string(), 0.0);

        let mut shariah_green = HashMap::new();
        shariah_green.insert("BTCUSDT".to_string(), true);
        shariah_green.insert("ETHUSDT".to_string(), true);
        shariah_green.insert("AAVEUSDT".to_string(), false); // Shariah RED hard-block

        let mut managed_allowed = HashMap::new();
        managed_allowed.insert("BTCUSDT".to_string(), false); // Hands-off unmanaged holding
        managed_allowed.insert("ETHUSDT".to_string(), true);
        managed_allowed.insert("AAVEUSDT".to_string(), false);

        // Verify hands-off pre-existing BTC cannot be sold.
        assert!(!should_manage_holding(false, None));
        assert_eq!(capped_sellable_qty(1.5, false, None), 0.0);

        let user_caps = HardRiskConstraints {
            max_coin_pct: 0.20,
            user_reserve_floor: 0.30,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: SPOT_ROUNDTRIP_FEE_BPS as f64,
            ..HardRiskConstraints::default()
        };

        let base_dec = eng.step_and_allocate_with_eligibility(
            &bars_by_sym,
            &current_weights,
            1.0,
            &user_caps,
            None,
            Some(&shariah_green),
            Some(&managed_allowed),
        );

        // Shariah RED must have strictly 0.0 target & executable weight.
        let aave_dec = base_dec
            .decisions
            .iter()
            .find(|d| d.symbol == "AAVEUSDT")
            .expect("AAVEUSDT decision");
        assert_eq!(aave_dec.raw_target_weight, 0.0);
        assert_eq!(aave_dec.executable_weight, 0.0);

        // Hands-off unmanaged BTC must stay untouched (0.0 target & executable weight).
        let btc_dec = base_dec
            .decisions
            .iter()
            .find(|d| d.symbol == "BTCUSDT")
            .expect("BTCUSDT decision");
        assert_eq!(btc_dec.raw_target_weight, 0.0);
        assert_eq!(btc_dec.executable_weight, 0.0);

        // Hard user caps obeyed: ETH <= 20% and cash >= 30%.
        let eth_dec = base_dec
            .decisions
            .iter()
            .find(|d| d.symbol == "ETHUSDT")
            .expect("ETHUSDT decision");
        assert!(eth_dec.executable_weight <= 0.20 + 1e-9);
        assert!(base_dec.cash_weight >= 0.30 - 1e-9);

        // 3. Severe bearish news maps strictly to a lower exposure cap (never raises risk, never auto-sells).
        let mut news_map = HashMap::new();
        news_map.insert(
            "ETHUSDT".to_string(),
            NewsSignal {
                symbol: "ETHUSDT".to_string(),
                news_type: "macro_shock".to_string(),
                intensity: 9,
                decay_hours: 24,
                direction: "bearish".to_string(),
                action_bias: "stay_in_cash".to_string(),
                shariah_alert: false,
                headline: "Severe macro liquidity shock hits crypto markets".to_string(),
                reasoning: "High-severity bearish macro headline".to_string(),
            },
        );
        let news_cap = compute_news_caution_cap(&news_map);
        assert_eq!(news_cap, Some(0.35));

        let mut eng_news = ArasCoreEngine::from_weights(weights, None, None, false);
        let news_dec = eng_news.step_and_allocate_with_eligibility(
            &bars_by_sym,
            &current_weights,
            1.0,
            &user_caps,
            news_cap,
            Some(&shariah_green),
            Some(&managed_allowed),
        );
        assert!(
            news_dec.exposure_governor <= 0.35 + 1e-9,
            "news_caution_cap must cap exposure_governor to <= 0.35, got {}",
            news_dec.exposure_governor
        );
        assert!(news_dec.exposure_governor <= base_dec.exposure_governor + 1e-9);
        assert!(news_dec.cash_weight >= 0.65 - 1e-9);
    }

    #[test]
    fn hold_policy_day6_is_net_after_fees_and_spread_and_hard_stop_only_loss_exit() {
        // Day-6 net breakeven requires gross >= 20 bps fees + 10 bps spread = 30 bps.
        assert_eq!(
            evaluate_hold_policy(100.0, 100.30, 500, 10.0, 6.0 * 24.0),
            HoldPolicyAction::DaySixNetBreakevenOrProfit
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 100.2999, 500, 10.0, 6.0 * 24.0),
            HoldPolicyAction::Hold
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 100.31, 500, 10.0, 6.0 * 24.0),
            HoldPolicyAction::DaySixNetBreakevenOrProfit
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 100.30, 500, 10.0, 6.0 * 24.0 - 0.001),
            HoldPolicyAction::Hold,
            "day-6 conclusion must wait until full 144h held"
        );
        // Negative control: without spread the same 100.20 price is exactly breakeven; with the
        // 10 bps spread it is -10 bps net and must HOLD (proves spread is really subtracted).
        assert_eq!(
            evaluate_hold_policy(100.0, 100.20, 500, 0.0, 7.0 * 24.0),
            HoldPolicyAction::DaySixNetBreakevenOrProfit
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 100.20, 500, 10.0, 7.0 * 24.0),
            HoldPolicyAction::Hold
        );
        let net_zero = spot_net_exit_bps(100.0, 100.30, 10.0).unwrap();
        assert!(net_zero.abs() < 1e-6, "net at 100.30 must be ~0 bps: {net_zero}");
        let net_neg = spot_net_exit_bps(100.0, 100.29, 10.0).unwrap();
        assert!(net_neg < -0.99 && net_neg > -1.0001, "100.29 net ≈ -1 bps: {net_neg}");

        // Hard stop can exit at day 0; a loss never time-sells even well past day 6.
        assert_eq!(
            evaluate_hold_policy(100.0, 95.0, 500, 10.0, 0.0),
            HoldPolicyAction::HardStop
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 94.99, 500, 10.0, 48.0),
            HoldPolicyAction::HardStop
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 98.0, 500, 10.0, 10.0 * 24.0),
            HoldPolicyAction::Hold,
            "underwater positions may exceed 6 days; never time-sell at a loss"
        );
        assert_eq!(
            evaluate_hold_policy(100.0, 105.0, 0, 10.0, 2.0 * 24.0),
            HoldPolicyAction::Hold,
            "missing stop falls back to 500 bps default and still blocks early profit exit"
        );

        // Managed exit gate honors stop/private policy before allocator sell intent.
        match decide_managed_holding_exit(100.0, 98.0, 500, 10.0, 48.0, true, false, false) {
            ManagedExitDecision::Hold { reason } => {
                assert!(reason.contains("Hold policy"), "reason: {reason}");
                assert!(reason.contains("hard stop $95.0000"), "reason: {reason}");
            }
            other => panic!("allocator loss-cut must be blocked, got {other:?}"),
        }
        assert!(matches!(
            decide_managed_holding_exit(100.0, 98.0, 500, 10.0, 1.0, false, true, false),
            ManagedExitDecision::Sell { tag: "risk_stop", .. }
        ));
        assert!(matches!(
            decide_managed_holding_exit(100.0, 98.0, 500, 10.0, 24.0, false, false, true),
            ManagedExitDecision::Sell { tag: "shariah_exit", .. }
        ));
        assert!(matches!(
            decide_managed_holding_exit(100.0, 100.30, 500, 10.0, 144.0, false, false, false),
            ManagedExitDecision::Sell { tag: "day6_breakeven", .. }
        ));
        assert!(matches!(
            decide_managed_holding_exit(100.0, 101.0, 500, 10.0, 150.0, false, false, false),
            ManagedExitDecision::Sell { tag: "day6_profit", .. }
        ));
        assert!(matches!(
            decide_managed_holding_exit(100.0, 95.0, 500, 10.0, 0.1, false, false, false),
            ManagedExitDecision::Sell { tag: "hard_stop", .. }
        ));
    }

    #[test]
    fn sleeve_sizing_scales_by_equity_min_ticket_and_coin_cap() {
        // $100k, $11 min order, 15% coin cap: core 7.5% ($7500), fast 1.5% ($1500) = 5x larger.
        let core = sleeve_target_fraction(100_000.0, 11.0, 0.15, SLEEVE_CORE);
        let fast = sleeve_target_fraction(100_000.0, 11.0, 0.15, SLEEVE_FAST);
        assert!((core - 0.075).abs() < 1e-12);
        assert!((fast - 0.015).abs() < 1e-12);
        assert!(core > fast * 4.0);
        // $500 equity: fast clamped up to $11 minimum ticket (2.2%), core remains 7.5%.
        let fast_small = sleeve_target_fraction(500.0, 11.0, 0.15, SLEEVE_FAST);
        let core_small = sleeve_target_fraction(500.0, 11.0, 0.15, SLEEVE_CORE);
        assert!((fast_small - 0.022).abs() < 1e-12, "fast_small={fast_small}");
        assert!((core_small - 0.075).abs() < 1e-12);
        assert!(fast_small * 500.0 >= 11.0 - 1e-9);
        // $50 equity cannot fit $11 min ticket under 15% coin cap -> no order at all.
        assert_eq!(sleeve_target_fraction(50.0, 11.0, 0.15, SLEEVE_FAST), 0.0);
        assert_eq!(sleeve_target_fraction(50.0, 11.0, 0.15, SLEEVE_CORE), 0.0);
        // Tight coin cap clamps both sleeves to the cap.
        let capped_fast = sleeve_target_fraction(100_000.0, 11.0, 0.01, SLEEVE_FAST);
        let capped_core = sleeve_target_fraction(100_000.0, 11.0, 0.01, SLEEVE_CORE);
        assert!((capped_fast - 0.01).abs() < 1e-12);
        assert!((capped_core - 0.01).abs() < 1e-12);
        assert_eq!(sleeve_target_fraction(0.0, 11.0, 0.15, SLEEVE_FAST), 0.0);
        assert_eq!(sleeve_target_fraction(100_000.0, 0.0, 0.15, SLEEVE_FAST), 0.0);
        assert_eq!(sleeve_target_fraction(100_000.0, 11.0, 0.0, SLEEVE_FAST), 0.0);

        // Learned prior size factor: bounded and monotone.
        assert!((prior_size_factor(0.0) - 1.0).abs() < 1e-12);
        assert!((prior_size_factor(1.0) - 1.35).abs() < 1e-12);
        assert!((prior_size_factor(-1.0) - 0.65).abs() < 1e-12);
        assert!(prior_size_factor(0.8) > prior_size_factor(-0.8));
        assert!((prior_size_factor(f64::NAN) - 1.0).abs() < 1e-12);

        // Cost basis preservation for add-ons: quantity-weighted anchor (not last fill).
        let merged = merge_cost_basis(2.0, 100.0, 1.0, 130.0);
        assert!((merged - 110.0).abs() < 1e-12);
        assert!((merge_cost_basis(0.0, 0.0, 3.0, 42.0) - 42.0).abs() < 1e-12);
        assert!((merge_cost_basis(2.0, 100.0, 0.0, 200.0) - 100.0).abs() < 1e-12);
    }

    #[test]
    fn dual_sleeve_selection_splits_slots_filters_edges_and_learns_coin_priors() {
        fn mk_dec(sym: &str, raw_w: f64, q50: f64, spread_bps: f64) -> ArasCoreSymbolDecision {
            ArasCoreSymbolDecision {
                symbol: sym.to_string(),
                current_weight: 0.0,
                raw_target_weight: raw_w,
                executable_weight: 0.0,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: None,
                q50_24h: q50,
                q10_24h: q50 - 0.02,
                q90_24h: q50 + 0.02,
                p_dd_24h: 0.05,
                relative_strength_rank: 0.5,
                realized_vol_24h: 0.04,
                spread_bps,
                rationale: String::new(),
            }
        }
        fn mk_quant(sym: &str, trend_1d: i64, trend_4h: i64, mom_1h: i64, mom_15m: i64) -> QuantSnapshot {
            QuantSnapshot {
                symbol: sym.to_string(),
                price: 10.0,
                change_24h_pct: 2.0,
                trend_4h_bps: trend_4h,
                mom_1h_bps: mom_1h,
                mom_15m_bps: mom_15m,
                trend_1d_bps: trend_1d,
                rsi_14: 55.0,
                atr_14_bps: 150,
                rel_btc_bps: 100,
                vol_z_bps: 0,
                wick_demand_bps: 0,
                est_win_prob: 0.56,
                net_edge_bps: 120,
            }
        }
        let mut decisions = Vec::new();
        let mut quants: HashMap<String, QuantSnapshot> = HashMap::new();
        for i in 0..3 {
            let sym = format!("CORE{i}USDT");
            decisions.push(mk_dec(&sym, 0.04, 0.03, 5.0));
            quants.insert(sym.clone(), mk_quant(&sym, 180, 70, 50, 25));
        }
        for i in 0..6 {
            let sym = format!("FAST{i}USDT");
            decisions.push(mk_dec(&sym, 0.02, 0.025, 5.0));
            // trend_1d=0 fails core sleeve; fast sleeve accepts strong 1h/4h momentum.
            quants.insert(sym.clone(), mk_quant(&sym, 0, 80, 100, 40));
        }
        // Bad-edge candidate (< 30 bps fee+spread) and untargeted candidate must never enter.
        decisions.push(mk_dec("EDGEBADUSDT", 0.02, 0.0025, 10.0));
        quants.insert(
            "EDGEBADUSDT".to_string(),
            mk_quant("EDGEBADUSDT", 180, 70, 50, 25),
        );
        decisions.push(mk_dec("NOTARGETUSDT", 0.0, 0.03, 5.0));
        quants.insert(
            "NOTARGETUSDT".to_string(),
            mk_quant("NOTARGETUSDT", 180, 70, 50, 25),
        );
        // Allocator-vetoed entry (liquidity spread cap) must not be bypassed by sleeve selection.
        let mut blocked_dec = mk_dec("SPREADCAPUSDT", 0.02, 0.03, 5.0);
        blocked_dec.blocked_reason = Some("liquidity_spread_cap".to_string());
        decisions.push(blocked_dec);
        quants.insert(
            "SPREADCAPUSDT".to_string(),
            mk_quant("SPREADCAPUSDT", 180, 70, 50, 25),
        );

        let mut learning = CoinLearningBook::default();
        learning.by_symbol_sleeve.insert(
            ("FAST0USDT".to_string(), SLEEVE_FAST.to_string()),
            CoinSkillPrior {
                samples: 5,
                weighted_alpha_bps: 120.0,
                win_rate: 0.8,
                score: 0.9,
            },
        );
        learning.by_symbol_sleeve.insert(
            ("FAST1USDT".to_string(), SLEEVE_FAST.to_string()),
            CoinSkillPrior {
                samples: 4,
                weighted_alpha_bps: -120.0,
                win_rate: 0.2,
                score: -0.9,
            },
        );

        let mut pinned = HashSet::new();
        pinned.insert("FAST2USDT".to_string());
        let exclude: HashSet<String> = ["EXCLUDEDUSDT".to_string()].into_iter().collect();
        let chosen =
            select_sleeve_intents(&decisions, &quants, &learning, &exclude, &pinned, 0, 0);
        assert_eq!(chosen.len(), 8, "2 core + 6 fast slots: {chosen:?}");
        assert_eq!(chosen.iter().filter(|i| i.sleeve == SLEEVE_CORE).count(), 2);
        assert_eq!(chosen.iter().filter(|i| i.sleeve == SLEEVE_FAST).count(), 6);
        assert_eq!(chosen[0].symbol, "FAST2USDT", "pinned candidate ranks first");
        assert!(chosen[0].pinned);
        assert!(chosen.iter().any(|i| i.symbol.starts_with("CORE")));
        assert!(chosen.iter().all(|i| i.symbol != "EDGEBADUSDT"));
        assert!(chosen.iter().all(|i| i.symbol != "NOTARGETUSDT"));
        assert!(chosen.iter().all(|i| i.symbol != "SPREADCAPUSDT"));
        let fast0 = chosen
            .iter()
            .find(|i| i.symbol == "FAST0USDT")
            .expect("positive-prior fast candidate selected");
        assert!((fast0.prior.score - 0.9).abs() < 1e-12);
        // Learned positive prior outranks negative prior all else equal.
        let rank_decisions = vec![
            mk_dec("FASTAUSDT", 0.02, 0.025, 5.0),
            mk_dec("FASTBUSDT", 0.02, 0.025, 5.0),
        ];
        let mut rank_quants = HashMap::new();
        rank_quants.insert(
            "FASTAUSDT".to_string(),
            mk_quant("FASTAUSDT", 0, 80, 100, 40),
        );
        rank_quants.insert(
            "FASTBUSDT".to_string(),
            mk_quant("FASTBUSDT", 0, 80, 100, 40),
        );
        let mut rank_learning = CoinLearningBook::default();
        rank_learning.by_symbol_sleeve.insert(
            ("FASTAUSDT".to_string(), SLEEVE_FAST.to_string()),
            CoinSkillPrior {
                samples: 5,
                weighted_alpha_bps: 120.0,
                win_rate: 0.8,
                score: 0.9,
            },
        );
        rank_learning.by_symbol_sleeve.insert(
            ("FASTBUSDT".to_string(), SLEEVE_FAST.to_string()),
            CoinSkillPrior {
                samples: 4,
                weighted_alpha_bps: -120.0,
                win_rate: 0.2,
                score: -0.9,
            },
        );
        let none_set = HashSet::new();
        let ranked = select_sleeve_intents(
            &rank_decisions,
            &rank_quants,
            &rank_learning,
            &none_set,
            &none_set,
            2,
            0,
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].symbol, "FASTAUSDT");
        assert_eq!(ranked[1].symbol, "FASTBUSDT");
        assert!(ranked[0].score > ranked[1].score);
        let mut used = HashSet::new();
        for i in &chosen {
            assert!(used.insert(i.symbol.clone()), "duplicate symbol {}", i.symbol);
        }
        // Learned prior changes the score directly (same decision/quant).
        let d0 = mk_dec("XUSDT", 0.02, 0.025, 5.0);
        let q0 = mk_quant("XUSDT", 0, 80, 100, 40);
        let s_pos = fast_candidate_score(&d0, &q0, 0.9).unwrap();
        let s_neg = fast_candidate_score(&d0, &q0, -0.9).unwrap();
        assert!((s_pos - s_neg - 0.25 * 1.8).abs() < 1e-9, "{s_pos} vs {s_neg}");
        assert!(fast_candidate_score(&mk_dec("B", 0.02, 0.0020, 5.0), &q0, 0.0).is_none());
        assert!(fast_candidate_score(&d0, &mk_quant("R", 0, -40, -10, -10), 0.0).is_none());
        let mut hot = mk_quant("HOT", 0, 80, 100, 40);
        hot.rsi_14 = 85.0;
        assert!(fast_candidate_score(&d0, &hot, 0.0).is_none());

        // Existing sleeve occupancy removes only the corresponding free slots.
        let one_fast =
            select_sleeve_intents(&decisions, &quants, &learning, &exclude, &pinned, 2, 5);
        assert_eq!(one_fast.len(), 1);
        assert_eq!(one_fast[0].sleeve, SLEEVE_FAST);
        assert!(select_sleeve_intents(&decisions, &quants, &learning, &exclude, &pinned, 2, 6)
            .is_empty());
    }
}
