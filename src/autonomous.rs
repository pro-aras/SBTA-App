//! Dynamic Continuous Autonomous Aras AI Calibration Engine (`#![forbid(unsafe_code)]`).
//!
//! Dynamically calculates and continuously adapts Spot risk and allocation guardrails
//! when `autonomy_mode == "autonomous"` using real live inputs:
//!   - Verified Binance API key availability (Testnet or Official Spot)
//!   - Real synced Binance account balance, free cash, and held Halal Spot positions
//!   - Live Shariah-screened Spot coin universe (SC Malaysia SAC & SharifBot + curated baseline)
//!   - Multi-timeframe live OHLCV candles (15m / 1h / 4h / 1d / 3d volatility, breadth, RSI-14 & drawdown)
//!   - Sanitized live News Radar risk intensity & sentiment
//!   - Trained Continuous Memory Machine (Market Memory) risk-off & bull-edge probabilities
//!   - UTC session liquidity window (weekend & daily close rollover cushion)
//!
//! Layer 1 Shariah physics (1x Spot only, live Shariah gate, withdrawals disabled)
//! remain permanently locked and can never be relaxed by dynamic calibration.

use crate::binance::{fetch_spot_candles_ohlcv, CandlePoint};
use crate::brain::{BrainEngine, NewsItem};
use crate::cmm::{CmmEngine, CmmStepSignal};
use crate::fact_math_guard::classify_headline_deterministic;
use crate::ledger::LedgerDb;
use crate::algo_evo::{build_cmm_obs_seq, compute_atr_bps, compute_return_bps, compute_rsi_14};
use crate::vault::VaultManager;
use chrono::{DateTime, Datelike, Timelike, Utc, Weekday};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use tokio::task::JoinSet;

pub const AUTONOMOUS_META_KEY: &str = "autonomous_calibration_json";
const CMM_LAST_BAR_TS_KEY: &str = "autonomous_cmm_last_bar_ts";

const CORE_LIQUID_HALAL_PRIORITY: [&str; 8] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RecommendedCoinAnalysis {
    pub symbol: String,
    pub asset: String,
    pub price_usd: f64,
    pub rsi_14: f64,
    pub trend_24h_pct: f64,
    pub trend_label: String,
    pub held_usd: f64,
    pub shariah_ok: bool,
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SuggestedBudgetOption {
    pub label: String,
    pub amount_usd: f64,
    pub pct_of_account: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct AccountSnapshotView {
    pub connected: bool,
    pub total_usd: f64,
    pub free_cash_usd: f64,
    pub held_halal_coins: Vec<String>,
    pub held_halal_symbols: Vec<String>,
    pub suggested_budgets: Vec<SuggestedBudgetOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AutonomousSignals {
    pub shariah_compliant_count: usize,
    pub scanned_pairs: usize,
    pub avg_volatility_pct: f64,
    pub trend_breadth_pct: f64,
    #[serde(default)]
    pub avg_rsi_14: f64,
    pub news_risk_score: f64,
    pub news_sentiment: String,
    pub cmm_risk_off_prob: f64,
    pub active_mode: String,
    #[serde(default = "default_execution_mode")]
    pub execution_mode: String,
    #[serde(default)]
    pub account_total_usd: f64,
    #[serde(default)]
    pub free_cash_usd: f64,
    #[serde(default)]
    pub held_halal_symbols: Vec<String>,
}

fn default_execution_mode() -> String {
    "testnet".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AutonomousCalibration {
    pub status: String,
    pub regime: String,
    pub dynamic_max_coin_pct: f64,
    pub dynamic_cash_reserve_pct: f64,
    pub dynamic_daily_loss_stop_pct: f64,
    pub dynamic_max_drawdown_pct: f64,
    pub signals: AutonomousSignals,
    #[serde(default)]
    pub recommended_coins: Vec<RecommendedCoinAnalysis>,
    #[serde(default)]
    pub account_snapshot: AccountSnapshotView,
    pub rationale: String,
    pub updated_at_iso: String,
}

#[derive(Debug, Clone)]
pub struct CalibrationInputs {
    pub has_matching_key: bool,
    pub active_mode: String,
    pub execution_mode: String,
    pub shariah_compliant_count: usize,
    pub scanned_pairs: usize,
    pub avg_volatility_pct: f64,
    pub trend_breadth_pct: f64,
    pub avg_rsi_14: f64,
    pub avg_downside_dd_pct: f64,
    pub news_risk_score: f64,
    pub news_sentiment: String,
    pub cmm_risk_off_prob: f64,
    pub cmm_bull_prob: f64,
    pub cmm_available: bool,
    pub recommended_coins: Vec<RecommendedCoinAnalysis>,
    pub account_snapshot: AccountSnapshotView,
    pub utc_now: DateTime<Utc>,
}

/// Maps exact execution mode (`testnet` | `advisory` | `auto_guarded` | `live`) into
/// the underlying Binance network (`testnet` vs `live`).
pub fn normalize_active_mode(execution_mode: &str) -> String {
    let m = execution_mode.trim().to_ascii_lowercase();
    if matches!(m.as_str(), "live" | "advisory" | "auto_guarded") {
        "live".to_string()
    } else {
        "testnet".to_string()
    }
}

pub fn normalize_execution_mode(execution_mode: &str) -> String {
    match execution_mode.trim().to_ascii_lowercase().as_str() {
        "advisory" => "advisory".to_string(),
        "auto_guarded" => "auto_guarded".to_string(),
        _ => "testnet".to_string(),
    }
}

pub fn has_matching_binance_key(vault: &VaultManager, execution_mode: &str) -> bool {
    let (has_testnet, has_mainnet) = vault
        .has_binance_keys_by_network()
        .unwrap_or((false, false));
    if normalize_active_mode(execution_mode) == "live" {
        has_mainnet
    } else {
        has_testnet
    }
}

/// Builds realistic capital budget presets directly from the user's ACTUAL synced account
/// balance (never invents hardcoded amounts when no balance exists).
pub fn build_suggested_budgets(total_usd: f64) -> Vec<SuggestedBudgetOption> {
    if !total_usd.is_finite() || total_usd <= 0.0 {
        return Vec::new();
    }
    let round_step = |val: f64| -> f64 {
        if val >= 2000.0 {
            (val / 50.0).round() * 50.0
        } else if val >= 500.0 {
            (val / 10.0).round() * 10.0
        } else if val >= 50.0 {
            val.round()
        } else {
            round2(val)
        }
    };

    let tiers: &[(&str, f64)] = if total_usd >= 100.0 {
        &[
            ("Conservative (25%)", 25.0),
            ("Balanced (50%)", 50.0),
            ("Growth (75%)", 75.0),
            ("Full Account (100%)", 100.0),
        ]
    } else if total_usd >= 20.0 {
        &[
            ("Half Account (50%)", 50.0),
            ("Full Account (100%)", 100.0),
        ]
    } else {
        &[("Full Account (100%)", 100.0)]
    };

    let mut out: Vec<SuggestedBudgetOption> = Vec::new();
    for &(label, pct) in tiers {
        let raw = total_usd * (pct / 100.0);
        let amt = if pct >= 99.9 {
            round2(total_usd)
        } else {
            round_step(raw).clamp(1.0, total_usd)
        };
        if out.iter().any(|x| (x.amount_usd - amt).abs() < 0.5) {
            continue;
        }
        out.push(SuggestedBudgetOption {
            label: label.to_string(),
            amount_usd: round2(amt),
            pct_of_account: pct,
        });
    }
    out
}

/// Reads the user's real synced Spot balances and held Halal coins from the local SQLite ledger.
/// Returns `(AccountSnapshotView, held_usd_by_symbol)`.
pub fn read_synced_account_snapshot(
    ledger: &LedgerDb,
    connected: bool,
    usd_to_aed: f64,
) -> (AccountSnapshotView, HashMap<String, f64>) {
    if !connected {
        return (AccountSnapshotView::default(), HashMap::new());
    }
    let fx = if usd_to_aed.is_finite() && usd_to_aed > 0.1 {
        usd_to_aed
    } else {
        3.6725
    };
    let cash_subfils = ledger
        .get_config()
        .map(|c| c.cash_balance_subfils.max(0))
        .unwrap_or(0);
    let free_cash_usd = round2((cash_subfils as f64) / (fx * 10_000.0));

    let positions = ledger.list_positions().unwrap_or_default();
    let mut held_by_sym: HashMap<String, f64> = HashMap::new();
    let mut held_halal_symbols: Vec<String> = Vec::new();
    let mut held_halal_coins: Vec<String> = Vec::new();
    let mut total_pos_usd = 0.0_f64;

    for pos in positions {
        let val_usd = round2((pos.value_subfils.max(0) as f64) / (fx * 10_000.0));
        if val_usd <= 0.01 {
            continue;
        }
        total_pos_usd += val_usd;
        let sym_u = pos.symbol.to_ascii_uppercase();
        held_by_sym.insert(sym_u.clone(), val_usd);
        if !pos.halal_status.eq_ignore_ascii_case("RED") {
            let asset = sym_u.trim_end_matches("USDT").to_string();
            if !held_halal_symbols.contains(&sym_u) {
                held_halal_symbols.push(sym_u);
            }
            if !asset.is_empty() && !held_halal_coins.contains(&asset) {
                held_halal_coins.push(asset);
            }
        }
    }

    let total_usd = round2(free_cash_usd + total_pos_usd);
    let suggested_budgets = build_suggested_budgets(total_usd);

    (
        AccountSnapshotView {
            connected: true,
            total_usd,
            free_cash_usd,
            held_halal_coins,
            held_halal_symbols,
            suggested_budgets,
        },
        held_by_sym,
    )
}

/// Returns `(total_green_shariah_count, prioritized_scan_pairs)` honoring Shariah strictness,
/// strictly excluding any RED coin AND any user-excluded coin, while prioritizing user-pinned coins.
pub fn list_shariah_compliant_universe(ledger: &LedgerDb, strictness: &str) -> (usize, Vec<String>) {
    let strict_shariah =
        !strictness.eq_ignore_ascii_case("balanced") && !strictness.eq_ignore_ascii_case("majority");
    let excluded_set: HashSet<String> = ledger
        .get_excluded_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let pinned_list: Vec<String> = ledger
        .get_pinned_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let mut red_set: HashSet<String> = HashSet::new();
    let mut all_green: Vec<String> = Vec::new();

    if let Ok(audit) = ledger.get_shariah_audit() {
        for t in &audit.tokens {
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
                all_green.push(sym_u);
            }
        }
    }

    all_green.sort();
    all_green.dedup();
    let total_green = all_green.len();

    let mut scan_pairs: Vec<String> = Vec::new();
    // 1. User-pinned Halal coins first (never RED, never excluded)
    for pin in &pinned_list {
        if all_green.iter().any(|s| s == pin)
            && !red_set.contains(pin)
            && !excluded_set.contains(pin)
            && !scan_pairs.iter().any(|s| s == pin)
        {
            scan_pairs.push(pin.clone());
        }
    }
    // 2. Core liquid Halal majors (skipping excluded)
    for core in CORE_LIQUID_HALAL_PRIORITY {
        if all_green.iter().any(|s| s == core)
            && !red_set.contains(core)
            && !excluded_set.contains(core)
            && !scan_pairs.iter().any(|s| s == core)
        {
            scan_pairs.push(core.to_string());
        }
    }
    // 3. Remaining Halal GREEN pairs up to 10 (skipping excluded)
    for sym in &all_green {
        if scan_pairs.len() >= 10 {
            break;
        }
        if !red_set.contains(sym)
            && !excluded_set.contains(sym)
            && !scan_pairs.iter().any(|s| s == sym)
        {
            scan_pairs.push(sym.clone());
        }
    }
    if scan_pairs.is_empty() {
        for core in CORE_LIQUID_HALAL_PRIORITY {
            if !red_set.contains(core) && !excluded_set.contains(core) {
                scan_pairs.push(core.to_string());
            }
        }
    }

    (total_green, scan_pairs)
}

/// Summarizes sanitized News Radar items into a real risk intensity score (`0.0..=10.0`)
/// and plain sentiment label (`"bullish" | "neutral" | "cautious" | "bearish"`).
pub fn summarize_news_signals(items: &[NewsItem], symbols: &[String]) -> (f64, String) {
    let sanitized: Vec<&NewsItem> = items.iter().filter(|it| it.sanitized).take(25).collect();
    if sanitized.is_empty() {
        return (0.0, "neutral".to_string());
    }

    let check_syms: Vec<&str> = if symbols.is_empty() {
        vec!["BTCUSDT", "ETHUSDT"]
    } else {
        symbols.iter().map(String::as_str).take(10).collect()
    };

    let mut max_bear = 0.0_f64;
    let mut bear_sum = 0.0_f64;
    let mut bear_cnt = 0usize;
    let mut bull_sum = 0.0_f64;
    let mut bull_cnt = 0usize;
    let mut shariah_alerts = 0usize;

    for item in sanitized {
        let mut best_sig = classify_headline_deterministic("BTCUSDT", item);
        for &sym in &check_syms {
            if sym == "BTCUSDT" {
                continue;
            }
            let cand = classify_headline_deterministic(sym, item);
            if (cand.shariah_alert && !best_sig.shariah_alert) || cand.intensity > best_sig.intensity
            {
                best_sig = cand;
            }
        }

        let item_sent = item.sentiment.trim().to_ascii_lowercase();
        let is_bearish = best_sig.shariah_alert
            || best_sig.direction == "bearish"
            || best_sig.direction == "caution_shariah"
            || best_sig.action_bias == "stay_in_cash"
            || best_sig.action_bias == "widen_stop_reduce_size"
            || item_sent == "bearish"
            || item_sent == "negative";
        let is_bullish = !is_bearish
            && (best_sig.direction == "bullish"
                || item_sent == "bullish"
                || item_sent == "positive");

        if best_sig.shariah_alert {
            shariah_alerts += 1;
        }
        if is_bearish {
            let weight = (best_sig.intensity as f64).max(if item_sent == "bearish" { 3.5 } else { 2.0 });
            if weight > max_bear {
                max_bear = weight;
            }
            bear_sum += weight;
            bear_cnt += 1;
        } else if is_bullish {
            let weight = (best_sig.intensity as f64).max(3.0);
            bull_sum += weight;
            bull_cnt += 1;
        }
    }

    let mean_bear = if bear_cnt > 0 {
        bear_sum / (bear_cnt as f64)
    } else {
        0.0
    };
    let breadth_pressure = ((bear_cnt as f64) * 0.45).min(2.2);
    let mut risk_score =
        0.55 * max_bear + 0.35 * mean_bear + breadth_pressure + (shariah_alerts as f64) * 1.2;
    if bull_cnt >= 2 && bull_sum > bear_sum * 1.6 && max_bear < 5.0 && shariah_alerts == 0 {
        risk_score = (risk_score - 0.6).max(0.0);
    }
    let risk_score = round1(risk_score.clamp(0.0, 10.0));

    let sentiment = if risk_score >= 6.0 || (bear_cnt >= 2 && bear_sum > bull_sum * 1.4) {
        "bearish"
    } else if risk_score >= 3.8 || shariah_alerts > 0 || (bear_cnt >= 1 && bear_sum > bull_sum * 1.15)
    {
        "cautious"
    } else if bull_cnt >= 1 && bull_sum > bear_sum * 1.25 && risk_score < 3.5 {
        "bullish"
    } else {
        "neutral"
    };

    (risk_score, sentiment.to_string())
}

#[derive(Debug, Clone)]
pub struct CandleMarketSummary {
    pub scanned_pairs: usize,
    pub avg_volatility_pct: f64,
    pub trend_breadth_pct: f64,
    pub avg_rsi_14: f64,
    pub avg_downside_dd_pct: f64,
    pub recommended_coins: Vec<RecommendedCoinAnalysis>,
}

/// Extracts real multi-timeframe volatility, trend breadth, 14-period RSI, 48h drawdown stress,
/// and per-coin Halal Spot analysis from scanned live candles.
pub fn summarize_candle_market_detailed(
    candles_by_sym: &HashMap<String, Vec<CandlePoint>>,
    btc_15m: Option<&[CandlePoint]>,
    held_usd_by_sym: &HashMap<String, f64>,
) -> CandleMarketSummary {
    let mut scanned = 0usize;
    let mut vol_sum = 0.0_f64;
    let mut rsi_sum = 0.0_f64;
    let mut pos_trend_cnt = 0usize;
    let mut dd_sum = 0.0_f64;
    let mut scored_coins: Vec<(f64, RecommendedCoinAnalysis)> = Vec::new();

    for (sym, bars) in candles_by_sym {
        if bars.len() < 24 {
            continue;
        }
        let Some(last) = bars.last() else {
            continue;
        };
        if !last.close.is_finite() || last.close <= 0.0 {
            continue;
        }

        scanned += 1;
        let atr_pct = (compute_atr_bps(bars) as f64) / 100.0;
        vol_sum += atr_pct.clamp(0.0, 25.0);

        let rsi_14 = compute_rsi_14(bars).clamp(0.0, 100.0);
        rsi_sum += rsi_14;

        let r_4h = (compute_return_bps(bars, 4) as f64) / 100.0;
        let r_16h = (compute_return_bps(bars, 16) as f64) / 100.0;
        let r_24h = (compute_return_bps(bars, 24.min(bars.len().saturating_sub(1))) as f64) / 100.0;
        let r_72h = (compute_return_bps(bars, 72.min(bars.len().saturating_sub(1))) as f64) / 100.0;
        let multi_tf_score = 0.20 * r_4h + 0.30 * r_16h + 0.30 * r_24h + 0.20 * r_72h;
        if multi_tf_score > 0.15 && r_4h > -0.60 {
            pos_trend_cnt += 1;
        }

        let win_start = bars.len().saturating_sub(48);
        let peak_48h = bars[win_start..]
            .iter()
            .map(|b| b.close)
            .fold(last.close, f64::max);
        let dd_48h = if peak_48h > 0.0 {
            (((peak_48h - last.close) / peak_48h) * 100.0).max(0.0)
        } else {
            0.0
        };
        dd_sum += dd_48h.clamp(0.0, 50.0);

        let trend_label = if multi_tf_score > 0.40 && r_24h > 0.0 {
            "Uptrend"
        } else if rsi_14 <= 42.0 && r_72h >= -3.0 {
            "Pullback"
        } else if multi_tf_score < -0.50 || r_24h <= -2.5 {
            "Downtrend"
        } else {
            "Sideways"
        };

        let sym_u = sym.to_ascii_uppercase();
        let asset = sym_u.trim_end_matches("USDT").to_string();
        let held_usd = round2(*held_usd_by_sym.get(&sym_u).unwrap_or(&0.0));

        // Prioritize currently held Halal coins + healthy constructive RSI (42..66) + positive trend
        let held_boost = if held_usd >= 1.0 { 100.0 } else { 0.0 };
        let rsi_quality = if (42.0..=66.0).contains(&rsi_14) {
            8.0
        } else if rsi_14 > 74.0 {
            -6.0
        } else {
            0.0
        };
        let core_boost = if sym_u == "BTCUSDT" {
            5.0
        } else if sym_u == "ETHUSDT" {
            4.0
        } else {
            0.0
        };
        let rank_score = held_boost + core_boost + rsi_quality + multi_tf_score;

        scored_coins.push((
            rank_score,
            RecommendedCoinAnalysis {
                symbol: sym_u,
                asset,
                price_usd: round_price(last.close),
                rsi_14: round1(rsi_14),
                trend_24h_pct: round2(r_24h),
                trend_label: trend_label.to_string(),
                held_usd,
                shariah_ok: true,
                pinned: false,
            },
        ));
    }

    if scanned == 0 {
        return CandleMarketSummary {
            scanned_pairs: 0,
            avg_volatility_pct: 0.0,
            trend_breadth_pct: 0.0,
            avg_rsi_14: 0.0,
            avg_downside_dd_pct: 0.0,
            recommended_coins: Vec::new(),
        };
    }

    scored_coins.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.symbol.cmp(&b.1.symbol))
    });
    let recommended_coins: Vec<RecommendedCoinAnalysis> =
        scored_coins.into_iter().take(8).map(|(_, c)| c).collect();

    let mut avg_vol = vol_sum / (scanned as f64);
    if let Some(m15) = btc_15m {
        if m15.len() >= 16 {
            let equiv_1h_vol = ((compute_atr_bps(m15) as f64) / 100.0) * 2.0;
            if equiv_1h_vol > avg_vol * 1.25 {
                avg_vol = 0.75 * avg_vol + 0.25 * equiv_1h_vol;
            }
        }
    }

    let breadth_pct = ((pos_trend_cnt as f64) / (scanned as f64)) * 100.0;
    let avg_rsi_14 = rsi_sum / (scanned as f64);
    let avg_dd = dd_sum / (scanned as f64);

    CandleMarketSummary {
        scanned_pairs: scanned,
        avg_volatility_pct: round2(avg_vol),
        trend_breadth_pct: round1(breadth_pct),
        avg_rsi_14: round1(avg_rsi_14),
        avg_downside_dd_pct: round2(avg_dd),
        recommended_coins,
    }
}

/// Backwards-compatible summary helper returning `(scanned_pairs, avg_volatility_pct, trend_breadth_pct, avg_downside_dd_pct)`.
pub fn summarize_candle_market(
    candles_by_sym: &HashMap<String, Vec<CandlePoint>>,
    btc_15m: Option<&[CandlePoint]>,
) -> (usize, f64, f64, f64) {
    let s = summarize_candle_market_detailed(candles_by_sym, btc_15m, &HashMap::new());
    (
        s.scanned_pairs,
        s.avg_volatility_pct,
        s.trend_breadth_pct,
        s.avg_downside_dd_pct,
    )
}

/// Aggregates Market Memory (CMM) step signals across scanned pairs, giving BTC extra
/// weight as the broad crypto Spot liquidity leader.
pub fn summarize_cmm_signals(cmm_map: &HashMap<String, CmmStepSignal>) -> (f64, f64, bool) {
    let trained_entries: Vec<(&String, &CmmStepSignal)> =
        cmm_map.iter().filter(|(_, s)| s.trained).collect();
    if trained_entries.is_empty() {
        return (0.0, 0.0, false);
    }

    let mut w_sum = 0.0_f64;
    let mut risk_sum = 0.0_f64;
    let mut bull_sum = 0.0_f64;

    for (sym, sig) in trained_entries {
        let w = if sym.eq_ignore_ascii_case("BTCUSDT") {
            2.0
        } else {
            1.0
        };
        w_sum += w;
        risk_sum += w * sig.risk_off_score.clamp(0.0, 1.0);
        bull_sum += w * sig.bull_edge_prob.clamp(0.0, 1.0);
    }

    if w_sum <= 0.0 {
        return (0.0, 0.0, false);
    }
    (round2(risk_sum / w_sum), round2(bull_sum / w_sum), true)
}

/// Pure deterministic calibration kernel mapping live signals, RSI-14, real account state,
/// and UTC time into bounded dynamic autonomous guardrails and a clear plain-English rationale.
pub fn compute_calibration(inputs: &CalibrationInputs) -> AutonomousCalibration {
    let active_mode = normalize_active_mode(&inputs.active_mode);
    let execution_mode = normalize_execution_mode(&inputs.execution_mode);
    let updated_at_iso = inputs.utc_now.to_rfc3339();

    if !inputs.has_matching_key {
        let mode_label = if active_mode == "live" {
            "Binance Official Spot"
        } else {
            "Binance Testnet"
        };
        let rationale = format!(
            "Connect a verified {} API key with withdrawals disabled so Aras AI can inspect your account balances, live Shariah-screened coins, RSI momentum, price swings, news headlines, and Market Memory to manage your limits automatically.",
            mode_label
        );
        return AutonomousCalibration {
            status: "awaiting_api_key".to_string(),
            regime: "Awaiting Exchange Key".to_string(),
            dynamic_max_coin_pct: 12.0,
            dynamic_cash_reserve_pct: 30.0,
            dynamic_daily_loss_stop_pct: 2.0,
            dynamic_max_drawdown_pct: 7.0,
            signals: AutonomousSignals {
                shariah_compliant_count: inputs.shariah_compliant_count,
                scanned_pairs: 0,
                avg_volatility_pct: 0.0,
                trend_breadth_pct: 0.0,
                avg_rsi_14: 0.0,
                news_risk_score: 0.0,
                news_sentiment: "neutral".to_string(),
                cmm_risk_off_prob: 0.0,
                active_mode,
                execution_mode,
                account_total_usd: 0.0,
                free_cash_usd: 0.0,
                held_halal_symbols: Vec::new(),
            },
            recommended_coins: Vec::new(),
            account_snapshot: AccountSnapshotView::default(),
            rationale,
            updated_at_iso,
        };
    }

    let avg_vol = if inputs.avg_volatility_pct.is_finite() {
        inputs.avg_volatility_pct.clamp(0.0, 25.0)
    } else {
        0.0
    };
    let breadth = if inputs.trend_breadth_pct.is_finite() {
        inputs.trend_breadth_pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let avg_rsi = if inputs.avg_rsi_14.is_finite() && inputs.avg_rsi_14 > 0.0 {
        inputs.avg_rsi_14.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let avg_dd = if inputs.avg_downside_dd_pct.is_finite() {
        inputs.avg_downside_dd_pct.clamp(0.0, 50.0)
    } else {
        0.0
    };
    let news_risk = if inputs.news_risk_score.is_finite() {
        inputs.news_risk_score.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let news_sent = match inputs.news_sentiment.trim().to_ascii_lowercase().as_str() {
        "bullish" => "bullish",
        "cautious" => "cautious",
        "bearish" => "bearish",
        _ => "neutral",
    };
    let cmm_risk = if inputs.cmm_available && inputs.cmm_risk_off_prob.is_finite() {
        inputs.cmm_risk_off_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cmm_bull = if inputs.cmm_available && inputs.cmm_bull_prob.is_finite() {
        inputs.cmm_bull_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 1. Normalized real-signal risk components in [0.0, 1.0]
    let vol_stress = ((avg_vol - 0.80) / 2.70).clamp(0.0, 1.0);
    let sentiment_nudge = match news_sent {
        "bearish" => 0.10,
        "cautious" => 0.04,
        "bullish" => -0.05,
        _ => 0.0,
    };
    let news_stress = ((news_risk / 9.0) + sentiment_nudge).clamp(0.0, 1.0);
    let cmm_stress = if inputs.cmm_available {
        ((cmm_risk - 0.15) / 0.65).clamp(0.0, 1.0)
    } else {
        0.40
    };
    let breadth_weak = 1.0 - (breadth / 100.0);
    let dd_stress = (avg_dd / 10.0).clamp(0.0, 1.0);
    let mkt_weakness = (0.60 * breadth_weak + 0.40 * dd_stress).clamp(0.0, 1.0);

    // Real RSI-14 overheating / capitulation caution
    let rsi_cushion = if avg_rsi >= 72.0 {
        0.08
    } else if avg_rsi > 0.0 && avg_rsi <= 26.0 && avg_dd >= 5.0 {
        0.05
    } else {
        0.0
    };

    // 2. Real UTC session liquidity cushion (weekend & daily close rollover)
    let weekday = inputs.utc_now.weekday();
    let hour = inputs.utc_now.hour();
    let is_weekend = matches!(weekday, Weekday::Sat | Weekday::Sun);
    let is_rollover = hour == 23 || hour == 0;
    let is_us_open_vol = (13..=15).contains(&hour) && vol_stress > 0.45;
    let session_cushion = if is_weekend {
        0.06
    } else if is_rollover || is_us_open_vol {
        0.03
    } else {
        0.0
    };

    let universe_cushion = if inputs.shariah_compliant_count < 4 {
        0.06
    } else {
        0.0
    };
    let cmm_bull_relief = if inputs.cmm_available && cmm_bull >= 0.62 && cmm_risk <= 0.28 {
        0.05
    } else {
        0.0
    };

    let mut stress = (0.30 * vol_stress
        + 0.25 * news_stress
        + 0.22 * cmm_stress
        + 0.18 * mkt_weakness
        + rsi_cushion
        + session_cushion
        + universe_cushion
        - cmm_bull_relief)
        .clamp(0.0, 1.0);

    // 3. Fail-closed single-factor floors so severe news, Market Memory stress, extreme
    //    volatility, or temporarily unreachable quotes are never averaged away.
    if inputs.scanned_pairs == 0 {
        stress = stress.max(0.70);
    }
    if news_risk >= 7.5 && news_sent == "bearish" {
        stress = stress.max(0.75);
    }
    if inputs.cmm_available && cmm_risk >= 0.70 {
        stress = stress.max(0.72);
    }
    if avg_vol >= 3.4 {
        stress = stress.max(0.72);
    }

    let curved = stress.powf(0.88).clamp(0.0, 1.0);

    let dynamic_max_coin_pct = round1((24.0 - 16.0 * curved).clamp(8.0, 24.0));
    let dynamic_cash_reserve_pct = round1((12.0 + 33.0 * curved).clamp(12.0, 45.0));
    let dynamic_daily_loss_stop_pct = round1((4.0 - 2.5 * curved).clamp(1.5, 4.0));
    let dynamic_max_drawdown_pct = round1((12.0 - 7.0 * curved).clamp(5.0, 12.0));

    let regime = if inputs.scanned_pairs == 0 {
        "Defensive Risk-Off"
    } else if stress >= 0.66
        || (inputs.cmm_available && cmm_risk >= 0.68)
        || (news_risk >= 7.5 && news_sent == "bearish")
    {
        "Defensive Risk-Off"
    } else if avg_vol >= 2.2 || stress >= 0.46 {
        "Elevated Volatility"
    } else if stress <= 0.26 && breadth >= 60.0 && avg_vol <= 1.65 && news_risk <= 3.5 {
        "Calm Uptrend"
    } else {
        "Balanced Market"
    };

    let session_note = if is_weekend {
        " A small weekend liquidity buffer is included."
    } else if is_rollover {
        " A small daily close rollover buffer is included."
    } else {
        ""
    };

    let account_note = if inputs.account_snapshot.total_usd > 0.0 {
        format!(
            " Account verified with ${:.2} total (${:.2} free cash).",
            inputs.account_snapshot.total_usd, inputs.account_snapshot.free_cash_usd
        )
    } else {
        String::new()
    };

    let rationale = if inputs.scanned_pairs == 0 {
        format!(
            "Live candle quotes could not be reached right now, so Aras AI is holding defensive limits ({:.1}% cash reserve and {:.1}% max per coin) across {} Shariah-screened coins until fresh market data arrives.{}{}",
            dynamic_cash_reserve_pct,
            dynamic_max_coin_pct,
            inputs.shariah_compliant_count,
            account_note,
            session_note
        )
    } else {
        let vol_desc = if avg_vol <= 1.3 {
            "calm"
        } else if avg_vol <= 2.2 {
            "moderate"
        } else {
            "elevated"
        };
        let news_desc = match news_sent {
            "bullish" => "supportive",
            "bearish" => "bearish",
            "cautious" => "cautious",
            _ => "steady",
        };
        let rsi_clause = if avg_rsi > 0.0 {
            let rsi_tag = if avg_rsi >= 70.0 {
                "overheated"
            } else if avg_rsi <= 35.0 {
                "oversold"
            } else {
                "healthy"
            };
            format!(", {} RSI ({:.0})", rsi_tag, avg_rsi)
        } else {
            String::new()
        };
        let mem_clause = if inputs.cmm_available {
            let mem_level = if cmm_risk >= 0.65 {
                "high caution"
            } else if cmm_risk >= 0.40 {
                "balanced caution"
            } else {
                "low risk"
            };
            format!(
                " and Market Memory showing {} ({:.0}%)",
                mem_level,
                cmm_risk * 100.0
            )
        } else {
            String::new()
        };
        format!(
            "Scanned {} Shariah-screened Spot pairs with {} price swings ({:.2}%), {:.0}% upward trend breadth{}, {} news tone{}, setting a {:.1}% cash reserve and {:.1}% max per coin while keeping 1x Spot and Shariah checks locked.{}{}",
            inputs.scanned_pairs,
            vol_desc,
            avg_vol,
            breadth,
            rsi_clause,
            news_desc,
            mem_clause,
            dynamic_cash_reserve_pct,
            dynamic_max_coin_pct,
            account_note,
            session_note
        )
    };

    let acct_total = round2(inputs.account_snapshot.total_usd);
    let acct_free = round2(inputs.account_snapshot.free_cash_usd);
    let held_syms = inputs.account_snapshot.held_halal_symbols.clone();

    AutonomousCalibration {
        status: "active".to_string(),
        regime: regime.to_string(),
        dynamic_max_coin_pct,
        dynamic_cash_reserve_pct,
        dynamic_daily_loss_stop_pct,
        dynamic_max_drawdown_pct,
        signals: AutonomousSignals {
            shariah_compliant_count: inputs.shariah_compliant_count,
            scanned_pairs: inputs.scanned_pairs,
            avg_volatility_pct: round2(avg_vol),
            trend_breadth_pct: round1(breadth),
            avg_rsi_14: round1(avg_rsi),
            news_risk_score: round1(news_risk),
            news_sentiment: news_sent.to_string(),
            cmm_risk_off_prob: round2(cmm_risk),
            active_mode,
            execution_mode,
            account_total_usd: acct_total,
            free_cash_usd: acct_free,
            held_halal_symbols: held_syms,
        },
        recommended_coins: inputs.recommended_coins.clone(),
        account_snapshot: inputs.account_snapshot.clone(),
        rationale,
        updated_at_iso,
    }
}

/// Applies user profile limits as hard upper ceilings / reserve floors even in Autonomous mode.
pub fn enforce_profile_risk_caps(
    cal: &mut AutonomousCalibration,
    profile: &crate::ledger::UserProfile,
) {
    let max_coin = profile.max_coin_alloc_pct.clamp(2.0, 50.0);
    let reserve_floor = profile.reserve_cash_pct.clamp(0.0, 80.0);
    let daily_stop = profile.daily_loss_stop_pct.clamp(0.5, 15.0);
    let max_dd = profile.max_drawdown_pct.clamp(2.0, 35.0);

    cal.dynamic_max_coin_pct = round1(cal.dynamic_max_coin_pct.min(max_coin));
    cal.dynamic_cash_reserve_pct = round1(cal.dynamic_cash_reserve_pct.max(reserve_floor));
    cal.dynamic_daily_loss_stop_pct = round1(cal.dynamic_daily_loss_stop_pct.min(daily_stop));
    cal.dynamic_max_drawdown_pct = round1(cal.dynamic_max_drawdown_pct.min(max_dd));
}

/// Builds the exact same `AutonomousCalibration` as `calibrate_from_cycle_data` but is
/// strictly read-only: never saves calibration state, never touches `app_meta`, and never
/// persists CMM timestamps. Used by shadow-only bridge evaluations.
#[allow(clippy::too_many_arguments)]
pub fn preview_calibration_from_cycle_data(
    ledger: &LedgerDb,
    vault: &VaultManager,
    execution_mode: &str,
    shariah_compliant_count: usize,
    candles_1h_map: &HashMap<String, Vec<CandlePoint>>,
    news_items: &[NewsItem],
    cmm_lookup: &HashMap<String, CmmStepSignal>,
    usd_to_aed: f64,
    utc_now: DateTime<Utc>,
) -> AutonomousCalibration {
    let has_key = has_matching_binance_key(vault, execution_mode);
    let (account_snapshot, held_map) = read_synced_account_snapshot(ledger, has_key, usd_to_aed);
    let excluded_set: HashSet<String> = ledger
        .get_excluded_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let pinned_set: HashSet<String> = ledger
        .get_pinned_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let filtered_candles: HashMap<String, Vec<CandlePoint>> = candles_1h_map
        .iter()
        .filter(|(sym, _)| !excluded_set.contains(&sym.to_ascii_uppercase()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let symbols: Vec<String> = filtered_candles.keys().cloned().collect();
    let mut market = summarize_candle_market_detailed(&filtered_candles, None, &held_map);
    for c in &mut market.recommended_coins {
        c.pinned = pinned_set.contains(&c.symbol);
    }
    let (news_risk_score, news_sentiment) = summarize_news_signals(news_items, &symbols);
    let (cmm_risk_off_prob, cmm_bull_prob, cmm_available) = summarize_cmm_signals(cmm_lookup);

    let mut cal = compute_calibration(&CalibrationInputs {
        has_matching_key: has_key,
        active_mode: normalize_active_mode(execution_mode),
        execution_mode: normalize_execution_mode(execution_mode),
        shariah_compliant_count,
        scanned_pairs: market.scanned_pairs,
        avg_volatility_pct: market.avg_volatility_pct,
        trend_breadth_pct: market.trend_breadth_pct,
        avg_rsi_14: market.avg_rsi_14,
        avg_downside_dd_pct: market.avg_downside_dd_pct,
        news_risk_score,
        news_sentiment,
        cmm_risk_off_prob,
        cmm_bull_prob,
        cmm_available,
        recommended_coins: market.recommended_coins,
        account_snapshot,
        utc_now,
    });
    if let Ok(profile) = ledger.get_profile() {
        enforce_profile_risk_caps(&mut cal, &profile);
    }
    cal
}

/// Builds a fresh `AutonomousCalibration` directly from already-scanned cycle data
/// inside `SpotEngine::run_cycle` (zero redundant HTTP calls) and persists it cleanly.
pub fn calibrate_from_cycle_data(
    ledger: &LedgerDb,
    vault: &VaultManager,
    execution_mode: &str,
    shariah_compliant_count: usize,
    candles_1h_map: &HashMap<String, Vec<CandlePoint>>,
    news_items: &[NewsItem],
    cmm_lookup: &HashMap<String, CmmStepSignal>,
    usd_to_aed: f64,
) -> AutonomousCalibration {
    let cal = preview_calibration_from_cycle_data(
        ledger,
        vault,
        execution_mode,
        shariah_compliant_count,
        candles_1h_map,
        news_items,
        cmm_lookup,
        usd_to_aed,
        Utc::now(),
    );
    if !cmm_lookup.is_empty() {
        let newest_ts = candles_1h_map
            .get("BTCUSDT")
            .and_then(|v| v.last().map(|b| b.ts_ms))
            .or_else(|| {
                candles_1h_map
                    .values()
                    .filter_map(|v| v.last().map(|b| b.ts_ms))
                    .max()
            })
            .unwrap_or(0);
        if newest_ts > 0 {
            let _ = ledger.set_meta(CMM_LAST_BAR_TS_KEY, &newest_ts.to_string());
        }
    }
    save_calibration(ledger, &cal);
    cal
}

/// Runs a live calibration pass scanning Shariah-screened Spot coins, multi-timeframe candles,
/// RSI-14, real synced account balances, sanitized News Radar, and trained Market Memory (CMM),
/// then persists the result.
pub async fn recalibrate_live(
    ledger: &LedgerDb,
    vault: &VaultManager,
    brain: &BrainEngine,
) -> AutonomousCalibration {
    let profile = ledger.get_profile().unwrap_or_default();
    let exec_mode = normalize_execution_mode(&profile.execution_mode);
    let active_mode = normalize_active_mode(&exec_mode);
    let (shariah_count, scan_pairs) =
        list_shariah_compliant_universe(ledger, &profile.shariah_strictness);
    let has_key = has_matching_binance_key(vault, &exec_mode);

    if !has_key {
        let cal = compute_calibration(&CalibrationInputs {
            has_matching_key: false,
            active_mode,
            execution_mode: exec_mode,
            shariah_compliant_count: shariah_count,
            scanned_pairs: 0,
            avg_volatility_pct: 0.0,
            trend_breadth_pct: 0.0,
            avg_rsi_14: 0.0,
            avg_downside_dd_pct: 0.0,
            news_risk_score: 0.0,
            news_sentiment: "neutral".to_string(),
            cmm_risk_off_prob: 0.0,
            cmm_bull_prob: 0.0,
            cmm_available: false,
            recommended_coins: Vec::new(),
            account_snapshot: AccountSnapshotView::default(),
            utc_now: Utc::now(),
        });
        save_calibration(ledger, &cal);
        return cal;
    }

    let fx = brain.cached_fx_or_default();
    let usd_to_aed = *fx.rates.get("AED").unwrap_or(&3.6725);
    let (account_snapshot, held_map) = read_synced_account_snapshot(ledger, true, usd_to_aed);

    // Ensure user's currently held (non-excluded) Halal coins are included in the live candle/RSI scan
    let excluded_set: HashSet<String> = ledger
        .get_excluded_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let pinned_set: HashSet<String> = ledger
        .get_pinned_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let mut pairs_to_scan = scan_pairs.clone();
    for held_sym in &account_snapshot.held_halal_symbols {
        if !excluded_set.contains(&held_sym.to_ascii_uppercase())
            && !pairs_to_scan.contains(held_sym)
            && pairs_to_scan.len() < 10
        {
            pairs_to_scan.push(held_sym.clone());
        }
    }

    // Fetch multi-timeframe live Spot candles in parallel alongside News Radar (bounded timeout)
    let mut candle_tasks: JoinSet<(String, Vec<CandlePoint>)> = JoinSet::new();
    for sym in pairs_to_scan.iter().take(8) {
        let sym_c = sym.clone();
        candle_tasks.spawn(async move {
            let pts = tokio::time::timeout(
                std::time::Duration::from_secs(6),
                fetch_spot_candles_ohlcv(&sym_c, "1W", false),
            )
            .await
            .unwrap_or_default();
            (sym_c, pts)
        });
    }
    let btc_15m_fut = async {
        tokio::time::timeout(
            std::time::Duration::from_secs(6),
            fetch_spot_candles_ohlcv("BTCUSDT", "1D", false),
        )
        .await
        .unwrap_or_default()
    };
    let news_fut = brain.get_live_news_feed(ledger, false);
    let (btc_15m, news) = tokio::join!(btc_15m_fut, news_fut);

    let mut candles_1h_map: HashMap<String, Vec<CandlePoint>> = HashMap::new();
    while let Some(joined) = candle_tasks.join_next().await {
        if let Ok((sym, pts)) = joined {
            if pts.len() >= 24 {
                candles_1h_map.insert(sym, pts);
            }
        }
    }

    // Evaluate Market Memory (CMM) without double-stepping the same hourly candle timestamp
    let mut cmm_lookup: HashMap<String, CmmStepSignal> = HashMap::new();
    let cmm_trained = brain.cmm_status(ledger).trained;
    if cmm_trained && !candles_1h_map.is_empty() {
        let btc_bars = candles_1h_map.get("BTCUSDT").cloned().unwrap_or_default();
        let newest_bar_ts = btc_bars
            .last()
            .map(|b| b.ts_ms)
            .or_else(|| {
                candles_1h_map
                    .values()
                    .filter_map(|v| v.last().map(|b| b.ts_ms))
                    .max()
            })
            .unwrap_or(0);
        let prev_bar_ts = ledger
            .get_meta(CMM_LAST_BAR_TS_KEY, "0")
            .parse::<i64>()
            .unwrap_or(0);
        let saved_states = ledger.load_cmm_states().unwrap_or_default();
        let should_advance_persistent =
            saved_states.is_empty() || (newest_bar_ts > 0 && newest_bar_ts > prev_bar_ts);

        if should_advance_persistent {
            for (sym, bars) in &candles_1h_map {
                let ref_btc = if btc_bars.is_empty() { bars } else { &btc_bars };
                let obs_seq = build_cmm_obs_seq(bars, ref_btc);
                if let Some(sig) = brain.step_cmm_symbol_bars(ledger, sym, &obs_seq) {
                    cmm_lookup.insert(sym.clone(), sig);
                }
            }
            if newest_bar_ts > 0 {
                let _ = ledger.set_meta(CMM_LAST_BAR_TS_KEY, &newest_bar_ts.to_string());
            }
        } else {
            let mut probe = CmmEngine::load_default();
            probe.import_states(saved_states);
            for (sym, bars) in &candles_1h_map {
                let ref_btc = if btc_bars.is_empty() { bars } else { &btc_bars };
                let obs_seq = build_cmm_obs_seq(bars, ref_btc);
                let sym_u = sym.to_ascii_uppercase();
                let sig = if probe
                    .export_states()
                    .get(&sym_u)
                    .map(|s| s.step_count)
                    .unwrap_or(0)
                    == 0
                {
                    let mut last_sig = None;
                    for obs in &obs_seq {
                        last_sig = probe.step_symbol(&sym_u, obs);
                    }
                    last_sig
                } else if let Some(obs) = obs_seq.last() {
                    probe.step_symbol(&sym_u, obs)
                } else {
                    None
                };
                if let Some(s) = sig {
                    cmm_lookup.insert(sym.clone(), s);
                }
            }
        }
    }

    let mut market = summarize_candle_market_detailed(&candles_1h_map, Some(&btc_15m), &held_map);
    market
        .recommended_coins
        .retain(|c| !excluded_set.contains(&c.symbol));
    for c in &mut market.recommended_coins {
        c.pinned = pinned_set.contains(&c.symbol);
    }
    let (news_risk_score, news_sentiment) = summarize_news_signals(&news.items, &pairs_to_scan);
    let (cmm_risk_off_prob, cmm_bull_prob, cmm_available) = summarize_cmm_signals(&cmm_lookup);

    // Re-verify matching key before persisting so a concurrent key deletion can never race
    let still_has_key = has_matching_binance_key(vault, &exec_mode);
    let (fresh_acct, _) = read_synced_account_snapshot(ledger, still_has_key, usd_to_aed);
    let mut cal = compute_calibration(&CalibrationInputs {
        has_matching_key: still_has_key,
        active_mode,
        execution_mode: exec_mode,
        shariah_compliant_count: shariah_count,
        scanned_pairs: market.scanned_pairs,
        avg_volatility_pct: market.avg_volatility_pct,
        trend_breadth_pct: market.trend_breadth_pct,
        avg_rsi_14: market.avg_rsi_14,
        avg_downside_dd_pct: market.avg_downside_dd_pct,
        news_risk_score,
        news_sentiment,
        cmm_risk_off_prob,
        cmm_bull_prob,
        cmm_available,
        recommended_coins: market.recommended_coins,
        account_snapshot: fresh_acct,
        utc_now: Utc::now(),
    });
    enforce_profile_risk_caps(&mut cal, &profile);
    save_calibration(ledger, &cal);
    cal
}

/// Fast synchronous state resolver for `GET /api/state` (zero network calls).
/// Always enforces fail-closed `awaiting_api_key` if no matching verified key exists.
pub fn resolve_current_calibration(
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> AutonomousCalibration {
    let profile = ledger.get_profile().unwrap_or_default();
    let exec_mode = normalize_execution_mode(&profile.execution_mode);
    let active_mode = normalize_active_mode(&exec_mode);
    let (shariah_count, _) =
        list_shariah_compliant_universe(ledger, &profile.shariah_strictness);
    let has_key = has_matching_binance_key(vault, &exec_mode);

    if !has_key {
        return compute_calibration(&CalibrationInputs {
            has_matching_key: false,
            active_mode,
            execution_mode: exec_mode,
            shariah_compliant_count: shariah_count,
            scanned_pairs: 0,
            avg_volatility_pct: 0.0,
            trend_breadth_pct: 0.0,
            avg_rsi_14: 0.0,
            avg_downside_dd_pct: 0.0,
            news_risk_score: 0.0,
            news_sentiment: "neutral".to_string(),
            cmm_risk_off_prob: 0.0,
            cmm_bull_prob: 0.0,
            cmm_available: false,
            recommended_coins: Vec::new(),
            account_snapshot: AccountSnapshotView::default(),
            utc_now: Utc::now(),
        });
    }

    let (fresh_acct, _) = read_synced_account_snapshot(ledger, true, 3.6725);
    let excluded_set: HashSet<String> = ledger
        .get_excluded_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    let pinned_set: HashSet<String> = ledger
        .get_pinned_coins()
        .into_iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();
    if let Some(mut saved) = load_calibration(ledger) {
        if saved.status == "active" && saved.signals.active_mode == active_mode {
            saved.signals.shariah_compliant_count = shariah_count;
            saved.signals.execution_mode = exec_mode;
            saved.signals.account_total_usd = fresh_acct.total_usd;
            saved.signals.free_cash_usd = fresh_acct.free_cash_usd;
            saved.signals.held_halal_symbols = fresh_acct.held_halal_symbols.clone();
            saved
                .recommended_coins
                .retain(|c| !excluded_set.contains(&c.symbol));
            for c in &mut saved.recommended_coins {
                c.pinned = pinned_set.contains(&c.symbol);
            }
            saved.account_snapshot = fresh_acct;
            enforce_profile_risk_caps(&mut saved, &profile);
            return saved;
        }
    }

    // Matching key exists, initial live scan not persisted yet: return honest fail-closed defensive stance
    let mut fallback = compute_calibration(&CalibrationInputs {
        has_matching_key: true,
        active_mode,
        execution_mode: exec_mode,
        shariah_compliant_count: shariah_count,
        scanned_pairs: 0,
        avg_volatility_pct: 0.0,
        trend_breadth_pct: 0.0,
        avg_rsi_14: 0.0,
        avg_downside_dd_pct: 0.0,
        news_risk_score: 0.0,
        news_sentiment: "neutral".to_string(),
        cmm_risk_off_prob: 0.0,
        cmm_bull_prob: 0.0,
        cmm_available: false,
        recommended_coins: Vec::new(),
        account_snapshot: fresh_acct,
        utc_now: Utc::now(),
    });
    enforce_profile_risk_caps(&mut fallback, &profile);
    fallback
}

/// Resets persisted calibration cleanly when a key is added/deleted or execution mode switches.
pub fn sync_calibration_after_key_change(
    ledger: &LedgerDb,
    vault: &VaultManager,
) -> AutonomousCalibration {
    let cal = resolve_current_calibration(ledger, vault);
    save_calibration(ledger, &cal);
    cal
}

pub fn save_calibration(ledger: &LedgerDb, cal: &AutonomousCalibration) {
    if let Ok(raw) = serde_json::to_string(cal) {
        let _ = ledger.set_meta(AUTONOMOUS_META_KEY, &raw);
    }
}

pub fn load_calibration(ledger: &LedgerDb) -> Option<AutonomousCalibration> {
    let raw = ledger.get_meta(AUTONOMOUS_META_KEY, "");
    if raw.trim().is_empty() {
        return None;
    }
    serde_json::from_str::<AutonomousCalibration>(&raw).ok()
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round_price(v: f64) -> f64 {
    if v >= 100.0 {
        (v * 100.0).round() / 100.0
    } else if v >= 1.0 {
        (v * 1000.0).round() / 1000.0
    } else {
        (v * 100_000.0).round() / 100_000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn weekday_utc() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 2, 10, 0, 0)
            .single()
            .expect("valid utc")
    }

    fn weekend_utc() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 5, 10, 0, 0)
            .single()
            .expect("valid utc")
    }

    fn base_inputs() -> CalibrationInputs {
        CalibrationInputs {
            has_matching_key: true,
            active_mode: "testnet".to_string(),
            execution_mode: "testnet".to_string(),
            shariah_compliant_count: 12,
            scanned_pairs: 8,
            avg_volatility_pct: 1.50,
            trend_breadth_pct: 50.0,
            avg_rsi_14: 54.0,
            avg_downside_dd_pct: 2.5,
            news_risk_score: 2.5,
            news_sentiment: "neutral".to_string(),
            cmm_risk_off_prob: 0.35,
            cmm_bull_prob: 0.50,
            cmm_available: true,
            recommended_coins: Vec::new(),
            account_snapshot: AccountSnapshotView::default(),
            utc_now: weekday_utc(),
        }
    }

    #[test]
    fn missing_api_key_returns_awaiting_api_key_with_clean_plain_english() {
        let mut inp = base_inputs();
        inp.has_matching_key = false;
        inp.shariah_compliant_count = 14;
        let cal = compute_calibration(&inp);

        assert_eq!(cal.status, "awaiting_api_key");
        assert_eq!(cal.regime, "Awaiting Exchange Key");
        assert_eq!(cal.signals.shariah_compliant_count, 14);
        assert_eq!(cal.signals.scanned_pairs, 0);
        assert_eq!(cal.signals.avg_rsi_14, 0.0);
        assert_eq!(cal.signals.active_mode, "testnet");
        assert!(!cal.rationale.contains('—'));
        assert!(!cal.regime.contains('—'));
    }

    #[test]
    fn advisory_and_auto_guarded_modes_map_to_live_network() {
        assert_eq!(normalize_active_mode("testnet"), "testnet");
        assert_eq!(normalize_active_mode("advisory"), "live");
        assert_eq!(normalize_active_mode("auto_guarded"), "live");
        assert_eq!(normalize_active_mode("live"), "live");
        assert_eq!(normalize_execution_mode("advisory"), "advisory");
        assert_eq!(normalize_execution_mode("auto_guarded"), "auto_guarded");
        assert_eq!(normalize_execution_mode("testnet"), "testnet");
    }

    #[test]
    fn calm_uptrend_lowers_cash_reserve_and_raises_coin_sizing_vs_defensive_stress() {
        let mut calm_in = base_inputs();
        calm_in.avg_volatility_pct = 0.90;
        calm_in.trend_breadth_pct = 87.5;
        calm_in.avg_rsi_14 = 56.0;
        calm_in.avg_downside_dd_pct = 0.6;
        calm_in.news_risk_score = 1.0;
        calm_in.news_sentiment = "bullish".to_string();
        calm_in.cmm_risk_off_prob = 0.18;
        calm_in.cmm_bull_prob = 0.72;
        let calm = compute_calibration(&calm_in);

        let mut stress_in = base_inputs();
        stress_in.avg_volatility_pct = 3.60;
        stress_in.trend_breadth_pct = 12.5;
        stress_in.avg_rsi_14 = 24.0;
        stress_in.avg_downside_dd_pct = 9.0;
        stress_in.news_risk_score = 8.5;
        stress_in.news_sentiment = "bearish".to_string();
        stress_in.cmm_risk_off_prob = 0.78;
        stress_in.cmm_bull_prob = 0.22;
        let stressed = compute_calibration(&stress_in);

        assert_eq!(calm.status, "active");
        assert_eq!(calm.regime, "Calm Uptrend");
        assert_eq!(stressed.status, "active");
        assert_eq!(stressed.regime, "Defensive Risk-Off");
        assert!((calm.signals.avg_rsi_14 - 56.0).abs() < 0.1);
        assert!((stressed.signals.avg_rsi_14 - 24.0).abs() < 0.1);

        assert!(calm.dynamic_cash_reserve_pct < stressed.dynamic_cash_reserve_pct - 15.0);
        assert!(calm.dynamic_max_coin_pct > stressed.dynamic_max_coin_pct + 8.0);
        assert!(calm.dynamic_daily_loss_stop_pct > stressed.dynamic_daily_loss_stop_pct);
        assert!(calm.dynamic_max_drawdown_pct > stressed.dynamic_max_drawdown_pct);

        for c in [&calm, &stressed] {
            assert!((8.0..=24.0).contains(&c.dynamic_max_coin_pct));
            assert!((12.0..=45.0).contains(&c.dynamic_cash_reserve_pct));
            assert!((1.5..=4.0).contains(&c.dynamic_daily_loss_stop_pct));
            assert!((5.0..=12.0).contains(&c.dynamic_max_drawdown_pct));
            assert!(!c.rationale.contains('—'));
            assert!(!c.rationale.contains("CMM"));
            assert!(!c.rationale.contains("ATR"));
        }
    }

    #[test]
    fn overheated_rsi_raises_cash_reserve_and_trims_sizing() {
        let normal = compute_calibration(&base_inputs());
        let mut hot_in = base_inputs();
        hot_in.avg_rsi_14 = 78.0;
        let hot = compute_calibration(&hot_in);

        assert!(hot.dynamic_cash_reserve_pct > normal.dynamic_cash_reserve_pct);
        assert!(hot.dynamic_max_coin_pct < normal.dynamic_max_coin_pct);
        assert!(hot.rationale.contains("overheated RSI"));
    }

    #[test]
    fn elevated_volatility_and_weekend_liquidity_raise_reserve_and_trim_sizing() {
        let mut base_in = base_inputs();
        base_in.active_mode = "live".to_string();
        base_in.execution_mode = "auto_guarded".to_string();
        base_in.shariah_compliant_count = 10;
        let base_weekday = compute_calibration(&base_in);

        let mut wk_in = base_in.clone();
        wk_in.utc_now = weekend_utc();
        let same_weekend = compute_calibration(&wk_in);

        let mut hv_in = base_in;
        hv_in.avg_volatility_pct = 2.75;
        hv_in.avg_downside_dd_pct = 4.0;
        hv_in.news_risk_score = 4.5;
        hv_in.news_sentiment = "cautious".to_string();
        hv_in.cmm_risk_off_prob = 0.48;
        hv_in.cmm_bull_prob = 0.45;
        let high_vol = compute_calibration(&hv_in);

        assert_eq!(base_weekday.regime, "Balanced Market");
        assert_eq!(high_vol.regime, "Elevated Volatility");
        assert!(same_weekend.dynamic_cash_reserve_pct > base_weekday.dynamic_cash_reserve_pct);
        assert!(same_weekend.dynamic_max_coin_pct < base_weekday.dynamic_max_coin_pct);
        assert!(same_weekend.rationale.contains("weekend"));
        assert!(high_vol.dynamic_cash_reserve_pct > base_weekday.dynamic_cash_reserve_pct);
        assert!(high_vol.dynamic_max_coin_pct < base_weekday.dynamic_max_coin_pct);
    }

    #[test]
    fn severe_bearish_news_or_cmm_risk_off_forces_defensive_regime_even_before_candles_spike() {
        let mut news_in = base_inputs();
        news_in.avg_volatility_pct = 1.0;
        news_in.trend_breadth_pct = 75.0;
        news_in.avg_downside_dd_pct = 1.0;
        news_in.news_risk_score = 8.2;
        news_in.news_sentiment = "bearish".to_string();
        news_in.cmm_risk_off_prob = 0.25;
        let news_shock = compute_calibration(&news_in);
        assert_eq!(news_shock.regime, "Defensive Risk-Off");
        assert!(news_shock.dynamic_cash_reserve_pct >= 35.0);
        assert!(news_shock.dynamic_max_coin_pct <= 13.0);

        let mut cmm_in = base_inputs();
        cmm_in.avg_volatility_pct = 1.1;
        cmm_in.trend_breadth_pct = 75.0;
        cmm_in.avg_downside_dd_pct = 1.0;
        cmm_in.news_risk_score = 1.0;
        cmm_in.cmm_risk_off_prob = 0.75;
        let cmm_shock = compute_calibration(&cmm_in);
        assert_eq!(cmm_shock.regime, "Defensive Risk-Off");
        assert!(cmm_shock.dynamic_cash_reserve_pct >= 34.0);
        assert!(cmm_shock.dynamic_max_coin_pct <= 13.0);
    }

    #[test]
    fn summarize_news_and_candles_extract_real_rsi_and_recommended_coins() {
        let bearish_items = vec![NewsItem {
            id: "1".into(),
            ts_iso: "2026-12-02T09:00:00Z".into(),
            source: "CoinDesk".into(),
            category: "security".into(),
            title: "Major exchange hack drained hot wallet and halts withdrawal".into(),
            summary: "Liquidity shock spreads across BTC markets.".into(),
            url: String::new(),
            sentiment: "bearish".into(),
            sanitized: true,
        }];
        let (risk_bear, sent_bear) =
            summarize_news_signals(&bearish_items, &["BTCUSDT".to_string()]);
        assert!(risk_bear >= 6.5, "expected high news risk, got {risk_bear}");
        assert_eq!(sent_bear, "bearish");

        let bullish_items = vec![NewsItem {
            id: "2".into(),
            ts_iso: "2026-12-02T09:00:00Z".into(),
            source: "Decrypt".into(),
            category: "adoption".into(),
            title: "Spot Bitcoin ETF inflows surge on institutional custody adoption".into(),
            summary: "Steady Spot accumulation continues.".into(),
            url: String::new(),
            sentiment: "bullish".into(),
            sanitized: true,
        }];
        let (risk_bull, sent_bull) =
            summarize_news_signals(&bullish_items, &["BTCUSDT".to_string()]);
        assert!(risk_bull < 2.0, "expected low news risk, got {risk_bull}");
        assert_eq!(sent_bull, "bullish");

        let mut up_bars = Vec::new();
        let mut px = 100.0;
        for i in 0..80 {
            px *= if i % 4 == 0 { 0.998 } else { 1.0025 };
            up_bars.push(CandlePoint {
                ts_ms: i * 3_600_000,
                open: px * 0.999,
                high: px * 1.004,
                low: px * 0.996,
                close: px,
                volume: 500.0,
            });
        }
        let mut map = HashMap::new();
        map.insert("BTCUSDT".to_string(), up_bars);
        let mut held = HashMap::new();
        held.insert("BTCUSDT".to_string(), 420.5);
        let summary = summarize_candle_market_detailed(&map, None, &held);
        assert_eq!(summary.scanned_pairs, 1);
        assert!(summary.avg_volatility_pct < 1.2);
        assert!((summary.trend_breadth_pct - 100.0).abs() < 0.1);
        assert!(summary.avg_rsi_14 > 50.0 && summary.avg_rsi_14 <= 100.0);
        assert_eq!(summary.recommended_coins.len(), 1);
        assert_eq!(summary.recommended_coins[0].symbol, "BTCUSDT");
        assert_eq!(summary.recommended_coins[0].asset, "BTC");
        assert_eq!(summary.recommended_coins[0].held_usd, 420.5);
        assert!(summary.recommended_coins[0].shariah_ok);
        assert_eq!(summary.recommended_coins[0].trend_label, "Uptrend");
    }

    #[test]
    fn suggested_budgets_derive_strictly_from_actual_account_balance() {
        assert!(build_suggested_budgets(0.0).is_empty());
        let opts_10k = build_suggested_budgets(10_000.0);
        assert_eq!(opts_10k.len(), 4);
        assert_eq!(opts_10k[0].amount_usd, 2500.0);
        assert_eq!(opts_10k[1].amount_usd, 5000.0);
        assert_eq!(opts_10k[2].amount_usd, 7500.0);
        assert_eq!(opts_10k[3].amount_usd, 10000.0);

        let opts_small = build_suggested_budgets(60.0);
        assert_eq!(opts_small.len(), 2);
        assert_eq!(opts_small[0].amount_usd, 30.0);
        assert_eq!(opts_small[1].amount_usd, 60.0);
    }

    #[test]
    fn resolve_current_calibration_enforces_matching_key_and_persists_cleanly() {
        let dir = std::env::temp_dir().join(format!("sbta_auto_test_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = VaultManager::open_at(dir.clone()).expect("vault");
        let ledger = LedgerDb::open(&dir).expect("ledger");

        let fake_active = compute_calibration(&base_inputs());
        save_calibration(&ledger, &fake_active);

        let resolved = resolve_current_calibration(&ledger, &vault);
        assert_eq!(resolved.status, "awaiting_api_key");
        assert_eq!(resolved.regime, "Awaiting Exchange Key");
        assert!(!resolved.account_snapshot.connected);
        assert!(resolved.signals.shariah_compliant_count > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_risk_limits_act_as_hard_ceilings_in_autonomous_mode() {
        let mut cal = compute_calibration(&base_inputs());
        let mut profile = crate::ledger::UserProfile::default();
        profile.max_coin_alloc_pct = 10.0;
        profile.reserve_cash_pct = 35.0;
        profile.daily_loss_stop_pct = 1.5;
        profile.max_drawdown_pct = 5.0;
        enforce_profile_risk_caps(&mut cal, &profile);
        assert!(cal.dynamic_max_coin_pct <= 10.0);
        assert!(cal.dynamic_cash_reserve_pct >= 35.0);
        assert!(cal.dynamic_daily_loss_stop_pct <= 1.5);
        assert!(cal.dynamic_max_drawdown_pct <= 5.0);
    }

    #[test]
    fn preview_calibration_is_read_only_while_calibrate_persists() {
        let dir = std::env::temp_dir().join(format!("sbta_auto_preview_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = VaultManager::open_at(dir.clone()).expect("vault");
        let ledger = LedgerDb::open(&dir).expect("ledger");
        let mut candles = HashMap::new();
        let mut bars = Vec::new();
        let mut px = 100.0;
        for i in 0..80 {
            px *= if i % 4 == 0 { 0.998 } else { 1.0025 };
            bars.push(CandlePoint {
                ts_ms: i * 3_600_000,
                open: px * 0.999,
                high: px * 1.004,
                low: px * 0.996,
                close: px,
                volume: 500.0,
            });
        }
        let last_ts = bars.last().map(|b| b.ts_ms).unwrap_or(0);
        candles.insert("BTCUSDT".to_string(), bars);
        let cmm: HashMap<String, CmmStepSignal> = HashMap::from([(
            "BTCUSDT".to_string(),
            CmmStepSignal {
                trained: true,
                bull_edge_prob: 0.2,
                vol_regime: 0.8,
                risk_off_score: 0.85,
                conviction: 0.9,
                sink_attention_share: 0.1,
                ltm_attention_share: 0.2,
                step_count: 3,
            },
        )]);
        let now = weekday_utc();
        let preview = preview_calibration_from_cycle_data(
            &ledger,
            &vault,
            "testnet",
            8,
            &candles,
            &[],
            &cmm,
            3.6725,
            now,
        );
        assert_eq!(ledger.get_meta(AUTONOMOUS_META_KEY, ""), "");
        assert_eq!(ledger.get_meta(CMM_LAST_BAR_TS_KEY, ""), "");
        let preview_again = preview_calibration_from_cycle_data(
            &ledger,
            &vault,
            "testnet",
            8,
            &candles,
            &[],
            &cmm,
            3.6725,
            now,
        );
        assert_eq!(preview, preview_again);
        assert_eq!(preview.updated_at_iso, now.to_rfc3339());

        // The live path still persists calibration and the CMM bar timestamp exactly as before.
        let persisted =
            calibrate_from_cycle_data(&ledger, &vault, "testnet", 8, &candles, &[], &cmm, 3.6725);
        assert_eq!(persisted.regime, preview.regime);
        assert_eq!(persisted.dynamic_max_coin_pct, preview.dynamic_max_coin_pct);
        assert_eq!(
            persisted.dynamic_cash_reserve_pct,
            preview.dynamic_cash_reserve_pct
        );
        assert!(!ledger.get_meta(AUTONOMOUS_META_KEY, "").is_empty());
        assert_eq!(ledger.get_meta(CMM_LAST_BAR_TS_KEY, ""), last_ts.to_string());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
