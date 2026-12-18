//! Shadow-only bridges for the disconnected live pieces (Step 2).
//!
//! Two causal side-brains already exist and are used in research/sleep, but are not yet
//! consumed by the live Aras Core allocation path:
//! 1. **Continuous Memory Machine (CMM)** — real CMM step signals are computed during the
//!    live cycle and evaluated through a pure, read-only calibration preview. The live
//!    `AutonomousCalibration` / `active_*` caps / `aras_constraints` remain byte-identical
//!    (empty CMM map) until evidence is reviewed and approved.
//! 2. **GP/QD Evolution Archive** — regime-matched archived champions are evaluated as
//!    shadow expert sleeves on the same causal feature bars used by the evolutionary
//!    research engine, alongside the existing 5 Aras Core stance experts.
//!
//! Both results are appended to `life_log` as one `shadow_bridge` event per cycle. This
//! module is pure and deterministic; it never changes sizing, orders, risk gates, or the
//! live action selector, and never writes anything except the caller's append-only event.

use crate::algo_evo::{
    classify_market_regime, compute_causal_features, ArchivedChampion, CoinMarketBundle,
    EvolutionArchive, RegimeNiche,
};
use crate::aras_core::ONLINE_STANCE_NAMES;
use crate::autonomous::{summarize_cmm_signals, AutonomousCalibration};
use crate::cmm::CmmStepSignal;
use crate::jepa_core::ThreeAction;
use crate::ledger::NewLifeLogEvent;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;

pub const LIFE_LOG_SHADOW_BRIDGE_KIND: &str = "shadow_bridge";
pub const SHADOW_BRIDGE_MODEL_VERSION: &str = "shadow_bridge.v1";
pub const SHADOW_BRIDGE_SCHEMA: &str = "shadow_bridges_v1";
/// Cycle-level portfolio book row; `normalize_symbol("USD")` stays `"USD"` when appended.
pub const LIFE_LOG_PORTFOLIO_SYMBOL: &str = "USD";

fn round4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShadowCalibrationCaps {
    pub regime: String,
    pub dynamic_max_coin_pct: f64,
    pub dynamic_cash_reserve_pct: f64,
    pub dynamic_daily_loss_stop_pct: f64,
    pub dynamic_max_drawdown_pct: f64,
}

impl ShadowCalibrationCaps {
    fn from_cal(cal: &AutonomousCalibration) -> Self {
        Self {
            regime: cal.regime.clone(),
            dynamic_max_coin_pct: round4(cal.dynamic_max_coin_pct),
            dynamic_cash_reserve_pct: round4(cal.dynamic_cash_reserve_pct),
            dynamic_daily_loss_stop_pct: round4(cal.dynamic_daily_loss_stop_pct),
            dynamic_max_drawdown_pct: round4(cal.dynamic_max_drawdown_pct),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShadowCalibrationDelta {
    pub max_coin_pct: f64,
    pub cash_reserve_pct: f64,
    pub daily_loss_stop_pct: f64,
    pub max_drawdown_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CmmSignalSummary {
    pub symbol: String,
    pub risk_off_score: f64,
    pub bull_edge_prob: f64,
    pub vol_regime: f64,
    pub conviction: f64,
    pub step_count: u64,
}

/// Pure comparison of live calibration (empty CMM map) vs a read-only preview with real
/// CMM signals. `delta` fields are `shadow - live`; `caps_changed` is true when any cap
/// or regime differs. No side effects.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CmmShadowEvaluation {
    pub signals_used: usize,
    pub risk_off_prob: f64,
    pub bull_edge_prob: f64,
    pub available: bool,
    pub live: ShadowCalibrationCaps,
    pub shadow: ShadowCalibrationCaps,
    pub delta: ShadowCalibrationDelta,
    pub caps_changed: bool,
    pub signals: Vec<CmmSignalSummary>,
}

pub fn evaluate_cmm_shadow_calibration(
    live_cal: &AutonomousCalibration,
    shadow_cal: &AutonomousCalibration,
    cmm_lookup: &HashMap<String, CmmStepSignal>,
) -> CmmShadowEvaluation {
    let (risk_off_prob, bull_edge_prob, available) = summarize_cmm_signals(cmm_lookup);
    let mut trained: Vec<(String, &CmmStepSignal)> = cmm_lookup
        .iter()
        .filter(|(_, sig)| sig.trained)
        .map(|(sym, sig)| (sym.to_ascii_uppercase(), sig))
        .collect();
    trained.sort_by(|a, b| a.0.cmp(&b.0));
    let signals: Vec<CmmSignalSummary> = trained
        .into_iter()
        .map(|(symbol, sig)| CmmSignalSummary {
            symbol,
            risk_off_score: round6(sig.risk_off_score),
            bull_edge_prob: round6(sig.bull_edge_prob),
            vol_regime: round6(sig.vol_regime),
            conviction: round6(sig.conviction),
            step_count: sig.step_count,
        })
        .collect();
    let live = ShadowCalibrationCaps::from_cal(live_cal);
    let shadow = ShadowCalibrationCaps::from_cal(shadow_cal);
    let delta = ShadowCalibrationDelta {
        max_coin_pct: round4(shadow.dynamic_max_coin_pct - live.dynamic_max_coin_pct),
        cash_reserve_pct: round4(shadow.dynamic_cash_reserve_pct - live.dynamic_cash_reserve_pct),
        daily_loss_stop_pct: round4(
            shadow.dynamic_daily_loss_stop_pct - live.dynamic_daily_loss_stop_pct,
        ),
        max_drawdown_pct: round4(shadow.dynamic_max_drawdown_pct - live.dynamic_max_drawdown_pct),
    };
    let caps_changed = live != shadow;
    CmmShadowEvaluation {
        signals_used: signals.len(),
        risk_off_prob: round6(risk_off_prob),
        bull_edge_prob: round6(bull_edge_prob),
        available,
        live,
        shadow,
        delta,
        caps_changed,
        signals,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpQdShadowChampionRef {
    pub niche_key: String,
    pub symbol: String,
    pub horizon: String,
    pub generation: i64,
    pub structural_hash: String,
    pub oos_net_return_bps: i64,
    pub max_drawdown_bps: i64,
    pub fitness_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpQdShadowSleevePick {
    pub symbol: String,
    pub regime_key: String,
    pub champion_niche_key: String,
    pub champion_symbol: String,
    pub champion_horizon: String,
    pub champion_generation: i64,
    pub champion_structural_hash: String,
    pub entry: bool,
    pub exit: bool,
    pub size_frac: f64,
    pub max_alloc_bps: i64,
    pub shadow_target_weight: f64,
    pub holding: bool,
    pub shadow_action: String,
    pub chosen_action: Option<String>,
    pub agrees_with_chosen: Option<bool>,
}

/// Pure shadow evaluation of archived GP/QD champions as extra expert sleeves alongside
/// the 5 live Aras Core stance experts. Never mutates allocation, weights, or orders.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpQdShadowEvaluation {
    pub archive_generation: i64,
    pub archive_active_regime_key: String,
    pub champion_count: usize,
    pub champions: Vec<GpQdShadowChampionRef>,
    pub live_expert_names: Vec<String>,
    pub live_stance_weights: Vec<f64>,
    pub picks: Vec<GpQdShadowSleevePick>,
}

/// Exact-niche champion first, then deterministic highest-fitness fallback across niches
/// (tie broken by smallest niche key). Mirrors `EvolutionArchive::active_champion` without
/// HashMap iteration order non-determinism.
pub fn select_shadow_champion(
    archive: &EvolutionArchive,
    niche: RegimeNiche,
) -> Option<&ArchivedChampion> {
    if let Some(champ) = archive.niches.get(&niche) {
        return Some(champ);
    }
    RegimeNiche::ALL
        .iter()
        .filter_map(|n| archive.niches.get(n))
        .max_by(|a, b| {
            a.metrics
                .fitness_score
                .partial_cmp(&b.metrics.fitness_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.niche.key().cmp(a.niche.key()))
        })
}

fn champion_ref(c: &ArchivedChampion) -> GpQdShadowChampionRef {
    GpQdShadowChampionRef {
        niche_key: c.niche.key().to_string(),
        symbol: c.genome.symbol.clone(),
        horizon: c.genome.horizon.clone(),
        generation: c.genome.generation,
        structural_hash: c.genome.structural_hash.clone(),
        oos_net_return_bps: c.metrics.oos_net_return_bps,
        max_drawdown_bps: c.metrics.max_drawdown_bps,
        fitness_score: round6(c.metrics.fitness_score),
    }
}

pub fn evaluate_gp_qd_shadow_sleeves(
    archive: &EvolutionArchive,
    bundles: &[CoinMarketBundle],
    holding_by_symbol: &HashMap<String, bool>,
    chosen_by_symbol: &HashMap<String, ThreeAction>,
    live_stance_weights: [f64; 5],
) -> GpQdShadowEvaluation {
    let mut champions: Vec<GpQdShadowChampionRef> = RegimeNiche::ALL
        .iter()
        .filter_map(|n| archive.niches.get(n))
        .map(champion_ref)
        .collect();
    champions.sort_by(|a, b| a.niche_key.cmp(&b.niche_key));

    let mut ordered: Vec<&CoinMarketBundle> = bundles.iter().collect();
    ordered.sort_by(|a, b| a.symbol.cmp(&b.symbol));

    let mut picks: Vec<GpQdShadowSleevePick> = Vec::new();
    for bundle in ordered {
        if bundle.bars_1h.is_empty() {
            continue;
        }
        let features = compute_causal_features(bundle);
        let Some(latest) = features.last() else {
            continue;
        };
        let regime = classify_market_regime(&features);
        let Some(champion) = select_shadow_champion(archive, regime) else {
            continue;
        };
        let (entry, exit, size_frac) = champion.genome.evaluate_bar(latest);
        let holding = holding_by_symbol
            .get(&bundle.symbol)
            .copied()
            .unwrap_or(false);
        let shadow_action = if holding {
            if exit {
                ThreeAction::Sell
            } else {
                ThreeAction::Hold
            }
        } else if entry && !exit {
            ThreeAction::Buy
        } else {
            ThreeAction::Hold
        };
        let max_alloc_bps = champion.genome.risk.max_alloc_bps;
        let shadow_target_weight = if shadow_action == ThreeAction::Sell {
            0.0
        } else if holding || shadow_action == ThreeAction::Buy {
            (size_frac * (max_alloc_bps as f64) / 10_000.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let chosen_action = chosen_by_symbol.get(&bundle.symbol).copied();
        let agrees_with_chosen = chosen_action.map(|c| c == shadow_action);
        picks.push(GpQdShadowSleevePick {
            symbol: bundle.symbol.clone(),
            regime_key: regime.key().to_string(),
            champion_niche_key: champion.niche.key().to_string(),
            champion_symbol: champion.genome.symbol.clone(),
            champion_horizon: champion.genome.horizon.clone(),
            champion_generation: champion.genome.generation,
            champion_structural_hash: champion.genome.structural_hash.clone(),
            entry,
            exit,
            size_frac: round6(size_frac),
            max_alloc_bps,
            shadow_target_weight: round6(shadow_target_weight),
            holding,
            shadow_action: shadow_action.code().to_string(),
            chosen_action: chosen_action.map(|c| c.code().to_string()),
            agrees_with_chosen,
        });
    }

    GpQdShadowEvaluation {
        archive_generation: archive.generation,
        archive_active_regime_key: archive.active_regime.key().to_string(),
        champion_count: champions.len(),
        champions,
        live_expert_names: ONLINE_STANCE_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
        live_stance_weights: live_stance_weights.iter().map(|w| round6(*w)).collect(),
        picks,
    }
}

/// Builds one append-only cycle-level `shadow_bridge` event. Returns `None` when neither
/// bridge produced any usable output (malformed/missing archive and no CMM signals), so
/// empty/malformed data is a strict no-op.
pub fn shadow_bridge_event(
    ts_iso: &str,
    cycle_id: &str,
    cmm: Option<&CmmShadowEvaluation>,
    gp_qd: Option<&GpQdShadowEvaluation>,
) -> Option<NewLifeLogEvent> {
    let gp_has_picks = gp_qd.map(|g| !g.picks.is_empty()).unwrap_or(false);
    if cmm.is_none() && !gp_has_picks {
        return None;
    }
    let payload = json!({
        "schema": SHADOW_BRIDGE_SCHEMA,
        "cycle_id": cycle_id,
        "live_selector": "aras_core",
        "jepa_live_selector": false,
        "cmm_shadow": cmm,
        "gp_qd_shadow": gp_qd,
    });
    Some(NewLifeLogEvent {
        ts_iso: ts_iso.to_string(),
        cycle_id: cycle_id.to_string(),
        kind: LIFE_LOG_SHADOW_BRIDGE_KIND.to_string(),
        symbol: LIFE_LOG_PORTFOLIO_SYMBOL.to_string(),
        action: "SHADOW".to_string(),
        model_version: SHADOW_BRIDGE_MODEL_VERSION.to_string(),
        parent_id: None,
        due_iso: String::new(),
        price_usd: 0.0,
        payload_json: payload.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algo_evo::{
        ArchivedChampion, EvolutionArchive, ExprNode, RiskPolicy, StrategyGenome, TrendRegime,
        VolatilityRegime, WalkForwardMetrics,
    };
    use crate::autonomous::AutonomousCalibration;
    use crate::binance::CandlePoint;

    fn test_cal(
        regime: &str,
        max_coin: f64,
        cash: f64,
        daily: f64,
        dd: f64,
    ) -> AutonomousCalibration {
        AutonomousCalibration {
            status: "active".to_string(),
            regime: regime.to_string(),
            dynamic_max_coin_pct: max_coin,
            dynamic_cash_reserve_pct: cash,
            dynamic_daily_loss_stop_pct: daily,
            dynamic_max_drawdown_pct: dd,
            signals: crate::autonomous::AutonomousSignals {
                shariah_compliant_count: 8,
                scanned_pairs: 8,
                avg_volatility_pct: 1.2,
                trend_breadth_pct: 50.0,
                avg_rsi_14: 50.0,
                news_risk_score: 1.0,
                news_sentiment: "neutral".to_string(),
                cmm_risk_off_prob: 0.0,
                active_mode: "testnet".to_string(),
                execution_mode: "testnet".to_string(),
                account_total_usd: 1000.0,
                free_cash_usd: 400.0,
                held_halal_symbols: Vec::new(),
            },
            recommended_coins: Vec::new(),
            account_snapshot: crate::autonomous::AccountSnapshotView::default(),
            rationale: String::new(),
            updated_at_iso: "2026-12-18T00:00:00+00:00".to_string(),
        }
    }

    fn cmm_sig(trained: bool, risk: f64, bull: f64) -> CmmStepSignal {
        CmmStepSignal {
            trained,
            bull_edge_prob: bull,
            vol_regime: 0.5,
            risk_off_score: risk,
            conviction: 0.7,
            sink_attention_share: 0.1,
            ltm_attention_share: 0.2,
            step_count: 4,
        }
    }

    fn test_candle(i: usize, close: f64) -> CandlePoint {
        CandlePoint {
            ts_ms: (i as i64) * 3_600_000,
            open: close,
            high: close * 1.004,
            low: close * 0.996,
            close,
            volume: 100.0 + i as f64,
        }
    }

    fn flat_bundle(symbol: &str, n: usize, px: f64) -> CoinMarketBundle {
        let bars: Vec<CandlePoint> = (0..n).map(|i| test_candle(i, px)).collect();
        CoinMarketBundle {
            symbol: symbol.to_string(),
            horizon: "1h".to_string(),
            bars_1h: bars.clone(),
            bars_15m: Vec::new(),
            bars_4h: Vec::new(),
            btc_bars_1h: bars,
            news_sentiment_score: 0.0,
            cmm_signal: None,
        }
    }

    fn genome_with(
        symbol: &str,
        entry: ExprNode,
        exit: ExprNode,
        sizing: ExprNode,
        max_alloc_bps: i64,
    ) -> StrategyGenome {
        StrategyGenome {
            structural_hash: format!("hash{}", symbol),
            symbol: symbol.to_string(),
            horizon: "1h".to_string(),
            entry_tree: entry,
            exit_tree: exit,
            sizing_tree: sizing,
            risk: RiskPolicy {
                entry_threshold: 0.5,
                exit_threshold: 0.5,
                stop_loss_atr_mult: 1.8,
                trailing_tp_atr_mult: 3.2,
                max_hold_bars: 18,
                cooldown_bars: 3,
                max_alloc_bps,
            },
            generation: 7,
        }
    }

    fn metrics(fitness: f64) -> WalkForwardMetrics {
        WalkForwardMetrics {
            oos_net_return_bps: 100,
            oos_sharpe: 1.0,
            oos_sortino: 1.2,
            max_drawdown_bps: 50,
            win_rate_bps: 5500,
            oos_trades: 10,
            oos_folds_passed: 3,
            oos_folds_total: 3,
            buy_and_hold_bps: 80,
            frozen_twin_bps: 90,
            frozen_twin_fitness: 0.5,
            null_control_return_bps: 10,
            null_control_margin_bps: 100,
            null_control_p_value: 0.01,
            null_control_passed: true,
            avg_friction_bps: 15.0,
            complexity_nodes: 5,
            complexity_penalty_bps: 10.0,
            fitness_score: fitness,
        }
    }

    fn champion(niche: RegimeNiche, g: StrategyGenome, fitness: f64) -> ArchivedChampion {
        ArchivedChampion {
            niche,
            genome: g,
            metrics: metrics(fitness),
            promoted_iso: "2026-12-18T00:00:00+00:00".to_string(),
            crc32c_hex: "deadbeef".to_string(),
        }
    }

    #[test]
    fn cmm_shadow_evaluation_compares_caps_without_mutating_live() {
        let live = test_cal("Balanced Market", 16.0, 20.0, 3.0, 9.0);
        let shadow = test_cal("Defensive Risk-Off", 12.0, 30.0, 2.0, 6.0);
        let mut map = HashMap::new();
        map.insert("btcusdt".to_string(), cmm_sig(true, 0.8, 0.2));
        map.insert("ETHUSDT".to_string(), cmm_sig(true, 0.6, 0.4));
        map.insert("SOLUSDT".to_string(), cmm_sig(false, 0.99, 0.99));
        let ev = evaluate_cmm_shadow_calibration(&live, &shadow, &map);
        assert!(ev.available);
        assert_eq!(ev.signals_used, 2);
        assert_eq!(ev.signals.len(), 2);
        assert_eq!(ev.signals[0].symbol, "BTCUSDT");
        assert_eq!(ev.signals[1].symbol, "ETHUSDT");
        assert!(ev.caps_changed);
        assert_eq!(ev.live.regime, "Balanced Market");
        assert_eq!(ev.shadow.regime, "Defensive Risk-Off");
        assert!((ev.delta.max_coin_pct - (-4.0)).abs() < 1e-9);
        assert!((ev.delta.cash_reserve_pct - 10.0).abs() < 1e-9);
        assert!((ev.delta.daily_loss_stop_pct - (-1.0)).abs() < 1e-9);
        assert!((ev.delta.max_drawdown_pct - (-3.0)).abs() < 1e-9);
        // Weighted: BTC weight 2 (risk .8, bull .2) + ETH weight 1 (.6, .4) = .7333/.2667,
        // rounded to 2 decimals by summarize_cmm_signals.
        assert!((ev.risk_off_prob - 0.73).abs() < 1e-9);
        assert!((ev.bull_edge_prob - 0.27).abs() < 1e-9);
        // Untrained signals ignored by summarize; no trained map => unavailable and zero delta.
        let untrained: HashMap<String, CmmStepSignal> =
            HashMap::from([("BTCUSDT".to_string(), cmm_sig(false, 0.9, 0.1))]);
        let ev2 = evaluate_cmm_shadow_calibration(&live, &live, &untrained);
        assert!(!ev2.available);
        assert_eq!(ev2.signals_used, 0);
        assert!(!ev2.caps_changed);
    }

    #[test]
    fn gp_qd_shadow_empty_archive_is_noop() {
        let archive = EvolutionArchive::default();
        let bundle = flat_bundle("BTCUSDT", 40, 100.0);
        let ev = evaluate_gp_qd_shadow_sleeves(
            &archive,
            &[bundle],
            &HashMap::from([("BTCUSDT".to_string(), false)]),
            &HashMap::from([("BTCUSDT".to_string(), ThreeAction::Hold)]),
            [0.2; 5],
        );
        assert_eq!(ev.champion_count, 0);
        assert!(ev.champions.is_empty());
        assert!(ev.picks.is_empty());
        assert_eq!(ev.live_expert_names.len(), 5);
        assert!(
            shadow_bridge_event("2026-12-18T00:00:00+00:00", "cycle-1-ts", None, Some(&ev))
                .is_none()
        );
        assert!(
            shadow_bridge_event("2026-12-18T00:00:00+00:00", "cycle-1-ts", None, None).is_none()
        );
    }

    #[test]
    fn gp_qd_shadow_sleeve_maps_entry_exit_size_and_logs_event() {
        let bundle = flat_bundle("ETHUSDT", 40, 100.0);
        let features = compute_causal_features(&bundle);
        let niche = classify_market_regime(&features);
        // Constant entry true (>0.5), exit false (0.0 <= 0.5), sizing 0.0 => size_frac 0.675.
        let buy_genome = genome_with(
            "ETHUSDT",
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        let sell_genome = genome_with(
            "ETHUSDT",
            ExprNode::Const(0.0),
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            1200,
        );
        let mut archive = EvolutionArchive::default();
        archive.generation = 9;
        archive
            .niches
            .insert(niche, champion(niche, buy_genome, 1.0));

        let ev_buy = evaluate_gp_qd_shadow_sleeves(
            &archive,
            &[bundle.clone()],
            &HashMap::from([("ETHUSDT".to_string(), false)]),
            &HashMap::from([("ETHUSDT".to_string(), ThreeAction::Hold)]),
            [0.2; 5],
        );
        assert_eq!(ev_buy.archive_generation, 9);
        assert_eq!(ev_buy.champion_count, 1);
        assert_eq!(ev_buy.champions[0].niche_key, niche.key());
        assert_eq!(ev_buy.picks.len(), 1);
        let p = &ev_buy.picks[0];
        assert_eq!(p.regime_key, niche.key());
        assert_eq!(p.champion_niche_key, niche.key());
        assert!(p.entry);
        assert!(!p.exit);
        assert!(!p.holding);
        assert_eq!(p.shadow_action, "BUY");
        assert_eq!(p.chosen_action.as_deref(), Some("HOLD"));
        assert_eq!(p.agrees_with_chosen, Some(false));
        assert!((p.size_frac - 0.675).abs() < 1e-9);
        assert_eq!(p.max_alloc_bps, 1000);
        assert!((p.shadow_target_weight - 0.0675).abs() < 1e-9);

        // Event builder only emits when there is usable output; payload is valid JSON.
        let ev = shadow_bridge_event(
            "2026-12-18T00:00:00+00:00",
            "cycle-1-ts",
            None,
            Some(&ev_buy),
        )
        .expect("event");
        assert_eq!(ev.kind, LIFE_LOG_SHADOW_BRIDGE_KIND);
        assert_eq!(ev.symbol, LIFE_LOG_PORTFOLIO_SYMBOL);
        assert_eq!(ev.action, "SHADOW");
        assert_eq!(ev.model_version, SHADOW_BRIDGE_MODEL_VERSION);
        let payload: serde_json::Value = serde_json::from_str(&ev.payload_json).unwrap();
        assert_eq!(payload["schema"], SHADOW_BRIDGE_SCHEMA);
        assert_eq!(payload["gp_qd_shadow"]["picks"][0]["shadow_action"], "BUY");
        assert!(payload["cmm_shadow"].is_null());

        // Holding + exit true => SELL with zero target weight.
        let mut archive_sell = EvolutionArchive::default();
        archive_sell
            .niches
            .insert(niche, champion(niche, sell_genome, 1.0));
        let ev_sell = evaluate_gp_qd_shadow_sleeves(
            &archive_sell,
            &[bundle.clone()],
            &HashMap::from([("ETHUSDT".to_string(), true)]),
            &HashMap::from([("ETHUSDT".to_string(), ThreeAction::Sell)]),
            [0.2; 5],
        );
        let ps = &ev_sell.picks[0];
        assert!(ps.exit);
        assert_eq!(ps.shadow_action, "SELL");
        assert_eq!(ps.agrees_with_chosen, Some(true));
        assert_eq!(ps.shadow_target_weight, 0.0);

        // Holding + no exit stays HOLD even when entry true.
        let ev_hold = evaluate_gp_qd_shadow_sleeves(
            &archive,
            &[bundle],
            &HashMap::from([("ETHUSDT".to_string(), true)]),
            &HashMap::from([("ETHUSDT".to_string(), ThreeAction::Hold)]),
            [0.2; 5],
        );
        assert_eq!(ev_hold.picks[0].shadow_action, "HOLD");
        assert_eq!(ev_hold.picks[0].agrees_with_chosen, Some(true));
        assert!(ev_hold.picks[0].shadow_target_weight > 0.0);
    }

    #[test]
    fn shadow_bridge_event_appends_to_life_log_without_touching_receipts() {
        use crate::ledger::LedgerDb;
        let dir =
            std::env::temp_dir().join(format!("sbta_shadow_bridge_{}", rand::random::<u64>()));
        let _ = std::fs::remove_dir_all(&dir);
        let ledger = LedgerDb::open(&dir).expect("ledger");
        let live = test_cal("Balanced Market", 16.0, 20.0, 3.0, 9.0);
        let shadow = test_cal("Defensive Risk-Off", 12.0, 30.0, 2.0, 6.0);
        let map = HashMap::from([("BTCUSDT".to_string(), cmm_sig(true, 0.8, 0.2))]);
        let cmm_ev = evaluate_cmm_shadow_calibration(&live, &shadow, &map);
        let event = shadow_bridge_event(
            "2026-12-18T00:00:00+00:00",
            "cycle-1-ts",
            Some(&cmm_ev),
            None,
        )
        .expect("event");
        let id = ledger.append_life_log(&event).expect("append");
        assert!(id > 0);
        assert_eq!(
            ledger
                .life_log_count(Some(LIFE_LOG_SHADOW_BRIDGE_KIND))
                .unwrap(),
            1
        );
        let rows = ledger
            .list_life_log_by_kind(LIFE_LOG_SHADOW_BRIDGE_KIND, 10)
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].symbol, LIFE_LOG_PORTFOLIO_SYMBOL);
        assert_eq!(rows[0].action, "SHADOW");
        assert_eq!(rows[0].model_version, SHADOW_BRIDGE_MODEL_VERSION);
        let payload: serde_json::Value = serde_json::from_str(&rows[0].payload_json).unwrap();
        assert_eq!(payload["cmm_shadow"]["caps_changed"], true);
        assert_eq!(payload["cmm_shadow"]["signals_used"], 1);
        // Bridge rows are not decision receipts and never enter the receipt/outcome scorecard.
        assert!(ledger
            .list_life_log_receipt_outcomes(10)
            .unwrap()
            .is_empty());
        // Re-open stays append-only with the row intact.
        drop(ledger);
        let reopened = LedgerDb::open(&dir).expect("reopen");
        assert_eq!(
            reopened
                .life_log_count(Some(LIFE_LOG_SHADOW_BRIDGE_KIND))
                .unwrap(),
            1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gp_qd_shadow_prefers_exact_regime_and_falls_back_deterministically() {
        let bundle = flat_bundle("ADAUSDT", 40, 1.0);
        let features = compute_causal_features(&bundle);
        let niche = classify_market_regime(&features);
        let high_up = RegimeNiche {
            volatility: VolatilityRegime::High,
            trend: TrendRegime::Uptrend,
        };
        let other = if niche == high_up {
            RegimeNiche {
                volatility: VolatilityRegime::Calm,
                trend: TrendRegime::Downtrend,
            }
        } else {
            high_up
        };
        let g_exact = genome_with(
            "ADAUSDT",
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        let g_other = genome_with(
            "ADAUSDT",
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        let mut archive = EvolutionArchive::default();
        archive.niches.insert(niche, champion(niche, g_exact, 0.1));
        archive.niches.insert(other, champion(other, g_other, 9.9));
        let ev = evaluate_gp_qd_shadow_sleeves(
            &archive,
            &[bundle],
            &HashMap::new(),
            &HashMap::new(),
            [0.2; 5],
        );
        assert_eq!(ev.picks[0].champion_niche_key, niche.key());
        assert_eq!(ev.picks[0].shadow_action, "BUY");
        assert_eq!(ev.champions.len(), 2);
        // Regression check on deterministic niche ordering (sorted by key).
        assert!(ev.champions[0].niche_key <= ev.champions[1].niche_key);

        // Missing exact niche: deterministic highest-fitness fallback; equal fitness tie
        // breaks toward the smaller niche key.
        let n_a = RegimeNiche {
            volatility: VolatilityRegime::Calm,
            trend: TrendRegime::Downtrend,
        };
        let n_b = high_up;
        let g_a = genome_with(
            "ADAUSDT",
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        let g_b = genome_with(
            "ADAUSDT",
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        let mut archive2 = EvolutionArchive::default();
        archive2.niches.insert(n_a, champion(n_a, g_a, 1.5));
        archive2.niches.insert(n_b, champion(n_b, g_b, 1.5));
        let lookup = RegimeNiche {
            volatility: VolatilityRegime::Normal,
            trend: TrendRegime::Sideways,
        };
        let chosen = select_shadow_champion(&archive2, lookup);
        assert_eq!(chosen.map(|c| c.niche.key()), Some("calm_downtrend"));
        // Higher fitness wins even when its niche key sorts later.
        let g_b2 = genome_with(
            "ADAUSDT",
            ExprNode::Const(2.0),
            ExprNode::Const(0.0),
            ExprNode::Const(0.0),
            1000,
        );
        archive2.niches.insert(n_b, champion(n_b, g_b2, 2.5));
        let chosen2 = select_shadow_champion(&archive2, lookup);
        assert_eq!(chosen2.map(|c| c.niche.key()), Some("high_uptrend"));
    }
}
