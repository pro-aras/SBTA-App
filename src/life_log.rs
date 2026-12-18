//! Unified append-only life log: causal decision receipts and later realized outcomes.
//!
//! One continuous memory records every cycle's decision receipts (seen inputs, pure
//! deterministic JEPA Hold/Sell/Buy shadow scores, chosen Aras Core action, size,
//! explanation inputs, model version) and appends an `outcome` event when each
//! receipt's horizon matures. Shadow-first: this module never changes sizing,
//! allocation, risk gates, or live order execution.

use crate::jepa_core::{
    compute_realized_action_net_bps, pick_best_three_action, ThreeAction, ThreeActionScore,
    JEPA_THREE_ACTION_HORIZON_SEC,
};
use crate::ledger::{LifeLogEvent, NewLifeLogEvent};
use serde_json::{json, Value};

pub const LIFE_LOG_RECEIPT_KIND: &str = "decision_receipt";
pub const LIFE_LOG_OUTCOME_KIND: &str = "outcome";
pub const LIFE_LOG_ACTION_KIND: &str = "action";
pub const LIFE_LOG_LEGACY_KIND: &str = "legacy_decision";

pub const LIFE_LOG_SCORER_ID: &str = "jepa_predictor_v1";
pub const LIFE_LOG_RECEIPT_HORIZON_SEC: u64 = JEPA_THREE_ACTION_HORIZON_SEC;
/// Identical action receipts for one symbol are throttled to one per hour.
pub const LIFE_LOG_RECEIPT_THROTTLE_SECS: i64 = 3_600;

/// Maps an Aras Core decision to the canonical three-way life action.
pub fn chosen_three_action(should_trade: bool, trade_delta: f64) -> ThreeAction {
    if should_trade && trade_delta > 1e-6 {
        ThreeAction::Buy
    } else if should_trade && trade_delta < -1e-6 {
        ThreeAction::Sell
    } else {
        ThreeAction::Hold
    }
}

/// All causal inputs required to append one decision receipt.
pub struct ReceiptDraft<'a> {
    pub symbol: &'a str,
    pub cycle_id: &'a str,
    pub ts_iso: &'a str,
    pub due_iso: &'a str,
    pub model_version: &'a str,
    pub chosen: ThreeAction,
    pub chosen_action_code: &'a str,
    pub scores: Option<ThreeActionScore>,
    pub entry_px_usd: f64,
    pub size_usd: f64,
    pub size_weight_delta: f64,
    pub execution_armed: bool,
    pub blocked_reason: Option<&'a str>,
    pub rationale: &'a str,
    pub seen: Value,
}

fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}

/// Builds the append-only receipt event. Unscored receipts (e.g. warming-up symbols
/// without causal bars) keep explicit `null` shadow fields so no synthetic signal
/// ever enters memory.
pub fn receipt_event(d: &ReceiptDraft<'_>) -> NewLifeLogEvent {
    let scores_json = d.scores.map(|s| {
        json!({
            "hold": s.hold_bps,
            "sell": s.sell_bps,
            "buy": s.buy_bps,
        })
    });
    let shadow_action = d.scores.map(|s| s.shadow_action.code());
    let scorer = if d.scores.is_some() {
        LIFE_LOG_SCORER_ID
    } else {
        "unavailable"
    };
    let payload = json!({
        "scorer": scorer,
        "scorer_version": 1,
        "horizon_sec": LIFE_LOG_RECEIPT_HORIZON_SEC,
        "scores_bps": scores_json,
        "shadow_action": shadow_action,
        "chosen_action": d.chosen.code(),
        "chosen_action_code": d.chosen_action_code,
        "size_usd": round6(d.size_usd),
        "size_weight_delta": round6(d.size_weight_delta),
        "execution_armed": d.execution_armed,
        "blocked_reason": d.blocked_reason,
        "rationale": d.rationale,
        "seen": d.seen,
    });
    NewLifeLogEvent {
        ts_iso: d.ts_iso.to_string(),
        cycle_id: d.cycle_id.to_string(),
        kind: LIFE_LOG_RECEIPT_KIND.to_string(),
        symbol: d.symbol.to_string(),
        action: d.chosen.code().to_string(),
        model_version: d.model_version.to_string(),
        parent_id: None,
        due_iso: d.due_iso.to_string(),
        price_usd: d.entry_px_usd,
        payload_json: payload.to_string(),
    }
}

/// Deterministic realized-outcome grade for one matured receipt.
pub struct OutcomeComputation {
    pub best_action: ThreeAction,
    pub payload: Value,
}

/// Grades HOLD / SELL / BUY against the realized Spot move using the same
/// action-aligned payoff rules as JEPA causal post-mortems.
pub fn compute_outcome(
    chosen_action: &str,
    shadow_action: Option<&str>,
    holding: bool,
    entry_px_usd: f64,
    exit_px_usd: f64,
    btc_entry_px_usd: f64,
    btc_exit_px_usd: f64,
) -> Option<OutcomeComputation> {
    if !entry_px_usd.is_finite() || !exit_px_usd.is_finite() || entry_px_usd <= 0.0 || exit_px_usd <= 0.0 {
        return None;
    }
    let mkt_ret_bps = (((exit_px_usd - entry_px_usd) / entry_px_usd) * 10_000.0).round() as i64;
    let realized_dd_bps = (-mkt_ret_bps).max(0);
    let btc_ret_bps = if btc_entry_px_usd.is_finite()
        && btc_exit_px_usd.is_finite()
        && btc_entry_px_usd > 0.0
        && btc_exit_px_usd > 0.0
    {
        (((btc_exit_px_usd - btc_entry_px_usd) / btc_entry_px_usd) * 10_000.0).round() as i64
    } else {
        0
    };

    let score = |a: ThreeAction| -> i64 {
        compute_realized_action_net_bps(a.primitive(holding), mkt_ret_bps, realized_dd_bps)
    };
    let hold_bps = score(ThreeAction::Hold);
    let sell_bps = score(ThreeAction::Sell);
    let buy_bps = score(ThreeAction::Buy);
    let best_action = pick_best_three_action(hold_bps, sell_bps, buy_bps);
    let realized_for = |a: ThreeAction| -> i64 {
        match a {
            ThreeAction::Hold => hold_bps,
            ThreeAction::Sell => sell_bps,
            ThreeAction::Buy => buy_bps,
        }
    };
    let best_bps = realized_for(best_action);
    let chosen = ThreeAction::from_code(chosen_action).unwrap_or(ThreeAction::Hold);
    let shadow = shadow_action.and_then(ThreeAction::from_code);

    let payload = json!({
        "entry_px_usd": entry_px_usd,
        "exit_px_usd": exit_px_usd,
        "market_ret_bps": mkt_ret_bps,
        "btc_ret_bps": btc_ret_bps,
        "holding": holding,
        "realized_bps": {
            "hold": hold_bps,
            "sell": sell_bps,
            "buy": buy_bps,
        },
        "best_action": best_action.code(),
        "best_bps": best_bps,
        "chosen_action": chosen.code(),
        "chosen_was_best": chosen == best_action,
        "chosen_regret_bps": best_bps - realized_for(chosen),
        "shadow_action": shadow.map(|s| s.code()),
        "shadow_was_best": shadow.map(|s| s == best_action),
        "shadow_regret_bps": shadow.map(|s| best_bps - realized_for(s)),
    });
    Some(OutcomeComputation {
        best_action,
        payload,
    })
}

/// Builds the append-only outcome event linked to its parent decision receipt.
pub fn outcome_event(
    receipt: &LifeLogEvent,
    comp: &OutcomeComputation,
    ts_iso: &str,
    exit_px_usd: f64,
    late_by_sec: i64,
) -> NewLifeLogEvent {
    let mut payload = comp.payload.clone();
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("receipt_id".to_string(), json!(receipt.id));
        obj.insert("due_iso".to_string(), json!(receipt.due_iso));
        obj.insert("late_by_sec".to_string(), json!(late_by_sec.max(0)));
    }
    NewLifeLogEvent {
        ts_iso: ts_iso.to_string(),
        cycle_id: receipt.cycle_id.clone(),
        kind: LIFE_LOG_OUTCOME_KIND.to_string(),
        symbol: receipt.symbol.clone(),
        action: comp.best_action.code().to_string(),
        model_version: receipt.model_version.clone(),
        parent_id: Some(receipt.id),
        due_iso: String::new(),
        price_usd: exit_px_usd,
        payload_json: payload.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jepa_core::{ActionPrimitive, ThreeActionScore, JEPA_THREE_ACTION_HORIZON_SEC};

    fn mk_receipt() -> LifeLogEvent {
        LifeLogEvent {
            id: 7,
            ts_iso: "2026-12-18T10:00:00+00:00".to_string(),
            cycle_id: "cycle-1".to_string(),
            kind: LIFE_LOG_RECEIPT_KIND.to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "BUY".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: None,
            due_iso: "2026-12-18T14:00:00+00:00".to_string(),
            price_usd: 100.0,
            payload_json: "{}".to_string(),
        }
    }

    #[test]
    fn chosen_three_action_maps_core_decisions() {
        assert_eq!(chosen_three_action(true, 0.05), ThreeAction::Buy);
        assert_eq!(chosen_three_action(true, -0.05), ThreeAction::Sell);
        assert_eq!(chosen_three_action(true, 0.0), ThreeAction::Hold);
        assert_eq!(chosen_three_action(false, 0.25), ThreeAction::Hold);
        assert_eq!(chosen_three_action(false, -0.25), ThreeAction::Hold);
    }

    #[test]
    fn receipt_carries_inputs_scores_size_and_versions() {
        let scores = ThreeActionScore {
            horizon_sec: JEPA_THREE_ACTION_HORIZON_SEC,
            hold_bps: -42,
            sell_bps: 15,
            buy_bps: 8,
            shadow_action: crate::jepa_core::pick_best_three_action(-42, 15, 8),
        };
        let draft = ReceiptDraft {
            symbol: "ETHUSDT",
            cycle_id: "cycle-9",
            ts_iso: "2026-12-18T10:00:00+00:00",
            due_iso: "2026-12-18T14:00:00+00:00",
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1",
            chosen: ThreeAction::Sell,
            chosen_action_code: "SPOT_SELL",
            scores: Some(scores),
            entry_px_usd: 2_500.0,
            size_usd: 250.0,
            size_weight_delta: -0.10,
            execution_armed: true,
            blocked_reason: None,
            rationale: "Reduced exposure ahead of volatility.",
            seen: json!({"price_usd": 2500.0, "holding": true, "q50_24h": -0.02}),
        };
        let ev = receipt_event(&draft);
        assert_eq!(ev.kind, LIFE_LOG_RECEIPT_KIND);
        assert_eq!(ev.action, "SELL");
        assert_eq!(ev.model_version, "aras_core.gen2.jepa.gen3.shadow.v1");
        assert_eq!(ev.due_iso, "2026-12-18T14:00:00+00:00");
        assert_eq!(ev.price_usd, 2_500.0);
        let p: Value = serde_json::from_str(&ev.payload_json).expect("payload json");
        assert_eq!(p["scores_bps"]["hold"], -42);
        assert_eq!(p["scores_bps"]["sell"], 15);
        assert_eq!(p["scores_bps"]["buy"], 8);
        assert_eq!(p["shadow_action"], "SELL");
        assert_eq!(p["chosen_action"], "SELL");
        assert_eq!(p["chosen_action_code"], "SPOT_SELL");
        assert_eq!(p["size_usd"], 250.0);
        assert_eq!(p["scorer"], "jepa_predictor_v1");
        assert_eq!(p["seen"]["holding"], true);
        assert_eq!(p["rationale"], "Reduced exposure ahead of volatility.");

        // Unscored receipts keep explicit nulls rather than fabricating a signal.
        let unscored = receipt_event(&ReceiptDraft {
            scores: None,
            ..draft
        });
        let up: Value = serde_json::from_str(&unscored.payload_json).expect("payload json");
        assert_eq!(up["scorer"], "unavailable");
        assert!(up["scores_bps"].is_null());
        assert!(up["shadow_action"].is_null());
    }

    #[test]
    fn outcome_grades_three_actions_deterministically() {
        // Holding through a -10% move: SELL (-half fee) beats HOLD (-1000 bps) and BUY (-1020 bps).
        let down = compute_outcome("HOLD", Some("SELL"), true, 100.0, 90.0, 50_000.0, 50_000.0)
            .expect("outcome");
        assert_eq!(down.best_action, ThreeAction::Sell);
        let p: Value = down.payload;
        assert_eq!(p["market_ret_bps"], -1000);
        assert_eq!(p["realized_bps"]["hold"], -1000);
        assert_eq!(
            p["realized_bps"]["sell"],
            -(crate::fact_math_guard::SPOT_ROUNDTRIP_FEE_BPS / 2)
        );
        assert_eq!(p["realized_bps"]["buy"], -1020);
        assert_eq!(p["shadow_action"], "SELL");
        assert_eq!(p["shadow_was_best"], true);
        assert_eq!(p["shadow_regret_bps"], 0);
        assert_eq!(p["chosen_was_best"], false);
        assert_eq!(p["chosen_regret_bps"], 990);

        // Holding through a +10% move: HOLD wins.
        let up = compute_outcome("BUY", Some("HOLD"), true, 100.0, 110.0, 50_000.0, 51_000.0)
            .expect("outcome");
        assert_eq!(up.best_action, ThreeAction::Hold);
        let up_p: Value = up.payload;
        assert_eq!(up_p["realized_bps"]["hold"], 1000);
        assert_eq!(up_p["realized_bps"]["buy"], 980);
        assert_eq!(up_p["shadow_was_best"], true);
        assert_eq!(up_p["chosen_was_best"], false);
        assert_eq!(up_p["btc_ret_bps"], 200);

        // Flat through a +10% move: HOLD means stay in cash (0 bps); BUY (+980) wins.
        let flat = compute_outcome("HOLD", Some("HOLD"), false, 100.0, 110.0, 0.0, 0.0)
            .expect("outcome");
        assert_eq!(flat.best_action, ThreeAction::Buy);
        let fp: Value = flat.payload;
        assert_eq!(fp["realized_bps"]["hold"], 0);
        assert_eq!(fp["realized_bps"]["sell"], -10);
        assert_eq!(fp["realized_bps"]["buy"], 980);

        // Invalid prices never fabricate an outcome.
        assert!(compute_outcome("HOLD", None, true, 0.0, 100.0, 0.0, 0.0).is_none());
        assert!(compute_outcome("HOLD", None, true, 100.0, f64::NAN, 0.0, 0.0).is_none());
    }

    #[test]
    fn outcome_event_links_parent_receipt() {
        let rec = mk_receipt();
        let comp = compute_outcome("BUY", Some("SELL"), true, 100.0, 90.0, 0.0, 0.0).unwrap();
        let ev = outcome_event(&rec, &comp, "2026-12-18T14:00:05+00:00", 90.0, 5);
        assert_eq!(ev.kind, LIFE_LOG_OUTCOME_KIND);
        assert_eq!(ev.parent_id, Some(7));
        assert_eq!(ev.action, "SELL");
        assert_eq!(ev.model_version, rec.model_version);
        assert_eq!(ev.cycle_id, rec.cycle_id);
        let p: Value = serde_json::from_str(&ev.payload_json).expect("payload json");
        assert_eq!(p["receipt_id"], 7);
        assert_eq!(p["late_by_sec"], 5);
        // Aliases decode to the same canonical primitive family.
        assert_eq!(ActionPrimitive::from_code("EXIT_SPOT"), ThreeAction::Sell.primitive(true));
    }
}
