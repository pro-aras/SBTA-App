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
use crate::ledger::{LedgerDb, LifeLogEvent, LifeLogReceiptOutcome, NewLifeLogEvent};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const LIFE_LOG_RECEIPT_KIND: &str = "decision_receipt";
pub const LIFE_LOG_OUTCOME_KIND: &str = "outcome";
pub const LIFE_LOG_ACTION_KIND: &str = "action";
pub const LIFE_LOG_LEGACY_KIND: &str = "legacy_decision";

pub const LIFE_LOG_SCORER_ID: &str = "jepa_predictor_v1";
pub const LIFE_LOG_RECEIPT_HORIZON_SEC: u64 = JEPA_THREE_ACTION_HORIZON_SEC;
/// Identical action receipts for one symbol are throttled to one per hour.
pub const LIFE_LOG_RECEIPT_THROTTLE_SECS: i64 = 3_600;
/// Default bounded receipt window for the read-only scorecard.
pub const LIFE_LOG_SCORECARD_DEFAULT_LIMIT: usize = 1_000;
pub const SCORECARD_KEY_UNKNOWN: &str = "UNKNOWN";
pub const SCORECARD_KEY_UNSCORED: &str = "UNSCORED";
pub const SCORECARD_HOLDING_KEY: &str = "HOLDING";
pub const SCORECARD_CASH_KEY: &str = "CASH";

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

// =========================================================================
// Read-only life-log scorecard: does the deterministic JEPA 3-action shadow
// score beat Aras Core's chosen action on realized outcomes?
// =========================================================================

/// Accuracy and regret summary for graded life-log outcomes in one slice.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GradeStats {
    pub graded_outcomes: usize,
    pub chosen_best_count: usize,
    pub shadow_graded_outcomes: usize,
    pub shadow_best_count: usize,
    pub mismatch_count: usize,
    pub chosen_regret_sum_bps: i64,
    pub shadow_regret_sum_bps: i64,
    /// `chosen_best_count / graded_outcomes` (fraction in [0, 1], 4 decimals).
    pub chosen_accuracy: Option<f64>,
    /// `shadow_best_count / shadow_graded_outcomes` (fraction in [0, 1], 4 decimals).
    pub shadow_accuracy: Option<f64>,
    /// Shadow accuracy minus chosen accuracy; positive favors the shadow score.
    pub accuracy_delta: Option<f64>,
    pub chosen_mean_regret_bps: Option<f64>,
    pub shadow_mean_regret_bps: Option<f64>,
    /// Shadow mean regret minus chosen mean regret; negative favors the shadow score.
    pub mean_regret_delta_bps: Option<f64>,
    pub chosen_median_regret_bps: Option<f64>,
    pub shadow_median_regret_bps: Option<f64>,
    /// Shadow median regret minus chosen median regret; negative favors the shadow score.
    pub median_regret_delta_bps: Option<f64>,
}

/// Outcome split for graded receipts where shadow and chosen actions differed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct MismatchStats {
    pub graded_mismatches: usize,
    pub shadow_was_best: usize,
    pub chosen_was_best: usize,
    pub neither_was_best: usize,
}

/// One deterministic breakdown bucket (`by_shadow_action`, `by_chosen_action`,
/// `by_regime`, `by_holding`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScorecardBreakdown {
    pub key: String,
    pub receipts: usize,
    pub stats: GradeStats,
}

/// Read-only scorecard comparing the deterministic JEPA 3-action shadow score
/// against Aras Core's chosen action on realized life-log outcomes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LifeLogScorecard {
    /// `decision_receipt` rows in the bounded window.
    pub receipts: usize,
    /// Receipts carrying complete JEPA Hold/Sell/Buy shadow scores.
    pub receipts_with_scores: usize,
    /// Receipts with an attached `outcome` event.
    pub outcomes: usize,
    pub invalid_receipt_payloads: usize,
    pub invalid_outcome_payloads: usize,
    pub overall: GradeStats,
    pub mismatches: MismatchStats,
    pub by_shadow_action: Vec<ScorecardBreakdown>,
    pub by_chosen_action: Vec<ScorecardBreakdown>,
    pub by_regime: Vec<ScorecardBreakdown>,
    pub by_holding: Vec<ScorecardBreakdown>,
}

#[derive(Debug, Default, Clone)]
struct GradeAcc {
    graded_outcomes: usize,
    chosen_best_count: usize,
    shadow_graded_outcomes: usize,
    shadow_best_count: usize,
    mismatch_count: usize,
    chosen_regrets: Vec<i64>,
    shadow_regrets: Vec<i64>,
}

fn round4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn median(values: &[i64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n % 2 == 1 {
        Some(sorted[n / 2] as f64)
    } else {
        Some((sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0)
    }
}

impl GradeAcc {
    fn finish(&self) -> GradeStats {
        let chosen_sum: i64 = self.chosen_regrets.iter().sum();
        let shadow_sum: i64 = self.shadow_regrets.iter().sum();
        let chosen_acc_raw = (self.graded_outcomes > 0)
            .then(|| self.chosen_best_count as f64 / self.graded_outcomes as f64);
        let shadow_acc_raw = (self.shadow_graded_outcomes > 0)
            .then(|| self.shadow_best_count as f64 / self.shadow_graded_outcomes as f64);
        let accuracy_delta = match (chosen_acc_raw, shadow_acc_raw) {
            (Some(chosen), Some(shadow)) => Some(round4(shadow - chosen)),
            _ => None,
        };
        let chosen_mean_raw =
            (self.graded_outcomes > 0).then(|| chosen_sum as f64 / self.graded_outcomes as f64);
        let shadow_mean_raw = (self.shadow_graded_outcomes > 0)
            .then(|| shadow_sum as f64 / self.shadow_graded_outcomes as f64);
        let mean_regret_delta_bps = match (chosen_mean_raw, shadow_mean_raw) {
            (Some(chosen), Some(shadow)) => Some(round4(shadow - chosen)),
            _ => None,
        };
        let chosen_median_raw = median(&self.chosen_regrets);
        let shadow_median_raw = median(&self.shadow_regrets);
        let median_regret_delta_bps = match (chosen_median_raw, shadow_median_raw) {
            (Some(chosen), Some(shadow)) => Some(round4(shadow - chosen)),
            _ => None,
        };
        GradeStats {
            graded_outcomes: self.graded_outcomes,
            chosen_best_count: self.chosen_best_count,
            shadow_graded_outcomes: self.shadow_graded_outcomes,
            shadow_best_count: self.shadow_best_count,
            mismatch_count: self.mismatch_count,
            chosen_regret_sum_bps: chosen_sum,
            shadow_regret_sum_bps: shadow_sum,
            chosen_accuracy: chosen_acc_raw.map(round4),
            shadow_accuracy: shadow_acc_raw.map(round4),
            accuracy_delta,
            chosen_mean_regret_bps: chosen_mean_raw.map(round4),
            shadow_mean_regret_bps: shadow_mean_raw.map(round4),
            mean_regret_delta_bps,
            chosen_median_regret_bps: chosen_median_raw.map(round4),
            shadow_median_regret_bps: shadow_median_raw.map(round4),
            median_regret_delta_bps,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct BucketAcc {
    receipts: usize,
    grade: GradeAcc,
}

struct ParsedReceipt {
    payload_ok: bool,
    scored: bool,
    chosen: Option<ThreeAction>,
    shadow: Option<ThreeAction>,
    regime_key: String,
    holding_key: String,
}

struct ParsedOutcome {
    payload_ok: bool,
    chosen_was_best: Option<bool>,
    chosen_regret_bps: Option<i64>,
    shadow_was_best: Option<bool>,
    shadow_regret_bps: Option<i64>,
}

fn parse_receipt_row(row: &LifeLogReceiptOutcome) -> ParsedReceipt {
    let rec = &row.receipt;
    let payload = serde_json::from_str::<Value>(&rec.payload_json)
        .ok()
        .filter(Value::is_object);
    let payload_ok = payload.is_some();
    let empty = Value::Null;
    let value = payload.as_ref().unwrap_or(&empty);
    let chosen = value
        .get("chosen_action")
        .and_then(Value::as_str)
        .and_then(ThreeAction::from_code)
        .or_else(|| ThreeAction::from_code(&rec.action));
    let shadow = value
        .get("shadow_action")
        .and_then(Value::as_str)
        .and_then(ThreeAction::from_code);
    let scores_present = value
        .get("scores_bps")
        .and_then(Value::as_object)
        .map(|scores| {
            ["hold", "sell", "buy"]
                .iter()
                .all(|k| scores.get(*k).and_then(Value::as_f64).is_some())
        })
        .unwrap_or(false);
    let scored = scores_present && shadow.is_some();
    let regime_key = value
        .pointer("/seen/regime")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(SCORECARD_KEY_UNKNOWN)
        .to_string();
    let holding_key = match value.pointer("/seen/holding").and_then(Value::as_bool) {
        Some(true) => SCORECARD_HOLDING_KEY,
        Some(false) => SCORECARD_CASH_KEY,
        None => SCORECARD_KEY_UNKNOWN,
    }
    .to_string();
    ParsedReceipt {
        payload_ok,
        scored,
        chosen,
        shadow,
        regime_key,
        holding_key,
    }
}

fn parse_outcome_event(ev: &LifeLogEvent) -> ParsedOutcome {
    let payload = serde_json::from_str::<Value>(&ev.payload_json)
        .ok()
        .filter(Value::is_object);
    let Some(payload) = payload else {
        return ParsedOutcome {
            payload_ok: false,
            chosen_was_best: None,
            chosen_regret_bps: None,
            shadow_was_best: None,
            shadow_regret_bps: None,
        };
    };
    ParsedOutcome {
        payload_ok: true,
        chosen_was_best: payload.get("chosen_was_best").and_then(Value::as_bool),
        chosen_regret_bps: payload.get("chosen_regret_bps").and_then(Value::as_i64),
        shadow_was_best: payload.get("shadow_was_best").and_then(Value::as_bool),
        shadow_regret_bps: payload.get("shadow_regret_bps").and_then(Value::as_i64),
    }
}

fn breakdown_in_order(
    mut map: BTreeMap<String, BucketAcc>,
    preferred: &[&str],
) -> Vec<ScorecardBreakdown> {
    let mut out = Vec::with_capacity(map.len());
    for &key in preferred {
        if let Some(acc) = map.remove(key) {
            out.push(ScorecardBreakdown {
                key: key.to_string(),
                receipts: acc.receipts,
                stats: acc.grade.finish(),
            });
        }
    }
    for (key, acc) in map {
        out.push(ScorecardBreakdown {
            key,
            receipts: acc.receipts,
            stats: acc.grade.finish(),
        });
    }
    out
}

/// Pure deterministic aggregation over parsed ledger receipt/outcome rows.
/// No I/O, no floating-point SQL; all ratios and means are rounded to 4 decimals.
pub fn score_life_log_rows(rows: &[LifeLogReceiptOutcome]) -> LifeLogScorecard {
    let mut receipts = 0usize;
    let mut receipts_with_scores = 0usize;
    let mut outcomes = 0usize;
    let mut invalid_receipt_payloads = 0usize;
    let mut invalid_outcome_payloads = 0usize;
    let mut overall = GradeAcc::default();
    let mut mismatches = MismatchStats::default();
    let mut by_shadow_action: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut by_chosen_action: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut by_regime: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut by_holding: BTreeMap<String, BucketAcc> = BTreeMap::new();

    for row in rows {
        receipts += 1;
        let rec = parse_receipt_row(row);
        if !rec.payload_ok {
            invalid_receipt_payloads += 1;
        }
        if rec.scored {
            receipts_with_scores += 1;
        }
        let shadow_key = rec
            .shadow
            .map(|a| a.code().to_string())
            .unwrap_or_else(|| SCORECARD_KEY_UNSCORED.to_string());
        let chosen_key = rec
            .chosen
            .map(|a| a.code().to_string())
            .unwrap_or_else(|| SCORECARD_KEY_UNKNOWN.to_string());

        by_shadow_action
            .entry(shadow_key.clone())
            .or_default()
            .receipts += 1;
        by_chosen_action
            .entry(chosen_key.clone())
            .or_default()
            .receipts += 1;
        by_regime
            .entry(rec.regime_key.clone())
            .or_default()
            .receipts += 1;
        by_holding
            .entry(rec.holding_key.clone())
            .or_default()
            .receipts += 1;

        let Some(outcome_ev) = row.outcome.as_ref() else {
            continue;
        };
        outcomes += 1;
        let out = parse_outcome_event(outcome_ev);
        if !out.payload_ok {
            invalid_outcome_payloads += 1;
            continue;
        }
        let (Some(chosen_was_best), Some(chosen_regret)) =
            (out.chosen_was_best, out.chosen_regret_bps)
        else {
            continue;
        };
        let shadow_grade = match (out.shadow_was_best, out.shadow_regret_bps) {
            (Some(shadow_was_best), Some(shadow_regret)) => Some((shadow_was_best, shadow_regret)),
            _ => None,
        };
        let mismatch = shadow_grade.is_some()
            && matches!((rec.chosen, rec.shadow), (Some(chosen), Some(shadow)) if chosen != shadow);

        overall.graded_outcomes += 1;
        if chosen_was_best {
            overall.chosen_best_count += 1;
        }
        overall.chosen_regrets.push(chosen_regret);
        if let Some((shadow_was_best, shadow_regret)) = shadow_grade {
            overall.shadow_graded_outcomes += 1;
            if shadow_was_best {
                overall.shadow_best_count += 1;
            }
            overall.shadow_regrets.push(shadow_regret);
            if mismatch {
                overall.mismatch_count += 1;
                mismatches.graded_mismatches += 1;
                if shadow_was_best {
                    mismatches.shadow_was_best += 1;
                }
                if chosen_was_best {
                    mismatches.chosen_was_best += 1;
                }
                if !shadow_was_best && !chosen_was_best {
                    mismatches.neither_was_best += 1;
                }
            }
        }

        let b_shadow = by_shadow_action.entry(shadow_key).or_default();
        let b_chosen = by_chosen_action.entry(chosen_key).or_default();
        let b_regime = by_regime.entry(rec.regime_key).or_default();
        let b_holding = by_holding.entry(rec.holding_key).or_default();
        for bucket in [b_shadow, b_chosen, b_regime, b_holding] {
            bucket.grade.graded_outcomes += 1;
            if chosen_was_best {
                bucket.grade.chosen_best_count += 1;
            }
            bucket.grade.chosen_regrets.push(chosen_regret);
            if let Some((shadow_was_best, shadow_regret)) = shadow_grade {
                bucket.grade.shadow_graded_outcomes += 1;
                if shadow_was_best {
                    bucket.grade.shadow_best_count += 1;
                }
                bucket.grade.shadow_regrets.push(shadow_regret);
                if mismatch {
                    bucket.grade.mismatch_count += 1;
                }
            }
        }
    }

    LifeLogScorecard {
        receipts,
        receipts_with_scores,
        outcomes,
        invalid_receipt_payloads,
        invalid_outcome_payloads,
        overall: overall.finish(),
        mismatches,
        by_shadow_action: breakdown_in_order(
            by_shadow_action,
            &["HOLD", "SELL", "BUY", SCORECARD_KEY_UNSCORED],
        ),
        by_chosen_action: breakdown_in_order(
            by_chosen_action,
            &["HOLD", "SELL", "BUY", SCORECARD_KEY_UNKNOWN],
        ),
        by_regime: breakdown_in_order(by_regime, &[]),
        by_holding: breakdown_in_order(
            by_holding,
            &[
                SCORECARD_HOLDING_KEY,
                SCORECARD_CASH_KEY,
                SCORECARD_KEY_UNKNOWN,
            ],
        ),
    }
}

/// Bounded read-only scorecard over the ledger's `decision_receipt` rows and their
/// latest child `outcome` events. Never writes to the ledger or engine state.
pub fn life_log_scorecard(ledger: &LedgerDb, limit: usize) -> Result<LifeLogScorecard, String> {
    let rows = ledger.list_life_log_receipt_outcomes(limit)?;
    Ok(score_life_log_rows(&rows))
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

    fn scorecard_receipt(id: i64, action: &str, payload: Value) -> LifeLogReceiptOutcome {
        LifeLogReceiptOutcome {
            receipt: LifeLogEvent {
                id,
                ts_iso: "2026-12-18T10:00:00+00:00".to_string(),
                cycle_id: format!("cycle-{id}"),
                kind: LIFE_LOG_RECEIPT_KIND.to_string(),
                symbol: "ETHUSDT".to_string(),
                action: action.to_string(),
                model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
                parent_id: None,
                due_iso: "2026-12-18T14:00:00+00:00".to_string(),
                price_usd: 100.0,
                payload_json: payload.to_string(),
            },
            outcome: None,
        }
    }

    fn scorecard_outcome(parent_id: i64, payload: Value) -> LifeLogEvent {
        LifeLogEvent {
            id: parent_id + 100,
            ts_iso: "2026-12-18T14:00:05+00:00".to_string(),
            cycle_id: format!("cycle-{parent_id}"),
            kind: LIFE_LOG_OUTCOME_KIND.to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "SELL".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: Some(parent_id),
            due_iso: String::new(),
            price_usd: 90.0,
            payload_json: payload.to_string(),
        }
    }

    fn scored_scorecard_row(
        id: i64,
        chosen: &str,
        shadow: &str,
        holding: bool,
        regime: &str,
        outcome: Option<(bool, i64, Option<(bool, i64)>)>,
    ) -> LifeLogReceiptOutcome {
        let payload = json!({
            "scorer": LIFE_LOG_SCORER_ID,
            "scores_bps": {"hold": 1, "sell": 2, "buy": 0},
            "shadow_action": shadow,
            "chosen_action": chosen,
            "seen": {"holding": holding, "regime": regime},
        });
        let mut row = scorecard_receipt(id, chosen, payload);
        row.outcome = outcome.map(|(chosen_was_best, chosen_regret, shadow_opt)| {
            let (shadow_was_best, shadow_regret) = shadow_opt
                .map(|(best, regret)| (json!(best), json!(regret)))
                .unwrap_or((Value::Null, Value::Null));
            scorecard_outcome(
                id,
                json!({
                    "chosen_was_best": chosen_was_best,
                    "chosen_regret_bps": chosen_regret,
                    "shadow_was_best": shadow_was_best,
                    "shadow_regret_bps": shadow_regret,
                }),
            )
        });
        row
    }

    #[test]
    fn scorecard_empty_and_unscored_samples_never_fabricate_shadow_metrics() {
        let empty = score_life_log_rows(&[]);
        assert_eq!(empty.receipts, 0);
        assert_eq!(empty.receipts_with_scores, 0);
        assert_eq!(empty.outcomes, 0);
        assert_eq!(empty.overall.graded_outcomes, 0);
        assert_eq!(empty.overall.chosen_accuracy, None);
        assert_eq!(empty.overall.shadow_accuracy, None);
        assert_eq!(empty.overall.mean_regret_delta_bps, None);
        assert_eq!(empty.overall.median_regret_delta_bps, None);
        assert!(empty.by_shadow_action.is_empty());
        assert!(empty.by_chosen_action.is_empty());
        assert!(empty.by_regime.is_empty());
        assert!(empty.by_holding.is_empty());

        let mut unscored = scorecard_receipt(
            1,
            "HOLD",
            json!({
                "scorer": "unavailable",
                "scores_bps": null,
                "shadow_action": null,
                "chosen_action": "HOLD",
                "seen": {"holding": false, "regime": ""}
            }),
        );
        unscored.outcome = Some(scorecard_outcome(
            1,
            json!({
                "chosen_was_best": true,
                "chosen_regret_bps": 0,
                "shadow_action": null,
                "shadow_was_best": null,
                "shadow_regret_bps": null
            }),
        ));
        let card = score_life_log_rows(&[unscored]);
        assert_eq!(card.receipts, 1);
        assert_eq!(card.receipts_with_scores, 0);
        assert_eq!(card.outcomes, 1);
        assert_eq!(card.overall.graded_outcomes, 1);
        assert_eq!(card.overall.chosen_best_count, 1);
        assert_eq!(card.overall.chosen_accuracy, Some(1.0));
        assert_eq!(card.overall.chosen_mean_regret_bps, Some(0.0));
        assert_eq!(card.overall.shadow_graded_outcomes, 0);
        assert_eq!(card.overall.shadow_accuracy, None);
        assert_eq!(card.overall.shadow_mean_regret_bps, None);
        assert_eq!(card.overall.shadow_median_regret_bps, None);
        assert_eq!(card.overall.mean_regret_delta_bps, None);
        assert_eq!(card.overall.median_regret_delta_bps, None);
        assert_eq!(card.mismatches.graded_mismatches, 0);
        assert_eq!(card.by_shadow_action.len(), 1);
        assert_eq!(card.by_shadow_action[0].key, "UNSCORED");
        assert_eq!(card.by_shadow_action[0].stats.shadow_graded_outcomes, 0);
        assert_eq!(card.by_chosen_action[0].key, "HOLD");
        assert_eq!(card.by_chosen_action[0].stats.chosen_accuracy, Some(1.0));
        assert_eq!(card.by_regime[0].key, "UNKNOWN");
        assert_eq!(card.by_holding[0].key, "CASH");
    }

    #[test]
    fn scorecard_aggregates_chosen_vs_shadow_accuracy_regret_and_breakdowns() {
        let rows = vec![
            // A: shadow SELL right, chosen HOLD wrong (+100 bps regret), mismatch.
            scored_scorecard_row(
                1,
                "HOLD",
                "SELL",
                true,
                "TrendUp",
                Some((false, 100, Some((true, 0)))),
            ),
            // B: shadow BUY and chosen BUY both best, no mismatch.
            scored_scorecard_row(
                2,
                "BUY",
                "BUY",
                false,
                "TrendUp",
                Some((true, 0, Some((true, 0)))),
            ),
            // C: both wrong (chosen regret 50, shadow regret 80), mismatch, neither best.
            scored_scorecard_row(
                3,
                "SELL",
                "HOLD",
                true,
                "Range",
                Some((false, 50, Some((false, 80)))),
            ),
            // D: scored receipt whose outcome has not matured yet.
            scored_scorecard_row(4, "HOLD", "HOLD", false, "Range", None),
        ];
        let card = score_life_log_rows(&rows);
        assert_eq!(card.receipts, 4);
        assert_eq!(card.receipts_with_scores, 4);
        assert_eq!(card.outcomes, 3);
        assert_eq!(card.invalid_receipt_payloads, 0);
        assert_eq!(card.invalid_outcome_payloads, 0);
        assert_eq!(card.overall.graded_outcomes, 3);
        assert_eq!(card.overall.chosen_best_count, 1);
        assert_eq!(card.overall.shadow_graded_outcomes, 3);
        assert_eq!(card.overall.shadow_best_count, 2);
        assert_eq!(card.overall.mismatch_count, 2);
        assert_eq!(card.overall.chosen_regret_sum_bps, 150);
        assert_eq!(card.overall.shadow_regret_sum_bps, 80);
        assert_eq!(card.overall.chosen_accuracy, Some(0.3333));
        assert_eq!(card.overall.shadow_accuracy, Some(0.6667));
        assert_eq!(card.overall.accuracy_delta, Some(0.3333));
        assert_eq!(card.overall.chosen_mean_regret_bps, Some(50.0));
        assert_eq!(card.overall.shadow_mean_regret_bps, Some(26.6667));
        assert_eq!(card.overall.mean_regret_delta_bps, Some(-23.3333));
        assert_eq!(card.overall.chosen_median_regret_bps, Some(50.0));
        assert_eq!(card.overall.shadow_median_regret_bps, Some(0.0));
        assert_eq!(card.overall.median_regret_delta_bps, Some(-50.0));
        assert_eq!(
            card.mismatches,
            MismatchStats {
                graded_mismatches: 2,
                shadow_was_best: 1,
                chosen_was_best: 0,
                neither_was_best: 1,
            }
        );

        let shadow_keys: Vec<&str> = card
            .by_shadow_action
            .iter()
            .map(|b| b.key.as_str())
            .collect();
        assert_eq!(shadow_keys, vec!["HOLD", "SELL", "BUY"]);
        let shadow_hold = &card.by_shadow_action[0];
        assert_eq!(shadow_hold.receipts, 2);
        assert_eq!(shadow_hold.stats.graded_outcomes, 1);
        assert_eq!(shadow_hold.stats.mismatch_count, 1);
        assert_eq!(shadow_hold.stats.chosen_regret_sum_bps, 50);
        assert_eq!(shadow_hold.stats.shadow_regret_sum_bps, 80);
        assert_eq!(shadow_hold.stats.chosen_mean_regret_bps, Some(50.0));
        assert_eq!(shadow_hold.stats.shadow_mean_regret_bps, Some(80.0));
        assert_eq!(shadow_hold.stats.mean_regret_delta_bps, Some(30.0));
        let shadow_sell = &card.by_shadow_action[1];
        assert_eq!(shadow_sell.receipts, 1);
        assert_eq!(shadow_sell.stats.shadow_best_count, 1);
        assert_eq!(shadow_sell.stats.chosen_regret_sum_bps, 100);
        assert_eq!(shadow_sell.stats.shadow_regret_sum_bps, 0);
        let shadow_buy = &card.by_shadow_action[2];
        assert_eq!(shadow_buy.receipts, 1);
        assert_eq!(shadow_buy.stats.chosen_best_count, 1);
        assert_eq!(shadow_buy.stats.shadow_best_count, 1);
        assert_eq!(shadow_buy.stats.mismatch_count, 0);

        let chosen_keys: Vec<&str> = card
            .by_chosen_action
            .iter()
            .map(|b| b.key.as_str())
            .collect();
        assert_eq!(chosen_keys, vec!["HOLD", "SELL", "BUY"]);
        assert_eq!(card.by_chosen_action[0].receipts, 2);
        assert_eq!(card.by_chosen_action[0].stats.graded_outcomes, 1);
        assert_eq!(card.by_chosen_action[1].receipts, 1);
        assert_eq!(card.by_chosen_action[2].receipts, 1);

        let regime_keys: Vec<&str> = card.by_regime.iter().map(|b| b.key.as_str()).collect();
        assert_eq!(regime_keys, vec!["Range", "TrendUp"]);
        assert_eq!(card.by_regime[0].receipts, 2);
        assert_eq!(card.by_regime[0].stats.graded_outcomes, 1);
        assert_eq!(card.by_regime[1].receipts, 2);
        assert_eq!(card.by_regime[1].stats.graded_outcomes, 2);
        assert_eq!(card.by_regime[1].stats.shadow_best_count, 2);
        assert_eq!(card.by_regime[1].stats.mismatch_count, 1);

        let holding_keys: Vec<&str> = card.by_holding.iter().map(|b| b.key.as_str()).collect();
        assert_eq!(holding_keys, vec!["HOLDING", "CASH"]);
        assert_eq!(card.by_holding[0].receipts, 2);
        assert_eq!(card.by_holding[0].stats.graded_outcomes, 2);
        assert_eq!(card.by_holding[0].stats.chosen_regret_sum_bps, 150);
        assert_eq!(card.by_holding[0].stats.shadow_regret_sum_bps, 80);
        assert_eq!(card.by_holding[0].stats.mismatch_count, 2);
        assert_eq!(card.by_holding[1].receipts, 2);
        assert_eq!(card.by_holding[1].stats.graded_outcomes, 1);
        assert_eq!(card.by_holding[1].stats.chosen_best_count, 1);
        assert_eq!(card.by_holding[1].stats.shadow_best_count, 1);

        let encoded = serde_json::to_string(&card).expect("scorecard json");
        let decoded: LifeLogScorecard = serde_json::from_str(&encoded).expect("decode scorecard");
        assert_eq!(decoded, card);
    }

    #[test]
    fn scorecard_handles_malformed_payloads_and_action_fallbacks() {
        let mut bad_receipt = scorecard_receipt(10, "SPOT_BUY", json!({}));
        bad_receipt.receipt.payload_json = "{not-json".to_string();
        bad_receipt.outcome = Some(scorecard_outcome(
            10,
            json!({
                "chosen_was_best": false,
                "chosen_regret_bps": 25,
                "shadow_was_best": null,
                "shadow_regret_bps": null
            }),
        ));
        let mut bad_outcome = scorecard_receipt(
            11,
            "SELL",
            json!({
                "scorer": LIFE_LOG_SCORER_ID,
                "scores_bps": {"hold": 1, "sell": 2, "buy": 0},
                "shadow_action": "HOLD",
                "chosen_action": "SELL",
                "seen": {"holding": true, "regime": "Range"}
            }),
        );
        bad_outcome.outcome = Some(scorecard_outcome(11, json!("not-an-object")));

        let card = score_life_log_rows(&[bad_receipt, bad_outcome]);
        assert_eq!(card.receipts, 2);
        assert_eq!(card.receipts_with_scores, 1);
        assert_eq!(card.outcomes, 2);
        assert_eq!(card.invalid_receipt_payloads, 1);
        assert_eq!(card.invalid_outcome_payloads, 1);
        assert_eq!(card.overall.graded_outcomes, 1);
        assert_eq!(card.overall.chosen_best_count, 0);
        assert_eq!(card.overall.chosen_accuracy, Some(0.0));
        assert_eq!(card.overall.chosen_regret_sum_bps, 25);
        assert_eq!(card.overall.shadow_graded_outcomes, 0);
        assert_eq!(card.overall.shadow_accuracy, None);
        assert_eq!(card.mismatches.graded_mismatches, 0);

        let chosen_keys: Vec<&str> = card
            .by_chosen_action
            .iter()
            .map(|b| b.key.as_str())
            .collect();
        assert_eq!(chosen_keys, vec!["SELL", "BUY"]);
        // Malformed receipt still grades its valid outcome under fallback receipt.action.
        assert_eq!(card.by_chosen_action[0].stats.graded_outcomes, 0);
        assert_eq!(card.by_chosen_action[1].stats.graded_outcomes, 1);
        assert_eq!(card.by_chosen_action[1].stats.chosen_regret_sum_bps, 25);
        assert_eq!(card.by_shadow_action[0].key, "HOLD");
        assert_eq!(card.by_shadow_action[1].key, "UNSCORED");
        assert_eq!(card.by_holding[0].key, "HOLDING");
        assert_eq!(card.by_holding[1].key, "UNKNOWN");
    }

    #[test]
    fn scorecard_regret_median_handles_even_and_odd_samples() {
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[7]), Some(7.0));
        assert_eq!(median(&[10, 20]), Some(15.0));
        assert_eq!(median(&[30, 10, 20]), Some(20.0));
        assert_eq!(median(&[-10, 10]), Some(0.0));
    }

    #[test]
    fn life_log_scorecard_reads_ledger_without_writing() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("sbta_scorecard_{}", rand::random::<u64>()));
        let db = crate::ledger::LedgerDb::open(&dir)?;
        let rec_id = db.append_life_log(&NewLifeLogEvent {
            ts_iso: "2026-12-18T10:00:00+00:00".to_string(),
            cycle_id: "cycle-1".to_string(),
            kind: LIFE_LOG_RECEIPT_KIND.to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "HOLD".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: None,
            due_iso: "2026-12-18T14:00:00+00:00".to_string(),
            price_usd: 100.0,
            payload_json: json!({
                "scorer": LIFE_LOG_SCORER_ID,
                "scores_bps": {"hold": 1, "sell": 2, "buy": 0},
                "shadow_action": "SELL",
                "chosen_action": "HOLD",
                "seen": {"holding": true, "regime": "TrendUp"}
            })
            .to_string(),
        })?;
        db.append_life_log(&NewLifeLogEvent {
            ts_iso: "2026-12-18T14:00:05+00:00".to_string(),
            cycle_id: "cycle-1".to_string(),
            kind: LIFE_LOG_OUTCOME_KIND.to_string(),
            symbol: "ETHUSDT".to_string(),
            action: "SELL".to_string(),
            model_version: "aras_core.gen2.jepa.gen3.shadow.v1".to_string(),
            parent_id: Some(rec_id),
            due_iso: String::new(),
            price_usd: 90.0,
            payload_json: json!({
                "chosen_was_best": false,
                "chosen_regret_bps": 100,
                "shadow_was_best": true,
                "shadow_regret_bps": 0
            })
            .to_string(),
        })?;
        let before = db.life_log_count(None)?;
        let card = life_log_scorecard(&db, 50)?;
        let after = db.life_log_count(None)?;
        assert_eq!(before, 2);
        assert_eq!(after, before, "scorecard helper must be read-only");
        assert_eq!(card.receipts, 1);
        assert_eq!(card.receipts_with_scores, 1);
        assert_eq!(card.outcomes, 1);
        assert_eq!(card.overall.chosen_accuracy, Some(0.0));
        assert_eq!(card.overall.shadow_accuracy, Some(1.0));
        assert_eq!(card.overall.mean_regret_delta_bps, Some(-100.0));
        assert_eq!(card.mismatches.shadow_was_best, 1);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
