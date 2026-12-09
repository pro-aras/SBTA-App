//! Shariah Compliance Engine:
//! - <1ms deterministic pre-trade veto (SUI/XPL/riba/leverage/shorting/falling-knife)
//! - Once-daily 4-source Halal screener (SC Malaysia, Fasset, Sharlife, SharifBot)
//! - Zakat calculation (354d lunar hawl, 2.5% lunar / 2.577% solar, Silver 595g vs Gold 85g nisab)

use crate::money::format_subfils;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

/// Silver 595g Nisab in AED sub-fils (595g * 3.60 AED/g = 2,142.0000 AED)
pub const NISAB_SILVER_595G_SUBFILS: i64 = 21_420_000;
/// Gold 85g Nisab in AED sub-fils (85g * 320.00 AED/g = 27,200.0000 AED)
pub const NISAB_GOLD_85G_SUBFILS: i64 = 272_000_000;
pub const HAWL_LUNAR_DAYS: u32 = 354;

const HARD_BLOCKED_BASES: &[&str] = &[
    "SUI", "XPL", "DOGE", "SHIB", "PEPE", "FLOKI", "LUNA", "LUNC", "FTT", "TRX",
    "1000CAT", "1000CHEEMS", "1MBABYDOGE", "BABYDOGE", "BONK", "WIF", "BOME",
    "MEME", "TURBO", "NEIRO", "HMSTR", "PNUT", "MOG", "BRETT",
    "TMFB", "JPMB", "NFLXB", "TTWOB",
];

#[derive(Debug, Clone, Deserialize)]
pub struct PreTradeVetoRequest {
    pub symbol: String,
    #[serde(default = "default_side")]
    pub side: String,
    #[serde(default = "default_leverage")]
    pub leverage: f64,
    #[serde(default)]
    pub is_short: bool,
    #[serde(default)]
    pub uses_riba: bool,
    #[serde(default)]
    pub price_drop_24h_pct: f64,
}

fn default_side() -> String {
    "BUY".to_string()
}
fn default_leverage() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreTradeVetoResult {
    pub allowed: bool,
    pub code: String,
    pub reason: String,
    pub latency_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HalalTokenRow {
    pub symbol: String,
    pub name: String,
    pub consensus: String,
    pub ifg: String,
    pub cryptohalal: String,
    pub musaffa: String,
    pub aaoifi: String,
    pub held_qty_sats: i64,
    pub held_qty_fmt: String,
    pub open_buys_count: i64,
    pub rationale: String,
    pub last_checked_iso: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwindEvent {
    pub id: i64,
    pub ts_iso: String,
    pub symbol: String,
    pub open_buys_cancelled: i64,
    pub exited_qty_sats: i64,
    pub exited_qty_fmt: String,
    pub cost_basis_subfils: i64,
    pub cost_basis_aed: String,
    pub exit_proceeds_subfils: i64,
    pub exit_proceeds_aed: String,
    pub net_delta_subfils: i64,
    pub net_delta_aed: String,
    pub outcome: String,
    pub purification_routed_subfils: i64,
    pub purification_routed_aed: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZakatSummary {
    pub nisab_standard: String,
    pub nisab_threshold_subfils: i64,
    pub nisab_threshold_aed: String,
    pub zakatable_assets_subfils: i64,
    pub zakatable_assets_aed: String,
    pub above_nisab: bool,
    pub hawl_day: u32,
    pub hawl_days_total: u32,
    pub rate_lunar_pct: String,
    pub rate_solar_pct: String,
    pub zakat_due_lunar_subfils: i64,
    pub zakat_due_lunar_aed: String,
    pub zakat_due_solar_subfils: i64,
    pub zakat_due_solar_aed: String,
    pub purification_owed_subfils: i64,
    pub purification_owed_aed: String,
}

pub fn normalize_symbol(raw: &str) -> String {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return "BTCUSDT".to_string();
    }
    if s == "AED" || s == "USD" || s == "USDT" || s.ends_with("USDT") || s.ends_with("AED") {
        s
    } else {
        format!("{s}USDT")
    }
}

pub fn base_asset(symbol: &str) -> String {
    let upper = symbol.trim().to_ascii_uppercase();
    if let Some(b) = upper.strip_suffix("USDT") {
        return b.to_string();
    }
    if let Some(b) = upper.strip_suffix("BUSD") {
        return b.to_string();
    }
    if let Some(b) = upper.strip_suffix("AED") {
        if !b.is_empty() {
            return b.to_string();
        }
    }
    upper
}

/// Deterministic <1ms pre-trade Shariah veto engine.
pub fn evaluate_pre_trade_veto(
    req: &PreTradeVetoRequest,
    red_symbols: &HashSet<String>,
) -> PreTradeVetoResult {
    let start = Instant::now();
    let norm_sym = normalize_symbol(&req.symbol);
    let base = base_asset(&norm_sym);
    let side = req.side.trim().to_ascii_uppercase();

    if req.uses_riba {
        return PreTradeVetoResult {
            allowed: false,
            code: "RIBA_FORBIDDEN".to_string(),
            reason: "Trade involves riba (interest/margin borrowing), strictly prohibited.".to_string(),
            latency_us: start.elapsed().as_micros() as u64,
        };
    }

    if req.leverage > 1.0 + 1e-9 {
        return PreTradeVetoResult {
            allowed: false,
            code: "LEVERAGE_FORBIDDEN".to_string(),
            reason: format!(
                "Leverage {:.2}x rejected: Spot-Only 1.00x execution enforced.",
                req.leverage
            ),
            latency_us: start.elapsed().as_micros() as u64,
        };
    }

    if req.is_short {
        return PreTradeVetoResult {
            allowed: false,
            code: "SHORTING_FORBIDDEN".to_string(),
            reason: "Short selling (selling unowned borrowed assets) is strictly vetoed.".to_string(),
            latency_us: start.elapsed().as_micros() as u64,
        };
    }

    if side == "BUY" {
        if HARD_BLOCKED_BASES.contains(&base.as_str()) {
            return PreTradeVetoResult {
                allowed: false,
                code: "HARAM_ASSET".to_string(),
                reason: format!(
                    "{norm_sym} is explicitly excluded under Shariah policy (hard blocklist: SUI, XPL, speculative/non-compliant assets)."
                ),
                latency_us: start.elapsed().as_micros() as u64,
            };
        }

        if red_symbols.contains(&norm_sym) || red_symbols.contains(&base) {
            return PreTradeVetoResult {
                allowed: false,
                code: "COMPLIANCE_RED".to_string(),
                reason: format!(
                    "{norm_sym} is flagged RED by 4-source Halal screening; all buys are blocked."
                ),
                latency_us: start.elapsed().as_micros() as u64,
            };
        }

        if req.price_drop_24h_pct <= -12.0 {
            return PreTradeVetoResult {
                allowed: false,
                code: "FALLING_KNIFE_VETO".to_string(),
                reason: format!(
                    "Falling-knife protection triggered ({:.2}% 24h drop <= -12.0%); buy vetoed.",
                    req.price_drop_24h_pct
                ),
                latency_us: start.elapsed().as_micros() as u64,
            };
        }
    }

    PreTradeVetoResult {
        allowed: true,
        code: "HALAL_PASS".to_string(),
        reason: format!(
            "{side} {norm_sym} passed deterministic 1x Spot-Only Shariah pre-trade gate."
        ),
        latency_us: start.elapsed().as_micros() as u64,
    }
}

/// Computes exact integer-subfils Zakat under Silver 595g or Gold 85g Nisab (2.5% lunar / 2.577% solar).
pub fn compute_zakat(
    nisab_standard: &str,
    zakatable_assets_subfils: i64,
    hawl_day: u32,
    purification_owed_subfils: i64,
) -> ZakatSummary {
    let norm_std = if nisab_standard == "gold_85g" {
        "gold_85g"
    } else {
        "silver_595g"
    };
    let threshold = if norm_std == "gold_85g" {
        NISAB_GOLD_85G_SUBFILS
    } else {
        NISAB_SILVER_595G_SUBFILS
    };
    let clean_assets = zakatable_assets_subfils.max(0);
    let above_nisab = clean_assets >= threshold;

    // 2.5% = 25 / 1000; 2.577% = 2577 / 100_000 (exact i128 integer arithmetic).
    let lunar_due = if above_nisab {
        ((clean_assets as i128 * 25 + 500) / 1000) as i64
    } else {
        0
    };
    let solar_due = if above_nisab {
        ((clean_assets as i128 * 2577 + 50_000) / 100_000) as i64
    } else {
        0
    };

    ZakatSummary {
        nisab_standard: norm_std.to_string(),
        nisab_threshold_subfils: threshold,
        nisab_threshold_aed: format_subfils(threshold),
        zakatable_assets_subfils: clean_assets,
        zakatable_assets_aed: format_subfils(clean_assets),
        above_nisab,
        hawl_day: hawl_day.clamp(1, HAWL_LUNAR_DAYS),
        hawl_days_total: HAWL_LUNAR_DAYS,
        rate_lunar_pct: "2.500%".to_string(),
        rate_solar_pct: "2.577%".to_string(),
        zakat_due_lunar_subfils: lunar_due,
        zakat_due_lunar_aed: format_subfils(lunar_due),
        zakat_due_solar_subfils: solar_due,
        zakat_due_solar_aed: format_subfils(solar_due),
        purification_owed_subfils,
        purification_owed_aed: format_subfils(purification_owed_subfils),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedAuditRow {
    pub symbol: String,
    pub name: String,
    pub consensus: String,
    pub ifg: String,
    pub cryptohalal: String,
    pub musaffa: String,
    pub aaoifi: String,
    pub rationale: String,
}

pub fn default_four_source_seed() -> Vec<SeedAuditRow> {
    vec![
        SeedAuditRow {
            symbol: "BTCUSDT".into(),
            name: "Bitcoin".into(),
            consensus: "GREEN".into(),
            ifg: "COMPLIANT".into(),
            cryptohalal: "COMPLIANT".into(),
            musaffa: "COMPLIANT".into(),
            aaoifi: "COMPLIANT".into(),
            rationale: "Decentralized spot digital commodity endorsed by SC Malaysia SAC (234th Meeting) and SharifBot AAOIFI SS17.".into(),
        },
        SeedAuditRow {
            symbol: "ETHUSDT".into(),
            name: "Ethereum".into(),
            consensus: "GREEN".into(),
            ifg: "COMPLIANT".into(),
            cryptohalal: "COMPLIANT".into(),
            musaffa: "COMPLIANT".into(),
            aaoifi: "COMPLIANT".into(),
            rationale: "Utility settlement network; direct 1x Spot ownership without interest staking.".into(),
        },
        SeedAuditRow {
            symbol: "SOLUSDT".into(),
            name: "Solana".into(),
            consensus: "GREEN".into(),
            ifg: "GREY".into(),
            cryptohalal: "COMPLIANT".into(),
            musaffa: "COMPLIANT".into(),
            aaoifi: "COMPLIANT".into(),
            rationale: "High-throughput execution layer; refresh live screening for latest multi-source status.".into(),
        },
        SeedAuditRow {
            symbol: "ADAUSDT".into(),
            name: "Cardano".into(),
            consensus: "GREEN".into(),
            ifg: "GREY".into(),
            cryptohalal: "COMPLIANT".into(),
            musaffa: "COMPLIANT".into(),
            aaoifi: "COMPLIANT".into(),
            rationale: "Spot protocol token; transparent governance and zero riba lending.".into(),
        },
        SeedAuditRow {
            symbol: "LINKUSDT".into(),
            name: "Chainlink".into(),
            consensus: "AMBER".into(),
            ifg: "COMPLIANT".into(),
            cryptohalal: "COMPLIANT".into(),
            musaffa: "GREY".into(),
            aaoifi: "COMPLIANT".into(),
            rationale: "Oracle utility network; monitor DeFi integrations on daily screening.".into(),
        },
        SeedAuditRow {
            symbol: "SUIUSDT".into(),
            name: "Sui".into(),
            consensus: "RED".into(),
            ifg: "NON_COMPLIANT".into(),
            cryptohalal: "NON_COMPLIANT".into(),
            musaffa: "NON_COMPLIANT".into(),
            aaoifi: "NON_COMPLIANT".into(),
            rationale: "Hard-blocked under strict Shariah policy; all buys deterministically vetoed.".into(),
        },
        SeedAuditRow {
            symbol: "XPLUSDT".into(),
            name: "XPL".into(),
            consensus: "RED".into(),
            ifg: "NON_COMPLIANT".into(),
            cryptohalal: "NON_COMPLIANT".into(),
            musaffa: "NON_COMPLIANT".into(),
            aaoifi: "NON_COMPLIANT".into(),
            rationale: "Hard-blocked under strict Shariah policy; excluded from trading universe.".into(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_blocks_haram_and_executes_under_1ms() {
        let reds = HashSet::new();
        for sym in ["SUIUSDT", "SUI", "XPL", "XPLUSDT"] {
            let res = evaluate_pre_trade_veto(
                &PreTradeVetoRequest {
                    symbol: sym.to_string(),
                    side: "BUY".to_string(),
                    leverage: 1.0,
                    is_short: false,
                    uses_riba: false,
                    price_drop_24h_pct: 0.0,
                },
                &reds,
            );
            assert!(!res.allowed);
            assert!(res.latency_us < 1000, "veto took {}us", res.latency_us);
        }

        let lev = evaluate_pre_trade_veto(
            &PreTradeVetoRequest {
                symbol: "BTCUSDT".to_string(),
                side: "BUY".to_string(),
                leverage: 3.0,
                is_short: false,
                uses_riba: false,
                price_drop_24h_pct: 0.0,
            },
            &reds,
        );
        assert!(!lev.allowed);
        assert_eq!(lev.code, "LEVERAGE_FORBIDDEN");

        let fk = evaluate_pre_trade_veto(
            &PreTradeVetoRequest {
                symbol: "BTCUSDT".to_string(),
                side: "BUY".to_string(),
                leverage: 1.0,
                is_short: false,
                uses_riba: false,
                price_drop_24h_pct: -15.5,
            },
            &reds,
        );
        assert!(!fk.allowed);
        assert_eq!(fk.code, "FALLING_KNIFE_VETO");

        let ok = evaluate_pre_trade_veto(
            &PreTradeVetoRequest {
                symbol: "BTCUSDT".to_string(),
                side: "BUY".to_string(),
                leverage: 1.0,
                is_short: false,
                uses_riba: false,
                price_drop_24h_pct: -2.0,
            },
            &reds,
        );
        assert!(ok.allowed);
        assert!(ok.latency_us < 1000);
    }

    #[test]
    fn zakat_computes_exact_lunar_and_solar() {
        let z = compute_zakat("silver_595g", 100_000_000, 120, 0);
        assert!(z.above_nisab);
        assert_eq!(z.zakat_due_lunar_aed, "250.0000");
        assert_eq!(z.zakat_due_solar_aed, "257.7000");
    }
}
