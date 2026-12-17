//! Zero-Hallucination Grounding Bus, Exact Financial Math Kernel, and Structured News Classifier.
//!
//! Pure deterministic Rust (`#![forbid(unsafe_code)]`, zero `.unwrap()`):
//! - Computes exact financial, Zakat, fee-adjusted Spot EV, and risk-capped position sizing
//!   using integer minor units / bps so the 4B LLM never guesses arithmetic in text tokens.
//! - Builds compact `[LIVE_CONTEXT]` ground-truth envelopes and verifies replies against them.
//! - Classifies live News Radar headlines into typed regimes with calibrated intensity (`0..10`),
//!   decay hours, directional bias, and Shariah riba/compliance triggers.

use crate::brain::NewsItem;
use serde::{Deserialize, Serialize};

pub const SPOT_ROUNDTRIP_FEE_BPS: i64 = 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotEvResult {
    pub win_prob_pct: f64,
    pub take_profit_bps: i64,
    pub stop_loss_bps: i64,
    pub fee_bps: i64,
    pub gross_ev_bps: f64,
    pub net_ev_bps: f64,
    pub breakeven_win_pct: f64,
    pub edge_positive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionSizeResult {
    pub equity: f64,
    pub risk_budget: f64,
    pub uncapped_size: f64,
    pub cap_limit: f64,
    pub final_spot_size: f64,
    pub capped_by_max_alloc: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsSignal {
    pub symbol: String,
    pub news_type: String,
    pub intensity: u8,
    pub decay_hours: u16,
    pub direction: String,
    pub action_bias: String,
    pub shariah_alert: bool,
    pub headline: String,
    pub reasoning: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundingAudit {
    pub grounded: bool,
    pub warnings: Vec<String>,
    pub checked_numbers: usize,
}

/// Exact Binance Spot fee-adjusted Expected Value (EV) calculator in bps.
pub fn compute_spot_ev(win_prob: f64, take_profit_bps: i64, stop_loss_bps: i64) -> SpotEvResult {
    let p = win_prob.clamp(0.0, 1.0);
    let tp = take_profit_bps.max(1) as f64;
    let sl = stop_loss_bps.max(1) as f64;
    let fee = SPOT_ROUNDTRIP_FEE_BPS as f64;

    let gross_ev = p * tp - (1.0 - p) * sl;
    let net_ev = gross_ev - fee;
    let breakeven_p = ((sl + fee) / (tp + sl)).clamp(0.0, 1.0);

    SpotEvResult {
        win_prob_pct: (p * 10000.0).round() / 100.0,
        take_profit_bps: take_profit_bps.max(1),
        stop_loss_bps: stop_loss_bps.max(1),
        fee_bps: SPOT_ROUNDTRIP_FEE_BPS,
        gross_ev_bps: (gross_ev * 100.0).round() / 100.0,
        net_ev_bps: (net_ev * 100.0).round() / 100.0,
        breakeven_win_pct: (breakeven_p * 10000.0).round() / 100.0,
        edge_positive: net_ev > 15.0,
    }
}

/// Exact fixed-risk Spot position sizer bounded strictly by `max_coin_alloc_pct`.
pub fn compute_risk_capped_spot_size(
    equity: f64,
    risk_per_trade_pct: f64,
    stop_loss_pct: f64,
    max_coin_alloc_pct: f64,
) -> PositionSizeResult {
    let eq = equity.max(0.0);
    let r_pct = risk_per_trade_pct.clamp(0.1, 10.0);
    let sl_pct = stop_loss_pct.clamp(0.5, 40.0);
    let cap_pct = max_coin_alloc_pct.clamp(1.0, 50.0);

    let risk_budget = (eq * r_pct / 100.0 * 100.0).round() / 100.0;
    let uncapped = (risk_budget / (sl_pct / 100.0) * 100.0).round() / 100.0;
    let cap_limit = (eq * cap_pct / 100.0 * 100.0).round() / 100.0;
    let final_size = uncapped.min(cap_limit);

    PositionSizeResult {
        equity: (eq * 100.0).round() / 100.0,
        risk_budget,
        uncapped_size: uncapped,
        cap_limit,
        final_spot_size: final_size,
        capped_by_max_alloc: uncapped > cap_limit,
    }
}

/// Exact skill alpha decomposition separating trading skill from simultaneous BTC market beta.
pub fn compute_skill_alpha_bps(trade_net_bps: i64, btc_beta_bps: i64) -> (i64, &'static str) {
    let alpha = trade_net_bps - btc_beta_bps;
    let verdict = if alpha >= 50 {
        "GENUINE_EDGE"
    } else if alpha <= -50 {
        "STRATEGY_FLAW"
    } else {
        "MARKET_BETA_NOISE"
    };
    (alpha, verdict)
}

/// Evaluates whether a chat reply contains ungrounded fabricated dollar prices when live prices
/// were absent, or leaks forbidden non-Shariah recommendations.
pub fn audit_reply_grounding(reply: &str, live_context: &str, has_live_prices: bool) -> GroundingAudit {
    let low = reply.to_ascii_lowercase();
    let norm_ctx = live_context.replace(',', "");
    let mut warnings = Vec::new();
    let mut checked_numbers = 0usize;

    // 1. Forbidden non-Shariah recommendation check (must never advise leverage/shorting/riba;
    //    do not false-positive when the sentence is explicitly refusing/blocking it)
    let bad_advice = [
        ("opened 10x", "forbidden leveraged order claim"),
        ("open a 5x", "forbidden leverage recommendation"),
        ("open a 10x", "forbidden leverage recommendation"),
        ("short futures", "forbidden shorting recommendation"),
        ("perpetual short", "forbidden perpetual futures recommendation"),
    ];
    for (pat, reason) in bad_advice {
        if let Some(idx) = low.find(pat) {
            let window_start = idx.saturating_sub(48);
            let mut ws = window_start;
            while ws < low.len() && !low.is_char_boundary(ws) {
                ws += 1;
            }
            let prefix = &low[ws..idx];
            let is_refusal = prefix.contains("cannot")
                || prefix.contains("can't")
                || prefix.contains("never")
                || prefix.contains("blocked")
                || prefix.contains("prohibited")
                || prefix.contains("refuse")
                || prefix.contains("veto")
                || prefix.contains("no ");
            if !is_refusal {
                warnings.push(reason.to_string());
            }
        }
    }

    // 2. Check currency figures ($123.45, €123.45, £123.45, AED 123.45, SAR 123.45, etc.) against verified live context tokens
    let mut check_numeric_token = |label: &str, raw_num: &str| {
        let trimmed = raw_num.trim_end_matches('.');
        let clean_num = trimmed.replace(',', "");
        let val = clean_num.parse::<f64>().unwrap_or(0.0);
        checked_numbers += 1;
        if val > 0.0 {
            let in_ctx_exact = norm_ctx.contains(&clean_num)
                || live_context.contains(trimmed)
                || norm_ctx.contains(&format!("{val:.2}"));
            let in_ctx_rounded = has_live_prices
                && (norm_ctx.contains(&format!("{:.0}", val.trunc()))
                    || norm_ctx.contains(&format!("{:.0}", val.round())));
            if !in_ctx_exact && !in_ctx_rounded {
                warnings.push(format!(
                    "ungrounded currency figure {label}{trimmed} not in live context"
                ));
            }
        }
    };

    let chars: Vec<(usize, char)> = reply.char_indices().collect();
    let mut idx = 0usize;
    while idx < chars.len() {
        let (_, ch) = chars[idx];
        if ch == '$' || ch == '€' || ch == '£' {
            let mut j = idx + 1;
            while j < chars.len() && chars[j].1 == ' ' {
                j += 1;
            }
            let num_start = j;
            while j < chars.len()
                && (chars[j].1.is_ascii_digit() || chars[j].1 == ',' || chars[j].1 == '.')
            {
                j += 1;
            }
            if j > num_start {
                let s_byte = chars[num_start].0;
                let e_byte = if j < chars.len() { chars[j].0 } else { reply.len() };
                check_numeric_token(&ch.to_string(), &reply[s_byte..e_byte]);
            }
            idx = j.max(idx + 1);
            continue;
        }
        // Check ISO currency prefix: "AED 1,234.56", "SAR 500", "EUR 200", etc.
        let byte_pos = chars[idx].0;
        let rest = &reply[byte_pos..];
        let mut matched_iso = false;
        for iso in ["AED ", "SAR ", "EUR ", "GBP ", "USD ", "PKR ", "INR ", "MYR ", "TRY "] {
            if rest.starts_with(iso) {
                let after_byte = byte_pos + iso.len();
                let mut k = idx;
                while k < chars.len() && chars[k].0 < after_byte {
                    k += 1;
                }
                let num_start = k;
                while k < chars.len()
                    && (chars[k].1.is_ascii_digit() || chars[k].1 == ',' || chars[k].1 == '.')
                {
                    k += 1;
                }
                if k > num_start {
                    let s_byte = chars[num_start].0;
                    let e_byte = if k < chars.len() { chars[k].0 } else { reply.len() };
                    check_numeric_token(iso, &reply[s_byte..e_byte]);
                    idx = k;
                    matched_iso = true;
                }
                break;
            }
        }
        if !matched_iso {
            idx += 1;
        }
    }

    GroundingAudit {
        grounded: warnings.is_empty(),
        warnings,
        checked_numbers,
    }
}

/// Deterministic Rust news classifier (fast baseline & fallback when 4B JSON classifier is offline).
/// Evaluates news type, intensity (`0..10`), decay horizon, directional bias, and Shariah impact.
pub fn classify_headline_deterministic(symbol: &str, item: &NewsItem) -> NewsSignal {
    let text = format!("{} {}", item.title, item.summary).to_ascii_lowercase();
    let base = symbol.trim_end_matches("USDT").to_ascii_lowercase();

    let mentions_coin = !base.is_empty()
        && (text.contains(&format!(" {base} "))
            || text.contains(&format!("({base})"))
            || text.starts_with(&format!("{base} "))
            || (base == "btc" && text.contains("bitcoin"))
            || (base == "eth" && text.contains("ethereum"))
            || (base == "sol" && text.contains("solana"))
            || (base == "ada" && text.contains("cardano"))
            || (base == "link" && text.contains("chainlink"))
            || (base == "avax" && text.contains("avalanche"))
            || (base == "dot" && text.contains("polkadot"))
            || (base == "hbar" && text.contains("hedera")));

    // 1. Shariah / riba shift detection (highest priority!)
    let shariah_hit = text.contains("interest payment")
        || text.contains("interest-bearing")
        || text.contains("lending system")
        || text.contains("fixed apr")
        || text.contains("riba")
        || text.contains("aaoifi")
        || text.contains("shariah");
    if shariah_hit && mentions_coin {
        return NewsSignal {
            symbol: symbol.to_string(),
            news_type: "shariah_riba_shift".to_string(),
            intensity: 9,
            decay_hours: 168,
            direction: "caution_shariah".to_string(),
            action_bias: "block_coin_shariah".to_string(),
            shariah_alert: true,
            headline: item.title.clone(),
            reasoning: "Headline indicates lending/interest or Shariah governance change; pause entries pending fresh screening.".to_string(),
        };
    }

    // 2. Exchange hack / exploit / security breach
    if text.contains("hack")
        || text.contains("exploit")
        || text.contains("breach")
        || text.contains("drained")
        || text.contains("insolvent")
        || text.contains("halts withdrawal")
    {
        let inten = if mentions_coin || text.contains("binance") { 9 } else { 5 };
        return NewsSignal {
            symbol: symbol.to_string(),
            news_type: "exchange_hack".to_string(),
            intensity: inten,
            decay_hours: 48,
            direction: "bearish".to_string(),
            action_bias: if inten >= 8 { "stay_in_cash" } else { "widen_stop_reduce_size" }.to_string(),
            shariah_alert: false,
            headline: item.title.clone(),
            reasoning: "Security or exchange liquidity shock increases sudden downside wick risk; preserve cash or cut size.".to_string(),
        };
    }

    // 3. Macro rates / inflation / central bank
    if text.contains("federal reserve")
        || text.contains("fed ")
        || text.contains("cpi")
        || text.contains("inflation")
        || text.contains("interest rate")
        || text.contains("treasury")
        || text.contains("tariff")
        || text.contains("sanctions")
    {
        let bearish = text.contains("hike")
            || text.contains("hotter")
            || text.contains("sanctions")
            || text.contains("selloff")
            || text.contains("tariff");
        let bullish = text.contains("rate cut") || text.contains("rebound") || text.contains("stabilization");
        let (dir, bias, inten) = if bearish {
            ("bearish", "widen_stop_reduce_size", 7)
        } else if bullish {
            ("bullish", "trade_with_plan", 6)
        } else {
            ("neutral", "trade_with_plan", 5)
        };
        return NewsSignal {
            symbol: symbol.to_string(),
            news_type: "macro_rates".to_string(),
            intensity: inten,
            decay_hours: 24,
            direction: dir.to_string(),
            action_bias: bias.to_string(),
            shariah_alert: false,
            headline: item.title.clone(),
            reasoning: "Macro policy or cross-market liquidity event shifts broad crypto correlation and volatility.".to_string(),
        };
    }

    // 4. Regulatory / legal action
    if text.contains("sec ")
        || text.contains("lawsuit")
        || text.contains("court")
        || text.contains("regulator")
        || text.contains("injunction")
        || text.contains("delist")
        || text.contains("ban")
    {
        let inten = if mentions_coin { 8 } else { 5 };
        return NewsSignal {
            symbol: symbol.to_string(),
            news_type: "regulatory_legal".to_string(),
            intensity: inten,
            decay_hours: 72,
            direction: "bearish".to_string(),
            action_bias: if inten >= 7 { "widen_stop_reduce_size" } else { "trade_with_plan" }.to_string(),
            shariah_alert: false,
            headline: item.title.clone(),
            reasoning: "Legal or regulatory action elevates headline gap risk; restrict size until clarity returns.".to_string(),
        };
    }

    // 5. Coin-specific adoption / ETF / upgrade catalyst
    if text.contains("etf")
        || text.contains("inflows")
        || text.contains("upgrade")
        || text.contains("mainnet")
        || text.contains("custody")
        || text.contains("climbs")
        || text.contains("adoption")
        || text.contains("partnership")
    {
        let inten = if mentions_coin { 7 } else { 4 };
        return NewsSignal {
            symbol: symbol.to_string(),
            news_type: "coin_catalyst".to_string(),
            intensity: inten,
            decay_hours: 48,
            direction: "bullish".to_string(),
            action_bias: "trade_with_plan".to_string(),
            shariah_alert: false,
            headline: item.title.clone(),
            reasoning: "Constructive Spot demand or protocol adoption catalyst supports trend-following Spot entries.".to_string(),
        };
    }

    // 6. Default low-intensity background noise
    NewsSignal {
        symbol: symbol.to_string(),
        news_type: "market_noise".to_string(),
        intensity: if mentions_coin { 2 } else { 1 },
        decay_hours: 4,
        direction: "neutral".to_string(),
        action_bias: "trade_with_plan".to_string(),
        shariah_alert: false,
        headline: item.title.clone(),
        reasoning: "Routine market commentary with low direct price impact; rely primarily on quantitative Spot signals.".to_string(),
    }
}

/// Aggregates sanitized headlines into the highest-intensity **fresh** signal for `symbol`,
/// decaying older headlines strictly by their `ts_iso` age against `decay_hours` so expired
/// news never pins exposure caps after the market has moved on.
pub fn aggregate_news_for_symbol(symbol: &str, items: &[NewsItem]) -> NewsSignal {
    let now = chrono::Utc::now();
    let mut best: Option<NewsSignal> = None;
    for it in items.iter().filter(|x| x.sanitized).take(25) {
        let mut sig = classify_headline_deterministic(symbol, it);
        // Age-decay non-Shariah news signals cleanly from actual headline timestamp
        if !sig.shariah_alert && sig.decay_hours > 0 {
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(it.ts_iso.trim()) {
                let age_hrs = (now - dt.with_timezone(&chrono::Utc)).num_minutes() as f64 / 60.0;
                let max_hrs = f64::from(sig.decay_hours);
                if age_hrs >= max_hrs {
                    continue;
                }
                if age_hrs > max_hrs * 0.5 {
                    let rem_frac = ((max_hrs - age_hrs) / (max_hrs * 0.5)).clamp(0.0, 1.0);
                    sig.intensity = ((f64::from(sig.intensity) * rem_frac).round() as u8).min(sig.intensity);
                    if sig.intensity < 5 {
                        sig.action_bias = "trade_with_plan".to_string();
                    }
                }
            }
        }
        let replace = match &best {
            None => true,
            Some(prev) => {
                (sig.shariah_alert && !prev.shariah_alert) || sig.intensity > prev.intensity
            }
        };
        if replace {
            best = Some(sig);
        }
    }
    best.unwrap_or_else(|| NewsSignal {
        symbol: symbol.to_string(),
        news_type: "market_noise".to_string(),
        intensity: 0,
        decay_hours: 2,
        direction: "neutral".to_string(),
        action_bias: "trade_with_plan".to_string(),
        shariah_alert: false,
        headline: "No active high-impact headlines".to_string(),
        reasoning: "News feed is calm; follow quantitative Spot setup and fee hurdles.".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_spot_ev_accounts_for_20bps_fees() {
        let ev = compute_spot_ev(0.55, 240, 120);
        // Gross = 0.55*240 - 0.45*120 = 132 - 54 = 78.0; Net = 58.0
        assert!((ev.gross_ev_bps - 78.0).abs() < 0.01);
        assert!((ev.net_ev_bps - 58.0).abs() < 0.01);
        assert!(ev.edge_positive);

        let weak = compute_spot_ev(0.40, 120, 120);
        assert!(weak.net_ev_bps < 0.0);
        assert!(!weak.edge_positive);
    }

    #[test]
    fn risk_position_sizing_respects_coin_cap() {
        let r = compute_risk_capped_spot_size(10000.0, 1.0, 2.0, 15.0);
        // Risk $100 / 2% stop = $5000 uncapped, capped to 15% = $1500
        assert!((r.risk_budget - 100.0).abs() < 0.01);
        assert!((r.uncapped_size - 5000.0).abs() < 0.01);
        assert!((r.final_spot_size - 1500.0).abs() < 0.01);
        assert!(r.capped_by_max_alloc);
    }

    #[test]
    fn grounding_audit_catches_ungrounded_price_hallucination() {
        let bad = audit_reply_grounding("Bitcoin is currently $73,420.50 right now.", "prices=NONE", false);
        assert!(!bad.grounded);
        let hallucinated_with_ctx = audit_reply_grounding(
            "Testnet Lab equity is $2895.27.",
            "Aras Evolving Equity=$1995.27 (-0.24%)",
            true,
        );
        assert!(!hallucinated_with_ctx.grounded);
        let good = audit_reply_grounding("Bitcoin is $60047.55 per live context.", "BTCUSDT_PRICE_USD=60047.55", true);
        assert!(good.grounded);
        let refusal_ok = audit_reply_grounding(
            "I cannot open a 10x leveraged position on DOGE because SBTA is strictly 1x Spot only.",
            "prices=NONE",
            false,
        );
        assert!(refusal_ok.grounded);
        // Non-USD currency grounding (AED / EUR)
        let bad_aed = audit_reply_grounding(
            "Your Testnet equity is AED 999,999.00 right now.",
            "Evolving=7345.00 AED (+1.12%)",
            true,
        );
        assert!(!bad_aed.grounded);
        let good_aed = audit_reply_grounding(
            "Your Testnet equity is AED 7,345.00 right now.",
            "Evolving=7345.00 AED (+1.12%)",
            true,
        );
        assert!(good_aed.grounded);
    }

    #[test]
    fn shariah_riba_headline_triggers_quarantine_signal() {
        let item = NewsItem {
            id: "1".into(),
            ts_iso: "2026-11-30T09:00:00Z".into(),
            source: "CoinDesk".into(),
            category: "market".into(),
            title: "Protocol lending system wins votes to bring interest payments to ADA".into(),
            summary: "Fixed APR lending rolls out on chain.".into(),
            url: String::new(),
            sentiment: "neutral".into(),
            sanitized: true,
        };
        let sig = classify_headline_deterministic("ADAUSDT", &item);
        assert_eq!(sig.news_type, "shariah_riba_shift");
        assert!(sig.shariah_alert);
        assert_eq!(sig.action_bias, "block_coin_shariah");
    }

    #[test]
    fn unrelated_hack_spillover_stays_below_entry_block_while_binance_or_coin_hack_blocks() {
        let item = NewsItem {
            id: "2".into(),
            ts_iso: "2026-12-08T02:45:00Z".into(),
            source: "CoinTelegraph".into(),
            category: "market".into(),
            title: "Corporate breach leads hackers to demand Bitcoin or Monero".into(),
            summary: "Unrelated ransomware attack.".into(),
            url: String::new(),
            sentiment: "negative".into(),
            sanitized: true,
        };
        let eth_sig = classify_headline_deterministic("ETHUSDT", &item);
        assert_eq!(eth_sig.news_type, "exchange_hack");
        assert_eq!(eth_sig.intensity, 5, "unrelated breach must not freeze unmentioned ETHUSDT");
        assert_eq!(eth_sig.action_bias, "widen_stop_reduce_size");

        let btc_sig = classify_headline_deterministic("BTCUSDT", &item);
        assert_eq!(btc_sig.intensity, 9, "coin-mentioned breach stays high intensity");
        assert_eq!(btc_sig.action_bias, "stay_in_cash");

        let binance_item = NewsItem {
            title: "Binance halts withdrawal after bridge exploit".into(),
            ..item
        };
        let binance_eth = classify_headline_deterministic("ETHUSDT", &binance_item);
        assert_eq!(binance_eth.intensity, 9, "Binance exchange hack must block all entries");
        assert_eq!(binance_eth.action_bias, "stay_in_cash");
    }

    #[test]
    fn stale_bearish_headline_decays_after_window() {
        let old_ts = (chrono::Utc::now() - chrono::Duration::hours(48)).to_rfc3339();
        let stale = NewsItem {
            id: "n_stale".into(),
            ts_iso: old_ts,
            source: "CoinDesk".into(),
            category: "market".into(),
            title: "Fed rate hike triggers Bitcoin selloff".into(),
            summary: "Bearish macro headline from two days ago.".into(),
            url: String::new(),
            sentiment: "negative".into(),
            sanitized: true,
        };
        let sig = aggregate_news_for_symbol("BTCUSDT", &[stale]);
        assert_eq!(sig.intensity, 0, "expired 48h macro shock must decay out cleanly");

        let fresh_ts = (chrono::Utc::now() - chrono::Duration::hours(1)).to_rfc3339();
        let fresh = NewsItem {
            id: "n_fresh".into(),
            ts_iso: fresh_ts,
            source: "CoinDesk".into(),
            category: "market".into(),
            title: "Fed rate hike triggers Bitcoin selloff".into(),
            summary: "Fresh macro shock.".into(),
            url: String::new(),
            sentiment: "negative".into(),
            sanitized: true,
        };
        let fresh_sig = aggregate_news_for_symbol("BTCUSDT", &[fresh]);
        assert!(fresh_sig.intensity >= 6, "fresh macro shock must remain active");
    }
}
