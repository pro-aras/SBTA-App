//! Pure-Rust Binance Spot & Testnet Client (HMAC-SHA256 signed, zero secret leakage).
//!
//! - Supports `https://testnet.binance.vision` (Testnet) and `https://api.binance.com` (Live Spot)
//! - Synchronizes server time via `/api/v3/time`
//! - Verifies Spot-only trading permissions (`/api/v3/account` & `/api/v3/order/test`)
//! - Fetches REAL historical Spot OHLCV candles (`/api/v3/klines`) for out-of-sample
//!   Algorithm Evolution across `15m`, `1h`, `4h`, `1d` horizons
//! - Raw API keys are strictly transient in Rust memory and NEVER passed into the AI prompt.

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

pub const TESTNET_BASE: &str = "https://testnet.binance.vision";
pub const MAINNET_BASE: &str = "https://api.binance.com";
pub const MAINNET_MIRRORS: &[&str] = &[
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
];
/// Official Binance `/sapi/*` hosts (`api.binance.com` and `api-gcp.binance.com` serve Wallet SAPI;
/// `api1` kept only as last-resort fallback).
pub const MAINNET_SAPI_MIRRORS: &[&str] = &[
    "https://api.binance.com",
    "https://api-gcp.binance.com",
    "https://api1.binance.com",
];

fn loopback_override(var: &str) -> Option<String> {
    let raw = std::env::var(var).ok()?;
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://127.0.0.1:") || trimmed.starts_with("http://localhost:") {
        Some(trimmed.to_string())
    } else {
        None
    }
}

pub fn resolve_testnet_base() -> String {
    loopback_override("SBTA_BINANCE_TESTNET_BASE").unwrap_or_else(|| TESTNET_BASE.to_string())
}

pub fn resolve_mainnet_mirrors() -> Vec<String> {
    if let Some(ov) = loopback_override("SBTA_BINANCE_MAINNET_BASE") {
        return vec![ov];
    }
    MAINNET_MIRRORS.iter().map(|s| (*s).to_string()).collect()
}

pub fn resolve_mainnet_sapi_mirrors() -> Vec<String> {
    if let Some(ov) = loopback_override("SBTA_BINANCE_MAINNET_BASE") {
        return vec![ov];
    }
    MAINNET_SAPI_MIRRORS.iter().map(|s| (*s).to_string()).collect()
}

/// Returns true only when the user explicitly opts into OS/env proxy routing.
/// Default is direct connections (`.no_proxy()`) so stale desktop HTTP_PROXY env
/// variables never break Binance API key verification, price feeds, or updates.
pub fn use_env_proxy_opt_in() -> bool {
    std::env::var("SBTA_USE_ENV_PROXY")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinanceBalanceRow {
    pub asset: String,
    pub free: String,
    pub locked: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinanceAccountSnapshot {
    pub ok: bool,
    pub network: String,
    pub base_url: String,
    pub can_trade: bool,
    pub account_type: String,
    pub is_spot_account: bool,
    pub spot_only: bool,
    pub withdrawals_disabled: bool,
    pub test_order_verified: bool,
    pub server_time_ms: i64,
    pub balances: Vec<BinanceBalanceRow>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveTickerRow {
    pub symbol: String,
    pub price: f64,
    pub change_24h_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandlePoint {
    pub ts_ms: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotFillRow {
    pub trade_id: i64,
    pub symbol: String,
    pub is_buyer: bool,
    pub price: f64,
    pub qty: f64,
    pub quote_qty: f64,
    pub commission: f64,
    pub commission_asset: String,
    pub time_ms: i64,
}

static BINANCE_HTTP: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();

fn build_http() -> reqwest::Client {
    BINANCE_HTTP
        .get_or_init(|| {
            let mut b = reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .pool_max_idle_per_host(6)
                .pool_idle_timeout(Duration::from_secs(30))
                .user_agent("SBTADesktop/3.2");
            if !use_env_proxy_opt_in() {
                b = b.no_proxy();
            }
            b.build().unwrap_or_else(|_| reqwest::Client::new())
        })
        .clone()
}

fn sign_query(secret: &str, qs: &str) -> Result<String, String> {
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .map_err(|_| "HMAC key initialization failed".to_string())?;
    mac.update(qs.as_bytes());
    Ok(hex::encode(mac.finalize().into_bytes()))
}

async fn fetch_server_time_ms(http: &reqwest::Client, base_url: &str) -> i64 {
    let url = format!("{base_url}/api/v3/time");
    if let Ok(resp) = http.get(&url).send().await {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if let Some(ms) = val.get("serverTime").and_then(serde_json::Value::as_i64) {
                    return ms;
                }
            }
        }
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Verifies live Binance Spot or Testnet credentials (HMAC-SHA256) and reads non-zero Spot balances
/// plus a non-executing `/api/v3/order/test` permission probe.
pub async fn verify_binance_account(
    api_key: &str,
    api_secret: &str,
    use_testnet: bool,
) -> Result<BinanceAccountSnapshot, String> {
    let network = if use_testnet {
        "binance_testnet"
    } else {
        "binance_mainnet"
    };
    let bases: Vec<String> = if use_testnet {
        vec![resolve_testnet_base()]
    } else {
        resolve_mainnet_mirrors()
    };
    let http = build_http();

    let mut chosen_base = bases[0].clone();
    let mut ts_ms = 0_i64;
    let mut ok_resp: Option<reqwest::Response> = None;
    let mut last_err = String::new();

    for candidate_base in &bases {
        let mut retried_clock = false;
        loop {
            let server_ts = fetch_server_time_ms(&http, candidate_base).await;
            let qs = format!("recvWindow=20000&timestamp={server_ts}");
            let sig = sign_query(api_secret, &qs)?;
            let url = format!("{candidate_base}/api/v3/account?{qs}&signature={sig}");

            match http.get(&url).header("X-MBX-APIKEY", api_key).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        chosen_base = candidate_base.clone();
                        ts_ms = server_ts;
                        ok_resp = Some(resp);
                        break;
                    }
                    let code_u16 = status.as_u16();
                    let body = resp.text().await.unwrap_or_default();
                    let body_preview: String = body.chars().take(200).collect();
                    if !retried_clock && body_preview.contains("-1021") {
                        retried_clock = true;
                        continue;
                    }
                    last_err = format!(
                        "Binance {network} rejected credentials (HTTP {status}): {body_preview}"
                    );
                    // Retry next official mirror only on edge/server/geo errors (451, 5xx, 429)
                    if !use_testnet && (code_u16 == 451 || code_u16 == 429 || code_u16 >= 500) {
                        break;
                    }
                    return Err(last_err);
                }
                Err(e) => {
                    last_err = format!("Binance {network} connection error: {e}");
                    break;
                }
            }
        }
        if ok_resp.is_some() {
            break;
        }
    }

    let resp = match ok_resp {
        Some(r) => r,
        None => {
            return Err(if last_err.is_empty() {
                format!("Binance {network} connection error: no reachable endpoint")
            } else {
                last_err
            });
        }
    };
    let base_url = chosen_base.as_str();

    let acc: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Binance {network} account JSON error: {e}"))?;

    let can_trade = acc
        .get("canTrade")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let can_withdraw = acc
        .get("canWithdraw")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let account_type = acc
        .get("accountType")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("SPOT")
        .to_string();
    let has_non_spot_permission = acc
        .get("permissions")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter().any(|v| {
                let p = v.as_str().unwrap_or("").to_ascii_uppercase();
                p.contains("MARGIN")
                    || p.contains("FUTURES")
                    || p.contains("LEVERAGED")
                    || p.contains("OPTIONS")
            })
        })
        .unwrap_or(false);

    let mut balances: Vec<BinanceBalanceRow> = Vec::new();
    if let Some(arr) = acc.get("balances").and_then(serde_json::Value::as_array) {
        for b in arr {
            let asset = b.get("asset").and_then(serde_json::Value::as_str).unwrap_or("");
            let free = b.get("free").and_then(serde_json::Value::as_str).unwrap_or("0");
            let locked = b.get("locked").and_then(serde_json::Value::as_str).unwrap_or("0");
            let free_f = free.parse::<f64>().unwrap_or(0.0);
            let locked_f = locked.parse::<f64>().unwrap_or(0.0);
            // Filter strictly ASCII ticker symbols with positive balance
            if (free_f > 0.0 || locked_f > 0.0)
                && !asset.is_empty()
                && asset.is_ascii()
                && asset.chars().all(|c| c.is_ascii_alphanumeric())
            {
                balances.push(BinanceBalanceRow {
                    asset: asset.to_string(),
                    free: free.to_string(),
                    locked: locked.to_string(),
                });
            }
        }
    }
    balances.sort_by(|a, b| a.asset.cmp(&b.asset));

    // Non-executing Spot order permission check (`/api/v3/order/test` - never places a real order!)
    let mut test_order_verified = false;
    if can_trade {
        let ts2 = fetch_server_time_ms(&http, base_url).await;
        let order_qs = format!(
            "quantity=0.001000&recvWindow=10000&side=BUY&symbol=BTCUSDT&timestamp={ts2}&type=MARKET"
        );
        if let Ok(osig) = sign_query(api_secret, &order_qs) {
            let order_url = format!("{base_url}/api/v3/order/test?{order_qs}&signature={osig}");
            if let Ok(or) = http
                .post(&order_url)
                .header("X-MBX-APIKEY", api_key)
                .send()
                .await
            {
                test_order_verified = or.status().is_success();
            }
        }
    }

    let is_spot_account = account_type.eq_ignore_ascii_case("SPOT");
    let spot_only = is_spot_account && !has_non_spot_permission;
    // NOTE: On Official Binance `/api/v3/account`, `canWithdraw` is the global account-level
    // non-frozen status (true on 100% of normal accounts regardless of API key settings).
    // Authoritative per-key withdrawal status on Mainnet comes from `/sapi/v1/account/apiRestrictions`.
    let withdrawals_disabled = !can_withdraw || use_testnet;

    let note = format!(
        "Live {network} verified: accountType={account_type}, canTrade={can_trade}, withdrawalsDisabled={withdrawals_disabled}, orderTest={test_order_verified}, assets={}.",
        balances.len()
    );

    Ok(BinanceAccountSnapshot {
        ok: true,
        network: network.to_string(),
        base_url: base_url.to_string(),
        can_trade,
        account_type,
        is_spot_account,
        spot_only,
        withdrawals_disabled,
        test_order_verified,
        server_time_ms: ts_ms,
        balances,
        note,
    })
}

/// Fetches real Spot OHLCV closing prices scaled to integer micro-units (`price * 100`)
/// for walk-forward out-of-sample Algorithm Evolution across `15m`, `1h`, `4h`, `1d`.
pub async fn fetch_spot_klines_scaled(
    symbol: &str,
    interval: &str,
    limit: usize,
    use_testnet: bool,
) -> Option<Vec<i64>> {
    let base_url = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let http = build_http();
    let url = format!(
        "{base_url}/api/v3/klines?symbol={}&interval={}&limit={}",
        symbol.to_ascii_uppercase(),
        interval,
        limit.clamp(48, 200)
    );
    let resp = http.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let arr = resp.json::<Vec<serde_json::Value>>().await.ok()?;
    let mut closes = Vec::with_capacity(arr.len());
    for row in arr {
        let close_str = row.get(4).and_then(serde_json::Value::as_str)?;
        let close_f = close_str.parse::<f64>().ok()?;
        if close_f.is_finite() && close_f > 0.0 {
            closes.push((close_f * 10_000.0).round() as i64);
        }
    }
    if closes.len() >= 60 {
        Some(closes)
    } else {
        None
    }
}

/// Fetches live 24h Spot tickers in a SINGLE batch HTTP request (`~0.3s` even for 500+ Testnet assets).
pub async fn fetch_live_tickers(symbols: &[&str], use_testnet: bool) -> Vec<LiveTickerRow> {
    if symbols.is_empty() {
        return Vec::new();
    }
    let want: std::collections::HashSet<String> = symbols
        .iter()
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
        .collect();
    if want.is_empty() {
        return Vec::new();
    }
    let primary = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let http = build_http();

    let url = if want.len() <= 20 {
        let mut sorted: Vec<&str> = want.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        let json_arr = serde_json::to_string(&sorted).unwrap_or_else(|_| "[]".to_string());
        format!(
            "{primary}/api/v3/ticker/24hr?symbols={}",
            urlencoding::encode(&json_arr)
        )
    } else {
        format!("{primary}/api/v3/ticker/24hr")
    };

    let mut out = Vec::new();
    let batch_ok = match http.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await {
                for v in arr {
                    let sym = v
                        .get("symbol")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_ascii_uppercase();
                    if !want.contains(&sym) {
                        continue;
                    }
                    let price = v
                        .get("lastPrice")
                        .and_then(serde_json::Value::as_str)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0);
                    let pct = v
                        .get("priceChangePercent")
                        .and_then(serde_json::Value::as_str)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0);
                    if price > 0.0 {
                        out.push(LiveTickerRow {
                            symbol: sym,
                            price,
                            change_24h_pct: pct,
                        });
                    }
                }
                true
            } else {
                false
            }
        }
        _ => false,
    };

    if batch_ok && out.len() >= want.len() {
        out.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        return out;
    }

    // Full-universe lightweight `/api/v3/ticker/price` fallback for any symbols omitted by
    // `/api/v3/ticker/24hr` (prevents Testnet 24hr timeouts from dropping held positions!).
    let mut seen: std::collections::HashSet<String> =
        out.iter().map(|r| r.symbol.clone()).collect();
    let price_venues: &[&str] = if use_testnet {
        &[TESTNET_BASE, MAINNET_BASE]
    } else {
        &[MAINNET_BASE]
    };
    for &venue in price_venues {
        if seen.len() >= want.len() {
            break;
        }
        let price_url = format!("{venue}/api/v3/ticker/price");
        if let Ok(resp) = http.get(&price_url).send().await {
            if resp.status().is_success() {
                if let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await {
                    for v in arr {
                        let sym = v
                            .get("symbol")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("")
                            .to_ascii_uppercase();
                        if !want.contains(&sym) || seen.contains(&sym) {
                            continue;
                        }
                        let price = v
                            .get("price")
                            .and_then(serde_json::Value::as_str)
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        if price > 0.0 && price.is_finite() {
                            seen.insert(sym.clone());
                            out.push(LiveTickerRow {
                                symbol: sym,
                                price,
                                change_24h_pct: 0.0,
                            });
                        }
                    }
                }
            }
        }
    }

    // Small-list per-symbol fallback only if batch endpoints both returned nothing
    if out.is_empty() {
        for sym in symbols.iter().take(12) {
            let one_url = format!("{primary}/api/v3/ticker/24hr?symbol={}", sym.to_ascii_uppercase());
            if let Ok(resp) = http.get(&one_url).send().await {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<serde_json::Value>().await {
                        let price = v
                            .get("lastPrice")
                            .and_then(serde_json::Value::as_str)
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        let pct = v
                            .get("priceChangePercent")
                            .and_then(serde_json::Value::as_str)
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        if price > 0.0 {
                            out.push(LiveTickerRow {
                                symbol: (*sym).to_ascii_uppercase(),
                                price,
                                change_24h_pct: pct,
                            });
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    out
}

/// Fetches live OHLCV candles from Binance public Spot API for Coin Detail interactive charts.
pub async fn fetch_spot_candles_ohlcv(
    symbol: &str,
    range: &str,
    use_testnet: bool,
) -> Vec<CandlePoint> {
    let (interval, limit) = match range.trim().to_ascii_uppercase().as_str() {
        "1D" => ("15m", 96),
        "1W" => ("1h", 168),
        "1M" => ("4h", 180),
        "3M" => ("1d", 90),
        "1Y" => ("1w", 52),
        _ => ("1h", 96),
    };
    let primary = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let fallback = MAINNET_BASE;
    let http = build_http();
    for base_url in [primary, fallback] {
        let url = format!(
            "{base_url}/api/v3/klines?symbol={}&interval={interval}&limit={limit}",
            symbol.to_ascii_uppercase()
        );
        if let Ok(resp) = http.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await {
                    let mut pts = Vec::with_capacity(arr.len());
                    for row in arr {
                        let ts_ms = row.get(0).and_then(serde_json::Value::as_i64).unwrap_or(0);
                        let parse_f = |i: usize| -> f64 {
                            row.get(i)
                                .and_then(serde_json::Value::as_str)
                                .and_then(|s| s.parse::<f64>().ok())
                                .unwrap_or(0.0)
                        };
                        let close = parse_f(4);
                        if ts_ms > 0 && close > 0.0 {
                            pts.push(CandlePoint {
                                ts_ms,
                                open: parse_f(1),
                                high: parse_f(2),
                                low: parse_f(3),
                                close,
                                volume: parse_f(5),
                            });
                        }
                    }
                    if !pts.is_empty() {
                        return pts;
                    }
                }
            }
        }
        if base_url == fallback {
            break;
        }
    }
    Vec::new()
}

/// Fetches Spot fills strictly newer than `after_trade_id` (`id > after_trade_id` cursor guard).
pub async fn fetch_spot_my_trades(
    api_key: &str,
    api_secret: &str,
    symbol: &str,
    after_trade_id: i64,
    use_testnet: bool,
) -> Result<Vec<SpotFillRow>, String> {
    let base_url = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let http = build_http();
    let ts_ms = fetch_server_time_ms(&http, base_url).await;
    let sym = symbol.to_ascii_uppercase();
    let qs = if after_trade_id > 0 {
        format!(
            "fromId={}&limit=50&recvWindow=10000&symbol={sym}&timestamp={ts_ms}",
            after_trade_id
        )
    } else {
        format!("limit=50&recvWindow=10000&symbol={sym}&timestamp={ts_ms}")
    };
    let sig = sign_query(api_secret, &qs)?;
    let url = format!("{base_url}/api/v3/myTrades?{qs}&signature={sig}");
    let resp = http
        .get(&url)
        .header("X-MBX-APIKEY", api_key)
        .send()
        .await
        .map_err(|e| format!("Binance myTrades error: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Binance myTrades HTTP {}", resp.status()));
    }
    let arr = resp
        .json::<Vec<serde_json::Value>>()
        .await
        .map_err(|e| format!("Binance myTrades JSON error: {e}"))?;
    let mut out = Vec::new();
    for item in arr {
        let trade_id = item.get("id").and_then(serde_json::Value::as_i64).unwrap_or(0);
        // Critical cursor inclusivity guard: Binance fromId is >=, never re-fold last fill!
        if trade_id <= after_trade_id {
            continue;
        }
        let pf = |k: &str| -> f64 {
            item.get(k)
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0)
        };
        out.push(SpotFillRow {
            trade_id,
            symbol: sym.clone(),
            is_buyer: item.get("isBuyer").and_then(serde_json::Value::as_bool).unwrap_or(true),
            price: pf("price"),
            qty: pf("qty"),
            quote_qty: pf("quoteQty"),
            commission: pf("commission"),
            commission_asset: item
                .get("commissionAsset")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("USDT")
                .to_string(),
            time_ms: item.get("time").and_then(serde_json::Value::as_i64).unwrap_or(0),
        });
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotOrderReceipt {
    pub ok: bool,
    pub symbol: String,
    pub side: String,
    pub order_id: String,
    pub client_order_id: String,
    pub executed_qty: f64,
    pub net_base_qty: f64,
    pub cummulative_quote_qty: f64,
    pub net_quote_qty: f64,
    pub fee_quote_usd: f64,
    pub avg_fill_price: f64,
    pub status: String,
    pub network: String,
}

#[derive(Debug, Clone)]
pub struct SpotSymbolFilters {
    pub trading_enabled: bool,
    pub step_size: f64,
    pub min_qty: f64,
    pub max_qty: f64,
    pub min_notional: f64,
}

fn parse_order_receipt(
    v: &serde_json::Value,
    sym: &str,
    sd: &str,
    cid: &str,
    network: &str,
) -> SpotOrderReceipt {
    let exec_qty = v
        .get("executedQty")
        .and_then(serde_json::Value::as_str)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let quote_qty = v
        .get("cummulativeQuoteQty")
        .and_then(serde_json::Value::as_str)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let avg_px = if exec_qty > 0.0 && quote_qty > 0.0 {
        quote_qty / exec_qty
    } else {
        v.get("price")
            .and_then(serde_json::Value::as_str)
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    let order_id = v
        .get("orderId")
        .map(|x| x.to_string())
        .unwrap_or_else(|| "0".to_string());
    let status = v
        .get("status")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("UNKNOWN")
        .to_string();

    let base_asset = sym
        .strip_suffix("USDT")
        .or_else(|| sym.strip_suffix("FDUSD"))
        .or_else(|| sym.strip_suffix("USDC"))
        .or_else(|| sym.strip_suffix("BUSD"))
        .unwrap_or(sym);

    let mut base_fee = 0.0_f64;
    let mut quote_fee = 0.0_f64;
    let mut other_fee_seen = false;
    if let Some(fills) = v.get("fills").and_then(serde_json::Value::as_array) {
        for f in fills {
            let comm = f
                .get("commission")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            if comm <= 0.0 || !comm.is_finite() {
                continue;
            }
            let asset = f
                .get("commissionAsset")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_uppercase();
            if asset == base_asset {
                base_fee += comm;
            } else if matches!(asset.as_str(), "USDT" | "USDC" | "FDUSD" | "BUSD" | "USD") {
                quote_fee += comm;
            } else {
                other_fee_seen = true;
            }
        }
    }

    let fee_quote_usd = if quote_fee > 0.0 || base_fee > 0.0 {
        quote_fee + (base_fee * avg_px)
    } else if other_fee_seen {
        quote_qty * 0.00075
    } else {
        0.0
    };

    let (net_base_qty, net_quote_qty) = if sd == "BUY" {
        ((exec_qty - base_fee).max(0.0), quote_qty + quote_fee)
    } else {
        (exec_qty, (quote_qty - quote_fee).max(0.0))
    };

    SpotOrderReceipt {
        ok: status.eq_ignore_ascii_case("FILLED") || exec_qty > 0.0,
        symbol: sym.to_string(),
        side: sd.to_string(),
        order_id,
        client_order_id: cid.to_string(),
        executed_qty: exec_qty,
        net_base_qty,
        cummulative_quote_qty: quote_qty,
        net_quote_qty,
        fee_quote_usd,
        avg_fill_price: avg_px,
        status,
        network: network.to_string(),
    }
}

async fn query_spot_order_by_client_id(
    http: &reqwest::Client,
    base_url: &str,
    network: &str,
    api_key: &str,
    api_secret: &str,
    symbol: &str,
    side: &str,
    cid: &str,
) -> Option<SpotOrderReceipt> {
    let ts_ms = fetch_server_time_ms(http, base_url).await;
    let qs = format!(
        "origClientOrderId={cid}&recvWindow=10000&symbol={symbol}&timestamp={ts_ms}"
    );
    let sig = sign_query(api_secret, &qs).ok()?;
    let url = format!("{base_url}/api/v3/order?{qs}&signature={sig}");
    let resp = http
        .get(&url)
        .header("X-MBX-APIKEY", api_key)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: serde_json::Value = resp.json().await.ok()?;
    let rec = parse_order_receipt(&v, symbol, side, cid, network);
    if rec.ok {
        Some(rec)
    } else {
        None
    }
}

/// Executes a 1x Halal Spot MARKET order directly on the user's connected Binance account
/// Generates a collision-free Binance Spot clientOrderId (`sbta_<unix_ms>_<8hex>`, <= 30 chars).
pub fn generate_client_order_id() -> String {
    let ts_ms = chrono::Utc::now().timestamp_millis().max(0);
    let rand_u32: u32 = rand::random();
    format!("sbta_{ts_ms}_{rand_u32:08x}")
}

/// (`TESTNET_BASE` when `use_testnet == true`, `MAINNET_BASE` when `use_testnet == false`).
/// Enforces active-venue `TRADING` status, `LOT_SIZE`, `NOTIONAL`, exact fill fee parsing,
/// and ambiguous-timeout `origClientOrderId` recovery (never blindly re-POSTs).
pub async fn place_spot_order(
    api_key: &str,
    api_secret: &str,
    symbol: &str,
    side: &str,
    quote_order_qty: Option<f64>,
    base_qty: Option<f64>,
    client_order_id: &str,
    use_testnet: bool,
) -> Result<SpotOrderReceipt, String> {
    let sym = symbol.trim().to_ascii_uppercase();
    let sd = side.trim().to_ascii_uppercase();
    if sd != "BUY" && sd != "SELL" {
        return Err(format!("invalid Spot order side: {sd}"));
    }
    let base_url = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let network = if use_testnet {
        "binance_testnet"
    } else {
        "binance_mainnet"
    };
    let http = build_http();
    let filters = fetch_spot_symbol_filters(&http, base_url, &sym).await;
    if let Some(ref flt) = filters {
        if !flt.trading_enabled {
            return Err(format!("SYMBOL_NOT_TRADING: {sym} is halted or delisted on {network}"));
        }
    }

    let min_notional = filters
        .as_ref()
        .map(|f| f.min_notional)
        .unwrap_or(10.0)
        .max(5.0);

    let qty_part = if let Some(q) = quote_order_qty.filter(|v| v.is_finite() && *v > 0.0) {
        if q < min_notional {
            return Err(format!(
                "BELOW_MIN_NOTIONAL: {sym} order ${q:.2} is below exchange minimum ${min_notional:.2}"
            ));
        }
        format!("quoteOrderQty={q:.2}")
    } else if let Some(b) = base_qty.filter(|v| v.is_finite() && *v > 0.0) {
        let step = filters.as_ref().map(|f| f.step_size).unwrap_or(0.0001);
        let min_q = filters.as_ref().map(|f| f.min_qty).unwrap_or(0.0);
        let max_q = filters.as_ref().map(|f| f.max_qty).unwrap_or(0.0);
        let capped = if max_q > 0.0 { b.min(max_q) } else { b };
        let floored = ((capped + 1e-12) / step).floor() * step;
        if floored <= 0.0 || (min_q > 0.0 && floored < min_q) {
            return Err(format!(
                "BELOW_MIN_QTY: {sym} quantity {floored:.8} is below exchange LOT_SIZE minQty {min_q:.8}"
            ));
        }
        let decs = step_decimals(step);
        format!("quantity={floored:.*}", decs)
    } else {
        return Err("either quote_order_qty or base_qty (>0) is required".to_string());
    };

    let ts_ms = fetch_server_time_ms(&http, base_url).await;
    let cid_raw: String = client_order_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(30)
        .collect();
    let cid = if cid_raw.is_empty() {
        generate_client_order_id()
    } else {
        cid_raw
    };
    let qs = format!(
        "newClientOrderId={cid}&{qty_part}&recvWindow=10000&side={sd}&symbol={sym}&timestamp={ts_ms}&type=MARKET"
    );
    let sig = sign_query(api_secret, &qs)?;
    let url = format!("{base_url}/api/v3/order?{qs}&signature={sig}");

    let resp = match http
        .post(&url)
        .header("X-MBX-APIKEY", api_key)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            if let Some(recovered) =
                query_spot_order_by_client_id(&http, base_url, network, api_key, api_secret, &sym, &sd, &cid)
                    .await
            {
                return Ok(recovered);
            }
            return Err(format!("Binance {network} order network error (unconfirmed): {e}"));
        }
    };

    if resp.status().is_server_error() {
        let code = resp.status();
        if let Some(recovered) =
            query_spot_order_by_client_id(&http, base_url, network, api_key, api_secret, &sym, &sd, &cid)
                .await
        {
            return Ok(recovered);
        }
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Binance {network} server error (HTTP {code}, not re-sent): {}",
            &body[..body.len().min(200)]
        ));
    }

    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Binance {network} order rejected (HTTP {code}): {}",
            &body[..body.len().min(220)]
        ));
    }

    let v: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Binance {network} order JSON parse error: {e}"))?;
    Ok(parse_order_receipt(&v, &sym, &sd, &cid, network))
}

/// Fetches real 1h OHLCV candles (up to 1000 bars = ~41 days in a single Binance HTTP request)
/// for multi-regime purged walk-forward strategy evolution and live feature generation.
pub async fn fetch_spot_klines_1h(symbol: &str, limit: usize, use_testnet: bool) -> Vec<CandlePoint> {
    let http = build_http();
    let lim = limit.clamp(60, 1000);
    let sym = symbol.to_ascii_uppercase();
    let venues: &[&str] = if use_testnet {
        &[TESTNET_BASE, MAINNET_BASE]
    } else {
        &[MAINNET_BASE]
    };
    let mut best: Vec<CandlePoint> = Vec::new();
    for &base_url in venues {
        let url = format!("{base_url}/api/v3/klines?symbol={sym}&interval=1h&limit={lim}");
        if let Ok(resp) = http.get(&url).send().await {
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
                    if pts.len() >= lim.min(520) {
                        return pts;
                    }
                    if pts.len() > best.len() {
                        best = pts;
                    }
                }
            }
        }
    }
    best
}

/// Fetches real Binance Spot OHLCV candles for any native interval (`1s`, `1m`, `5m`, `15m`,
/// `1h`, `4h`, `1d`, `1w`), optionally clamped strictly to `ts_ms <= end_time_ms` for zero-leak
/// multi-scale training strictly inside the chronological training window.
pub async fn fetch_spot_klines_interval_before(
    symbol: &str,
    interval: &str,
    limit: usize,
    end_time_ms: Option<i64>,
    use_testnet: bool,
) -> Vec<CandlePoint> {
    let http = build_http();
    let lim = limit.clamp(1, 1000);
    let sym = symbol.to_ascii_uppercase();
    let venues: &[&str] = if use_testnet && end_time_ms.is_none() {
        &[TESTNET_BASE, MAINNET_BASE]
    } else {
        &[MAINNET_BASE]
    };
    let mut best: Vec<CandlePoint> = Vec::new();
    for &base_url in venues {
        let url = match end_time_ms {
            Some(et) => format!(
                "{base_url}/api/v3/klines?symbol={sym}&interval={interval}&limit={lim}&endTime={et}"
            ),
            None => format!("{base_url}/api/v3/klines?symbol={sym}&interval={interval}&limit={lim}"),
        };
        if let Ok(resp) = http.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await {
                    let mut pts = Vec::with_capacity(arr.len());
                    for row in arr {
                        let ts_ms = row.get(0).and_then(serde_json::Value::as_i64).unwrap_or(0);
                        if let Some(et) = end_time_ms {
                            if ts_ms > et {
                                continue;
                            }
                        }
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
                    if pts.len() >= (lim * 3) / 4 {
                        return pts;
                    }
                    if pts.len() > best.len() {
                        best = pts;
                    }
                }
            }
        }
    }
    best
}

/// Paginates backwards over Binance public Spot `/api/v3/klines` to collect `total_bars`
/// chronological 1h OHLCV candles (e.g., 2,000-2,400 bars = ~3 months across multiple regimes).
pub async fn fetch_spot_klines_1h_paginated(symbol: &str, total_bars: usize) -> Vec<CandlePoint> {
    let target = total_bars.clamp(120, 4000);
    if target <= 1000 {
        return fetch_spot_klines_1h(symbol, target, false).await;
    }
    let http = build_http();
    let sym = symbol.to_ascii_uppercase();
    let mut chunks: Vec<Vec<CandlePoint>> = Vec::new();
    let mut collected = 0usize;
    let mut end_time: Option<i64> = None;

    for _ in 0..5 {
        if collected >= target {
            break;
        }
        let lim = (target - collected).min(1000);
        let url = match end_time {
            Some(et) => format!(
                "{MAINNET_BASE}/api/v3/klines?symbol={sym}&interval=1h&limit={lim}&endTime={et}"
            ),
            None => format!("{MAINNET_BASE}/api/v3/klines?symbol={sym}&interval=1h&limit={lim}"),
        };
        let Ok(resp) = http.get(&url).send().await else {
            break;
        };
        if !resp.status().is_success() {
            break;
        }
        let Ok(arr) = resp.json::<Vec<serde_json::Value>>().await else {
            break;
        };
        if arr.is_empty() {
            break;
        }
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
        if pts.is_empty() {
            break;
        }
        let earliest_ts = pts[0].ts_ms;
        collected += pts.len();
        chunks.push(pts);
        end_time = Some(earliest_ts.saturating_sub(1));
    }

    chunks.reverse();
    let mut out = Vec::with_capacity(collected);
    let mut last_ts = 0_i64;
    for chunk in chunks {
        for p in chunk {
            if p.ts_ms > last_ts {
                last_ts = p.ts_ms;
                out.push(p);
            }
        }
    }
    out
}

async fn fetch_spot_symbol_filters(
    http: &reqwest::Client,
    base_url: &str,
    symbol: &str,
) -> Option<SpotSymbolFilters> {
    let url = format!("{base_url}/api/v3/exchangeInfo?symbol={symbol}");
    let resp = http.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: serde_json::Value = resp.json().await.ok()?;
    let info = v.get("symbols")?.as_array()?.first()?;
    let status = info
        .get("status")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("TRADING");
    let trading_enabled = status.eq_ignore_ascii_case("TRADING");
    let filters = info.get("filters")?.as_array()?;
    let mut step_size = 0.0001_f64;
    let mut min_qty = 0.0_f64;
    let mut max_qty = 0.0_f64;
    let mut min_notional = 10.0_f64;
    for f in filters {
        let ftype = f
            .get("filterType")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if ftype == "LOT_SIZE" {
            if let Some(s) = f
                .get("stepSize")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x > 0.0)
            {
                step_size = s;
            }
            if let Some(m) = f
                .get("minQty")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x >= 0.0)
            {
                min_qty = m;
            }
            if let Some(mx) = f
                .get("maxQty")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x > 0.0)
            {
                max_qty = mx;
            }
        } else if ftype == "NOTIONAL" || ftype == "MIN_NOTIONAL" {
            if let Some(mn) = f
                .get("minNotional")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x > 0.0)
            {
                min_notional = mn;
            }
        }
    }
    Some(SpotSymbolFilters {
        trading_enabled,
        step_size,
        min_qty,
        max_qty,
        min_notional,
    })
}

fn step_decimals(step: f64) -> usize {
    if step >= 1.0 {
        0
    } else {
        (-step.log10()).round().clamp(0.0, 8.0) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_binance_http_client_reuses_singleton_pool() {
        let _c1 = build_http();
        let p1 = BINANCE_HTTP.get().expect("client initialized") as *const reqwest::Client;
        let _c2 = build_http();
        let p2 = BINANCE_HTTP.get().expect("client reused") as *const reqwest::Client;
        assert_eq!(p1, p2, "build_http must reuse a single pooled reqwest::Client");
    }
}
