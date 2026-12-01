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

fn build_http() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .user_agent("SBTADesktop/2.0")
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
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
    let base_url = if use_testnet { TESTNET_BASE } else { MAINNET_BASE };
    let network = if use_testnet {
        "binance_testnet"
    } else {
        "binance_mainnet"
    };
    let http = build_http();
    let ts_ms = fetch_server_time_ms(&http, base_url).await;

    let qs = format!("recvWindow=10000&timestamp={ts_ms}");
    let sig = sign_query(api_secret, &qs)?;
    let url = format!("{base_url}/api/v3/account?{qs}&signature={sig}");

    let resp = http
        .get(&url)
        .header("X-MBX-APIKEY", api_key)
        .send()
        .await
        .map_err(|e| format!("Binance {network} connection error: {e}"))?;

    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Binance {network} rejected credentials (HTTP {code}): {}",
            &body[..body.len().min(200)]
        ));
    }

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

    // Non-executing Spot order permission check (`/api/v3/order/test` — never places a real order!)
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

    let spot_only = account_type.eq_ignore_ascii_case("SPOT");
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

    if batch_ok && !out.is_empty() {
        out.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        return out;
    }

    // Fallback for small lists only (never loop 500x sequentially!)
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
pub struct TestnetOrderReceipt {
    pub ok: bool,
    pub symbol: String,
    pub side: String,
    pub order_id: String,
    pub client_order_id: String,
    pub executed_qty: f64,
    pub cummulative_quote_qty: f64,
    pub avg_fill_price: f64,
    pub status: String,
    pub testnet_only: bool,
}

/// Strictly TESTNET-ONLY Spot order execution (`https://testnet.binance.vision/api/v3/order`).
/// Hardcoded to `TESTNET_BASE`: physically impossible to execute real-money mainnet orders.
pub async fn place_testnet_spot_order(
    api_key: &str,
    api_secret: &str,
    symbol: &str,
    side: &str,
    quote_order_qty: Option<f64>,
    base_qty: Option<f64>,
    client_order_id: &str,
) -> Result<TestnetOrderReceipt, String> {
    let sym = symbol.trim().to_ascii_uppercase();
    let sd = side.trim().to_ascii_uppercase();
    if sd != "BUY" && sd != "SELL" {
        return Err(format!("invalid Spot order side: {sd}"));
    }
    let http = build_http();
    let ts_ms = fetch_server_time_ms(&http, TESTNET_BASE).await;

    let qty_part = if let Some(q) = quote_order_qty.filter(|v| v.is_finite() && *v >= 10.0) {
        format!("quoteOrderQty={q:.2}")
    } else if let Some(b) = base_qty.filter(|v| v.is_finite() && *v > 0.0) {
        let step = fetch_testnet_lot_step(&http, &sym).await.unwrap_or(0.0001);
        let floored = ((b + 1e-12) / step).floor() * step;
        let decs = step_decimals(step);
        format!("quantity={floored:.*}", decs)
    } else {
        return Err("either quote_order_qty (>=10) or base_qty (>0) is required".to_string());
    };

    let cid: String = client_order_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    let qs = format!(
        "newClientOrderId={cid}&{qty_part}&recvWindow=10000&side={sd}&symbol={sym}&timestamp={ts_ms}&type=MARKET"
    );
    let sig = sign_query(api_secret, &qs)?;
    let url = format!("{TESTNET_BASE}/api/v3/order?{qs}&signature={sig}");

    let resp = http
        .post(&url)
        .header("X-MBX-APIKEY", api_key)
        .send()
        .await
        .map_err(|e| format!("Binance Testnet order network error: {e}"))?;

    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Binance Testnet order rejected (HTTP {code}): {}",
            &body[..body.len().min(220)]
        ));
    }

    let v: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Binance Testnet order JSON parse error: {e}"))?;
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
    let avg_px = if exec_qty > 0.0 {
        quote_qty / exec_qty
    } else {
        0.0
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

    Ok(TestnetOrderReceipt {
        ok: status.eq_ignore_ascii_case("FILLED") || exec_qty > 0.0,
        symbol: sym,
        side: sd,
        order_id,
        client_order_id: cid,
        executed_qty: exec_qty,
        cummulative_quote_qty: quote_qty,
        avg_fill_price: avg_px,
        status,
        testnet_only: true,
    })
}

async fn fetch_testnet_lot_step(http: &reqwest::Client, symbol: &str) -> Option<f64> {
    let url = format!("{TESTNET_BASE}/api/v3/exchangeInfo?symbol={symbol}");
    let resp = http.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: serde_json::Value = resp.json().await.ok()?;
    let filters = v
        .get("symbols")?
        .as_array()?
        .first()?
        .get("filters")?
        .as_array()?;
    for f in filters {
        if f.get("filterType").and_then(serde_json::Value::as_str) == Some("LOT_SIZE") {
            let step = f
                .get("stepSize")
                .and_then(serde_json::Value::as_str)
                .and_then(|s| s.parse::<f64>().ok())?;
            if step.is_finite() && step > 0.0 {
                return Some(step);
            }
        }
    }
    None
}

fn step_decimals(step: f64) -> usize {
    if step >= 1.0 {
        0
    } else {
        (-step.log10()).round().clamp(0.0, 8.0) as usize
    }
}
