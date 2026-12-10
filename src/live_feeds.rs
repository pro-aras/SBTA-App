//! Real Live Internet Data Fetchers for SBTA v3 (Zero Fake `example.org` Data).
//!
//! - Live News Radar: CoinDesk RSS, CoinTelegraph RSS, Decrypt RSS, and Binance CMS Announcements
//! - Live Shariah Screening: SC Malaysia SAC (`sc.com.my/digital-assets`) and
//!   SharifBot AAOIFI SS17 (`sharifbot.com/pages/halal-coins`) with strict canary guards
//! - Live FX Conversion Rates: `open.er-api.com/v6/latest/USD` (cached 60 min)

use crate::brain::{detect_prompt_injection, BlockedInjection, NewsItem};
use crate::shariah::SeedAuditRow;
use chrono::{DateTime, TimeZone, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

pub const SC_MALAYSIA_URL: &str = "https://www.sc.com.my/digital-assets";
pub const SHARIFBOT_URL: &str = "https://sharifbot.com/pages/halal-coins";
pub const FX_RATES_URL: &str = "https://open.er-api.com/v6/latest/USD";

const RSS_FEEDS: &[(&str, &str, &str)] = &[
    (
        "CoinDesk",
        "market",
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
    ),
    ("CoinTelegraph", "market", "https://cointelegraph.com/rss"),
    ("Decrypt", "market", "https://decrypt.co/feed"),
];

const BINANCE_CMS_URLS: &[(&str, &str)] = &[
    (
        "Binance Listings",
        "https://www.binance.com/bapi/composite/v1/public/cms/article/catalog/list/query?catalogId=48&pageNo=1&pageSize=10",
    ),
    (
        "Binance Delistings",
        "https://www.binance.com/bapi/composite/v1/public/cms/article/catalog/list/query?catalogId=161&pageNo=1&pageSize=8",
    ),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveShariahFetchReport {
    pub sc_malaysia_ok: bool,
    pub sc_malaysia_count: usize,
    pub sharifbot_ok: bool,
    pub sharifbot_count: usize,
    pub fetched_at_iso: String,
    pub rows: Vec<SeedAuditRow>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FxRatesSnapshot {
    pub base: String,
    pub fetched_at_iso: String,
    pub live: bool,
    pub rates: BTreeMap<String, f64>,
}

static FEEDS_HTTP: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();

fn build_http() -> reqwest::Client {
    FEEDS_HTTP
        .get_or_init(|| {
            let mut b = reqwest::Client::builder()
                .timeout(Duration::from_secs(12))
                .pool_max_idle_per_host(4)
                .pool_idle_timeout(Duration::from_secs(30))
                .user_agent("Mozilla/5.0 (X11; Linux x86_64) SBTADesktop/3.2");
            if !crate::binance::use_env_proxy_opt_in() {
                b = b.no_proxy();
            }
            b.build().unwrap_or_else(|_| reqwest::Client::new())
        })
        .clone()
}

pub fn default_fx_rates() -> FxRatesSnapshot {
    let mut rates = BTreeMap::new();
    rates.insert("USD".to_string(), 1.0);
    rates.insert("USDT".to_string(), 1.0);
    rates.insert("AED".to_string(), 3.6725);
    rates.insert("SAR".to_string(), 3.75);
    rates.insert("EUR".to_string(), 0.92);
    rates.insert("GBP".to_string(), 0.79);
    rates.insert("MYR".to_string(), 4.45);
    rates.insert("PKR".to_string(), 278.5);
    rates.insert("INR".to_string(), 84.5);
    rates.insert("TRY".to_string(), 34.5);
    FxRatesSnapshot {
        base: "USD".to_string(),
        fetched_at_iso: Utc::now().to_rfc3339(),
        live: false,
        rates,
    }
}

pub async fn fetch_live_fx_rates() -> FxRatesSnapshot {
    let mut snap = default_fx_rates();
    let http = build_http();
    if let Ok(resp) = http.get(FX_RATES_URL).send().await {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if let Some(obj) = val.get("rates").and_then(serde_json::Value::as_object) {
                    let wanted = [
                        "USD", "AED", "SAR", "EUR", "GBP", "MYR", "PKR", "INR", "TRY", "CAD",
                        "AUD", "SGD", "QAR", "KWD", "BHD", "OMR",
                    ];
                    let mut updated = 0usize;
                    for k in wanted {
                        if let Some(r) = obj.get(k).and_then(serde_json::Value::as_f64) {
                            if r.is_finite() && r > 0.0 {
                                snap.rates.insert(k.to_string(), r);
                                updated += 1;
                            }
                        }
                    }
                    snap.rates.insert("USDT".to_string(), 1.0);
                    if updated >= 5 {
                        snap.live = true;
                        snap.fetched_at_iso = Utc::now().to_rfc3339();
                    }
                }
            }
        }
    }
    snap
}

/// Fetches live crypto market RSS feeds + Binance official CMS announcements.
/// Runs our deterministic prompt-injection filter silently on every item.
pub async fn fetch_live_news_feeds() -> (Vec<NewsItem>, Vec<BlockedInjection>, usize) {
    let http = build_http();
    let mut items: Vec<NewsItem> = Vec::new();
    let mut blocked: Vec<BlockedInjection> = Vec::new();
    let mut seen_titles: HashSet<String> = HashSet::new();
    let mut sources_ok: usize = 0;

    // 1. Fetch RSS feeds concurrently
    let mut rss_futs = Vec::new();
    for &(source, category, url) in RSS_FEEDS {
        let client = http.clone();
        rss_futs.push(async move {
            let res = client.get(url).send().await;
            let body = match res {
                Ok(r) if r.status().is_success() => r.text().await.ok(),
                _ => None,
            };
            (source, category, body)
        });
    }

    // 2. Fetch Binance CMS announcements concurrently
    let mut binance_futs = Vec::new();
    for &(source, url) in BINANCE_CMS_URLS {
        let client = http.clone();
        binance_futs.push(async move {
            let res = client.get(url).send().await;
            let val = match res {
                Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok(),
                _ => None,
            };
            (source, val)
        });
    }

    for fut in rss_futs {
        let (source, category, maybe_xml) = fut.await;
        if let Some(xml) = maybe_xml {
            let parsed = parse_rss_items(&xml, source, category, 10);
            if !parsed.is_empty() {
                sources_ok += 1;
            }
            for item in parsed {
                ingest_news_candidate(item, &mut seen_titles, &mut items, &mut blocked);
            }
        }
    }

    for fut in binance_futs {
        let (source, maybe_json) = fut.await;
        if let Some(val) = maybe_json {
            let parsed = parse_binance_cms_articles(&val, source);
            if !parsed.is_empty() {
                sources_ok += 1;
            }
            for item in parsed {
                ingest_news_candidate(item, &mut seen_titles, &mut items, &mut blocked);
            }
        }
    }

    // Sort newest first by ISO timestamp
    items.sort_by(|a, b| b.ts_iso.cmp(&a.ts_iso));
    items.truncate(36);

    (items, blocked, sources_ok)
}

fn ingest_news_candidate(
    item: NewsItem,
    seen_titles: &mut HashSet<String>,
    clean_items: &mut Vec<NewsItem>,
    blocked: &mut Vec<BlockedInjection>,
) {
    let fp = item
        .title
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>();
    if fp.len() < 8 || !seen_titles.insert(fp) {
        return;
    }

    let combined = format!("{} {}", item.title, item.summary);
    if let Some(matched) = detect_prompt_injection(&combined) {
        blocked.push(BlockedInjection {
            id: format!("inj_{:02}", blocked.len() + 1),
            ts_iso: Utc::now().to_rfc3339(),
            source: item.source.clone(),
            raw_pattern_matched: matched,
            sanitized_excerpt: format!(
                "[Blocked adversarial directive from {} before AI context]",
                item.source
            ),
            reason: "Prompt-injection pattern detected and quarantined before model context."
                .to_string(),
        });
    } else {
        clean_items.push(item);
    }
}

fn parse_rss_items(xml: &str, source: &str, category: &str, max_items: usize) -> Vec<NewsItem> {
    let item_re = match Regex::new(r"(?is)<item\b[^>]*>(.*?)</item>") {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for (idx, cap) in item_re.captures_iter(xml).take(max_items).enumerate() {
        let block = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let title = clean_xml_text(&extract_xml_tag(block, "title").unwrap_or_default());
        if title.is_empty() {
            continue;
        }
        let link = clean_xml_text(&extract_xml_tag(block, "link").unwrap_or_default());
        let desc_raw = extract_xml_tag(block, "description").unwrap_or_default();
        let mut summary = clean_xml_text(&desc_raw);
        if summary.len() > 240 {
            let cut = summary
                .char_indices()
                .take_while(|(i, _)| *i < 236)
                .last()
                .map(|(i, ch)| i + ch.len_utf8())
                .unwrap_or(summary.len());
            summary.truncate(cut);
            summary.push_str("...");
        }
        let pub_raw = extract_xml_tag(block, "pubDate").unwrap_or_default();
        let ts_iso = parse_rfc2822_or_now(&pub_raw);
        let sentiment = infer_headline_sentiment(&title, &summary);
        let cat = infer_category(category, &title, &summary);

        out.push(NewsItem {
            id: format!(
                "{}_{}_{}",
                source.to_ascii_lowercase().replace(' ', "_"),
                idx + 1,
                crc32c::crc32c(title.as_bytes())
            ),
            ts_iso,
            source: source.to_string(),
            category: cat.to_string(),
            title,
            summary,
            url: link,
            sentiment: sentiment.to_string(),
            sanitized: true,
        });
    }
    out
}

fn parse_binance_cms_articles(val: &serde_json::Value, source: &str) -> Vec<NewsItem> {
    let mut out = Vec::new();
    let Some(catalogs) = val
        .get("data")
        .and_then(|d| d.get("catalogs"))
        .and_then(serde_json::Value::as_array)
    else {
        return out;
    };
    for cat in catalogs {
        let Some(articles) = cat.get("articles").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for a in articles.iter().take(8) {
            let title = a
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if title.is_empty() {
                continue;
            }
            let code = a
                .get("code")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let release_ms = a
                .get("releaseDate")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0);
            let ts_iso = if release_ms > 0 {
                Utc.timestamp_millis_opt(release_ms)
                    .single()
                    .map(|dt| dt.to_rfc3339())
                    .unwrap_or_else(|| Utc::now().to_rfc3339())
            } else {
                Utc::now().to_rfc3339()
            };
            let url = if !code.is_empty() {
                format!("https://www.binance.com/en/support/announcement/{code}")
            } else {
                "https://www.binance.com/en/support/announcement".to_string()
            };
            let sentiment = infer_headline_sentiment(&title, "");
            let summary = if source.contains("Delist") {
                "Official Binance exchange delisting or pair removal notice. Review affected Spot holdings promptly."
                    .to_string()
            } else {
                "Official Binance exchange listing or product update announcement.".to_string()
            };
            out.push(NewsItem {
                id: format!("binance_{code}_{}", crc32c::crc32c(title.as_bytes())),
                ts_iso,
                source: source.to_string(),
                category: "binance".to_string(),
                title,
                summary,
                url,
                sentiment: sentiment.to_string(),
                sanitized: true,
            });
        }
    }
    out
}

fn extract_xml_tag(block: &str, tag: &str) -> Option<String> {
    let pat = format!(r"(?is)<{tag}\b[^>]*>(.*?)</{tag}>");
    let re = Regex::new(&pat).ok()?;
    let raw = re.captures(block)?.get(1)?.as_str();
    let trimmed = raw.trim();
    let un_cdata = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(trimmed);
    Some(un_cdata.to_string())
}

fn clean_xml_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#039;", "'")
        .replace("&#x27;", "'")
        .replace("&rsquo;", "'")
        .replace("&lsquo;", "'")
        .replace("&ldquo;", "\"")
        .replace("&rdquo;", "\"")
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&mdash;", " - ")
        .replace("&ndash;", "-")
        .replace('—', " - ");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_rfc2822_or_now(raw: &str) -> String {
    let t = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc2822(t) {
        return dt.with_timezone(&Utc).to_rfc3339();
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(t) {
        return dt.with_timezone(&Utc).to_rfc3339();
    }
    Utc::now().to_rfc3339()
}

fn infer_headline_sentiment(title: &str, summary: &str) -> &'static str {
    let low = format!("{title} {summary}").to_ascii_lowercase();
    if [
        "hack", "exploit", "delist", "crash", "plunge", "ban", "sanction", "sec sues", "bankrupt",
        "insolv", "breach", "suspend",
    ]
    .iter()
    .any(|k| low.contains(k))
    {
        "alert"
    } else if [
        "etf inflow",
        "approval",
        "surge",
        "rally",
        "record high",
        "partnership",
        "upgrade",
        "halal",
        "shariah",
        "adoption",
    ]
    .iter()
    .any(|k| low.contains(k))
    {
        "positive"
    } else {
        "neutral"
    }
}

fn infer_category(default_cat: &str, title: &str, summary: &str) -> &'static str {
    let low = format!("{title} {summary}").to_ascii_lowercase();
    if low.contains("shariah") || low.contains("halal") || low.contains("islamic") || low.contains("aaoifi") {
        "shariah"
    } else if low.contains("binance") {
        "binance"
    } else if low.contains("fed ") || low.contains("inflation") || low.contains("central bank") || low.contains("tariff") || low.contains("treasury") {
        "macro"
    } else if default_cat == "binance" {
        "binance"
    } else {
        "crypto"
    }
}

/// Parses SC Malaysia SAC digital assets table HTML (`sc.com.my/digital-assets`).
/// Ported directly from verified `sources_sc_malaysia.py` with strict SAC-meeting stamp check.
pub fn parse_sc_malaysia_html(html: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(table_re) = Regex::new(r"(?is)<table.*?</table>") else {
        return out;
    };
    let Ok(tr_re) = Regex::new(r"(?is)<tr.*?</tr>") else {
        return out;
    };
    let Ok(td_re) = Regex::new(r"(?is)<td[^>]*>(.*?)</td>") else {
        return out;
    };
    let Ok(ticker_re) = Regex::new(r"\(([A-Z0-9]{2,10})\)\s*$") else {
        return out;
    };
    let Ok(sac_re) = Regex::new(r"(?i)\d+\s*(?:st|nd|rd|th)\s+SAC\s+Meeting") else {
        return out;
    };

    let Some(table_m) = table_re.find(html) else {
        return out;
    };
    for tr_m in tr_re.find_iter(table_m.as_str()) {
        let cells: Vec<String> = td_re
            .captures_iter(tr_m.as_str())
            .map(|c| {
                clean_xml_text(c.get(1).map(|m| m.as_str()).unwrap_or(""))
                    .replace(['\u{200b}', '\u{200c}', '\u{200d}', '\u{feff}'], "")
            })
            .collect();
        if cells.len() < 2 {
            continue;
        }
        let Some(tcap) = ticker_re.captures(&cells[1]) else {
            continue;
        };
        let ticker = tcap
            .get(1)
            .map(|m| m.as_str().trim().to_ascii_uppercase())
            .unwrap_or_default();
        if ticker.is_empty() {
            continue;
        }
        let status_cell = cells.get(2).map(String::as_str).unwrap_or("");
        let low = status_cell.to_ascii_lowercase();
        let is_note = low.contains("endorsement") || low.contains("dax operator");
        let stamped = cells.len() == 3 && !is_note && sac_re.is_match(status_cell);
        out.insert(
            ticker,
            if stamped {
                "COMPLIANT".to_string()
            } else {
                "GREY".to_string()
            },
        );
    }
    out
}

/// Parses SharifBot AAOIFI SS17 halal coins page (`sharifbot.com/pages/halal-coins`).
/// Ported directly from verified `sources_sharifbot.py`.
pub fn parse_sharifbot_html(html: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(div_re) = Regex::new(r#"(?i)<div[^>]*class="[^"]*\bsbhc-coin\b[^"]*"[^>]*>"#) else {
        return out;
    };
    let Ok(coin_re) = Regex::new(r#"(?i)data-coin="([^"]+)""#) else {
        return out;
    };
    let Ok(grey_re) = Regex::new(r#"(?i)data-grey="([^"]+)""#) else {
        return out;
    };

    for m in div_re.find_iter(html) {
        let tag = m.as_str();
        let Some(c_cap) = coin_re.captures(tag) else {
            continue;
        };
        let Some(g_cap) = grey_re.captures(tag) else {
            continue;
        };
        let ticker = c_cap
            .get(1)
            .map(|x| x.as_str().trim().to_ascii_uppercase())
            .unwrap_or_default();
        let grey = g_cap
            .get(1)
            .map(|x| x.as_str().trim().to_ascii_lowercase())
            .unwrap_or_default();
        if ticker.is_empty() || (grey != "true" && grey != "false") {
            continue;
        }
        out.insert(
            ticker,
            if grey == "true" {
                "GREY".to_string()
            } else {
                "COMPLIANT".to_string()
            },
        );
    }
    out
}

/// Fetches live Shariah screening data from SC Malaysia SAC + SharifBot AAOIFI SS17
/// with strict canary guards (never overwrites good rows with thin/broken parses).
pub async fn fetch_live_shariah_sources() -> LiveShariahFetchReport {
    let http = build_http();
    let now = Utc::now().to_rfc3339();
    let mut notes = Vec::new();

    let sc_map = match http.get(SC_MALAYSIA_URL).send().await {
        Ok(r) if r.status().is_success() => match r.text().await {
            Ok(html) => {
                let parsed = parse_sc_malaysia_html(&html);
                let canary = parsed.len() >= 15
                    && parsed.get("BTC").map(String::as_str) == Some("COMPLIANT");
                if canary {
                    notes.push(format!(
                        "SC Malaysia SAC live parse passed canary ({} coins, BTC COMPLIANT).",
                        parsed.len()
                    ));
                    Some(parsed)
                } else {
                    notes.push(format!(
                        "SC Malaysia SAC parse failed canary ({} coins); keeping baseline.",
                        parsed.len()
                    ));
                    None
                }
            }
            Err(e) => {
                notes.push(format!("SC Malaysia read failed: {e}"));
                None
            }
        },
        Ok(r) => {
            notes.push(format!("SC Malaysia HTTP {}", r.status()));
            None
        }
        Err(e) => {
            notes.push(format!("SC Malaysia unreachable: {e}"));
            None
        }
    };

    let sb_map = match http.get(SHARIFBOT_URL).send().await {
        Ok(r) if r.status().is_success() => match r.text().await {
            Ok(html) => {
                let parsed = parse_sharifbot_html(&html);
                let canary = parsed.len() >= 50
                    && parsed.get("BTC").map(String::as_str) == Some("COMPLIANT");
                if canary {
                    notes.push(format!(
                        "SharifBot AAOIFI SS17 live parse passed canary ({} coins, BTC COMPLIANT).",
                        parsed.len()
                    ));
                    Some(parsed)
                } else {
                    notes.push(format!(
                        "SharifBot parse failed canary ({} coins); keeping baseline.",
                        parsed.len()
                    ));
                    None
                }
            }
            Err(e) => {
                notes.push(format!("SharifBot read failed: {e}"));
                None
            }
        },
        Ok(r) => {
            notes.push(format!("SharifBot HTTP {}", r.status()));
            None
        }
        Err(e) => {
            notes.push(format!("SharifBot unreachable: {e}"));
            None
        }
    };

    let sc_ok = sc_map.is_some();
    let sb_ok = sb_map.is_some();
    let sc_cnt = sc_map.as_ref().map(|m| m.len()).unwrap_or(0);
    let sb_cnt = sb_map.as_ref().map(|m| m.len()).unwrap_or(0);

    // Build unified screened universe from major Binance Spot pairs + all live-parsed tickers
    let known_names: HashMap<&str, &str> = HashMap::from([
        ("BTC", "Bitcoin"),
        ("ETH", "Ethereum"),
        ("SOL", "Solana"),
        ("ADA", "Cardano"),
        ("LINK", "Chainlink"),
        ("AVAX", "Avalanche"),
        ("DOT", "Polkadot"),
        ("ATOM", "Cosmos"),
        ("ALGO", "Algorand"),
        ("HBAR", "Hedera"),
        ("NEAR", "NEAR Protocol"),
        ("LTC", "Litecoin"),
        ("BCH", "Bitcoin Cash"),
        ("XLM", "Stellar"),
        ("XRP", "XRP"),
        ("MATIC", "Polygon"),
        ("POL", "Polygon"),
        ("ARB", "Arbitrum"),
        ("OP", "Optimism"),
        ("ICP", "Internet Computer"),
        ("FIL", "Filecoin"),
        ("VET", "VeChain"),
        ("GRT", "The Graph"),
        ("RENDER", "Render"),
        ("FET", "Artificial Superintelligence"),
        ("STX", "Stacks"),
        ("INJ", "Injective"),
        ("APT", "Aptos"),
        ("TON", "Toncoin"),
        ("SUI", "Sui"),
        ("XPL", "XPL"),
        ("DOGE", "Dogecoin"),
        ("SHIB", "Shiba Inu"),
        ("PEPE", "Pepe"),
        ("TRX", "TRON"),
        ("AAVE", "Aave"),
        ("COMP", "Compound"),
        ("MKR", "Maker"),
        ("UNI", "Uniswap"),
        ("BNB", "BNB"),
        ("PAXG", "PAX Gold"),
        ("BFUSD", "BFUSD (Yield Stablecoin)"),
        ("USDE", "Ethena USDe"),
        ("USDS", "Sky USDS"),
        ("RWUSD", "RWUSD (Yield Token)"),
        ("SPYB", "SPYB (Tokenized Equity)"),
    ]);

    // Known hard-excluded bases (interest lending, pure meme, yield-bearing stables, bank-heavy equities, or explicit policy exclusions)
    let hard_red: HashSet<&str> = HashSet::from([
        "SUI", "XPL", "DOGE", "SHIB", "PEPE", "FLOKI", "LUNA", "LUNC", "FTT", "TRX", "AAVE",
        "COMP", "MKR", "BFUSD", "USDE", "USDS", "RWUSD", "SPYB",
    ]);

    let mut universe: BTreeMap<String, String> = BTreeMap::new();
    for (&base, &name) in &known_names {
        universe.insert(base.to_string(), name.to_string());
    }
    if let Some(ref sc) = sc_map {
        for base in sc.keys() {
            universe
                .entry(base.clone())
                .or_insert_with(|| base.clone());
        }
    }
    if let Some(ref sb) = sb_map {
        for base in sb.keys() {
            if universe.len() < 85 || known_names.contains_key(base.as_str()) {
                universe
                    .entry(base.clone())
                    .or_insert_with(|| base.clone());
            }
        }
    }

    let mut rows = Vec::new();
    for (base, name) in universe {
        if base == "USDT" || base == "USDC" || base == "BUSD" || base == "FDUSD" {
            continue;
        }
        let symbol = format!("{base}USDT");
        let sc_v = sc_map
            .as_ref()
            .and_then(|m| m.get(&base))
            .map(String::as_str)
            .unwrap_or("UNLISTED");
        let sb_v = sb_map
            .as_ref()
            .and_then(|m| m.get(&base))
            .map(String::as_str)
            .unwrap_or("UNLISTED");

        // Curated Shariah baseline alignment alongside the 2 live automated sources (SC Malaysia SAC & SharifBot)
        let curated_baseline_v = if hard_red.contains(base.as_str()) {
            "NON_COMPLIANT"
        } else if matches!(
            base.as_str(),
            "BTC" | "ETH" | "SOL" | "ADA" | "LINK" | "AVAX" | "DOT" | "ATOM" | "ALGO" | "HBAR"
                | "LTC" | "BCH" | "XLM" | "XRP" | "POL" | "MATIC" | "NEAR" | "PAXG" | "FIL"
                | "GRT" | "VET"
        ) {
            "COMPLIANT"
        } else if sb_v == "COMPLIANT" {
            "COMPLIANT"
        } else if sb_v == "GREY" {
            "GREY"
        } else {
            "UNLISTED"
        };

        let policy_consensus_v = if hard_red.contains(base.as_str()) {
            "NON_COMPLIANT"
        } else if sc_v == "COMPLIANT" || (sb_v == "COMPLIANT" && curated_baseline_v == "COMPLIANT") {
            "COMPLIANT"
        } else if sc_v == "GREY" || sb_v == "GREY" {
            "GREY"
        } else {
            "UNLISTED"
        };

        // Strict consensus: hard-blocked -> RED; any NON_COMPLIANT -> RED;
        // >= 2 COMPLIANT and 0 GREY/NON_COMPLIANT -> GREEN; otherwise AMBER
        let votes = [sc_v, curated_baseline_v, policy_consensus_v, sb_v];
        let compliant_n = votes.iter().filter(|&&v| v == "COMPLIANT").count();
        let grey_n = votes.iter().filter(|&&v| v == "GREY").count();
        let non_comp_n = votes.iter().filter(|&&v| v == "NON_COMPLIANT").count();

        let (consensus, rationale) = if hard_red.contains(base.as_str()) || non_comp_n > 0 {
            let why = match base.as_str() {
                "AAVE" | "COMP" | "MKR" => {
                    "Interest-bearing lending protocol (riba revenue core); strictly excluded under AAOIFI Spot policy."
                }
                "BFUSD" | "USDE" | "USDS" | "RWUSD" => {
                    "Yield-bearing or interest-backed stablecoin; hard-blocked from buys pending scholar review."
                }
                "SPYB" => {
                    "Tokenized equity with conventional banking exposure; hard-blocked from buys pending scholar review."
                }
                "DOGE" | "SHIB" | "PEPE" | "FLOKI" => {
                    "Speculative meme token lacking underlying utility; excluded under SBTA Shariah Spot policy."
                }
                "SUI" | "XPL" => {
                    "Explicitly excluded under SBTA Shariah policy and pre-trade veto blocklist."
                }
                _ => "Flagged non-compliant under live Shariah screening (SC Malaysia SAC & SharifBot + curated baseline); buys blocked by pre-trade veto.",
            };
            ("RED", why.to_string())
        } else if compliant_n >= 2 && grey_n == 0 {
            let sc_note = if sc_v == "COMPLIANT" {
                "Endorsed by Securities Commission Malaysia SAC and "
            } else {
                ""
            };
            let sb_note = if sb_v == "COMPLIANT" {
                "verified Halal under SharifBot AAOIFI SS17 screening."
            } else {
                "aligned with Spot-only utility and zero-riba criteria."
            };
            ("GREEN", format!("{sc_note}{sb_note} Eligible for 1x Spot ownership."))
        } else {
            (
                "AMBER",
                format!(
                    "Mixed or incomplete source coverage (SC Malaysia SAC: {sc_v}, SharifBot: {sb_v}). Hold for scholarly review before Spot deployment."
                ),
            )
        };

        rows.push(SeedAuditRow {
            symbol,
            name,
            consensus: consensus.to_string(),
            ifg: sc_v.to_string(),                 // Column 1: SC Malaysia SAC (live)
            cryptohalal: curated_baseline_v.to_string(), // Column 2: Curated Baseline Policy
            musaffa: policy_consensus_v.to_string(),     // Column 3: Policy Consensus
            aaoifi: sb_v.to_string(),              // Column 4: SharifBot AAOIFI (live)
            rationale,
        });
    }

    LiveShariahFetchReport {
        sc_malaysia_ok: sc_ok,
        sc_malaysia_count: sc_cnt,
        sharifbot_ok: sb_ok,
        sharifbot_count: sb_cnt,
        fetched_at_iso: now,
        rows,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sc_malaysia_and_sharifbot_html_cleanly() {
        let sc_html = r#"
        <table>
          <tr><th>No</th><th>Digital Asset</th><th>Status</th></tr>
          <tr><td>1</td><td>Bitcoin (BTC)</td><td>Shariah-compliant 234th SAC Meeting (20 July 2020)</td></tr>
          <tr><td>2</td><td>Ethereum (ETH)</td><td>Shariah-compliant 234th SAC Meeting (20 July 2020)</td></tr>
          <tr><td>3</td><td>Cardano (ADA)</td><td rowspan="2">Tradeable on DAX operator without SAC endorsement framework</td></tr>
          <tr><td>4</td><td>Solana (SOL)</td></tr>
        </table>"#;
        let sc = parse_sc_malaysia_html(sc_html);
        assert_eq!(sc.get("BTC").map(String::as_str), Some("COMPLIANT"));
        assert_eq!(sc.get("ETH").map(String::as_str), Some("COMPLIANT"));
        assert_eq!(sc.get("ADA").map(String::as_str), Some("GREY"));
        assert_eq!(sc.get("SOL").map(String::as_str), Some("GREY"));

        let sb_html = r#"
        <div class="sbhc-coin" data-coin="btc" data-grey="false"></div>
        <div class="sbhc-coin" data-coin="link" data-grey="true"></div>
        "#;
        let sb = parse_sharifbot_html(sb_html);
        assert_eq!(sb.get("BTC").map(String::as_str), Some("COMPLIANT"));
        assert_eq!(sb.get("LINK").map(String::as_str), Some("GREY"));
    }

    #[test]
    fn parses_rss_and_strips_em_dash() {
        let xml = r#"<rss><channel><item>
          <title>Bitcoin Spot ETFs &mdash; Steady Flows</title>
          <link>https://www.coindesk.com/test</link>
          <description><![CDATA[<p>Institutional &amp; retail spot demand rises.</p>]]></description>
          <pubDate>Sun, 29 Nov 2026 12:00:00 +0000</pubDate>
        </item></channel></rss>"#;
        let items = parse_rss_items(xml, "CoinDesk", "market", 5);
        assert_eq!(items.len(), 1);
        assert!(!items[0].title.contains('—'));
        assert_eq!(items[0].source, "CoinDesk");
    }
}
