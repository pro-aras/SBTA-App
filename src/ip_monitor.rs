//! Built-in Public IPv4 Change Detector & Telegram Notification Pipeline for Binance API Whitelists.
//!
//! - Probes 4 independent plain-text IPv4 providers with `.no_proxy()` (unless explicitly opted in)
//!   and requires 2-source quorum agreement before declaring a public IP address.
//! - Never treats network outages or transient DNS/HTTP errors as an IP change.
//! - Stores Telegram Bot Token encrypted in `VaultManager` (`telegram_bot`), verifies via `getMe`,
//!   blocks accidental self-bot chat IDs (`bot.id == chat_id`), and dispatches clear actionable
//!   Telegram alerts containing the exact new public IP whenever the user's dynamic IP changes.

use crate::binance::use_env_proxy_opt_in;
use crate::ledger::LedgerDb;
use crate::vault::VaultManager;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::Ipv4Addr;
use std::sync::OnceLock;
use std::time::Duration;

const PUBLIC_IP_PROVIDERS: &[&str] = &[
    "https://api.ipify.org",
    "https://checkip.amazonaws.com",
    "https://icanhazip.com",
    "https://api4.my-ip.io/ip",
];

static IP_HTTP: OnceLock<reqwest::Client> = OnceLock::new();

fn build_http() -> reqwest::Client {
    IP_HTTP
        .get_or_init(|| {
            let mut b = reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .pool_max_idle_per_host(4)
                .pool_idle_timeout(Duration::from_secs(20))
                .user_agent("SBTA-IPWatch/3.2");
            if !use_env_proxy_opt_in() {
                b = b.no_proxy();
            }
            b.build().unwrap_or_else(|_| reqwest::Client::new())
        })
        .clone()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpMonitorStatus {
    pub enabled: bool,
    pub current_ip: String,
    pub whitelisted_ip: String,
    pub previous_ip: String,
    pub needs_binance_update: bool,
    pub last_check_iso: String,
    pub last_change_iso: String,
    pub last_alerted_ip: String,
    pub telegram_connected: bool,
    pub telegram_bot_username: String,
    pub telegram_token_hint: String,
    pub telegram_chat_hint: String,
    pub last_telegram_iso: String,
    pub last_telegram_status: String,
    pub last_error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpCheckOutcome {
    pub ok: bool,
    pub ip_changed: bool,
    pub alert_sent: bool,
    pub message_id: Option<i64>,
    pub detail: String,
    pub status: IpMonitorStatus,
}

#[derive(Debug, Clone)]
pub struct TelegramBotVerification {
    pub bot_id: i64,
    pub bot_username: String,
    pub resolved_chat_id: String,
}

/// Strictly parses a trimmed plain-text response into a public routable IPv4 address.
pub fn parse_public_ipv4(raw: &str) -> Option<Ipv4Addr> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 24 || trimmed.contains('<') || trimmed.contains('{') {
        return None;
    }
    let ip: Ipv4Addr = trimmed.parse().ok()?;
    if ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_unspecified()
    {
        return None;
    }
    let o = ip.octets();
    // Reject CGNAT (100.64.0.0/10) and benchmark ranges (198.18.0.0/15)
    if (o[0] == 100 && (o[1] & 0xC0) == 64) || (o[0] == 198 && (o[1] & 0xFE) == 18) {
        return None;
    }
    Some(ip)
}

/// Selects an IPv4 address only when at least 2 independent sources agree.
pub fn resolve_ip_quorum(samples: &[Ipv4Addr]) -> Option<Ipv4Addr> {
    let mut counts: HashMap<Ipv4Addr, usize> = HashMap::new();
    for &ip in samples {
        let n = counts.entry(ip).or_insert(0);
        *n += 1;
        if *n >= 2 {
            return Some(ip);
        }
    }
    None
}

async fn fetch_ip_from_url(http: &reqwest::Client, url: &str) -> Option<Ipv4Addr> {
    let resp = http.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let txt = resp.text().await.ok()?;
    parse_public_ipv4(&txt)
}

/// Probes multiple independent public IPv4 endpoints and requires 2-source quorum agreement.
pub async fn detect_public_ipv4() -> Result<String, String> {
    let http = build_http();
    // Fast path: probe first two providers concurrently
    let (r0, r1) = tokio::join!(
        fetch_ip_from_url(&http, PUBLIC_IP_PROVIDERS[0]),
        fetch_ip_from_url(&http, PUBLIC_IP_PROVIDERS[1]),
    );
    let mut samples: Vec<Ipv4Addr> = Vec::with_capacity(4);
    if let Some(ip) = r0 {
        samples.push(ip);
    }
    if let Some(ip) = r1 {
        samples.push(ip);
    }
    if let Some(agreed) = resolve_ip_quorum(&samples) {
        return Ok(agreed.to_string());
    }

    // Fallback: query remaining two providers concurrently for quorum
    let (r2, r3) = tokio::join!(
        fetch_ip_from_url(&http, PUBLIC_IP_PROVIDERS[2]),
        fetch_ip_from_url(&http, PUBLIC_IP_PROVIDERS[3]),
    );
    if let Some(ip) = r2 {
        samples.push(ip);
    }
    if let Some(ip) = r3 {
        samples.push(ip);
    }
    if let Some(agreed) = resolve_ip_quorum(&samples) {
        return Ok(agreed.to_string());
    }
    if samples.is_empty() {
        Err("Could not reach public IP check servers right now. Check your internet connection.".to_string())
    } else {
        Err("Public IP providers returned inconsistent results; skipping change alert to prevent false positives.".to_string())
    }
}

/// Validates Telegram bot token via `getMe`, rejects accidental self-bot chat IDs, and
/// optionally auto-discovers the most recent private chat ID from `getUpdates` when omitted.
pub async fn verify_telegram_bot_and_chat(
    bot_token: &str,
    chat_id_raw: &str,
) -> Result<TelegramBotVerification, String> {
    let token = bot_token.trim();
    if token.len() < 20 || !token.contains(':') {
        return Err("Enter a valid Telegram Bot Token from @BotFather.".to_string());
    }
    let http = build_http();
    let me_url = format!("https://api.telegram.org/bot{token}/getMe");
    let resp = http
        .get(&me_url)
        .send()
        .await
        .map_err(|e| format!("Could not reach Telegram API: {e}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid Telegram response: {e}"))?;
    if !status.is_success() || !body.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        let desc = body
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("Unauthorized bot token");
        return Err(format!("Telegram rejected the bot token: {desc}."));
    }
    let res = body
        .get("result")
        .ok_or_else(|| "Telegram getMe response missing bot profile.".to_string())?;
    let bot_id = res.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
    let bot_username = res
        .get("username")
        .and_then(|v| v.as_str())
        .map(|u| format!("@{u}"))
        .unwrap_or_else(|| "Telegram Bot".to_string());

    let mut chat_id = chat_id_raw.trim().to_string();
    if chat_id.is_empty() {
        let upd_url = format!("https://api.telegram.org/bot{token}/getUpdates?limit=10");
        if let Ok(ur) = http.get(&upd_url).send().await {
            if let Ok(uj) = ur.json::<serde_json::Value>().await {
                if let Some(arr) = uj.get("result").and_then(|v| v.as_array()) {
                    for item in arr.iter().rev() {
                        let cid = item
                            .pointer("/message/chat/id")
                            .or_else(|| item.pointer("/channel_post/chat/id"))
                            .and_then(|v| v.as_i64());
                        if let Some(id_num) = cid {
                            if id_num != bot_id {
                                chat_id = id_num.to_string();
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    validate_chat_id_against_bot(bot_id, &chat_id)?;
    Ok(TelegramBotVerification {
        bot_id,
        bot_username,
        resolved_chat_id: chat_id,
    })
}

pub fn validate_chat_id_against_bot(bot_id: i64, chat_id: &str) -> Result<(), String> {
    let clean = chat_id.trim();
    if clean.is_empty() {
        return Err(
            "Enter your Telegram Chat ID, or send /start to your bot in Telegram and try Connect again."
                .to_string(),
        );
    }
    let parsed: i64 = clean.parse().map_err(|_| {
        "Telegram Chat ID must be a numeric ID (for example 123456789 or -1001234567890)."
            .to_string()
    })?;
    if bot_id > 0 && parsed == bot_id {
        return Err(
            "That ID belongs to the bot itself. Open your bot in Telegram, tap Start, and enter your personal Telegram Chat ID."
                .to_string(),
        );
    }
    Ok(())
}

/// Formats a clean, plain-text, zero-em-dash Telegram alert for a public IP change or pipeline test.
pub fn format_ip_alert_message(
    old_ip: &str,
    new_ip: &str,
    env_label: &str,
    utc_stamp: &str,
    is_test: bool,
    binance_rejected: bool,
) -> String {
    let header = if is_test {
        "SBTA Public IP Change Alert (Pipeline Test)"
    } else if binance_rejected {
        "SBTA Urgent: Binance Blocked Your New IP"
    } else {
        "SBTA Public IP Change Alert"
    };
    let intro = if is_test {
        "This is a verified end-to-end test of SBTA's automatic Binance IP change alert pipeline."
    } else if binance_rejected {
        "Binance rejected a Spot request and SBTA detected a public IP change. Update your trusted IP list in Binance right away so Spot sync and trading resume."
    } else {
        "Your computer's public IP address changed. If your Binance API key uses IP restrictions, update your trusted IP list so Spot sync and trading continue without interruption."
    };
    let prev_display = if old_ip.trim().is_empty() {
        "First recorded IP"
    } else {
        old_ip.trim()
    };
    format!(
        "{header}\n\n{intro}\n\nPrevious IP: {prev_display}\nNew Public IP: {new_ip}\nDetected (UTC): {utc_stamp}\nBinance Account: {env_label}\n\nHow to update in Binance:\n1. Open Binance -> Account -> API Management\n2. Click Edit restrictions on your SBTA API key\n3. Paste {new_ip} under Restrict access to trusted IPs only and Save"
    )
}

/// Delivers a Telegram message via Bot API `sendMessage` without logging credentials.
pub async fn send_telegram_message(
    bot_token: &str,
    chat_id: &str,
    text: &str,
) -> Result<i64, String> {
    let http = build_http();
    let url = format!("https://api.telegram.org/bot{}/sendMessage", bot_token.trim());
    let payload = serde_json::json!({
        "chat_id": chat_id.trim(),
        "text": text,
        "disable_web_page_preview": true
    });
    let resp = http
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("Telegram delivery connection error: {e}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Telegram delivery JSON error: {e}"))?;
    if !status.is_success() || !body.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        let code = body.get("error_code").and_then(|v| v.as_i64()).unwrap_or(status.as_u16() as i64);
        let desc = body
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("Telegram rejected the alert message");
        return Err(format!("Telegram API error {code}: {desc}"));
    }
    let msg_id = body
        .pointer("/result/message_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    Ok(msg_id)
}

fn mask_chat_id(chat_id: &str) -> String {
    let chars: Vec<char> = chat_id.trim().chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= 4 {
        return "****".to_string();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("****{tail}")
}

pub fn read_ip_monitor_status(ledger: &LedgerDb, vault: &VaultManager) -> IpMonitorStatus {
    let enabled = ledger.get_meta("ip_monitor_enabled", "1") != "0";
    let current_ip = ledger.get_meta("ip_monitor_current_ip", "");
    let whitelisted_ip = ledger.get_meta("ip_monitor_whitelisted_ip", "");
    let previous_ip = ledger.get_meta("ip_monitor_previous_ip", "");
    let needs_binance_update = ledger.get_meta("ip_monitor_needs_binance_update", "0") == "1"
        || (!current_ip.is_empty() && !whitelisted_ip.is_empty() && current_ip != whitelisted_ip);
    let last_check_iso = ledger.get_meta("ip_monitor_last_check_iso", "");
    let last_change_iso = ledger.get_meta("ip_monitor_last_change_iso", "");
    let last_alerted_ip = ledger.get_meta("ip_monitor_last_alerted_ip", "");
    let bot_username = ledger.get_meta("ip_monitor_bot_username", "");
    let last_telegram_iso = ledger.get_meta("ip_monitor_last_telegram_iso", "");
    let last_telegram_status = ledger.get_meta("ip_monitor_last_telegram_status", "not_sent");
    let last_error = ledger.get_meta("ip_monitor_last_error", "");

    let (telegram_connected, telegram_token_hint, telegram_chat_hint) =
        match vault.get_telegram_credentials() {
            Ok(Some((_tok, cid, hint))) => (true, hint, mask_chat_id(&cid)),
            _ => (false, String::new(), String::new()),
        };

    IpMonitorStatus {
        enabled,
        current_ip,
        whitelisted_ip,
        previous_ip,
        needs_binance_update,
        last_check_iso,
        last_change_iso,
        last_alerted_ip,
        telegram_connected,
        telegram_bot_username: if telegram_connected { bot_username } else { String::new() },
        telegram_token_hint,
        telegram_chat_hint,
        last_telegram_iso,
        last_telegram_status,
        last_error,
    }
}

/// Checks current outbound public IPv4 with 2-source quorum + change confirmation,
/// persists state in `ledger`, creates an in-app notification on change, and dispatches
/// a Telegram alert naming the exact new IP when Telegram is connected and enabled.
pub async fn check_and_notify_ip_change(
    ledger: &LedgerDb,
    vault: &VaultManager,
    binance_rejected: bool,
    is_pipeline_test: bool,
) -> IpCheckOutcome {
    let now_iso = Utc::now().to_rfc3339();
    let utc_human = Utc::now().format("%Y-%m-%d %H:%M:%S UTC").to_string();

    let detected_ip = match detect_public_ipv4().await {
        Ok(ip) => ip,
        Err(err) => {
            let _ = ledger.set_meta("ip_monitor_last_check_iso", &now_iso);
            let _ = ledger.set_meta("ip_monitor_last_error", &err);
            return IpCheckOutcome {
                ok: false,
                ip_changed: false,
                alert_sent: false,
                message_id: None,
                detail: err,
                status: read_ip_monitor_status(ledger, vault),
            };
        }
    };

    let _ = ledger.set_meta("ip_monitor_last_check_iso", &now_iso);
    let _ = ledger.set_meta("ip_monitor_last_error", "");

    let enabled = ledger.get_meta("ip_monitor_enabled", "1") != "0";
    let prior_ip = ledger.get_meta("ip_monitor_current_ip", "");
    let whitelisted_ip = ledger.get_meta("ip_monitor_whitelisted_ip", "");
    let last_alerted_ip = ledger.get_meta("ip_monitor_last_alerted_ip", "");

    // First-ever detection: initialize baseline cleanly without false change alert.
    if prior_ip.is_empty() {
        let _ = ledger.set_meta("ip_monitor_current_ip", &detected_ip);
        if whitelisted_ip.is_empty() {
            let _ = ledger.set_meta("ip_monitor_whitelisted_ip", &detected_ip);
        }
        return IpCheckOutcome {
            ok: true,
            ip_changed: false,
            alert_sent: false,
            message_id: None,
            detail: format!("Detected baseline public IP {detected_ip}."),
            status: read_ip_monitor_status(ledger, vault),
        };
    }

    let mut changed = detected_ip != prior_ip;
    // Double-check unexpected background IP changes 3s apart so a transient VPN blip never spams.
    if changed && !binance_rejected && !is_pipeline_test {
        tokio::time::sleep(Duration::from_secs(3)).await;
        match detect_public_ipv4().await {
            Ok(confirm_ip) if confirm_ip == detected_ip => {}
            Ok(_) | Err(_) => {
                changed = false;
            }
        }
    }

    let prof = ledger.get_profile().unwrap_or_default();
    let env_label = if prof.account_environment == "live" {
        "Binance Official Spot"
    } else {
        "Binance Testnet"
    };

    if !changed {
        // If current public IP matches the whitelisted IP again, auto-clear any pending IP alert!
        if !whitelisted_ip.is_empty() && detected_ip == whitelisted_ip {
            let _ = ledger.set_meta("ip_monitor_needs_binance_update", "0");
            let _ = ledger.resolve_notifications_by_kind_pattern(
                "public_ip_changed",
                "ip_reconciled",
                &format!("Public IP ({detected_ip}) matches your whitelisted Binance API IP."),
                true,
            );
        }
        // Even if IP did not change since last check, if Binance returned -2015 and current IP
        // differs from whitelisted_ip and hasn't been alerted yet, send the reminder alert!
        if binance_rejected
            && !whitelisted_ip.is_empty()
            && detected_ip != whitelisted_ip
            && detected_ip != last_alerted_ip
            && enabled
        {
            if let Ok(Some((tok, cid, _))) = vault.get_telegram_credentials() {
                let text = format_ip_alert_message(
                    &whitelisted_ip,
                    &detected_ip,
                    env_label,
                    &utc_human,
                    false,
                    true,
                );
                match send_telegram_message(&tok, &cid, &text).await {
                    Ok(mid) => {
                        let _ = ledger.set_meta("ip_monitor_last_alerted_ip", &detected_ip);
                        let _ = ledger.set_meta("ip_monitor_last_telegram_iso", &now_iso);
                        let _ = ledger.set_meta("ip_monitor_last_telegram_status", "sent");
                        return IpCheckOutcome {
                            ok: true,
                            ip_changed: true,
                            alert_sent: true,
                            message_id: Some(mid),
                            detail: format!("Binance IP mismatch detected; sent Telegram alert with IP {detected_ip}."),
                            status: read_ip_monitor_status(ledger, vault),
                        };
                    }
                    Err(e) => {
                        let _ = ledger.set_meta("ip_monitor_last_telegram_status", &format!("error: {e}"));
                    }
                }
            }
        }
        return IpCheckOutcome {
            ok: true,
            ip_changed: false,
            alert_sent: false,
            message_id: None,
            detail: format!("Public IP unchanged ({detected_ip})."),
            status: read_ip_monitor_status(ledger, vault),
        };
    }

    // Confirmed IP change! Persist previous + new IP and raise in-app + Telegram alerts.
    let _ = ledger.set_meta("ip_monitor_previous_ip", &prior_ip);
    let _ = ledger.set_meta("ip_monitor_current_ip", &detected_ip);
    let _ = ledger.set_meta("ip_monitor_last_change_iso", &now_iso);
    let _ = ledger.set_meta("ip_monitor_needs_binance_update", "1");

    if !is_pipeline_test {
        let notif_msg = format!(
            "Your public IP changed from {prior_ip} to {detected_ip}. Update your trusted IP restriction in Binance API Management so Spot sync and trading continue smoothly."
        );
        let _ = ledger.upsert_active_notification(
            "public_ip_changed",
            "public_ip_changed",
            "warn",
            "Public IP changed: update Binance API whitelist",
            &notif_msg,
            true,
        );
    }

    let should_send_tg = (enabled || is_pipeline_test) && (is_pipeline_test || detected_ip != last_alerted_ip);
    let mut alert_sent = false;
    let mut message_id = None;
    let mut detail = format!("Public IP changed from {prior_ip} to {detected_ip}.");

    if should_send_tg {
        if let Ok(Some((tok, cid, _))) = vault.get_telegram_credentials() {
            let text = format_ip_alert_message(
                &prior_ip,
                &detected_ip,
                env_label,
                &utc_human,
                is_pipeline_test,
                binance_rejected,
            );
            match send_telegram_message(&tok, &cid, &text).await {
                Ok(mid) => {
                    alert_sent = true;
                    message_id = Some(mid);
                    let _ = ledger.set_meta("ip_monitor_last_alerted_ip", &detected_ip);
                    let _ = ledger.set_meta("ip_monitor_last_telegram_iso", &now_iso);
                    let _ = ledger.set_meta("ip_monitor_last_telegram_status", "sent");
                    detail = format!(
                        "Public IP changed from {prior_ip} to {detected_ip}; Telegram alert delivered."
                    );
                }
                Err(e) => {
                    let _ = ledger.set_meta("ip_monitor_last_telegram_status", &format!("error: {e}"));
                    let _ = ledger.set_meta("ip_monitor_last_error", &e);
                    detail = format!(
                        "Public IP changed from {prior_ip} to {detected_ip}, but Telegram delivery failed: {e}"
                    );
                }
            }
        } else {
            let _ = ledger.set_meta("ip_monitor_last_telegram_status", "not_configured");
        }
    }

    IpCheckOutcome {
        ok: true,
        ip_changed: true,
        alert_sent,
        message_id,
        detail,
        status: read_ip_monitor_status(ledger, vault),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_ipv4_parser_rejects_private_loopback_and_html() {
        assert_eq!(parse_public_ipv4("94.200.12.34\n"), Some(Ipv4Addr::new(94, 200, 12, 34)));
        assert_eq!(parse_public_ipv4("127.0.0.1"), None);
        assert_eq!(parse_public_ipv4("10.0.0.5"), None);
        assert_eq!(parse_public_ipv4("192.168.1.1"), None);
        assert_eq!(parse_public_ipv4("100.64.1.2"), None);
        assert_eq!(parse_public_ipv4("<html>error</html>"), None);
    }

    #[test]
    fn ip_quorum_requires_two_agreeing_sources() {
        let a = Ipv4Addr::new(84, 12, 33, 44);
        let b = Ipv4Addr::new(91, 55, 66, 77);
        assert_eq!(resolve_ip_quorum(&[a]), None);
        assert_eq!(resolve_ip_quorum(&[a, b]), None);
        assert_eq!(resolve_ip_quorum(&[a, b, a]), Some(a));
    }

    #[test]
    fn telegram_validation_rejects_bot_self_chat_id() {
        assert!(validate_chat_id_against_bot(777001, "777001").is_err());
        assert!(validate_chat_id_against_bot(777001, "abc").is_err());
        assert!(validate_chat_id_against_bot(777001, "987654321").is_ok());
        assert_eq!(mask_chat_id("987654321"), "****4321");
        assert_eq!(mask_chat_id("1234"), "****");
        assert_eq!(mask_chat_id(""), "");
    }

    #[test]
    fn alert_message_contains_new_ip_and_zero_em_dashes() {
        let msg = format_ip_alert_message(
            "198.51.100.24",
            "84.12.33.44",
            "Binance Official Spot",
            "2026-12-09 20:00:00 UTC",
            false,
            false,
        );
        assert!(msg.contains("198.51.100.24"));
        assert!(msg.contains("84.12.33.44"));
        assert!(msg.contains("API Management"));
        assert!(!msg.contains('\u{2014}'), "em-dash forbidden in user-facing alert copy");
    }
}
