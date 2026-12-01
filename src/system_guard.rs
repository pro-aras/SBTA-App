//! Cross-platform OS-level Device Continuity & Self-Healing Network Engine.
//!
//! Zero hardcoded hardware or driver assumptions:
//! - Keep Computer Awake uses native OS sleep inhibitors (`systemd-inhibit` on Linux,
//!   `SetThreadExecutionState` on Windows, `caffeinate` on macOS) tied to SBTA's process lifetime.
//! - Auto Network Recovery dynamically discovers the host OS, active physical network
//!   interfaces, kernel drivers, and network manager stack at runtime, then runs a
//!   graduated zero-reboot self-healing ladder when connectivity drops.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedNetworkAdapter {
    pub interface: String,
    pub state: String,
    pub driver: String,
    pub manager: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemReliabilityStatus {
    pub os: String,
    pub keep_awake_enabled: bool,
    pub keep_awake_active: bool,
    pub keep_awake_mechanism: String,
    pub host_sleep_disabled: bool,
    pub auto_net_refresh_enabled: bool,
    pub network_state: String,
    pub adapters: Vec<DetectedNetworkAdapter>,
    pub network_manager: String,
    pub host_driver_watchdog_detected: bool,
    pub driver_elevation_needed: bool,
    pub consecutive_failures: u32,
    pub recoveries_completed: u32,
    pub last_probe_iso: String,
    pub last_ok_iso: String,
    pub last_recovery_iso: String,
    pub last_action: String,
}

struct GuardInner {
    keep_awake_enabled: bool,
    keep_awake_active: bool,
    keep_awake_mechanism: String,
    inhibitor_child: Option<Child>,
    auto_net_refresh_enabled: bool,
    network_state: String,
    adapters: Vec<DetectedNetworkAdapter>,
    network_manager: String,
    host_sleep_disabled: bool,
    host_driver_watchdog_detected: bool,
    driver_elevation_needed: bool,
    consecutive_failures: u32,
    recoveries_completed: u32,
    last_probe_iso: String,
    last_ok_iso: String,
    last_recovery_iso: String,
    last_action: String,
}

#[derive(Clone)]
pub struct SystemGuard {
    inner: Arc<Mutex<GuardInner>>,
    http: Arc<Mutex<reqwest::Client>>,
}

impl Drop for GuardInner {
    fn drop(&mut self) {
        if let Some(mut child) = self.inhibitor_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn build_probe_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .pool_idle_timeout(Duration::from_secs(15))
        .user_agent("SBTA-Reliability-Guard/3.1")
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

impl SystemGuard {
    pub fn new(keep_awake_enabled: bool, auto_net_refresh_enabled: bool) -> Self {
        let (adapters, network_manager, host_driver_watchdog_detected) = discover_network_stack();
        let host_sleep_disabled = detect_host_sleep_disabled();
        let guard = Self {
            inner: Arc::new(Mutex::new(GuardInner {
                keep_awake_enabled: false,
                keep_awake_active: false,
                keep_awake_mechanism: "Inactive".to_string(),
                inhibitor_child: None,
                auto_net_refresh_enabled,
                network_state: "online".to_string(),
                adapters,
                network_manager,
                host_sleep_disabled,
                host_driver_watchdog_detected,
                driver_elevation_needed: false,
                consecutive_failures: 0,
                recoveries_completed: 0,
                last_probe_iso: String::new(),
                last_ok_iso: String::new(),
                last_recovery_iso: String::new(),
                last_action: "Auto-discovered host network hardware".to_string(),
            })),
            http: Arc::new(Mutex::new(build_probe_client())),
        };
        guard.apply_preferences(keep_awake_enabled, auto_net_refresh_enabled);
        guard
    }

    pub fn apply_preferences(&self, keep_awake_enabled: bool, auto_net_refresh_enabled: bool) {
        let Ok(mut st) = self.inner.lock() else {
            return;
        };
        st.auto_net_refresh_enabled = auto_net_refresh_enabled;
        if st.keep_awake_enabled == keep_awake_enabled {
            // Ensure inhibitor child is still alive if enabled
            if keep_awake_enabled {
                let alive = st
                    .inhibitor_child
                    .as_mut()
                    .and_then(|c| c.try_wait().ok())
                    .map(|status| status.is_none())
                    .unwrap_or(false);
                if alive || st.host_sleep_disabled {
                    return;
                }
            } else {
                return;
            }
        }

        // Clean up any existing inhibitor child first
        if let Some(mut child) = st.inhibitor_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        st.keep_awake_enabled = keep_awake_enabled;

        if !keep_awake_enabled {
            st.keep_awake_active = false;
            st.keep_awake_mechanism = if st.host_sleep_disabled {
                "App toggle off (system sleep already disabled on this computer)".to_string()
            } else {
                "Off (standard OS power management)".to_string()
            };
            return;
        }

        match spawn_keep_awake_inhibitor() {
            Ok((child, mech)) => {
                st.inhibitor_child = Some(child);
                st.keep_awake_active = true;
                st.keep_awake_mechanism = if st.host_sleep_disabled {
                    format!("{mech} + host always-on")
                } else {
                    mech
                };
            }
            Err(reason) => {
                st.keep_awake_active = st.host_sleep_disabled;
                st.keep_awake_mechanism = if st.host_sleep_disabled {
                    "Host system always-on active".to_string()
                } else {
                    format!("Unavailable ({reason})")
                };
            }
        }
    }

    pub fn status(&self) -> SystemReliabilityStatus {
        let Ok(mut st) = self.inner.lock() else {
            return SystemReliabilityStatus {
                os: current_os_label().to_string(),
                keep_awake_enabled: false,
                keep_awake_active: false,
                keep_awake_mechanism: "Unavailable".to_string(),
                host_sleep_disabled: false,
                auto_net_refresh_enabled: false,
                network_state: "unknown".to_string(),
                adapters: Vec::new(),
                network_manager: "unknown".to_string(),
                host_driver_watchdog_detected: false,
                driver_elevation_needed: false,
                consecutive_failures: 0,
                recoveries_completed: 0,
                last_probe_iso: String::new(),
                last_ok_iso: String::new(),
                last_recovery_iso: String::new(),
                last_action: "Lock error".to_string(),
            };
        };

        // Re-check child liveness cleanly
        if st.keep_awake_enabled {
            if let Some(child) = st.inhibitor_child.as_mut() {
                if let Ok(Some(_)) = child.try_wait() {
                    st.inhibitor_child = None;
                    st.keep_awake_active = st.host_sleep_disabled;
                }
            }
        }

        SystemReliabilityStatus {
            os: current_os_label().to_string(),
            keep_awake_enabled: st.keep_awake_enabled,
            keep_awake_active: st.keep_awake_active,
            keep_awake_mechanism: st.keep_awake_mechanism.clone(),
            host_sleep_disabled: st.host_sleep_disabled,
            auto_net_refresh_enabled: st.auto_net_refresh_enabled,
            network_state: st.network_state.clone(),
            adapters: st.adapters.clone(),
            network_manager: st.network_manager.clone(),
            host_driver_watchdog_detected: st.host_driver_watchdog_detected,
            driver_elevation_needed: st.driver_elevation_needed,
            consecutive_failures: st.consecutive_failures,
            recoveries_completed: st.recoveries_completed,
            last_probe_iso: st.last_probe_iso.clone(),
            last_ok_iso: st.last_ok_iso.clone(),
            last_recovery_iso: st.last_recovery_iso.clone(),
            last_action: st.last_action.clone(),
        }
    }

    pub fn rebuild_http_pool(&self) {
        if let Ok(mut guard) = self.http.lock() {
            *guard = build_probe_client();
        }
    }

    /// Runs a live connectivity probe and, when enabled or forced, executes the graduated
    /// zero-reboot recovery ladder for the auto-discovered network hardware.
    /// Returns `Some(message)` whenever an actual recovery/refresh event occurs.
    pub async fn probe_and_heal(&self, force_refresh: bool) -> (SystemReliabilityStatus, Option<String>) {
        let auto_enabled = self
            .inner
            .lock()
            .map(|s| s.auto_net_refresh_enabled)
            .unwrap_or(false);

        if force_refresh {
            self.rebuild_http_pool();
        }

        let (raw_ok, dns_ok) = self.check_connectivity().await;
        let now = Utc::now().to_rfc3339();
        let (adapters, manager, host_wd) = tokio::task::spawn_blocking(discover_network_stack)
            .await
            .unwrap_or_else(|_| (Vec::new(), "auto".to_string(), false));

        if raw_ok && dns_ok && !force_refresh {
            let recovered_note = if let Ok(mut st) = self.inner.lock() {
                let prev_fails = st.consecutive_failures;
                st.adapters = adapters;
                st.network_manager = manager;
                st.host_driver_watchdog_detected = host_wd;
                st.last_probe_iso = now.clone();
                st.last_ok_iso = now.clone();
                st.consecutive_failures = 0;
                st.driver_elevation_needed = false;
                st.network_state = "online".to_string();
                if prev_fails > 0 {
                    st.recoveries_completed = st.recoveries_completed.saturating_add(1);
                    st.last_recovery_iso = now;
                    st.last_action = format!(
                        "Connection restored cleanly after {prev_fails} failed check(s)"
                    );
                    Some(st.last_action.clone())
                } else {
                    st.last_action = "Connection healthy (IP + DNS + Binance reachable)".to_string();
                    None
                }
            } else {
                None
            };
            return (self.status(), recovered_note);
        }

        // Update discovery + failure counters
        let (fails, primary_iface, primary_driver) = {
            let Ok(mut st) = self.inner.lock() else {
                return (self.status(), None);
            };
            st.adapters = adapters.clone();
            st.network_manager = manager.clone();
            st.host_driver_watchdog_detected = host_wd;
            st.last_probe_iso = now.clone();
            if !(raw_ok && dns_ok) {
                st.consecutive_failures = st.consecutive_failures.saturating_add(1);
                st.network_state = if raw_ok && !dns_ok {
                    "dns_degraded".to_string()
                } else {
                    "offline".to_string()
                };
            }
            let first = st.adapters.first().cloned();
            (
                st.consecutive_failures,
                first.as_ref().map(|a| a.interface.clone()).unwrap_or_default(),
                first.as_ref().map(|a| a.driver.clone()).unwrap_or_default(),
            )
        };

        if !auto_enabled && !force_refresh {
            if let Ok(mut st) = self.inner.lock() {
                st.last_action = "Connectivity issue detected (Auto Network Recovery is off)".to_string();
            }
            return (self.status(), None);
        }

        // Stage 1: Rebuild local HTTP/TLS connection pool (zero privilege, universal)
        self.rebuild_http_pool();

        // Stage 2: OS Network Stack soft-refresh using auto-discovered interface (fail >= 2 or manual refresh)
        let action_note = if force_refresh || fails >= 2 {
            let iface_cl = primary_iface.clone();
            let drv_cl = primary_driver.clone();
            let dns_only = raw_ok && !dns_ok;
            let stage_result = tokio::task::spawn_blocking(move || {
                run_os_network_soft_refresh(&iface_cl, &drv_cl, dns_only, fails)
            })
            .await
            .unwrap_or_else(|_| ("HTTP connection pool rebuilt".to_string(), false));

            // Re-probe immediately after soft-refresh
            let (raw2, dns2) = self.check_connectivity().await;
            let now2 = Utc::now().to_rfc3339();
            if let Ok(mut st) = self.inner.lock() {
                st.last_probe_iso = now2.clone();
                if raw2 && dns2 {
                    st.network_state = "online".to_string();
                    st.consecutive_failures = 0;
                    st.driver_elevation_needed = false;
                    st.recoveries_completed = st.recoveries_completed.saturating_add(1);
                    st.last_ok_iso = now2.clone();
                    st.last_recovery_iso = now2;
                    st.last_action = format!("Refreshed cleanly ({})", stage_result.0);
                    Some(st.last_action.clone())
                } else {
                    st.driver_elevation_needed = stage_result.1 && !st.host_driver_watchdog_detected;
                    st.last_action = if fails >= 5 && st.host_driver_watchdog_detected {
                        format!(
                            "Soft refresh attempted ({}); host driver watchdog handles {} reload without reboot",
                            stage_result.0,
                            if primary_driver.is_empty() { "NIC" } else { &primary_driver }
                        )
                    } else if st.driver_elevation_needed {
                        format!(
                            "Soft refresh attempted ({}); deep hardware driver reset for {} requires OS administrator approval",
                            stage_result.0,
                            if primary_driver.is_empty() { "your network adapter" } else { &primary_driver }
                        )
                    } else {
                        format!("Recovery step executed: {}", stage_result.0)
                    };
                    Some(st.last_action.clone())
                }
            } else {
                None
            }
        } else {
            if let Ok(mut st) = self.inner.lock() {
                st.last_action =
                    "Stage 1 recovery: rebuilt connection pool and queued OS network check".to_string();
            }
            None
        };

        (self.status(), action_note)
    }

    async fn check_connectivity(&self) -> (bool, bool) {
        let client = self
            .http
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| build_probe_client());

        let raw_ok = client
            .get("https://1.1.1.1/cdn-cgi/trace")
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
            || client
                .get("http://8.8.8.8")
                .send()
                .await
                .is_ok();

        let dns_ok = client
            .get("https://api.binance.com/api/v3/ping")
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
            || client
                .get("https://cloudflare.com/cdn-cgi/trace")
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false);

        (raw_ok, dns_ok)
    }
}

fn current_os_label() -> &'static str {
    #[cfg(target_os = "linux")]
    {
        "Linux"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS"
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        "Desktop OS"
    }
}

fn detect_host_sleep_disabled() -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(target) = std::fs::read_link("/etc/systemd/system/sleep.target") {
            return target.to_string_lossy() == "/dev/null";
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn spawn_keep_awake_inhibitor() -> Result<(Child, String), String> {
    #[cfg(target_os = "linux")]
    {
        let child = Command::new("systemd-inhibit")
            .args([
                "--what=idle:sleep",
                "--mode=block",
                "--who=SBTA",
                "--why=SBTA active portfolio monitoring",
                "cat",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("systemd-inhibit: {e}"))?;
        Ok((child, "Active (OS sleep inhibitor)".to_string()))
    }
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let child = Command::new("caffeinate")
            .args(["-di", "-w", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("caffeinate: {e}"))?;
        Ok((child, "Active (macOS caffeinate)".to_string()))
    }
    #[cfg(target_os = "windows")]
    {
        // Safe child helper calling standard Win32 SetThreadExecutionState until stdin closes.
        let ps_script = "$sig='[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint esFlags);'; $t=Add-Type -MemberDefinition $sig -Name 'SbtaAwake' -Namespace 'Win32' -PassThru; $t::SetThreadExecutionState(0x80000003) | Out-Null; [Console]::In.ReadLine() | Out-Null; $t::SetThreadExecutionState(0x80000000) | Out-Null";
        let child = Command::new("powershell")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Windows power API: {e}"))?;
        Ok((child, "Active (Windows execution state)".to_string()))
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        Err("unsupported platform".to_string())
    }
}

fn discover_network_stack() -> (Vec<DetectedNetworkAdapter>, String, bool) {
    #[cfg(target_os = "linux")]
    {
        let manager = if command_exists("nmcli") {
            "NetworkManager".to_string()
        } else if command_exists("networkctl") {
            "systemd-networkd".to_string()
        } else {
            "Linux Kernel Network".to_string()
        };

        let host_watchdog = std::path::Path::new("/etc/systemd/system/net-watchdog.service").exists()
            || std::path::Path::new("/etc/systemd/system/sbta-net-heal.service").exists();

        let mut adapters: Vec<DetectedNetworkAdapter> = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if is_virtual_linux_iface(&name) {
                    continue;
                }
                let path = entry.path();
                let driver_link = path.join("device").join("driver");
                if !driver_link.exists() {
                    continue;
                }
                let driver = std::fs::canonicalize(&driver_link)
                    .ok()
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                    .unwrap_or_else(|| "generic".to_string());
                let state = std::fs::read_to_string(path.join("operstate"))
                    .unwrap_or_else(|_| "unknown".to_string())
                    .trim()
                    .to_string();
                adapters.push(DetectedNetworkAdapter {
                    interface: name,
                    state,
                    driver,
                    manager: manager.clone(),
                });
            }
        }
        // Sort active ("up") adapters first
        adapters.sort_by(|a, b| {
            let a_up = if a.state == "up" { 0 } else { 1 };
            let b_up = if b.state == "up" { 0 } else { 1 };
            a_up.cmp(&b_up).then_with(|| a.interface.cmp(&b.interface))
        });
        (adapters, manager, host_watchdog)
    }
    #[cfg(target_os = "windows")]
    {
        let mut adapters = Vec::new();
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                "Get-NetAdapter | Where-Object {$_.HardwareInterface -eq $true} | Select-Object -First 4 Name,Status,DriverFileName | ConvertTo-Json -Compress",
            ])
            .output()
        {
            if let Ok(text) = String::from_utf8(out.stdout) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(text.trim()) {
                    let list = if let Some(arr) = val.as_array() {
                        arr.clone()
                    } else if val.is_object() {
                        vec![val]
                    } else {
                        Vec::new()
                    };
                    for item in list {
                        let name = item.get("Name").and_then(|v| v.as_str()).unwrap_or("Adapter").to_string();
                        let state = item.get("Status").and_then(|v| v.as_str()).unwrap_or("Unknown").to_lowercase();
                        let driver = item.get("DriverFileName").and_then(|v| v.as_str()).unwrap_or("auto").to_string();
                        adapters.push(DetectedNetworkAdapter {
                            interface: name,
                            state,
                            driver,
                            manager: "Windows NetAdapter".to_string(),
                        });
                    }
                }
            }
        }
        (adapters, "Windows NetAdapter".to_string(), false)
    }
    #[cfg(target_os = "macos")]
    {
        let mut adapters = Vec::new();
        if let Ok(out) = Command::new("networksetup")
            .args(["-listallhardwareports"])
            .output()
        {
            if let Ok(text) = String::from_utf8(out.stdout) {
                let mut cur_port = String::new();
                for line in text.lines() {
                    if let Some(rest) = line.strip_prefix("Hardware Port:") {
                        cur_port = rest.trim().to_string();
                    } else if let Some(rest) = line.strip_prefix("Device:") {
                        let dev = rest.trim().to_string();
                        if !dev.is_empty() && !cur_port.is_empty() {
                            adapters.push(DetectedNetworkAdapter {
                                interface: dev,
                                state: "detected".to_string(),
                                driver: cur_port.clone(),
                                manager: "macOS networksetup".to_string(),
                            });
                        }
                    }
                }
            }
        }
        (adapters, "macOS networksetup".to_string(), false)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        (Vec::new(), "Unknown".to_string(), false)
    }
}

#[cfg(target_os = "linux")]
fn is_virtual_linux_iface(name: &str) -> bool {
    name == "lo"
        || name.starts_with("docker")
        || name.starts_with("veth")
        || name.starts_with("br-")
        || name.starts_with("virbr")
        || name.starts_with("cni")
        || name.starts_with("flannel")
        || name.starts_with("podman")
        || name.starts_with("tailscale")
        || name.starts_with("wg")
        || name.starts_with("tun")
        || name.starts_with("tap")
}

#[cfg(target_os = "linux")]
fn command_exists(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Runs non-destructive OS-level network refresh using auto-discovered interface info.
/// Returns `(human_action_note, elevation_needed_for_driver_reset)`.
fn run_os_network_soft_refresh(
    iface: &str,
    driver: &str,
    dns_only: bool,
    consecutive_fails: u32,
) -> (String, bool) {
    #[cfg(target_os = "linux")]
    {
        let mut steps: Vec<String> = Vec::new();
        if command_exists("resolvectl") {
            let _ = Command::new("resolvectl")
                .arg("flush-caches")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            steps.push("DNS cache flushed".to_string());
        }
        if !dns_only && command_exists("nmcli") {
            if !iface.is_empty() {
                let ok = Command::new("nmcli")
                    .args(["device", "reapply", iface])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                if ok {
                    steps.push(format!("NetworkManager reapplied {iface}"));
                } else {
                    let _ = Command::new("nmcli")
                        .args(["device", "connect", iface])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    steps.push(format!("NetworkManager reconnected {iface}"));
                }
            }
        }
        if steps.is_empty() {
            steps.push("HTTP/TLS connection pool refreshed".to_string());
        }
        let need_elev = consecutive_fails >= 5 && !driver.is_empty();
        (steps.join("; "), need_elev)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("ipconfig").arg("/flushdns").status();
        let mut msg = "Windows DNS flushed".to_string();
        if !dns_only {
            let _ = Command::new("ipconfig").arg("/renew").status();
            msg.push_str(" & IP renewed");
        }
        let need_elev = consecutive_fails >= 5 && !iface.is_empty();
        let _ = driver;
        (msg, need_elev)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("dscacheutil").arg("-flushcache").status();
        let mut msg = "macOS DNS cache flushed".to_string();
        if !dns_only && !iface.is_empty() && driver.to_ascii_lowercase().contains("wi-fi") {
            let _ = Command::new("networksetup")
                .args(["-setairportpower", iface, "off"])
                .status();
            let _ = Command::new("networksetup")
                .args(["-setairportpower", iface, "on"])
                .status();
            msg.push_str(&format!(" & Wi-Fi ({iface}) cycled"));
        }
        (msg, false)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = (iface, driver, dns_only, consecutive_fails);
        ("Connection pool refreshed".to_string(), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_guard_discovers_os_and_toggles_cleanly() {
        let guard = SystemGuard::new(false, true);
        let st = guard.status();
        assert!(!st.os.is_empty());
        assert!(!st.keep_awake_enabled);
        assert!(st.auto_net_refresh_enabled);

        guard.apply_preferences(true, true);
        let st2 = guard.status();
        assert!(st2.keep_awake_enabled);

        guard.apply_preferences(false, false);
        let st3 = guard.status();
        assert!(!st3.keep_awake_enabled);
        assert!(!st3.auto_net_refresh_enabled);
    }
}
