#![forbid(unsafe_code)]
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

use sbta_app::brain::BrainEngine;
use sbta_app::ledger::LedgerDb;
use sbta_app::server::{build_router, AppState};
use sbta_app::testnet_lab::TestnetLab;
use sbta_app::updater::{
    apply_verified_update, cli_sign_manifest, ApplyUpdateRequest, APP_VERSION,
};
use sbta_app::vault::VaultManager;
use sbta_app::window::launch_native_window;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc;
use tokio::net::TcpListener;

const DEFAULT_PORT: u16 = 8795;

struct CliArgs {
    show_version: bool,
    headless: bool,
    testnet_daemon: bool,
    testnet_once: bool,
    port: Option<u16>,
    apply_update_sim: bool,
    sign_manifest: Option<(PathBuf, PathBuf)>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut out = CliArgs {
        show_version: false,
        headless: false,
        testnet_daemon: false,
        testnet_once: false,
        port: None,
        apply_update_sim: false,
        sign_manifest: None,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" | "-V" => out.show_version = true,
            "--headless" => out.headless = true,
            "--testnet-daemon" => out.testnet_daemon = true,
            "--testnet-once" => out.testnet_once = true,
            "--apply-update-sim" => out.apply_update_sim = true,
            "--port" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--port requires a numeric port argument".to_string())?;
                let parsed: u16 = raw
                    .parse()
                    .map_err(|_| format!("invalid --port value: {raw}"))?;
                out.port = Some(parsed);
            }
            "--sign-manifest" => {
                let inp = args
                    .next()
                    .ok_or_else(|| "--sign-manifest requires <in.json> <out.json>".to_string())?;
                let outp = args
                    .next()
                    .ok_or_else(|| "--sign-manifest requires <in.json> <out.json>".to_string())?;
                out.sign_manifest = Some((PathBuf::from(inp), PathBuf::from(outp)));
            }
            "--help" | "-h" => {
                println!(
                    "sbta-live {APP_VERSION}\n\
                     Usage: sbta-live [--version] [--headless] [--port <port>] [--testnet-daemon] [--testnet-once] [--apply-update-sim]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unrecognized argument: {other}")),
        }
    }
    Ok(out)
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    if cli.show_version {
        println!("sbta-live {APP_VERSION}");
        return ExitCode::SUCCESS;
    }

    if let Some((inp, outp)) = cli.sign_manifest {
        let seed_hex = match std::env::var("SBTA_SIGN_SEED_HEX")
            .or_else(|_| std::env::var("SHARIAH_SIGN_SEED_HEX"))
        {
            Ok(s) if !s.trim().is_empty() => s,
            _ => {
                eprintln!("error: SBTA_SIGN_SEED_HEX environment variable is required");
                return ExitCode::from(2);
            }
        };
        if let Err(e) = cli_sign_manifest(&inp, &outp, &seed_hex) {
            eprintln!("sign-manifest failed: {e}");
            return ExitCode::from(1);
        }
        println!("Signed manifest written to {}", outp.display());
        return ExitCode::SUCCESS;
    }

    let vault = match VaultManager::open_default() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("vault initialization failed: {e}");
            return ExitCode::from(1);
        }
    };
    let ledger = match LedgerDb::open(vault.vault_dir()) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ledger initialization failed: {e}");
            return ExitCode::from(1);
        }
    };

    if cli.apply_update_sim {
        let res = match apply_verified_update(
            &ApplyUpdateRequest {
                simulate: true,
                target_version: Some("3.0.1".to_string()),
                staged_binary_path: None,
            },
            &ledger,
            &vault,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("update simulation failed: {e}");
                return ExitCode::from(1);
            }
        };
        if let Ok(json_str) = serde_json::to_string_pretty(&res) {
            println!("{json_str}");
        }
        return if res.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if cli.testnet_once || cli.testnet_daemon {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                eprintln!("failed starting tokio runtime: {e}");
                return ExitCode::from(1);
            }
        };
        return rt.block_on(async move {
            let lab = match TestnetLab::open(vault.vault_dir()) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("testnet lab init failed: {e}");
                    return ExitCode::from(1);
                }
            };
            let brain = BrainEngine::new();
            let interval_secs: u64 = std::env::var("SBTA_TESTNET_CYCLE_SECS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(900)
                .clamp(60, 3600);
            let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
            tokio::spawn(async move {
                shutdown_signal().await;
                let _ = stop_tx.send(());
            });
            loop {
                match lab.run_cycle(&ledger, &vault, &brain).await {
                    Ok(st) => {
                        println!(
                            "[sbta-testnet] cycle={} gen={} model={} backend={} evolving=${:.2} ({:+.2}%, pos={}, trades={}) | frozen=${:.2} ({:+.2}%) | btc={:+.2}%",
                            st.cycles_completed,
                            st.evolution_generation,
                            st.model_loaded,
                            st.execution_backend,
                            st.evolving.equity_usd,
                            st.evolving.return_pct,
                            st.evolving.open_positions,
                            st.evolving.total_trades,
                            st.frozen_twin.equity_usd,
                            st.frozen_twin.return_pct,
                            st.btc_buy_hold_return_pct
                        );
                    }
                    Err(e) => eprintln!("[sbta-testnet] cycle error: {e}"),
                }
                if cli.testnet_once {
                    break;
                }
                tokio::select! {
                    _ = &mut stop_rx => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(interval_secs)) => {}
                }
            }
            ExitCode::SUCCESS
        });
    }

    let requested_port = cli.port.unwrap_or(DEFAULT_PORT);
    let pin_port = cli.port.is_some();

    if cli.headless {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                eprintln!("failed starting tokio runtime: {e}");
                return ExitCode::from(1);
            }
        };
        return rt.block_on(async move {
            let listener = match bind_loopback(requested_port, pin_port).await {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let bound_port = match listener.local_addr() {
                Ok(a) => a.port(),
                Err(e) => {
                    eprintln!("failed reading bound local_addr: {e}");
                    return ExitCode::from(1);
                }
            };
            let state = AppState::new(bound_port, vault, ledger);
            let app = build_router(state);
            println!("SBTA v{APP_VERSION} listening on http://127.0.0.1:{bound_port}/");
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
            {
                eprintln!("server error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        });
    }

    // GUI mode: run Axum loopback server on a background Tokio thread so the
    // native GTK/WebKitGTK (tao + wry) EventLoop owns the main OS thread.
    let (tx_ready, rx_ready) = mpsc::channel::<Result<String, String>>();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                let _ = tx_ready.send(Err(format!("tokio runtime failed: {e}")));
                return;
            }
        };
        rt.block_on(async move {
            let listener = match bind_loopback(requested_port, pin_port).await {
                Ok(l) => l,
                Err(e) => {
                    let _ = tx_ready.send(Err(e));
                    return;
                }
            };
            let bound_port = match listener.local_addr() {
                Ok(a) => a.port(),
                Err(e) => {
                    let _ = tx_ready.send(Err(format!("local_addr failed: {e}")));
                    return;
                }
            };
            let state = AppState::new(bound_port, vault, ledger);
            let app = build_router(state);
            let url = format!("http://127.0.0.1:{bound_port}/");
            println!("SBTA v{APP_VERSION} listening on {url}");
            let _ = tx_ready.send(Ok(url));
            let _ = axum::serve(listener, app).await;
        });
    });

    let url = match rx_ready.recv() {
        Ok(Ok(u)) => u,
        Ok(Err(e)) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
        Err(_) => {
            eprintln!("server thread terminated before binding");
            return ExitCode::from(1);
        }
    };

    match launch_native_window(&url, "SBTA") {
        Ok(backend) => {
            println!("Native window closed cleanly (backend: {backend}).");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(1)
        }
    }
}

async fn bind_loopback(requested_port: u16, pin_port: bool) -> Result<TcpListener, String> {
    match TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], requested_port))).await {
        Ok(l) => Ok(l),
        Err(e) if !pin_port => {
            eprintln!("port {requested_port} busy ({e}), binding ephemeral loopback port...");
            TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                .await
                .map_err(|e2| format!("failed binding loopback socket: {e2}"))
        }
        Err(e) => Err(format!("failed binding 127.0.0.1:{requested_port}: {e}")),
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
