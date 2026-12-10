#![forbid(unsafe_code)]
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

use sbta_app::ledger::LedgerDb;
use sbta_app::server::{build_router, AppState};
use sbta_app::updater::{
    cli_sign_manifest, run_isolated_update_simulation, APP_VERSION,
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
    port: Option<u16>,
    apply_update_sim: bool,
    sign_manifest: Option<(PathBuf, PathBuf)>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut out = CliArgs {
        show_version: false,
        headless: false,
        port: None,
        apply_update_sim: false,
        sign_manifest: None,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" | "-V" => out.show_version = true,
            "--headless" => out.headless = true,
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
                     Usage: sbta-live [--version] [--headless] [--port <port>] [--apply-update-sim]"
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

    if cli.apply_update_sim {
        // Always run update simulation strictly inside an isolated temporary directory,
        // never opening or mutating the user's real vault or ledger.sqlite3.
        let res = match run_isolated_update_simulation(Some("3.0.1")) {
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

    let requested_port = cli.port.unwrap_or(DEFAULT_PORT);
    let pin_port = cli.port.is_some();

    if cli.headless {
        let rt = match build_sbta_runtime() {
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
    let (tx_ready, rx_ready) = mpsc::channel::<Result<(String, String), String>>();
    std::thread::spawn(move || {
        let rt = match build_sbta_runtime() {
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
            let session_token = state.session_token().to_string();
            let app = build_router(state);
            let url = format!("http://127.0.0.1:{bound_port}/");
            println!("SBTA v{APP_VERSION} listening on {url}");
            let _ = tx_ready.send(Ok((url, session_token)));
            let _ = axum::serve(listener, app).await;
        });
    });

    let (url, session_token) = match rx_ready.recv() {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
        Err(_) => {
            eprintln!("server thread terminated before binding");
            return ExitCode::from(1);
        }
    };

    match launch_native_window(&url, "SBTA", &session_token) {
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

fn build_sbta_runtime() -> Result<tokio::runtime::Runtime, std::io::Error> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .max_blocking_threads(2)
        .thread_keep_alive(std::time::Duration::from_secs(3_600))
        .enable_all()
        .build()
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
