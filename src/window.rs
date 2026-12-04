//! Pure-Rust Native Desktop Window Shell (`tao` + `wry` / WebKitGTK).
//!
//! - Sets genuine Wayland/X11 `app_id = "sbta-live"` so GNOME/Linux docks display
//!   the original SBTA PNG icon rather than a generic Chrome gear fallback.
//! - Enables genuine RGBA window + WebView transparency (`with_transparent(true)` +
//!   transparent GTK shell CSS) so unmaximized floating windows render crisp 16px
//!   Apple-HIG rounded corners with zero sharp square edges on Wayland/X11.
//! - Uses a borderless window (`decorations = false`) paired with our unified
//!   Apple-HIG custom title bar and 8-direction invisible edge/corner resize handles
//!   wired via `window.ipc.postMessage(...)`:
//!   - `drag`, `minimize`, `toggle_maximize`, `close`, `sync_window_state`, `open:<url>`
//!   - `resize:n`, `resize:s`, `resize:e`, `resize:w`,
//!     `resize:ne`, `resize:nw`, `resize:se`, `resize:sw`
//! - Notifies JS on every maximize/unmaximize/tile state transition and page load via
//!   `window.__sbtaSetMaximized && window.__sbtaSetMaximized(true/false)`.
//! - Must be invoked on the main OS thread (required by GTK/Wayland/macOS).

use crate::server::EMBEDDED_LOGO_PNG;
use std::io::Cursor;
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::{Icon, ResizeDirection, Window, WindowBuilder},
};
use wry::{PageLoadEvent, WebView, WebViewBuilder};

#[cfg(target_os = "linux")]
use gtk::prelude::*;
#[cfg(target_os = "linux")]
use tao::platform::unix::WindowExtUnix;
#[cfg(target_os = "linux")]
use wry::WebViewBuilderExtUnix;

#[cfg(target_os = "linux")]
const TRANSPARENT_SHELL_CSS: &str = "\
window.sbta-transparent-shell, \
window.sbta-transparent-shell.background, \
box.sbta-transparent-shell { \
    background-color: transparent; \
    background-image: none; \
    box-shadow: none; \
    border: none; \
}";

#[derive(Debug, Clone, PartialEq, Eq)]
enum WindowCommand {
    Drag,
    Resize(ResizeDirection),
    Minimize,
    ToggleMaximize,
    SyncWindowState,
    MaximizeStateChanged(bool),
    Close,
    OpenExternal(String),
}

fn parse_window_command(raw: &str) -> Option<WindowCommand> {
    let msg = raw.trim();
    match msg {
        "drag" => Some(WindowCommand::Drag),
        "minimize" => Some(WindowCommand::Minimize),
        "toggle_maximize" => Some(WindowCommand::ToggleMaximize),
        "sync_window_state" | "query_maximized" => Some(WindowCommand::SyncWindowState),
        "close" => Some(WindowCommand::Close),
        "resize:n" => Some(WindowCommand::Resize(ResizeDirection::North)),
        "resize:s" => Some(WindowCommand::Resize(ResizeDirection::South)),
        "resize:e" => Some(WindowCommand::Resize(ResizeDirection::East)),
        "resize:w" => Some(WindowCommand::Resize(ResizeDirection::West)),
        "resize:ne" => Some(WindowCommand::Resize(ResizeDirection::NorthEast)),
        "resize:nw" => Some(WindowCommand::Resize(ResizeDirection::NorthWest)),
        "resize:se" => Some(WindowCommand::Resize(ResizeDirection::SouthEast)),
        "resize:sw" => Some(WindowCommand::Resize(ResizeDirection::SouthWest)),
        other => {
            let target = other.strip_prefix("open:")?.trim();
            if target.starts_with("https://") || target.starts_with("http://") {
                Some(WindowCommand::OpenExternal(target.to_string()))
            } else {
                None
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn gtk_state_is_maximized_or_snapped(state: gtk::gdk::WindowState) -> bool {
    state.contains(gtk::gdk::WindowState::MAXIMIZED)
        || state.contains(gtk::gdk::WindowState::FULLSCREEN)
        || state.contains(gtk::gdk::WindowState::TILED)
        || state.contains(gtk::gdk::WindowState::TOP_TILED)
        || state.contains(gtk::gdk::WindowState::BOTTOM_TILED)
        || state.contains(gtk::gdk::WindowState::LEFT_TILED)
        || state.contains(gtk::gdk::WindowState::RIGHT_TILED)
}

fn is_window_maximized_or_snapped(window: &Window) -> bool {
    if window.is_maximized() || window.fullscreen().is_some() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(gdk_win) = window.gtk_window().window() {
            if gtk_state_is_maximized_or_snapped(gdk_win.state()) {
                return true;
            }
        }
    }
    false
}

fn notify_maximized(webview: &WebView, maximized: bool) {
    let script = format!(
        "window.__SBTA_MAXIMIZED__ = {maximized}; window.__sbtaSetMaximized && window.__sbtaSetMaximized({maximized});"
    );
    let _ = webview.evaluate_script(&script);
}

#[cfg(target_os = "linux")]
fn configure_linux_transparent_shell(gtk_win: &gtk::ApplicationWindow, vbox: &gtk::Box) {
    if !gtk_win.is_realized() {
        if let Some(screen) = gtk::prelude::GtkWindowExt::screen(gtk_win) {
            if let Some(visual) = screen.rgba_visual() {
                gtk_win.set_visual(Some(&visual));
            }
        }
    }
    gtk_win.set_app_paintable(true);

    let win_ctx = gtk_win.style_context();
    win_ctx.add_class("sbta-transparent-shell");
    let box_ctx = vbox.style_context();
    box_ctx.add_class("sbta-transparent-shell");

    let provider = gtk::CssProvider::new();
    if provider.load_from_data(TRANSPARENT_SHELL_CSS.as_bytes()).is_ok() {
        win_ctx.add_provider(&provider, gtk::STYLE_PROVIDER_PRIORITY_USER);
        box_ctx.add_provider(&provider, gtk::STYLE_PROVIDER_PRIORITY_USER);
    }
}

fn decode_embedded_icon() -> Option<Icon> {
    let decoder = png::Decoder::new(Cursor::new(EMBEDDED_LOGO_PNG));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let raw = &buf[..info.buffer_size()];

    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in raw.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in raw.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => return None,
    };

    Icon::from_rgba(rgba, info.width, info.height).ok()
}

/// Launches the native SBTA desktop shell on the current (main) thread and runs until closed.
pub fn launch_native_window(url: &str, title: &str) -> Result<&'static str, String> {
    #[cfg(target_os = "linux")]
    {
        // Set GTK/Wayland prgname & application name BEFORE GTK/tao init so
        // GNOME Wayland binds `xdg_toplevel.app_id` -> `sbta-live.desktop`!
        gtk::glib::set_prgname(Some("sbta-live"));
        gtk::glib::set_application_name("SBTA");
    }

    let event_loop = EventLoopBuilder::<WindowCommand>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let mut wb = WindowBuilder::new()
        .with_title(title)
        .with_decorations(false)
        .with_transparent(true)
        .with_inner_size(LogicalSize::new(1380.0, 860.0))
        .with_min_inner_size(LogicalSize::new(900.0, 600.0))
        .with_resizable(true);

    if let Some(icon) = decode_embedded_icon() {
        wb = wb.with_window_icon(Some(icon));
    }

    let window = wb
        .build(&event_loop)
        .map_err(|e| format!("failed creating native SBTA window: {e}"))?;

    let ipc_proxy = proxy.clone();
    let load_proxy = proxy.clone();
    let builder = WebViewBuilder::new()
        .with_transparent(true)
        .with_url(url)
        .with_initialization_script(
            "window.__SBTA_NATIVE__ = true; window.__SBTA_MAXIMIZED__ = false;",
        )
        .with_on_page_load_handler(move |event, _url| {
            if matches!(event, PageLoadEvent::Finished) {
                let _ = load_proxy.send_event(WindowCommand::SyncWindowState);
            }
        })
        .with_ipc_handler(move |req| {
            if let Some(cmd) = parse_window_command(req.body()) {
                let _ = ipc_proxy.send_event(cmd);
            }
        });

    #[cfg(target_os = "linux")]
    let webview = {
        let gtk_win = window.gtk_window();
        let vbox = window
            .default_vbox()
            .ok_or_else(|| "GTK default_vbox unavailable on native window".to_string())?;
        configure_linux_transparent_shell(gtk_win, vbox);

        let state_proxy = proxy.clone();
        gtk_win.connect_window_state_event(move |_, event| {
            let is_max = gtk_state_is_maximized_or_snapped(event.new_window_state());
            let _ = state_proxy.send_event(WindowCommand::MaximizeStateChanged(is_max));
            gtk::glib::Propagation::Proceed
        });

        builder
            .build_gtk(vbox)
            .map_err(|e| format!("failed creating WebKitGTK webview: {e}"))?
    };

    #[cfg(not(target_os = "linux"))]
    let webview = builder
        .build(&window)
        .map_err(|e| format!("failed creating native webview: {e}"))?;

    let mut last_maximized = is_window_maximized_or_snapped(&window);

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                *control_flow = ControlFlow::Exit;
            }
            Event::WindowEvent {
                event: WindowEvent::Resized(_),
                ..
            } => {
                let is_max = is_window_maximized_or_snapped(&window);
                if is_max != last_maximized {
                    last_maximized = is_max;
                    notify_maximized(&webview, is_max);
                }
            }
            Event::UserEvent(cmd) => match cmd {
                WindowCommand::Drag => {
                    let _ = window.drag_window();
                }
                WindowCommand::Resize(direction) => {
                    if !is_window_maximized_or_snapped(&window) {
                        let _ = window.drag_resize_window(direction);
                    }
                }
                WindowCommand::Minimize => {
                    window.set_minimized(true);
                }
                WindowCommand::ToggleMaximize => {
                    let next = !window.is_maximized();
                    window.set_maximized(next);
                    if next != last_maximized {
                        last_maximized = next;
                        notify_maximized(&webview, next);
                    }
                }
                WindowCommand::SyncWindowState => {
                    last_maximized = is_window_maximized_or_snapped(&window);
                    notify_maximized(&webview, last_maximized);
                }
                WindowCommand::MaximizeStateChanged(is_max) => {
                    if is_max != last_maximized {
                        last_maximized = is_max;
                        notify_maximized(&webview, is_max);
                    }
                }
                WindowCommand::Close => {
                    *control_flow = ControlFlow::Exit;
                }
                WindowCommand::OpenExternal(target) => {
                    #[cfg(target_os = "windows")]
                    {
                        let mut cmd = std::process::Command::new("rundll32.exe");
                        cmd.args(["url.dll,FileProtocolHandler", &target]);
                        crate::system_guard::configure_no_window(&mut cmd);
                        let _ = cmd.spawn();
                    }
                    #[cfg(target_os = "macos")]
                    let _ = std::process::Command::new("open").arg(&target).spawn();
                    #[cfg(all(unix, not(target_os = "macos")))]
                    let _ = std::process::Command::new("xdg-open").arg(&target).spawn();
                }
            },
            _ => {}
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{parse_window_command, WindowCommand};
    use tao::window::ResizeDirection;

    #[test]
    fn parses_all_eight_resize_directions() {
        let cases = [
            ("resize:n", ResizeDirection::North),
            ("resize:s", ResizeDirection::South),
            ("resize:e", ResizeDirection::East),
            ("resize:w", ResizeDirection::West),
            ("resize:ne", ResizeDirection::NorthEast),
            ("resize:nw", ResizeDirection::NorthWest),
            ("resize:se", ResizeDirection::SouthEast),
            ("resize:sw", ResizeDirection::SouthWest),
        ];
        for (msg, expected) in cases {
            assert_eq!(parse_window_command(msg), Some(WindowCommand::Resize(expected)));
        }
    }

    #[test]
    fn parses_core_window_and_external_commands() {
        assert_eq!(parse_window_command("drag"), Some(WindowCommand::Drag));
        assert_eq!(parse_window_command("minimize"), Some(WindowCommand::Minimize));
        assert_eq!(
            parse_window_command("toggle_maximize"),
            Some(WindowCommand::ToggleMaximize)
        );
        assert_eq!(
            parse_window_command("sync_window_state"),
            Some(WindowCommand::SyncWindowState)
        );
        assert_eq!(parse_window_command("close"), Some(WindowCommand::Close));
        assert_eq!(
            parse_window_command("open:https://proaras.app"),
            Some(WindowCommand::OpenExternal("https://proaras.app".to_string()))
        );
        assert_eq!(parse_window_command("open:file:///etc/passwd"), None);
        assert_eq!(parse_window_command("resize:invalid"), None);
    }
}
