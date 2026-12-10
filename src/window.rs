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

#[cfg(target_os = "windows")]
use tao::dpi::PhysicalSize;
#[cfg(target_os = "windows")]
use tao::platform::windows::{IconExtWindows, WindowBuilderExtWindows};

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

fn downsample_rgba_half(src: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let dst_w = (width / 2).max(1);
    let dst_h = (height / 2).max(1);
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];

    for dy in 0..dst_h {
        let sy0 = dy * 2;
        let sy1 = (sy0 + 1).min(height - 1);
        for dx in 0..dst_w {
            let sx0 = dx * 2;
            let sx1 = (sx0 + 1).min(width - 1);

            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut r_pre = 0u32;
            let mut g_pre = 0u32;
            let mut b_pre = 0u32;
            let mut a_sum = 0u32;

            for (sx, sy) in coords {
                let idx = ((sy * width + sx) * 4) as usize;
                let a = u32::from(src[idx + 3]);
                r_pre += u32::from(src[idx]) * a;
                g_pre += u32::from(src[idx + 1]) * a;
                b_pre += u32::from(src[idx + 2]) * a;
                a_sum += a;
            }

            let out_idx = ((dy * dst_w + dx) * 4) as usize;
            if a_sum == 0 {
                out[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
            } else {
                let half = a_sum / 2;
                out[out_idx] = ((r_pre + half) / a_sum).min(255) as u8;
                out[out_idx + 1] = ((g_pre + half) / a_sum).min(255) as u8;
                out[out_idx + 2] = ((b_pre + half) / a_sum).min(255) as u8;
                out[out_idx + 3] = ((a_sum + 2) / 4).min(255) as u8;
            }
        }
    }

    (out, dst_w, dst_h)
}

fn decode_embedded_icon_rgba() -> Option<(Vec<u8>, u32, u32)> {
    let decoder = png::Decoder::new(Cursor::new(EMBEDDED_LOGO_PNG));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let raw = &buf[..info.buffer_size()];

    let mut rgba = match info.color_type {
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

    let mut width = info.width;
    let mut height = info.height;
    // Stay within the 256x256 Win32 ICON_BIG ceiling while preserving sharp alpha edges.
    while width > 256 || height > 256 {
        let (next, nw, nh) = downsample_rgba_half(&rgba, width, height);
        rgba = next;
        width = nw;
        height = nh;
    }

    Some((rgba, width, height))
}

fn decode_embedded_icon() -> Option<Icon> {
    let (rgba, width, height) = decode_embedded_icon_rgba()?;
    Icon::from_rgba(rgba, width, height).ok()
}

fn extract_local_port(url: &str) -> Option<u16> {
    let rest = url
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| url.strip_prefix("http://localhost:"))?;
    let port_str = rest
        .split(|c| matches!(c, '/' | '?' | '#'))
        .next()?;
    port_str.parse::<u16>().ok()
}

fn is_allowed_local_navigation(nav_url: &str, allowed_port: u16) -> bool {
    let trimmed = nav_url.trim();
    let prefixes = [
        format!("http://127.0.0.1:{allowed_port}"),
        format!("http://localhost:{allowed_port}"),
    ];
    for prefix in &prefixes {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if rest.is_empty()
                || rest.starts_with('/')
                || rest.starts_with('?')
                || rest.starts_with('#')
            {
                return true;
            }
        }
    }
    false
}

/// Launches the native SBTA desktop shell on the current (main) thread and runs until closed.
pub fn launch_native_window(
    url: &str,
    title: &str,
    session_token: &str,
) -> Result<&'static str, String> {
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

    #[cfg(target_os = "windows")]
    {
        // Attach BOTH ICON_SMALL (with_window_icon) and ICON_BIG (with_taskbar_icon) so
        // the Windows taskbar, Alt-Tab switcher, and window shell always display the real
        // SBTA logo. Prefer the multi-resolution Win32 .ico resource embedded by build.rs
        // (resource ID 1) with fallback to the embedded 256x256 RGBA PNG logo.
        let window_icon = Icon::from_resource(1, Some(PhysicalSize::new(32, 32)))
            .ok()
            .or_else(decode_embedded_icon);
        let taskbar_icon = Icon::from_resource(1, None)
            .ok()
            .or_else(decode_embedded_icon);
        if let Some(icon) = window_icon {
            wb = wb.with_window_icon(Some(icon));
        }
        if let Some(icon) = taskbar_icon {
            wb = wb.with_taskbar_icon(Some(icon));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(icon) = decode_embedded_icon() {
            wb = wb.with_window_icon(Some(icon));
        }
    }

    let window = wb
        .build(&event_loop)
        .map_err(|e| format!("failed creating native SBTA window: {e}"))?;

    let ipc_proxy = proxy.clone();
    let load_proxy = proxy.clone();
    let allowed_port = extract_local_port(url).unwrap_or(8795);
    let token_js = serde_json::to_string(session_token).unwrap_or_else(|_| "\"\"".to_string());
    let init_script = format!(
        "window.__SBTA_NATIVE__ = true; window.__SBTA_MAXIMIZED__ = false; window.__SBTA_TOKEN__ = {token_js};"
    );
    let builder = WebViewBuilder::new()
        .with_transparent(true)
        .with_url(url)
        .with_initialization_script(&init_script)
        .with_navigation_handler(move |nav_url| is_allowed_local_navigation(&nav_url, allowed_port))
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
    #[cfg(not(target_os = "windows"))]
    use super::decode_embedded_icon;
    use super::{
        decode_embedded_icon_rgba, extract_local_port, is_allowed_local_navigation,
        parse_window_command, WindowCommand,
    };
    use tao::window::ResizeDirection;

    #[test]
    fn decodes_embedded_logo_within_windows_icon_ceiling() {
        let (rgba, width, height) =
            decode_embedded_icon_rgba().expect("embedded SBTA logo PNG must decode");
        assert_eq!(width, 256);
        assert_eq!(height, 256);
        assert_eq!(rgba.len(), (width * height * 4) as usize);
        // Original SBTA rounded-squircle logo has transparent outer corners and opaque center.
        assert_eq!(rgba[3], 0, "top-left corner must stay transparent");
        let center_idx = (((height / 2) * width + (width / 2)) * 4) as usize;
        assert_eq!(rgba[center_idx + 3], 255, "logo center must be opaque");
        #[cfg(not(target_os = "windows"))]
        assert!(
            decode_embedded_icon().is_some(),
            "decoded RGBA logo must construct a valid tao window Icon"
        );
    }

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

    #[test]
    fn navigation_handler_restricts_strictly_to_local_bound_port() {
        assert_eq!(extract_local_port("http://127.0.0.1:8795/"), Some(8795));
        assert_eq!(extract_local_port("http://localhost:9123/index"), Some(9123));
        assert!(is_allowed_local_navigation("http://127.0.0.1:8795/", 8795));
        assert!(is_allowed_local_navigation("http://127.0.0.1:8795/api/export/trades.csv?token=abc", 8795));
        assert!(is_allowed_local_navigation("http://localhost:8795/", 8795));
        assert!(!is_allowed_local_navigation("http://127.0.0.1:8796/", 8795));
        assert!(!is_allowed_local_navigation("http://127.0.0.1:8795.evil.com/", 8795));
        assert!(!is_allowed_local_navigation("https://evil.com/", 8795));
        assert!(!is_allowed_local_navigation("file:///etc/passwd", 8795));
    }
}
