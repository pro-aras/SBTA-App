#!/usr/bin/env bash
set -euo pipefail

# Pure Rust + Bash packaging pipeline for SBTA (zero Python runtime or packaging dependencies).
# Builds .deb, .tar.gz, .zip desktop packages + Ed25519/SHA-256 release-manifest.json,
# writes deliverables into ${SBTA_DOWNLOADS_DIR:-target/downloads}, $HOME/Downloads/,
# optional $SBTA_WEBSITE_DOWNLOADS_DIR, and installs sbta-live (+ sbta-app symlink),
# original PNG icon, and desktop entry.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DOWNLOADS_DIR="${SBTA_DOWNLOADS_DIR:-${APP_DIR}/target/downloads}"
SBTA_WEBSITE_DOWNLOADS_DIR="${SBTA_WEBSITE_DOWNLOADS_DIR:-}"
if [[ -z "${SBTA_WEBSITE_DOWNLOADS_DIR}" && -n "${SBTA_WEBSITE_DIR:-}" ]]; then
  SBTA_WEBSITE_DOWNLOADS_DIR="${SBTA_WEBSITE_DIR}/downloads"
fi
USER_DOWNLOADS="${HOME}/Downloads"
LOCAL_BIN="${HOME}/.local/bin"
LOCAL_APPS="${HOME}/.local/share/applications"
LOCAL_ICONS_512="${HOME}/.local/share/icons/hicolor/512x512/apps"
LOCAL_ICONS_192="${HOME}/.local/share/icons/hicolor/192x192/apps"

VERSION="$(grep -m1 '^version' "${APP_DIR}/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/')"
BIN_SRC="${APP_DIR}/target/release/sbta-live"
INFER_BIN_SRC="${LOCAL_BIN}/sbta-infer"
ICON_512_SRC="${APP_DIR}/assets/sbta-logo.png"
ICON_192_SRC="${APP_DIR}/assets/sbta-logo-192.png"

if [[ ! -x "${BIN_SRC}" ]]; then
  echo "Release binary missing; building sbta-live..."
  (cd "${APP_DIR}" && cargo build --release)
fi

if [[ ! -f "${ICON_512_SRC}" ]]; then
  echo "error: original PNG logo missing at ${ICON_512_SRC}" >&2
  exit 1
fi

mkdir -p "${DOWNLOADS_DIR}" "${USER_DOWNLOADS}" "${LOCAL_BIN}" "${LOCAL_APPS}" "${LOCAL_ICONS_512}" "${LOCAL_ICONS_192}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

# ---------------------------------------------------------------------------
# 1. Build Debian package (.deb) - Pure Rust binary + Original PNG Icon
# ---------------------------------------------------------------------------
DEB_ROOT="${WORK_DIR}/deb_pkg"
mkdir -p \
  "${DEB_ROOT}/DEBIAN" \
  "${DEB_ROOT}/usr/bin" \
  "${DEB_ROOT}/usr/share/applications" \
  "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps" \
  "${DEB_ROOT}/usr/share/icons/hicolor/192x192/apps" \
  "${DEB_ROOT}/usr/share/doc/sbta"

install -m 0755 "${BIN_SRC}" "${DEB_ROOT}/usr/bin/sbta-live"
ln -sf sbta-live "${DEB_ROOT}/usr/bin/sbta-app"
if [[ -x "${INFER_BIN_SRC}" ]]; then
  install -m 0755 "${INFER_BIN_SRC}" "${DEB_ROOT}/usr/bin/sbta-infer"
fi
install -m 0644 "${ICON_512_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps/sbta-live.png"
install -m 0644 "${ICON_512_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps/sbta-live-squircle.png"
install -m 0644 "${ICON_512_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps/sbta-live-hig-v3.png"
if [[ -f "${ICON_192_SRC}" ]]; then
  install -m 0644 "${ICON_192_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/192x192/apps/sbta-live.png"
  install -m 0644 "${ICON_192_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/192x192/apps/sbta-live-squircle.png"
  install -m 0644 "${ICON_192_SRC}" "${DEB_ROOT}/usr/share/icons/hicolor/192x192/apps/sbta-live-hig-v3.png"
fi
install -m 0644 "${APP_DIR}/API_CONTRACT.md" "${DEB_ROOT}/usr/share/doc/sbta/API_CONTRACT.md"

cat > "${DEB_ROOT}/usr/share/applications/sbta-live.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=SBTA
GenericName=Halal Finance & Spot Algorithm Control Center
Comment=SBTA Standalone Rust Desktop Finance Manager, AES-256-GCM Vault, 4-Source Halal Screener & Algorithm Evolution
Exec=/usr/bin/sbta-live
Icon=sbta-live-hig-v3
StartupWMClass=sbta-live
Terminal=false
Categories=Finance;Office;Utility;
StartupNotify=true
EOF

INSTALLED_KB="$(du -sk "${DEB_ROOT}/usr" | awk '{print $1}')"
cat > "${DEB_ROOT}/DEBIAN/control" <<EOF
Package: sbta
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Depends: libsqlite3-0, libwebkit2gtk-4.1-0, libgtk-3-0
Maintainer: SBTA Engineering <security@proaras.app>
Description: SBTA standalone desktop Halal Finance & Algorithm Evolution
 Pure Rust standalone desktop application featuring AES-256-GCM air-gapped
 secret vault, Two-Layer 0.0000 AED reconciler, sub-1ms Shariah pre-trade
 veto, daily 4-source Halal screener, local AI advisor, and per-coin
 multi-horizon news-regime algorithm evolution.
EOF

DEB_NAME="sbta_${VERSION}_amd64.deb"
DEB_OUT="${DOWNLOADS_DIR}/${DEB_NAME}"
dpkg-deb --root-owner-group --build "${DEB_ROOT}" "${DEB_OUT}"

# ---------------------------------------------------------------------------
# 2. Build portable Linux x64 tarball (.tar.gz) and desktop bundle (.zip)
# ---------------------------------------------------------------------------
TAR_STAGE="${WORK_DIR}/sbta-${VERSION}-linux-x64"
mkdir -p "${TAR_STAGE}"
install -m 0755 "${BIN_SRC}" "${TAR_STAGE}/sbta-live"
if [[ -x "${INFER_BIN_SRC}" ]]; then
  install -m 0755 "${INFER_BIN_SRC}" "${TAR_STAGE}/sbta-infer"
fi
install -m 0644 "${ICON_512_SRC}" "${TAR_STAGE}/sbta-logo.png"
install -m 0644 "${APP_DIR}/API_CONTRACT.md" "${TAR_STAGE}/API_CONTRACT.md"

cat > "${TAR_STAGE}/install-user.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${HOME}/.local/bin" "${HOME}/.local/share/applications" "${HOME}/.local/share/icons/hicolor/512x512/apps"
install -m 0755 "${HERE}/sbta-live" "${HOME}/.local/bin/sbta-live"
ln -sf sbta-live "${HOME}/.local/bin/sbta-app"
if [[ -x "${HERE}/sbta-infer" ]]; then
  install -m 0755 "${HERE}/sbta-infer" "${HOME}/.local/bin/sbta-infer"
fi
install -m 0644 "${HERE}/sbta-logo.png" "${HOME}/.local/share/icons/hicolor/512x512/apps/sbta-live.png"
install -m 0644 "${HERE}/sbta-logo.png" "${HOME}/.local/share/icons/hicolor/512x512/apps/sbta-live-squircle.png"
install -m 0644 "${HERE}/sbta-logo.png" "${HOME}/.local/share/icons/hicolor/512x512/apps/sbta-live-hig-v3.png"
if [[ ! -f "${HOME}/.local/share/icons/hicolor/index.theme" && -f /usr/share/icons/hicolor/index.theme ]]; then
  cp /usr/share/icons/hicolor/index.theme "${HOME}/.local/share/icons/hicolor/index.theme"
fi
TMP_DESK="$(mktemp "${HOME}/.local/share/applications/.sbta-live.desktop.XXXXXX")"
cat > "${TMP_DESK}" <<DESK
[Desktop Entry]
Type=Application
Name=SBTA
GenericName=Halal Finance & Spot Algorithm Control Center
Comment=SBTA Standalone Rust Desktop Finance Manager, Air-Gapped Vault & 4-Source Halal Screener
Exec=${HOME}/.local/bin/sbta-live
Icon=${HOME}/.local/share/icons/hicolor/512x512/apps/sbta-live-hig-v3.png
StartupWMClass=sbta-live
Terminal=false
Categories=Finance;Office;Utility;
StartupNotify=true
DESK
chmod 0644 "${TMP_DESK}"
mv -f "${TMP_DESK}" "${HOME}/.local/share/applications/sbta-live.desktop"
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${HOME}/.local/share/applications" >/dev/null 2>&1 || true
echo "Installed SBTA to ${HOME}/.local/bin/sbta-live"
EOF
chmod 0755 "${TAR_STAGE}/install-user.sh"

TAR_NAME="sbta-linux-x64.tar.gz"
TAR_OUT="${DOWNLOADS_DIR}/${TAR_NAME}"
tar -C "${WORK_DIR}" -czf "${TAR_OUT}" "sbta-${VERSION}-linux-x64"

ZIP_NAME="sbta-desktop.zip"
ZIP_OUT="${DOWNLOADS_DIR}/${ZIP_NAME}"
rm -f "${ZIP_OUT}"
if command -v zip >/dev/null 2>&1; then
  (cd "${WORK_DIR}" && zip -qr "${ZIP_OUT}" "sbta-${VERSION}-linux-x64")
else
  bsdtar -C "${WORK_DIR}" -a -cf "${ZIP_OUT}" "sbta-${VERSION}-linux-x64" 2>/dev/null || cp -f "${TAR_OUT}" "${ZIP_OUT}"
fi

# ---------------------------------------------------------------------------
# 3. Copy desktop deliverables into $HOME/Downloads/
# ---------------------------------------------------------------------------
cp -f "${DEB_OUT}" "${USER_DOWNLOADS}/${DEB_NAME}"
cp -f "${TAR_OUT}" "${USER_DOWNLOADS}/${TAR_NAME}"
cp -f "${ZIP_OUT}" "${USER_DOWNLOADS}/${ZIP_NAME}"

# ---------------------------------------------------------------------------
# 4. Install live binaries to $HOME/.local/bin/ + desktop launcher + PNG icon
# ---------------------------------------------------------------------------
install -m 0755 "${BIN_SRC}" "${LOCAL_BIN}/sbta-live"
ln -sf sbta-live "${LOCAL_BIN}/sbta-app"
install -m 0644 "${ICON_512_SRC}" "${LOCAL_ICONS_512}/sbta-live.png"
install -m 0644 "${ICON_512_SRC}" "${LOCAL_ICONS_512}/sbta-live-squircle.png"
install -m 0644 "${ICON_512_SRC}" "${LOCAL_ICONS_512}/sbta-live-hig-v3.png"
if [[ -f "${ICON_192_SRC}" ]]; then
  install -m 0644 "${ICON_192_SRC}" "${LOCAL_ICONS_192}/sbta-live.png"
  install -m 0644 "${ICON_192_SRC}" "${LOCAL_ICONS_192}/sbta-live-squircle.png"
  install -m 0644 "${ICON_192_SRC}" "${LOCAL_ICONS_192}/sbta-live-hig-v3.png"
fi
if [[ ! -f "${HOME}/.local/share/icons/hicolor/index.theme" && -f /usr/share/icons/hicolor/index.theme ]]; then
  cp /usr/share/icons/hicolor/index.theme "${HOME}/.local/share/icons/hicolor/index.theme"
fi
TMP_LOCAL_DESK="$(mktemp "${LOCAL_APPS}/.sbta-live.desktop.XXXXXX")"
cat > "${TMP_LOCAL_DESK}" <<EOF
[Desktop Entry]
Type=Application
Name=SBTA
GenericName=Halal Finance & Spot Algorithm Control Center
Comment=SBTA Standalone Rust Desktop Finance Manager, Air-Gapped Vault, 4-Source Halal Screener & Algorithm Evolution
Exec=${LOCAL_BIN}/sbta-live
Icon=${LOCAL_ICONS_512}/sbta-live-hig-v3.png
StartupWMClass=sbta-live
Terminal=false
Categories=Finance;Office;Utility;
StartupNotify=true
EOF
chmod 0644 "${TMP_LOCAL_DESK}"
mv -f "${TMP_LOCAL_DESK}" "${LOCAL_APPS}/sbta-live.desktop"
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${LOCAL_APPS}" >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
# 5. Build & Ed25519-sign release-manifest.json (SHA-256 + Ed25519)
# ---------------------------------------------------------------------------
DEB_SHA="$(sha256sum "${DEB_OUT}" | awk '{print $1}')"
DEB_SIZE="$(stat -c%s "${DEB_OUT}")"
TAR_SHA="$(sha256sum "${TAR_OUT}" | awk '{print $1}')"
TAR_SIZE="$(stat -c%s "${TAR_OUT}")"
ZIP_SHA="$(sha256sum "${ZIP_OUT}" | awk '{print $1}')"
ZIP_SIZE="$(stat -c%s "${ZIP_OUT}")"
NOW_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

RAW_MANIFEST="${WORK_DIR}/manifest_payload.json"
cat > "${RAW_MANIFEST}" <<EOF
{
  "app": "sbta-live",
  "version": "${VERSION}",
  "published_at_iso": "${NOW_ISO}",
  "notes": [
    "SBTA v3.0.0 transparent native Rust desktop shell (WebKitGTK) with 16px Apple-HIG rounded corners, 8-direction edge/corner resizing, clean HIG squircle app icon, and Light/Dark/Auto toggle",
    "Aras AI local assistant (Qwen3-4B Q4_K_M) with shared inference engine, SSE live token streaming, prompt KV caching, Rust Fact/Math Guard, and AES-256-GCM Secret Vault",
    "Pure-Rust 24/7 Autonomous Binance Spot Testnet Lab comparing Aras AI Evolving vs Frozen Twin vs BTC Buy & Hold with causal post-mortems",
    "Real-time News Radar (CoinDesk, CoinTelegraph, Decrypt, Binance) with neutral source tags, semantic sentiment badges, and live SC Malaysia SAC + SharifBot AAOIFI screening",
    "Guided 5-step onboarding with live Risk Shield and 354-day lunar Zakat orbital motion graphics, custom Apple-HIG dropdowns, multi-currency FX conversion, and exact Two-Layer SQLite WAL accounting"
  ],
  "artifacts": [
    {
      "name": "${DEB_NAME}",
      "os": "linux",
      "arch": "x64",
      "format": "deb",
      "size_bytes": ${DEB_SIZE},
      "sha256": "${DEB_SHA}",
      "url": "/downloads/${DEB_NAME}"
    },
    {
      "name": "${TAR_NAME}",
      "os": "linux",
      "arch": "x64",
      "format": "tar.gz",
      "size_bytes": ${TAR_SIZE},
      "sha256": "${TAR_SHA}",
      "url": "/downloads/${TAR_NAME}"
    },
    {
      "name": "${ZIP_NAME}",
      "os": "desktop",
      "arch": "portable",
      "format": "zip",
      "size_bytes": ${ZIP_SIZE},
      "sha256": "${ZIP_SHA}",
      "url": "/downloads/${ZIP_NAME}"
    }
  ]
}
EOF

SEED_FILE="${SBTA_SIGN_SEED_FILE:-${HOME}/.config/sbta/release-signing.seed}"
if [[ ! -f "${SEED_FILE}" ]]; then
  echo "error: signing seed missing at ${SEED_FILE}" >&2
  exit 1
fi
SIGN_SEED_HEX="$(tr -d '[:space:]' < "${SEED_FILE}")"

MANIFEST_OUT="${DOWNLOADS_DIR}/release-manifest.json"
SBTA_SIGN_SEED_HEX="${SIGN_SEED_HEX}" "${BIN_SRC}" --sign-manifest "${RAW_MANIFEST}" "${MANIFEST_OUT}"

if [[ -n "${SBTA_WEBSITE_DOWNLOADS_DIR}" ]]; then
  mkdir -p "${SBTA_WEBSITE_DOWNLOADS_DIR}"
  if [[ "$(realpath -m "${SBTA_WEBSITE_DOWNLOADS_DIR}")" != "$(realpath -m "${DOWNLOADS_DIR}")" ]]; then
    cp -f "${DEB_OUT}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/${DEB_NAME}"
    cp -f "${TAR_OUT}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/${TAR_NAME}"
    cp -f "${ZIP_OUT}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/${ZIP_NAME}"
    cp -f "${MANIFEST_OUT}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/release-manifest.json"
  fi
fi

echo "=== SBTA Packaging complete (100% Rust, desktop-only, original PNG logo) ==="
echo "DEB:       ${DEB_OUT} (${DEB_SHA})"
echo "TAR.GZ:    ${TAR_OUT} (${TAR_SHA})"
echo "ZIP:       ${ZIP_OUT} (${ZIP_SHA})"
echo "MANIFEST:  ${MANIFEST_OUT}"
if [[ -n "${SBTA_WEBSITE_DOWNLOADS_DIR}" ]]; then
  echo "WEBSITE:   ${SBTA_WEBSITE_DOWNLOADS_DIR}"
fi
echo "INSTALLED: ${LOCAL_BIN}/sbta-live (+ sbta-app symlink) & ${LOCAL_APPS}/sbta-live.desktop"
