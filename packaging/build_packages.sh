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
DEB_ARCH="${SBTA_DEB_ARCH:-amd64}"
TAR_ARCH="${SBTA_TAR_ARCH:-x64}"
BIN_SRC="${APP_DIR}/target/release/sbta-live"
if [[ -x "${APP_DIR}/target/release/sbta-infer" ]]; then
  INFER_BIN_SRC="${APP_DIR}/target/release/sbta-infer"
else
  INFER_BIN_SRC="${LOCAL_BIN}/sbta-infer"
fi
CMM_SRC="${APP_DIR}/assets/aras-cmm-v1.bin"
JEPA_SRC="${APP_DIR}/assets/aras-jepa-v1.bin"
ARAS_CORE_SRC="${APP_DIR}/assets/aras-core-v1.bin"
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
  "${DEB_ROOT}/usr/share/sbta/models" \
  "${DEB_ROOT}/usr/share/doc/sbta"

install -m 0755 "${BIN_SRC}" "${DEB_ROOT}/usr/bin/sbta-live"
ln -sf sbta-live "${DEB_ROOT}/usr/bin/sbta-app"
if [[ -x "${INFER_BIN_SRC}" ]]; then
  install -m 0755 "${INFER_BIN_SRC}" "${DEB_ROOT}/usr/bin/sbta-infer"
fi
if [[ -f "${CMM_SRC}" ]]; then
  install -m 0644 "${CMM_SRC}" "${DEB_ROOT}/usr/share/sbta/models/aras-cmm-v1.bin"
fi
if [[ -f "${JEPA_SRC}" ]]; then
  install -m 0644 "${JEPA_SRC}" "${DEB_ROOT}/usr/share/sbta/models/aras-jepa-v1.bin"
fi
if [[ -f "${ARAS_CORE_SRC}" ]]; then
  install -m 0644 "${ARAS_CORE_SRC}" "${DEB_ROOT}/usr/share/sbta/models/aras-core-v1.bin"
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
GenericName=Halal Spot Crypto Desktop Manager
Comment=Private Halal Spot portfolio manager with live Shariah screening, Lunar Zakat tracking, and on-device Aras AI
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
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libsqlite3-0, libwebkit2gtk-4.1-0, libgtk-3-0
Maintainer: SBTA Engineering <security@proaras.app>
Description: SBTA Halal Spot crypto desktop manager and private Aras AI
 Standalone desktop software with encrypted local key storage, exact Spot
 accounting, automatic Shariah compliance protection, daily live Halal
 screening, Lunar Zakat tracking, and private on-device Aras AI.
EOF

DEB_NAME="sbta_${VERSION}_${DEB_ARCH}.deb"
DEB_OUT="${DOWNLOADS_DIR}/${DEB_NAME}"
dpkg-deb --root-owner-group --build "${DEB_ROOT}" "${DEB_OUT}"

# ---------------------------------------------------------------------------
# 2. Build portable Linux tarball (.tar.gz) and desktop bundle (.zip)
# ---------------------------------------------------------------------------
TAR_STAGE="${WORK_DIR}/sbta-${VERSION}-linux-${TAR_ARCH}"
mkdir -p "${TAR_STAGE}/models"
install -m 0755 "${BIN_SRC}" "${TAR_STAGE}/sbta-live"
if [[ -x "${INFER_BIN_SRC}" ]]; then
  install -m 0755 "${INFER_BIN_SRC}" "${TAR_STAGE}/sbta-infer"
fi
if [[ -f "${CMM_SRC}" ]]; then
  install -m 0644 "${CMM_SRC}" "${TAR_STAGE}/models/aras-cmm-v1.bin"
fi
if [[ -f "${JEPA_SRC}" ]]; then
  install -m 0644 "${JEPA_SRC}" "${TAR_STAGE}/models/aras-jepa-v1.bin"
fi
if [[ -f "${ARAS_CORE_SRC}" ]]; then
  install -m 0644 "${ARAS_CORE_SRC}" "${TAR_STAGE}/models/aras-core-v1.bin"
fi
install -m 0644 "${ICON_512_SRC}" "${TAR_STAGE}/sbta-logo.png"
install -m 0644 "${APP_DIR}/API_CONTRACT.md" "${TAR_STAGE}/API_CONTRACT.md"

cat > "${TAR_STAGE}/install-user.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${HOME}/.local/bin" "${HOME}/.local/share/applications" "${HOME}/.local/share/icons/hicolor/512x512/apps" "${HOME}/.local/share/sbta/models"
install -m 0755 "${HERE}/sbta-live" "${HOME}/.local/bin/sbta-live"
ln -sf sbta-live "${HOME}/.local/bin/sbta-app"
if [[ -x "${HERE}/sbta-infer" ]]; then
  install -m 0755 "${HERE}/sbta-infer" "${HOME}/.local/bin/sbta-infer"
fi
if [[ -f "${HERE}/models/aras-cmm-v1.bin" ]]; then
  install -m 0644 "${HERE}/models/aras-cmm-v1.bin" "${HOME}/.local/share/sbta/models/aras-cmm-v1.bin"
fi
if [[ -f "${HERE}/models/aras-jepa-v1.bin" ]]; then
  install -m 0644 "${HERE}/models/aras-jepa-v1.bin" "${HOME}/.local/share/sbta/models/aras-jepa-v1.bin"
fi
if [[ -f "${HERE}/models/aras-core-v1.bin" ]]; then
  install -m 0644 "${HERE}/models/aras-core-v1.bin" "${HOME}/.local/share/sbta/models/aras-core-v1.bin"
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
GenericName=Halal Spot Crypto Desktop Manager
Comment=Private Halal Spot portfolio manager with live Shariah screening, Lunar Zakat tracking, and on-device Aras AI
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

TAR_NAME="sbta-linux-${TAR_ARCH}.tar.gz"
TAR_OUT="${DOWNLOADS_DIR}/${TAR_NAME}"
tar -C "${WORK_DIR}" -czf "${TAR_OUT}" "sbta-${VERSION}-linux-${TAR_ARCH}"

ZIP_NAME="sbta-desktop.zip"
ZIP_OUT="${DOWNLOADS_DIR}/${ZIP_NAME}"
rm -f "${ZIP_OUT}"
if command -v zip >/dev/null 2>&1; then
  (cd "${WORK_DIR}" && zip -qr "${ZIP_OUT}" "sbta-${VERSION}-linux-${TAR_ARCH}")
else
  bsdtar -C "${WORK_DIR}" -a -cf "${ZIP_OUT}" "sbta-${VERSION}-linux-${TAR_ARCH}" 2>/dev/null || cp -f "${TAR_OUT}" "${ZIP_OUT}"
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
GenericName=Halal Spot Crypto Desktop Manager
Comment=Private Halal Spot portfolio manager with live Shariah screening, Lunar Zakat tracking, and on-device Aras AI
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

if [[ -f "${CMM_SRC}" ]]; then
  cp -f "${CMM_SRC}" "${DOWNLOADS_DIR}/aras-cmm-v1.bin"
fi
if [[ -f "${JEPA_SRC}" ]]; then
  cp -f "${JEPA_SRC}" "${DOWNLOADS_DIR}/aras-jepa-v1.bin"
fi
if [[ -f "${ARAS_CORE_SRC}" ]]; then
  cp -f "${ARAS_CORE_SRC}" "${DOWNLOADS_DIR}/aras-core-v1.bin"
fi

EXTRA_ARTIFACTS=""
append_extra_artifact() {
  local fname="$1" os="$2" arch="$3" fmt="$4"
  local fpath=""
  if [[ -f "${DOWNLOADS_DIR}/${fname}" ]]; then
    fpath="${DOWNLOADS_DIR}/${fname}"
  elif [[ -n "${SBTA_WEBSITE_DOWNLOADS_DIR}" && -f "${SBTA_WEBSITE_DOWNLOADS_DIR}/${fname}" ]]; then
    fpath="${SBTA_WEBSITE_DOWNLOADS_DIR}/${fname}"
  fi
  if [[ -n "${fpath}" ]]; then
    local fsha fsize
    if [[ -f "${fpath}.sha256" && ! "${fpath}" -nt "${fpath}.sha256" ]]; then
      fsha="$(awk '{print $1}' "${fpath}.sha256" | tr -d '[:space:]')"
    else
      fsha="$(sha256sum "${fpath}" | awk '{print $1}')"
      printf '%s  %s\n' "${fsha}" "${fname}" > "${fpath}.sha256" || true
    fi
    fsize="$(stat -c%s "${fpath}")"
    EXTRA_ARTIFACTS="${EXTRA_ARTIFACTS},
    {
      \"name\": \"${fname}\",
      \"os\": \"${os}\",
      \"arch\": \"${arch}\",
      \"format\": \"${fmt}\",
      \"size_bytes\": ${fsize},
      \"sha256\": \"${fsha}\",
      \"url\": \"/downloads/${fname}\"
    }"
  fi
}
append_extra_artifact "SBTA-${VERSION}-Windows-x64-Setup.exe" "windows" "x64" "exe"
append_extra_artifact "SBTA-${VERSION}-macOS-arm64.dmg" "macos" "arm64" "dmg"
append_extra_artifact "SBTA-${VERSION}-macOS-x86_64.dmg" "macos" "x64" "dmg"
if [[ "${DEB_ARCH}" != "arm64" ]]; then
  append_extra_artifact "sbta_${VERSION}_arm64.deb" "linux" "arm64" "deb"
  append_extra_artifact "sbta-linux-arm64.tar.gz" "linux" "arm64" "tar.gz"
fi
append_extra_artifact "Nanbeige4.3-3B-Q4_K_M.gguf" "all" "universal" "gguf"
append_extra_artifact "aras-cmm-v1.bin" "all" "universal" "cmm"
append_extra_artifact "aras-jepa-v1.bin" "all" "universal" "jepa"
append_extra_artifact "aras-core-v1.bin" "all" "universal" "aras-core"

RAW_MANIFEST="${WORK_DIR}/manifest_payload.json"
cat > "${RAW_MANIFEST}" <<EOF
{
  "app": "sbta-live",
  "version": "${VERSION}",
  "published_at_iso": "${NOW_ISO}",
  "notes": [
    "Redesigned Overview into a live intelligence hub: the AI heartbeat now sits beside Aras AI's current task, a rolling activity feed, and a ranked Candidate Radar, with compact collapsible cards that keep the screen calm and scannable",
    "Added a dual-sleeve strategy: small calculated entries for fast-moving coins scaled to your equity alongside larger patient spot positions, guided by persistent coin-by-coin learning and a day-6 rule that only exits at net breakeven or profit after fees and spread while hard protective stops remain the only loss exit",
    "Polished mobile and desktop usability with larger touch targets, compact paginated trade history, clearer Zakat and Testnet states, a clearer Performance report split, and plain-language labels across the app",
    "Added an optimistic Forget with a 6-second Undo for Aras memory, plus a compact one-line IP change alert with copy, dismiss, and settings menu"
  ],
  "artifacts": [
    {
      "name": "${DEB_NAME}",
      "os": "linux",
      "arch": "${TAR_ARCH}",
      "format": "deb",
      "size_bytes": ${DEB_SIZE},
      "sha256": "${DEB_SHA}",
      "url": "/downloads/${DEB_NAME}"
    },
    {
      "name": "${TAR_NAME}",
      "os": "linux",
      "arch": "${TAR_ARCH}",
      "format": "tar.gz",
      "size_bytes": ${TAR_SIZE},
      "sha256": "${TAR_SHA}",
      "url": "/downloads/${TAR_NAME}"
    },
    {
      "name": "${ZIP_NAME}",
      "os": "linux",
      "arch": "${TAR_ARCH}",
      "format": "zip",
      "size_bytes": ${ZIP_SIZE},
      "sha256": "${ZIP_SHA}",
      "url": "/downloads/${ZIP_NAME}"
    }${EXTRA_ARTIFACTS}
  ]
}
EOF

SEED_FILE="${SBTA_SIGN_SEED_FILE:-${HOME}/.config/sbta/release-signing.seed}"
MANIFEST_OUT="${DOWNLOADS_DIR}/release-manifest.json"
if [[ -f "${SEED_FILE}" ]]; then
  SIGN_SEED_HEX="$(tr -d '[:space:]' < "${SEED_FILE}")"
  SBTA_SIGN_SEED_HEX="${SIGN_SEED_HEX}" "${BIN_SRC}" --sign-manifest "${RAW_MANIFEST}" "${MANIFEST_OUT}"
elif [[ "${CI:-}" == "true" ]]; then
  cp -f "${RAW_MANIFEST}" "${MANIFEST_OUT}"
else
  echo "error: signing seed missing at ${SEED_FILE}" >&2
  exit 1
fi

if [[ -n "${SBTA_WEBSITE_DOWNLOADS_DIR}" ]]; then
  mkdir -p "${SBTA_WEBSITE_DOWNLOADS_DIR}"
  if [[ -f "${JEPA_SRC}" ]]; then
    cp -f "${JEPA_SRC}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-jepa-v1.bin"
    sha256sum "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-jepa-v1.bin" | awk '{print $1"  aras-jepa-v1.bin"}' > "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-jepa-v1.bin.sha256"
  fi
  if [[ -f "${ARAS_CORE_SRC}" ]]; then
    cp -f "${ARAS_CORE_SRC}" "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-core-v1.bin"
    sha256sum "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-core-v1.bin" | awk '{print $1"  aras-core-v1.bin"}' > "${SBTA_WEBSITE_DOWNLOADS_DIR}/aras-core-v1.bin.sha256"
  fi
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
