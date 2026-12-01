#!/usr/bin/env bash
set -euo pipefail

# Build a native macOS SBTA.app bundle and drag-to-Applications .dmg installer.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VERSION="$(grep -m1 '^version' "${APP_DIR}/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/')"
ARCH="${1:-$(uname -m)}"
OUT_DIR="${APP_DIR}/target/downloads"
mkdir -p "${OUT_DIR}"

STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

APP_BUNDLE="${STAGE}/SBTA.app"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"

install -m 0755 "${APP_DIR}/target/release/sbta-live" "${APP_BUNDLE}/Contents/MacOS/sbta-live"
if [[ -x "${APP_DIR}/target/release/sbta-infer" ]]; then
  install -m 0755 "${APP_DIR}/target/release/sbta-infer" "${APP_BUNDLE}/Contents/MacOS/sbta-infer"
fi
cp "${APP_DIR}/assets/sbta-logo.png" "${APP_BUNDLE}/Contents/Resources/sbta-logo.png"

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>SBTA</string>
  <key>CFBundleDisplayName</key>
  <string>SBTA</string>
  <key>CFBundleIdentifier</key>
  <string>app.proaras.sbta</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleExecutable</key>
  <string>sbta-live</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

ln -s /Applications "${STAGE}/Applications"
DMG_OUT="${OUT_DIR}/SBTA-${VERSION}-macOS-${ARCH}.dmg"
hdiutil create -volname "SBTA ${VERSION}" -srcfolder "${STAGE}" -ov -format UDZO "${DMG_OUT}"
echo "Built ${DMG_OUT}"
