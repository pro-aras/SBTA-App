<p align="center">
  <img src="docs/images/sbta-banner.png" alt="SBTA: Halal Spot Crypto Desktop Software and Private Aras AI" width="100%">
</p>

<h1 align="center">SBTA</h1>

<p align="center">
  <strong>Non-custodial Halal Spot crypto desktop software with daily four-source Shariah screening, exact Lunar Zakat tracking, self-evolving Spot strategy execution, and private on-device Aras AI.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Spot_Only-100%25_1x_Shariah-10B981?style=flat-square" alt="100% 1x Spot Shariah-only">
  <img src="https://img.shields.io/badge/Screening-4--Source_Consensus-0EA5E9?style=flat-square" alt="4-Source Consensus Screening">
  <img src="https://img.shields.io/badge/Aras_AI-Private_On--Device-6366F1?style=flat-square" alt="Private On-Device Aras AI">
  <img src="https://img.shields.io/badge/Zakat-354d_Lunar_Hawl-F59E0B?style=flat-square" alt="Lunar Hawl and Zakat Tracking">
  <img src="https://img.shields.io/badge/Execution-Unified_Spot_Engine-8B5CF6?style=flat-square" alt="Unified 1x Halal Spot Engine">
  <img src="https://img.shields.io/badge/Security-Encrypted_Local_Vault-18181B?style=flat-square" alt="Encrypted Local Vault">
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#connecting-binance-spot-testnet-recommended-first">Testnet Setup</a> ·
  <a href="#security--privacy">Security</a> ·
  <a href="#shariah-principles">Shariah Principles</a> ·
  <a href="#developer--build-from-source-reference">Build from Source</a>
</p>

---

## Overview

SBTA is standalone desktop software built for Muslims and disciplined Spot investors who want calm, private portfolio management without cloud custody, margin, futures, or hidden tracking.

Your funds never leave your own Binance Spot account. API keys are encrypted locally on your computer, withdrawals stay permanently turned off, every coin is checked daily across four independent Shariah sources, and **Aras AI** runs privately on your own device with zero cloud uploads.

> **Honest Disclosure:** SBTA is standalone desktop software, not a bank, broker, licensed investment advisor, or scholarly fatwa council. Aras AI runs locally on your computer alongside SBTA's exact financial and Zakat engine so every number stays grounded in verified account data. Always start on **Binance Spot Testnet** before ever connecting a live Spot account.

---

## Highlights

- **100% 1x Spot Shariah Discipline:** Strictly direct Spot ownership. Margin, leverage, perpetual futures, short selling, and interest-bearing lending are automatically blocked before any order can be prepared.
- **Daily Four-Source Shariah Consensus:** Evaluates coins across **SC Malaysia SAC**, **Fasset**, **Sharlife**, and **SharifBot (AAOIFI)**, clearly separating `Compliant`, `Under Review`, and `Excluded` assets with instant cycle controls.
- **Ambient On-Device Aras AI:** Runs privately in the background with zero cloud prompts, surfacing live, zero-wait intelligence across Overview, Shariah Screening, Coin Detail, Performance, Activity, Statement, and Account using your verified balances, open coin, positions, and compliance state.
- **Buy & Sell Trades Ledger Card:** Dedicated Spot trade history card with side filters, vivid emerald and crimson P&L indicators, plain-English trade rationales, and responsive stacked cards on smaller viewports.
- **Native Three-Step In-App Updates:** Built-in software updates with live download progress, cryptographic release verification, automatic pre-update backup, and one-click restart.
- **Public IP Watch & Instant Telegram Alerts:** Automatically monitors your home or office public IP address, offers one-click Telegram Chat ID detection, and sends an immediate alert with your new IP whenever it changes so your Binance API whitelist stays up to date.
- **Autonomous Finance Management + Optional Manual Caps:** Aras AI can autonomously decide what Halal Spot positions to hold, trim, buy, or park in cash while always obeying immutable Shariah and exchange safety rules. You can switch to Manual Override in **Account** at any time to enforce fixed allocation, reserve, and drawdown ceilings.
- **Exact Financial Accounting & 354-Day Lunar Zakat:** Separates pure Spot trading performance from personal or card withdrawals with zero rounding drift, tracks your 354-day lunar Hawl cycle against Silver (595g) or Gold (85g) Nisab thresholds (`2.5%` lunar / `2.577%` solar), and calculates charity purification if a held coin changes status.
- **Unified Self-Evolving Spot Engine:** Operates directly on whatever Binance Spot account you connect (Binance Spot Testnet or Official Binance), verifying strategy updates out-of-sample net of fees, unwinding non-compliant holdings cleanly, and recording every fill directly in your portfolio ledger.
- **Encrypted Local Vault & Automatic Key Protection:** Exchange credentials stay encrypted on your own device, never leave your computer, and remain protected locally without ever reaching external servers.
- **Guided Four-Step Exchange Key Onboarding & Organized Notification Center:** Connect Testnet or Live Binance Spot keys step by step (key validation, operating mode with one-click non-compliant coin unwinding, automatic calibration, and IP alert setup), with an organized Notification Center separating Important alerts from Settings and Activity.
- **Built-In Device Continuity:** Optional **Keep Computer Awake** (native OS sleep protection that releases cleanly on exit) and hardware-agnostic **Auto Network Recovery** that detects your active network adapter and refreshes stalled connections without rebooting.
- **Refined Multi-Device Desktop Experience:** Smooth native desktop window controls, Light / Dark / Auto themes, concentric rounded surfaces, multi-currency conversion, live News Radar (CoinDesk, CoinTelegraph, Decrypt, Binance), and double-verification safety locks for execution controls.

---

## Screenshots

### Overview (Dark & Light Modes)

| Dark Mode | Light Mode |
| :---: | :---: |
| ![SBTA Overview Dark Mode](docs/images/overview-dark.png) | ![SBTA Overview Light Mode](docs/images/overview-light.png) |

### Guided Onboarding, Shariah Screening & Lunar Zakat

| Guided Setup & Guardrails | Four-Source Shariah Screening | Statement & 354-Day Lunar Zakat |
| :---: | :---: | :---: |
| ![SBTA Onboarding Guardrails](docs/images/onboarding-guardrails.png) | ![SBTA Shariah Screening](docs/images/shariah-screening.png) | ![SBTA Statement and Zakat](docs/images/statement-zakat.png) |

---

## Installation

### System Requirements

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Ubuntu 22.04+ / Debian 12+ (Linux x64) | Ubuntu 24.04 LTS (Linux x64), macOS, or Windows 10/11 |
| **Processor** | 4-core CPU (x86_64 or ARM64) | 8-core CPU (optional GPU acceleration supported) |
| **Memory (RAM)** | 8 GB (active AI uses ~2.6 GB; rests at ~210 MB when idle) | 12–16 GB+ |
| **Storage** | 3.5 GB free SSD space (app + local Aras AI model) | 5 GB free SSD space |

> Every machine runs the **same full-capability Aras AI model**, paired with automatic memory management and idle sleep so everyday laptops stay responsive without downgrading AI quality.

---

### Option 1: Ubuntu / Debian Desktop Package (`.deb`)

Download the latest signed desktop package from the [SBTA Website](https://shariah.proaras.app/#/download) or GitHub Releases. Double-click the `.deb` file to install via your desktop App Center, or run:

```bash
sudo apt update
sudo apt install ./sbta_3.2.6_amd64.deb
```

Launch **SBTA** from your application menu or run `sbta-live` in a terminal. First launch opens the full-screen guided onboarding wizard automatically.

---

### Option 2: Portable Linux Archive (`.tar.gz`)

For non-Debian Linux distributions or user-only installs without `sudo`:

```bash
tar -xzf sbta-linux-x64.tar.gz
cd sbta-3.2.6-linux-x64
./install-user.sh
sbta-live
```

### Option 3: Windows Setup Wizard (`.exe`) & macOS Disk Image (`.dmg`)

Native Windows double-click Setup Wizard (`SBTA-3.2.6-Windows-x64-Setup.exe`) and macOS (`.dmg`) installers are built automatically via the cross-platform GitHub Release pipeline and published on the [GitHub Releases](https://github.com/pro-aras/SBTA-App/releases) page.

---

### Connecting Binance Spot Testnet (Recommended First)

Start with free paper practice on Binance Spot Testnet (`https://testnet.binance.vision`) so zero real money is ever at risk:

1. Visit [testnet.binance.vision](https://testnet.binance.vision/) and generate a **Spot Testnet API Key** and **Secret Key**.
2. Open **SBTA** and complete the 5-step guided onboarding:
   - Choose your display currency (`USD`, `AED`, `EUR`, `GBP`, `SAR`, `MYR`, etc.) and theme (**Light**, **Dark**, or **Auto**).
   - Pick **Autonomous Aras AI** or configure optional **Manual** safety limits.
   - Configure your Shariah Nisab standard (`Silver 595g` or `Gold 85g`) and Lunar Hawl cycle day.
   - Select **Binance Testnet**, enter your Testnet API keys (encrypted locally on your machine), and click **Verify & Save**.
3. Click **Sync Now** on Overview to view live Spot balances, Shariah screening verdicts, and strategy discovery under **Performance**.

---

### Connecting a Live Binance Spot Account Safely

When you are ready to monitor your real Binance Spot portfolio:

1. In Binance **API Management**, create a **System-Generated** API key dedicated to SBTA.
2. **Permissions (CRITICAL):**
   - Enable **Reading** (required for balances and live sync).
   - Enable **Enable Spot & Margin Trading** only if you intend to place 1x Spot orders (SBTA enforces 1x Spot only and never uses margin or futures).
   - **LEAVE "Enable Withdrawals" UNCHECKED.** SBTA checks key permissions and refuses withdrawal-capable keys.
   - **LEAVE Futures, Universal Transfer, and Margin Loan UNCHECKED.**
3. Restrict access to your trusted IP address in Binance API Management whenever possible.
4. In SBTA, open **Account -> Exchange & Telegram**, switch to **Live Spot**, and save your credentials into the encrypted local vault.
5. Keep execution **Paused** until you have verified your balances, Shariah verdicts, and Zakat figures. Changing execution status requires double verification (confirmation toggle plus press-and-hold lock) to prevent accidental clicks.

---

## Security & Privacy

- **Zero Cloud Custody:** Your crypto remains inside your own Binance account at all times. SBTA connects directly from your computer to Binance over encrypted TLS.
- **Encrypted Local Key Vault:** Exchange keys are encrypted on your own computer, never exposed over external networks, and never shared with cloud AI services.
- **Automatic Credential Protection:** Exchange API keys and secrets are validated locally, stored strictly inside your encrypted local vault, and never sent to external AI services or third-party servers.
- **Native Three-Step Verified Updates:** Built-in software updates display live download progress, cryptographically verify release signatures and package integrity, create an automatic backup before applying changes, and restart cleanly in one click.
- **Zero Telemetry & Zero Trackers:** No analytics SDKs, no remote crash reporters, and no external ad trackers.

---

## Shariah Principles

SBTA enforces transparent Shariah Spot discipline automatically before any order can be prepared:

1. **1x Direct Spot Ownership Only:** Zero margin borrowing, zero leverage, zero short selling, and zero interest-bearing lending or staking.
2. **Automatic Pre-Trade Compliance Check:** Every order intent passes a hard compliance check before reaching the exchange. Excluded and non-compliant coins are blocked automatically.
3. **Four-Source Consensus Visibility:** Every screened asset displays its per-source review across **SC Malaysia SAC**, **Fasset**, **Sharlife**, and **SharifBot (AAOIFI)** alongside a plain-language summary.
4. **Status-Flip Unwind & Purification:** If a previously compliant asset is reclassified as excluded, SBTA tracks exit proceeds against cost basis and computes any positive purification amount to route to charity.
5. **354-Day Lunar Zakat Tracking:** Tracks your lunar Hawl cycle against configurable **Silver (595g)** or **Gold (85g)** Nisab thresholds and shows both the **2.500% lunar** and **2.577% solar** Zakat estimates.

> *Disclaimer: Shariah screening methodologies vary among scholars and jurisdictions. SBTA provides transparent screening data and automated discipline tools to assist your personal due diligence, not formal religious rulings or tax/financial advice.*

---

## Developer & Build-from-Source Reference

<details>
<summary>Expand contributor build instructions, architecture modules, and local model setup</summary>

### Prerequisites

- **Ubuntu / Debian Linux:**
  ```bash
  sudo apt update
  sudo apt install -y build-essential pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev libsqlite3-dev curl git
  ```
- **macOS:** Install Xcode Command Line Tools (`xcode-select --install`).
- **Windows 10/11:** Install Visual Studio C++ Build Tools and Microsoft Edge WebView2 Runtime.
- **Rust Toolchain:** `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`

### Clone, Test & Build

```bash
git clone https://github.com/pro-aras/SBTA-App.git sbta-app
cd sbta-app
cargo test
cargo build --release
./target/release/sbta-live
```

Optional headless local web mode: `./target/release/sbta-live --headless --port 8795`

### Local Inference Runtime & Model Setup (Source Builds)

Prebuilt desktop installers bundle the local inference worker automatically. When building from source, build the inference server binary as `~/.local/bin/sbta-infer` and place the local reasoning GGUF model in `~/.local/share/sbta/models/aras-ai-4b-q4_k_m.gguf` (overridable via `SBTA_MODEL_PATH` / `SBTA_MODELS_DIR`).

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server -j
mkdir -p ~/.local/bin ~/.local/share/sbta/models
install -m 0755 llama.cpp/build/bin/llama-server ~/.local/bin/sbta-infer
curl -L -o ~/.local/share/sbta/models/aras-ai-4b-q4_k_m.gguf \
  "https://shariah.proaras.app/downloads/aras-ai-4b-q4_k_m.gguf"
```

### Source Layout (`#![forbid(unsafe_code)]`)

- `src/window.rs`: Native desktop window shell and IPC bridge.
- `src/server.rs`: Loopback HTTP/SSE/WebSocket server (see [API_CONTRACT.md](API_CONTRACT.md)).
- `src/vault.rs`: Encrypted local credential storage and secret interceptor.
- `src/shariah.rs` & `src/live_feeds.rs`: Pre-trade Shariah veto, 4-source consensus screening, News Radar, and Lunar Zakat calculations.
- `src/money.rs` & `src/ledger.rs`: Exact integer accounting and Two-Layer SQLite ledger.
- `src/harness.rs`, `src/brain.rs`, `src/fact_math_guard.rs`, `src/jepa_core.rs` & `src/cmm.rs`: Local AI coordinator with zero-restart brain hot-swap, in-process live cross-module context, Aras JEPA 4-state regime world model, Continuous Memory Machine (CMM), proactive briefings, and grounding verification.
- `src/spot_engine.rs` & `src/algo_evo.rs`: Unified 1x Halal Spot execution and walk-forward strategy evolution engine operating directly on the connected Binance API account (`testnet` or `live`) with signed-valence episodic memory, per-symbol cooldowns, and context-aware Shariah compliance unwind.
- `src/ip_monitor.rs`: Built-in public IP change detector with optional Telegram Bot alerts and one-click Chat ID discovery.
- `src/updater.rs`: Cryptographic release verification and pre-update backups.
- `training/`: Reproducible Colab training scripts for the Continuous Memory Machine (`train_cmm.py`) and VALET-weighted multi-turn fine-tuning (`generate_dataset.py`, `train_qlora_grpo.py`, `eval_aras_gate.py`).

</details>

---

## License & Contributing

Open an issue or pull request for bug reports, platform packaging improvements, or Shariah screening source integrations.
