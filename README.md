<p align="center">
  <img src="docs/images/sbta-banner.png" alt="SBTA: Halal Spot Crypto Desktop Manager and Local Aras AI" width="100%">
</p>

<h1 align="center">SBTA</h1>

<p align="center">
  <strong>Non-custodial Halal Spot crypto desktop software with four-source Shariah screening, exact Lunar Zakat tracking, an autonomous Binance Spot Testnet lab, and private on-device Aras AI.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Spot_Only-100%25_1x_Shariah-10B981?style=flat-square" alt="100% 1x Spot Shariah-only">
  <img src="https://img.shields.io/badge/Screening-4--Source_Consensus-0EA5E9?style=flat-square" alt="4-Source Consensus Screening">
  <img src="https://img.shields.io/badge/Aras_AI-Local_4B_On--Device-6366F1?style=flat-square" alt="Local On-Device Aras AI">
  <img src="https://img.shields.io/badge/Zakat-354d_Lunar_Hawl-F59E0B?style=flat-square" alt="Lunar Hawl and Zakat Engine">
  <img src="https://img.shields.io/badge/Practice_Lab-Binance_Spot_Testnet-8B5CF6?style=flat-square" alt="Autonomous Testnet Practice Lab">
  <img src="https://img.shields.io/badge/Vault-AES--256--GCM_Encrypted-18181B?style=flat-square" alt="AES-256-GCM Encrypted Vault">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#setup--installation-for-pc-and-laptops">Setup & Installation</a> ·
  <a href="#connecting-binance-spot-testnet-recommended-first">Testnet Setup</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#security--privacy-model">Security</a> ·
  <a href="#shariah-principles">Shariah Principles</a>
</p>

---

## Overview

SBTA is a standalone pure-Rust desktop application (`#![forbid(unsafe_code)]`) built for Muslims and disciplined Spot investors who want calm, local-first crypto portfolio management without cloud custody, margin, futures, or hidden telemetry.

Your funds never leave your own Binance Spot account. API keys are encrypted locally on your machine with **AES-256-GCM**, withdrawals remain permanently disabled, every coin is checked against four independent Shariah sources, and **Aras AI** runs locally on your own computer with zero cloud prompts.

> **Honest Disclosure:** SBTA is standalone desktop software, not a bank, broker, licensed investment advisor, or scholarly fatwa council. Aras AI runs stock local **`Qwen3-4B-Q4_K_M`** inference (`llama.cpp`) paired with SBTA's deterministic **Rust Fact & Math Guard** for exact financial and Zakat calculations. Always start on **Binance Spot Testnet** before ever connecting a live Spot account.

---

## Features

- **100% 1x Spot Shariah Discipline:** Strictly direct Spot ownership. Margin, leverage, perpetual futures, short selling, and interest-bearing lending are deterministically blocked in under 1 ms before any order can be prepared.
- **Daily Four-Source Shariah Consensus:** Evaluates coins across **SC Malaysia SAC**, **Fasset**, **Sharlife**, and **SharifBot (AAOIFI)**, clearly separating `Compliant`, `Under Review`, and `Excluded` assets with instant cycle controls.
- **Private On-Device Aras AI:** Local `Qwen3-4B-Q4_K_M` assistant running through a single shared loopback `sbta-infer` worker with live SSE token streaming, prompt KV caching, `<think>` tag filtering, safe declarative dashboard layout customization (with instant Undo), and zero cloud uploads.
- **Deterministic Rust Fact & Math Guard:** Exact fixed-point integer arithmetic (`i64` sub-fils at `10^-4` and satoshis at `10^-8`) handles balances, fee-adjusted Spot expected value, risk-capped sizing, and Zakat math so the local LLM never guesses numbers.
- **Two-Layer Ledger & 354-Day Lunar Zakat Engine:** Separates pure Spot trading performance from personal/card outflows with zero rounding drift, tracks your 354-day lunar Hawl cycle against Silver (595g) or Gold (85g) Nisab thresholds (`2.5%` lunar / `2.577%` solar), and computes charity purification if a held coin flips status.
- **24/7 Autonomous Binance Spot Testnet Practice Lab:** Safely benchmarks three side-by-side tracks on `https://testnet.binance.vision`: **Aras AI Evolving**, a static **Frozen Twin** baseline, and passive **BTC Buy & Hold**, complete with causal post-mortems.
- **AES-256-GCM Encrypted Vault & Pre-AI Secret Interception:** Exchange keys are encrypted on disk (`0600` local key), never returned by API endpoints, and automatically intercepted and redacted if accidentally pasted into Aras AI chat.
- **Native Desktop Craft:** Hardware-accelerated WebKitGTK/WRY native shell with Apple-HIG rounded corners, 8-direction window resizing, Light / Dark / Auto themes, multi-currency FX conversion, live News Radar (CoinDesk, CoinTelegraph, Decrypt, Binance), and double-verification safety locks for execution controls.

---

## Screenshots

### Overview (Dark & Light Modes)

| Dark Mode (Obsidian) | Light Mode |
| :---: | :---: |
| ![SBTA Overview Dark Mode](docs/images/overview-dark.png) | ![SBTA Overview Light Mode](docs/images/overview-light.png) |

### Guided Onboarding, Shariah Screening & Lunar Zakat

| Guided Guardrails Setup | Four-Source Shariah Screening | Statement & 354-Day Lunar Zakat |
| :---: | :---: | :---: |
| ![SBTA Onboarding Guardrails](docs/images/onboarding-guardrails.png) | ![SBTA Shariah Screening](docs/images/shariah-screening.png) | ![SBTA Statement and Zakat](docs/images/statement-zakat.png) |

---

## Setup & Installation for PC and Laptops

### System Requirements

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Ubuntu 22.04+ / Debian 12+ (Linux x64) | Ubuntu 24.04 LTS (Linux x64), macOS, or Windows 10/11 (from source) |
| **CPU** | 4-core x86_64 or ARM64 | 8-core CPU (for smooth local 4B AI streaming) |
| **RAM** | 8 GB (app alone uses <150 MB; Aras AI 4B needs ~4.5 GB) | 16 GB+ |
| **Disk Space** | 50 MB for SBTA app + ~2.6 GB for `Qwen3-4B-Q4_K_M.gguf` | 5 GB free SSD space |

---

### Option 1: Install on Ubuntu / Debian (`.deb` Package)

Download the latest signed `sbta_3.0.0_amd64.deb` from the [SBTA Website](https://shariah.proaras.app/#/download) or GitHub Releases, then install:

```bash
sudo apt update
sudo apt install ./sbta_3.0.0_amd64.deb
```

Launch from your application menu (**SBTA**) or terminal:

```bash
sbta-live
```

Runtime packages (`libsqlite3-0`, `libwebkit2gtk-4.1-0`, `libgtk-3-0`) are resolved automatically by `apt`.

---

### Option 2: Portable Linux Archive (`.tar.gz`)

For non-Debian Linux distributions or user-only installs without `sudo`:

```bash
tar -xzf sbta-linux-x64.tar.gz
cd sbta-3.0.0-linux-x64

# Install into ~/.local/bin and register desktop launcher + icon
./install-user.sh

# Launch SBTA
sbta-live
```

You can also run `./sbta-live` directly from the extracted directory without running `install-user.sh`.

---

### Option 3: Build from Source (Rust & Cargo)

#### 1. Install Build Prerequisites

**Ubuntu / Debian Linux:**

```bash
sudo apt update
sudo apt install -y build-essential pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev libsqlite3-dev curl git
```

**macOS:** Install Xcode Command Line Tools (`xcode-select --install`). Native WebView uses WKWebView via `wry`.

**Windows 10/11:** Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (Desktop development with C++) and Microsoft Edge WebView2 Runtime (preinstalled on Windows 11).

**Rust Toolchain (all platforms):**

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
```

#### 2. Clone & Build SBTA

```bash
git clone https://github.com/pro-aras/SBTA-App.git sbta-app
cd sbta-app

# Run the full Rust unit & integration test suite
cargo test

# Build optimized release binary
cargo build --release

# Launch the native desktop app
./target/release/sbta-live
```

> **Optional Headless Mode:** To run the local web interface without opening the native window (useful for servers or browser inspection), run `./target/release/sbta-live --headless --port 8795` and open `http://127.0.0.1:8795`.

#### 3. Build or Install `sbta-infer` (Local `llama.cpp` Inference Server)

Prebuilt `.deb` and `.tar.gz` packages bundle `sbta-infer`. When building from source, compile `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and install it as `sbta-infer`:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server -j

mkdir -p ~/.local/bin
install -m 0755 llama.cpp/build/bin/llama-server ~/.local/bin/sbta-infer
```

SBTA automatically locates `sbta-infer` in `SBTA_INFER_BIN`, alongside `sbta-live`, `~/.local/bin/sbta-infer`, or `/usr/bin/sbta-infer`.

---

### Step 4: Download the Local 4B GGUF Model for Aras AI

SBTA runs Aras AI 100% locally on your CPU using stock **`Qwen3-4B-Q4_K_M.gguf`** (~2.5 GB). Download it from Hugging Face into SBTA's local models directory:

```bash
mkdir -p ~/.local/share/sbta/models

curl -L -o ~/.local/share/sbta/models/Qwen3-4B-Q4_K_M.gguf \
  "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
```

Model discovery order (`src/harness.rs`):
1. `SBTA_MODEL_PATH` (explicit file path override)
2. `SBTA_MODELS_DIR` (directory override)
3. `$XDG_DATA_HOME/sbta/models/` or `~/.local/share/sbta/models/`
4. `<binary_dir>/models/` or `<binary_dir>/../share/sbta/models/`

SBTA coordinates **one shared `sbta-infer` process** across the desktop window and optional background Testnet daemon using `~/.local/share/sbta/vault/infer_endpoint.json`, keeping memory usage around ~4.5 GB instead of spawning duplicate workers.

---

### Connecting Binance Spot Testnet (Recommended First)

Start with free paper practice on Binance Spot Testnet (`https://testnet.binance.vision`) so zero real money is ever at risk:

1. Visit [testnet.binance.vision](https://testnet.binance.vision/) and sign in with GitHub to generate a **Spot Testnet API Key** and **Secret Key**.
2. Open **SBTA** and walk through the 5-step onboarding wizard:
   - Choose your display currency (`USD`, `AED`, `EUR`, `GBP`, `SAR`, `MYR`, etc.) and theme (**Light**, **Dark**, or **Auto**).
   - Set your risk guardrails (Max Allocation per Coin, Daily Loss Stop, Max Drawdown Pause, Cash Reserve Floor).
   - Configure your Shariah Nisab standard (`Silver 595g` or `Gold 85g`) and Lunar Hawl cycle day.
   - Select **Testnet Practice**, paste your Testnet API Key and Secret Key (encrypted locally in your AES-256-GCM vault), and click **Verify & Save**.
3. Click **Sync Binance** on Overview to inspect live Spot prices, Shariah consensus badges, and practice balances.
   - *Note:* Binance Spot Testnet pre-seeds hundreds of mock test assets in the account faucet; the structured **$2,000 benchmark sleeve** (Aras AI Evolving vs. Frozen Twin vs. BTC Buy & Hold) is tracked cleanly under **Performance -> Practice Lab**.
4. Optional 24/7 Practice Lab daemon:
   ```bash
   # Run a single Testnet evaluation cycle
   sbta-live --testnet-once

   # Or run continuously (default cycle interval: 900s, configurable via SBTA_TESTNET_CYCLE_SECS)
   sbta-live --testnet-daemon
   ```

---

### Optional: Connecting a Live Binance Spot Account Safely

When you are ready to monitor your real Binance Spot portfolio (or run strictly capped Spot advisory/execution):

1. In Binance **API Management**, create a **System-Generated** API key dedicated to SBTA.
2. **Permissions (CRITICAL):**
   - Enable **Reading** (required for balances and live sync).
   - Enable **Enable Spot & Margin Trading** only if you intend to place 1x Spot orders (SBTA enforces 1x Spot only and never uses margin or futures).
   - **LEAVE "Enable Withdrawals" UNCHECKED.** SBTA checks key permissions and refuses withdrawal-capable keys.
   - **LEAVE Futures, Universal Transfer, and Margin Loan UNCHECKED.**
3. Restrict access to your trusted IP address in Binance API Management whenever possible.
4. In SBTA, open **Account -> Exchange**, switch to **Live Spot**, and store your key in the encrypted local vault.
5. Keep execution **Paused** initially to verify balances, Shariah screening verdicts, Two-Layer accounting, and Zakat numbers. Toggling execution between **Paused** and **Active** is protected by SBTA's **Double-Verification Safety Modal** (explicit confirmation checkbox + 1.5-second press-and-hold lock) to prevent accidental clicks.

---

## Architecture

SBTA is built as a single pure-Rust workspace (`#![forbid(unsafe_code)]`, zero `.unwrap()` in production modules):

```text
+-------------------------------------------------------------------------+
|  Native Desktop Shell (src/window.rs: tao + wry WebKitGTK / WKWebView)  |
|  - Embedded single-file UI (ui/index.html, zero external JS/CSS CDNs)   |
|  - Transparent 16px HIG frame, 8-edge native resize, Light/Dark/Auto    |
+------------------------------------+------------------------------------+
                                     | Loopback HTTP + SSE + WebSocket
                                     | (127.0.0.1:8795, never bound public)
                                     v
+-------------------------------------------------------------------------+
|  Axum Local Server & Domain Core (src/server.rs)                        |
|                                                                         |
|  +----------------------+   +----------------------+   +--------------+ |
|  | Shariah Engine       |   | Rust Fact/Math Guard |   | Two-Layer    | |
|  | (src/shariah.rs)     |   | (fact_math_guard.rs) |   | SQLite WAL   | |
|  | - <1ms pre-trade veto|   | - Exact i64 money    |   | (ledger.rs)  | |
|  | - 4-source consensus |   | - Spot EV & sizing   |   | - 0.0000     | |
|  | - 354d Lunar Zakat   |   | - Grounding verifier |   |   reconciler | |
|  +----------------------+   +----------------------+   +--------------+ |
|                                                                         |
|  +----------------------+   +----------------------+   +--------------+ |
|  | AES-256-GCM Vault    |   | Shared AI Harness    |   | Testnet Lab  | |
|  | (src/vault.rs)       |   | (src/harness.rs)     |   | (testnet_lab)| |
|  | - 0600 local key     |   | - 1x sbta-infer      |   | - Evolving   | |
|  | - Pre-AI redaction   |   | - Qwen3-4B Q4_K_M    |   | - Frozen Twin| |
|  | - Withdrawals=false  |   | - SSE + KV cache     |   | - BTC B&H    | |
|  +----------------------+   +----------------------+   +--------------+ |
+-------------------------------------------------------------------------+
```

### Key Modules

- `src/window.rs`: Native desktop window shell (`tao` 0.30 + `wry` 0.47) with transparent rounded corners, 8-direction resize IPC, and external link safety validation.
- `src/server.rs`: Loopback Axum HTTP/SSE/WebSocket server serving the embedded UI and JSON APIs (see [API_CONTRACT.md](API_CONTRACT.md)).
- `src/vault.rs`: Air-gapped AES-256-GCM credential vault (`0600` key file) and pre-AI regex + Shannon-entropy secret interceptor.
- `src/shariah.rs` & `src/live_feeds.rs`: Sub-1ms deterministic pre-trade veto, daily 4-source Halal screening, unwind purification, News Radar RSS feeds, and Zakat calculator.
- `src/money.rs` & `src/ledger.rs`: Fixed-point integer minor-unit arithmetic (`i64`) and Two-Layer SQLite WAL accounting separating Spot trading from personal outflows.
- `src/harness.rs`, `src/brain.rs` & `src/fact_math_guard.rs`: Shared `sbta-infer` process coordinator, SSE chat streaming, Rust exact-math grounding bus, and declarative layout patch validator.
- `src/testnet_lab.rs` & `src/algo_evo.rs`: Autonomous Binance Spot Testnet evaluator comparing evolving strategies against a frozen twin and BTC Buy & Hold.
- `src/updater.rs`: Offline Ed25519 + SHA-256 release manifest signature verification.
- `training/`: Optional reproducible LoRA/GRPO fine-tuning and held-out evaluation scripts (`training/README.md`).

---

## Security & Privacy Model

- **Zero Cloud Custody:** Your crypto stays inside your own Binance account. SBTA connects directly from your desktop to Binance over TLS (`rustls`).
- **Encrypted Local Vault:** Exchange keys are encrypted with **AES-256-GCM** using a locally generated key stored with `0600` owner-only permissions under `~/.local/share/sbta/vault/` (configurable via `SBTA_VAULT_DIR`). Raw keys are never returned by HTTP APIs, never written into SQLite chat logs, and never injected into Aras AI prompts.
- **Pre-AI Secret Interception:** If you accidentally paste an API key or high-entropy secret into Aras AI chat, SBTA intercepts it before inference, encrypts it into the vault, and replaces it with `[REDACTED SECRET -> Encrypted in Vault]`.
- **Loopback-Only Binding:** Both the local UI/API server (`127.0.0.1:8795`) and the shared `sbta-infer` server bind strictly to loopback (`127.0.0.1`).
- **Cryptographically Signed Releases:** Software update checks verify Ed25519 signatures and SHA-256 artifact checksums before accepting any release manifest.
- **Zero Telemetry & Zero Trackers:** No analytics SDKs, no remote crash reporters, and no external CDN scripts.

---

## Shariah Principles

SBTA encodes strict, transparent Shariah Spot guardrails directly in deterministic Rust code (`src/shariah.rs`):

1. **1x Direct Spot Ownership Only:** Zero margin borrowing, zero leverage (`leverage <= 1.0`), zero short selling (`!is_short`), and zero interest-bearing staking or lending (`!uses_riba`).
2. **Deterministic Pre-Trade Veto (`<1 ms`):** Every order intent passes a hard-coded compliance gate before reaching any exchange client. Hard-excluded and non-compliant coins are rejected automatically.
3. **Multi-Source Consensus Visibility:** Every screened asset displays its per-source review across **SC Malaysia SAC**, **Fasset**, **Sharlife**, and **SharifBot (AAOIFI)** alongside a plain-language scholarly summary.
4. **Status-Flip Unwind & Purification:** If a previously compliant asset is reclassified as excluded, SBTA tracks exit proceeds against cost basis and computes any positive purification amount to route to charity.
5. **354-Day Lunar Zakat Tracking:** Tracks your lunar Hawl cycle against configurable **Silver (595g)** or **Gold (85g)** Nisab thresholds and shows both the **2.500% lunar** and **2.577% solar** Zakat estimates.

> *Disclaimer: Shariah screening methodologies vary among scholars and jurisdictions. SBTA provides transparent screening data and automated discipline tools to assist your personal due diligence, not formal religious rulings or tax/financial advice.*

---

## License & Contributing

See the repository license and open an issue or pull request for bug reports, platform packaging improvements, or Shariah screening source integrations.
