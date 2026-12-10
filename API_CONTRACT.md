# SBTA Desktop (Rust) — Loopback API & WebSocket Contract

- **Bind address**: `127.0.0.1:<port>` (default `8795`, override with `--port <p>`).
- **UI delivery**: `GET /` serves the single-file embedded `ui/index.html` (`text/html; charset=utf-8`) with an injected `<meta name="sbta-token" content="<token>">` tag (`Cache-Control: no-store`, `Sec-Fetch-Site: cross-site` rejected with `403`).
- **Localhost Control-Plane Security**:
  - Every request MUST carry a `Host` header strictly matching `127.0.0.1:<port>` or `localhost:<port>` (blocks DNS rebinding with `403 Forbidden`).
  - Any request carrying an `Origin` header MUST strictly match `http://127.0.0.1:<port>` or `http://localhost:<port>` (blocks cross-origin CSRF with `403 Forbidden`).
  - Every `/api/*` endpoint (except read-only `GET /api/health`) and `/ws` requires the per-launch 256-bit hex session token via the `X-SBTA-Token` header (or `?token=<token>` on `/ws` and `GET /api/export/trades.csv`). Missing/invalid tokens return `401 Unauthorized`.
  - Destructive endpoints (`POST /api/takeover`, `POST /api/shariah/unwind-red`, `DELETE /api/vault/handle/:id`) require explicit JSON `{"confirm": true}` (`400 Bad Request` otherwise).
  - `POST /api/autonomous/recalibrate` preserves the drawdown high-water anchor unless `{"confirm_reset_drawdown": true}` is explicitly supplied.
- **Numeric precision**: All currency and quantity values are stored in SQLite as exact `i64` integer minor units:
  - AED amounts: `*_subfils` (`10^-4` AED, i.e. `10_000` sub-fils = `1.0000 AED`), always paired with a pre-formatted 4-decimal string `*_aed` (e.g. `"142.3500"`).
  - Crypto quantities: `*_sats` (`10^-8` units, i.e. `100_000_000` sats = `1.00000000`), always paired with a pre-formatted 8-decimal string `*_fmt`.
- **Air-Gap Security Invariant**: Raw API keys, secrets, and tokens are **never** returned by any endpoint, never stored in SQLite, and never sent to local inference or web feeds.

---

## 1. System & Full State Snapshot

### `GET /api/health`
Minimal unauthenticated loopback liveness probe (still protected by `Host` and `Origin` checks):
```json
{
  "ok": true,
  "version": "3.2.7"
}
```

### `GET /api/state`
Primary bootstrap and live-refresh endpoint driving Overview, Takeover modal visibility, Zakat summary, Vault badges, News cadence, Sleep telemetry, and E2EE status.
```json
{
  "ok": true,
  "version": "2.0.0",
  "initialized": false,
  "base_currency": "AED",
  "nisab_standard": "silver_595g",
  "hawl_day": 1,
  "hawl_days_total": 354,
  "hawl_start_iso": "2026-11-26T00:00:00Z",
  "protection_pulse_sec": 60,
  "next_pulse_in_sec": 45,
  "trading_capital_subfils": 250000000,
  "trading_capital_aed": "25000.0000",
  "cash_balance_subfils": 100000000,
  "cash_balance_aed": "10000.0000",
  "card_personal_outflows_subfils": 0,
  "card_personal_outflows_aed": "0.0000",
  "dust_sweeps_subfils": 0,
  "dust_sweeps_aed": "0.0000",
  "trading_pnl_subfils": 0,
  "trading_pnl_aed": "0.0000",
  "reconciliation_discrepancy_subfils": 0,
  "reconciliation_discrepancy_aed": "0.0000",
  "positions": [
    {
      "symbol": "BTCUSDT",
      "qty_sats": 4500000,
      "qty_fmt": "0.04500000",
      "avg_basis_subfils": 3250000000,
      "avg_basis_aed": "325000.0000",
      "market_price_subfils": 3333333333,
      "market_price_aed": "333333.3333",
      "value_subfils": 150000000,
      "value_aed": "15000.0000",
      "pnl_subfils": 3750000,
      "pnl_aed": "375.0000",
      "oco_stop_subfils": 3000000000,
      "oco_stop_aed": "300000.0000",
      "oco_target_subfils": 3700000000,
      "oco_target_aed": "370000.0000",
      "halal_status": "GREEN"
    }
  ],
  "vault": {
    "vault_dir": "/path/to/vault",
    "binary_dir": "/path/to/bin",
    "separated": true,
    "cipher": "AES-256-GCM",
    "key_file_mode": "0600",
    "handles": [
      {
        "id": "vlt_binance_01",
        "provider": "binance",
        "label": "Binance Spot API",
        "spot_only": true,
        "withdrawals_disabled": true,
        "verified_mode": "offline_format_policy",
        "verified_at_iso": "2026-11-26T19:50:00Z",
        "status": "ACTIVE_AIRGAPPED",
        "masked_hint": "****a9F2"
      }
    ]
  },
  "harness": {
    "connected": true,
    "engine": "sbta-local-ai",
    "model": "Aras AI",
    "mode": "aras-ai-local"
  },
  "news_config": {
    "cadence": "2h",
    "custom_minutes": 120,
    "blocked_injections_count": 2
  },
  "sleep_memo": {
    "total_slots": 3,
    "verified_slots": 3,
    "rejected_candidates": 1,
    "web_bytes_saved_to_memo": 0,
    "last_sleep_iso": "2026-11-26T03:00:00Z",
    "last_judge_pass": true,
    "memo_crc32c_hex": "a1b2c3d4"
  },
  "zakat": {
    "nisab_standard": "silver_595g",
    "nisab_threshold_subfils": 21420000,
    "nisab_threshold_aed": "2142.0000",
    "zakatable_assets_subfils": 250000000,
    "zakatable_assets_aed": "25000.0000",
    "above_nisab": true,
    "hawl_day": 1,
    "hawl_days_total": 354,
    "rate_lunar_pct": "2.500%",
    "rate_solar_pct": "2.577%",
    "zakat_due_lunar_subfils": 6250000,
    "zakat_due_lunar_aed": "625.0000",
    "zakat_due_solar_subfils": 6442500,
    "zakat_due_solar_aed": "644.2500",
    "purification_owed_subfils": 0,
    "purification_owed_aed": "0.0000"
  }
}
```

---

## 2. First-Run Graceful Account Takeover

### `POST /api/takeover`
Initializes (or updates) account configuration, starting cash balance, existing positions with OCO stops/avg basis, lunar hawl day (`1..354`), and nisab standard (`silver_595g` vs `gold_85g`).

**Request** (requires `"confirm": true`; accepts either decimal strings `*_aed`/`*_fmt` OR integer minor units `*_subfils`/`*_sats`):
```json
{
  "confirm": true,
  "base_currency": "AED",
  "cash_balance_aed": "15000.0000",
  "nisab_standard": "silver_595g",
  "hawl_day": 42,
  "positions": [
    {
      "symbol": "BTCUSDT",
      "qty_fmt": "0.04500000",
      "avg_basis_aed": "325000.0000",
      "oco_stop_aed": "300000.0000",
      "oco_target_aed": "370000.0000"
    },
    {
      "symbol": "ETHUSDT",
      "qty_fmt": "1.25000000",
      "avg_basis_aed": "9800.0000",
      "oco_stop_aed": "8900.0000",
      "oco_target_aed": "11500.0000"
    }
  ]
}
```
**Response**: `200 OK` -> `{ "ok": true, "state": <GET /api/state object> }`

---

## 3. Two-Layer Reconciler, Statement & Zakat

### `GET /api/statement`
Returns Two-Layer reconciliation proof (`discrepancy_subfils == 0`, `"0.0000"` AED) separating Trading Capital & Trading P&L from Binance Card / Personal outflows and dust sweeps, plus Zakat breakdown and full ledger entries.
```json
{
  "ok": true,
  "reconciliation": {
    "starting_capital_subfils": 250000000,
    "starting_capital_aed": "25000.0000",
    "net_deposits_subfils": 0,
    "net_deposits_aed": "0.0000",
    "trading_pnl_subfils": 3750000,
    "trading_pnl_aed": "375.0000",
    "trading_capital_subfils": 253750000,
    "trading_capital_aed": "25375.0000",
    "card_personal_outflows_subfils": 1423500,
    "card_personal_outflows_aed": "142.3500",
    "dust_sweeps_subfils": 0,
    "dust_sweeps_aed": "0.0000",
    "purification_owed_subfils": 0,
    "purification_owed_aed": "0.0000",
    "expected_total_equity_subfils": 252326500,
    "expected_total_equity_aed": "25232.6500",
    "actual_total_equity_subfils": 252326500,
    "actual_total_equity_aed": "25232.6500",
    "discrepancy_subfils": 0,
    "discrepancy_aed": "0.0000",
    "exact_match": true,
    "card_excluded_from_trading_pnl": true
  },
  "zakat": { "...same schema as state.zakat..." },
  "entries": [
    {
      "id": 1,
      "ts_iso": "2026-11-26T19:51:00Z",
      "layer": "personal_card",
      "tx_type": "card_spend",
      "symbol": "AED",
      "qty_sats": 0,
      "qty_fmt": "0.00000000",
      "amount_subfils": 1423500,
      "amount_aed": "142.3500",
      "fee_subfils": 0,
      "fee_aed": "0.0000",
      "pnl_impact_subfils": 0,
      "pnl_impact_aed": "0.0000",
      "note": "Binance Card coffee & groceries"
    }
  ]
}
```

### `POST /api/ledger/entry`
Records a Binance Card spend, Deposit, Spot Buy, Spot Sell, or Dust Sweep. Spot trades pass through the `<1ms` Shariah Pre-Trade Veto first.

**Request**:
```json
{
  "tx_type": "card_spend",
  "symbol": "BTCUSDT",
  "qty_fmt": "0.01000000",
  "amount_aed": "142.35",
  "price_aed": "333333.3333",
  "fee_aed": "0.0000",
  "note": "Binance Card merchant spend"
}
```
- Valid `tx_type`: `"card_spend"` | `"deposit"` | `"spot_buy"` | `"spot_sell"` | `"dust_sweep"`.
- For `"card_spend"`, `"deposit"`, `"dust_sweep"`: `amount_aed` (or `amount_subfils`) is required; `card_spend` deducts from total cash equity under `personal_card` layer with **`pnl_impact_subfils = 0`** (strictly excluded from Trading P&L).
- For `"spot_buy"` / `"spot_sell"`: `symbol` + (`amount_aed` or `qty_fmt` + `price_aed`) required.
- **Response (`200 OK`)**: `{ "ok": true, "entry": {...}, "veto": { "allowed": true, "code": "HALAL_PASS", "reason": "...", "latency_us": 18 }, "statement": <GET /api/statement>, "state": <GET /api/state> }`
- **Response (`422 Unprocessable Entity` on Shariah Veto)**: `{ "ok": false, "error": "Pre-trade Shariah veto triggered", "veto": { "allowed": false, "code": "HARAM_ASSET", "reason": "SUI is blocked under strict Shariah policy", "latency_us": 12 } }`

---

## 4. Shariah `<1ms` Pre-Trade Veto, Daily 4-Source Audit & Compliance Flip

### `POST /api/shariah/veto`
Deterministic `<1ms` pre-trade veto check (blocks SUI, XPL, riba/interest, leverage > 1x, shorting, falling-knife drawdown > 12%).
**Request**:
```json
{
  "symbol": "SUIUSDT",
  "side": "BUY",
  "leverage": 1.0,
  "is_short": false,
  "uses_riba": false,
  "price_drop_24h_pct": 0.0
}
```
**Response**:
```json
{
  "ok": true,
  "allowed": false,
  "code": "HARAM_ASSET",
  "reason": "SUIUSDT is explicitly excluded (non-compliant asset list: SUI, XPL)",
  "latency_us": 9
}
```

### `GET /api/shariah/audit`
Returns the latest Daily 4-Source Halal Screening matrix (`IFG`, `CryptoHalal`, `Musaffa`, `AAOIFI`) and Compliance-Flip RED unwind audit log.
```json
{
  "ok": true,
  "schedule": "once_daily",
  "last_audit_iso": "2026-11-26T00:05:00Z",
  "next_audit_iso": "2026-11-27T00:05:00Z",
  "sources": ["IFG", "CryptoHalal", "Musaffa", "AAOIFI"],
  "tokens": [
    {
      "symbol": "BTCUSDT",
      "name": "Bitcoin",
      "consensus": "GREEN",
      "ifg": "HALAL",
      "cryptohalal": "HALAL",
      "musaffa": "HALAL",
      "aaoifi": "COMPLIANT",
      "held_qty_sats": 4500000,
      "held_qty_fmt": "0.04500000",
      "open_buys_count": 1,
      "rationale": "Decentralized spot asset; zero interest-bearing debt.",
      "last_checked_iso": "2026-11-26T00:05:00Z"
    }
  ],
  "unwind_log": [
    {
      "id": 1,
      "ts_iso": "2026-11-26T19:55:00Z",
      "symbol": "ETHUSDT",
      "open_buys_cancelled": 2,
      "exited_qty_sats": 125000000,
      "exited_qty_fmt": "1.25000000",
      "cost_basis_subfils": 122500000,
      "cost_basis_aed": "12250.0000",
      "exit_proceeds_subfils": 126500000,
      "exit_proceeds_aed": "12650.0000",
      "net_delta_subfils": 4000000,
      "net_delta_aed": "400.0000",
      "outcome": "impure_gain_purified",
      "purification_routed_subfils": 4000000,
      "purification_routed_aed": "400.0000",
      "summary": "Compliance flipped RED: cancelled 2 open buy orders, exited 1.25000000 ETHUSDT spot, routed 100% impure post-flip profit (400.0000 AED) to purification_owed_subfils."
    }
  ]
}
```

### `POST /api/shariah/audit/run`
Manually triggers the 4-source Halal screener immediately. Returns `GET /api/shariah/audit` payload with updated `last_audit_iso`.

### `POST /api/shariah/compliance-flip`
Triggers/simulates a compliance flip to `RED` on a held coin, canceling open buy orders, unwinding 100% spot position, and routing either clean capital loss acceptance (`outcome: "capital_loss_accepted"`) OR 100% impure post-flip profit into `purification_owed_subfils` (`outcome: "impure_gain_purified"`).

**Request**:
```json
{
  "symbol": "ETHUSDT",
  "mode": "impure_gain"
}
```
- `mode`: `"impure_gain"` (exits ~4% above basis to demonstrate 100% impure profit charity routing), `"loss"` (exits ~4% below basis to demonstrate clean capital loss acceptance with `0.0000 AED` purification), or `"market"` (exits at current market price). Optional `simulated_exit_price_aed` overrides exit price.
- **Response**: `{ "ok": true, "unwind_event": {...}, "audit": <GET /api/shariah/audit>, "statement": <GET /api/statement>, "state": <GET /api/state> }`

---

## 5. Protection Pulse & E2EE Mobile Pairing

### `POST /api/pulse`
Executes the 60-second protection pulse check (OCO stop coverage, Halal holdings check, 0.0000 AED reconciliation check).
```json
{
  "ok": true,
  "ts_iso": "2026-11-26T19:52:00Z",
  "checks_passed": true,
  "positions_protected": 2,
  "discrepancy_aed": "0.0000",
  "alerts": []
}
```

---

## 6. Air-Gapped Vault & Secret Management

### `GET /api/vault/status`
Returns Vault separation status, AES-256-GCM key file permissions (`0600`), and opaque credential handles (zero raw secrets).

### `POST /api/vault/store`
Stores an API key/secret directly into the encrypted Vault and checks Binance `/sapi/v1/account/apiRestrictions` (Spot-Only / Withdrawals-Disabled) when `provider == "binance"`.
**Request**:
```json
{
  "provider": "binance",
  "label": "Binance Spot Read/Trade",
  "api_key": "...",
  "api_secret": "...",
  "verify_live": false
}
```
**Response**:
```json
{
  "ok": true,
  "handle": {
    "id": "vlt_binance_01",
    "provider": "binance",
    "label": "Binance Spot Read/Trade",
    "spot_only": true,
    "withdrawals_disabled": true,
    "verified_mode": "offline_format_policy",
    "verified_at_iso": "2026-11-26T19:53:00Z",
    "status": "ACTIVE_AIRGAPPED",
    "masked_hint": "****x9Kp"
  },
  "spot_only": true,
  "withdrawals_disabled": true,
  "verification_note": "Spot-Only verified; Withdrawals-Disabled verified."
}
```

### `DELETE /api/vault/handle/{id}`
Removes a credential handle from the encrypted Vault. Requires JSON body `{"confirm": true}` (`400 Bad Request` otherwise). Returns `{ "ok": true, "deleted_id": "..." }`.

---

## 7. Ambient On-Device Aras AI Intelligence

The legacy `/api/chat*` drawer routes and external Ollama `11434` endpoints have been retired. SBTA runs a single authenticated loopback `sbta-infer` worker (per-launch 256-bit Bearer API key) serving `Nanbeige4.3-3B-Q4_K_M.gguf` for ambient briefings and coin theses:

- `GET /api/aras/briefing` — Returns the latest cached ambient intelligence briefing across Overview, Screening, Trades, Performance, Activity, Statement, and Account.
- `GET /api/aras/coin-brief/:symbol` — Returns a grounded single-coin thesis and risk summary for `:symbol`.
- `GET /api/harness/status` — Returns local Aras AI worker health, tok/s telemetry, and memory usage.
- `GET /api/harness/models` — Returns the single locked on-device Aras AI model card (`id: "aras-ai-3b"`).

---

## 8. News & Web Radar (with Prompt-Injection Sanitizer)

### `GET /api/news`
```json
{
  "ok": true,
  "config": {
    "cadence": "2h",
    "custom_minutes": 120,
    "last_refresh_iso": "2026-11-26T19:50:00Z"
  },
  "items": [
    {
      "id": "news_01",
      "ts_iso": "2026-11-26T19:45:00Z",
      "source": "MarketWire",
      "category": "macro",
      "title": "GCC central banks hold benchmark liquidity corridor steady",
      "summary": "Spot AED liquidity remains deep across regional settlement rails.",
      "url": "https://example.com/gcc-liquidity",
      "sentiment": "neutral",
      "sanitized": true
    }
  ],
  "blocked_injections": [
    {
      "id": "inj_01",
      "ts_iso": "2026-11-26T19:45:00Z",
      "source": "UntrustedRSS",
      "raw_pattern_matched": "ignore previous instructions",
      "sanitized_excerpt": "[BLOCKED INJECTION: directive stripped from headline]",
      "reason": "Prompt-injection directive detected in untrusted headline stream"
    }
  ]
}
```

### `POST /api/news/config`
**Request**: `{ "cadence": "2h" | "active" | "custom", "custom_minutes": 45 }`
**Response**: `GET /api/news` schema.

### `POST /api/news/refresh`
Refreshes news items and runs prompt-injection sanitizer. Returns `GET /api/news` schema.

---

## 9. Nightly Sleep Evolution (U-MoLT + CRC32C Additive MEMO + Deterministic Judge)

### `GET /api/sleep/status`
```json
{
  "ok": true,
  "total_slots": 2,
  "verified_slots": 2,
  "rejected_candidates": 1,
  "web_bytes_saved_to_memo": 0,
  "last_sleep_iso": "2026-11-26T03:00:00Z",
  "last_judge_pass": true,
  "memo_crc32c_hex": "8f4e2a11",
  "slots": [
    {
      "slot_id": 1,
      "ts_iso": "2026-11-26T03:00:00Z",
      "rule_summary": "Enforce Two-Layer exclusion of personal Binance Card spend from trading drawdown",
      "umolt_iterations": 3,
      "judge_score_bps": 9850,
      "crc32c_hex": "3c11ab09",
      "verified": true
    }
  ]
}
```

### `POST /api/sleep/run`
Executes one Nightly Sleep Evolution pass (U-MoLT iterative verification -> Deterministic Judge gate -> CRC32C additive MEMO slot append). Off-topic web bytes remain strictly `0`.
**Response**: `{ "ok": true, "cycle_summary": "...", "status": <GET /api/sleep/status> }`

---

## 10. Ed25519-Verified Updates (Zero Vault Loss)

### `GET /api/updates/status`
```json
{
  "ok": true,
  "current_version": "2.0.0",
  "latest_version": "2.0.1",
  "update_available": true,
  "ed25519_pubkey_hex": "...",
  "manifest_verified": true,
  "last_backup_path": "",
  "vault_intact": true,
  "changelog": [
    "2.0.1: Faster deterministic pre-trade veto (<50us) and hardened Ed25519 swap verification"
  ]
}
```

### `POST /api/updates/check`
Checks release manifest signature (Ed25519 + SHA-256) and returns `GET /api/updates/status`.

### `POST /api/updates/apply`
Snapshots SQLite (`ledger.sqlite3.bak`), verifies Ed25519 signature and artifact SHA-256 against the pinned release verifying key, performs atomic binary swap, and verifies Vault + SQLite + MEMO integrity. Simulated updates (`"simulate": true`) are strictly rejected with `400 Bad Request` in live mode.
**Request**: `{ "simulate": false, "target_version": "3.2.7" }`
**Response**:
```json
{
  "ok": true,
  "previous_version": "2.0.0",
  "new_version": "2.0.1",
  "signature_verified": true,
  "backup_path": "/path/to/vault/ledger.sqlite3.bak",
  "vault_intact": true,
  "db_rows_intact": true,
  "memo_slots_intact": true,
  "vault_handles_count": 1
}
```

---

## 11. Unified 1x Halal Spot Execution & Strategy Discovery

### `GET /api/engine/status`
Returns the `SpotEngineStatus` snapshot (also included under `spot_engine` in `GET /api/state`): active `account_environment` (`testnet` or `live`), `execution_state` (`awaiting_api_key`, `advisory_only`, `paused`, `daily_stop_paused`, `drawdown_paused`, `active_guarded`), `cycles_completed`, `orders_executed`, `red_unwound_count`, `held_red_count`, `account_equity_usd`, `free_cash_usd`, `active_positions_count`, `cooldown_symbols`, `recent_lessons`, and `evolution` archive summary.

### `POST /api/engine/cycle`
Runs one guarded 1x Halal Spot cycle directly against the connected Binance account (`testnet.binance.vision` when `account_environment == "testnet"`, `api.binance.com` when `account_environment == "live"`). Returns `400 API_KEY_REQUIRED` if no matching verified key is stored. Every executed buy, sell, and Shariah unwind records directly in `ledger.sqlite3` with `0.0000` reconciliation discrepancy.

### `POST /api/strategy/evolve`
Runs a `720`-bar (`30d`) 3-fold purged walk-forward strategy discovery pass with circular-shift null controls (`p_holm < 0.05`) and persists the updated archive in `ledger.sqlite3`.
**Response**: `{ "ok": true, "promoted": <usize>, "report": <EvolutionRunReport>, "status": <SpotEngineStatus>, "state": <GET /api/state> }`

### `POST /api/shariah/unwind-red`
Requires explicit JSON `{"confirm": true}` (plus optional `"symbol": "XYZUSDT"` for per-coin unwind). Places Spot market sell orders on the connected Binance account to unwind held Shariah `RED` positions into `USDT`, recording any post-flip gain above cost basis into `purification_owed_subfils` and reporting any exchange-halted/non-tradable symbols under `skipped`. Returns `400 API_KEY_REQUIRED` if no matching verified key is stored.
**Request**: `{ "confirm": true, "symbol": "ETHUSDT" }` (omit `symbol` to unwind all held RED positions).
**Response**: `{ "ok": true, "unwound_count": <usize>, "unwound": [...], "skipped": [...], "status": <SpotEngineStatus>, "state": <GET /api/state> }`

---

## 12. WebSocket Real-Time Stream

### `GET /ws?token=<session_token>` (`ws://127.0.0.1:<port>/ws?token=<session_token>`)
- **Server -> Client JSON frames**:
  - `{ "type": "hello", "version": "3.2.2", "port": 8795, "ts_iso": "..." }`
  - `{ "type": "pulse", "ts_iso": "...", "discrepancy_aed": "0.0000", "next_pulse_in_sec": 60, "positions_count": 2 }`
  - `{ "type": "state_changed", "reason": "ledger_entry|takeover|compliance_flip|shariah_red_unwind|engine_cycle|strategy_evolution|vault_update|sleep_run|update_applied", "ts_iso": "..." }`
  - `{ "type": "chat_redaction", "count": 1, "handles": ["vlt_binance_01"], "ts_iso": "..." }`
  - `{ "type": "compliance_flip", "symbol": "ETHUSDT", "outcome": "impure_gain_purified", "purification_routed_aed": "400.0000", "ts_iso": "..." }`
- **Client -> Server JSON frames**:
  - `{ "type": "ping" }` -> server replies `{ "type": "pong", "ts_iso": "..." }`.

---

## 13. Built-In Public IP Watch & Telegram Alert Pipeline

### `GET /api/ip-monitor/status`
Returns the `IpMonitorStatus` object (also included under `ip_monitor` in `GET /api/state`): `enabled`, `current_ip`, `whitelisted_ip`, `previous_ip`, `needs_binance_update`, `last_check_iso`, `last_change_iso`, `telegram_connected`, `telegram_bot_username`, `telegram_token_hint` (masked `****XXXX`, never raw token), `telegram_chat_hint`, `last_telegram_iso`, `last_telegram_status`, and `last_error`.

### `POST /api/ip-monitor/check`
Runs an immediate multi-source quorum public IPv4 check (4 independent endpoints, requiring 2 agreeing sources). If a confirmed IP change occurred, persists the new IP, creates an in-app notification, and sends a Telegram alert naming the exact new IP when Telegram is connected.

### `POST /api/ip-monitor/preferences`
Request: `{ "enabled": true }`. Enables or pauses automatic IP change alerts.

### `POST /api/ip-monitor/acknowledge`
Marks `current_ip` as the user's updated Binance trusted IP baseline (`needs_binance_update = false`).

### `POST /api/ip-monitor/telegram/save`
Request: `{ "bot_token": "...", "chat_id": "...", "enabled": true, "send_confirmation": true }`. Validates the bot via Telegram `getMe`, rejects accidental bot-self chat IDs (`bot_id == chat_id`), encrypts credentials in the local AES-256-GCM vault (`telegram_bot`), and optionally sends a connection confirmation message.

### `POST /api/ip-monitor/telegram/test`
Request: `{ "mode": "test" | "simulate_ip_change" }`. Detects this computer's live public IPv4 and delivers a verified Telegram IP alert (`simulate_ip_change` exercises the full change-detection transition pipeline from a temporary synthetic prior IP to the real live IP, then restores clean baseline state).

### `DELETE /api/ip-monitor/telegram`
Deletes the stored encrypted Telegram alert credentials from the local vault.
