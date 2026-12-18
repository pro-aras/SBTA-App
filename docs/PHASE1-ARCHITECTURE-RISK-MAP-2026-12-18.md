# Phase 1 — Architecture, Dependency & Risk Map (SBTA-App)

> edit: OpenCode (DeepSeek V4.1 Flash), 2026-12-18 — read-only Phase 1 mapping and risk register; no source changes.

Date: 2026-12-18 (read-only inspection; no production service was running during inspection)
Repo: `/data/SBTA/SBTA-App` (branch `fix/reliability-audit-2026-12-18`, base `28d2121`)
Baseline verified earlier this session:
- `cargo test --workspace --locked`: **132 passed, 0 failed**
- `cargo test -p sbta-features --locked`: **4 passed, 0 failed**
- `cargo fmt --all -- --check`: pre-existing formatting diffs across repo (not touched)
- `rustc`/`cargo` 1.99.0; GLib 2.88.0
- Tests must run with proxy env vars unset (`env -u HTTP_PROXY ... cargo test`).
- Live user state (`~/.local/share/sbta/vault/ledger.sqlite3`) was only opened read-only.
- Observed processes during audit: `sbta-web` (127.0.0.1:8788, Website, not this app) and
  `sbta-infer` (127.0.0.1:34591, llama.cpp worker). No `sbta-live` process was running.

---

## 1. Startup, shutdown, persistence, model lifecycle

| Concern | Location | Notes |
|---|---|---|
| CLI entry | `src/main.rs::main` (73) | `--version`, `--headless`, `--port`, `--apply-update-sim`, `--sign-manifest` (reads seed from env only, never prints). |
| Vault + ledger init | `src/main.rs` (125-138) | `VaultManager::open_default()` then `LedgerDb::open(vault.vault_dir())`. Failure exits 1. |
| Server bind | `main.rs::bind_loopback` | Loopback-only listener; headless path `axum::serve(...).with_graceful_shutdown(shutdown_signal())` (169-170). GUI path spawns a thread running Axum (183-213). |
| SQLite open/migrate | `src/ledger.rs::open` (782-818) | WAL + `synchronous = FULL` + `foreign_keys = ON`. If `user_version < TARGET_SCHEMA_VERSION (14)` and existing DB: `rotate_and_copy_backup` → `ledger.sqlite3.bak` (result ignored, 805), then `run_migrations` (v1..v14 at 7352-7860). Then `seed_defaults_if_empty`, `repair_full_ledger_sums_if_needed`, `backfill_executed_spot_trades_if_empty`. |
| Backup helpers | `ledger.rs` (~975-990, 7880+) | Checkpoints WAL, rotates `.bak` → `.bak.prev`, copies DB. |
| Model process | `src/harness.rs::QwenHarness` (383+), `OwnedWorker` (283+) | Manages a **separate `sbta-infer` child process** (llama.cpp server) via `infer_endpoint.json` registry; `Drop for QwenHarness` (406) terminates owned worker. Never runs model weights in-process. |
| Default model | `harness.rs` (31-37) | `MODEL_CANDIDATES = ["Nanbeige4.3-3B-Q4_K_M.gguf"]`, `DEFAULT_MODEL_FILENAME`, download URLs + SHA-256. Observed live process matches `Nanbeige4.3-3B-Q4_K_M.gguf`. Older comments still say "4B" in places. |
| Timeouts | `binance.rs` (129-131), `harness.rs`, `live_feeds.rs`, `brain.rs`, `ip_monitor.rs` | Binance HTTP client 10s; harness completion 180s / health 2.5s; feeds 12s; brain 30-45s/5-12s; IP monitor 5s. |
| AppState | `src/server.rs` (83-193) | Vault, ledger, `BrainEngine`, `SystemGuard`, broadcast channel (cap 64), `engine_cycle_gate`, `exchange_sync_lock`, `jepa_resolve_lock`, `auto_sync_status`, per-launch session token. |

## 2. Process/thread & scheduler map (`src/server.rs`)

`build_router` spawns background tasks only when a Tokio runtime is current (519).

| Task | Lines | Cadence | Error handling |
|---|---|---|---|
| System reliability `probe_and_heal` | 521-548 | start +45s, then 60s | Broadcasts on event; no persisted last-error. |
| Binance auto-sync | 560-673 | start +6s, then 60s | Holds `exchange_sync_lock` across network IO. `-2015` triggers IP check. Every 5th tick recalibrates (`recalibrate_live`). Errors only stored in `auto_sync_status`; no backoff. Calls `refresh_ecosystem("binance_auto_sync")` each tick. |
| Ambient pre-warm / auto model download | 676-702 | +10s / +5s | Best-effort; gated by env `SBTA_DISABLE_AUTO_MODEL_FETCH`. |
| JEPA due-episode watcher | 710-750 | every 2s | SQLite-only unless due; `jepa_resolve_lock`; broadcasts `jepa_post_mortem`. |
| **Engine loop** | 753-943 | start +25s, then 60s | Every 5th tick resolves JEPA due episodes; JEPA shadow improvement if stale ≥1800s or tick≥5 (`try_lock` on `engine_cycle_gate`); Aras Core evolution if stale ≥12h or tick≥10 (`try_lock`); actual `run_cycle` only when onboarding complete, not paused, `ai_mode != advisory`, matching key, and `engine_last_cycle_iso` ≥600s stale (898-926). Acquires gate → `exchange_sync_lock` → `jepa_resolve_lock`. **`run_cycle` errors are silently dropped** (`if ...is_ok()`, 926-929). |
| Shariah audit | 949-1005 | start +20s, then hourly | Runs only when `last_audit_iso` ≥ **86,400s** old; live fetch fallback to 4-source; failure retains old screening; no structured error status. |
| IP monitor | 1010-1035 | start +8s, then 120s | — |
| WebSocket | 3959-4016 | 60s `pulse` | Sends `hello`, subscribes to broadcast; replies `pong` only if incoming text contains substring `"ping"` (not JSON-parsed). |
| Auth middleware | 1180-1268 | — | Host check, Origin check, `Sec-Fetch-Site` on `/`, constant-time `X-SBTA-Token`; query `token` only for `/ws` and `GET /api/export/trades.csv`. |

No scheduler exists for sleep evolution (manual `/api/sleep/run` only), news refresh (lazy 600s cache in `brain.get_live_news_feed`; `news_cadence` meta stored but unused for TTL), or updates (UI-triggered; downloads run on a thread in `updater.rs`).

## 3. API and UI surface

- 88 routes registered in `server.rs` (1039-1131). Major groups: state/health, profile, notifications, coins, Shariah, zakat, ledger/statement/outflows/trades/export, engine/strategy/sleep/JEPA/CMM, harness/model management, layout, updates, Binance/vault, autonomous recalibrate, IP monitor, news, tickers/chart, WebSocket.
- `AppState::build_state_json` (243-517) returns a large state blob (profile, positions, statement, vault status, harness status, news, sleep, layout+revisions, decisions, outflows, performance, fx, current version, sync info, ambient, etc.).
- `refresh_ecosystem` (204-225): reconcile notifications → `brain.refresh_live_context` → spawn ambient LLM refresh. Most mutating handlers call it and broadcast `state_changed`.
- UI is a single embedded monolith: `ui/index.html` (~16,253 lines, JS at end).
  - Boot (16230-16247): `GET /api/state` → `loadArasBriefing()`, `loadTickers()` (45s timer), `loadStatement()`, `loadExecutedTrades()`, `loadUpdatesStatus()`, `connectWs()`.
  - Lazy page loads via `switchPage()` (9537-9547): screening → `/api/shariah/audit`, news → `/api/news`, performance → `/api/algorithms`.
  - `apiJson()` (8197-8224) adds token, throws structured `Error` on `!res.ok`; many `.catch {}` blocks still swallow failures.
  - WebSocket (16170-16208): handles `telemetry` (merges into `state.live_telemetry`), state-change events → 400ms debounced `/api/state` refetch, `aras_proactive_note` → toast; ignores `hello`, `pulse`, `chat_redaction`. Reconnect 5s only when `!document.hidden`; if closed while hidden there is no `visibilitychange` reconnect trigger.
  - Never calls (despite existing): `/api/decisions`, `/api/performance`, `/api/takeover`, `/api/shariah/veto`, `/api/harness/status|models|switch-model|bench`, `/api/binance/*`, `/api/vault/status|verify-preview`, `/api/cmm/status`, `/api/jepa/status|evolve`, `/api/system/reliability`, `/api/sleep/*`, `/api/engine/*`, `/api/strategy/evolve`, `/api/updates/apply`, `/api/pulse`, `/api/fx`, `GET /api/notifications`.
- `API_CONTRACT.md` documents ~30 endpoints; omits many implemented routes, the real `/api/state` shape is far larger than its sample, several WS frames/reasons are undocumented, and `/api/sleep/run` omits current extras. It is out of sync with code.

## 4. Trading cycle, execution, ledger (money path)

- Decision input: live tickers/klines fetched in `SpotEngine::run_cycle` (klines 1h + 1m per symbol, news feed concurrently, 1380-1405).
- News classification LLM boundary (spot_engine 1437-1472): at most 1 headline per cycle (`llm_news_reviews < 1`), only when intensity ≥6 and symbol mentioned; cached in `app_meta` under `news_cls_v2:...`; passed through `sanitize_llm_news_override` (cannot invent Shariah blocks for green coins).
- Hard risk inputs (spot_engine 1510-1603): profile caps (`max_coin_alloc_pct`, `reserve_cash_pct`, daily loss stop, max drawdown pause), autonomous calibration clamped under user limits, flow-free daily loss stop and active drawdown computed from synced account + statement. Hit flags persisted in `app_meta` (`engine_daily_stop_hit`, `engine_dd_pause_hit`).
- Allocation: `brain.step_aras_core_allocation_persisted` (brain.rs 1009-1036) → `ArasCoreEngine::step_and_allocate_with_eligibility`; exports online meta-learner state to `app_meta["aras_core_online_state_v1"]`.
- Portfolio weights/eligibility: Shariah GREEN/RED maps, user excluded coins, pinned/cycle coins, `manage_existing_holdings` opt-in (`spot_engine.rs::resolve_candidate_universe` 429+; maps built 1629-1697).
- Execution:
  - Sell path: `place_spot_order(..., "SELL", ...)` (spot_engine 1980-1990); on filled result: bumps counters, adds `net_quote_qty` to in-memory free cash, calls `ledger.record_executed_spot_sell(...)` and **ignores the Result** (2001-2009); position-meta delete/upsert also `let _ =` (2028-2032).
  - Buy path: `place_spot_order(..., "BUY", ...)` (2234-2244); on filled: decrements free cash, calls `ledger.record_executed_spot_buy(...)` **ignoring Result** (2265-2275), then `upsert_position_meta` ignored (2276+).
  - Result: an exchange fill can exist with no durable ledger entry / position meta, yet the cycle continues and the next cycle can trade again. There is **no reconciliation-required state or gate** in code (verified by grep).
- Ledger atomic writers: `LedgerDb::record_executed_spot_buy` (ledger.rs 5625+), `record_executed_spot_sell` (5800+) update account config/positions/entries/statement sums; statement reconciliation is computed in `compute_statement`.
- Exchange auto-sync: `sync_live_binance_balances_with_origin` (ledger.rs 4339+).
- Timeouts: `binance.rs` HTTP client 10s, `pool_max_idle_per_host(6)`, proxy opt-in only.

## 5. Unified learning loop — as built (Aras Core / JEPA / AlgoEvo / CMM / LLM)

### 5.1 Aras Core (allocator + evolution)
- Live allocation: `BrainEngine::step_aras_core_allocation_persisted` (brain.rs 1009-1036) + `ArasCoreEngine::step_and_allocate_with_eligibility`.
- Evolution pass: `BrainEngine::run_aras_core_evolution_pass` (brain.rs 1085-1443). Aligns ≥120-bar panels (up to 10 symbols), diagnoses loss causes (`LossCausationEngine`), persists significant weaknesses, generates candidates via `synthesize_counter_algorithms`, runs strict 4-control falsification (`falsify_candidate_strict`), starts probation via `ProbationTracker::start_probation(best_cand, panel.len(), 72, 150.0, 0.12)` (brain.rs 1350-1355; 25% capital blend at `aras_core.rs` ~4352), and saves live weights with `guard.save_live()` **ignoring the Result** (brain.rs 1360-1362). Journal persisted via `record_aras_core_evolution` (1428-1438).
- Probation lifecycle: `ProbationTracker` in `aras_core.rs` (~4282-4450, 7151-7176 tests); promotions/rollbacks happen through `observe_bar` during allocation steps.
- Checkpoint format: `save_aras_core_atomic` / `load_aras_core_with_fallback` (aras_core.rs 1648-1696) with CRC32C and `.prev` fallback; `ArasCoreEngine::load_or_init` (5570-5590) falls back to seed then untrained state.
- Trigger: server engine loop (12h stale or tick≥10) and engine evolution path; also `spot_engine` calls.

### 5.2 JEPA (world model, causal hypotheses, efference episodes)
- Engine/weights: `JepaEngine::load_default` / `load_with_live_path` (jepa_core.rs 959-1040); default live path `default_live_jepa_path()`.
- Shadow training & promotion: `SpotEngine::run_jepa_shadow_improvement` (spot_engine 836-1092):
  - resolves due episodes first (843);
  - builds 8-pair ≥400-bar panel + 2,400-bar paginated 1h history, aligned; 68% train boundary; multisource 1s/1m/1d checkpoints strictly ≤ `train_end_ts_ms` (925-975);
  - builds replay training samples from resolved episodes older than `train_end_ts_ms`, **skipping episodes whose parsed `obs_json` has <12 elements** (983-1024);
  - demotes invalid hypotheses; `verify_shadow_and_promote_multiscale` (five judges) in blocking thread (1048-1063);
  - persists `jepa_last_evolve_iso` and report; if promoted: `save_jepa_atomic` then `reload_jepa_weights`; **if save fails, promotion log/decisions still record the promotion** (1069-1088);
  - **no explicit rollback/probation tracker** analogous to Aras Core; relies on atomic save + `.prev` fallback.
- Episode lifecycle:
  - Commit: `SpotEngine::run_cycle` (spot_engine 1781-1838) logs up to 6 receipts/cycle into `jepa_efference_episodes`, deduped per symbol+action per 3600s. **Current code writes `obs_json: "[]"`, `branches_json: "[]"`, and action labels `SPOT_BUY` / `SPOT_TRIM` / `HOLD_SPOT` / `WAIT_CASH`.**
  - Resolve: `SpotEngine::resolve_due_jepa_episodes` (713-830) fetches prices, parses `obs_json` into `[f32; 24]` (zeros when malformed/empty, 761-765), computes `ActionPrimitive::from_code(&ep.chosen_action)` (766), calls `run_single_factor_post_mortem`, `ledger.resolve_jepa_episode`, updates hypotheses/trials, emits lesson.
  - Mapping defect: `ActionPrimitive::from_code` (jepa_core.rs 233-243) recognizes `BUY_SMALL, BUY_FULL, BUY_SPOT, HOLD, TRIM_35, TRIM_50, TRIM, TRAIL_TIGHT, EXIT_SPOT, SELL` and maps everything else (including `SPOT_BUY`, `SPOT_TRIM`, `HOLD_SPOT`) to `WaitCash`. `compute_realized_action_net_bps(WaitCash, ..) = 0` (jepa_core.rs 2184-2210), so live-receipt realized rewards are always 0 and fibers are mis-attributed.
  - `brain.step_jepa_symbol_bars` / `step_jepa_symbol_multiscale` has **no production callers** (only definition, brain.rs 2474-2533); `plan_jepa_counterfactual` likewise no production callers. JEPA recurrent state is not advanced in the live cycle.
  - Historical evidence: live DB has 1,410 episodes (latest 2026-12-11), all with non-empty 16-float `obs_json` (152-224 bytes) and non-empty `branches_json` (CounterfactualBranch arrays); 1,368 resolved; 18 hypotheses. `git log -S 'obs_json: "[]"'` shows this literal was introduced by `28d2121` (2026-12-17) in `spot_engine.rs`; the production insert itself only appears in `28d2121`. Earlier commits had the insert API but no live caller. So current code **regressed/yet has never populated a rich live receipt**.
  - Note: existing `branches_json` schema is `Vec<CounterfactualBranch>` (jepa_core.rs 670-685), produced by `evaluate_counterfactual_branches` / `JepaEngine::plan_counterfactual`.

### 5.3 AlgoEvo (strategy search/evaluation)
- `algo_evo.rs::run_evolution_cycle` (3682-3920):
  - evaluates RED adversarial control through `evaluate_oos_walk_forward`;
  - for each GREEN incumbent matching active news regime: requires real Binance bars (`live_bars` len ≥ `MIN_REAL_BARS_FOR_WF`), else records "waiting" and retains incumbent;
  - candidate generation: (a) **LLM proposal** from `harness::AlgoProposalJson` if provided (3770-3792), parameters clamped into bounds; (b) deterministic family mutations over `ALGO_FAMILIES` using `cycle_step` (3793-3818);
  - evaluates each with `evaluate_oos_walk_forward_with_bars`, promotes best candidate only if veto passed, null control passed, ≥4 trades, DD ≤ cap, positive OOS net, Sharpe > incumbent, net ≥ incumbent.
- Call chain (LLM in strategy search):
  - `BrainEngine::run_nightly_sleep` (brain.rs 4212-4335) → `propose_algo_qwen35` (4338-4355) → `QwenHarness::propose_algorithm_json` (harness.rs 1994-2060, JSON-schema grammar) → passed as `llm_proposal` into `run_evolution_cycle` (4280-4288).
  - API: `POST /api/sleep/run` → `api_sleep_run` (server.rs 3815-3838) returns `qwen35_proposal`.
  - No UI references; no automatic scheduler (manual endpoint only).
- Separate legacy GP pass: `SpotEngine::run_evolution_pass` (spot_engine 1096+) builds 720h bundles + CMM signals, evolves `EvolutionArchive` (`evolve_archive_on_bundles`), saves archive, records decision. Triggered from `run_nightly_sleep` (4293) and `/api/strategy/evolve`.
- Harness bench: `QwenHarness::run_benchmark` (harness.rs 2421) calls `propose_algorithm_json` as a grammar-decoding mechanics test and returns `grammar_proposal` in `HarnessBenchmark`; exposed via `/api/harness/bench`, not wired to promotion.

### 5.4 CMM (market memory)
- `CmmEngine::load_default` (cmm.rs 134-156): external weight file if found, else falls back to **embedded** `EMBEDDED_CMM_BIN` (`include_bytes!`, assets/aras-cmm-v1.bin). `is_trained()` is simply `weights.is_some()` (227-229), and `status()` (231+) reports that; `resolve_weights_path` searches env dirs/home/exe dirs.
- Hydration: `BrainEngine::ensure_cmm_hydrated` (brain.rs 2262-2274) loads saved states; `cmm_status` (2276-2282).
- Stepping: `BrainEngine::step_cmm_symbol_bars` / `_dedup` (2297+) persists states (`save_cmm_states`); `CMM_LAST_BAR_TS_KEY` controls hourly advance.
- Where used: `recalibrate_live` (autonomous.rs 1054+, CMM stepping at 1149-1200) — called by Binance auto-sync every 5th tick and `/api/autonomous/recalibrate`; `SpotEngine::run_evolution_pass` (spot_engine 1117, 1136-1137). `run_cycle` calls `calibrate_from_cycle_data` with an **empty CMM lookup** (spot_engine 1496-1507; comment says runtime CMM veto retired in v3.3.0). CMM is therefore advisory/feature input, not a live hard veto.

### 5.5 LLM / harness usage boundary (verified call sites)
- `classify_headline_with_4b` (brain.rs 2924-2941) → `classify_news_json` ← `spot_engine.rs:1457` (news classification, bounded/sanitized/cached). Allowed research/classification, not strategy evolution.
- `propose_trade_plan_with_4b` (brain.rs 2943-2954) and `propose_position_decision_with_4b` (2956-2966): **no callers found in `src/`** (dead code).
- `propose_algo_qwen35` (brain.rs 4338-4355) ← `run_nightly_sleep` — **must be removed** (LLM in strategy search).
- Chat/briefings/ambient: `chat_complete`/streaming via `QwenHarness`; ambient throttle in brain.rs (cached fingerprint 1800s, min gaps 180/300s non-interactive, 5/30s interactive, in-flight guard via `AmbientInFlightGuard` 588-596); no-op when infer binary/model missing.
- Model setup/download/switch/list/bench endpoints in server.rs 2873+ → brain → harness.

## 6. Prioritized risks (baseline)

| ID | Severity | Risk | Evidence | Proposed action |
|---|---|---|---|---|
| R1 | **P0** | LLM is an input to AlgoEvo strategy proposal | brain.rs 4276-4288, 4338-4355; algo_evo.rs 27, 3688, 3770-3792; server.rs 3827 | Remove LLM proposal from evolution cycle/sleep API/tests; keep deterministic candidate generation. |
| R2 | **P0** | JEPA episode receipts carry empty observation/branches; action codes decode to `WaitCash`; JEPA state not stepped live | spot_engine.rs 1806-1833, 761-768, 983-997; jepa_core.rs 233-243, 2184-2210; no callers of `step_jepa_symbol_*` | Restore causal obs/branches capture via `build_jepa_observation_multiscale` + JEPA counterfactual plan; emit canonical `ActionPrimitive` codes; accept legacy aliases in `from_code`; tests. |
| R3 | **P0** | Fill recorded to exchange but ledger write/meta failure ignored; no fail-closed reconciliation state | spot_engine.rs 2001, 2028-2032, 2265-2276; no `reconciliation_required` anywhere | **Money-path change → show diff, wait for owner approval.** Set fail-closed `reconciliation_required` meta on write failure, block new cycles until resolved, surface in state. |
| R4 | **P1** | Promotion persistence failure ignored (JEPA/Aras Core) while reporting success | spot_engine.rs 1069-1088; brain.rs 1360-1362 | Check save result; on failure do not report promoted / keep old weights active; record error status. |
| R5 | **P1** | Scheduler errors swallowed, no persisted last-error/backoff/job status | server.rs 926-929; other schedulers `let _ =`/`ok()`; no job status meta | Add structured scheduler/job status persistence + error logging/backoff (no behavior loosening). |
| R6 | **P1** | CMM "trained" is always true via embedded weights; CMM not in live allocation cycle | cmm.rs 134-156, 227-240; spot_engine.rs 1496-1507; autonomous.rs 1149+ | Clarify status (embedded vs external/runtime) and document role; optionally add explicit standby flag (owner decision). |
| R7 | **P1** | News cache TTL hardcoded 600s; `news_cadence` meta not applied; Shariah audit stale threshold 86400s hardcoded | brain.rs 4126-4178 (per prior mapping); server.rs 949-1005 | Make cadence behavior coherent (or document). |
| R8 | **P1** | API_CONTRACT/UI drift; WS hidden-tab reconnect gap; many ignored `.catch` | ui/index.html 16170-16208, 16109-16113; API_CONTRACT omissions | UI changes require approval; docs-only contract fixes can proceed. |
| R9 | **P2** | Migration backup result ignored on open; no visible integrity check | ledger.rs 802-808 | Consider fail-closed on backup failure + integrity check (owner decision). |
| R10 | **P2** | Heavy write endpoints can be re-triggered; manual sleep/evolve no idempotency beyond locks | server.rs 3815+, 1830+; engine loop `try_lock` skips | Add in-flight status/skip reason persisted; return 409/busy info where appropriate. |
| R11 | **P2** | Dead LLM helpers still compiled (`propose_trade_plan_with_4b`, `propose_position_decision_with_4b`); harness bench uses algo-proposal schema | brain.rs 2943-2966; harness.rs 2421 | Decide removal/keep bench-only (owner decision). |

## 7. Hardcoded values / adaptation candidates

| Value | Location | Current | Adaptation candidate |
|---|---|---|---|
| Engine cycle min interval | server.rs 914 | 600s | Keep; expose persisted last error and next due. |
| JEPA evolve stale trigger | server.rs ~770 | 1800s or tick≥5 | Persist reason/skip; keep cadence. |
| Aras Core evolve trigger | server.rs ~780 | 12h or tick≥10 | Persist reason/skip; keep cadence. |
| Shariah audit stale | server.rs 949-1005 | 86,400s | Align with documented cadence; persist failure. |
| News cache TTL | brain.rs ~4126-4178 | 600s (`news_cadence` meta unused) | Use meta or rename. |
| Ambient throttle | brain.rs ~1822-1900, 588-596 | 1800s fp, 180/300s, 5/30s | Keep. |
| `MIN_TRADE_USD` | spot_engine.rs 51 | 11.0 USD | Keep (user safety). |
| `SPOT_ROUNDTRIP_FEE_BPS` | fact_math_guard.rs 13 | 20 bps | Keep. |
| JEPA panel/holdout | spot_engine.rs 857-975 | 8 pairs, ≥400 bars, 2400 fetch, 0.68 split, 6 folds | Keep; tests. |
| JEPA replay obs threshold | spot_engine.rs 996 | len < 12 skipped | Changed once obs is populated; keep threshold. |
| Probation | aras_core.rs 4352; brain.rs 1350-1352 | 25% blend, 72 bars, 12% DD, 150 bps | Keep; verify tests. |
| Binance HTTP timeout | binance.rs 129-131 | 10s | Keep; consider retry policy (no unsafe retries on orders). |
| Harness timeouts | harness.rs | 180s completion, 2.5s health | Keep. |
| Model | harness.rs 31-37 | Nanbeige 3B Q4_K_M | Keep; update stale "4B" comments. |
| Embedded CMM / JEPA / Aras seeds | assets/*, cmm.rs, jepa_core.rs, aras_core.rs | embedded fallbacks | Mark source/status explicitly. |

## 8. Non-negotiable safety gates (must not be learned/loosened)
- User consent/opt-in (`manage_existing_holdings`, bot not paused, onboarding complete).
- Shariah veto / RED exclusion (pre-trade veto + candidate universe + map).
- Account/key environment match (`account_environment`, matching Binance key).
- Loss limit / max drawdown / daily stop / reserve floor / max coin cap.
- `ai_mode` advisory gating; no leverage/shorting.
- LLM must never be in strategy search/ranking/promotion; proposed LLM chat/research output is non-executing.
- No autonomous code edits/deploy/publish/real trades from agents; money-path, UI, new write endpoints require explicit owner diff approval.
- Learning starts in shadow; promotion atomic/versioned/reversible; rollback/`.prev` preserved.

## 9. Facts vs hypotheses vs unknowns
- **Facts (verified)**: code paths and line refs above; baseline test counts; DB episode stats read-only; git history showing `obs_json: "[]"` introduced in `28d2121`; current processes (Website + sbta-infer only); `ActionPrimitive::from_code` mapping; no production callers for JEPA stepping/planning or LLM trade-plan helpers; `/api/sleep/run` returns `qwen35_proposal`.
- **Hypotheses**: live DB non-empty `obs_json`/`branches_json` rows were produced by an earlier binary/version no longer in this branch's live path; actual deployed binary may differ from HEAD.
- **Unknown/not verified**: no running `sbta-live` to exercise live cycle; no end-to-end exchange test (testnet credentials not used); UI visual behavior not screenshot-tested; Windows packaging not tested; exact contents of previous deployed binary not inspected; frontend first-load timing not measured.

## 10. Staged plan (small reviewable units, tests each step)
1. **Unit 0 (this doc)** — commit architecture/risk map.
2. **Unit 1 (no approval gate)** — Remove LLM proposal path from AlgoEvo: delete `propose_algo_qwen35`, remove `llm_proposal` param from `run_evolution_cycle`, remove `qwen35_proposal` from `/api/sleep/run`, update tests + add static guard tests; update docs if needed.
3. **Unit 2 (learning-loop correctness)** — Fix JEPA episode capture: canonical actions, real causal obs from 1h/btc/news via `build_jepa_observation_multiscale`, branches via `JepaEngine::plan_counterfactual` (through brain helpers), skip receipts without data, accept legacy codes; tests.
4. **Unit 3 (gated, money path — diff first, wait for approval)** — Fail-closed `reconciliation_required` state on ledger/meta write failures after fills; block new cycle/trading until reconciled; surface in state/status; fault-injection tests.
5. **Unit 4 (reliability)** — Persisted scheduler/job status (last attempt/ok/error/next due) and visible errors; fix promotion persistence fail-closed; JEPA/Aras/CMM status coherence; tests.
6. **Unit 5 (gated, UI) / docs** — UI panel showing jobs/learning/reconciliation status only after approval; sync `API_CONTRACT.md`; WS reconnect fix (UI gated).
7. **Unit 6** — Full `cargo test --workspace --locked`, build, formatting only changed files, diff/secret review; final evidence report with exact commands/timings and remaining owner decisions.

## 11. Owner decisions needed
1. Approve Unit 3 money-path fail-closed reconciliation diff (must see diff first).
2. Approve any `ui/index.html` changes (show diff first) — including WS reconnect visibility fix + status surfacing.
3. Confirm removal vs keep-as-bench of `propose_trade_plan_with_4b` / `propose_position_decision_with_4b` and `/api/harness/bench` `grammar_proposal`.
4. Confirm expected CMM role/status semantics (embedded weights vs runtime-trained), and whether CMM should be stepped in live `run_cycle`.
5. Confirm whether JEPA/Aras Core save failure must abort promotion reporting (proposed yes, shadow-only behavior unchanged).
