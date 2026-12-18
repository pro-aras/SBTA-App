# Phase 2 — Implementation, Verification & Owner-Decision Report (SBTA-App)

> edit: OpenCode (DeepSeek V4.1 Flash), 2026-12-18 — implementation/verification summary for the reliability audit branch.

Branch: `fix/reliability-audit-2026-12-18` (base `main` @ `28d2121`)
Status: 4 commits on the audit branch; 2 gated proposals live on **separate proposal branches**
(not merged, not pushed, not deployed). No live service was restarted or started.
No secret value was read or printed; live vault DB was opened read-only only.

---

## 1. Commits on `fix/reliability-audit-2026-12-18`

| Commit | Unit | Summary |
|---|---|---|
| `a650e0a` | Phase 1 | `docs/PHASE1-ARCHITECTURE-RISK-MAP-2026-12-18.md` — architecture, dependency & risk map with file:function refs, hardcoded values, adaptation candidates, safety gates, prioritised risks. |
| `c7a7459` | Unit 1 (LLM boundary) | Removed LLM proposal path from AlgoEvo strategy evolution: deleted `brain.rs::propose_algo_qwen35`, removed `llm_proposal: Option<&AlgoProposalJson>` parameter and LLM candidate creation from `algo_evo.rs::run_evolution_cycle`, changed `BrainEngine::run_nightly_sleep` return tuple from `(String, EvolutionCycleOutcome, Option<AlgoProposalJson>, SleepStatusView)` to `(String, EvolutionCycleOutcome, SleepStatusView)`, removed `qwen35_proposal` from `POST /api/sleep/run` response. Deterministic `ALGO_FAMILIES` mutation generation remains the sole challenger source. Added 3 static regression guards (brain, algo_evo, server). |
| `a4ac863` | Unit 2 (JEPA provenance) | `spot_engine.rs::run_cycle` episode capture now: (a) skips receipts unless `candles_1h_map` has >=16 bars and BTC 1h has >=5 bars, (b) steps JEPA recurrent state through `brain.step_jepa_symbol_bars` and records the real 24-dim causal observation in `obs_json`, (c) calls `brain.plan_jepa_counterfactual` and stores the actual `CounterfactualBranch` array in `branches_json`, (d) writes canonical `ActionPrimitive` codes via new `canonical_episode_action` (`BUY_SMALL`/`BUY_FULL`/`TRIM_50`/`EXIT_SPOT`/`HOLD`/`WAIT_CASH`) instead of `SPOT_BUY`/`SPOT_TRIM`/`HOLD_SPOT`. `jepa_core.rs::ActionPrimitive::from_code` accepts legacy aliases (`SPOT_BUY`, `SPOT_TRIM`, `HOLD_SPOT`) so historical rows and new rows decode correctly. Added tests for canonical mapping, legacy aliases, and non-empty obs/branch provenance from causal bars. |
| `b64648c` | Unit 3 (reliability) | Promotion persistence fail-closed: `spot_engine.rs::run_jepa_shadow_improvement` only reloads weights, upserts hypotheses and records `GUARD_PLACED` when `save_jepa_atomic` succeeds; on save failure it marks the report not promoted, records `jepa_last_persist_error`, logs the report, and returns `Err`. `brain.rs::run_aras_core_evolution_pass` snapshots prior probation state, attempts `guard.save_live()`, restores prior probation and returns `Err` on save failure, and clears/sets `aras_core_last_persist_error`. `server.rs`: new `record_scheduler_job` persists `scheduler_job_v1:<job>` meta (`ok`, `last_run_iso`, truncated `detail`) and engine loop now matches on `run_jepa_shadow_improvement`, `maybe_run_aras_core_evolution`, and `run_cycle` results, persisting and logging errors instead of dropping them. Tests: scheduler status persistence, atomic save failure, fail-closed code guard. |

### Verification (audit branch, final state)

Commands were run with proxy env vars unset because the environment sets an unreachable proxy:

```
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy -u http_proxy -u https_proxy -u no_proxy cargo test --workspace --locked
```
Result (2026-12-18):
- `running 141 tests` → `test result: ok. 141 passed; 0 failed; 0 ignored` (25.59s)
- `sbta-features`: `running 4 tests` → `test result: ok. 4 passed; 0 failed; 0 ignored` (0.17s)
- `WALL=27.68 s` (measured with `/usr/bin/time -f 'WALL=%e s'`)

```
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy -u http_proxy -u https_proxy -u no_proxy cargo test -p sbta-features --locked
```
Result: `4 passed; 0 failed; 0 ignored` (0.17s)

```
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy -u http_proxy -u https_proxy -u no_proxy cargo build --workspace --locked
```
Result: `Finished dev profile [unoptimized + debuginfo] target(s) in 2.05s`; `BUILD_WALL=2.10 s` (incremental build; crate compiled cleanly with no errors).

Baseline before edits (same session): `132 passed; 0 failed` lib/workspace + `4 passed` features;
`rustc`/`cargo` 1.99.0; GLib 2.88.0. `cargo fmt --all -- --check` reported pre-existing
formatting differences across the repo before edits and was not used to reformat files.

Unit-by-unit test counts after each commit: Unit 1 → 135 passed; Unit 2 → 138 passed;
Unit 3 → 141 passed (+ 4 feature tests each time).

---

## 2. Gated proposals (NOT merged — awaiting owner approval)

These are committed only on proposal branches in the same repo, with patch copies under
`docs/proposals/` on the audit branch. Review commands:

```
git diff fix/reliability-audit-2026-12-18..proposal/fail-closed-reconciliation-2026-12-18
git diff fix/reliability-audit-2026-12-18..proposal/ui-reliability-2026-12-18
```

### 2.1 Money-path proposal — `proposal/fail-closed-reconciliation-2026-12-18` (commit `9c37f25`)
File: `src/spot_engine.rs` (+142 / -9), patch: `docs/proposals/fail-closed-reconciliation-2026-12-18.patch`

- Adds `RECONCILIATION_REQUIRED_META_KEY = "engine_reconciliation_required"` and
  `RECONCILIATION_DETAIL_META_KEY = "engine_reconciliation_detail"`, plus
  `mark_reconciliation_required(...)` which sets both metas and logs.
- `run_cycle` checks the meta at the top (before credentials/network) and immediately
  returns `Err("reconciliation_required: ...")` while the gate is set. No orders, no sync.
- Sell path: checks `record_executed_spot_sell`, `delete_position_meta` and
  `upsert_position_meta`; on any `Err`, sets the gate and returns `Err` immediately
  (stops further orders in the same cycle).
- Buy path: checks `record_executed_spot_buy` and `upsert_position_meta`; on `Err`, sets
  the gate and returns `Err` immediately.
- `SpotEngineStatus` gains `reconciliation_required: bool` and
  `reconciliation_detail: String`; `status()` exposes `execution_state =
  "reconciliation_required"` (takes precedence over other states) and the detail string.
- Test added: `reconciliation_required_blocks_run_cycle_before_any_network_or_order`.
- Proposal worktree verification: `142 passed; 0 failed` lib + `4 passed` features.
- **Open question for owner:** how the flag is cleared after reconciliation (manual meta
  update, a reconciliation action/endpoint, or exchange-sync auto-reconciliation). No clear
  path is included yet because any new write endpoint needs separate approval.

### 2.2 UI proposal — `proposal/ui-reliability-2026-12-18` (commit `9a45545`)
File: `ui/index.html` (+17 / -2), patch: `docs/proposals/ui-reliability-2026-12-18.patch`

- `stateLblMap` adds `reconciliation_required: 'Reconciliation Required'`.
- Performance view lesson note shows `eng.reconciliation_detail` when
  `eng.reconciliation_required` is true, instead of the generic lesson line.
- WebSocket `connectWs` now returns early if an existing socket is `OPEN`/`CONNECTING`;
  `onclose` clears `app.ws` only if it is the same socket; a `visibilitychange` listener
  reconnects and calls `loadState()` when the tab becomes visible and the socket is
  closed/closing. Fixes the hidden-tab permanent-disconnect gap.
- Verification in proposal worktree: `141 passed; 0 failed` lib + `4 passed` features; the
  extracted inline JS was parsed with `deno eval "new Function(...)"` → `JS_PARSE_OK`
  (426,767 chars). No visual screenshot or browser session was run.
- Note: `ui/index.html` also depends on the money-path proposal for the new status fields;
  if merged alone, the UI fields are simply undefined and fall back to existing behavior.

---

## 3. Remaining risks / not done in this phase

| Item | Why deferred | Suggested next step |
|---|---|---|
| Live end-to-end cycle & exchange fill test | No `sbta-live` listener observed; live credentials/targets not used (rule: no live orders without explicit authorization). | After approval, run on an explicit testnet target and verify reconciliation gate + JEPA episode rows. |
| UI visual verification (light/dark, viewports) | UI change gated; no browser screenshot session run. | After approval merge, open via desktop app / browser at loopback port and screenshot both themes. |
| API_CONTRACT.md drift | Many routes/state fields/WS reasons undocumented; `/api/state` sample stale. | Docs-only contract sync; add explicit full route table test. |
| Exposing scheduler job status / reconciliation status in `/api/state` | Would change API shape consumed by UI; requires approval with UI proposal. | Add state field(s) and UI panel after approval. |
| `news_cadence` / `news_custom_minutes` meta vs hardcoded 600s news cache TTL (`brain.rs::get_live_news_feed`) | Changing cache TTL affects news-gated trading inputs; owner decision. | Wire TTL to configured cadence with bounds and tests, or document read-only. |
| CMM `trained` is true via embedded weights (`cmm.rs::CmmEngine::load_default`; `is_trained`) | Semantics/product decision. | Distinguish `embedded` vs `runtime_trained` in status; decide whether CMM steps live `run_cycle`. |
| Dead LLM helpers `propose_trade_plan_with_4b`, `propose_position_decision_with_4b` (`brain.rs`) and harness bench `grammar_proposal` | No callers in `src/`; still compiled; bench is a mechanics test only. | Owner decide removal vs keep-as-bench-only; ensure no future wiring to trading. |
| Migration `.bak` copy result ignored (`ledger.rs::open` line ~805) | Pre-existing behavior; making it fail-closed could block startup on read-only/odd filesystems. | Owner decide fail-closed vs warning + integrity check. |
| Silent `.catch {}` in UI | Large monolith; UI gated. | Targeted error toast rollout with UI approval. |
| Release build / packaging | Debug build and tests only; release artifacts not built. | Run `cargo build --release --workspace --locked` and package checks before any release. |
| `cargo fmt` across repo | Pre-existing formatting diffs; not reformatting unrelated code. | Keep diffs scoped or run dedicated formatting commit with owner approval. |

---

## 4. Owner decisions requested

1. **Money-path fail-closed reconciliation** — approve/merge `proposal/fail-closed-reconciliation-2026-12-18`?
   Also choose the flag-clearing workflow (manual/admin vs auto-reconciliation endpoint; new write endpoints need separate approval).
2. **UI reliability** — approve/merge `proposal/ui-reliability-2026-12-18`?
3. **State surfacing** — approve adding scheduler job status and reconciliation fields to `/api/state` + UI display?
4. **News cadence** — wire news cache TTL to `news_cadence`/`news_custom_minutes`, or document/remove unused config?
5. **CMM semantics** — distinguish embedded vs runtime-trained weights; should CMM be stepped in live `run_cycle`?
6. **Dead LLM code** — remove `propose_trade_plan_with_4b`/`propose_position_decision_with_4b` and/or `/api/harness/bench` `grammar_proposal`?
7. **Migration backup** — make migration `.bak` copy failure fatal at startup, or record a visible warning?
8. **Release verification** — authorize a testnet-target end-to-end run and/or release build/packaging validation when ready; confirm explicit target and scope before any live action.

---

## 5. Safety-gate confirmation

- `BOT_STATUS` / paused state untouched; no orders placed; no service restarted; no deploy or push.
- Shariah, consent, account, loss-limit, reserve, exposure and risk gates unchanged and unloosened.
- AlgoEvo no longer accepts LLM proposals/parameters; deterministic challengers + OOS walk-forward/falsification gates intact.
- Learning promotion remains shadow-first; persistence failures now abort promotion rather than reporting success.
- Secrets: status only (no reads/prints of `~/.secrets/*`, `infer_endpoint.json`, or signing seed).
- Live user ledger opened read-only only; no DB writes.
