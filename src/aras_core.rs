//! Unified `Aras Core` (`v3.3.0`) Engine (`#![forbid(unsafe_code)]`).
//!
//! Merges:
//! 1. **Unified Multi-Head Numeric Model (`ArasCoreWeights`)** with CMM-style continuous recurrent
//!    memory, multi-horizon `QuantileHead` (`q10`/`q50`/`q90` across `4h`/`24h`/`72h`), primary
//!    `DrawdownHazardHead` (`P(maxDD > k*sigma)`), `RelativeStrengthRankHead`, `MarketRegimeHead`,
//!    and auxiliary JEPA latent predictor (`VICReg` loss), persisted in fail-closed CRC32C binary
//!    format (`ARASCOR1`) with complete shadow decode before swap and `.prev` generation fallback.
//! 2. **Single Unified Allocation Rule (`compute_target_weights`)** replacing multi-veto stacks:
//!    inverse-volatility base over Shariah GREEN majors, drawdown-risk governor `E`, bounded
//!    relative-strength tilt `tau <= 0.30`, rebalance band + fee/spread gate, and hard risk
//!    constraints strictly as filters (never voters).
//! 3. **Causal Loss-Attribution & Counterfactual Algorithm-Formation Engine (`LossCausationEngine`)**:
//!    - `diagnose_loss_causes`: decomposes losing trades and negative-EV slices across
//!      `regime x tier x vol_band x hold_duration` into 6 physical loss causes with bootstrap 95%
//!      CIs and Holm-Bonferroni corrected p-values.
//!    - `synthesize_counter_algorithms`: produces bounded, targeted algorithmic mutations built to
//!      convert statistically significant loss causes into positive EV, skipping any signature
//!      recorded in `FalsifiedLedger`.
//!    - `evaluate_full_info_counterfactuals` & `falsify_candidate_strict`: evaluates all candidate
//!      and incumbent schedules on every bar (zero `WAIT_CASH`-zero selection bias) across purged
//!      walk-forward folds (`>= 72h` embargo) against all 4 null controls:
//!      (1) frozen incumbent, (2) true flagless block ablation, (3) circular time-shift null,
//!      and (4) yoked-sizing null, with exact paired daily sign-flip permutation + Holm-Bonferroni
//!      (`p_holm < 0.05`).
//! 4. **Probation & Auto-Rollback State Machine (`ProbationTracker`)**: runs promoted candidates
//!    at `25%` capital alongside the shadow incumbent with sequential shortfall rollback and
//!    `Gen N -> Gen N+1` promotion only upon passing probation.

use sbta_features::{Bar, CausalFeatureExtractor, FeatureConfig, HoldingContext, N_MODEL};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

pub const ARAS_CORE_MAGIC: &[u8; 8] = b"ARASCOR1";
pub const ARAS_CORE_FORMAT_VERSION: u32 = 4;
pub const ARAS_CORE_MIN_COMPAT_VERSION: u32 = 1;
pub const STEP_JEPA_MAX_STEPS: usize = 4;
pub const STEP_JEPA_HALT_THRESH: f64 = 0.85;
pub const MAX_ARAS_CORE_BYTES: usize = 64 * 1024 * 1024;
pub const ARAS_CORE_MAX_TAU: f64 = 0.30;
pub const MIN_EMBARGO_BARS: usize = 72;
/// Compiled-in CRC32C-verified trained `Aras Core` seed weights (`assets/aras-core-v1.bin`)
/// for clean-room first-run installs when no live evolved checkpoint exists yet.
pub const EMBEDDED_ARAS_CORE_BIN: &[u8] = include_bytes!("../assets/aras-core-v1.bin");

// ============================================================================
// 1. Deterministic PRNG & Statistical Primitives
// ============================================================================

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Applies Holm-Bonferroni step-down family-wise error correction to raw p-values.
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        p_values[a]
            .partial_cmp(&p_values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut adjusted = vec![1.0; m];
    let mut running_max = 0.0f64;
    for (rank, &idx) in order.iter().enumerate() {
        let p = if p_values[idx].is_finite() {
            p_values[idx].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mult = (m - rank) as f64;
        let cand = (p * mult).min(1.0);
        running_max = running_max.max(cand);
        adjusted[idx] = running_max;
    }
    adjusted
}

/// One-sided paired sign-flip permutation test for `H1: mean(diffs) > 0`.
/// Uses exact enumeration when `n <= 15` (`2^n <= 32768`), and deterministic Monte Carlo
/// (`n_perm = 4096`) when `n > 15`. Returns `(mean_diff, p_value)`.
pub fn paired_sign_flip_pvalue(diffs: &[f64], seed: u64) -> (f64, f64) {
    let clean: Vec<f64> = diffs
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    let n = clean.len();
    if n == 0 {
        return (0.0, 1.0);
    }
    let obs_sum: f64 = clean.iter().sum();
    let obs_mean = obs_sum / n as f64;
    // If all differences are effectively zero, no effect exists.
    let abs_max = clean.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    if abs_max <= 1e-12 || obs_mean <= 0.0 {
        return (obs_mean, 1.0);
    }
    if n <= 15 {
        let total = 1usize << n;
        let mut ge = 0usize;
        for mask in 0..total {
            let mut s = 0.0;
            for (i, &v) in clean.iter().enumerate() {
                if (mask >> i) & 1 == 1 {
                    s -= v;
                } else {
                    s += v;
                }
            }
            if s >= obs_sum - 1e-12 {
                ge += 1;
            }
        }
        return (obs_mean, (ge as f64) / (total as f64));
    }
    let n_perm = 4096usize;
    let mut rng = SplitMix64::new(seed ^ (n as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
    let mut ge = 1usize; // Phipson-Smyth +1 numerator/denominator
    for _ in 0..n_perm {
        let mut s = 0.0;
        for &v in &clean {
            if (rng.next_u64() & 1) == 1 {
                s += v;
            } else {
                s -= v;
            }
        }
        if s >= obs_sum - 1e-12 {
            ge += 1;
        }
    }
    (obs_mean, (ge as f64) / ((n_perm + 1) as f64))
}

/// Deterministic bootstrap 95% confidence interval for the mean of `samples`.
pub fn bootstrap_mean_ci95(samples: &[f64], seed: u64) -> (f64, f64) {
    let clean: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    let n = clean.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (clean[0], clean[0]);
    }
    let n_boot = 500usize;
    let mut rng = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut s = 0.0;
        for _ in 0..n {
            s += clean[rng.next_usize(n)];
        }
        means.push(s / n as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo_idx = ((n_boot as f64) * 0.025).floor() as usize;
    let hi_idx = (((n_boot as f64) * 0.975).ceil() as usize).min(n_boot - 1);
    (means[lo_idx], means[hi_idx])
}

// ============================================================================
// 2. Unified Multi-Head Numeric Model + CRC32C Persistence (`ARASCOR1`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarketRegime {
    TrendUp,
    MeanRevert,
    HighVolChop,
    DrawdownCrash,
}

impl MarketRegime {
    pub fn index(self) -> usize {
        match self {
            Self::TrendUp => 0,
            Self::MeanRevert => 1,
            Self::HighVolChop => 2,
            Self::DrawdownCrash => 3,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::TrendUp,
            1 => Self::MeanRevert,
            2 => Self::HighVolChop,
            _ => Self::DrawdownCrash,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TrendUp => "trend_up",
            Self::MeanRevert => "mean_revert",
            Self::HighVolChop => "high_vol_chop",
            Self::DrawdownCrash => "drawdown_crash",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreConfig {
    pub d_in: usize,
    pub d_latent: usize,
    pub stm_len: usize,
}

impl Default for ArasCoreConfig {
    fn default() -> Self {
        Self {
            d_in: N_MODEL,
            d_latent: 48,
            stm_len: 16,
        }
    }
}

/// Multi-horizon quantile forecast (`q10 <= q50 <= q90`) for `4h`, `24h`, `72h`, and `7d (168h)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantileForecast {
    pub q10_4h: f64,
    pub q50_4h: f64,
    pub q90_4h: f64,
    pub q10_24h: f64,
    pub q50_24h: f64,
    pub q90_24h: f64,
    pub q10_72h: f64,
    pub q50_72h: f64,
    pub q90_72h: f64,
    #[serde(default)]
    pub q10_7d: f64,
    #[serde(default)]
    pub q50_7d: f64,
    #[serde(default)]
    pub q90_7d: f64,
}

/// Dual-horizon drawdown hazard probabilities `P(maxDD > k * sigma)` across `4h`, `24h`, `72h`,
/// and `7d (168h)` slow-bleed bear regimes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawdownHazardForecast {
    pub p_dd_4h: f64,
    pub p_dd_24h: f64,
    pub p_dd_72h: f64,
    #[serde(default)]
    pub p_dd_7d: f64,
}

/// One decoded logical step from StepJEPA's adaptive-depth latent rollout (Role 4 Step Decoder).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepReasoningEntry {
    pub step: usize,
    pub halt_prob: f64,
    pub alpha_weight: f64,
    pub regime_label: String,
    pub p_dd_24h: f64,
    pub p_dd_7d: f64,
    pub trend_cont_prob: f64,
    pub summary: String,
}

/// Full output of one `ArasCoreWeights::forward_step` call for a symbol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCorePrediction {
    pub quantiles: QuantileForecast,
    pub drawdown_hazard: DrawdownHazardForecast,
    pub relative_strength_rank: f64,
    #[serde(default = "default_trend_cont_prob")]
    pub trend_continuation_prob: f64,
    pub regime_probs: [f64; 4],
    pub predicted_regime: MarketRegime,
    pub latent: Vec<f32>,
    pub jepa_next_latent_24h: Vec<f32>,
    #[serde(default = "default_step_depth_one")]
    pub reasoning_steps_used: usize,
    #[serde(default)]
    pub step_1_latent: Vec<f32>,
    #[serde(default)]
    pub step_trace: Vec<StepReasoningEntry>,
}

fn default_step_depth_one() -> usize {
    1
}

fn default_trend_cont_prob() -> f64 {
    0.5
}

fn default_model_version() -> u32 {
    ARAS_CORE_FORMAT_VERSION
}

/// Per-symbol continuous recurrent + short-term memory state (CMM-style sliding buffer + GRU state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreRecurrentState {
    pub h: Vec<f32>,
    pub stm: VecDeque<Vec<f32>>,
    pub stm_cap: usize,
}

impl ArasCoreRecurrentState {
    pub fn new(cfg: &ArasCoreConfig) -> Self {
        Self {
            h: vec![0.0; cfg.d_latent],
            stm: VecDeque::with_capacity(cfg.stm_len + 1),
            stm_cap: cfg.stm_len.max(1),
        }
    }
}

/// Evolvable allocation algorithm parameters persisted alongside the unified neural weights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AllocationAlgorithm {
    /// Drawdown-risk governor multiplier `E = clamp(1 - lambda_dd * p_dd_market_24h, 0, 1)`.
    pub lambda_dd: f64,
    /// Relative-strength tilt amplitude (`0.0..=0.30`).
    pub tau_tilt: f64,
    /// Minimum weight delta required to trigger a rebalance trade.
    pub rebalance_band: f64,
    /// Required expected `q50` gain multiple over `(fee + spread)` to initiate a risk-adding trade.
    pub min_edge_mult: f64,
    /// Upper cap on `ret_1h` z-score when adding risk (prevents chasing adverse spikes).
    pub entry_spike_z_cap: f64,
    /// Minimum cross-sectional relative strength rank (`-1..1`) required to open/add risk.
    pub min_rs_rank_cutoff: f64,
    /// Minimum bars to hold a position before non-emergency exit (anti-whipsaw).
    pub min_hold_bars: usize,
    /// Maximum Abdi-Ranaldo spread (in bps) allowed when adding risk (liquidity slippage guard).
    pub spread_cap_bps: f64,
    /// Inverse-volatility exponent (`1.0` = standard inverse vol).
    pub vol_scale_power: f64,
    /// Market drawdown hazard threshold above which emergency de-risking ramps aggressively.
    pub drawdown_exit_thresh: f64,
    /// Cooldown bars after exiting a symbol before re-entering (anti-whipsaw).
    pub whipsaw_reentry_cooldown: usize,
    /// Exposure floor applied when drawdown hazard exceeds `drawdown_exit_thresh`.
    pub crash_exposure_cap: f64,
    /// Causal EMA alpha when raw `p_dd_mkt` rises (faster risk-off reaction, `0.05..=1.0`).
    pub dd_ema_alpha_up: f64,
    /// Causal EMA alpha when raw `p_dd_mkt` cools (slower recovery to damp hourly whipsaw, `0.01..=dd_ema_alpha_up`).
    pub dd_ema_alpha_down: f64,
    /// Deadband hysteresis: minimum change in smoothed `p_dd_mkt_ema` before updating exposure `E` (`0.0..=0.35`).
    pub dd_deadband: f64,
    /// Top-K leader selection cap (`0` = legacy all-eligible mode; `1..=25` = non-renormalized Top-K).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Minimum multi-horizon absolute trend + continuation score required to hold a coin (`-2.0..=2.0`;
    /// coins below `trend_floor` receive `0.0` weight and their slot stays safely in CASH).
    #[serde(default = "default_trend_floor")]
    pub trend_floor: f64,
    /// Normal rebalance cadence in hourly bars (`1..=72`; emergency crash & trailing stops run every bar).
    #[serde(default = "default_rebalance_cadence_h")]
    pub rebalance_cadence_h: usize,
    /// Vol-scaled trailing profit-lock / stop multiple of daily volatility (`0.0` = disabled, `0.0..=10.0`).
    #[serde(default = "default_trailing_stop_vol_mult")]
    pub trailing_stop_vol_mult: f64,
}

fn default_top_k() -> usize {
    6
}
fn default_trend_floor() -> f64 {
    0.15
}
fn default_rebalance_cadence_h() -> usize {
    72
}
fn default_trailing_stop_vol_mult() -> f64 {
    0.0
}

impl Default for AllocationAlgorithm {
    fn default() -> Self {
        Self {
            lambda_dd: 1.50,
            tau_tilt: 0.15,
            rebalance_band: 0.05,
            min_edge_mult: 0.0,
            entry_spike_z_cap: 6.0,
            min_rs_rank_cutoff: -1.0,
            min_hold_bars: 24,
            spread_cap_bps: 120.0,
            vol_scale_power: 2.0,
            drawdown_exit_thresh: 0.55,
            whipsaw_reentry_cooldown: 12,
            crash_exposure_cap: 0.05,
            dd_ema_alpha_up: 0.30,
            dd_ema_alpha_down: 0.05,
            dd_deadband: 0.06,
            top_k: default_top_k(),
            trend_floor: default_trend_floor(),
            rebalance_cadence_h: default_rebalance_cadence_h(),
            trailing_stop_vol_mult: default_trailing_stop_vol_mult(),
        }
    }
}

impl AllocationAlgorithm {
    pub fn clamped(mut self) -> Self {
        self.lambda_dd = self.lambda_dd.clamp(0.0, 4.0);
        self.tau_tilt = self.tau_tilt.clamp(0.0, ARAS_CORE_MAX_TAU);
        self.rebalance_band = self.rebalance_band.clamp(0.005, 0.25);
        self.min_edge_mult = self.min_edge_mult.clamp(0.0, 5.0);
        self.entry_spike_z_cap = self.entry_spike_z_cap.clamp(0.75, 8.0);
        self.min_rs_rank_cutoff = self.min_rs_rank_cutoff.clamp(-1.0, 0.5);
        self.min_hold_bars = self.min_hold_bars.min(72);
        self.spread_cap_bps = self.spread_cap_bps.clamp(5.0, 250.0);
        self.vol_scale_power = self.vol_scale_power.clamp(0.5, 2.0);
        self.drawdown_exit_thresh = self.drawdown_exit_thresh.clamp(0.20, 0.95);
        self.whipsaw_reentry_cooldown = self.whipsaw_reentry_cooldown.min(48);
        self.crash_exposure_cap = self.crash_exposure_cap.clamp(0.0, 1.0);
        self.dd_ema_alpha_up = self.dd_ema_alpha_up.clamp(0.05, 1.0);
        self.dd_ema_alpha_down = self.dd_ema_alpha_down.clamp(0.01, self.dd_ema_alpha_up);
        self.dd_deadband = self.dd_deadband.clamp(0.0, 0.35);
        self.top_k = self.top_k.min(25);
        self.trend_floor = self.trend_floor.clamp(-2.0, 2.0);
        self.rebalance_cadence_h = self.rebalance_cadence_h.clamp(1, 72);
        self.trailing_stop_vol_mult = self.trailing_stop_vol_mult.clamp(0.0, 10.0);
        self
    }

    pub fn signature_hash(&self) -> String {
        let s = self.clamped();
        let canonical = format!(
            "ld={:.3}|tau={:.3}|rb={:.4}|em={:.3}|ez={:.3}|rs={:.3}|mh={}|sc={:.1}|vp={:.3}|dt={:.3}|wc={}|cc={:.3}|eu={:.3}|ed={:.3}|db={:.3}|tk={}|tf={:.3}|rc={}|ts={:.2}",
            s.lambda_dd,
            s.tau_tilt,
            s.rebalance_band,
            s.min_edge_mult,
            s.entry_spike_z_cap,
            s.min_rs_rank_cutoff,
            s.min_hold_bars,
            s.spread_cap_bps,
            s.vol_scale_power,
            s.drawdown_exit_thresh,
            s.whipsaw_reentry_cooldown,
            s.crash_exposure_cap,
            s.dd_ema_alpha_up,
            s.dd_ema_alpha_down,
            s.dd_deadband,
            s.top_k,
            s.trend_floor,
            s.rebalance_cadence_h,
            s.trailing_stop_vol_mult
        );
        format!("{:016x}", fnv1a_hash(canonical.as_bytes()))
    }
}

/// Strictly causal asymmetric EMA + deadband hysteresis smoother for market drawdown hazard `p_dd_mkt`.
/// Reacts faster when crash hazard rises (`dd_ema_alpha_up`), cools slowly when hazard drops
/// (`dd_ema_alpha_down`), and holds the exposure hazard steady until `|ema - effective| >= dd_deadband`
/// (while never delaying emergency `drawdown_exit_thresh` crossings).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawdownHazardSmoother {
    pub last_raw: f64,
    pub ema: Option<f64>,
    pub effective: Option<f64>,
}

impl DrawdownHazardSmoother {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.last_raw = 0.0;
        self.ema = None;
        self.effective = None;
    }

    /// Advances the filter by one causal step and returns `(raw_clamped, ema, effective_hazard)`.
    pub fn update(&mut self, p_dd_raw: f64, algo_raw: &AllocationAlgorithm) -> (f64, f64, f64) {
        let algo = algo_raw.clamped();
        let raw = if p_dd_raw.is_finite() {
            p_dd_raw.clamp(0.0, 1.0)
        } else {
            self.ema.unwrap_or(0.5)
        };
        self.last_raw = raw;
        let new_ema = match self.ema {
            None => raw,
            Some(prev) => {
                let alpha = if raw > prev {
                    algo.dd_ema_alpha_up
                } else {
                    algo.dd_ema_alpha_down
                };
                (prev + alpha * (raw - prev)).clamp(0.0, 1.0)
            }
        };
        self.ema = Some(new_ema);
        let new_eff = match self.effective {
            None => new_ema,
            Some(prev_eff) => {
                let emergency_cross =
                    new_ema >= algo.drawdown_exit_thresh && prev_eff < algo.drawdown_exit_thresh;
                if (new_ema - prev_eff).abs() >= algo.dd_deadband || emergency_cross {
                    new_ema
                } else {
                    prev_eff
                }
            }
        };
        self.effective = Some(new_eff);
        (raw, new_ema, new_eff)
    }

    pub fn current_ema(&self) -> f64 {
        self.ema.unwrap_or(self.last_raw)
    }

    pub fn current_effective(&self) -> f64 {
        self.effective.unwrap_or_else(|| self.current_ema())
    }
}

/// Single unified Aras Core model weights (v3 Residual Gated Multi-Scale Causal TCN encoder
/// + dual-horizon 24h/7d drawdown hazard + multi-horizon quantiles + continuation & RS rank heads
/// + JEPA predictor + evolved allocation parameters), with lossless v1/v2 backward-compatible decode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreWeights {
    #[serde(default = "default_model_version")]
    pub model_version: u32,
    pub cfg: ArasCoreConfig,
    pub generation: u32,
    pub trained_samples: u32,
    pub is_trained: bool,
    pub train_vicreg_loss: f64,
    pub val_brier_dd24: f64,
    pub val_sharpe: f64,
    pub algorithm: AllocationAlgorithm,
    // Encoder: d_in -> d_latent (SiLU), then v3 SwiGLU residual gate (or legacy v1/v2 MLP) -> LayerNorm
    pub enc_w1: Vec<f32>,
    pub enc_b1: Vec<f32>,
    pub enc_w2: Vec<f32>,
    pub enc_b2: Vec<f32>,
    #[serde(default)]
    pub enc_gate_w: Vec<f32>, // [d_latent * d_latent] in v3, empty in v1/v2
    #[serde(default)]
    pub enc_gate_b: Vec<f32>, // [d_latent] in v3, empty in v1/v2
    // Multi-scale causal TCN / continuous memory fusion over [z, mem]
    pub gru_wz: Vec<f32>,
    pub gru_bz: Vec<f32>,
    pub gru_wh: Vec<f32>,
    pub gru_bh: Vec<f32>,
    pub stm_proj: Vec<f32>,
    // Multi-head readouts
    pub quantile_w: Vec<f32>,   // [12 * d_latent] in v3 (4h/24h/72h/7d), [9 * d_latent] in v1/v2
    pub quantile_b: Vec<f32>,   // [12] in v3, [9] in v1/v2
    pub dd_hazard_w: Vec<f32>,  // [4 * d_latent] in v3 (4h/24h/72h/7d), [3 * d_latent] in v1/v2
    pub dd_hazard_b: Vec<f32>,  // [4] in v3, [3] in v1/v2
    pub rs_rank_w: Vec<f32>,    // [d_latent]
    pub rs_rank_b: Vec<f32>,    // [1]
    #[serde(default)]
    pub trend_cont_w: Vec<f32>, // [d_latent] in v3 (P(fwd_ret_7d > 0)), empty in v1/v2
    #[serde(default)]
    pub trend_cont_b: Vec<f32>, // [1] in v3, empty in v1/v2
    pub regime_w: Vec<f32>,     // [4 * d_latent]
    pub regime_b: Vec<f32>,     // [4]
    // Auxiliary JEPA latent predictor: [d_latent + 3] -> d_latent -> d_latent
    pub jepa_pred_w1: Vec<f32>,
    pub jepa_pred_b1: Vec<f32>,
    pub jepa_pred_w2: Vec<f32>,
    pub jepa_pred_b2: Vec<f32>,
    // StepJEPA v4: shared gated latent step predictor P + adaptive halting head h(z_k)
    #[serde(default)]
    pub step_pred_w: Vec<f32>,
    #[serde(default)]
    pub step_pred_b: Vec<f32>,
    #[serde(default)]
    pub step_gate_w: Vec<f32>,
    #[serde(default)]
    pub step_gate_b: Vec<f32>,
    #[serde(default)]
    pub step_halt_w: Vec<f32>,
    #[serde(default)]
    pub step_halt_b: Vec<f32>,
}

impl ArasCoreWeights {
    pub fn is_v3(&self) -> bool {
        self.model_version >= 3
    }

    pub fn is_v4(&self) -> bool {
        self.model_version >= 4 && !self.step_pred_w.is_empty()
    }

    /// Creates deterministically initialized (untrained, `is_trained = false`) v3 weights.
    pub fn new_untrained(cfg: ArasCoreConfig, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let d_in = cfg.d_in;
        let d = cfg.d_latent;
        let mut init_mat = |rows: usize, cols: usize| -> Vec<f32> {
            let scale = (2.0 / (rows + cols).max(1) as f64).sqrt();
            (0..rows * cols)
                .map(|_| ((rng.next_f64() * 2.0 - 1.0) * scale) as f32)
                .collect()
        };
        Self {
            model_version: ARAS_CORE_FORMAT_VERSION,
            cfg,
            generation: 0,
            trained_samples: 0,
            is_trained: false,
            train_vicreg_loss: 0.0,
            val_brier_dd24: 0.25,
            val_sharpe: 0.0,
            algorithm: AllocationAlgorithm::default(),
            enc_w1: init_mat(d, d_in),
            enc_b1: vec![0.0; d],
            enc_w2: init_mat(d, d),
            enc_b2: vec![0.0; d],
            enc_gate_w: init_mat(d, d),
            enc_gate_b: vec![0.0; d],
            gru_wz: init_mat(d, 2 * d),
            gru_bz: vec![0.0; d],
            gru_wh: init_mat(d, 2 * d),
            gru_bh: vec![0.0; d],
            stm_proj: init_mat(d, d),
            quantile_w: init_mat(12, d),
            quantile_b: vec![0.0; 12],
            dd_hazard_w: init_mat(4, d),
            dd_hazard_b: vec![-1.5; 4],
            rs_rank_w: init_mat(1, d),
            rs_rank_b: vec![0.0; 1],
            trend_cont_w: init_mat(1, d),
            trend_cont_b: vec![0.0; 1],
            regime_w: init_mat(4, d),
            regime_b: vec![0.0; 4],
            jepa_pred_w1: init_mat(d, d + 3),
            jepa_pred_b1: vec![0.0; d],
            jepa_pred_w2: init_mat(d, d),
            jepa_pred_b2: vec![0.0; d],
            step_pred_w: init_mat(d, d),
            step_pred_b: vec![0.0; d],
            step_gate_w: init_mat(d, d),
            step_gate_b: vec![-0.5; d],
            step_halt_w: init_mat(1, d),
            step_halt_b: vec![0.25; 1],
        }
    }

    pub fn verify_integrity(&self) -> Result<(), String> {
        let d_in = self.cfg.d_in;
        let d = self.cfg.d_latent;
        if d_in == 0 || d == 0 || self.cfg.stm_len == 0 || d > 512 || d_in > 512 {
            return Err(format!("invalid ArasCoreConfig: {:?}", self.cfg));
        }
        let check = |name: &str, v: &[f32], expected: usize| -> Result<(), String> {
            if v.len() != expected {
                return Err(format!("{name} len {} != expected {expected}", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("{name} contains non-finite value"));
            }
            Ok(())
        };
        let n_q = if self.is_v3() { 12 } else { 9 };
        let n_dd = if self.is_v3() { 4 } else { 3 };
        check("enc_w1", &self.enc_w1, d * d_in)?;
        check("enc_b1", &self.enc_b1, d)?;
        check("enc_w2", &self.enc_w2, d * d)?;
        check("enc_b2", &self.enc_b2, d)?;
        if self.is_v3() {
            check("enc_gate_w", &self.enc_gate_w, d * d)?;
            check("enc_gate_b", &self.enc_gate_b, d)?;
            check("trend_cont_w", &self.trend_cont_w, d)?;
            check("trend_cont_b", &self.trend_cont_b, 1)?;
        }
        check("gru_wz", &self.gru_wz, d * 2 * d)?;
        check("gru_bz", &self.gru_bz, d)?;
        check("gru_wh", &self.gru_wh, d * 2 * d)?;
        check("gru_bh", &self.gru_bh, d)?;
        check("stm_proj", &self.stm_proj, d * d)?;
        check("quantile_w", &self.quantile_w, n_q * d)?;
        check("quantile_b", &self.quantile_b, n_q)?;
        check("dd_hazard_w", &self.dd_hazard_w, n_dd * d)?;
        check("dd_hazard_b", &self.dd_hazard_b, n_dd)?;
        check("rs_rank_w", &self.rs_rank_w, d)?;
        check("rs_rank_b", &self.rs_rank_b, 1)?;
        check("regime_w", &self.regime_w, 4 * d)?;
        check("regime_b", &self.regime_b, 4)?;
        check("jepa_pred_w1", &self.jepa_pred_w1, d * (d + 3))?;
        check("jepa_pred_b1", &self.jepa_pred_b1, d)?;
        check("jepa_pred_w2", &self.jepa_pred_w2, d * d)?;
        check("jepa_pred_b2", &self.jepa_pred_b2, d)?;
        if self.model_version >= 4 {
            check("step_pred_w", &self.step_pred_w, d * d)?;
            check("step_pred_b", &self.step_pred_b, d)?;
            check("step_gate_w", &self.step_gate_w, d * d)?;
            check("step_gate_b", &self.step_gate_b, d)?;
            check("step_halt_w", &self.step_halt_w, d)?;
            check("step_halt_b", &self.step_halt_b, 1)?;
        }
        if !self.train_vicreg_loss.is_finite()
            || !self.val_brier_dd24.is_finite()
            || !self.val_sharpe.is_finite()
        {
            return Err("non-finite scalar metadata in ArasCoreWeights".into());
        }
        Ok(())
    }

    pub fn param_count(&self) -> usize {
        self.enc_w1.len()
            + self.enc_b1.len()
            + self.enc_w2.len()
            + self.enc_b2.len()
            + self.enc_gate_w.len()
            + self.enc_gate_b.len()
            + self.gru_wz.len()
            + self.gru_bz.len()
            + self.gru_wh.len()
            + self.gru_bh.len()
            + self.stm_proj.len()
            + self.quantile_w.len()
            + self.quantile_b.len()
            + self.dd_hazard_w.len()
            + self.dd_hazard_b.len()
            + self.rs_rank_w.len()
            + self.rs_rank_b.len()
            + self.trend_cont_w.len()
            + self.trend_cont_b.len()
            + self.regime_w.len()
            + self.regime_b.len()
            + self.jepa_pred_w1.len()
            + self.jepa_pred_b1.len()
            + self.jepa_pred_w2.len()
            + self.jepa_pred_b2.len()
            + self.step_pred_w.len()
            + self.step_pred_b.len()
            + self.step_gate_w.len()
            + self.step_gate_b.len()
            + self.step_halt_w.len()
            + self.step_halt_b.len()
    }

    /// Runs one causal forward step for a single symbol, updating its causal temporal memory.
    pub fn forward_step(
        &self,
        features: &[f64],
        state: &mut ArasCoreRecurrentState,
    ) -> Result<ArasCorePrediction, String> {
        let d_in = self.cfg.d_in;
        let d = self.cfg.d_latent;
        if features.len() != d_in {
            return Err(format!(
                "feature len {} != model d_in {}",
                features.len(),
                d_in
            ));
        }
        if state.h.len() != d || state.stm_cap != self.cfg.stm_len.max(1) {
            *state = ArasCoreRecurrentState::new(&self.cfg);
        }
        let x: Vec<f32> = features
            .iter()
            .map(|&v| if v.is_finite() { v as f32 } else { 0.0 })
            .collect();

        // Layer 1 + SiLU
        let mut h1 = vec![0.0f32; d];
        matvec_add(&self.enc_w1, &self.enc_b1, &x, &mut h1);
        for v in &mut h1 {
            *v = silu_f32(*v);
        }

        let h_new = if self.is_v3() {
            // v3 Residual Gated Encoder (SwiGLU residual) + LayerNorm
            let mut val_enc = vec![0.0f32; d];
            matvec_add(&self.enc_w2, &self.enc_b2, &h1, &mut val_enc);
            let mut gate_enc = vec![0.0f32; d];
            matvec_add(&self.enc_gate_w, &self.enc_gate_b, &h1, &mut gate_enc);
            let mut z = vec![0.0f32; d];
            for i in 0..d {
                z[i] = h1[i] + silu_f32(gate_enc[i]) * val_enc[i];
            }
            layer_norm_inplace(&mut z);

            // Push z_t into causal ring buffer (finite-horizon multi-scale TCN: lags 4h & 15h)
            state.stm.push_back(z.clone());
            while state.stm.len() > state.stm_cap {
                state.stm.pop_front();
            }
            let len = state.stm.len();
            let idx4 = len.saturating_sub(1 + 4.min(len.saturating_sub(1)));
            let idx15 = len.saturating_sub(1 + 15.min(len.saturating_sub(1)));
            let mut tcn_ctx = vec![0.0f32; d];
            let z4 = &state.stm[idx4];
            let z15 = &state.stm[idx15];
            for i in 0..d {
                tcn_ctx[i] = 0.5 * z4[i] + 0.5 * z15[i];
            }
            let mut mem = vec![0.0f32; d];
            matvec_no_bias(&self.stm_proj, &tcn_ctx, &mut mem);
            for m in &mut mem {
                *m = m.tanh();
            }

            // Gated multi-scale temporal fusion: h_new = (1 - g) * z + g * cand([z, mem])
            let mut cat = Vec::with_capacity(2 * d);
            cat.extend_from_slice(&z);
            cat.extend_from_slice(&mem);
            let mut gate = vec![0.0f32; d];
            matvec_add(&self.gru_wz, &self.gru_bz, &cat, &mut gate);
            let mut cand = vec![0.0f32; d];
            matvec_add(&self.gru_wh, &self.gru_bh, &cat, &mut cand);
            let mut h_out = vec![0.0f32; d];
            for i in 0..d {
                let g = sigmoid_f32(gate[i]);
                let c = cand[i].tanh();
                h_out[i] = (1.0 - g) * z[i] + g * c;
            }
            state.h = h_out.clone();
            h_out
        } else {
            // Legacy v1/v2 forward path (100% bit-exact backward compatibility)
            let mut z = vec![0.0f32; d];
            matvec_add(&self.enc_w2, &self.enc_b2, &h1, &mut z);
            layer_norm_inplace(&mut z);

            let mut stm_mean = vec![0.0f32; d];
            if !state.stm.is_empty() {
                let inv = 1.0 / state.stm.len() as f32;
                for slot in &state.stm {
                    for (a, &b) in stm_mean.iter_mut().zip(slot.iter()) {
                        *a += b * inv;
                    }
                }
            } else {
                stm_mean.copy_from_slice(&state.h);
            }
            let mut mem = vec![0.0f32; d];
            matvec_no_bias(&self.stm_proj, &stm_mean, &mut mem);
            for (m, &prev_h) in mem.iter_mut().zip(state.h.iter()) {
                *m = (*m + prev_h).tanh();
            }

            let mut cat = Vec::with_capacity(2 * d);
            cat.extend_from_slice(&z);
            cat.extend_from_slice(&mem);
            let mut gate = vec![0.0f32; d];
            matvec_add(&self.gru_wz, &self.gru_bz, &cat, &mut gate);
            let mut cand = vec![0.0f32; d];
            matvec_add(&self.gru_wh, &self.gru_bh, &cat, &mut cand);
            let mut h_out = vec![0.0f32; d];
            for i in 0..d {
                let g = sigmoid_f32(gate[i]);
                let c = cand[i].tanh();
                h_out[i] = (1.0 - g) * state.h[i] + g * c;
            }
            state.h = h_out.clone();
            state.stm.push_back(h_out.clone());
            while state.stm.len() > state.stm_cap {
                state.stm.pop_front();
            }
            h_out
        };

        // StepJEPA v4: Adaptive-depth latent rollout z_0 -> z_1 -> ... -> z_{K-1} with
        // stick-breaking halting (`STEP_JEPA_HALT_THRESH = 0.85`) + on-demand Step Decoder D!
        let (h_final, reasoning_steps_used, step_1_latent, step_trace) = if self.is_v4() {
            let mut zs: Vec<Vec<f32>> = Vec::with_capacity(STEP_JEPA_MAX_STEPS);
            let mut halt_probs: Vec<f64> = Vec::with_capacity(STEP_JEPA_MAX_STEPS);
            let mut alphas: Vec<f64> = Vec::with_capacity(STEP_JEPA_MAX_STEPS);
            let mut z_cur = h_new.clone();
            let mut rem = 1.0_f64;
            let mut cum = 0.0_f64;
            let mut steps_used = 1usize;

            for s in 0..STEP_JEPA_MAX_STEPS {
                let mut h_logit = [0.0f32; 1];
                matvec_add(&self.step_halt_w, &self.step_halt_b, &z_cur, &mut h_logit);
                let hp = sigmoid_f64(h_logit[0] as f64);
                let will_halt = (s == STEP_JEPA_MAX_STEPS - 1) || (cum + rem * hp >= STEP_JEPA_HALT_THRESH);
                let a_s = if will_halt { rem } else { rem * hp };
                zs.push(z_cur.clone());
                halt_probs.push(hp);
                alphas.push(a_s);
                cum += a_s;
                rem = if will_halt { 0.0 } else { rem * (1.0 - hp) };
                steps_used = s + 1;

                // Always compute at least step 1 so `step_1_latent` is available for live online surprise tracking.
                if !will_halt || s == 0 {
                    let mut val = vec![0.0f32; d];
                    matvec_add(&self.step_pred_w, &self.step_pred_b, &z_cur, &mut val);
                    for v in &mut val {
                        *v = silu_f32(*v);
                    }
                    let mut gat = vec![0.0f32; d];
                    matvec_add(&self.step_gate_w, &self.step_gate_b, &z_cur, &mut gat);
                    let mut z_nxt = vec![0.0f32; d];
                    for i in 0..d {
                        z_nxt[i] = z_cur[i] + val[i] * sigmoid_f32(gat[i]);
                    }
                    layer_norm_inplace(&mut z_nxt);
                    if will_halt && s == 0 {
                        // Store step_1_latent cleanly while halting pondered mix at step 1
                        zs.push(z_nxt);
                        break;
                    }
                    z_cur = z_nxt;
                } else {
                    break;
                }
            }

            let step1 = zs.get(1).cloned().unwrap_or_else(|| h_new.clone());
            let mut z_star = vec![0.0f32; d];
            for s in 0..steps_used {
                let aw = alphas[s] as f32;
                let z_s = &zs[s];
                for i in 0..d {
                    z_star[i] += aw * z_s[i];
                }
            }

            // Role 4 On-Demand Step Decoder D: decode each pondered step via shared readout heads
            let mut trace = Vec::with_capacity(steps_used);
            for s in 0..steps_used {
                let z_s = &zs[s];
                let mut dd_s = vec![0.0f32; self.dd_hazard_b.len()];
                matvec_add(&self.dd_hazard_w, &self.dd_hazard_b, z_s, &mut dd_s);
                let p24 = sigmoid_f64(dd_s.get(1).copied().unwrap_or(0.0) as f64);
                let p7d = sigmoid_f64(dd_s.get(3).or(dd_s.get(2)).copied().unwrap_or(0.0) as f64);
                let mut tc_s = [0.0f32; 1];
                let p_cont = if self.trend_cont_b.len() == 1 {
                    matvec_add(&self.trend_cont_w, &self.trend_cont_b, z_s, &mut tc_s);
                    sigmoid_f64(tc_s[0] as f64)
                } else {
                    0.5
                };
                let mut rg_s = [0.0f32; 4];
                matvec_add(&self.regime_w, &self.regime_b, z_s, &mut rg_s);
                let rp_s = softmax4(&rg_s);
                let mut br = 0usize;
                for ri in 1..4 {
                    if rp_s[ri] > rp_s[br] {
                        br = ri;
                    }
                }
                let r_lbl = MarketRegime::from_index(br).label().to_string();
                let summary = format!(
                    "Step {}: {} regime, 7d continuation {:.0}%, 24h/7d hazard {:.0}%/{:.0}% (halt {:.0}%)",
                    s + 1,
                    r_lbl,
                    p_cont * 100.0,
                    p24 * 100.0,
                    p7d * 100.0,
                    halt_probs[s] * 100.0,
                );
                trace.push(StepReasoningEntry {
                    step: s + 1,
                    halt_prob: halt_probs[s],
                    alpha_weight: alphas[s],
                    regime_label: r_lbl,
                    p_dd_24h: p24,
                    p_dd_7d: p7d,
                    trend_cont_prob: p_cont,
                    summary,
                });
            }
            (z_star, steps_used, step1, trace)
        } else {
            let s1 = self.predict_jepa_latent(&h_new, 1);
            (h_new.clone(), 1, s1, Vec::new())
        };

        // QuantileHead (12 outputs in v3/v4: 4h/24h/72h/7d; 9 outputs in v1/v2)
        let n_q = self.quantile_b.len();
        let mut q_raw = vec![0.0f32; n_q];
        matvec_add(&self.quantile_w, &self.quantile_b, &h_final, &mut q_raw);
        let mono = |a: f32, b: f32, c: f32| -> (f64, f64, f64) {
            let q50 = b as f64;
            let lo_spread = softplus_f64(a as f64);
            let hi_spread = softplus_f64(c as f64);
            (q50 - lo_spread, q50, q50 + hi_spread)
        };
        let (q10_4h, q50_4h, q90_4h) = mono(q_raw[0], q_raw[1], q_raw[2]);
        let (q10_24h, q50_24h, q90_24h) = mono(q_raw[3], q_raw[4], q_raw[5]);
        let (q10_72h, q50_72h, q90_72h) = mono(q_raw[6], q_raw[7], q_raw[8]);
        let (q10_7d, q50_7d, q90_7d) = if n_q >= 12 {
            mono(q_raw[9], q_raw[10], q_raw[11])
        } else {
            (q10_72h, q50_72h, q90_72h)
        };

        // DrawdownHazardHead (4 sigmoid probabilities in v3/v4: 4h/24h/72h/7d; 3 in v1/v2)
        let n_dd = self.dd_hazard_b.len();
        let mut dd_logits = vec![0.0f32; n_dd];
        matvec_add(&self.dd_hazard_w, &self.dd_hazard_b, &h_final, &mut dd_logits);
        let p_dd_72h = sigmoid_f64(dd_logits[2] as f64);
        let drawdown_hazard = DrawdownHazardForecast {
            p_dd_4h: sigmoid_f64(dd_logits[0] as f64),
            p_dd_24h: sigmoid_f64(dd_logits[1] as f64),
            p_dd_72h,
            p_dd_7d: if n_dd >= 4 {
                sigmoid_f64(dd_logits[3] as f64)
            } else {
                p_dd_72h
            },
        };

        // RelativeStrengthRankHead
        let mut rs = vec![0.0f32; 1];
        matvec_add(&self.rs_rank_w, &self.rs_rank_b, &h_final, &mut rs);
        let relative_strength_rank = (rs[0] as f64).tanh();

        // TrendContinuationHead (v3/v4: P(fwd_ret_7d > 0))
        let trend_continuation_prob = if self.is_v3() && self.trend_cont_b.len() == 1 {
            let mut tc = vec![0.0f32; 1];
            matvec_add(&self.trend_cont_w, &self.trend_cont_b, &h_final, &mut tc);
            sigmoid_f64(tc[0] as f64)
        } else {
            0.5
        };

        // MarketRegimeHead (4-class softmax)
        let mut reg_logits = vec![0.0f32; 4];
        matvec_add(&self.regime_w, &self.regime_b, &h_final, &mut reg_logits);
        let regime_probs = softmax4(&reg_logits);
        let mut best_r = 0usize;
        for i in 1..4 {
            if regime_probs[i] > regime_probs[best_r] {
                best_r = i;
            }
        }

        // Auxiliary JEPA latent prediction at 24h horizon (horizon_idx = 1 -> [0, 1, 0])
        let jepa_next_latent_24h = self.predict_jepa_latent(&h_final, 1);

        Ok(ArasCorePrediction {
            quantiles: QuantileForecast {
                q10_4h,
                q50_4h,
                q90_4h,
                q10_24h,
                q50_24h,
                q90_24h,
                q10_72h,
                q50_72h,
                q90_72h,
                q10_7d,
                q50_7d,
                q90_7d,
            },
            drawdown_hazard,
            relative_strength_rank,
            trend_continuation_prob,
            regime_probs,
            predicted_regime: MarketRegime::from_index(best_r),
            latent: h_new,
            jepa_next_latent_24h,
            reasoning_steps_used,
            step_1_latent,
            step_trace,
        })
    }

    /// Predicts target future latent `z_{t+h}` for horizon index `0=4h, 1=24h, 2=72h`.
    pub fn predict_jepa_latent(&self, latent: &[f32], horizon_idx: usize) -> Vec<f32> {
        let d = self.cfg.d_latent;
        let mut inp = Vec::with_capacity(d + 3);
        inp.extend_from_slice(latent);
        for h in 0..3 {
            inp.push(if h == horizon_idx { 1.0 } else { 0.0 });
        }
        let mut mid = vec![0.0f32; d];
        matvec_add(&self.jepa_pred_w1, &self.jepa_pred_b1, &inp, &mut mid);
        for v in &mut mid {
            *v = silu_f32(*v);
        }
        let mut out = vec![0.0f32; d];
        matvec_add(&self.jepa_pred_w2, &self.jepa_pred_b2, &mid, &mut out);
        out
    }
}

/// Computes the VICReg auxiliary loss (Invariance MSE + Variance hinge + Covariance decorrelation)
/// between batches of predicted future latents and target latents.
pub fn compute_vicreg_loss(pred_latents: &[Vec<f32>], target_latents: &[Vec<f32>]) -> f64 {
    let n = pred_latents.len().min(target_latents.len());
    if n < 2 {
        return 0.0;
    }
    let d = pred_latents[0].len();
    if d == 0 {
        return 0.0;
    }
    // Invariance (MSE)
    let mut inv = 0.0;
    for i in 0..n {
        for j in 0..d {
            let diff = pred_latents[i][j] as f64 - target_latents[i][j] as f64;
            inv += diff * diff;
        }
    }
    inv /= (n * d) as f64;

    // Variance hinge + off-diagonal covariance penalty on predicted latents
    let mut mean = vec![0.0; d];
    for row in pred_latents.iter().take(n) {
        for j in 0..d {
            mean[j] += row[j] as f64;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut var_loss = 0.0;
    for j in 0..d {
        let mut v = 0.0;
        for row in pred_latents.iter().take(n) {
            let c = row[j] as f64 - mean[j];
            v += c * c;
        }
        let std = (v / (n - 1) as f64 + 1e-4).sqrt();
        var_loss += (1.0 - std).max(0.0);
    }
    var_loss /= d as f64;

    let mut cov_loss = 0.0;
    for a in 0..d {
        for b in (a + 1)..d {
            let mut c = 0.0;
            for row in pred_latents.iter().take(n) {
                c += (row[a] as f64 - mean[a]) * (row[b] as f64 - mean[b]);
            }
            c /= (n - 1) as f64;
            cov_loss += 2.0 * c * c;
        }
    }
    cov_loss /= d as f64;
    25.0 * inv + 25.0 * var_loss + cov_loss
}

fn matvec_add(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (r, o) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = b[r];
        for (a, c) in row.iter().zip(x.iter()) {
            acc += a * c;
        }
        *o = acc;
    }
}

fn matvec_no_bias(w: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (r, o) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (a, c) in row.iter().zip(x.iter()) {
            acc += a * c;
        }
        *o = acc;
    }
}

fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn sigmoid_f32(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-xc).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    let xc = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-xc).exp())
}

fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn layer_norm_inplace(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let n = v.len() as f32;
    let mean: f32 = v.iter().sum::<f32>() / n;
    let var: f32 = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for x in v.iter_mut() {
        *x = (*x - mean) * inv;
    }
}

fn softmax4(logits: &[f32]) -> [f64; 4] {
    let mut mx = f32::NEG_INFINITY;
    for &l in logits.iter().take(4) {
        if l > mx {
            mx = l;
        }
    }
    let mut exps = [0.0f64; 4];
    let mut sum = 0.0;
    for i in 0..4 {
        let e = ((logits[i] - mx) as f64).clamp(-40.0, 40.0).exp();
        exps[i] = e;
        sum += e;
    }
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    } else {
        exps = [0.25; 4];
    }
    exps
}

// --- Fail-closed CRC32C Binary Persistence (`ARASCOR1`) ---

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32_vec(buf: &mut Vec<u8>, v: &[f32]) {
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.data.len() {
            return Err("unexpected EOF reading u32".into());
        }
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.data[self.pos..self.pos + 4]);
        self.pos += 4;
        Ok(u32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        if self.pos + 8 > self.data.len() {
            return Err("unexpected EOF reading f64".into());
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        let v = f64::from_le_bytes(b);
        if !v.is_finite() {
            return Err("non-finite f64 in ARASCOR1 stream".into());
        }
        Ok(v)
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| "vector length overflow".to_string())?;
        if self.pos + bytes > self.data.len() {
            return Err(format!("unexpected EOF reading f32[{len}]"));
        }
        let mut out = Vec::with_capacity(len);
        for chunk in self.data[self.pos..self.pos + bytes].chunks_exact(4) {
            let mut b = [0u8; 4];
            b.copy_from_slice(chunk);
            let v = f32::from_le_bytes(b);
            if !v.is_finite() {
                return Err("non-finite f32 in ARASCOR1 stream".into());
            }
            out.push(v);
        }
        self.pos += bytes;
        Ok(out)
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
}

/// Encodes `ArasCoreWeights` into versioned, length-checked, CRC32C-checksummed `ARASCOR1` bytes.
pub fn encode_aras_core_binary(w: &ArasCoreWeights) -> Result<Vec<u8>, String> {
    w.verify_integrity()?;
    let version = if w.is_v3() {
        ARAS_CORE_FORMAT_VERSION
    } else {
        w.model_version.clamp(ARAS_CORE_MIN_COMPAT_VERSION, 2)
    };
    let mut payload = Vec::new();
    push_u32(&mut payload, w.cfg.d_in as u32);
    push_u32(&mut payload, w.cfg.d_latent as u32);
    push_u32(&mut payload, w.cfg.stm_len as u32);
    push_u32(&mut payload, w.generation);
    push_u32(&mut payload, w.trained_samples);
    push_u32(&mut payload, if w.is_trained { 1 } else { 0 });

    push_f64(&mut payload, w.train_vicreg_loss);
    push_f64(&mut payload, w.val_brier_dd24);
    push_f64(&mut payload, w.val_sharpe);

    let a = w.algorithm.clamped();
    push_f64(&mut payload, a.lambda_dd);
    push_f64(&mut payload, a.tau_tilt);
    push_f64(&mut payload, a.rebalance_band);
    push_f64(&mut payload, a.min_edge_mult);
    push_f64(&mut payload, a.entry_spike_z_cap);
    push_f64(&mut payload, a.min_rs_rank_cutoff);
    push_f64(&mut payload, a.min_hold_bars as f64);
    push_f64(&mut payload, a.spread_cap_bps);
    push_f64(&mut payload, a.vol_scale_power);
    push_f64(&mut payload, a.drawdown_exit_thresh);
    push_f64(&mut payload, a.whipsaw_reentry_cooldown as f64);
    push_f64(&mut payload, a.crash_exposure_cap);
    if version >= 2 {
        push_f64(&mut payload, a.dd_ema_alpha_up);
        push_f64(&mut payload, a.dd_ema_alpha_down);
        push_f64(&mut payload, a.dd_deadband);
    }
    if version >= 3 {
        push_f64(&mut payload, a.top_k as f64);
        push_f64(&mut payload, a.trend_floor);
        push_f64(&mut payload, a.rebalance_cadence_h as f64);
        push_f64(&mut payload, a.trailing_stop_vol_mult);
    }

    push_f32_vec(&mut payload, &w.enc_w1);
    push_f32_vec(&mut payload, &w.enc_b1);
    push_f32_vec(&mut payload, &w.enc_w2);
    push_f32_vec(&mut payload, &w.enc_b2);
    if version >= 3 {
        push_f32_vec(&mut payload, &w.enc_gate_w);
        push_f32_vec(&mut payload, &w.enc_gate_b);
    }
    push_f32_vec(&mut payload, &w.gru_wz);
    push_f32_vec(&mut payload, &w.gru_bz);
    push_f32_vec(&mut payload, &w.gru_wh);
    push_f32_vec(&mut payload, &w.gru_bh);
    push_f32_vec(&mut payload, &w.stm_proj);
    push_f32_vec(&mut payload, &w.quantile_w);
    push_f32_vec(&mut payload, &w.quantile_b);
    push_f32_vec(&mut payload, &w.dd_hazard_w);
    push_f32_vec(&mut payload, &w.dd_hazard_b);
    push_f32_vec(&mut payload, &w.rs_rank_w);
    push_f32_vec(&mut payload, &w.rs_rank_b);
    if version >= 3 {
        push_f32_vec(&mut payload, &w.trend_cont_w);
        push_f32_vec(&mut payload, &w.trend_cont_b);
    }
    push_f32_vec(&mut payload, &w.regime_w);
    push_f32_vec(&mut payload, &w.regime_b);
    push_f32_vec(&mut payload, &w.jepa_pred_w1);
    push_f32_vec(&mut payload, &w.jepa_pred_b1);
    push_f32_vec(&mut payload, &w.jepa_pred_w2);
    push_f32_vec(&mut payload, &w.jepa_pred_b2);
    if version >= 4 {
        push_f32_vec(&mut payload, &w.step_pred_w);
        push_f32_vec(&mut payload, &w.step_pred_b);
        push_f32_vec(&mut payload, &w.step_gate_w);
        push_f32_vec(&mut payload, &w.step_gate_b);
        push_f32_vec(&mut payload, &w.step_halt_w);
        push_f32_vec(&mut payload, &w.step_halt_b);
    }

    if payload.len() + 20 > MAX_ARAS_CORE_BYTES {
        return Err("ARASCOR1 payload exceeds max bounded size".into());
    }
    let crc = crc32c::crc32c(&payload);
    let mut out = Vec::with_capacity(20 + payload.len());
    out.extend_from_slice(ARAS_CORE_MAGIC);
    push_u32(&mut out, version);
    push_u32(&mut out, payload.len() as u32);
    push_u32(&mut out, crc);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Complete shadow-decode of `ARASCOR1` bytes (v1, v2, and v3); fails closed on magic, version,
/// length, CRC32C, NaN/Inf, or trailing garbage.
pub fn decode_aras_core_binary(bytes: &[u8]) -> Result<ArasCoreWeights, String> {
    if bytes.len() < 20 || bytes.len() > MAX_ARAS_CORE_BYTES {
        return Err(format!("invalid ARASCOR1 byte length {}", bytes.len()));
    }
    if &bytes[0..8] != ARAS_CORE_MAGIC {
        return Err("invalid ARASCOR1 magic header".into());
    }
    let mut hdr = Cursor::new(&bytes[8..20]);
    let version = hdr.read_u32()?;
    if !(ARAS_CORE_MIN_COMPAT_VERSION..=ARAS_CORE_FORMAT_VERSION).contains(&version) {
        return Err(format!("unsupported ARASCOR1 format version {version}"));
    }
    let payload_len = hdr.read_u32()? as usize;
    let expected_crc = hdr.read_u32()?;
    if 20 + payload_len != bytes.len() {
        return Err(format!(
            "ARASCOR1 payload length mismatch: header={payload_len}, actual={}",
            bytes.len() - 20
        ));
    }
    let payload = &bytes[20..];
    let actual_crc = crc32c::crc32c(payload);
    if actual_crc != expected_crc {
        return Err(format!(
            "ARASCOR1 CRC32C mismatch: expected={expected_crc:#010x}, actual={actual_crc:#010x}"
        ));
    }

    let mut cur = Cursor::new(payload);
    let d_in = cur.read_u32()? as usize;
    let d_latent = cur.read_u32()? as usize;
    let stm_len = cur.read_u32()? as usize;
    let generation = cur.read_u32()?;
    let trained_samples = cur.read_u32()?;
    let flags = cur.read_u32()?;
    let cfg = ArasCoreConfig {
        d_in,
        d_latent,
        stm_len,
    };
    if d_in == 0 || d_latent == 0 || stm_len == 0 || d_in > 512 || d_latent > 512 {
        return Err(format!("ARASCOR1 invalid dimensions {:?}", cfg));
    }

    let train_vicreg_loss = cur.read_f64()?;
    let val_brier_dd24 = cur.read_f64()?;
    let val_sharpe = cur.read_f64()?;

    let lambda_dd = cur.read_f64()?;
    let tau_tilt = cur.read_f64()?;
    let rebalance_band = cur.read_f64()?;
    let min_edge_mult = cur.read_f64()?;
    let entry_spike_z_cap = cur.read_f64()?;
    let min_rs_rank_cutoff = cur.read_f64()?;
    let min_hold_bars = cur.read_f64()?.max(0.0).round() as usize;
    let spread_cap_bps = cur.read_f64()?;
    let vol_scale_power = cur.read_f64()?;
    let drawdown_exit_thresh = cur.read_f64()?;
    let whipsaw_reentry_cooldown = cur.read_f64()?.max(0.0).round() as usize;
    let crash_exposure_cap = cur.read_f64()?;
    // Backward-compatible lossless migration: v1 had unsmoothed raw `p_dd_mkt`; v2 added EMA/deadband;
    // v3 added Top-K Dual-Momentum cash-fallback, trend_floor, rebalance_cadence_h & trailing stop.
    let (dd_ema_alpha_up, dd_ema_alpha_down, dd_deadband) = if version >= 2 {
        (cur.read_f64()?, cur.read_f64()?, cur.read_f64()?)
    } else {
        (1.0, 1.0, 0.0)
    };
    let (top_k, trend_floor, rebalance_cadence_h, trailing_stop_vol_mult) = if version >= 3 {
        (
            cur.read_f64()?.max(0.0).round() as usize,
            cur.read_f64()?,
            cur.read_f64()?.max(1.0).round() as usize,
            cur.read_f64()?,
        )
    } else {
        (0, -2.0, 1, 0.0)
    };
    let algorithm = AllocationAlgorithm {
        lambda_dd,
        tau_tilt,
        rebalance_band,
        min_edge_mult,
        entry_spike_z_cap,
        min_rs_rank_cutoff,
        min_hold_bars,
        spread_cap_bps,
        vol_scale_power,
        drawdown_exit_thresh,
        whipsaw_reentry_cooldown,
        crash_exposure_cap,
        dd_ema_alpha_up,
        dd_ema_alpha_down,
        dd_deadband,
        top_k,
        trend_floor,
        rebalance_cadence_h,
        trailing_stop_vol_mult,
    }
    .clamped();

    let d = d_latent;
    let enc_w1 = cur.read_f32_vec(d * d_in)?;
    let enc_b1 = cur.read_f32_vec(d)?;
    let enc_w2 = cur.read_f32_vec(d * d)?;
    let enc_b2 = cur.read_f32_vec(d)?;
    let (enc_gate_w, enc_gate_b) = if version >= 3 {
        (cur.read_f32_vec(d * d)?, cur.read_f32_vec(d)?)
    } else {
        (Vec::new(), Vec::new())
    };
    let gru_wz = cur.read_f32_vec(d * 2 * d)?;
    let gru_bz = cur.read_f32_vec(d)?;
    let gru_wh = cur.read_f32_vec(d * 2 * d)?;
    let gru_bh = cur.read_f32_vec(d)?;
    let stm_proj = cur.read_f32_vec(d * d)?;
    let n_q = if version >= 3 { 12 } else { 9 };
    let n_dd = if version >= 3 { 4 } else { 3 };
    let quantile_w = cur.read_f32_vec(n_q * d)?;
    let quantile_b = cur.read_f32_vec(n_q)?;
    let dd_hazard_w = cur.read_f32_vec(n_dd * d)?;
    let dd_hazard_b = cur.read_f32_vec(n_dd)?;
    let rs_rank_w = cur.read_f32_vec(d)?;
    let rs_rank_b = cur.read_f32_vec(1)?;
    let (trend_cont_w, trend_cont_b) = if version >= 3 {
        (cur.read_f32_vec(d)?, cur.read_f32_vec(1)?)
    } else {
        (Vec::new(), Vec::new())
    };
    let regime_w = cur.read_f32_vec(4 * d)?;
    let regime_b = cur.read_f32_vec(4)?;
    let jepa_pred_w1 = cur.read_f32_vec(d * (d + 3))?;
    let jepa_pred_b1 = cur.read_f32_vec(d)?;
    let jepa_pred_w2 = cur.read_f32_vec(d * d)?;
    let jepa_pred_b2 = cur.read_f32_vec(d)?;
    let (step_pred_w, step_pred_b, step_gate_w, step_gate_b, step_halt_w, step_halt_b) =
        if version >= 4 {
            (
                cur.read_f32_vec(d * d)?,
                cur.read_f32_vec(d)?,
                cur.read_f32_vec(d * d)?,
                cur.read_f32_vec(d)?,
                cur.read_f32_vec(d)?,
                cur.read_f32_vec(1)?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

    let weights = ArasCoreWeights {
        model_version: version,
        cfg,
        generation,
        trained_samples,
        is_trained: (flags & 1) != 0,
        train_vicreg_loss,
        val_brier_dd24,
        val_sharpe,
        algorithm,
        enc_w1,
        enc_b1,
        enc_w2,
        enc_b2,
        enc_gate_w,
        enc_gate_b,
        gru_wz,
        gru_bz,
        gru_wh,
        gru_bh,
        stm_proj,
        quantile_w,
        quantile_b,
        dd_hazard_w,
        dd_hazard_b,
        rs_rank_w,
        rs_rank_b,
        trend_cont_w,
        trend_cont_b,
        regime_w,
        regime_b,
        jepa_pred_w1,
        jepa_pred_b1,
        jepa_pred_w2,
        jepa_pred_b2,
        step_pred_w,
        step_pred_b,
        step_gate_w,
        step_gate_b,
        step_halt_w,
        step_halt_b,
    };
    if cur.remaining() != 0 {
        return Err(format!("trailing {} bytes in ARASCOR1 payload", cur.remaining()));
    }
    weights.verify_integrity()?;
    Ok(weights)
}

fn prev_backup_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".prev");
    PathBuf::from(os)
}

/// Atomically writes `ARASCOR1` weights to disk, rotating any existing valid file to `.prev`.
pub fn save_aras_core_atomic(weights: &ArasCoreWeights, path: &Path) -> Result<usize, String> {
    let bytes = encode_aras_core_binary(weights)?;
    // Verify shadow decode before touching disk.
    let _ = decode_aras_core_binary(&bytes)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let tmp_path = {
        let mut os = path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    fs::write(&tmp_path, &bytes).map_err(|e| format!("write tmp failed: {e}"))?;
    if path.exists() {
        let prev = prev_backup_path(path);
        let _ = fs::copy(path, &prev);
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename failed: {e}"))?;
    Ok(bytes.len())
}

/// Shadow-decodes `ARASCOR1` weights from `path`; falls back cleanly to `<path>.prev` if the
/// primary file is missing or corrupted, and fails closed if both are invalid.
pub fn load_aras_core_with_fallback(path: &Path) -> Result<(ArasCoreWeights, bool), String> {
    let primary_err = match fs::read(path) {
        Ok(raw) => match decode_aras_core_binary(&raw) {
            Ok(w) => return Ok((w, false)),
            Err(e) => e,
        },
        Err(e) => format!("read primary failed: {e}"),
    };
    let prev = prev_backup_path(path);
    match fs::read(&prev) {
        Ok(raw) => match decode_aras_core_binary(&raw) {
            Ok(w) => Ok((w, true)),
            Err(e_prev) => Err(format!(
                "ARASCOR1 fail-closed: primary ({primary_err}); .prev ({e_prev})"
            )),
        },
        Err(e_prev) => Err(format!(
            "ARASCOR1 fail-closed: primary ({primary_err}); .prev ({e_prev})"
        )),
    }
}

/// Computes the deterministic 8-hex-char CRC32C digest of the canonical `ARASCOR1` payload.
pub fn compute_weights_crc32c_hex(weights: &ArasCoreWeights) -> String {
    match encode_aras_core_binary(weights) {
        Ok(bytes) if bytes.len() >= 20 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[16..20]);
            format!("{:08x}", u32::from_le_bytes(b))
        }
        _ => "00000000".to_string(),
    }
}

/// Shadow-decodes the compiled-in `EMBEDDED_ARAS_CORE_BIN` seed weights with full CRC32C check.
pub fn load_embedded_aras_core() -> Result<ArasCoreWeights, String> {
    decode_aras_core_binary(EMBEDDED_ARAS_CORE_BIN)
}

// ============================================================================
// 3. Single Unified Allocation Rule (`compute_target_weights`)
// ============================================================================

/// Hard constraints act strictly as filters — never as voters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardRiskConstraints {
    pub max_coin_pct: f64,
    pub user_reserve_floor: f64,
    pub daily_loss_stop_hit: bool,
    pub drawdown_pause_hit: bool,
    pub fee_bps_roundtrip: f64,
    /// Total synced account equity in USD (`<= 0.0` = scale-invariant / unbounded mode).
    #[serde(default)]
    pub total_equity_usd: f64,
    /// Minimum executable order notional in USD (safely above exchange `MIN_NOTIONAL`).
    #[serde(default = "default_min_order_usd")]
    pub min_order_usd: f64,
}

fn default_min_order_usd() -> f64 {
    11.0
}

impl Default for HardRiskConstraints {
    fn default() -> Self {
        Self {
            max_coin_pct: 0.35,
            user_reserve_floor: 0.10,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: 20.0,
            total_equity_usd: 0.0,
            min_order_usd: default_min_order_usd(),
        }
    }
}

/// Minimum meaningful portfolio slot weight (`1%`) so demoted-expert `alpha_share` dust tails
/// are pruned consistently across `$10k` and `$100k+` accounts (preserving exact scale invariance).
const MIN_MEANINGFUL_SLOT_WEIGHT: f64 = 0.01;

/// Continuous capital-aware portfolio slot consolidator (zero hardcoded dollar tiers).
///
/// Given raw blended target weights `raw_target` across `elig` symbols, account equity
/// `total_equity_usd`, and exchange minimum ticket `min_order_usd`:
/// - Computes `w_min_slot = (min_order_usd / total_equity_usd).max(0.01)`.
/// - When desired total exposure `B * total_equity_usd < min_order_usd` (or `max_coin_pct` cannot
///   fit one ticket), stays cleanly in cash (`0.0`) rather than forcing bad trades.
/// - Otherwise consolidates sub-minimum dust tails into the highest-conviction leaders (with
///   sticky hold-hysteresis for already-held viable coins) using proportional water-filling
///   strictly bounded by `max_coin_pct` per coin and `min(B, max_invested)` total.
pub fn project_capital_aware_weights(
    raw_target: &[f64],
    cur_weights: &[f64],
    elig: &[bool],
    total_equity_usd: f64,
    min_order_usd: f64,
    max_coin_pct: f64,
    max_invested: f64,
) -> Vec<f64> {
    let n = raw_target.len();
    let max_c = max_coin_pct.clamp(0.0, 1.0);
    let max_inv = max_invested.clamp(0.0, 1.0);
    let mut tgt = vec![0.0; n];
    for i in 0..n {
        if elig.get(i).copied().unwrap_or(false) && raw_target[i].is_finite() {
            tgt[i] = raw_target[i].clamp(0.0, max_c);
        }
    }

    let (w_min_slot, min_ticket_frac) = if total_equity_usd.is_finite()
        && total_equity_usd > 0.0
        && min_order_usd.is_finite()
        && min_order_usd > 0.0
    {
        let ticket_f = (min_order_usd / total_equity_usd).clamp(0.0, 1.0);
        (ticket_f.max(MIN_MEANINGFUL_SLOT_WEIGHT).min(1.0), ticket_f)
    } else {
        (MIN_MEANINGFUL_SLOT_WEIGHT, 0.0)
    };

    let total_budget = tgt.iter().sum::<f64>().min(max_inv);
    if min_ticket_frac > 0.0 && (total_budget + 1e-12 < min_ticket_frac || max_c + 1e-12 < min_ticket_frac) {
        return vec![0.0; n];
    }
    let pos_idx: Vec<usize> = (0..n).filter(|&i| tgt[i] > 1e-9).collect();
    if pos_idx.is_empty() {
        return vec![0.0; n];
    }

    // Zero-distortion fast path: if every positive coin already clears `w_min_slot`, keep exact weights.
    if pos_idx.iter().all(|&i| tgt[i] + 1e-12 >= w_min_slot) {
        let s: f64 = tgt.iter().sum();
        if s > max_inv && s > 1e-12 {
            let sc = max_inv / s;
            for w in &mut tgt {
                *w *= sc;
            }
        }
        return tgt;
    }

    // Rank active candidates with sticky hold-hysteresis for already-held viable coins.
    let mut scored: Vec<(f64, usize)> = pos_idx
        .into_iter()
        .map(|i| {
            let cur_w = cur_weights.get(i).copied().unwrap_or(0.0);
            let hold_bonus = if cur_w >= w_min_slot { 0.50 * w_min_slot } else { 0.0 };
            (tgt[i] + hold_bonus, i)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut active: Vec<usize> = scored.into_iter().map(|(_, i)| i).collect();

    if min_ticket_frac > 1e-12 {
        let k_aff = ((total_budget / min_ticket_frac).floor() as usize).max(1);
        if active.len() > k_aff {
            active.truncate(k_aff);
        }
    }

    while !active.is_empty() {
        let k = active.len();
        let mut alloc = vec![0.0; k];
        let base_mass: Vec<f64> = active.iter().map(|&i| tgt[i]).collect();
        let mut rem = total_budget.min((k as f64) * max_c);
        let mut uncapped = vec![true; k];

        for _ in 0..=k {
            if rem <= 1e-12 {
                break;
            }
            let msum: f64 = (0..k)
                .filter(|&j| uncapped[j])
                .map(|j| base_mass[j])
                .sum();
            if msum <= 1e-12 {
                break;
            }
            let mut overflow = 0.0;
            let mut changed = false;
            for j in 0..k {
                if !uncapped[j] {
                    continue;
                }
                let add = rem * (base_mass[j] / msum);
                if alloc[j] + add > max_c + 1e-12 {
                    overflow += (alloc[j] + add) - max_c;
                    alloc[j] = max_c;
                    uncapped[j] = false;
                    changed = true;
                } else {
                    alloc[j] += add;
                }
            }
            rem = overflow;
            if !changed {
                break;
            }
        }

        let mut min_j = 0usize;
        for j in 1..k {
            if alloc[j] < alloc[min_j] {
                min_j = j;
            }
        }
        if alloc[min_j] + 1e-12 >= w_min_slot {
            let mut out = vec![0.0; n];
            for (j, &idx) in active.iter().enumerate() {
                out[idx] = alloc[j].clamp(0.0, max_c);
            }
            return out;
        }
        if k == 1 {
            if min_ticket_frac > 0.0 && alloc[0] + 1e-12 >= min_ticket_frac {
                let mut out = vec![0.0; n];
                out[active[0]] = alloc[0].clamp(0.0, max_c);
                return out;
            }
            return vec![0.0; n];
        }
        active.remove(min_j);
    }

    vec![0.0; n]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymbolAllocationInput {
    pub symbol: String,
    pub shariah_green: bool,
    /// `true` iff user allows SBTA to manage this symbol (`sbta_managed_qty` / whitelist check).
    pub managed_allowed: bool,
    /// Realized volatility (`24h` Parkinson/GK hourly sigma, positive).
    pub realized_vol_24h: f64,
    /// Smooth 30-day realized Parkinson hourly volatility (`0.0` falls back to `realized_vol_24h`).
    #[serde(default)]
    pub realized_vol_30d: f64,
    /// Causal Abdi-Ranaldo spread estimate (decimal fraction, e.g. `0.0005` = 5 bps).
    pub spread_est: f64,
    /// Current portfolio weight (`0..1`).
    pub current_weight: f64,
    /// Bars the current position has been held (`0` if flat).
    pub bars_held: usize,
    /// Bars elapsed since last exit (`usize::MAX` if never exited).
    pub bars_since_exit: usize,
    /// Trailing `1h` return z-score (used by `AdverseEntrySpike` guard).
    pub ret_1h_z: f64,
    /// Cross-sectional 24h relative strength rank (`-1..1`).
    pub xs_rs_rank_24h: f64,
    /// Multi-horizon cross-sectional relative strength blend (`24h/7d/30d`, `-1..1`).
    #[serde(default)]
    pub xs_rs_blend: f64,
    /// Multi-horizon absolute trend + learned continuation score (`> trend_floor` to hold, else CASH).
    #[serde(default)]
    pub trend_score: f64,
    /// Expected `q50` return over the decision horizon (decimal fraction).
    pub q50_expected_ret: f64,
    /// Model predicted relative strength score.
    pub model_rs_rank: f64,
    /// Symbol-level 24h drawdown hazard probability.
    pub p_dd_24h: f64,
    /// Symbol-level 7d slow-bleed drawdown hazard probability.
    #[serde(default)]
    pub p_dd_7d: f64,
    /// Decimal drawdown from peak close since entry (`>= 0.0`; `0.0` when flat).
    #[serde(default)]
    pub trailing_dd_from_peak: f64,
    /// `true` on scheduled rebalance cadence bars; `false` off-cadence (only emergency exits run).
    #[serde(default = "default_true_flag")]
    pub is_rebalance_bar: bool,
    /// Short-horizon recovery trend score (`7d` TSMOM + `24h` vol-normalized move) for Tactical Rebound expert.
    #[serde(default)]
    pub short_trend_score: f64,
    /// Realized unrealized return from entry close (`(close / entry) - 1.0`; `0.0` when flat).
    #[serde(default)]
    pub unrealized_ret: f64,
    /// Multi-step causal eligibility score per symbol (`< -0.025` tightens entry hurdle after whipsaws).
    #[serde(default)]
    pub eligibility_score: f64,
    /// `true` if a profit-take trim already executed during the current rally leg.
    #[serde(default)]
    pub profit_trimmed: bool,
}

fn default_true_flag() -> bool {
    true
}

/// Computes `(trend_score, xs_rs_blend, q50_eff, neural_leader_score)` with exact Rust/Python parity.
/// - `trend_score` stays anchored to un-demeaned physical macro TSMOM (`0.15*7d + 0.35*14d + 0.50*30d`
///   with 30d bear cap) so training-window bull/bear prior shifts NEVER leak into the absolute cash gate.
/// - Learned `trend_continuation_prob`, `q50_7d`, and `relative_strength_rank` combine into
///   `neural_leader_score` which is cross-sectionally z-scored across eligible symbols (canceling
///   any intercept shift while preserving 100% of OOS coin-ranking signal!).
pub fn compute_symbol_trend_and_rs(
    fr: &sbta_features::SymbolFeatureRow,
    pred: &ArasCorePrediction,
    use_neural_heads: bool,
) -> (f64, f64, f64, f64) {
    let t7 = fr.raw[sbta_features::F_TSMOM_7D];
    let t14 = fr.raw[sbta_features::F_TSMOM_14D];
    let t30 = fr.raw[sbta_features::F_TSMOM_30D];
    let tsmom_macro = 0.15 * t7 + 0.35 * t14 + 0.50 * t30;
    let tsmom_eff = if t30 < 0.0 {
        tsmom_macro.min(t30)
    } else {
        tsmom_macro
    };
    let xs_rs_blend = 0.15 * fr.raw[sbta_features::F_XS_RANK_24H]
        + 0.35 * fr.raw[sbta_features::F_XS_RANK_7D]
        + 0.50 * fr.raw[sbta_features::F_XS_RANK_30D];
    let q50_eff = pred
        .quantiles
        .q50_24h
        .max(pred.quantiles.q50_72h)
        .max(pred.quantiles.q50_7d);
    if !use_neural_heads {
        return (tsmom_eff, xs_rs_blend, q50_eff, xs_rs_blend);
    }
    let vol_ref = fr.raw[sbta_features::F_PARK_VOL_72H]
        .max(fr.raw[sbta_features::F_PARK_VOL_24H])
        .max(1e-4);
    let sigma_7d = (vol_ref * 168.0_f64.sqrt()).max(0.02);
    let q50_7d_norm = (pred.quantiles.q50_7d / sigma_7d).clamp(-2.0, 2.0);
    let cont_centered = 2.0 * (pred.trend_continuation_prob.clamp(0.0, 1.0) - 0.5);
    // Combined cross-sectional neural leader score (RS rank + continuation + 7d quantile - 7d risk)
    let neural_leader = 0.40 * pred.relative_strength_rank
        + 0.35 * cont_centered
        + 0.15 * q50_7d_norm
        - 0.25 * pred.drawdown_hazard.p_dd_7d;
    (tsmom_eff, xs_rs_blend, q50_eff, neural_leader)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetAllocationDecision {
    pub symbol: String,
    pub raw_target_weight: f64,
    pub executable_weight: f64,
    pub trade_delta: f64,
    pub should_trade: bool,
    pub blocked_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioTargetPlan {
    pub market_exposure: f64,
    pub cash_weight: f64,
    pub decisions: Vec<TargetAllocationDecision>,
}

/// Computes unified target weights with **Non-Renormalized Top-K Dual-Momentum Cash Fallback**:
/// - **Dual-Horizon Risk Governor**: `E = clamp(1.0 - lambda_dd * hazard_eff, 0.0, 1.0)` where
///   `hazard_eff = max(ema(p_dd_24h_mkt), ema(p_dd_7d_mkt))`, capped at `crash_exposure_cap` when
///   `hazard_eff >= drawdown_exit_thresh`.
/// - **Absolute Trend Gate (per coin `i`)**: When `top_k > 0`, coin `i` is eligible ONLY when
///   `trend_score_i > trend_floor`; negative-trend coins get `0.0` weight and their unused slot
///   capacity stays **safely in CASH (USDT)** (never forced into falling coins!).
/// - **Top-K Leader Selection (`top_k`)**: Ranks positive-trend GREEN coins by cross-sectionally
///   normalized `0.5 * model_rs + 0.5 * xs_rs_blend` (+ small hold-hysteresis bonus), allocates
///   inverse-volatility weights ONLY to the top `K` leaders scaled by `(selected / top_k) * E * max_inv`,
///   and leaves all empty slots in CASH!
/// - **Low-Turnover Cadence + Trailing Vol-Stop + Crash Bypass**: Routine rebalances execute on
///   cadence bars (`is_rebalance_bar`), while Shariah filters, hard risk stops, crash de-risks,
///   and vol-scaled trailing stops fire immediately on every hourly bar.
pub fn compute_target_weights(
    universe: &[SymbolAllocationInput],
    p_dd_market_eff: f64,
    constraints: &HardRiskConstraints,
    algo_raw: &AllocationAlgorithm,
) -> PortfolioTargetPlan {
    let algo = algo_raw.clamped();
    let reserve_floor = constraints.user_reserve_floor.clamp(0.0, 0.99);
    let max_invested = (1.0 - reserve_floor).max(0.0);
    let max_coin = constraints.max_coin_pct.clamp(0.0, 1.0);
    let p_dd_mkt = if p_dd_market_eff.is_finite() {
        p_dd_market_eff.clamp(0.0, 1.0)
    } else {
        0.5
    };

    // Hard stop filters: never vote, strictly clamp risk to zero.
    // For Top-K v3 mode, apply excess-hazard scaling above calm baseline (0.22) so calm bull
    // markets retain full exposure while elevated crash / slow-bleed hazard ramps smoothly to 0%.
    let hard_stop = constraints.daily_loss_stop_hit || constraints.drawdown_pause_hit;
    let hazard_excess = if algo.top_k > 0 {
        (p_dd_mkt - 0.22).max(0.0)
    } else {
        p_dd_mkt
    };
    let mut exposure = if hard_stop {
        0.0
    } else {
        (1.0 - algo.lambda_dd * hazard_excess).clamp(0.0, 1.0)
    };
    if !hard_stop && p_dd_mkt >= algo.drawdown_exit_thresh {
        exposure = exposure.min(algo.crash_exposure_cap);
    }

    let n = universe.len();
    let eligible: Vec<bool> = universe
        .iter()
        .map(|u| {
            u.shariah_green
                && u.managed_allowed
                && u.realized_vol_24h.is_finite()
                && u.realized_vol_24h > 1e-9
        })
        .collect();
    let eff_vol = |i: usize| -> f64 {
        let v30 = universe[i].realized_vol_30d;
        if v30.is_finite() && v30 > 1e-9 {
            v30.max(1e-4)
        } else {
            universe[i].realized_vol_24h.max(1e-4)
        }
    };

    let mut raw_w = vec![0.0; n];

    if algo.top_k > 0 && !hard_stop && exposure > 1e-9 {
        let elig_indices: Vec<usize> = (0..n).filter(|&i| eligible[i]).collect();
        if !elig_indices.is_empty() {
            // 1. Inverse-volatility risk mass across ALL eligible GREEN coins (zero symbol hardcoding!).
            let mut base_all = vec![0.0; n];
            let mut iv_all_sum = 0.0;
            for &i in &elig_indices {
                let iv = (1.0 / eff_vol(i)).powf(algo.vol_scale_power);
                base_all[i] = iv;
                iv_all_sum += iv;
            }
            if iv_all_sum > 1e-12 {
                for &i in &elig_indices {
                    base_all[i] /= iv_all_sum;
                }
            }

            // Cross-sectionally normalize model RS rank, multi-horizon XS RS, and low-vol stability rank.
            let norm_xs = |vals: &[f64]| -> Vec<f64> {
                let mut out = vec![0.0; n];
                if elig_indices.len() <= 1 {
                    for &i in &elig_indices {
                        out[i] = vals[i].clamp(-2.0, 2.0);
                    }
                    return out;
                }
                let mean =
                    elig_indices.iter().map(|&i| vals[i]).sum::<f64>() / elig_indices.len() as f64;
                let var = elig_indices
                    .iter()
                    .map(|&i| (vals[i] - mean) * (vals[i] - mean))
                    .sum::<f64>()
                    / elig_indices.len() as f64;
                let sd = var.sqrt();
                if sd > 1e-6 {
                    for &i in &elig_indices {
                        out[i] = ((vals[i] - mean) / sd).clamp(-2.0, 2.0);
                    }
                }
                out
            };
            let model_rs_vec: Vec<f64> = universe.iter().map(|u| u.model_rs_rank).collect();
            let xs_rs_vec: Vec<f64> = universe.iter().map(|u| u.xs_rs_blend).collect();
            let z_model = norm_xs(&model_rs_vec);
            let z_xs = norm_xs(&xs_rs_vec);

            // Low-volatility quality rank in [-1, 1] (+1 = lowest 30d vol, -1 = highest 30d vol).
            let mut lv_score = vec![0.0; n];
            if elig_indices.len() > 1 {
                for &i in &elig_indices {
                    let higher_vol = elig_indices
                        .iter()
                        .filter(|&&j| eff_vol(j) > eff_vol(i) || (eff_vol(j) == eff_vol(i) && j > i))
                        .count();
                    lv_score[i] =
                        2.0 * higher_vol as f64 / (elig_indices.len() - 1) as f64 - 1.0;
                }
            }

            // 2. Absolute Trend Gate: sum positive-trend risk mass (`pos_risk_mass in [0, 1]`).
            // Failed/downtrending coins receive 0.0 weight and their risk mass stays in CASH!
            // Tactical Rebound stance (`trend_floor <= -0.34`) unlocks verified 7d/24h rebounds
            // with positive expected return & low 24h hazard, never buying falling knives.
            let is_tactical_rebound = algo.trend_floor <= -0.34;
            let mut passing: Vec<(usize, f64, bool)> = Vec::new();
            let mut pos_risk_mass = 0.0;
            for &i in &elig_indices {
                let u = &universe[i];
                let is_held = u.current_weight > 1e-6;
                let whipsaw_penalty = if u.eligibility_score < -0.025 && !is_held {
                    0.20
                } else {
                    0.0
                };
                let eff_floor = if is_held {
                    algo.trend_floor - 0.20
                } else {
                    algo.trend_floor + whipsaw_penalty
                };
                let passes_trend = if is_tactical_rebound {
                    let rebound_floor = if is_held { 0.05 } else { 0.30 + whipsaw_penalty };
                    let macro_ok = u.trend_score > (if is_held { -0.15 } else { 0.05 + whipsaw_penalty });
                    let rebound_ok = u.short_trend_score > rebound_floor
                        && u.q50_expected_ret > (if is_held { -0.002 } else { 0.0025 })
                        && u.p_dd_24h < 0.22;
                    macro_ok || rebound_ok
                } else {
                    u.trend_score > eff_floor
                };
                if passes_trend && u.xs_rs_rank_24h >= algo.min_rs_rank_cutoff {
                    pos_risk_mass += base_all[i];
                    // Betting-Against-Beta low-vol quality + multi-horizon XS RS + learned RankHead
                    let leader_score = if is_tactical_rebound {
                        0.30 * lv_score[i]
                            + 0.30 * z_xs[i]
                            + 0.25 * z_model[i]
                            + 0.15 * u.short_trend_score.clamp(-2.0, 2.0)
                    } else {
                        0.50 * lv_score[i] + 0.30 * z_xs[i] + 0.20 * z_model[i]
                    };
                    passing.push((i, leader_score, is_held));
                }
            }
            passing.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| universe[a.0].symbol.cmp(&universe[b.0].symbol))
            });

            // 3. Institutional rank-buffer Top-K selection (keep held within top K+3, fill to K).
            let keep_cutoff = (algo.top_k + 3).min(passing.len());
            let mut selected: Vec<(usize, f64)> = Vec::with_capacity(algo.top_k);
            for &(idx, score, is_held) in passing.iter().take(keep_cutoff) {
                if is_held && selected.len() < algo.top_k {
                    selected.push((idx, score));
                }
            }
            for &(idx, score, is_held) in &passing {
                if selected.len() >= algo.top_k {
                    break;
                }
                if !is_held && !selected.iter().any(|&(s_idx, _)| s_idx == idx) {
                    selected.push((idx, score));
                }
            }
            let selected_k = selected.len();
            if selected_k > 0 && pos_risk_mass > 1e-6 {
                let mut sel_iv = vec![0.0; selected_k];
                let mut iv_sum = 0.0;
                for (pos, &(idx, _)) in selected.iter().enumerate() {
                    let iv = (1.0 / eff_vol(idx)).powf(algo.vol_scale_power);
                    sel_iv[pos] = iv;
                    iv_sum += iv;
                }
                if iv_sum > 1e-12 {
                    let mean_l =
                        selected.iter().map(|&(_, s)| s).sum::<f64>() / selected_k as f64;
                    let sd_l = if selected_k > 1 {
                        let v = selected
                            .iter()
                            .map(|&(_, s)| (s - mean_l) * (s - mean_l))
                            .sum::<f64>()
                            / selected_k as f64;
                        v.sqrt().max(1e-4)
                    } else {
                        1.0
                    };
                    let mut tilted = vec![0.0; selected_k];
                    let mut tilt_sum = 0.0;
                    for (pos, &(_, score)) in selected.iter().enumerate() {
                        let z_l = ((score - mean_l) / sd_l).clamp(-1.0, 1.0);
                        let w = (sel_iv[pos] / iv_sum) * (1.0 + algo.tau_tilt * z_l);
                        tilted[pos] = w.max(0.0);
                        tilt_sum += tilted[pos];
                    }
                    if tilt_sum > 1e-12 {
                        // NON-RENORMALIZED RISK-MASS CASH FALLBACK:
                        // Total budget is bounded strictly by positive-trend risk mass * E * max_inv!
                        let target_budget =
                            (pos_risk_mass.min(1.0) * exposure * max_invested).min(max_invested);
                        for (pos, &(idx, _)) in selected.iter().enumerate() {
                            raw_w[idx] = ((tilted[pos] / tilt_sum) * target_budget).min(max_coin);
                        }
                    }
                }
            }
        }
    } else if !hard_stop {
        // Legacy v1/v2 compatibility mode (`top_k == 0`): inverse-vol over all eligible GREEN pairs.
        let mut base = vec![0.0; n];
        let mut inv_vol_sum = 0.0;
        for i in 0..n {
            if eligible[i] {
                let iv = (1.0 / universe[i].realized_vol_24h.max(1e-6)).powf(algo.vol_scale_power);
                base[i] = iv;
                inv_vol_sum += iv;
            }
        }
        if inv_vol_sum > 0.0 {
            for w in &mut base {
                *w /= inv_vol_sum;
            }
            cap_and_redistribute(&mut base, &eligible, max_coin);
        }

        let ranks: Vec<f64> = universe
            .iter()
            .map(|u| 0.5 * u.model_rs_rank + 0.5 * u.xs_rs_rank_24h)
            .collect();
        let elig_ranks: Vec<f64> = (0..n).filter(|&i| eligible[i]).map(|i| ranks[i]).collect();
        let mean_r = if elig_ranks.is_empty() {
            0.0
        } else {
            elig_ranks.iter().sum::<f64>() / elig_ranks.len() as f64
        };
        let sigma_r = if elig_ranks.len() > 1 {
            let var = elig_ranks
                .iter()
                .map(|r| (r - mean_r) * (r - mean_r))
                .sum::<f64>()
                / elig_ranks.len() as f64;
            var.sqrt().max(1e-4)
        } else {
            1.0
        };

        for i in 0..n {
            if !eligible[i] {
                raw_w[i] = 0.0;
                continue;
            }
            let z_rank = ((ranks[i] - mean_r) / sigma_r).clamp(-1.0, 1.0);
            let tilt = 1.0 + algo.tau_tilt * z_rank;
            let mut w = base[i] * exposure * tilt;
            if universe[i].xs_rs_rank_24h < algo.min_rs_rank_cutoff {
                w = 0.0;
            }
            if algo.trend_floor > -1.99 && universe[i].trend_score <= algo.trend_floor {
                w = 0.0;
            }
            raw_w[i] = w.max(0.0);
        }

        for w in &mut raw_w {
            if *w > max_coin {
                *w = max_coin;
            }
        }
        let total_raw: f64 = raw_w.iter().sum();
        let desired_total = (exposure * max_invested).min(max_invested);
        if total_raw > max_invested && total_raw > 1e-12 {
            let scale = max_invested / total_raw;
            for w in &mut raw_w {
                *w *= scale;
            }
        } else if total_raw > desired_total && total_raw > 1e-12 {
            let scale = desired_total / total_raw;
            for w in &mut raw_w {
                *w *= scale;
            }
        }
    }

    // 4. Rebalance cadence, hysteresis band, vol-scaled trailing stop, fee/spread gate, and guards.
    let fee_one_way = (constraints.fee_bps_roundtrip * 0.5) / 10_000.0;
    let mut decisions = Vec::with_capacity(n);
    let mut total_exec = 0.0;
    for i in 0..n {
        let u = &universe[i];
        let cur = u.current_weight.clamp(0.0, 1.0);
        let tgt = raw_w[i].clamp(0.0, max_coin);
        let delta = tgt - cur;
        let abs_delta = delta.abs();

        // Hard filter exit: Shariah RED, unmanaged, or daily/drawdown stop -> execute exit immediately.
        if (!u.shariah_green || !u.managed_allowed || hard_stop) && cur > 1e-9 {
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: 0.0,
                executable_weight: 0.0,
                trade_delta: -cur,
                should_trade: true,
                blocked_reason: None,
            });
            continue;
        }

        // Vol-scaled trailing stop & hard loss-cut: fires immediately off-cadence to lock profits / cut tail losses.
        if cur > 1e-9 && algo.trailing_stop_vol_mult > 0.0 {
            let daily_vol = (u.realized_vol_24h * 24.0_f64.sqrt()).max(0.015);
            let hit_trailing = u.trailing_dd_from_peak >= algo.trailing_stop_vol_mult * daily_vol;
            let hit_loss_cut = u.unrealized_ret <= -(algo.trailing_stop_vol_mult * 1.15 * daily_vol);
            if hit_trailing || hit_loss_cut {
                decisions.push(TargetAllocationDecision {
                    symbol: u.symbol.clone(),
                    raw_target_weight: 0.0,
                    executable_weight: 0.0,
                    trade_delta: -cur,
                    should_trade: true,
                    blocked_reason: None,
                });
                continue;
            }
            // Active off-cadence parabolic profit-take trim: ONLY lock 35% when a strong winner
            // reaches true overextension (>= 4.5x daily vol, >= +12%) AND momentum stalls / hazard rises.
            let strong_winner = cur > 0.04
                && !u.profit_trimmed
                && u.unrealized_ret >= (4.5 * daily_vol).max(0.12);
            let stall_or_risk = u.ret_1h_z < -0.80
                || u.q50_expected_ret < -0.005
                || u.p_dd_24h >= 0.35;
            if strong_winner && stall_or_risk {
                let trim_tgt = (cur * 0.65).max(0.0);
                let trim_delta = trim_tgt - cur;
                if trim_delta.abs() > 0.015 {
                    total_exec += trim_tgt;
                    decisions.push(TargetAllocationDecision {
                        symbol: u.symbol.clone(),
                        raw_target_weight: trim_tgt,
                        executable_weight: trim_tgt,
                        trade_delta: trim_delta,
                        should_trade: true,
                        blocked_reason: None,
                    });
                    continue;
                }
            }
        }

        let is_buy = delta > 0.0;
        // Only smoothed market hazard (or extreme >0.85 symbol crash spike) triggers off-cadence
        // emergency de-risk, preventing noisy hourly symbol probabilities from churning fees!
        let is_crash_derisk = !is_buy
            && (p_dd_mkt >= algo.drawdown_exit_thresh
                || u.p_dd_24h >= algo.drawdown_exit_thresh.max(0.80));
        let is_full_exit = !is_buy && tgt <= 1e-9 && cur > 0.01;

        // Off-cadence bar: skip routine rebalances to eliminate hourly fee churn, while keeping
        // 24h/7d crash emergency de-risks immediately reactive!
        if !u.is_rebalance_bar && !is_crash_derisk {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("off_rebalance_cadence".into()),
            });
            continue;
        }

        if abs_delta <= algo.rebalance_band && !is_full_exit {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("inside_rebalance_band".into()),
            });
            continue;
        }

        let spread = u.spread_est.max(0.0);
        let spread_bps = spread * 10_000.0;
        let cost_frac = fee_one_way + 0.5 * spread;

        // Evolved guards
        if is_buy && u.ret_1h_z > algo.entry_spike_z_cap {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("adverse_entry_spike_guard".into()),
            });
            continue;
        }
        if is_buy && spread_bps > algo.spread_cap_bps {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("liquidity_spread_cap".into()),
            });
            continue;
        }
        let extra_whipsaw_cd = if u.eligibility_score < -0.025 { 12 } else { 0 };
        if is_buy && cur <= 1e-9 && u.bars_since_exit < algo.whipsaw_reentry_cooldown + extra_whipsaw_cd {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("whipsaw_reentry_cooldown".into()),
            });
            continue;
        }
        if !is_buy && !is_crash_derisk && cur > 1e-9 && u.bars_held < algo.min_hold_bars {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("min_hold_stability_guard".into()),
            });
            continue;
        }

        // Fee/spread edge gate: `q50_gain > fees + spread_est` (scaled by `min_edge_mult`)
        // Risk-reducing crash exits bypass the buy-side edge gate.
        let required_edge = algo.min_edge_mult * (2.0 * cost_frac);
        if is_buy && algo.min_edge_mult > 0.0 && u.q50_expected_ret <= required_edge {
            total_exec += cur;
            decisions.push(TargetAllocationDecision {
                symbol: u.symbol.clone(),
                raw_target_weight: tgt,
                executable_weight: cur,
                trade_delta: 0.0,
                should_trade: false,
                blocked_reason: Some("insufficient_q50_edge_over_cost".into()),
            });
            continue;
        }

        total_exec += tgt;
        decisions.push(TargetAllocationDecision {
            symbol: u.symbol.clone(),
            raw_target_weight: tgt,
            executable_weight: tgt,
            trade_delta: delta,
            should_trade: true,
            blocked_reason: None,
        });
    }

    // Final safety cap so buys can never breach `user_reserve_floor` when another symbol stayed put.
    if total_exec > max_invested + 1e-12 && total_exec > 0.0 {
        let excess = total_exec - max_invested;
        let buy_sum: f64 = decisions
            .iter()
            .filter(|d| d.should_trade && d.trade_delta > 0.0)
            .map(|d| d.trade_delta)
            .sum();
        if buy_sum > 1e-12 {
            let cut_ratio = (excess / buy_sum).clamp(0.0, 1.0);
            total_exec = 0.0;
            for d in &mut decisions {
                if d.should_trade && d.trade_delta > 0.0 {
                    let cut = d.trade_delta * cut_ratio;
                    d.executable_weight = (d.executable_weight - cut).max(0.0);
                    d.trade_delta -= cut;
                    if d.trade_delta.abs() <= 1e-9 {
                        d.should_trade = false;
                        d.trade_delta = 0.0;
                    }
                }
                total_exec += d.executable_weight;
            }
        }
    }

    PortfolioTargetPlan {
        market_exposure: exposure,
        cash_weight: (1.0 - total_exec).clamp(0.0, 1.0),
        decisions,
    }
}

fn cap_and_redistribute(weights: &mut [f64], eligible: &[bool], cap: f64) {
    if cap <= 0.0 {
        for w in weights.iter_mut() {
            *w = 0.0;
        }
        return;
    }
    let n = weights.len();
    let mut locked = vec![false; n];
    for _ in 0..n {
        let mut excess = 0.0;
        let mut free_sum = 0.0;
        for i in 0..n {
            if !eligible[i] {
                weights[i] = 0.0;
                locked[i] = true;
                continue;
            }
            if !locked[i] && weights[i] > cap {
                excess += weights[i] - cap;
                weights[i] = cap;
                locked[i] = true;
            } else if !locked[i] {
                free_sum += weights[i];
            }
        }
        if excess <= 1e-12 || free_sum <= 1e-12 {
            break;
        }
        for i in 0..n {
            if !locked[i] {
                weights[i] += excess * (weights[i] / free_sum);
            }
        }
    }
}

// ============================================================================
// 4. Causal Loss-Attribution & Counterfactual Algorithm-Formation Engine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LossCause {
    AdverseEntrySpike,
    RegimeBetaCrash,
    PrematureWhipsawStop,
    FeeSpreadChurn,
    WeakRelativeStrength,
    LiquiditySlippage,
}

impl LossCause {
    pub const ALL: [LossCause; 6] = [
        LossCause::AdverseEntrySpike,
        LossCause::RegimeBetaCrash,
        LossCause::PrematureWhipsawStop,
        LossCause::FeeSpreadChurn,
        LossCause::WeakRelativeStrength,
        LossCause::LiquiditySlippage,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AdverseEntrySpike => "adverse_entry_spike",
            Self::RegimeBetaCrash => "regime_beta_crash",
            Self::PrematureWhipsawStop => "premature_whipsaw_stop",
            Self::FeeSpreadChurn => "fee_spread_churn",
            Self::WeakRelativeStrength => "weak_relative_strength",
            Self::LiquiditySlippage => "liquidity_slippage",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MutatedBlock {
    DrawdownGovernor,
    RebalanceGate,
    EntrySpikeGuard,
    HoldStabilityGuard,
    RelativeStrengthTilt,
    LiquiditySpreadFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetTier {
    Major,
    MidCap,
    Alt,
}

impl AssetTier {
    pub fn from_symbol(sym: &str) -> Self {
        if sym.starts_with("BTC") || sym.starts_with("ETH") {
            Self::Major
        } else if sym.starts_with("SOL") || sym.starts_with("BNB") || sym.starts_with("LINK") {
            Self::MidCap
        } else {
            Self::Alt
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Major => "major",
            Self::MidCap => "midcap",
            Self::Alt => "alt",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VolBand {
    Low,
    Medium,
    High,
}

impl VolBand {
    pub fn from_hourly_vol(v: f64) -> Self {
        if v < 0.006 {
            Self::Low
        } else if v < 0.015 {
            Self::Medium
        } else {
            Self::High
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "low_vol",
            Self::Medium => "med_vol",
            Self::High => "high_vol",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HoldDurationBand {
    Short,  // <= 6h
    Medium, // 7h..=36h
    Long,   // > 36h
}

impl HoldDurationBand {
    pub fn from_bars(bars: usize) -> Self {
        if bars <= 6 {
            Self::Short
        } else if bars <= 36 {
            Self::Medium
        } else {
            Self::Long
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Short => "short_hold",
            Self::Medium => "med_hold",
            Self::Long => "long_hold",
        }
    }
}

/// One completed trade / rebalance episode recorded for causal loss attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeRecord {
    pub symbol: String,
    pub symbol_idx: usize,
    pub entry_bar: usize,
    pub exit_bar: usize,
    pub avg_weight: f64,
    /// Portfolio-level contribution (in bps of total equity) before fees/spread.
    pub gross_pnl_bps: f64,
    /// Total fee cost paid on entry/exit (bps of total equity).
    pub fee_bps: f64,
    /// Total spread slippage paid on entry/exit (bps of total equity).
    pub spread_bps: f64,
    /// `gross_pnl_bps - fee_bps - spread_bps`.
    pub net_pnl_bps: f64,
    pub entry_ret_1h_z: f64,
    pub market_p_dd_at_entry: f64,
    pub max_market_p_dd_in_hold: f64,
    pub entry_rs_rank: f64,
    pub entry_spread_bps: f64,
    pub entry_vol_24h: f64,
    pub regime: MarketRegime,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CauseAttribution {
    pub cause: LossCause,
    pub affected_trades: usize,
    pub attributed_loss_bps: f64,
    pub mean_attributed_loss_bps: f64,
    pub ci95_low_bps: f64,
    pub ci95_high_bps: f64,
    pub p_raw: f64,
    pub p_holm: f64,
    pub significant: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceWeakness {
    pub slice_key: String,
    pub dominant_cause: LossCause,
    pub n_trades: usize,
    pub mean_net_pnl_bps: f64,
    pub total_net_pnl_bps: f64,
    pub ci95_low_bps: f64,
    pub ci95_high_bps: f64,
    pub p_raw: f64,
    pub p_holm: f64,
    pub significant: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeaknessMap {
    pub total_trades: usize,
    pub losing_trades: usize,
    pub total_net_pnl_bps: f64,
    pub cause_attributions: Vec<CauseAttribution>,
    pub slice_weaknesses: Vec<SliceWeakness>,
}

/// Ledger of already-falsified algorithm signatures so the engine never retries dead mutations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FalsifiedLedger {
    pub rejected_signatures: HashSet<String>,
    pub rejection_reasons: HashMap<String, String>,
}

impl FalsifiedLedger {
    pub fn record_failure(&mut self, sig: &str, reason: &str) {
        self.rejected_signatures.insert(sig.to_string());
        self.rejection_reasons
            .insert(sig.to_string(), reason.to_string());
    }

    pub fn contains(&self, sig: &str) -> bool {
        self.rejected_signatures.contains(sig)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlgorithmCandidate {
    pub id: String,
    pub signature_hash: String,
    pub parent_generation: u32,
    pub target_cause: LossCause,
    pub mutated_block: MutatedBlock,
    pub candidate_algo: AllocationAlgorithm,
    pub parent_algo: AllocationAlgorithm,
    pub rationale: String,
}

impl AlgorithmCandidate {
    /// Constructs a **true flagless ablation**: reverts ONLY `self.mutated_block` back to the
    /// parent algorithm while preserving all other fields identically (never a random-init model).
    pub fn ablate_mutated_block(&self) -> AllocationAlgorithm {
        let mut ablated = self.candidate_algo;
        let p = self.parent_algo;
        match self.mutated_block {
            MutatedBlock::DrawdownGovernor => {
                ablated.lambda_dd = p.lambda_dd;
                ablated.drawdown_exit_thresh = p.drawdown_exit_thresh;
                ablated.crash_exposure_cap = p.crash_exposure_cap;
                ablated.dd_ema_alpha_up = p.dd_ema_alpha_up;
                ablated.trend_floor = p.trend_floor;
            }
            MutatedBlock::RebalanceGate => {
                ablated.rebalance_band = p.rebalance_band;
                ablated.min_edge_mult = p.min_edge_mult;
                ablated.rebalance_cadence_h = p.rebalance_cadence_h;
                ablated.dd_ema_alpha_up = p.dd_ema_alpha_up;
                ablated.dd_ema_alpha_down = p.dd_ema_alpha_down;
                ablated.dd_deadband = p.dd_deadband;
            }
            MutatedBlock::EntrySpikeGuard => {
                ablated.entry_spike_z_cap = p.entry_spike_z_cap;
            }
            MutatedBlock::HoldStabilityGuard => {
                ablated.min_hold_bars = p.min_hold_bars;
                ablated.whipsaw_reentry_cooldown = p.whipsaw_reentry_cooldown;
                ablated.trailing_stop_vol_mult = p.trailing_stop_vol_mult;
                ablated.dd_ema_alpha_down = p.dd_ema_alpha_down;
                ablated.dd_deadband = p.dd_deadband;
            }
            MutatedBlock::RelativeStrengthTilt => {
                ablated.tau_tilt = p.tau_tilt;
                ablated.min_rs_rank_cutoff = p.min_rs_rank_cutoff;
                ablated.top_k = p.top_k;
            }
            MutatedBlock::LiquiditySpreadFilter => {
                ablated.spread_cap_bps = p.spread_cap_bps;
            }
        }
        ablated.clamped()
    }
}

/// One bar of a full-information simulation panel (all symbols, causal features, and model forecasts).
#[derive(Debug, Clone)]
pub struct SimBarSlice {
    pub time_ms: i64,
    pub closes: Vec<f64>,
    pub realized_vol_24h: Vec<f64>,
    pub realized_vol_30d: Vec<f64>,
    pub spread_est: Vec<f64>,
    pub ret_1h_z: Vec<f64>,
    pub xs_rs_rank_24h: Vec<f64>,
    pub xs_rs_blend: Vec<f64>,
    pub trend_score: Vec<f64>,
    pub q50_expected_ret: Vec<f64>,
    pub model_rs_rank: Vec<f64>,
    pub p_dd_24h: Vec<f64>,
    pub p_dd_7d: Vec<f64>,
    pub p_dd_market_24h: f64,
    pub p_dd_market_7d: f64,
    pub regime: MarketRegime,
    pub shariah_green: Vec<bool>,
}

/// Result of full-information bar-by-bar portfolio evaluation for one algorithm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualEvalResult {
    pub algorithm_sig: String,
    pub total_return: f64,
    pub max_drawdown: f64,
    pub annualized_sharpe: f64,
    pub total_turnover: f64,
    pub total_cost_bps: f64,
    pub avg_exposure: f64,
    pub bar_returns: Vec<f64>,
    pub bar_exposures: Vec<f64>,
    pub daily_returns: Vec<f64>,
    pub trades: Vec<TradeRecord>,
}

/// Detailed 4-control falsification verdict for one `AlgorithmCandidate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FalsificationReport {
    pub candidate_id: String,
    pub signature_hash: String,
    pub target_cause: LossCause,
    pub n_folds: usize,
    pub n_oos_days: usize,
    pub oos_cand_total_return: f64,
    pub oos_inc_total_return: f64,
    pub oos_cand_max_dd: f64,
    pub oos_inc_max_dd: f64,
    pub mean_daily_edge_bps: f64,
    pub p_raw_incumbent: f64,
    pub p_raw_ablation: f64,
    pub p_raw_circular_shift: f64,
    pub p_raw_yoked_sizing: f64,
    pub p_holm_incumbent: f64,
    pub p_holm_ablation: f64,
    pub p_holm_circular_shift: f64,
    pub p_holm_yoked_sizing: f64,
    pub passed: bool,
    pub reject_reason: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct PurgedWalkForwardConfig {
    pub n_folds: usize,
    pub embargo_bars: usize,
    pub min_oos_bars_per_fold: usize,
    pub alpha: f64,
}

impl Default for PurgedWalkForwardConfig {
    fn default() -> Self {
        Self {
            n_folds: 4,
            embargo_bars: MIN_EMBARGO_BARS,
            min_oos_bars_per_fold: 168,
            alpha: 0.05,
        }
    }
}

/// Causal Loss-Attribution & Counterfactual Algorithm-Formation Engine.
#[derive(Debug, Clone, Default)]
pub struct LossCausationEngine {
    pub falsified_ledger: FalsifiedLedger,
}

impl LossCausationEngine {
    pub fn new() -> Self {
        Self {
            falsified_ledger: FalsifiedLedger::default(),
        }
    }

    /// Decomposes every losing trade and negative-EV slice (`regime x tier x vol_band x hold_duration`)
    /// into exact measurable physical causes with deterministic bootstrap 95% CIs and
    /// Holm-Bonferroni corrected p-values.
    pub fn diagnose_loss_causes(
        &self,
        trade_history: &[TradeRecord],
        bar_paths: &[Vec<f64>],
        regime_slices: &[MarketRegime],
    ) -> WeaknessMap {
        let total_trades = trade_history.len();
        let losing_trades = trade_history.iter().filter(|t| t.net_pnl_bps < 0.0).count();
        let total_net_pnl_bps: f64 = trade_history.iter().map(|t| t.net_pnl_bps).sum();

        // Per-trade attributed loss vector for each of the 6 physical causes.
        // Positive value = loss burden attributed to this cause on that trade (0.0 for winning trades).
        let mut cause_per_trade: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; total_trades]);
        let mut cause_affected = [0usize; 6];

        // Slice grouping: key -> (net_pnl_bps samples, per-cause total attributed loss)
        let mut slices: HashMap<String, (Vec<f64>, [f64; 6])> = HashMap::new();

        for (idx, tr) in trade_history.iter().enumerate() {
            let regime = regime_slices.get(tr.entry_bar).copied().unwrap_or(tr.regime);
            let tier = AssetTier::from_symbol(&tr.symbol);
            let vband = VolBand::from_hourly_vol(tr.entry_vol_24h);
            let hband = HoldDurationBand::from_bars(tr.exit_bar.saturating_sub(tr.entry_bar));
            let slice_key = format!(
                "{}|{}|{}|{}",
                regime.label(),
                tier.label(),
                vband.label(),
                hband.label()
            );

            let mut scores = [0.0f64; 6];
            if tr.net_pnl_bps < 0.0 {
                let loss_mag = -tr.net_pnl_bps;
                let total_cost = (tr.fee_bps + tr.spread_bps).max(0.0);

                // 1. AdverseEntrySpike: entered after an extreme 1h positive spike that reversed.
                if tr.entry_ret_1h_z > 1.8 {
                    scores[0] = (tr.entry_ret_1h_z - 1.5).max(0.0);
                }

                // 2. RegimeBetaCrash: held risk during elevated market drawdown hazard / crash regime.
                if tr.max_market_p_dd_in_hold > 0.45
                    || tr.market_p_dd_at_entry > 0.45
                    || regime == MarketRegime::DrawdownCrash
                {
                    let dd_excess = (tr.max_market_p_dd_in_hold.max(tr.market_p_dd_at_entry) - 0.35).max(0.0);
                    scores[1] = 2.5 * dd_excess + if regime == MarketRegime::DrawdownCrash { 0.8 } else { 0.0 };
                }

                // 3. PrematureWhipsawStop: exited and price recovered strongly within 12 bars.
                let post_recovery_bps = compute_post_exit_recovery_bps(tr, bar_paths, 12);
                let hold_bars = tr.exit_bar.saturating_sub(tr.entry_bar);
                if post_recovery_bps > 40.0 && hold_bars <= 18 {
                    scores[2] = (post_recovery_bps / 100.0).min(3.0);
                }

                // 4. FeeSpreadChurn: trading costs (fees + spread) caused a large share of the net loss
                //    (or turned a positive/flat gross trade negative).
                let cost_share = (total_cost / loss_mag.max(1e-6)).clamp(0.0, 2.0);
                if cost_share >= 0.30 || (tr.gross_pnl_bps >= -5.0 && total_cost > 0.0) {
                    scores[3] = 2.0 * cost_share;
                }

                // 5. WeakRelativeStrength: entered bottom-tier RS symbol.
                if tr.entry_rs_rank < -0.25 && tr.gross_pnl_bps < 0.0 {
                    scores[4] = (-tr.entry_rs_rank - 0.20).max(0.0) * 1.8;
                }

                // 6. LiquiditySlippage: spread cost itself was abnormally high (>= 15 bps or >= 45% of costs).
                if tr.entry_spread_bps >= 15.0
                    && tr.spread_bps > 0.40 * total_cost.max(1e-6)
                {
                    scores[5] = (tr.entry_spread_bps / 20.0).min(3.0);
                }

                let score_sum: f64 = scores.iter().sum();
                if score_sum > 1e-12 {
                    for c in 0..6 {
                        if scores[c] > 0.0 {
                            let attributed = loss_mag * (scores[c] / score_sum);
                            cause_per_trade[c][idx] = attributed;
                            cause_affected[c] += 1;
                        }
                    }
                }
            }

            let entry = slices
                .entry(slice_key)
                .or_insert_with(|| (Vec::new(), [0.0; 6]));
            entry.0.push(tr.net_pnl_bps);
            for c in 0..6 {
                entry.1[c] += cause_per_trade[c][idx];
            }
        }

        // Compute statistical significance across causes: test whether attributed loss on affected
        // trades / overall trade stream exceeds zero significantly AND beats random noise via
        // paired sign-flip against trade-level win/loss symmetry (`loss_attributed_i - win_offset_i`).
        // Specifically, for each cause c we test the per-trade signed impact:
        //   `impact_i = cause_loss_i` on losing trades where cause c fired, and `-win_i` on
        //   winning trades where the same condition fired (so random-walk symmetric conditions have
        //   zero mean impact and fail significance!).
        let mut raw_p_causes = Vec::with_capacity(6);
        let mut cause_stats = Vec::with_capacity(6);
        for (c_idx, &cause) in LossCause::ALL.iter().enumerate() {
            let signed_burden = compute_signed_cause_burden(cause, trade_history, bar_paths, regime_slices);
            let total_attr: f64 = cause_per_trade[c_idx].iter().sum();
            let mean_attr = if cause_affected[c_idx] > 0 {
                total_attr / cause_affected[c_idx] as f64
            } else {
                0.0
            };
            let seed = fnv1a_hash(cause.label().as_bytes()) ^ (total_trades as u64);
            let (ci_lo, ci_hi) = bootstrap_mean_ci95(&signed_burden, seed);
            let (mean_signed, p_raw) = if signed_burden.len() >= 6 {
                paired_sign_flip_pvalue(&signed_burden, seed ^ 0xA5A5_5A5A)
            } else {
                (0.0, 1.0)
            };
            let p_eff = if mean_signed > 0.0 && total_attr > 0.0 {
                p_raw
            } else {
                1.0
            };
            raw_p_causes.push(p_eff);
            cause_stats.push((cause, cause_affected[c_idx], total_attr, mean_attr, ci_lo, ci_hi, p_eff));
        }
        let holm_causes = holm_bonferroni(&raw_p_causes);
        let mut cause_attributions: Vec<CauseAttribution> = cause_stats
            .into_iter()
            .zip(holm_causes.into_iter())
            .map(|((cause, affected, total_attr, mean_attr, ci_lo, ci_hi, p_raw), p_holm)| {
                CauseAttribution {
                    cause,
                    affected_trades: affected,
                    attributed_loss_bps: total_attr,
                    mean_attributed_loss_bps: mean_attr,
                    ci95_low_bps: ci_lo,
                    ci95_high_bps: ci_hi,
                    p_raw,
                    p_holm,
                    significant: p_holm < 0.05 && ci_lo > 0.0 && affected >= 6,
                }
            })
            .collect();
        cause_attributions.sort_by(|a, b| {
            b.attributed_loss_bps
                .partial_cmp(&a.attributed_loss_bps)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Slice-level weaknesses across `regime x tier x vol_band x hold_duration`
        let mut slice_keys: Vec<String> = slices.keys().cloned().collect();
        slice_keys.sort();
        let mut slice_raw_p = Vec::new();
        let mut slice_tmp = Vec::new();
        for key in slice_keys {
            if let Some((pnls, c_totals)) = slices.get(&key) {
                if pnls.len() < 5 {
                    continue;
                }
                let neg_pnls: Vec<f64> = pnls.iter().map(|&x| -x).collect();
                let seed = fnv1a_hash(key.as_bytes());
                let (ci_lo, ci_hi) = bootstrap_mean_ci95(pnls, seed);
                let (mean_loss, p_raw) = paired_sign_flip_pvalue(&neg_pnls, seed ^ 0x1234);
                let mut best_c = 0usize;
                for c in 1..6 {
                    if c_totals[c] > c_totals[best_c] {
                        best_c = c;
                    }
                }
                let total_pnl: f64 = pnls.iter().sum();
                slice_raw_p.push(if mean_loss > 0.0 { p_raw } else { 1.0 });
                slice_tmp.push((
                    key,
                    LossCause::ALL[best_c],
                    pnls.len(),
                    -mean_loss,
                    total_pnl,
                    ci_lo,
                    ci_hi,
                    if mean_loss > 0.0 { p_raw } else { 1.0 },
                ));
            }
        }
        let slice_holm = holm_bonferroni(&slice_raw_p);
        let mut slice_weaknesses: Vec<SliceWeakness> = slice_tmp
            .into_iter()
            .zip(slice_holm.into_iter())
            .map(
                |(
                    (slice_key, dominant_cause, n_trades, mean_net_pnl_bps, total_net_pnl_bps, ci_lo, ci_hi, p_raw),
                    p_holm,
                )| SliceWeakness {
                    slice_key,
                    dominant_cause,
                    n_trades,
                    mean_net_pnl_bps,
                    total_net_pnl_bps,
                    ci95_low_bps: ci_lo,
                    ci95_high_bps: ci_hi,
                    p_raw,
                    p_holm,
                    significant: p_holm < 0.05 && mean_net_pnl_bps < 0.0,
                },
            )
            .collect();
        slice_weaknesses.sort_by(|a, b| {
            a.total_net_pnl_bps
                .partial_cmp(&b.total_net_pnl_bps)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        WeaknessMap {
            total_trades,
            losing_trades,
            total_net_pnl_bps,
            cause_attributions,
            slice_weaknesses,
        }
    }

    /// Maps each statistically significant loss cause to targeted, bounded algorithmic rule and
    /// parameter mutations designed to convert that loss mechanism into positive EV.
    /// Automatically skips any candidate signature already recorded in `falsified_ledger`.
    pub fn synthesize_counter_algorithms(
        &self,
        weakness_map: &WeaknessMap,
        incumbent_algo: &AllocationAlgorithm,
        parent_generation: u32,
        falsified_ledger: &FalsifiedLedger,
    ) -> Vec<AlgorithmCandidate> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let inc = incumbent_algo.clamped();
        let inc_sig = inc.signature_hash();

        for attr in &weakness_map.cause_attributions {
            if !attr.significant {
                continue;
            }
            let proposals: Vec<(MutatedBlock, AllocationAlgorithm, String)> = match attr.cause {
                LossCause::RegimeBetaCrash => {
                    let mut a1 = inc;
                    a1.lambda_dd = (inc.lambda_dd + 0.65).min(2.6);
                    a1.drawdown_exit_thresh = (inc.drawdown_exit_thresh - 0.22).max(0.35);
                    a1.crash_exposure_cap = (inc.crash_exposure_cap * 0.25).min(0.05);
                    a1.dd_ema_alpha_up = (inc.dd_ema_alpha_up + 0.15).clamp(0.30, 0.65);
                    let mut a2 = inc;
                    a2.lambda_dd = (inc.lambda_dd + 1.10).min(3.0);
                    a2.drawdown_exit_thresh = (inc.drawdown_exit_thresh - 0.30).max(0.30);
                    a2.crash_exposure_cap = 0.0;
                    a2.dd_ema_alpha_up = (inc.dd_ema_alpha_up + 0.20).clamp(0.35, 0.70);
                    let mut a3 = inc;
                    a3.lambda_dd = (inc.lambda_dd + 0.45).min(2.8);
                    a3.trend_floor = (inc.trend_floor + 0.15).min(0.80);
                    vec![
                        (
                            MutatedBlock::DrawdownGovernor,
                            a1.clamped(),
                            format!(
                                "Counter RegimeBetaCrash ({:.0} bps, p_holm={:.4}): tighten drawdown governor lambda_dd={:.2}, exit_thresh={:.2}, crash_cap={:.2}, ema_up={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a1.lambda_dd, a1.drawdown_exit_thresh, a1.crash_exposure_cap, a1.dd_ema_alpha_up
                            ),
                        ),
                        (
                            MutatedBlock::DrawdownGovernor,
                            a2.clamped(),
                            format!(
                                "Counter RegimeBetaCrash strong ({:.0} bps, p_holm={:.4}): lambda_dd={:.2}, exit_thresh={:.2}, crash_cap=0.00, ema_up={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a2.lambda_dd, a2.drawdown_exit_thresh, a2.dd_ema_alpha_up
                            ),
                        ),
                        (
                            MutatedBlock::DrawdownGovernor,
                            a3.clamped(),
                            format!(
                                "Counter RegimeBetaCrash trend-gate ({:.0} bps, p_holm={:.4}): lambda_dd={:.2}, trend_floor={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a3.lambda_dd, a3.trend_floor
                            ),
                        ),
                    ]
                }
                LossCause::FeeSpreadChurn => {
                    let mut a1 = inc;
                    a1.rebalance_band = (inc.rebalance_band + 0.05).min(0.16);
                    a1.min_edge_mult = (inc.min_edge_mult + 0.75).min(3.0);
                    a1.dd_ema_alpha_down = (inc.dd_ema_alpha_down * 0.65).clamp(0.05, 0.14);
                    a1.dd_deadband = (inc.dd_deadband + 0.04).clamp(0.05, 0.16);
                    let mut a2 = inc;
                    a2.rebalance_band = (inc.rebalance_band + 0.09).min(0.22);
                    a2.min_edge_mult = (inc.min_edge_mult + 1.50).min(4.0);
                    a2.rebalance_cadence_h = (inc.rebalance_cadence_h + 4).min(24);
                    a2.dd_ema_alpha_down = (inc.dd_ema_alpha_down * 0.50).clamp(0.04, 0.10);
                    a2.dd_deadband = (inc.dd_deadband + 0.07).clamp(0.08, 0.20);
                    let mut a3 = inc;
                    a3.rebalance_cadence_h = (inc.rebalance_cadence_h.max(1) * 2).min(24);
                    a3.dd_ema_alpha_up = inc.dd_ema_alpha_up.min(0.35);
                    a3.dd_ema_alpha_down = (inc.dd_ema_alpha_down * 0.55).clamp(0.05, 0.12);
                    a3.dd_deadband = (inc.dd_deadband + 0.06).clamp(0.06, 0.18);
                    vec![
                        (
                            MutatedBlock::RebalanceGate,
                            a1.clamped(),
                            format!(
                                "Counter FeeSpreadChurn ({:.0} bps, p_holm={:.4}): widen rebalance_band={:.3}, min_edge_mult={:.2}, ema_dn={:.2}, dd_deadband={:.3}",
                                attr.attributed_loss_bps, attr.p_holm, a1.rebalance_band, a1.min_edge_mult, a1.dd_ema_alpha_down, a1.dd_deadband
                            ),
                        ),
                        (
                            MutatedBlock::RebalanceGate,
                            a2.clamped(),
                            format!(
                                "Counter FeeSpreadChurn strong ({:.0} bps, p_holm={:.4}): rebalance_band={:.3}, cadence={}h, min_edge_mult={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a2.rebalance_band, a2.rebalance_cadence_h, a2.min_edge_mult
                            ),
                        ),
                        (
                            MutatedBlock::RebalanceGate,
                            a3.clamped(),
                            format!(
                                "Counter FeeSpreadChurn cadence+filter ({:.0} bps, p_holm={:.4}): cadence={}h, ema_dn={:.2}, dd_deadband={:.3}",
                                attr.attributed_loss_bps, attr.p_holm, a3.rebalance_cadence_h, a3.dd_ema_alpha_down, a3.dd_deadband
                            ),
                        ),
                    ]
                }
                LossCause::AdverseEntrySpike => {
                    let mut a1 = inc;
                    a1.entry_spike_z_cap = inc.entry_spike_z_cap.min(2.0) - 0.25;
                    if inc.entry_spike_z_cap > 2.5 {
                        a1.entry_spike_z_cap = 1.75;
                    }
                    vec![(
                        MutatedBlock::EntrySpikeGuard,
                        a1.clamped(),
                        format!(
                            "Counter AdverseEntrySpike ({:.0} bps, p_holm={:.4}): cap entry_spike_z_cap={:.2}",
                            attr.attributed_loss_bps, attr.p_holm, a1.clamped().entry_spike_z_cap
                        ),
                    )]
                }
                LossCause::PrematureWhipsawStop => {
                    let mut a1 = inc;
                    a1.min_hold_bars = (inc.min_hold_bars + 12).min(36);
                    a1.whipsaw_reentry_cooldown = (inc.whipsaw_reentry_cooldown + 6).min(24);
                    a1.dd_ema_alpha_down = (inc.dd_ema_alpha_down * 0.60).clamp(0.05, 0.12);
                    a1.dd_deadband = (inc.dd_deadband + 0.05).clamp(0.06, 0.16);
                    vec![(
                        MutatedBlock::HoldStabilityGuard,
                        a1.clamped(),
                        format!(
                            "Counter PrematureWhipsawStop ({:.0} bps, p_holm={:.4}): min_hold_bars={}, cooldown={}, ema_dn={:.2}, dd_deadband={:.3}",
                            attr.attributed_loss_bps, attr.p_holm, a1.min_hold_bars, a1.whipsaw_reentry_cooldown, a1.dd_ema_alpha_down, a1.dd_deadband
                        ),
                    )]
                }
                LossCause::WeakRelativeStrength => {
                    let mut a1 = inc;
                    a1.tau_tilt = (inc.tau_tilt + 0.10).min(ARAS_CORE_MAX_TAU);
                    a1.min_rs_rank_cutoff = (inc.min_rs_rank_cutoff + 0.65).clamp(-0.5, 0.0);
                    let mut a2 = inc;
                    a2.top_k = if inc.top_k == 0 { 5 } else { inc.top_k.saturating_sub(1).max(3) };
                    a2.tau_tilt = (inc.tau_tilt + 0.05).min(ARAS_CORE_MAX_TAU);
                    vec![
                        (
                            MutatedBlock::RelativeStrengthTilt,
                            a1.clamped(),
                            format!(
                                "Counter WeakRelativeStrength ({:.0} bps, p_holm={:.4}): tau_tilt={:.2}, min_rs_rank_cutoff={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a1.tau_tilt, a1.min_rs_rank_cutoff
                            ),
                        ),
                        (
                            MutatedBlock::RelativeStrengthTilt,
                            a2.clamped(),
                            format!(
                                "Counter WeakRelativeStrength top-k ({:.0} bps, p_holm={:.4}): top_k={}, tau_tilt={:.2}",
                                attr.attributed_loss_bps, attr.p_holm, a2.top_k, a2.tau_tilt
                            ),
                        ),
                    ]
                }
                LossCause::LiquiditySlippage => {
                    let mut a1 = inc;
                    a1.spread_cap_bps = (inc.spread_cap_bps * 0.5).clamp(8.0, 25.0);
                    vec![(
                        MutatedBlock::LiquiditySpreadFilter,
                        a1.clamped(),
                        format!(
                            "Counter LiquiditySlippage ({:.0} bps, p_holm={:.4}): spread_cap_bps={:.1}",
                            attr.attributed_loss_bps, attr.p_holm, a1.spread_cap_bps
                        ),
                    )]
                }
            };

            for (idx, (block, cand_algo, rationale)) in proposals.into_iter().enumerate() {
                let sig = cand_algo.signature_hash();
                if sig == inc_sig || falsified_ledger.contains(&sig) || !seen.insert(sig.clone()) {
                    continue;
                }
                out.push(AlgorithmCandidate {
                    id: format!("gen{}_{}_{}", parent_generation + 1, attr.cause.label(), idx),
                    signature_hash: sig,
                    parent_generation,
                    target_cause: attr.cause,
                    mutated_block: block,
                    candidate_algo: cand_algo,
                    parent_algo: inc,
                    rationale,
                });
            }
        }
        out
    }

    /// Full-information counterfactual portfolio simulator: evaluates EVERY bar in `panel[start..end]`
    /// with realistic fee + Abdi-Ranaldo spread slippage (zero `WAIT_CASH`-zero selection bias).
    pub fn evaluate_full_info_counterfactuals(
        &self,
        symbols: &[String],
        panel: &[SimBarSlice],
        start: usize,
        end: usize,
        constraints: &HardRiskConstraints,
        algo: &AllocationAlgorithm,
    ) -> CounterfactualEvalResult {
        evaluate_full_info_counterfactuals_inner(symbols, panel, start, end, constraints, algo, None)
    }

    /// Strict 4-control falsification across purged walk-forward folds (`embargo_bars >= 72`):
    /// 1. Frozen incumbent (`paired_sign_flip_pvalue` on OOS daily return diffs)
    /// 2. True flagless ablation (reverts ONLY `candidate.mutated_block`, NOT random init!)
    /// 3. Circular time-shift null (candidate schedule circularly shifted by `>= 72` bars)
    /// 4. Yoked-sizing null (same marginal exposure/sizing trajectory decoupled via fold-reversed yoking)
    ///
    /// Passes iff ALL 4 controls survive Holm-Bonferroni at `p_holm < cfg.alpha`, net OOS return
    /// strictly improves over incumbent, and OOS max drawdown does not worsen beyond tolerance.
    /// Failed signatures are automatically recorded in `self.falsified_ledger`.
    pub fn falsify_candidate_strict(
        &mut self,
        symbols: &[String],
        panel: &[SimBarSlice],
        candidate: &AlgorithmCandidate,
        constraints: &HardRiskConstraints,
        cfg: &PurgedWalkForwardConfig,
    ) -> FalsificationReport {
        let embargo = cfg.embargo_bars.max(MIN_EMBARGO_BARS);
        let folds = build_purged_oos_slices(panel.len(), cfg.n_folds, embargo, cfg.min_oos_bars_per_fold);
        if folds.is_empty() {
            let reason = "insufficient panel length for purged walk-forward folds".to_string();
            self.falsified_ledger
                .record_failure(&candidate.signature_hash, &reason);
            return FalsificationReport {
                candidate_id: candidate.id.clone(),
                signature_hash: candidate.signature_hash.clone(),
                target_cause: candidate.target_cause,
                n_folds: 0,
                n_oos_days: 0,
                oos_cand_total_return: 0.0,
                oos_inc_total_return: 0.0,
                oos_cand_max_dd: 0.0,
                oos_inc_max_dd: 0.0,
                mean_daily_edge_bps: 0.0,
                p_raw_incumbent: 1.0,
                p_raw_ablation: 1.0,
                p_raw_circular_shift: 1.0,
                p_raw_yoked_sizing: 1.0,
                p_holm_incumbent: 1.0,
                p_holm_ablation: 1.0,
                p_holm_circular_shift: 1.0,
                p_holm_yoked_sizing: 1.0,
                passed: false,
                reject_reason: Some(reason),
            };
        }

        let ablated_algo = candidate.ablate_mutated_block();
        let mut diff_inc_days = Vec::new();
        let mut diff_abl_days = Vec::new();
        let mut diff_shift_days = Vec::new();
        let mut diff_yoked_days = Vec::new();
        let mut cand_bar_all = Vec::new();
        let mut inc_bar_all = Vec::new();
        let mut cand_exp_sum = 0.0;
        let mut inc_exp_sum = 0.0;
        let mut exp_count = 0usize;

        for (f_idx, &(oos_start, oos_end)) in folds.iter().enumerate() {
            let cand_res = evaluate_full_info_counterfactuals_inner(
                symbols,
                panel,
                oos_start,
                oos_end,
                constraints,
                &candidate.candidate_algo,
                None,
            );
            let inc_res = evaluate_full_info_counterfactuals_inner(
                symbols,
                panel,
                oos_start,
                oos_end,
                constraints,
                &candidate.parent_algo,
                None,
            );
            let abl_res = evaluate_full_info_counterfactuals_inner(
                symbols,
                panel,
                oos_start,
                oos_end,
                constraints,
                &ablated_algo,
                None,
            );

            // Control 3: Circular time-shift null (>= 72h shifts).
            // - For signal/timing blocks (DrawdownGovernor, EntrySpikeGuard, RelativeStrengthTilt,
            //   LiquiditySpreadFilter): circularly shift the candidate's own weight schedule so
            //   turnover, fees, and exposure distribution are IDENTICAL to the candidate and ONLY
            //   temporal alignment with future returns is broken.
            // - For churn-reduction blocks (RebalanceGate, HoldStabilityGuard): circularly shift
            //   the candidate's differential action `delta_w = w_cand - w_inc` applied to `w_inc`.
            let fold_len = cand_res.bar_returns.len();
            let shift_daily = evaluate_circular_shift_null_daily(
                symbols,
                panel,
                oos_start,
                oos_end,
                constraints,
                &candidate.parent_algo,
                &candidate.candidate_algo,
                candidate.mutated_block,
                f_idx,
            );

            // Control 4: Yoked-sizing null control.
            // Replays the candidate's exact realized exposure distribution `bar_exposures` decoupled
            // from contemporaneous market state (reversed-time yoking onto the same fold) with
            // incumbent trading mechanics, so unconditional exposure level cannot fool the gate!
            let mut yoked_exposures = cand_res.bar_exposures.clone();
            yoked_exposures.reverse();
            let yoked_res = evaluate_full_info_counterfactuals_inner(
                symbols,
                panel,
                oos_start,
                oos_end,
                constraints,
                &candidate.parent_algo,
                Some(&yoked_exposures),
            );

            cand_bar_all.extend_from_slice(&cand_res.bar_returns);
            inc_bar_all.extend_from_slice(&inc_res.bar_returns);
            cand_exp_sum += cand_res.avg_exposure;
            inc_exp_sum += inc_res.avg_exposure;
            exp_count += 1;
            let n_days = cand_res
                .daily_returns
                .len()
                .min(inc_res.daily_returns.len())
                .min(abl_res.daily_returns.len())
                .min(shift_daily.len())
                .min(yoked_res.daily_returns.len());
            for d in 0..n_days {
                diff_inc_days.push(cand_res.daily_returns[d] - inc_res.daily_returns[d]);
                diff_abl_days.push(cand_res.daily_returns[d] - abl_res.daily_returns[d]);
                diff_shift_days.push(cand_res.daily_returns[d] - shift_daily[d]);
                diff_yoked_days.push(cand_res.daily_returns[d] - yoked_res.daily_returns[d]);
            }
            let _ = fold_len;
        }

        let seed = fnv1a_hash(candidate.signature_hash.as_bytes());
        let (mean_inc, p_inc) = paired_sign_flip_pvalue(&diff_inc_days, seed ^ 0x1111);
        let (_mean_abl, p_abl) = paired_sign_flip_pvalue(&diff_abl_days, seed ^ 0x2222);
        let (_mean_shift, p_shift) = paired_sign_flip_pvalue(&diff_shift_days, seed ^ 0x3333);
        let (_mean_yoked, p_yoked) = paired_sign_flip_pvalue(&diff_yoked_days, seed ^ 0x4444);

        let holm = holm_bonferroni(&[p_inc, p_abl, p_shift, p_yoked]);
        let (cand_tot, cand_mdd) = compound_return_and_dd(&cand_bar_all);
        let (inc_tot, inc_mdd) = compound_return_and_dd(&inc_bar_all);

        let cand_avg_exp = if exp_count > 0 { cand_exp_sum / exp_count as f64 } else { 0.0 };
        let inc_avg_exp = if exp_count > 0 { inc_exp_sum / exp_count as f64 } else { 0.0 };
        let is_churn_block = matches!(
            candidate.mutated_block,
            MutatedBlock::RebalanceGate | MutatedBlock::HoldStabilityGuard
        );

        let mut reject_reason = None;
        if diff_inc_days.len() < 12 {
            reject_reason = Some(format!("too few OOS days ({})", diff_inc_days.len()));
        } else if is_churn_block && cand_avg_exp < 0.70 * inc_avg_exp {
            reject_reason = Some(format!(
                "churn block collapsed exposure ({:.3} < 0.70 * {:.3})",
                cand_avg_exp, inc_avg_exp
            ));
        } else if cand_tot <= inc_tot {
            reject_reason = Some(format!(
                "OOS return did not improve ({:.4} <= {:.4})",
                cand_tot, inc_tot
            ));
        } else if cand_mdd > inc_mdd + 0.02 {
            reject_reason = Some(format!(
                "OOS max drawdown worsened ({:.4} > {:.4})",
                cand_mdd, inc_mdd
            ));
        } else if holm[0] >= cfg.alpha {
            reject_reason = Some(format!("failed frozen-incumbent null (p_holm={:.4})", holm[0]));
        } else if holm[1] >= cfg.alpha {
            reject_reason = Some(format!("failed flagless-ablation null (p_holm={:.4})", holm[1]));
        } else if holm[2] >= cfg.alpha {
            reject_reason = Some(format!("failed circular-shift null (p_holm={:.4})", holm[2]));
        } else if holm[3] >= cfg.alpha {
            reject_reason = Some(format!("failed yoked-sizing null (p_holm={:.4})", holm[3]));
        }

        let passed = reject_reason.is_none();
        if let Some(ref reason) = reject_reason {
            self.falsified_ledger
                .record_failure(&candidate.signature_hash, reason);
        }

        FalsificationReport {
            candidate_id: candidate.id.clone(),
            signature_hash: candidate.signature_hash.clone(),
            target_cause: candidate.target_cause,
            n_folds: folds.len(),
            n_oos_days: diff_inc_days.len(),
            oos_cand_total_return: cand_tot,
            oos_inc_total_return: inc_tot,
            oos_cand_max_dd: cand_mdd,
            oos_inc_max_dd: inc_mdd,
            mean_daily_edge_bps: mean_inc * 10_000.0,
            p_raw_incumbent: p_inc,
            p_raw_ablation: p_abl,
            p_raw_circular_shift: p_shift,
            p_raw_yoked_sizing: p_yoked,
            p_holm_incumbent: holm[0],
            p_holm_ablation: holm[1],
            p_holm_circular_shift: holm[2],
            p_holm_yoked_sizing: holm[3],
            passed,
            reject_reason,
        }
    }
}

fn compute_post_exit_recovery_bps(tr: &TradeRecord, bar_paths: &[Vec<f64>], horizon: usize) -> f64 {
    let Some(series) = bar_paths.get(tr.symbol_idx) else {
        return 0.0;
    };
    if tr.exit_bar >= series.len() {
        return 0.0;
    }
    let exit_px = series[tr.exit_bar];
    if exit_px <= 0.0 {
        return 0.0;
    }
    let end = (tr.exit_bar + horizon).min(series.len() - 1);
    let mut best_px = exit_px;
    for &px in &series[tr.exit_bar + 1..=end] {
        if px > best_px {
            best_px = px;
        }
    }
    ((best_px / exit_px) - 1.0) * 10_000.0
}

/// Computes signed loss burden for `cause` across ALL trades where the cause's physical condition
/// was present (losing trades contribute positive burden; winning trades under the same condition
/// contribute negative burden). This prevents random-walk noise from producing false significance!
fn compute_signed_cause_burden(
    cause: LossCause,
    trades: &[TradeRecord],
    bar_paths: &[Vec<f64>],
    regime_slices: &[MarketRegime],
) -> Vec<f64> {
    let mut samples = Vec::new();
    for tr in trades {
        let regime = regime_slices.get(tr.entry_bar).copied().unwrap_or(tr.regime);
        let cost = tr.fee_bps + tr.spread_bps;
        let matches = match cause {
            LossCause::AdverseEntrySpike => tr.entry_ret_1h_z > 1.8,
            LossCause::RegimeBetaCrash => {
                tr.max_market_p_dd_in_hold > 0.45
                    || tr.market_p_dd_at_entry > 0.45
                    || regime == MarketRegime::DrawdownCrash
            }
            LossCause::PrematureWhipsawStop => {
                let hold = tr.exit_bar.saturating_sub(tr.entry_bar);
                hold <= 18 && compute_post_exit_recovery_bps(tr, bar_paths, 12) > 40.0
            }
            LossCause::FeeSpreadChurn => cost > 0.0,
            LossCause::WeakRelativeStrength => tr.entry_rs_rank < -0.25,
            LossCause::LiquiditySlippage => tr.entry_spread_bps >= 15.0,
        };
        if matches {
            let val = match cause {
                // For churn, measure net loss attributable directly to cost drag:
                // if trades are losing money primarily because of fees/spread, (-net_pnl) > 0.
                LossCause::FeeSpreadChurn => {
                    if tr.gross_pnl_bps.abs() < cost * 2.5 {
                        -tr.net_pnl_bps
                    } else {
                        0.0
                    }
                }
                _ => -tr.net_pnl_bps,
            };
            if cause != LossCause::FeeSpreadChurn || val != 0.0 {
                samples.push(val);
            }
        }
    }
    samples
}

fn build_purged_oos_slices(
    total_len: usize,
    n_folds: usize,
    embargo: usize,
    min_oos_bars: usize,
) -> Vec<(usize, usize)> {
    let k = n_folds.max(2);
    // Reserve an initial warm-up / train prefix + embargo, then divide remaining into k purged OOS folds.
    let usable_start = embargo.min(total_len);
    if total_len <= usable_start + k * min_oos_bars {
        return Vec::new();
    }
    let span = total_len - usable_start;
    let fold_stride = span / k;
    let mut folds = Vec::with_capacity(k);
    for i in 0..k {
        let s = usable_start + i * fold_stride;
        let e = if i + 1 == k {
            total_len
        } else {
            (s + fold_stride).saturating_sub(embargo / 4).min(total_len)
        };
        if e > s + 24 {
            folds.push((s, e));
        }
    }
    folds
}

fn evaluate_full_info_counterfactuals_inner(
    symbols: &[String],
    panel: &[SimBarSlice],
    start: usize,
    end: usize,
    constraints: &HardRiskConstraints,
    algo: &AllocationAlgorithm,
    yoked_exposure_override: Option<&[f64]>,
) -> CounterfactualEvalResult {
    let n_sym = symbols.len();
    let end = end.min(panel.len());
    if start + 1 >= end || n_sym == 0 {
        return CounterfactualEvalResult {
            algorithm_sig: algo.signature_hash(),
            total_return: 0.0,
            max_drawdown: 0.0,
            annualized_sharpe: 0.0,
            total_turnover: 0.0,
            total_cost_bps: 0.0,
            avg_exposure: 0.0,
            bar_returns: Vec::new(),
            bar_exposures: Vec::new(),
            daily_returns: Vec::new(),
            trades: Vec::new(),
        };
    }

    let fee_one_way = (constraints.fee_bps_roundtrip * 0.5) / 10_000.0;
    let mut weights = vec![0.0; n_sym];
    let mut bars_held = vec![0usize; n_sym];
    let mut bars_since_exit = vec![usize::MAX / 2; n_sym];
    let mut peak_close = vec![0.0f64; n_sym];
    let mut hazard_smoother_24h = DrawdownHazardSmoother::new();
    let mut hazard_smoother_7d = DrawdownHazardSmoother::new();
    let mut bars_since_rebal = usize::MAX / 2;

    // Open position attribution state per symbol
    #[derive(Clone, Default)]
    struct OpenEpisode {
        active: bool,
        entry_bar: usize,
        weight_sum: f64,
        bars: usize,
        gross_bps: f64,
        fee_bps: f64,
        spread_bps: f64,
        entry_ret_1h_z: f64,
        market_p_dd_entry: f64,
        max_market_p_dd: f64,
        entry_rs_rank: f64,
        entry_spread_bps: f64,
        entry_vol_24h: f64,
        regime: Option<MarketRegime>,
    }
    let mut episodes: Vec<OpenEpisode> = vec![OpenEpisode::default(); n_sym];
    let mut trades = Vec::new();
    let mut bar_returns = Vec::with_capacity(end - start - 1);
    let mut bar_exposures = Vec::with_capacity(end - start - 1);
    let mut total_turnover = 0.0;
    let mut total_cost_bps = 0.0;

    for t in start..(end - 1) {
        let s = &panel[t];
        let s_next = &panel[t + 1];
        let cadence = algo.clamped().rebalance_cadence_h;
        let is_rebal = cadence <= 1 || bars_since_rebal >= cadence;

        let inputs: Vec<SymbolAllocationInput> = (0..n_sym)
            .map(|i| {
                if weights[i] > 1e-6 && s.closes[i] > peak_close[i] {
                    peak_close[i] = s.closes[i];
                }
                let trail_dd = if weights[i] > 1e-6 && peak_close[i] > 1e-12 {
                    (1.0 - s.closes[i] / peak_close[i]).max(0.0)
                } else {
                    0.0
                };
                SymbolAllocationInput {
                    symbol: symbols[i].clone(),
                    shariah_green: s.shariah_green.get(i).copied().unwrap_or(true),
                    managed_allowed: true,
                    realized_vol_24h: s.realized_vol_24h[i],
                    realized_vol_30d: s.realized_vol_30d.get(i).copied().unwrap_or(s.realized_vol_24h[i]),
                    spread_est: s.spread_est[i],
                    current_weight: weights[i],
                    bars_held: bars_held[i],
                    bars_since_exit: bars_since_exit[i],
                    ret_1h_z: s.ret_1h_z[i],
                    xs_rs_rank_24h: s.xs_rs_rank_24h[i],
                    xs_rs_blend: s.xs_rs_blend.get(i).copied().unwrap_or(s.xs_rs_rank_24h[i]),
                    trend_score: s.trend_score.get(i).copied().unwrap_or(0.5),
                    q50_expected_ret: s.q50_expected_ret[i],
                    model_rs_rank: s.model_rs_rank[i],
                    p_dd_24h: s.p_dd_24h[i],
                    p_dd_7d: s.p_dd_7d.get(i).copied().unwrap_or(s.p_dd_24h[i]),
                    trailing_dd_from_peak: trail_dd,
                    is_rebalance_bar: is_rebal,
                    short_trend_score: s.trend_score.get(i).copied().unwrap_or(0.5),
                    unrealized_ret: 0.0,
                    eligibility_score: 0.0,
                    profit_trimmed: false,
                }
            })
            .collect();

        let (_, _, eff_24h) = hazard_smoother_24h.update(s.p_dd_market_24h, algo);
        let (_, _, eff_7d) = hazard_smoother_7d.update(s.p_dd_market_7d, algo);
        let eff_p_dd_mkt = eff_24h.max(eff_7d);
        let mut plan = compute_target_weights(&inputs, eff_p_dd_mkt, constraints, algo);
        if is_rebal {
            bars_since_rebal = 1;
        } else {
            bars_since_rebal = bars_since_rebal.saturating_add(1);
        }

        // If running a yoked-sizing null control, rescale executable weights to match the yoked
        // donor's exact total exposure at this step while preserving relative weights.
        if let Some(yoked) = yoked_exposure_override {
            let step_idx = t - start;
            if let Some(&target_exp) = yoked.get(step_idx) {
                let cur_sum: f64 = plan.decisions.iter().map(|d| d.executable_weight).sum();
                if cur_sum > 1e-9 {
                    let scale = (target_exp / cur_sum).clamp(0.0, 2.0);
                    for (i, d) in plan.decisions.iter_mut().enumerate() {
                        let new_w = (d.executable_weight * scale).clamp(0.0, constraints.max_coin_pct);
                        d.executable_weight = new_w;
                        d.trade_delta = new_w - weights[i];
                        d.should_trade = d.trade_delta.abs() > 1e-9;
                    }
                } else if target_exp > 1e-6 {
                    // Equal-weight across GREEN symbols to match donor's yoked exposure.
                    let n_green = s.shariah_green.iter().filter(|&&g| g).count().max(1);
                    let w_each = (target_exp / n_green as f64).min(constraints.max_coin_pct);
                    for (i, d) in plan.decisions.iter_mut().enumerate() {
                        let new_w = if s.shariah_green.get(i).copied().unwrap_or(true) {
                            w_each
                        } else {
                            0.0
                        };
                        d.executable_weight = new_w;
                        d.trade_delta = new_w - weights[i];
                        d.should_trade = d.trade_delta.abs() > 1e-9;
                    }
                }
            }
        }

        let mut bar_cost = 0.0;
        let mut bar_gross = 0.0;
        let mut bar_exp = 0.0;

        for i in 0..n_sym {
            let d = &plan.decisions[i];
            let old_w = weights[i];
            let new_w = d.executable_weight;
            let turnover = (new_w - old_w).abs();
            let fee = turnover * fee_one_way;
            let spread = turnover * 0.5 * s.spread_est[i].max(0.0);
            bar_cost += fee + spread;
            total_turnover += turnover;
            total_cost_bps += (fee + spread) * 10_000.0;

            let asset_ret = if s.closes[i] > 0.0 {
                (s_next.closes[i] / s.closes[i]) - 1.0
            } else {
                0.0
            };
            let sym_gross = new_w * asset_ret;
            bar_gross += sym_gross;
            bar_exp += new_w;

            // Episode bookkeeping for causal loss attribution
            let ep = &mut episodes[i];
            let mut ep_transition = false;
            if ep.active {
                if ep.regime != Some(s.regime) || (turnover > 0.015 && ep.bars >= 1) {
                    ep_transition = true;
                }
            }
            if new_w > 1e-6 {
                if !ep.active {
                    *ep = OpenEpisode {
                        active: true,
                        entry_bar: t,
                        weight_sum: new_w,
                        bars: 1,
                        gross_bps: sym_gross * 10_000.0,
                        fee_bps: fee * 10_000.0,
                        spread_bps: spread * 10_000.0,
                        entry_ret_1h_z: s.ret_1h_z[i],
                        market_p_dd_entry: s.p_dd_market_24h,
                        max_market_p_dd: s.p_dd_market_24h,
                        entry_rs_rank: s.xs_rs_rank_24h[i],
                        entry_spread_bps: s.spread_est[i] * 10_000.0,
                        entry_vol_24h: s.realized_vol_24h[i],
                        regime: Some(s.regime),
                    };
                } else if ep_transition {
                    // Emit a completed attribution episode on regime shifts or significant
                    // rebalances so passive crash holds and active churn are both faithfully
                    // attributed.
                    let net = ep.gross_bps - ep.fee_bps - ep.spread_bps;
                    trades.push(TradeRecord {
                        symbol: symbols[i].clone(),
                        symbol_idx: i,
                        entry_bar: ep.entry_bar,
                        exit_bar: t,
                        avg_weight: ep.weight_sum / ep.bars.max(1) as f64,
                        gross_pnl_bps: ep.gross_bps,
                        fee_bps: ep.fee_bps,
                        spread_bps: ep.spread_bps,
                        net_pnl_bps: net,
                        entry_ret_1h_z: ep.entry_ret_1h_z,
                        market_p_dd_at_entry: ep.market_p_dd_entry,
                        max_market_p_dd_in_hold: ep.max_market_p_dd,
                        entry_rs_rank: ep.entry_rs_rank,
                        entry_spread_bps: ep.entry_spread_bps,
                        entry_vol_24h: ep.entry_vol_24h,
                        regime: ep.regime.unwrap_or(s.regime),
                    });
                    *ep = OpenEpisode {
                        active: true,
                        entry_bar: t,
                        weight_sum: new_w,
                        bars: 1,
                        gross_bps: sym_gross * 10_000.0,
                        fee_bps: fee * 10_000.0,
                        spread_bps: spread * 10_000.0,
                        entry_ret_1h_z: s.ret_1h_z[i],
                        market_p_dd_entry: s.p_dd_market_24h,
                        max_market_p_dd: s.p_dd_market_24h,
                        entry_rs_rank: s.xs_rs_rank_24h[i],
                        entry_spread_bps: s.spread_est[i] * 10_000.0,
                        entry_vol_24h: s.realized_vol_24h[i],
                        regime: Some(s.regime),
                    };
                } else {
                    ep.weight_sum += new_w;
                    ep.bars += 1;
                    ep.gross_bps += sym_gross * 10_000.0;
                    ep.fee_bps += fee * 10_000.0;
                    ep.spread_bps += spread * 10_000.0;
                    ep.max_market_p_dd = ep.max_market_p_dd.max(s.p_dd_market_24h);
                }
                bars_held[i] += 1;
                bars_since_exit[i] = usize::MAX / 2;
                if old_w <= 1e-6 {
                    peak_close[i] = s.closes[i];
                } else if s.closes[i] > peak_close[i] {
                    peak_close[i] = s.closes[i];
                }
            } else {
                if ep.active {
                    ep.fee_bps += fee * 10_000.0;
                    ep.spread_bps += spread * 10_000.0;
                    let net = ep.gross_bps - ep.fee_bps - ep.spread_bps;
                    trades.push(TradeRecord {
                        symbol: symbols[i].clone(),
                        symbol_idx: i,
                        entry_bar: ep.entry_bar,
                        exit_bar: t,
                        avg_weight: ep.weight_sum / ep.bars.max(1) as f64,
                        gross_pnl_bps: ep.gross_bps,
                        fee_bps: ep.fee_bps,
                        spread_bps: ep.spread_bps,
                        net_pnl_bps: net,
                        entry_ret_1h_z: ep.entry_ret_1h_z,
                        market_p_dd_at_entry: ep.market_p_dd_entry,
                        max_market_p_dd_in_hold: ep.max_market_p_dd,
                        entry_rs_rank: ep.entry_rs_rank,
                        entry_spread_bps: ep.entry_spread_bps,
                        entry_vol_24h: ep.entry_vol_24h,
                        regime: ep.regime.unwrap_or(s.regime),
                    });
                    *ep = OpenEpisode::default();
                }
                bars_held[i] = 0;
                bars_since_exit[i] = bars_since_exit[i].saturating_add(1);
                peak_close[i] = 0.0;
            }
            weights[i] = new_w;
        }

        bar_returns.push((bar_gross - bar_cost).clamp(-0.95, 5.0));
        bar_exposures.push(bar_exp);
    }

    // Flush any open episodes at end of window so long holds (e.g. during crashes) are attributed.
    for (i, ep) in episodes.iter().enumerate() {
        if ep.active && ep.bars > 0 {
            let net = ep.gross_bps - ep.fee_bps - ep.spread_bps;
            trades.push(TradeRecord {
                symbol: symbols[i].clone(),
                symbol_idx: i,
                entry_bar: ep.entry_bar,
                exit_bar: end - 1,
                avg_weight: ep.weight_sum / ep.bars as f64,
                gross_pnl_bps: ep.gross_bps,
                fee_bps: ep.fee_bps,
                spread_bps: ep.spread_bps,
                net_pnl_bps: net,
                entry_ret_1h_z: ep.entry_ret_1h_z,
                market_p_dd_at_entry: ep.market_p_dd_entry,
                max_market_p_dd_in_hold: ep.max_market_p_dd,
                entry_rs_rank: ep.entry_rs_rank,
                entry_spread_bps: ep.entry_spread_bps,
                entry_vol_24h: ep.entry_vol_24h,
                regime: ep.regime.unwrap_or(MarketRegime::MeanRevert),
            });
        }
    }

    let daily_returns = aggregate_hourly_to_daily(&bar_returns);
    let (total_return, max_drawdown) = compound_return_and_dd(&bar_returns);
    let annualized_sharpe = compute_annualized_sharpe(&daily_returns);
    let avg_exposure = if bar_exposures.is_empty() {
        0.0
    } else {
        bar_exposures.iter().sum::<f64>() / bar_exposures.len() as f64
    };

    CounterfactualEvalResult {
        algorithm_sig: algo.signature_hash(),
        total_return,
        max_drawdown,
        annualized_sharpe,
        total_turnover,
        total_cost_bps,
        avg_exposure,
        bar_returns,
        bar_exposures,
        daily_returns,
        trades,
    }
}

/// Evaluates the circular time-shift null: shifts the candidate's differential action
/// `delta_w_t = w_cand_t - w_inc_t` circularly by 5 deterministic offsets (`>= 72` bars away from 0,
/// including odd offsets) and applies it to `w_inc_t`, testing genuine temporal alignment for both
/// timing/regime mutations and churn-cancellation mutations.
fn evaluate_circular_shift_null_daily(
    symbols: &[String],
    panel: &[SimBarSlice],
    start: usize,
    end: usize,
    constraints: &HardRiskConstraints,
    inc_algo: &AllocationAlgorithm,
    cand_algo: &AllocationAlgorithm,
    mutated_block: MutatedBlock,
    fold_idx: usize,
) -> Vec<f64> {
    let n_sym = symbols.len();
    let end = end.min(panel.len());
    if start + 1 >= end || n_sym == 0 {
        return Vec::new();
    }
    let len = end - start - 1;
    let record_schedule = |algo: &AllocationAlgorithm| -> Vec<Vec<f64>> {
        let mut weights = vec![0.0; n_sym];
        let mut bars_held = vec![0usize; n_sym];
        let mut bars_since_exit = vec![usize::MAX / 2; n_sym];
        let mut peak_close = vec![0.0f64; n_sym];
        let mut smoother_24h = DrawdownHazardSmoother::new();
        let mut smoother_7d = DrawdownHazardSmoother::new();
        let mut bars_since_rebal = usize::MAX / 2;
        let cadence = algo.clamped().rebalance_cadence_h;
        let mut schedule: Vec<Vec<f64>> = Vec::with_capacity(len);
        for t in start..(end - 1) {
            let s = &panel[t];
            let is_rebal = cadence <= 1 || bars_since_rebal >= cadence;
            let inputs: Vec<SymbolAllocationInput> = (0..n_sym)
                .map(|i| {
                    if weights[i] > 1e-6 && s.closes[i] > peak_close[i] {
                        peak_close[i] = s.closes[i];
                    }
                    let trail_dd = if weights[i] > 1e-6 && peak_close[i] > 1e-12 {
                        (1.0 - s.closes[i] / peak_close[i]).max(0.0)
                    } else {
                        0.0
                    };
                    SymbolAllocationInput {
                        symbol: symbols[i].clone(),
                        shariah_green: s.shariah_green.get(i).copied().unwrap_or(true),
                        managed_allowed: true,
                        realized_vol_24h: s.realized_vol_24h[i],
                        realized_vol_30d: s.realized_vol_30d.get(i).copied().unwrap_or(s.realized_vol_24h[i]),
                        spread_est: s.spread_est[i],
                        current_weight: weights[i],
                        bars_held: bars_held[i],
                        bars_since_exit: bars_since_exit[i],
                        ret_1h_z: s.ret_1h_z[i],
                        xs_rs_rank_24h: s.xs_rs_rank_24h[i],
                        xs_rs_blend: s.xs_rs_blend.get(i).copied().unwrap_or(s.xs_rs_rank_24h[i]),
                        trend_score: s.trend_score.get(i).copied().unwrap_or(0.5),
                        q50_expected_ret: s.q50_expected_ret[i],
                        model_rs_rank: s.model_rs_rank[i],
                        p_dd_24h: s.p_dd_24h[i],
                        p_dd_7d: s.p_dd_7d.get(i).copied().unwrap_or(s.p_dd_24h[i]),
                        trailing_dd_from_peak: trail_dd,
                        is_rebalance_bar: is_rebal,
                        short_trend_score: s.trend_score.get(i).copied().unwrap_or(0.5),
                        unrealized_ret: 0.0,
                        eligibility_score: 0.0,
                        profit_trimmed: false,
                    }
                })
                .collect();
            let (_, _, eff_24h) = smoother_24h.update(s.p_dd_market_24h, algo);
            let (_, _, eff_7d) = smoother_7d.update(s.p_dd_market_7d, algo);
            let eff_p_dd_mkt = eff_24h.max(eff_7d);
            let plan = compute_target_weights(&inputs, eff_p_dd_mkt, constraints, algo);
            if is_rebal {
                bars_since_rebal = 1;
            } else {
                bars_since_rebal = bars_since_rebal.saturating_add(1);
            }
            for i in 0..n_sym {
                let old_w = weights[i];
                let nw = plan.decisions[i].executable_weight;
                if nw > 1e-6 {
                    bars_held[i] += 1;
                    bars_since_exit[i] = usize::MAX / 2;
                    if old_w <= 1e-6 {
                        peak_close[i] = s.closes[i];
                    }
                } else {
                    bars_held[i] = 0;
                    bars_since_exit[i] = bars_since_exit[i].saturating_add(1);
                    peak_close[i] = 0.0;
                }
                weights[i] = nw;
            }
            schedule.push(weights.clone());
        }
        schedule
    };

    let is_churn_block = matches!(
        mutated_block,
        MutatedBlock::RebalanceGate | MutatedBlock::HoldStabilityGuard
    );
    let inc_sched = if is_churn_block {
        record_schedule(inc_algo)
    } else {
        Vec::new()
    };
    let cand_sched = record_schedule(cand_algo);
    let fee_one_way = (constraints.fee_bps_roundtrip * 0.5) / 10_000.0;
    let max_coin = constraints.max_coin_pct.clamp(0.0, 1.0);
    let max_inv = (1.0 - constraints.user_reserve_floor.clamp(0.0, 0.99)).max(0.0);

    let n_shifts = 5usize;
    let min_shift = MIN_EMBARGO_BARS.min(len / 3).max(1);
    let mut daily_acc: Vec<f64> = Vec::new();
    for k in 0..n_shifts {
        let base_shift =
            (min_shift + ((k + 1 + fold_idx) * (len / (n_shifts + 1)).max(1)) + k) % len.max(1);
        let shift = if base_shift == 0 { min_shift | 1 } else { base_shift };
        let mut bar_rets = Vec::with_capacity(len);
        let mut prev_w = vec![0.0; n_sym];
        for step in 0..len {
            let t = start + step;
            let s = &panel[t];
            let s_next = &panel[t + 1];
            let shifted = (step + shift) % len;
            let w: Vec<f64> = if is_churn_block {
                let mut tmp = vec![0.0; n_sym];
                let mut w_sum = 0.0;
                for i in 0..n_sym {
                    let delta = cand_sched[shifted][i] - inc_sched[shifted][i];
                    let wi = (inc_sched[step][i] + delta).clamp(0.0, max_coin);
                    tmp[i] = wi;
                    w_sum += wi;
                }
                if w_sum > max_inv && w_sum > 1e-12 {
                    let scale = max_inv / w_sum;
                    for wi in &mut tmp {
                        *wi *= scale;
                    }
                }
                tmp
            } else {
                cand_sched[shifted].clone()
            };
            let mut gross = 0.0;
            let mut cost = 0.0;
            for i in 0..n_sym {
                let turn = (w[i] - prev_w[i]).abs();
                cost += turn * (fee_one_way + 0.5 * s.spread_est[i].max(0.0));
                if s.closes[i] > 0.0 {
                    gross += w[i] * ((s_next.closes[i] / s.closes[i]) - 1.0);
                }
            }
            prev_w.copy_from_slice(&w);
            bar_rets.push((gross - cost).clamp(-0.95, 5.0));
        }
        let d_rets = aggregate_hourly_to_daily(&bar_rets);
        if daily_acc.is_empty() {
            daily_acc = d_rets;
        } else {
            for (a, &b) in daily_acc.iter_mut().zip(d_rets.iter()) {
                *a += b;
            }
        }
    }
    for v in &mut daily_acc {
        *v /= n_shifts as f64;
    }
    daily_acc
}

fn aggregate_hourly_to_daily(bar_returns: &[f64]) -> Vec<f64> {
    let mut daily = Vec::with_capacity(bar_returns.len() / 24 + 1);
    for chunk in bar_returns.chunks(24) {
        if chunk.len() < 12 {
            break;
        }
        let mut eq = 1.0;
        for &r in chunk {
            eq *= 1.0 + r;
        }
        daily.push(eq - 1.0);
    }
    daily
}

fn compound_return_and_dd(bar_returns: &[f64]) -> (f64, f64) {
    let mut eq = 1.0;
    let mut peak = 1.0;
    let mut max_dd = 0.0;
    for &r in bar_returns {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = if peak > 0.0 { 1.0 - eq / peak } else { 0.0 };
        if dd > max_dd {
            max_dd = dd;
        }
    }
    (eq - 1.0, max_dd)
}

fn compute_annualized_sharpe(daily_returns: &[f64]) -> f64 {
    let n = daily_returns.len();
    if n < 2 {
        return 0.0;
    }
    let mean = daily_returns.iter().sum::<f64>() / n as f64;
    let var = daily_returns
        .iter()
        .map(|r| (r - mean) * (r - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let sd = var.sqrt();
    if sd <= 1e-12 {
        0.0
    } else {
        (mean / sd) * 365.0f64.sqrt()
    }
}

// ============================================================================
// 5. Probation & Auto-Rollback State Machine (`ProbationTracker`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProbationState {
    Idle,
    ActiveProbation {
        candidate: AlgorithmCandidate,
        started_bar: usize,
        bars_elapsed: usize,
        min_probation_bars: usize,
        capital_fraction: f64,
        cum_cand_bps: f64,
        cum_inc_bps: f64,
        cand_peak_equity: f64,
        cand_equity: f64,
        max_shortfall_bps: f64,
        max_probation_dd: f64,
        daily_edge_bps: Vec<f64>,
        cur_day_cand_bps: f64,
        cur_day_inc_bps: f64,
    },
    Promoted {
        new_generation: u32,
        promoted_algo: AllocationAlgorithm,
        promoted_signature: String,
    },
    RolledBack {
        rejected_signature: String,
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbationTracker {
    pub current_generation: u32,
    pub incumbent_algo: AllocationAlgorithm,
    pub state: ProbationState,
}

impl ProbationTracker {
    pub fn new(generation: u32, incumbent_algo: AllocationAlgorithm) -> Self {
        Self {
            current_generation: generation,
            incumbent_algo: incumbent_algo.clamped(),
            state: ProbationState::Idle,
        }
    }

    /// Starts `25%` capital probation for a falsifier-approved candidate alongside the shadow incumbent.
    pub fn start_probation(
        &mut self,
        candidate: AlgorithmCandidate,
        started_bar: usize,
        min_probation_bars: usize,
        max_shortfall_bps: f64,
        max_probation_dd: f64,
    ) -> Result<(), String> {
        if matches!(self.state, ProbationState::ActiveProbation { .. }) {
            return Err("probation already active".into());
        }
        self.state = ProbationState::ActiveProbation {
            candidate,
            started_bar,
            bars_elapsed: 0,
            min_probation_bars: min_probation_bars.max(24),
            capital_fraction: 0.25,
            cum_cand_bps: 0.0,
            cum_inc_bps: 0.0,
            cand_peak_equity: 1.0,
            cand_equity: 1.0,
            max_shortfall_bps: max_shortfall_bps.max(10.0),
            max_probation_dd: max_probation_dd.clamp(0.02, 0.50),
            daily_edge_bps: Vec::new(),
            cur_day_cand_bps: 0.0,
            cur_day_inc_bps: 0.0,
        };
        Ok(())
    }

    /// Returns live blended target weights (`25%` candidate + `75%` incumbent during probation;
    /// `100%` incumbent otherwise).
    pub fn blended_weights(&self, incumbent_w: &[f64], candidate_w: &[f64]) -> Vec<f64> {
        match &self.state {
            ProbationState::ActiveProbation {
                capital_fraction, ..
            } => incumbent_w
                .iter()
                .zip(candidate_w.iter())
                .map(|(&wi, &wc)| (1.0 - capital_fraction) * wi + capital_fraction * wc)
                .collect(),
            _ => incumbent_w.to_vec(),
        }
    }

    /// Advances probation by one bar with realized shadow returns (`cand_bar_ret`, `inc_bar_ret`).
    /// Auto-rolls back immediately on sequential shortfall or drawdown breach; promotes
    /// `Gen N -> Gen N+1` only when `bars_elapsed >= min_probation_bars` with positive edge.
    pub fn observe_bar(
        &mut self,
        cand_bar_ret: f64,
        inc_bar_ret: f64,
        falsified_ledger: &mut FalsifiedLedger,
    ) -> ProbationState {
        let transition = match &mut self.state {
            ProbationState::ActiveProbation {
                candidate,
                bars_elapsed,
                min_probation_bars,
                cum_cand_bps,
                cum_inc_bps,
                cand_peak_equity,
                cand_equity,
                max_shortfall_bps,
                max_probation_dd,
                daily_edge_bps,
                cur_day_cand_bps,
                cur_day_inc_bps,
                ..
            } => {
                let c_bps = cand_bar_ret * 10_000.0;
                let i_bps = inc_bar_ret * 10_000.0;
                *bars_elapsed += 1;
                *cum_cand_bps += c_bps;
                *cum_inc_bps += i_bps;
                *cur_day_cand_bps += c_bps;
                *cur_day_inc_bps += i_bps;
                *cand_equity *= 1.0 + cand_bar_ret;
                if *cand_equity > *cand_peak_equity {
                    *cand_peak_equity = *cand_equity;
                }
                let dd = if *cand_peak_equity > 0.0 {
                    1.0 - (*cand_equity / *cand_peak_equity)
                } else {
                    0.0
                };
                if *bars_elapsed % 24 == 0 {
                    daily_edge_bps.push(*cur_day_cand_bps - *cur_day_inc_bps);
                    *cur_day_cand_bps = 0.0;
                    *cur_day_inc_bps = 0.0;
                }

                let shortfall = *cum_cand_bps - *cum_inc_bps;
                if shortfall < -*max_shortfall_bps {
                    let reason = format!(
                        "sequential shortfall {:.1} bps exceeded -{:.1} bps at bar {}",
                        shortfall, max_shortfall_bps, bars_elapsed
                    );
                    falsified_ledger.record_failure(&candidate.signature_hash, &reason);
                    Some(ProbationState::RolledBack {
                        rejected_signature: candidate.signature_hash.clone(),
                        reason,
                    })
                } else if dd > *max_probation_dd {
                    let reason = format!(
                        "probation drawdown {:.2}% exceeded {:.2}%",
                        dd * 100.0,
                        *max_probation_dd * 100.0
                    );
                    falsified_ledger.record_failure(&candidate.signature_hash, &reason);
                    Some(ProbationState::RolledBack {
                        rejected_signature: candidate.signature_hash.clone(),
                        reason,
                    })
                } else if *bars_elapsed >= *min_probation_bars {
                    if *cum_cand_bps > *cum_inc_bps {
                        let new_gen = self.current_generation + 1;
                        Some(ProbationState::Promoted {
                            new_generation: new_gen,
                            promoted_algo: candidate.candidate_algo.clamped(),
                            promoted_signature: candidate.signature_hash.clone(),
                        })
                    } else {
                        let reason = format!(
                            "probation completed without positive edge ({:.1} vs {:.1} bps)",
                            cum_cand_bps, cum_inc_bps
                        );
                        falsified_ledger.record_failure(&candidate.signature_hash, &reason);
                        Some(ProbationState::RolledBack {
                            rejected_signature: candidate.signature_hash.clone(),
                            reason,
                        })
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(next_state) = transition {
            if let ProbationState::Promoted {
                new_generation,
                promoted_algo,
                ..
            } = &next_state
            {
                self.current_generation = *new_generation;
                self.incumbent_algo = *promoted_algo;
            }
            self.state = next_state;
        }
        self.state.clone()
    }
}

/// Helper to build a `SimBarSlice` panel directly from raw OHLCV bars using `CausalFeatureExtractor`
/// and `ArasCoreWeights`, guaranteeing zero train/serve feature skew.
pub fn build_sim_panel_from_bars(
    symbols: &[String],
    times: &[i64],
    bars_panel: &[Vec<Option<Bar>>],
    weights: &ArasCoreWeights,
    shariah_green: &[bool],
) -> Result<(Vec<SimBarSlice>, Vec<Vec<f64>>), String> {
    let n = symbols.len();
    let mut extractor = CausalFeatureExtractor::new(symbols, FeatureConfig::default());
    let flat_hold = vec![HoldingContext::default(); n];
    let mut rec_states: Vec<ArasCoreRecurrentState> = (0..n)
        .map(|_| ArasCoreRecurrentState::new(&weights.cfg))
        .collect();
    let mut slices = Vec::new();
    let mut bar_paths: Vec<Vec<f64>> = vec![Vec::new(); n];

    for (t, row) in bars_panel.iter().enumerate() {
        let step = extractor.step(times[t], row, &flat_hold)?;
        if step.rows.iter().any(|r| r.is_none()) {
            continue;
        }
        let mut closes = Vec::with_capacity(n);
        let mut vols = Vec::with_capacity(n);
        let mut vols30 = Vec::with_capacity(n);
        let mut spreads = Vec::with_capacity(n);
        let mut ret1z = Vec::with_capacity(n);
        let mut xs_rs = Vec::with_capacity(n);
        let mut xs_rs_blend = Vec::with_capacity(n);
        let mut trend_scores = Vec::with_capacity(n);
        let mut q50s = Vec::with_capacity(n);
        let mut m_rs = Vec::with_capacity(n);
        let mut p_dds_24 = Vec::with_capacity(n);
        let mut p_dds_7d = Vec::with_capacity(n);
        let mut regime_votes = [0.0f64; 4];

        for i in 0..n {
            let b = row[i].ok_or_else(|| "missing bar after active check".to_string())?;
            let fr = step.rows[i]
                .as_ref()
                .ok_or_else(|| "missing feature row".to_string())?;
            let inp = fr.model_input_sized(weights.cfg.d_in);
            let pred = weights.forward_step(&inp, &mut rec_states[i])?;
            let (t_score, xs_b, q50_eff, neural_leader) =
                compute_symbol_trend_and_rs(fr, &pred, weights.is_trained);
            closes.push(b.close);
            bar_paths[i].push(b.close);
            vols.push(fr.raw[sbta_features::F_PARK_VOL_24H].max(1e-4));
            vols30.push(fr.vol_30d.max(1e-4));
            spreads.push(fr.raw[sbta_features::F_AR_SPREAD].max(0.0002));
            ret1z.push(fr.z[sbta_features::F_RET_1H]);
            xs_rs.push(fr.raw[sbta_features::F_XS_RANK_24H]);
            xs_rs_blend.push(xs_b);
            trend_scores.push(t_score);
            q50s.push(q50_eff);
            m_rs.push(neural_leader);
            p_dds_24.push(pred.drawdown_hazard.p_dd_24h);
            p_dds_7d.push(pred.drawdown_hazard.p_dd_7d);
            for r in 0..4 {
                regime_votes[r] += pred.regime_probs[r];
            }
        }
        let p_dd_mkt_24 = p_dds_24.iter().sum::<f64>() / n.max(1) as f64;
        let p_dd_mkt_7d = p_dds_7d.iter().sum::<f64>() / n.max(1) as f64;
        let mut best_r = 0usize;
        for r in 1..4 {
            if regime_votes[r] > regime_votes[best_r] {
                best_r = r;
            }
        }
        slices.push(SimBarSlice {
            time_ms: times[t],
            closes,
            realized_vol_24h: vols,
            realized_vol_30d: vols30,
            spread_est: spreads,
            ret_1h_z: ret1z,
            xs_rs_rank_24h: xs_rs,
            xs_rs_blend,
            trend_score: trend_scores,
            q50_expected_ret: q50s,
            model_rs_rank: m_rs,
            p_dd_24h: p_dds_24,
            p_dd_7d: p_dds_7d,
            p_dd_market_24h: p_dd_mkt_24,
            p_dd_market_7d: p_dd_mkt_7d,
            regime: MarketRegime::from_index(best_r),
            shariah_green: shariah_green.to_vec(),
        });
    }
    Ok((slices, bar_paths))
}

// ============================================================================
// 5B. Live Runtime Integration Engine (`ArasCoreEngine` & `ArasCoreStatusView`)
// ============================================================================

/// Serializable live telemetry snapshot of `ArasCoreEngine` for `BrainEngine`, `SpotEngine`, and UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreStatusView {
    pub generation: u32,
    pub trained: bool,
    pub params_count: usize,
    pub samples_seen: u32,
    pub market_dd_hazard_raw: f64,
    pub market_dd_hazard_ema: f64,
    pub exposure_governor_pct: f64,
    pub regime_label: String,
    pub regime_probs: [f64; 4],
    pub active_rebalance_band_bps: f64,
    pub probation_active: bool,
    pub probation_weight_pct: f64,
    pub last_weakness_top: Option<String>,
    pub last_evolution_summary: Option<String>,
    pub weights_crc32c_hex: String,
    #[serde(default = "default_step_depth_f64")]
    pub step_jepa_depth: f64,
    #[serde(default)]
    pub step_jepa_surprise_z: f64,
    #[serde(default = "default_stance_weights")]
    pub online_stance_weights: [f64; 5],
    #[serde(default)]
    pub dominant_stance: String,
    #[serde(default)]
    pub demoted_weakness_stance: String,
    #[serde(default)]
    pub latest_step_trace: Vec<StepReasoningEntry>,
    #[serde(default)]
    pub online_cal_samples: u64,
    #[serde(default)]
    pub online_cal_trust_pct: f64,
    #[serde(default)]
    pub online_cal_brier_gain_pct: f64,
    #[serde(default)]
    pub active_capital_slots: usize,
    #[serde(default)]
    pub episodic_memory_count: usize,
    #[serde(default)]
    pub episodic_trust_pct: f64,
    #[serde(default)]
    pub online_ret_trust_pct: f64,
    #[serde(default)]
    pub online_ret_mse_gain_pct: f64,
}

fn default_step_depth_f64() -> f64 {
    1.0
}

fn default_stance_weights() -> [f64; 5] {
    [0.2; 5]
}

pub const ONLINE_STANCE_NAMES: [&str; 5] = [
    "Cash Preservation",
    "Defensive Low-Vol",
    "Balanced StepJEPA",
    "Conviction Leaders",
    "Tactical Rebound",
];

fn logit_clamped(p: f64) -> f64 {
    let pc = p.clamp(1e-5, 1.0 - 1e-5);
    (pc / (1.0 - pc)).ln()
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let va = a[i] as f64;
        let vb = b[i] as f64;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-9 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// One realized market episode stored in CLA-1-inspired diversity-preserving Episodic Regime Memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicMemoryEntry {
    pub z_norm: Vec<f32>,
    pub realized_ret_24h: f32,
    pub realized_dd_24h: f32,
    pub y_dd: u8,
}

/// Strictly causal 24-bar lagged pending observation for `OnlineResidualCalibrator`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalPendingSample {
    pub bar_seq: u64,
    pub z_norm: Vec<f32>,
    pub base_p_dd_24h: f64,
    #[serde(default)]
    pub base_q50_24h: f64,
    pub entry_close: f64,
    pub min_close: f64,
    pub vol_24h: f64,
}

/// Strictly causal, 24h-lagged, self-gated Online Residual Calibrator + CLA-1 Episodic Regime Memory
/// & Surprise-Gated Fast-Weight Return Adapter.
///
/// - Drawdown hazard head `(bias_dd, w_dd)`: engages ONLY when causal OOS Brier beats frozen base.
/// - Fast-weight return head `(bias_ret, w_ret)`: surprise-accelerated L2-bounded residual adapter,
///   engaging ONLY when causal OOS 24h MSE strictly beats frozen `q50_24h`.
/// - Diversity-preserving Episodic Regime Memory (max 256 states): cosine-similarity recall of past
///   realized market states, self-gated independently for drawdown and 24h return.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineResidualCalibrator {
    pub bias_dd: f64,
    pub w_dd: Vec<f64>,
    pub base_brier_ema: f64,
    pub online_brier_ema: f64,
    pub n_realized: u64,
    pub bar_seq: u64,
    #[serde(default)]
    pub pending_by_sym: HashMap<String, VecDeque<CalPendingSample>>,
    #[serde(default)]
    pub bias_ret: f64,
    #[serde(default)]
    pub w_ret: Vec<f64>,
    #[serde(default = "default_ret_mse_init")]
    pub base_ret_mse_ema: f64,
    #[serde(default = "default_ret_mse_init")]
    pub online_ret_mse_ema: f64,
    #[serde(default)]
    pub n_ret_realized: u64,
    #[serde(default)]
    pub episodic_entries: VecDeque<EpisodicMemoryEntry>,
    #[serde(default = "default_brier_init")]
    pub epi_base_brier_ema: f64,
    #[serde(default = "default_brier_init")]
    pub epi_brier_ema: f64,
    #[serde(default)]
    pub epi_n_dd: u64,
    #[serde(default = "default_ret_mse_init")]
    pub epi_base_ret_mse_ema: f64,
    #[serde(default = "default_ret_mse_init")]
    pub epi_ret_mse_ema: f64,
    #[serde(default)]
    pub epi_n_ret: u64,
}

fn default_ret_mse_init() -> f64 {
    0.0025
}

fn default_brier_init() -> f64 {
    0.20
}

impl Default for OnlineResidualCalibrator {
    fn default() -> Self {
        Self::new(48)
    }
}

impl OnlineResidualCalibrator {
    pub fn new(d_latent: usize) -> Self {
        let dim = d_latent.clamp(1, 512);
        Self {
            bias_dd: 0.0,
            w_dd: vec![0.0; dim],
            base_brier_ema: 0.20,
            online_brier_ema: 0.20,
            n_realized: 0,
            bar_seq: 0,
            pending_by_sym: HashMap::new(),
            bias_ret: 0.0,
            w_ret: vec![0.0; dim],
            base_ret_mse_ema: 0.0025,
            online_ret_mse_ema: 0.0025,
            n_ret_realized: 0,
            episodic_entries: VecDeque::with_capacity(260),
            epi_base_brier_ema: 0.20,
            epi_brier_ema: 0.20,
            epi_n_dd: 0,
            epi_base_ret_mse_ema: 0.0025,
            epi_ret_mse_ema: 0.0025,
            epi_n_ret: 0,
        }
    }

    pub fn trust_alpha(&self) -> f64 {
        if self.n_realized < 48 || !self.base_brier_ema.is_finite() || !self.online_brier_ema.is_finite() {
            return 0.0;
        }
        if self.online_brier_ema < self.base_brier_ema {
            ((self.base_brier_ema - self.online_brier_ema) / 0.015).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn brier_gain_pct(&self) -> f64 {
        if self.n_realized < 12 || self.base_brier_ema <= 1e-6 {
            return 0.0;
        }
        ((self.base_brier_ema - self.online_brier_ema) / self.base_brier_ema * 100.0)
            .clamp(-100.0, 100.0)
    }

    pub fn trust_ret_alpha(&self) -> f64 {
        if self.n_ret_realized < 48
            || !self.base_ret_mse_ema.is_finite()
            || !self.online_ret_mse_ema.is_finite()
            || self.base_ret_mse_ema <= 1e-9
        {
            return 0.0;
        }
        if self.online_ret_mse_ema < self.base_ret_mse_ema {
            let rel_gain = (self.base_ret_mse_ema - self.online_ret_mse_ema) / self.base_ret_mse_ema;
            (rel_gain / 0.08).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn ret_mse_gain_pct(&self) -> f64 {
        if self.n_ret_realized < 12 || self.base_ret_mse_ema <= 1e-9 {
            return 0.0;
        }
        ((self.base_ret_mse_ema - self.online_ret_mse_ema) / self.base_ret_mse_ema * 100.0)
            .clamp(-100.0, 100.0)
    }

    pub fn epi_trust_dd(&self) -> f64 {
        if self.epi_n_dd < 48 || !self.epi_base_brier_ema.is_finite() || !self.epi_brier_ema.is_finite() {
            return 0.0;
        }
        if self.epi_brier_ema < self.epi_base_brier_ema {
            ((self.epi_base_brier_ema - self.epi_brier_ema) / 0.015).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn epi_trust_ret(&self) -> f64 {
        if self.epi_n_ret < 48
            || !self.epi_base_ret_mse_ema.is_finite()
            || !self.epi_ret_mse_ema.is_finite()
            || self.epi_base_ret_mse_ema <= 1e-9
        {
            return 0.0;
        }
        if self.epi_ret_mse_ema < self.epi_base_ret_mse_ema {
            let rel_gain =
                (self.epi_base_ret_mse_ema - self.epi_ret_mse_ema) / self.epi_base_ret_mse_ema;
            (rel_gain / 0.08).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn query_episodic(&self, z_norm: &[f32]) -> Option<(f64, f64, usize)> {
        if self.episodic_entries.len() < 12 {
            return None;
        }
        let mut w_sum = 0.0f64;
        let mut dd_sum = 0.0f64;
        let mut ret_sum = 0.0f64;
        let mut matched = 0usize;
        for ep in &self.episodic_entries {
            let sim = cosine_sim_f32(z_norm, &ep.z_norm);
            if sim >= 0.78 {
                let w = ((sim - 0.75) * 4.0).powi(2).max(1e-4);
                w_sum += w;
                dd_sum += w * (ep.y_dd as f64);
                ret_sum += w * (ep.realized_ret_24h as f64);
                matched += 1;
            }
        }
        if matched >= 6 && w_sum > 1e-9 {
            Some((
                (dd_sum / w_sum).clamp(0.0, 1.0),
                (ret_sum / w_sum).clamp(-0.20, 0.20),
                matched,
            ))
        } else {
            None
        }
    }

    fn insert_episodic_diverse(&mut self, entry: EpisodicMemoryEntry) {
        const MAX_EPISODES: usize = 256;
        // Diversity-preserving reservoir: if an almost-identical state exists (cos > 0.96),
        // refresh it in-place rather than flooding memory with redundant consecutive hours.
        let mut best_idx: Option<usize> = None;
        let mut best_sim = 0.96f64;
        for (idx, ep) in self.episodic_entries.iter().enumerate() {
            let sim = cosine_sim_f32(&entry.z_norm, &ep.z_norm);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            if let Some(slot) = self.episodic_entries.get_mut(idx) {
                slot.realized_ret_24h = 0.5 * slot.realized_ret_24h + 0.5 * entry.realized_ret_24h;
                slot.realized_dd_24h = 0.5 * slot.realized_dd_24h + 0.5 * entry.realized_dd_24h;
                slot.y_dd = entry.y_dd;
            }
            return;
        }
        if self.episodic_entries.len() >= MAX_EPISODES {
            self.episodic_entries.pop_front();
        }
        self.episodic_entries.push_back(entry);
    }

    fn delta_ret_from_norm(&self, z_norm: &[f32]) -> f64 {
        let mut dot = 0.0;
        for (w, &z) in self.w_ret.iter().zip(z_norm.iter()) {
            dot += (*w) * (z as f64);
        }
        (self.bias_ret + dot).clamp(-0.04, 0.04)
    }

    fn normalize_latent(latent: &[f32], dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; dim];
        let mut sq = 0.0f64;
        let lim = latent.len().min(dim);
        for i in 0..lim {
            let v = if latent[i].is_finite() { latent[i] as f64 } else { 0.0 };
            sq += v * v;
        }
        let inv = 1.0 / (sq.sqrt() + 1.0);
        for i in 0..lim {
            let v = if latent[i].is_finite() { latent[i] as f64 } else { 0.0 };
            out[i] = (v * inv) as f32;
        }
        out
    }

    fn delta_logit_from_norm(&self, z_norm: &[f32]) -> f64 {
        let mut dot = 0.0;
        for (w, &z) in self.w_dd.iter().zip(z_norm.iter()) {
            dot += (*w) * (z as f64);
        }
        (self.bias_dd + dot).clamp(-0.75, 0.75)
    }

    /// Backward-compatible wrapper calibrating `(p_dd_24h, p_dd_7d)`.
    pub fn observe_and_calibrate_symbol(
        &mut self,
        sym: &str,
        latent: &[f32],
        base_p_dd_24h: f64,
        base_p_dd_7d: f64,
        bar_close: f64,
        bar_low: f64,
        vol_24h: f64,
    ) -> (f64, f64) {
        let (c24, c7d, _) = self.observe_and_calibrate_symbol_v5(
            sym,
            latent,
            base_p_dd_24h,
            base_p_dd_7d,
            0.0,
            bar_close,
            bar_low,
            vol_24h,
            0.0,
        );
        (c24, c7d)
    }

    /// Full CLA-1 continual update: realizes 24h-lagged drawdown + return outcomes, updates
    /// self-gated hazard head, surprise-accelerated fast-weight return adapter, and diversity-preserving
    /// episodic regime memory, returning calibrated `(p_dd_24h, p_dd_7d, q50_24h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_and_calibrate_symbol_v5(
        &mut self,
        sym: &str,
        latent: &[f32],
        base_p_dd_24h: f64,
        base_p_dd_7d: f64,
        base_q50_24h: f64,
        bar_close: f64,
        bar_low: f64,
        vol_24h: f64,
        surprise_z: f64,
    ) -> (f64, f64, f64) {
        let q50_clean = if base_q50_24h.is_finite() {
            base_q50_24h.clamp(-0.25, 0.25)
        } else {
            0.0
        };
        if !(bar_close.is_finite() && bar_close > 0.0) {
            return (
                base_p_dd_24h.clamp(0.0, 1.0),
                base_p_dd_7d.clamp(0.0, 1.0),
                q50_clean,
            );
        }
        let low_eff = if bar_low.is_finite() && bar_low > 0.0 {
            bar_low.min(bar_close)
        } else {
            bar_close
        };
        let dim = self.w_dd.len();
        if self.w_ret.len() != dim {
            self.w_ret = vec![0.0; dim];
        }
        let cur_seq = self.bar_seq;
        let surp_mult = 1.0 + 0.50 * surprise_z.clamp(0.0, 3.0);

        let mut realized: Vec<CalPendingSample> = Vec::new();
        {
            let q = self
                .pending_by_sym
                .entry(sym.to_string())
                .or_insert_with(|| VecDeque::with_capacity(28));
            for sample in q.iter_mut() {
                if low_eff < sample.min_close {
                    sample.min_close = low_eff;
                }
            }
            while let Some(front) = q.front() {
                if cur_seq.saturating_sub(front.bar_seq) >= 24 {
                    if let Some(s) = q.pop_front() {
                        realized.push(s);
                    }
                } else {
                    break;
                }
            }
        }

        for s in realized {
            let dd_real = (1.0 - s.min_close / s.entry_close.max(1e-12)).max(0.0);
            let thresh = (2.0 * s.vol_24h.max(1e-4) * 24.0_f64.sqrt()).clamp(0.03, 0.15);
            let y_dd = if dd_real >= thresh { 1.0 } else { 0.0 };
            let ret_real = ((bar_close / s.entry_close.max(1e-12)) - 1.0).clamp(-0.25, 0.25);

            // 1. Causal OOS evaluation of Episodic Regime Memory BEFORE inserting `s`
            if let Some((epi_dd, epi_ret, _)) = self.query_episodic(&s.z_norm) {
                let bb = (s.base_p_dd_24h - y_dd).powi(2);
                let eb = (epi_dd - y_dd).powi(2);
                if self.epi_n_dd == 0 {
                    self.epi_base_brier_ema = bb;
                    self.epi_brier_ema = eb;
                } else {
                    self.epi_base_brier_ema = 0.985 * self.epi_base_brier_ema + 0.015 * bb;
                    self.epi_brier_ema = 0.985 * self.epi_brier_ema + 0.015 * eb;
                }
                self.epi_n_dd = self.epi_n_dd.saturating_add(1);

                let br = (s.base_q50_24h - ret_real).powi(2);
                let er = (epi_ret - ret_real).powi(2);
                if self.epi_n_ret == 0 {
                    self.epi_base_ret_mse_ema = br;
                    self.epi_ret_mse_ema = er;
                } else {
                    self.epi_base_ret_mse_ema = 0.985 * self.epi_base_ret_mse_ema + 0.015 * br;
                    self.epi_ret_mse_ema = 0.985 * self.epi_ret_mse_ema + 0.015 * er;
                }
                self.epi_n_ret = self.epi_n_ret.saturating_add(1);
            }

            // 2. Causal OOS evaluation + update of Drawdown Hazard Head
            let dl = self.delta_logit_from_norm(&s.z_norm);
            let p_onl = sigmoid_f64(logit_clamped(s.base_p_dd_24h) + dl);
            let bb = (s.base_p_dd_24h - y_dd).powi(2);
            let ob = (p_onl - y_dd).powi(2);
            if self.n_realized == 0 {
                self.base_brier_ema = bb;
                self.online_brier_ema = ob;
            } else {
                self.base_brier_ema = 0.985 * self.base_brier_ema + 0.015 * bb;
                self.online_brier_ema = 0.985 * self.online_brier_ema + 0.015 * ob;
            }
            self.n_realized = self.n_realized.saturating_add(1);
            let grad = p_onl - y_dd;
            self.bias_dd = (self.bias_dd * 0.9985 - 0.015 * surp_mult * grad).clamp(-0.65, 0.65);
            let mut sq = 0.0;
            for (w, &zv) in self.w_dd.iter_mut().zip(s.z_norm.iter()) {
                *w = (*w) * 0.997 - 0.010 * surp_mult * grad * (zv as f64);
                sq += (*w) * (*w);
            }
            let norm = sq.sqrt();
            if norm > 0.50 && norm.is_finite() {
                let sc = 0.50 / norm;
                for w in &mut self.w_dd {
                    *w *= sc;
                }
            }

            // 3. Causal OOS evaluation + surprise-gated update of Fast-Weight Return Adapter
            let dr = self.delta_ret_from_norm(&s.z_norm);
            let ret_onl = (s.base_q50_24h + dr).clamp(-0.20, 0.20);
            let base_mse = (s.base_q50_24h - ret_real).powi(2);
            let onl_mse = (ret_onl - ret_real).powi(2);
            if self.n_ret_realized == 0 {
                self.base_ret_mse_ema = base_mse;
                self.online_ret_mse_ema = onl_mse;
            } else {
                self.base_ret_mse_ema = 0.985 * self.base_ret_mse_ema + 0.015 * base_mse;
                self.online_ret_mse_ema = 0.985 * self.online_ret_mse_ema + 0.015 * onl_mse;
            }
            self.n_ret_realized = self.n_ret_realized.saturating_add(1);
            let r_err = (ret_onl - ret_real).clamp(-0.10, 0.10);
            self.bias_ret = (self.bias_ret * 0.998 - 0.018 * surp_mult * r_err).clamp(-0.03, 0.03);
            let mut rsq = 0.0;
            for (w, &zv) in self.w_ret.iter_mut().zip(s.z_norm.iter()) {
                *w = (*w) * 0.996 - 0.015 * surp_mult * r_err * (zv as f64);
                rsq += (*w) * (*w);
            }
            let rnorm = rsq.sqrt();
            if rnorm > 0.25 && rnorm.is_finite() {
                let sc = 0.25 / rnorm;
                for w in &mut self.w_ret {
                    *w *= sc;
                }
            }

            // 4. Insert realized episode into diversity-preserving Episodic Regime Memory
            self.insert_episodic_diverse(EpisodicMemoryEntry {
                z_norm: s.z_norm,
                realized_ret_24h: ret_real as f32,
                realized_dd_24h: dd_real as f32,
                y_dd: if y_dd > 0.5 { 1 } else { 0 },
            });
        }

        let trust = self.trust_alpha();
        let trust_ret = self.trust_ret_alpha();
        let z_norm = Self::normalize_latent(latent, dim);
        let (mut cal24, mut cal7d) = if trust > 1e-6 {
            let dl = self.delta_logit_from_norm(&z_norm);
            (
                sigmoid_f64(logit_clamped(base_p_dd_24h) + trust * dl),
                sigmoid_f64(logit_clamped(base_p_dd_7d) + 0.5 * trust * dl),
            )
        } else {
            (base_p_dd_24h.clamp(0.0, 1.0), base_p_dd_7d.clamp(0.0, 1.0))
        };

        let mut cal_q50 = if trust_ret > 1e-6 {
            (q50_clean + trust_ret * self.delta_ret_from_norm(&z_norm)).clamp(-0.20, 0.20)
        } else {
            q50_clean
        };

        // Self-gated Episodic Regime Memory blend (only when OOS accuracy strictly beats frozen base)
        if let Some((epi_dd, epi_ret, _)) = self.query_episodic(&z_norm) {
            let et_dd = self.epi_trust_dd();
            if et_dd > 1e-6 {
                let blend = 0.35 * et_dd;
                cal24 = ((1.0 - blend) * cal24 + blend * epi_dd).clamp(0.0, 1.0);
                cal7d = ((1.0 - 0.5 * blend) * cal7d + (0.5 * blend) * epi_dd).clamp(0.0, 1.0);
            }
            let et_ret = self.epi_trust_ret();
            if et_ret > 1e-6 {
                let blend = 0.35 * et_ret;
                cal_q50 = ((1.0 - blend) * cal_q50 + blend * epi_ret).clamp(-0.20, 0.20);
            }
        }

        let q = self
            .pending_by_sym
            .entry(sym.to_string())
            .or_insert_with(|| VecDeque::with_capacity(28));
        q.push_back(CalPendingSample {
            bar_seq: cur_seq,
            z_norm,
            base_p_dd_24h: base_p_dd_24h.clamp(0.0, 1.0),
            base_q50_24h: q50_clean,
            entry_close: bar_close,
            min_close: low_eff,
            vol_24h: vol_24h.max(1e-4),
        });
        while q.len() > 32 {
            q.pop_front();
        }

        (cal24, cal7d, cal_q50)
    }

    pub fn advance_bar_clock(&mut self) {
        self.bar_seq = self.bar_seq.saturating_add(1);
    }

    pub fn validate_and_sanitize(&mut self, expected_dim: usize) -> bool {
        if !self.bias_dd.is_finite()
            || !self.base_brier_ema.is_finite()
            || !self.online_brier_ema.is_finite()
        {
            return false;
        }
        if self.w_dd.len() != expected_dim || self.w_dd.iter().any(|w| !w.is_finite()) {
            return false;
        }
        self.bias_dd = self.bias_dd.clamp(-0.65, 0.65);
        self.base_brier_ema = self.base_brier_ema.clamp(0.0, 1.0);
        self.online_brier_ema = self.online_brier_ema.clamp(0.0, 1.0);
        if self.w_ret.len() != expected_dim || self.w_ret.iter().any(|w| !w.is_finite()) {
            self.w_ret = vec![0.0; expected_dim];
            self.bias_ret = 0.0;
            self.n_ret_realized = 0;
        }
        if !self.bias_ret.is_finite() {
            self.bias_ret = 0.0;
        }
        self.bias_ret = self.bias_ret.clamp(-0.03, 0.03);
        if !self.base_ret_mse_ema.is_finite() || self.base_ret_mse_ema <= 0.0 {
            self.base_ret_mse_ema = 0.0025;
        }
        if !self.online_ret_mse_ema.is_finite() || self.online_ret_mse_ema <= 0.0 {
            self.online_ret_mse_ema = 0.0025;
        }
        self.episodic_entries
            .retain(|e| e.z_norm.len() == expected_dim && e.realized_ret_24h.is_finite() && e.realized_dd_24h.is_finite());
        while self.episodic_entries.len() > 256 {
            self.episodic_entries.pop_front();
        }
        true
    }
}

/// Strictly causal Online Fixed-Share Discounted Hedge meta-learner over 5 universal orthogonal
/// stance experts, accelerated dynamically by live StepJEPA Latent Surprise (`||z1_{t-24} - z0_t||`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineStepJepaMetaLearner {
    pub pi: [f64; 5],
    pub expert_equity: [f64; 5],
    pub expert_peak: [f64; 5],
    pub expert_dd: [f64; 5],
    pub last_expert_weights: [HashMap<String, f64>; 5],
    pub last_closes: HashMap<String, f64>,
    pub smooth24: [DrawdownHazardSmoother; 5],
    pub smooth7d: [DrawdownHazardSmoother; 5],
    pub latent_pred_queue: HashMap<String, VecDeque<Vec<f32>>>,
    pub surprise_ema_mean: f64,
    pub surprise_ema_var: f64,
    pub surprise_init: bool,
    pub last_surprise_z: f64,
    pub last_avg_depth: f64,
    pub latest_step_trace: Vec<StepReasoningEntry>,
    #[serde(default)]
    pub calibrator: OnlineResidualCalibrator,
    #[serde(default = "default_expert_rebal")]
    pub expert_bars_since_rebal: [usize; 5],
    #[serde(default)]
    pub expert_peak_close: [HashMap<String, f64>; 5],
    #[serde(default)]
    pub expert_entry_close: [HashMap<String, f64>; 5],
    #[serde(default)]
    pub symbol_eligibility: HashMap<String, f64>,
}

fn default_expert_rebal() -> [usize; 5] {
    [1000; 5]
}

impl Default for OnlineStepJepaMetaLearner {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineStepJepaMetaLearner {
    pub fn new() -> Self {
        Self {
            pi: [0.2; 5],
            expert_equity: [1.0; 5],
            expert_peak: [1.0; 5],
            expert_dd: [0.0; 5],
            last_expert_weights: Default::default(),
            last_closes: HashMap::new(),
            smooth24: [
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
            ],
            smooth7d: [
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
                DrawdownHazardSmoother::new(),
            ],
            latent_pred_queue: HashMap::new(),
            surprise_ema_mean: 0.0,
            surprise_ema_var: 0.04,
            surprise_init: false,
            last_surprise_z: 0.0,
            last_avg_depth: 1.0,
            latest_step_trace: Vec::new(),
            calibrator: OnlineResidualCalibrator::new(48),
            expert_bars_since_rebal: default_expert_rebal(),
            expert_peak_close: Default::default(),
            expert_entry_close: Default::default(),
            symbol_eligibility: HashMap::new(),
        }
    }

    pub fn decay_eligibility(&mut self) {
        for v in self.symbol_eligibility.values_mut() {
            *v *= 0.96;
        }
        self.symbol_eligibility.retain(|_, v| v.abs() > 1e-4);
    }

    pub fn record_trade_eligibility(&mut self, sym: &str, realized_ret: f64) {
        if !realized_ret.is_finite() {
            return;
        }
        let e = self.symbol_eligibility.entry(sym.to_string()).or_insert(0.0);
        *e = (*e + realized_ret.clamp(-0.15, 0.15)).clamp(-0.15, 0.15);
    }

    pub fn expert_algos(base: &AllocationAlgorithm) -> [Option<(AllocationAlgorithm, f64)>; 5] {
        let b = base.clamped();
        let mut e1 = b;
        e1.lambda_dd = 1.50;
        e1.top_k = 6;
        e1.trend_floor = 0.25;
        e1.tau_tilt = 0.15;
        e1.vol_scale_power = 2.0;

        let mut e2 = b;
        e2.lambda_dd = 1.00;
        e2.top_k = 6;
        e2.trend_floor = 0.0;
        e2.tau_tilt = 0.18;
        e2.vol_scale_power = 2.0;

        let mut e3 = b;
        e3.lambda_dd = 0.45;
        e3.top_k = 4;
        e3.trend_floor = 0.0;
        e3.tau_tilt = 0.28;
        e3.vol_scale_power = 1.5;

        let mut e4 = b;
        e4.lambda_dd = 0.65;
        e4.top_k = 4;
        e4.trend_floor = -0.35;
        e4.tau_tilt = 0.22;
        e4.vol_scale_power = 1.5;
        e4.rebalance_cadence_h = 24;
        e4.trailing_stop_vol_mult = 2.0;

        [None, Some((e1, 0.55)), Some((e2, 0.85)), Some((e3, 0.95)), Some((e4, 0.45))]
    }

    pub fn dominant_and_demoted(&self) -> (String, String) {
        let mut best_i = 0usize;
        let mut worst_i = 0usize;
        for i in 1..5 {
            if self.pi[i] > self.pi[best_i] {
                best_i = i;
            }
            if self.pi[i] < self.pi[worst_i] {
                worst_i = i;
            }
        }
        (
            format!("{} ({:.0}%)", ONLINE_STANCE_NAMES[best_i], self.pi[best_i] * 100.0),
            format!("{} ({:.0}%)", ONLINE_STANCE_NAMES[worst_i], self.pi[worst_i] * 100.0),
        )
    }

    /// Updates causal StepJEPA surprise from 24-bar lagged `step_1_latent` vs realized `latent`.
    pub fn observe_latent_step(
        &mut self,
        symbols: &[String],
        preds: &HashMap<String, ArasCorePrediction>,
    ) {
        let mut surp_sum = 0.0;
        let mut surp_cnt = 0usize;
        let mut depth_sum = 0.0;
        let mut depth_cnt = 0usize;
        let mut lead_trace: Option<Vec<StepReasoningEntry>> = None;

        for sym in symbols {
            if let Some(p) = preds.get(sym) {
                depth_sum += p.reasoning_steps_used.max(1) as f64;
                depth_cnt += 1;
                if (lead_trace.is_none() || sym == "BTCUSDT") && !p.step_trace.is_empty() {
                    lead_trace = Some(p.step_trace.clone());
                }
                let q = self
                    .latent_pred_queue
                    .entry(sym.clone())
                    .or_insert_with(|| VecDeque::with_capacity(26));
                if q.len() >= 24 {
                    if let Some(pred_24_ago) = q.pop_front() {
                        if pred_24_ago.len() == p.latent.len() && !p.latent.is_empty() {
                            let mse: f64 = pred_24_ago
                                .iter()
                                .zip(p.latent.iter())
                                .map(|(a, b)| {
                                    let d = (*a as f64) - (*b as f64);
                                    d * d
                                })
                                .sum::<f64>()
                                / (p.latent.len() as f64);
                            surp_sum += mse.sqrt();
                            surp_cnt += 1;
                        }
                    }
                }
                if !p.step_1_latent.is_empty() {
                    q.push_back(p.step_1_latent.clone());
                }
            }
        }
        if depth_cnt > 0 {
            self.last_avg_depth = depth_sum / (depth_cnt as f64);
        }
        if let Some(tr) = lead_trace {
            self.latest_step_trace = tr;
        }
        if surp_cnt > 0 {
            let surp_raw = surp_sum / (surp_cnt as f64);
            if !self.surprise_init && surp_raw > 1e-8 {
                self.surprise_ema_mean = surp_raw;
                self.surprise_ema_var = (0.25 * surp_raw).powi(2).max(0.01);
                self.surprise_init = true;
                self.last_surprise_z = 0.0;
            } else if self.surprise_init {
                self.last_surprise_z = (surp_raw - self.surprise_ema_mean)
                    / self.surprise_ema_var.max(1e-6).sqrt();
                let a = 1.0 / 168.0;
                let diff = surp_raw - self.surprise_ema_mean;
                self.surprise_ema_mean += a * diff;
                self.surprise_ema_var = (1.0 - a) * self.surprise_ema_var + a * diff * diff;
            }
        }
    }

    /// Realizes causal `t-1 -> t` net returns for each shadow expert and updates `pi` via Fixed-Share Hedge.
    pub fn update_from_realized_closes(
        &mut self,
        cur_closes: &HashMap<String, f64>,
        next_expert_weights: &[HashMap<String, f64>; 5],
        fee_one_side: f64,
    ) {
        if !self.last_closes.is_empty() {
            let surp_pos = self.last_surprise_z.clamp(0.0, 3.0);
            let eta_t = 20.0 * (1.0 + 0.50 * surp_pos);
            let gamma_t = 0.9975 - 0.0020 * (surp_pos / 3.0);
            let alpha_share = 0.0035 + 0.0025 * (surp_pos / 3.0);

            let mut log_w = [0.0f64; 5];
            let mut max_lw = f64::NEG_INFINITY;
            for ei in 0..5 {
                let prev_w = &self.last_expert_weights[ei];
                let next_w = &next_expert_weights[ei];
                let mut gross = 0.0;
                let mut turn = 0.0;
                for (sym, &pw) in prev_w {
                    if let (Some(&c0), Some(&c1)) = (self.last_closes.get(sym), cur_closes.get(sym)) {
                        if c0 > 1e-12 && c1 > 1e-12 {
                            gross += pw * ((c1 / c0) - 1.0);
                        }
                    }
                    let nw = next_w.get(sym).copied().unwrap_or(0.0);
                    turn += (nw - pw).abs();
                }
                for (sym, &nw) in next_w {
                    if !prev_w.contains_key(sym) {
                        turn += nw.abs();
                    }
                }
                let r_e = gross - turn * (fee_one_side + 0.0002);
                self.expert_equity[ei] *= (1.0 + r_e).max(0.01);
                if self.expert_equity[ei] > self.expert_peak[ei] {
                    self.expert_peak[ei] = self.expert_equity[ei];
                }
                let new_dd = (1.0 - self.expert_equity[ei] / self.expert_peak[ei].max(1e-9)).max(0.0);
                let dd_inc = (new_dd - self.expert_dd[ei]).max(0.0);
                self.expert_dd[ei] = new_dd;
                let util = (r_e - 0.25 * dd_inc).clamp(-0.08, 0.08);
                log_w[ei] = self.pi[ei].max(1e-12).ln() * gamma_t + eta_t * util;
                if log_w[ei] > max_lw {
                    max_lw = log_w[ei];
                }
            }
            let mut sum_p = 0.0;
            let mut p_tilde = [0.0f64; 5];
            for ei in 0..5 {
                p_tilde[ei] = (log_w[ei] - max_lw).exp();
                sum_p += p_tilde[ei];
            }
            if sum_p > 1e-12 {
                for ei in 0..5 {
                    let norm = p_tilde[ei] / sum_p;
                    self.pi[ei] = (1.0 - alpha_share) * norm + (alpha_share / 5.0);
                }
            }
        }
        self.last_expert_weights = next_expert_weights.clone();
        self.last_closes = cur_closes.clone();
    }
}

/// Per-symbol allocation decision with forecast diagnostics and human-readable rationale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreSymbolDecision {
    pub symbol: String,
    pub current_weight: f64,
    pub raw_target_weight: f64,
    pub executable_weight: f64,
    pub trade_delta: f64,
    pub should_trade: bool,
    pub blocked_reason: Option<String>,
    pub q50_24h: f64,
    pub q10_24h: f64,
    pub q90_24h: f64,
    pub p_dd_24h: f64,
    pub relative_strength_rank: f64,
    pub realized_vol_24h: f64,
    pub spread_bps: f64,
    pub rationale: String,
}

/// Complete portfolio allocation output of one `ArasCoreEngine::step_and_allocate` call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArasCoreAllocationDecision {
    pub trained: bool,
    pub generation: u32,
    pub exposure_governor: f64,
    pub cash_weight: f64,
    pub free_cash_frac: f64,
    pub market_dd_hazard_raw: f64,
    pub market_dd_hazard_ema: f64,
    pub market_dd_hazard_effective: f64,
    pub predicted_regime: MarketRegime,
    pub regime_probs: [f64; 4],
    pub target_weights: HashMap<String, f64>,
    pub rationales: HashMap<String, String>,
    pub decisions: Vec<ArasCoreSymbolDecision>,
    pub executable_trades: Vec<ArasCoreSymbolDecision>,
    pub status: ArasCoreStatusView,
}

/// Stateful runtime engine wrapping unified `ArasCoreWeights`, per-symbol causal features,
/// asymmetric EMA hazard smoothing, probation tracking, falsified ledger, and live telemetry.
#[derive(Debug, Clone)]
pub struct ArasCoreEngine {
    pub weights: ArasCoreWeights,
    pub live_path: Option<PathBuf>,
    pub seed_path: Option<PathBuf>,
    pub used_fallback: bool,
    pub weights_crc32c_hex: String,
    pub hazard_smoother: DrawdownHazardSmoother,
    pub hazard_smoother_7d: DrawdownHazardSmoother,
    pub probation: ProbationTracker,
    pub falsified_ledger: FalsifiedLedger,
    pub latest_weakness_map: Option<WeaknessMap>,
    pub last_evolution_summary: Option<String>,
    pub latest_status: ArasCoreStatusView,
    extractor: Option<CausalFeatureExtractor>,
    extractor_symbols: Vec<String>,
    bar_history: HashMap<String, Vec<Bar>>,
    last_step_time_ms: Option<i64>,
    rec_states: HashMap<String, ArasCoreRecurrentState>,
    latest_features: HashMap<String, sbta_features::SymbolFeatureRow>,
    latest_predictions: HashMap<String, ArasCorePrediction>,
    bars_held: HashMap<String, usize>,
    bars_since_exit: HashMap<String, usize>,
    peak_close: HashMap<String, f64>,
    entry_close: HashMap<String, f64>,
    profit_trimmed: HashSet<String>,
    bars_since_rebalance: usize,
    candidate_smoother: DrawdownHazardSmoother,
    candidate_smoother_7d: DrawdownHazardSmoother,
    pub online_meta: OnlineStepJepaMetaLearner,
}

impl ArasCoreEngine {
    /// Losslessly loads verified `ARASCOR1` weights from `live_path` (with `.prev` CRC32C fallback),
    /// falling back to `seed_path` (with `.prev` fallback) and finally to an explicitly marked
    /// untrained state (`trained = false`) if neither file is valid.
    pub fn load_or_init(live_path: &Path, seed_path: Option<&Path>) -> Self {
        let (weights, used_fallback) = match load_aras_core_with_fallback(live_path) {
            Ok((w, fb)) => (w, fb),
            Err(_) => {
                let from_seed = seed_path.and_then(|sp| load_aras_core_with_fallback(sp).ok());
                match from_seed {
                    Some((w, fb)) => (w, fb),
                    None => (
                        ArasCoreWeights::new_untrained(ArasCoreConfig::default(), 42),
                        false,
                    ),
                }
            }
        };
        Self::from_weights(
            weights,
            Some(live_path.to_path_buf()),
            seed_path.map(Path::to_path_buf),
            used_fallback,
        )
    }

    /// Constructs an `ArasCoreEngine` directly from in-memory `ArasCoreWeights`.
    pub fn from_weights(
        weights: ArasCoreWeights,
        live_path: Option<PathBuf>,
        seed_path: Option<PathBuf>,
        used_fallback: bool,
    ) -> Self {
        let crc_hex = compute_weights_crc32c_hex(&weights);
        let probation = ProbationTracker::new(weights.generation, weights.algorithm);
        let mut online_meta = OnlineStepJepaMetaLearner::new();
        online_meta.calibrator = OnlineResidualCalibrator::new(weights.cfg.d_latent);
        let status = Self::build_status_view(
            &weights,
            &DrawdownHazardSmoother::new(),
            1.0,
            MarketRegime::MeanRevert,
            [0.25; 4],
            &probation,
            None,
            None,
            &crc_hex,
            &online_meta,
            0,
        );
        Self {
            weights,
            live_path,
            seed_path,
            used_fallback,
            weights_crc32c_hex: crc_hex,
            hazard_smoother: DrawdownHazardSmoother::new(),
            hazard_smoother_7d: DrawdownHazardSmoother::new(),
            probation,
            falsified_ledger: FalsifiedLedger::default(),
            latest_weakness_map: None,
            last_evolution_summary: None,
            latest_status: status,
            extractor: None,
            extractor_symbols: Vec::new(),
            bar_history: HashMap::new(),
            last_step_time_ms: None,
            rec_states: HashMap::new(),
            latest_features: HashMap::new(),
            latest_predictions: HashMap::new(),
            bars_held: HashMap::new(),
            bars_since_exit: HashMap::new(),
            peak_close: HashMap::new(),
            entry_close: HashMap::new(),
            profit_trimmed: HashSet::new(),
            bars_since_rebalance: usize::MAX / 2,
            candidate_smoother: DrawdownHazardSmoother::new(),
            candidate_smoother_7d: DrawdownHazardSmoother::new(),
            online_meta,
        }
    }

    pub fn is_trained(&self) -> bool {
        self.weights.is_trained
    }

    pub fn status_view(&self) -> ArasCoreStatusView {
        self.latest_status.clone()
    }

    /// Atomically persists current weights to `self.live_path` with `.prev` generation rotation.
    pub fn save_live(&self) -> Result<usize, String> {
        let path = self
            .live_path
            .as_deref()
            .ok_or_else(|| "ArasCoreEngine has no configured live_path".to_string())?;
        save_aras_core_atomic(&self.weights, path)
    }

    /// Exports persistent online meta-learner + self-gated residual calibrator state to JSON
    /// so live stance weights and online calibration survive app restarts and updates.
    pub fn export_online_state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.online_meta)
            .map_err(|e| format!("failed serializing Aras Core online state: {e}"))
    }

    /// Restores persistent online meta-learner + calibrator state from JSON (fail-closed validation).
    pub fn import_online_state_json(&mut self, raw: &str) -> Result<(), String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let mut parsed: OnlineStepJepaMetaLearner = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid Aras Core online state JSON: {e}"))?;
        let sum_pi: f64 = parsed.pi.iter().copied().sum();
        if parsed.pi.iter().any(|x| !x.is_finite() || *x < 0.0) || !(0.95..=1.05).contains(&sum_pi) {
            return Err("corrupted online stance simplex pi".to_string());
        }
        for p in &mut parsed.pi {
            *p /= sum_pi;
        }
        if !parsed.calibrator.validate_and_sanitize(self.weights.cfg.d_latent) {
            parsed.calibrator = OnlineResidualCalibrator::new(self.weights.cfg.d_latent);
        }
        self.online_meta = parsed;
        self.latest_status.online_stance_weights = self.online_meta.pi;
        let (dom, dem) = self.online_meta.dominant_and_demoted();
        self.latest_status.dominant_stance = dom;
        self.latest_status.demoted_weakness_stance = dem;
        self.latest_status.online_cal_samples = self.online_meta.calibrator.n_realized;
        self.latest_status.online_cal_trust_pct =
            (self.online_meta.calibrator.trust_alpha() * 100.0 * 10.0).round() / 10.0;
        self.latest_status.online_cal_brier_gain_pct =
            (self.online_meta.calibrator.brier_gain_pct() * 10.0).round() / 10.0;
        Ok(())
    }

    /// Records the latest `WeaknessMap` and evolution summary for UI/status reporting.
    pub fn record_evolution_outcome(&mut self, weakness_map: WeaknessMap, summary: String) {
        self.latest_weakness_map = Some(weakness_map);
        self.last_evolution_summary = Some(summary);
        self.weights_crc32c_hex = compute_weights_crc32c_hex(&self.weights);
        self.latest_status = Self::build_status_view(
            &self.weights,
            &self.hazard_smoother,
            self.latest_status.exposure_governor_pct / 100.0,
            MarketRegime::from_index(
                self.latest_status
                    .regime_probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(1),
            ),
            self.latest_status.regime_probs,
            &self.probation,
            self.latest_weakness_map.as_ref(),
            self.last_evolution_summary.as_deref(),
            &self.weights_crc32c_hex,
            &self.online_meta,
            self.latest_status.active_capital_slots,
        );
    }

    /// Advances causal features & recurrent memory on any newly arrived bars, updates asymmetric
    /// EMA hazard smoothing, and computes the unified target allocation plan respecting `user_caps`
    /// and optional `news_caution_cap`.
    pub fn step_and_allocate(
        &mut self,
        bars_by_sym: &HashMap<String, Vec<Bar>>,
        current_weights: &HashMap<String, f64>,
        free_cash_frac: f64,
        user_caps: &HardRiskConstraints,
        news_caution_cap: Option<f64>,
    ) -> ArasCoreAllocationDecision {
        self.step_and_allocate_with_eligibility(
            bars_by_sym,
            current_weights,
            free_cash_frac,
            user_caps,
            news_caution_cap,
            None,
            None,
        )
    }

    /// Same as `step_and_allocate`, with optional per-symbol `shariah_green` and `managed_allowed`
    /// hard filter maps (defaults to `true` when omitted).
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_allocate_with_eligibility(
        &mut self,
        bars_by_sym: &HashMap<String, Vec<Bar>>,
        current_weights: &HashMap<String, f64>,
        free_cash_frac: f64,
        user_caps: &HardRiskConstraints,
        news_caution_cap: Option<f64>,
        shariah_green: Option<&HashMap<String, bool>>,
        managed_allowed: Option<&HashMap<String, bool>>,
    ) -> ArasCoreAllocationDecision {
        // 1. Merge new bars per symbol cleanly (deduplicated & chronological, capped at 1000 bars).
        let mut sym_set: HashSet<String> = HashSet::new();
        for k in bars_by_sym.keys() {
            sym_set.insert(k.clone());
        }
        for k in current_weights.keys() {
            sym_set.insert(k.clone());
        }
        let mut symbols: Vec<String> = sym_set.into_iter().collect();
        symbols.sort();

        for (sym, incoming) in bars_by_sym {
            if incoming.is_empty() {
                continue;
            }
            let hist = self.bar_history.entry(sym.clone()).or_default();
            let mut by_ts: HashMap<i64, Bar> = hist.iter().map(|b| (b.open_time_ms, *b)).collect();
            for &b in incoming {
                if b.open > 0.0 && b.high > 0.0 && b.low > 0.0 && b.close > 0.0 {
                    by_ts.insert(b.open_time_ms, b);
                }
            }
            let mut merged: Vec<Bar> = by_ts.into_values().collect();
            merged.sort_by_key(|b| b.open_time_ms);
            if merged.len() > 1200 {
                let drop_n = merged.len() - 1200;
                merged.drain(0..drop_n);
            }
            *hist = merged;
        }

        // 2. If universe changed, rebuild extractor and replay merged history causally.
        if symbols != self.extractor_symbols {
            self.extractor = Some(CausalFeatureExtractor::new(&symbols, FeatureConfig::default()));
            self.extractor_symbols = symbols.clone();
            self.last_step_time_ms = None;
            self.rec_states.clear();
            self.latest_features.clear();
            self.latest_predictions.clear();
            self.hazard_smoother.reset();
            self.hazard_smoother_7d.reset();
            self.candidate_smoother.reset();
            self.candidate_smoother_7d.reset();
            self.bars_since_rebalance = usize::MAX / 2;
        }

        // 3. Collect strictly new timestamps across the merged bar history and advance causally.
        let last_ts = self.last_step_time_ms.unwrap_or(i64::MIN);
        let mut new_ts_set: HashSet<i64> = HashSet::new();
        for sym in &symbols {
            if let Some(hist) = self.bar_history.get(sym) {
                for b in hist {
                    if b.open_time_ms > last_ts {
                        new_ts_set.insert(b.open_time_ms);
                    }
                }
            }
        }
        let mut new_timestamps: Vec<i64> = new_ts_set.into_iter().collect();
        new_timestamps.sort_unstable();

        // Build per-symbol timestamp lookup maps only for the new timestamps.
        let mut sym_lookup: Vec<HashMap<i64, Bar>> = Vec::with_capacity(symbols.len());
        if !new_timestamps.is_empty() {
            for sym in &symbols {
                let mut m = HashMap::new();
                if let Some(hist) = self.bar_history.get(sym) {
                    for &b in hist {
                        if b.open_time_ms > last_ts {
                            m.insert(b.open_time_ms, b);
                        }
                    }
                }
                sym_lookup.push(m);
            }
        }

        let algo = self.weights.algorithm.clamped();
        let active_cand_algo = match &self.probation.state {
            ProbationState::ActiveProbation { candidate, .. } => Some(candidate.candidate_algo.clamped()),
            _ => None,
        };

        // Precompute effective constraints (used both for shadow expert stepping and final allocation).
        let mut eff_constraints = *user_caps;
        let news_cap_clamped = news_caution_cap.map(|c| c.clamp(0.0, 1.0));
        if let Some(cap) = news_cap_clamped {
            eff_constraints.user_reserve_floor = eff_constraints
                .user_reserve_floor
                .clamp(0.0, 0.99)
                .max(1.0 - cap);
        }

        let mut latest_regime_probs = self.latest_status.regime_probs;
        let mut latest_regime = MarketRegime::from_index(
            latest_regime_probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(1),
        );

        let n_new_bars = new_timestamps.len();
        let expert_specs_loop = OnlineStepJepaMetaLearner::expert_algos(&algo);
        for ts in new_timestamps {
            let mut row: Vec<Option<Bar>> = Vec::with_capacity(symbols.len());
            let mut holding: Vec<HoldingContext> = Vec::with_capacity(symbols.len());
            for (i, sym) in symbols.iter().enumerate() {
                row.push(sym_lookup[i].get(&ts).copied());
                let cur_w = current_weights.get(sym).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let held_bars = self.bars_held.get(sym).copied().unwrap_or(0);
                holding.push(HoldingContext {
                    managed_weight: cur_w,
                    bars_held: held_bars as f64,
                    unrealized_pnl_sigma: 0.0,
                });
            }

            let step_out = match self.extractor.as_mut() {
                Some(ext) => ext.step(ts, &row, &holding).ok(),
                None => None,
            };
            self.last_step_time_ms = Some(ts);

            if let Some(step) = step_out {
                self.online_meta.calibrator.advance_bar_clock();
                self.online_meta.decay_eligibility();
                let mut dd24_sum = 0.0;
                let mut dd7d_sum = 0.0;
                let mut dd_cnt = 0usize;
                let mut reg_votes = [0.0f64; 4];

                for (i, sym) in symbols.iter().enumerate() {
                    if let Some(fr) = step.rows[i] {
                        let rec = self
                            .rec_states
                            .entry(sym.clone())
                            .or_insert_with(|| ArasCoreRecurrentState::new(&self.weights.cfg));
                        let inp = fr.model_input_sized(self.weights.cfg.d_in);
                        if let Ok(mut pred) = self.weights.forward_step(&inp, rec) {
                            if self.weights.is_v4() {
                                if let Some(b) = row[i] {
                                    let (cal24, cal7d, cal_q50) = self
                                        .online_meta
                                        .calibrator
                                        .observe_and_calibrate_symbol_v5(
                                            sym,
                                            &pred.latent,
                                            pred.drawdown_hazard.p_dd_24h,
                                            pred.drawdown_hazard.p_dd_7d,
                                            pred.quantiles.q50_24h,
                                            b.close,
                                            b.low,
                                            fr.raw[sbta_features::F_PARK_VOL_24H].max(1e-4),
                                            self.online_meta.last_surprise_z,
                                        );
                                    pred.drawdown_hazard.p_dd_24h = cal24;
                                    pred.drawdown_hazard.p_dd_7d = cal7d;
                                    pred.quantiles.q50_24h = cal_q50;
                                }
                            }
                            dd24_sum += pred.drawdown_hazard.p_dd_24h;
                            dd7d_sum += pred.drawdown_hazard.p_dd_7d;
                            dd_cnt += 1;
                            for r in 0..4 {
                                reg_votes[r] += pred.regime_probs[r];
                            }
                            self.latest_features.insert(sym.clone(), fr);
                            self.latest_predictions.insert(sym.clone(), pred);
                        }
                    }
                    // Track hold duration, entry/peak closes, profit-trim wave, and causal eligibility.
                    let cur_w = current_weights.get(sym).copied().unwrap_or(0.0);
                    let bar_close = row[i].map(|b| b.close).unwrap_or(0.0);
                    if cur_w > 1e-6 {
                        let e = self.bars_held.entry(sym.clone()).or_insert(0);
                        *e = e.saturating_add(1);
                        self.bars_since_exit.insert(sym.clone(), usize::MAX / 2);
                        if bar_close > 0.0 {
                            self.entry_close.entry(sym.clone()).or_insert(bar_close);
                            let pk = self.peak_close.entry(sym.clone()).or_insert(bar_close);
                            if bar_close > *pk {
                                // Clear profit-trim flag if coin breaks >= 5% above prior peak
                                if self.profit_trimmed.contains(sym) && bar_close > (*pk) * 1.05 {
                                    self.profit_trimmed.remove(sym);
                                }
                                *pk = bar_close;
                            }
                        }
                    } else {
                        if let Some(entry_px) = self.entry_close.remove(sym) {
                            if bar_close > 0.0 && entry_px > 0.0 {
                                let trade_ret = (bar_close / entry_px) - 1.0;
                                self.online_meta.record_trade_eligibility(sym, trade_ret);
                            }
                        }
                        self.bars_held.insert(sym.clone(), 0);
                        self.peak_close.remove(sym);
                        self.profit_trimmed.remove(sym);
                        let e = self
                            .bars_since_exit
                            .entry(sym.clone())
                            .or_insert(usize::MAX / 2);
                        *e = e.saturating_add(1);
                    }
                }

                if dd_cnt > 0 {
                    let raw_p_dd_24 = (dd24_sum / dd_cnt as f64).clamp(0.0, 1.0);
                    let raw_p_dd_7d = (dd7d_sum / dd_cnt as f64).clamp(0.0, 1.0);
                    let _ = self.hazard_smoother.update(raw_p_dd_24, &algo);
                    let _ = self.hazard_smoother_7d.update(raw_p_dd_7d, &algo);
                    self.online_meta
                        .observe_latent_step(&symbols, &self.latest_predictions);
                    if let Some(ref cand_algo) = active_cand_algo {
                        let _ = self.candidate_smoother.update(raw_p_dd_24, cand_algo);
                        let _ = self.candidate_smoother_7d.update(raw_p_dd_7d, cand_algo);
                    }
                    let inv = 1.0 / dd_cnt as f64;
                    let mut best_r = 0usize;
                    for r in 0..4 {
                        latest_regime_probs[r] = reg_votes[r] * inv;
                        if latest_regime_probs[r] > latest_regime_probs[best_r] {
                            best_r = r;
                        }
                    }
                    latest_regime = MarketRegime::from_index(best_r);

                    // True per-expert causal shadow stepping on EVERY bar (zero fake churn, works during hydration!)
                    if self.weights.is_v4() {
                        let mut bar_closes = HashMap::with_capacity(symbols.len());
                        for (i, sym) in symbols.iter().enumerate() {
                            if let Some(b) = row[i] {
                                if b.close > 0.0 {
                                    bar_closes.insert(sym.clone(), b.close);
                                }
                            }
                        }
                        let bar_raw_dd = raw_p_dd_24.max(raw_p_dd_7d);
                        let mut next_exp_maps: [HashMap<String, f64>; 5] = Default::default();
                        for ei in 1..5 {
                            if let Some((ealgo, max_inv)) = expert_specs_loop[ei] {
                                self.online_meta.expert_bars_since_rebal[ei] =
                                    self.online_meta.expert_bars_since_rebal[ei].saturating_add(1);
                                let e_is_rebal = ealgo.rebalance_cadence_h <= 1
                                    || self.online_meta.expert_bars_since_rebal[ei] >= ealgo.rebalance_cadence_h;
                                let (_, _, e24) = self.online_meta.smooth24[ei].update(bar_raw_dd, &ealgo);
                                let (_, _, e7d) = self.online_meta.smooth7d[ei].update(bar_raw_dd, &ealgo);
                                let eff_e = e24.max(e7d);
                                let mut ec = eff_constraints;
                                ec.user_reserve_floor =
                                    ec.user_reserve_floor.max((1.0 - max_inv).clamp(0.05, 0.95));

                                let mut e_inputs = Vec::with_capacity(symbols.len());
                                for sym in &symbols {
                                    let is_green = shariah_green
                                        .and_then(|m| m.get(sym).copied())
                                        .unwrap_or(true);
                                    let is_managed = managed_allowed
                                        .and_then(|m| m.get(sym).copied())
                                        .unwrap_or(true);
                                    let ew = self.online_meta.last_expert_weights[ei]
                                        .get(sym)
                                        .copied()
                                        .unwrap_or(0.0);
                                    let px = bar_closes.get(sym).copied().unwrap_or(0.0);
                                    let (e_trail_dd, e_unreal) = if ew > 1e-6 && px > 0.0 {
                                        let epk = self.online_meta.expert_peak_close[ei]
                                            .entry(sym.clone())
                                            .or_insert(px);
                                        if px > *epk {
                                            *epk = px;
                                        }
                                        let eent = *self.online_meta.expert_entry_close[ei]
                                            .entry(sym.clone())
                                            .or_insert(px);
                                        (
                                            (1.0 - px / (*epk).max(1e-12)).max(0.0),
                                            (px / eent.max(1e-12)) - 1.0,
                                        )
                                    } else {
                                        self.online_meta.expert_peak_close[ei].remove(sym);
                                        self.online_meta.expert_entry_close[ei].remove(sym);
                                        (0.0, 0.0)
                                    };
                                    let elig_s = self
                                        .online_meta
                                        .symbol_eligibility
                                        .get(sym)
                                        .copied()
                                        .unwrap_or(0.0);
                                    if let (Some(fr), Some(pred)) = (
                                        self.latest_features.get(sym),
                                        self.latest_predictions.get(sym),
                                    ) {
                                        let (trend_score, xs_rs_blend, q50_eff, neural_leader) =
                                            compute_symbol_trend_and_rs(fr, pred, self.weights.is_trained);
                                        let v24 = fr.raw[sbta_features::F_PARK_VOL_24H].max(1e-4);
                                        let daily_vol = (v24 * 24.0_f64.sqrt()).max(0.015);
                                        let r24_norm = (fr.raw[sbta_features::F_RET_24H] / daily_vol).clamp(-2.5, 2.5);
                                        let short_tr = 0.65 * fr.raw[sbta_features::F_TSMOM_7D] + 0.35 * r24_norm;
                                        e_inputs.push(SymbolAllocationInput {
                                            symbol: sym.clone(),
                                            shariah_green: is_green,
                                            managed_allowed: is_managed,
                                            realized_vol_24h: v24,
                                            realized_vol_30d: fr.vol_30d.max(1e-4),
                                            spread_est: fr.raw[sbta_features::F_AR_SPREAD].max(0.0002),
                                            current_weight: ew,
                                            bars_held: if ew > 1e-6 { 24 } else { 0 },
                                            bars_since_exit: 100,
                                            ret_1h_z: fr.z[sbta_features::F_RET_1H],
                                            xs_rs_rank_24h: fr.raw[sbta_features::F_XS_RANK_24H],
                                            xs_rs_blend,
                                            trend_score,
                                            q50_expected_ret: q50_eff,
                                            model_rs_rank: neural_leader,
                                            p_dd_24h: pred.drawdown_hazard.p_dd_24h,
                                            p_dd_7d: pred.drawdown_hazard.p_dd_7d,
                                            trailing_dd_from_peak: e_trail_dd,
                                            is_rebalance_bar: e_is_rebal,
                                            short_trend_score: short_tr,
                                            unrealized_ret: e_unreal,
                                            eligibility_score: elig_s,
                                            profit_trimmed: false,
                                        });
                                    } else {
                                        e_inputs.push(SymbolAllocationInput {
                                            symbol: sym.clone(),
                                            shariah_green: is_green,
                                            managed_allowed: is_managed,
                                            realized_vol_24h: 0.015,
                                            realized_vol_30d: 0.015,
                                            spread_est: 0.0005,
                                            current_weight: ew,
                                            bars_held: 0,
                                            bars_since_exit: 100,
                                            ret_1h_z: 0.0,
                                            xs_rs_rank_24h: 0.0,
                                            xs_rs_blend: 0.0,
                                            trend_score: -1.0,
                                            q50_expected_ret: 0.0,
                                            model_rs_rank: 0.0,
                                            p_dd_24h: bar_raw_dd,
                                            p_dd_7d: bar_raw_dd,
                                            trailing_dd_from_peak: e_trail_dd,
                                            is_rebalance_bar: e_is_rebal,
                                            short_trend_score: -1.0,
                                            unrealized_ret: e_unreal,
                                            eligibility_score: elig_s,
                                            profit_trimmed: false,
                                        });
                                    }
                                }
                                let eplan = compute_target_weights(&e_inputs, eff_e, &ec, &ealgo);
                                if e_is_rebal {
                                    self.online_meta.expert_bars_since_rebal[ei] = 0;
                                }
                                for (si, dec) in eplan.decisions.iter().enumerate() {
                                    if dec.executable_weight > 1e-6 {
                                        next_exp_maps[ei].insert(symbols[si].clone(), dec.executable_weight);
                                    }
                                }
                            }
                        }
                        self.online_meta.update_from_realized_closes(
                            &bar_closes,
                            &next_exp_maps,
                            eff_constraints.fee_bps_roundtrip * 0.5 / 10_000.0,
                        );
                    }
                }
            }
        }
        if n_new_bars > 0 {
            self.bars_since_rebalance = self.bars_since_rebalance.saturating_add(n_new_bars);
        }

        let raw_dd = self.hazard_smoother.last_raw.max(self.hazard_smoother_7d.last_raw);
        let ema_dd = self.hazard_smoother.current_ema().max(self.hazard_smoother_7d.current_ema());
        let eff_dd = self
            .hazard_smoother
            .current_effective()
            .max(self.hazard_smoother_7d.current_effective());
        let is_rebalance_bar =
            algo.rebalance_cadence_h <= 1 || self.bars_since_rebalance >= algo.rebalance_cadence_h;

        // 5. Build SymbolAllocationInput rows for all symbols.
        let mut inputs = Vec::with_capacity(symbols.len());
        let mut ready_flags = Vec::with_capacity(symbols.len());
        for sym in &symbols {
            let cur_w = current_weights.get(sym).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let is_green = shariah_green
                .and_then(|m| m.get(sym).copied())
                .unwrap_or(true);
            let is_managed = managed_allowed
                .and_then(|m| m.get(sym).copied())
                .unwrap_or(true);
            let held = self.bars_held.get(sym).copied().unwrap_or(0);
            let since_exit = self
                .bars_since_exit
                .get(sym)
                .copied()
                .unwrap_or(usize::MAX / 2);
            let latest_close = self
                .bar_history
                .get(sym)
                .and_then(|h| h.last())
                .map(|b| b.close)
                .unwrap_or(0.0);
            let trail_dd = if cur_w > 1e-6 && latest_close > 0.0 {
                let pk = self.peak_close.get(sym).copied().unwrap_or(latest_close).max(latest_close);
                (1.0 - latest_close / pk).max(0.0)
            } else {
                0.0
            };
            let unreal_ret = if cur_w > 1e-6 && latest_close > 0.0 {
                let ent = self.entry_close.get(sym).copied().unwrap_or(latest_close);
                if ent > 0.0 {
                    (latest_close / ent) - 1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let elig_s = self
                .online_meta
                .symbol_eligibility
                .get(sym)
                .copied()
                .unwrap_or(0.0);
            let already_trimmed = self.profit_trimmed.contains(sym);

            if let (Some(fr), Some(pred)) = (
                self.latest_features.get(sym),
                self.latest_predictions.get(sym),
            ) {
                ready_flags.push(true);
                let (trend_score, xs_rs_blend, q50_eff, neural_leader) =
                    compute_symbol_trend_and_rs(fr, pred, self.weights.is_trained);
                let v24 = fr.raw[sbta_features::F_PARK_VOL_24H].max(1e-4);
                let daily_vol = (v24 * 24.0_f64.sqrt()).max(0.015);
                let r24_norm = (fr.raw[sbta_features::F_RET_24H] / daily_vol).clamp(-2.5, 2.5);
                let short_tr = 0.65 * fr.raw[sbta_features::F_TSMOM_7D] + 0.35 * r24_norm;
                inputs.push(SymbolAllocationInput {
                    symbol: sym.clone(),
                    shariah_green: is_green,
                    managed_allowed: is_managed,
                    realized_vol_24h: v24,
                    realized_vol_30d: fr.vol_30d.max(1e-4),
                    spread_est: fr.raw[sbta_features::F_AR_SPREAD].max(0.0002),
                    current_weight: cur_w,
                    bars_held: held,
                    bars_since_exit: since_exit,
                    ret_1h_z: fr.z[sbta_features::F_RET_1H],
                    xs_rs_rank_24h: fr.raw[sbta_features::F_XS_RANK_24H],
                    xs_rs_blend,
                    trend_score,
                    q50_expected_ret: q50_eff,
                    model_rs_rank: neural_leader,
                    p_dd_24h: pred.drawdown_hazard.p_dd_24h,
                    p_dd_7d: pred.drawdown_hazard.p_dd_7d,
                    trailing_dd_from_peak: trail_dd,
                    is_rebalance_bar,
                    short_trend_score: short_tr,
                    unrealized_ret: unreal_ret,
                    eligibility_score: elig_s,
                    profit_trimmed: already_trimmed,
                });
            } else {
                ready_flags.push(false);
                inputs.push(SymbolAllocationInput {
                    symbol: sym.clone(),
                    shariah_green: is_green,
                    managed_allowed: is_managed,
                    realized_vol_24h: 0.015,
                    realized_vol_30d: 0.015,
                    spread_est: 0.0005,
                    current_weight: cur_w,
                    bars_held: held,
                    bars_since_exit: since_exit,
                    ret_1h_z: 0.0,
                    xs_rs_rank_24h: 0.0,
                    xs_rs_blend: 0.0,
                    trend_score: 0.0,
                    q50_expected_ret: 0.0,
                    model_rs_rank: 0.0,
                    p_dd_24h: ema_dd,
                    p_dd_7d: ema_dd,
                    trailing_dd_from_peak: trail_dd,
                    is_rebalance_bar,
                    short_trend_score: 0.0,
                    unrealized_ret: unreal_ret,
                    eligibility_score: elig_s,
                    profit_trimmed: already_trimmed,
                });
            }
        }

        // 6. Compute unified StepJEPA Online Fixed-Share Hedge meta-blended target weights
        // using each expert's true persistent shadow portfolio (zero fake hourly churn!).
        let inc_plan = compute_target_weights(&inputs, eff_dd, &eff_constraints, &algo);
        let meta_exec_weights: Vec<f64> = if self.weights.is_v4() {
            let mut raw_blend = vec![0.0f64; symbols.len()];
            for ei in 1..5 {
                for (si, sym) in symbols.iter().enumerate() {
                    let ew = self.online_meta.last_expert_weights[ei]
                        .get(sym)
                        .copied()
                        .unwrap_or(0.0);
                    raw_blend[si] += self.online_meta.pi[ei] * ew;
                }
            }
            let min_ticket_frac = if eff_constraints.total_equity_usd > 0.0
                && eff_constraints.min_order_usd > 0.0
            {
                (eff_constraints.min_order_usd / eff_constraints.total_equity_usd).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let eff_band = algo.rebalance_band.max(min_ticket_frac);
            let max_c = eff_constraints.max_coin_pct.clamp(0.0, 1.0);
            let max_tot = (1.0 - eff_constraints.user_reserve_floor.clamp(0.0, 0.99)).clamp(0.0, 1.0);
            let elig_flags: Vec<bool> = inputs
                .iter()
                .map(|inp| inp.shariah_green && inp.managed_allowed)
                .collect();
            let cur_w_vec: Vec<f64> = inputs.iter().map(|inp| inp.current_weight).collect();
            let projected_blend = project_capital_aware_weights(
                &raw_blend,
                &cur_w_vec,
                &elig_flags,
                eff_constraints.total_equity_usd,
                eff_constraints.min_order_usd,
                max_c,
                max_tot,
            );
            let mut out_w: Vec<f64> = inputs
                .iter()
                .enumerate()
                .map(|(i, inp)| {
                    if !inp.shariah_green || !inp.managed_allowed {
                        return 0.0;
                    }
                    // Off-cadence reactive loss-cut & parabolic profit-take trim directly from held position state!
                    if inp.current_weight > 1e-6 && algo.trailing_stop_vol_mult > 0.0 {
                        let daily_vol = (inp.realized_vol_24h * 24.0_f64.sqrt()).max(0.015);
                        if inp.trailing_dd_from_peak >= algo.trailing_stop_vol_mult * daily_vol
                            || inp.unrealized_ret <= -(algo.trailing_stop_vol_mult * 1.15 * daily_vol)
                        {
                            return 0.0;
                        }
                        if inp.current_weight > 0.04
                            && !inp.profit_trimmed
                            && inp.unrealized_ret >= (4.5 * daily_vol).max(0.12)
                            && (inp.ret_1h_z < -0.80
                                || inp.q50_expected_ret < -0.005
                                || inp.p_dd_24h >= 0.35)
                        {
                            let trim_w = (inp.current_weight * 0.65).clamp(0.0, max_c);
                            if min_ticket_frac > 0.0 && trim_w < min_ticket_frac {
                                return 0.0;
                            }
                            self.profit_trimmed.insert(symbols[i].clone());
                            return trim_w;
                        }
                    }
                    let rb = projected_blend[i].clamp(0.0, max_c);
                    if is_rebalance_bar {
                        if rb <= 1e-6 && inp.current_weight > 1e-6 {
                            0.0
                        } else if (rb - inp.current_weight).abs() >= eff_band {
                            if rb < inp.current_weight && min_ticket_frac > 0.0 && rb < min_ticket_frac {
                                0.0
                            } else {
                                rb
                            }
                        } else {
                            inp.current_weight
                        }
                    } else if rb < inp.current_weight - eff_band * 1.5 {
                        if min_ticket_frac > 0.0 && rb < min_ticket_frac {
                            0.0
                        } else {
                            rb
                        }
                    } else if rb <= 1e-6 && inp.current_weight > 1e-6 && raw_dd >= algo.drawdown_exit_thresh {
                        0.0
                    } else {
                        inp.current_weight
                    }
                })
                .collect();
            let s_out: f64 = out_w.iter().sum();
            if s_out > max_tot && s_out > 1e-12 {
                let sc = max_tot / s_out;
                for w in &mut out_w {
                    *w *= sc;
                }
            }
            out_w
        } else {
            inc_plan.decisions.iter().map(|d| d.executable_weight).collect()
        };

        let blended_exec_weights: Vec<f64> = if let Some(ref cand_algo) = active_cand_algo {
            let cand_eff_dd = self
                .candidate_smoother
                .current_effective()
                .max(self.candidate_smoother_7d.current_effective());
            let cand_plan = compute_target_weights(&inputs, cand_eff_dd, &eff_constraints, cand_algo);
            let cw: Vec<f64> = cand_plan.decisions.iter().map(|d| d.executable_weight).collect();
            self.probation.blended_weights(&meta_exec_weights, &cw)
        } else {
            meta_exec_weights
        };

        let mut exposure_governor = inc_plan.market_exposure;
        if let Some(cap) = news_cap_clamped {
            exposure_governor = exposure_governor.min(cap);
        }

        let hard_stop = eff_constraints.daily_loss_stop_hit || eff_constraints.drawdown_pause_hit;
        let mut target_weights = HashMap::with_capacity(symbols.len());
        let mut rationales = HashMap::with_capacity(symbols.len());
        let mut decisions = Vec::with_capacity(symbols.len());
        let mut executable_trades = Vec::new();
        let mut total_exec = 0.0;

        for (i, sym) in symbols.iter().enumerate() {
            let inp = &inputs[i];
            let base_dec = &inc_plan.decisions[i];
            let pred = self.latest_predictions.get(sym);
            let forced_exit = (!inp.shariah_green || !inp.managed_allowed || hard_stop) && inp.current_weight > 1e-9;

            let (exec_w, should_trade, blocked_reason) = if forced_exit {
                (0.0, true, None)
            } else if !self.weights.is_trained {
                (inp.current_weight, false, Some("aras_core_untrained".to_string()))
            } else if !ready_flags[i] {
                (inp.current_weight, false, Some("warming_up_causal_features".to_string()))
            } else {
                let bw = blended_exec_weights[i].clamp(0.0, eff_constraints.max_coin_pct.clamp(0.0, 1.0));
                let delta = bw - inp.current_weight;
                if delta.abs() > 1e-9 {
                    (bw, true, None)
                } else {
                    (inp.current_weight, false, base_dec.blocked_reason.clone())
                }
            };

            let trade_delta = exec_w - inp.current_weight;
            total_exec += exec_w;

            let (q10, q50, q90) = pred
                .map(|p| (p.quantiles.q10_24h, p.quantiles.q50_24h, p.quantiles.q90_24h))
                .unwrap_or((0.0, 0.0, 0.0));
            let spread_bps = inp.spread_est * 10_000.0;

            let rationale = if forced_exit {
                if !inp.shariah_green {
                    format!("Exit {:.1}%: Shariah compliance filter", inp.current_weight * 100.0)
                } else if hard_stop {
                    format!("Exit {:.1}%: hard risk stop active", inp.current_weight * 100.0)
                } else {
                    format!("Exit {:.1}%: symbol unmanaged", inp.current_weight * 100.0)
                }
            } else if should_trade {
                let verb = if trade_delta > 0.0 { "Increase" } else { "Reduce" };
                format!(
                    "{verb} {:.1}% -> {:.1}% (24h q50 {:+.2}%, hazard {:.0}%, RS {:+.2}, spread {:.1} bps)",
                    inp.current_weight * 100.0,
                    exec_w * 100.0,
                    q50 * 100.0,
                    inp.p_dd_24h * 100.0,
                    inp.xs_rs_rank_24h,
                    spread_bps
                )
            } else {
                let reason = blocked_reason.as_deref().unwrap_or("target_matched");
                format!(
                    "Hold {:.1}% (target {:.1}%, {reason})",
                    inp.current_weight * 100.0,
                    base_dec.raw_target_weight * 100.0
                )
            };

            let sym_dec = ArasCoreSymbolDecision {
                symbol: sym.clone(),
                current_weight: inp.current_weight,
                raw_target_weight: base_dec.raw_target_weight,
                executable_weight: exec_w,
                trade_delta,
                should_trade,
                blocked_reason,
                q50_24h: q50,
                q10_24h: q10,
                q90_24h: q90,
                p_dd_24h: inp.p_dd_24h,
                relative_strength_rank: inp.model_rs_rank,
                realized_vol_24h: inp.realized_vol_24h,
                spread_bps,
                rationale: rationale.clone(),
            };
            target_weights.insert(sym.clone(), exec_w);
            rationales.insert(sym.clone(), rationale);
            if sym_dec.should_trade {
                executable_trades.push(sym_dec.clone());
            }
            decisions.push(sym_dec);
        }

        if n_new_bars > 0 && is_rebalance_bar && !executable_trades.is_empty() {
            self.bars_since_rebalance = 0;
        }
        let active_capital_slots = decisions
            .iter()
            .filter(|d| d.executable_weight > 1e-6)
            .count();
        let cash_weight = (1.0 - total_exec).clamp(0.0, 1.0);
        let status = Self::build_status_view(
            &self.weights,
            &self.hazard_smoother,
            exposure_governor,
            latest_regime,
            latest_regime_probs,
            &self.probation,
            self.latest_weakness_map.as_ref(),
            self.last_evolution_summary.as_deref(),
            &self.weights_crc32c_hex,
            &self.online_meta,
            active_capital_slots,
        );
        self.latest_status = status.clone();

        ArasCoreAllocationDecision {
            trained: self.weights.is_trained,
            generation: self.weights.generation,
            exposure_governor,
            cash_weight,
            free_cash_frac: free_cash_frac.clamp(0.0, 1.0),
            market_dd_hazard_raw: raw_dd,
            market_dd_hazard_ema: ema_dd,
            market_dd_hazard_effective: eff_dd,
            predicted_regime: latest_regime,
            regime_probs: latest_regime_probs,
            target_weights,
            rationales,
            decisions,
            executable_trades,
            status,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_status_view(
        weights: &ArasCoreWeights,
        smoother: &DrawdownHazardSmoother,
        exposure_governor: f64,
        regime: MarketRegime,
        regime_probs: [f64; 4],
        probation: &ProbationTracker,
        weakness_map: Option<&WeaknessMap>,
        last_evolution_summary: Option<&str>,
        weights_crc32c_hex: &str,
        online_meta: &OnlineStepJepaMetaLearner,
        active_capital_slots: usize,
    ) -> ArasCoreStatusView {
        let (probation_active, probation_weight_pct) = match &probation.state {
            ProbationState::ActiveProbation {
                capital_fraction, ..
            } => (true, capital_fraction * 100.0),
            _ => (false, 0.0),
        };
        let last_weakness_top = weakness_map.and_then(|wm| {
            wm.cause_attributions
                .first()
                .filter(|c| c.attributed_loss_bps > 0.0)
                .map(|c| {
                    format!(
                        "{} ({:.0} bps, p_holm={:.4})",
                        c.cause.label(),
                        c.attributed_loss_bps,
                        c.p_holm
                    )
                })
        });
        let (dominant_stance, demoted_weakness_stance) = online_meta.dominant_and_demoted();
        ArasCoreStatusView {
            generation: weights.generation,
            trained: weights.is_trained,
            params_count: weights.param_count(),
            samples_seen: weights.trained_samples,
            market_dd_hazard_raw: smoother.last_raw,
            market_dd_hazard_ema: smoother.current_ema(),
            exposure_governor_pct: (exposure_governor.clamp(0.0, 1.0)) * 100.0,
            regime_label: regime.label().to_string(),
            regime_probs,
            active_rebalance_band_bps: weights.algorithm.clamped().rebalance_band * 10_000.0,
            probation_active,
            probation_weight_pct,
            last_weakness_top,
            last_evolution_summary: last_evolution_summary.map(ToString::to_string),
            weights_crc32c_hex: weights_crc32c_hex.to_string(),
            step_jepa_depth: online_meta.last_avg_depth,
            step_jepa_surprise_z: online_meta.last_surprise_z,
            online_stance_weights: online_meta.pi,
            dominant_stance,
            demoted_weakness_stance,
            latest_step_trace: online_meta.latest_step_trace.clone(),
            online_cal_samples: online_meta.calibrator.n_realized,
            online_cal_trust_pct: (online_meta.calibrator.trust_alpha() * 100.0 * 10.0).round() / 10.0,
            online_cal_brier_gain_pct: (online_meta.calibrator.brier_gain_pct() * 10.0).round() / 10.0,
            active_capital_slots,
            episodic_memory_count: online_meta.calibrator.episodic_entries.len(),
            episodic_trust_pct: (online_meta.calibrator.epi_trust_dd().max(online_meta.calibrator.epi_trust_ret()) * 100.0 * 10.0).round() / 10.0,
            online_ret_trust_pct: (online_meta.calibrator.trust_ret_alpha() * 100.0 * 10.0).round() / 10.0,
            online_ret_mse_gain_pct: (online_meta.calibrator.ret_mse_gain_pct() * 10.0).round() / 10.0,
        }
    }
}

// ============================================================================
// 6. Comprehensive Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_symbols() -> Vec<String> {
        vec![
            "BTCUSDT".into(),
            "ETHUSDT".into(),
            "SOLUSDT".into(),
            "ADAUSDT".into(),
            "LINKUSDT".into(),
        ]
    }

    #[test]
    fn crc32c_binary_roundtrip_and_corruption_fail_closed_with_prev_fallback() {
        let mut w = ArasCoreWeights::new_untrained(ArasCoreConfig::default(), 42);
        w.generation = 3;
        w.trained_samples = 12_500;
        w.is_trained = true;
        w.train_vicreg_loss = 0.42;
        w.val_brier_dd24 = 0.14;
        w.val_sharpe = 1.65;
        w.algorithm.lambda_dd = 1.75;
        w.algorithm.tau_tilt = 0.22;

        let encoded = match encode_aras_core_binary(&w) {
            Ok(b) => b,
            Err(e) => panic!("encode failed: {e}"),
        };
        let decoded = match decode_aras_core_binary(&encoded) {
            Ok(d) => d,
            Err(e) => panic!("decode failed: {e}"),
        };
        assert_eq!(w, decoded);
        assert!(decoded.param_count() > 5_000);

        // Corrupt a single payload bit -> must fail closed on CRC32C.
        let mut bad_crc = encoded.clone();
        let mid = bad_crc.len() / 2;
        bad_crc[mid] ^= 0x01;
        let err = decode_aras_core_binary(&bad_crc).err().unwrap_or_default();
        assert!(err.contains("CRC32C"), "expected CRC32C error, got: {err}");

        // Corrupt magic -> fail closed.
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(decode_aras_core_binary(&bad_magic).is_err());

        // Truncated payload -> fail closed.
        assert!(decode_aras_core_binary(&encoded[..encoded.len() - 4]).is_err());

        // Atomic save + .prev generation fallback on primary corruption.
        let tmp_dir = std::env::temp_dir().join(format!(
            "aras_core_test_{}",
            fnv1a_hash(b"crc_prev_test") ^ std::process::id() as u64
        ));
        let path = tmp_dir.join("aras-core-v1.bin");
        let _ = fs::remove_dir_all(&tmp_dir);

        let mut w_gen1 = w.clone();
        w_gen1.generation = 1;
        assert!(save_aras_core_atomic(&w_gen1, &path).is_ok());

        let mut w_gen2 = w.clone();
        w_gen2.generation = 2;
        assert!(save_aras_core_atomic(&w_gen2, &path).is_ok());

        // Corrupt primary on disk -> must shadow-load `.prev` (gen 1) and flag `used_fallback = true`.
        let _ = fs::write(&path, &bad_crc);
        let (loaded, used_fallback) = match load_aras_core_with_fallback(&path) {
            Ok(v) => v,
            Err(e) => panic!("fallback failed: {e}"),
        };
        assert!(used_fallback);
        assert_eq!(loaded.generation, 1);

        // Corrupt `.prev` too -> must fail closed completely.
        let _ = fs::write(prev_backup_path(&path), &bad_crc);
        assert!(load_aras_core_with_fallback(&path).is_err());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn unified_model_forward_pass_and_vicreg_loss_are_finite_and_monotonic() {
        let w = ArasCoreWeights::new_untrained(ArasCoreConfig::default(), 99);
        let mut st = ArasCoreRecurrentState::new(&w.cfg);
        let mut preds = Vec::new();
        let mut targets = Vec::new();
        for t in 0..8 {
            let feat: Vec<f64> = (0..N_MODEL)
                .map(|k| ((t * 7 + k * 3) as f64 * 0.1).sin())
                .collect();
            let p = match w.forward_step(&feat, &mut st) {
                Ok(p) => p,
                Err(e) => panic!("forward failed: {e}"),
            };
            assert!(p.quantiles.q10_4h <= p.quantiles.q50_4h);
            assert!(p.quantiles.q50_4h <= p.quantiles.q90_4h);
            assert!(p.quantiles.q10_24h <= p.quantiles.q50_24h);
            assert!(p.quantiles.q50_24h <= p.quantiles.q90_24h);
            assert!(p.quantiles.q10_72h <= p.quantiles.q50_72h);
            assert!(p.quantiles.q50_72h <= p.quantiles.q90_72h);
            assert!((0.0..=1.0).contains(&p.drawdown_hazard.p_dd_24h));
            let reg_sum: f64 = p.regime_probs.iter().sum();
            assert!((reg_sum - 1.0).abs() < 1e-6);
            preds.push(p.jepa_next_latent_24h);
            targets.push(p.latent);
        }
        let vic = compute_vicreg_loss(&preds, &targets);
        assert!(vic.is_finite() && vic >= 0.0);
    }

    #[test]
    fn unified_allocation_hard_filters_and_reserve_floor_enforced() {
        let constraints = HardRiskConstraints {
            max_coin_pct: 0.35,
            user_reserve_floor: 0.20,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: 20.0,
            ..HardRiskConstraints::default()
        };
        let algo = AllocationAlgorithm {
            lambda_dd: 1.0,
            tau_tilt: 0.30,
            rebalance_band: 0.01,
            min_edge_mult: 0.5,
            ..AllocationAlgorithm::default()
        };
        let universe = vec![
            SymbolAllocationInput {
                symbol: "BTCUSDT".into(),
                shariah_green: true,
                managed_allowed: true,
                realized_vol_24h: 0.010,
                realized_vol_30d: 0.010,
                spread_est: 0.0004,
                current_weight: 0.0,
                bars_held: 0,
                bars_since_exit: 100,
                ret_1h_z: 0.2,
                xs_rs_rank_24h: 0.8,
                xs_rs_blend: 0.8,
                trend_score: 0.9,
                q50_expected_ret: 0.02,
                model_rs_rank: 0.8,
                p_dd_24h: 0.1,
                p_dd_7d: 0.1,
                trailing_dd_from_peak: 0.0,
                is_rebalance_bar: true,
                short_trend_score: 0.9,
                unrealized_ret: 0.0,
                eligibility_score: 0.0,
                profit_trimmed: false,
            },
            SymbolAllocationInput {
                symbol: "REDCOIN".into(),
                shariah_green: false,
                managed_allowed: true,
                realized_vol_24h: 0.005,
                realized_vol_30d: 0.005,
                spread_est: 0.0002,
                current_weight: 0.20,
                bars_held: 5,
                bars_since_exit: 100,
                ret_1h_z: 0.0,
                xs_rs_rank_24h: 1.0,
                xs_rs_blend: 1.0,
                trend_score: 1.2,
                q50_expected_ret: 0.10,
                model_rs_rank: 1.0,
                p_dd_24h: 0.0,
                p_dd_7d: 0.0,
                trailing_dd_from_peak: 0.0,
                is_rebalance_bar: true,
                short_trend_score: 1.2,
                unrealized_ret: 0.0,
                eligibility_score: 0.0,
                profit_trimmed: false,
            },
            SymbolAllocationInput {
                symbol: "ETHUSDT".into(),
                shariah_green: true,
                managed_allowed: true,
                realized_vol_24h: 0.015,
                realized_vol_30d: 0.015,
                spread_est: 0.0005,
                current_weight: 0.0,
                bars_held: 0,
                bars_since_exit: 100,
                ret_1h_z: 0.1,
                xs_rs_rank_24h: 0.2,
                xs_rs_blend: 0.2,
                trend_score: 0.6,
                q50_expected_ret: 0.02,
                model_rs_rank: 0.2,
                p_dd_24h: 0.1,
                p_dd_7d: 0.1,
                trailing_dd_from_peak: 0.0,
                is_rebalance_bar: true,
                short_trend_score: 0.6,
                unrealized_ret: 0.0,
                eligibility_score: 0.0,
                profit_trimmed: false,
            },
            SymbolAllocationInput {
                symbol: "SOLUSDT".into(),
                shariah_green: true,
                managed_allowed: true,
                realized_vol_24h: 0.025,
                realized_vol_30d: 0.025,
                spread_est: 0.0006,
                current_weight: 0.0,
                bars_held: 0,
                bars_since_exit: 100,
                ret_1h_z: 0.1,
                xs_rs_rank_24h: -0.4,
                xs_rs_blend: -0.4,
                trend_score: -0.6,
                q50_expected_ret: 0.02,
                model_rs_rank: -0.4,
                p_dd_24h: 0.1,
                p_dd_7d: 0.1,
                trailing_dd_from_peak: 0.0,
                is_rebalance_bar: true,
                short_trend_score: -0.6,
                unrealized_ret: 0.0,
                eligibility_score: 0.0,
                profit_trimmed: false,
            },
        ];

        let plan = compute_target_weights(&universe, 0.10, &constraints, &algo);
        assert_eq!(plan.decisions[1].executable_weight, 0.0); // Shariah RED strictly filtered out
        assert!(plan.decisions[1].should_trade); // Existing RED position must exit
        assert_eq!(plan.decisions[3].executable_weight, 0.0); // Negative-trend SOL stays in CASH!
        assert!(plan.cash_weight >= constraints.user_reserve_floor - 1e-9);
        for d in &plan.decisions {
            assert!(d.executable_weight <= constraints.max_coin_pct + 1e-9);
        }

        // Non-renormalized cash fallback: if ALL coins have negative trend, portfolio holds 100% CASH!
        let mut all_bear = universe.clone();
        for u in &mut all_bear {
            u.trend_score = -0.8;
            u.current_weight = 0.0;
        }
        let bear_plan = compute_target_weights(&all_bear, 0.10, &constraints, &algo);
        assert!((bear_plan.cash_weight - 1.0).abs() < 1e-9, "bear market must stay 100% cash, got {}", bear_plan.cash_weight);
        for d in &bear_plan.decisions {
            assert_eq!(d.executable_weight, 0.0);
        }

        // Daily loss stop strictly zeros exposure.
        let mut stopped = constraints;
        stopped.daily_loss_stop_hit = true;
        let stop_plan = compute_target_weights(&universe, 0.10, &stopped, &algo);
        assert_eq!(stop_plan.market_exposure, 0.0);
        for d in &stop_plan.decisions {
            assert_eq!(d.executable_weight, 0.0);
        }
    }

    /// Generates a synthetic multi-asset hourly panel with injected `RegimeBetaCrash` episodes
    /// where `p_dd_market_24h` accurately warns ahead of correlated market crashes.
    fn synth_regime_beta_crash_panel(seed: u64, n_bars: usize) -> (Vec<String>, Vec<SimBarSlice>, Vec<Vec<f64>>) {
        let syms = test_symbols();
        let n = syms.len();
        let mut rng = SplitMix64::new(seed);
        let mut prices = vec![100.0; n];
        let mut slices = Vec::with_capacity(n_bars);
        let mut paths = vec![Vec::with_capacity(n_bars); n];
        let t0 = 1_700_000_000_000i64;

        for t in 0..n_bars {
            // Every 192 bars (8 days), inject a 36-bar correlated beta crash window preceded by
            // elevated market drawdown hazard `p_dd_market_24h`.
            let phase = t % 192;
            let in_crash = (120..156).contains(&phase);
            let p_dd_mkt = if in_crash { 0.84 } else { 0.10 };
            let regime = if in_crash {
                MarketRegime::DrawdownCrash
            } else {
                MarketRegime::TrendUp
            };

            let mut vols = vec![0.0; n];
            let mut spreads = vec![0.0004; n];
            let mut ret1z = vec![0.0; n];
            let mut xs_rs = vec![0.0; n];
            let mut q50 = vec![0.008; n];
            let mut m_rs = vec![0.0; n];
            let mut p_dds = vec![p_dd_mkt; n];

            for i in 0..n {
                paths[i].push(prices[i]);
                vols[i] = 0.010 + 0.002 * i as f64;
                spreads[i] = 0.0004;
                ret1z[i] = (rng.next_f64() - 0.5) * 0.8;
                xs_rs[i] = (i as f64 - 2.0) * 0.25;
                m_rs[i] = xs_rs[i];
                q50[i] = if in_crash { -0.01 } else { 0.012 };
                p_dds[i] = p_dd_mkt;
            }

            slices.push(SimBarSlice {
                time_ms: t0 + t as i64 * 3_600_000,
                closes: prices.clone(),
                realized_vol_24h: vols.clone(),
                realized_vol_30d: vols,
                spread_est: spreads,
                ret_1h_z: ret1z,
                xs_rs_rank_24h: xs_rs.clone(),
                xs_rs_blend: xs_rs,
                trend_score: vec![if in_crash { 0.2 } else { 0.8 }; n],
                q50_expected_ret: q50,
                model_rs_rank: m_rs,
                p_dd_24h: p_dds.clone(),
                p_dd_7d: p_dds,
                p_dd_market_24h: p_dd_mkt,
                p_dd_market_7d: p_dd_mkt,
                regime,
                shariah_green: vec![true; n],
            });

            // Advance prices for t+1
            let mkt_drift = if in_crash { -0.0055 } else { 0.0014 };
            let common_noise = (rng.next_f64() - 0.5) * 0.004;
            for i in 0..n {
                let idio = (rng.next_f64() - 0.5) * 0.003;
                let r = mkt_drift * (1.0 + 0.1 * i as f64) + common_noise + idio;
                prices[i] *= (1.0 + r).max(0.1);
            }
        }
        (syms, slices, paths)
    }

    /// Generates a synthetic panel where high-frequency oscillating relative-strength noise causes
    /// an incumbent with a tight rebalance band to suffer severe `FeeSpreadChurn`.
    fn synth_fee_spread_churn_panel(seed: u64, n_bars: usize) -> (Vec<String>, Vec<SimBarSlice>, Vec<Vec<f64>>) {
        let syms = test_symbols();
        let n = syms.len();
        let mut rng = SplitMix64::new(seed);
        let mut prices = vec![100.0; n];
        let mut slices = Vec::with_capacity(n_bars);
        let mut paths = vec![Vec::with_capacity(n_bars); n];
        let t0 = 1_700_000_000_000i64;

        for t in 0..n_bars {
            let mut vols = vec![0.0; n];
            let mut spreads = vec![0.0010; n];
            let mut ret1z = vec![0.0; n];
            let mut xs_rs = vec![0.0; n];
            let mut q50 = vec![0.0045; n];
            let mut m_rs = vec![0.0; n];
            let p_dds = vec![0.10; n];

            // Oscillating rank + vol swings every 2 bars induce pure fee/spread churn on tight bands,
            // while underlying assets drift gently upward.
            let flip = if t % 2 == 0 { 1.0 } else { -1.0 };
            for i in 0..n {
                paths[i].push(prices[i]);
                let sign = if i % 2 == 0 { flip } else { -flip };
                vols[i] = 0.012 + 0.006 * (if sign > 0.0 { 1.0 } else { 0.0 });
                spreads[i] = 0.0010; // 10 bps spread
                ret1z[i] = (rng.next_f64() - 0.5) * 0.5;
                xs_rs[i] = 0.9 * sign;
                m_rs[i] = 0.9 * sign;
                // Expected 24h return clears initial entry cost so both incumbent and candidate
                // stay invested in the core basket, while the tight-band incumbent bleeds on
                // every 2-bar rank oscillation.
                q50[i] = 0.0080;
            }

            slices.push(SimBarSlice {
                time_ms: t0 + t as i64 * 3_600_000,
                closes: prices.clone(),
                realized_vol_24h: vols.clone(),
                realized_vol_30d: vols,
                spread_est: spreads,
                ret_1h_z: ret1z,
                xs_rs_rank_24h: xs_rs.clone(),
                xs_rs_blend: xs_rs,
                trend_score: vec![0.8; n],
                q50_expected_ret: q50,
                model_rs_rank: m_rs,
                p_dd_24h: p_dds.clone(),
                p_dd_7d: p_dds,
                p_dd_market_24h: 0.10,
                p_dd_market_7d: 0.10,
                regime: MarketRegime::MeanRevert,
                shariah_green: vec![true; n],
            });

            // Gentle symmetric noise + small positive drift (zero alpha in the oscillating ranks!)
            for i in 0..n {
                let r = 0.00005 + (rng.next_f64() - 0.5) * 0.002;
                prices[i] *= (1.0 + r).max(0.1);
            }
        }
        (syms, slices, paths)
    }

    /// Pure random-walk panel with smooth, uninformative AR(1) signals (no injected fee churn,
    /// no injected crash alpha) -> must yield 0% false promotions!
    fn synth_random_walk_panel(seed: u64, n_bars: usize) -> (Vec<String>, Vec<SimBarSlice>, Vec<Vec<f64>>) {
        let syms = test_symbols();
        let n = syms.len();
        let mut rng = SplitMix64::new(seed);
        let mut prices = vec![100.0; n];
        let mut slices = Vec::with_capacity(n_bars);
        let mut paths = vec![Vec::with_capacity(n_bars); n];
        let t0 = 1_700_000_000_000i64;
        let mut p_dd_mkt = 0.20f64;
        let mut rs_state = vec![0.0f64; n];

        for t in 0..n_bars {
            // Smooth AR(1) uninformative signals (realistic persistence, zero correlation with future returns)
            p_dd_mkt = (0.97 * p_dd_mkt + 0.03 * rng.next_f64()).clamp(0.05, 0.85);
            let mut vols = vec![0.0; n];
            let mut spreads = vec![0.0004; n];
            let mut ret1z = vec![0.0; n];
            let mut xs_rs = vec![0.0; n];
            let mut q50 = vec![0.008; n];
            let mut m_rs = vec![0.0; n];
            let mut p_dds = vec![0.0; n];

            for i in 0..n {
                paths[i].push(prices[i]);
                rs_state[i] = (0.96 * rs_state[i] + 0.08 * (rng.next_f64() - 0.5)).clamp(-1.0, 1.0);
                vols[i] = 0.012;
                spreads[i] = 0.0004;
                ret1z[i] = (rng.next_f64() - 0.5) * 3.0;
                xs_rs[i] = rs_state[i];
                m_rs[i] = rs_state[i];
                q50[i] = 0.008;
                p_dds[i] = p_dd_mkt;
            }

            slices.push(SimBarSlice {
                time_ms: t0 + t as i64 * 3_600_000,
                closes: prices.clone(),
                realized_vol_24h: vols.clone(),
                realized_vol_30d: vols,
                spread_est: spreads,
                ret_1h_z: ret1z,
                xs_rs_rank_24h: xs_rs.clone(),
                xs_rs_blend: xs_rs,
                trend_score: vec![0.5; n],
                q50_expected_ret: q50,
                model_rs_rank: m_rs,
                p_dd_24h: p_dds.clone(),
                p_dd_7d: p_dds,
                p_dd_market_24h: p_dd_mkt,
                p_dd_market_7d: p_dd_mkt,
                regime: MarketRegime::from_index((t / 96) % 4),
                shariah_green: vec![true; n],
            });

            // Zero-drift pure symmetric random walk independent of all signals
            for i in 0..n {
                let u1 = rng.next_f64().max(1e-12);
                let u2 = rng.next_f64();
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                let r = 0.008 * z;
                prices[i] *= (1.0 + r).clamp(0.5, 1.5);
            }
        }
        (syms, slices, paths)
    }

    #[test]
    fn synthetic_injection_diagnoses_and_promotes_regime_beta_crash_counter_algo() {
        let (syms, panel, paths) = synth_regime_beta_crash_panel(101, 2400);
        let constraints = HardRiskConstraints {
            max_coin_pct: 0.35,
            user_reserve_floor: 0.10,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: 20.0,
            ..HardRiskConstraints::default()
        };
        // Weak incumbent that ignores drawdown hazard (`lambda_dd = 0.0`, high exit threshold)
        let incumbent = AllocationAlgorithm {
            lambda_dd: 0.0,
            drawdown_exit_thresh: 0.95,
            crash_exposure_cap: 0.90,
            rebalance_band: 0.03,
            min_edge_mult: 0.5,
            top_k: 0,
            trend_floor: -2.0,
            rebalance_cadence_h: 1,
            trailing_stop_vol_mult: 0.0,
            ..AllocationAlgorithm::default()
        };

        let mut engine = LossCausationEngine::new();
        let inc_eval = engine.evaluate_full_info_counterfactuals(
            &syms,
            &panel,
            0,
            panel.len(),
            &constraints,
            &incumbent,
        );
        let regimes: Vec<MarketRegime> = panel.iter().map(|s| s.regime).collect();
        let wmap = engine.diagnose_loss_causes(&inc_eval.trades, &paths, &regimes);

        let crash_attr = wmap
            .cause_attributions
            .iter()
            .find(|c| c.cause == LossCause::RegimeBetaCrash);
        assert!(crash_attr.is_some());
        let crash_attr = crash_attr.copied_or_err();
        assert!(
            crash_attr.significant,
            "RegimeBetaCrash must be diagnosed significant: {:?}",
            crash_attr
        );

        let ledger_snapshot = engine.falsified_ledger.clone();
        let candidates = engine.synthesize_counter_algorithms(&wmap, &incumbent, 0, &ledger_snapshot);
        assert!(
            candidates.iter().any(|c| c.target_cause == LossCause::RegimeBetaCrash),
            "must synthesize RegimeBetaCrash counter-algorithm"
        );

        let wf_cfg = PurgedWalkForwardConfig {
            n_folds: 4,
            embargo_bars: 72,
            min_oos_bars_per_fold: 240,
            alpha: 0.05,
        };
        let mut promoted_cand = None;
        for cand in &candidates {
            if cand.target_cause != LossCause::RegimeBetaCrash {
                continue;
            }
            let rep = engine.falsify_candidate_strict(&syms, &panel, cand, &constraints, &wf_cfg);
            if rep.passed {
                assert!(rep.p_holm_incumbent < 0.05);
                assert!(rep.p_holm_ablation < 0.05);
                assert!(rep.p_holm_circular_shift < 0.05);
                assert!(rep.p_holm_yoked_sizing < 0.05);
                assert!(rep.oos_cand_total_return > rep.oos_inc_total_return);
                promoted_cand = Some(cand.clone());
                break;
            }
        }
        let promoted = match promoted_cand {
            Some(c) => c,
            None => panic!("expected RegimeBetaCrash counter-algorithm to pass all 4 falsifiers"),
        };

        // Run ProbationTracker at 25% capital -> must promote Gen 0 -> Gen 1 cleanly.
        let mut probation = ProbationTracker::new(0, incumbent);
        assert!(probation.start_probation(promoted.clone(), 0, 240, 250.0, 0.25).is_ok());
        let cand_prob = engine.evaluate_full_info_counterfactuals(
            &syms,
            &panel,
            1800,
            2300,
            &constraints,
            &promoted.candidate_algo,
        );
        let inc_prob = engine.evaluate_full_info_counterfactuals(
            &syms,
            &panel,
            1800,
            2300,
            &constraints,
            &incumbent,
        );
        for (&rc, &ri) in cand_prob.bar_returns.iter().zip(inc_prob.bar_returns.iter()) {
            let st = probation.observe_bar(rc, ri, &mut engine.falsified_ledger);
            if matches!(st, ProbationState::Promoted { .. }) {
                break;
            }
        }
        assert_eq!(probation.current_generation, 1);
        assert!(matches!(probation.state, ProbationState::Promoted { new_generation: 1, .. }));
    }

    #[test]
    fn synthetic_injection_diagnoses_and_promotes_fee_spread_churn_counter_algo() {
        let (syms, panel, paths) = synth_fee_spread_churn_panel(202, 2400);
        let constraints = HardRiskConstraints {
            max_coin_pct: 0.35,
            user_reserve_floor: 0.10,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: 20.0,
            ..HardRiskConstraints::default()
        };
        // Churning incumbent: ultra-tight rebalance band + low edge multiple + hourly cadence
        let incumbent = AllocationAlgorithm {
            lambda_dd: 1.0,
            tau_tilt: 0.30,
            rebalance_band: 0.008,
            min_edge_mult: 0.3,
            top_k: 0,
            trend_floor: -2.0,
            rebalance_cadence_h: 1,
            trailing_stop_vol_mult: 0.0,
            ..AllocationAlgorithm::default()
        };

        let mut engine = LossCausationEngine::new();
        let inc_eval = engine.evaluate_full_info_counterfactuals(
            &syms,
            &panel,
            0,
            panel.len(),
            &constraints,
            &incumbent,
        );
        let regimes: Vec<MarketRegime> = panel.iter().map(|s| s.regime).collect();
        let wmap = engine.diagnose_loss_causes(&inc_eval.trades, &paths, &regimes);

        let churn_attr = wmap
            .cause_attributions
            .iter()
            .find(|c| c.cause == LossCause::FeeSpreadChurn);
        assert!(churn_attr.is_some());
        let churn_attr = churn_attr.copied_or_err();
        assert!(
            churn_attr.significant,
            "FeeSpreadChurn must be diagnosed significant: {:?}",
            churn_attr
        );

        let ledger_snapshot = engine.falsified_ledger.clone();
        let candidates = engine.synthesize_counter_algorithms(&wmap, &incumbent, 0, &ledger_snapshot);
        assert!(
            candidates.iter().any(|c| c.target_cause == LossCause::FeeSpreadChurn),
            "must synthesize FeeSpreadChurn counter-algorithm"
        );

        let wf_cfg = PurgedWalkForwardConfig {
            n_folds: 4,
            embargo_bars: 72,
            min_oos_bars_per_fold: 240,
            alpha: 0.05,
        };
        let mut passed_any = false;
        for cand in &candidates {
            if cand.target_cause != LossCause::FeeSpreadChurn {
                continue;
            }
            let rep = engine.falsify_candidate_strict(&syms, &panel, cand, &constraints, &wf_cfg);
            if rep.passed {
                assert!(rep.p_holm_incumbent < 0.05);
                assert!(rep.p_holm_ablation < 0.05);
                assert!(rep.p_holm_circular_shift < 0.05);
                assert!(rep.p_holm_yoked_sizing < 0.05);
                passed_any = true;
                break;
            }
        }
        assert!(passed_any, "FeeSpreadChurn counter-algorithm must pass all 4 falsifiers");
    }

    #[test]
    fn pure_random_walk_noise_yields_zero_false_promotions() {
        let constraints = HardRiskConstraints::default();
        let incumbent = AllocationAlgorithm {
            lambda_dd: 0.8,
            tau_tilt: 0.15,
            rebalance_band: 0.04,
            min_edge_mult: 1.0,
            ..AllocationAlgorithm::default()
        };
        let wf_cfg = PurgedWalkForwardConfig {
            n_folds: 4,
            embargo_bars: 72,
            min_oos_bars_per_fold: 240,
            alpha: 0.05,
        };

        let mut false_promotions = 0usize;
        for seed in 1000u64..1006u64 {
            let (syms, panel, paths) = synth_random_walk_panel(seed, 2200);
            let mut engine = LossCausationEngine::new();
            let inc_eval = engine.evaluate_full_info_counterfactuals(
                &syms,
                &panel,
                0,
                panel.len(),
                &constraints,
                &incumbent,
            );
            let regimes: Vec<MarketRegime> = panel.iter().map(|s| s.regime).collect();
            let wmap = engine.diagnose_loss_causes(&inc_eval.trades, &paths, &regimes);
            let ledger_snapshot = engine.falsified_ledger.clone();
            let candidates =
                engine.synthesize_counter_algorithms(&wmap, &incumbent, 0, &ledger_snapshot);
            for cand in &candidates {
                let rep =
                    engine.falsify_candidate_strict(&syms, &panel, cand, &constraints, &wf_cfg);
                if rep.passed {
                    false_promotions += 1;
                } else {
                    // Verify failed candidate is recorded in falsified ledger and never re-proposed!
                    assert!(engine.falsified_ledger.contains(&cand.signature_hash));
                }
            }
            // Re-synthesizing with updated falsified_ledger must exclude all previously rejected sigs.
            let second_round = engine.synthesize_counter_algorithms(
                &wmap,
                &incumbent,
                0,
                &engine.falsified_ledger,
            );
            for c in &second_round {
                assert!(!engine.falsified_ledger.contains(&c.signature_hash));
            }
        }
        assert_eq!(
            false_promotions, 0,
            "pure random walk produced {false_promotions} false promotions"
        );
    }

    #[test]
    fn probation_tracker_auto_rolls_back_on_sequential_shortfall() {
        let incumbent = AllocationAlgorithm::default();
        let mut cand_algo = incumbent;
        cand_algo.lambda_dd = 2.0;
        let cand = AlgorithmCandidate {
            id: "bad_cand".into(),
            signature_hash: cand_algo.signature_hash(),
            parent_generation: 0,
            target_cause: LossCause::RegimeBetaCrash,
            mutated_block: MutatedBlock::DrawdownGovernor,
            candidate_algo: cand_algo,
            parent_algo: incumbent,
            rationale: "test rollback".into(),
        };

        let mut ledger = FalsifiedLedger::default();
        let mut tracker = ProbationTracker::new(0, incumbent);
        assert!(tracker.start_probation(cand.clone(), 0, 120, 50.0, 0.20).is_ok());

        // Check 25%/75% capital blend during probation
        let blended = tracker.blended_weights(&[0.40, 0.20], &[0.00, 0.60]);
        assert!((blended[0] - 0.30).abs() < 1e-9);
        assert!((blended[1] - 0.30).abs() < 1e-9);

        // Feed sequential underperformance (-15 bps/bar) -> must auto-rollback before bar 10!
        for _ in 0..10 {
            let st = tracker.observe_bar(-0.0015, 0.0, &mut ledger);
            if matches!(st, ProbationState::RolledBack { .. }) {
                break;
            }
        }
        assert!(matches!(tracker.state, ProbationState::RolledBack { .. }));
        assert_eq!(tracker.current_generation, 0);
        assert!(ledger.contains(&cand.signature_hash));
    }

    #[test]
    fn arascor1_v1_v2_backward_compatible_decode_and_v3_roundtrip() {
        // 1. Test full v3 roundtrip (including Top-K, trend_floor, cadence, trailing stop, v3 blocks).
        let mut w = ArasCoreWeights::new_untrained(ArasCoreConfig::default(), 77);
        w.generation = 2;
        w.trained_samples = 50_000;
        w.is_trained = true;
        w.algorithm.dd_ema_alpha_up = 0.42;
        w.algorithm.dd_ema_alpha_down = 0.09;
        w.algorithm.dd_deadband = 0.07;
        w.algorithm.top_k = 5;
        w.algorithm.trend_floor = 0.12;
        w.algorithm.rebalance_cadence_h = 8;
        w.algorithm.trailing_stop_vol_mult = 3.2;

        let enc_v3 = match encode_aras_core_binary(&w) {
            Ok(b) => b,
            Err(e) => panic!("v3 encode failed: {e}"),
        };
        let dec_v3 = match decode_aras_core_binary(&enc_v3) {
            Ok(d) => d,
            Err(e) => panic!("v3 decode failed: {e}"),
        };
        assert_eq!(w, dec_v3);
        assert_eq!(dec_v3.model_version, ARAS_CORE_FORMAT_VERSION);
        assert_eq!(dec_v3.algorithm.top_k, 5);
        assert!((dec_v3.algorithm.trend_floor - 0.12).abs() < 1e-12);
        assert_eq!(dec_v3.algorithm.rebalance_cadence_h, 8);
        assert!((dec_v3.algorithm.trailing_stop_vol_mult - 3.2).abs() < 1e-12);

        // 2. Test lossless backward-compatible v2 and v1 decode on legacy 21-dim checkpoints.
        let cfg_v2 = ArasCoreConfig {
            d_in: sbta_features::N_MODEL_V1,
            d_latent: 32,
            stm_len: 8,
        };
        let mut w_v2 = ArasCoreWeights::new_untrained(cfg_v2, 77);
        w_v2.model_version = 2;
        w_v2.generation = 2;
        w_v2.trained_samples = 50_000;
        w_v2.is_trained = true;
        w_v2.enc_gate_w.clear();
        w_v2.enc_gate_b.clear();
        w_v2.trend_cont_w.clear();
        w_v2.trend_cont_b.clear();
        w_v2.quantile_w.truncate(9 * 32);
        w_v2.quantile_b.truncate(9);
        w_v2.dd_hazard_w.truncate(3 * 32);
        w_v2.dd_hazard_b.truncate(3);
        w_v2.algorithm.dd_ema_alpha_up = 0.42;
        w_v2.algorithm.dd_ema_alpha_down = 0.09;
        w_v2.algorithm.dd_deadband = 0.07;

        let enc_v2 = match encode_aras_core_binary(&w_v2) {
            Ok(b) => b,
            Err(e) => panic!("v2 encode failed: {e}"),
        };
        let dec_v2 = match decode_aras_core_binary(&enc_v2) {
            Ok(d) => d,
            Err(e) => panic!("v2 decode failed: {e}"),
        };
        assert_eq!(dec_v2.model_version, 2);
        assert_eq!(dec_v2.algorithm.top_k, 0);
        assert!((dec_v2.algorithm.dd_ema_alpha_up - 0.42).abs() < 1e-12);
        assert_eq!(dec_v2.enc_w1, w_v2.enc_w1);
        let mut st_v2 = ArasCoreRecurrentState::new(&dec_v2.cfg);
        assert!(dec_v2.forward_step(&[0.0; sbta_features::N_MODEL_V1], &mut st_v2).is_ok());

        // Synthesize an exact v1 payload (12 algorithm f64s, no EMA/deadband fields) and verify
        // lossless backward-compatible decode (`alpha_up=1.0, alpha_down=1.0, deadband=0.0`).
        let v2_payload = &enc_v2[20..];
        let header_and_12_algos = 6 * 4 + 3 * 8 + 12 * 8; // 144 bytes before the 3 new v2 f64s
        let mut v1_payload = Vec::with_capacity(v2_payload.len() - 24);
        v1_payload.extend_from_slice(&v2_payload[..header_and_12_algos]);
        v1_payload.extend_from_slice(&v2_payload[header_and_12_algos + 24..]);
        let crc = crc32c::crc32c(&v1_payload);
        let mut v1_blob = Vec::with_capacity(20 + v1_payload.len());
        v1_blob.extend_from_slice(ARAS_CORE_MAGIC);
        push_u32(&mut v1_blob, 1);
        push_u32(&mut v1_blob, v1_payload.len() as u32);
        push_u32(&mut v1_blob, crc);
        v1_blob.extend_from_slice(&v1_payload);

        let dec_v1 = match decode_aras_core_binary(&v1_blob) {
            Ok(d) => d,
            Err(e) => panic!("v1 backward-compat decode failed: {e}"),
        };
        assert_eq!(dec_v1.model_version, 1);
        assert_eq!(dec_v1.generation, 2);
        assert!((dec_v1.algorithm.dd_ema_alpha_up - 1.0).abs() < 1e-12);
        assert!((dec_v1.algorithm.dd_ema_alpha_down - 1.0).abs() < 1e-12);
        assert!((dec_v1.algorithm.dd_deadband - 0.0).abs() < 1e-12);
        assert_eq!(dec_v1.algorithm.top_k, 0);
        assert_eq!(dec_v1.enc_w1, w_v2.enc_w1);
    }

    #[test]
    fn drawdown_hazard_smoother_asymmetric_ema_and_deadband_suppress_jitter() {
        let algo = AllocationAlgorithm {
            dd_ema_alpha_up: 0.40,
            dd_ema_alpha_down: 0.08,
            dd_deadband: 0.06,
            drawdown_exit_thresh: 0.70,
            ..AllocationAlgorithm::default()
        };
        let mut sm = DrawdownHazardSmoother::new();
        let (_, ema0, eff0) = sm.update(0.20, &algo);
        assert!((ema0 - 0.20).abs() < 1e-12);
        assert!((eff0 - 0.20).abs() < 1e-12);

        // Small jitter +/- 0.08 around 0.20 stays inside deadband -> effective does NOT flap!
        let mut eff_changes = 0usize;
        let mut last_eff = eff0;
        for step in 0..10 {
            let raw = if step % 2 == 0 { 0.26 } else { 0.14 };
            let (_, _ema, eff) = sm.update(raw, &algo);
            if (eff - last_eff).abs() > 1e-12 {
                eff_changes += 1;
                last_eff = eff;
            }
        }
        assert_eq!(eff_changes, 0, "deadband must damp hourly hazard jitter");

        // Sharp crash spike -> rises rapidly via alpha_up (0.40) and crosses emergency threshold immediately.
        let mut crossed_step = None;
        for step in 0..8 {
            let (_, ema, eff) = sm.update(0.90, &algo);
            if eff >= 0.70 {
                assert!((eff - ema).abs() < 1e-12);
                crossed_step = Some(step);
                break;
            }
        }
        assert!(
            crossed_step.is_some_and(|s| s <= 4),
            "crash spike must trigger fast risk-off, crossed at {:?}",
            crossed_step
        );

        // Sudden 1-bar dip after crash -> decays slowly via alpha_down (0.08), preventing whipsaw re-entry!
        let ema_peak = sm.current_ema();
        let (_, ema_after_dip, _) = sm.update(0.10, &algo);
        let expected_drop = 0.08 * (ema_peak - 0.10);
        assert!(((ema_peak - ema_after_dip) - expected_drop).abs() < 1e-9);
    }

    #[test]
    fn aras_core_engine_load_or_init_and_step_and_allocate_end_to_end() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "aras_core_engine_test_{}",
            fnv1a_hash(b"engine_e2e") ^ std::process::id() as u64
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let live_path = tmp_dir.join("live.bin");
        let seed_path = tmp_dir.join("seed.bin");

        // 1. Neither live nor seed exists -> honest untrained fallback.
        let untrained_eng = ArasCoreEngine::load_or_init(&live_path, Some(&seed_path));
        assert!(!untrained_eng.is_trained());
        assert!(!untrained_eng.status_view().trained);

        // 2. Save trained seed weights -> load_or_init picks up seed seamlessly.
        let mut w = ArasCoreWeights::new_untrained(ArasCoreConfig::default(), 55);
        w.generation = 1;
        w.trained_samples = 250_000;
        w.is_trained = true;
        // Ensure positive q50 and continuation prob so edge & trend gates clear on uptrending test bars.
        w.quantile_b[4] = 0.03;
        w.quantile_b[10] = 0.05;
        w.trend_cont_b[0] = 1.5;
        w.dd_hazard_b[1] = -2.0; // low 24h hazard (~12%)
        w.dd_hazard_b[3] = -2.0; // low 7d hazard (~12%)
        assert!(save_aras_core_atomic(&w, &seed_path).is_ok());

        let mut eng = ArasCoreEngine::load_or_init(&live_path, Some(&seed_path));
        assert!(eng.is_trained());
        assert_eq!(eng.status_view().generation, 1);
        assert_eq!(eng.status_view().weights_crc32c_hex.len(), 8);

        // 3. Build 90 chronological hourly bars for BTC/ETH/SOL and run step_and_allocate.
        let mut bars_by_sym: HashMap<String, Vec<Bar>> = HashMap::new();
        let t0 = 1_700_000_000_000i64;
        for (idx, sym) in ["BTCUSDT", "ETHUSDT", "SOLUSDT"].iter().enumerate() {
            let mut v = Vec::with_capacity(90);
            let mut px = 100.0 * (idx as f64 + 1.0);
            for t in 0..90 {
                let open = px;
                let close = px * (1.0 + 0.001 * ((t + idx) as f64 * 0.2).sin() + 0.0005);
                let high = open.max(close) * 1.003;
                let low = open.min(close) * 0.997;
                v.push(Bar {
                    open_time_ms: t0 + t as i64 * 3_600_000,
                    open,
                    high,
                    low,
                    close,
                    volume: 1000.0 + (t as f64 * 10.0),
                });
                px = close;
            }
            bars_by_sym.insert((*sym).to_string(), v);
        }

        let cur_w: HashMap<String, f64> = HashMap::new();
        let caps = HardRiskConstraints {
            max_coin_pct: 0.40,
            user_reserve_floor: 0.15,
            daily_loss_stop_hit: false,
            drawdown_pause_hit: false,
            fee_bps_roundtrip: 20.0,
            ..HardRiskConstraints::default()
        };
        let dec = eng.step_and_allocate(&bars_by_sym, &cur_w, 1.0, &caps, None);
        assert!(dec.trained);
        assert_eq!(dec.decisions.len(), 3);
        assert!(dec.cash_weight >= caps.user_reserve_floor - 1e-9);
        assert!(!dec.executable_trades.is_empty());
        assert!((0.0..=1.0).contains(&dec.market_dd_hazard_ema));

        // 4. Calling again with identical overlapping window is idempotent and enforces news_caution_cap.
        let dec_capped = eng.step_and_allocate(&bars_by_sym, &cur_w, 1.0, &caps, Some(0.25));
        let sum_capped: f64 = dec_capped.target_weights.values().sum();
        assert!(sum_capped <= 0.25 + 1e-9, "news_caution_cap must cap invested sum, got {sum_capped}");
        assert!(dec_capped.exposure_governor <= 0.25 + 1e-9);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn embedded_trained_aras_core_asset_decodes_cleanly() {
        let w = match load_embedded_aras_core() {
            Ok(w) => w,
            Err(e) => panic!("embedded assets/aras-core-v1.bin failed CRC32C decode: {e}"),
        };
        assert!(w.is_trained);
        assert!(w.model_version >= 3);
        assert!(w.trained_samples >= 500_000);
        assert_eq!(w.cfg.d_in, N_MODEL);
        assert_eq!(w.cfg.d_latent, 48);
        assert_eq!(w.cfg.stm_len, 16);
        assert!(w.param_count() >= 24022);
        assert!(w.algorithm.dd_ema_alpha_up < 1.0);
        assert!(w.algorithm.dd_ema_alpha_down < w.algorithm.dd_ema_alpha_up);
        assert!(w.algorithm.dd_deadband > 0.0);
        assert!(w.algorithm.top_k >= 4);
        assert!(w.algorithm.rebalance_cadence_h >= 12);
    }

    #[test]
    fn stepjepa_v4_adaptive_halting_step_decoder_and_online_meta_adaptation() {
        let cfg = ArasCoreConfig::default();
        let w = ArasCoreWeights::new_untrained(cfg, 777);
        assert_eq!(w.model_version, 4);
        assert!(w.is_v4());
        assert_eq!(w.param_count(), 28775);

        // 1. CRC32C v4 binary roundtrip preserves all StepJEPA weights bit-identically
        let bin = encode_aras_core_binary(&w).expect("encode v4");
        let dec = decode_aras_core_binary(&bin).expect("decode v4");
        assert_eq!(dec, w);

        // 2. Adaptive halting & Step Decoder D produce finite reasoning trace (1..=4 steps)
        let mut st = ArasCoreRecurrentState::new(&cfg);
        let feat = vec![0.15f64; cfg.d_in];
        let pred = dec.forward_step(&feat, &mut st).expect("forward_step v4");
        assert!((1..=STEP_JEPA_MAX_STEPS).contains(&pred.reasoning_steps_used));
        assert_eq!(pred.step_trace.len(), pred.reasoning_steps_used);
        let alpha_sum: f64 = pred.step_trace.iter().map(|s| s.alpha_weight).sum();
        assert!((alpha_sum - 1.0).abs() < 1e-6, "stick-breaking alphas must sum to 1.0, got {alpha_sum}");
        assert_eq!(pred.step_1_latent.len(), cfg.d_latent);
        assert!(pred.step_trace[0].summary.contains("Step 1:"));

        // 3. Online Fixed-Share Hedge shifts toward CashPreserve in a crash and toward ConvictionLeaders in a bull rally!
        let mut meta = OnlineStepJepaMetaLearner::new();
        let mut w_crash: [HashMap<String, f64>; 5] = Default::default();
        w_crash[1].insert("BTCUSDT".into(), 0.45);
        w_crash[2].insert("BTCUSDT".into(), 0.70);
        w_crash[3].insert("BTCUSDT".into(), 0.90);
        w_crash[4].insert("BTCUSDT".into(), 0.90);
        let mut px = 100.0;
        for _ in 0..30 {
            let mut closes = HashMap::new();
            closes.insert("BTCUSDT".into(), px);
            meta.update_from_realized_closes(&closes, &w_crash, 0.001);
            px *= 0.985; // sustained crash
        }
        assert!(
            meta.pi[0] > meta.pi[3],
            "CashPreserve ({:.3}) must outweigh ConvictionLeaders ({:.3}) during sustained crash",
            meta.pi[0],
            meta.pi[3]
        );
        // Now reverse into sustained recovery: Fixed-Share must wake up ConvictionLeaders automatically!
        for _ in 0..60 {
            let mut closes = HashMap::new();
            closes.insert("BTCUSDT".into(), px);
            meta.update_from_realized_closes(&closes, &w_crash, 0.001);
            px *= 1.018;
        }
        assert!(
            meta.pi[3] > meta.pi[0],
            "ConvictionLeaders ({:.3}) must wake up and outweigh CashPreserve ({:.3}) in bull recovery",
            meta.pi[3],
            meta.pi[0]
        );
    }

    #[test]
    fn capital_aware_slot_solver_scales_from_100_to_100k_with_zero_cap_breach() {
        let raw = vec![0.075, 0.065, 0.050, 0.042, 0.036, 0.0315, 0.0005];
        let cur = vec![0.0; 7];
        let elig = vec![true; 7];

        // 1. $100 account ($11 min ticket, 24% coin cap): consolidates 30% ($30) into Top 2 leaders >= $11 each!
        let w100 = project_capital_aware_weights(&raw, &cur, &elig, 100.0, 11.0, 0.24, 0.88);
        let active_100: Vec<f64> = w100.iter().copied().filter(|&w| w > 1e-9).collect();
        assert_eq!(active_100.len(), 2, "expected 2 executable slots on $100: {w100:?}");
        for &w in &active_100 {
            assert!(w * 100.0 >= 10.99, "slot must clear $11 min ticket: ${:.2}", w * 100.0);
            assert!(w <= 0.24 + 1e-9, "slot must never breach 24% cap: {w}");
        }
        assert!((w100.iter().sum::<f64>() - 0.30).abs() < 1e-6, "exact 30% risk budget preserved");

        // 2. $100 account during bear/crash (5% = $5 < $11): stays cleanly 100% cash!
        let bear = vec![0.02, 0.015, 0.015, 0.0, 0.0, 0.0, 0.0];
        let w_bear = project_capital_aware_weights(&bear, &cur, &elig, 100.0, 11.0, 0.24, 0.88);
        assert!(w_bear.iter().all(|&w| w == 0.0), "bear < $11 must stay 100% cash");

        // 3. $10,000 vs $100,000 accounts: 100% scale-invariant (both prune the 0.05% ghost tail identically!)
        let w10k = project_capital_aware_weights(&raw, &cur, &elig, 10_000.0, 11.0, 0.24, 0.88);
        let w100k = project_capital_aware_weights(&raw, &cur, &elig, 100_000.0, 11.0, 0.24, 0.88);
        assert_eq!(w10k[6], 0.0, "0.05% demoted-expert dust pruned on $10k");
        assert_eq!(w100k[6], 0.0, "0.05% demoted-expert dust pruned on $100k");
        for i in 0..7 {
            assert!((w10k[i] - w100k[i]).abs() < 1e-9, "$10k and $100k must be scale-invariant at idx {i}");
        }
    }

    #[test]
    fn online_residual_calibrator_improves_brier_self_gates_and_persists_across_restart() {
        let mut cal = OnlineResidualCalibrator::new(48);
        let latent = vec![0.5f32; 48];
        let mut px = 100.0;
        for step in 0..120 {
            cal.advance_bar_clock();
            let (_c24, _c7d) = cal.observe_and_calibrate_symbol("BTCUSDT", &latent, 0.75, 0.75, px, px * 0.995, 0.01);
            px *= 1.001;
            if step < 24 {
                assert_eq!(cal.trust_alpha(), 0.0, "must remain gated at 0 before 48 realizations");
            }
        }
        assert!(cal.n_realized >= 90);
        assert!(
            cal.online_brier_ema < cal.base_brier_ema,
            "online calibrator must beat frozen base Brier ({:.4} < {:.4})",
            cal.online_brier_ema,
            cal.base_brier_ema
        );
        assert!(cal.trust_alpha() > 0.5, "self-gate must engage when out-of-sample Brier improves");
        let (adj24, _) = cal.observe_and_calibrate_symbol("BTCUSDT", &latent, 0.75, 0.75, px, px * 0.995, 0.01);
        assert!(adj24 < 0.70, "calibrated hazard must move downward from over-pessimistic 0.75: {adj24}");

        let w = load_embedded_aras_core().expect("embedded ARASCOR1 v4");
        let mut eng1 = ArasCoreEngine::from_weights(w.clone(), None, None, false);
        eng1.online_meta.pi = [0.10, 0.15, 0.25, 0.35, 0.15];
        eng1.online_meta.calibrator = cal;
        let saved = eng1.export_online_state_json().expect("serialize online state");

        let mut eng2 = ArasCoreEngine::from_weights(w, None, None, false);
        eng2.import_online_state_json(&saved).expect("restore online state");
        assert!((eng2.online_meta.pi[3] - 0.35).abs() < 1e-9);
        assert_eq!(eng2.online_meta.calibrator.n_realized, eng1.online_meta.calibrator.n_realized);
        assert!((eng2.online_meta.calibrator.bias_dd - eng1.online_meta.calibrator.bias_dd).abs() < 1e-9);
        assert!(eng2.import_online_state_json("{\"pi\":[5.0,5.0,5.0,5.0,5.0]}").is_err());
    }

    #[test]
    fn cla1_episodic_memory_fast_weight_adapter_and_profit_take_work_causally() {
        let mut cal = OnlineResidualCalibrator::new(48);
        let mut px = 100.0f64;
        for step in 0..140u64 {
            let mut lat = vec![0.05f32; 48];
            lat[(step % 48) as usize] = 0.85;
            cal.advance_bar_clock();
            let (_c24, _c7d, _q50) = cal.observe_and_calibrate_symbol_v5(
                "BTCUSDT",
                &lat,
                0.70,
                0.70,
                -0.02, // frozen head overly bearish during steady climb
                px,
                px * 0.996,
                0.008,
                1.2,
            );
            px *= 1.0012;
        }
        assert!(cal.n_ret_realized >= 90);
        assert!(
            cal.online_ret_mse_ema < cal.base_ret_mse_ema,
            "fast-weight return adapter must beat biased base MSE ({:.6} < {:.6})",
            cal.online_ret_mse_ema,
            cal.base_ret_mse_ema
        );
        assert!(cal.trust_ret_alpha() > 0.25);
        assert!(
            !cal.episodic_entries.is_empty() && cal.episodic_entries.len() <= 256,
            "episodic memory must populate cleanly and stay bounded <= 256"
        );

        // Verify backward-compatible import of a legacy v3.4.0 JSON payload missing new CLA-1 fields
        let legacy_json = r#"{"pi":[0.2,0.2,0.2,0.2,0.2],"expert_equity":[1,1,1,1,1],"expert_peak":[1,1,1,1,1],"expert_dd":[0,0,0,0,0],"last_expert_weights":[{},{},{},{},{}],"last_closes":{},"smooth24":[{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false}],"smooth7d":[{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false},{"ema":0,"effective":0,"last_raw":0,"initialized":false}],"latent_pred_queue":{},"surprise_ema_mean":0,"surprise_ema_var":0.04,"surprise_init":false,"last_surprise_z":0,"last_avg_depth":1,"latest_step_trace":[]}"#;
        let w = load_embedded_aras_core().expect("embedded ARASCOR1 v4");
        let mut eng = ArasCoreEngine::from_weights(w, None, None, false);
        eng.import_online_state_json(legacy_json)
            .expect("legacy v3.4.0 online state must migrate cleanly");

        // Verify off-cadence parabolic profit-take trim locks 35% of an extended winner cleanly
        let mut algo = AllocationAlgorithm::default();
        algo.trailing_stop_vol_mult = 3.0;
        let caps = HardRiskConstraints::default();
        let inp = vec![SymbolAllocationInput {
            symbol: "BTCUSDT".into(),
            shariah_green: true,
            managed_allowed: true,
            realized_vol_24h: 0.006, // daily_vol ~ 2.94%, 4.5x = 13.2%
            realized_vol_30d: 0.006,
            spread_est: 0.0002,
            current_weight: 0.20,
            bars_held: 48,
            bars_since_exit: 100,
            ret_1h_z: -1.1, // momentum stalling
            xs_rs_rank_24h: 0.5,
            xs_rs_blend: 0.5,
            trend_score: 0.8,
            q50_expected_ret: -0.006,
            model_rs_rank: 0.5,
            p_dd_24h: 0.36,
            p_dd_7d: 0.20,
            trailing_dd_from_peak: 0.01,
            is_rebalance_bar: false, // off-cadence!
            short_trend_score: 0.5,
            unrealized_ret: 0.16, // +16% winner!
            eligibility_score: 0.0,
            profit_trimmed: false,
        }];
        let plan = compute_target_weights(&inp, 0.10, &caps, &algo);
        assert!(plan.decisions[0].should_trade, "parabolic winner must trim off-cadence");
        assert!(
            (plan.decisions[0].executable_weight - 0.13).abs() < 1e-6,
            "expected 65% retained (0.13), got {}",
            plan.decisions[0].executable_weight
        );
    }

    trait OptionExt<T> {
        fn copied_or_err(self) -> T;
    }
    impl OptionExt<CauseAttribution> for Option<&CauseAttribution> {
        fn copied_or_err(self) -> CauseAttribution {
            match self {
                Some(v) => v.clone(),
                None => panic!("missing expected CauseAttribution"),
            }
        }
    }
}
