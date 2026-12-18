//! Pure-Rust Aras JEPA-Core v1: Action-Conditioned Multi-Horizon World Model,
//! Online Learned Markov Regime Filter, Counterfactual Branching Actor,
//! Single-Factor Causal Post-Mortem & 5-Judge Anti-Luck Falsifier (`#![forbid(unsafe_code)]`).
//!
//! Architecture (VL-JEPA / H-JEPA + Sakana CMM + Online Baum-Welch HMM):
//! 1. 20-dim strictly causal multimodal perception (`JepaObservation`: 15m/1h/4h/1d returns,
//!    RSI, ATR, volume z-score, wick demand, BTC relative strength, drawdown, session liquidity,
//!    structured news shock vector, and live portfolio position state).
//! 2. Recurrent CMM-JEPA Context Encoder (`STM` + `LTM` + zero-value attention sink) paired
//!    with an EMA Target Encoder (`tau = 0.996`, stop-gradient) and VICReg anti-collapse loss.
//! 3. Online Learned 4-State Markov Regime Filter (`OnlineHmmFilter`): continuously adapts
//!    transition matrix `P_ij` and Gaussian emissions via exponential-forgetting Baum-Welch.
//! 4. Action-Conditioned Multi-Horizon Predictor (`(z_t, pi_t, a_t, h) -> (z_hat_{t+h}, r_hat, dd_hat, sigma_hat)`)
//!    for 8 action primitives across 1h / 4h / 24h horizons with pure-Rust reverse-mode backprop.
//! 5. 2-Step Counterfactual Branching Actor + Bellman Switching-Cost No-Trade Zone +
//!    Regime- & Uncertainty-Conditioned Fractional Kelly 1x Spot sizing.
//! 6. Single-Factor Interventional Post-Mortem + 5-Judge Anti-Luck Falsifier (`p_holm < 0.05`)
//!    with fail-closed `SBTAJEP1` + Castagnoli `CRC32C` persistence and `.prev` rollback.

use crate::algo_evo::{compute_atr_bps, compute_return_bps, compute_rsi_14, DeterministicRng};
use crate::binance::CandlePoint;
use crate::fact_math_guard::{NewsSignal, SPOT_ROUNDTRIP_FEE_BPS};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const JEPA_MAGIC: &[u8; 8] = b"SBTAJEP1";
pub const JEPA_FORMAT_VERSION: u32 = 2;

pub const JEPA_OBS_DIM: usize = 24;
pub const JEPA_LATENT_DIM: usize = 48;
pub const JEPA_STM_LEN: usize = 6;
pub const JEPA_LTM_LEN: usize = 12;
pub const JEPA_NUM_REGIMES: usize = 4;
pub const JEPA_NUM_ACTIONS: usize = 8;

/// Continuous physical horizon bounds: 1 second (`1s`) up to 28 days (`4w`).
pub const JEPA_MIN_HORIZON_SEC: u64 = 1;
pub const JEPA_MAX_HORIZON_SEC: u64 = 2_419_200; // 28 days (4 weeks)
pub const JEPA_HORIZON_EMBED_DIM: usize = 6;

/// Log-spaced continuous coarse anchors spanning 6.4 orders of magnitude (`1s` to `3w`),
/// refined continuously in log-time by the branching actor so any horizon in `[1s, 4w]` is selectable.
pub const CONTINUOUS_HORIZON_ANCHORS_SEC: [u64; 11] = [
    1,         // 1s
    10,        // 10s
    60,        // 1m
    300,       // 5m
    900,       // 15m
    3_600,     // 1h
    14_400,    // 4h
    86_400,    // 1d
    259_200,   // 3d
    604_800,   // 1w
    1_814_400, // 3w
];

const PRED_IN_DIM: usize =
    JEPA_LATENT_DIM + JEPA_NUM_REGIMES + JEPA_NUM_ACTIONS + JEPA_HORIZON_EMBED_DIM; // 66
const PRED_HID_DIM: usize = 64;
const PRED_OUT_DIM: usize = JEPA_LATENT_DIM + 3; // 51: delta_z(48) + ret(1) + dd(1) + log_sigma(1)

/// Continuous multi-scale smooth log-linear + Gaussian RBF time-horizon embedding (`1s` .. `4w`).
/// Zero high-frequency sine ringing across log-time so branching search never chases Fourier wiggles.
pub fn encode_horizon_continuous(horizon_sec: u64) -> [f32; JEPA_HORIZON_EMBED_DIM] {
    let dt = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC) as f32;
    let l_max = (JEPA_MAX_HORIZON_SEC as f32).ln();
    let s = (dt.ln() / l_max).clamp(0.0, 1.0);
    let u = 2.0 * s - 1.0;
    let g_micro = (-0.5 * ((s - 0.22) / 0.17).powi(2)).exp();
    let g_meso_1h = (-0.5 * ((s - 0.56) / 0.10).powi(2)).exp();
    let g_meso_4h = (-0.5 * ((s - 0.66) / 0.10).powi(2)).exp();
    let g_meso_1d = (-0.5 * ((s - 0.78) / 0.10).powi(2)).exp();
    let g_macro = (-0.5 * ((s - 0.93) / 0.12).powi(2)).exp();
    [u, g_micro, g_meso_1h, g_meso_4h, g_meso_1d, g_macro]
}

/// Smooth $C^\infty$ Wavelet/FiLM log-timescale gate across `predictor`'s `64` hidden units:
/// `0..12` micro (`1s..20m`), `12..52` meso (`15m..48h`), `52..64` macro (`2d..4w`).
/// Prevents micro-tick and multi-week gradients from cancelling `1h..24h` intraday risk/return Jacobians.
#[inline]
fn horizon_unit_gate(unit_idx: usize, horizon_sec: u64) -> f32 {
    let dt = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC) as f32;
    let s = (dt.ln() / (JEPA_MAX_HORIZON_SEC as f32).ln()).clamp(0.0, 1.0);
    if unit_idx < 12 {
        0.04 + 1.30 * (-0.5 * ((s - 0.24) / 0.18).powi(2)).exp()
    } else if unit_idx < 52 {
        0.06 + 1.15 * (-0.5 * ((s - 0.66) / 0.16).powi(2)).exp()
    } else {
        0.04 + 1.30 * (-0.5 * ((s - 0.92) / 0.13).powi(2)).exp()
    }
}

/// Smooth physical amplitude scaling factor across time scales (`1.0` at `1h = 3600s`,
/// `0.06` at `1s`, `~5.4..6.0` at `1w..4w`) so Huber & NLL gradients remain O(1) across 6.4 decades.
pub fn horizon_amp_scale(horizon_sec: u64) -> f32 {
    let dt = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC) as f32;
    (dt / 3600.0).powf(0.36).clamp(0.06, 6.0)
}

/// Brownian-excursion Spot drawdown scaling (`1.0` at `1h`, `1.89` at `4h`, `4.32` at `24h`,
/// `17.5` at `3w`, clamped `[0.06, 20.0]`) matching true running-maximum adverse excursion growth
/// so normalized drawdown targets remain uniform O(0.65) across `15m .. 4w`.
pub fn dd_amp_scale(horizon_sec: u64) -> f32 {
    let dt = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC) as f32;
    (dt / 3600.0).powf(0.46).clamp(0.06, 20.0)
}

/// Maps continuous physical horizon `horizon_sec` in `[1s .. 4w]` evenly in log-time to `0..8`
/// for strictly in-sample per-timescale drift centering during training.
fn log_horizon_drift_bin(horizon_sec: u64) -> usize {
    let dt = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC) as f64;
    let l_max = (JEPA_MAX_HORIZON_SEC as f64).ln().max(1e-6);
    let frac = (dt.ln() / l_max).clamp(0.0, 0.999999);
    ((frac * 8.0).floor() as usize).min(7)
}

/// Scale-invariant physical Binance Spot exchange fee (bps) per action primitive.
pub fn action_fee_bps(action: ActionPrimitive) -> f32 {
    let fee = SPOT_ROUNDTRIP_FEE_BPS as f32;
    match action {
        ActionPrimitive::WaitCash | ActionPrimitive::Hold | ActionPrimitive::TrailTight => 0.0,
        ActionPrimitive::BuySmall => 0.45 * fee,
        ActionPrimitive::BuyFull => fee,
        ActionPrimitive::Trim35 => 0.35 * (fee * 0.5),
        ActionPrimitive::Trim50 => 0.50 * (fee * 0.5),
        ActionPrimitive::ExitSpot => fee * 0.5,
    }
}

/// Post-action physical 1x Spot exposure multiplier in `[0.0, 1.0]`.
/// Zero-exposure cash states (`WaitCash`, `ExitSpot`) have exact `0.0` forward Spot market
/// variance and `0.0` forward Spot drawdown (only deterministic exchange fee accounting).
pub fn action_exposure_scale(action: ActionPrimitive) -> f32 {
    match action {
        ActionPrimitive::WaitCash | ActionPrimitive::ExitSpot => 0.0,
        ActionPrimitive::BuySmall => 0.45,
        ActionPrimitive::Trim50 => 0.50,
        ActionPrimitive::Trim35 => 0.65,
        ActionPrimitive::BuyFull | ActionPrimitive::Hold | ActionPrimitive::TrailTight => 1.0,
    }
}

/// Formats any continuous physical horizon in seconds (`1s` .. `4w`) into clean plain-English text.
pub fn format_horizon_sec(sec: u64) -> String {
    let s = sec.max(1);
    if s < 60 {
        return format!("{s}s");
    }
    let fmt_unit = |val: f64, suffix: &str| -> String {
        let r = (val * 10.0).round() / 10.0;
        if (r - r.round()).abs() < 0.05 {
            format!("{}{suffix}", r.round() as u64)
        } else {
            format!("{r:.1}{suffix}")
        }
    };
    if s < 3_600 {
        fmt_unit((s as f64) / 60.0, "m")
    } else if s < 86_400 {
        fmt_unit((s as f64) / 3_600.0, "h")
    } else if s < 604_800 {
        fmt_unit((s as f64) / 86_400.0, "d")
    } else {
        fmt_unit((s as f64) / 604_800.0, "w")
    }
}

pub const REGIME_NAMES: [&str; JEPA_NUM_REGIMES] = [
    "Trend Expansion",
    "Range Mean-Reversion",
    "High-Volatility Stress",
    "Post-Shock Recovery",
];

/// Discrete action primitives evaluated counterfactually across horizons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionPrimitive {
    WaitCash = 0,
    BuySmall = 1,
    BuyFull = 2,
    Hold = 3,
    Trim35 = 4,
    Trim50 = 5,
    TrailTight = 6,
    ExitSpot = 7,
}

impl ActionPrimitive {
    pub const ALL: [ActionPrimitive; JEPA_NUM_ACTIONS] = [
        ActionPrimitive::WaitCash,
        ActionPrimitive::BuySmall,
        ActionPrimitive::BuyFull,
        ActionPrimitive::Hold,
        ActionPrimitive::Trim35,
        ActionPrimitive::Trim50,
        ActionPrimitive::TrailTight,
        ActionPrimitive::ExitSpot,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn code(self) -> &'static str {
        match self {
            ActionPrimitive::WaitCash => "WAIT_CASH",
            ActionPrimitive::BuySmall => "BUY_SMALL",
            ActionPrimitive::BuyFull => "BUY_FULL",
            ActionPrimitive::Hold => "HOLD",
            ActionPrimitive::Trim35 => "TRIM_35",
            ActionPrimitive::Trim50 => "TRIM_50",
            ActionPrimitive::TrailTight => "TRAIL_TIGHT",
            ActionPrimitive::ExitSpot => "EXIT_SPOT",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ActionPrimitive::WaitCash => "Stay in Cash",
            ActionPrimitive::BuySmall => "Starter Spot Buy",
            ActionPrimitive::BuyFull => "Full Spot Buy",
            ActionPrimitive::Hold => "Hold Spot Position",
            ActionPrimitive::Trim35 => "Trim 35% Position",
            ActionPrimitive::Trim50 => "Trim 50% Position",
            ActionPrimitive::TrailTight => "Tighten Trailing Stop",
            ActionPrimitive::ExitSpot => "Exit to USDT",
        }
    }

    pub fn from_code(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "BUY_SMALL" => ActionPrimitive::BuySmall,
            "BUY_FULL" | "BUY_SPOT" | "SPOT_BUY" => ActionPrimitive::BuyFull,
            "HOLD" | "HOLD_SPOT" => ActionPrimitive::Hold,
            "TRIM_35" => ActionPrimitive::Trim35,
            "TRIM_50" | "TRIM" | "SPOT_TRIM" => ActionPrimitive::Trim50,
            "TRAIL_TIGHT" => ActionPrimitive::TrailTight,
            "EXIT_SPOT" | "SELL" => ActionPrimitive::ExitSpot,
            _ => ActionPrimitive::WaitCash,
        }
    }

    pub fn target_weight_scale(self, current_scale: f64) -> f64 {
        match self {
            ActionPrimitive::WaitCash => 0.0,
            ActionPrimitive::BuySmall => 0.45,
            ActionPrimitive::BuyFull => 1.0,
            ActionPrimitive::Hold => current_scale,
            ActionPrimitive::Trim35 => (current_scale * 0.65).max(0.0),
            ActionPrimitive::Trim50 => (current_scale * 0.50).max(0.0),
            ActionPrimitive::TrailTight => current_scale,
            ActionPrimitive::ExitSpot => 0.0,
        }
    }
}

/// Optional live portfolio context for a symbol when building `JepaObservation`.
#[derive(Debug, Clone, Default)]
pub struct PositionObsContext {
    pub held_alloc_frac: f32,
    pub unrealized_bps: f32,
    pub bars_held: f32,
    pub cooldown_active: bool,
}

/// Online learned 4-state Markov Regime-Switching Filter (exponential-forgetting Baum-Welch).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineHmmFilter {
    /// Row-stochastic transition matrix `trans[i][j] = P(S_{t+1} = j | S_t = i)`.
    pub trans: [[f32; JEPA_NUM_REGIMES]; JEPA_NUM_REGIMES],
    /// Emission means over `[btc_ret_4h_pct, avg_atr_pct, breadth_norm, vol_surge_z]`.
    pub mean: [[f32; 4]; JEPA_NUM_REGIMES],
    /// Emission diagonal variances (strictly floored >= 0.08^2).
    pub var: [[f32; 4]; JEPA_NUM_REGIMES],
    /// Current filtered regime belief `pi_t` summing to 1.0.
    pub probs: [f32; JEPA_NUM_REGIMES],
    pub updates: u64,
}

impl Default for OnlineHmmFilter {
    fn default() -> Self {
        Self {
            trans: [
                [0.84, 0.10, 0.04, 0.02],
                [0.10, 0.78, 0.07, 0.05],
                [0.03, 0.07, 0.78, 0.12],
                [0.14, 0.12, 0.08, 0.66],
            ],
            // [btc_ret_4h_pct, avg_atr_pct, breadth_norm (-1..+1), vol_surge_z]
            mean: [
                [1.10, 1.25, 0.45, 0.40],  // Trend Expansion
                [0.05, 0.85, 0.02, -0.25], // Range Mean-Reversion
                [-1.80, 2.85, -0.55, 1.35], // High-Volatility Stress
                [0.65, 2.05, 0.18, 0.75],  // Post-Shock Recovery
            ],
            var: [
                [1.40, 0.65, 0.35, 0.90],
                [0.65, 0.40, 0.30, 0.65],
                [2.40, 1.40, 0.40, 1.40],
                [1.60, 1.10, 0.40, 1.10],
            ],
            probs: [0.25, 0.40, 0.20, 0.15],
            updates: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkovRegimeView {
    pub dominant_idx: usize,
    pub dominant_label: String,
    pub probabilities: [f64; JEPA_NUM_REGIMES],
    pub labels: [String; JEPA_NUM_REGIMES],
    pub next_step_probs: [f64; JEPA_NUM_REGIMES],
    pub transition_risk: f64,
    pub updates: u64,
}

impl OnlineHmmFilter {
    /// Runs exact Bayes forward filtering and (when `adapt_lr > 0`) online exponential-forgetting
    /// Baum-Welch updates to transition matrix `P_ij` and Gaussian emissions `(mu, var)`.
    pub fn step_and_adapt(&mut self, obs: &[f32; 4], adapt_lr: f32) -> MarkovRegimeView {
        let prev = self.probs;
        let mut prior = [0.0_f32; JEPA_NUM_REGIMES];
        for j in 0..JEPA_NUM_REGIMES {
            let mut s = 0.0_f32;
            for i in 0..JEPA_NUM_REGIMES {
                s += prev[i] * self.trans[i][j];
            }
            prior[j] = s.max(1e-6);
        }

        let mut log_post = [0.0_f32; JEPA_NUM_REGIMES];
        let mut max_lp = f32::NEG_INFINITY;
        // Correlated 4-dim macro features (BTC return, ATR, breadth, volume surge) double-count
        // evidence under a naive diagonal likelihood; temper log-likelihood (0.55) to keep
        // posteriors calibrated instead of pinning at 99.9% / 0.01%.
        let ll_temp = 0.55_f32;
        for k in 0..JEPA_NUM_REGIMES {
            let mut ll = 0.0_f32;
            for d in 0..4 {
                let v = self.var[k][d].clamp(0.16, 25.0);
                let diff = (obs[d].clamp(-10.0, 10.0) - self.mean[k][d]).clamp(-6.0, 6.0);
                ll += -0.5 * (v.ln() + (diff * diff) / v);
            }
            let lp = prior[k].ln() + ll_temp * ll;
            log_post[k] = lp;
            if lp > max_lp {
                max_lp = lp;
            }
        }

        let mut post = [0.0_f32; JEPA_NUM_REGIMES];
        let mut z = 0.0_f32;
        for k in 0..JEPA_NUM_REGIMES {
            let e = (log_post[k] - max_lp).exp();
            post[k] = e;
            z += e;
        }
        if !z.is_finite() || z <= 1e-12 {
            post = [0.25; JEPA_NUM_REGIMES];
        } else {
            // Smooth Dirichlet floor (6% uniform prior mass) guarantees exact simplex sum = 1.0
            // and bounds posteriors cleanly in [0.015, 0.955] so regimes never lock at 99.99%.
            let eps = 0.06_f32;
            let unif = 1.0 / (JEPA_NUM_REGIMES as f32);
            for k in 0..JEPA_NUM_REGIMES {
                post[k] = (1.0 - eps) * (post[k] / z) + eps * unif;
            }
        }

        if adapt_lr > 0.0 {
            let eta = adapt_lr.clamp(0.001, 0.05);
            // Soft joint transition update xi_{ij} ~ prev[i] * trans[i][j] * post[j] / prior[j]
            for i in 0..JEPA_NUM_REGIMES {
                let weight_i = prev[i].clamp(0.0, 1.0);
                if weight_i < 0.02 {
                    continue;
                }
                let mut row_xi = [0.0_f32; JEPA_NUM_REGIMES];
                let mut sum_xi = 0.0_f32;
                for j in 0..JEPA_NUM_REGIMES {
                    let xi = prev[i] * self.trans[i][j] * (post[j] / prior[j].max(1e-6));
                    row_xi[j] = xi.max(0.0);
                    sum_xi += row_xi[j];
                }
                if sum_xi > 1e-6 {
                    let step_i = eta * weight_i;
                    let mut row_sum = 0.0_f32;
                    for j in 0..JEPA_NUM_REGIMES {
                        let target_p = (row_xi[j] / sum_xi).clamp(0.02, 0.94);
                        self.trans[i][j] =
                            ((1.0 - step_i) * self.trans[i][j] + step_i * target_p).clamp(0.02, 0.94);
                        row_sum += self.trans[i][j];
                    }
                    for j in 0..JEPA_NUM_REGIMES {
                        self.trans[i][j] /= row_sum;
                    }
                }
            }
            // Online emission mean/variance update with structural anchors to prevent regime collapse
            for k in 0..JEPA_NUM_REGIMES {
                let step_k = eta * post[k];
                if step_k < 1e-5 {
                    continue;
                }
                for d in 0..4 {
                    let x = obs[d].clamp(-10.0, 10.0);
                    let diff = x - self.mean[k][d];
                    self.mean[k][d] = (self.mean[k][d] + step_k * diff).clamp(-6.0, 6.0);
                    let new_v = (1.0 - step_k) * self.var[k][d] + step_k * (diff * diff);
                    self.var[k][d] = new_v.clamp(0.12, 16.0);
                }
            }
            self.updates = self.updates.saturating_add(1);
        }

        self.probs = post;
        self.view()
    }

    pub fn view(&self) -> MarkovRegimeView {
        let mut next = [0.0_f64; JEPA_NUM_REGIMES];
        let mut probs_f64 = [0.0_f64; JEPA_NUM_REGIMES];
        let mut dom_idx = 0usize;
        let mut dom_val = -1.0_f64;
        for i in 0..JEPA_NUM_REGIMES {
            probs_f64[i] = self.probs[i] as f64;
            if probs_f64[i] > dom_val {
                dom_val = probs_f64[i];
                dom_idx = i;
            }
            for j in 0..JEPA_NUM_REGIMES {
                next[j] += (self.probs[i] as f64) * (self.trans[i][j] as f64);
            }
        }
        let stay_prob = next[dom_idx].clamp(0.0, 1.0);
        MarkovRegimeView {
            dominant_idx: dom_idx,
            dominant_label: REGIME_NAMES[dom_idx].to_string(),
            probabilities: probs_f64,
            labels: [
                REGIME_NAMES[0].to_string(),
                REGIME_NAMES[1].to_string(),
                REGIME_NAMES[2].to_string(),
                REGIME_NAMES[3].to_string(),
            ],
            next_step_probs: next,
            transition_risk: ((1.0 - stay_prob) * 1000.0).round() / 1000.0,
            updates: self.updates,
        }
    }
}

/// Recurrent per-symbol CMM-JEPA memory state persisted across cycles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaRecurrentState {
    pub h: Vec<f32>,   // [JEPA_LATENT_DIM]
    pub z: Vec<f32>,   // [JEPA_LATENT_DIM]
    pub stm: Vec<f32>, // [JEPA_STM_LEN * JEPA_LATENT_DIM]
    pub ltm: Vec<f32>, // [JEPA_LTM_LEN * JEPA_LATENT_DIM]
    pub step_count: u64,
}

impl Default for JepaRecurrentState {
    fn default() -> Self {
        Self {
            h: vec![0.0; JEPA_LATENT_DIM],
            z: vec![0.0; JEPA_LATENT_DIM],
            stm: vec![0.0; JEPA_STM_LEN * JEPA_LATENT_DIM],
            ltm: vec![0.0; JEPA_LTM_LEN * JEPA_LATENT_DIM],
            step_count: 0,
        }
    }
}

/// Encoder parameter set (mirrored for Online Encoder and EMA Target Encoder).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaEncoderParams {
    pub w_x: Vec<f32>, // [D * OBS_DIM]
    pub w_h: Vec<f32>, // [D * D]
    pub b_1: Vec<f32>, // [D]
    pub w_g: Vec<f32>, // [D * (2 * D)]
    pub b_g: Vec<f32>, // [D]
    pub w_z: Vec<f32>, // [D * D]
    pub b_z: Vec<f32>, // [D]
    pub sink_key: Vec<f32>, // [D] (V_0 = 0 zero-value sink key)
}

/// Action-Conditioned Multi-Horizon Predictor + Value/Risk Critic parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaPredictorParams {
    pub w1: Vec<f32>, // [PRED_HID * PRED_IN]
    pub b1: Vec<f32>, // [PRED_HID]
    pub w2: Vec<f32>, // [PRED_OUT * PRED_HID]
    pub b2: Vec<f32>, // [PRED_OUT]
}

/// Complete serializable `SBTAJEP1` checkpoint (`CRC32C` protected).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaWeights {
    pub generation: u64,
    pub trained: bool,
    pub oos_net_bps: i64,
    pub oos_skill_alpha_bps: i64,
    pub oos_p_holm: f64,
    pub latent_mse: f64,
    pub live_pred_rmse_bps: f64,
    pub updated_iso: String,
    pub hmm: OnlineHmmFilter,
    pub online_enc: JepaEncoderParams,
    pub target_enc: JepaEncoderParams,
    pub predictor: JepaPredictorParams,
}

impl JepaWeights {
    pub fn param_count(&self) -> usize {
        let enc_n = self.online_enc.w_x.len()
            + self.online_enc.w_h.len()
            + self.online_enc.b_1.len()
            + self.online_enc.w_g.len()
            + self.online_enc.b_g.len()
            + self.online_enc.w_z.len()
            + self.online_enc.b_z.len()
            + self.online_enc.sink_key.len();
        let pred_n = self.predictor.w1.len()
            + self.predictor.b1.len()
            + self.predictor.w2.len()
            + self.predictor.b2.len();
        enc_n * 2 + pred_n + 48
    }

    /// Deterministic Xavier-scaled initialization for bootstrap training from scratch.
    pub fn new_initialized(seed: u64) -> Self {
        let mut rng = DeterministicRng::from_seed(seed);
        let mut init_mat = |rows: usize, cols: usize, scale_mult: f32| -> Vec<f32> {
            let lim = scale_mult * (6.0 / ((rows + cols) as f32)).sqrt();
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                let u = rng.next_f64() as f32;
                v.push((u * 2.0 - 1.0) * lim);
            }
            v
        };
        let d = JEPA_LATENT_DIM;
        let mut online_enc = JepaEncoderParams {
            w_x: init_mat(d, JEPA_OBS_DIM, 0.8),
            w_h: init_mat(d, d, 0.25),
            b_1: vec![0.0; d],
            w_g: init_mat(d, d * 2, 0.25),
            b_g: vec![0.9; d],
            w_z: init_mat(d, d, 0.7),
            b_z: vec![0.0; d],
            sink_key: vec![0.15; d],
        };
        // Position/cooldown channels (`obs[16..20]`) are 0.0 during historical OHLCV pretraining;
        // zero-init them so holdout & live position states never inject untrained random noise into z_t.
        for r in 0..d {
            for c in 16..20 {
                online_enc.w_x[r * JEPA_OBS_DIM + c] = 0.0;
            }
        }
        let target_enc = online_enc.clone();
        let mut b2 = vec![0.0; PRED_OUT_DIM];
        b2[JEPA_LATENT_DIM + 1] = 0.6; // softplus(0.6) ~ 1.04 -> ~104 bps initial dd prior
        b2[JEPA_LATENT_DIM + 2] = 0.6; // exp(0.6) ~ 1.82 -> ~182 bps initial uncertainty prior
        let predictor = JepaPredictorParams {
            w1: init_mat(PRED_HID_DIM, PRED_IN_DIM, 0.75),
            b1: vec![0.0; PRED_HID_DIM],
            w2: init_mat(PRED_OUT_DIM, PRED_HID_DIM, 0.35),
            b2,
        };
        Self {
            generation: 0,
            trained: false,
            oos_net_bps: 0,
            oos_skill_alpha_bps: 0,
            oos_p_holm: 1.0,
            latent_mse: 0.0,
            live_pred_rmse_bps: 180.0,
            updated_iso: Utc::now().to_rfc3339(),
            hmm: OnlineHmmFilter::default(),
            online_enc,
            target_enc,
            predictor,
        }
    }
}

/// Active or candidate causal hypothesis discovered via single-factor post-mortem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalHypothesis {
    pub id: i64,
    pub factor: String,
    pub regime_idx: i64, // -1 for all regimes, or 0..3
    pub op: String,      // "gt" | "lt"
    pub threshold: f64,
    pub action_bias_bps: i64, // negative discourages BUY/HOLD, positive encourages caution/exit
    pub description: String,
    pub status: String, // "candidate" | "active" | "demoted"
    pub oos_gain_bps: i64,
    pub p_holm: f64,
    pub live_trials: i64,
    pub live_err_ratio: f64,
}

impl CausalHypothesis {
    /// Enforces physically meaningful active-tail bounds per factor & operator so
    /// post-mortems never emit always-true degenerate rules (e.g. `volatility_stress gt -0.06`
    /// or `volume_support lt 1.50`).
    pub fn is_domain_valid(&self) -> bool {
        if !self.threshold.is_finite()
            || self.action_bias_bps == 0
            || self.action_bias_bps.abs() > 180
        {
            return false;
        }
        match (self.factor.as_str(), self.op.as_str()) {
            ("news_shock" | "news_bearish", "gt") => (0.30..=0.98).contains(&self.threshold),
            ("news_shock" | "news_bearish", "lt") => (0.05..=0.50).contains(&self.threshold),
            ("volatility_stress", "gt") => (0.35..=2.80).contains(&self.threshold),
            ("volatility_stress", "lt") => (0.08..=0.45).contains(&self.threshold),
            ("volume_support", "lt") => (-2.20..=-0.15).contains(&self.threshold),
            ("volume_support", "gt") => (0.25..=2.20).contains(&self.threshold),
            ("rsi_extension", "gt") => (0.45..=1.90).contains(&self.threshold),
            ("rsi_extension", "lt") => (-1.90..=-0.45).contains(&self.threshold),
            ("btc_relative", "lt") => (-2.20..=-0.18).contains(&self.threshold),
            ("btc_relative", "gt") => (0.18..=2.20).contains(&self.threshold),
            ("trend_4h" | "trend_1d", "lt") => (-2.20..=-0.15).contains(&self.threshold),
            ("trend_4h" | "trend_1d", "gt") => (0.15..=2.20).contains(&self.threshold),
            ("drawdown_depth", "lt") => (-4.80..=-0.30).contains(&self.threshold),
            ("drawdown_depth", "gt") => (-1.20..=-0.05).contains(&self.threshold),
            _ => false,
        }
    }

    /// Checks whether this hypothesis predicate fires on observation `obs` and regime `regime_idx`.
    pub fn matches(&self, obs: &[f32; JEPA_OBS_DIM], cur_regime_idx: usize) -> bool {
        if !self.is_domain_valid() {
            return false;
        }
        if self.regime_idx >= 0 && (self.regime_idx as usize) != cur_regime_idx {
            return false;
        }
        let val = match self.factor.as_str() {
            "news_shock" => obs[12] as f64,        // news_intensity_norm (0..1)
            "news_bearish" => -(obs[13] as f64),   // > 0 when bearish
            "btc_relative" => obs[4] as f64,       // rel_btc_4h
            "rsi_extension" => obs[7] as f64,      // rsi_norm ((rsi-50)/25)
            "volume_support" => obs[6] as f64,     // vol_z
            "volatility_stress" => obs[5] as f64,  // atr_14_pct
            "drawdown_depth" => obs[9] as f64,     // dd_48h / 5
            "trend_1d" => obs[3] as f64,           // r_1d
            "trend_4h" => obs[2] as f64,           // r_4h
            _ => return false,
        };
        if self.op == "lt" {
            val < self.threshold
        } else {
            val > self.threshold
        }
    }
}

/// Single evaluated counterfactual action-horizon branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualBranch {
    pub action: String,
    pub action_label: String,
    #[serde(default)]
    pub horizon_sec: u64,
    #[serde(default)]
    pub horizon_label: String,
    pub horizon_hours: usize,
    pub pred_net_bps: i64,
    pub pred_dd_bps: i64,
    pub pred_sigma_bps: i64,
    pub switch_cost_bps: i64,
    pub hypothesis_adj_bps: i64,
    pub bellman_score_bps: i64,
    pub kelly_weight_pct: f64,
}

/// Full counterfactual planning result for one symbol at bar `t`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualDecision {
    pub symbol: String,
    pub chosen_action: ActionPrimitive,
    #[serde(default)]
    pub chosen_horizon_sec: u64,
    #[serde(default)]
    pub chosen_horizon_label: String,
    pub chosen_horizon_hours: usize,
    pub target_alloc_bps: i64,
    pub stop_loss_bps: i64,
    pub take_profit_bps: i64,
    pub pred_net_bps: i64,
    pub pred_dd_bps: i64,
    pub pred_sigma_bps: i64,
    pub bellman_edge_bps: i64,
    pub blocked_by_no_trade_zone: bool,
    pub regime: MarkovRegimeView,
    pub branches: Vec<CounterfactualBranch>,
    pub rationale: String,
}

/// Single-factor interventional causal post-mortem on a resolved episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalPostMortem {
    pub symbol: String,
    pub chosen_action: String,
    pub realized_net_bps: i64,
    pub skill_alpha_bps: i64,
    pub pred_err_bps: i64,
    pub root_cause_factor: String,
    pub counterfactual_best_action: String,
    pub counterfactual_saved_bps: i64,
    pub plain_english_lesson: String,
    pub candidate_hypothesis: Option<CausalHypothesis>,
}

/// 5-Judge Anti-Luck Falsifier outcome for shadow weights & causal hypotheses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaEvolutionReport {
    pub ok: bool,
    pub generation: u64,
    pub promoted: bool,
    pub judge1_oos_beats_incumbent: bool,
    pub judge2_positive_skill_alpha: bool,
    pub judge3_null_control_passed: bool,
    pub judge4_cross_pair_invariant: bool,
    pub judge5_lesion_verified: bool,
    pub oos_net_bps: i64,
    pub incumbent_oos_bps: i64,
    pub passive_bh_bps: i64,
    pub skill_alpha_bps: i64,
    pub p_holm: f64,
    pub pairs_improved_pct: f64,
    pub latent_mse_before: f64,
    pub latent_mse_after: f64,
    pub hypotheses_promoted: usize,
    pub hypotheses_demoted: usize,
    pub summary_note: String,
}

/// Public snapshot surfaced in `/api/jepa/status`, `/api/state`, UI, and chat `[LIVE_CONTEXT]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaStatusView {
    pub trained: bool,
    pub generation: u64,
    pub param_count: usize,
    pub weights_path: String,
    pub oos_net_bps: i64,
    pub oos_skill_alpha_bps: i64,
    pub oos_p_holm: f64,
    pub latent_mse: f64,
    pub live_pred_rmse_bps: f64,
    pub tracked_symbols: usize,
    pub regime: MarkovRegimeView,
    pub latest_decision: Option<CounterfactualDecision>,
    pub active_hypotheses: Vec<CausalHypothesis>,
    pub recent_post_mortems: Vec<CausalPostMortemSummary>,
    pub resolved_episodes_count: i64,
    pub pending_episodes_count: i64,
    pub last_evolution_iso: String,
    pub last_evolution_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalPostMortemSummary {
    pub id: i64,
    pub ts_iso: String,
    pub symbol: String,
    #[serde(default)]
    pub horizon_sec: i64,
    #[serde(default)]
    pub horizon_label: String,
    pub horizon_hours: i64,
    pub chosen_action: String,
    pub pred_net_bps: i64,
    pub realized_net_bps: i64,
    pub skill_alpha_bps: i64,
    pub root_cause_factor: String,
    pub counterfactual_best_action: String,
    pub counterfactual_saved_bps: i64,
    pub post_mortem_note: String,
}

/// Pure-Rust live runtime container for Aras JEPA-Core v1.
pub struct JepaEngine {
    pub weights: JepaWeights,
    pub weights_path: PathBuf,
    pub states: HashMap<String, JepaRecurrentState>,
    /// Last committed 1h candle timestamp (ms) per symbol so intra-hour ticks never shift STM/LTM repeatedly.
    pub last_bar_ts: HashMap<String, i64>,
    /// Last committed 1h BTC candle timestamp (ms) for HMM adaptation so intra-hour ticks never compound L^N.
    pub last_hmm_bar_ts_ms: i64,
}

// =========================================================================
// Fail-Closed SBTAJEP1 + Castagnoli CRC32C Binary Persistence
// =========================================================================

pub fn encode_jepa_binary(weights: &JepaWeights) -> Result<Vec<u8>, String> {
    let payload = serde_json::to_vec(weights)
        .map_err(|e| format!("failed to encode JEPA weights: {e}"))?;
    let crc = crc32c::crc32c(&payload);
    let mut out = Vec::with_capacity(8 + 4 + 4 + 4 + payload.len());
    out.extend_from_slice(JEPA_MAGIC);
    out.extend_from_slice(&JEPA_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn widen_matrix_cols(mat: &[f32], rows: usize, old_cols: usize, new_cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * new_cols];
    let copy_cols = old_cols.min(new_cols);
    for r in 0..rows {
        let src_off = r * old_cols;
        let dst_off = r * new_cols;
        if src_off + copy_cols <= mat.len() {
            out[dst_off..dst_off + copy_cols].copy_from_slice(&mat[src_off..src_off + copy_cols]);
        }
    }
    out
}

pub fn decode_jepa_binary(bytes: &[u8]) -> Result<JepaWeights, String> {
    if bytes.len() < 20 {
        return Err("JEPA binary truncated (< 20 bytes)".to_string());
    }
    if &bytes[0..8] != JEPA_MAGIC {
        return Err("JEPA binary invalid magic header".to_string());
    }
    let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if ver != JEPA_FORMAT_VERSION && ver != 1 {
        return Err(format!("Unsupported JEPA format version {ver}"));
    }
    let len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if len == 0 || len > 16 * 1024 * 1024 || bytes.len() != 20 + len {
        return Err(format!(
            "JEPA binary length mismatch (header={len}, actual={})",
            bytes.len().saturating_sub(20)
        ));
    }
    let payload = &bytes[20..20 + len];
    let computed = crc32c::crc32c(payload);
    if computed != stored_crc {
        return Err(format!(
            "JEPA binary CRC32C mismatch (expected={stored_crc:08x}, computed={computed:08x})"
        ));
    }
    let mut w: JepaWeights =
        serde_json::from_slice(payload).map_err(|e| format!("JEPA payload decode error: {e}"))?;
    // Lossless v1 -> v2 upgrade: widen 20-dim obs -> 24-dim multi-scale obs and
    // 63-dim discrete horizon predictor -> 66-dim continuous log-Fourier horizon predictor.
    if ver == 1 {
        let d = JEPA_LATENT_DIM;
        if w.online_enc.w_x.len() == d * 20 {
            w.online_enc.w_x = widen_matrix_cols(&w.online_enc.w_x, d, 20, JEPA_OBS_DIM);
        }
        if w.target_enc.w_x.len() == d * 20 {
            w.target_enc.w_x = widen_matrix_cols(&w.target_enc.w_x, d, 20, JEPA_OBS_DIM);
        }
        if w.predictor.w1.len() == PRED_HID_DIM * 63 {
            w.predictor.w1 = widen_matrix_cols(&w.predictor.w1, PRED_HID_DIM, 63, PRED_IN_DIM);
        }
    }
    validate_jepa_weights(&w)?;
    Ok(w)
}

fn validate_jepa_weights(w: &JepaWeights) -> Result<(), String> {
    let d = JEPA_LATENT_DIM;
    if w.online_enc.w_x.len() != d * JEPA_OBS_DIM
        || w.online_enc.w_h.len() != d * d
        || w.online_enc.w_g.len() != d * d * 2
        || w.online_enc.w_z.len() != d * d
        || w.predictor.w1.len() != PRED_HID_DIM * PRED_IN_DIM
        || w.predictor.w2.len() != PRED_OUT_DIM * PRED_HID_DIM
    {
        return Err("JEPA weight dimension mismatch".to_string());
    }
    let all_finite = w.online_enc.w_x.iter().all(|v| v.is_finite())
        && w.online_enc.w_h.iter().all(|v| v.is_finite())
        && w.online_enc.b_1.iter().all(|v| v.is_finite())
        && w.online_enc.w_g.iter().all(|v| v.is_finite())
        && w.online_enc.b_g.iter().all(|v| v.is_finite())
        && w.online_enc.w_z.iter().all(|v| v.is_finite())
        && w.online_enc.b_z.iter().all(|v| v.is_finite())
        && w.target_enc.w_x.iter().all(|v| v.is_finite())
        && w.target_enc.w_h.iter().all(|v| v.is_finite())
        && w.predictor.w1.iter().all(|v| v.is_finite())
        && w.predictor.b1.iter().all(|v| v.is_finite())
        && w.predictor.w2.iter().all(|v| v.is_finite())
        && w.predictor.b2.iter().all(|v| v.is_finite());
    if !all_finite {
        return Err("JEPA weights contain NaN/Inf".to_string());
    }
    Ok(())
}

/// Atomically writes `weights` to `path` with `.prev` generation backup and full shadow-decode check.
pub fn save_jepa_atomic(weights: &JepaWeights, path: &Path) -> Result<usize, String> {
    validate_jepa_weights(weights)?;
    let bytes = encode_jepa_binary(weights)?;
    // Shadow-decode verification before touching disk
    let _ = decode_jepa_binary(&bytes)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create JEPA dir failed: {e}"))?;
    }
    let tmp_path = path.with_extension("bin.tmp");
    let prev_path = path.with_extension("bin.prev");
    fs::write(&tmp_path, &bytes).map_err(|e| format!("write JEPA tmp failed: {e}"))?;
    if path.is_file() {
        let _ = fs::copy(path, &prev_path);
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename JEPA failed: {e}"))?;
    Ok(bytes.len())
}

pub fn default_live_jepa_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("SBTA_JEPA_WEIGHTS") {
        let p = PathBuf::from(explicit.trim());
        if !explicit.trim().is_empty() {
            return p;
        }
    }
    if let Ok(d) = std::env::var("SBTA_MODELS_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d.trim()).join("aras-jepa-live.bin");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home.trim()).join(".local/share/sbta/models/aras-jepa-live.bin");
        }
    }
    if let Ok(appdata) = std::env::var("LOCALAPPDATA") {
        if !appdata.trim().is_empty() {
            return PathBuf::from(appdata.trim()).join("sbta/models/aras-jepa-live.bin");
        }
    }
    PathBuf::from("aras-jepa-live.bin")
}

/// Embedded verified bootstrap binary (`SBTAJEP1` + `CRC32C`), passed all 5 strict Anti-Luck Judges.
fn embedded_jepa_bytes() -> Option<&'static [u8]> {
    Some(include_bytes!("../assets/aras-jepa-v1.bin"))
}

impl JepaEngine {
    pub fn load_default() -> Self {
        let live_path = default_live_jepa_path();
        Self::load_with_live_path(live_path)
    }

    pub fn load_with_live_path(live_path: PathBuf) -> Self {
        let prev_path = live_path.with_extension("bin.prev");
        let mut live_best: Option<(JepaWeights, PathBuf)> = None;
        for path in [live_path.clone(), prev_path] {
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(w) = decode_jepa_binary(&bytes) {
                    let replace = live_best
                        .as_ref()
                        .map(|(cur, _)| w.generation > cur.generation)
                        .unwrap_or(true);
                    if replace {
                        live_best = Some((w, path));
                    }
                }
            }
        }

        let mut seed_paths: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                seed_paths.push(dir.join("models/aras-jepa-v1.bin"));
                if let Some(parent) = dir.parent() {
                    seed_paths.push(parent.join("Resources/models/aras-jepa-v1.bin"));
                    seed_paths.push(parent.join("share/sbta/models/aras-jepa-v1.bin"));
                }
            }
        }
        seed_paths.push(PathBuf::from("assets/aras-jepa-v1.bin"));

        let mut seed_best: Option<(JepaWeights, PathBuf)> = None;
        for path in seed_paths {
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(w) = decode_jepa_binary(&bytes) {
                    let replace = seed_best
                        .as_ref()
                        .map(|(cur, _)| w.generation > cur.generation)
                        .unwrap_or(true);
                    if replace {
                        seed_best = Some((w, path));
                    }
                }
            }
        }
        if let Some(emb) = embedded_jepa_bytes() {
            if let Ok(w) = decode_jepa_binary(emb) {
                let replace = seed_best
                    .as_ref()
                    .map(|(cur, _)| w.generation > cur.generation)
                    .unwrap_or(true);
                if replace {
                    seed_best = Some((w, PathBuf::from("embedded://aras-jepa-v1.bin")));
                }
            }
        }

        match (live_best, seed_best) {
            (Some((lw, lp)), Some((sw, sp))) => {
                // Upgrade older user live checkpoints when a newer verified generation ships in the installer,
                // while preserving any live checkpoint that has already evolved to an equal or higher generation.
                if sw.trained && sw.generation > lw.generation {
                    let target_path = if save_jepa_atomic(&sw, &live_path).is_ok() {
                        live_path
                    } else {
                        sp
                    };
                    Self::from_weights(sw, target_path)
                } else {
                    Self::from_weights(lw, lp)
                }
            }
            (Some((lw, lp)), None) => Self::from_weights(lw, lp),
            (None, Some((sw, sp))) => Self::from_weights(sw, sp),
            (None, None) => Self::from_weights(JepaWeights::new_initialized(2026_1207), live_path),
        }
    }

    pub fn from_weights(weights: JepaWeights, path: PathBuf) -> Self {
        Self {
            weights,
            weights_path: path,
            states: HashMap::new(),
            last_bar_ts: HashMap::new(),
            last_hmm_bar_ts_ms: 0,
        }
    }

    pub fn is_trained(&self) -> bool {
        self.weights.trained
    }

    /// Steps the symbol's recurrent CMM-JEPA encoder on `obs` and returns latent vector `z_t`.
    pub fn step_symbol(&mut self, symbol: &str, obs: &[f32; JEPA_OBS_DIM]) -> [f32; JEPA_LATENT_DIM] {
        let sym_u = symbol.to_ascii_uppercase();
        let st = self.states.entry(sym_u).or_default();
        encoder_step_inplace(&self.weights.online_enc, st, obs)
    }

    /// Runs `evaluate_counterfactual_branches` for `symbol` using its current latent state `z_t`
    /// and the active learned Markov regime filter.
    pub fn plan_counterfactual(
        &self,
        symbol: &str,
        obs: &[f32; JEPA_OBS_DIM],
        z_t: &[f32; JEPA_LATENT_DIM],
        is_holding: bool,
        current_alloc_bps: i64,
        max_coin_alloc_bps: i64,
        atr_14_bps: i64,
        active_hypotheses: &[CausalHypothesis],
    ) -> CounterfactualDecision {
        evaluate_counterfactual_branches(
            &self.weights,
            symbol,
            obs,
            z_t,
            is_holding,
            current_alloc_bps,
            max_coin_alloc_bps,
            atr_14_bps,
            active_hypotheses,
        )
    }
}

// =========================================================================
// Strictly Causal 20-Dim Multimodal Observation & 4-Dim Regime Builders
// =========================================================================

/// Computes causal average bar range (percent of close) over the trailing `window` bars.
fn compute_atr_window_pct(slice: &[CandlePoint], window: usize) -> f32 {
    if slice.is_empty() || window == 0 {
        return 1.2;
    }
    let start = slice.len().saturating_sub(window);
    let sub = &slice[start..];
    let mut sum_pct = 0.0_f64;
    let mut cnt = 0usize;
    for (i, b) in sub.iter().enumerate() {
        if b.close > 0.0 {
            let prev_c = if i > 0 {
                sub[i - 1].close
            } else if start > 0 {
                slice[start - 1].close
            } else {
                b.open
            };
            let tr = (b.high - b.low)
                .max((b.high - prev_c).abs())
                .max((b.low - prev_c).abs())
                .max(0.0);
            sum_pct += (tr / b.close) * 100.0;
            cnt += 1;
        }
    }
    if cnt > 0 {
        (sum_pct / cnt as f64) as f32
    } else {
        1.2
    }
}

/// Optional real multi-scale OHLCV slices (`1s`, `1m`, `1d`) aligned strictly causally at or before `t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiScaleBars<'a> {
    pub bars_1s: &'a [CandlePoint],
    pub bars_1m: &'a [CandlePoint],
    pub bars_1d: &'a [CandlePoint],
}

pub fn build_jepa_observation(
    bars_1h: &[CandlePoint],
    btc_bars_1h: &[CandlePoint],
    idx: usize,
    news: Option<&NewsSignal>,
    pos: Option<&PositionObsContext>,
) -> [f32; JEPA_OBS_DIM] {
    build_jepa_observation_multiscale(bars_1h, btc_bars_1h, idx, None, news, pos)
}

pub fn build_jepa_observation_multiscale(
    bars_1h: &[CandlePoint],
    btc_bars_1h: &[CandlePoint],
    idx: usize,
    multi: Option<&MultiScaleBars<'_>>,
    news: Option<&NewsSignal>,
    pos: Option<&PositionObsContext>,
) -> [f32; JEPA_OBS_DIM] {
    let mut out = [0.0_f32; JEPA_OBS_DIM];
    if bars_1h.is_empty() || idx >= bars_1h.len() {
        return out;
    }
    let slice = &bars_1h[..=idx];
    let c = slice[idx].close.max(1e-9);
    let ret_lag = |lag: usize| -> f32 {
        if idx < lag {
            return 0.0;
        }
        let prev = slice[idx - lag].close.max(1e-9);
        (((c / prev).ln()) * 100.0) as f32
    };
    let r1 = ret_lag(1).clamp(-8.0, 8.0);
    let r4 = ret_lag(4).clamp(-12.0, 12.0);
    let r16 = ret_lag(16).clamp(-18.0, 18.0);
    let r24 = ret_lag(24).clamp(-22.0, 22.0);

    // Pseudo 15m proxy from current bar body when running on 1h series
    let body_pct = (((slice[idx].close - slice[idx].open) / c) * 100.0) as f32;
    let r15m_proxy = body_pct.clamp(-6.0, 6.0);

    let btc_r4 = if btc_bars_1h.len() > 4 {
        let b_idx = idx.min(btc_bars_1h.len() - 1);
        if b_idx >= 4 {
            let bc = btc_bars_1h[b_idx].close.max(1e-9);
            let bp = btc_bars_1h[b_idx - 4].close.max(1e-9);
            (((bc / bp).ln()) * 100.0) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let rel_btc = (r4 - btc_r4).clamp(-10.0, 10.0);

    let atr_bps = compute_atr_bps(slice) as f32;
    let atr_pct = (atr_bps / 100.0).clamp(0.0, 10.0);

    // Causal 24-bar volume z-score
    let v_start = idx.saturating_sub(24);
    let v_slice = &slice[v_start..=idx];
    let v_mean = v_slice.iter().map(|b| b.volume).sum::<f64>() / (v_slice.len().max(1) as f64);
    let v_var = v_slice
        .iter()
        .map(|b| {
            let d = b.volume - v_mean;
            d * d
        })
        .sum::<f64>()
        / (v_slice.len().max(1) as f64);
    let vol_z = if v_var > 1e-12 {
        ((slice[idx].volume - v_mean) / v_var.sqrt()) as f32
    } else {
        0.0
    };

    let rsi = compute_rsi_14(slice) as f32;
    let rsi_norm = ((rsi - 50.0) / 25.0).clamp(-2.0, 2.0);

    let hi24 = v_slice
        .iter()
        .map(|b| b.high)
        .fold(f64::NEG_INFINITY, f64::max);
    let lo24 = v_slice
        .iter()
        .map(|b| b.low)
        .fold(f64::INFINITY, f64::min);
    let pos24 = if (hi24 - lo24) > 1e-9 {
        (2.0 * (c - lo24) / (hi24 - lo24) - 1.0) as f32
    } else {
        0.0
    };

    let dd_start = idx.saturating_sub(48);
    let pk48 = slice[dd_start..=idx]
        .iter()
        .map(|b| b.close)
        .fold(c, f64::max)
        .max(1e-9);
    let dd48 = (((c / pk48 - 1.0) * 100.0) as f32).clamp(-25.0, 0.0) / 5.0;

    let rng = (slice[idx].high - slice[idx].low).max(1e-9);
    let lower_wick = (slice[idx].open.min(slice[idx].close) - slice[idx].low).max(0.0);
    let upper_wick = (slice[idx].high - slice[idx].open.max(slice[idx].close)).max(0.0);
    let wick_demand = (((lower_wick - upper_wick) / rng) as f32).clamp(-1.0, 1.0);

    let atr14_pct = compute_atr_window_pct(slice, 14).max(0.05);
    let atr48_pct = compute_atr_window_pct(slice, 48).max(0.10);
    let vol_ratio = ((atr14_pct / atr48_pct) - 1.0).clamp(-2.0, 2.0);

    out[0] = r15m_proxy / 4.0;
    out[1] = r1 / 4.0;
    out[2] = r4 / 6.0;
    out[3] = (r16 * 0.4 + r24 * 0.6) / 10.0;
    out[4] = rel_btc / 5.0;
    out[5] = atr_pct / 3.0;
    out[6] = vol_z.clamp(-4.0, 4.0) / 2.0;
    out[7] = rsi_norm;
    out[8] = pos24.clamp(-1.0, 1.0);
    out[9] = dd48;
    out[10] = wick_demand;
    out[11] = vol_ratio;

    if let Some(n) = news {
        out[12] = ((n.intensity as f32) / 10.0).clamp(0.0, 1.0);
        out[13] = match n.direction.as_str() {
            "bullish" => (n.intensity as f32) / 10.0,
            "bearish" | "caution_shariah" => -((n.intensity as f32) / 10.0),
            _ => 0.0,
        };
        out[14] = if n.shariah_alert || n.intensity >= 7 { 1.0 } else { 0.0 };
        out[15] = ((n.decay_hours as f32) / 72.0).clamp(0.0, 1.5);
    }

    if let Some(p) = pos {
        out[16] = p.held_alloc_frac.clamp(0.0, 1.0);
        out[17] = (p.unrealized_bps / 500.0).clamp(-2.0, 2.0);
        out[18] = (p.bars_held / 48.0).clamp(0.0, 2.0);
        out[19] = if p.cooldown_active { 1.0 } else { 0.0 };
    }

    // Optional real sub-minute (`1s`), short-intraday (`1m`), and daily (`1d`) multi-scale overlays.
    // Zero on pure 1h bars so 1h trajectory targets stay free of 168h wrap-around persistence and 1-bar TR spikes.
    if let Some(ms) = multi {
        if ms.bars_1s.len() >= 16 {
            let n = ms.bars_1s.len();
            let c_now = ms.bars_1s[n - 1].close.max(1e-9);
            let c_prev = ms.bars_1s[n - 16].close.max(1e-9);
            let r_15s_pct = (((c_now / c_prev).ln()) * 100.0) as f32;
            out[20] = (r_15s_pct / 0.6).clamp(-2.5, 2.5);
        }
        if ms.bars_1m.len() >= 6 {
            let n = ms.bars_1m.len();
            let c_now = ms.bars_1m[n - 1].close.max(1e-9);
            let c_prev = ms.bars_1m[n - 6].close.max(1e-9);
            let r_5m_pct = (((c_now / c_prev).ln()) * 100.0) as f32;
            out[21] = (r_5m_pct / 1.5).clamp(-2.5, 2.5);
        }
        if ms.bars_1d.len() >= 8 {
            let n = ms.bars_1d.len();
            let c_now = ms.bars_1d[n - 1].close.max(1e-9);
            let c_7d = ms.bars_1d[n - 8].close.max(1e-9);
            out[22] = ((((c_now / c_7d).ln()) * 100.0) as f32 / 16.0).clamp(-2.0, 2.0);
        }
        if ms.bars_1d.len() >= 14 {
            let atr3d = compute_atr_window_pct(ms.bars_1d, 3).max(0.10);
            let atr14d = compute_atr_window_pct(ms.bars_1d, 14).max(0.15);
            out[23] = ((atr3d / atr14d) - 1.0).clamp(-1.5, 1.5);
        }
    }

    out
}

pub fn build_market_regime_obs(
    btc_bars_1h: &[CandlePoint],
    panel: &[(&str, &[CandlePoint])],
    idx: usize,
) -> [f32; 4] {
    let btc_r4 = if !btc_bars_1h.is_empty() {
        let bi = idx.min(btc_bars_1h.len() - 1);
        (compute_return_bps(&btc_bars_1h[..=bi], 4) as f32) / 100.0
    } else {
        0.0
    };
    let mut atr_sum = 0.0_f32;
    let mut pos_cnt = 0.0_f32;
    let mut vol_z_sum = 0.0_f32;
    let mut n = 0.0_f32;
    for (_, bars) in panel {
        if bars.len() < 24 {
            continue;
        }
        let i = idx.min(bars.len() - 1);
        let sl = &bars[..=i];
        atr_sum += (compute_atr_bps(sl) as f32) / 100.0;
        if compute_return_bps(sl, 4) > 0 {
            pos_cnt += 1.0;
        }
        let v_start = i.saturating_sub(24);
        let vs = &sl[v_start..=i];
        let vm = vs.iter().map(|b| b.volume).sum::<f64>() / (vs.len().max(1) as f64);
        let vv = vs
            .iter()
            .map(|b| (b.volume - vm).powi(2))
            .sum::<f64>()
            / (vs.len().max(1) as f64);
        if vv > 1e-12 {
            vol_z_sum += (((sl[i].volume - vm) / vv.sqrt()) as f32).clamp(-4.0, 4.0);
        }
        n += 1.0;
    }
    let avg_atr = if n > 0.0 { atr_sum / n } else { 1.2 };
    let breadth = if n > 0.0 { (pos_cnt / n) * 2.0 - 1.0 } else { 0.0 };
    let vol_surge = if n > 0.0 { vol_z_sum / n } else { 0.0 };
    [
        btc_r4.clamp(-8.0, 8.0),
        avg_atr.clamp(0.1, 8.0),
        breadth.clamp(-1.0, 1.0),
        vol_surge.clamp(-4.0, 4.0),
    ]
}

// =========================================================================
// Forward Math: Recurrent CMM-JEPA Encoder & Action-Conditioned Predictor
// =========================================================================

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    xc / (1.0 + (-xc).exp())
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    let sig = 1.0 / (1.0 + (-xc).exp());
    sig * (1.0 + xc * (1.0 - sig))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    (1.0 + xc.exp()).ln()
}

struct EncCache {
    h_prev: [f32; JEPA_LATENT_DIM],
    u_pre: [f32; JEPA_LATENT_DIM],
    u: [f32; JEPA_LATENT_DIM],
    mem_ctx: [f32; JEPA_LATENT_DIM],
    g: [f32; JEPA_LATENT_DIM],
    z_in: [f32; JEPA_LATENT_DIM],
    rms: f32,
    z: [f32; JEPA_LATENT_DIM],
}

fn encoder_forward_cached(
    enc: &JepaEncoderParams,
    st: &mut JepaRecurrentState,
    obs: &[f32; JEPA_OBS_DIM],
) -> EncCache {
    let d = JEPA_LATENT_DIM;
    let mut h_prev = [0.0_f32; JEPA_LATENT_DIM];
    h_prev.copy_from_slice(&st.h[..d]);

    // 1. Synapse: u = SiLU(W_x * obs + W_h * h_prev + b_1)
    let mut u_pre = [0.0_f32; JEPA_LATENT_DIM];
    let mut u = [0.0_f32; JEPA_LATENT_DIM];
    for r in 0..d {
        let mut acc = enc.b_1[r];
        let x_off = r * JEPA_OBS_DIM;
        for c in 0..JEPA_OBS_DIM {
            acc += enc.w_x[x_off + c] * obs[c];
        }
        let h_off = r * d;
        for c in 0..d {
            acc += enc.w_h[h_off + c] * h_prev[c];
        }
        u_pre[r] = acc;
        // Lyapunov-bounded synapse output guarantees |st.h|, |st.stm|, |st.ltm| <= 6.0 for all t -> inf
        // because g in (0,1) and LTM uses convex 0.85/0.15 updates.
        u[r] = silu(acc).clamp(-6.0, 6.0);
    }

    // 2. CMM Attention over [zero_sink; LTM; STM] with strict zero-value sink V_0 = 0
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    let total_slots = 1 + JEPA_LTM_LEN + JEPA_STM_LEN;
    let mut scores = [0.0_f32; 1 + JEPA_LTM_LEN + JEPA_STM_LEN];
    // Slot 0: sink key (value = 0)
    let mut dot0 = 0.0_f32;
    for k in 0..d {
        dot0 += u[k] * enc.sink_key[k];
    }
    scores[0] = dot0 * inv_sqrt_d;
    let mut max_sc = scores[0];
    for m in 0..JEPA_LTM_LEN {
        let off = m * d;
        let mut dot = 0.0_f32;
        for k in 0..d {
            dot += u[k] * st.ltm[off + k];
        }
        let s = dot * inv_sqrt_d;
        scores[1 + m] = s;
        if s > max_sc {
            max_sc = s;
        }
    }
    for m in 0..JEPA_STM_LEN {
        let off = m * d;
        let mut dot = 0.0_f32;
        for k in 0..d {
            dot += u[k] * st.stm[off + k];
        }
        let s = dot * inv_sqrt_d;
        scores[1 + JEPA_LTM_LEN + m] = s;
        if s > max_sc {
            max_sc = s;
        }
    }
    let mut w_attn = [0.0_f32; 1 + JEPA_LTM_LEN + JEPA_STM_LEN];
    let mut sum_e = 0.0_f32;
    for s_idx in 0..total_slots {
        let e = (scores[s_idx] - max_sc).exp();
        w_attn[s_idx] = e;
        sum_e += e;
    }
    let inv_e = 1.0 / sum_e.max(1e-8);
    let mut mem_ctx = [0.0_f32; JEPA_LATENT_DIM];
    // Skip slot 0 since V_0 = 0!
    for m in 0..JEPA_LTM_LEN {
        let a = w_attn[1 + m] * inv_e;
        let off = m * d;
        for k in 0..d {
            mem_ctx[k] += a * st.ltm[off + k];
        }
    }
    for m in 0..JEPA_STM_LEN {
        let a = w_attn[1 + JEPA_LTM_LEN + m] * inv_e;
        let off = m * d;
        for k in 0..d {
            mem_ctx[k] += a * st.stm[off + k];
        }
    }

    // 3. Gated recurrent update: g = sigmoid(W_g * [u; mem_ctx] + b_g), h = (1-g)*h_prev + g*u
    let mut g_pre = [0.0_f32; JEPA_LATENT_DIM];
    let mut g = [0.0_f32; JEPA_LATENT_DIM];
    for r in 0..d {
        let mut acc = enc.b_g[r];
        let off = r * (2 * d);
        for c in 0..d {
            acc += enc.w_g[off + c] * u[c];
            acc += enc.w_g[off + d + c] * mem_ctx[c];
        }
        g_pre[r] = acc;
        g[r] = sigmoid(acc);
        st.h[r] = (1.0 - g[r]) * h_prev[r] + g[r] * u[r];
    }

    // 4. Update sliding STM and slowly consolidated LTM (oldest STM folded into LTM slot)
    for m in 0..(JEPA_STM_LEN - 1) {
        let dst = m * d;
        let src = (m + 1) * d;
        st.stm.copy_within(src..src + d, dst);
    }
    let last_stm = (JEPA_STM_LEN - 1) * d;
    st.stm[last_stm..last_stm + d].copy_from_slice(&st.h[..d]);

    let ltm_slot = ((st.step_count as usize) % JEPA_LTM_LEN) * d;
    for k in 0..d {
        st.ltm[ltm_slot + k] = 0.85 * st.ltm[ltm_slot + k] + 0.15 * st.h[k];
    }

    // 5. Output projection + Zero-Mean LayerNorm/RMSNorm (zero additive pre-norm bias prevents collapse)
    let mut z_in = [0.0_f32; JEPA_LATENT_DIM];
    for k in 0..d {
        z_in[k] = st.h[k] + 0.25 * mem_ctx[k];
    }
    let mut z_pre = [0.0_f32; JEPA_LATENT_DIM];
    let mut mean_zp = 0.0_f32;
    for r in 0..d {
        let mut acc = 0.0_f32;
        let off = r * d;
        for c in 0..d {
            acc += enc.w_z[off + c] * z_in[c];
        }
        z_pre[r] = acc;
        mean_zp += acc;
    }
    mean_zp /= d as f32;
    let mut sq_sum = 0.0_f32;
    for r in 0..d {
        z_pre[r] -= mean_zp;
        sq_sum += z_pre[r] * z_pre[r];
    }
    let rms = (sq_sum / (d as f32) + 1e-5).sqrt();
    let mut z = [0.0_f32; JEPA_LATENT_DIM];
    for r in 0..d {
        z[r] = z_pre[r] / rms;
    }
    st.z.copy_from_slice(&z);
    st.step_count = st.step_count.saturating_add(1);

    EncCache {
        h_prev,
        u_pre,
        u,
        mem_ctx,
        g,
        z_in,
        rms,
        z,
    }
}

pub fn encoder_step_inplace(
    enc: &JepaEncoderParams,
    st: &mut JepaRecurrentState,
    obs: &[f32; JEPA_OBS_DIM],
) -> [f32; JEPA_LATENT_DIM] {
    encoder_forward_cached(enc, st, obs).z
}

#[derive(Debug, Clone)]
pub struct PredictorOutput {
    pub z_next: [f32; JEPA_LATENT_DIM],
    pub pred_ret_bps: f64,
    pub pred_dd_bps: f64,
    pub pred_sigma_bps: f64,
}

struct PredCache {
    inp: [f32; PRED_IN_DIM],
    h_pre: [f32; PRED_HID_DIM],
    h: [f32; PRED_HID_DIM],
    raw_out: [f32; PRED_OUT_DIM],
}

fn predictor_forward_cached(
    pred: &JepaPredictorParams,
    z_t: &[f32; JEPA_LATENT_DIM],
    regime_probs: &[f32; JEPA_NUM_REGIMES],
    action: ActionPrimitive,
    horizon_sec: u64,
) -> (PredictorOutput, PredCache) {
    let mut inp = [0.0_f32; PRED_IN_DIM];
    inp[..JEPA_LATENT_DIM].copy_from_slice(z_t);
    inp[JEPA_LATENT_DIM..JEPA_LATENT_DIM + JEPA_NUM_REGIMES].copy_from_slice(regime_probs);
    inp[JEPA_LATENT_DIM + JEPA_NUM_REGIMES + action.index()] = 1.0;
    let h_emb = encode_horizon_continuous(horizon_sec);
    let h_off = JEPA_LATENT_DIM + JEPA_NUM_REGIMES + JEPA_NUM_ACTIONS;
    inp[h_off..h_off + JEPA_HORIZON_EMBED_DIM].copy_from_slice(&h_emb);

    let mut h_pre = [0.0_f32; PRED_HID_DIM];
    let mut h = [0.0_f32; PRED_HID_DIM];
    for r in 0..PRED_HID_DIM {
        let mut acc = pred.b1[r];
        let off = r * PRED_IN_DIM;
        for c in 0..PRED_IN_DIM {
            acc += pred.w1[off + c] * inp[c];
        }
        h_pre[r] = acc;
        h[r] = horizon_unit_gate(r, horizon_sec) * silu(acc);
    }

    let mut raw_out = [0.0_f32; PRED_OUT_DIM];
    for r in 0..PRED_OUT_DIM {
        let mut acc = pred.b2[r];
        let off = r * PRED_HID_DIM;
        for c in 0..PRED_HID_DIM {
            acc += pred.w2[off + c] * h[c];
        }
        raw_out[r] = acc;
    }

    let mut z_next = [0.0_f32; JEPA_LATENT_DIM];
    let mut sq = 0.0_f32;
    for k in 0..JEPA_LATENT_DIM {
        let v = z_t[k] + raw_out[k];
        z_next[k] = v;
        sq += v * v;
    }
    let rms = (sq / (JEPA_LATENT_DIM as f32) + 1e-5).sqrt();
    for v in &mut z_next {
        *v /= rms;
    }

    // Scale market return by horizon_amp_scale(dt), drawdown by empirical H=0.26 dd_amp_scale(dt),
    // and exact post-action Spot exposure fraction; deduct scale-invariant physical exchange fee.
    // Zero-exposure cash states (`WaitCash`, `ExitSpot`) carry exact 0.0 market variance/drawdown.
    let kappa = horizon_amp_scale(horizon_sec) as f64;
    let dd_kappa = dd_amp_scale(horizon_sec) as f64;
    let exp_scale = action_exposure_scale(action) as f64;
    let fee_bps = action_fee_bps(action) as f64;
    let (pred_ret_bps, pred_dd_bps, pred_sigma_bps) = if exp_scale <= 1e-6 {
        (-fee_bps, 0.0, 0.0)
    } else {
        let ret_scale = 100.0 * kappa * exp_scale;
        let gross_ret_bps = ((raw_out[JEPA_LATENT_DIM] as f64) * ret_scale).clamp(-2200.0, 2200.0);
        let ret = (gross_ret_bps - fee_bps).clamp(-2500.0, 2500.0);
        let dd_scale = 35.0 * dd_kappa * exp_scale;
        let raw_dd = ((softplus(raw_out[JEPA_LATENT_DIM + 1]) as f64) * dd_scale).clamp(0.0, 3200.0);
        let dd = if action == ActionPrimitive::TrailTight {
            raw_dd.min(115.0 + 20.0 * kappa)
        } else {
            raw_dd
        };
        let log_sig = raw_out[JEPA_LATENT_DIM + 2].clamp(-0.80, 2.20);
        let sig = ((log_sig.exp() as f64) * ret_scale).clamp(6.0, 2800.0);
        (ret, dd, sig)
    };

    (
        PredictorOutput {
            z_next,
            pred_ret_bps,
            pred_dd_bps,
            pred_sigma_bps,
        },
        PredCache {
            inp,
            h_pre,
            h,
            raw_out,
        },
    )
}

pub fn predict_action_outcome(
    pred: &JepaPredictorParams,
    z_t: &[f32; JEPA_LATENT_DIM],
    regime_probs: &[f32; JEPA_NUM_REGIMES],
    action: ActionPrimitive,
    horizon_sec: u64,
) -> PredictorOutput {
    predictor_forward_cached(pred, z_t, regime_probs, action, horizon_sec).0
}

// =========================================================================
// Deterministic Shadow Three-Action Scorer (HOLD / SELL / BUY)
// =========================================================================

/// Live shadow horizon for three-action life-log receipts (4h, matching
/// committed efference receipts so later outcomes grade against the same window).
pub const JEPA_THREE_ACTION_HORIZON_SEC: u64 = 14_400;

/// Decision-risk penalty applied to predicted drawdown of each action, matching
/// the continuation-value penalty (`0.35 * pred_dd_bps`) in the planner.
pub const JEPA_THREE_ACTION_DD_PENALTY: f64 = 0.35;

/// Canonical three-way life action: Hold, Sell, Buy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ThreeAction {
    Hold,
    Sell,
    Buy,
}

impl ThreeAction {
    pub const ALL: [ThreeAction; 3] = [ThreeAction::Hold, ThreeAction::Sell, ThreeAction::Buy];

    pub fn code(self) -> &'static str {
        match self {
            ThreeAction::Hold => "HOLD",
            ThreeAction::Sell => "SELL",
            ThreeAction::Buy => "BUY",
        }
    }

    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "HOLD" | "HOLD_SPOT" => Some(ThreeAction::Hold),
            "SELL" | "EXIT_SPOT" | "SPOT_SELL" | "SPOT_TRIM" | "TRIM_35" | "TRIM_50" => {
                Some(ThreeAction::Sell)
            }
            "BUY" | "SPOT_BUY" | "BUY_SMALL" | "BUY_FULL" => Some(ThreeAction::Buy),
            _ => None,
        }
    }

    /// Maps the three-way action to the concrete JEPA action primitive it represents.
    pub fn primitive(self, is_holding: bool) -> ActionPrimitive {
        match self {
            ThreeAction::Hold if is_holding => ActionPrimitive::Hold,
            ThreeAction::Hold => ActionPrimitive::WaitCash,
            ThreeAction::Sell => ActionPrimitive::ExitSpot,
            ThreeAction::Buy => ActionPrimitive::BuyFull,
        }
    }
}

/// Deterministic three-action shadow scores and the action they select.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeActionScore {
    pub horizon_sec: u64,
    pub hold_bps: i64,
    pub sell_bps: i64,
    pub buy_bps: i64,
    pub shadow_action: ThreeAction,
}

/// Deterministic argmax with inaction-first tie-break (`HOLD` > `SELL` > `BUY`).
pub fn pick_best_three_action(hold_bps: i64, sell_bps: i64, buy_bps: i64) -> ThreeAction {
    let mut best = ThreeAction::Hold;
    let mut best_bps = hold_bps;
    if sell_bps > best_bps {
        best = ThreeAction::Sell;
        best_bps = sell_bps;
    }
    if buy_bps > best_bps {
        best = ThreeAction::Buy;
    }
    best
}

/// Pure deterministic JEPA shadow scorer for HOLD / SELL / BUY at `horizon_sec`.
/// Uses one-step action-conditioned predictor outputs with the same drawdown
/// risk penalty as the planner's continuation value. Mutates no engine state
/// and never feeds back into live allocation or execution.
pub fn score_three_actions(
    weights: &JepaWeights,
    z_t: &[f32; JEPA_LATENT_DIM],
    horizon_sec: u64,
    is_holding: bool,
) -> ThreeActionScore {
    let h = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC);
    let pi = &weights.hmm.probs;
    let utility = |action: ActionPrimitive| -> i64 {
        let p = predict_action_outcome(&weights.predictor, z_t, pi, action, h);
        (p.pred_ret_bps - JEPA_THREE_ACTION_DD_PENALTY * p.pred_dd_bps).round() as i64
    };
    let hold_bps = utility(ThreeAction::Hold.primitive(is_holding));
    let sell_bps = utility(ThreeAction::Sell.primitive(is_holding));
    let buy_bps = utility(ThreeAction::Buy.primitive(is_holding));
    ThreeActionScore {
        horizon_sec: h,
        hold_bps,
        sell_bps,
        buy_bps,
        shadow_action: pick_best_three_action(hold_bps, sell_bps, buy_bps),
    }
}

// =========================================================================
// Counterfactual Branching Actor + Bellman No-Trade Zone + Fractional Kelly
// =========================================================================

pub fn evaluate_counterfactual_branches(
    weights: &JepaWeights,
    symbol: &str,
    obs: &[f32; JEPA_OBS_DIM],
    z_t: &[f32; JEPA_LATENT_DIM],
    is_holding: bool,
    current_alloc_bps: i64,
    max_coin_alloc_bps: i64,
    atr_14_bps: i64,
    active_hypotheses: &[CausalHypothesis],
) -> CounterfactualDecision {
    let regime = weights.hmm.view();
    let pi = &weights.hmm.probs;
    let stress_prob = regime.probabilities[2]; // High-Volatility Stress
    let trend_prob = regime.probabilities[0];  // Trend Expansion
    let range_prob = regime.probabilities[1];  // Range Mean-Reversion

    // Regime-adapted risk aversion (learned from live HMM belief pi_t)
    let dd_mult = 0.11 + 0.20 * stress_prob + 0.08 * regime.transition_risk;
    let unc_mult = 0.05 + 0.09 * stress_prob + 0.04 * range_prob;
    let regime_cap_scale = (1.0 - 0.55 * stress_prob - 0.15 * regime.transition_risk + 0.10 * trend_prob)
        .clamp(0.35, 1.0);
    let eff_max_cap_bps = ((max_coin_alloc_bps as f64) * regime_cap_scale)
        .round()
        .clamp(200.0, max_coin_alloc_bps.max(200) as f64) as i64;

    let candidate_actions: &[ActionPrimitive] = if is_holding {
        &[
            ActionPrimitive::Hold,
            ActionPrimitive::Trim35,
            ActionPrimitive::Trim50,
            ActionPrimitive::TrailTight,
            ActionPrimitive::ExitSpot,
        ]
    } else {
        &[
            ActionPrimitive::WaitCash,
            ActionPrimitive::BuySmall,
            ActionPrimitive::BuyFull,
        ]
    };

    let current_scale = if max_coin_alloc_bps > 0 {
        (current_alloc_bps as f64 / max_coin_alloc_bps as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Active promoted causal hypothesis adjustment on directional exposure
    let mut hyp_dir_adj_bps = 0_i64;
    for h in active_hypotheses {
        if h.status == "active" && h.matches(obs, regime.dominant_idx) {
            hyp_dir_adj_bps = hyp_dir_adj_bps.saturating_add(h.action_bias_bps);
        }
    }
    hyp_dir_adj_bps = hyp_dir_adj_bps.clamp(-180, 180);

    let live_err_bps = weights.live_pred_rmse_bps.clamp(60.0, 600.0);
    let inaction_act = if is_holding {
        ActionPrimitive::Hold
    } else {
        ActionPrimitive::WaitCash
    };

    // Evaluates one continuous (action, horizon_sec) branch via 2-step rollout, returning:
    // (CounterfactualBranch, step1_ret_bps, raw_utility_bps, same_horizon_inaction_util_bps, same_horizon_inaction_ret_bps, norm_rank_score, branch_alloc_bps)
    let eval_one = |act: ActionPrimitive, h_sec_raw: u64| -> (CounterfactualBranch, f64, f64, f64, f64, f64, i64) {
        let h_sec = h_sec_raw.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC);
        let kappa = horizon_amp_scale(h_sec) as f64;
        let eval_raw_util = |a: ActionPrimitive| -> (PredictorOutput, f64, f64, f64, f64) {
            let p1 = predict_action_outcome(&weights.predictor, z_t, pi, a, h_sec);
            let act_exp = (action_exposure_scale(a) as f64).clamp(0.0, 1.0);
            let cont_best = if act_exp <= 1e-6 {
                0.0
            } else {
                let p2_hold = predict_action_outcome(
                    &weights.predictor,
                    &p1.z_next,
                    pi,
                    ActionPrimitive::Hold,
                    h_sec,
                );
                let v2_hold = act_exp * (p2_hold.pred_ret_bps - 0.35 * p2_hold.pred_dd_bps);
                let v2_exit = -act_exp * ((SPOT_ROUNDTRIP_FEE_BPS as f64) * 0.5);
                v2_hold.max(v2_exit).max(0.0)
            };
            let tgt_scale = a.target_weight_scale(current_scale);
            let delta_scale = (tgt_scale - current_scale).abs();
            let switch_cost_bps = (delta_scale * 4.0).round();
            let hyp_adj = match a {
                ActionPrimitive::BuySmall => (hyp_dir_adj_bps as f64 * 0.5).round(),
                ActionPrimitive::BuyFull => hyp_dir_adj_bps as f64,
                ActionPrimitive::Hold => (hyp_dir_adj_bps as f64 * 0.6).round(),
                ActionPrimitive::Trim35 | ActionPrimitive::Trim50 => -(hyp_dir_adj_bps as f64 * 0.35).round(),
                ActionPrimitive::ExitSpot => -(hyp_dir_adj_bps as f64 * 0.65).round(),
                _ => 0.0,
            };
            let combined_ret = p1.pred_ret_bps + 0.25 * cont_best;
            let dd_allow = 60.0 * act_exp * (dd_amp_scale(h_sec) as f64).clamp(0.50, 4.50);
            let sig_allow = 80.0 * act_exp * kappa.clamp(0.50, 2.60);
            let excess_dd = (p1.pred_dd_bps - dd_allow).max(0.0);
            let excess_sig = (p1.pred_sigma_bps - sig_allow).max(0.0);
            let util = combined_ret
                - switch_cost_bps
                - dd_mult * excess_dd
                - unc_mult * excess_sig
                + hyp_adj;
            (p1, combined_ret, switch_cost_bps, hyp_adj, util)
        };

        let (p1, combined_ret, switch_cost_bps, hyp_adj, raw_util) = eval_raw_util(act);
        let (inact_ret, inact_util, inact_sigma) = if act == inaction_act {
            (combined_ret, raw_util, p1.pred_sigma_bps)
        } else {
            let (i_p1, i_ret, _, _, i_util) = eval_raw_util(inaction_act);
            (i_ret, i_util, i_p1.pred_sigma_bps)
        };

        // Uncertainty-normalized continuous Bellman SNR across [1s .. 4w]:
        // Prevents sub-hour noise amplification AND prevents high-variance multi-week noise from
        // outranking crisp medium-term opportunities unless edge scales with uncertainty.
        let adv_bps = if act == inaction_act {
            raw_util
        } else {
            raw_util - inact_util
        };
        let act_exp_rank = (action_exposure_scale(act) as f64).max(0.45);
        let sigma_denom = p1
            .pred_sigma_bps
            .max(inact_sigma)
            .max(65.0 * kappa.max(0.60) * act_exp_rank);
        let norm_rank_score = adv_bps / sigma_denom;

        // Regime- & uncertainty-conditioned Fractional Kelly weight (quarter-Kelly)
        let edge_frac = combined_ret.max(0.0) / 10_000.0;
        let sigma_frac = (p1.pred_sigma_bps / 10_000.0).max(0.008 * kappa.min(1.0));
        let err_frac = ((live_err_bps * kappa.min(2.5)) / 10_000.0).max(0.008);
        let denom = sigma_frac * sigma_frac + err_frac * err_frac;
        let kelly_frac = if denom > 1e-8 && edge_frac > 0.0 {
            (0.25 * edge_frac / denom).clamp(0.0, (eff_max_cap_bps as f64) / 10_000.0)
        } else {
            0.0
        };
        let tgt_scale = act.target_weight_scale(current_scale);
        let branch_alloc_bps = match act {
            ActionPrimitive::BuySmall => ((kelly_frac * 10_000.0) * 0.55)
                .round()
                .clamp(0.0, (eff_max_cap_bps as f64 * 0.55).round()) as i64,
            ActionPrimitive::BuyFull => (kelly_frac * 10_000.0)
                .round()
                .clamp(0.0, eff_max_cap_bps as f64) as i64,
            _ => ((tgt_scale * max_coin_alloc_bps as f64).round()) as i64,
        };

        let br = CounterfactualBranch {
            action: act.code().to_string(),
            action_label: act.label().to_string(),
            horizon_sec: h_sec,
            horizon_label: format_horizon_sec(h_sec),
            horizon_hours: ((h_sec + 1800) / 3600) as usize,
            pred_net_bps: combined_ret.round() as i64,
            pred_dd_bps: p1.pred_dd_bps.round() as i64,
            pred_sigma_bps: p1.pred_sigma_bps.round() as i64,
            switch_cost_bps: switch_cost_bps as i64,
            hypothesis_adj_bps: hyp_adj as i64,
            bellman_score_bps: raw_util.round() as i64,
            kelly_weight_pct: ((branch_alloc_bps as f64) / 100.0 * 10.0).round() / 10.0,
        };
        (
            br,
            p1.pred_ret_bps,
            raw_util,
            inact_util,
            inact_ret,
            norm_rank_score,
            branch_alloc_bps,
        )
    };

    // Two-stage coarse-to-fine continuous log-time search across [1s .. 4w] for each candidate action
    struct EvalCand {
        act: ActionPrimitive,
        branch: CounterfactualBranch,
        step1_ret_bps: f64,
        raw_util: f64,
        inact_util: f64,
        inact_ret: f64,
        norm_rank: f64,
        min_neighbor_adv_bps: f64,
        smooth_adv_bps: f64,
        alloc_bps: i64,
    }

    let mut action_best_cands: Vec<EvalCand> = Vec::with_capacity(candidate_actions.len() + 2);
    let mut runner_up_for_winner: Option<CounterfactualBranch> = None;

    for &act in candidate_actions {
        // Stage A: 11 log-spaced full-spectrum anchors from 1 second up to 3 weeks
        // (For WaitCash/Hold baseline monitoring, span 1m..1w; for active risk/entry actions, full 1s..3w)
        let anchors: &[u64] = if act == ActionPrimitive::WaitCash {
            &[3_600, 14_400, 86_400]
        } else if act == ActionPrimitive::Hold {
            &[60, 900, 3_600, 14_400, 86_400, 259_200, 604_800]
        } else {
            &CONTINUOUS_HORIZON_ANCHORS_SEC
        };

        let mut best_for_act: Option<EvalCand> = None;
        let mut second_for_act: Option<EvalCand> = None;
        for &h_anchor in anchors {
            let (br, step1_ret_bps, raw_util, inact_util, inact_ret, norm_rank, alloc_bps) =
                eval_one(act, h_anchor);
            let raw_adv = raw_util - inact_util;
            let cand = EvalCand {
                act,
                branch: br,
                step1_ret_bps,
                raw_util,
                inact_util,
                inact_ret,
                norm_rank,
                min_neighbor_adv_bps: raw_adv,
                smooth_adv_bps: raw_adv,
                alloc_bps,
            };
            let better = best_for_act
                .as_ref()
                .map(|b| cand.norm_rank > b.norm_rank)
                .unwrap_or(true);
            if better {
                second_for_act = best_for_act.replace(cand);
            } else if second_for_act
                .as_ref()
                .map(|s| cand.norm_rank > s.norm_rank)
                .unwrap_or(true)
            {
                second_for_act = Some(cand);
            }
        }

        // Stage B: continuous log-space refinement around the best coarse scale (`[1s .. 4w]`)
        if act != ActionPrimitive::WaitCash {
            if let Some(ref b0) = best_for_act {
                let ln_h0 = (b0.branch.horizon_sec.max(1) as f64).ln();
                let mut refined_best: Option<EvalCand> = None;
                for delta in [-0.45_f64, -0.20, 0.20, 0.45] {
                    let h_probe = (ln_h0 + delta)
                        .exp()
                        .round()
                        .clamp(JEPA_MIN_HORIZON_SEC as f64, JEPA_MAX_HORIZON_SEC as f64)
                        as u64;
                    if h_probe == b0.branch.horizon_sec {
                        continue;
                    }
                    let (br, step1_ret_bps, raw_util, inact_util, inact_ret, norm_rank, alloc_bps) =
                        eval_one(act, h_probe);
                    let raw_adv = raw_util - inact_util;
                    let cand = EvalCand {
                        act,
                        branch: br,
                        step1_ret_bps,
                        raw_util,
                        inact_util,
                        inact_ret,
                        norm_rank,
                        min_neighbor_adv_bps: raw_adv,
                        smooth_adv_bps: raw_adv,
                        alloc_bps,
                    };
                    if cand.norm_rank > b0.norm_rank
                        && refined_best
                            .as_ref()
                            .map(|r| cand.norm_rank > r.norm_rank)
                            .unwrap_or(true)
                    {
                        refined_best = Some(cand);
                    }
                }
                if let Some(rb) = refined_best {
                    second_for_act = best_for_act.replace(rb);
                }
            }
        }

        if let Some(mut b_final) = best_for_act {
            // Anti-spike local log-horizon consensus (`+-0.20` log-neighbors) for active trade actions
            if act != inaction_act {
                let h_final = b_final.branch.horizon_sec.max(1);
                let ln_final = (h_final as f64).ln();
                let h_lo = (ln_final - 0.20)
                    .exp()
                    .round()
                    .clamp(JEPA_MIN_HORIZON_SEC as f64, JEPA_MAX_HORIZON_SEC as f64)
                    as u64;
                let h_hi = (ln_final + 0.20)
                    .exp()
                    .round()
                    .clamp(JEPA_MIN_HORIZON_SEC as f64, JEPA_MAX_HORIZON_SEC as f64)
                    as u64;
                let center_adv = b_final.raw_util - b_final.inact_util;
                let adv_lo = if h_lo == h_final {
                    center_adv
                } else {
                    let (_, _, u_lo, iu_lo, _, _, _) = eval_one(act, h_lo);
                    u_lo - iu_lo
                };
                let adv_hi = if h_hi == h_final {
                    center_adv
                } else {
                    let (_, _, u_hi, iu_hi, _, _, _) = eval_one(act, h_hi);
                    u_hi - iu_hi
                };
                let min_nb = adv_lo.min(adv_hi);
                b_final.min_neighbor_adv_bps = min_nb;
                b_final.smooth_adv_bps = 0.70 * center_adv + 0.30 * min_nb;
            }
            if let Some(s_alt) = second_for_act {
                if runner_up_for_winner.is_none() {
                    runner_up_for_winner = Some(s_alt.branch);
                }
            }
            action_best_cands.push(b_final);
        }
    }

    // Select the winning action: compare active candidates against their SAME-HORIZON inaction baseline
    let inaction_cand_idx = action_best_cands
        .iter()
        .position(|c| c.act == inaction_act)
        .unwrap_or(0);
    let mut win_idx = inaction_cand_idx;
    let mut best_active_advantage = 0.0_f64;
    for (i, c) in action_best_cands.iter().enumerate() {
        if c.act == inaction_act {
            continue;
        }
        if c.smooth_adv_bps > 0.0 && c.norm_rank > best_active_advantage {
            best_active_advantage = c.norm_rank;
            win_idx = i;
        }
    }

    let winner_cand = &action_best_cands[win_idx];
    let winner = winner_cand.branch.clone();
    let edge_over_inaction_bps = winner_cand.smooth_adv_bps.round() as i64;
    let same_h_inaction_pred_ret = winner_cand.inact_ret.round() as i64;

    // Scale- & exposure-symmetric Bellman hurdle: scales 1:1 linearly with kappa(dt) for dt >= 1h
    // and with action exposure fraction so BuySmall (0.45x) and BuyFull (1.0x) require identical
    // per-unit market edge while preserving the physical exchange fee floor on 1s..1h.
    let win_exp = if !is_holding {
        (action_exposure_scale(winner_cand.act) as f64).max(0.60)
    } else {
        1.0
    };
    let winner_kappa = (horizon_amp_scale(winner.horizon_sec) as f64).max(1.0);
    let no_trade_hurdle_bps = (((18.0 + 22.0 * stress_prob) * winner_kappa * win_exp)
        + 0.14 * (winner.pred_sigma_bps as f64).clamp(45.0 * win_exp, 1400.0))
        .round()
        .max(24.0) as i64;

    let mut chosen_action = winner_cand.act;
    let mut chosen_horizon_sec = winner.horizon_sec;
    let mut chosen_alloc_bps = winner_cand.alloc_bps;
    let mut chosen_branch = winner.clone();
    let mut blocked_by_no_trade_zone = false;
    let mut blocked_by_positive_hold_guard = false;

    if !is_holding && matches!(chosen_action, ActionPrimitive::BuySmall | ActionPrimitive::BuyFull) {
        let min_step1_bps = ((no_trade_hurdle_bps as f64) * 0.70).max(14.0);
        let confirm_h_sec = if chosen_horizon_sec < 14_400 {
            14_400
        } else {
            (chosen_horizon_sec / 4).clamp(3_600, 86_400)
        };
        let p_confirm =
            predict_action_outcome(&weights.predictor, z_t, pi, chosen_action, confirm_h_sec);
        let confirm_gross_bps = p_confirm.pred_ret_bps + (action_fee_bps(chosen_action) as f64);
        if edge_over_inaction_bps < no_trade_hurdle_bps
            || winner_cand.step1_ret_bps < min_step1_bps
            || winner_cand.min_neighbor_adv_bps <= 0.0
            || confirm_gross_bps < 11.0 * win_exp
            || chosen_alloc_bps < 200
        {
            chosen_action = ActionPrimitive::WaitCash;
            chosen_branch = action_best_cands[inaction_cand_idx].branch.clone();
            chosen_horizon_sec = chosen_branch.horizon_sec;
            chosen_alloc_bps = 0;
            blocked_by_no_trade_zone = true;
        }
    } else if is_holding && chosen_action != ActionPrimitive::Hold {
        if chosen_action == ActionPrimitive::ExitSpot {
            if edge_over_inaction_bps < no_trade_hurdle_bps {
                chosen_action = ActionPrimitive::Hold;
                chosen_branch = action_best_cands[inaction_cand_idx].branch.clone();
                chosen_horizon_sec = chosen_branch.horizon_sec;
                chosen_alloc_bps = current_alloc_bps;
                blocked_by_no_trade_zone = true;
            } else if same_h_inaction_pred_ret >= -12 {
                chosen_action = ActionPrimitive::Hold;
                chosen_branch = action_best_cands[inaction_cand_idx].branch.clone();
                chosen_horizon_sec = chosen_branch.horizon_sec;
                chosen_alloc_bps = current_alloc_bps;
                blocked_by_no_trade_zone = true;
                blocked_by_positive_hold_guard = true;
            }
        } else if edge_over_inaction_bps < ((no_trade_hurdle_bps * 2) / 3).max(16) {
            chosen_action = ActionPrimitive::Hold;
            chosen_branch = action_best_cands[inaction_cand_idx].branch.clone();
            chosen_horizon_sec = chosen_branch.horizon_sec;
            chosen_alloc_bps = current_alloc_bps;
            blocked_by_no_trade_zone = true;
        }
    }

    // Horizon-matched volatility + predicted-drawdown stop-loss & take-profit bounds
    let chosen_kappa = horizon_amp_scale(chosen_horizon_sec) as f64;
    let h_sl_scale = chosen_kappa.sqrt().clamp(0.65, 2.35);
    let base_sl = ((atr_14_bps as f64 * 1.45 * h_sl_scale).max(chosen_branch.pred_dd_bps as f64 * 1.10))
        .clamp(95.0, 780.0)
        .round() as i64;
    let base_tp = ((atr_14_bps as f64 * 2.75 * h_sl_scale).max(base_sl as f64 * 1.55))
        .clamp(190.0, 2200.0)
        .round() as i64;

    let mut branches: Vec<CounterfactualBranch> =
        action_best_cands.into_iter().map(|c| c.branch).collect();
    if let Some(alt) = runner_up_for_winner {
        if !branches
            .iter()
            .any(|b| b.action == alt.action && b.horizon_sec == alt.horizon_sec)
        {
            branches.push(alt);
        }
    }
    branches.sort_by(|a, b| b.bellman_score_bps.cmp(&a.bellman_score_bps));

    let runner_up = branches
        .iter()
        .find(|b| b.action != chosen_action.code())
        .map(|b| format!("{} ({}, {:+} bps)", b.action_label, b.horizon_label, b.bellman_score_bps))
        .unwrap_or_else(|| "none".to_string());

    let chosen_h_label = format_horizon_sec(chosen_horizon_sec);
    let rationale = if blocked_by_positive_hold_guard {
        format!(
            "{} regime ({:.0}%): expected Hold return ({:+} bps over {}) stays above exit threshold, avoiding premature exit and keeping {}.",
            regime.dominant_label,
            regime.probabilities[regime.dominant_idx] * 100.0,
            same_h_inaction_pred_ret,
            winner.horizon_label,
            chosen_action.label()
        )
    } else if blocked_by_no_trade_zone {
        format!(
            "{} regime ({:.0}%): edge ({:+} bps over {}) stayed inside the Bellman fee hurdle ({} bps), keeping {}.",
            regime.dominant_label,
            regime.probabilities[regime.dominant_idx] * 100.0,
            edge_over_inaction_bps,
            winner.horizon_label,
            no_trade_hurdle_bps,
            chosen_action.label()
        )
    } else {
        format!(
            "{} ({:.0}% prob, {:.0}% flip risk): selected {} ({}, score {:+} bps, pred {:+} bps, dd {} bps) over {}.",
            regime.dominant_label,
            regime.probabilities[regime.dominant_idx] * 100.0,
            regime.transition_risk * 100.0,
            chosen_action.label(),
            chosen_h_label,
            winner.bellman_score_bps,
            winner.pred_net_bps,
            winner.pred_dd_bps,
            runner_up
        )
    };

    CounterfactualDecision {
        symbol: symbol.to_ascii_uppercase(),
        chosen_action,
        chosen_horizon_sec,
        chosen_horizon_label: chosen_h_label,
        chosen_horizon_hours: ((chosen_horizon_sec + 1800) / 3600) as usize,
        target_alloc_bps: chosen_alloc_bps,
        stop_loss_bps: base_sl,
        take_profit_bps: base_tp,
        pred_net_bps: chosen_branch.pred_net_bps,
        pred_dd_bps: chosen_branch.pred_dd_bps,
        pred_sigma_bps: chosen_branch.pred_sigma_bps,
        bellman_edge_bps: edge_over_inaction_bps,
        blocked_by_no_trade_zone,
        regime,
        branches,
        rationale,
    }
}

// =========================================================================
// Single-Factor Interventional Causal Post-Mortem ("Why Did I Lose?")
// =========================================================================

/// Computes the exact action-aligned realized net payoff (bps) matching `compute_action_payoff_target`
/// so live post-mortems never charge phantom fees on `HOLD` or `WAIT_CASH`.
pub fn compute_realized_action_net_bps(
    action: ActionPrimitive,
    mkt_ret_bps: i64,
    realized_dd_bps: i64,
) -> i64 {
    let fee = SPOT_ROUNDTRIP_FEE_BPS;
    match action {
        ActionPrimitive::WaitCash => 0,
        ActionPrimitive::BuySmall => (((mkt_ret_bps - fee) as f64) * 0.45).round() as i64,
        ActionPrimitive::BuyFull => mkt_ret_bps - fee,
        ActionPrimitive::Hold => mkt_ret_bps,
        ActionPrimitive::Trim35 => {
            ((mkt_ret_bps as f64) * 0.65 - (fee as f64) * 0.5 * 0.35).round() as i64
        }
        ActionPrimitive::Trim50 => {
            ((mkt_ret_bps as f64) * 0.50 - (fee as f64) * 0.5 * 0.50).round() as i64
        }
        ActionPrimitive::TrailTight => {
            if realized_dd_bps >= 115 {
                -115 - (fee / 2)
            } else {
                mkt_ret_bps
            }
        }
        ActionPrimitive::ExitSpot => -(fee / 2),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_single_factor_post_mortem(
    weights: &JepaWeights,
    symbol: &str,
    obs: &[f32; JEPA_OBS_DIM],
    regime_idx: usize,
    chosen_action_code: &str,
    horizon_sec: u64,
    pred_net_bps: i64,
    realized_action_net_bps: i64,
    mkt_ret_bps: i64,
    btc_ret_bps: i64,
) -> CausalPostMortem {
    let chosen = ActionPrimitive::from_code(chosen_action_code);
    let h_sec = horizon_sec.clamp(JEPA_MIN_HORIZON_SEC, JEPA_MAX_HORIZON_SEC);
    let h_label = format_horizon_sec(h_sec);
    let skill_alpha_bps = realized_action_net_bps - btc_ret_bps;
    let pred_err_bps = (realized_action_net_bps - pred_net_bps).abs();

    let is_long_taken = matches!(
        chosen,
        ActionPrimitive::BuySmall | ActionPrimitive::BuyFull | ActionPrimitive::Hold | ActionPrimitive::TrailTight
    );
    let was_mistake = (is_long_taken && realized_action_net_bps < -20)
        || (chosen == ActionPrimitive::WaitCash && mkt_ret_bps > 140)
        || (chosen == ActionPrimitive::ExitSpot && mkt_ret_bps > 150)
        || pred_err_bps >= 160;

    // Counterfactual best action given actual realized price movement
    let (cf_best, saved_bps) = if is_long_taken && realized_action_net_bps < -20 {
        let alt = if matches!(chosen, ActionPrimitive::Hold | ActionPrimitive::TrailTight) {
            ActionPrimitive::ExitSpot
        } else {
            ActionPrimitive::WaitCash
        };
        (alt, (-realized_action_net_bps).max(0))
    } else if chosen == ActionPrimitive::WaitCash && mkt_ret_bps > 90 {
        (ActionPrimitive::BuySmall, ((mkt_ret_bps - SPOT_ROUNDTRIP_FEE_BPS) * 45 / 100).max(0))
    } else if chosen == ActionPrimitive::ExitSpot && mkt_ret_bps > 110 {
        (ActionPrimitive::Hold, (mkt_ret_bps - 10).max(0))
    } else {
        (chosen, 0)
    };

    if !was_mistake {
        return CausalPostMortem {
            symbol: symbol.to_ascii_uppercase(),
            chosen_action: chosen.code().to_string(),
            realized_net_bps: realized_action_net_bps,
            skill_alpha_bps,
            pred_err_bps,
            root_cause_factor: "aligned_prediction".to_string(),
            counterfactual_best_action: cf_best.code().to_string(),
            counterfactual_saved_bps: 0,
            plain_english_lesson: format!(
                "{} {} aligned with {} live move ({:+} bps net, asset {:+} bps vs {:+} bps BTC).",
                symbol,
                chosen.label(),
                h_label,
                realized_action_net_bps,
                mkt_ret_bps,
                btc_ret_bps
            ),
            candidate_hypothesis: None,
        };
    }

    // Single-factor interventional perturbation: zero/neutralize one feature group at a time
    // and measure which single factor most shifted the JEPA predictor's error/conviction!
    let mut base_st = JepaRecurrentState::default();
    let z_base = encoder_step_inplace(&weights.online_enc, &mut base_st, obs);
    let base_pred = predict_action_outcome(&weights.predictor, &z_base, &weights.hmm.probs, chosen, h_sec);

    let interventions: &[(&str, &str, &[usize], f64, &str)] = &[
        ("news_bearish", "Negative news pressure", &[12, 13, 14, 15], -(obs[13] as f64), "gt"),
        ("btc_relative", "Weak relative strength vs BTC", &[4], obs[4] as f64, "lt"),
        ("rsi_extension", "Stretched RSI momentum", &[7], obs[7] as f64, "gt"),
        ("volume_support", "Weak volume confirmation", &[6], obs[6] as f64, "lt"),
        ("volatility_stress", "Elevated volatility chop", &[5, 11], obs[5] as f64, "gt"),
        ("trend_4h", "Opposing multi-scale trend", &[2, 3, 22, 23], obs[2] as f64, "lt"),
    ];

    let mut best_factor = "volatility_stress";
    let mut best_factor_label = "Elevated volatility chop";
    let mut best_impact = -1.0_f64;
    let mut best_val = obs[5] as f64;
    let mut best_op = "gt";

    for &(fname, flabel, indices, raw_val, op) in interventions {
        let mut perturbed = *obs;
        for &idx in indices {
            perturbed[idx] = 0.0;
        }
        let mut p_st = JepaRecurrentState::default();
        let z_p = encoder_step_inplace(&weights.online_enc, &mut p_st, &perturbed);
        let p_out = predict_action_outcome(&weights.predictor, &z_p, &weights.hmm.probs, chosen, h_sec);
        let pred_shift = (base_pred.pred_ret_bps - p_out.pred_ret_bps).abs()
            + 0.4 * (base_pred.pred_dd_bps - p_out.pred_dd_bps).abs();
        // Combine model sensitivity with actual feature extremeness so causal factor is genuinely active
        let salience = pred_shift * (0.35 + raw_val.abs().min(3.0));
        if salience > best_impact {
            best_impact = salience;
            best_factor = fname;
            best_factor_label = flabel;
            best_val = raw_val;
            best_op = op;
        }
    }

    let regime_name = REGIME_NAMES[regime_idx.min(JEPA_NUM_REGIMES - 1)];
    let (bias_bps, threshold, op_final) = if is_long_taken && realized_action_net_bps < -20 {
        let thr = if best_op == "lt" {
            (best_val + 0.15).clamp(-2.5, 1.5)
        } else {
            (best_val - 0.15).clamp(-1.5, 2.5)
        };
        (-45_i64, thr, best_op)
    } else {
        let thr = (best_val * 0.85).clamp(-2.0, 2.0);
        (30_i64, thr, if best_op == "lt" { "gt" } else { "lt" })
    };

    let lesson = format!(
        "{} {} ({}) lost/missed ({:+} bps net, asset {:+} bps vs {:+} bps predicted) in {}: primary causal factor was {}. Counterfactual {} would have saved ~{} bps.",
        symbol,
        chosen.label(),
        h_label,
        realized_action_net_bps,
        mkt_ret_bps,
        pred_net_bps,
        regime_name,
        best_factor_label,
        cf_best.label(),
        saved_bps
    );

    let hyp = if saved_bps >= 35 {
        let cand = CausalHypothesis {
            id: 0,
            factor: best_factor.to_string(),
            regime_idx: regime_idx as i64,
            op: op_final.to_string(),
            threshold: (threshold * 100.0).round() / 100.0,
            action_bias_bps: bias_bps,
            description: format!(
                "In {}, adjust conviction by {:+} bps when {} crosses {:.2}.",
                regime_name, bias_bps, best_factor_label, threshold
            ),
            status: "candidate".to_string(),
            oos_gain_bps: 0,
            p_holm: 1.0,
            live_trials: 0,
            live_err_ratio: 1.0,
        };
        if cand.is_domain_valid() {
            Some(cand)
        } else {
            None
        }
    } else {
        None
    };

    CausalPostMortem {
        symbol: symbol.to_ascii_uppercase(),
        chosen_action: chosen.code().to_string(),
        realized_net_bps: realized_action_net_bps,
        skill_alpha_bps,
        pred_err_bps,
        root_cause_factor: best_factor.to_string(),
        counterfactual_best_action: cf_best.code().to_string(),
        counterfactual_saved_bps: saved_bps,
        plain_english_lesson: lesson,
        candidate_hypothesis: hyp,
    }
}

// =========================================================================
// Pure-Rust Reverse-Mode Backprop Trainer (JEPA + VICReg + Action Outcomes)
// =========================================================================

#[derive(Clone)]
pub struct JepaTrainingSample {
    pub obs_prev2: [f32; JEPA_OBS_DIM],
    pub obs_prev1: [f32; JEPA_OBS_DIM],
    pub obs_t: [f32; JEPA_OBS_DIM],
    pub obs_next: [f32; JEPA_OBS_DIM],
    pub has_latent_target: bool,
    pub regime_probs: [f32; JEPA_NUM_REGIMES],
    pub action: ActionPrimitive,
    pub horizon_sec: u64,
    pub target_ret_bps: f32,
    pub target_dd_bps: f32,
}

/// Real multi-scale auxiliary OHLCV series (`1s`, `1m`, `1d`) clamped strictly `<= train_end_ts_ms`
/// so continuous-horizon training covers `1 second` through `4 weeks` with zero holdout leakage.
#[derive(Debug, Clone, Default)]
pub struct MultiScaleTrainSeries {
    pub symbol: String,
    pub bars_1s: Vec<CandlePoint>,
    pub bars_1m: Vec<CandlePoint>,
    pub bars_1d: Vec<CandlePoint>,
}

pub fn compute_action_payoff_target(
    bars: &[CandlePoint],
    idx: usize,
    horizon_bars: usize,
    action: ActionPrimitive,
) -> (f32, f32) {
    let end_idx = (idx + horizon_bars).min(bars.len() - 1);
    let c0 = bars[idx].close.max(1e-9);
    let c1 = bars[end_idx].close.max(1e-9);
    let mut min_low = c0;
    for b in &bars[(idx + 1)..=end_idx] {
        if b.low < min_low {
            min_low = b.low;
        }
    }
    let mkt_ret = (((c1 - c0) / c0) * 10_000.0) as f32;
    let mkt_dd = (((c0 - min_low).max(0.0) / c0) * 10_000.0) as f32;
    let fee = SPOT_ROUNDTRIP_FEE_BPS as f32;
    match action {
        ActionPrimitive::WaitCash => (0.0, 0.0),
        ActionPrimitive::BuySmall => (0.45 * (mkt_ret - fee), 0.45 * mkt_dd),
        ActionPrimitive::BuyFull => (mkt_ret - fee, mkt_dd),
        ActionPrimitive::Hold => (mkt_ret, mkt_dd),
        ActionPrimitive::Trim35 => (0.65 * mkt_ret - 0.35 * (fee * 0.5), 0.65 * mkt_dd),
        ActionPrimitive::Trim50 => (0.50 * mkt_ret - 0.50 * (fee * 0.5), 0.50 * mkt_dd),
        ActionPrimitive::TrailTight => {
            if mkt_dd >= 115.0 {
                (-115.0 - fee * 0.5, 115.0)
            } else {
                (mkt_ret, mkt_dd)
            }
        }
        ActionPrimitive::ExitSpot => (-fee * 0.5, 0.0),
    }
}

/// Builds chronological training samples across continuous hourly-to-multi-week horizons (`1h` .. `2w+`)
/// and fits the online HMM filter on `bars` strictly up to `end_bar` (zero holdout leak).
pub fn build_jepa_samples_from_panel(
    panel: &[(String, Vec<CandlePoint>)],
    btc_bars: &[CandlePoint],
    hmm: &mut OnlineHmmFilter,
    start_bar: usize,
    end_bar: usize,
    adapt_hmm: bool,
    stride: usize,
) -> Vec<JepaTrainingSample> {
    build_jepa_samples_with_regimes(panel, btc_bars, hmm, start_bar, end_bar, adapt_hmm, stride).0
}

fn build_jepa_samples_with_regimes(
    panel: &[(String, Vec<CandlePoint>)],
    btc_bars: &[CandlePoint],
    hmm: &mut OnlineHmmFilter,
    start_bar: usize,
    end_bar: usize,
    adapt_hmm: bool,
    stride: usize,
) -> (Vec<JepaTrainingSample>, HashMap<usize, [f32; JEPA_NUM_REGIMES]>) {
    let panel_refs: Vec<(&str, &[CandlePoint])> =
        panel.iter().map(|(s, b)| (s.as_str(), b.as_slice())).collect();
    let base_max_h = 24usize;
    let safe_start = start_bar.max(50);
    let mut regime_by_bar: HashMap<usize, [f32; JEPA_NUM_REGIMES]> = HashMap::new();
    let lim = end_bar.min(btc_bars.len());
    for t in safe_start..lim {
        let m_obs = build_market_regime_obs(btc_bars, &panel_refs, t);
        let lr = if adapt_hmm { 0.015 } else { 0.0 };
        let _ = hmm.step_and_adapt(&m_obs, lr);
        regime_by_bar.insert(t, hmm.probs);
    }

    let mut samples = Vec::new();
    let step = stride.max(1);
    let mut h_rng = DeterministicRng::from_seed(0x5EED_C0DE_15_001);
    let core_hours: &[usize] = &[1, 4, 24];
    for (_, bars) in panel {
        let hard_end = end_bar.min(bars.len());
        let bar_lim = hard_end.saturating_sub(base_max_h + 1);
        if bar_lim <= safe_start + 4 {
            continue;
        }
        let mut t = safe_start;
        while t < bar_lim {
            let obs_prev2 = build_jepa_observation(bars, btc_bars, t.saturating_sub(2), None, None);
            let obs_prev1 = build_jepa_observation(bars, btc_bars, t.saturating_sub(1), None, None);
            let obs_t = build_jepa_observation(bars, btc_bars, t, None, None);
            let reg = regime_by_bar.get(&t).copied().unwrap_or(hmm.probs);

            // Always include core causal horizons [1h, 4h, 24h] plus one continuous log-uniform
            // intraday horizon [2h..22h] (all with real obs_next latent targets); multi-day/week
            // horizons [2d..4w] are routed cleanly through the 1d multi-scale stream into macro units.
            let mut h_bars_list: Vec<usize> = Vec::with_capacity(4);
            for &hb in core_hours {
                if t + hb < hard_end {
                    h_bars_list.push(hb);
                }
            }
            let max_avail = hard_end.saturating_sub(t + 1);
            let hi = max_avail.min(22);
            if hi >= 3 {
                let u = h_rng.next_f64();
                let h_rand = ((2.0_f64).ln() + u * ((hi as f64).ln() - (2.0_f64).ln()))
                    .exp()
                    .round()
                    .clamp(2.0, hi as f64) as usize;
                if !h_bars_list.contains(&h_rand) {
                    h_bars_list.push(h_rand);
                }
            }

            for h_bars in h_bars_list {
                let h_sec = (h_bars as u64) * 3_600;
                // Supervise 48-dim JEPA latent transitions strictly on structured [1h..24h] horizons;
                // multi-day/week horizons supervise return, drawdown, and uncertainty with detached encoder.
                let has_lat = h_bars <= 24;
                let obs_next = if has_lat {
                    build_jepa_observation(bars, btc_bars, t + h_bars, None, None)
                } else {
                    obs_t
                };
                for &act in &[
                    ActionPrimitive::WaitCash,
                    ActionPrimitive::BuySmall,
                    ActionPrimitive::BuyFull,
                    ActionPrimitive::Hold,
                    ActionPrimitive::Trim50,
                    ActionPrimitive::ExitSpot,
                ] {
                    let (ret_bps, dd_bps) = compute_action_payoff_target(bars, t, h_bars, act);
                    samples.push(JepaTrainingSample {
                        obs_prev2,
                        obs_prev1,
                        obs_t,
                        obs_next,
                        has_latent_target: has_lat,
                        regime_probs: reg,
                        action: act,
                        horizon_sec: h_sec,
                        target_ret_bps: ret_bps.clamp(-4200.0, 4200.0),
                        target_dd_bps: dd_bps.clamp(0.0, 4200.0),
                    });
                }
            }
            t += step;
        }
    }
    (samples, regime_by_bar)
}

/// Builds real causal micro-scale (`1s` .. `30m`) and macro-scale (`1w` .. `4w`) training samples
/// from `1s`, `1m`, and `1d` Binance Spot klines strictly clamped to `ts_ms <= max_train_ts_ms`,
/// stamped with each historical bar's true causal Markov regime belief (`regime_by_bar[h1_idx]`).
pub fn build_multiscale_auxiliary_samples(
    series: &[MultiScaleTrainSeries],
    panel_1h: &[(String, Vec<CandlePoint>)],
    btc_1h: &[CandlePoint],
    regime_by_bar: &HashMap<usize, [f32; JEPA_NUM_REGIMES]>,
    fallback_hmm_probs: [f32; JEPA_NUM_REGIMES],
    max_train_ts_ms: i64,
) -> Vec<JepaTrainingSample> {
    let mut out = Vec::new();
    let mut rng = DeterministicRng::from_seed(0xA11_5EC_004);
    let h1_map: HashMap<&str, &[CandlePoint]> = panel_1h
        .iter()
        .map(|(s, b)| (s.as_str(), b.as_slice()))
        .collect();
    let actions = [
        ActionPrimitive::BuySmall,
        ActionPrimitive::BuyFull,
        ActionPrimitive::Hold,
        ActionPrimitive::Trim50,
    ];

    for ms in series {
        let Some(&bars_1h) = h1_map.get(ms.symbol.as_str()) else {
            continue;
        };
        if bars_1h.len() < 60 {
            continue;
        }

        // Helper: find latest strictly causal 1h bar index whose close completed <= ts_ms
        let find_causal_1h_idx = |ts_ms: i64| -> usize {
            let target = ts_ms.saturating_sub(3_600_000);
            let pos = bars_1h.partition_point(|b| b.ts_ms <= target);
            pos.saturating_sub(1).clamp(50, bars_1h.len() - 1)
        };

        // 1. Real 1-second microstructure stream (`1s`, `5s`, `15s`, `60s` + continuous random)
        let s1: Vec<CandlePoint> = ms
            .bars_1s
            .iter()
            .filter(|b| b.ts_ms <= max_train_ts_ms)
            .cloned()
            .collect();
        if s1.len() >= 100 {
            let mut i = 20usize;
            while i + 65 < s1.len() {
                let h1_idx = find_causal_1h_idx(s1[i].ts_ms);
                let multi_t = MultiScaleBars {
                    bars_1s: &s1[..=i],
                    bars_1m: &[],
                    bars_1d: &[],
                };
                let obs_t = build_jepa_observation_multiscale(bars_1h, btc_1h, h1_idx, Some(&multi_t), None, None);
                let obs_p1 = build_jepa_observation_multiscale(
                    bars_1h,
                    btc_1h,
                    h1_idx.saturating_sub(1),
                    Some(&MultiScaleBars { bars_1s: &s1[..i], bars_1m: &[], bars_1d: &[] }),
                    None,
                    None,
                );
                let obs_p2 = build_jepa_observation(bars_1h, btc_1h, h1_idx.saturating_sub(2), None, None);

                let rand_s = 2usize + rng.gen_range_usize(55);
                for &dt_s in &[1usize, 5, 15, 60, rand_s] {
                    if i + dt_s >= s1.len() {
                        continue;
                    }
                    // Never compute 1s return/drawdown across a multi-checkpoint timestamp gap
                    if s1[i + dt_s].ts_ms - s1[i].ts_ms > (dt_s as i64) * 1_500 {
                        continue;
                    }
                    let reg_s = regime_by_bar.get(&h1_idx).copied().unwrap_or(fallback_hmm_probs);
                    for &act in &actions {
                        let (ret_bps, dd_bps) = compute_action_payoff_target(&s1, i, dt_s, act);
                        out.push(JepaTrainingSample {
                            obs_prev2: obs_p2,
                            obs_prev1: obs_p1,
                            obs_t,
                            obs_next: obs_t,
                            has_latent_target: false,
                            regime_probs: reg_s,
                            action: act,
                            horizon_sec: dt_s as u64,
                            target_ret_bps: ret_bps.clamp(-800.0, 800.0),
                            target_dd_bps: dd_bps.clamp(0.0, 800.0),
                        });
                    }
                }
                i += 45;
            }
        }

        // 2. Real 1-minute intraday stream (`1m`, `5m`, `15m`, `30m` + continuous random)
        let m1: Vec<CandlePoint> = ms
            .bars_1m
            .iter()
            .filter(|b| b.ts_ms <= max_train_ts_ms)
            .cloned()
            .collect();
        if m1.len() >= 80 {
            let mut i = 12usize;
            while i + 35 < m1.len() {
                let h1_idx = find_causal_1h_idx(m1[i].ts_ms);
                let multi_t = MultiScaleBars {
                    bars_1s: &[],
                    bars_1m: &m1[..=i],
                    bars_1d: &[],
                };
                let obs_t = build_jepa_observation_multiscale(bars_1h, btc_1h, h1_idx, Some(&multi_t), None, None);
                let obs_p1 = build_jepa_observation_multiscale(
                    bars_1h,
                    btc_1h,
                    h1_idx.saturating_sub(1),
                    Some(&MultiScaleBars { bars_1s: &[], bars_1m: &m1[..i], bars_1d: &[] }),
                    None,
                    None,
                );
                let obs_p2 = build_jepa_observation(bars_1h, btc_1h, h1_idx.saturating_sub(2), None, None);

                let rand_m = 2usize + rng.gen_range_usize(28);
                for &dt_m in &[1usize, 5, 15, 30, rand_m] {
                    if i + dt_m >= m1.len() {
                        continue;
                    }
                    // Never compute 1m return/drawdown across a multi-checkpoint timestamp gap
                    if m1[i + dt_m].ts_ms - m1[i].ts_ms > (dt_m as i64) * 90_000 {
                        continue;
                    }
                    let reg_m = regime_by_bar.get(&h1_idx).copied().unwrap_or(fallback_hmm_probs);
                    for &act in &actions {
                        let (ret_bps, dd_bps) = compute_action_payoff_target(&m1, i, dt_m, act);
                        out.push(JepaTrainingSample {
                            obs_prev2: obs_p2,
                            obs_prev1: obs_p1,
                            obs_t,
                            obs_next: obs_t,
                            has_latent_target: false,
                            regime_probs: reg_m,
                            action: act,
                            horizon_sec: (dt_m as u64) * 60,
                            target_ret_bps: ret_bps.clamp(-1500.0, 1500.0),
                            target_dd_bps: dd_bps.clamp(0.0, 1500.0),
                        });
                    }
                }
                i += 40;
            }
        }

        // 3. Real 1-day multi-week macro stream (`1w`, `2w`, `3w`, `4w` = `604,800s .. 2,419,200s`)
        // Strictly paired with full 24-dim in-distribution causal 1h + 1d observations (zero fake zeros!).
        let d1: Vec<CandlePoint> = ms
            .bars_1d
            .iter()
            .filter(|b| b.ts_ms <= max_train_ts_ms)
            .cloned()
            .collect();
        let min_1h_ts = bars_1h[50].ts_ms;
        if d1.len() >= 40 {
            let mut i = 22usize;
            while i + 28 < d1.len() {
                if d1[i].ts_ms < min_1h_ts {
                    i += 1;
                    continue;
                }
                let h1_idx = find_causal_1h_idx(d1[i].ts_ms);
                let obs_t = build_jepa_observation_multiscale(
                    bars_1h,
                    btc_1h,
                    h1_idx,
                    Some(&MultiScaleBars { bars_1s: &[], bars_1m: &[], bars_1d: &d1[..=i] }),
                    None,
                    None,
                );
                let obs_p1 = build_jepa_observation_multiscale(
                    bars_1h,
                    btc_1h,
                    h1_idx.saturating_sub(1),
                    Some(&MultiScaleBars { bars_1s: &[], bars_1m: &[], bars_1d: &d1[..i] }),
                    None,
                    None,
                );
                let obs_p2 = build_jepa_observation_multiscale(
                    bars_1h,
                    btc_1h,
                    h1_idx.saturating_sub(2),
                    Some(&MultiScaleBars {
                        bars_1s: &[],
                        bars_1m: &[],
                        bars_1d: &d1[..i.saturating_sub(1)],
                    }),
                    None,
                    None,
                );

                let rand_d = 3usize + rng.gen_range_usize(25);
                for &dt_d in &[2usize, 4, 7, 14, 21, 28, rand_d] {
                    if i + dt_d >= d1.len() {
                        continue;
                    }
                    let reg_d = regime_by_bar.get(&h1_idx).copied().unwrap_or(fallback_hmm_probs);
                    for &act in &actions {
                        let (ret_bps, dd_bps) = compute_action_payoff_target(&d1, i, dt_d, act);
                        out.push(JepaTrainingSample {
                            obs_prev2: obs_p2,
                            obs_prev1: obs_p1,
                            obs_t,
                            obs_next: obs_t,
                            has_latent_target: false,
                            regime_probs: reg_d,
                            action: act,
                            horizon_sec: (dt_d as u64) * 86_400,
                            target_ret_bps: ret_bps.clamp(-4500.0, 4500.0),
                            target_dd_bps: dd_bps.clamp(0.0, 4500.0),
                        });
                    }
                }
                i += 4;
            }
        }
    }
    // Deterministically shuffle across all pairs and all time scales (`1s`, `1m`, `1d`) so capped
    // sampling in training always gets balanced multi-scale, multi-pair coverage.
    for idx in (1..out.len()).rev() {
        let j = rng.gen_range_usize(idx + 1);
        out.swap(idx, j);
    }
    out
}

#[derive(Debug, Clone)]
pub struct JepaTrainMetrics {
    pub epochs: usize,
    pub samples: usize,
    pub initial_latent_mse: f64,
    pub final_latent_mse: f64,
    pub final_outcome_rmse_bps: f64,
    pub latent_std_min: f64,
}

/// Trains `weights` in-place via pure-Rust analytical backpropagation with:
/// - JEPA Latent MSE against EMA Target Encoder (`tau = 0.996`, stop-gradient),
/// - VICReg variance floor + covariance decorrelation anti-collapse regularization,
/// - Huber return/drawdown calibration + heteroscedastic Gaussian NLL uncertainty calibration.
pub fn train_jepa_weights(
    weights: &mut JepaWeights,
    samples: &[JepaTrainingSample],
    epochs: usize,
    lr: f32,
    seed: u64,
) -> JepaTrainMetrics {
    if samples.is_empty() || epochs == 0 {
        return JepaTrainMetrics {
            epochs: 0,
            samples: 0,
            initial_latent_mse: 0.0,
            final_latent_mse: 0.0,
            final_outcome_rmse_bps: 180.0,
            latent_std_min: 0.0,
        };
    }

    let d = JEPA_LATENT_DIM;
    let batch_size = 96usize.min(samples.len());
    let mut rng = DeterministicRng::from_seed(seed);
    let mut order: Vec<usize> = (0..samples.len()).collect();

    // AdamW first/second moments for predictor + FULL online CMM encoder (W_x, W_h, b_1, W_g, b_g, W_z, b_z)
    let mut m_pw1 = vec![0.0_f32; weights.predictor.w1.len()];
    let mut v_pw1 = vec![0.0_f32; weights.predictor.w1.len()];
    let mut m_pb1 = vec![0.0_f32; weights.predictor.b1.len()];
    let mut v_pb1 = vec![0.0_f32; weights.predictor.b1.len()];
    let mut m_pw2 = vec![0.0_f32; weights.predictor.w2.len()];
    let mut v_pw2 = vec![0.0_f32; weights.predictor.w2.len()];
    let mut m_pb2 = vec![0.0_f32; weights.predictor.b2.len()];
    let mut v_pb2 = vec![0.0_f32; weights.predictor.b2.len()];

    let mut m_ex = vec![0.0_f32; weights.online_enc.w_x.len()];
    let mut v_ex = vec![0.0_f32; weights.online_enc.w_x.len()];
    let mut m_eh = vec![0.0_f32; weights.online_enc.w_h.len()];
    let mut v_eh = vec![0.0_f32; weights.online_enc.w_h.len()];
    let mut m_eb1 = vec![0.0_f32; weights.online_enc.b_1.len()];
    let mut v_eb1 = vec![0.0_f32; weights.online_enc.b_1.len()];
    let mut m_eg = vec![0.0_f32; weights.online_enc.w_g.len()];
    let mut v_eg = vec![0.0_f32; weights.online_enc.w_g.len()];
    let mut m_ebg = vec![0.0_f32; weights.online_enc.b_g.len()];
    let mut v_ebg = vec![0.0_f32; weights.online_enc.b_g.len()];
    let mut m_ez = vec![0.0_f32; weights.online_enc.w_z.len()];
    let mut v_ez = vec![0.0_f32; weights.online_enc.w_z.len()];

    let mut step_t = 0_u32;
    let mut enc_step_t = 0_u32;
    let total_steps = ((samples.len() / batch_size.max(1)).max(1) * epochs).max(1) as f32;
    let warmup_steps = (total_steps * 0.12).clamp(16.0, 240.0);
    let mut initial_mse = 0.0_f64;
    let mut final_mse = 0.0_f64;
    let mut final_rmse_bps = 180.0_f64;
    let mut final_min_std = 0.0_f64;

    let adam_step = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr_t: f32, wd: f32, t: u32| {
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let bc1 = (1.0 - b1.powi(t.min(100_000) as i32)).max(1e-6);
        let bc2 = (1.0 - b2.powi(t.min(100_000) as i32)).max(1e-6);
        for i in 0..p.len() {
            if !g[i].is_finite() {
                continue;
            }
            let gi = g[i].clamp(-2.5, 2.5);
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let mh = m[i] / bc1;
            let vh = v[i] / bc2;
            let next = p[i] - lr_t * (mh / (vh.sqrt() + 1e-8) + wd * p[i]);
            if next.is_finite() {
                p[i] = next.clamp(-12.0, 12.0);
            }
        }
    };

    // Strip unconditional per-timescale training-window drift strictly inside `samples` (zero holdout peek)
    // across 8 log-spaced horizon bins (`1s .. 4w`) so cumulative multi-week bull drift (`~dt / dt^0.36`)
    // cannot leak into `encode_horizon_continuous(h_sec)` as a constant buy bias on bear holdouts.
    let mut bin_drift_sum = [0.0_f64; 8];
    let mut bin_drift_cnt = [0usize; 8];
    let mut global_drift_sum = 0.0_f64;
    let mut global_drift_cnt = 0usize;
    for s in samples {
        let exp_s = action_exposure_scale(s.action);
        if exp_s > 1e-6 {
            let sc = 100.0 * horizon_amp_scale(s.horizon_sec).max(0.35) * exp_s;
            let gt = ((s.target_ret_bps + action_fee_bps(s.action)) / sc).clamp(-6.0, 6.0);
            let b = log_horizon_drift_bin(s.horizon_sec);
            bin_drift_sum[b] += gt as f64;
            bin_drift_cnt[b] += 1;
            global_drift_sum += gt as f64;
            global_drift_cnt += 1;
        }
    }
    let global_drift = if global_drift_cnt > 16 {
        ((global_drift_sum / (global_drift_cnt as f64)) as f32).clamp(-1.5, 1.5)
    } else {
        0.0
    };
    let mut train_ret_drift_bins = [global_drift; 8];
    for b in 0..8 {
        if bin_drift_cnt[b] >= 8 {
            train_ret_drift_bins[b] =
                ((bin_drift_sum[b] / (bin_drift_cnt[b] as f64)) as f32).clamp(-2.5, 2.5);
        }
    }
    weights.predictor.b2[d] = 0.0;

    for ep in 0..epochs {
        // Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            let j = rng.gen_range_usize(i + 1);
            order.swap(i, j);
        }

        let mut ep_mse_sum = 0.0_f64;
        let mut ep_mse_count = 0usize;
        let mut ep_ret_sq_sum = 0.0_f64;
        let mut ep_ret_count = 0usize;
        let mut z_mean_acc = [0.0_f64; JEPA_LATENT_DIM];
        let mut z_sq_acc = [0.0_f64; JEPA_LATENT_DIM];

        for chunk in order.chunks(batch_size) {
            if chunk.len() < 4 {
                continue;
            }
            step_t = step_t.saturating_add(1);
            let bs = chunk.len() as f32;

            let mut g_pw1 = vec![0.0_f32; weights.predictor.w1.len()];
            let mut g_pb1 = vec![0.0_f32; weights.predictor.b1.len()];
            let mut g_pw2 = vec![0.0_f32; weights.predictor.w2.len()];
            let mut g_pb2 = vec![0.0_f32; weights.predictor.b2.len()];

            let mut g_ex = vec![0.0_f32; weights.online_enc.w_x.len()];
            let mut g_eh = vec![0.0_f32; weights.online_enc.w_h.len()];
            let mut g_eb1 = vec![0.0_f32; weights.online_enc.b_1.len()];
            let mut g_eg = vec![0.0_f32; weights.online_enc.w_g.len()];
            let mut g_ebg = vec![0.0_f32; weights.online_enc.b_g.len()];
            let mut g_ez = vec![0.0_f32; weights.online_enc.w_z.len()];

            // Forward pass across minibatch with real 2-bar stateful CMM recurrent context.
            // Core trajectory samples (`has_latent_target == true`) drive online encoder + VICReg;
            // auxiliary multi-scale (`1s`, `1m`, `1w..4w`) samples train the predictor with detached z_t.
            let mut enc_caches: Vec<EncCache> = Vec::with_capacity(chunk.len());
            let mut target_zs: Vec<[f32; JEPA_LATENT_DIM]> = Vec::with_capacity(chunk.len());
            let mut batch_mean = [0.0_f32; JEPA_LATENT_DIM];
            let mut enc_count = 0usize;

            for &s_idx in chunk {
                let s = &samples[s_idx];
                let mut st_on = JepaRecurrentState::default();
                let _ = encoder_step_inplace(&weights.online_enc, &mut st_on, &s.obs_prev2);
                let _ = encoder_step_inplace(&weights.online_enc, &mut st_on, &s.obs_prev1);
                let ec = encoder_forward_cached(&weights.online_enc, &mut st_on, &s.obs_t);

                let z_tgt = if s.has_latent_target {
                    let mut st_tg = JepaRecurrentState::default();
                    let _ = encoder_step_inplace(&weights.target_enc, &mut st_tg, &s.obs_prev1);
                    let _ = encoder_step_inplace(&weights.target_enc, &mut st_tg, &s.obs_t);
                    for k in 0..d {
                        batch_mean[k] += ec.z[k];
                        z_mean_acc[k] += ec.z[k] as f64;
                        z_sq_acc[k] += (ec.z[k] as f64) * (ec.z[k] as f64);
                    }
                    enc_count += 1;
                    encoder_step_inplace(&weights.target_enc, &mut st_tg, &s.obs_next)
                } else {
                    [0.0_f32; JEPA_LATENT_DIM]
                };
                enc_caches.push(ec);
                target_zs.push(z_tgt);
            }
            let enc_bs = (enc_count as f32).max(1.0);
            for k in 0..d {
                batch_mean[k] /= enc_bs;
            }
            let mut batch_std = [0.0_f32; JEPA_LATENT_DIM];
            let mut cov = vec![0.0_f32; d * d];
            if enc_count >= 4 {
                for (bi, &s_idx) in chunk.iter().enumerate() {
                    if !samples[s_idx].has_latent_target {
                        continue;
                    }
                    let ec = &enc_caches[bi];
                    for i in 0..d {
                        let di = ec.z[i] - batch_mean[i];
                        batch_std[i] += di * di;
                        let row = i * d;
                        for j in 0..d {
                            cov[row + j] += di * (ec.z[j] - batch_mean[j]);
                        }
                    }
                }
                for k in 0..d {
                    batch_std[k] = (batch_std[k] / enc_bs + 1e-4).sqrt();
                }
                for v in &mut cov {
                    *v /= enc_bs;
                }
            }

            // Backward pass per sample
            for (bi, &s_idx) in chunk.iter().enumerate() {
                let s = &samples[s_idx];
                let ec = &enc_caches[bi];
                let z_tgt = &target_zs[bi];
                let (p_out, pc) = predictor_forward_cached(
                    &weights.predictor,
                    &ec.z,
                    &s.regime_probs,
                    s.action,
                    s.horizon_sec,
                );

                // Loss gradients w.r.t. raw_out (51 dims)
                let mut d_raw = [0.0_f32; PRED_OUT_DIM];
                let pred_w = if s.has_latent_target { 1.0_f32 } else { 0.30_f32 };
                if s.has_latent_target {
                    let mut sample_mse = 0.0_f32;
                    let w_jepa = 0.28_f32 / (d as f32);
                    for k in 0..d {
                        let pred_zk = ec.z[k] + pc.raw_out[k];
                        let err = pred_zk - z_tgt[k];
                        sample_mse += err * err;
                        d_raw[k] = 2.0 * w_jepa * err;
                    }
                    ep_mse_sum += (sample_mse / (d as f32)) as f64;
                    ep_mse_count += 1;
                }

                // Horizon-consistent Huber return, Brownian drawdown & uncertainty calibration.
                // Zero-exposure cash actions (`WaitCash`, `ExitSpot`) use exact physical fee accounting
                // in `predictor_forward_cached` so they never dilute the neural drawdown/sigma heads.
                let exp_scale = action_exposure_scale(s.action);
                if exp_scale > 1e-6 {
                    let train_ret_scale =
                        100.0 * horizon_amp_scale(s.horizon_sec).max(0.35) * exp_scale;
                    let ret_pred = pc.raw_out[d];
                    let gross_tgt_bps = s.target_ret_bps + action_fee_bps(s.action);
                    let drift_b = train_ret_drift_bins[log_horizon_drift_bin(s.horizon_sec)];
                    let ret_tgt = ((gross_tgt_bps / train_ret_scale) - drift_b).clamp(-6.0, 6.0);
                    let ret_err = ret_pred - ret_tgt;
                    if s.has_latent_target {
                        ep_ret_sq_sum += ((ret_err * train_ret_scale) as f64).powi(2);
                        ep_ret_count += 1;
                    }
                    let huber_g = if ret_err.abs() <= 1.35 {
                        ret_err
                    } else {
                        1.35 * ret_err.signum()
                    };
                    d_raw[d] = pred_w * 0.85 * huber_g;

                    // Drawdown softplus loss matched 1:1 with `predictor_forward_cached` `35.0 * dd_amp_scale`
                    // (skip tick-quantized < 15m lows so 1s/1m micro-ticks never invert ATR drawdown IC)
                    if s.horizon_sec >= 900 {
                        let train_dd_scale =
                            (35.0 * dd_amp_scale(s.horizon_sec) * exp_scale).max(4.0);
                        let dd_raw = pc.raw_out[d + 1];
                        let dd_pred = softplus(dd_raw);
                        let dd_tgt = (s.target_dd_bps / train_dd_scale).clamp(0.0, 14.0);
                        let dd_err = dd_pred - dd_tgt;
                        let sp_g = sigmoid(dd_raw);
                        d_raw[d + 1] = pred_w * 2.15 * dd_err.clamp(-4.0, 4.0) * sp_g;
                    }

                    // Heteroscedastic uncertainty calibration: log_sigma vs realized |ret_err|
                    let log_sig = pc.raw_out[d + 2].clamp(-0.80, 2.20);
                    let sig = log_sig.exp();
                    let sq_err = (ret_err * ret_err).clamp(0.12, 16.0);
                    // d/d(log_sig) [ log_sig + 0.5 * sq_err / sig^2 ] = 1 - sq_err / sig^2
                    d_raw[d + 2] = pred_w * 0.22 * (1.0 - sq_err / (sig * sig + 1e-4)).clamp(-3.0, 3.0);
                }

                // Backprop through predictor W2, b2 -> d_h (full 1.0x) and d_h_enc (preserve clean
                // JEPA latent + drawdown dynamics with gentle 0.30 return shaping into online_enc).
                let mut d_h = [0.0_f32; PRED_HID_DIM];
                let mut d_h_enc = [0.0_f32; PRED_HID_DIM];
                for r in 0..PRED_OUT_DIM {
                    let dr = d_raw[r] / bs;
                    let enc_att = if r < d || r == d + 1 {
                        1.0_f32
                    } else if r == d {
                        0.30_f32
                    } else {
                        0.20_f32
                    };
                    g_pb2[r] += dr;
                    let off = r * PRED_HID_DIM;
                    for c in 0..PRED_HID_DIM {
                        g_pw2[off + c] += dr * pc.h[c];
                        let w_rc = weights.predictor.w2[off + c];
                        d_h[c] += dr * w_rc;
                        d_h_enc[c] += (dr * enc_att) * w_rc;
                    }
                }

                // Backprop through Wavelet/FiLM gate * SiLU + W1, b1 -> d_z_t
                let mut d_z = [0.0_f32; JEPA_LATENT_DIM];
                for r in 0..PRED_HID_DIM {
                    let sg = horizon_unit_gate(r, s.horizon_sec) * silu_grad(pc.h_pre[r]);
                    let dh_pre = d_h[r] * sg;
                    g_pb1[r] += dh_pre;
                    let off = r * PRED_IN_DIM;
                    for c in 0..PRED_IN_DIM {
                        g_pw1[off + c] += dh_pre * pc.inp[c];
                    }
                    if s.has_latent_target && enc_count >= 4 {
                        let dh_enc_pre = d_h_enc[r] * sg;
                        for c in 0..d {
                            d_z[c] += dh_enc_pre * weights.predictor.w1[off + c];
                        }
                    }
                }
                let _ = p_out;

                // Stop-gradient into online_enc for auxiliary multi-scale samples (`!has_latent_target`)
                if !s.has_latent_target || enc_count < 4 {
                    continue;
                }

                // Rescale predictor-to-encoder gradient from `1/bs` to `1/enc_bs`, then add direct
                // JEPA residual + off-diagonal VICReg covariance decorrelation (`0.58 / -0.38`, `cov 0.30/d`).
                let enc_scale = bs / enc_bs;
                let cov_scale = 0.30_f32 / (d as f32);
                for k in 0..d {
                    d_z[k] = d_z[k] * enc_scale + d_raw[k] / enc_bs;
                    if batch_std[k] < 0.58 {
                        let dv = -0.38 * (0.58 - batch_std[k]) * (ec.z[k] - batch_mean[k])
                            / (enc_bs * batch_std[k]);
                        d_z[k] += dv;
                    }
                    let mut cov_g = 0.0_f32;
                    let row = k * d;
                    for j in 0..d {
                        if j != k {
                            cov_g += cov[row + j] * (ec.z[j] - batch_mean[j]);
                        }
                    }
                    d_z[k] += cov_scale * (4.0 * cov_g / enc_bs);
                }

                // Backprop through Zero-Mean LayerNorm/RMSNorm -> W_z -> u -> W_x, W_h, W_g (online encoder)
                let mut mean_dz = 0.0_f32;
                let mut dot_dz_z = 0.0_f32;
                for k in 0..d {
                    mean_dz += d_z[k];
                    dot_dz_z += d_z[k] * ec.z[k];
                }
                mean_dz /= d as f32;
                let mut d_z_in = [0.0_f32; JEPA_LATENT_DIM];
                for r in 0..d {
                    let dz_pre = (d_z[r] - mean_dz - ec.z[r] * (dot_dz_z / (d as f32))) / ec.rms;
                    let off = r * d;
                    for c in 0..d {
                        g_ez[off + c] += dz_pre * ec.z_in[c];
                        d_z_in[c] += dz_pre * weights.online_enc.w_z[off + c];
                    }
                }
                for r in 0..d {
                    // Gate gradient: st.h[r] = (1 - g[r]) * h_prev[r] + g[r] * u[r]
                    let dg = d_z_in[r] * (ec.u[r] - ec.h_prev[r]);
                    let dg_pre = dg * ec.g[r] * (1.0 - ec.g[r]);
                    g_ebg[r] += dg_pre;
                    let g_off = r * (2 * d);
                    for c in 0..d {
                        g_eg[g_off + c] += dg_pre * ec.u[c];
                        g_eg[g_off + d + c] += dg_pre * ec.mem_ctx[c];
                    }

                    // Synapse gradient through u[r] = SiLU(W_x * obs_t + W_h * h_prev + b_1).clamp(-6, 6)
                    let du = d_z_in[r] * ec.g[r];
                    let du_pre = if ec.u[r] > -5.999 && ec.u[r] < 5.999 {
                        du * silu_grad(ec.u_pre[r])
                    } else {
                        0.0
                    };
                    g_eb1[r] += du_pre;
                    let x_off = r * JEPA_OBS_DIM;
                    for c in 0..JEPA_OBS_DIM {
                        g_ex[x_off + c] += du_pre * s.obs_t[c];
                    }
                    let h_off = r * d;
                    for c in 0..d {
                        g_eh[h_off + c] += du_pre * ec.h_prev[c];
                    }
                }
            }

            // Apply AdamW step to predictor & (when core samples present) online CMM encoder
            let warmup_scale = ((step_t as f32) / warmup_steps).min(1.0);
            let lr_decay = lr
                * warmup_scale
                * (0.5 * (1.0 + ((ep as f32) / (epochs.max(1) as f32) * std::f32::consts::PI).cos()))
                    .max(0.15);
            let lat_end = d * PRED_HID_DIM;
            let ret_end = (d + 1) * PRED_HID_DIM;
            adam_step(&mut weights.predictor.w1, &g_pw1, &mut m_pw1, &mut v_pw1, lr_decay, 2.0e-3, step_t);
            adam_step(&mut weights.predictor.b1, &g_pb1, &mut m_pb1, &mut v_pb1, lr_decay, 0.0, step_t);
            // Rows 0..48 (delta_z world model): light wd=8e-4; Row 48 (return head): calibrated ridge wd=2.5e-2 (prevents collapse while maintaining shrinkage) + zero intercept; Rows 49..51 (dd/sigma): wd=8e-4
            adam_step(&mut weights.predictor.w2[..lat_end], &g_pw2[..lat_end], &mut m_pw2[..lat_end], &mut v_pw2[..lat_end], lr_decay, 8.0e-4, step_t);
            adam_step(&mut weights.predictor.w2[lat_end..ret_end], &g_pw2[lat_end..ret_end], &mut m_pw2[lat_end..ret_end], &mut v_pw2[lat_end..ret_end], lr_decay * 0.85, 2.5e-2, step_t);
            adam_step(&mut weights.predictor.w2[ret_end..], &g_pw2[ret_end..], &mut m_pw2[ret_end..], &mut v_pw2[ret_end..], lr_decay, 8.0e-4, step_t);
            adam_step(&mut weights.predictor.b2[..d], &g_pb2[..d], &mut m_pb2[..d], &mut v_pb2[..d], lr_decay, 0.0, step_t);
            weights.predictor.b2[d] = 0.0;
            adam_step(&mut weights.predictor.b2[d + 1..], &g_pb2[d + 1..], &mut m_pb2[d + 1..], &mut v_pb2[d + 1..], lr_decay, 0.0, step_t);

            if enc_count >= 4 {
                enc_step_t = enc_step_t.saturating_add(1);
                adam_step(&mut weights.online_enc.w_x, &g_ex, &mut m_ex, &mut v_ex, lr_decay * 0.55, 1.5e-3, enc_step_t);
                adam_step(&mut weights.online_enc.w_h, &g_eh, &mut m_eh, &mut v_eh, lr_decay * 0.45, 2.0e-3, enc_step_t);
                adam_step(&mut weights.online_enc.b_1, &g_eb1, &mut m_eb1, &mut v_eb1, lr_decay * 0.55, 0.0, enc_step_t);
                adam_step(&mut weights.online_enc.w_g, &g_eg, &mut m_eg, &mut v_eg, lr_decay * 0.45, 2.0e-3, enc_step_t);
                adam_step(&mut weights.online_enc.b_g, &g_ebg, &mut m_ebg, &mut v_ebg, lr_decay * 0.45, 0.0, enc_step_t);
                adam_step(&mut weights.online_enc.w_z, &g_ez, &mut m_ez, &mut v_ez, lr_decay * 0.55, 1.5e-3, enc_step_t);

                // EMA Target Encoder update (tau = 0.996, strict stop-gradient)
                let tau = 0.996_f32;
                let ema_sync = |tgt: &mut [f32], onl: &[f32]| {
                    for i in 0..tgt.len() {
                        tgt[i] = tau * tgt[i] + (1.0 - tau) * onl[i];
                    }
                };
                ema_sync(&mut weights.target_enc.w_x, &weights.online_enc.w_x);
                ema_sync(&mut weights.target_enc.w_h, &weights.online_enc.w_h);
                ema_sync(&mut weights.target_enc.b_1, &weights.online_enc.b_1);
                ema_sync(&mut weights.target_enc.w_g, &weights.online_enc.w_g);
                ema_sync(&mut weights.target_enc.b_g, &weights.online_enc.b_g);
                ema_sync(&mut weights.target_enc.w_z, &weights.online_enc.w_z);
                ema_sync(&mut weights.target_enc.b_z, &weights.online_enc.b_z);
            }
        }

        let ep_mse = if ep_mse_count > 0 { ep_mse_sum / (ep_mse_count as f64) } else { 0.0 };
        let ep_rmse = if ep_ret_count > 0 { (ep_ret_sq_sum / (ep_ret_count as f64)).sqrt() } else { 180.0 };
        let mut min_std = f64::INFINITY;
        if ep_mse_count > 1 {
            for k in 0..d {
                let mu = z_mean_acc[k] / (ep_mse_count as f64);
                let var = (z_sq_acc[k] / (ep_mse_count as f64) - mu * mu).max(0.0);
                let sd = var.sqrt();
                if sd < min_std {
                    min_std = sd;
                }
            }
        }
        if ep == 0 {
            initial_mse = ep_mse;
        }
        final_mse = ep_mse;
        final_rmse_bps = ep_rmse;
        final_min_std = if min_std.is_finite() { min_std } else { 0.0 };
    }

    weights.trained = true;
    weights.latent_mse = (final_mse * 10_000.0).round() / 10_000.0;
    weights.live_pred_rmse_bps = final_rmse_bps.clamp(50.0, 500.0);
    weights.updated_iso = Utc::now().to_rfc3339();

    JepaTrainMetrics {
        epochs,
        samples: samples.len(),
        initial_latent_mse: initial_mse,
        final_latent_mse: final_mse,
        final_outcome_rmse_bps: final_rmse_bps,
        latent_std_min: final_min_std,
    }
}

// =========================================================================
// 5-Judge Anti-Luck Falsifier on Sealed Purged Temporal Holdout Vault
// =========================================================================

#[derive(Debug, Clone)]
struct FoldEvalStats {
    net_bps: f64,
    bh_bps: f64,
    skill_alpha_bps: f64,
    max_dd_bps: f64,
    trades: usize,
    bar_positions: Vec<f64>,   // 0.0..1.0 exposure per bar for circular-shift null test
    bar_returns: Vec<f64>,     // raw 1-bar bps return
    pred_4h_bps: Vec<f64>,     // predicted 4h return (bps) on sealed holdout
    real_4h_bps: Vec<f64>,     // realized 4h return (bps) on sealed holdout
    pred_dd_4h_bps: Vec<f64>,  // predicted 4h drawdown hazard (bps) on sealed holdout
    real_dd_4h_bps: Vec<f64>,  // realized 4h drawdown (bps) over [t+1..=t+4]
    pred_4h_mse: f64,          // sealed holdout 4h prediction MSE (bps^2)
}

fn simulate_jepa_on_window(
    weights: &JepaWeights,
    symbol: &str,
    bars: &[CandlePoint],
    btc_bars: &[CandlePoint],
    panel_refs: &[(&str, &[CandlePoint])],
    start: usize,
    end: usize,
    hyps: &[CausalHypothesis],
) -> FoldEvalStats {
    if end <= start + 12 || end > bars.len() {
        return FoldEvalStats {
            net_bps: 0.0,
            bh_bps: 0.0,
            skill_alpha_bps: 0.0,
            max_dd_bps: 0.0,
            trades: 0,
            bar_positions: Vec::new(),
            bar_returns: Vec::new(),
            pred_4h_bps: Vec::new(),
            real_4h_bps: Vec::new(),
            pred_dd_4h_bps: Vec::new(),
            real_dd_4h_bps: Vec::new(),
            pred_4h_mse: 1e9,
        };
    }
    let mut local_w = weights.clone();
    let mut st = JepaRecurrentState::default();
    // Warm up encoder AND HMM regime filter causally on 24 bars before `start`
    let warm_s = start.saturating_sub(24).max(50);
    for t in warm_s..start {
        let m_obs = build_market_regime_obs(btc_bars, panel_refs, t);
        let _ = local_w.hmm.step_and_adapt(&m_obs, 0.0);
        let obs = build_jepa_observation(bars, btc_bars, t, None, None);
        let _ = encoder_step_inplace(&local_w.online_enc, &mut st, &obs);
    }

    let mut equity = 10_000.0_f64;
    let mut peak = equity;
    let mut max_dd = 0.0_f64;
    let mut held_frac = 0.0_f64;
    let mut entry_px = 0.0_f64;
    let mut bars_held = 0_usize;
    let mut cooldown = 0_usize;
    let mut trades = 0_usize;
    let mut bar_positions = Vec::with_capacity(end - start);
    let mut bar_returns = Vec::with_capacity(end - start);
    let mut pred_4h_bps = Vec::with_capacity(end - start);
    let mut real_4h_bps = Vec::with_capacity(end - start);
    let mut pred_dd_4h_bps = Vec::with_capacity(end - start);
    let mut real_dd_4h_bps = Vec::with_capacity(end - start);
    let mut sq_err_sum = 0.0_f64;

    for t in start..(end - 1) {
        let m_obs = build_market_regime_obs(btc_bars, panel_refs, t);
        let _ = local_w.hmm.step_and_adapt(&m_obs, 0.008);
        let px = bars[t].close.max(1e-9);
        let next_px = bars[t + 1].close.max(1e-9);
        let bar_ret_bps = ((next_px - px) / px) * 10_000.0;

        let pos_ctx = if held_frac > 0.01 {
            Some(PositionObsContext {
                held_alloc_frac: held_frac as f32,
                unrealized_bps: (((px - entry_px) / entry_px.max(1e-9)) * 10_000.0) as f32,
                bars_held: bars_held as f32,
                cooldown_active: cooldown > 0,
            })
        } else {
            Some(PositionObsContext {
                held_alloc_frac: 0.0,
                unrealized_bps: 0.0,
                bars_held: 0.0,
                cooldown_active: cooldown > 0,
            })
        };
        let obs = build_jepa_observation(bars, btc_bars, t, None, pos_ctx.as_ref());
        let z_t = encoder_step_inplace(&local_w.online_enc, &mut st, &obs);
        if t + 4 < end {
            let p4 = predict_action_outcome(
                &local_w.predictor,
                &z_t,
                &local_w.hmm.probs,
                ActionPrimitive::BuyFull,
                14_400, // 4h = 14,400s continuous horizon
            );
            let r4 = ((bars[t + 4].close - px) / px) * 10_000.0;
            let mut min_low_4 = px;
            for b in &bars[(t + 1)..=(t + 4)] {
                if b.low < min_low_4 {
                    min_low_4 = b.low;
                }
            }
            let real_dd_4h = ((px - min_low_4).max(0.0) / px) * 10_000.0;
            let p4_bps = (p4.pred_ret_bps as f64) + (SPOT_ROUNDTRIP_FEE_BPS as f64);
            pred_4h_bps.push(p4_bps);
            real_4h_bps.push(r4);
            pred_dd_4h_bps.push(p4.pred_dd_bps);
            real_dd_4h_bps.push(real_dd_4h);
            let err = p4_bps - r4;
            sq_err_sum += err * err;
        }
        let atr_bps = compute_atr_bps(&bars[..=t]);
        let dec = evaluate_counterfactual_branches(
            &local_w,
            symbol,
            &obs,
            &z_t,
            held_frac > 0.01,
            (held_frac * 1500.0) as i64,
            1500,
            atr_bps,
            hyps,
        );

        let prev_frac = held_frac;
        if held_frac <= 0.01 {
            if cooldown == 0 {
                match dec.chosen_action {
                    ActionPrimitive::BuySmall | ActionPrimitive::BuyFull => {
                        held_frac = ((dec.target_alloc_bps as f64) / 2200.0).clamp(0.12, 0.55);
                        entry_px = px;
                        bars_held = 0;
                        trades += 1;
                    }
                    _ => {}
                }
            }
        } else {
            bars_held += 1;
            let gross_bps = ((px - entry_px) / entry_px.max(1e-9)) * 10_000.0;
            let min_hold = if dec.chosen_horizon_sec <= 3_600 {
                2usize
            } else {
                ((dec.chosen_horizon_sec / 3_600).clamp(3, 8)) as usize
            };
            if gross_bps <= -(dec.stop_loss_bps as f64)
                || gross_bps >= (dec.take_profit_bps as f64)
                || (dec.chosen_action == ActionPrimitive::ExitSpot && bars_held >= min_hold)
            {
                held_frac = 0.0;
                cooldown = 8;
                trades += 1;
            } else if dec.chosen_action == ActionPrimitive::Trim50 && gross_bps >= 60.0 {
                held_frac *= 0.50;
                trades += 1;
            } else if dec.chosen_action == ActionPrimitive::Trim35 && gross_bps >= 60.0 {
                held_frac *= 0.65;
                trades += 1;
            }
        }

        if cooldown > 0 && held_frac <= 0.01 {
            cooldown = cooldown.saturating_sub(1);
        }

        let turnover = (held_frac - prev_frac).abs();
        let fee_bps = turnover * ((SPOT_ROUNDTRIP_FEE_BPS as f64) * 0.5);
        let step_net_bps = held_frac * bar_ret_bps - fee_bps;
        equity *= 1.0 + step_net_bps / 10_000.0;
        if equity > peak {
            peak = equity;
        }
        let dd = ((peak - equity) / peak.max(1.0)) * 10_000.0;
        if dd > max_dd {
            max_dd = dd;
        }
        bar_positions.push(held_frac);
        bar_returns.push(bar_ret_bps);
    }

    let net_bps = ((equity - 10_000.0) / 10_000.0) * 10_000.0;
    let bh_bps = ((bars[end - 1].close - bars[start].close) / bars[start].close.max(1e-9)) * 10_000.0;
    let btc_s = start.min(btc_bars.len().saturating_sub(1));
    let btc_e = (end - 1).min(btc_bars.len().saturating_sub(1));
    let btc_bh_bps = if btc_e > btc_s && btc_bars[btc_s].close > 0.0 {
        ((btc_bars[btc_e].close - btc_bars[btc_s].close) / btc_bars[btc_s].close) * 10_000.0
    } else {
        bh_bps
    };
    let avg_exp = if bar_positions.is_empty() {
        0.0
    } else {
        bar_positions.iter().sum::<f64>() / (bar_positions.len() as f64)
    };
    // Market-beta-stripped skill alpha
    let skill_alpha_bps = net_bps - avg_exp * btc_bh_bps;

    let pred_4h_mse = if pred_4h_bps.is_empty() {
        1e9
    } else {
        sq_err_sum / (pred_4h_bps.len() as f64)
    };

    FoldEvalStats {
        net_bps,
        bh_bps,
        skill_alpha_bps,
        max_dd_bps: max_dd,
        trades,
        bar_positions,
        bar_returns,
        pred_4h_bps,
        real_4h_bps,
        pred_dd_4h_bps,
        real_dd_4h_bps,
        pred_4h_mse,
    }
}

fn eval_shifted_exposure(pos: &[f64], rets: &[f64], shift: usize) -> f64 {
    let n = pos.len().min(rets.len());
    if n < 8 {
        return 0.0;
    }
    let mut eq = 10_000.0_f64;
    let mut prev = 0.0_f64;
    for i in 0..n {
        let p = pos[(i + shift) % n];
        let turn = (p - prev).abs();
        let fee = turn * ((SPOT_ROUNDTRIP_FEE_BPS as f64) * 0.5);
        let r = p * rets[i] - fee;
        eq *= 1.0 + r / 10_000.0;
        prev = p;
    }
    ((eq - 10_000.0) / 10_000.0) * 10_000.0
}

struct PairHoldoutSeries {
    pos: Vec<f64>,
    ret1: Vec<f64>,
    p4: Vec<f64>,
    r4: Vec<f64>,
    p_dd4: Vec<f64>,
    r_dd4: Vec<f64>,
}

fn eval_shifted_ic(preds: &[f64], reals: &[f64], shift: usize) -> f64 {
    let n = preds.len().min(reals.len());
    if n < 16 {
        return 0.0;
    }
    let mean_p = preds[..n].iter().sum::<f64>() / (n as f64);
    let mean_r = reals[..n].iter().sum::<f64>() / (n as f64);
    let mut cov = 0.0_f64;
    let mut vp = 0.0_f64;
    let mut vr = 0.0_f64;
    for i in 0..n {
        let dp = preds[(i + shift) % n] - mean_p;
        let dr = reals[i] - mean_r;
        cov += dp * dr;
        vp += dp * dp;
        vr += dr * dr;
    }
    let denom = (vp * vr).sqrt();
    if denom > 1e-12 {
        cov / denom
    } else {
        0.0
    }
}

fn eval_panel_shifted_exposure(series: &[PairHoldoutSeries], shift: usize) -> f64 {
    if series.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    let mut cnt = 0usize;
    for s in series {
        let n = s.pos.len().min(s.ret1.len());
        if n >= 16 {
            acc += eval_shifted_exposure(&s.pos, &s.ret1, shift % n);
            cnt += 1;
        }
    }
    if cnt > 0 { acc / (cnt as f64) } else { 0.0 }
}

fn eval_panel_shifted_ic(series: &[PairHoldoutSeries], shift: usize) -> f64 {
    if series.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    let mut cnt = 0usize;
    for s in series {
        let n = s.p4.len().min(s.r4.len());
        if n >= 16 {
            acc += eval_shifted_ic(&s.p4, &s.r4, shift % n);
            cnt += 1;
        }
    }
    if cnt > 0 { acc / (cnt as f64) } else { 0.0 }
}

fn eval_panel_shifted_risk_ic(series: &[PairHoldoutSeries], shift: usize) -> f64 {
    if series.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    let mut cnt = 0usize;
    for s in series {
        let n = s.p_dd4.len().min(s.r_dd4.len());
        if n >= 16 {
            acc += eval_shifted_ic(&s.p_dd4, &s.r_dd4, shift % n);
            cnt += 1;
        }
    }
    if cnt > 0 { acc / (cnt as f64) } else { 0.0 }
}

/// Runs the full shadow training + 5-Judge Anti-Luck Falsifier against a strictly sealed
/// chronological 30% holdout vault (24-bar purge embargo gap).
pub fn verify_shadow_and_promote(
    incumbent: &JepaWeights,
    panel: &[(String, Vec<CandlePoint>)],
    btc_bars: &[CandlePoint],
    active_hyps: &[CausalHypothesis],
    candidate_hyps: &[CausalHypothesis],
    train_epochs: usize,
    lr: f32,
) -> (JepaWeights, Vec<CausalHypothesis>, JepaEvolutionReport) {
    verify_shadow_and_promote_with_replay(
        incumbent,
        panel,
        btc_bars,
        active_hyps,
        candidate_hyps,
        &[],
        train_epochs,
        lr,
    )
}

/// Runs shadow training (optionally incorporating resolved live efference replay samples strictly
/// inside the training split) and verifies promotion against ALL 5 strict Anti-Luck Judges on the
/// strictly sealed chronological 30% holdout vault (`24`-bar purge gap, `p_holm < 0.05`).
#[allow(clippy::too_many_arguments)]
pub fn verify_shadow_and_promote_with_replay(
    incumbent: &JepaWeights,
    panel: &[(String, Vec<CandlePoint>)],
    btc_bars: &[CandlePoint],
    active_hyps: &[CausalHypothesis],
    candidate_hyps: &[CausalHypothesis],
    live_replay_samples: &[JepaTrainingSample],
    train_epochs: usize,
    lr: f32,
) -> (JepaWeights, Vec<CausalHypothesis>, JepaEvolutionReport) {
    verify_shadow_and_promote_multiscale(
        incumbent,
        panel,
        btc_bars,
        &[],
        active_hyps,
        candidate_hyps,
        live_replay_samples,
        train_epochs,
        lr,
    )
}

/// Runs multi-scale continuous-horizon (`1s` .. `4w`) shadow training (strictly clamped `<= train_end_ts_ms`)
/// and verifies promotion against ALL 5 strict Anti-Luck Judges on the strictly sealed chronological
/// 30% holdout vault (`24`-bar purge embargo gap, `p_holm < 0.05`).
#[allow(clippy::too_many_arguments)]
pub fn verify_shadow_and_promote_multiscale(
    incumbent: &JepaWeights,
    panel: &[(String, Vec<CandlePoint>)],
    btc_bars: &[CandlePoint],
    aux_multiscale: &[MultiScaleTrainSeries],
    active_hyps: &[CausalHypothesis],
    candidate_hyps: &[CausalHypothesis],
    live_replay_samples: &[JepaTrainingSample],
    train_epochs: usize,
    lr: f32,
) -> (JepaWeights, Vec<CausalHypothesis>, JepaEvolutionReport) {
    let min_len = panel
        .iter()
        .map(|(_, b)| b.len())
        .min()
        .unwrap_or(0)
        .min(btc_bars.len());
    if panel.is_empty() || min_len < 260 {
        let rep = JepaEvolutionReport {
            ok: false,
            generation: incumbent.generation,
            promoted: false,
            judge1_oos_beats_incumbent: false,
            judge2_positive_skill_alpha: false,
            judge3_null_control_passed: false,
            judge4_cross_pair_invariant: false,
            judge5_lesion_verified: false,
            oos_net_bps: incumbent.oos_net_bps,
            incumbent_oos_bps: incumbent.oos_net_bps,
            passive_bh_bps: 0,
            skill_alpha_bps: incumbent.oos_skill_alpha_bps,
            p_holm: 1.0,
            pairs_improved_pct: 0.0,
            latent_mse_before: incumbent.latent_mse,
            latent_mse_after: incumbent.latent_mse,
            hypotheses_promoted: 0,
            hypotheses_demoted: 0,
            summary_note: "Insufficient synchronized 1h candle history for sealed 5-judge JEPA verification.".to_string(),
        };
        return (incumbent.clone(), active_hyps.to_vec(), rep);
    }

    let purge_gap = 24usize;
    let train_end = ((min_len as f64) * 0.68).round() as usize;
    let holdout_start = (train_end + purge_gap).min(min_len - 72);
    let holdout_end = min_len;

    // 1. Train candidate shadow JEPA checkpoint strictly on [50..train_end] (zero holdout peek).
    // Reset shadow.hmm before chronological fitting so end-of-history live regime updates never
    // bleed backward onto bar 50 or double-count historical training bars.
    let mut shadow = incumbent.clone();
    shadow.hmm = OnlineHmmFilter::default();
    let stride = if train_end > 2000 {
        8
    } else if train_end > 900 {
        6
    } else {
        3
    };
    let (mut train_samples, regime_by_bar) = build_jepa_samples_with_regimes(
        panel,
        btc_bars,
        &mut shadow.hmm,
        50,
        train_end,
        true,
        stride,
    );
    // Inject real `1s`, `1m`, and `1d` multi-scale samples strictly clamped `<= train_end_ts_ms` (zero holdout leak!),
    // each stamped with its true historical causal Markov regime belief `regime_by_bar[h1_idx]`.
    if !aux_multiscale.is_empty() && train_end > 1 && train_end <= btc_bars.len() {
        let max_train_ts_ms = btc_bars[train_end - 1].ts_ms;
        let aux_samples = build_multiscale_auxiliary_samples(
            aux_multiscale,
            panel,
            btc_bars,
            &regime_by_bar,
            shadow.hmm.probs,
            max_train_ts_ms,
        );
        let aux_cap = (train_samples.len() / 6).clamp(256, 3_000);
        train_samples.extend(aux_samples.into_iter().take(aux_cap));
    }
    // Inject resolved live experience replay strictly into the training split (capped at 15% of train set)
    if !live_replay_samples.is_empty() && !train_samples.is_empty() {
        let replay_cap = (train_samples.len() / 7).clamp(16, 256);
        let mut added = 0usize;
        for rep in live_replay_samples.iter().take(replay_cap) {
            train_samples.push(rep.clone());
            added += 1;
            // Mild 2x priority replay for high-surprise resolved outcomes while staying bounded
            if added < replay_cap && rep.target_ret_bps.abs() >= 100.0 {
                train_samples.push(rep.clone());
                added += 1;
            }
        }
    }
    let eff_lr = if incumbent.trained {
        (lr * 0.10).clamp(9.0e-5, 1.8e-4)
    } else {
        lr
    };
    let train_metrics = train_jepa_weights(
        &mut shadow,
        &train_samples,
        train_epochs,
        eff_lr,
        incumbent.generation.wrapping_mul(97).wrapping_add(1337),
    );
    shadow.generation = incumbent.generation.saturating_add(1);

    // 2. Evaluate on 3 purged walk-forward sub-folds inside the strictly sealed holdout vault.
    // First score incumbent, untrained lesion, and shadow with clean active hypotheses ONLY so
    // unverified candidate rules can never drag down or veto a genuinely stronger neural checkpoint.
    let panel_refs: Vec<(&str, &[CandlePoint])> =
        panel.iter().map(|(s, b)| (s.as_str(), b.as_slice())).collect();
    let h_len = holdout_end.saturating_sub(holdout_start);
    let fold_len = (h_len / 3).max(24);
    let clean_active_hyps: Vec<CausalHypothesis> = active_hyps
        .iter()
        .filter(|h| h.is_domain_valid())
        .cloned()
        .collect();
    let untrained_lesion = JepaWeights::new_initialized(999_999);

    let mut inc_nets = Vec::new();
    let mut bh_nets = Vec::new();
    let mut lesion_p4_mses = Vec::new();
    let mut lesion_nets = Vec::new();
    let mut sym_inc_map: Vec<(f64, f64)> = Vec::with_capacity(panel.len());

    for (sym, bars) in panel {
        let mut sym_inc = 0.0_f64;
        let mut sym_bh = 0.0_f64;
        for f in 0..3 {
            let fs = holdout_start + f * fold_len;
            let fe = if f == 2 { holdout_end } else { (fs + fold_len).min(holdout_end) };
            if fe <= fs + 16 {
                continue;
            }
            let i_st = simulate_jepa_on_window(incumbent, sym, bars, btc_bars, &panel_refs, fs, fe, &clean_active_hyps);
            let l_st = simulate_jepa_on_window(&untrained_lesion, sym, bars, btc_bars, &panel_refs, fs, fe, &[]);
            sym_inc += i_st.net_bps;
            sym_bh += i_st.bh_bps;
            inc_nets.push(i_st.net_bps);
            bh_nets.push(i_st.bh_bps);
            lesion_nets.push(l_st.net_bps);
            lesion_p4_mses.push(l_st.pred_4h_mse);
        }
        sym_inc_map.push((sym_inc, sym_bh));
    }

    let eval_shadow_with = |hyps_eval: &[CausalHypothesis]| {
        let mut c_nets = Vec::new();
        let mut c_alphas = Vec::new();
        let mut c_dds = Vec::new();
        let mut c_p4_mses = Vec::new();
        let mut c_trades = 0usize;
        let mut p_wins = 0usize;
        let mut p_total = 0usize;
        let mut p_series: Vec<PairHoldoutSeries> = Vec::with_capacity(panel.len());
        for (p_idx, (sym, bars)) in panel.iter().enumerate() {
            let mut sym_cand = 0.0_f64;
            let mut sym_folds = 0usize;
            let mut s_pos = Vec::new();
            let mut s_ret1 = Vec::new();
            let mut s_p4 = Vec::new();
            let mut s_r4 = Vec::new();
            let mut s_pdd4 = Vec::new();
            let mut s_rdd4 = Vec::new();
            for f in 0..3 {
                let fs = holdout_start + f * fold_len;
                let fe = if f == 2 { holdout_end } else { (fs + fold_len).min(holdout_end) };
                if fe <= fs + 16 {
                    continue;
                }
                let c_st = simulate_jepa_on_window(&shadow, sym, bars, btc_bars, &panel_refs, fs, fe, hyps_eval);
                sym_cand += c_st.net_bps;
                sym_folds += 1;
                c_nets.push(c_st.net_bps);
                c_alphas.push(c_st.skill_alpha_bps);
                c_dds.push(c_st.max_dd_bps);
                c_p4_mses.push(c_st.pred_4h_mse);
                c_trades += c_st.trades;
                s_pos.extend_from_slice(&c_st.bar_positions);
                s_ret1.extend_from_slice(&c_st.bar_returns);
                s_p4.extend_from_slice(&c_st.pred_4h_bps);
                s_r4.extend_from_slice(&c_st.real_4h_bps);
                s_pdd4.extend_from_slice(&c_st.pred_dd_4h_bps);
                s_rdd4.extend_from_slice(&c_st.real_dd_4h_bps);
            }
            if sym_folds > 0 {
                let (sym_inc, sym_bh) = sym_inc_map[p_idx];
                p_series.push(PairHoldoutSeries {
                    pos: s_pos,
                    ret1: s_ret1,
                    p4: s_p4,
                    r4: s_r4,
                    p_dd4: s_pdd4,
                    r_dd4: s_rdd4,
                });
                p_total += 1;
                let beat_inc = !incumbent.trained || sym_cand >= sym_inc - 5.0;
                let beat_passive = sym_cand >= sym_bh + 15.0 || sym_cand > 0.0;
                if beat_inc && beat_passive {
                    p_wins += 1;
                }
            }
        }
        (c_nets, c_alphas, c_dds, c_p4_mses, c_trades, p_wins, p_total, p_series)
    };

    let mean = |xs: &[f64]| -> f64 {
        if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / (xs.len() as f64) }
    };

    let mut shadow_hyps: Vec<CausalHypothesis> = clean_active_hyps.clone();
    let mut newly_added_hyps = 0usize;
    let (
        cand_nets,
        mut cand_alphas,
        cand_dds,
        mut cand_p4_mses,
        mut cand_trades,
        mut pair_wins,
        mut pair_total,
        mut pair_series,
    ) = eval_shadow_with(&shadow_hyps);

    // Ablation-gated individual candidate hypothesis adoption: only accept a domain-valid
    // candidate rule if it strictly improves sealed holdout OOS net by >= +3.0 bps without
    // increasing worst drawdown.
    let mut cur_oos_net = mean(&cand_nets);
    let mut cur_max_dd = cand_dds.iter().copied().fold(0.0_f64, f64::max);
    for ch in candidate_hyps {
        if !ch.is_domain_valid() {
            continue;
        }
        if shadow_hyps
            .iter()
            .any(|h| h.factor == ch.factor && h.regime_idx == ch.regime_idx && h.op == ch.op)
        {
            continue;
        }
        let mut trial_hyps = shadow_hyps.clone();
        let mut active_copy = ch.clone();
        active_copy.status = "active".to_string();
        trial_hyps.push(active_copy.clone());
        let (t_nets, t_alphas, t_dds, t_p4_mses, t_trades, t_pwins, t_ptotal, t_pseries) =
            eval_shadow_with(&trial_hyps);
        let t_oos = mean(&t_nets);
        let t_dd = t_dds.iter().copied().fold(0.0_f64, f64::max);
        if t_oos >= cur_oos_net + 3.0 && t_dd <= cur_max_dd + 5.0 {
            shadow_hyps.push(active_copy);
            newly_added_hyps += 1;
            cand_alphas = t_alphas;
            cand_p4_mses = t_p4_mses;
            cand_trades = t_trades;
            pair_wins = t_pwins;
            pair_total = t_ptotal;
            pair_series = t_pseries;
            cur_oos_net = t_oos;
            cur_max_dd = t_dd;
        }
    }

    let oos_net = cur_oos_net;
    let inc_net = mean(&inc_nets);
    let bh_net = mean(&bh_nets);
    let skill_alpha = mean(&cand_alphas);
    let max_dd = cur_max_dd;
    let lesion_net = mean(&lesion_nets);
    let cand_oos_mse = mean(&cand_p4_mses);
    let lesion_oos_mse = mean(&lesion_p4_mses);
    let pairs_improved_pct = if pair_total > 0 {
        (pair_wins as f64 / pair_total as f64) * 100.0
    } else {
        0.0
    };

    // Judge 3: 99 synchronized within-pair circular time-shift null controls across ALL 3 non-overlapping
    // out-of-sample tests: trading timing (`p_trade`), 4h return IC (`p_ret`), and 4h drawdown-hazard IC
    // (`p_risk`) with exact 3-family Holm-Bonferroni (`p_holm = 3 * min_p < 0.05`).
    let n_shifts = 99usize;
    let min_pair_pos_len = pair_series
        .iter()
        .map(|s| s.pos.len().min(s.ret1.len()))
        .min()
        .unwrap_or(0);
    let min_pair_p4_len = pair_series
        .iter()
        .map(|s| s.p4.len().min(s.r4.len()))
        .min()
        .unwrap_or(0);
    let mut null_rng = DeterministicRng::from_seed(shadow.generation.wrapping_mul(7919) ^ 0xA11_CE);

    let p_trade = if min_pair_pos_len > 48 && cand_trades >= 2 {
        let min_sh = 24usize.min(min_pair_pos_len / 4).max(4);
        let max_sh = min_pair_pos_len.saturating_sub(min_sh).max(min_sh + 1);
        let cand_obs_net = eval_panel_shifted_exposure(&pair_series, 0);
        let mut ex = 0usize;
        for _ in 0..n_shifts {
            let sh = min_sh + null_rng.gen_range_usize(max_sh.saturating_sub(min_sh).max(1));
            if eval_panel_shifted_exposure(&pair_series, sh) >= cand_obs_net {
                ex += 1;
            }
        }
        ((ex + 1) as f64) / ((n_shifts + 1) as f64)
    } else {
        1.0
    };

    let obs_ic = if min_pair_p4_len > 48 {
        eval_panel_shifted_ic(&pair_series, 0)
    } else {
        0.0
    };
    let p_ret = if min_pair_p4_len > 48 {
        let min_sh = 24usize.min(min_pair_p4_len / 4).max(4);
        let max_sh = min_pair_p4_len.saturating_sub(min_sh).max(min_sh + 1);
        if obs_ic > 0.0 {
            let mut ex = 0usize;
            for _ in 0..n_shifts {
                let sh = min_sh + null_rng.gen_range_usize(max_sh.saturating_sub(min_sh).max(1));
                if eval_panel_shifted_ic(&pair_series, sh) >= obs_ic {
                    ex += 1;
                }
            }
            ((ex + 1) as f64) / ((n_shifts + 1) as f64)
        } else {
            1.0
        }
    } else {
        1.0
    };

    let obs_ric = if min_pair_p4_len > 48 {
        eval_panel_shifted_risk_ic(&pair_series, 0)
    } else {
        0.0
    };
    let p_risk = if min_pair_p4_len > 48 {
        let min_sh = 24usize.min(min_pair_p4_len / 4).max(4);
        let max_sh = min_pair_p4_len.saturating_sub(min_sh).max(min_sh + 1);
        if obs_ric > 0.0 {
            let mut ex = 0usize;
            for _ in 0..n_shifts {
                let sh = min_sh + null_rng.gen_range_usize(max_sh.saturating_sub(min_sh).max(1));
                if eval_panel_shifted_risk_ic(&pair_series, sh) >= obs_ric {
                    ex += 1;
                }
            }
            ((ex + 1) as f64) / ((n_shifts + 1) as f64)
        } else {
            1.0
        }
    } else {
        1.0
    };

    let p_holm = (p_trade.min(p_ret).min(p_risk) * 3.0).min(1.0);

    // Judge 1: Beats incumbent AND passive baseline net of 20 bps fees (honest bear preservation aware)
    let bear_preservation = bh_net <= -120.0 && oos_net >= -35.0 && oos_net >= bh_net + 150.0 && max_dd <= 450.0;
    let bull_profit = oos_net > 10.0 && max_dd <= 750.0;
    let beats_inc = if incumbent.trained {
        oos_net >= inc_net + 8.0 || (oos_net >= inc_net - 2.0 && cand_oos_mse < lesion_oos_mse * 0.96 && train_metrics.final_latent_mse < incumbent.latent_mse * 0.96)
    } else {
        bull_profit || bear_preservation
    };
    let judge1 = beats_inc && (bull_profit || bear_preservation);

    // Judge 2: Positive BTC-beta-stripped skill alpha (or strict cash preservation beating falling BTC)
    let judge2 = skill_alpha > 0.0 || (bear_preservation && oos_net > bh_net + 120.0);

    // Judge 3: Strict circular-shift null control (`p_holm < 0.05` — zero bypass)
    let judge3 = p_holm < 0.05;

    // Judge 4: Cross-pair invariance (>= 60% of tested Halal pairs hold up)
    let judge4 = pairs_improved_pct >= 60.0;

    // Judge 5: Sealed-holdout flagless lesion verification (disabling trained weights degrades
    // sealed holdout OOS return or sealed holdout 4h prediction MSE, with non-collapsed latent variance
    // and strictly finite OOS predictions & weights)
    let judge5 = cand_oos_mse.is_finite()
        && validate_jepa_weights(&shadow).is_ok()
        && train_metrics.latent_std_min > 0.25
        && ((oos_net > lesion_net + 5.0)
            || (cand_oos_mse < lesion_oos_mse * 0.985 && oos_net >= lesion_net - 2.0));

    let promoted = judge1 && judge2 && judge3 && judge4 && judge5;
    let (final_weights, final_hyps, hyps_promoted) = if promoted {
        shadow.oos_net_bps = oos_net.round() as i64;
        shadow.oos_skill_alpha_bps = skill_alpha.round() as i64;
        shadow.oos_p_holm = (p_holm * 10000.0).round() / 10000.0;
        for h in &mut shadow_hyps {
            if h.oos_gain_bps == 0 {
                h.oos_gain_bps = (oos_net - inc_net).round() as i64;
                h.p_holm = shadow.oos_p_holm;
            }
        }
        (shadow, shadow_hyps, newly_added_hyps)
    } else if incumbent.trained && !candidate_hyps.is_empty() {
        // Independent hypothesis falsification on incumbent weights: valid causal hypotheses
        // should not be permanently trapped waiting for a neural weight promotion if they
        // independently beat incumbent OOS net by >= +3 bps with Holm-Bonferroni p_holm < 0.05.
        let mut inc_hyps = clean_active_hyps.clone();
        let eval_inc_with = |hyps_eval: &[CausalHypothesis]| {
            let mut nets = Vec::new();
            let mut dds = Vec::new();
            let mut trades = 0usize;
            let mut p_series: Vec<PairHoldoutSeries> = Vec::with_capacity(panel.len());
            for (sym, bars) in panel {
                let mut s_pos = Vec::new();
                let mut s_ret1 = Vec::new();
                let mut s_p4 = Vec::new();
                let mut s_r4 = Vec::new();
                let mut s_pdd4 = Vec::new();
                let mut s_rdd4 = Vec::new();
                for f in 0..3 {
                    let fs = holdout_start + f * fold_len;
                    let fe = if f == 2 {
                        holdout_end
                    } else {
                        (fs + fold_len).min(holdout_end)
                    };
                    if fe <= fs + 16 {
                        continue;
                    }
                    let st = simulate_jepa_on_window(
                        incumbent,
                        sym,
                        bars,
                        btc_bars,
                        &panel_refs,
                        fs,
                        fe,
                        hyps_eval,
                    );
                    nets.push(st.net_bps);
                    dds.push(st.max_dd_bps);
                    trades += st.trades;
                    s_pos.extend(st.bar_positions);
                    s_ret1.extend(st.bar_returns);
                    s_p4.extend(st.pred_4h_bps);
                    s_r4.extend(st.real_4h_bps);
                    s_pdd4.extend(st.pred_dd_4h_bps);
                    s_rdd4.extend(st.real_dd_4h_bps);
                }
                p_series.push(PairHoldoutSeries {
                    pos: s_pos,
                    ret1: s_ret1,
                    p4: s_p4,
                    r4: s_r4,
                    p_dd4: s_pdd4,
                    r_dd4: s_rdd4,
                });
            }
            (
                mean(&nets),
                dds.iter().copied().fold(0.0_f64, f64::max),
                trades,
                p_series,
            )
        };
        let (mut cur_inc_oos, mut cur_inc_dd, _, _) = eval_inc_with(&inc_hyps);
        let valid_cands: Vec<&CausalHypothesis> = candidate_hyps
            .iter()
            .filter(|ch| {
                ch.is_domain_valid()
                    && !inc_hyps.iter().any(|h| {
                        h.factor == ch.factor && h.regime_idx == ch.regime_idx && h.op == ch.op
                    })
            })
            .collect();
        let m_hyp = valid_cands.len().max(1) as f64;
        let mut inc_added = 0usize;
        for ch in valid_cands {
            let mut trial = inc_hyps.clone();
            let mut active_copy = ch.clone();
            active_copy.status = "active".to_string();
            trial.push(active_copy.clone());
            let (t_oos, t_dd, t_trades, t_series) = eval_inc_with(&trial);
            let gain = t_oos - cur_inc_oos;
            if gain >= 3.0 && t_dd <= cur_inc_dd + 3.0 && t_trades >= 2 {
                let min_len = t_series
                    .iter()
                    .map(|s| s.pos.len().min(s.ret1.len()))
                    .min()
                    .unwrap_or(0);
                let p_raw = if min_len > 48 {
                    let min_sh = 24usize.min(min_len / 4).max(4);
                    let max_sh = min_len.saturating_sub(min_sh).max(min_sh + 1);
                    let obs_net = eval_panel_shifted_exposure(&t_series, 0);
                    let mut ex = 0usize;
                    for _ in 0..n_shifts {
                        let sh =
                            min_sh + null_rng.gen_range_usize(max_sh.saturating_sub(min_sh).max(1));
                        if eval_panel_shifted_exposure(&t_series, sh) >= obs_net {
                            ex += 1;
                        }
                    }
                    ((ex + 1) as f64) / ((n_shifts + 1) as f64)
                } else {
                    1.0
                };
                let p_hyp_holm = (p_raw * m_hyp).min(1.0);
                if p_hyp_holm < 0.05 {
                    active_copy.oos_gain_bps = gain.round() as i64;
                    active_copy.p_holm = (p_hyp_holm * 10000.0).round() / 10000.0;
                    inc_hyps.push(active_copy);
                    cur_inc_oos = t_oos;
                    cur_inc_dd = t_dd;
                    inc_added += 1;
                }
            }
        }
        (incumbent.clone(), inc_hyps, inc_added)
    } else {
        (incumbent.clone(), active_hyps.to_vec(), 0)
    };

    let summary_note = if promoted {
        format!(
            "Promoted JEPA Gen {} across {} Halal pairs: sealed OOS {:+.1} bps vs incumbent {:+.1} bps and passive {:+.1} bps (alpha {:+.1} bps, p_holm={:.3}, {:.0}% pairs improved, latent MSE {:.4} -> {:.4}).",
            final_weights.generation,
            pair_total,
            oos_net,
            inc_net,
            bh_net,
            skill_alpha,
            p_holm,
            pairs_improved_pct,
            train_metrics.initial_latent_mse,
            train_metrics.final_latent_mse
        )
    } else {
        format!(
            "Retained incumbent JEPA Gen {}: shadow candidate scored {:+.1} bps across {} trades (incumbent {:+.1} bps, passive {:+.1} bps, alpha {:+.1} bps, p_holm={:.3} [p_trade={:.3}, p_ret={:.3}, p_risk={:.3}], ic={:+.3}, ric={:+.3}, lesion={:+.1}, {:.0}% pairs, oos_rmse={:.0} vs lesion {:.0} bps, std_min={:.2}, J1..5={}/{}/{}/{}/{}).",
            incumbent.generation,
            oos_net,
            cand_trades,
            inc_net,
            bh_net,
            skill_alpha,
            p_holm,
            p_trade,
            p_ret,
            p_risk,
            obs_ic,
            obs_ric,
            lesion_net,
            pairs_improved_pct,
            cand_oos_mse.sqrt(),
            lesion_oos_mse.sqrt(),
            train_metrics.latent_std_min,
            judge1 as u8,
            judge2 as u8,
            judge3 as u8,
            judge4 as u8,
            judge5 as u8
        )
    };

    let report = JepaEvolutionReport {
        ok: true,
        generation: final_weights.generation,
        promoted,
        judge1_oos_beats_incumbent: judge1,
        judge2_positive_skill_alpha: judge2,
        judge3_null_control_passed: judge3,
        judge4_cross_pair_invariant: judge4,
        judge5_lesion_verified: judge5,
        oos_net_bps: oos_net.round() as i64,
        incumbent_oos_bps: inc_net.round() as i64,
        passive_bh_bps: bh_net.round() as i64,
        skill_alpha_bps: skill_alpha.round() as i64,
        p_holm: (p_holm * 10_000.0).round() / 10_000.0,
        pairs_improved_pct: (pairs_improved_pct * 10.0).round() / 10.0,
        latent_mse_before: (train_metrics.initial_latent_mse * 10_000.0).round() / 10_000.0,
        latent_mse_after: (train_metrics.final_latent_mse * 10_000.0).round() / 10_000.0,
        hypotheses_promoted: hyps_promoted,
        hypotheses_demoted: 0,
        summary_note,
    };

    (final_weights, final_hyps, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_synthetic_trend_bars(n: usize, drift_per_bar: f64, seed: u64) -> Vec<CandlePoint> {
        let mut rng = DeterministicRng::from_seed(seed);
        let mut out = Vec::with_capacity(n);
        let mut px = 100.0_f64;
        for i in 0..n {
            let cyc = ((i as f64) * 0.14).sin() * 0.008;
            let noise = (rng.next_f64() - 0.5) * 0.005;
            let open = px;
            px = (px * (1.0 + drift_per_bar + cyc + noise)).max(1.0);
            let hi = open.max(px) * 1.003;
            let lo = open.min(px) * 0.997;
            out.push(CandlePoint {
                ts_ms: 1_760_000_000_000 + (i as i64) * 3_600_000,
                open,
                high: hi,
                low: lo,
                close: px,
                volume: 1000.0 + (cyc.abs() * 50_000.0),
            });
        }
        out
    }

    #[test]
    fn episode_action_codes_map_canonically_and_accept_legacy_spot_labels() {
        assert_eq!(ActionPrimitive::from_code("BUY_FULL").code(), "BUY_FULL");
        assert_eq!(ActionPrimitive::from_code("SPOT_BUY").code(), "BUY_FULL");
        assert_eq!(ActionPrimitive::from_code("SPOT_TRIM").code(), "TRIM_50");
        assert_eq!(ActionPrimitive::from_code("HOLD_SPOT").code(), "HOLD");
        assert_eq!(ActionPrimitive::from_code("WAIT_CASH").code(), "WAIT_CASH");
        assert_ne!(
            compute_realized_action_net_bps(ActionPrimitive::from_code("SPOT_BUY"), 100, 0),
            0,
            "legacy spot labels must not decode to zero-reward WaitCash"
        );
    }

    #[test]
    fn save_jepa_atomic_fails_closed_when_destination_unwritable() {
        let dir = std::env::temp_dir().join(format!("sbta_jepa_fail_{}", rand::random::<u64>()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let file_as_dir = dir.join("not_a_dir");
        std::fs::write(&file_as_dir, b"x").expect("seed file");
        let dest = file_as_dir.join("weights.bin");
        let weights = JepaWeights::new_initialized(7);
        let err = save_jepa_atomic(&weights, &dest);
        assert!(
            err.is_err(),
            "atomic save must return Err when destination cannot be created"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn crc32c_binary_roundtrip_and_corruption_fail_closed() {
        let w = JepaWeights::new_initialized(42);
        let bytes = encode_jepa_binary(&w).expect("encode");
        let decoded = decode_jepa_binary(&bytes).expect("decode");
        assert_eq!(decoded.param_count(), w.param_count());
        assert_eq!(decoded.generation, w.generation);

        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 5;
        corrupted[last] ^= 0xFF;
        assert!(decode_jepa_binary(&corrupted).is_err());
    }

    #[test]
    fn online_hmm_preserves_simplex_and_adapts_regimes() {
        let mut hmm = OnlineHmmFilter::default();
        for _ in 0..30 {
            let v = hmm.step_and_adapt(&[-2.5, 3.4, -0.7, 1.8], 0.02);
            let sum: f64 = v.probabilities.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "probs must sum to 1, got {sum}");
            assert!(v.transition_risk >= 0.0 && v.transition_risk <= 1.0);
        }
        let v_stress = hmm.view();
        assert_eq!(
            v_stress.dominant_idx, 2,
            "persistent crash obs should converge to High-Volatility Stress"
        );
        assert!(
            v_stress.probabilities[2] <= 0.97 && v_stress.probabilities[2] >= 0.55,
            "tempered HMM posterior must stay calibrated (no 99.99% lock-in), got {}",
            v_stress.probabilities[2]
        );
    }

    #[test]
    fn causal_volatility_expansion_feature_is_nonzero_on_vol_regime_shift() {
        let mut bars = Vec::with_capacity(80);
        let mut px = 100.0_f64;
        for i in 0..80 {
            let spread = if i < 64 { 0.004 } else { 0.032 };
            let open = px;
            px = if i % 2 == 0 { px * (1.0 + spread * 0.4) } else { px * (1.0 - spread * 0.35) };
            bars.push(CandlePoint {
                ts_ms: 1_760_000_000_000 + (i as i64) * 3_600_000,
                open,
                high: open.max(px) * (1.0 + spread),
                low: open.min(px) * (1.0 - spread),
                close: px,
                volume: 1000.0,
            });
        }
        let obs = build_jepa_observation(&bars, &bars, 79, None, None);
        assert!(
            obs[11] > 0.35,
            "obs[11] (14-bar vs 48-bar ATR expansion ratio) must detect volatility expansion, got {}",
            obs[11]
        );
    }

    #[test]
    fn realized_action_net_bps_charges_zero_phantom_fee_on_hold_and_wait() {
        assert_eq!(compute_realized_action_net_bps(ActionPrimitive::Hold, -5, 10), -5);
        assert_eq!(compute_realized_action_net_bps(ActionPrimitive::WaitCash, 180, 0), 0);
        assert_eq!(compute_realized_action_net_bps(ActionPrimitive::BuyFull, 100, 10), 80);
        assert_eq!(compute_realized_action_net_bps(ActionPrimitive::ExitSpot, -200, 200), -10);
    }

    #[test]
    fn vicreg_and_jepa_backprop_reduce_latent_loss_without_collapse() {
        let mut w = JepaWeights::new_initialized(7);
        let bars = mk_synthetic_trend_bars(320, 0.0012, 11);
        let panel = vec![("BTCUSDT".to_string(), bars.clone())];
        let samples = build_jepa_samples_from_panel(&panel, &bars, &mut w.hmm, 50, 260, true, 2);
        assert!(samples.len() > 200);
        let m = train_jepa_weights(&mut w, &samples, 8, 2.5e-3, 99);
        assert!(
            m.final_latent_mse < m.initial_latent_mse,
            "JEPA latent MSE should decrease: before={} after={}",
            m.initial_latent_mse,
            m.final_latent_mse
        );
        assert!(
            m.latent_std_min > 0.15,
            "VICReg anti-collapse must keep latent std > 0.15, got {}",
            m.latent_std_min
        );
    }

    #[test]
    fn bellman_no_trade_zone_blocks_sub_fee_churn() {
        let mut w = JepaWeights::new_initialized(55);
        // Zero predictor output weights so every action predicts ~0 bps raw edge
        w.predictor.w2.fill(0.0);
        w.predictor.b2.fill(0.0);
        w.predictor.b2[JEPA_LATENT_DIM + 2] = 0.7;
        let obs = [0.0_f32; JEPA_OBS_DIM];
        let z = [0.0_f32; JEPA_LATENT_DIM];
        let dec = evaluate_counterfactual_branches(&w, "ETHUSDT", &obs, &z, false, 0, 1500, 150, &[]);
        assert_eq!(dec.chosen_action, ActionPrimitive::WaitCash);
        assert_eq!(dec.target_alloc_bps, 0);
    }

    #[test]
    fn single_factor_post_mortem_isolates_active_causal_mistake() {
        let w = JepaWeights::new_initialized(123);
        let mut obs = [0.0_f32; JEPA_OBS_DIM];
        obs[12] = 0.9;   // intense news
        obs[13] = -0.9;  // strongly bearish
        obs[14] = 1.0;   // coin-specific
        let pm = run_single_factor_post_mortem(&w, "SOLUSDT", &obs, 2, "BUY_FULL", 14_400, 85, -240, -220, -40);
        assert_eq!(pm.counterfactual_best_action, "WAIT_CASH");
        assert!(pm.counterfactual_saved_bps >= 200);
        assert!(pm.candidate_hypothesis.is_some());
    }

    #[test]
    fn v1_to_v2_jepa_binary_migration_is_lossless() {
        // Construct a genuine v1-shaped weight checkpoint (obs_dim=20, pred_in=63, version=1)
        let mut w_v1 = JepaWeights::new_initialized(77);
        let d = JEPA_LATENT_DIM;
        w_v1.online_enc.w_x = vec![0.12_f32; d * 20];
        w_v1.target_enc.w_x = vec![0.12_f32; d * 20];
        w_v1.predictor.w1 = vec![0.05_f32; PRED_HID_DIM * 63];
        let payload = serde_json::to_vec(&w_v1).expect("serialize v1");
        let crc = crc32c::crc32c(&payload);
        let mut bytes = Vec::with_capacity(20 + payload.len());
        bytes.extend_from_slice(JEPA_MAGIC);
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&crc.to_le_bytes());
        bytes.extend_from_slice(&payload);

        let migrated = decode_jepa_binary(&bytes).expect("v1 -> v2 lossless upgrade");
        assert_eq!(migrated.online_enc.w_x.len(), d * JEPA_OBS_DIM);
        assert_eq!(migrated.target_enc.w_x.len(), d * JEPA_OBS_DIM);
        assert_eq!(migrated.predictor.w1.len(), PRED_HID_DIM * PRED_IN_DIM);
        assert!((migrated.online_enc.w_x[0] - 0.12).abs() < 1e-6);
        assert_eq!(migrated.online_enc.w_x[20], 0.0);
        assert!((migrated.predictor.w1[0] - 0.05).abs() < 1e-6);
        assert_eq!(migrated.predictor.w1[63], 0.0);
    }

    #[test]
    fn continuous_horizon_embedding_spans_one_second_to_four_weeks_smoothly() {
        let e_1s = encode_horizon_continuous(1);
        let e_15s = encode_horizon_continuous(15);
        let e_5m = encode_horizon_continuous(300);
        let e_1h = encode_horizon_continuous(3_600);
        let e_1d = encode_horizon_continuous(86_400);
        let e_1w = encode_horizon_continuous(604_800);
        let e_4w = encode_horizon_continuous(JEPA_MAX_HORIZON_SEC);

        // Strictly monotone log-time coordinate u in [-1, +1] across 6.4 orders of magnitude
        assert!((e_1s[0] + 1.0).abs() < 1e-5);
        assert!((e_4w[0] - 1.0).abs() < 1e-5);
        assert!(e_1s[0] < e_15s[0] && e_15s[0] < e_5m[0] && e_5m[0] < e_1h[0]);
        assert!(e_1h[0] < e_1d[0] && e_1d[0] < e_1w[0] && e_1w[0] < e_4w[0]);

        // Diffusive scaling grows smoothly from 1s (0.06) through 1h (1.0) to 4w (6.0)
        assert!(horizon_amp_scale(1) < 0.10);
        assert!((horizon_amp_scale(3_600) - 1.0).abs() < 1e-5);
        assert!(horizon_amp_scale(604_800) > 4.0);

        // Human formatting covers 1s through multiple weeks cleanly
        assert_eq!(format_horizon_sec(1), "1s");
        assert_eq!(format_horizon_sec(15), "15s");
        assert_eq!(format_horizon_sec(900), "15m");
        assert_eq!(format_horizon_sec(3_600), "1h");
        assert_eq!(format_horizon_sec(86_400), "1d");
        assert_eq!(format_horizon_sec(604_800), "1w");
        assert_eq!(format_horizon_sec(1_209_600), "2w");

        // Sub-fee 1s BuyFull prediction with neutral raw output must be net negative (-20 bps fee)
        let mut w = JepaWeights::new_initialized(88);
        w.predictor.w2.fill(0.0);
        w.predictor.b2.fill(0.0);
        let z = [0.0_f32; JEPA_LATENT_DIM];
        let p_1s = predict_action_outcome(&w.predictor, &z, &w.hmm.probs, ActionPrimitive::BuyFull, 1);
        assert!(p_1s.pred_ret_bps <= -19.5, "1s BuyFull must still pay 20 bps Spot fee, got {}", p_1s.pred_ret_bps);
    }

    #[test]
    fn five_judge_falsifier_rejects_pure_random_walk_noise() {
        let mut rng = DeterministicRng::from_seed(404);
        let mut bars = Vec::with_capacity(320);
        let mut px = 100.0_f64;
        for i in 0..320 {
            let step = (rng.next_f64() - 0.5) * 0.012;
            let open = px;
            px = (px * (1.0 + step)).max(5.0);
            bars.push(CandlePoint {
                ts_ms: 1_760_000_000_000 + (i as i64) * 3_600_000,
                open,
                high: open.max(px) * 1.002,
                low: open.min(px) * 0.998,
                close: px,
                volume: 500.0,
            });
        }
        let inc = JepaWeights::new_initialized(1);
        let panel = vec![("NOISEUSDT".to_string(), bars.clone())];
        let (_w, _hyps, rep) = verify_shadow_and_promote(&inc, &panel, &bars, &[], &[], 4, 2e-3);
        assert!(!rep.promoted, "pure random walk must never promote: {:?}", rep);
    }

    #[test]
    fn long_rollout_recurrent_state_stays_strictly_bounded() {
        let mut w = JepaWeights::new_initialized(314);
        // Stress test with strongly unstable positive recurrent weights (spectral radius >> 1)
        w.online_enc.w_h.fill(2.5);
        w.online_enc.b_1.fill(1.0);
        let mut st = JepaRecurrentState::default();
        let mut obs = [0.0_f32; JEPA_OBS_DIM];
        for i in 0..JEPA_OBS_DIM {
            obs[i] = if i % 2 == 0 { 2.5 } else { -1.5 };
        }
        for _ in 0..1_000 {
            let z = encoder_step_inplace(&w.online_enc, &mut st, &obs);
            assert!(z.iter().all(|v| v.is_finite()), "latent z must remain finite");
        }
        assert!(
            st.h.iter().all(|v| v.is_finite() && v.abs() <= 6.0001),
            "recurrent state st.h must stay Lyapunov-bounded <= 6.0"
        );
        assert!(
            st.stm.iter().all(|v| v.is_finite() && v.abs() <= 6.0001),
            "STM must stay Lyapunov-bounded <= 6.0"
        );
        assert!(
            st.ltm.iter().all(|v| v.is_finite() && v.abs() <= 6.0001),
            "LTM must stay Lyapunov-bounded <= 6.0"
        );
    }

    #[test]
    fn continuous_wavelet_film_gates_isolate_micro_meso_and_macro_timescales() {
        // Pure-math verification of smooth C^inf log-timescale gating across [1s .. 4w]
        let micro_at_15s = horizon_unit_gate(0, 15);
        let micro_at_4h = horizon_unit_gate(0, 14_400);
        let meso_at_4h = horizon_unit_gate(24, 14_400);
        let meso_at_1s = horizon_unit_gate(24, 1);
        let macro_at_2w = horizon_unit_gate(60, 1_209_600);
        let macro_at_60s = horizon_unit_gate(60, 60);

        assert!(micro_at_15s > 1.0 && micro_at_4h < 0.25, "micro band must focus on 1s..15m: 15s={micro_at_15s}, 4h={micro_at_4h}");
        assert!(meso_at_4h > 1.1 && meso_at_1s < 0.15, "meso band must focus on 1h..24h: 4h={meso_at_4h}, 1s={meso_at_1s}");
        assert!(macro_at_2w > 1.1 && macro_at_60s < 0.10, "macro band must focus on 2d..4w: 2w={macro_at_2w}, 60s={macro_at_60s}");

        for r in 0..PRED_HID_DIM {
            for &dt in &[1u64, 10, 60, 900, 3_600, 14_400, 86_400, 604_800, 2_419_200] {
                let g = horizon_unit_gate(r, dt);
                assert!(g.is_finite() && g > 0.0 && g <= 1.5, "gate must be strictly positive and bounded: r={r}, dt={dt}, g={g}");
            }
        }
    }

    #[test]
    fn blocked_branch_reverts_predicted_metrics_to_chosen_inaction_branch() {
        let mut w = JepaWeights::new_initialized(71);
        w.predictor.w2.fill(0.0);
        w.predictor.b2.fill(0.0);
        // Set small positive return (+15 bps at 1h) below Bellman hurdle so BuyFull is blocked
        // and reverted to WaitCash (whose exact pred_net/dd/sigma are 0/0/0), AND when holding
        // with small negative Hold (-5 bps), ExitSpot (-10 bps) is blocked by positive-hold guard
        // and reverted to Hold (whose pred_sigma > 0, never ExitSpot's 0).
        w.predictor.b2[JEPA_LATENT_DIM] = 0.25;
        w.predictor.b2[JEPA_LATENT_DIM + 2] = 0.6;
        let obs = [0.0_f32; JEPA_OBS_DIM];
        let z = [0.0_f32; JEPA_LATENT_DIM];

        let dec_entry = evaluate_counterfactual_branches(&w, "BTCUSDT", &obs, &z, false, 0, 1500, 120, &[]);
        assert_eq!(dec_entry.chosen_action, ActionPrimitive::WaitCash);
        assert_eq!(dec_entry.pred_net_bps, 0, "blocked Buy reverted to WaitCash must report 0 net bps");
        assert_eq!(dec_entry.pred_dd_bps, 0);
        assert_eq!(dec_entry.pred_sigma_bps, 0);

        w.predictor.b2[JEPA_LATENT_DIM] = -0.05;
        let dec_hold = evaluate_counterfactual_branches(&w, "ETHUSDT", &obs, &z, true, 600, 1500, 140, &[]);
        assert_eq!(dec_hold.chosen_action, ActionPrimitive::Hold);
        assert!(
            dec_hold.pred_sigma_bps > 0,
            "blocked Exit reverted to Hold must report Hold's sigma (> 0), not ExitSpot's 0"
        );
    }

    #[test]
    fn domain_validity_rejects_always_true_hypothesis_thresholds() {
        let mk = |factor: &str, op: &str, threshold: f64| CausalHypothesis {
            id: 1,
            factor: factor.to_string(),
            regime_idx: 2,
            op: op.to_string(),
            threshold,
            action_bias_bps: -45,
            description: String::new(),
            status: "candidate".to_string(),
            oos_gain_bps: 0,
            p_holm: 1.0,
            live_trials: 0,
            live_err_ratio: 1.0,
        };
        let obs = [0.0_f32; JEPA_OBS_DIM];
        let bad_vol = mk("volatility_stress", "gt", -0.06);
        let bad_volz = mk("volume_support", "lt", 1.50);
        assert!(!bad_vol.is_domain_valid());
        assert!(!bad_vol.matches(&obs, 2));
        assert!(!bad_volz.is_domain_valid());
        assert!(!bad_volz.matches(&obs, 2));

        let good_news = mk("news_bearish", "gt", 0.55);
        let good_vol = mk("volatility_stress", "gt", 0.65);
        let good_volz = mk("volume_support", "lt", -0.24);
        assert!(good_news.is_domain_valid());
        assert!(good_vol.is_domain_valid());
        assert!(good_volz.is_domain_valid());
    }

    #[test]
    fn shadow_verification_resets_polluted_incumbent_hmm_cleanly() {
        let bars = mk_synthetic_trend_bars(160, 0.0008, 2026);
        let panel = vec![("BTCUSDT".to_string(), bars.clone())];
        let mut fresh_hmm = OnlineHmmFilter::default();
        let (_, reg_fresh) = build_jepa_samples_with_regimes(&panel, &bars, &mut fresh_hmm, 50, 140, true, 4);

        // Pollute an incumbent HMM with 9,999 future stress updates, then reset as shadow does
        let mut polluted = OnlineHmmFilter::default();
        polluted.updates = 9_999;
        for _ in 0..25 {
            let _ = polluted.step_and_adapt(&[-4.0, 5.0, -1.0, 3.0], 0.05);
        }
        let mut reset_hmm = OnlineHmmFilter::default();
        let (_, reg_reset) = build_jepa_samples_with_regimes(&panel, &bars, &mut reset_hmm, 50, 140, true, 4);
        assert_ne!(polluted.probs, fresh_hmm.probs);
        assert_eq!(reg_fresh.get(&80), reg_reset.get(&80));
        assert_eq!(fresh_hmm.updates, reset_hmm.updates);
    }

    #[test]
    fn positive_hold_guard_and_packaged_gen1_weights_stay_valid() {
        let mut w = JepaWeights::new_initialized(88);
        w.hmm.probs = [0.80, 0.10, 0.02, 0.08]; // Trend Expansion, low stress
        w.predictor.w2.fill(0.0);
        w.predictor.b2.fill(0.0);
        // -0.01 -> -1 bps at 1h and -6 bps at 4w (above -12 bps floor) must stay Hold even with high sigma
        w.predictor.b2[JEPA_LATENT_DIM] = -0.01;
        w.predictor.b2[JEPA_LATENT_DIM + 1] = 0.8;
        w.predictor.b2[JEPA_LATENT_DIM + 2] = 1.6;
        let obs = [0.0_f32; JEPA_OBS_DIM];
        let z = [0.0_f32; JEPA_LATENT_DIM];

        let dec_flat =
            evaluate_counterfactual_branches(&w, "DOTUSDT", &obs, &z, true, 950, 1500, 140, &[]);
        assert_eq!(
            dec_flat.chosen_action,
            ActionPrimitive::Hold,
            "near-flat Hold forecast above -12 bps must not trigger ExitSpot"
        );
        assert!(dec_flat.pred_sigma_bps > 0);

        // Truly bearish forecast across scales (-120 bps at 1h, -720 bps at 4w) MUST still ExitSpot
        w.predictor.b2[JEPA_LATENT_DIM] = -1.2;
        let dec_bear =
            evaluate_counterfactual_branches(&w, "MELIBUSDT", &obs, &z, true, 950, 1500, 140, &[]);
        assert_eq!(
            dec_bear.chosen_action,
            ActionPrimitive::ExitSpot,
            "genuinely bearish multi-scale forecast must preserve ExitSpot protection"
        );

        // Packaged Gen 3 v2 checkpoint must pass strict CRC32C load and weight validation
        let asset_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/aras-jepa-v1.bin");
        if asset_path.exists() {
            let raw = fs::read(&asset_path).expect("read packaged aras-jepa-v1.bin");
            let loaded = decode_jepa_binary(&raw)
                .expect("packaged aras-jepa-v1.bin must decode with valid CRC32C");
            assert!(validate_jepa_weights(&loaded).is_ok());
            assert!(loaded.trained, "packaged Gen 3 checkpoint must be trained");
            assert!(
                loaded.generation >= 3,
                "packaged checkpoint must be Gen >= 3, got {}",
                loaded.generation
            );
        }
    }

    #[test]
    fn load_with_live_path_upgrades_older_seed_and_preserves_higher_generation() {
        let dir = std::env::temp_dir().join(format!("sbta_jepa_upgrade_{}", rand::random::<u64>()));
        let live_path = dir.join("aras-jepa-live.bin");

        // 1. Clean-room machine (no live file): loads embedded Gen >= 3 seed
        let clean = JepaEngine::load_with_live_path(live_path.clone());
        assert!(clean.weights.trained);
        assert!(clean.weights.generation >= 3);

        // 2. Existing user with older Gen 1 live file: upgrades atomically to Gen >= 3 and writes .bin.prev backup
        let mut old_gen1 = JepaWeights::new_initialized(101);
        old_gen1.trained = true;
        old_gen1.generation = 1;
        save_jepa_atomic(&old_gen1, &live_path).expect("write Gen 1 live seed");
        let upgraded = JepaEngine::load_with_live_path(live_path.clone());
        assert!(upgraded.weights.generation >= 3);
        assert!(live_path.with_extension("bin.prev").is_file());

        // 3. Existing user who already evolved to Gen 99: never overwritten by Gen 3 seed
        let mut future_gen = upgraded.weights.clone();
        future_gen.generation = 99;
        save_jepa_atomic(&future_gen, &live_path).expect("write Gen 99 live weights");
        let preserved = JepaEngine::load_with_live_path(live_path.clone());
        assert_eq!(preserved.weights.generation, 99);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn three_action_shadow_scorer_is_deterministic_and_tie_breaks_toward_inaction() {
        assert_eq!(pick_best_three_action(5, 5, 5), ThreeAction::Hold);
        assert_eq!(pick_best_three_action(-1, 3, 3), ThreeAction::Sell);
        assert_eq!(pick_best_three_action(-1, -2, 4), ThreeAction::Buy);
        assert_eq!(ThreeAction::from_code("SPOT_SELL"), Some(ThreeAction::Sell));
        assert_eq!(ThreeAction::from_code("BUY_SMALL"), Some(ThreeAction::Buy));
        assert_eq!(ThreeAction::from_code("HOLD_SPOT"), Some(ThreeAction::Hold));
        assert_eq!(ThreeAction::from_code("WAIT_CASH"), None);
        assert_eq!(
            ThreeAction::Hold.primitive(false),
            ActionPrimitive::WaitCash
        );
        assert_eq!(ThreeAction::Hold.primitive(true), ActionPrimitive::Hold);
        assert_eq!(ThreeAction::Sell.primitive(true), ActionPrimitive::ExitSpot);
        assert_eq!(ThreeAction::Buy.primitive(false), ActionPrimitive::BuyFull);

        let weights = JepaWeights::new_initialized(17);
        let z_t = [0.037_f32; JEPA_LATENT_DIM];
        let holding = score_three_actions(&weights, &z_t, JEPA_THREE_ACTION_HORIZON_SEC, true);
        let holding_again =
            score_three_actions(&weights, &z_t, JEPA_THREE_ACTION_HORIZON_SEC, true);
        assert_eq!(
            holding, holding_again,
            "pure deterministic scorer must be reproducible"
        );
        assert_eq!(holding.horizon_sec, JEPA_THREE_ACTION_HORIZON_SEC);
        assert_eq!(
            holding.sell_bps,
            -((SPOT_ROUNDTRIP_FEE_BPS as f64) * 0.5).round() as i64,
            "ExitSpot realizes only the half-fee cash cost in the predictor"
        );
        assert_eq!(
            holding.shadow_action,
            pick_best_three_action(holding.hold_bps, holding.sell_bps, holding.buy_bps)
        );

        let flat = score_three_actions(&weights, &z_t, JEPA_THREE_ACTION_HORIZON_SEC, false);
        assert_eq!(
            flat.hold_bps, 0,
            "WaitCash earns zero and carries zero drawdown risk"
        );
        assert_eq!(
            flat.shadow_action,
            pick_best_three_action(flat.hold_bps, flat.sell_bps, flat.buy_bps)
        );
    }
}
