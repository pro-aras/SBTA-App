//! Strictly causal online market feature extractor shared by Aras Core live inference and the
//! offline training / backtest pipeline (`#![forbid(unsafe_code)]`).
//!
//! Every value emitted for bar `t` is a pure function of bars `0..=t` (each bar is complete at its
//! close, which is when decisions are taken). The extractor is a forward-only state machine: it
//! never sees a later bar before it emits the row for an earlier one, and the
//! `strict_causality_future_mutation_is_bit_identical` test proves it by mutating bars `t+1..end`
//! and checking the rows at `<= t` are bit-identical.
//!
//! Zero hardcoded price constants: every feature is a log-return, a ratio, a rolling z-score or a
//! cross-sectional rank, so the extractor is invariant to the absolute price level of any symbol.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// One complete OHLCV bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bar {
    pub open_time_ms: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

pub const F_RET_1H: usize = 0;
pub const F_RET_4H: usize = 1;
pub const F_RET_24H: usize = 2;
pub const F_RET_72H: usize = 3;
pub const F_PARK_VOL_24H: usize = 4;
pub const F_PARK_VOL_72H: usize = 5;
pub const F_GK_VOL_24H: usize = 6;
pub const F_GK_VOL_72H: usize = 7;
pub const F_AR_SPREAD: usize = 8;
pub const F_VOLUME_Z: usize = 9;
pub const F_UPDOWN_VOL: usize = 10;
pub const F_RS_BTC_24H: usize = 11;
pub const F_RS_ETH_24H: usize = 12;
pub const F_RS_BTC_72H: usize = 13;
pub const F_XS_RANK_24H: usize = 14;
pub const F_BREADTH_MA20: usize = 15;
pub const F_BREADTH_MA100: usize = 16;
pub const F_BTC_DRAWDOWN: usize = 17;
pub const F_BTC_VOL_OF_VOL: usize = 18;
pub const F_HOW_SIN: usize = 19;
pub const F_HOW_COS: usize = 20;
// Multi-horizon macro trend, slow-bleed drawdown, vol-regime & cross-sectional momentum (v3)
pub const F_RET_7D: usize = 21;
pub const F_RET_14D: usize = 22;
pub const F_RET_30D: usize = 23;
pub const F_TSMOM_7D: usize = 24;
pub const F_TSMOM_14D: usize = 25;
pub const F_TSMOM_30D: usize = 26;
pub const F_SYM_DD_30D: usize = 27;
pub const F_SYM_DD_DUR_30D: usize = 28;
pub const F_BTC_DD_DUR_30D: usize = 29;
pub const F_BREADTH_POS_7D: usize = 30;
pub const F_VOL_REGIME_RATIO: usize = 31;
pub const F_XS_RANK_7D: usize = 32;
pub const F_XS_RANK_30D: usize = 33;
pub const F_XS_EXCESS_7D: usize = 34;
pub const F_XS_EXCESS_30D: usize = 35;
pub const F_MANAGED_WEIGHT: usize = 36;
pub const F_BARS_HELD: usize = 37;
pub const F_UNREALIZED_PNL_SIGMA: usize = 38;

/// Total number of raw features per symbol row.
pub const N_RAW: usize = 39;
/// Features consumed by the Aras Core v3 model (`0..36`). Holding context (`36..39`) is
/// portfolio-dependent and excluded from the model input to avoid train/serve skew.
pub const N_MODEL: usize = 36;
/// Legacy v1/v2 model input width (`0..21`) retained for backward-compatible checkpoints.
pub const N_MODEL_V1: usize = 21;
/// Features `0..N_ZSCORED` plus `21..24` (`ret_7d`, `ret_14d`, `ret_30d`) are rolling z-scored;
/// macro TSMOM, drawdown depth/duration, breadth, vol-ratio, and XS ranks/excess are already
/// dimensionless & scale-free so they preserve absolute bear-vs-bull sign across multi-month regimes.
pub const N_ZSCORED: usize = 19;

pub const FEATURE_NAMES: [&str; N_RAW] = [
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "ret_72h",
    "parkinson_vol_24h",
    "parkinson_vol_72h",
    "garman_klass_vol_24h",
    "garman_klass_vol_72h",
    "abdi_ranaldo_spread",
    "volume_z",
    "up_down_volume_imbalance_24h",
    "rel_strength_btc_24h",
    "rel_strength_eth_24h",
    "rel_strength_btc_72h",
    "xs_rank_ret_24h",
    "breadth_above_ma20",
    "breadth_above_ma100",
    "btc_drawdown_from_peak",
    "btc_vol_of_vol",
    "hour_of_week_sin",
    "hour_of_week_cos",
    "ret_7d",
    "ret_14d",
    "ret_30d",
    "tsmom_7d",
    "tsmom_14d",
    "tsmom_30d",
    "sym_dd_30d",
    "sym_dd_dur_30d",
    "btc_dd_dur_30d",
    "breadth_pos_7d",
    "vol_regime_ratio",
    "xs_rank_ret_7d",
    "xs_rank_ret_30d",
    "xs_excess_7d",
    "xs_excess_30d",
    "managed_weight",
    "bars_held_log1p",
    "unrealized_pnl_sigma",
];

/// Window lengths (in bars). These are look-back lengths, not price constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureConfig {
    pub z_window: usize,
    pub z_min_samples: usize,
    pub peak_window: usize,
    pub vol_of_vol_window: usize,
    pub volume_z_window: usize,
    pub spread_window: usize,
    pub ma_short: usize,
    pub ma_long: usize,
    pub z_clip: f64,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            z_window: 720,
            z_min_samples: 48,
            peak_window: 720,
            vol_of_vol_window: 168,
            volume_z_window: 168,
            spread_window: 24,
            ma_short: 20,
            ma_long: 100,
            z_clip: 8.0,
        }
    }
}

/// Minimum number of bars a symbol needs before it emits a row (72h return needs 73 closes).
pub const MIN_HISTORY_BARS: usize = 73;

/// Portfolio holding context supplied by the caller for each symbol (zeros when flat).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HoldingContext {
    pub managed_weight: f64,
    pub bars_held: f64,
    pub unrealized_pnl_sigma: f64,
}

/// One emitted feature row: raw values, causal rolling z-scores, and smooth 30d Parkinson vol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolFeatureRow {
    pub open_time_ms: i64,
    pub raw: [f64; N_RAW],
    pub z: [f64; N_RAW],
    pub vol_30d: f64,
}

impl SymbolFeatureRow {
    /// Model input vector (36-dim z-scored & scale-free market features, holding context excluded).
    pub fn model_input(&self) -> [f64; N_MODEL] {
        let mut out = [0.0; N_MODEL];
        out.copy_from_slice(&self.z[..N_MODEL]);
        out
    }

    /// Legacy 21-dim model input prefix for backward-compatible v1/v2 checkpoints.
    pub fn model_input_v1(&self) -> [f64; N_MODEL_V1] {
        let mut out = [0.0; N_MODEL_V1];
        out.copy_from_slice(&self.z[..N_MODEL_V1]);
        out
    }

    /// Slice of `d_in` model features (`N_MODEL_V1 = 21` or `N_MODEL = 36`), zero-padded if larger.
    pub fn model_input_sized(&self, d_in: usize) -> Vec<f64> {
        let mut out = vec![0.0; d_in];
        let k = d_in.min(N_MODEL);
        out[..k].copy_from_slice(&self.z[..k]);
        out
    }

    /// Full vector (raw ++ z) used by the causality test for an exhaustive comparison.
    pub fn full_vector(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(2 * N_RAW + 2);
        v.push(self.open_time_ms as f64);
        v.push(self.vol_30d);
        v.extend_from_slice(&self.raw);
        v.extend_from_slice(&self.z);
        v
    }
}

/// Universe-level state at one timestamp.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MarketBreadthState {
    pub pct_above_ma20: f64,
    pub pct_above_ma100: f64,
    pub btc_drawdown: f64,
    pub btc_vol_of_vol: f64,
    /// BTC drawdown divided by BTC daily-scaled Parkinson vol (scale-free stress measure).
    pub btc_drawdown_sigma: f64,
    pub btc_ret_72h: f64,
    pub n_active: usize,
}

/// Sliding window mean/std using shifted sums (numerically stable for large-offset series).
#[derive(Debug, Clone)]
struct RollingStat {
    buf: VecDeque<f64>,
    cap: usize,
    shift: Option<f64>,
    sum: f64,
    sumsq: f64,
}

impl RollingStat {
    fn new(cap: usize) -> Self {
        Self {
            buf: VecDeque::with_capacity(cap + 1),
            cap: cap.max(1),
            shift: None,
            sum: 0.0,
            sumsq: 0.0,
        }
    }

    fn push(&mut self, x: f64) {
        let x = if x.is_finite() { x } else { 0.0 };
        let k = *self.shift.get_or_insert(x);
        let d = x - k;
        self.buf.push_back(x);
        self.sum += d;
        self.sumsq += d * d;
        if self.buf.len() > self.cap {
            if let Some(old) = self.buf.pop_front() {
                let od = old - k;
                self.sum -= od;
                self.sumsq -= od * od;
            }
        }
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn mean(&self) -> f64 {
        let n = self.buf.len();
        if n == 0 {
            return 0.0;
        }
        self.shift.unwrap_or(0.0) + self.sum / n as f64
    }

    fn std(&self) -> f64 {
        let n = self.buf.len();
        if n < 2 {
            return 0.0;
        }
        let nf = n as f64;
        let m = self.sum / nf;
        let var = (self.sumsq / nf - m * m).max(0.0) * nf / (nf - 1.0);
        var.sqrt()
    }

    fn sum_raw(&self) -> f64 {
        self.shift.unwrap_or(0.0) * self.buf.len() as f64 + self.sum
    }
}

/// Sliding window maximum via a monotonic deque.
#[derive(Debug, Clone)]
struct RollingMax {
    cap: usize,
    idx: u64,
    dq: VecDeque<(u64, f64)>,
}

impl RollingMax {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1) as u64 as usize,
            idx: 0,
            dq: VecDeque::new(),
        }
    }

    fn push(&mut self, x: f64) {
        while let Some(&(_, v)) = self.dq.back() {
            if v <= x {
                self.dq.pop_back();
            } else {
                break;
            }
        }
        self.dq.push_back((self.idx, x));
        let cap = self.cap as u64;
        while let Some(&(i, _)) = self.dq.front() {
            if i + cap <= self.idx {
                self.dq.pop_front();
            } else {
                break;
            }
        }
        self.idx += 1;
    }

    fn max(&self) -> f64 {
        self.dq.front().map(|&(_, v)| v).unwrap_or(0.0)
    }

    /// Number of bars elapsed since the current rolling peak was recorded (`0` if peak is current bar).
    fn bars_since_peak(&self) -> u64 {
        match self.dq.front() {
            Some(&(peak_i, _)) if self.idx > peak_i => (self.idx - 1).saturating_sub(peak_i),
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
struct SymbolState {
    closes: VecDeque<f64>,
    park24: RollingStat,
    park72: RollingStat,
    park168: RollingStat,
    park720: RollingStat,
    gk24: RollingStat,
    gk72: RollingStat,
    ar: RollingStat,
    log_volume: RollingStat,
    up_vol: RollingStat,
    down_vol: RollingStat,
    ma_short: RollingStat,
    ma_long: RollingStat,
    peak: RollingMax,
    vol24_hist: RollingStat,
    zstats: Vec<RollingStat>,
    macro_ret_zstats: [RollingStat; 3],
    prev: Option<Bar>,
    n_bars: usize,
}

impl SymbolState {
    fn new(cfg: &FeatureConfig) -> Self {
        let close_cap = cfg.peak_window.max(720).max(cfg.ma_long).max(MIN_HISTORY_BARS) + 2;
        Self {
            closes: VecDeque::with_capacity(close_cap),
            park24: RollingStat::new(24),
            park72: RollingStat::new(72),
            park168: RollingStat::new(168),
            park720: RollingStat::new(720),
            gk24: RollingStat::new(24),
            gk72: RollingStat::new(72),
            ar: RollingStat::new(cfg.spread_window),
            log_volume: RollingStat::new(cfg.volume_z_window),
            up_vol: RollingStat::new(24),
            down_vol: RollingStat::new(24),
            ma_short: RollingStat::new(cfg.ma_short),
            ma_long: RollingStat::new(cfg.ma_long),
            peak: RollingMax::new(cfg.peak_window),
            vol24_hist: RollingStat::new(cfg.vol_of_vol_window),
            zstats: (0..N_ZSCORED).map(|_| RollingStat::new(cfg.z_window)).collect(),
            macro_ret_zstats: [
                RollingStat::new(cfg.z_window),
                RollingStat::new(cfg.z_window),
                RollingStat::new(cfg.z_window),
            ],
            prev: None,
            n_bars: 0,
        }
    }

    fn log_ret(&self, lag: usize) -> f64 {
        let n = self.closes.len();
        if n <= lag {
            return 0.0;
        }
        let now = self.closes[n - 1];
        let then = self.closes[n - 1 - lag];
        if now > 0.0 && then > 0.0 {
            (now / then).ln()
        } else {
            0.0
        }
    }

    /// Causal log-return using `min(lag, available_bars - 1)` so macro trend features warm up
    /// smoothly between `MIN_HISTORY_BARS` (73) and 720 bars without ever looking ahead.
    /// Returns `(log_return, effective_lag)`.
    fn log_ret_available(&self, lag: usize) -> (f64, usize) {
        let n = self.closes.len();
        if n < 2 {
            return (0.0, 1);
        }
        let eff = lag.min(n - 1).max(1);
        let now = self.closes[n - 1];
        let then = self.closes[n - 1 - eff];
        if now > 0.0 && then > 0.0 {
            ((now / then).ln(), eff)
        } else {
            (0.0, eff)
        }
    }

    fn update(&mut self, b: &Bar, cfg: &FeatureConfig) {
        let o = b.open.max(f64::MIN_POSITIVE);
        let h = b.high.max(f64::MIN_POSITIVE);
        let l = b.low.max(f64::MIN_POSITIVE).min(h);
        let c = b.close.max(f64::MIN_POSITIVE);
        let hl = (h / l).ln();
        let co = (c / o).ln();
        let park_term = hl * hl / (4.0 * std::f64::consts::LN_2);
        let gk_term = 0.5 * hl * hl - (2.0 * std::f64::consts::LN_2 - 1.0) * co * co;
        self.park24.push(park_term);
        self.park72.push(park_term);
        self.park168.push(park_term);
        self.park720.push(park_term);
        self.gk24.push(gk_term);
        self.gk72.push(gk_term);
        // Causal Abdi-Ranaldo (2017): s^2 = 4 (c_{t-1} - eta_{t-1}) (c_{t-1} - eta_t), using only the
        // previous close/mid-range and the current mid-range (never eta_{t+1}).
        if let Some(p) = self.prev {
            let ph = p.high.max(f64::MIN_POSITIVE);
            let pl = p.low.max(f64::MIN_POSITIVE).min(ph);
            let pc = p.close.max(f64::MIN_POSITIVE).ln();
            let eta_prev = 0.5 * (ph.ln() + pl.ln());
            let eta_now = 0.5 * (h.ln() + l.ln());
            self.ar.push(4.0 * (pc - eta_prev) * (pc - eta_now));
        }
        self.log_volume.push((b.volume.max(0.0)).ln_1p());
        if c >= o {
            self.up_vol.push(b.volume.max(0.0));
            self.down_vol.push(0.0);
        } else {
            self.up_vol.push(0.0);
            self.down_vol.push(b.volume.max(0.0));
        }
        self.closes.push_back(c);
        let keep = cfg.peak_window.max(720).max(cfg.ma_long).max(MIN_HISTORY_BARS) + 1;
        while self.closes.len() > keep {
            self.closes.pop_front();
        }
        self.ma_short.push(c);
        self.ma_long.push(c);
        self.peak.push(c);
        self.prev = Some(*b);
        self.n_bars += 1;
        let pv24 = self.park24.mean().max(0.0).sqrt();
        self.vol24_hist.push(pv24);
    }

    fn park_vol(&self, s: &RollingStat) -> f64 {
        s.mean().max(0.0).sqrt()
    }
}

/// Forward-only causal feature extractor over a fixed symbol universe.
#[derive(Debug, Clone)]
pub struct CausalFeatureExtractor {
    cfg: FeatureConfig,
    symbols: Vec<String>,
    btc_idx: Option<usize>,
    eth_idx: Option<usize>,
    states: Vec<SymbolState>,
    last_time_ms: Option<i64>,
}

/// Output of one extractor step.
#[derive(Debug, Clone)]
pub struct StepOutput {
    pub rows: Vec<Option<SymbolFeatureRow>>,
    pub market: MarketBreadthState,
}

impl CausalFeatureExtractor {
    pub fn new(symbols: &[String], cfg: FeatureConfig) -> Self {
        let btc_idx = symbols.iter().position(|s| s.starts_with("BTC"));
        let eth_idx = symbols.iter().position(|s| s.starts_with("ETH"));
        Self {
            cfg,
            symbols: symbols.to_vec(),
            btc_idx,
            eth_idx,
            states: symbols.iter().map(|_| SymbolState::new(&cfg)).collect(),
            last_time_ms: None,
        }
    }

    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Advances by one timestamp. `bars[i]` is `None` when symbol `i` has no bar at this time.
    /// Timestamps must be strictly increasing (fail-closed otherwise).
    pub fn step(
        &mut self,
        time_ms: i64,
        bars: &[Option<Bar>],
        holding: &[HoldingContext],
    ) -> Result<StepOutput, String> {
        if bars.len() != self.states.len() {
            return Err(format!(
                "bar count {} does not match universe size {}",
                bars.len(),
                self.states.len()
            ));
        }
        if let Some(last) = self.last_time_ms {
            if time_ms <= last {
                return Err(format!("non-increasing timestamp {time_ms} after {last}"));
            }
        }
        self.last_time_ms = Some(time_ms);
        let cfg = self.cfg;
        for (st, b) in self.states.iter_mut().zip(bars.iter()) {
            if let Some(bar) = b {
                st.update(bar, &cfg);
            }
        }
        let n = self.states.len();
        let active: Vec<bool> = (0..n)
            .map(|i| bars[i].is_some() && self.states[i].n_bars >= MIN_HISTORY_BARS)
            .collect();

        // Cross-sectional context (only symbols active at this timestamp participate).
        let ret24: Vec<f64> = self.states.iter().map(|s| s.log_ret(24)).collect();
        let ret72: Vec<f64> = self.states.iter().map(|s| s.log_ret(72)).collect();
        let ret7d_pair: Vec<(f64, usize)> = self.states.iter().map(|s| s.log_ret_available(168)).collect();
        let ret14d_pair: Vec<(f64, usize)> = self.states.iter().map(|s| s.log_ret_available(336)).collect();
        let ret30d_pair: Vec<(f64, usize)> = self.states.iter().map(|s| s.log_ret_available(720)).collect();
        let ret7d: Vec<f64> = ret7d_pair.iter().map(|&(r, _)| r).collect();
        let ret30d: Vec<f64> = ret30d_pair.iter().map(|&(r, _)| r).collect();

        let btc_active = self.btc_idx.filter(|&i| active[i]);
        let eth_active = self.eth_idx.filter(|&i| active[i]);
        let btc24 = btc_active.map(|i| ret24[i]);
        let btc72 = btc_active.map(|i| ret72[i]);
        let eth24 = eth_active.map(|i| ret24[i]);

        let mut above20 = 0usize;
        let mut above100 = 0usize;
        let mut n_ma20 = 0usize;
        let mut n_ma100 = 0usize;
        let mut pos_7d = 0usize;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let st = &self.states[i];
            let c = st.closes.back().copied().unwrap_or(0.0);
            if st.ma_short.len() >= cfg.ma_short {
                n_ma20 += 1;
                if c > st.ma_short.mean() {
                    above20 += 1;
                }
            }
            if st.ma_long.len() >= cfg.ma_long {
                n_ma100 += 1;
                if c > st.ma_long.mean() {
                    above100 += 1;
                }
            }
            if ret7d[i] > 0.0 {
                pos_7d += 1;
            }
        }
        let breadth20 = if n_ma20 > 0 { above20 as f64 / n_ma20 as f64 } else { 0.5 };
        let breadth100 = if n_ma100 > 0 { above100 as f64 / n_ma100 as f64 } else { 0.5 };

        let (btc_dd, btc_vov, btc_dd_sigma, btc_dd_dur_30d) = match btc_active {
            Some(i) => {
                let st = &self.states[i];
                let c = st.closes.back().copied().unwrap_or(0.0);
                let pk = st.peak.max();
                let dd = if pk > 0.0 { c / pk - 1.0 } else { 0.0 };
                let vov = st.vol24_hist.std();
                let daily_vol = st.park_vol(&st.park24) * 24f64.sqrt();
                let dd_sigma = if daily_vol > 1e-12 { dd / daily_vol } else { 0.0 };
                let dur = (st.peak.bars_since_peak() as f64 / cfg.peak_window.max(1) as f64).clamp(0.0, 1.0);
                (dd, vov, dd_sigma, dur)
            }
            None => (0.0, 0.0, 0.0, 0.0),
        };

        // Cross-sectional ranks (24h, 7d, 30d) & cross-sectional medians among active symbols.
        let act_idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        let breadth_pos_7d = if !act_idx.is_empty() {
            pos_7d as f64 / act_idx.len() as f64
        } else {
            0.5
        };
        let compute_xs_rank = |vals: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n];
            if act_idx.len() > 1 {
                for &i in &act_idx {
                    let below = act_idx
                        .iter()
                        .filter(|&&j| vals[j] < vals[i] || (vals[j] == vals[i] && j < i))
                        .count();
                    out[i] = 2.0 * below as f64 / (act_idx.len() - 1) as f64 - 1.0;
                }
            }
            out
        };
        let compute_xs_median = |vals: &[f64]| -> f64 {
            if act_idx.is_empty() {
                return 0.0;
            }
            let mut v: Vec<f64> = act_idx.iter().map(|&i| vals[i]).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let m = v.len();
            if m % 2 == 1 {
                v[m / 2]
            } else {
                0.5 * (v[m / 2 - 1] + v[m / 2])
            }
        };
        let xs_rank = compute_xs_rank(&ret24);
        let xs_rank_7d = compute_xs_rank(&ret7d);
        let xs_rank_30d = compute_xs_rank(&ret30d);
        let med_ret_7d = compute_xs_median(&ret7d);
        let med_ret_30d = compute_xs_median(&ret30d);

        let hour_of_week = ((time_ms.div_euclid(3_600_000) + 72).rem_euclid(168)) as f64;
        let ang = 2.0 * std::f64::consts::PI * hour_of_week / 168.0;
        let (how_sin, how_cos) = (ang.sin(), ang.cos());

        let mut rows = vec![None; n];
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let st = &mut self.states[i];
            let mut raw = [0.0; N_RAW];
            raw[F_RET_1H] = st.log_ret(1);
            raw[F_RET_4H] = st.log_ret(4);
            raw[F_RET_24H] = ret24[i];
            raw[F_RET_72H] = ret72[i];
            raw[F_PARK_VOL_24H] = st.park_vol(&st.park24);
            raw[F_PARK_VOL_72H] = st.park_vol(&st.park72);
            raw[F_GK_VOL_24H] = st.gk24.mean().max(0.0).sqrt();
            raw[F_GK_VOL_72H] = st.gk72.mean().max(0.0).sqrt();
            raw[F_AR_SPREAD] = st.ar.mean().max(0.0).sqrt();
            let lv_std = st.log_volume.std();
            raw[F_VOLUME_Z] = match st.log_volume.buf.back() {
                Some(&lv) if lv_std > 1e-12 => (lv - st.log_volume.mean()) / lv_std,
                _ => 0.0,
            };
            let up = st.up_vol.sum_raw().max(0.0);
            let dn = st.down_vol.sum_raw().max(0.0);
            raw[F_UPDOWN_VOL] = if up + dn > 0.0 { (up - dn) / (up + dn) } else { 0.0 };
            raw[F_RS_BTC_24H] = btc24.map(|b| ret24[i] - b).unwrap_or(0.0);
            raw[F_RS_ETH_24H] = eth24.map(|e| ret24[i] - e).unwrap_or(0.0);
            raw[F_RS_BTC_72H] = btc72.map(|b| ret72[i] - b).unwrap_or(0.0);
            raw[F_XS_RANK_24H] = xs_rank[i];
            raw[F_BREADTH_MA20] = breadth20;
            raw[F_BREADTH_MA100] = breadth100;
            raw[F_BTC_DRAWDOWN] = btc_dd;
            raw[F_BTC_VOL_OF_VOL] = btc_vov;
            raw[F_HOW_SIN] = how_sin;
            raw[F_HOW_COS] = how_cos;

            // Multi-horizon macro trend, slow-bleed drawdown, vol-regime & XS momentum (v3)
            let (r7, eff7) = ret7d_pair[i];
            let (r14, eff14) = ret14d_pair[i];
            let (r30, eff30) = ret30d_pair[i];
            let vol7d = st.park_vol(&st.park168).max(1e-4);
            let vol30d = st.park_vol(&st.park720).max(1e-4);
            let denom7 = (vol7d * (eff7 as f64).sqrt()).max(1e-4);
            let denom14 = (vol30d * (eff14 as f64).sqrt()).max(1e-4);
            let denom30 = (vol30d * (eff30 as f64).sqrt()).max(1e-4);
            let c_now = st.closes.back().copied().unwrap_or(0.0);
            let pk_sym = st.peak.max();
            let sym_dd = if pk_sym > 0.0 { (c_now / pk_sym - 1.0).clamp(-1.0, 0.0) } else { 0.0 };
            let sym_dd_dur = (st.peak.bars_since_peak() as f64 / cfg.peak_window.max(1) as f64).clamp(0.0, 1.0);
            let vol_ratio = ((vol7d + 1e-6) / (vol30d + 1e-6)).ln().clamp(-3.0, 3.0);

            raw[F_RET_7D] = r7;
            raw[F_RET_14D] = r14;
            raw[F_RET_30D] = r30;
            raw[F_TSMOM_7D] = (r7 / denom7).clamp(-6.0, 6.0);
            raw[F_TSMOM_14D] = (r14 / denom14).clamp(-6.0, 6.0);
            raw[F_TSMOM_30D] = (r30 / denom30).clamp(-6.0, 6.0);
            raw[F_SYM_DD_30D] = sym_dd;
            raw[F_SYM_DD_DUR_30D] = sym_dd_dur;
            raw[F_BTC_DD_DUR_30D] = btc_dd_dur_30d;
            raw[F_BREADTH_POS_7D] = breadth_pos_7d;
            raw[F_VOL_REGIME_RATIO] = vol_ratio;
            raw[F_XS_RANK_7D] = xs_rank_7d[i];
            raw[F_XS_RANK_30D] = xs_rank_30d[i];
            raw[F_XS_EXCESS_7D] = ((r7 - med_ret_7d) / denom7).clamp(-6.0, 6.0);
            raw[F_XS_EXCESS_30D] = ((r30 - med_ret_30d) / denom30).clamp(-6.0, 6.0);

            let hc = holding.get(i).copied().unwrap_or_default();
            raw[F_MANAGED_WEIGHT] = hc.managed_weight;
            raw[F_BARS_HELD] = hc.bars_held.max(0.0).ln_1p();
            raw[F_UNREALIZED_PNL_SIGMA] = hc.unrealized_pnl_sigma;
            for r in raw.iter_mut() {
                if !r.is_finite() {
                    *r = 0.0;
                }
            }

            let mut z = raw;
            for (k, zs) in st.zstats.iter_mut().enumerate() {
                zs.push(raw[k]);
                let sd = zs.std();
                z[k] = if zs.len() >= cfg.z_min_samples && sd > 1e-12 {
                    ((raw[k] - zs.mean()) / sd).clamp(-cfg.z_clip, cfg.z_clip)
                } else {
                    0.0
                };
            }
            // Rolling z-score raw multi-horizon log-returns (`ret_7d`, `ret_14d`, `ret_30d`).
            for (j, &idx_f) in [F_RET_7D, F_RET_14D, F_RET_30D].iter().enumerate() {
                let zs = &mut st.macro_ret_zstats[j];
                zs.push(raw[idx_f]);
                let sd = zs.std();
                z[idx_f] = if zs.len() >= cfg.z_min_samples && sd > 1e-12 {
                    ((raw[idx_f] - zs.mean()) / sd).clamp(-cfg.z_clip, cfg.z_clip)
                } else {
                    0.0
                };
            }
            // Cross-sectional ranks, calendar features, TSMOM, drawdown depth/duration, breadth &
            // vol-regime ratio are already scale-free (preserving absolute bull-vs-bear sign).
            z[F_XS_RANK_24H] = raw[F_XS_RANK_24H];
            z[F_HOW_SIN] = how_sin;
            z[F_HOW_COS] = how_cos;
            z[F_SYM_DD_30D] = (raw[F_SYM_DD_30D] * 3.0).clamp(-3.0, 0.0);
            z[F_SYM_DD_DUR_30D] = 2.0 * raw[F_SYM_DD_DUR_30D] - 1.0;
            z[F_BTC_DD_DUR_30D] = 2.0 * raw[F_BTC_DD_DUR_30D] - 1.0;
            z[F_BREADTH_POS_7D] = 2.0 * raw[F_BREADTH_POS_7D] - 1.0;
            rows[i] = Some(SymbolFeatureRow {
                open_time_ms: time_ms,
                raw,
                z,
                vol_30d: vol30d,
            });
        }
        Ok(StepOutput {
            rows,
            market: MarketBreadthState {
                pct_above_ma20: breadth20,
                pct_above_ma100: breadth100,
                btc_drawdown: btc_dd,
                btc_vol_of_vol: btc_vov,
                btc_drawdown_sigma: btc_dd_sigma,
                btc_ret_72h: btc72.unwrap_or(0.0),
                n_active: act_idx.len(),
            },
        })
    }
}

/// Batch helper: runs the online extractor forward over an aligned panel.
/// `panel[t][i]` is symbol `i`'s bar at timestamp `times[t]`.
pub fn compute_panel_features(
    symbols: &[String],
    times: &[i64],
    panel: &[Vec<Option<Bar>>],
    cfg: FeatureConfig,
) -> Result<Vec<StepOutput>, String> {
    if times.len() != panel.len() {
        return Err("times/panel length mismatch".into());
    }
    let mut ex = CausalFeatureExtractor::new(symbols, cfg);
    let flat = vec![HoldingContext::default(); symbols.len()];
    let mut out = Vec::with_capacity(times.len());
    for (t, row) in panel.iter().enumerate() {
        out.push(ex.step(times[t], row, &flat)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    fn synth_panel(seed: u64, n_sym: usize, t_len: usize) -> (Vec<String>, Vec<i64>, Vec<Vec<Option<Bar>>>) {
        let mut rng = Lcg(seed);
        let symbols: Vec<String> = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT"]
            .iter()
            .take(n_sym)
            .map(|s| s.to_string())
            .collect();
        let mut px: Vec<f64> = (0..n_sym).map(|i| 10.0f64.powi(i as i32 % 4) * (1.0 + i as f64)).collect();
        let t0 = 1_600_000_000_000i64;
        let mut times = Vec::new();
        let mut panel = Vec::new();
        for t in 0..t_len {
            times.push(t0 + t as i64 * 3_600_000);
            let mut row = Vec::new();
            for (i, p) in px.iter_mut().enumerate() {
                let o = *p;
                let c = o * (0.01 * rng.normal()).exp();
                let h = o.max(c) * (1.0 + 0.004 * rng.next_f64());
                let l = o.min(c) * (1.0 - 0.004 * rng.next_f64());
                *p = c;
                // Symbol 2 starts late to exercise the missing-bar path.
                if i == 2 && t < 150 {
                    row.push(None);
                } else {
                    row.push(Some(Bar {
                        open_time_ms: times[t],
                        open: o,
                        high: h,
                        low: l,
                        close: c,
                        volume: 1000.0 * (1.0 + rng.next_f64()),
                    }));
                }
            }
            panel.push(row);
        }
        (symbols, times, panel)
    }

    #[test]
    fn strict_causality_future_mutation_is_bit_identical() {
        let (symbols, times, panel) = synth_panel(7, 5, 1200);
        let cfg = FeatureConfig::default();
        let base = match compute_panel_features(&symbols, &times, &panel, cfg) {
            Ok(b) => b,
            Err(e) => panic!("{e}"),
        };
        let mut rng = Lcg(99);
        for &cut in &[100usize, 400, 777, 1100] {
            let mut mutated = panel.clone();
            for row in mutated.iter_mut().skip(cut + 1) {
                for b in row.iter_mut().flatten() {
                    let k = (rng.normal() * 0.2).exp();
                    b.open *= k;
                    b.close *= (rng.normal() * 0.3).exp();
                    b.high = b.open.max(b.close) * (1.0 + rng.next_f64());
                    b.low = b.open.min(b.close) * (1.0 - 0.5 * rng.next_f64());
                    b.volume *= 1.0 + 10.0 * rng.next_f64();
                }
            }
            let mutated_out = match compute_panel_features(&symbols, &times, &mutated, cfg) {
                Ok(m) => m,
                Err(e) => panic!("{e}"),
            };
            let mut max_abs_diff = 0.0f64;
            let mut compared = 0usize;
            for t in 0..=cut {
                assert_eq!(base[t].market, mutated_out[t].market, "market state leaked at t={t}");
                for i in 0..symbols.len() {
                    match (&base[t].rows[i], &mutated_out[t].rows[i]) {
                        (Some(a), Some(b)) => {
                            for (x, y) in a.full_vector().iter().zip(b.full_vector().iter()) {
                                assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch t={t} i={i}");
                                max_abs_diff = max_abs_diff.max((x - y).abs());
                            }
                            compared += 1;
                        }
                        (None, None) => {}
                        _ => panic!("row presence leaked at t={t} i={i}"),
                    }
                }
            }
            assert_eq!(max_abs_diff, 0.0);
            assert!(compared > 0);
            // Sanity: the mutation really changed the future rows.
            let later = cut + 5;
            let changed = (0..symbols.len()).any(|i| match (&base[later].rows[i], &mutated_out[later].rows[i]) {
                (Some(a), Some(b)) => a.full_vector() != b.full_vector(),
                _ => false,
            });
            assert!(changed, "mutation did not affect future rows at cut={cut}");
        }
    }

    #[test]
    fn price_level_invariance() {
        let (symbols, times, panel) = synth_panel(11, 5, 600);
        let scaled: Vec<Vec<Option<Bar>>> = panel
            .iter()
            .map(|row| {
                row.iter()
                    .map(|b| {
                        b.map(|mut x| {
                            x.open *= 1024.0;
                            x.high *= 1024.0;
                            x.low *= 1024.0;
                            x.close *= 1024.0;
                            x
                        })
                    })
                    .collect()
            })
            .collect();
        let cfg = FeatureConfig::default();
        let a = compute_panel_features(&symbols, &times, &panel, cfg).unwrap_or_default();
        let b = compute_panel_features(&symbols, &times, &scaled, cfg).unwrap_or_default();
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0.0f64;
        for t in 0..a.len() {
            for i in 0..symbols.len() {
                if let (Some(x), Some(y)) = (&a[t].rows[i], &b[t].rows[i]) {
                    for k in 0..N_MODEL {
                        max_diff = max_diff.max((x.z[k] - y.z[k]).abs());
                    }
                }
            }
        }
        assert!(max_diff < 1e-6, "price-level dependence {max_diff}");
    }

    #[test]
    fn rejects_non_increasing_time_and_wrong_width() {
        let syms = vec!["BTCUSDT".to_string()];
        let mut ex = CausalFeatureExtractor::new(&syms, FeatureConfig::default());
        let b = Bar { open_time_ms: 0, open: 1.0, high: 1.1, low: 0.9, close: 1.0, volume: 1.0 };
        assert!(ex.step(10, &[Some(b)], &[]).is_ok());
        assert!(ex.step(10, &[Some(b)], &[]).is_err());
        assert!(ex.step(20, &[Some(b), Some(b)], &[]).is_err());
    }

    #[test]
    fn slow_bleed_bear_preserves_negative_tsmom_and_drawdown_duration() {
        let syms = vec!["BTCUSDT".to_string(), "ETHUSDT".to_string()];
        let mut ex = CausalFeatureExtractor::new(&syms, FeatureConfig::default());
        let t0 = 1_700_000_000_000i64;
        let mut px = [100.0, 50.0];
        let mut last_row = None;
        // 1500 hours (~62 days) of -0.05%/hr steady slow-bleed bear market
        for t in 0..1500 {
            let mut bars = Vec::with_capacity(2);
            for p in &mut px {
                let o = *p;
                let c = o * 0.9995;
                let h = o * 1.001;
                let l = c * 0.999;
                *p = c;
                bars.push(Some(Bar {
                    open_time_ms: t0 + t as i64 * 3_600_000,
                    open: o,
                    high: h,
                    low: l,
                    close: c,
                    volume: 1000.0,
                }));
            }
            if let Ok(out) = ex.step(t0 + t as i64 * 3_600_000, &bars, &[]) {
                if let Some(r) = out.rows[0] {
                    last_row = Some(r);
                }
            }
        }
        let r = match last_row {
            Some(r) => r,
            None => panic!("expected emitted feature row"),
        };
        assert!(r.z[F_TSMOM_7D] < -1.0, "expected negative tsmom_7d, got {}", r.z[F_TSMOM_7D]);
        assert!(r.z[F_TSMOM_30D] < -1.0, "expected negative tsmom_30d, got {}", r.z[F_TSMOM_30D]);
        assert!(r.raw[F_SYM_DD_30D] < -0.20, "expected deep sym_dd_30d, got {}", r.raw[F_SYM_DD_30D]);
        assert!(r.raw[F_SYM_DD_DUR_30D] > 0.90, "expected long drawdown duration, got {}", r.raw[F_SYM_DD_DUR_30D]);
        assert!(r.raw[F_BREADTH_POS_7D] < 0.01, "expected zero positive breadth, got {}", r.raw[F_BREADTH_POS_7D]);
    }
}
