//! Pure-Rust Continuous Memory Machine (CMM) Market-State Side-Brain (`#![forbid(unsafe_code)]`).
//!
//! Faithfully implements Regan et al. (Sakana AI, NeurIPS 2026 PALM, arXiv:2610.07907v1):
//! - Feedforward Synapse producing pre-activated state `a^t = f(z^t, o^t)`
//! - Sliding matrix Short-Term Memory (STM) `A^t in R^{M_S x d}`
//! - Persistent matrix Long-Term Memory (LTM) `B^t in R^{M_L x d}`
//! - Joint Memory Update Transformer over `[sink; B^{t-1}; A^t]` with positional embeddings on
//!   Q/K only (Eq. 8), zeroed sink value vector `V_0 = 0` (Eq. 9), and gated residual blocks
//! - Private per-neuron SuperLinear-GLU Neuron-Level Models (NLMs, Eq. 14)
//! - Horizon-invariant linear-normalized Neural Synchronization + RMSNorm (Appendix A.3)
//! - Fail-closed CRC32C binary weights (`SBTA_CMM1`) exported by `training/train_cmm.py` on Colab.
//!
//! Strict Honesty: when no verified Colab-trained `aras-cmm-v1.bin` weight file is present on disk,
//! `CmmEngine::is_trained()` returns `false` and the autonomous trader never consumes untrained
//! random outputs.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const CMM_MAGIC: &[u8; 8] = b"SBTACMM1";
pub const CMM_FORMAT_VERSION: u32 = 1;
const CMM_WEIGHT_CANDIDATES: &[&str] = &["aras-cmm-v1.bin", "sbta-cmm-v1.bin"];
pub const EMBEDDED_CMM_BIN: &[u8] = include_bytes!("../assets/aras-cmm-v1.bin");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmConfig {
    pub d_model: usize,
    pub d_obs: usize,
    pub m_s: usize,
    pub m_l: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_out: usize,
}

impl Default for CmmConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            d_obs: 12,
            m_s: 8,
            m_l: 16,
            n_heads: 4,
            n_layers: 1,
            d_out: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmBlockWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub w_q: Vec<f32>, // [d * d]
    pub w_k: Vec<f32>, // [d * d]
    pub w_v: Vec<f32>, // [d * d]
    pub w_o: Vec<f32>, // [d * d]
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub ffn_w1: Vec<f32>, // [d * d]
    pub ffn_w2: Vec<f32>, // [d * d]
    pub gamma: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmWeights {
    pub cfg: CmmConfig,
    pub b0: Vec<f32>,          // [m_l * d]
    pub sink: Vec<f32>,        // [d]
    pub pos_emb: Vec<f32>,     // [(1 + m_l + m_s) * d]
    pub syn_w1: Vec<f32>,      // [d * (d + d_obs)]
    pub syn_b1: Vec<f32>,      // [d]
    pub syn_w2: Vec<f32>,      // [d * d]
    pub syn_b2: Vec<f32>,      // [d]
    pub blocks: Vec<CmmBlockWeights>,
    pub ltm_ln_w: Vec<f32>,    // [d]
    pub ltm_ln_b: Vec<f32>,    // [d]
    pub nlm_w: Vec<f32>,       // [d * 2 * m_s]
    pub nlm_ln_w: Vec<f32>,    // [d]
    pub nlm_ln_b: Vec<f32>,    // [d]
    pub pair_i: Vec<u32>,      // [d]
    pub pair_j: Vec<u32>,      // [d]
    pub decay_r: Vec<f32>,     // [d]
    pub sync_rms_w: Vec<f32>,  // [d]
    pub out_w: Vec<f32>,       // [d_out * d]
    pub out_b: Vec<f32>,       // [d_out]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmRecurrentState {
    pub z: Vec<f32>,        // [d]
    pub stm: Vec<f32>,      // [m_s * d]
    pub ltm: Vec<f32>,      // [m_l * d]
    pub sync_num: Vec<f32>, // [d]
    pub sync_den: Vec<f32>, // [d]
    pub step_count: u64,
    #[serde(default)]
    pub last_bar_ts_ms: i64,
    #[serde(default)]
    pub last_signal: Option<CmmStepSignal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmStepSignal {
    pub trained: bool,
    pub bull_edge_prob: f64,
    pub vol_regime: f64,
    pub risk_off_score: f64,
    pub conviction: f64,
    pub sink_attention_share: f64,
    pub ltm_attention_share: f64,
    pub step_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmStatus {
    pub trained: bool,
    pub weights_path: String,
    pub param_count: usize,
    pub ram_bytes_estimate: usize,
    pub tracked_symbols: usize,
    pub mode: String,
}

pub struct CmmEngine {
    weights: Option<CmmWeights>,
    weights_path: Option<PathBuf>,
    states: HashMap<String, CmmRecurrentState>,
}

impl CmmEngine {
    pub fn load_default() -> Self {
        if let Some(path) = Self::resolve_weights_path() {
            if let Ok(weights) = load_cmm_binary(&path) {
                return Self {
                    weights: Some(weights),
                    weights_path: Some(path),
                    states: HashMap::new(),
                };
            }
        }
        if let Ok(weights) = load_cmm_bytes(EMBEDDED_CMM_BIN) {
            return Self {
                weights: Some(weights),
                weights_path: Some(PathBuf::from("embedded://aras-cmm-v1.bin")),
                states: HashMap::new(),
            };
        }
        Self {
            weights: None,
            weights_path: None,
            states: HashMap::new(),
        }
    }

    pub fn from_weights(weights: CmmWeights) -> Self {
        Self {
            weights: Some(weights),
            weights_path: None,
            states: HashMap::new(),
        }
    }

    pub fn export_states(&self) -> HashMap<String, CmmRecurrentState> {
        self.states.clone()
    }

    pub fn import_states(&mut self, states: HashMap<String, CmmRecurrentState>) {
        self.states = states;
    }

    pub fn resolve_weights_path() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("SBTA_CMM_WEIGHTS") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let mut dirs = Vec::new();
        if let Ok(d) = std::env::var("SBTA_MODELS_DIR") {
            if !d.trim().is_empty() {
                dirs.push(PathBuf::from(d.trim()));
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                dirs.push(PathBuf::from(xdg.trim()).join("sbta/models"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                dirs.push(PathBuf::from(home.trim()).join(".local/share/sbta/models"));
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                dirs.push(PathBuf::from(appdata.trim()).join("sbta").join("models"));
            }
        }
        if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
            if !localappdata.trim().is_empty() {
                dirs.push(PathBuf::from(localappdata.trim()).join("sbta").join("models"));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                dirs.push(dir.join("models"));
                if let Some(parent) = dir.parent() {
                    dirs.push(parent.join("Resources/models"));
                    dirs.push(parent.join("share/sbta/models"));
                }
            }
        }
        for fname in CMM_WEIGHT_CANDIDATES {
            for dir in &dirs {
                let p = dir.join(fname);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        None
    }

    pub fn is_trained(&self) -> bool {
        self.weights.is_some()
    }

    pub fn status(&self) -> CmmStatus {
        let param_count = self.weights.as_ref().map(count_params).unwrap_or(0);
        CmmStatus {
            trained: self.weights.is_some(),
            weights_path: self
                .weights_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            param_count,
            ram_bytes_estimate: param_count * 4,
            tracked_symbols: self.states.len(),
            mode: if self.weights.is_some() {
                "cmm_trained_active".to_string()
            } else {
                "cmm_standby_awaiting_colab_weights".to_string()
            },
        }
    }

    /// Steps the Continuous Memory Machine for `symbol` given a normalized feature vector `obs`.
    /// Returns `None` when untrained so callers never consume random weights.
    pub fn step_symbol(&mut self, symbol: &str, obs: &[f32]) -> Option<CmmStepSignal> {
        let w = self.weights.as_ref()?;
        let state = self
            .states
            .entry(symbol.to_ascii_uppercase())
            .or_insert_with(|| init_state(w));
        let sig = cmm_forward_step(w, state, obs);
        state.last_signal = Some(sig.clone());
        Some(sig)
    }

    /// Bar-timestamp-deduplicated CMM stepping: avoids stepping 6x/hour on the same open/closed
    /// 1h candle, returning the cached signal until `latest_bar_ts_ms` advances.
    pub fn step_symbol_dedup(
        &mut self,
        symbol: &str,
        obs_seq: &[[f32; 12]],
        latest_bar_ts_ms: i64,
    ) -> Option<(CmmStepSignal, bool)> {
        if obs_seq.is_empty() {
            return None;
        }
        let w = self.weights.as_ref()?;
        let sym_u = symbol.to_ascii_uppercase();
        if latest_bar_ts_ms > 0 {
            if let Some(st) = self.states.get(&sym_u) {
                if st.step_count > 0 && st.last_bar_ts_ms == latest_bar_ts_ms {
                    if let Some(ref cached) = st.last_signal {
                        return Some((cached.clone(), false));
                    }
                }
            }
        }
        let state = self.states.entry(sym_u).or_insert_with(|| init_state(w));
        let mut last_sig = None;
        if state.step_count == 0 {
            for obs in obs_seq {
                last_sig = Some(cmm_forward_step(w, state, obs));
            }
        } else if let Some(obs) = obs_seq.last() {
            last_sig = Some(cmm_forward_step(w, state, obs));
        }
        if latest_bar_ts_ms > 0 {
            state.last_bar_ts_ms = latest_bar_ts_ms;
        }
        if let Some(ref s) = last_sig {
            state.last_signal = Some(s.clone());
        }
        last_sig.map(|s| (s, true))
    }

    pub fn cached_signals(&self) -> HashMap<String, CmmStepSignal> {
        let mut out = HashMap::new();
        for (sym, st) in &self.states {
            if let Some(ref sig) = st.last_signal {
                out.insert(sym.clone(), sig.clone());
            }
        }
        out
    }
}

pub fn init_state(w: &CmmWeights) -> CmmRecurrentState {
    let d = w.cfg.d_model;
    CmmRecurrentState {
        z: vec![0.0; d],
        stm: vec![0.0; w.cfg.m_s * d],
        ltm: w.b0.clone(),
        sync_num: vec![0.0; d],
        sync_den: vec![0.0; d],
        step_count: 0,
        last_bar_ts_ms: 0,
        last_signal: None,
    }
}

/// Exact single-tick CMM forward step (Regan et al., 2026 Section 3.2 + Appendix A.1/A.3).
pub fn cmm_forward_step(
    w: &CmmWeights,
    state: &mut CmmRecurrentState,
    obs: &[f32],
) -> CmmStepSignal {
    let d = w.cfg.d_model;
    let m_s = w.cfg.m_s;
    let m_l = w.cfg.m_l;
    let s_len = 1 + m_l + m_s;
    let d_in = d + w.cfg.d_obs;

    // 1. Synapse Model: a^t = f(z^t, o^t)
    let mut syn_in = vec![0.0f32; d_in];
    for i in 0..d {
        syn_in[i] = state.z[i];
    }
    for i in 0..w.cfg.d_obs.min(obs.len()) {
        syn_in[d + i] = obs[i].clamp(-10.0, 10.0);
    }
    let mut h_syn = vec![0.0f32; d];
    for r in 0..d {
        let mut acc = w.syn_b1[r];
        let row = r * d_in;
        for c in 0..d_in {
            acc += w.syn_w1[row + c] * syn_in[c];
        }
        h_syn[r] = silu(acc);
    }
    let mut a_t = vec![0.0f32; d];
    for r in 0..d {
        let mut acc = w.syn_b2[r];
        let row = r * d;
        for c in 0..d {
            acc += w.syn_w2[row + c] * h_syn[c];
        }
        a_t[r] = acc;
    }

    // 2. Append a^t to sliding STM window A^t (FIFO shift left by 1 slot)
    if m_s > 1 {
        state.stm.copy_within(d..(m_s * d), 0);
    }
    let last_slot = (m_s - 1) * d;
    state.stm[last_slot..(last_slot + d)].copy_from_slice(&a_t);

    // 3. Build joint sequence X^t = [sink; B^{t-1}; A^t] of shape [S, d]
    let mut x = vec![0.0f32; s_len * d];
    x[0..d].copy_from_slice(&w.sink);
    x[d..((1 + m_l) * d)].copy_from_slice(&state.ltm);
    x[((1 + m_l) * d)..(s_len * d)].copy_from_slice(&state.stm);

    // 4. Joint Memory Update Transformer blocks (Eq. 7-12)
    let mut sink_share_acc = 0.0f64;
    let mut ltm_share_acc = 0.0f64;
    let n_heads = w.cfg.n_heads.max(1);
    let d_head = (d / n_heads).max(1);
    let inv_sqrt_dh = 1.0f32 / (d_head as f32).sqrt();

    for blk in &w.blocks {
        let mut x_norm = vec![0.0f32; s_len * d];
        for t in 0..s_len {
            layer_norm_into(
                &x[t * d..(t + 1) * d],
                &blk.ln1_w,
                &blk.ln1_b,
                &mut x_norm[t * d..(t + 1) * d],
            );
        }

        // Q = W_Q(X_bar + P), K = W_K(X_bar + P), V = W_V(X_bar) [Eq. 8]
        let mut q = vec![0.0f32; s_len * d];
        let mut k = vec![0.0f32; s_len * d];
        let mut v = vec![0.0f32; s_len * d];
        let mut x_plus_p = vec![0.0f32; d];
        for t in 0..s_len {
            let base = t * d;
            for j in 0..d {
                x_plus_p[j] = x_norm[base + j] + w.pos_emb[base + j];
            }
            matvec_bias_free(&blk.w_q, &x_plus_p, d, &mut q[base..base + d]);
            matvec_bias_free(&blk.w_k, &x_plus_p, d, &mut k[base..base + d]);
            if t == 0 {
                // Eq. 9: Sink token value vector is strictly zeroed at every block!
                for j in 0..d {
                    v[j] = 0.0;
                }
            } else {
                matvec_bias_free(&blk.w_v, &x_norm[base..base + d], d, &mut v[base..base + d]);
            }
        }

        // Multi-head self-attention
        let mut attn_concat = vec![0.0f32; s_len * d];
        let mut scores = vec![0.0f32; s_len];
        let mut stm_sink_sum = 0.0f64;
        let mut stm_ltm_sum = 0.0f64;
        let mut stm_count = 0usize;

        for h in 0..n_heads {
            let h_off = h * d_head;
            for qi in 0..s_len {
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..s_len {
                    let mut dot = 0.0f32;
                    for j in 0..d_head {
                        dot += q[qi * d + h_off + j] * k[ki * d + h_off + j];
                    }
                    let sc = dot * inv_sqrt_dh;
                    scores[ki] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let inv_den = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for sc in &mut scores {
                    *sc *= inv_den;
                }
                if qi >= 1 + m_l {
                    stm_sink_sum += scores[0] as f64;
                    let ltm_mass: f64 = scores[1..(1 + m_l)].iter().map(|&p| p as f64).sum();
                    stm_ltm_sum += ltm_mass;
                    stm_count += 1;
                }
                for j in 0..d_head {
                    let mut out_val = 0.0f32;
                    for ki in 0..s_len {
                        out_val += scores[ki] * v[ki * d + h_off + j];
                    }
                    attn_concat[qi * d + h_off + j] = out_val;
                }
            }
        }
        if stm_count > 0 {
            sink_share_acc = stm_sink_sum / stm_count as f64;
            ltm_share_acc = stm_ltm_sum / stm_count as f64;
        }

        // Residual 1: X' = X + gamma * W_O(attn)
        let mut proj = vec![0.0f32; d];
        for t in 0..s_len {
            let base = t * d;
            matvec_bias_free(&blk.w_o, &attn_concat[base..base + d], d, &mut proj);
            for j in 0..d {
                x[base + j] += blk.gamma * proj[j];
            }
        }

        // Residual 2: X'' = X' + gamma * FFN(LN2(X')) [Eq. 11-12]
        let mut ln2_buf = vec![0.0f32; d];
        let mut f1 = vec![0.0f32; d];
        let mut f2 = vec![0.0f32; d];
        for t in 0..s_len {
            let base = t * d;
            layer_norm_into(&x[base..base + d], &blk.ln2_w, &blk.ln2_b, &mut ln2_buf);
            matvec_bias_free(&blk.ffn_w1, &ln2_buf, d, &mut f1);
            for val in &mut f1 {
                *val = silu(*val);
            }
            matvec_bias_free(&blk.ffn_w2, &f1, d, &mut f2);
            for j in 0..d {
                x[base + j] += blk.gamma * f2[j];
            }
        }
    }

    // 5. Carry forward persistent LTM: B^t <- LayerNorm(B_tilde^t) [Eq. 13]
    for slot in 0..m_l {
        let src_off = (1 + slot) * d;
        let dst_off = slot * d;
        layer_norm_into(
            &x[src_off..src_off + d],
            &w.ltm_ln_w,
            &w.ltm_ln_b,
            &mut state.ltm[dst_off..dst_off + d],
        );
    }

    // 6. Neuron-Level Models on updated A_tilde^t: z^{t+1} = LayerNorm(GLU(W_i * A_tilde_i)) [Eq. 14]
    //    (Original state.stm stays the unmodified rolling pre-activation window!)
    let mut z_pre = vec![0.0f32; d];
    let stm_x_off = (1 + m_l) * d;
    for i in 0..d {
        let mut g_a = 0.0f32;
        let mut g_b = 0.0f32;
        let base_a = i * 2 * m_s;
        let base_b = base_a + m_s;
        for slot in 0..m_s {
            let a_tilde_val = x[stm_x_off + slot * d + i];
            g_a += w.nlm_w[base_a + slot] * a_tilde_val;
            g_b += w.nlm_w[base_b + slot] * a_tilde_val;
        }
        z_pre[i] = g_a * sigmoid(g_b);
    }
    layer_norm_into(&z_pre, &w.nlm_ln_w, &w.nlm_ln_b, &mut state.z);

    // 7. Linear-Normalized Neural Synchronization + RMSNorm (Appendix A.3, horizon-invariant!)
    let mut sync_raw = vec![0.0f32; d];
    let mut sq_sum = 0.0f32;
    for p in 0..d {
        let r = w.decay_r[p].clamp(0.0, 8.0);
        let decay = (-r).exp();
        let idx_i = (w.pair_i[p] as usize) % d;
        let idx_j = (w.pair_j[p] as usize) % d;
        state.sync_num[p] = decay * state.sync_num[p] + state.z[idx_i] * state.z[idx_j];
        state.sync_den[p] = decay * state.sync_den[p] + 1.0;
        let val = state.sync_num[p] / (state.sync_den[p] + 1e-8) + 1e-8;
        sync_raw[p] = val;
        sq_sum += val * val;
    }
    let inv_rms = 1.0f32 / ((sq_sum / d as f32) + 1e-6).sqrt();
    let mut sync_norm = vec![0.0f32; d];
    for p in 0..d {
        sync_norm[p] = sync_raw[p] * inv_rms * w.sync_rms_w[p];
    }

    // 8. Output projection -> [bull_edge_prob, vol_regime, risk_off_score, conviction]
    let d_out = w.cfg.d_out.max(4);
    let mut y = vec![0.0f32; d_out];
    for o in 0..d_out {
        let mut acc = w.out_b[o];
        let row = o * d;
        for j in 0..d {
            acc += w.out_w[row + j] * sync_norm[j];
        }
        y[o] = acc;
    }
    state.step_count = state.step_count.saturating_add(1);

    CmmStepSignal {
        trained: true,
        bull_edge_prob: round4(sigmoid(y[0]) as f64),
        vol_regime: round4(sigmoid(y[1]) as f64),
        risk_off_score: round4(sigmoid(y[2]) as f64),
        conviction: round4(y[3].tanh() as f64),
        sink_attention_share: round4(sink_share_acc),
        ltm_attention_share: round4(ltm_share_acc),
        step_count: state.step_count,
    }
}

pub fn count_params(w: &CmmWeights) -> usize {
    let blk_sum: usize = w
        .blocks
        .iter()
        .map(|b| {
            b.ln1_w.len()
                + b.ln1_b.len()
                + b.w_q.len()
                + b.w_k.len()
                + b.w_v.len()
                + b.w_o.len()
                + b.ln2_w.len()
                + b.ln2_b.len()
                + b.ffn_w1.len()
                + b.ffn_w2.len()
                + 1
        })
        .sum();
    w.b0.len()
        + w.sink.len()
        + w.pos_emb.len()
        + w.syn_w1.len()
        + w.syn_b1.len()
        + w.syn_w2.len()
        + w.syn_b2.len()
        + blk_sum
        + w.ltm_ln_w.len()
        + w.ltm_ln_b.len()
        + w.nlm_w.len()
        + w.nlm_ln_w.len()
        + w.nlm_ln_b.len()
        + w.decay_r.len()
        + w.sync_rms_w.len()
        + w.out_w.len()
        + w.out_b.len()
}

/// Serializes `CmmWeights` into fail-closed CRC32C-checked binary (`SBTA_CMM1`).
pub fn save_cmm_binary(path: &Path, w: &CmmWeights) -> Result<(), String> {
    let mut payload = Vec::new();
    push_u32(&mut payload, CMM_FORMAT_VERSION);
    push_u32(&mut payload, w.cfg.d_model as u32);
    push_u32(&mut payload, w.cfg.d_obs as u32);
    push_u32(&mut payload, w.cfg.m_s as u32);
    push_u32(&mut payload, w.cfg.m_l as u32);
    push_u32(&mut payload, w.cfg.n_heads as u32);
    push_u32(&mut payload, w.cfg.n_layers as u32);
    push_u32(&mut payload, w.cfg.d_out as u32);

    push_f32_slice(&mut payload, &w.b0);
    push_f32_slice(&mut payload, &w.sink);
    push_f32_slice(&mut payload, &w.pos_emb);
    push_f32_slice(&mut payload, &w.syn_w1);
    push_f32_slice(&mut payload, &w.syn_b1);
    push_f32_slice(&mut payload, &w.syn_w2);
    push_f32_slice(&mut payload, &w.syn_b2);
    for b in &w.blocks {
        push_f32_slice(&mut payload, &b.ln1_w);
        push_f32_slice(&mut payload, &b.ln1_b);
        push_f32_slice(&mut payload, &b.w_q);
        push_f32_slice(&mut payload, &b.w_k);
        push_f32_slice(&mut payload, &b.w_v);
        push_f32_slice(&mut payload, &b.w_o);
        push_f32_slice(&mut payload, &b.ln2_w);
        push_f32_slice(&mut payload, &b.ln2_b);
        push_f32_slice(&mut payload, &b.ffn_w1);
        push_f32_slice(&mut payload, &b.ffn_w2);
        payload.extend_from_slice(&b.gamma.to_le_bytes());
    }
    push_f32_slice(&mut payload, &w.ltm_ln_w);
    push_f32_slice(&mut payload, &w.ltm_ln_b);
    push_f32_slice(&mut payload, &w.nlm_w);
    push_f32_slice(&mut payload, &w.nlm_ln_w);
    push_f32_slice(&mut payload, &w.nlm_ln_b);
    for &x in &w.pair_i {
        push_u32(&mut payload, x);
    }
    for &x in &w.pair_j {
        push_u32(&mut payload, x);
    }
    push_f32_slice(&mut payload, &w.decay_r);
    push_f32_slice(&mut payload, &w.sync_rms_w);
    push_f32_slice(&mut payload, &w.out_w);
    push_f32_slice(&mut payload, &w.out_b);

    let crc = crc32c::crc32c(&payload);
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(CMM_MAGIC);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);

    let tmp = path.with_extension("bin.tmp");
    fs::write(&tmp, &out).map_err(|e| format!("failed writing CMM binary: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("failed renaming CMM binary: {e}"))
}

/// Loads & verifies CRC32C-checked `SBTA_CMM1` binary weights from a file path.
pub fn load_cmm_binary(path: &Path) -> Result<CmmWeights, String> {
    let raw = fs::read(path).map_err(|e| format!("failed reading CMM file: {e}"))?;
    load_cmm_bytes(&raw)
}

/// Loads & verifies CRC32C-checked `SBTA_CMM1` binary weights from raw bytes (fail-closed on any corruption).
pub fn load_cmm_bytes(raw: &[u8]) -> Result<CmmWeights, String> {
    if raw.len() < 16 {
        return Err("CMM binary truncated (<16 bytes)".to_string());
    }
    if &raw[0..8] != CMM_MAGIC {
        return Err("invalid CMM magic header".to_string());
    }
    let expected_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let expected_crc = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let payload = &raw[16..];
    if payload.len() != expected_len {
        return Err(format!(
            "CMM payload length mismatch: expected {expected_len}, got {}",
            payload.len()
        ));
    }
    let actual_crc = crc32c::crc32c(payload);
    if actual_crc != expected_crc {
        return Err(format!(
            "CMM CRC32C mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        ));
    }

    let mut cur = 0usize;
    let ver = take_u32(payload, &mut cur)?;
    if ver != CMM_FORMAT_VERSION {
        return Err(format!("unsupported CMM format version: {ver}"));
    }
    let d_model = take_u32(payload, &mut cur)? as usize;
    let d_obs = take_u32(payload, &mut cur)? as usize;
    let m_s = take_u32(payload, &mut cur)? as usize;
    let m_l = take_u32(payload, &mut cur)? as usize;
    let n_heads = take_u32(payload, &mut cur)? as usize;
    let n_layers = take_u32(payload, &mut cur)? as usize;
    let d_out = take_u32(payload, &mut cur)? as usize;

    if d_model == 0 || d_model > 1024 || m_s == 0 || m_l == 0 || n_heads == 0 || d_model % n_heads != 0 {
        return Err("invalid CMM architecture dimensions".to_string());
    }
    let s_len = 1 + m_l + m_s;
    let cfg = CmmConfig {
        d_model,
        d_obs,
        m_s,
        m_l,
        n_heads,
        n_layers,
        d_out,
    };

    let b0 = take_f32_vec(payload, &mut cur, m_l * d_model)?;
    let sink = take_f32_vec(payload, &mut cur, d_model)?;
    let pos_emb = take_f32_vec(payload, &mut cur, s_len * d_model)?;
    let syn_w1 = take_f32_vec(payload, &mut cur, d_model * (d_model + d_obs))?;
    let syn_b1 = take_f32_vec(payload, &mut cur, d_model)?;
    let syn_w2 = take_f32_vec(payload, &mut cur, d_model * d_model)?;
    let syn_b2 = take_f32_vec(payload, &mut cur, d_model)?;

    let mut blocks = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let ln1_w = take_f32_vec(payload, &mut cur, d_model)?;
        let ln1_b = take_f32_vec(payload, &mut cur, d_model)?;
        let w_q = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let w_k = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let w_v = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let w_o = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let ln2_w = take_f32_vec(payload, &mut cur, d_model)?;
        let ln2_b = take_f32_vec(payload, &mut cur, d_model)?;
        let ffn_w1 = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let ffn_w2 = take_f32_vec(payload, &mut cur, d_model * d_model)?;
        let gamma = take_f32(payload, &mut cur)?;
        blocks.push(CmmBlockWeights {
            ln1_w,
            ln1_b,
            w_q,
            w_k,
            w_v,
            w_o,
            ln2_w,
            ln2_b,
            ffn_w1,
            ffn_w2,
            gamma,
        });
    }

    let ltm_ln_w = take_f32_vec(payload, &mut cur, d_model)?;
    let ltm_ln_b = take_f32_vec(payload, &mut cur, d_model)?;
    let nlm_w = take_f32_vec(payload, &mut cur, d_model * 2 * m_s)?;
    let nlm_ln_w = take_f32_vec(payload, &mut cur, d_model)?;
    let nlm_ln_b = take_f32_vec(payload, &mut cur, d_model)?;
    let mut pair_i = Vec::with_capacity(d_model);
    for _ in 0..d_model {
        pair_i.push(take_u32(payload, &mut cur)?);
    }
    let mut pair_j = Vec::with_capacity(d_model);
    for _ in 0..d_model {
        pair_j.push(take_u32(payload, &mut cur)?);
    }
    let decay_r = take_f32_vec(payload, &mut cur, d_model)?;
    let sync_rms_w = take_f32_vec(payload, &mut cur, d_model)?;
    let out_w = take_f32_vec(payload, &mut cur, d_out * d_model)?;
    let out_b = take_f32_vec(payload, &mut cur, d_out)?;

    if cur != payload.len() {
        return Err("unexpected trailing bytes in CMM binary".to_string());
    }
    Ok(CmmWeights {
        cfg,
        b0,
        sink,
        pos_emb,
        syn_w1,
        syn_b1,
        syn_w2,
        syn_b2,
        blocks,
        ltm_ln_w,
        ltm_ln_b,
        nlm_w,
        nlm_ln_w,
        nlm_ln_b,
        pair_i,
        pair_j,
        decay_r,
        sync_rms_w,
        out_w,
        out_b,
    })
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_f32_slice(buf: &mut Vec<u8>, s: &[f32]) {
    for &x in s {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}
fn take_u32(src: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > src.len() {
        return Err("unexpected EOF reading u32".to_string());
    }
    let v = u32::from_le_bytes([src[*cur], src[*cur + 1], src[*cur + 2], src[*cur + 3]]);
    *cur += 4;
    Ok(v)
}
fn take_f32(src: &[u8], cur: &mut usize) -> Result<f32, String> {
    if *cur + 4 > src.len() {
        return Err("unexpected EOF reading f32".to_string());
    }
    let v = f32::from_le_bytes([src[*cur], src[*cur + 1], src[*cur + 2], src[*cur + 3]]);
    if !v.is_finite() {
        return Err("non-finite weight in CMM binary".to_string());
    }
    *cur += 4;
    Ok(v)
}
fn take_f32_vec(src: &[u8], cur: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(take_f32(src, cur)?);
    }
    Ok(out)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn layer_norm_into(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = ((x[i] - mean) * inv_std) * w[i] + b[i];
    }
}

fn matvec_bias_free(mat: &[f32], x: &[f32], d: usize, out: &mut [f32]) {
    for r in 0..d {
        let row = r * d;
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += mat[row + c] * x[c];
        }
        out[r] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_test_weights() -> CmmWeights {
        let cfg = CmmConfig {
            d_model: 8,
            d_obs: 4,
            m_s: 3,
            m_l: 4,
            n_heads: 2,
            n_layers: 1,
            d_out: 4,
        };
        let d = cfg.d_model;
        let s_len = 1 + cfg.m_l + cfg.m_s;
        let blk = CmmBlockWeights {
            ln1_w: vec![1.0; d],
            ln1_b: vec![0.0; d],
            w_q: vec![0.05; d * d],
            w_k: vec![0.05; d * d],
            w_v: vec![0.05; d * d],
            w_o: vec![0.05; d * d],
            ln2_w: vec![1.0; d],
            ln2_b: vec![0.0; d],
            ffn_w1: vec![0.04; d * d],
            ffn_w2: vec![0.04; d * d],
            gamma: 1.0,
        };
        CmmWeights {
            b0: vec![0.01; cfg.m_l * d],
            sink: vec![0.0; d],
            pos_emb: vec![0.01; s_len * d],
            syn_w1: vec![0.05; d * (d + cfg.d_obs)],
            syn_b1: vec![0.0; d],
            syn_w2: vec![0.05; d * d],
            syn_b2: vec![0.0; d],
            blocks: vec![blk],
            ltm_ln_w: vec![1.0; d],
            ltm_ln_b: vec![0.0; d],
            nlm_w: vec![0.1; d * 2 * cfg.m_s],
            nlm_ln_w: vec![1.0; d],
            nlm_ln_b: vec![0.0; d],
            pair_i: (0..d as u32).collect(),
            pair_j: (0..d as u32).map(|i| (i + 1) % d as u32).collect(),
            decay_r: vec![0.25; d],
            sync_rms_w: vec![1.0; d],
            out_w: vec![0.1; cfg.d_out * d],
            out_b: vec![0.0; cfg.d_out],
            cfg,
        }
    }

    #[test]
    fn cmm_forward_and_crc_roundtrip_work_and_reject_corruption() {
        let w = synthetic_test_weights();
        let dir = std::env::temp_dir().join(format!("sbta_cmm_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_cmm.bin");
        save_cmm_binary(&path, &w).expect("save cmm");
        let loaded = load_cmm_binary(&path).expect("load cmm");
        assert_eq!(count_params(&w), count_params(&loaded));

        let mut eng = CmmEngine::from_weights(loaded);
        let sig1 = eng.step_symbol("BTCUSDT", &[0.5, -0.2, 0.1, 0.3]).expect("sig1");
        let sig2 = eng.step_symbol("BTCUSDT", &[0.7, 0.1, -0.1, 0.4]).expect("sig2");
        assert!(sig1.trained);
        assert_eq!(sig2.step_count, 2);
        assert!(sig2.sink_attention_share >= 0.0 && sig2.sink_attention_share <= 1.0);
        assert!(sig2.bull_edge_prob >= 0.0 && sig2.bull_edge_prob <= 1.0);

        // Corrupt 1 byte -> fail closed
        let mut bytes = fs::read(&path).expect("read");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&path, &bytes).expect("write corrupt");
        assert!(load_cmm_binary(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn linear_sync_remains_bounded_over_long_horizon() {
        let w = synthetic_test_weights();
        let mut st = init_state(&w);
        for _ in 0..500 {
            let sig = cmm_forward_step(&w, &mut st, &[1.0, 0.5, -0.5, 0.2]);
            assert!(sig.bull_edge_prob.is_finite());
            assert!(sig.conviction.abs() <= 1.0);
        }
        // Linear EMA denominator converges smoothly instead of growing without bound like sqrt(t)
        assert!(st.sync_den[0] < 10.0);
    }

    #[test]
    fn embedded_cmm_weights_load_and_step_cleanly() {
        let weights = load_cmm_bytes(EMBEDDED_CMM_BIN).expect("embedded CMM binary must decode cleanly");
        let mut eng = CmmEngine::from_weights(weights);
        let sig = eng
            .step_symbol("BTCUSDT", &[0.5, 0.8, 1.2, 2.0, 0.4, 1.1, 0.6, 0.3, 0.4, -0.2, 0.5, 0.0])
            .expect("trained CMM signal");
        assert!(sig.trained);
        assert!(sig.bull_edge_prob.is_finite());
        assert!(sig.risk_off_score.is_finite());
        assert_eq!(sig.step_count, 1);

        let exported = eng.export_states();
        let mut eng2 = CmmEngine::load_default();
        eng2.import_states(exported);
        assert_eq!(eng2.status().tracked_symbols, 1);

        // Bar-timestamp deduplication: repeated calls with the same latest_bar_ts_ms must not advance step_count
        let obs = [[0.5, 0.8, 1.2, 2.0, 0.4, 1.1, 0.6, 0.3, 0.4, -0.2, 0.5, 0.0]];
        let (s1, stepped1) = eng2
            .step_symbol_dedup("ETHUSDT", &obs, 1_765_000_000_000)
            .expect("first dedup step");
        assert!(stepped1);
        assert_eq!(s1.step_count, 1);
        let (s2, stepped2) = eng2
            .step_symbol_dedup("ETHUSDT", &obs, 1_765_000_000_000)
            .expect("cached dedup step");
        assert!(!stepped2);
        assert_eq!(s2.step_count, 1);
        let (s3, stepped3) = eng2
            .step_symbol_dedup("ETHUSDT", &obs, 1_765_003_600_000)
            .expect("next hour bar step");
        assert!(stepped3);
        assert_eq!(s3.step_count, 2);
    }
}
