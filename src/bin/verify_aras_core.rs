#![forbid(unsafe_code)]

use sbta_app::aras_core::{
    decode_aras_core_binary, load_aras_core_with_fallback, ArasCoreEngine, ArasCoreRecurrentState,
    HardRiskConstraints,
};
use sbta_features::Bar;
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;

#[derive(Debug, Deserialize)]
struct JsonBar {
    ts_ms: i64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
}

struct SimStats {
    label: String,
    total_ret_pct: f64,
    max_dd_pct: f64,
    sharpe: f64,
    trades: usize,
    fee_drag_pct: f64,
    avg_invested_pct: f64,
    final_pi: [f64; 5],
    expert_eq: [f64; 5],
    cal_brier_gain: f64,
    epi_count: usize,
    epi_trust: f64,
    ret_gain: f64,
}

fn simulate_aras_core(
    label: &str,
    weights_path: &Path,
    series: &HashMap<String, Vec<Bar>>,
    start_bar: usize,
    end_bar: usize,
    fee_rt_bps: f64,
) -> SimStats {
    let raw_w = fs::read(weights_path).unwrap_or_else(|e| {
        eprintln!("read weights failed: {e}");
        process::exit(1);
    });
    let weights = decode_aras_core_binary(&raw_w).unwrap_or_else(|e| {
        eprintln!("decode weights failed: {e}");
        process::exit(1);
    });
    let mut eng = ArasCoreEngine::from_weights(weights, None, Some(weights_path.to_path_buf()), false);
    let mut syms: Vec<String> = series.keys().cloned().collect();
    syms.sort();
    let max_len = syms
        .iter()
        .filter_map(|s| series.get(s).map(Vec::len))
        .min()
        .unwrap_or(0);
    let hi = end_bar.min(max_len);
    let lo = start_bar.min(hi);
    assert!(lo >= 540 && hi > lo + 24, "insufficient bars for causal warmup");

    // Causal warmup using strictly bars [0..lo] with 0 holdings
    let mut warm_map: HashMap<String, Vec<Bar>> = HashMap::new();
    for s in &syms {
        warm_map.insert(s.clone(), series[s][..lo].to_vec());
    }
    let zero_w: HashMap<String, f64> = syms.iter().map(|s| (s.clone(), 0.0)).collect();
    let constraints = HardRiskConstraints {
        max_coin_pct: 0.25,
        user_reserve_floor: 0.20,
        daily_loss_stop_hit: false,
        drawdown_pause_hit: false,
        fee_bps_roundtrip: fee_rt_bps,
        total_equity_usd: 10_000.0,
        min_order_usd: 15.0,
    };
    let _ = eng.step_and_allocate_with_eligibility(&warm_map, &zero_w, 1.0, &constraints, None, None, None);

    let mut equity = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    let mut weights: HashMap<String, f64> = zero_w;
    let mut prev_close: HashMap<String, f64> = syms
        .iter()
        .map(|s| (s.clone(), series[s][lo - 1].close))
        .collect();
    let mut rets: Vec<f64> = Vec::with_capacity(hi - lo);
    let mut trades = 0usize;
    let mut total_fee = 0.0f64;
    let mut inv_sum = 0.0f64;
    let one_way_cost = (fee_rt_bps * 0.5 + 2.0) / 10_000.0; // 10 bps fee + 2 bps slippage each way

    for t in lo..hi {
        // Realize t-1 -> t return from weights held BEFORE bar t close
        let mut bar_ret = 0.0;
        let mut inv_w = 0.0;
        let mut step_map: HashMap<String, Vec<Bar>> = HashMap::new();
        for s in &syms {
            let b = series[s][t];
            let pc = prev_close[s];
            let w = *weights.get(s).unwrap_or(&0.0);
            if w > 1e-6 && pc > 0.0 {
                bar_ret += w * ((b.close / pc) - 1.0);
                inv_w += w;
            }
            prev_close.insert(s.clone(), b.close);
            step_map.insert(s.clone(), vec![b]);
        }
        inv_sum += inv_w;
        equity *= (1.0 + bar_ret).max(0.01);

        // Now step Aras Core causally with bar t close
        let c_t = HardRiskConstraints {
            total_equity_usd: 10_000.0 * equity,
            ..constraints
        };
        let free_cash = (1.0 - inv_w).clamp(0.0, 1.0);
        let dec = eng.step_and_allocate_with_eligibility(&step_map, &weights, free_cash, &c_t, None, None, None);

        let mut bar_turn = 0.0;
        for d in &dec.decisions {
            if d.should_trade {
                let prev_w = *weights.get(&d.symbol).unwrap_or(&0.0);
                let delta = (d.executable_weight - prev_w).abs();
                if delta > 1e-4 {
                    trades += 1;
                    bar_turn += delta;
                    weights.insert(d.symbol.clone(), d.executable_weight);
                }
            }
        }
        let fee_hit = bar_turn * one_way_cost;
        total_fee += fee_hit;
        equity *= (1.0 - fee_hit).max(0.01);
        let net_bar_ret = bar_ret - fee_hit;
        rets.push(net_bar_ret);
        if equity > peak {
            peak = equity;
        }
        let dd = (1.0 - equity / peak).max(0.0);
        if dd > max_dd {
            max_dd = dd;
        }
    }

    let n = rets.len().max(1) as f64;
    let mean = rets.iter().sum::<f64>() / n;
    let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    let sd = var.sqrt();
    let sharpe = if sd > 1e-9 {
        (mean / sd) * (8760.0_f64).sqrt()
    } else {
        0.0
    };
    let st = eng.status_view();
    SimStats {
        label: label.to_string(),
        total_ret_pct: (equity - 1.0) * 100.0,
        max_dd_pct: max_dd * 100.0,
        sharpe,
        trades,
        fee_drag_pct: total_fee * 100.0,
        avg_invested_pct: (inv_sum / n) * 100.0,
        final_pi: st.online_stance_weights,
        expert_eq: eng.online_meta.expert_equity,
        cal_brier_gain: st.online_cal_brier_gain_pct,
        epi_count: st.episodic_memory_count,
        epi_trust: st.episodic_trust_pct,
        ret_gain: st.online_ret_mse_gain_pct,
    }
}

fn simulate_passive_ew(series: &HashMap<String, Vec<Bar>>, start_bar: usize, end_bar: usize) -> (f64, f64) {
    let syms: Vec<&String> = series.keys().collect();
    let max_len = syms.iter().map(|s| series[*s].len()).min().unwrap_or(0);
    let hi = end_bar.min(max_len);
    let lo = start_bar.min(hi);
    let mut eq = 1.0;
    let mut pk = 1.0;
    let mut mdd = 0.0;
    for t in lo..hi {
        let mut r = 0.0;
        for s in &syms {
            let c0 = series[*s][t - 1].close;
            let c1 = series[*s][t].close;
            if c0 > 0.0 {
                r += (c1 / c0 - 1.0) / (syms.len() as f64);
            }
        }
        eq *= (1.0 + r).max(0.01);
        if eq > pk {
            pk = eq;
        }
        let dd = (1.0 - eq / pk).max(0.0);
        if dd > mdd {
            mdd = dd;
        }
    }
    ((eq - 1.0) * 100.0, mdd * 100.0)
}

fn make_random_walk_null(series: &HashMap<String, Vec<Bar>>, seed: u64) -> HashMap<String, Vec<Bar>> {
    // Deterministic xorshift64* zero-drift GBM null control matched to real volatility
    let mut state = seed.max(1);
    let mut next_u = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut out = HashMap::new();
    let mut syms: Vec<String> = series.keys().cloned().collect();
    syms.sort();
    for s in syms {
        let orig = &series[&s];
        let mut bars = Vec::with_capacity(orig.len());
        let mut px = 100.0f64;
        for b in orig {
            let u1 = next_u().max(1e-9);
            let u2 = next_u();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let ret = 0.008 * z;
            let open = px;
            px = (px * (1.0 + ret)).max(1.0);
            let hi = open.max(px) * (1.0 + 0.0025 * next_u());
            let lo = open.min(px) * (1.0 - 0.0025 * next_u());
            bars.push(Bar {
                open_time_ms: b.open_time_ms,
                open,
                high: hi,
                low: lo,
                close: px,
                volume: b.volume.max(1000.0),
            });
        }
        out.insert(s, bars);
    }
    out
}

fn run_benchmark(weights_path: &Path, json_path: &Path) {
    let raw = fs::read_to_string(json_path).unwrap_or_else(|e| {
        eprintln!("read candles json failed: {e}");
        process::exit(1);
    });
    let parsed: HashMap<String, Vec<JsonBar>> = serde_json::from_str(&raw).unwrap_or_else(|e| {
        eprintln!("parse candles json failed: {e}");
        process::exit(1);
    });
    let series: HashMap<String, Vec<Bar>> = parsed
        .into_iter()
        .map(|(k, v)| {
            (
                k,
                v.into_iter()
                    .map(|b| Bar {
                        open_time_ms: b.ts_ms,
                        open: b.open,
                        high: b.high,
                        low: b.low,
                        close: b.close,
                        volume: b.volume,
                    })
                    .collect(),
            )
        })
        .collect();
    let n_bars = series.values().map(Vec::len).min().unwrap_or(0);
    println!("=== ARAS CORE REAL-MARKET BENCHMARK ({} coins x {} 1h bars) ===", series.len(), n_bars);
    let windows = [
        ("FULL_5.5MO (540..4000)", 540, n_bars),
        ("W1_EARLY   (540..1700)", 540, 1700),
        ("W2_MID     (1700..2850)", 1700, 2850),
        ("W3_CRASH+BOUNCE (2850..4000)", 2850, n_bars),
        ("W4_LAST_7D (3832..4000)", n_bars.saturating_sub(168), n_bars),
    ];
    for (name, lo, hi) in windows {
        let (pw_ret, pw_dd) = simulate_passive_ew(&series, lo, hi);
        let st = simulate_aras_core(name, weights_path, &series, lo, hi, 20.0);
        println!(
            "{:28} | Aras: {:+6.2}% (DD {:5.2}%, Sh {:+5.2}, tr={:3}, inv={:4.1}%, fee={:.2}%, brier={:+.1}%, epi={}/{:.0}%, retG={:+.1}%, pi=[{:.2},{:.2},{:.2},{:.2},{:.2}], eq=[{:.3},{:.3},{:.3},{:.3},{:.3}]) | EW Passive: {:+6.2}% (DD {:5.2}%)",
            st.label,
            st.total_ret_pct,
            st.max_dd_pct,
            st.sharpe,
            st.trades,
            st.avg_invested_pct,
            st.fee_drag_pct,
            st.cal_brier_gain,
            st.epi_count,
            st.epi_trust,
            st.ret_gain,
            st.final_pi[0], st.final_pi[1], st.final_pi[2], st.final_pi[3], st.final_pi[4],
            st.expert_eq[0], st.expert_eq[1], st.expert_eq[2], st.expert_eq[3], st.expert_eq[4],
            pw_ret,
            pw_dd
        );
    }
    // 5-seed zero-drift random-walk null control
    let mut null_rets = Vec::new();
    let mut null_dds = Vec::new();
    let mut null_trades = Vec::new();
    for seed in [101u64, 202, 303, 404, 505] {
        let rw = make_random_walk_null(&series, seed);
        let st = simulate_aras_core("NULL", weights_path, &rw, 540, 2000, 20.0);
        null_rets.push(st.total_ret_pct);
        null_dds.push(st.max_dd_pct);
        null_trades.push(st.trades);
    }
    let avg_r = null_rets.iter().sum::<f64>() / null_rets.len() as f64;
    let avg_dd = null_dds.iter().sum::<f64>() / null_dds.len() as f64;
    let avg_tr = null_trades.iter().sum::<usize>() as f64 / null_trades.len() as f64;
    println!(
        "NULL_5SEED_RANDOM_WALK       | avg_ret={:+.2}% avg_dd={:.2}% avg_trades={:.1}",
        avg_r, avg_dd, avg_tr
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 4 && args[1] == "--bench" {
        run_benchmark(Path::new(&args[2]), Path::new(&args[3]));
        return;
    }
    if args.len() < 2 {
        eprintln!("Usage: verify-aras-core <path-to-ARASCOR1.bin> | --bench <ARASCOR1.bin> <candles.json>");
        process::exit(2);
    }
    let path = Path::new(&args[1]);
    let raw = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("FAIL: could not read {}: {e}", path.display());
            process::exit(1);
        }
    };
    let w = match decode_aras_core_binary(&raw) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("FAIL: decode_aras_core_binary rejected {}: {e}", path.display());
            process::exit(1);
        }
    };
    let (_loaded, used_fallback) = match load_aras_core_with_fallback(path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAIL: load_aras_core_with_fallback error: {e}");
            process::exit(1);
        }
    };
    let mut state = ArasCoreRecurrentState::new(&w.cfg);
    let zeros = vec![0.0f64; w.cfg.d_in];
    let pred = match w.forward_step(&zeros, &mut state) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL: forward_step error: {e}");
            process::exit(1);
        }
    };
    println!(
        "OK ARASCOR1 v{} verified: bytes={} params={} d_in={} d_latent={} gen={} trained={} samples={} vicreg={:.4} brier24={:.4} val_sharpe={:.3} lambda_dd={:.2} top_k={} trend_floor={:.2} cadence={}h band={:.3} fallback={} steps_used={} trace_len={} sample_p_dd24={:.4} sample_p_dd7d={:.4} sample_p_cont={:.4} sample_q50_7d={:.5}",
        w.model_version,
        raw.len(),
        w.param_count(),
        w.cfg.d_in,
        w.cfg.d_latent,
        w.generation,
        w.is_trained,
        w.trained_samples,
        w.train_vicreg_loss,
        w.val_brier_dd24,
        w.val_sharpe,
        w.algorithm.lambda_dd,
        w.algorithm.top_k,
        w.algorithm.trend_floor,
        w.algorithm.rebalance_cadence_h,
        w.algorithm.rebalance_band,
        used_fallback,
        pred.reasoning_steps_used,
        pred.step_trace.len(),
        pred.drawdown_hazard.p_dd_24h,
        pred.drawdown_hazard.p_dd_7d,
        pred.trend_continuation_prob,
        pred.quantiles.q50_7d
    );
}
