#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use sbta_app::binance::{
    fetch_spot_klines_1h_paginated, fetch_spot_klines_interval_before, CandlePoint,
};
use sbta_app::jepa_core::{
    default_live_jepa_path, save_jepa_atomic, verify_shadow_and_promote_multiscale, JepaWeights,
    MultiScaleTrainSeries,
};

const HALAL_TRAIN_PAIRS: &[&str] = &[
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "HBARUSDT",
];

#[tokio::main]
async fn main() {
    let t0 = Instant::now();
    let target_bars: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2400)
        .clamp(600, 4000);
    let epochs: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(24)
        .clamp(6, 80);

    println!(
        "[sbta-train-jepa] Fetching up to {} real 1h Binance Spot bars across {} Halal pairs...",
        target_bars,
        HALAL_TRAIN_PAIRS.len()
    );

    let mut panel: Vec<(String, Vec<CandlePoint>)> = Vec::new();
    let mut btc_bars: Vec<CandlePoint> = Vec::new();
    for &sym in HALAL_TRAIN_PAIRS {
        let bars = fetch_spot_klines_1h_paginated(sym, target_bars).await;
        println!("  - {:<10}: {} bars fetched", sym, bars.len());
        if sym == "BTCUSDT" {
            btc_bars = bars.clone();
        }
        if bars.len() >= 400 {
            panel.push((sym.to_string(), bars));
        }
    }

    if btc_bars.len() < 400 || panel.len() < 4 {
        eprintln!(
            "[sbta-train-jepa] ERROR: insufficient Binance Spot history (btc={}, pairs={}).",
            btc_bars.len(),
            panel.len()
        );
        std::process::exit(2);
    }

    // Align all series to the same trailing bar count so cross-pair indices match chronologically.
    let min_len = panel
        .iter()
        .map(|(_, b)| b.len())
        .min()
        .unwrap_or(0)
        .min(btc_bars.len());
    let btc_aligned = btc_bars[btc_bars.len() - min_len..].to_vec();
    let panel_aligned: Vec<(String, Vec<CandlePoint>)> = panel
        .into_iter()
        .map(|(s, b)| {
            let start = b.len() - min_len;
            (s, b[start..].to_vec())
        })
        .collect();

    let train_end = ((min_len as f64) * 0.68).round() as usize;
    let train_end_ts_ms = btc_aligned[train_end.saturating_sub(1)].ts_ms;
    let ckpt_indices = [
        (train_end / 4).max(60),
        (train_end / 2).max(60),
        ((train_end * 3) / 4).max(60),
        train_end.saturating_sub(1),
    ];
    let ckpt_ts: [i64; 4] = [
        btc_aligned[ckpt_indices[0]].ts_ms,
        btc_aligned[ckpt_indices[1]].ts_ms,
        btc_aligned[ckpt_indices[2]].ts_ms,
        btc_aligned[ckpt_indices[3]].ts_ms,
    ];
    println!(
        "[sbta-train-jepa] Fetching causally-clamped multi-regime 1s, 1m (4 checkpoints), and 1d streams (endTime <= {} — zero holdout leak)...",
        train_end_ts_ms
    );
    let mut aux_multiscale: Vec<MultiScaleTrainSeries> = Vec::new();
    for (sym, _) in &panel_aligned {
        let (s1_a, s1_b, s1_c, s1_d, m1_a, m1_b, m1_c, m1_d, b1d) = tokio::join!(
            fetch_spot_klines_interval_before(sym, "1s", 250, Some(ckpt_ts[0]), false),
            fetch_spot_klines_interval_before(sym, "1s", 250, Some(ckpt_ts[1]), false),
            fetch_spot_klines_interval_before(sym, "1s", 250, Some(ckpt_ts[2]), false),
            fetch_spot_klines_interval_before(sym, "1s", 250, Some(ckpt_ts[3]), false),
            fetch_spot_klines_interval_before(sym, "1m", 250, Some(ckpt_ts[0]), false),
            fetch_spot_klines_interval_before(sym, "1m", 250, Some(ckpt_ts[1]), false),
            fetch_spot_klines_interval_before(sym, "1m", 250, Some(ckpt_ts[2]), false),
            fetch_spot_klines_interval_before(sym, "1m", 250, Some(ckpt_ts[3]), false),
            fetch_spot_klines_interval_before(sym, "1d", 400, Some(train_end_ts_ms), false),
        );
        let mut b1s = Vec::with_capacity(1000);
        b1s.extend(s1_a);
        b1s.extend(s1_b);
        b1s.extend(s1_c);
        b1s.extend(s1_d);
        let mut b1m = Vec::with_capacity(1000);
        b1m.extend(m1_a);
        b1m.extend(m1_b);
        b1m.extend(m1_c);
        b1m.extend(m1_d);
        println!(
            "  - {:<10}: 1s={} bars, 1m={} bars, 1d={} bars",
            sym,
            b1s.len(),
            b1m.len(),
            b1d.len()
        );
        aux_multiscale.push(MultiScaleTrainSeries {
            symbol: sym.clone(),
            bars_1s: b1s,
            bars_1m: b1m,
            bars_1d: b1d,
        });
    }

    println!(
        "[sbta-train-jepa] Aligned {} Halal pairs x {} chronological 1h bars (~{:.1} days) + 1s/1m/1d streams. Running continuous-horizon [1s..4w] JEPA training ({} epochs) + 5-Judge Sealed Holdout Falsifier...",
        panel_aligned.len(),
        min_len,
        (min_len as f64) / 24.0,
        epochs
    );

    let incumbent = JepaWeights::new_initialized(0xA11_2026_02);
    let (promoted_weights, _hyps, report) = verify_shadow_and_promote_multiscale(
        &incumbent,
        &panel_aligned,
        &btc_aligned,
        &aux_multiscale,
        &[],
        &[],
        &[],
        epochs,
        2.5e-3,
    );

    println!("\n=== Aras JEPA-Core v1 Sealed Holdout 5-Judge Report ===");
    println!("  Elapsed             : {:.2}s", t0.elapsed().as_secs_f64());
    println!("  Promoted            : {}", report.promoted);
    println!("  Generation          : {}", report.generation);
    println!(
        "  Judges (J1..J5)     : J1(OOS)={} J2(Alpha)={} J3(Null)={} J4(Pairs)={} J5(Lesion)={}",
        report.judge1_oos_beats_incumbent,
        report.judge2_positive_skill_alpha,
        report.judge3_null_control_passed,
        report.judge4_cross_pair_invariant,
        report.judge5_lesion_verified
    );
    println!(
        "  Sealed OOS Net      : {:+} bps (incumbent {:+} bps, passive B&H {:+} bps)",
        report.oos_net_bps, report.incumbent_oos_bps, report.passive_bh_bps
    );
    println!("  Skill Alpha (no-BTC): {:+} bps", report.skill_alpha_bps);
    println!("  Holm-Bonferroni p   : {:.4}", report.p_holm);
    println!("  Cross-Pair Hold-Up  : {:.1}%", report.pairs_improved_pct);
    println!(
        "  Latent JEPA MSE     : {:.5} -> {:.5}",
        report.latent_mse_before, report.latent_mse_after
    );
    println!("  Summary             : {}", report.summary_note);

    if !report.promoted {
        eprintln!(
            "\n[sbta-train-jepa] FAILED 5-Judge gate. Refusing to write unverified weights."
        );
        std::process::exit(1);
    }

    let asset_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/aras-jepa-v1.bin");
    if let Err(err) = save_jepa_atomic(&promoted_weights, &asset_path) {
        eprintln!(
            "[sbta-train-jepa] ERROR writing {}: {}",
            asset_path.display(),
            err
        );
        std::process::exit(3);
    }
    let live_path = default_live_jepa_path();
    if let Err(err) = save_jepa_atomic(&promoted_weights, &live_path) {
        eprintln!(
            "[sbta-train-jepa] ERROR writing {}: {}",
            live_path.display(),
            err
        );
        std::process::exit(4);
    }

    let bytes_len = std::fs::metadata(&asset_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "\n[sbta-train-jepa] SUCCESS: saved {} bytes (CRC32C SBTAJEP1) to:\n  - {}\n  - {}",
        bytes_len,
        asset_path.display(),
        live_path.display()
    );
}
