#![forbid(unsafe_code)]

use sbta_app::aras_core::{
    decode_aras_core_binary, load_aras_core_with_fallback, ArasCoreRecurrentState,
};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: verify-aras-core <path-to-ARASCOR1.bin>");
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
        "OK ARASCOR1 verified: bytes={} params={} gen={} trained={} samples={} vicreg={:.4} brier24={:.4} val_sharpe={:.3} lambda_dd={:.2} tau_tilt={:.2} band={:.3} fallback={} sample_p_dd24={:.4} sample_q50_24h={:.5}",
        raw.len(),
        w.param_count(),
        w.generation,
        w.is_trained,
        w.trained_samples,
        w.train_vicreg_loss,
        w.val_brier_dd24,
        w.val_sharpe,
        w.algorithm.lambda_dd,
        w.algorithm.tau_tilt,
        w.algorithm.rebalance_band,
        used_fallback,
        pred.drawdown_hazard.p_dd_24h,
        pred.quantiles.q50_24h
    );
}
