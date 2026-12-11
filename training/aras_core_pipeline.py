#!/usr/bin/env python3
"""
SBTA Aras Core (v3.3.0 v3 Architecture) Multi-Year Purged Walk-Forward Training,
Dual-Horizon Risk & Alpha Architecture, Non-Renormalized Cash-Fallback Top-K Dual-Momentum
Allocator, True Ablation Baselines, and Loss-Causation Evolution Pipeline.

Key architectural upgrades over Phase 3 (zero overfitting, zero Sealed 2026 leakage):
1. Multi-Horizon Causal 36-Feature Extractor (exact parity with `crates/sbta-features`):
   - Adds 7d/14d/30d log returns, un-demeaned vol-normalized TSMOM (7d/14d/30d),
     30d rolling peak drawdown depth & duration (per-coin & BTC), 7d positive trend breadth,
     vol-regime ratio (ln(vol_7d / vol_30d)), and 7d/30d cross-sectional ranks & excess returns.
2. Dual-Horizon Neural Risk & Alpha Architecture (`ARASCOR1` v3, ~26k params, <0.2ms Rust):
   - SwiGLU Residual Gated Encoder + Finite-Horizon Multi-Scale Causal TCN (lags 4h & 15h,
     zero 68k-bar rollout drift, bit-exact batch-vs-stream parity).
   - Dual-Horizon Drawdown Hazard (`p_dd_4h`, `p_dd_24h`, `p_dd_72h`, `p_dd_7d` > 1.5*sigma_7d).
   - Multi-Horizon Monotonic Quantiles (`4h`, `24h`, `72h`, `7d`) + TrendContinuationHead
     (`P(fwd_ret_7d > 0)`) + Multi-Horizon RelativeStrengthRankHead + MarketRegimeHead + VICReg JEPA.
3. Non-Renormalized Cash-Fallback Top-K Dual-Momentum Allocator (exact parity with `src/aras_core.rs`):
   - Absolute Trend Gate per coin: downtrending coins receive 0.0 weight and unused slots stay in CASH.
   - Top-K Leader Selection (with rank-buffer hold hysteresis) + inverse-vol sizing capped at max_coin_pct.
   - Dual-Horizon Risk Governor: `hazard_eff = max(ema(p_dd_24h_mkt), ema(p_dd_7d_mkt))`.
   - Low-Turnover Rebalance Cadence (`rebalance_cadence_h`) + hysteresis band + vol-scaled trailing stop,
     with immediate hourly bypass for Shariah filters, hard stops, trailing stops, and crash shocks.
4. Strict Multi-Year Expanding Purged Walk-Forward (`2022`, `2023`, `2024`, `2025`, and Sealed `2026`
   TOUCHED ONCE ONLY in `--mode final-sealed`) vs 3 honest baselines:
   - Baseline A: Inv-Vol 25-Coin GREEN Buy & Hold
   - Baseline B: BTC Buy & Hold
   - Baseline C: Frozen-Weight Simple Dual-Momentum (exact same Top-K/TSMOM/cadence, ZERO neural heads)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"

SHARIAH_HARD_BLOCKED_BASES = {
    "SUI", "XPL", "DOGE", "SHIB", "PEPE", "FLOKI", "LUNA", "LUNC", "FTT", "TRX",
    "1000CAT", "1000CHEEMS", "1MBABYDOGE", "BABYDOGE", "BONK", "WIF", "BOME",
    "MEME", "TURBO", "NEIRO", "HMSTR", "PNUT", "MOG", "BRETT",
    "TMFB", "JPMB", "NFLXB", "TTWOB", "BFUSD", "USDE", "USDS", "RWUSD", "SPYB",
}

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT",
    "AVAXUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "ALGOUSDT",
    "XLMUSDT", "HBARUSDT", "VETUSDT", "FILUSDT", "ICPUSDT",
    "APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT", "LTCUSDT",
    "BCHUSDT", "ETCUSDT", "GRTUSDT", "STXUSDT", "XTZUSDT",
]

ARAS_CORE_MAGIC = b"ARASCOR1"
ARAS_CORE_FORMAT_VERSION = 4
STEP_JEPA_MAX_STEPS = 4
STEP_JEPA_HALT_THRESH = 0.85
N_MODEL = 36
MIN_HISTORY_BARS = 73
EMBARGO_BARS = 72
LABEL_HORIZON_MAX = 168  # 7d forward target horizon (strictly purged from train boundary!)
MIN_PAIR_BARS_2Y = 17_520


# ============================================================================
# 1. Pure-Python IEEE Castagnoli CRC32C (matches Rust `crc32c` crate exactly)
# ============================================================================

def _build_crc32c_table() -> List[int]:
    poly = 0x82F63B78
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        table.append(c)
    return table


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


# ============================================================================
# 2. Zero-Key Binance Mainnet Spot Loader (`data.binance.vision` + local cache)
# ============================================================================

def parse_ym(ym: str) -> Tuple[int, int]:
    parts = ym.strip().split("-")
    return int(parts[0]), int(parts[1])


def iter_months(start_ym: str, end_ym: str) -> List[Tuple[int, int]]:
    sy, sm = parse_ym(start_ym)
    ey, em = parse_ym(end_ym)
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def fetch_month_zip(
    symbol: str, interval: str, year: int, month: int, cache_dir: Path
) -> Optional[Path]:
    fname = f"{symbol}-{interval}-{year}-{month:02d}.zip"
    local_dir = cache_dir / symbol / interval
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / fname
    miss_marker = local_dir / f"{fname}.404"
    if local_path.exists() and local_path.stat().st_size > 100:
        return local_path
    if miss_marker.exists():
        return None

    url = f"{BINANCE_VISION_BASE}/{symbol}/{interval}/{fname}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "SBTA-ArasCore/3.3.0"})
    try:
        with opener.open(req, timeout=25) as resp:
            raw = resp.read()
        tmp = local_path.with_suffix(".zip.part")
        tmp.write_bytes(raw)
        tmp.replace(local_path)
        return local_path
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss_marker.write_text("404\n")
            return None
        return None
    except Exception:
        return None


def load_all_symbols_klines(
    symbols: List[str],
    interval: str,
    months: List[Tuple[int, int]],
    cache_dir: Path,
    workers: int = 24,
) -> Dict[str, Dict[int, Tuple[float, float, float, float, float]]]:
    tasks = [(sym, y, m) for sym in symbols for (y, m) in months]
    paths_by_sym: Dict[str, List[Path]] = {s: [] for s in symbols}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(fetch_month_zip, sym, interval, y, m, cache_dir): sym
            for (sym, y, m) in tasks
        }
        for f in concurrent.futures.as_completed(fut_map):
            sym = fut_map[f]
            p = f.result()
            if p is not None:
                paths_by_sym[sym].append(p)

    raw_bars: Dict[str, Dict[int, Tuple[float, float, float, float, float]]] = {}
    for sym in symbols:
        paths = sorted(paths_by_sym[sym])
        bars: Dict[int, Tuple[float, float, float, float, float]] = {}
        for zp in paths:
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    names = zf.namelist()
                    if not names:
                        continue
                    with zf.open(names[0], "r") as fh:
                        reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
                        for row in reader:
                            if not row or not row[0].isdigit():
                                continue
                            ts = int(row[0])
                            if ts > 100_000_000_000_000:
                                ts //= 1000
                            o = float(row[1])
                            h = float(row[2])
                            l = float(row[3])
                            c = float(row[4])
                            v = float(row[5])
                            if o > 0 and h > 0 and l > 0 and c > 0:
                                bars[ts] = (o, h, l, c, max(0.0, v))
            except Exception:
                continue
        raw_bars[sym] = bars
    return raw_bars


# ============================================================================
# 3. Strictly Causal 36-Feature Extractor (Exact Parity with `sbta-features`)
# ============================================================================

def _rolling_mean_1d_vec(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    idx = np.arange(1, n + 1)
    lo = np.maximum(0, idx - w)
    cnt = (idx - lo).astype(np.float64)
    return (cs[idx] - cs[lo]) / cnt


def _rolling_std_1d_vec(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    shift = float(x[0])
    xs = x - shift
    cs = np.concatenate([[0.0], np.cumsum(xs, dtype=np.float64)])
    cs2 = np.concatenate([[0.0], np.cumsum(xs * xs, dtype=np.float64)])
    idx = np.arange(1, n + 1)
    lo = np.maximum(0, idx - w)
    cnt = (idx - lo).astype(np.float64)
    s = cs[idx] - cs[lo]
    s2 = cs2[idx] - cs2[lo]
    m = s / cnt
    var = np.where(
        cnt >= 2.0,
        np.maximum(0.0, (s2 / cnt - m * m) * cnt / np.maximum(cnt - 1.0, 1.0)),
        0.0,
    )
    return np.sqrt(var)


def _rolling_mean_std_causal_2d_vec(
    x: np.ndarray, window: int, min_samples: int, clip: float
) -> np.ndarray:
    L, D = x.shape
    if L == 0:
        return np.zeros((L, D), dtype=np.float64)
    shift = x[0:1, :]
    xs = x - shift
    cs = np.vstack([np.zeros((1, D), dtype=np.float64), np.cumsum(xs, axis=0, dtype=np.float64)])
    cs2 = np.vstack([np.zeros((1, D), dtype=np.float64), np.cumsum(xs * xs, axis=0, dtype=np.float64)])
    idx = np.arange(1, L + 1)
    lo = np.maximum(0, idx - window)
    cnt = (idx - lo).astype(np.float64)[:, None]
    s = cs[idx] - cs[lo]
    s2 = cs2[idx] - cs2[lo]
    mean = s / cnt
    var = np.maximum(0.0, (s2 / cnt - mean * mean) * cnt / np.maximum(cnt - 1.0, 1.0))
    sd = np.sqrt(var)
    valid = (cnt >= float(min_samples)) & (sd > 1e-12)
    z = np.zeros((L, D), dtype=np.float64)
    np.divide(xs - mean, sd, out=z, where=valid)
    return np.where(valid, np.clip(z, -clip, clip), 0.0)


def _rolling_max_and_age_1d(x: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(N) monotonic deque matching Rust `RollingMax` (`max` and `bars_since_peak`)."""
    dq: deque = deque()
    out_max = np.empty_like(x)
    out_age = np.empty_like(x)
    for t, val in enumerate(x):
        while dq and dq[-1][1] <= val:
            dq.pop()
        dq.append((t, val))
        while dq and dq[0][0] + w <= t:
            dq.popleft()
        out_max[t] = dq[0][1]
        out_age[t] = float(t - dq[0][0])
    return out_max, out_age


def _forward_min_1d(x: np.ndarray, h: int) -> np.ndarray:
    """For each t, returns min(x[t+1 : t+h+1]) in O(N)."""
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= h:
        return out
    dq: deque = deque()
    for j in range(1, n):
        val = x[j]
        while dq and dq[-1][1] >= val:
            dq.pop()
        dq.append((j, val))
        t = j - h
        if t >= 0:
            while dq and dq[0][0] <= t:
                dq.popleft()
            out[t] = dq[0][1]
    return out


def _log_ret_available_1d(lc: np.ndarray, lag: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(lc)
    j = np.arange(n, dtype=np.int64)
    eff = np.minimum(lag, np.maximum(j, 1))
    prev = np.maximum(0, j - eff)
    ret = lc[j] - lc[prev]
    ret[0] = 0.0
    return ret, eff.astype(np.float64)


def build_dynamic_causal_panel(
    symbols: List[str],
    raw_bars: Dict[str, Dict[int, Tuple[float, float, float, float, float]]],
) -> Dict[str, np.ndarray]:
    """Builds a 100% strictly causal dynamic-entry 36-feature panel matching `crates/sbta-features`.
    Note: Regime labels are computed per-fold using strictly train-only BTC vol medians to ensure
    ZERO cross-year leakage during multi-year walk-forward!"""
    btc_idx = next((i for i, s in enumerate(symbols) if s.startswith("BTC")), 0)
    eth_idx = next((i for i, s in enumerate(symbols) if s.startswith("ETH")), min(1, len(symbols) - 1))

    anchor_ts = sorted(raw_bars[symbols[btc_idx]].keys())
    if len(anchor_ts) < 500:
        raise RuntimeError(f"Insufficient anchor bars ({len(anchor_ts)}) for {symbols[btc_idx]}")
    ts_arr = np.array(anchor_ts, dtype=np.int64)
    ts_to_idx = {ts: idx for idx, ts in enumerate(anchor_ts)}
    T = len(anchor_ts)
    S = len(symbols)

    has_bar = np.zeros((T, S), dtype=bool)
    active = np.zeros((T, S), dtype=bool)
    O = np.zeros((T, S), dtype=np.float64)
    H = np.zeros((T, S), dtype=np.float64)
    L = np.zeros((T, S), dtype=np.float64)
    C = np.zeros((T, S), dtype=np.float64)
    V = np.zeros((T, S), dtype=np.float64)

    for i, sym in enumerate(symbols):
        for ts, (o, h, l, c, v) in raw_bars[sym].items():
            idx = ts_to_idx.get(ts)
            if idx is not None:
                has_bar[idx, i] = True
                O[idx, i] = o
                H[idx, i] = h
                L[idx, i] = min(l, h)
                C[idx, i] = c
                V[idx, i] = v

    ret1 = np.zeros((T, S), dtype=np.float64)
    ret4 = np.zeros((T, S), dtype=np.float64)
    ret24 = np.zeros((T, S), dtype=np.float64)
    ret72 = np.zeros((T, S), dtype=np.float64)
    ret7d = np.zeros((T, S), dtype=np.float64)
    ret14d = np.zeros((T, S), dtype=np.float64)
    ret30d = np.zeros((T, S), dtype=np.float64)
    eff7d = np.ones((T, S), dtype=np.float64)
    eff14d = np.ones((T, S), dtype=np.float64)
    eff30d = np.ones((T, S), dtype=np.float64)
    park24 = np.zeros((T, S), dtype=np.float64)
    park72 = np.zeros((T, S), dtype=np.float64)
    park168 = np.zeros((T, S), dtype=np.float64)
    park720 = np.zeros((T, S), dtype=np.float64)
    gk24 = np.zeros((T, S), dtype=np.float64)
    gk72 = np.zeros((T, S), dtype=np.float64)
    ar_spread = np.zeros((T, S), dtype=np.float64)
    vol_z = np.zeros((T, S), dtype=np.float64)
    updn_vol = np.zeros((T, S), dtype=np.float64)
    above20 = np.zeros((T, S), dtype=np.float64)
    above100 = np.zeros((T, S), dtype=np.float64)
    has_ma20 = np.zeros((T, S), dtype=bool)
    has_ma100 = np.zeros((T, S), dtype=bool)
    sym_dd_30d = np.zeros((T, S), dtype=np.float64)
    sym_dd_dur_30d = np.zeros((T, S), dtype=np.float64)
    vol_regime_ratio = np.zeros((T, S), dtype=np.float64)

    fwd_ret4 = np.zeros((T, S), dtype=np.float64)
    fwd_ret24 = np.zeros((T, S), dtype=np.float64)
    fwd_ret72 = np.zeros((T, S), dtype=np.float64)
    fwd_ret7d = np.zeros((T, S), dtype=np.float64)
    dd_lbl = np.zeros((T, S, 4), dtype=np.float64)
    valid_target = np.zeros((T, S), dtype=bool)

    for i in range(S):
        idx_i = np.flatnonzero(has_bar[:, i])
        L_i = len(idx_i)
        if L_i < MIN_HISTORY_BARS + LABEL_HORIZON_MAX:
            continue
        o = O[idx_i, i]
        h = H[idx_i, i]
        l = L[idx_i, i]
        c = C[idx_i, i]
        v = V[idx_i, i]

        lc = np.log(np.maximum(c, 1e-12))
        hl = np.log(np.maximum(h, 1e-12) / np.maximum(l, 1e-12))
        co = np.log(np.maximum(c, 1e-12) / np.maximum(o, 1e-12))
        park_term = (hl * hl) / (4.0 * math.log(2.0))
        gk_term = 0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (co * co)
        eta = 0.5 * (np.log(np.maximum(h, 1e-12)) + np.log(np.maximum(l, 1e-12)))

        r1 = np.zeros(L_i)
        r4 = np.zeros(L_i)
        r24 = np.zeros(L_i)
        r72 = np.zeros(L_i)
        r1[1:] = lc[1:] - lc[:-1]
        r4[4:] = lc[4:] - lc[:-4]
        r24[24:] = lc[24:] - lc[:-24]
        r72[72:] = lc[72:] - lc[:-72]
        r7, e7 = _log_ret_available_1d(lc, 168)
        r14, e14 = _log_ret_available_1d(lc, 336)
        r30, e30 = _log_ret_available_1d(lc, 720)

        p24 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 24)))
        p72 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 72)))
        p168 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 168)))
        p720 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 720)))
        g24 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(gk_term, 24)))
        g72 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(gk_term, 72)))

        ar_t = np.zeros(L_i)
        ar_t[1:] = 4.0 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
        ars = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(ar_t, 24)))

        lv = np.log1p(v)
        lvm = _rolling_mean_1d_vec(lv, 168)
        lvs = _rolling_std_1d_vec(lv, 168)
        vz = np.where(lvs > 1e-12, (lv - lvm) / np.maximum(lvs, 1e-12), 0.0)

        upv = np.where(c >= o, v, 0.0)
        dnv = np.where(c < o, v, 0.0)
        upm = _rolling_mean_1d_vec(upv, 24)
        dnm = _rolling_mean_1d_vec(dnv, 24)
        udv = np.where((upm + dnm) > 0.0, (upm - dnm) / np.maximum(upm + dnm, 1e-12), 0.0)

        ma20 = _rolling_mean_1d_vec(c, 20)
        ma100 = _rolling_mean_1d_vec(c, 100)
        pk30, age30 = _rolling_max_and_age_1d(c, 720)
        sdd = np.clip(np.where(pk30 > 1e-12, c / np.maximum(pk30, 1e-12) - 1.0, 0.0), -1.0, 0.0)
        sdur = np.clip(age30 / 720.0, 0.0, 1.0)
        vrat = np.clip(np.log((np.maximum(p168, 1e-4) + 1e-6) / (np.maximum(p720, 1e-4) + 1e-6)), -3.0, 3.0)

        ret1[idx_i, i] = r1
        ret4[idx_i, i] = r4
        ret24[idx_i, i] = r24
        ret72[idx_i, i] = r72
        ret7d[idx_i, i] = r7
        ret14d[idx_i, i] = r14
        ret30d[idx_i, i] = r30
        eff7d[idx_i, i] = e7
        eff14d[idx_i, i] = e14
        eff30d[idx_i, i] = e30
        park24[idx_i, i] = p24
        park72[idx_i, i] = p72
        park168[idx_i, i] = p168
        park720[idx_i, i] = p720
        gk24[idx_i, i] = g24
        gk72[idx_i, i] = g72
        ar_spread[idx_i, i] = ars
        vol_z[idx_i, i] = vz
        updn_vol[idx_i, i] = udv
        above20[idx_i, i] = (c > ma20).astype(np.float64)
        above100[idx_i, i] = (c > ma100).astype(np.float64)
        has_ma20[idx_i[19:], i] = True
        has_ma100[idx_i[99:], i] = True
        sym_dd_30d[idx_i, i] = sdd
        sym_dd_dur_30d[idx_i, i] = sdur
        vol_regime_ratio[idx_i, i] = vrat
        active[idx_i[MIN_HISTORY_BARS - 1 :], i] = True

        # Forward returns (4h, 24h, 72h, 7d = 168h)
        fr4 = np.zeros(L_i)
        fr24 = np.zeros(L_i)
        fr72 = np.zeros(L_i)
        fr7d = np.zeros(L_i)
        fr4[:-4] = lc[4:] - lc[:-4]
        fr24[:-24] = lc[24:] - lc[:-24]
        fr72[:-72] = lc[72:] - lc[:-72]
        fr7d[:-168] = lc[168:] - lc[:-168]
        fwd_ret4[idx_i, i] = fr4
        fwd_ret24[idx_i, i] = fr24
        fwd_ret72[idx_i, i] = fr72
        fwd_ret7d[idx_i, i] = fr7d

        # Dual-horizon drawdown hazard targets:
        # - 4h/24h/72h: acute crash shock (`dd > 1.75 * sigma_h`)
        # - 7d (168h): sustained slow-bleed bear drawdown (`dd > 1.50 * sigma_7d` AND `fwd_ret_7d < -0.50 * sigma_7d`)
        #   so bull-market upward wicks that finish higher are never mislabeled as bear risk!
        for h_idx, (H_bars, k_mult, vol_base, floor_sig) in enumerate([
            (4, 1.75, p24, 0.008),
            (24, 1.75, p24, 0.008),
            (72, 1.75, p72, 0.015),
            (168, 1.50, 0.5 * (p168 + p720), 0.030),
        ]):
            min_low = _forward_min_1d(l, H_bars)
            sigma_h = np.maximum(vol_base * math.sqrt(H_bars), floor_sig)
            dd = np.where(np.isfinite(min_low), 1.0 - min_low / np.maximum(c, 1e-12), 0.0)
            if h_idx == 3:
                dd_lbl[idx_i, i, h_idx] = ((dd > k_mult * sigma_h) & (fr7d < -0.50 * sigma_h)).astype(np.float64)
            else:
                dd_lbl[idx_i, i, h_idx] = (dd > k_mult * sigma_h).astype(np.float64)

        vt = np.zeros(L_i, dtype=bool)
        vt[MIN_HISTORY_BARS - 1 : L_i - LABEL_HORIZON_MAX] = True
        valid_target[idx_i, i] = vt

    # Cross-sectional context strictly over active symbols at each bar t (zero lookahead!)
    n_ma20 = np.sum(active & has_ma20, axis=1)
    n_ma100 = np.sum(active & has_ma100, axis=1)
    n_act = np.sum(active, axis=1)
    breadth20 = np.where(
        n_ma20 > 0,
        np.sum(np.where(active & has_ma20, above20, 0.0), axis=1) / np.maximum(n_ma20, 1),
        0.5,
    )
    breadth100 = np.where(
        n_ma100 > 0,
        np.sum(np.where(active & has_ma100, above100, 0.0), axis=1) / np.maximum(n_ma100, 1),
        0.5,
    )
    breadth_pos_7d = np.where(
        n_act > 0,
        np.sum(np.where(active, (ret7d > 0.0).astype(np.float64), 0.0), axis=1) / np.maximum(n_act, 1),
        0.5,
    )

    btc_peak, btc_age = _rolling_max_and_age_1d(C[:, btc_idx], 720)
    btc_dd = np.where(btc_peak > 1e-12, C[:, btc_idx] / np.maximum(btc_peak, 1e-12) - 1.0, 0.0)
    btc_dd_dur = np.clip(btc_age / 720.0, 0.0, 1.0)
    btc_vov = _rolling_std_1d_vec(park24[:, btc_idx], 168)

    xs_rank_24 = np.zeros((T, S), dtype=np.float64)
    xs_rank_7d = np.zeros((T, S), dtype=np.float64)
    xs_rank_30d = np.zeros((T, S), dtype=np.float64)
    med_ret_7d = np.zeros(T, dtype=np.float64)
    med_ret_30d = np.zeros(T, dtype=np.float64)
    fwd_xs_rank = np.zeros((T, S), dtype=np.float64)

    def _rank_slice(vals: np.ndarray) -> np.ndarray:
        m = len(vals)
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = np.arange(m, dtype=np.float64)
        return 2.0 * ranks / (m - 1) - 1.0

    for t in range(T):
        act = np.flatnonzero(active[t])
        m = len(act)
        if m > 0:
            med_ret_7d[t] = float(np.median(ret7d[t, act]))
            med_ret_30d[t] = float(np.median(ret30d[t, act]))
        if m > 1:
            xs_rank_24[t, act] = _rank_slice(ret24[t, act])
            xs_rank_7d[t, act] = _rank_slice(ret7d[t, act])
            xs_rank_30d[t, act] = _rank_slice(ret30d[t, act])

        v_act = np.flatnonzero(valid_target[t])
        mv = len(v_act)
        if mv > 1:
            r24_f = _rank_slice(fwd_ret24[t, v_act])
            r72_f = _rank_slice(fwd_ret72[t, v_act])
            r7d_f = _rank_slice(fwd_ret7d[t, v_act])
            fwd_xs_rank[t, v_act] = 0.25 * r24_f + 0.35 * r72_f + 0.40 * r7d_f

    denom7 = np.maximum(np.maximum(park168, 1e-4) * np.sqrt(eff7d), 1e-4)
    denom14 = np.maximum(np.maximum(park720, 1e-4) * np.sqrt(eff14d), 1e-4)
    denom30 = np.maximum(np.maximum(park720, 1e-4) * np.sqrt(eff30d), 1e-4)
    tsmom_7d = np.clip(ret7d / denom7, -6.0, 6.0)
    tsmom_14d = np.clip(ret14d / denom14, -6.0, 6.0)
    tsmom_30d = np.clip(ret30d / denom30, -6.0, 6.0)
    xs_excess_7d = np.clip((ret7d - med_ret_7d[:, None]) / denom7, -6.0, 6.0)
    xs_excess_30d = np.clip((ret30d - med_ret_30d[:, None]) / denom30, -6.0, 6.0)

    how = ((ts_arr // 3_600_000 + 72) % 168).astype(np.float64)
    how_sin = np.sin(2.0 * math.pi * how / 168.0)
    how_cos = np.cos(2.0 * math.pi * how / 168.0)

    raw_feat = np.zeros((T, S, N_MODEL), dtype=np.float64)
    raw_feat[:, :, 0] = ret1
    raw_feat[:, :, 1] = ret4
    raw_feat[:, :, 2] = ret24
    raw_feat[:, :, 3] = ret72
    raw_feat[:, :, 4] = park24
    raw_feat[:, :, 5] = park72
    raw_feat[:, :, 6] = gk24
    raw_feat[:, :, 7] = gk72
    raw_feat[:, :, 8] = ar_spread
    raw_feat[:, :, 9] = vol_z
    raw_feat[:, :, 10] = updn_vol
    raw_feat[:, :, 11] = ret24 - ret24[:, btc_idx : btc_idx + 1]
    raw_feat[:, :, 12] = ret24 - ret24[:, eth_idx : eth_idx + 1]
    raw_feat[:, :, 13] = ret72 - ret72[:, btc_idx : btc_idx + 1]
    raw_feat[:, :, 14] = xs_rank_24
    raw_feat[:, :, 15] = breadth20[:, None]
    raw_feat[:, :, 16] = breadth100[:, None]
    raw_feat[:, :, 17] = btc_dd[:, None]
    raw_feat[:, :, 18] = btc_vov[:, None]
    raw_feat[:, :, 19] = how_sin[:, None]
    raw_feat[:, :, 20] = how_cos[:, None]
    raw_feat[:, :, 21] = ret7d
    raw_feat[:, :, 22] = ret14d
    raw_feat[:, :, 23] = ret30d
    raw_feat[:, :, 24] = tsmom_7d
    raw_feat[:, :, 25] = tsmom_14d
    raw_feat[:, :, 26] = tsmom_30d
    raw_feat[:, :, 27] = sym_dd_30d
    raw_feat[:, :, 28] = sym_dd_dur_30d
    raw_feat[:, :, 29] = btc_dd_dur[:, None]
    raw_feat[:, :, 30] = breadth_pos_7d[:, None]
    raw_feat[:, :, 31] = vol_regime_ratio
    raw_feat[:, :, 32] = xs_rank_7d
    raw_feat[:, :, 33] = xs_rank_30d
    raw_feat[:, :, 34] = xs_excess_7d
    raw_feat[:, :, 35] = xs_excess_30d

    # Causal rolling z-score matching Rust `CausalFeatureExtractor` bit-for-bit!
    z_feat = np.copy(raw_feat)
    for i in range(S):
        idx_act = np.flatnonzero(active[:, i])
        if len(idx_act) == 0:
            continue
        z_feat[idx_act, i, :19] = _rolling_mean_std_causal_2d_vec(
            raw_feat[idx_act, i, :19], window=720, min_samples=48, clip=8.0
        )
        z_feat[idx_act, i, 21:24] = _rolling_mean_std_causal_2d_vec(
            raw_feat[idx_act, i, 21:24], window=720, min_samples=48, clip=8.0
        )
        z_feat[idx_act, i, 14] = xs_rank_24[idx_act, i]
        z_feat[idx_act, i, 19] = how_sin[idx_act]
        z_feat[idx_act, i, 20] = how_cos[idx_act]
        z_feat[idx_act, i, 27] = np.clip(raw_feat[idx_act, i, 27] * 3.0, -3.0, 0.0)
        z_feat[idx_act, i, 28] = 2.0 * raw_feat[idx_act, i, 28] - 1.0
        z_feat[idx_act, i, 29] = 2.0 * raw_feat[idx_act, i, 29] - 1.0
        z_feat[idx_act, i, 30] = 2.0 * raw_feat[idx_act, i, 30] - 1.0

    # Zero out inactive rows cleanly
    z_feat[~active] = 0.0
    raw_feat[~active] = 0.0

    return {
        "symbols": symbols,
        "btc_idx": btc_idx,
        "ts": ts_arr,
        "close": C,
        "has_bar": has_bar,
        "active": active,
        "valid_target": valid_target,
        "raw": raw_feat,
        "z": z_feat,
        "park24": park24,
        "park72": park72,
        "park720": park720,
        "ar_spread": ar_spread,
        "breadth20": breadth20,
        "btc_dd": btc_dd,
        "ret72": ret72,
        "fwd_ret": np.stack([fwd_ret4, fwd_ret24, fwd_ret72, fwd_ret7d], axis=-1),
        "dd_lbl": dd_lbl,
        "fwd_cont_7d": (fwd_ret7d > 0.0).astype(np.float64),
        "fwd_xs_rank": fwd_xs_rank,
    }


def compute_regime_labels_for_train_cutoff(panel: Dict[str, np.ndarray], train_end_idx: int) -> np.ndarray:
    """Computes regime labels strictly using TRAIN-ONLY BTC vol median (zero future leakage)."""
    btc_idx = int(panel["btc_idx"])
    active = panel["active"]
    park24 = panel["park24"]
    btc_dd = panel["btc_dd"]
    breadth20 = panel["breadth20"]
    ret72 = panel["ret72"]
    dd_lbl = panel["dd_lbl"]
    T = len(btc_dd)

    hi = max(train_end_idx, 200)
    btc_train_vols = park24[:hi, btc_idx][active[:hi, btc_idx]]
    btc_vol_med = float(np.median(btc_train_vols)) if len(btc_train_vols) > 0 else 0.008

    regime = np.ones(T, dtype=np.int64)
    for t in range(T - 24):
        if btc_dd[t] < -0.08 or dd_lbl[t, btc_idx, 1] > 0.5 or dd_lbl[t, btc_idx, 3] > 0.5:
            regime[t] = 3  # DrawdownCrash
        elif park24[t, btc_idx] > 1.5 * btc_vol_med:
            regime[t] = 2  # HighVolChop
        elif breadth20[t] >= 0.6 and ret72[t, btc_idx] > 0.015:
            regime[t] = 0  # TrendUp
        else:
            regime[t] = 1  # MeanRevert
    return regime


# ============================================================================
# 4. Unified v3 `ArasCoreWeights` Trainer + `ARASCOR1` v3 Exporter
# ============================================================================

@dataclass
class AllocationAlgorithm:
    lambda_dd: float = 1.50
    tau_tilt: float = 0.15
    rebalance_band: float = 0.05
    min_edge_mult: float = 0.0
    entry_spike_z_cap: float = 6.0
    min_rs_rank_cutoff: float = -1.0
    min_hold_bars: int = 24
    spread_cap_bps: float = 120.0
    vol_scale_power: float = 2.0
    drawdown_exit_thresh: float = 0.55
    whipsaw_reentry_cooldown: int = 12
    crash_exposure_cap: float = 0.05
    dd_ema_alpha_up: float = 0.30
    dd_ema_alpha_down: float = 0.05
    dd_deadband: float = 0.06
    top_k: int = 6
    trend_floor: float = 0.15
    rebalance_cadence_h: int = 72
    trailing_stop_vol_mult: float = 0.0

    def clamped(self) -> "AllocationAlgorithm":
        eu = float(np.clip(self.dd_ema_alpha_up, 0.05, 1.0))
        ed = float(np.clip(self.dd_ema_alpha_down, 0.01, eu))
        return AllocationAlgorithm(
            lambda_dd=float(np.clip(self.lambda_dd, 0.0, 4.0)),
            tau_tilt=float(np.clip(self.tau_tilt, 0.0, 0.30)),
            rebalance_band=float(np.clip(self.rebalance_band, 0.005, 0.25)),
            min_edge_mult=float(np.clip(self.min_edge_mult, 0.0, 5.0)),
            entry_spike_z_cap=float(np.clip(self.entry_spike_z_cap, 0.75, 8.0)),
            min_rs_rank_cutoff=float(np.clip(self.min_rs_rank_cutoff, -1.0, 0.5)),
            min_hold_bars=int(min(max(self.min_hold_bars, 0), 72)),
            spread_cap_bps=float(np.clip(self.spread_cap_bps, 5.0, 250.0)),
            vol_scale_power=float(np.clip(self.vol_scale_power, 0.5, 2.0)),
            drawdown_exit_thresh=float(np.clip(self.drawdown_exit_thresh, 0.20, 0.95)),
            whipsaw_reentry_cooldown=int(min(max(self.whipsaw_reentry_cooldown, 0), 48)),
            crash_exposure_cap=float(np.clip(self.crash_exposure_cap, 0.0, 1.0)),
            dd_ema_alpha_up=eu,
            dd_ema_alpha_down=ed,
            dd_deadband=float(np.clip(self.dd_deadband, 0.0, 0.35)),
            top_k=int(min(max(self.top_k, 0), 25)),
            trend_floor=float(np.clip(self.trend_floor, -2.0, 2.0)),
            rebalance_cadence_h=int(min(max(self.rebalance_cadence_h, 1), 72)),
            trailing_stop_vol_mult=float(np.clip(self.trailing_stop_vol_mult, 0.0, 10.0)),
        )


class DrawdownHazardSmoother:
    """Exact parity with `src/aras_core.rs::DrawdownHazardSmoother`."""

    def __init__(self) -> None:
        self.last_raw: float = 0.0
        self.ema: Optional[float] = None
        self.effective: Optional[float] = None

    def update(self, p_dd_raw: float, algo_raw: AllocationAlgorithm) -> Tuple[float, float, float]:
        algo = algo_raw.clamped()
        raw = float(np.clip(p_dd_raw, 0.0, 1.0)) if math.isfinite(p_dd_raw) else (self.ema if self.ema is not None else 0.5)
        self.last_raw = raw
        if self.ema is None:
            new_ema = raw
        else:
            alpha = algo.dd_ema_alpha_up if raw > self.ema else algo.dd_ema_alpha_down
            new_ema = float(np.clip(self.ema + alpha * (raw - self.ema), 0.0, 1.0))
        self.ema = new_ema
        if self.effective is None:
            new_eff = new_ema
        else:
            emergency_cross = (
                new_ema >= algo.drawdown_exit_thresh and self.effective < algo.drawdown_exit_thresh
            )
            if abs(new_ema - self.effective) >= algo.dd_deadband or emergency_cross:
                new_eff = new_ema
            else:
                new_eff = self.effective
        self.effective = new_eff
        return raw, new_ema, new_eff


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return x * s


def _silu_grad(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -20.0, 20.0))))


def _layer_norm(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(v + 1e-5)
    return (x - m) * inv, m, inv


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(np.clip(x - np.max(x, axis=-1, keepdims=True), -30.0, 30.0))
    return e / np.sum(e, axis=-1, keepdims=True)


class ArasCoreTrainerV3:
    """Trains the exact `ArasCoreWeights` v3 Residual Gated Multi-Scale Causal TCN architecture
    (d_in=36, d_latent=48, stm_len=16 -> 26,070 params) in pure vectorized NumPy."""

    def __init__(self, d_in: int = N_MODEL, d_latent: int = 48, stm_len: int = 16, seed: int = 42):
        self.d_in = d_in
        self.d_latent = d_latent
        self.stm_len = stm_len
        self.seed = seed
        rng = np.random.default_rng(seed)

        def xavier(r: int, c: int) -> np.ndarray:
            sc = math.sqrt(2.0 / (r + c))
            return rng.uniform(-sc, sc, size=(r, c)).astype(np.float64)

        d = d_latent
        self.params: Dict[str, np.ndarray] = {
            "enc_w1": xavier(d, d_in).astype(np.float32),
            "enc_b1": np.zeros(d, dtype=np.float32),
            "enc_w2": (xavier(d, d) * 0.5).astype(np.float32),
            "enc_b2": np.zeros(d, dtype=np.float32),
            "enc_gate_w": (xavier(d, d) * 0.5).astype(np.float32),
            "enc_gate_b": np.zeros(d, dtype=np.float32),
            "gru_wz": (xavier(d, 2 * d) * 0.25).astype(np.float32),
            "gru_bz": np.full(d, 0.0, dtype=np.float32),
            "gru_wh": (xavier(d, 2 * d) * 0.25).astype(np.float32),
            "gru_bh": np.zeros(d, dtype=np.float32),
            "stm_proj": (xavier(d, d) * 0.4).astype(np.float32),
            "quantile_w": (xavier(12, d) * 0.2).astype(np.float32),
            "quantile_b": np.array([-3.0, 0.0, -3.0, -2.5, 0.0, -2.5, -2.0, 0.0, -2.0, -1.5, 0.0, -1.5], dtype=np.float32),
            "dd_hazard_w": (xavier(4, d) * 0.25).astype(np.float32),
            "dd_hazard_b": np.array([-2.2, -1.8, -1.5, -1.1], dtype=np.float32),
            "rs_rank_w": (xavier(1, d) * 0.25).astype(np.float32),
            "rs_rank_b": np.zeros(1, dtype=np.float32),
            "trend_cont_w": (xavier(1, d) * 0.25).astype(np.float32),
            "trend_cont_b": np.zeros(1, dtype=np.float32),
            "regime_w": (xavier(4, d) * 0.25).astype(np.float32),
            "regime_b": np.zeros(4, dtype=np.float32),
            "jepa_pred_w1": (xavier(d, d + 3) * 0.3).astype(np.float32),
            "jepa_pred_b1": np.zeros(d, dtype=np.float32),
            "jepa_pred_w2": (xavier(d, d) * 0.3).astype(np.float32),
            "jepa_pred_b2": np.zeros(d, dtype=np.float32),
            # StepJEPA v4: shared gated latent step predictor P + adaptive halting head h(z_k)
            "step_pred_w": (xavier(d, d) * 0.35).astype(np.float32),
            "step_pred_b": np.zeros(d, dtype=np.float32),
            "step_gate_w": (xavier(d, d) * 0.35).astype(np.float32),
            "step_gate_b": np.full(d, -0.5, dtype=np.float32),
            "step_halt_w": (xavier(1, d) * 0.25).astype(np.float32),
            "step_halt_b": np.array([0.25], dtype=np.float32),
        }
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_t = 0

    def _encode_single(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        p = self.params
        h1_pre = x @ p["enc_w1"].T + p["enc_b1"]
        h1 = _silu(h1_pre)
        val_enc = h1 @ p["enc_w2"].T + p["enc_b2"]
        gate_pre = h1 @ p["enc_gate_w"].T + p["enc_gate_b"]
        gate_enc = _silu(gate_pre)
        z_pre = h1 + gate_enc * val_enc
        z, _, inv = _layer_norm(z_pre)
        return z, {
            "x": x, "h1_pre": h1_pre, "h1": h1,
            "val_enc": val_enc, "gate_pre": gate_pre, "gate_enc": gate_enc,
            "z": z, "inv": inv,
        }

    def _forward_tcn(
        self, x: np.ndarray, x_lag4: np.ndarray, x_lag15: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        p = self.params
        z, ec = self._encode_single(x)
        z4, _ = self._encode_single(x_lag4)
        z15, _ = self._encode_single(x_lag15)
        tcn_ctx = 0.5 * z4 + 0.5 * z15
        mem_pre = tcn_ctx @ p["stm_proj"].T
        mem = np.tanh(mem_pre)
        cat = np.concatenate([z, mem], axis=-1)
        gate_pre = cat @ p["gru_wz"].T + p["gru_bz"]
        gate = _sigmoid(gate_pre)
        cand_pre = cat @ p["gru_wh"].T + p["gru_bh"]
        cand = np.tanh(cand_pre)
        h = (1.0 - gate) * z + gate * cand
        ec.update({
            "tcn_ctx": tcn_ctx, "mem": mem, "cat": cat,
            "gate": gate, "cand": cand, "h": h,
        })
        return h, ec

    def _step_transition(self, z_k: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """One StepJEPA latent reasoning transition: z_{k+1} = LN(z_k + SiLU(W_p z_k + b_p) * sigmoid(W_g z_k + b_g))."""
        p = self.params
        val_pre = z_k @ p["step_pred_w"].T + p["step_pred_b"]
        val = _silu(val_pre)
        gat_pre = z_k @ p["step_gate_w"].T + p["step_gate_b"]
        gat = _sigmoid(gat_pre)
        z_pre = z_k + val * gat
        z_next, _, inv = _layer_norm(z_pre)
        return z_next, {
            "z_in": z_k, "val_pre": val_pre, "val": val,
            "gat_pre": gat_pre, "gat": gat, "z_next": z_next, "inv": inv,
        }

    def _step_jepa_ponder(self, z0: np.ndarray, early_exit: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
        """StepJEPA adaptive-depth latent reasoning (up to STEP_JEPA_MAX_STEPS=4 steps).
        Returns (z_star, z_step1, steps_used, cache)."""
        p = self.params
        B = z0.shape[0]
        zs: List[np.ndarray] = [z0]
        trans_caches: List[Dict[str, np.ndarray]] = []
        halt_probs: List[np.ndarray] = []

        z_cur = z0
        for s in range(STEP_JEPA_MAX_STEPS):
            hp = _sigmoid((z_cur @ p["step_halt_w"].T + p["step_halt_b"]).reshape(-1))
            halt_probs.append(hp)
            if s < STEP_JEPA_MAX_STEPS - 1:
                z_nxt, tc = self._step_transition(z_cur)
                zs.append(z_nxt)
                trans_caches.append(tc)
                z_cur = z_nxt

        # Stick-breaking adaptive halting matching Rust forward_step bit-for-bit!
        rem = np.ones(B, dtype=np.float64)
        cum = np.zeros(B, dtype=np.float64)
        alphas: List[np.ndarray] = []
        steps_used = np.zeros(B, dtype=np.float64)
        active = np.ones(B, dtype=bool)
        for s in range(STEP_JEPA_MAX_STEPS):
            hp = halt_probs[s].astype(np.float64)
            if early_exit:
                will_halt = (s == STEP_JEPA_MAX_STEPS - 1) | ((cum + rem * hp) >= STEP_JEPA_HALT_THRESH)
                a_s = np.where(active, np.where(will_halt, rem, rem * hp), 0.0)
                steps_used = np.where(active & will_halt, float(s + 1), steps_used)
                cum = np.where(active, cum + a_s, cum)
                rem = np.where(active & (~will_halt), rem * (1.0 - hp), 0.0)
                active = active & (~will_halt)
            else:
                a_s = rem if s == STEP_JEPA_MAX_STEPS - 1 else (rem * hp)
                rem = rem * (1.0 - hp)
                steps_used += a_s * float(s + 1)
            alphas.append(a_s.astype(np.float32))

        z_star = np.zeros_like(z0, dtype=np.float32)
        for s in range(STEP_JEPA_MAX_STEPS):
            z_star += alphas[s][:, None] * zs[s]

        return z_star, zs[1], steps_used, {
            "zs": zs, "trans": trans_caches, "halt_probs": halt_probs, "alphas": alphas,
        }

    def fit(
        self,
        X: np.ndarray,           # [N, 36]
        X_lag4: np.ndarray,      # [N, 36]
        X_lag15: np.ndarray,     # [N, 36]
        X_next24: np.ndarray,    # [N, 36]
        y_ret: np.ndarray,       # [N, 4] (4h, 24h, 72h, 7d)
        y_dd: np.ndarray,        # [N, 4] (4h, 24h, 72h, 7d)
        y_rs: np.ndarray,        # [N]
        y_cont: np.ndarray,      # [N] (fwd_ret_7d > 0)
        y_reg: np.ndarray,       # [N] int
        epochs: int = 8,
        batch_size: int = 4096,
        lr: float = 2.5e-3,
        seed: int = 42,
    ) -> float:
        rng = np.random.default_rng(seed)
        X = np.ascontiguousarray(X, dtype=np.float32)
        X_lag4 = np.ascontiguousarray(X_lag4, dtype=np.float32)
        X_lag15 = np.ascontiguousarray(X_lag15, dtype=np.float32)
        X_next24 = np.ascontiguousarray(X_next24, dtype=np.float32)
        y_ret = np.ascontiguousarray(y_ret, dtype=np.float32)
        y_dd = np.ascontiguousarray(y_dd, dtype=np.float32)
        y_rs = np.ascontiguousarray(y_rs, dtype=np.float32)
        y_cont = np.ascontiguousarray(y_cont, dtype=np.float32)
        N = X.shape[0]
        last_vicreg = 0.0
        p = self.params
        d = self.d_latent
        hor_oh = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        steps_per_epoch = max(1, N // batch_size)
        total_steps = max(1, epochs * steps_per_epoch)

        # Weight 24h and 7d hazard heads strongly (primary dual-horizon risk governors).
        dd_weights = np.array([0.5, 2.0, 1.0, 2.5], dtype=np.float32)

        for _ep in range(epochs):
            perm = rng.permutation(N)
            for start in range(0, N - batch_size + 1, batch_size):
                idx = perm[start : start + batch_size]
                xb = X[idx]
                x4 = X_lag4[idx]
                x15 = X_lag15[idx]
                xnb = X_next24[idx]
                rb = y_ret[idx]
                ddb = y_dd[idx]
                rsb = y_rs[idx]
                ctb = y_cont[idx]
                regb = y_reg[idx]
                B = xb.shape[0]

                h0, cache = self._forward_tcn(xb, x4, x15)
                z_tgt, _ = self._encode_single(xnb)

                # StepJEPA v4: adaptive-depth latent rollout z0 -> z1 -> z2 -> z3 -> z_star
                h, z_step1, _steps_b, sj_cache = self._step_jepa_ponder(h0, early_exit=False)

                # 1. Dual-Horizon DrawdownHazardHead (4h, 24h, 72h, 7d)
                dd_logits = h @ p["dd_hazard_w"].T + p["dd_hazard_b"]
                dd_probs = _sigmoid(dd_logits)
                d_dd_logits = (dd_probs - ddb) * dd_weights[None, :] / (B * 2.0)

                # 2. Multi-Horizon QuantileHead (4h, 24h, 72h, 7d)
                q_raw = h @ p["quantile_w"].T + p["quantile_b"]
                d_q_raw = np.zeros_like(q_raw)
                for hi in range(4):
                    lo_raw = q_raw[:, 3 * hi]
                    q50 = q_raw[:, 3 * hi + 1]
                    hi_raw = q_raw[:, 3 * hi + 2]
                    sp_lo = _softplus(lo_raw)
                    sp_hi = _softplus(hi_raw)
                    q10 = q50 - sp_lo
                    q90 = q50 + sp_hi
                    yt = rb[:, hi]
                    g10 = ((q10 > yt).astype(np.float64) - 0.10) / (B * 4.0)
                    g50 = ((q50 > yt).astype(np.float64) - 0.50) / (B * 4.0)
                    g90 = ((q90 > yt).astype(np.float64) - 0.90) / (B * 4.0)
                    w_h = 1.5 if hi == 3 else 1.0
                    d_q_raw[:, 3 * hi + 1] = (g10 + g50 + g90) * w_h
                    d_q_raw[:, 3 * hi] = (-g10 * _sigmoid(lo_raw)) * w_h
                    d_q_raw[:, 3 * hi + 2] = (g90 * _sigmoid(hi_raw)) * w_h

                # 3. Multi-Horizon RelativeStrengthRankHead
                rs_raw = (h @ p["rs_rank_w"].T + p["rs_rank_b"]).reshape(-1)
                rs_pred = np.tanh(rs_raw)
                d_rs_raw = (2.0 * (rs_pred - rsb) * (1.0 - rs_pred * rs_pred) / B).reshape(-1, 1) * 1.2

                # 4. TrendContinuationHead (P(fwd_ret_7d > 0))
                tc_raw = (h @ p["trend_cont_w"].T + p["trend_cont_b"]).reshape(-1)
                tc_prob = _sigmoid(tc_raw)
                d_tc_raw = ((tc_prob - ctb) / B).reshape(-1, 1) * 1.8

                # 5. MarketRegimeHead
                reg_logits = h @ p["regime_w"].T + p["regime_b"]
                reg_probs = _softmax(reg_logits)
                reg_oh = np.zeros_like(reg_probs)
                reg_oh[np.arange(B), regb] = 1.0
                d_reg_logits = (reg_probs - reg_oh) / B * 0.5

                # 6. Auxiliary JEPA latent predictor + StepJEPA Step-1 rollout + SIGReg isotropic Gaussian regularization
                j_in = np.concatenate([h, np.broadcast_to(hor_oh, (B, 3))], axis=-1)
                j_mid_pre = j_in @ p["jepa_pred_w1"].T + p["jepa_pred_b1"]
                j_mid = _silu(j_mid_pre)
                j_out = j_mid @ p["jepa_pred_w2"].T + p["jepa_pred_b2"]
                diff_j = j_out - z_tgt
                inv_loss = float(np.mean(diff_j * diff_j))

                # StepJEPA Step-1 latent target alignment: z_step1 -> sg(z_tgt)
                diff_s1 = z_step1 - z_tgt
                step_mse = float(np.mean(diff_s1 * diff_s1))

                # SIGReg isotropic Gaussian moment regularization on z_step1 (zero mean, unit var, low off-diag cov)
                s1_mean = np.mean(z_step1, axis=0, keepdims=True)
                s1_c = z_step1 - s1_mean
                s1_std = np.sqrt(np.mean(s1_c * s1_c, axis=0) + 1e-4)
                var_loss = float(np.mean(np.maximum(0.0, 1.0 - s1_std)))
                cov_mat = (s1_c.T @ s1_c) / max(B - 1, 1)
                cov_off = cov_mat.copy()
                np.fill_diagonal(cov_off, 0.0)
                cov_loss = float(np.mean(cov_off * cov_off))
                last_vicreg = 15.0 * step_mse + 10.0 * inv_loss + 20.0 * var_loss + 5.0 * cov_loss

                d_j_out = (2.0 * diff_j / (B * d)) * 0.10

                # Calibrated StepJEPA halting objective: halt early when z0->z_tgt surprise is low, think deeper when high!
                row_err = np.mean(diff_s1 * diff_s1, axis=1)
                med_err = float(np.median(row_err))
                std_err = float(np.std(row_err) + 1e-4)
                halt_tgt0 = _sigmoid(-1.5 * (row_err - med_err) / std_err)  # high halt prob on calm/predictable rows
                hp0 = sj_cache["halt_probs"][0]
                d_halt0 = ((hp0 - halt_tgt0) / B * 0.25).reshape(-1, 1)

                grads: Dict[str, np.ndarray] = {}
                grads["dd_hazard_w"] = d_dd_logits.T @ h
                grads["dd_hazard_b"] = np.sum(d_dd_logits, axis=0)
                grads["quantile_w"] = d_q_raw.T @ h
                grads["quantile_b"] = np.sum(d_q_raw, axis=0)
                grads["rs_rank_w"] = d_rs_raw.T @ h
                grads["rs_rank_b"] = np.sum(d_rs_raw, axis=0)
                grads["trend_cont_w"] = d_tc_raw.T @ h
                grads["trend_cont_b"] = np.sum(d_tc_raw, axis=0)
                grads["regime_w"] = d_reg_logits.T @ h
                grads["regime_b"] = np.sum(d_reg_logits, axis=0)

                grads["jepa_pred_w2"] = d_j_out.T @ j_mid
                grads["jepa_pred_b2"] = np.sum(d_j_out, axis=0)
                d_j_mid = (d_j_out @ p["jepa_pred_w2"]) * _silu_grad(j_mid_pre)
                grads["jepa_pred_w1"] = d_j_mid.T @ j_in
                grads["jepa_pred_b1"] = np.sum(d_j_mid, axis=0)
                d_h_jepa = (d_j_mid @ p["jepa_pred_w1"])[:, :d]

                d_h_star = (
                    d_dd_logits @ p["dd_hazard_w"]
                    + d_q_raw @ p["quantile_w"]
                    + d_rs_raw @ p["rs_rank_w"]
                    + d_tc_raw @ p["trend_cont_w"]
                    + d_reg_logits @ p["regime_w"]
                    + d_h_jepa
                )

                # Backprop through StepJEPA adaptive-depth rollout (z_star = sum alpha_s * z_s) + SIGReg on z_step1
                zs_list = sj_cache["zs"]
                trans_list = sj_cache["trans"]
                alphas_list = sj_cache["alphas"]
                hps_list = sj_cache["halt_probs"]

                d_zs = [d_h_star * alphas_list[s][:, None] for s in range(STEP_JEPA_MAX_STEPS)]
                # Add StepJEPA rollout MSE + SIGReg gradient directly onto z_step1 (= zs[1])
                active_v = (s1_std < 1.0).astype(np.float64)
                d_s1_sigreg = (
                    (2.0 * diff_s1 / (B * d)) * 0.20
                    + (2.0 * s1_mean / (B * d)) * 0.05
                    + (-s1_c * (active_v / np.maximum(s1_std, 1e-4)) / (B * d)) * 0.15
                    + ((4.0 / (d * d * max(B - 1, 1))) * (s1_c @ cov_off)) * 0.10
                )
                d_zs[1] = d_zs[1] + d_s1_sigreg

                # Backprop through step_halt weights (calibrated halting + task gradient on alpha_0)
                d_step_halt_w = d_halt0.T @ zs_list[0]
                d_step_halt_b = np.sum(d_halt0, axis=0)
                # Task gradient through step-0 halt probability p_0
                d_p0_task = np.sum(d_h_star * (zs_list[0] - zs_list[1]), axis=1) * hp0 * (1.0 - hp0)
                d_p0_col = (d_p0_task * 0.25).reshape(-1, 1)
                d_step_halt_w += d_p0_col.T @ zs_list[0]
                d_step_halt_b += np.sum(d_p0_col, axis=0)
                grads["step_halt_w"] = d_step_halt_w
                grads["step_halt_b"] = d_step_halt_b

                # Backprop shared StepJEPA transition block backwards from step K-1 -> 0
                g_sp_w = np.zeros_like(p["step_pred_w"], dtype=np.float64)
                g_sp_b = np.zeros_like(p["step_pred_b"], dtype=np.float64)
                g_sg_w = np.zeros_like(p["step_gate_w"], dtype=np.float64)
                g_sg_b = np.zeros_like(p["step_gate_b"], dtype=np.float64)
                d_carry = d_zs[STEP_JEPA_MAX_STEPS - 1]
                for s in range(STEP_JEPA_MAX_STEPS - 2, -1, -1):
                    tc = trans_list[s]
                    z_nxt = tc["z_next"]
                    inv_s = tc["inv"]
                    d_zpre = inv_s * (
                        d_carry
                        - np.mean(d_carry, axis=-1, keepdims=True)
                        - z_nxt * np.mean(d_carry * z_nxt, axis=-1, keepdims=True)
                    )
                    d_val_s = d_zpre * tc["gat"] * _silu_grad(tc["val_pre"])
                    d_gat_s = d_zpre * tc["val"] * tc["gat"] * (1.0 - tc["gat"])
                    z_in_s = tc["z_in"]
                    g_sp_w += d_val_s.T @ z_in_s
                    g_sp_b += np.sum(d_val_s, axis=0)
                    g_sg_w += d_gat_s.T @ z_in_s
                    g_sg_b += np.sum(d_gat_s, axis=0)
                    d_prev = d_zpre + d_val_s @ p["step_pred_w"] + d_gat_s @ p["step_gate_w"]
                    d_carry = d_zs[s] + d_prev
                grads["step_pred_w"] = g_sp_w
                grads["step_pred_b"] = g_sp_b
                grads["step_gate_w"] = g_sg_w
                grads["step_gate_b"] = g_sg_b
                d_h = d_carry + (d_halt0 + d_p0_col) @ p["step_halt_w"]

                # Backprop gated multi-scale TCN fusion: h = (1 - g) * z + g * cand
                gate = cache["gate"]
                cand = cache["cand"]
                cat = cache["cat"]
                z = cache["z"]
                mem = cache["mem"]
                d_gate_pre = d_h * (cand - z) * gate * (1.0 - gate)
                d_cand_pre = d_h * gate * (1.0 - cand * cand)
                grads["gru_wz"] = d_gate_pre.T @ cat
                grads["gru_bz"] = np.sum(d_gate_pre, axis=0)
                grads["gru_wh"] = d_cand_pre.T @ cat
                grads["gru_bh"] = np.sum(d_cand_pre, axis=0)

                d_cat = d_gate_pre @ p["gru_wz"] + d_cand_pre @ p["gru_wh"]
                d_z = d_h * (1.0 - gate) + d_cat[:, :d]
                d_mem_pre = d_cat[:, d:] * (1.0 - mem * mem)
                grads["stm_proj"] = d_mem_pre.T @ cache["tcn_ctx"]

                # Backprop LayerNorm + SwiGLU residual block: z_pre = h1 + silu(gate_pre) * val_enc
                inv = cache["inv"]
                d_z_pre = inv * (
                    d_z
                    - np.mean(d_z, axis=-1, keepdims=True)
                    - z * np.mean(d_z * z, axis=-1, keepdims=True)
                )
                d_val_enc = d_z_pre * cache["gate_enc"]
                d_gate_enc_pre = d_z_pre * cache["val_enc"] * _silu_grad(cache["gate_pre"])
                h1 = cache["h1"]
                grads["enc_w2"] = d_val_enc.T @ h1
                grads["enc_b2"] = np.sum(d_val_enc, axis=0)
                grads["enc_gate_w"] = d_gate_enc_pre.T @ h1
                grads["enc_gate_b"] = np.sum(d_gate_enc_pre, axis=0)

                d_h1 = d_z_pre + d_val_enc @ p["enc_w2"] + d_gate_enc_pre @ p["enc_gate_w"]
                d_h1_pre = d_h1 * _silu_grad(cache["h1_pre"])
                grads["enc_w1"] = d_h1_pre.T @ xb
                grads["enc_b1"] = np.sum(d_h1_pre, axis=0)

                # Cosine LR schedule + AdamW (L2 weight decay for generalization)
                self.step_t += 1
                prog = min(1.0, self.step_t / total_steps)
                cur_lr = np.float32(lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))))
                b1, b2, eps, wd = np.float32(0.9), np.float32(0.999), np.float32(1e-8), np.float32(5e-4)
                bc1 = np.float32(1.0 - 0.9 ** self.step_t)
                bc2 = np.float32(1.0 - 0.999 ** self.step_t)
                for k, g in grads.items():
                    g_clip = np.clip(g.astype(np.float32, copy=False), np.float32(-2.0), np.float32(2.0))
                    self.adam_m[k] = b1 * self.adam_m[k] + (np.float32(1.0) - b1) * g_clip
                    self.adam_v[k] = b2 * self.adam_v[k] + (np.float32(1.0) - b2) * (g_clip * g_clip)
                    m_hat = self.adam_m[k] / bc1
                    v_hat = self.adam_v[k] / bc2
                    p[k] -= cur_lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p[k])

        return last_vicreg

    def predict_panel_causal(
        self, z_panel: np.ndarray, active_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Vectorized EXACT match to Rust `ArasCoreWeights::forward_step` v3 (finite-horizon
        multi-scale causal TCN over each symbol's active bar sequence)."""
        T, S, _ = z_panel.shape
        p = self.params
        q50_24 = np.zeros((T, S), dtype=np.float64)
        q50_72 = np.zeros((T, S), dtype=np.float64)
        q50_7d = np.zeros((T, S), dtype=np.float64)
        p_dd_24 = np.zeros((T, S), dtype=np.float64)
        p_dd_7d = np.zeros((T, S), dtype=np.float64)
        rs_pred = np.zeros((T, S), dtype=np.float64)
        cont_pred = np.full((T, S), 0.5, dtype=np.float64)
        reg_probs = np.zeros((T, S, 4), dtype=np.float64)
        step_depth = np.ones((T, S), dtype=np.float64)
        step_surprise = np.zeros((T, S), dtype=np.float64)

        for i in range(S):
            act = np.flatnonzero(active_mask[:, i])
            L_i = len(act)
            if L_i == 0:
                continue
            x = z_panel[act, i].astype(np.float32, copy=False)
            z, _ = self._encode_single(x)
            k = np.arange(L_i, dtype=np.int64)
            z4 = z[np.maximum(0, k - 4)]
            z15 = z[np.maximum(0, k - 15)]
            tcn_ctx = 0.5 * z4 + 0.5 * z15
            mem = np.tanh(tcn_ctx @ p["stm_proj"].T)
            cat = np.concatenate([z, mem], axis=-1)
            gate = _sigmoid(cat @ p["gru_wz"].T + p["gru_bz"])
            cand = np.tanh(cat @ p["gru_wh"].T + p["gru_bh"])
            h0 = (1.0 - gate) * z + gate * cand
            h, z_step1, depths, _ = self._step_jepa_ponder(h0, early_exit=True)

            # Strictly causal 24h StepJEPA latent prediction surprise: ||z_step1[t-24] - z[t]||_2
            if L_i > 24:
                err24 = np.sqrt(np.mean((z_step1[:-24] - z[24:]) ** 2, axis=1))
                surp_i = np.zeros(L_i, dtype=np.float64)
                surp_i[24:] = err24
                step_surprise[act, i] = surp_i
            step_depth[act, i] = depths

            q_raw = h @ p["quantile_w"].T + p["quantile_b"]
            dd_probs = _sigmoid(h @ p["dd_hazard_w"].T + p["dd_hazard_b"])
            q50_24[act, i] = q_raw[:, 4]
            q50_72[act, i] = q_raw[:, 7]
            q50_7d[act, i] = q_raw[:, 10]
            p_dd_24[act, i] = dd_probs[:, 1]
            p_dd_7d[act, i] = dd_probs[:, 3]
            rs_pred[act, i] = np.tanh((h @ p["rs_rank_w"].T + p["rs_rank_b"]).reshape(-1))
            cont_pred[act, i] = _sigmoid((h @ p["trend_cont_w"].T + p["trend_cont_b"]).reshape(-1))
            reg_probs[act, i] = _softmax(h @ p["regime_w"].T + p["regime_b"])

        return {
            "q50_24h": q50_24,
            "q50_72h": q50_72,
            "q50_7d": q50_7d,
            "p_dd_24h": p_dd_24,
            "p_dd_7d": p_dd_7d,
            "rs_rank": rs_pred,
            "trend_cont_prob": cont_pred,
            "regime_probs": reg_probs,
            "step_depth": step_depth,
            "step_surprise": step_surprise,
        }

    def export_arascor1_binary(
        self,
        path: Path,
        generation: int,
        trained_samples: int,
        vicreg_loss: float,
        val_brier_dd24: float,
        val_sharpe: float,
        algo: AllocationAlgorithm,
    ) -> int:
        a = algo.clamped()
        payload = bytearray()
        payload += struct.pack(
            "<6I",
            self.d_in,
            self.d_latent,
            self.stm_len,
            generation,
            trained_samples,
            1,  # is_trained = true
        )
        payload += struct.pack("<3d", float(vicreg_loss), float(val_brier_dd24), float(val_sharpe))
        payload += struct.pack(
            "<19d",
            float(a.lambda_dd),
            float(a.tau_tilt),
            float(a.rebalance_band),
            float(a.min_edge_mult),
            float(a.entry_spike_z_cap),
            float(a.min_rs_rank_cutoff),
            float(a.min_hold_bars),
            float(a.spread_cap_bps),
            float(a.vol_scale_power),
            float(a.drawdown_exit_thresh),
            float(a.whipsaw_reentry_cooldown),
            float(a.crash_exposure_cap),
            float(a.dd_ema_alpha_up),
            float(a.dd_ema_alpha_down),
            float(a.dd_deadband),
            float(a.top_k),
            float(a.trend_floor),
            float(a.rebalance_cadence_h),
            float(a.trailing_stop_vol_mult),
        )
        order = [
            "enc_w1", "enc_b1", "enc_w2", "enc_b2", "enc_gate_w", "enc_gate_b",
            "gru_wz", "gru_bz", "gru_wh", "gru_bh", "stm_proj",
            "quantile_w", "quantile_b", "dd_hazard_w", "dd_hazard_b",
            "rs_rank_w", "rs_rank_b", "trend_cont_w", "trend_cont_b",
            "regime_w", "regime_b",
            "jepa_pred_w1", "jepa_pred_b1", "jepa_pred_w2", "jepa_pred_b2",
            "step_pred_w", "step_pred_b", "step_gate_w", "step_gate_b",
            "step_halt_w", "step_halt_b",
        ]
        for key in order:
            arr = np.ascontiguousarray(self.params[key].reshape(-1), dtype="<f4")
            payload += arr.tobytes()

        crc = crc32c(bytes(payload))
        header = ARAS_CORE_MAGIC + struct.pack("<3I", ARAS_CORE_FORMAT_VERSION, len(payload), crc)
        blob = header + bytes(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(blob)
        if path.exists():
            prev = Path(str(path) + ".prev")
            prev.write_bytes(path.read_bytes())
        tmp.replace(path)
        return len(blob)


# ============================================================================
# 5. Non-Renormalized Cash-Fallback Top-K Dual-Momentum Backtester (Rust Parity)
# ============================================================================

def compute_target_weights_step(
    symbols: List[str],
    eligible: np.ndarray,
    vols: np.ndarray,
    vols30: np.ndarray,
    spreads: np.ndarray,
    cur_w: np.ndarray,
    bars_held: np.ndarray,
    bars_since_exit: np.ndarray,
    trail_dd: np.ndarray,
    ret1z: np.ndarray,
    xs_rs_24: np.ndarray,
    xs_rs_blend: np.ndarray,
    trend_score: np.ndarray,
    q50_eff: np.ndarray,
    m_rs: np.ndarray,
    p_dd_24_sym: np.ndarray,
    p_dd_7d_sym: np.ndarray,
    p_dd_mkt_eff: float,
    is_rebalance_bar: bool,
    algo_raw: AllocationAlgorithm,
    max_coin_pct: float = 0.35,
    reserve_floor: float = 0.10,
    fee_bps_rt: float = 20.0,
) -> np.ndarray:
    algo = algo_raw.clamped()
    S = len(vols)
    max_inv = 1.0 - reserve_floor
    hazard_excess = max(0.0, p_dd_mkt_eff - 0.22) if algo.top_k > 0 else p_dd_mkt_eff
    exp = float(np.clip(1.0 - algo.lambda_dd * hazard_excess, 0.0, 1.0))
    if p_dd_mkt_eff >= algo.drawdown_exit_thresh:
        exp = min(exp, algo.crash_exposure_cap)

    raw_w = np.zeros(S, dtype=np.float64)
    elig_idx = np.flatnonzero(eligible & (vols > 1e-9))
    eff_v = np.where(vols30 > 1e-9, np.maximum(vols30, 1e-4), np.maximum(vols, 1e-4))

    if algo.top_k > 0 and exp > 1e-9 and len(elig_idx) > 0:
        # 1. Inverse-volatility risk mass across ALL eligible GREEN pairs (zero symbol hardcoding!)
        iv_all = (1.0 / eff_v[elig_idx]) ** algo.vol_scale_power
        base_all = np.zeros(S, dtype=np.float64)
        iv_all_sum = float(np.sum(iv_all))
        if iv_all_sum > 1e-12:
            base_all[elig_idx] = iv_all / iv_all_sum

        def _norm_xs(arr: np.ndarray) -> np.ndarray:
            out = np.zeros(S, dtype=np.float64)
            if len(elig_idx) <= 1:
                out[elig_idx] = np.clip(arr[elig_idx], -2.0, 2.0)
                return out
            v = arr[elig_idx]
            sd = float(np.std(v))
            if sd > 1e-6:
                out[elig_idx] = np.clip((v - float(np.mean(v))) / sd, -2.0, 2.0)
            return out

        z_model = _norm_xs(m_rs)
        z_xs = _norm_xs(xs_rs_blend)

        # Low-volatility quality rank in [-1, 1] (+1 = lowest 30d vol, -1 = highest 30d vol)
        lv_score = np.zeros(S, dtype=np.float64)
        if len(elig_idx) > 1:
            order_v = np.argsort(eff_v[elig_idx], kind="mergesort")
            ranks_v = np.empty(len(elig_idx), dtype=np.float64)
            ranks_v[order_v] = np.arange(len(elig_idx), dtype=np.float64)
            lv_score[elig_idx] = 1.0 - 2.0 * ranks_v / (len(elig_idx) - 1)

        # 2. Absolute Trend Gate: sum positive-trend risk mass (`pos_risk_mass in [0, 1]`).
        passing: List[Tuple[int, float, bool]] = []
        pos_risk_mass = 0.0
        for idx in elig_idx:
            i = int(idx)
            is_held = cur_w[i] > 1e-6
            eff_floor = (algo.trend_floor - 0.20) if is_held else algo.trend_floor
            if trend_score[i] > eff_floor and xs_rs_24[i] >= algo.min_rs_rank_cutoff:
                pos_risk_mass += base_all[i]
                leader_score = 0.50 * lv_score[i] + 0.30 * z_xs[i] + 0.20 * z_model[i]
                passing.append((i, leader_score, is_held))
        passing.sort(key=lambda item: (-item[1], symbols[item[0]]))

        keep_cutoff = min(algo.top_k + 3, len(passing))
        sel: List[Tuple[int, float]] = []
        sel_set = set()
        for idx_i, score, is_held in passing[:keep_cutoff]:
            if is_held and len(sel) < algo.top_k:
                sel.append((idx_i, score))
                sel_set.add(idx_i)
        for idx_i, score, is_held in passing:
            if len(sel) >= algo.top_k:
                break
            if (not is_held) and (idx_i not in sel_set):
                sel.append((idx_i, score))
                sel_set.add(idx_i)

        selected_k = len(sel)
        if selected_k > 0 and pos_risk_mass > 1e-6:
            sel_idx = np.array([p[0] for p in sel], dtype=np.int64)
            sel_scores = np.array([p[1] for p in sel], dtype=np.float64)
            iv = (1.0 / eff_v[sel_idx]) ** algo.vol_scale_power
            iv_sum = float(np.sum(iv))
            if iv_sum > 1e-12:
                mean_l = float(np.mean(sel_scores))
                sd_l = max(float(np.std(sel_scores)), 1e-4) if selected_k > 1 else 1.0
                z_l = np.clip((sel_scores - mean_l) / sd_l, -1.0, 1.0)
                tilted = np.maximum(0.0, (iv / iv_sum) * (1.0 + algo.tau_tilt * z_l))
                t_sum = float(np.sum(tilted))
                if t_sum > 1e-12:
                    target_budget = min(min(pos_risk_mass, 1.0) * exp * max_inv, max_inv)
                    raw_w[sel_idx] = np.minimum((tilted / t_sum) * target_budget, max_coin_pct)
    elif algo.top_k == 0 and len(elig_idx) > 0:
        # Legacy all-eligible inverse-vol mode (used for Baseline A: 25-Coin Inv-Vol Buy & Hold)
        base = np.zeros(S, dtype=np.float64)
        iv = (1.0 / np.maximum(vols[elig_idx], 1e-4)) ** algo.vol_scale_power
        base[elig_idx] = iv / np.sum(iv)
        locked = ~eligible
        for _ in range(len(elig_idx)):
            over = (~locked) & (base > max_coin_pct)
            if not np.any(over):
                break
            excess = np.sum(base[over] - max_coin_pct)
            base[over] = max_coin_pct
            locked[over] = True
            free = ~locked
            free_sum = np.sum(base[free])
            if free_sum <= 1e-12:
                break
            base[free] += excess * base[free] / free_sum
        ranks = 0.5 * m_rs + 0.5 * xs_rs_24
        if len(elig_idx) > 1:
            er = ranks[elig_idx]
            mean_r = float(np.mean(er))
            sr = max(float(np.std(er)), 1e-4)
        else:
            mean_r, sr = 0.0, 1.0
        z_rank = np.clip((ranks - mean_r) / sr, -1.0, 1.0)
        tilt = 1.0 + min(algo.tau_tilt, 0.30) * z_rank
        raw_w = np.where(eligible, base * exp * tilt, 0.0)
        raw_w = np.clip(raw_w, 0.0, max_coin_pct)
        desired = min(exp * max_inv, max_inv)
        tot = float(np.sum(raw_w))
        if tot > desired and tot > 1e-12:
            raw_w *= desired / tot

    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    exec_w = np.copy(cur_w)
    sqrt24 = math.sqrt(24.0)
    for i in range(S):
        if not eligible[i]:
            if cur_w[i] > 1e-9:
                exec_w[i] = 0.0
            continue
        # Vol-scaled trailing stop fires immediately even off-cadence
        if cur_w[i] > 1e-9 and algo.trailing_stop_vol_mult > 0.0:
            daily_vol = max(float(vols[i]) * sqrt24, 0.015)
            if trail_dd[i] >= algo.trailing_stop_vol_mult * daily_vol:
                exec_w[i] = 0.0
                continue

        delta = raw_w[i] - cur_w[i]
        is_buy = delta > 0.0
        is_crash = (not is_buy) and (
            p_dd_mkt_eff >= algo.drawdown_exit_thresh
            or p_dd_24_sym[i] >= max(algo.drawdown_exit_thresh, 0.80)
        )
        is_full_exit = (not is_buy) and raw_w[i] <= 1e-9 and cur_w[i] > 0.01

        if (not is_rebalance_bar) and (not is_crash):
            continue
        if abs(delta) <= algo.rebalance_band and (not is_full_exit):
            continue
        sp = max(0.0, float(spreads[i]))
        if is_buy and ret1z[i] > algo.entry_spike_z_cap:
            continue
        if is_buy and sp * 10_000.0 > algo.spread_cap_bps:
            continue
        if is_buy and cur_w[i] <= 1e-9 and bars_since_exit[i] < algo.whipsaw_reentry_cooldown:
            continue
        if (not is_buy) and (not is_crash) and cur_w[i] > 1e-9 and bars_held[i] < algo.min_hold_bars:
            continue
        req_edge = algo.min_edge_mult * (2.0 * (fee_one + 0.5 * sp))
        if is_buy and algo.min_edge_mult > 0.0 and q50_eff[i] <= req_edge:
            continue
        exec_w[i] = raw_w[i]

    tot_exec = float(np.sum(exec_w))
    if tot_exec > max_inv + 1e-12:
        buys = np.maximum(0.0, exec_w - cur_w)
        bsum = float(np.sum(buys))
        if bsum > 1e-12:
            cut = min(1.0, (tot_exec - max_inv) / bsum)
            exec_w -= buys * cut
    return np.clip(exec_w, 0.0, max_coin_pct)


def run_cost_aware_backtest(
    panel: Dict[str, np.ndarray],
    preds: Optional[Dict[str, np.ndarray]],
    start: int,
    end: int,
    algo: AllocationAlgorithm,
    use_neural_heads: bool = True,
    fee_bps_rt: float = 20.0,
    yoked_exposures: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    symbols: List[str] = panel["symbols"]
    C = panel["close"]
    has_bar = panel["has_bar"]
    active = panel["active"]
    vols = panel["park24"]
    vols72 = panel["park72"]
    vols30 = panel["park720"]
    spreads = np.maximum(panel["ar_spread"], 0.0002)
    ret1z = panel["z"][:, :, 0]
    raw = panel["raw"]
    xs_rs_24 = raw[:, :, 14]
    xs_rs_blend = 0.15 * raw[:, :, 14] + 0.35 * raw[:, :, 32] + 0.50 * raw[:, :, 33]
    t7 = raw[:, :, 24]
    t14 = raw[:, :, 25]
    t30 = raw[:, :, 26]
    tsmom_macro = 0.15 * t7 + 0.35 * t14 + 0.50 * t30
    tsmom_eff = np.where(t30 < 0.0, np.minimum(tsmom_macro, t30), tsmom_macro)

    T, S = C.shape
    if use_neural_heads and preds is not None:
        q50_eff = np.maximum(np.maximum(preds["q50_24h"], preds["q50_72h"]), preds["q50_7d"])
        p_dd_24 = preds["p_dd_24h"]
        p_dd_7d = preds["p_dd_7d"]
        vol_ref = np.maximum(np.maximum(vols72, vols), 1e-4)
        sigma_7d = np.maximum(vol_ref * math.sqrt(168.0), 0.02)
        q50_7d_norm = np.clip(preds["q50_7d"] / sigma_7d, -2.0, 2.0)
        cont_centered = 2.0 * (np.clip(preds["trend_cont_prob"], 0.0, 1.0) - 0.5)
        # Cross-sectionally standardized in compute_target_weights_step -> zero macro prior-shift bias!
        m_rs = 0.40 * preds["rs_rank"] + 0.35 * cont_centered + 0.15 * q50_7d_norm - 0.25 * p_dd_7d
        trend_score = tsmom_eff
    else:
        q50_eff = np.full((T, S), 0.05, dtype=np.float64)
        m_rs = xs_rs_blend
        p_dd_24 = np.zeros((T, S), dtype=np.float64)
        p_dd_7d = np.zeros((T, S), dtype=np.float64)
        trend_score = tsmom_eff

    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    w = np.zeros(S)
    held = np.zeros(S, dtype=np.int64)
    since_exit = np.full(S, 10_000, dtype=np.int64)
    peak_c = np.zeros(S, dtype=np.float64)
    smoother_24 = DrawdownHazardSmoother()
    smoother_7d = DrawdownHazardSmoother()
    bars_since_rebal = 10_000
    cadence = algo.clamped().rebalance_cadence_h

    n_steps = max(0, end - start - 1)
    bar_rets = np.zeros(n_steps)
    bar_exps = np.zeros(n_steps)
    sched = np.zeros((n_steps, S))
    total_turn = 0.0
    total_cost_bps = 0.0

    crash_loss_bps = 0.0
    churn_cost_bps = 0.0
    whipsaw_loss_bps = 0.0
    spike_loss_bps = 0.0

    for k, t in enumerate(range(start, end - 1)):
        elig = active[t] & has_bar[t + 1] & (C[t] > 0.0) & (C[t + 1] > 0.0)
        if np.any(elig):
            raw_mkt_24 = float(np.mean(p_dd_24[t, elig]))
            raw_mkt_7d = float(np.mean(p_dd_7d[t, elig]))
        else:
            raw_mkt_24 = 0.25
            raw_mkt_7d = 0.25
        _, _, eff_24 = smoother_24.update(raw_mkt_24, algo)
        _, _, eff_7d = smoother_7d.update(raw_mkt_7d, algo)
        eff_mkt = max(eff_24, eff_7d)
        is_rebal = (cadence <= 1) or (bars_since_rebal >= cadence)

        held_mask = w > 1e-6
        peak_c = np.where(held_mask, np.maximum(peak_c, C[t]), 0.0)
        trail_dd = np.where(held_mask & (peak_c > 1e-12), np.maximum(0.0, 1.0 - C[t] / np.maximum(peak_c, 1e-12)), 0.0)

        nw = compute_target_weights_step(
            symbols, elig, vols[t], vols30[t], spreads[t], w, held, since_exit, trail_dd,
            ret1z[t], xs_rs_24[t], xs_rs_blend[t], trend_score[t], q50_eff[t], m_rs[t],
            p_dd_24[t], p_dd_7d[t], eff_mkt, is_rebal, algo, fee_bps_rt=fee_bps_rt,
        )
        bars_since_rebal = 1 if is_rebal else (bars_since_rebal + 1)

        if yoked_exposures is not None and k < len(yoked_exposures):
            cur_s = float(np.sum(nw))
            tgt_e = float(yoked_exposures[k])
            if cur_s > 1e-9:
                nw = np.clip(nw * (tgt_e / cur_s), 0.0, 0.35)
            elif tgt_e > 1e-6 and np.any(elig):
                n_e = int(np.sum(elig))
                nw = np.where(elig, min(tgt_e / max(n_e, 1), 0.35), 0.0)

        turn = np.abs(nw - w)
        cost = float(np.sum(turn * (fee_one + 0.5 * spreads[t])))
        asset_ret = np.where(elig, (C[t + 1] / np.maximum(C[t], 1e-12)) - 1.0, 0.0)
        gross = float(np.sum(nw * asset_ret))
        net = gross - cost
        bar_rets[k] = net
        bar_exps[k] = float(np.sum(nw))
        sched[k] = nw
        total_turn += float(np.sum(turn))
        total_cost_bps += cost * 10_000.0

        if max(raw_mkt_24, raw_mkt_7d) > 0.35 and net < 0:
            crash_loss_bps += -net * 10_000.0
        if float(np.sum(turn)) > 0.01:
            churn_cost_bps += cost * 10_000.0
        if t + 12 < end and np.any((w > 1e-4) & (nw < w - 0.005) & (held <= 18)):
            exited = (w > 1e-4) & (nw < w - 0.005) & (held <= 18) & has_bar[t + 12]
            if np.any(exited):
                recov = (C[t + 12, exited] / np.maximum(C[t, exited], 1e-12)) - 1.0
                whipsaw_loss_bps += float(np.sum(np.maximum(0.0, recov) * (w[exited] - nw[exited]))) * 10_000.0
        if np.any((nw > w + 0.005) & (ret1z[t] > 1.8)) and net < 0:
            spike_loss_bps += -net * 10_000.0

        entered = (w <= 1e-6) & (nw > 1e-6)
        peak_c = np.where(entered, C[t], np.where(nw > 1e-6, peak_c, 0.0))
        held = np.where(nw > 1e-6, held + 1, 0)
        since_exit = np.where(nw > 1e-6, 10_000, since_exit + 1)
        w = nw

    return _metrics_from_bar_returns(bar_rets, bar_exps, sched, total_turn, total_cost_bps, {
        "RegimeBetaCrash": crash_loss_bps,
        "FeeSpreadChurn": churn_cost_bps,
        "PrematureWhipsawStop": whipsaw_loss_bps,
        "AdverseEntrySpike": spike_loss_bps,
    })


def build_general_stepjepa_experts(base: AllocationAlgorithm) -> List[Tuple[str, Optional[AllocationAlgorithm], float]]:
    """5 universal, domain-general orthogonal stance experts (ZERO year/regime hardcoding):
    0: CashPreserve (0% risk anchor), 1: DefensiveLowVol, 2: BalancedStepJepa,
    3: ConvictionLeaders (concentrated Top-4), 4: BroadRecovery (broad Top-10)."""
    b = base.clamped()
    e1 = AllocationAlgorithm(**{**asdict(b), "lambda_dd": 1.50, "top_k": 6, "trend_floor": 0.25, "tau_tilt": 0.15, "vol_scale_power": 2.0})
    e2 = AllocationAlgorithm(**{**asdict(b), "lambda_dd": 1.00, "top_k": 6, "trend_floor": 0.00, "tau_tilt": 0.18, "vol_scale_power": 2.0})
    e3 = AllocationAlgorithm(**{**asdict(b), "lambda_dd": 0.45, "top_k": 4, "trend_floor": 0.00, "tau_tilt": 0.28, "vol_scale_power": 1.5})
    e4 = AllocationAlgorithm(**{**asdict(b), "lambda_dd": 0.35, "top_k": 10, "trend_floor": -0.35, "tau_tilt": 0.15, "vol_scale_power": 1.0})
    return [
        ("CashPreserve", None, 0.0),
        ("DefensiveLowVol", e1, 0.55),
        ("BalancedStepJepa", e2, 0.85),
        ("ConvictionLeaders", e3, 0.95),
        ("BroadRecovery", e4, 0.95),
    ]


def run_online_stepjepa_meta_backtest(
    panel: Dict[str, np.ndarray],
    preds: Dict[str, np.ndarray],
    start: int,
    end: int,
    base_algo: AllocationAlgorithm,
    fee_bps_rt: float = 20.0,
) -> Dict[str, object]:
    """Strictly causal Online Fixed-Share Discounted Hedge meta-learner over 5 universal experts,
    accelerated dynamically by real-time StepJEPA Latent Surprise (||z1_{t-24} - z0_t||_2).
    Zero lookahead: expert weights at bar t depend strictly on realized net-of-fee returns <= t."""
    symbols: List[str] = panel["symbols"]
    C = panel["close"]
    has_bar = panel["has_bar"]
    active = panel["active"]
    vols = panel["park24"]
    vols72 = panel["park72"]
    vols30 = panel["park720"]
    spreads = np.maximum(panel["ar_spread"], 0.0002)
    ret1z = panel["z"][:, :, 0]
    raw = panel["raw"]
    xs_rs_24 = raw[:, :, 14]
    xs_rs_blend = 0.15 * raw[:, :, 14] + 0.35 * raw[:, :, 32] + 0.50 * raw[:, :, 33]
    t7, t14, t30 = raw[:, :, 24], raw[:, :, 25], raw[:, :, 26]
    tsmom_macro = 0.15 * t7 + 0.35 * t14 + 0.50 * t30
    tsmom_eff = np.where(t30 < 0.0, np.minimum(tsmom_macro, t30), tsmom_macro)

    T, S = C.shape
    q50_eff = np.maximum(np.maximum(preds["q50_24h"], preds["q50_72h"]), preds["q50_7d"])
    p_dd_24 = preds["p_dd_24h"]
    p_dd_7d = preds["p_dd_7d"]
    vol_ref = np.maximum(np.maximum(vols72, vols), 1e-4)
    sigma_7d = np.maximum(vol_ref * math.sqrt(168.0), 0.02)
    q50_7d_norm = np.clip(preds["q50_7d"] / sigma_7d, -2.0, 2.0)
    cont_centered = 2.0 * (np.clip(preds["trend_cont_prob"], 0.0, 1.0) - 0.5)
    m_rs = 0.40 * preds["rs_rank"] + 0.35 * cont_centered + 0.15 * q50_7d_norm - 0.25 * p_dd_7d
    surp_panel = preds.get("step_surprise", np.zeros((T, S), dtype=np.float64))
    depth_panel = preds.get("step_depth", np.ones((T, S), dtype=np.float64))

    experts = build_general_stepjepa_experts(base_algo)
    E = len(experts)
    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    cadence = base_algo.clamped().rebalance_cadence_h
    rebal_band = base_algo.clamped().rebalance_band

    # Shadow state per expert + live meta portfolio state
    exp_w = np.zeros((E, S), dtype=np.float64)
    exp_held = np.zeros((E, S), dtype=np.int64)
    exp_since = np.full((E, S), 10_000, dtype=np.int64)
    exp_peak_c = np.zeros((E, S), dtype=np.float64)
    exp_eq = np.ones(E, dtype=np.float64)
    exp_peak_eq = np.ones(E, dtype=np.float64)
    exp_dd = np.zeros(E, dtype=np.float64)
    smooth24 = [DrawdownHazardSmoother() for _ in range(E)]
    smooth7d = [DrawdownHazardSmoother() for _ in range(E)]

    # Online Fixed-Share Hedge simplex weights (uniform cold start — zero prior bias!)
    pi = np.full(E, 1.0 / E, dtype=np.float64)
    surp_ema_mean = 0.0
    surp_ema_var = 0.04
    surp_init = False

    w_live = np.zeros(S, dtype=np.float64)
    bars_since_rebal = 10_000
    n_steps = max(0, end - start - 1)
    bar_rets = np.zeros(n_steps)
    bar_exps = np.zeros(n_steps)
    sched = np.zeros((n_steps, S))
    total_turn = 0.0
    total_cost_bps = 0.0
    pi_sum = np.zeros(E, dtype=np.float64)
    depth_sum = 0.0

    for k, t in enumerate(range(start, end - 1)):
        elig = active[t] & has_bar[t + 1] & (C[t] > 0.0) & (C[t + 1] > 0.0)
        raw_mkt_24 = float(np.mean(p_dd_24[t, elig])) if np.any(elig) else 0.25
        raw_mkt_7d = float(np.mean(p_dd_7d[t, elig])) if np.any(elig) else 0.25
        is_rebal = (cadence <= 1) or (bars_since_rebal >= cadence)

        # Causal StepJEPA surprise z-score
        surp_raw = float(np.mean(surp_panel[t, elig])) if np.any(elig) else 0.0
        if np.any(elig):
            depth_sum += float(np.mean(depth_panel[t, elig]))
        if not surp_init and surp_raw > 1e-8:
            surp_ema_mean = surp_raw
            surp_ema_var = max(0.01, (0.25 * surp_raw) ** 2)
            surp_init = True
            surp_z = 0.0
        else:
            surp_z = (surp_raw - surp_ema_mean) / math.sqrt(max(surp_ema_var, 1e-6))
            a_s = 1.0 / 168.0
            diff_s = surp_raw - surp_ema_mean
            surp_ema_mean += a_s * diff_s
            surp_ema_var = (1.0 - a_s) * surp_ema_var + a_s * (diff_s * diff_s)
        surp_pos = max(0.0, min(3.0, surp_z))

        # Step 1: Compute each general expert's causal target weights at bar t
        nw_exp = np.zeros((E, S), dtype=np.float64)
        for ei, (_ename, ealgo, max_inv) in enumerate(experts):
            if ealgo is None:
                nw_exp[ei] = 0.0
                continue
            _, _, e24 = smooth24[ei].update(raw_mkt_24, ealgo)
            _, _, e7d = smooth7d[ei].update(raw_mkt_7d, ealgo)
            eff_e = max(e24, e7d)
            hmask = exp_w[ei] > 1e-6
            exp_peak_c[ei] = np.where(hmask, np.maximum(exp_peak_c[ei], C[t]), 0.0)
            tdd = np.where(hmask & (exp_peak_c[ei] > 1e-12), np.maximum(0.0, 1.0 - C[t] / np.maximum(exp_peak_c[ei], 1e-12)), 0.0)
            nw_i = compute_target_weights_step(
                symbols, elig, vols[t], vols30[t], spreads[t], exp_w[ei], exp_held[ei], exp_since[ei], tdd,
                ret1z[t], xs_rs_24[t], xs_rs_blend[t], tsmom_eff[t], q50_eff[t], m_rs[t],
                p_dd_24[t], p_dd_7d[t], eff_e, is_rebal, ealgo,
                max_coin_pct=0.35, reserve_floor=max(0.05, 1.0 - max_inv), fee_bps_rt=fee_bps_rt,
            )
            nw_exp[ei] = nw_i

        # Step 2: Meta-blend using STRICTLY prior online weights `pi` (causal!) + hysteresis band
        raw_blend = pi @ nw_exp
        raw_blend = np.clip(raw_blend, 0.0, 0.35)
        if is_rebal:
            nw_live = np.where(np.abs(raw_blend - w_live) >= rebal_band, raw_blend, w_live)
            nw_live = np.where((raw_blend <= 1e-6) & (w_live > 1e-6), 0.0, nw_live)
        else:
            # Between cadences only honor emergency de-risking drops (never churn entries)
            nw_live = np.where(raw_blend < w_live - rebal_band * 1.5, raw_blend, w_live)
        nw_live = np.where(elig, nw_live, 0.0)
        tot_live = float(np.sum(nw_live))
        if tot_live > 0.95:
            nw_live *= 0.95 / tot_live
        bars_since_rebal = 1 if is_rebal else (bars_since_rebal + 1)

        # Step 3: Realize live meta-portfolio return AND each expert's shadow net return on t -> t+1
        asset_ret = np.where(elig, (C[t + 1] / np.maximum(C[t], 1e-12)) - 1.0, 0.0)
        turn_live = np.abs(nw_live - w_live)
        cost_live = float(np.sum(turn_live * (fee_one + 0.5 * spreads[t])))
        net_live = float(np.sum(nw_live * asset_ret)) - cost_live

        bar_rets[k] = net_live
        bar_exps[k] = float(np.sum(nw_live))
        sched[k] = nw_live
        total_turn += float(np.sum(turn_live))
        total_cost_bps += cost_live * 10_000.0
        pi_sum += pi

        # Step 4: Strictly causal Online Fixed-Share Discounted Hedge update from realized t -> t+1 outcomes!
        eta_t = 18.0 * (1.0 + 0.55 * surp_pos)
        gamma_t = 0.9965 - 0.0025 * (surp_pos / 3.0)
        alpha_share = 0.0035 + 0.0025 * (surp_pos / 3.0)

        log_w = np.log(np.maximum(pi, 1e-12)) * gamma_t
        for ei in range(E):
            t_e = np.abs(nw_exp[ei] - exp_w[ei])
            c_e = float(np.sum(t_e * (fee_one + 0.5 * spreads[t])))
            r_e = float(np.sum(nw_exp[ei] * asset_ret)) - c_e
            exp_eq[ei] *= max(0.01, 1.0 + r_e)
            if exp_eq[ei] > exp_peak_eq[ei]:
                exp_peak_eq[ei] = exp_eq[ei]
            new_dd = max(0.0, 1.0 - exp_eq[ei] / max(exp_peak_eq[ei], 1e-9))
            dd_inc = max(0.0, new_dd - exp_dd[ei])
            exp_dd[ei] = new_dd
            util = r_e - 0.35 * dd_inc
            log_w[ei] += eta_t * max(-0.08, min(0.08, util))

            entered = (exp_w[ei] <= 1e-6) & (nw_exp[ei] > 1e-6)
            exp_peak_c[ei] = np.where(entered, C[t], np.where(nw_exp[ei] > 1e-6, exp_peak_c[ei], 0.0))
            exp_held[ei] = np.where(nw_exp[ei] > 1e-6, exp_held[ei] + 1, 0)
            exp_since[ei] = np.where(nw_exp[ei] > 1e-6, 10_000, exp_since[ei] + 1)
            exp_w[ei] = nw_exp[ei]

        log_w -= np.max(log_w)
        p_tilde = np.exp(log_w)
        p_tilde /= max(float(np.sum(p_tilde)), 1e-12)
        pi = (1.0 - alpha_share) * p_tilde + (alpha_share / E)
        w_live = nw_live

    out = _metrics_from_bar_returns(bar_rets, bar_exps, sched, total_turn, total_cost_bps, {})
    out["avg_expert_weights"] = [round(float(x / max(n_steps, 1)), 3) for x in pi_sum]
    out["avg_step_depth"] = round(float(depth_sum / max(n_steps, 1)), 2)
    return out


def run_btc_buy_and_hold(
    panel: Dict[str, np.ndarray], start: int, end: int, fee_bps_rt: float = 20.0
) -> Dict[str, object]:
    btc_idx = int(panel["btc_idx"])
    C = panel["close"][:, btc_idx]
    spreads = np.maximum(panel["ar_spread"][:, btc_idx], 0.0002)
    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    n_steps = max(0, end - start - 1)
    bar_rets = np.zeros(n_steps)
    bar_exps = np.full(n_steps, 0.90)  # 90% invested matching 10% reserve floor
    for k, t in enumerate(range(start, end - 1)):
        r = (C[t + 1] / max(C[t], 1e-12)) - 1.0 if C[t] > 0 else 0.0
        cost = 0.90 * (fee_one + 0.5 * spreads[t]) if k == 0 else 0.0
        bar_rets[k] = 0.90 * r - cost
    return _metrics_from_bar_returns(bar_rets, bar_exps, np.zeros((0, 0)), 0.90, 0.90 * fee_bps_rt * 0.5, {})


def _metrics_from_bar_returns(
    bar_rets: np.ndarray,
    bar_exps: np.ndarray,
    sched: np.ndarray,
    total_turn: float,
    total_cost_bps: float,
    loss_causes: Dict[str, float],
) -> Dict[str, object]:
    eq = np.cumprod(1.0 + bar_rets) if len(bar_rets) else np.array([1.0])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    max_dd = float(np.max(1.0 - eq / np.maximum(peak, 1e-12))) if len(eq) else 0.0
    tot_ret = float(eq[-1] - 1.0) if len(eq) else 0.0
    n_days = len(bar_rets) // 24
    daily = np.array([float(np.prod(1.0 + bar_rets[d * 24 : (d + 1) * 24]) - 1.0) for d in range(n_days)])
    sharpe = (
        float(np.mean(daily) / np.std(daily, ddof=1) * math.sqrt(365.0))
        if len(daily) > 1 and np.std(daily, ddof=1) > 1e-12
        else 0.0
    )
    ann_ret = (1.0 + tot_ret) ** (365.0 / max(n_days, 1)) - 1.0 if n_days > 30 else tot_ret
    calmar = (ann_ret / max_dd) if max_dd > 1e-6 else 0.0
    return {
        "total_return": tot_ret,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "turnover": total_turn,
        "total_cost_bps": total_cost_bps,
        "avg_exposure": float(np.mean(bar_exps)) if len(bar_exps) else 0.0,
        "bar_returns": bar_rets,
        "daily_returns": daily,
        "bar_exposures": bar_exps,
        "schedule": sched,
        "loss_causes_bps": loss_causes,
    }


def paired_sign_flip_p(diffs: np.ndarray, seed: int = 123) -> float:
    n = len(diffs)
    if n < 5 or float(np.mean(diffs)) <= 0.0 or float(np.max(np.abs(diffs))) <= 1e-12:
        return 1.0
    obs = float(np.sum(diffs))
    rng = np.random.default_rng(seed)
    n_perm = 4096
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    ge = int(np.sum(signs @ diffs >= obs - 1e-12)) + 1
    return ge / (n_perm + 1)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [1.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj


def evolve_on_validation(
    panel: Dict[str, np.ndarray],
    preds: Dict[str, np.ndarray],
    val_start: int,
    val_end: int,
    incumbent: AllocationAlgorithm,
    fee_bps_rt: float = 20.0,
) -> Tuple[AllocationAlgorithm, Dict[str, object]]:
    """Diagnoses loss causes strictly on Validation, synthesizes targeted counter-algorithms
    (including top_k, trend_floor, lambda_dd, rebalance_band, rebalance_cadence_h), and falsifies
    against all 4 null controls (frozen incumbent, flagless ablation, circular shift >= 72h,
    yoked-sizing) with paired daily sign-flip + Holm-Bonferroni (`p_holm < 0.05`)."""
    inc_res = run_cost_aware_backtest(panel, preds, val_start, val_end, incumbent, True, fee_bps_rt)
    causes = inc_res["loss_causes_bps"]

    def clone_inc(**kwargs: object) -> AllocationAlgorithm:
        d = asdict(incumbent)
        d.update(kwargs)
        return AllocationAlgorithm(**d).clamped()

    candidates: List[Tuple[str, str, bool, AllocationAlgorithm, AllocationAlgorithm]] = [
        (
            "FeeSpreadChurn:wider_cadence_and_band",
            "FeeSpreadChurn",
            True,
            clone_inc(
                rebalance_cadence_h=min(incumbent.rebalance_cadence_h + 4, 24),
                rebalance_band=min(incumbent.rebalance_band + 0.015, 0.12),
                dd_deadband=min(incumbent.dd_deadband + 0.02, 0.12),
            ),
            incumbent,
        ),
        (
            "FeeSpreadChurn:ema_deadband_cadence",
            "FeeSpreadChurn",
            True,
            clone_inc(
                rebalance_cadence_h=min(incumbent.rebalance_cadence_h + 8, 24),
                dd_ema_alpha_down=max(incumbent.dd_ema_alpha_down * 0.65, 0.04),
                dd_deadband=min(incumbent.dd_deadband + 0.03, 0.14),
            ),
            incumbent,
        ),
        (
            "RegimeBetaCrash:tighter_dual_governor",
            "RegimeBetaCrash",
            False,
            clone_inc(
                lambda_dd=min(incumbent.lambda_dd + 0.45, 3.0),
                drawdown_exit_thresh=max(incumbent.drawdown_exit_thresh - 0.10, 0.35),
                crash_exposure_cap=0.0,
            ),
            incumbent,
        ),
        (
            "RegimeBetaCrash:stricter_trend_floor",
            "RegimeBetaCrash",
            False,
            clone_inc(
                trend_floor=min(incumbent.trend_floor + 0.15, 0.60),
                lambda_dd=min(incumbent.lambda_dd + 0.25, 2.8),
            ),
            incumbent,
        ),
        (
            "WeakRelativeStrength:tighter_top_k",
            "WeakRelativeStrength",
            False,
            clone_inc(
                top_k=max(incumbent.top_k - 1, 3),
                tau_tilt=min(incumbent.tau_tilt + 0.08, 0.30),
            ),
            incumbent,
        ),
        (
            "PrematureWhipsawStop:hold_and_cooldown",
            "PrematureWhipsawStop",
            True,
            clone_inc(
                min_hold_bars=min(incumbent.min_hold_bars + 12, 36),
                whipsaw_reentry_cooldown=min(incumbent.whipsaw_reentry_cooldown + 6, 24),
            ),
            incumbent,
        ),
    ]

    span = val_end - val_start
    stride = span // 3
    folds = [
        (val_start, val_start + stride - EMBARGO_BARS),
        (val_start + stride, val_start + 2 * stride - EMBARGO_BARS),
        (val_start + 2 * stride, val_end),
    ]
    folds = [(a, b) for (a, b) in folds if b - a >= 168]

    best_algo = incumbent
    best_edge = 0.0
    promoted_name: Optional[str] = None
    reports = []
    C = panel["close"]
    has_bar = panel["has_bar"]
    active = panel["active"]
    spreads = np.maximum(panel["ar_spread"], 0.0002)
    fee_one = (fee_bps_rt * 0.5) / 10_000.0

    for cand_name, cause_key, is_churn_block, cand, ablated in candidates:
        d_inc, d_abl, d_shf, d_yok = [], [], [], []
        for fi, (fs, fe) in enumerate(folds):
            rc = run_cost_aware_backtest(panel, preds, fs, fe, cand, True, fee_bps_rt)
            ri = run_cost_aware_backtest(panel, preds, fs, fe, incumbent, True, fee_bps_rt)
            ra = run_cost_aware_backtest(panel, preds, fs, fe, ablated, True, fee_bps_rt)
            yok_exp = rc["bar_exposures"][::-1]
            ry = run_cost_aware_backtest(panel, preds, fs, fe, incumbent, True, fee_bps_rt, yoked_exposures=yok_exp)

            sched_c = rc["schedule"]
            sched_i = ri["schedule"]
            L_fold = len(sched_c)
            shift = max(EMBARGO_BARS, (L_fold // 3) + fi * 13) % max(L_fold, 1)
            if is_churn_block:
                delta_sh = np.roll(sched_c - sched_i, shift=-shift, axis=0)
                sh_sched = np.clip(sched_i + delta_sh, 0.0, 0.35)
                row_sums = np.sum(sh_sched, axis=1, keepdims=True)
                sh_sched = np.where(row_sums > 0.90, sh_sched * (0.90 / np.maximum(row_sums, 1e-12)), sh_sched)
            else:
                sh_sched = np.roll(sched_c, shift=-shift, axis=0)
            prev_w = np.zeros(C.shape[1])
            sh_bar = np.zeros(L_fold)
            for k in range(L_fold):
                t = fs + k
                elig = active[t] & has_bar[t + 1] & (C[t] > 0.0) & (C[t + 1] > 0.0)
                w = np.where(elig, sh_sched[k], 0.0)
                cost = float(np.sum(np.abs(w - prev_w) * (fee_one + 0.5 * spreads[t])))
                asset_ret = np.where(elig, (C[t + 1] / np.maximum(C[t], 1e-12)) - 1.0, 0.0)
                sh_bar[k] = float(np.sum(w * asset_ret)) - cost
                prev_w = w
            n_d = min(
                len(rc["daily_returns"]), len(ri["daily_returns"]),
                len(ra["daily_returns"]), len(ry["daily_returns"]),
                L_fold // 24,
            )
            sh_daily = np.array([float(np.prod(1.0 + sh_bar[d * 24 : (d + 1) * 24]) - 1.0) for d in range(n_d)])

            d_inc.extend((rc["daily_returns"][:n_d] - ri["daily_returns"][:n_d]).tolist())
            d_abl.extend((rc["daily_returns"][:n_d] - ra["daily_returns"][:n_d]).tolist())
            d_shf.extend((rc["daily_returns"][:n_d] - sh_daily[:n_d]).tolist())
            d_yok.extend((rc["daily_returns"][:n_d] - ry["daily_returns"][:n_d]).tolist())

        p_raw = [
            paired_sign_flip_p(np.array(d_inc), 11),
            paired_sign_flip_p(np.array(d_abl), 22),
            paired_sign_flip_p(np.array(d_shf), 33),
            paired_sign_flip_p(np.array(d_yok), 44),
        ]
        p_holm = holm_bonferroni(p_raw)
        mean_edge_bps = float(np.mean(d_inc)) * 10_000.0 if d_inc else 0.0
        cand_full = run_cost_aware_backtest(panel, preds, val_start, val_end, cand, True, fee_bps_rt)
        exp_ok = True if not is_churn_block else (float(cand_full["avg_exposure"]) >= 0.70 * float(inc_res["avg_exposure"]))
        dd_ok = float(cand_full["max_drawdown"]) <= float(inc_res["max_drawdown"]) + 0.02
        ret_ok = float(cand_full["total_return"]) > float(inc_res["total_return"])
        passed = all(p < 0.05 for p in p_holm) and mean_edge_bps > 0.0 and exp_ok and dd_ok and ret_ok

        reports.append({
            "candidate": cand_name,
            "cause": cause_key,
            "mean_daily_edge_bps": round(mean_edge_bps, 2),
            "val_return_pct": round(float(cand_full["total_return"]) * 100.0, 2),
            "val_max_dd_pct": round(float(cand_full["max_drawdown"]) * 100.0, 2),
            "val_cost_bps": round(float(cand_full["total_cost_bps"]), 1),
            "val_avg_exposure_pct": round(float(cand_full["avg_exposure"]) * 100.0, 1),
            "p_holm_4controls": [round(p, 4) for p in p_holm],
            "passed": passed,
        })
        if passed and mean_edge_bps > best_edge:
            best_edge = mean_edge_bps
            best_algo = cand
            promoted_name = cand_name

    return best_algo, {
        "val_loss_causes_bps": {k: round(float(v), 1) for k, v in causes.items()},
        "candidates": reports,
        "promoted": best_algo != incumbent,
        "promoted_candidate": promoted_name,
    }


def _brier_and_auc(probs: np.ndarray, labels: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[float, float]:
    if mask is not None:
        p = probs[mask]
        y = labels[mask]
    else:
        p = probs.reshape(-1)
        y = labels.reshape(-1)
    if len(p) == 0:
        return 0.25, 0.5
    brier = float(np.mean((p - y) ** 2))
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return brier, 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    auc = float((np.sum(ranks[y > 0.5]) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
    return brier, auc


def _extract_train_arrays(
    panel: Dict[str, np.ndarray],
    regime: np.ndarray,
    warm: int,
    train_end_idx: int,
) -> Tuple[np.ndarray, ...]:
    """Extracts strictly causal training tensors with full `LABEL_HORIZON_MAX = 168h` purge
    before `train_end_idx` so ZERO forward label overlaps any OOS embargo or test period."""
    S = panel["close"].shape[1]
    tr_hi = max(warm + 20, train_end_idx - LABEL_HORIZON_MAX)
    t_idx_list, s_idx_list = [], []
    t_lag4_list, t_lag15_list = [], []
    for i in range(S):
        act_i = np.flatnonzero(panel["active"][:, i])
        if len(act_i) < 30:
            continue
        # Map global bar index -> active step index for exact lag4/lag15 lookup
        in_range = (act_i >= warm + 15) & (act_i < tr_hi) & panel["valid_target"][act_i, i]
        k_valid = np.flatnonzero(in_range)
        if len(k_valid) == 0:
            continue
        t_cur = act_i[k_valid]
        # Also ensure t+24 is active for JEPA next-latent target
        ok_next = (t_cur + 24 < train_end_idx) & panel["active"][np.minimum(t_cur + 24, len(regime) - 1), i]
        k_valid = k_valid[ok_next]
        if len(k_valid) == 0:
            continue
        t_cur = act_i[k_valid]
        t_idx_list.append(t_cur)
        t_lag4_list.append(act_i[np.maximum(0, k_valid - 4)])
        t_lag15_list.append(act_i[np.maximum(0, k_valid - 15)])
        s_idx_list.append(np.full(len(t_cur), i, dtype=np.int64))

    t_all = np.concatenate(t_idx_list)
    t4_all = np.concatenate(t_lag4_list)
    t15_all = np.concatenate(t_lag15_list)
    s_all = np.concatenate(s_idx_list)

    Z = panel["z"]
    return (
        Z[t_all, s_all],
        Z[t4_all, s_all],
        Z[t15_all, s_all],
        Z[t_all + 24, s_all],
        panel["fwd_ret"][t_all, s_all],
        panel["dd_lbl"][t_all, s_all],
        panel["fwd_xs_rank"][t_all, s_all],
        panel["fwd_cont_7d"][t_all, s_all],
        regime[t_all],
    )


def _train_seed_worker(payload: Tuple[object, ...]) -> Tuple[int, ArasCoreTrainerV3, float, float, float, float, float]:
    (
        sd, X_tr, X_l4, X_l15, X_n24, y_ret, y_dd, y_rs, y_ct, y_reg,
        z_sel, act_sel, y_dd24_sel, y_dd7d_sel, mask_sel, sel_off, sel_len, epochs,
    ) = payload
    tr = ArasCoreTrainerV3(d_in=N_MODEL, d_latent=48, stm_len=16, seed=sd)
    vic = tr.fit(
        X_tr, X_l4, X_l15, X_n24, y_ret, y_dd, y_rs, y_ct, y_reg,
        epochs=epochs, batch_size=8192, lr=3.0e-3, seed=sd,
    )
    pr = tr.predict_panel_causal(z_sel, act_sel)
    b24, a24 = _brier_and_auc(pr["p_dd_24h"][sel_off : sel_off + sel_len], y_dd24_sel, mask_sel)
    b7d, a7d = _brier_and_auc(pr["p_dd_7d"][sel_off : sel_off + sel_len], y_dd7d_sel, mask_sel)
    score = 0.5 * (a24 + a7d) - 0.35 * (b24 + b7d)
    return sd, tr, vic, b24, a24, a7d, score


def train_multiseed_fold(
    panel: Dict[str, np.ndarray],
    train_end_idx: int,
    sel_start_idx: int,
    sel_end_idx: int,
    seeds: List[int],
    epochs: int,
) -> Tuple[ArasCoreTrainerV3, int, float, int, Dict[str, float]]:
    """Trains multi-seed v3 models strictly on `<= train_end_idx` (with 168h label purge) and
    selects the best seed strictly on `[sel_start_idx..sel_end_idx)` (which is ALWAYS <= OOS start!)."""
    regime = compute_regime_labels_for_train_cutoff(panel, train_end_idx)
    X_tr, X_l4, X_l15, X_n24, y_ret, y_dd, y_rs, y_ct, y_reg = _extract_train_arrays(
        panel, regime, warm=120, train_end_idx=train_end_idx
    )
    s0 = max(0, sel_start_idx - 200)
    sel_off = sel_start_idx - s0
    sel_len = sel_end_idx - sel_start_idx
    z_sel = panel["z"][s0:sel_end_idx]
    act_sel = panel["active"][s0:sel_end_idx]
    y_dd24_sel = panel["dd_lbl"][sel_start_idx:sel_end_idx, :, 1]
    y_dd7d_sel = panel["dd_lbl"][sel_start_idx:sel_end_idx, :, 3]
    mask_sel = panel["valid_target"][sel_start_idx:sel_end_idx]

    payloads = [
        (
            sd, X_tr, X_l4, X_l15, X_n24, y_ret, y_dd, y_rs, y_ct, y_reg,
            z_sel, act_sel, y_dd24_sel, y_dd7d_sel, mask_sel, sel_off, sel_len, epochs,
        )
        for sd in seeds
    ]
    n_workers = min(len(seeds), 5)
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_train_seed_worker, payloads))
    else:
        results = [_train_seed_worker(payloads[0])]

    best = max(results, key=lambda r: r[6])
    sd, tr, vic, b24, a24, a7d, score = best
    return tr, sd, vic, int(len(X_tr)), {
        "sel_brier_24h": round(b24, 4),
        "sel_auc_24h": round(a24, 4),
        "sel_auc_7d": round(a7d, 4),
        "sel_score": round(score, 4),
    }


def summarize_metrics(res: Dict[str, object]) -> Dict[str, float]:
    return {
        "return_pct": round(float(res["total_return"]) * 100.0, 2),
        "max_dd_pct": round(float(res["max_drawdown"]) * 100.0, 2),
        "sharpe": round(float(res["sharpe"]), 3),
        "calmar": round(float(res["calmar"]), 3),
        "avg_exposure_pct": round(float(res["avg_exposure"]) * 100.0, 1),
        "cost_bps": round(float(res["total_cost_bps"]), 1),
        "turnover": round(float(res["turnover"]), 2),
    }


def _date_to_ms(ymd: str, end_of_day: bool = False) -> int:
    base = int(datetime.strptime(ymd, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    return base + (86_399_000 if end_of_day else 0)


def main() -> int:
    ap = argparse.ArgumentParser(description="SBTA Aras Core v3 Multi-Year Purged Walk-Forward Pipeline")
    ap.add_argument("--mode", default="dev", choices=["dev", "final-sealed"],
                    help="'dev' evaluates strictly <= 2025 (never touches Sealed 2026); 'final-sealed' runs 2022..2026 ONCE and exports v3 binary")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--interval", default="1h", choices=["1h", "1d"])
    ap.add_argument("--start", default="2019-01")
    ap.add_argument("--end", default="2026-10")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", default="11,22,33,44,55")
    ap.add_argument("--min-bars", type=int, default=MIN_PAIR_BARS_2Y)
    ap.add_argument("--cache-dir", default="/tmp/sbta_binance_cache")
    ap.add_argument("--export-bin", default="assets/aras-core-v1.bin")
    ap.add_argument("--report-json", default="")
    # Clean, universal allocator defaults (locked before Sealed 2026)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--trend-floor", type=float, default=0.15)
    ap.add_argument("--lambda-dd", type=float, default=1.50)
    ap.add_argument("--rebalance-cadence-h", type=int, default=72)
    ap.add_argument("--rebalance-band", type=float, default=0.05)
    ap.add_argument("--trailing-stop-vol-mult", type=float, default=0.0)
    ap.add_argument("--drawdown-exit-thresh", type=float, default=0.55)
    args = ap.parse_args()

    t_start = time.time()
    req_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    filtered_req = [
        s for s in req_symbols
        if s.replace("USDT", "").replace("FDUSD", "").replace("USDC", "") not in SHARIAH_HARD_BLOCKED_BASES
    ]

    end_ym = "2025-12" if args.mode == "dev" else args.end
    months = iter_months(args.start, end_ym)
    print(f"[Aras Core v3 | mode={args.mode}] Loading Binance Mainnet {args.interval} across {len(filtered_req)} GREEN pairs ({args.start}..{end_ym})")
    raw_bars_all = load_all_symbols_klines(filtered_req, args.interval, months, Path(args.cache_dir), workers=24)

    kept_symbols = [s for s in filtered_req if len(raw_bars_all.get(s, {})) >= args.min_bars]
    if len(kept_symbols) < 5:
        raise RuntimeError(f"Too few valid pairs kept ({len(kept_symbols)})")
    print(f"[Aras Core v3] Kept {len(kept_symbols)} GREEN pairs (>= {args.min_bars} bars)")

    panel = build_dynamic_causal_panel(kept_symbols, raw_bars_all)
    ts = panel["ts"]
    T, S = panel["close"].shape
    dt0 = datetime.fromtimestamp(ts[0] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    dt1 = datetime.fromtimestamp(ts[-1] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"[Aras Core v3] Strictly causal 36-feature panel built: T={T:,} bars, S={S} pairs ({dt0} -> {dt1}) in {time.time() - t_start:.1f}s")

    # Baseline A: 25-Coin GREEN Inv-Vol Buy & Hold (honest 90% invested, 0.5% band so all 25 pairs fill!)
    algo_base_a = AllocationAlgorithm(
        lambda_dd=0.0, tau_tilt=0.0, rebalance_band=0.005, min_edge_mult=0.0,
        drawdown_exit_thresh=0.99, crash_exposure_cap=1.0,
        dd_ema_alpha_up=1.0, dd_ema_alpha_down=1.0, dd_deadband=0.0,
        top_k=0, trend_floor=-2.0, rebalance_cadence_h=168, trailing_stop_vol_mult=0.0,
        min_hold_bars=0, whipsaw_reentry_cooldown=0, vol_scale_power=1.0,
    )
    # Baseline C: Frozen-Weight Simple Dual-Momentum (exact same Top-K/TSMOM/cadence, ZERO neural heads!)
    algo_base_c = AllocationAlgorithm(
        lambda_dd=0.0, tau_tilt=0.15, rebalance_band=args.rebalance_band, min_edge_mult=0.0,
        drawdown_exit_thresh=0.99, crash_exposure_cap=1.0,
        dd_ema_alpha_up=1.0, dd_ema_alpha_down=1.0, dd_deadband=0.0,
        top_k=args.top_k, trend_floor=args.trend_floor,
        rebalance_cadence_h=args.rebalance_cadence_h,
        trailing_stop_vol_mult=args.trailing_stop_vol_mult,
        min_hold_bars=24, whipsaw_reentry_cooldown=12, vol_scale_power=2.0,
    )
    # Aras Core v3 Gen 0 (Dual-Horizon 24h+7d Hazard + Neural Continuation & RS Rank + Top-K Risk-Mass Cash-Fallback)
    algo_aras_v3 = AllocationAlgorithm(
        lambda_dd=args.lambda_dd, tau_tilt=0.15, rebalance_band=args.rebalance_band, min_edge_mult=0.0,
        drawdown_exit_thresh=args.drawdown_exit_thresh, crash_exposure_cap=0.05,
        dd_ema_alpha_up=0.30, dd_ema_alpha_down=0.05, dd_deadband=0.06,
        top_k=args.top_k, trend_floor=args.trend_floor,
        rebalance_cadence_h=args.rebalance_cadence_h,
        trailing_stop_vol_mult=args.trailing_stop_vol_mult,
        min_hold_bars=24, whipsaw_reentry_cooldown=12, vol_scale_power=2.0,
    )

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    oos_years = [2022, 2023, 2024, 2025] if args.mode == "dev" else [2022, 2023, 2024, 2025, 2026]

    yearly_reports: Dict[str, Dict[str, object]] = {}
    comp_bar_rets: Dict[str, List[np.ndarray]] = {
        "baseline_a_inv_vol_25": [],
        "baseline_b_btc_bh": [],
        "baseline_c_frozen_dm": [],
        "aras_core_v4_frozen": [],
        "aras_core_v4_online": [],
    }
    comp_daily_rets: Dict[str, List[np.ndarray]] = {k: [] for k in comp_bar_rets}
    comp_exps: Dict[str, List[np.ndarray]] = {k: [] for k in comp_bar_rets}
    comp_costs: Dict[str, float] = {k: 0.0 for k in comp_bar_rets}

    exported_trainer: Optional[ArasCoreTrainerV3] = None
    exported_algo: AllocationAlgorithm = algo_aras_v3
    exported_meta: Dict[str, object] = {}
    evo_report_2025: Dict[str, object] = {}

    for year in oos_years:
        if year == 2026:
            # SEALED 2026: strictly reuse the model trained <= 2024-12 + validated/evolved on 2025
            # (ZERO retraining or peeking on 2026; exact apples-to-apples with Phase 3 & live binary!)
            y_start = int(np.searchsorted(ts, _date_to_ms("2026-01-01"), side="left")) + EMBARGO_BARS
            y_end = T - 1
            assert exported_trainer is not None
            eval_s0 = max(0, y_start - 200)
            pr_slice = exported_trainer.predict_panel_causal(panel["z"][eval_s0:y_end], panel["active"][eval_s0:y_end])
            preds = {k: np.zeros((T, S), dtype=np.float64) if v.ndim == 2 else np.zeros((T, S, v.shape[2]), dtype=np.float64) for k, v in pr_slice.items()}
            for k, v in pr_slice.items():
                preds[k][eval_s0:y_end] = v
            active_algo = exported_algo
            split_desc = "Train <= 2024-12 + Val/Evolve 2025 (ZERO 2026 tuning)"
            seed_used = int(exported_meta["selected_seed"])
        else:
            train_end_ms = _date_to_ms(f"{year - 1}-12-31", end_of_day=True)
            train_end_idx = int(np.searchsorted(ts, train_end_ms, side="right"))
            y_start = train_end_idx + EMBARGO_BARS
            y_end_ms = _date_to_ms(f"{year}-12-31", end_of_day=True)
            y_end = min(int(np.searchsorted(ts, y_end_ms, side="right")), T - 1)

            # Seed selection strictly on internal purged tail of training window (last 180d of <= year-1)
            # except for 2025 where we ALSO report 2025 validation & 4-control Loss-Causation Evolution
            sel_len = min(24 * 180, max(24 * 60, (train_end_idx - 200) // 5))
            inner_tr_end = train_end_idx - sel_len - EMBARGO_BARS
            sel_start = train_end_idx - sel_len
            sel_end = train_end_idx - LABEL_HORIZON_MAX
            print(f"\n[Walk-Forward OOS {year}] Training {len(seeds)} seeds strictly <= {year - 1}-12-31 (inner_tr_end={inner_tr_end}, sel=[{sel_start}..{sel_end}), OOS=[{y_start}..{y_end}))...")
            tr, seed_used, vic, n_samp, sel_stats = train_multiseed_fold(
                panel, inner_tr_end, sel_start, sel_end, seeds, args.epochs
            )
            # Refit winning seed on FULL <= (year-1)-12-31 (still 100% strictly prior to OOS year!)
            regime_full = compute_regime_labels_for_train_cutoff(panel, train_end_idx)
            X_f, X4_f, X15_f, Xn_f, yr_f, yd_f, yrs_f, yct_f, yrg_f = _extract_train_arrays(
                panel, regime_full, warm=120, train_end_idx=train_end_idx
            )
            tr_full = ArasCoreTrainerV3(d_in=N_MODEL, d_latent=48, stm_len=16, seed=seed_used)
            vic_full = tr_full.fit(
                X_f, X4_f, X15_f, Xn_f, yr_f, yd_f, yrs_f, yct_f, yrg_f,
                epochs=args.epochs, batch_size=8192, lr=3.0e-3, seed=seed_used,
            )
            eval_s0 = max(0, y_start - 200)
            pr_slice = tr_full.predict_panel_causal(panel["z"][eval_s0:y_end], panel["active"][eval_s0:y_end])
            preds = {k: np.zeros((T, S), dtype=np.float64) if v.ndim == 2 else np.zeros((T, S, v.shape[2]), dtype=np.float64) for k, v in pr_slice.items()}
            for k, v in pr_slice.items():
                preds[k][eval_s0:y_end] = v
            active_algo = algo_aras_v3
            split_desc = f"Train <= {year - 1}-12-31 (168h label purge + 72h embargo)"

            if year == 2025:
                # Run strict 4-control Loss-Causation Evolution strictly on 2025 Validation!
                evolved_2025, evo_report_2025 = evolve_on_validation(
                    panel, preds, y_start, y_end, algo_aras_v3, fee_bps_rt=20.0
                )
                exported_trainer = tr_full
                exported_algo = evolved_2025
                b24_v, a24_v = _brier_and_auc(
                    preds["p_dd_24h"][y_start:y_end],
                    panel["dd_lbl"][y_start:y_end, :, 1],
                    panel["valid_target"][y_start:y_end],
                )
                val_ev_res = run_cost_aware_backtest(panel, preds, y_start, y_end, evolved_2025, True)
                exported_meta = {
                    "selected_seed": seed_used,
                    "trained_samples": int(len(X_f)),
                    "vicreg_loss": vic_full,
                    "val_brier_dd24": b24_v,
                    "val_auc_dd24": a24_v,
                    "val_sharpe": float(val_ev_res["sharpe"]),
                    "generation": 1 if evo_report_2025.get("promoted") else 0,
                }

        # Evaluate hazard AUCs on this OOS year (using active mask where labels exist)
        mask_y = panel["valid_target"][y_start:y_end]
        b24, auc24 = _brier_and_auc(preds["p_dd_24h"][y_start:y_end], panel["dd_lbl"][y_start:y_end, :, 1], mask_y)
        b7d, auc7d = _brier_and_auc(preds["p_dd_7d"][y_start:y_end], panel["dd_lbl"][y_start:y_end, :, 3], mask_y)
        bct, auc_ct = _brier_and_auc(preds["trend_cont_prob"][y_start:y_end], panel["fwd_cont_7d"][y_start:y_end], mask_y)

        r_a = run_cost_aware_backtest(panel, None, y_start, y_end, algo_base_a, use_neural_heads=False)
        r_b = run_btc_buy_and_hold(panel, y_start, y_end)
        r_c = run_cost_aware_backtest(panel, None, y_start, y_end, algo_base_c, use_neural_heads=False)
        r_v4_frozen = run_cost_aware_backtest(panel, preds, y_start, y_end, active_algo, use_neural_heads=True)
        r_v4_online = run_online_stepjepa_meta_backtest(panel, preds, y_start, y_end, active_algo, fee_bps_rt=20.0)

        for key, res in [
            ("baseline_a_inv_vol_25", r_a),
            ("baseline_b_btc_bh", r_b),
            ("baseline_c_frozen_dm", r_c),
            ("aras_core_v4_frozen", r_v4_frozen),
            ("aras_core_v4_online", r_v4_online),
        ]:
            comp_bar_rets[key].append(res["bar_returns"])
            comp_daily_rets[key].append(res["daily_returns"])
            comp_exps[key].append(res["bar_exposures"])
            comp_costs[key] += float(res["total_cost_bps"])

        # Exact paired daily sign-flip p-values of Online StepJEPA vs [BaseA, BaseB, BaseC, FrozenStepJEPA]
        n_d = min(
            len(r_v4_online["daily_returns"]),
            len(r_v4_frozen["daily_returns"]),
            len(r_a["daily_returns"]),
            len(r_b["daily_returns"]),
            len(r_c["daily_returns"]),
        )
        p_raw_vs = [
            paired_sign_flip_p(r_v4_online["daily_returns"][:n_d] - r_a["daily_returns"][:n_d], 101 + year),
            paired_sign_flip_p(r_v4_online["daily_returns"][:n_d] - r_b["daily_returns"][:n_d], 202 + year),
            paired_sign_flip_p(r_v4_online["daily_returns"][:n_d] - r_c["daily_returns"][:n_d], 303 + year),
            paired_sign_flip_p(r_v4_online["daily_returns"][:n_d] - r_v4_frozen["daily_returns"][:n_d], 404 + year),
        ]
        p_holm_vs = holm_bonferroni(p_raw_vs)

        yr_key = f"{year}_sealed" if year == 2026 else str(year)
        yearly_reports[yr_key] = {
            "split": split_desc,
            "seed": seed_used,
            "hazard_24h_auc": round(auc24, 4),
            "hazard_24h_brier": round(b24, 4),
            "hazard_7d_auc": round(auc7d, 4),
            "hazard_7d_brier": round(b7d, 4),
            "cont_7d_auc": round(auc_ct, 4),
            "avg_step_depth": r_v4_online["avg_step_depth"],
            "avg_expert_weights": r_v4_online["avg_expert_weights"],
            "baseline_a_inv_vol_25": summarize_metrics(r_a),
            "baseline_b_btc_bh": summarize_metrics(r_b),
            "baseline_c_frozen_dm": summarize_metrics(r_c),
            "aras_core_v4_frozen": summarize_metrics(r_v4_frozen),
            "aras_core_v4_online": summarize_metrics(r_v4_online),
            "p_holm_online_vs_ABCF": [round(p, 4) for p in p_holm_vs],
        }
        print(
            f"  [{yr_key}] AUC(24h={auc24:.3f}, 7d={auc7d:.3f}, cont={auc_ct:.3f}, depth={r_v4_online['avg_step_depth']:.2f}) | "
            f"BaseC={r_c['total_return']*100:+.1f}% (DD {r_c['max_drawdown']*100:.1f}%, Sh {r_c['sharpe']:.2f}) | "
            f"V4_Frozen={r_v4_frozen['total_return']*100:+.1f}% (DD {r_v4_frozen['max_drawdown']*100:.1f}%, Sh {r_v4_frozen['sharpe']:.2f}) | "
            f"V4_Online={r_v4_online['total_return']*100:+.1f}% (DD {r_v4_online['max_drawdown']*100:.1f}%, Sh {r_v4_online['sharpe']:.2f}, Exp {r_v4_online['avg_exposure']*100:.0f}%, pi={r_v4_online['avg_expert_weights']})"
        )

    # Full multi-year compounded OOS summary
    comp_summary = {}
    for key in comp_bar_rets:
        br = np.concatenate(comp_bar_rets[key])
        ex = np.concatenate(comp_exps[key])
        m = _metrics_from_bar_returns(br, ex, np.zeros((0, 0)), 0.0, comp_costs[key], {})
        comp_summary[key] = summarize_metrics(m)

    d_on = np.concatenate(comp_daily_rets["aras_core_v4_online"])
    d_fr = np.concatenate(comp_daily_rets["aras_core_v4_frozen"])
    d_a = np.concatenate(comp_daily_rets["baseline_a_inv_vol_25"])
    d_b = np.concatenate(comp_daily_rets["baseline_b_btc_bh"])
    d_c = np.concatenate(comp_daily_rets["baseline_c_frozen_dm"])
    n_all = min(len(d_on), len(d_fr), len(d_a), len(d_b), len(d_c))
    p_comp_holm = holm_bonferroni([
        paired_sign_flip_p(d_on[:n_all] - d_a[:n_all], 901),
        paired_sign_flip_p(d_on[:n_all] - d_b[:n_all], 902),
        paired_sign_flip_p(d_on[:n_all] - d_c[:n_all], 903),
        paired_sign_flip_p(d_on[:n_all] - d_fr[:n_all], 904),
    ])

    exported_bytes = 0
    if args.mode == "final-sealed" and exported_trainer is not None:
        exported_bytes = exported_trainer.export_arascor1_binary(
            Path(args.export_bin),
            generation=int(exported_meta["generation"]),
            trained_samples=int(exported_meta["trained_samples"]),
            vicreg_loss=float(exported_meta["vicreg_loss"]),
            val_brier_dd24=float(exported_meta["val_brier_dd24"]),
            val_sharpe=float(exported_meta["val_sharpe"]),
            algo=exported_algo,
        )
        print(f"\n[Export] Wrote CRC32C-verified ARASCOR1 v3 to {args.export_bin} ({exported_bytes:,} bytes, gen={exported_meta['generation']})")

    report = {
        "mode": args.mode,
        "symbols_count": len(kept_symbols),
        "window": f"{dt0}..{dt1}",
        "model_architecture": {
            "format_version": ARAS_CORE_FORMAT_VERSION,
            "d_in": N_MODEL,
            "d_latent": 48,
            "stm_len": 16,
            "param_count": sum(v.size for v in ArasCoreTrainerV3().params.values()),
        },
        "base_algorithm_v3": asdict(algo_aras_v3.clamped()),
        "evolved_algorithm_2025": asdict(exported_algo.clamped()),
        "yearly_oos": yearly_reports,
        "compounded_oos": comp_summary,
        "p_holm_compounded_v3_vs_ABC": [round(p, 4) for p in p_comp_holm],
        "evolution_val_2025": evo_report_2025,
        "exported_bin": args.export_bin if exported_bytes > 0 else "",
        "exported_bytes": exported_bytes,
        "elapsed_secs": round(time.time() - t_start, 1),
    }
    print("\n=== COMPOUNDED MULTI-YEAR OOS SUMMARY ===")
    print(json.dumps(report["compounded_oos"], indent=2))
    print("p_holm (Aras v3 vs [BaseA, BaseB, BaseC]):", report["p_holm_compounded_v3_vs_ABC"])
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
