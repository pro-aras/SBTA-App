#!/usr/bin/env python3
"""
SBTA Aras Core (v3.3.0 Phase 3) Zero-Key Multi-Year Historical Data, Multi-Seed Training,
Causal Asymmetric EMA + Deadband Hysteresis, Purged Walk-Forward Backtest & Loss-Causation
Algorithm Evolution Pipeline.

- Downloads real Binance MAINNET Spot klines (1h / 1d) from https://data.binance.vision
  (NEVER Testnet, zero API keys required) across 20-25 real Halal GREEN Spot pairs.
- Explicitly enforces SBTA's Shariah hard-blocklist (zero SUI/XPL/DOGE/TRX/memecoins/riba).
- Builds strictly causal ragged/dynamic-entry 21-dim features matching `crates/sbta-features`
  (`CausalFeatureExtractor`): early-started pairs contribute full multi-year history while newer
  pairs enter cleanly after 73 bars with ZERO lookahead and ZERO truncation.
- Enforces strict purged walk-forward splits (`Train <= 2024-12-31`, `72h` embargo,
  `Validation 2025`, `72h` embargo, untouched `Sealed Test 2026`).
- Trains multi-seed (`>= 5` seeds) unified `ArasCoreWeights` (`QuantileHead` 4h/24h/72h,
  `DrawdownHazardHead`, `RelativeStrengthRankHead`, `MarketRegimeHead`, and auxiliary JEPA
  latent predictor with VICReg loss), selecting the best seed strictly on Validation (`2025`).
- Implements exact causal asymmetric EMA + deadband hysteresis (`dd_ema_alpha_up`,
  `dd_ema_alpha_down`, `dd_deadband`) matching `src/aras_core.rs::DrawdownHazardSmoother`.
- Runs Loss-Causation Algorithm Evolution (`FeeSpreadChurn`, `PrematureWhipsawStop`,
  `RegimeBetaCrash`, `AdverseEntrySpike`, `WeakRelativeStrength`) strictly on Validation (`2025`)
  against all 4 real null controls (frozen incumbent, true block ablation, circular time-shift
  >= 72h, yoked-sizing) with paired daily sign-flip + Holm-Bonferroni (`p_holm < 0.05`).
- Evaluates ONCE on untouched Sealed Test (`2026`) and exports CRC32C-verified `ARASCOR1` v2
  binary weights compatible byte-for-byte with `src/aras_core.rs::decode_aras_core_binary`.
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
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"

# Mirror of `src/shariah.rs::HARD_BLOCKED_BASES` so blocked assets never enter training.
SHARIAH_HARD_BLOCKED_BASES = {
    "SUI", "XPL", "DOGE", "SHIB", "PEPE", "FLOKI", "LUNA", "LUNC", "FTT", "TRX",
    "1000CAT", "1000CHEEMS", "1MBABYDOGE", "BABYDOGE", "BONK", "WIF", "BOME",
    "MEME", "TURBO", "NEIRO", "HMSTR", "PNUT", "MOG", "BRETT",
    "TMFB", "JPMB", "NFLXB", "TTWOB", "BFUSD", "USDE", "USDS", "RWUSD", "SPYB",
}

# 25 liquid Binance Mainnet Spot Layer-1 / infrastructure Halal GREEN pairs.
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT",
    "AVAXUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "ALGOUSDT",
    "XLMUSDT", "HBARUSDT", "VETUSDT", "FILUSDT", "ICPUSDT",
    "APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT", "LTCUSDT",
    "BCHUSDT", "ETCUSDT", "GRTUSDT", "STXUSDT", "XTZUSDT",
]

ARAS_CORE_MAGIC = b"ARASCOR1"
ARAS_CORE_FORMAT_VERSION = 2
N_MODEL = 21
MIN_HISTORY_BARS = 73
EMBARGO_BARS = 72
MIN_PAIR_BARS_2Y = 17_520  # 2 years of 1h bars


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
# 2. Zero-Key Binance Mainnet Spot Downloader (`data.binance.vision`)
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
    """Downloads all (symbol, month) zips in parallel and parses OHLCV bars cleanly."""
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
# 3. Vectorized Strictly Causal 21-Feature Extractor (Dynamic-Entry Ragged Panel)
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
    # Shift by first finite value for numerical stability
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
    var = np.where(cnt >= 2.0, np.maximum(0.0, (s2 / cnt - m * m) * cnt / np.maximum(cnt - 1.0, 1.0)), 0.0)
    return np.sqrt(var)


def _rolling_mean_std_causal_2d_vec(
    x: np.ndarray, window: int, min_samples: int, clip: float
) -> np.ndarray:
    """Strictly causal rolling z-score over rows `0..L-1` (vectorized across columns)."""
    L, D = x.shape
    out = np.zeros((L, D), dtype=np.float64)
    if L == 0:
        return out
    cs = np.vstack([np.zeros((1, D), dtype=np.float64), np.cumsum(x, axis=0, dtype=np.float64)])
    cs2 = np.vstack([np.zeros((1, D), dtype=np.float64), np.cumsum(x * x, axis=0, dtype=np.float64)])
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
    np.divide(x - mean, sd, out=z, where=valid)
    out = np.where(valid, np.clip(z, -clip, clip), 0.0)
    return out


def _rolling_max_1d(x: np.ndarray, w: int) -> np.ndarray:
    from collections import deque
    dq: deque = deque()
    out = np.empty_like(x)
    for t, val in enumerate(x):
        while dq and dq[-1][1] <= val:
            dq.pop()
        dq.append((t, val))
        while dq and dq[0][0] + w <= t:
            dq.popleft()
        out[t] = dq[0][1]
    return out


def _forward_min_1d(x: np.ndarray, h: int) -> np.ndarray:
    """For each t, returns min(x[t+1 : t+h+1]) using monotonic deque in O(N)."""
    from collections import deque
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= h:
        return out
    dq: deque = deque()
    # Slide window [t+1, t+h] from right to left or standard left-to-right over index j=t+h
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


def build_dynamic_causal_panel(
    symbols: List[str],
    raw_bars: Dict[str, Dict[int, Tuple[float, float, float, float, float]]],
    train_end_ms: int,
) -> Dict[str, np.ndarray]:
    """Builds a strictly causal dynamic-entry panel anchored on BTC timestamps.

    Early-started pairs contribute full history from 2019/2020 onward; newer pairs enter
    cleanly once they have observed `MIN_HISTORY_BARS = 73` bars with ZERO lookahead and
    ZERO cross-split leakage (including train-only `btc_vol_med` for regime labels).
    """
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

    # Per-symbol causal features computed strictly on each symbol's own valid bars (matches Rust).
    ret1 = np.zeros((T, S), dtype=np.float64)
    ret4 = np.zeros((T, S), dtype=np.float64)
    ret24 = np.zeros((T, S), dtype=np.float64)
    ret72 = np.zeros((T, S), dtype=np.float64)
    park24 = np.zeros((T, S), dtype=np.float64)
    park72 = np.zeros((T, S), dtype=np.float64)
    gk24 = np.zeros((T, S), dtype=np.float64)
    gk72 = np.zeros((T, S), dtype=np.float64)
    ar_spread = np.zeros((T, S), dtype=np.float64)
    vol_z = np.zeros((T, S), dtype=np.float64)
    updn_vol = np.zeros((T, S), dtype=np.float64)
    above20 = np.zeros((T, S), dtype=np.float64)
    above100 = np.zeros((T, S), dtype=np.float64)
    has_ma20 = np.zeros((T, S), dtype=bool)
    has_ma100 = np.zeros((T, S), dtype=bool)

    fwd_ret4 = np.zeros((T, S), dtype=np.float64)
    fwd_ret24 = np.zeros((T, S), dtype=np.float64)
    fwd_ret72 = np.zeros((T, S), dtype=np.float64)
    dd_lbl = np.zeros((T, S, 3), dtype=np.float64)
    valid_target = np.zeros((T, S), dtype=bool)

    for i in range(S):
        idx_i = np.flatnonzero(has_bar[:, i])
        L_i = len(idx_i)
        if L_i < MIN_HISTORY_BARS + 72:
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

        p24 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 24)))
        p72 = np.sqrt(np.maximum(0.0, _rolling_mean_1d_vec(park_term, 72)))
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

        ret1[idx_i, i] = r1
        ret4[idx_i, i] = r4
        ret24[idx_i, i] = r24
        ret72[idx_i, i] = r72
        park24[idx_i, i] = p24
        park72[idx_i, i] = p72
        gk24[idx_i, i] = g24
        gk72[idx_i, i] = g72
        ar_spread[idx_i, i] = ars
        vol_z[idx_i, i] = vz
        updn_vol[idx_i, i] = udv
        above20[idx_i, i] = (c > ma20).astype(np.float64)
        above100[idx_i, i] = (c > ma100).astype(np.float64)
        has_ma20[idx_i[19:], i] = True
        has_ma100[idx_i[99:], i] = True

        # Active strictly after MIN_HISTORY_BARS (73 bars observed, 0-based index >= 72)
        active[idx_i[MIN_HISTORY_BARS - 1 :], i] = True

        # Forward targets on symbol's own valid chronological bars (strictly contiguous check <= 76h span)
        fr4 = np.zeros(L_i)
        fr24 = np.zeros(L_i)
        fr72 = np.zeros(L_i)
        fr4[:-4] = lc[4:] - lc[:-4]
        fr24[:-24] = lc[24:] - lc[:-24]
        fr72[:-72] = lc[72:] - lc[:-72]
        fwd_ret4[idx_i, i] = fr4
        fwd_ret24[idx_i, i] = fr24
        fwd_ret72[idx_i, i] = fr72

        for h_idx, H_bars in enumerate([4, 24, 72]):
            min_low = _forward_min_1d(l, H_bars)
            sigma_h = np.maximum(p24 * math.sqrt(H_bars), 0.008)
            dd = np.where(np.isfinite(min_low), 1.0 - min_low / np.maximum(c, 1e-12), 0.0)
            dd_lbl[idx_i, i, h_idx] = (dd > 1.75 * sigma_h).astype(np.float64)

        # Valid training sample iff active AND 72 future bars exist on symbol's timeline
        vt = np.zeros(L_i, dtype=bool)
        vt[MIN_HISTORY_BARS - 1 : L_i - 72] = True
        valid_target[idx_i, i] = vt

    # Cross-sectional context strictly over active symbols at each bar t (zero lookahead!)
    n_ma20 = np.sum(active & has_ma20, axis=1)
    n_ma100 = np.sum(active & has_ma100, axis=1)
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

    btc_peak = _rolling_max_1d(C[:, btc_idx], 720)
    btc_dd = np.where(btc_peak > 1e-12, C[:, btc_idx] / np.maximum(btc_peak, 1e-12) - 1.0, 0.0)
    btc_vov = _rolling_std_1d_vec(park24[:, btc_idx], 168)

    # Cross-sectional rank of ret24 & fwd_ret24 strictly among active symbols at bar t
    xs_rank = np.zeros((T, S), dtype=np.float64)
    fwd_xs_rank = np.zeros((T, S), dtype=np.float64)
    for t in range(T):
        act = np.flatnonzero(active[t])
        m = len(act)
        if m > 1:
            vals = ret24[t, act]
            order = np.argsort(vals, kind="mergesort")
            ranks = np.empty(m, dtype=np.float64)
            ranks[order] = np.arange(m, dtype=np.float64)
            xs_rank[t, act] = 2.0 * ranks / (m - 1) - 1.0

        v_act = np.flatnonzero(valid_target[t])
        mv = len(v_act)
        if mv > 1:
            fvals = fwd_ret24[t, v_act]
            ford = np.argsort(fvals, kind="mergesort")
            franks = np.empty(mv, dtype=np.float64)
            franks[ford] = np.arange(mv, dtype=np.float64)
            fwd_xs_rank[t, v_act] = 2.0 * franks / (mv - 1) - 1.0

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
    raw_feat[:, :, 14] = xs_rank
    raw_feat[:, :, 15] = breadth20[:, None]
    raw_feat[:, :, 16] = breadth100[:, None]
    raw_feat[:, :, 17] = btc_dd[:, None]
    raw_feat[:, :, 18] = btc_vov[:, None]
    raw_feat[:, :, 19] = how_sin[:, None]
    raw_feat[:, :, 20] = how_cos[:, None]

    # Causal rolling z-score strictly over each symbol's active rows (matches Rust `CausalFeatureExtractor`).
    z_feat = np.zeros_like(raw_feat)
    for i in range(S):
        idx_act = np.flatnonzero(active[:, i])
        if len(idx_act) == 0:
            continue
        zs = _rolling_mean_std_causal_2d_vec(raw_feat[idx_act, i, :19], window=720, min_samples=48, clip=8.0)
        z_feat[idx_act, i, :19] = zs
        z_feat[idx_act, i, 14] = xs_rank[idx_act, i]
        z_feat[idx_act, i, 19] = how_sin[idx_act]
        z_feat[idx_act, i, 20] = how_cos[idx_act]

    # Regime labels using strictly TRAIN-ONLY BTC vol median (zero val/test leakage!)
    train_end_idx = int(np.searchsorted(ts_arr, train_end_ms, side="right"))
    btc_train_mask = active[: max(train_end_idx, 200), btc_idx]
    btc_train_vols = park24[: max(train_end_idx, 200), btc_idx][btc_train_mask]
    btc_vol_med = float(np.median(btc_train_vols)) if len(btc_train_vols) > 0 else 0.008

    regime = np.ones(T, dtype=np.int64)
    for t in range(T - 24):
        if btc_dd[t] < -0.06 or dd_lbl[t, btc_idx, 1] > 0.5:
            regime[t] = 3  # DrawdownCrash
        elif park24[t, btc_idx] > 1.5 * btc_vol_med:
            regime[t] = 2  # HighVolChop
        elif breadth20[t] >= 0.6 and ret72[t, btc_idx] > 0.015:
            regime[t] = 0  # TrendUp
        else:
            regime[t] = 1  # MeanRevert

    return {
        "ts": ts_arr,
        "close": C,
        "has_bar": has_bar,
        "active": active,
        "valid_target": valid_target,
        "raw": raw_feat,
        "z": z_feat,
        "park24": park24,
        "ar_spread": ar_spread,
        "fwd_ret": np.stack([fwd_ret4, fwd_ret24, fwd_ret72], axis=-1),
        "dd_lbl": dd_lbl,
        "fwd_xs_rank": fwd_xs_rank,
        "regime": regime,
    }


# ============================================================================
# 4. Unified `ArasCoreWeights` Multi-Seed Trainer + `ARASCOR1` v2 Exporter
# ============================================================================

@dataclass
class AllocationAlgorithm:
    lambda_dd: float = 1.0
    tau_tilt: float = 0.15
    rebalance_band: float = 0.015
    min_edge_mult: float = 1.0
    entry_spike_z_cap: float = 6.0
    min_rs_rank_cutoff: float = -1.0
    min_hold_bars: int = 0
    spread_cap_bps: float = 120.0
    vol_scale_power: float = 1.0
    drawdown_exit_thresh: float = 0.75
    whipsaw_reentry_cooldown: int = 0
    crash_exposure_cap: float = 0.25
    dd_ema_alpha_up: float = 0.35
    dd_ema_alpha_down: float = 0.10
    dd_deadband: float = 0.05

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


class ArasCoreTrainer:
    """Trains the exact `ArasCoreWeights` multi-head architecture + VICReg JEPA loss in pure NumPy."""

    def __init__(self, d_in: int = N_MODEL, d_latent: int = 32, stm_len: int = 8, seed: int = 42):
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
            "enc_w1": xavier(d, d_in),
            "enc_b1": np.zeros(d),
            "enc_w2": xavier(d, d),
            "enc_b2": np.zeros(d),
            "gru_wz": xavier(d, 2 * d) * 0.10,
            "gru_bz": np.full(d, 2.5),
            "gru_wh": xavier(d, 2 * d) * 0.15,
            "gru_bh": np.zeros(d),
            "stm_proj": np.zeros((d, d)),
            "quantile_w": xavier(9, d) * 0.2,
            "quantile_b": np.array([-3.0, 0.0, -3.0, -2.5, 0.0, -2.5, -2.0, 0.0, -2.0]),
            "dd_hazard_w": xavier(3, d) * 0.25,
            "dd_hazard_b": np.full(3, -2.1),
            "rs_rank_w": xavier(1, d) * 0.25,
            "rs_rank_b": np.zeros(1),
            "regime_w": xavier(4, d) * 0.25,
            "regime_b": np.zeros(4),
            "jepa_pred_w1": xavier(d, d + 3) * 0.3,
            "jepa_pred_b1": np.zeros(d),
            "jepa_pred_w2": xavier(d, d) * 0.3,
            "jepa_pred_b2": np.zeros(d),
        }
        self.params["gru_wh"][:, :d] += np.eye(d) * 0.9
        # Keep memory feedback columns zeroed so GRU acts as an exact bounded input-gated EMA
        # over encoder latents (`h_t = (1-g)*h_{t-1} + g*cand(z_t)`) with zero 68k-bar rollout drift.
        self.params["gru_wh"][:, d:] = 0.0
        self.params["gru_wz"][:, d:] = 0.0
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_t = 0

    def _encode_batch(
        self, x: np.ndarray, h_prev: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        p = self.params
        h1_pre = x @ p["enc_w1"].T + p["enc_b1"]
        h1 = _silu(h1_pre)
        z_pre = h1 @ p["enc_w2"].T + p["enc_b2"]
        z, _, inv = _layer_norm(z_pre)
        if h_prev is None:
            h_prev_eff = np.zeros_like(z)
            mem = np.zeros_like(z)
        else:
            h_prev_eff = h_prev
            mem = np.tanh(h_prev_eff @ p["stm_proj"].T + h_prev_eff)
        cat = np.concatenate([z, mem], axis=-1)
        gate_pre = cat @ p["gru_wz"].T + p["gru_bz"]
        gate = _sigmoid(gate_pre)
        cand_pre = cat @ p["gru_wh"].T + p["gru_bh"]
        cand = np.tanh(cand_pre)
        h = (1.0 - gate) * h_prev_eff + gate * cand
        cache = {
            "x": x, "h1_pre": h1_pre, "h1": h1, "z_pre": z_pre, "z": z, "inv": inv,
            "cat": cat, "gate": gate, "cand": cand, "h": h, "h_prev": h_prev_eff, "mem": mem,
        }
        return h, cache

    def fit(
        self,
        X: np.ndarray,           # [N, 21]
        X_prev: np.ndarray,      # [N, 21] (t-1 for causal recurrent alignment)
        X_next24: np.ndarray,    # [N, 21]
        y_ret: np.ndarray,       # [N, 3]
        y_dd: np.ndarray,        # [N, 3]
        y_rs: np.ndarray,        # [N]
        y_reg: np.ndarray,       # [N] int
        epochs: int = 10,
        batch_size: int = 1024,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> float:
        rng = np.random.default_rng(seed)
        N = X.shape[0]
        last_vicreg = 0.0
        p = self.params
        d = self.d_latent
        hor_oh = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        steps_per_epoch = max(1, N // batch_size)
        total_steps = max(1, epochs * steps_per_epoch)

        for ep in range(epochs):
            perm = rng.permutation(N)
            for start in range(0, N - batch_size + 1, batch_size):
                idx = perm[start : start + batch_size]
                xb = X[idx]
                xpb = X_prev[idx]
                xnb = X_next24[idx]
                rb = y_ret[idx]
                ddb = y_dd[idx]
                rsb = y_rs[idx]
                regb = y_reg[idx]
                B = xb.shape[0]

                # 1-step causal recurrent warmup so GRU memory path matches live inference distribution.
                h_prev, _ = self._encode_batch(xpb, None)
                h, cache = self._encode_batch(xb, h_prev)
                h_tgt, _ = self._encode_batch(xnb, h)

                # 1. DrawdownHazardHead (PRIMARY head: proper-scoring calibrated BCE with strong signal weight)
                dd_logits = h @ p["dd_hazard_w"].T + p["dd_hazard_b"]
                dd_probs = _sigmoid(dd_logits)
                d_dd_logits = (dd_probs - ddb) * 6.0 / (B * 3.0)

                # 2. QuantileHead (pinball loss across 4h/24h/72h, balanced so it does not drown DrawdownHazard)
                q_raw = h @ p["quantile_w"].T + p["quantile_b"]
                d_q_raw = np.zeros_like(q_raw)
                for hi in range(3):
                    lo_raw = q_raw[:, 3 * hi]
                    q50 = q_raw[:, 3 * hi + 1]
                    hi_raw = q_raw[:, 3 * hi + 2]
                    sp_lo = _softplus(lo_raw)
                    sp_hi = _softplus(hi_raw)
                    q10 = q50 - sp_lo
                    q90 = q50 + sp_hi
                    yt = rb[:, hi]
                    g10 = ((q10 > yt).astype(np.float64) - 0.10) / (B * 3.0)
                    g50 = ((q50 > yt).astype(np.float64) - 0.50) / (B * 3.0)
                    g90 = ((q90 > yt).astype(np.float64) - 0.90) / (B * 3.0)
                    d_q_raw[:, 3 * hi + 1] = (g10 + g50 + g90) * 1.0
                    d_q_raw[:, 3 * hi] = (-g10 * _sigmoid(lo_raw)) * 1.0
                    d_q_raw[:, 3 * hi + 2] = (g90 * _sigmoid(hi_raw)) * 1.0

                # 3. RelativeStrengthRankHead
                rs_raw = (h @ p["rs_rank_w"].T + p["rs_rank_b"]).reshape(-1)
                rs_pred = np.tanh(rs_raw)
                d_rs_raw = (2.0 * (rs_pred - rsb) * (1.0 - rs_pred * rs_pred) / B).reshape(-1, 1) * 0.5

                # 4. MarketRegimeHead
                reg_logits = h @ p["regime_w"].T + p["regime_b"]
                reg_probs = _softmax(reg_logits)
                reg_oh = np.zeros_like(reg_probs)
                reg_oh[np.arange(B), regb] = 1.0
                d_reg_logits = (reg_probs - reg_oh) / B * 0.5

                # 5. Auxiliary JEPA latent predictor + VICReg loss
                j_in = np.concatenate([h, np.broadcast_to(hor_oh, (B, 3))], axis=-1)
                j_mid_pre = j_in @ p["jepa_pred_w1"].T + p["jepa_pred_b1"]
                j_mid = _silu(j_mid_pre)
                j_out = j_mid @ p["jepa_pred_w2"].T + p["jepa_pred_b2"]
                diff_j = j_out - h_tgt
                inv_loss = float(np.mean(diff_j * diff_j))
                jm = np.mean(j_out, axis=0, keepdims=True)
                jc = j_out - jm
                j_std = np.sqrt(np.mean(jc * jc, axis=0) + 1e-4)
                var_hinge = np.maximum(0.0, 1.0 - j_std)
                var_loss = float(np.mean(var_hinge))
                last_vicreg = 25.0 * inv_loss + 25.0 * var_loss

                d_j_out = (2.0 * diff_j / (B * d)) * 0.15
                active_v = (j_std < 1.0).astype(np.float64)
                d_j_out += (-jc * (active_v / np.maximum(j_std, 1e-4)) / (B * d)) * 0.15

                # Backprop heads
                grads: Dict[str, np.ndarray] = {}
                grads["dd_hazard_w"] = d_dd_logits.T @ h
                grads["dd_hazard_b"] = np.sum(d_dd_logits, axis=0)
                grads["quantile_w"] = d_q_raw.T @ h
                grads["quantile_b"] = np.sum(d_q_raw, axis=0)
                grads["rs_rank_w"] = d_rs_raw.T @ h
                grads["rs_rank_b"] = np.sum(d_rs_raw, axis=0)
                grads["regime_w"] = d_reg_logits.T @ h
                grads["regime_b"] = np.sum(d_reg_logits, axis=0)

                grads["jepa_pred_w2"] = d_j_out.T @ j_mid
                grads["jepa_pred_b2"] = np.sum(d_j_out, axis=0)
                d_j_mid = (d_j_out @ p["jepa_pred_w2"]) * _silu_grad(j_mid_pre)
                grads["jepa_pred_w1"] = d_j_mid.T @ j_in
                grads["jepa_pred_b1"] = np.sum(d_j_mid, axis=0)
                d_h_jepa = (d_j_mid @ p["jepa_pred_w1"])[:, :d]

                d_h = (
                    d_dd_logits @ p["dd_hazard_w"]
                    + d_q_raw @ p["quantile_w"]
                    + d_rs_raw @ p["rs_rank_w"]
                    + d_reg_logits @ p["regime_w"]
                    + d_h_jepa
                )

                # Backprop GRU gate, stm_proj, & encoder
                gate = cache["gate"]
                cand = cache["cand"]
                cat = cache["cat"]
                h_prev_c = cache["h_prev"]
                mem = cache["mem"]
                d_gate_pre = d_h * (cand - h_prev_c) * gate * (1.0 - gate)
                d_cand_pre = d_h * gate * (1.0 - cand * cand)
                grads["gru_wz"] = d_gate_pre.T @ cat
                grads["gru_bz"] = np.sum(d_gate_pre, axis=0)
                grads["gru_wh"] = d_cand_pre.T @ cat
                grads["gru_bh"] = np.sum(d_cand_pre, axis=0)

                d_cat = d_gate_pre @ p["gru_wz"] + d_cand_pre @ p["gru_wh"]
                d_z = d_cat[:, :d]
                grads["stm_proj"] = np.zeros_like(p["stm_proj"])
                grads["gru_wz"][:, d:] = 0.0
                grads["gru_wh"][:, d:] = 0.0

                inv = cache["inv"]
                z = cache["z"]
                d_z_pre = inv * (
                    d_z
                    - np.mean(d_z, axis=-1, keepdims=True)
                    - z * np.mean(d_z * z, axis=-1, keepdims=True)
                )
                grads["enc_w2"] = d_z_pre.T @ cache["h1"]
                grads["enc_b2"] = np.sum(d_z_pre, axis=0)
                d_h1 = (d_z_pre @ p["enc_w2"]) * _silu_grad(cache["h1_pre"])
                grads["enc_w1"] = d_h1.T @ xb
                grads["enc_b1"] = np.sum(d_h1, axis=0)

                # Cosine LR schedule + AdamW (keep zeroed recurrent feedback columns pinned at 0)
                self.step_t += 1
                prog = min(1.0, self.step_t / total_steps)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                b1, b2, eps, wd = 0.9, 0.999, 1e-8, 2e-4
                bc1 = 1.0 - b1 ** self.step_t
                bc2 = 1.0 - b2 ** self.step_t
                for k, g in grads.items():
                    if k == "stm_proj":
                        continue
                    g_clip = np.clip(g, -2.0, 2.0)
                    self.adam_m[k] = b1 * self.adam_m[k] + (1.0 - b1) * g_clip
                    self.adam_v[k] = b2 * self.adam_v[k] + (1.0 - b2) * (g_clip * g_clip)
                    m_hat = self.adam_m[k] / bc1
                    v_hat = self.adam_v[k] / bc2
                    p[k] -= cur_lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p[k])
                p["gru_wz"][:, d:] = 0.0
                p["gru_wh"][:, d:] = 0.0

        return last_vicreg

    def predict_panel_causal(
        self, z_panel: np.ndarray, active_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Runs the EXACT sequential recurrent forward pass matching `ArasCoreWeights::forward_step`,
        updating each symbol's recurrent memory ONLY on bars where `active_mask[t, i] == True`."""
        T, S, _ = z_panel.shape
        d = self.d_latent
        p = self.params
        q50_24 = np.zeros((T, S), dtype=np.float64)
        p_dd_24 = np.zeros((T, S), dtype=np.float64)
        rs_pred = np.zeros((T, S), dtype=np.float64)
        reg_probs = np.zeros((T, S, 4), dtype=np.float64)

        h = np.zeros((S, d), dtype=np.float64)
        stm_buf = np.zeros((self.stm_len, S, d), dtype=np.float64)
        stm_sum = np.zeros((S, d), dtype=np.float64)
        stm_cnt = np.zeros(S, dtype=np.int64)
        stm_pos = np.zeros(S, dtype=np.int64)

        enc_w1_t = p["enc_w1"].T
        enc_b1 = p["enc_b1"]
        enc_w2_t = p["enc_w2"].T
        enc_b2 = p["enc_b2"]
        stm_proj_t = p["stm_proj"].T
        gru_wz_t = p["gru_wz"].T
        gru_bz = p["gru_bz"]
        gru_wh_t = p["gru_wh"].T
        gru_bh = p["gru_bh"]
        q_w4 = p["quantile_w"][4]
        q_b4 = p["quantile_b"][4]
        dd_w1 = p["dd_hazard_w"][1]
        dd_b1 = p["dd_hazard_b"][1]
        rs_w_t = p["rs_rank_w"].T
        rs_b = p["rs_rank_b"]
        reg_w_t = p["regime_w"].T
        reg_b = p["regime_b"]

        for t in range(T):
            act = np.flatnonzero(active_mask[t])
            if len(act) == 0:
                continue
            x = z_panel[t, act]
            h1 = _silu(x @ enc_w1_t + enc_b1)
            z, _, _ = _layer_norm(h1 @ enc_w2_t + enc_b2)

            h_act = h[act]
            cnt_act = stm_cnt[act]
            stm_mean = np.where(
                cnt_act[:, None] > 0,
                stm_sum[act] / np.maximum(cnt_act[:, None], 1),
                h_act,
            )
            mem = np.tanh(stm_mean @ stm_proj_t + h_act)
            cat = np.concatenate([z, mem], axis=-1)
            gate = _sigmoid(cat @ gru_wz_t + gru_bz)
            cand = np.tanh(cat @ gru_wh_t + gru_bh)
            h_new = (1.0 - gate) * h_act + gate * cand
            h[act] = h_new

            # Vectorized O(1) ring-buffer update for sliding STM mean
            pos_act = stm_pos[act] % self.stm_len
            old_slot = stm_buf[pos_act, act]
            stm_sum[act] += h_new - np.where(cnt_act[:, None] >= self.stm_len, old_slot, 0.0)
            stm_buf[pos_act, act] = h_new
            stm_pos[act] += 1
            stm_cnt[act] = np.minimum(cnt_act + 1, self.stm_len)

            q50_24[t, act] = h_new @ q_w4 + q_b4
            p_dd_24[t, act] = _sigmoid(h_new @ dd_w1 + dd_b1)
            rs_pred[t, act] = np.tanh((h_new @ rs_w_t + rs_b).reshape(-1))
            reg_probs[t, act] = _softmax(h_new @ reg_w_t + reg_b)

        return {
            "q50_24h": q50_24,
            "p_dd_24h": p_dd_24,
            "rs_rank": rs_pred,
            "regime_probs": reg_probs,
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
            "<15d",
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
        )
        order = [
            "enc_w1", "enc_b1", "enc_w2", "enc_b2",
            "gru_wz", "gru_bz", "gru_wh", "gru_bh", "stm_proj",
            "quantile_w", "quantile_b", "dd_hazard_w", "dd_hazard_b",
            "rs_rank_w", "rs_rank_b", "regime_w", "regime_b",
            "jepa_pred_w1", "jepa_pred_b1", "jepa_pred_w2", "jepa_pred_b2",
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
# 5. Unified Allocation Backtester (with Causal EMA + Deadband) & Evolution
# ============================================================================

def compute_target_weights_step(
    eligible: np.ndarray,
    vols: np.ndarray,
    spreads: np.ndarray,
    cur_w: np.ndarray,
    bars_held: np.ndarray,
    bars_since_exit: np.ndarray,
    ret1z: np.ndarray,
    xs_rs: np.ndarray,
    q50: np.ndarray,
    m_rs: np.ndarray,
    p_dd_sym: np.ndarray,
    p_dd_mkt_eff: float,
    algo_raw: AllocationAlgorithm,
    max_coin_pct: float = 0.35,
    reserve_floor: float = 0.10,
    fee_bps_rt: float = 20.0,
) -> np.ndarray:
    algo = algo_raw.clamped()
    S = len(vols)
    max_inv = 1.0 - reserve_floor
    exp = float(np.clip(1.0 - algo.lambda_dd * p_dd_mkt_eff, 0.0, 1.0))
    if p_dd_mkt_eff >= algo.drawdown_exit_thresh:
        exp = min(exp, algo.crash_exposure_cap)

    # Inverse-vol base strictly over eligible active GREEN pairs, capped at max_coin_pct.
    base = np.zeros(S, dtype=np.float64)
    elig_idx = np.flatnonzero(eligible & (vols > 1e-9))
    if len(elig_idx) > 0:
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

    ranks = 0.5 * m_rs + 0.5 * xs_rs
    if len(elig_idx) > 1:
        er = ranks[elig_idx]
        mean_r = float(np.mean(er))
        sr = max(float(np.std(er)), 1e-4)
    else:
        mean_r = 0.0
        sr = 1.0
    z_rank = np.clip((ranks - mean_r) / sr, -1.0, 1.0)
    tilt = 1.0 + min(algo.tau_tilt, 0.30) * z_rank
    raw_w = np.where(eligible, base * exp * tilt, 0.0)
    raw_w = np.where(xs_rs < algo.min_rs_rank_cutoff, 0.0, raw_w)
    raw_w = np.clip(raw_w, 0.0, max_coin_pct)
    desired = min(exp * max_inv, max_inv)
    tot = float(np.sum(raw_w))
    if tot > desired and tot > 1e-12:
        raw_w *= desired / tot

    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    exec_w = np.copy(cur_w)
    for i in range(S):
        if not eligible[i]:
            if cur_w[i] > 1e-9:
                exec_w[i] = 0.0
            continue
        delta = raw_w[i] - cur_w[i]
        if abs(delta) <= algo.rebalance_band:
            continue
        is_buy = delta > 0.0
        is_crash = (not is_buy) and (
            p_dd_mkt_eff >= algo.drawdown_exit_thresh or p_dd_sym[i] >= algo.drawdown_exit_thresh
        )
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
        if is_buy and q50[i] <= req_edge:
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
    preds: Dict[str, np.ndarray],
    start: int,
    end: int,
    algo: AllocationAlgorithm,
    fee_bps_rt: float = 20.0,
    yoked_exposures: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    C = panel["close"]
    has_bar = panel["has_bar"]
    active = panel["active"]
    vols = panel["park24"]
    spreads = np.maximum(panel["ar_spread"], 0.0002)
    ret1z = panel["z"][:, :, 0]
    xs_rs = panel["raw"][:, :, 14]
    q50 = preds["q50_24h"]
    m_rs = preds["rs_rank"]
    p_dd = preds["p_dd_24h"]

    S = C.shape[1]
    fee_one = (fee_bps_rt * 0.5) / 10_000.0
    w = np.zeros(S)
    held = np.zeros(S, dtype=np.int64)
    since_exit = np.full(S, 10_000, dtype=np.int64)
    smoother = DrawdownHazardSmoother()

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
            raw_mkt_dd = float(np.mean(p_dd[t, elig]))
        else:
            raw_mkt_dd = 0.25
        _, _ema_dd, eff_mkt_dd = smoother.update(raw_mkt_dd, algo)

        nw = compute_target_weights_step(
            elig, vols[t], spreads[t], w, held, since_exit,
            ret1z[t], xs_rs[t], q50[t], m_rs[t], p_dd[t], eff_mkt_dd,
            algo, fee_bps_rt=fee_bps_rt,
        )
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

        if raw_mkt_dd > 0.35 and net < 0:
            crash_loss_bps += -net * 10_000.0
        if float(np.sum(turn)) > 0.01:
            churn_cost_bps += cost * 10_000.0
        # Premature whipsaw indicator: sold short-held position before 12h positive rebound
        if t + 12 < end and np.any((w > 1e-4) & (nw < w - 0.005) & (held <= 18)):
            exited = (w > 1e-4) & (nw < w - 0.005) & (held <= 18) & has_bar[t + 12]
            if np.any(exited):
                recov = (C[t + 12, exited] / np.maximum(C[t, exited], 1e-12)) - 1.0
                whipsaw_loss_bps += float(np.sum(np.maximum(0.0, recov) * (w[exited] - nw[exited]))) * 10_000.0
        if np.any((nw > w + 0.005) & (ret1z[t] > 1.8)) and net < 0:
            spike_loss_bps += -net * 10_000.0

        held = np.where(nw > 1e-6, held + 1, 0)
        since_exit = np.where(nw > 1e-6, 10_000, since_exit + 1)
        w = nw

    eq = np.cumprod(1.0 + bar_rets)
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
    calmar = (tot_ret / max_dd) if max_dd > 1e-6 else 0.0
    return {
        "total_return": tot_ret,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "turnover": total_turn,
        "total_cost_bps": total_cost_bps,
        "avg_exposure": float(np.mean(bar_exps)) if len(bar_exps) else 0.0,
        "daily_returns": daily,
        "bar_exposures": bar_exps,
        "schedule": sched,
        "loss_causes_bps": {
            "RegimeBetaCrash": crash_loss_bps,
            "FeeSpreadChurn": churn_cost_bps,
            "PrematureWhipsawStop": whipsaw_loss_bps,
            "AdverseEntrySpike": spike_loss_bps,
        },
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
    """Diagnoses loss causes strictly on Validation (`2025`), synthesizes targeted counter-algorithms
    (including asymmetric EMA + deadband hazard smoothing), and falsifies each against all 4 real
    null controls (frozen incumbent, true block ablation, circular shift >= 72h, yoked-sizing)
    with paired daily sign-flip + Holm-Bonferroni (`p_holm < 0.05`)."""
    inc_res = run_cost_aware_backtest(panel, preds, val_start, val_end, incumbent, fee_bps_rt)
    causes = inc_res["loss_causes_bps"]

    def clone_inc(**kwargs: object) -> AllocationAlgorithm:
        d = asdict(incumbent)
        d.update(kwargs)
        return AllocationAlgorithm(**d).clamped()

    # Each candidate is (name, cause_key, is_churn_block, cand_algo, ablated_algo)
    # Note: every candidate mutates ONE block from `incumbent`, so true flagless block ablation
    # reverts ONLY that mutated block back to `incumbent`.
    candidates: List[Tuple[str, str, bool, AllocationAlgorithm, AllocationAlgorithm]] = [
        # 1. Pure causal asymmetric EMA + deadband hysteresis tightening on p_dd_mkt
        (
            "FeeSpreadChurn:ema_deadband_filter",
            "FeeSpreadChurn",
            True,
            clone_inc(dd_ema_alpha_up=0.30, dd_ema_alpha_down=0.06, dd_deadband=0.06),
            incumbent,
        ),
        # 2. Asymmetric EMA + deadband + calibrated rebalance band & edge gate (sized for 25-pair weights)
        (
            "FeeSpreadChurn:ema_deadband_plus_band",
            "FeeSpreadChurn",
            True,
            clone_inc(
                dd_ema_alpha_up=0.30,
                dd_ema_alpha_down=0.07,
                dd_deadband=0.05,
                rebalance_band=min(incumbent.rebalance_band + 0.005, 0.025),
                min_edge_mult=min(incumbent.min_edge_mult + 0.50, 2.5),
            ),
            incumbent,
        ),
        # 3. Stronger churn damping (slower cooling EMA + wider deadband + band)
        (
            "FeeSpreadChurn:strong_ema_deadband_band",
            "FeeSpreadChurn",
            True,
            clone_inc(
                dd_ema_alpha_up=0.25,
                dd_ema_alpha_down=0.05,
                dd_deadband=0.07,
                rebalance_band=min(incumbent.rebalance_band + 0.010, 0.030),
                min_edge_mult=min(incumbent.min_edge_mult + 1.00, 3.0),
            ),
            incumbent,
        ),
        # 4. PrematureWhipsawStop: hold stability + asymmetric EMA hysteresis
        (
            "PrematureWhipsawStop:hold_and_ema",
            "PrematureWhipsawStop",
            True,
            clone_inc(
                min_hold_bars=12,
                whipsaw_reentry_cooldown=6,
                dd_ema_alpha_up=0.35,
                dd_ema_alpha_down=0.08,
                dd_deadband=0.04,
            ),
            incumbent,
        ),
        # 5. RegimeBetaCrash: tighter drawdown governor + crisp risk-off EMA (calibrated p95 ~ 0.25)
        (
            "RegimeBetaCrash:tighter_governor",
            "RegimeBetaCrash",
            False,
            clone_inc(
                lambda_dd=min(incumbent.lambda_dd + 1.30, 3.2),
                drawdown_exit_thresh=0.25,
                crash_exposure_cap=0.20,
                dd_ema_alpha_up=0.45,
            ),
            incumbent,
        ),
        # 6. AdverseEntrySpike: spike entry guard
        (
            "AdverseEntrySpike:spike_z_cap",
            "AdverseEntrySpike",
            False,
            clone_inc(entry_spike_z_cap=1.75),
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
            rc = run_cost_aware_backtest(panel, preds, fs, fe, cand, fee_bps_rt)
            ri = run_cost_aware_backtest(panel, preds, fs, fe, incumbent, fee_bps_rt)
            ra = run_cost_aware_backtest(panel, preds, fs, fe, ablated, fee_bps_rt)
            yok_exp = rc["bar_exposures"][::-1]
            ry = run_cost_aware_backtest(panel, preds, fs, fe, incumbent, fee_bps_rt, yoked_exposures=yok_exp)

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
                gross = float(np.sum(w * asset_ret))
                sh_bar[k] = gross - cost
                prev_w = w
            n_d = min(
                len(rc["daily_returns"]),
                len(ri["daily_returns"]),
                len(ra["daily_returns"]),
                len(ry["daily_returns"]),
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
        cand_full = run_cost_aware_backtest(panel, preds, val_start, val_end, cand, fee_bps_rt)
        exp_ok = True
        if is_churn_block:
            exp_ok = float(cand_full["avg_exposure"]) >= 0.70 * float(inc_res["avg_exposure"])
        dd_ok = float(cand_full["max_drawdown"]) <= float(inc_res["max_drawdown"]) + 0.02
        ret_ok = float(cand_full["total_return"]) > float(inc_res["total_return"])
        passed = all(p < 0.05 for p in p_holm) and mean_edge_bps > 0.0 and exp_ok and dd_ok and ret_ok

        reports.append({
            "candidate": cand_name,
            "cause": cause_key,
            "diagnosed_loss_bps": round(float(causes.get(cause_key, 0.0)), 1),
            "mean_daily_edge_bps": round(mean_edge_bps, 2),
            "val_return_pct": round(float(cand_full["total_return"]) * 100.0, 2),
            "val_max_dd_pct": round(float(cand_full["max_drawdown"]) * 100.0, 2),
            "val_cost_bps": round(float(cand_full["total_cost_bps"]), 1),
            "val_avg_exposure_pct": round(float(cand_full["avg_exposure"]) * 100.0, 1),
            "p_holm_4controls": [round(p, 4) for p in p_holm],
            "exp_ok": exp_ok,
            "dd_ok": dd_ok,
            "passed": passed,
            "params": {
                "lambda_dd": cand.lambda_dd,
                "rebalance_band": cand.rebalance_band,
                "min_edge_mult": cand.min_edge_mult,
                "dd_ema_alpha_up": cand.dd_ema_alpha_up,
                "dd_ema_alpha_down": cand.dd_ema_alpha_down,
                "dd_deadband": cand.dd_deadband,
                "min_hold_bars": cand.min_hold_bars,
                "whipsaw_reentry_cooldown": cand.whipsaw_reentry_cooldown,
            },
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


def _train_one_seed_worker(payload: Tuple[object, ...]) -> Tuple[int, ArasCoreTrainer, float, float, float, float]:
    sd, X_tr, X_tr_prev, X_tr_next, y_ret, y_dd, y_rs, y_reg, z_eval, act_eval, y_dd_val, val_mask, warm_off, val_len, epochs = payload
    tr = ArasCoreTrainer(d_in=N_MODEL, d_latent=32, stm_len=8, seed=sd)
    vic = tr.fit(
        X_tr, X_tr_prev, X_tr_next, y_ret, y_dd, y_rs, y_reg,
        epochs=epochs, batch_size=4096, lr=2.0e-3, seed=sd,
    )
    pr = tr.predict_panel_causal(z_eval, act_eval)
    vb, va = _brier_and_auc(
        pr["p_dd_24h"][warm_off : warm_off + val_len],
        y_dd_val,
        val_mask,
    )
    score = va - 0.5 * vb
    return sd, tr, vic, vb, va, score


def main() -> int:
    ap = argparse.ArgumentParser(description="SBTA Aras Core v3.3.0 Phase 3 Training & Backtest Pipeline")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--interval", default="1h", choices=["1h", "1d"])
    ap.add_argument("--start", default="2019-01", help="Start YYYY-MM")
    ap.add_argument("--end", default="2026-10", help="End YYYY-MM")
    ap.add_argument("--train-end", default="2024-12-31", help="Last UTC date of train split")
    ap.add_argument("--val-end", default="2025-12-31", help="Last UTC date of val split")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", default="11,22,33,44,55", help="Comma-separated training seeds (>= 5)")
    ap.add_argument("--min-bars", type=int, default=MIN_PAIR_BARS_2Y, help="Minimum bars per pair (>=2y)")
    ap.add_argument("--cache-dir", default="/tmp/sbta_binance_cache")
    ap.add_argument("--export-bin", default="assets/aras-core-v1.bin")
    ap.add_argument("--report-json", default="")
    args = ap.parse_args()

    req_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    # Enforce Shariah hard-blocklist
    filtered_req = []
    skipped_shariah = []
    for s in req_symbols:
        base = s.replace("USDT", "").replace("FDUSD", "").replace("USDC", "")
        if base in SHARIAH_HARD_BLOCKED_BASES:
            skipped_shariah.append(s)
        else:
            filtered_req.append(s)
    if skipped_shariah:
        print(f"[Shariah Filter] Excluded hard-blocked pairs: {skipped_shariah}")

    months = iter_months(args.start, args.end)
    cache_dir = Path(args.cache_dir)
    train_end_ms = int(datetime.strptime(args.train_end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000) + 86_399_000
    val_end_ms = int(datetime.strptime(args.val_end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000) + 86_399_000

    print(f"[Aras Core] Fetching real Binance MAINNET Spot {args.interval} klines across {len(filtered_req)} pairs ({args.start}..{args.end})")
    raw_bars_all = load_all_symbols_klines(filtered_req, args.interval, months, cache_dir, workers=24)

    # Gracefully keep pairs with >= min_bars AND valid train/val/test coverage
    kept_symbols = []
    skipped_history = {}
    for sym in filtered_req:
        bars = raw_bars_all.get(sym, {})
        n_tot = len(bars)
        n_tr = sum(1 for ts in bars if ts <= train_end_ms)
        n_va = sum(1 for ts in bars if train_end_ms < ts <= val_end_ms)
        n_te = sum(1 for ts in bars if ts > val_end_ms)
        if n_tot >= args.min_bars and n_tr >= 2000 and n_va >= 2000 and n_te >= 2000:
            kept_symbols.append(sym)
            print(f"  KEEP {sym:10s}: total={n_tot:6d} (train={n_tr:5d}, val={n_va:4d}, test={n_te:4d})")
        else:
            skipped_history[sym] = {"total": n_tot, "train": n_tr, "val": n_va, "test": n_te}
            print(f"  SKIP {sym:10s}: total={n_tot:6d} (train={n_tr:5d}, val={n_va:4d}, test={n_te:4d})")

    if len(kept_symbols) < 5:
        raise RuntimeError(f"Too few valid pairs kept ({len(kept_symbols)})")

    panel = build_dynamic_causal_panel(kept_symbols, raw_bars_all, train_end_ms)
    ts = panel["ts"]
    T, S = panel["close"].shape
    dt_start = datetime.fromtimestamp(ts[0] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    dt_end = datetime.fromtimestamp(ts[-1] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"[Aras Core] Dynamic causal panel: T={T} anchor bars, S={S} pairs ({dt_start} -> {dt_end})")

    warm = 120
    train_end_idx = int(np.searchsorted(ts, train_end_ms, side="right"))
    val_start_idx = train_end_idx + EMBARGO_BARS
    val_end_idx = int(np.searchsorted(ts, val_end_ms, side="right"))
    test_start_idx = val_end_idx + EMBARGO_BARS
    test_end_idx = T - 72

    if train_end_idx <= warm + 200 or val_end_idx <= val_start_idx + 200 or test_end_idx <= test_start_idx + 120:
        usable = T - warm - 72 - 2 * EMBARGO_BARS
        t_len = int(usable * 0.60)
        v_len = int(usable * 0.20)
        train_end_idx = warm + t_len
        val_start_idx = train_end_idx + EMBARGO_BARS
        val_end_idx = val_start_idx + v_len
        test_start_idx = val_end_idx + EMBARGO_BARS
        test_end_idx = T - 72

    print(
        f"[Splits | 72h Embargo] Train: [{warm}..{train_end_idx}) | "
        f"Val: [{val_start_idx}..{val_end_idx}) | Sealed Test: [{test_start_idx}..{test_end_idx})"
    )

    # Extract strictly valid training samples (t in [warm+1..train_end_idx-72), active[t-1, i] & valid_target[t, i])
    tr_hi = max(warm + 2, train_end_idx - 72)
    t_idx_list = []
    s_idx_list = []
    for i in range(S):
        m = (
            panel["valid_target"][warm + 1 : tr_hi, i]
            & panel["active"][warm : tr_hi - 1, i]
            & panel["active"][warm + 25 : tr_hi + 24, i]
        )
        ts_valid = np.flatnonzero(m) + (warm + 1)
        t_idx_list.append(ts_valid)
        s_idx_list.append(np.full(len(ts_valid), i, dtype=np.int64))
    t_all = np.concatenate(t_idx_list)
    s_all = np.concatenate(s_idx_list)

    X_tr = panel["z"][t_all, s_all]
    X_tr_prev = panel["z"][t_all - 1, s_all]
    X_tr_next = panel["z"][t_all + 24, s_all]
    y_ret = panel["fwd_ret"][t_all, s_all]
    y_dd = panel["dd_lbl"][t_all, s_all]
    y_rs = panel["fwd_xs_rank"][t_all, s_all]
    y_reg = panel["regime"][t_all]
    print(f"[Train Dataset] {len(X_tr):,} strictly causal multi-pair symbol-hour samples (pos dd24 rate={float(np.mean(y_dd[:, 1])):.4f})")

    # Multi-seed training (>= 5 seeds) in parallel across CPU cores, selecting best strictly
    # on Validation (2025) — NEVER peeking at Sealed 2026!
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    val_mask = panel["valid_target"][val_start_idx:val_end_idx]
    test_mask = panel["valid_target"][test_start_idx:test_end_idx]

    # Run recurrent inference from `val_start_idx - 500` (500-bar causal warmup > 60x stm_len)
    # through `val_end_idx` for fast, exact validation selection across seeds.
    eval_warm = 500
    eval_s0 = max(0, val_start_idx - eval_warm)
    warm_off = val_start_idx - eval_s0
    val_len = val_end_idx - val_start_idx
    z_val_slice = panel["z"][eval_s0:val_end_idx]
    act_val_slice = panel["active"][eval_s0:val_end_idx]
    y_dd_val_slice = panel["dd_lbl"][val_start_idx:val_end_idx, :, 1]

    seed_results = []
    best_trainer: Optional[ArasCoreTrainer] = None
    best_val_score = -1e9
    best_vicreg = 0.0
    best_val_brier = 0.25
    best_val_auc = 0.5
    best_seed = seeds[0]

    worker_payloads = [
        (
            sd, X_tr, X_tr_prev, X_tr_next, y_ret, y_dd, y_rs, y_reg,
            z_val_slice, act_val_slice, y_dd_val_slice, val_mask, warm_off, val_len, args.epochs,
        )
        for sd in seeds
    ]
    n_workers = min(len(seeds), 5)
    print(f"[Multi-Seed Training] Launching {len(seeds)} seeds across {n_workers} parallel workers ({args.epochs} epochs, batch=4096)...")
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_train_one_seed_worker, worker_payloads))
    else:
        results = [_train_one_seed_worker(worker_payloads[0])]

    for sd, tr, vic, vb, va, score in results:
        seed_results.append({
            "seed": sd,
            "val_brier_24h": round(vb, 4),
            "val_auc_24h": round(va, 4),
            "val_score": round(score, 4),
            "vicreg_loss": round(vic, 4),
        })
        print(f"  [Seed {sd:2d}] Val 2025 DrawdownHazard 24h: Brier={vb:.4f} AUC={va:.4f} Score={score:.4f} VICReg={vic:.4f}")
        if score > best_val_score:
            best_val_score = score
            best_trainer = tr
            best_vicreg = vic
            best_val_brier = vb
            best_val_auc = va
            best_seed = sd

    assert best_trainer is not None
    print(f"[Multi-Seed Selection] Selected seed={best_seed} strictly on Validation 2025 (AUC={best_val_auc:.4f}, Brier={best_val_brier:.4f})")

    # Run full causal recurrent rollout for the winning seed from eval_s0..T (covering both Val 2025 & Sealed 2026)
    pr_slice = best_trainer.predict_panel_causal(panel["z"][eval_s0:], panel["active"][eval_s0:])
    best_preds = {
        "q50_24h": np.zeros((T, S), dtype=np.float64),
        "p_dd_24h": np.zeros((T, S), dtype=np.float64),
        "rs_rank": np.zeros((T, S), dtype=np.float64),
        "regime_probs": np.zeros((T, S, 4), dtype=np.float64),
    }
    for k in best_preds:
        best_preds[k][eval_s0:] = pr_slice[k]

    # Calibrate per-coin rebalance band to basket granularity (`~0.38 * 1/S`, min 0.015)
    # so 20-25 pair portfolios invest cleanly without getting paralyzed or micro-churning.
    base_band = max(0.015, round(0.38 / max(S, 1), 3))

    # 1. Baseline Inverse-Vol GREEN Basket (25-pair inv-vol, no hazard governor, no tilt)
    baseline_algo = AllocationAlgorithm(
        lambda_dd=0.0, tau_tilt=0.0, rebalance_band=base_band, min_edge_mult=0.0,
        drawdown_exit_thresh=0.99, crash_exposure_cap=1.0,
        dd_ema_alpha_up=1.0, dd_ema_alpha_down=1.0, dd_deadband=0.0,
    )
    # 2a. Aras Core Gen 0 Unsmoothed Ablation (raw hourly `p_dd_mkt`, zero EMA/deadband)
    unsmoothed_algo = AllocationAlgorithm(
        lambda_dd=1.5, tau_tilt=0.15, rebalance_band=base_band, min_edge_mult=1.0,
        drawdown_exit_thresh=0.75, crash_exposure_cap=0.25,
        dd_ema_alpha_up=1.0, dd_ema_alpha_down=1.0, dd_deadband=0.0,
    )
    # 2b. Aras Core Gen 0 (Phase 3 Causal Asymmetric EMA + Deadband Hysteresis)
    incumbent_algo = AllocationAlgorithm(
        lambda_dd=1.5, tau_tilt=0.15, rebalance_band=base_band, min_edge_mult=1.0,
        drawdown_exit_thresh=0.75, crash_exposure_cap=0.25,
        dd_ema_alpha_up=0.35, dd_ema_alpha_down=0.10, dd_deadband=0.04,
    )
    # 3. Loss-Causation Algorithm Evolution strictly on Validation 2025 (NEVER peeking at Sealed 2026!)
    evolved_algo, evo_report = evolve_on_validation(
        panel, best_preds, val_start_idx, val_end_idx, incumbent_algo, fee_bps_rt=20.0
    )

    def summarize(res: Dict[str, object]) -> Dict[str, float]:
        return {
            "total_return_pct": round(float(res["total_return"]) * 100.0, 2),
            "max_drawdown_pct": round(float(res["max_drawdown"]) * 100.0, 2),
            "sharpe": round(float(res["sharpe"]), 3),
            "calmar": round(float(res["calmar"]), 3),
            "turnover": round(float(res["turnover"]), 2),
            "cost_bps": round(float(res["total_cost_bps"]), 1),
            "avg_exposure_pct": round(float(res["avg_exposure"]) * 100.0, 1),
        }

    val_base = run_cost_aware_backtest(panel, best_preds, val_start_idx, val_end_idx, baseline_algo)
    val_unsm = run_cost_aware_backtest(panel, best_preds, val_start_idx, val_end_idx, unsmoothed_algo)
    val_inc = run_cost_aware_backtest(panel, best_preds, val_start_idx, val_end_idx, incumbent_algo)
    val_evo = run_cost_aware_backtest(panel, best_preds, val_start_idx, val_end_idx, evolved_algo)

    # Evaluate ONCE on untouched Sealed 2026!
    test_brier, test_auc = _brier_and_auc(
        best_preds["p_dd_24h"][test_start_idx:test_end_idx],
        panel["dd_lbl"][test_start_idx:test_end_idx, :, 1],
        test_mask,
    )
    test_base = run_cost_aware_backtest(panel, best_preds, test_start_idx, test_end_idx, baseline_algo)
    test_unsm = run_cost_aware_backtest(panel, best_preds, test_start_idx, test_end_idx, unsmoothed_algo)
    test_inc = run_cost_aware_backtest(panel, best_preds, test_start_idx, test_end_idx, incumbent_algo)
    test_evo = run_cost_aware_backtest(panel, best_preds, test_start_idx, test_end_idx, evolved_algo)

    export_path = Path(args.export_bin)
    gen = 1 if evo_report["promoted"] else 0
    n_bytes = best_trainer.export_arascor1_binary(
        export_path,
        generation=gen,
        trained_samples=int(X_tr.shape[0]),
        vicreg_loss=best_vicreg,
        val_brier_dd24=best_val_brier,
        val_sharpe=float(val_evo["sharpe"]),
        algo=evolved_algo,
    )

    summary = {
        "symbols_kept": kept_symbols,
        "symbols_count": len(kept_symbols),
        "symbols_skipped_shariah": skipped_shariah,
        "symbols_skipped_history": skipped_history,
        "window": f"{dt_start}..{dt_end}",
        "bars_anchor": T,
        "train_samples": int(X_tr.shape[0]),
        "multi_seed_val_2025": seed_results,
        "selected_seed": best_seed,
        "drawdown_hazard_24h": {
            "val_2025_brier": round(best_val_brier, 4),
            "val_2025_auc": round(best_val_auc, 4),
            "sealed_2026_brier": round(test_brier, 4),
            "sealed_2026_auc": round(test_auc, 4),
        },
        "evolved_algorithm": asdict(evolved_algo.clamped()),
        "validation_2025": {
            "baseline_inv_vol": summarize(val_base),
            "aras_core_gen0_unsmoothed": summarize(val_unsm),
            "aras_core_gen0_ema": summarize(val_inc),
            "aras_core_evolved": summarize(val_evo),
        },
        "sealed_oos_2026": {
            "baseline_inv_vol": summarize(test_base),
            "aras_core_gen0_unsmoothed": summarize(test_unsm),
            "aras_core_gen0_ema": summarize(test_inc),
            "aras_core_evolved": summarize(test_evo),
        },
        "evolution": evo_report,
        "exported_bin": str(export_path),
        "exported_bytes": n_bytes,
        "format_version": ARAS_CORE_FORMAT_VERSION,
        "generation": gen,
    }
    print(json.dumps(summary, indent=2))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
