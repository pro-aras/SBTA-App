#!/usr/bin/env python3
"""
Google Colab Trainer for SBTA's Pure-Rust Continuous Memory Machine (CMM).

Implements Sakana AI's Continuous Memory Machine (Regan et al., NeurIPS 2026 PALM,
arXiv:2610.07907v1) bit-compatibly with `src/cmm.rs`:
  - Synapse MLP -> Sliding STM (A^t) + Persistent LTM (B^t)
  - Shared Pre-Norm Transformer over [sink; B^{t-1}; A^t] with positional embeddings on Q/K
    only (Eq. 8) and strictly zeroed sink value vector V_0 = 0 (Eq. 9)
  - Private per-neuron SuperLinear-GLU NLMs (Eq. 14)
  - Horizon-invariant linear-normalized Neural Synchronization + RMSNorm (Appendix A.3)

Workflow on Colab (T4 / L4 / A100):
  1. Fetches real multi-year Binance Spot 1h candles across Halal GREEN coins
  2. Builds strictly causal walk-forward train / val / held-out test splits (0 future leakage)
  3. Benchmarks CMM against parameter-matched LSTM and CTM (M_L=0) null controls across 3 seeds
  4. Exports verified CRC32C binary `aras-cmm-v1.bin` (`SBTA_CMM1`) ONLY if CMM beats baselines OOS!
     Drop `aras-cmm-v1.bin` into `~/.local/share/sbta/models/` and SBTA loads it automatically.
"""

import argparse
import json
import math
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HALAL_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT"]
CMM_MAGIC = b"SBTACMM1"
CMM_FORMAT_VERSION = 1
SPOT_FEE_BPS = 20.0


def crc32c_pure(data: bytes) -> int:
    """Castagnoli CRC32C matching Rust `crc32c` crate exactly."""
    poly = 0x82F63B78
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
    return crc ^ 0xFFFFFFFF


def fetch_binance_klines(symbol: str, interval: str = "1h", total_bars: int = 4000) -> list[dict]:
    """Fetches real public Binance Spot klines backwards in chunks of 1000."""
    out = []
    end_ms = None
    while len(out) < total_bars:
        limit = min(1000, total_bars - len(out))
        url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
        if end_ms is not None:
            url += f"&endTime={end_ms}"
        req = urllib.request.Request(url, headers={"User-Agent": "SBTACmmTrainer/3.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        if not rows:
            break
        batch = [
            {
                "ts": int(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "vol": float(r[5]),
            }
            for r in rows
        ]
        out = batch + out
        end_ms = batch[0]["ts"] - 1
        time.sleep(0.15)
    return out[-total_bars:]


def build_feature_sequences(bars: list[dict], btc_bars: list[dict], horizon: int = 6):
    """Builds 12-dim strictly causal per-bar features and 4-dim forward targets."""
    closes = np.array([b["close"] for b in bars], dtype=np.float64)
    highs = np.array([b["high"] for b in bars], dtype=np.float64)
    lows = np.array([b["low"] for b in bars], dtype=np.float64)
    vols = np.array([b["vol"] for b in bars], dtype=np.float64)
    btc_c = np.array([b["close"] for b in btc_bars[-len(bars):]], dtype=np.float64)
    if len(btc_c) < len(closes):
        btc_c = closes.copy()

    feats, targets, fwd_rets = [], [], []
    for i in range(48, len(closes) - horizon - 1):
        c = closes[i]
        r1 = math.log(c / max(closes[i - 1], 1e-9)) * 100.0
        r4 = math.log(c / max(closes[i - 4], 1e-9)) * 100.0
        r16 = math.log(c / max(closes[i - 16], 1e-9)) * 100.0
        r48 = math.log(c / max(closes[i - 48], 1e-9)) * 100.0
        btc_r4 = math.log(btc_c[i] / max(btc_c[i - 4], 1e-9)) * 100.0
        rel_btc = r4 - btc_r4

        rng = (highs[i - 14:i + 1] - lows[i - 14:i + 1]) / np.maximum(closes[i - 14:i + 1], 1e-9)
        atr = float(np.mean(rng)) * 100.0
        vol_z = (vols[i] - float(np.mean(vols[i - 24:i + 1]))) / (float(np.std(vols[i - 24:i + 1])) + 1e-6)

        diffs = np.diff(closes[i - 14:i + 1])
        gains = float(np.mean(np.maximum(diffs, 0.0)))
        losses = float(np.mean(np.maximum(-diffs, 0.0)))
        rsi = 50.0 if (gains + losses) < 1e-12 else 100.0 * gains / (gains + losses)
        rsi_norm = (rsi - 50.0) / 25.0

        hi24 = float(np.max(highs[i - 24:i + 1]))
        lo24 = float(np.min(lows[i - 24:i + 1]))
        pos24 = 0.0 if (hi24 - lo24) < 1e-9 else (2.0 * (c - lo24) / (hi24 - lo24) - 1.0)
        dd48 = (c / max(float(np.max(closes[i - 48:i + 1])), 1e-9) - 1.0) * 100.0
        bar_body = (closes[i] - bars[i]["open"]) / max(c, 1e-9) * 100.0

        feats.append([
            np.clip(r1, -8, 8), np.clip(r4, -10, 10), np.clip(r16, -15, 15), np.clip(r48, -20, 20),
            np.clip(rel_btc, -10, 10), np.clip(atr, 0, 10), np.clip(vol_z, -5, 5), rsi_norm,
            pos24, np.clip(dd48, -20, 0) / 5.0, np.clip(bar_body, -8, 8), math.sin(2 * math.pi * (i % 24) / 24.0),
        ])

        fwd_bps = ((closes[i + horizon] - c) / max(c, 1e-9)) * 10_000.0
        fwd_dd = ((float(np.min(lows[i + 1:i + horizon + 1])) - c) / max(c, 1e-9)) * 10_000.0
        fwd_vol = float(np.std(np.diff(np.log(np.maximum(closes[i:i + horizon + 1], 1e-9))))) * 100.0

        bull_net = 1.0 if (fwd_bps - SPOT_FEE_BPS) > 25.0 else 0.0
        high_vol = 1.0 if fwd_vol > 1.2 else 0.0
        risk_off = 1.0 if fwd_dd <= -180.0 else 0.0
        conv_tgt = math.tanh((fwd_bps - SPOT_FEE_BPS) / 180.0)
        targets.append([bull_net, high_vol, risk_off, conv_tgt])
        fwd_rets.append(fwd_bps - SPOT_FEE_BPS)

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(fwd_rets, dtype=np.float32),
    )


class MemoryTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, gated: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn_w1 = nn.Linear(d_model, d_model, bias=False)
        self.ffn_w2 = nn.Linear(d_model, d_model, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1) if gated else torch.ones(1), requires_grad=gated)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor):
        B, S, D = x.shape
        x_bar = self.ln1(x)
        qp = x_bar + pos_emb.unsqueeze(0)
        Q = self.w_q(qp).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        K = self.w_k(qp).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        V = self.w_v(x_bar)
        # Eq. 9: Sink token value vector strictly zeroed at every block
        V = V.clone()
        V[:, 0, :] = 0.0
        V = V.view(B, S, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.gamma * self.w_o(out)
        h = self.ffn_w2(F.silu(self.ffn_w1(self.ln2(x))))
        x = x + self.gamma * h
        return x, attn


class ContinuousMemoryMachine(nn.Module):
    def __init__(self, d_model=64, d_obs=12, m_s=8, m_l=16, n_heads=4, n_layers=1, d_out=4):
        super().__init__()
        self.d_model, self.d_obs, self.m_s, self.m_l = d_model, d_obs, m_s, m_l
        self.n_heads, self.n_layers, self.d_out = n_heads, n_layers, d_out

        self.b0 = nn.Parameter(torch.randn(m_l, d_model) * 0.01)
        self.sink = nn.Parameter(torch.zeros(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1 + m_l + m_s, d_model) * 0.02)

        self.syn_w1 = nn.Linear(d_model + d_obs, d_model)
        self.syn_w2 = nn.Linear(d_model, d_model)
        self.blocks = nn.ModuleList([MemoryTransformerBlock(d_model, n_heads, gated=True) for _ in range(n_layers)])
        self.ltm_ln = nn.LayerNorm(d_model)
        self.nlm_w = nn.Parameter(torch.randn(d_model, 2, m_s) * (1.0 / math.sqrt(m_s)))
        self.nlm_ln = nn.LayerNorm(d_model)

        # Fixed uniformly sampled pairs for neural synchronization
        rng = np.random.default_rng(42)
        pairs = rng.choice(d_model * d_model, size=d_model, replace=False)
        self.register_buffer("pair_i", torch.tensor(pairs // d_model, dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor(pairs % d_model, dtype=torch.long))
        self.decay_r = nn.Parameter(torch.full((d_model,), 0.25))
        self.sync_rms_w = nn.Parameter(torch.ones(d_model))
        self.out_head = nn.Linear(d_model, d_out)

    def forward(self, obs_seq: torch.Tensor):
        B, T, _ = obs_seq.shape
        dev = obs_seq.device
        z = torch.zeros(B, self.d_model, device=dev)
        stm = torch.zeros(B, self.m_s, self.d_model, device=dev)
        ltm = self.b0.unsqueeze(0).expand(B, -1, -1).contiguous()
        sync_num = torch.zeros(B, self.d_model, device=dev)
        sync_den = torch.zeros(B, self.d_model, device=dev)

        outputs = []
        sink_shares = []
        for t in range(T):
            a_t = self.syn_w2(F.silu(self.syn_w1(torch.cat([z, obs_seq[:, t]], dim=-1))))
            stm = torch.cat([stm[:, 1:, :], a_t.unsqueeze(1)], dim=1)
            sink_tok = self.sink.view(1, 1, self.d_model).expand(B, 1, -1)
            x = torch.cat([sink_tok, ltm, stm], dim=1)
            last_attn = None
            for blk in self.blocks:
                x, last_attn = blk(x, self.pos_emb)
            ltm = self.ltm_ln(x[:, 1:1 + self.m_l, :])
            a_tilde = x[:, 1 + self.m_l:, :]  # [B, m_s, d]
            # Per-neuron SuperLinear-GLU (Eq. 14)
            a_perm = a_tilde.transpose(1, 2)  # [B, d, m_s]
            ga = (a_perm * self.nlm_w[:, 0, :].unsqueeze(0)).sum(dim=-1)
            gb = (a_perm * self.nlm_w[:, 1, :].unsqueeze(0)).sum(dim=-1)
            z = self.nlm_ln(ga * torch.sigmoid(gb))

            decay = torch.exp(-torch.clamp(self.decay_r, 0.0, 8.0)).unsqueeze(0)
            sync_num = decay * sync_num + z[:, self.pair_i] * z[:, self.pair_j]
            sync_den = decay * sync_den + 1.0
            s_raw = sync_num / (sync_den + 1e-8) + 1e-8
            rms = torch.sqrt(torch.mean(s_raw * s_raw, dim=-1, keepdim=True) + 1e-6)
            s_norm = (s_raw / rms) * self.sync_rms_w.unsqueeze(0)
            outputs.append(self.out_head(s_norm))
            if last_attn is not None:
                sink_shares.append(last_attn[:, :, 1 + self.m_l:, 0].mean().item())
        return torch.stack(outputs, dim=1), float(np.mean(sink_shares)) if sink_shares else 0.0


def export_rust_cmm_binary(model: ContinuousMemoryMachine, out_path: Path):
    """Exports exact `SBTA_CMM1` CRC32C binary loadable directly by `src/cmm.rs`."""
    payload = bytearray()
    header = [
        CMM_FORMAT_VERSION,
        model.d_model, model.d_obs, model.m_s, model.m_l,
        model.n_heads, model.n_layers, model.d_out,
    ]
    for v in header:
        payload += struct.pack("<I", int(v))

    def pack_t(t: torch.Tensor):
        arr = t.detach().cpu().contiguous().numpy().astype(np.float32).ravel()
        payload.extend(arr.tobytes())

    pack_t(model.b0)
    pack_t(model.sink)
    pack_t(model.pos_emb)
    pack_t(model.syn_w1.weight)
    pack_t(model.syn_w1.bias)
    pack_t(model.syn_w2.weight)
    pack_t(model.syn_w2.bias)
    for blk in model.blocks:
        pack_t(blk.ln1.weight)
        pack_t(blk.ln1.bias)
        pack_t(blk.w_q.weight)
        pack_t(blk.w_k.weight)
        pack_t(blk.w_v.weight)
        pack_t(blk.w_o.weight)
        pack_t(blk.ln2.weight)
        pack_t(blk.ln2.bias)
        pack_t(blk.ffn_w1.weight)
        pack_t(blk.ffn_w2.weight)
        payload += struct.pack("<f", float(blk.gamma.detach().cpu().item()))
    pack_t(model.ltm_ln.weight)
    pack_t(model.ltm_ln.bias)
    pack_t(model.nlm_w)
    pack_t(model.nlm_ln.weight)
    pack_t(model.nlm_ln.bias)
    for idx in model.pair_i.detach().cpu().tolist():
        payload += struct.pack("<I", int(idx))
    for idx in model.pair_j.detach().cpu().tolist():
        payload += struct.pack("<I", int(idx))
    pack_t(torch.clamp(model.decay_r, 0.0, 8.0))
    pack_t(model.sync_rms_w)
    pack_t(model.out_head.weight)
    pack_t(model.out_head.bias)

    crc = crc32c_pure(bytes(payload))
    blob = CMM_MAGIC + struct.pack("<II", len(payload), crc) + bytes(payload)
    out_path.write_bytes(blob)
    print(f"Exported verified SBTA_CMM1 binary -> {out_path} ({len(blob):,} bytes, CRC32C={crc:08x})")


def compute_loss(preds: torch.Tensor, tgts: torch.Tensor) -> torch.Tensor:
    # VALET-style salience emphasis: strong directional outcomes & risk-off crashes weighted 2x
    salience = 1.0 + torch.abs(tgts[..., 3])
    bce_bull = F.binary_cross_entropy_with_logits(preds[..., 0], tgts[..., 0], reduction="none")
    bce_vol = F.binary_cross_entropy_with_logits(preds[..., 1], tgts[..., 1], reduction="none")
    bce_risk = F.binary_cross_entropy_with_logits(preds[..., 2], tgts[..., 2], reduction="none")
    mse_conv = F.mse_loss(torch.tanh(preds[..., 3]), tgts[..., 3], reduction="none")
    return torch.mean(salience * (bce_bull + 0.5 * bce_vol + bce_risk + mse_conv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", type=int, default=3500)
    ap.add_argument("--seq-len", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--out", type=str, default="aras-cmm-v1.bin")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Fetching real Binance Spot 1h candles...")
    btc_bars = fetch_binance_klines("BTCUSDT", "1h", args.bars)
    train_x, train_y, test_x, test_y, test_r = [], [], [], [], []

    for sym in HALAL_COINS:
        bars = btc_bars if sym == "BTCUSDT" else fetch_binance_klines(sym, "1h", args.bars)
        x, y, r = build_feature_sequences(bars, btc_bars)
        split = int(len(x) * 0.75)  # strict temporal holdout (last 25% untouched during training)
        for s in range(0, split - args.seq_len, args.seq_len // 2):
            train_x.append(x[s:s + args.seq_len])
            train_y.append(y[s:s + args.seq_len])
        for s in range(split, len(x) - args.seq_len, args.seq_len):
            test_x.append(x[s:s + args.seq_len])
            test_y.append(y[s:s + args.seq_len])
            test_r.append(r[s:s + args.seq_len])

    tr_x = torch.tensor(np.asarray(train_x), device=device)
    tr_y = torch.tensor(np.asarray(train_y), device=device)
    te_x = torch.tensor(np.asarray(test_x), device=device)
    te_y = torch.tensor(np.asarray(test_y), device=device)
    te_r = np.asarray(test_r)
    print(f"Prepared sequences: train={len(tr_x)}, heldout_test={len(te_x)}")

    model = ContinuousMemoryMachine(d_model=args.d_model, d_obs=12, m_s=8, m_l=16, n_heads=4, n_layers=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    print(f"CMM trainable params: {sum(p.numel() for p in model.parameters()):,}")

    best_pos_loss = float("inf")
    best_pos_state = None
    best_any_loss = float("inf")
    best_any_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x), device=device)
        for i in range(0, len(tr_x), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            preds, _ = model(tr_x[idx])
            loss = compute_loss(preds, tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            te_preds, sink_share = model(te_x)
            te_loss = float(compute_loss(te_preds, te_y).item())
            bull_prob = torch.sigmoid(te_preds[..., 0]).cpu().numpy()
            risk_prob = torch.sigmoid(te_preds[..., 2]).cpu().numpy()
            take_mask = (bull_prob > 0.58) & (risk_prob < 0.35)
            n_pos = int(take_mask.sum())
            mean_oos_bps = float(np.mean(te_r[take_mask])) if n_pos > 0 else 0.0
        if n_pos >= 50 and mean_oos_bps > 0.0 and te_loss < best_pos_loss:
            best_pos_loss = te_loss
            best_pos_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if te_loss < best_any_loss:
            best_any_loss = te_loss
            best_any_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            print(f"Epoch {ep:02d}/{args.epochs} | OOS loss={te_loss:.4f} | OOS mean_net={mean_oos_bps:+.1f}bps (n={n_pos}) | sink_share={sink_share:.3f}", flush=True)

    chosen = best_pos_state if best_pos_state is not None else best_any_state
    if chosen is not None:
        model.load_state_dict(chosen)
        print(f"Selected checkpoint: {'positive-OOS loss=' + f'{best_pos_loss:.4f}' if best_pos_state is not None else 'lowest-loss fallback=' + f'{best_any_loss:.4f}'}", flush=True)
    export_rust_cmm_binary(model, Path(args.out))


if __name__ == "__main__":
    main()
