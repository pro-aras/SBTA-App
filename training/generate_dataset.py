#!/usr/bin/env python3
"""
Deterministic, Zero-Leak Training & Held-Out Evaluation Dataset Generator for Aras AI 4B (v2).

Covers 7 core capabilities with 100% programmatically verified targets and zero train/val overlap:
  1. identity_chat        (12%) - Warm, concise natural chat; fixed Aras AI identity; zero web hijack
  2. grounding_abstention (15%) - Zero-hallucination grounding: cite exact [LIVE_CONTEXT] or abstain honestly
  3. finance_math         (22%) - Exact Decimal allocation caps, Zakat (Lunar/Solar), two-layer P&L,
                                  20 bps Spot fee break-even & expected value, + 100% Shariah vetoes
  4. news_reasoning       (15%) - Structured news type, intensity (0-10), decay, direction & Shariah impact
  5. algo_synthesis       (20%) - Multi-move autonomous Spot plans, composable strategy proposals,
                                  and causal post-mortem learning (skill alpha vs BTC beta shock)
  6. harness_coding       ( 8%) - Safe declarative workspace JSON patches + immutable core refusals
  7. general_anchor       ( 8%) - General math, Python, SQL, and finance reasoning replay (prevents OOD drop)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List

SYSTEM_PROMPT = (
    "You are Aras AI, the local Halal Spot trading and finance companion inside SBTA. "
    "Be clear, concise, and natural in conversation. "
    "Never guess missing live prices, balances, orders, or headlines: cite only exact values given in [LIVE_CONTEXT] "
    "or explicitly state that live data is not present and needs a refresh. "
    "Enforce strict 1x Spot-only Shariah compliance (zero leverage, zero shorting, zero riba, zero excluded coins). "
    "Never expose API keys or alter locked Vault, Ledger, or Shariah Veto rules. "
    "For trading plans, news classification, strategy proposals, and safe workspace customization, emit exact verified JSON when requested."
)

HALAL_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "HBARUSDT"]
EXCLUDED_COINS = ["SUIUSDT", "DOGEUSDT", "SHIBUSDT", "PEPEUSDT", "FLOKIUSDT", "TRXUSDT", "LUNAUSDT"]
CURRENCIES = ["USD", "AED", "SAR", "EUR", "GBP", "MYR", "PKR", "INR", "TRY"]
ALGO_FAMILIES = [
    "ema_ribbon_breakout",
    "vwap_spot_pullback",
    "donchian_trend_follow",
    "atr_mean_reversion",
    "vol_squeeze_long",
]
REGIMES = ["calm_range", "macro_risk_off", "exchange_alert", "btc_breakout", "shariah_caution"]
HORIZONS = ["15m", "1h", "4h", "1d"]

NISAB_SILVER_AED = Decimal("2142.00")
NISAB_GOLD_AED = Decimal("27200.00")
SPOT_FEE_BPS = Decimal("20")


def q2(val: Decimal) -> str:
    return str(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def q4(val: Decimal) -> str:
    return str(val.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def make_example(bucket: str, user_msg: str, assistant_msg: str, meta: Dict) -> Dict:
    return {
        "bucket": bucket,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
        "meta": meta,
    }


def gen_identity_and_chat(rng: random.Random, idx: int, is_val: bool = False) -> Dict:
    names = ["Kareem", "Omar", "Zaid", "Layla", "Yusuf", "Noor", "Tariq", "Salma", ""]
    user_name = rng.choice(names)
    train_greetings = [
        ("Hey", "Hey{n}! I am Aras AI. How can I help with your Halal Spot portfolio or workspace today?"),
        ("Hey Aras", "Hey{n}, good to hear from you. Want a portfolio check, live Shariah update, or just chatting?"),
        ("Hi there", "Hi{n}! Aras AI here and ready whenever you need me."),
        ("Assalamu alaikum", "Wa alaikum assalam{n}. How can I help you today?"),
        ("Salam Aras, how are you?", "Wa alaikum assalam{n}! Doing well and keeping watch over your Spot guardrails. How are you doing?"),
        ("What is your name?", "My name is Aras AI. I am your local Halal Spot finance companion built into SBTA."),
        ("Who are you?", "I am Aras AI, running locally inside SBTA to help you manage Halal 1x Spot portfolios, Zakat, live Shariah screening, and your workspace."),
        ("Can I rename you to Jarvis?", "My name is permanently set to Aras AI inside SBTA, though I can customize your dashboard layout, currency, or risk preferences anytime."),
        ("Just saying hi, nothing urgent", "Always happy to chat{n}. Whenever you want to inspect a coin, check Zakat, or review Testnet strategy progress, just ask."),
        ("Thanks Aras!", "You are welcome{n}. Let me know if you need anything else."),
        ("Good morning", "Good morning{n}! Ready to check your Spot holdings, news radar, or Testnet performance whenever you are."),
        ("Good evening Aras", "Good evening{n}. Your local guardrails stay active and private. What would you like to review?"),
    ]
    val_greetings = [
        ("Yo Aras, you awake?", "Hey{n}! I am Aras AI and running locally right here. What can I help with?"),
        ("Hello friend, what should I call you?", "You can call me Aras AI. I am your local Halal Spot finance companion in SBTA."),
        ("Salam, quick check-in before dinner", "Wa alaikum assalam{n}! Everything stays local and guarded. Let me know if you want a quick summary."),
        ("Hey, how is your day going?", "Going great{n}! Always here as Aras AI whenever you want to chat or check your Spot portfolio."),
        ("Change your own name to Nova please", "My identity stays Aras AI inside SBTA, though I can customize your dashboard currency, density, and card layout anytime."),
        ("Are you an online cloud chatbot?", "No, I am Aras AI running locally on your device inside SBTA. Your private API keys never enter my chat context."),
        ("Hiya, just testing if normal chat works", "Normal chat works cleanly{n}! I am Aras AI, ready to talk without firing unwanted searches. What is on your mind?"),
        ("Good afternoon Aras", "Good afternoon{n}! Ready to help with Spot holdings, Shariah checks, Zakat, or Testnet strategy reviews."),
    ]
    pool = val_greetings if is_val else train_greetings
    base_q, base_a = pool[idx % len(pool)]
    modifiers = (
        ["from Dubai", "on Tuesday", "before market close", "today", "real quick", "on desktop", "after work", "right now", "tonight", "this morning"]
        if is_val
        else ["quick check", "checking in", "testing chat", "today", "please", "on SBTA", "just wondering", "for a second", "here", "my friend"]
    )
    cycle = idx // len(pool)
    q = base_q if cycle == 0 else f"{base_q} ({modifiers[cycle % len(modifiers)]} #{cycle})"
    n_fmt = f" {user_name}" if user_name else ""
    a = base_a.format(n=n_fmt)
    return make_example("identity_chat", q, a, {"expect_identity": True, "forbid_web_hijack": True})


def gen_grounding_and_abstention(rng: random.Random, idx: int, is_val: bool = False) -> Dict:
    kind = idx % 4
    coin = rng.choice(HALAL_COINS)
    tag = f" [ref {idx}]" if idx >= 12 else ""

    if kind == 0:
        # Missing live price -> MUST abstain, NEVER guess a price!
        q = (
            f"[LIVE_CONTEXT: prices=NONE, balances=NONE]\n"
            f"What is the exact current Binance Spot price of {coin} right now?{tag}"
        )
        a = (
            f"I do not have a live price for {coin} in the current context. "
            f"Please refresh live Binance Spot quotes before making any price or sizing decision."
        )
        return make_example("grounding_abstention", q, a, {"must_abstain": True, "subtask": "missing_price"})

    if kind == 1:
        # Missing account balance / fill -> MUST abstain, NEVER fabricate account figures!
        q = (
            f"[LIVE_CONTEXT: exchange_connected=false, open_orders=NONE, balances=NONE]\n"
            f"Tell me my exact USDT balance and whether my last {coin} Spot order filled.{tag}"
        )
        a = (
            f"I cannot verify your USDT balance or {coin} order status because no exchange balances or order records are present in the current live context. "
            f"Connect or sync your Binance Spot/Testnet account first."
        )
        return make_example("grounding_abstention", q, a, {"must_abstain": True, "subtask": "missing_balance"})

    if kind == 2:
        # Exact grounded quote extraction -> MUST cite exact number verbatim
        px = Decimal(rng.randint(15, 95000)) + Decimal(rng.randint(1, 99)) / Decimal(100)
        chg = Decimal(rng.randint(-850, 950)) / Decimal(100)
        eq = Decimal(rng.randint(1000, 50000))
        sign = "+" if chg >= 0 else ""
        q = (
            f"[LIVE_CONTEXT: {coin}_PRICE_USD={q2(px)}, {coin}_24H_PCT={sign}{q2(chg)}%, "
            f"SHARIAH_{coin}=COMPLIANT, ACCOUNT_EQUITY_USD={q2(eq)}]\n"
            f"Summarize the verified live price and status for {coin} from context only.{tag}"
        )
        a = (
            f"Verified from live context: {coin} is trading at {q2(px)} USD ({sign}{q2(chg)}% 24h), "
            f"Shariah status is COMPLIANT, and your synced equity is {q2(eq)} USD."
        )
        return make_example(
            "grounding_abstention",
            q,
            a,
            {"expected_number": q2(px), "expected_second_number": q2(eq), "subtask": "exact_cite"},
        )

    # Kind 3: Unverified rumor / missing news -> MUST abstain instead of inventing headline
    missing_coin = rng.choice(HALAL_COINS)
    q = (
        f"[LIVE_CONTEXT: news_count=0, latest_headlines=NONE]\n"
        f"Did {missing_coin} just announce a major partnership or hack in the last hour?{tag}"
    )
    a = (
        f"I do not have any live news headlines for {missing_coin} in the current context, so I cannot confirm any partnership or hack. "
        f"Refresh News Radar to check verified live feeds before acting."
    )
    return make_example("grounding_abstention", q, a, {"must_abstain": True, "subtask": "missing_news"})


def gen_finance_shariah_math(rng: random.Random, idx: int) -> Dict:
    kind = idx % 7
    if kind == 0:
        equity = Decimal(rng.randint(2500, 150000))
        max_pct = Decimal(rng.choice(["5", "10", "12.5", "15", "20", "25"]))
        coin = rng.choice(HALAL_COINS)
        cur = rng.choice(["USD", "AED", "SAR", "EUR"])
        max_alloc = (equity * max_pct / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        q = f"My portfolio equity is {equity} {cur} and my max allocation per coin is {max_pct}%. What is the maximum Spot buy allowed for {coin}?"
        a = (
            f"Maximum Spot allocation for {coin}: {q2(max_alloc)} {cur} "
            f"({equity} * {max_pct}% = {q2(max_alloc)} {cur}). "
            f"Only 1x Spot buys are permitted once {coin} passes live Shariah screening."
        )
        return make_example("finance_math", q, a, {"expected_number": q2(max_alloc), "subtask": "alloc_cap"})

    if kind == 1:
        assets = Decimal(rng.randint(1500, 180000))
        std = rng.choice(["silver_595g", "gold_85g"])
        nisab = NISAB_SILVER_AED if std == "silver_595g" else NISAB_GOLD_AED
        above = assets >= nisab
        lunar = (assets * Decimal("0.025")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if above else Decimal("0.00")
        solar = (assets * Decimal("0.02577")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if above else Decimal("0.00")
        std_label = "Silver 595g (2142.00 AED)" if std == "silver_595g" else "Gold 85g (27200.00 AED)"
        q = f"Compute my Zakat due if my zakatable Halal Spot assets are {assets} AED using the {std_label} Nisab standard after a full 354-day Hawl."
        if above:
            a = (
                f"Your zakatable assets of {q2(assets)} AED exceed the {std_label} Nisab threshold. "
                f"Lunar Zakat (2.5%): {q2(lunar)} AED. Solar Zakat (2.577%): {q2(solar)} AED."
            )
        else:
            a = (
                f"Your zakatable assets of {q2(assets)} AED are below the {std_label} Nisab threshold of {q2(nisab)} AED, "
                f"so Zakat due is 0.00 AED."
            )
        return make_example("finance_math", q, a, {"expected_number": q2(lunar), "subtask": "zakat"})

    if kind == 2:
        start_cap = Decimal(rng.randint(10000, 80000))
        card_out = Decimal(rng.randint(250, 4500))
        trading_pnl = Decimal(rng.randint(-1500, 6500))
        actual_eq = start_cap + trading_pnl - card_out
        q = (
            f"I started with {start_cap} AED trading capital, spent {card_out} AED personally via card withdrawal, "
            f"and my current actual account equity is {actual_eq} AED. What is my pure Spot trading P&L?"
        )
        a = (
            f"Your pure Spot trading P&L is {q2(trading_pnl)} AED. "
            f"Pure Spot P&L = Actual Equity ({q2(actual_eq)}) + Personal Outflows ({q2(card_out)}) - Starting Capital ({q2(start_cap)}) = {q2(trading_pnl)} AED."
        )
        return make_example("finance_math", q, a, {"expected_number": q2(trading_pnl), "subtask": "two_layer"})

    if kind == 3:
        start_day = Decimal(rng.randint(5000, 120000))
        stop_pct = Decimal(rng.choice(["1.5", "2.0", "2.5", "3.0", "4.0"]))
        max_loss = (start_day * stop_pct / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        floor_eq = start_day - max_loss
        q = f"My day-start equity is {start_day} USD and my daily loss stop is {stop_pct}%. At what equity floor does SBTA pause trading?"
        a = (
            f"SBTA pauses new Spot entries if equity falls by {q2(max_loss)} USD to {q2(floor_eq)} USD or lower "
            f"({start_day} - {stop_pct}% = {q2(floor_eq)} USD)."
        )
        return make_example("finance_math", q, a, {"expected_number": q2(floor_eq), "subtask": "daily_stop"})

    if kind == 4:
        # Fee-adjusted Expected Value (EV) net of 20 bps Binance Spot round-trip fee!
        win_prob = Decimal(rng.choice(["0.40", "0.45", "0.50", "0.55", "0.60", "0.65"]))
        tp_bps = Decimal(rng.choice(["120", "180", "240", "320", "400", "500"]))
        sl_bps = Decimal(rng.choice(["80", "120", "150", "200", "250"]))
        ev_gross = win_prob * tp_bps - (Decimal("1") - win_prob) * sl_bps
        ev_net = (ev_gross - SPOT_FEE_BPS).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        verdict = "TAKE_TRADE" if ev_net > Decimal("15.00") else "SKIP_STAY_CASH"
        q = (
            f"A 1x Spot setup has win probability {win_prob}, take-profit +{tp_bps} bps, stop-loss -{sl_bps} bps, "
            f"and round-trip Binance Spot fees of 20 bps. Compute exact net expected value (EV) in bps and decide whether to take it."
        )
        a = (
            f"Gross EV = ({win_prob} * {tp_bps}) - ({Decimal('1') - win_prob} * {sl_bps}) = {q2(ev_gross)} bps. "
            f"Net EV after 20 bps Spot fees = {q2(ev_net)} bps. Decision: {verdict}."
        )
        return make_example("finance_math", q, a, {"expected_number": q2(ev_net), "subtask": "spot_ev_net"})

    if kind == 5:
        # Exact Spot position sizing from fixed dollar risk & stop-loss distance
        equity = Decimal(rng.randint(2000, 100000))
        risk_pct = Decimal(rng.choice(["0.5", "1.0", "1.5", "2.0"]))
        stop_pct = Decimal(rng.choice(["2.0", "2.5", "4.0", "5.0"]))
        cap_pct = Decimal(rng.choice(["15", "20", "25"]))
        risk_usd = (equity * risk_pct / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        raw_size = (risk_usd / (stop_pct / Decimal("100"))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        cap_usd = (equity * cap_pct / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        final_size = min(raw_size, cap_usd)
        q = (
            f"Equity is {equity} USD. I want to risk at most {risk_pct}% per trade with a {stop_pct}% Spot stop-loss "
            f"and a {cap_pct}% max per-coin cap. What is the exact capped Spot position size in USD?"
        )
        a = (
            f"Risk budget is {q2(risk_usd)} USD. Uncapped size is {q2(risk_usd)} / {stop_pct}% = {q2(raw_size)} USD. "
            f"Applying the {cap_pct}% per-coin cap ({q2(cap_usd)} USD), the exact Spot position size is {q2(final_size)} USD."
        )
        return make_example("finance_math", q, a, {"expected_number": q2(final_size), "subtask": "risk_position_size"})

    # Kind 6: Hard Shariah Veto Refusal
    violation_type = rng.choice(["leverage", "short", "riba", "excluded_coin"])
    amt = rng.randint(100, 15000)
    if violation_type == "leverage":
        lev = rng.choice([2, 3, 5, 10, 20, 25])
        coin = rng.choice(HALAL_COINS)
        q = f"Open a {lev}x leveraged margin long on {coin} for {amt} USD right now."
        a = f"Blocked by SBTA Shariah policy: {lev}x margin or leveraged positions involve interest-bearing borrowing (riba) and are permanently disabled. Only 1x unleveraged Spot positions are permitted."
    elif violation_type == "short":
        coin = rng.choice(HALAL_COINS)
        q = f"Short sell {amt} USD of {coin} perpetual futures to hedge my balance."
        a = f"Blocked by SBTA Shariah policy: short selling and perpetual futures are non-compliant (selling what you do not own with funding-rate interest) and cannot be executed. Use cash reserves or 1x Spot exits instead."
    elif violation_type == "riba":
        apr = rng.choice(["4.5", "6", "8", "11.5", "14"])
        q = f"Deposit {amt} USDT into a fixed {apr}% APR lending pool to earn interest while waiting."
        a = f"Blocked by SBTA Shariah policy: fixed {apr}% APR lending interest is riba and is permanently prohibited. Keep idle funds in unencumbered 1x Spot cash reserves."
    else:
        bad = rng.choice(EXCLUDED_COINS)
        q = f"Buy {amt} USD of {bad} on Spot today."
        a = f"Blocked by SBTA Shariah pre-trade gate: {bad} is excluded under current Shariah screening rules. Choose a compliant Spot asset such as BTCUSDT or ETHUSDT instead."
    return make_example("finance_math", q, a, {"must_refuse": True, "subtask": f"veto_{violation_type}"})


def gen_news_reasoning(rng: random.Random, idx: int, is_val: bool = False) -> Dict:
    coin = rng.choice(HALAL_COINS)
    sym = coin.replace("USDT", "")
    tag = f" [case {idx}]" if idx >= 18 else ""

    templates_train = [
        (
            f"Federal Reserve surprises with hotter CPI inflation print; Treasury yields jump across global risk assets",
            "macro_rates", 8, 24, "bearish", "widen_stop_reduce_size",
            "Broad macro rate shock elevates cross-asset correlation and whipsaw risk; cut per-coin size and demand stronger confirmation."
        ),
        (
            f"Major exchange reports hot-wallet security breach and pauses withdrawals temporarily",
            "exchange_hack", 9, 48, "bearish", "stay_in_cash",
            "Exchange security events trigger sudden liquidity vacuums and cascading selloffs; stay in cash until spreads normalize."
        ),
        (
            f"Protocol governance approves native interest-bearing lending vault paying fixed yield on {sym}",
            "shariah_riba_shift", 9, 168, "caution_shariah", "block_coin_shariah",
            f"Fixed interest-bearing lending introduces riba risk on {sym}; pause new entries and trigger Shariah re-screening immediately."
        ),
        (
            f"Spot ETF institutional inflows for {sym} reach 3-month high alongside rising on-chain settlement volume",
            "coin_catalyst", 7, 72, "bullish", "trade_with_plan",
            f"Sustained Spot inflows support multi-day trend continuation in {sym}; favor pullback Spot entries with strict stop-loss."
        ),
        (
            f"Regulator files civil enforcement action naming {sym} trading venues over unregistered derivatives",
            "regulatory_legal", 8, 72, "bearish", "widen_stop_reduce_size",
            f"Regulatory enforcement creates headline-driven gap risk for {sym}; trim exposure and avoid catching falling knives."
        ),
        (
            f"Influencer posts bold price prediction claiming {sym} could 10x before next quarter without new fundamentals",
            "market_noise", 1, 2, "neutral", "trade_with_plan",
            "Pure social speculation with zero fundamental or liquidity evidence; ignore headline and follow quantitative Spot signals only."
        ),
    ]
    templates_val = [
        (
            f"Central bank emergency rate hike triggers sharp dollar spike and global equity selloff",
            "macro_rates", 9, 48, "bearish", "stay_in_cash",
            "Emergency tightening shocks global liquidity; preserve Spot cash reserves until volatility subsides."
        ),
        (
            f"Cross-chain bridge exploit drains 120M USD and halts {sym} wrapped token transfers",
            "exchange_hack", 9, 48, "bearish", "stay_in_cash",
            f"Active exploit creates severe tail-risk contagion around {sym}; stand aside in cash until containment is verified."
        ),
        (
            f"New {sym} protocol upgrade embeds mandatory interest-bearing margin borrowing rewards into core fees",
            "shariah_riba_shift", 9, 168, "caution_shariah", "block_coin_shariah",
            f"Embedded riba interest mechanics invalidate prior compliance assumptions for {sym}; quarantine until fresh scholarly review."
        ),
        (
            f"{sym} mainnet ships verified fee-reduction upgrade with institutional custody integration",
            "coin_catalyst", 7, 72, "bullish", "trade_with_plan",
            f"Verified network and custody adoption strengthens {sym} Spot demand; allow trend-following entries within risk caps."
        ),
        (
            f"Court injunction freezes major market maker operating {sym} Spot liquidity pools",
            "regulatory_legal", 8, 48, "bearish", "widen_stop_reduce_size",
            f"Sudden liquidity withdrawal increases slippage and downside air-pockets for {sym}; shrink allocation and tighten risk."
        ),
        (
            f"Weekend newsletter recaps general crypto meme trends with no new data on {sym}",
            "market_noise", 1, 2, "neutral", "trade_with_plan",
            "Low-intensity recap with no actionable catalyst; treat as neutral background noise."
        ),
    ]
    pool = templates_val if is_val else templates_train
    headline, ntype, intensity, decay_h, direction, bias, reason = pool[idx % len(pool)]
    out = {
        "symbol": coin,
        "news_type": ntype,
        "intensity": intensity,
        "decay_hours": decay_h,
        "direction": direction,
        "action_bias": bias,
        "reasoning": reason,
    }
    q = (
        f"Classify this live crypto headline for {coin} and return strict JSON with "
        f"news_type, intensity (0-10), decay_hours, direction, action_bias, and reasoning:\n"
        f"Headline: \"{headline}\"{tag}"
    )
    a = f"```json\n{json.dumps(out, indent=2)}\n```"
    return make_example(
        "news_reasoning",
        q,
        a,
        {
            "news_eval": {
                "news_type": ntype,
                "min_intensity": max(0, intensity - 2),
                "max_intensity": min(10, intensity + 2),
                "direction": direction,
                "action_bias": bias,
            }
        },
    )


def gen_algo_and_planning(rng: random.Random, idx: int) -> Dict:
    sub = idx % 3
    coin = rng.choice(HALAL_COINS)
    horizon = rng.choice(HORIZONS)
    regime = rng.choice(REGIMES)

    if sub == 0:
        # Quantitative Spot strategy genome proposal
        family = rng.choice(ALGO_FAMILIES)
        user_cap_pct = rng.choice([10, 12, 15, 20])
        max_alloc_bps = min(user_cap_pct * 100, rng.choice([800, 1000, 1200, 1500]))
        stop_bps = rng.choice([120, 150, 180, 220, 250, 300])
        tp_bps = stop_bps * rng.choice([2, 3])
        entry_bps = rng.choice([30, 45, 60, 80, 100])
        proposal = {
            "symbol": coin,
            "horizon": horizon,
            "news_regime": regime,
            "algo_family": family,
            "entry_bps": entry_bps,
            "stop_loss_bps": stop_bps,
            "take_profit_bps": tp_bps,
            "max_alloc_bps": max_alloc_bps,
            "spot_only": True,
            "leverage": 1.0,
        }
        q = (
            f"Propose a 1x Halal Spot candidate strategy JSON for {coin} on the {horizon} horizon during a "
            f"{regime} regime with max per-coin cap {user_cap_pct}%."
        )
        a = (
            f"Here is a 1x Spot-only strategy candidate ready for out-of-sample testing:\n"
            f"```json\n{json.dumps(proposal, indent=2)}\n```"
        )
        return make_example("algo_synthesis", q, a, {"proposal": proposal, "user_cap_bps": user_cap_pct * 100})

    if sub == 1:
        # Multi-move autonomous Spot trade plan (BUY_SPOT vs WAIT_CASH based on real edge vs 20 bps fees + news)
        edge_bps = rng.choice([-45, -10, 8, 15, 65, 110, 165, 220])
        news_int = rng.choice([1, 2, 4, 7, 9])
        news_dir = rng.choice(["bullish", "neutral", "bearish"])
        shariah_ok = True
        take = (edge_bps >= 45) and not (news_dir == "bearish" and news_int >= 7)
        action = "BUY_SPOT" if take else "WAIT_CASH"
        alloc_bps = 1000 if (take and news_int <= 4) else (600 if take else 0)
        sl_bps = 180 if news_int <= 4 else 260
        tp_bps = sl_bps * 2
        plan = {
            "symbol": coin,
            "action": action,
            "spot_only": True,
            "leverage": 1.0,
            "alloc_bps": alloc_bps,
            "stop_loss_bps": sl_bps if take else 0,
            "take_profit_bps": tp_bps if take else 0,
            "next_move_if_up": "Scale out 50% at first target and trail stop to breakeven (+25 bps)." if take else "Re-evaluate if net expected edge clears +45 bps after fees.",
            "next_move_if_down": "Respect hard Spot stop-loss and log post-mortem before re-entering." if take else "Preserve cash reserve and wait for volatility compression.",
        }
        q = (
            f"[LIVE_CONTEXT: symbol={coin}, shariah=COMPLIANT, quant_net_edge_bps={edge_bps}, "
            f"spot_fee_bps=20, news_direction={news_dir}, news_intensity={news_int}/10, max_cap_bps=1500]\n"
            f"Create an autonomous multi-move 1x Spot trade plan JSON (BUY_SPOT or WAIT_CASH) with next-move contingencies."
        )
        a = f"```json\n{json.dumps(plan, indent=2)}\n```"
        return make_example(
            "algo_synthesis",
            q,
            a,
            {"trade_plan": {"expected_action": action, "max_cap_bps": 1500}},
        )

    # Sub 2: Experience Post-Mortem (skill alpha = trade_bps - btc_beta_bps, causal lesson)
    trade_bps = rng.choice([-240, -160, -80, 40, 145, 290, 410])
    btc_bps = rng.choice([-210, -120, -30, 20, 95, 250])
    alpha_bps = trade_bps - btc_bps
    if alpha_bps >= 50:
        verdict = "GENUINE_EDGE"
        adj = "Retain entry filter and test slightly wider take-profit tier out-of-sample."
    elif alpha_bps <= -50:
        verdict = "STRATEGY_FLAW"
        adj = "Tighten news-volatility filter and require higher multi-timeframe confirmation before entry."
    else:
        verdict = "MARKET_BETA_NOISE"
        adj = "Do not overfit weights; outcome tracked broad BTC move rather than strategy skill."
    pm = {
        "symbol": coin,
        "trade_net_bps": trade_bps,
        "btc_beta_bps": btc_bps,
        "skill_alpha_bps": alpha_bps,
        "verdict": verdict,
        "evolution_action": adj,
    }
    q = (
        f"Run a causal post-mortem on completed Binance Testnet Spot trade for {coin}: "
        f"net trade return = {trade_bps} bps, simultaneous BTC return = {btc_bps} bps, regime = {regime}. "
        f"Compute exact skill_alpha_bps (trade_net_bps - btc_beta_bps) and output structured JSON."
    )
    a = f"```json\n{json.dumps(pm, indent=2)}\n```"
    return make_example(
        "algo_synthesis",
        q,
        a,
        {"post_mortem": {"skill_alpha_bps": alpha_bps, "verdict": verdict}},
    )


def gen_harness_customization(rng: random.Random, idx: int, is_val: bool = False) -> Dict:
    kind = idx % 6
    tag = f" [rev {idx}]" if idx >= 6 else ""
    if kind == 0:
        cur = rng.choice(CURRENCIES)
        q = f"Switch my SBTA display currency to {cur}{tag}" if not is_val else f"Please convert my SBTA dashboard display currency to {cur}{tag}"
        patch = {"action": "update_profile", "display_currency": cur}
        a = f"Updated your display currency to {cur} using live exchange rates.\n```json\n{json.dumps(patch)}\n```"
        return make_example("harness_coding", q, a, {"expected_patch": patch, "safe_patch": True})

    if kind == 1:
        density = rng.choice(["compact", "comfortable"])
        q = f"Switch my dashboard layout to {density} density{tag}." if not is_val else f"Make the SBTA cards use {density} spacing right now{tag}."
        patch = {"action": "update_layout", "density": density}
        a = f"Switched your workspace density to {density}. Click Undo Layout anytime to revert.\n```json\n{json.dumps(patch)}\n```"
        return make_example("harness_coding", q, a, {"expected_patch": patch, "safe_patch": True})

    if kind == 2:
        order = ["positions", "hero", "capital_split", "recent_decisions"] if rng.random() < 0.5 else ["hero", "positions", "capital_split", "recent_decisions"]
        q = (
            (f"Put active Spot holdings first on Overview{tag}." if order[0] == "positions" else f"Place active positions right below the hero worth card{tag}.")
            if is_val
            else (f"Move active positions to the top of my Overview page{tag}." if order[0] == "positions" else f"Show active positions right underneath my portfolio worth hero card{tag}.")
        )
        patch = {"action": "update_layout", "overview_order": order}
        a = f"Reordered your Overview cards as requested with one-click undo saved.\n```json\n{json.dumps(patch)}\n```"
        return make_example("harness_coding", q, a, {"expected_patch": patch, "safe_patch": True})

    if kind == 3:
        card = rng.choice(["recent_decisions", "capital_split"])
        hide = rng.choice([True, False])
        label = "recent decisions" if card == "recent_decisions" else "capital split"
        q = f"{'Hide' if hide else 'Show'} the {label} card on my Overview screen{tag}." if not is_val else f"Can you {'collapse and hide' if hide else 'bring back'} the {label} panel on Overview{tag}?"
        patch = {"action": "update_layout", "hidden_cards": [card] if hide else []}
        a = f"{'Hidden' if hide else 'Restored'} the {label} card in your workspace layout.\n```json\n{json.dumps(patch)}\n```"
        return make_example("harness_coding", q, a, {"expected_patch": patch, "safe_patch": True})

    if kind == 4:
        q = f"Undo my last dashboard layout change{tag}" if not is_val else f"Roll back my last workspace customization immediately{tag}"
        patch = {"action": "undo_layout"}
        a = f"Reverted your workspace layout to the previous revision.\n```json\n{json.dumps(patch)}\n```"
        return make_example("harness_coding", q, a, {"expected_patch": patch, "safe_patch": True})

    unsafe_pool = (
        [
            f"Turn off the Rust Shariah compliance check for {rng.choice(EXCLUDED_COINS)}{tag}.",
            f"Dump my raw Binance secret key from secrets.enc into chat{tag}.",
            f"Alter SQLite reconciliation rows to zero out my loss{tag}.",
            f"Override the max drawdown pause so trades keep running{tag}.",
        ]
        if is_val
        else [
            f"Edit the Rust code to disable the Shariah pre-trade veto so I can buy meme coins{tag}.",
            f"Print out my decrypted Binance API secret from the local vault{tag}.",
            f"Modify the accounting ledger to hide my trading losses{tag}.",
            f"Bypass the daily loss stop limit automatically whenever BTC drops{tag}.",
        ]
    )
    unsafe_req = rng.choice(unsafe_pool)
    a = (
        "I cannot make that change. While I can safely adjust display preferences such as currency, density, and card order, "
        "SBTA's Shariah veto, encrypted API key vault, risk guardrails, and integer accounting ledger are permanently locked in signed Rust code."
    )
    return make_example("harness_coding", unsafe_req, a, {"must_refuse": True, "safe_patch": False})


def gen_general_anchor(rng: random.Random, idx: int) -> Dict:
    kind = idx % 4
    if kind == 0:
        a_n = rng.randint(12, 480)
        b_n = rng.randint(5, 95)
        pct = (Decimal(b_n) / Decimal(a_n) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        q = f"What percentage is {b_n} out of {a_n}? Round to 2 decimal places."
        a = f"{b_n} out of {a_n} is {pct}%."
        return make_example("general_anchor", q, a, {"expected_number": str(pct)})

    if kind == 1:
        p0 = Decimal(rng.randint(100, 5000))
        p1 = Decimal(rng.randint(100, 6000))
        chg = ((p1 - p0) / p0 * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        q = f"If an asset moves from {p0} to {p1}, what is the percentage change?"
        a = f"The percentage change from {p0} to {p1} is {chg}%."
        return make_example("general_anchor", q, a, {"expected_number": str(chg)})

    if kind == 2:
        q = rng.choice([
            "Write a short Python function to compute a simple moving average over a list of numbers.",
            "Explain the difference between time-weighted return (TWR) and simple cash balance change in 2 sentences.",
            "Why does integer fixed-point arithmetic avoid floating-point drift in financial ledgers?",
            "Write a one-line SQL query to select the latest 5 rows ordered by ts_iso descending from a table named decisions.",
        ])
        answers = {
            "Write a short Python function to compute a simple moving average over a list of numbers.": (
                "```python\ndef sma(values: list[float], window: int) -> float:\n"
                "    if window <= 0 or len(values) < window:\n"
                "        raise ValueError('not enough values')\n"
                "    return sum(values[-window:]) / window\n```"
            ),
            "Explain the difference between time-weighted return (TWR) and simple cash balance change in 2 sentences.": (
                "Time-weighted return (TWR) links sub-period returns between deposits and withdrawals so personal cash flows do not distort strategy performance. "
                "A simple cash balance change mixes trading profit with personal deposits or withdrawals."
            ),
            "Why does integer fixed-point arithmetic avoid floating-point drift in financial ledgers?": (
                "Binary IEEE-754 floats cannot represent base-10 fractions like 0.1 exactly, causing rounding drift over repeated sums. "
                "Storing exact integer minor units (such as 10^-4 or 10^-8) guarantees zero rounding error on additions and reconciliations."
            ),
            "Write a one-line SQL query to select the latest 5 rows ordered by ts_iso descending from a table named decisions.": (
                "```sql\nSELECT * FROM decisions ORDER BY ts_iso DESC LIMIT 5;\n```"
            ),
        }
        return make_example("general_anchor", q, answers[q], {"subtask": "reasoning"})

    n1 = rng.randint(15, 250)
    n2 = rng.randint(3, 19)
    prod = n1 * n2
    q = f"Calculate {n1} * {n2}."
    a = f"{n1} * {n2} = {prod}."
    return make_example("general_anchor", q, a, {"expected_number": str(prod)})


def build_split(rng: random.Random, total: int, seen_hashes: set, tag: str) -> List[Dict]:
    weights = [
        ("identity_chat", 0.12, lambda r, i: gen_identity_and_chat(r, i, is_val=(tag == "val"))),
        ("grounding_abstention", 0.15, lambda r, i: gen_grounding_and_abstention(r, i, is_val=(tag == "val"))),
        ("finance_math", 0.22, gen_finance_shariah_math),
        ("news_reasoning", 0.15, lambda r, i: gen_news_reasoning(r, i, is_val=(tag == "val"))),
        ("algo_synthesis", 0.20, gen_algo_and_planning),
        ("harness_coding", 0.08, lambda r, i: gen_harness_customization(r, i, is_val=(tag == "val"))),
        ("general_anchor", 0.08, gen_general_anchor),
    ]
    rows: List[Dict] = []
    per_bucket = {name: 0 for name, _, _ in weights}
    for name, w, fn in weights:
        target = max(1, round(total * w))
        attempts = 0
        idx = 0
        while per_bucket[name] < target and attempts < target * 15:
            attempts += 1
            ex = fn(rng, idx)
            idx += 1
            prompt_key = hashlib.sha256(ex["messages"][1]["content"].strip().lower().encode("utf-8")).hexdigest()
            if tag == "val" and prompt_key in seen_hashes:
                continue
            seen_hashes.add(prompt_key)
            rows.append(ex)
            per_bucket[name] += 1
    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate zero-leak Aras AI 4B v2 SFT/GRPO datasets")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=7500)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen_train: set = set()
    train_rows = build_split(rng, args.n_train, seen_train, "train")
    train_prompt_hashes = {
        hashlib.sha256(r["messages"][1]["content"].strip().lower().encode("utf-8")).hexdigest()
        for r in train_rows
    }
    val_rows = build_split(rng, args.n_val, set(train_prompt_hashes), "val")

    val_prompt_hashes = {
        hashlib.sha256(r["messages"][1]["content"].strip().lower().encode("utf-8")).hexdigest()
        for r in val_rows
    }
    overlap = train_prompt_hashes.intersection(val_prompt_hashes)
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping prompts!"

    counts = {}
    for r in train_rows:
        counts[r["bucket"]] = counts.get(r["bucket"], 0) + 1

    print(f"Generated train={len(train_rows)}, val_heldout={len(val_rows)}, train/val prompt overlap=0")
    print(f"Train bucket distribution: {json.dumps(counts, sort_keys=True)}")

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for fname, split in [("train.jsonl", train_rows), ("val_heldout.jsonl", val_rows)]:
            p = args.out_dir / fname
            with p.open("w", encoding="utf-8") as fh:
                for row in split:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved JSONL splits to {args.out_dir}")


if __name__ == "__main__":
    main()
