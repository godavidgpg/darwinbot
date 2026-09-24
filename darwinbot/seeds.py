"""Free starting hypotheses and rule-based child enhancement (no LLM calls).

Templates come from published daily-bar evidence (web search, 2026-09): 50-day MA trend filter on BTC
(Grayscale research), 20/55-day Donchian "turtle" breakouts on BTC/ETH, RSI / z-score mean reversion in
uptrends, time-series momentum (mixed evidence), and a close-only approximation of TradingView's
"Machine Learning: Lorentzian Classification" setup (EMA-200 trend + agreeing oscillators).
Each template carries a risk profile; founders are spread evenly across profiles.
"""
from __future__ import annotations

import copy
import random

import numpy as np

from . import backtest, strategy as S


def _c(lk, lw, op, rk, rw=1, rv=0.0):
    return {"left_kind": lk, "left_window": lw, "op": op, "right_kind": rk, "right_window": rw, "right_value": rv}


TEMPLATES = {
    "defensive": [
        ("50-day moving-average trend filter", [_c("close", 1, "gt", "sma", 50)], [_c("close", 1, "lt", "sma", 50)]),
        ("oversold bounce in an uptrend", [_c("rsi", 14, "lt", "const", rv=30.0), _c("close", 1, "gt", "sma", 100)],
         [_c("rsi", 14, "gt", "const", rv=55.0)]),
        ("calm-market trend", [_c("close", 1, "gt", "sma", 50), _c("vol", 20, "lt", "const", rv=0.8)],
         [_c("close", 1, "lt", "sma", 20)]),
    ],
    "balanced": [
        ("fast/slow EMA trend", [_c("ema", 20, "gt", "ema", 100)], [_c("ema", 20, "lt", "ema", 100)]),
        ("time-series momentum", [_c("ret", 30, "gt", "const", rv=0.0), _c("ret", 90, "gt", "const", rv=0.0)],
         [_c("ret", 30, "lt", "const", rv=0.0)]),
        ("55/20 Donchian breakout", [_c("close", 1, "gt", "high", 55)], [_c("close", 1, "lt", "low", 20)]),
        ("z-score dip buy", [_c("zscore", 20, "lt", "const", rv=-2.0)], [_c("zscore", 20, "gt", "const", rv=0.0)]),
    ],
    "aggressive": [
        ("20/10 Donchian breakout", [_c("close", 1, "gt", "high", 20)], [_c("close", 1, "lt", "low", 10)]),
        ("breakout confirmed by RSI", [_c("close", 1, "gt", "high", 20), _c("rsi", 14, "gt", "const", rv=60.0)],
         [_c("close", 1, "lt", "low", 10)]),
        # ponytail: close-only stand-in for the Lorentzian kNN classifier; the real one needs OHLC features
        ("Lorentzian-style trend + oscillator agreement",
         [_c("close", 1, "gt", "ema", 200), _c("rsi", 14, "gt", "const", rv=50.0), _c("zscore", 20, "gt", "const", rv=0.0)],
         [_c("close", 1, "lt", "ema", 50)]),
        ("fast 10/5 breakout", [_c("close", 1, "gt", "high", 10)], [_c("close", 1, "lt", "low", 5)]),
    ],
}
# position size, stop-loss and take-profit ranges per profile
SIZING = {"defensive": (0.5, (0.05, 0.10), (0.15, 0.30)),
          "balanced": (0.75, (0.10, 0.18), (0.25, 0.60)),
          "aggressive": (1.0, (0.15, 0.30), (0.50, 1.50))}
RISK_LEVELS = (0.95, 0.65, 0.35)   # founder risk_appetite: aggressive, balanced, defensive, round-robin


def profile_of(risk_appetite: float) -> str:
    return "aggressive" if risk_appetite >= 0.8 else "balanced" if risk_appetite >= 0.5 else "defensive"


def jitter(spec: dict, rng: random.Random, scale: float = 0.2) -> dict:
    """A nearby variant: windows, thresholds and exits moved by up to +-scale."""
    s = copy.deepcopy(spec)
    for cond in s.get("entry_conditions", []) + s.get("exit_conditions", []):
        for k in ("left_window", "right_window"):
            if cond[k] > 1:
                cond[k] = max(2, round(cond[k] * rng.uniform(1 - scale, 1 + scale)))
        if cond["right_kind"] == "const" and cond["right_value"]:
            cond["right_value"] = round(cond["right_value"] * rng.uniform(1 - scale / 2, 1 + scale / 2), 4)
    for k in ("stop_loss_pct", "take_profit_pct", "position_pct"):
        s[k] = round(s[k] * rng.uniform(1 - scale, 1 + scale), 4)
    s["max_holding_bars"] = max(1, round(s["max_holding_bars"] * rng.uniform(1 - scale, 1 + scale)))
    return s


def sample(rng: random.Random, universe, k: int, profile: str) -> list[dict]:
    size, sl, tp = SIZING[profile]
    out = []
    for name, entry, exit_ in rng.sample(TEMPLATES[profile], min(k, len(TEMPLATES[profile]))):
        spec = {"hypothesis": f"{name} ({profile})", "rationale": "seed rule from published daily-bar evidence",
                "symbol": rng.choice(list(universe)), "entry_conditions": entry, "exit_conditions": exit_,
                "position_pct": size, "stop_loss_pct": rng.uniform(*sl), "take_profit_pct": rng.uniform(*tp),
                "max_holding_bars": rng.randint(20, 90), "next_review_in_steps": rng.randint(10, 30)}
        out.append(jitter(spec, rng, 0.3))
    return out


def _trades(spec: dict, close, cost_rate: float) -> list:
    return backtest.run(S.parse(spec, [spec["symbol"]]), close, cost_rate).trades


def _note(s: dict, why: str) -> dict:
    s["hypothesis"] = f"{s.get('hypothesis', '')} | {why}"[-600:]
    return s


def defensive(spec: dict, close, cost_rate: float) -> dict:
    """Child 2: find where the parent's rule lost money and add the one entry filter that would have
    removed the most loss for the least missed gain (tested on the parent's own trades)."""
    s = copy.deepcopy(spec)
    s["position_pct"] = max(0.05, s["position_pct"] * 0.8)
    s["stop_loss_pct"] *= 0.8
    trades = _trades(spec, close, cost_rate)
    losers = [tr for tr in trades if tr[2] < 0]
    vol = S.feature(close, "vol", 20)
    entry_vols = [vol[tr[0]] for tr in trades if not np.isnan(vol[tr[0]])]
    vol_cap = float(np.median(entry_vols)) if entry_vols else 0.8
    filters = [("price above its 200-day average", _c("close", 1, "gt", "sma", 200)),
               ("price above its 100-day average", _c("close", 1, "gt", "sma", 100)),
               ("calmer-than-usual volatility", _c("vol", 20, "lt", "const", rv=round(vol_cap, 3))),
               ("RSI not overbought", _c("rsi", 14, "lt", "const", rv=70.0)),
               ("positive 20-day momentum", _c("ret", 20, "gt", "const", rv=0.0))]
    best, best_gain = None, 0.0
    for name, cond in filters:
        left = S.feature(close, cond["left_kind"], cond["left_window"])
        right = S.feature(close, cond["right_kind"], cond["right_window"], cond["right_value"])
        blocked = [tr for tr in trades if not (left[tr[0]] > right[tr[0]] if cond["op"] == "gt" else left[tr[0]] < right[tr[0]])]
        gain = -sum(tr[2] for tr in blocked)                # losses avoided minus gains missed
        if gain > best_gain and len(s["entry_conditions"]) < 4:
            best, best_gain = (name, cond, sum(tr[2] < 0 for tr in blocked)), gain
    if best:
        s["entry_conditions"].append(best[1])
        return _note(s, f"defensive: {best[2]} of {len(losers)} losing trades entered without {best[0]}; added it")
    stops = sum(tr[3] == "stop_loss" for tr in losers)
    if len(s["exit_conditions"]) < 4:
        s["exit_conditions"].append(_c("close", 1, "lt", "low", 10))
    return _note(s, f"defensive: no entry filter helped ({stops}/{len(losers)} losers hit the stop); exit earlier on a 10-day low")


def aggressive(spec: dict, close, cost_rate: float) -> dict:
    """Child 1: find what capped the parent's winners and loosen exactly that, with a bigger size."""
    s = copy.deepcopy(spec)
    s["position_pct"] = min(1.0, s["position_pct"] * 1.25)
    trades = _trades(spec, close, cost_rate)
    reasons = [tr[3] for tr in trades]
    winners = [tr for tr in trades if tr[2] > 0]
    if trades and reasons.count("take_profit") / len(trades) >= 0.3:
        s["take_profit_pct"] *= 1.5
        return _note(s, f"aggressive: {reasons.count('take_profit')}/{len(trades)} trades stopped at take-profit; widened it")
    held = [tr for tr in winners if tr[3] == "max_holding"]
    if held:
        s["max_holding_bars"] = round(s["max_holding_bars"] * 1.5)
        return _note(s, f"aggressive: {len(held)} winners were closed only by the holding limit; let them run longer")
    if len(trades) < 6:
        for c in s["entry_conditions"]:
            if c["right_kind"] == "const" and c["right_value"]:
                c["right_value"] += abs(c["right_value"]) * (0.15 if c["op"] == "lt" else -0.15)
            elif c["left_window"] > 2:
                c["left_window"] = max(2, round(c["left_window"] * 0.8))
        return _note(s, f"aggressive: only {len(trades)} trades; loosened the entry to trade more often")
    s["stop_loss_pct"] *= 1.2
    return _note(s, f"aggressive: {len(winners)}/{len(trades)} winners; gave trades more room (wider stop)")
