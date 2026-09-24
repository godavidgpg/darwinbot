"""Deterministic backtest + overfit checks for a hypothesis (no LLM involved).

A hypothesis is adopted only if it trades enough, is profitable in both the
in-sample (first 70%) and out-of-sample (last 30%) halves of the agent's
past data, and beats a Monte Carlo null built by circularly shifting its own
exposure series (same exposure profile, random timing).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .strategy import PositionState, StrategySpec, decide, signals


@dataclass
class Result:
    exposure: np.ndarray       # exposure held from bar t to t+1
    returns: np.ndarray        # strategy return realized on bar t
    n_trades: int
    trades: list               # (entry bar, exit bar, return after costs, exit reason)


@dataclass
class Verdict:
    passed: bool
    reason: str
    n_trades: int
    sharpe_is: float
    sharpe_oos: float
    return_is: float
    return_oos: float
    max_drawdown: float
    mc_pvalue: float
    exposure: float

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def run(spec: StrategySpec, close: np.ndarray, cost_rate: float) -> Result:
    entry, exit_ = signals(spec, close)
    n = len(close)
    expo = np.zeros(n)
    rets = np.zeros(n)
    st = PositionState()
    trades = []
    opened = 0
    prev = 0.0
    for t in range(n - 1):
        target, why = decide(spec, bool(entry[t]), bool(exit_[t]), float(close[t]), st)
        if target > 0 and not st.in_position:
            st = PositionState(True, float(close[t]), 0)
            opened = t
        elif target == 0 and st.in_position:
            trades.append((opened, t, float(close[t] / st.entry_price - 1 - 2 * cost_rate), why))
            st = PositionState()
        if st.in_position:
            st.bars_held += 1
        expo[t] = target
        rets[t + 1] = target * (close[t + 1] / close[t] - 1) - abs(target - prev) * cost_rate
        prev = target
    return Result(expo, rets, len(trades) + st.in_position, trades)


def sharpe(r: np.ndarray) -> float:
    if len(r) < 2:
        return 0.0
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    return float(((eq - peak) / peak).min()) if len(eq) else 0.0


def evaluate(spec: StrategySpec, close: np.ndarray, *, cost_rate: float, min_sharpe: float,
             max_pvalue: float, min_trades: int = 4, n_sims: int = 500, seed: int = 0) -> Verdict:
    res = run(spec, close, cost_rate)
    r = res.returns
    n = len(r)
    cut = int(n * 0.7)
    r_is, r_oos = r[:cut], r[cut:]
    s_is, s_oos = sharpe(r_is), sharpe(r_oos)
    tot_is, tot_oos = float(np.prod(1 + r_is) - 1), float(np.prod(1 + r_oos) - 1)
    s_all = sharpe(r)

    market = np.zeros(n)
    market[1:] = close[1:] / close[:-1] - 1
    rng = np.random.default_rng(seed)
    beats = 0
    if n > 60 and res.exposure.any():
        for _ in range(n_sims):
            shifted = np.roll(res.exposure, int(rng.integers(20, n - 20)))
            sim = np.zeros(n)
            sim[1:] = shifted[:-1] * market[1:]
            if sharpe(sim) >= s_all:
                beats += 1
        pval = (beats + 1) / (n_sims + 1)
    else:
        pval = 1.0

    v = Verdict(False, "", res.n_trades, s_is, s_oos, tot_is, tot_oos, max_drawdown(r), pval,
                float(res.exposure.mean()))
    if res.n_trades < min_trades:
        v.reason = f"too few trades ({res.n_trades} < {min_trades})"
    elif s_is < min_sharpe:
        v.reason = f"in-sample Sharpe {s_is:.2f} < {min_sharpe:.2f}"
    elif s_oos <= 0 or tot_oos <= 0:
        v.reason = f"failed out-of-sample (Sharpe {s_oos:.2f}, return {tot_oos:.2%})"
    elif pval > max_pvalue:
        v.reason = f"not distinguishable from random timing (p={pval:.2f} > {max_pvalue:.2f})"
    else:
        v.passed = True
        v.reason = "passed"
    return v
