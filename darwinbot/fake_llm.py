"""Offline stand-in for Claude used by --fake runs and tests (costs nothing).

It returns random but schema-valid answers so the whole survival loop,
including simulated API billing, can be exercised without a key.
"""
from __future__ import annotations

import random
import re

from .config import EFFORTS, STYLES
from .genome import BOUNDS

TEMPLATES = [
    [("close", 1, "gt", "sma", 50, 0), ("ret", 20, "gt", "const", 1, 0.0)],
    [("rsi", 14, "lt", "const", 1, 30.0)],
    [("close", 1, "gt", "high", 20, 0)],
    [("zscore", 20, "lt", "const", 1, -1.5)],
    [("ema", 12, "gt", "ema", 26, 0), ("vol", 20, "lt", "const", 1, 0.3)],
    [("sma", 20, "gt", "sma", 100, 0)],
]
EXITS = [[], [("rsi", 14, "gt", "const", 1, 70.0)], [("close", 1, "lt", "sma", 20, 0)], [("close", 1, "lt", "low", 10, 0)]]


def _cond(t):
    lk, lw, op, rk, rw, rv = t
    return {"left_kind": lk, "left_window": lw, "op": op, "right_kind": rk, "right_window": rw, "right_value": rv}


def _universe(prompt: str) -> list[str]:
    m = re.search(r'"universe":\[(.*?)\]', prompt)
    if m:
        syms = re.findall(r'"([A-Z0-9_.\-^=]+)"', m.group(1))
        if syms:
            return syms
    return ["SPY"]


def _models(prompt: str) -> list[str]:
    return re.findall(r"claude-[a-z0-9\-]+", prompt) or ["claude-haiku-4-5"]


def _genome(rng: random.Random, prompt: str) -> dict:
    g = {k: rng.uniform(lo, hi) for k, (lo, hi) in BOUNDS.items()}
    uni = _universe(prompt)
    g.update(model=rng.choice(sorted(set(_models(prompt)))), effort=rng.choice(EFFORTS),
             style=rng.choice(STYLES), doctrine="Stay alive first; only trade edges that survive out-of-sample.",
             universe=rng.sample(uni, rng.randint(1, len(uni))))
    for k in ("max_tokens", "min_review_interval", "memory_size", "lookback_bars"):
        g[k] = int(g[k])
    return g


def generate(purpose: str, prompt: str, rng: random.Random) -> dict:
    if purpose == "hypothesis":
        m = re.search(r'"candidates_requested":(\d+)', prompt)
        return {"candidates": [_candidate(prompt, rng) for _ in range(int(m.group(1)) if m else 1)]}
    if purpose == "design_child":
        return {"design_rationale": "fake child", "child": _genome(rng, prompt)}
    if purpose == "allocate":
        m = re.search(r'"feasible_n":\[(\d+),(\d+)\]', prompt)
        lo, hi = (int(m.group(1)), int(m.group(2))) if m else (1, 3)
        n = rng.randint(lo, hi)
        return {"n_agents": n, "rationale": "fake allocation", "founders": [_genome(rng, prompt) for _ in range(n)]}
    raise ValueError(f"unknown purpose {purpose}")


def _candidate(prompt: str, rng: random.Random) -> dict:
    entry = [_cond(t) for t in rng.choice(TEMPLATES)]
    for c in entry:
        c["left_window"] = max(1, int(c["left_window"] * rng.uniform(0.6, 1.6)))
    return {
        "hypothesis": "fake hypothesis", "rationale": "offline dry run",
        "symbol": rng.choice(_universe(prompt)),
        "entry_conditions": entry, "exit_conditions": [_cond(t) for t in rng.choice(EXITS)],
        "position_pct": rng.uniform(0.2, 1.0), "stop_loss_pct": rng.uniform(0.02, 0.1),
        "take_profit_pct": rng.uniform(0.03, 0.3), "max_holding_bars": rng.randint(5, 60),
        "next_review_in_steps": rng.randint(3, 20),
    }
