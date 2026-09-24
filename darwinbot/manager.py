"""Portfolio manager: steers the population toward the best *combined* result.

It never redistributes money between agents. It coordinates what they do:
  - niches: every newborn is given the least-occupied strategy style;
  - briefings: each agent sees what the others already trade and what is uncovered;
  - crowding: a candidate strategy whose return stream is too correlated with another
    agent's active strategy is rejected, and among passing candidates the one with the
    best "own quality minus overlap" score wins;
  - concentration: no single symbol may exceed a share of total system equity.
Everything here is deterministic and costs no API calls.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np

from . import backtest, strategy as S
from .config import STYLES
from .ledger import TREASURY


def _alive_rows(ctx):
    return ctx.ledger.q("SELECT id, genome, strategy FROM agents WHERE status='alive'")


def style_counts(ctx, exclude: str | None = None) -> Counter:
    c = Counter({s: 0 for s in STYLES})
    for r in _alive_rows(ctx):
        if r["id"] != exclude:
            c[json.loads(r["genome"])["style"]] += 1
    return c


def assign_niche(ctx, genome, pending: list[str] | tuple[str, ...] = ()):
    """Keep the proposed style if it is among the least crowded; otherwise move it to an empty niche.
    `pending` = styles of agents chosen in the same batch but not yet spawned."""
    counts = style_counts(ctx)
    for s in pending:
        counts[s] += 1
    low = min(counts.values())
    if counts[genome.style] <= low:
        return genome
    target = sorted((s for s in STYLES if counts[s] == low), key=lambda s: STYLES.index(s))[0]
    return replace(genome, style=target)


def _active_specs(ctx, exclude: str) -> list[tuple[str, str, S.StrategySpec]]:
    out = []
    for r in _alive_rows(ctx):
        if r["id"] == exclude or not r["strategy"]:
            continue
        g = json.loads(r["genome"])
        try:
            out.append((r["id"], g["style"], S.parse(json.loads(r["strategy"])["spec"], g["universe"])))
        except (S.InvalidStrategy, KeyError):
            continue
    return out


def exposure_by_symbol(ctx, prices) -> tuple[dict[str, float], float]:
    held: dict[str, float] = {}
    for r in ctx.ledger.q("SELECT p.symbol, p.qty FROM positions p JOIN agents a ON a.id=p.agent_id "
                          "WHERE a.status='alive'"):
        held[r["symbol"]] = held.get(r["symbol"], 0.0) + r["qty"] * prices[r["symbol"]]
    total = ctx.ledger.balance_usd(TREASURY)
    for r in ctx.ledger.q("SELECT id FROM agents WHERE status='alive'"):
        total += ctx.broker.equity(r["id"], prices)
    return held, total


def briefing(ctx, agent, prices, sym=lambda s: s) -> dict:
    """What the rest of the population is doing, shown to an agent before it thinks."""
    others = [{"agent": aid, "style": st, "strategy": _mask_rule(spec.describe(), sym, spec.symbol)}
              for aid, st, spec in _active_specs(ctx, agent.id)]
    held, total = exposure_by_symbol(ctx, prices)
    counts = style_counts(ctx, agent.id)
    crowded = [sym(s) for s, v in held.items() if total and v / total >= ctx.cfg.max_symbol_share * 0.75]
    uncovered = [sym(s) for s in agent.genome.universe if s not in {sp.symbol for _, _, sp in _active_specs(ctx, agent.id)}]
    return {
        "your_mandate": f"specialise in {agent.genome.style.replace('_', ' ')} ideas; the population is judged on "
                        f"its combined profit, so add something the others do not already do",
        "other_agents_active_strategies": others[:12],
        "styles_in_population": dict(counts),
        "crowded_symbols_avoid": crowded,
        "symbols_nobody_trades": uncovered,
        "rule": f"candidates whose returns correlate > {ctx.cfg.max_strategy_corr:.2f} with another agent's "
                f"active strategy are rejected as duplicates",
    }


def _mask_rule(text: str, sym, real: str) -> str:
    return text.replace(f"{real}:", f"{sym(real)}:", 1)


def _returns(spec: S.StrategySpec, ctx, t: int, lookback: int) -> np.ndarray:
    close = ctx.market.history(spec.symbol, t, lookback)
    return backtest.run(spec, close, ctx.broker.cost_rate).returns


def max_overlap(ctx, agent_id: str, spec: S.StrategySpec, t: int, lookback: int) -> tuple[float, str | None]:
    """Highest return correlation between `spec` and any other agent's active strategy."""
    mine = _returns(spec, ctx, t, lookback)
    worst, who = 0.0, None
    for aid, _st, other in _active_specs(ctx, agent_id):
        theirs = _returns(other, ctx, t, lookback)
        n = min(len(mine), len(theirs))
        a, b = mine[-n:], theirs[-n:]
        if n < 30 or a.std() < 1e-12 or b.std() < 1e-12:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > worst:
            worst, who = c, aid
    return worst, who


def cap_target(ctx, agent_id: str, symbol: str, target_pct: float, prices) -> float:
    """Limit a target so the whole population never holds more than max_symbol_share of equity in one symbol."""
    if target_pct <= 0:
        return target_pct
    held, total = exposure_by_symbol(ctx, prices)
    mine = ctx.broker.positions(agent_id).get(symbol)
    others = held.get(symbol, 0.0) - (mine["qty"] * prices[symbol] if mine else 0.0)
    room = max(0.0, ctx.cfg.max_symbol_share * total - others)
    eq = ctx.broker.equity(agent_id, prices)
    return min(target_pct, room / eq) if eq > 0 else 0.0
