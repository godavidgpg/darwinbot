"""Rolling-window backtests: "if I had started with the budget at a random time, how often would I lose?"

Each window is an independent run (own ledger database, own founders) over
`length` bars, ending `stride` bars earlier than the previous one. Windows
that were already completed are reused, and a paused window (quota/cap) resumes.
"""
from __future__ import annotations

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import market as M, orchestrator, report
from .config import Config
from .ledger import API_SPENT, Ledger, usd


def pin_data(cfg: Config) -> Config:
    """Windows change replay_steps; keep the synthetic series identical across them."""
    if cfg.data_source == "synthetic" and not cfg.synthetic_bars:
        return replace(cfg, synthetic_bars=cfg.warmup_bars + cfg.replay_steps + 1)
    return cfg


def plan_windows(cfg: Config, n: int, length: int, stride: int) -> list[tuple[str, str]]:
    data = M.load(cfg)
    last = len(data.dates) - 1
    out = []
    for i in range(n):
        end = last - i * stride
        start = end - length
        if start < cfg.warmup_bars:
            break
        out.append((data.dates[start + 1], data.dates[end]))
    return out


def _window_cfg(cfg: Config, tag: str, i: int, end_date: str, length: int) -> Config:
    return replace(cfg, replay_steps=length, replay_end_date=end_date, seed=cfg.seed + i, log_every=10_000,
                   db_path=str(Path(cfg.db_path).with_name(f"win_{tag}_{i:02d}.db")))


def _result(cfg: Config, start: str, end: str) -> dict:
    led = Ledger(cfg.db_path)
    try:
        b = report.benchmark_data(led.q, usd(led.meta("total_budget")), led.balance_usd(API_SPENT))
        done = led.progress("last_date") == end
        deaths = led.q("SELECT COUNT(*) n FROM agents WHERE status='dead'")[0]["n"]
        births = led.q("SELECT COUNT(*) n FROM agents WHERE parent_id IS NOT NULL")[0]["n"]
        adopted = led.q("SELECT COALESCE(SUM(adopted),0) a, COUNT(*) n FROM hypotheses")[0]
        budget = usd(led.meta("total_budget"))
    finally:
        led.close()
    if not b:
        return {"start": start, "end": end, "complete": False}
    return {"start": start, "end": end, "complete": done, "budget": budget,
            "return": b["system_return"], "pnl_usd": b["system_return"] * budget, "max_dd": b["system_max_dd"],
            "hold": b["hold"], "spy": b["benchmarks"].get(f"{b['hold']} buy & hold"), "api_cost": b["api_cost_pct"] * budget,
            "deaths": deaths, "births": births, "adopted": adopted["a"], "hypotheses": adopted["n"]}


def run_windows(cfg: Config, tag: str, n: int, length: int, stride: int, fake: bool, parallel: int = 2) -> list[dict]:
    cfg = pin_data(cfg)
    windows = plan_windows(cfg, n, length, stride)

    def one(item):
        i, (start, end) = item
        wcfg = _window_cfg(cfg, tag, i, end, length)
        orchestrator.run(wcfg, fake=fake)
        return _result(wcfg, start, end)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        results = list(pool.map(one, enumerate(windows)))
    out = Path(cfg.db_path).with_name(f"windows_{tag}.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def summarize(results: list[dict], label: str) -> str:
    done = [r for r in results if r.get("complete")]
    lines = [f"== {label}: {len(done)}/{len(results)} windows complete =="]
    hold = next((r["hold"] for r in results if r.get("hold")), "hold")
    lines.append(f"{'window':<25} {'return':>8} {'P&L $':>8} {'maxDD':>7} {hold[:8]:>8} {'API $':>6} "
                 f"{'adopted':>8} {'died':>4} {'born':>4}")
    for r in results:
        if "return" not in r:
            lines.append(f"{r['start']}..{r['end']}  (no data yet)")
            continue
        flag = "" if r["complete"] else "  (paused, partial)"
        lines.append(f"{r['start']}..{r['end']} {r['return']:>+8.2%} {r['pnl_usd']:>+8.2f} {r['max_dd']:>7.2%} "
                     f"{r['spy'] if r['spy'] is None else format(r['spy'], '+.2%'):>8} {r['api_cost']:>6.2f} "
                     f"{r['adopted']:>3}/{r['hypotheses']:<4} {r['deaths']:>4} {r['births']:>4}{flag}")
    if done:
        rets = [r["return"] for r in done]
        losses = [r for r in done if r["return"] < 0]
        lines += [
            f"losing windows          {len(losses)}/{len(done)} ({len(losses) / len(done):.0%})",
            f"average / median return {statistics.mean(rets):+.2%} / {statistics.median(rets):+.2%}",
            f"best / worst window     {max(rets):+.2%} / {min(rets):+.2%}  "
            f"(worst P&L ${min(r['pnl_usd'] for r in done):+.2f} on ${done[0]['budget']:.0f})",
            f"average loss when losing {statistics.mean(r['pnl_usd'] for r in losses):+.2f} USD" if losses
            else "average loss when losing  n/a (no losing window)",
            f"worst intra-window drawdown {min(r['max_dd'] for r in done):.2%}",
            f"beat {hold} hold in {sum(1 for r in done if r['spy'] is not None and r['return'] > r['spy'])}"
            f"/{len(done)} windows",
        ]
    return "\n".join(lines)
