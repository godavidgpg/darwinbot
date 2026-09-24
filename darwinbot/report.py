"""Human-readable views of the population, spend and benchmark."""
from __future__ import annotations

import json

from .config import Config
from .ledger import API_RESERVED, API_SPENT, FEES, TREASURY, Ledger, agent_account, usd


def _latest_equity(ledger: Ledger) -> dict[str, float]:
    rows = ledger.q("SELECT s.agent_id, s.equity FROM snapshots s JOIN "
                    "(SELECT agent_id, MAX(step) m FROM snapshots GROUP BY agent_id) x "
                    "ON s.agent_id=x.agent_id AND s.step=x.m")
    return {r["agent_id"]: r["equity"] for r in rows}


def spend(ledger: Ledger, cfg: Config) -> str:
    hard, daily = ledger.effective_caps(cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
    calls = ledger.q("SELECT status, COUNT(*) n, COALESCE(SUM(actual),0) s FROM api_calls GROUP BY status")
    by_model = ledger.q("SELECT model, COUNT(*) n, COALESCE(SUM(actual),0) s, COALESCE(SUM(input_tokens),0) i, "
                        "COALESCE(SUM(output_tokens),0) o FROM api_calls GROUP BY model")
    lines = [
        f"budget (frozen at init)   ${usd(ledger.meta('total_budget')):,.4f}",
        f"API hard cap (effective)  ${usd(hard):,.4f}   daily cap ${usd(daily):,.4f}",
        f"API spent                 ${ledger.balance_usd(API_SPENT):,.4f}   in flight ${ledger.balance_usd(API_RESERVED):,.4f}",
        f"API headroom              ${usd(hard - ledger.api_committed()):,.4f}",
        f"treasury                  ${ledger.balance_usd(TREASURY):,.4f}   trading fees ${ledger.balance_usd(FEES):,.4f}",
        "calls by status: " + ", ".join(f"{r['status']}={r['n']} (${usd(r['s']):.4f})" for r in calls),
    ]
    for r in by_model:
        lines.append(f"  {r['model']:<18} {r['n']:4d} calls  ${usd(r['s']):.4f}  in {r['i']:,} / out {r['o']:,} tok")
    return "\n".join(lines)


def population(ledger: Ledger) -> str:
    eq = _latest_equity(ledger)
    rows = ledger.q("SELECT * FROM agents ORDER BY status DESC, id")
    out = [f"{'id':<5} {'gen':>3} {'parent':<6} {'status':<6} {'model':<17} {'style':<15} "
           f"{'endow':>9} {'equity':>9} {'cash':>9} {'API$':>8} {'kids':>4}  strategy / fate"]
    for r in rows:
        g = json.loads(r["genome"])
        api = ledger.q("SELECT COALESCE(SUM(actual),0) s FROM api_calls WHERE payer=?", (agent_account(r["id"]),))[0]["s"]
        st = json.loads(r["strategy"]) if r["strategy"] else None
        fate = (st["spec"]["hypothesis"][:60] if st else "-") if r["status"] == "alive" else (r["death_reason"] or "")
        e = eq.get(r["id"], 0.0) if r["status"] == "alive" else 0.0
        out.append(f"{r['id']:<5} {r['generation']:>3} {r['parent_id'] or '-':<6} {r['status']:<6} {g['model']:<17} "
                   f"{g['style']:<15} {usd(r['endowment']):>9.4f} {e:>9.4f} "
                   f"{ledger.balance_usd(agent_account(r['id'])):>9.4f} {usd(api):>8.4f} {r['children']:>4}  {fate}")
    return "\n".join(out)


def _max_dd(values: list[float]) -> float:
    peak, dd = float("-inf"), 0.0
    for v in values:
        peak = max(peak, v)
        dd = min(dd, v / peak - 1 if peak > 0 else 0.0)
    return dd


def benchmark_data(conn_q, budget_usd: float, api_spent_usd: float) -> dict | None:
    """System total (agents + treasury, after API costs) vs passive holdings over the same bars."""
    totals: dict[str, float] = {}
    for r in conn_q("SELECT step, SUM(equity) e FROM snapshots GROUP BY step ORDER BY step"):
        totals[r["step"]] = r["e"]
    if len(totals) < 2:
        return None
    steps = list(totals)
    first, last = steps[0], steps[-1]
    p0 = {r["symbol"]: r["close"] for r in conn_q("SELECT symbol, close FROM prices WHERE step=?", (first,))}
    p1 = {r["symbol"]: r["close"] for r in conn_q("SELECT symbol, close FROM prices WHERE step=?", (last,))}
    syms = [s for s in p0 if s in p1]
    out = {"from": first, "to": last, "bars": len(steps),
           "system_return": totals[last] / budget_usd - 1, "system_max_dd": _max_dd(list(totals.values())),
           "api_cost_pct": api_spent_usd / budget_usd, "benchmarks": {}}
    if syms:
        out["benchmarks"]["equal-weight universe"] = sum(p1[s] / p0[s] - 1 for s in syms) / len(syms)
    hold = next((s for s in ("SPY", "BTC-USD") if s in syms), None)
    out["hold"] = hold
    if hold:
        series = [r["close"] for r in conn_q("SELECT close FROM prices WHERE symbol=? ORDER BY step", (hold,))]
        out["benchmarks"][f"{hold} buy & hold"] = p1[hold] / p0[hold] - 1
        out["hold_max_dd"] = _max_dd(series)
    out["benchmarks"]["cash"] = 0.0
    return out


def benchmark(ledger: Ledger) -> str:
    b = benchmark_data(ledger.q, usd(ledger.meta("total_budget")), ledger.balance_usd(API_SPENT))
    if not b:
        return "not enough history yet"
    lines = [f"period {b['from']} .. {b['to']} ({b['bars']} bars)",
             f"  darwinbot (after API costs)   {b['system_return']:+.2%}   max drawdown {b['system_max_dd']:.2%}"
             f"   API cost = {b['api_cost_pct']:.2%} of budget"]
    for name, r in b["benchmarks"].items():
        extra = f"   max drawdown {b['hold_max_dd']:.2%}" if name == f"{b['hold']} buy & hold" else ""
        lines.append(f"  {name:<29} {r:+.2%}{extra}")
    lines.append("Beating these over a long, out-of-sample period is the bar; one lucky year proves nothing.")
    return "\n".join(lines)
