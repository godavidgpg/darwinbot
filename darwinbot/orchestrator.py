"""Main survival loop: think -> trade -> die -> reproduce -> immigrate -> audit, once per bar."""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from . import allocator, evolution, manager, market as M, safety, seeds
from .agent import Context
from .broker import PaperBroker
from .config import Config
from .ledger import API_SPENT, TREASURY, Ledger, usd
from .llm_gateway import LLMGateway


def open_ledger(cfg: Config) -> Ledger:
    ledger = Ledger(cfg.db_path)
    if not ledger.initialized:
        ledger.initialize(cfg.total_budget_usd, cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
    return ledger


def _log(msg: str) -> None:
    print(msg, flush=True)


def _step_range(cfg: Config, ledger: Ledger, data: M.MarketData, max_steps: int | None) -> range:
    last = ledger.progress("last_t")
    last_date = ledger.progress("last_date")
    if cfg.mode == "replay":
        # replay the most recent replay_steps bars (the period least likely to be in the model's training data)
        end = len(data.dates) - 1
        if cfg.replay_end_date:
            end = max(i for i, d in enumerate(data.dates) if d <= cfg.replay_end_date)
        first = max(cfg.warmup_bars, end - cfg.replay_steps)
        start = first if last is None else last + 1
    else:
        if last_date is None:
            start = len(data.dates) - 1
        else:
            later = [i for i, d in enumerate(data.dates) if d > last_date]
            start = later[0] if later else len(data.dates)
        end = len(data.dates) - 1
    if max_steps is not None:
        end = min(end, start + max_steps - 1)
    return range(start, end + 1)


def run(cfg: Config, fake: bool = False, max_steps: int | None = None) -> None:
    safety.check_kill_switch()
    ledger = open_ledger(cfg)
    recovered = ledger.recover_stale_reservations()
    if recovered:
        _log(f"! charged {recovered} in-flight API call(s) left over from a crash in full")
    hard_cap, _ = ledger.effective_caps(cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
    ledger.assert_ok(hard_cap)

    data = M.load(cfg)
    rng = random.Random(cfg.seed + (ledger.progress("last_t") or 0))
    gateway = LLMGateway(cfg, ledger, fake=fake, fake_seed=cfg.seed)
    ctx = Context(cfg, ledger, PaperBroker(ledger, cfg), gateway, data, rng)
    if cfg.mode == "replay" and cfg.blind_replay:
        ctx.alias = {s: f"ASSET_{chr(65 + i)}" for i, s in enumerate(cfg.universe)}
    steps = _step_range(cfg, ledger, data, max_steps)
    if len(steps) == 0:
        _log("nothing to do: no new bars since the last run")
        ledger.close()
        return

    if not ledger.q("SELECT 1 FROM agents LIMIT 1"):
        gateway.sim_day = data.dates[steps[0]]
        p = allocator.plan(cfg, ledger, gateway, rng)
        _log("allocation plan:\n" + p.table())
        chosen = []
        for i, g in enumerate(p.founders):
            g = replace(g, risk_appetite=seeds.RISK_LEVELS[i % len(seeds.RISK_LEVELS)])  # even risk profiles
            if cfg.manager_enabled:
                g = manager.assign_niche(ctx, g, [c.style for c in chosen])
            chosen.append(g)
        for g in chosen:
            evolution.spawn(ctx, g, None, 0, p.endowment_usd, TREASURY, steps[0], "founder")
        ledger.event("allocation", None, data.dates[steps[0]], n=p.n, endowment=p.endowment_usd,
                     rationale=p.rationale)

    _log(f"market: {', '.join(cfg.universe)} | prices: {cfg.data_source} daily closes | "
         f"execution: paper (simulated fills, no exchange connected)")
    _log(f"running {len(steps)} bar(s):{data.dates[steps[0]]} .. {data.dates[steps[-1]]} "
         f"({'FAKE LLM, no real spend' if fake else 'REAL LLM API'}; API hard cap ${usd(hard_cap):.2f})")
    try:
        for i, t in enumerate(steps):
            safety.check_kill_switch()
            gateway.sim_day = data.dates[t]
            _step(ctx, t, full_audit=(i % cfg.log_every == 0 or t == steps[-1]))
            if i % cfg.log_every == 0 or t == steps[-1]:
                _log(_status_line(ctx, t))
            if ctx.api_exhausted and cfg.mode == "replay":
                # trading on without thinking would distort the simulation; pause instead
                _log(_status_line(ctx, t))
                _log(f"PAUSED at {data.dates[t]}: {ctx.cap_reason}. Progress is saved; "
                     f"run the same command again {'tomorrow (UTC)' if 'daily' in ctx.cap_reason else 'after a topup'} "
                     f"to continue.")
                break
            if not evolution.alive(ctx) and ledger.balance_usd(TREASURY) < cfg.min_agent_endowment_usd:
                _log("EXTINCTION: no agents left and the treasury cannot fund another one")
                ledger.event("extinction", None, data.dates[t])
                break
    except KeyboardInterrupt:
        _log("interrupted; progress saved")
    except safety.Halt as e:
        _log(f"HALT: {e}")
        ledger.event("halt", None, None, reason=str(e))
    finally:
        ledger.assert_ok(hard_cap)
        ledger.close()


def _step(ctx: Context, t: int, full_audit: bool) -> None:
    cfg, ledger = ctx.cfg, ctx.ledger
    prices = ctx.market.prices_at(t)
    agents = evolution.alive(ctx)
    ctx.rng.shuffle(agents)

    for a in agents:
        why = a.check_triggers(prices)
        if why:
            ledger.event("wake_up", a.id, ctx.market.dates[t], reason=why)
    thinkers = [a for a in agents if a.think_countdown <= 0 and not ctx.api_exhausted]
    for a in agents:
        if a not in thinkers:
            a.think(t, prices)  # only decrements the countdown
    if thinkers:
        with ThreadPoolExecutor(max_workers=max(1, cfg.max_parallel_llm)) as pool:
            for f in [pool.submit(a.think, t, prices) for a in thinkers]:
                f.result()  # re-raise Halt / unexpected errors
    for a in agents:
        a.act(t, prices)
        a.steps_alive += 1
        a.save()
    if cfg.idle_cash_tax_annual > 0:
        _tax_idle_cash(ctx, agents, t)

    agents = evolution.deaths(ctx, agents, t, prices)
    agents, born = evolution.select(ctx, agents, t, prices)
    agents += born
    agents += evolution.immigrate(ctx, agents, t)

    label = ctx.market.dates[t]
    with ledger.tx() as c:
        for a in agents:
            c.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?,?,?)",
                      (label, a.id, a.equity(prices), ctx.broker.cash(a.id)))
        c.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?,?,?)",
                  (label, TREASURY, ledger.balance_usd(TREASURY), ledger.balance_usd(TREASURY)))
        for s, px in prices.items():
            c.execute("INSERT OR REPLACE INTO prices VALUES(?,?,?)", (label, s, px))
    hard_cap, _ = ledger.effective_caps(cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
    ledger.assert_ok(hard_cap, full=full_audit)
    ledger.set_progress("last_t", t)
    ledger.set_progress("last_date", label)


def _tax_idle_cash(ctx: Context, agents, t: int) -> None:
    """Uninvested cash above a small thinking reserve pays a daily tax to the treasury."""
    daily = ctx.cfg.idle_cash_tax_annual / 252
    label = ctx.market.dates[t]
    with ctx.ledger.tx():
        for a in agents:
            idle = ctx.broker.cash(a.id) - 2 * a.typical_thought_cost()
            if idle > 0:
                ctx.ledger._transfer(a.account, TREASURY, int(idle * daily * 1e6), "idle_tax", "", label)


def _status_line(ctx: Context, t: int) -> str:
    prices = ctx.market.prices_at(t)
    agents = evolution.alive(ctx)
    eq = sum(a.equity(prices) for a in agents)
    dead = ctx.ledger.q("SELECT COUNT(*) n FROM agents WHERE status='dead'")[0]["n"]
    return (f"[{ctx.market.dates[t]}] alive {len(agents):2d} dead {dead:2d} | agents equity ${eq:,.4f} "
            f"treasury ${ctx.ledger.balance_usd(TREASURY):,.4f} | API spent ${ctx.ledger.balance_usd(API_SPENT):,.4f}"
            f"{' (CAP REACHED: no more thinking)' if ctx.api_exhausted else ''}")
