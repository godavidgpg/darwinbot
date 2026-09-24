"""Birth, death, selection and immigration. Money is only ever moved, never created."""
from __future__ import annotations

import json

from . import genome as G, manager
from .agent import Agent, Context
from .ledger import TREASURY, agent_account, to_micros

MAX_CHILDREN = 3   # per parent, as in Automaton


def spawn(ctx: Context, g: G.Genome, parent_id: str | None, generation: int, amount_usd: float,
          source: str, t: int, why: str) -> Agent:
    label = ctx.market.dates[t]
    n = ctx.ledger.q("SELECT COUNT(*) n FROM agents")[0]["n"]
    aid = f"a{n + 1:03d}"
    amt = to_micros(amount_usd)
    with ctx.ledger.tx() as c:
        c.execute("INSERT INTO agents(id,parent_id,generation,genome,status,born_step,endowment,basis,"
                  "think_countdown) VALUES(?,?,?,?, 'alive', ?,?,?,0)",
                  (aid, parent_id, generation, json.dumps(g.to_dict()), label, amt, amt))
        ctx.ledger._transfer(source, agent_account(aid), amt, "endowment", why, label)
    ctx.ledger.event("birth", aid, label, parent=parent_id, generation=generation, endowment=amount_usd,
                     why=why, model=g.model, style=g.style)
    return load(ctx, aid)


def load(ctx: Context, aid: str) -> Agent:
    return Agent(ctx.ledger.q("SELECT * FROM agents WHERE id=?", (aid,))[0], ctx)


def alive(ctx: Context) -> list[Agent]:
    return [Agent(r, ctx) for r in ctx.ledger.q("SELECT * FROM agents WHERE status='alive' ORDER BY id")]


def kill(ctx: Context, a: Agent, t: int, prices, reason: str) -> None:
    label = ctx.market.dates[t]
    ctx.broker.liquidate(a.id, prices, label)
    with ctx.ledger.tx() as c:
        left = ctx.ledger.balance(a.account)
        ctx.ledger._transfer(a.account, TREASURY, left, "death_estate", reason, label)
        c.execute("UPDATE agents SET status='dead', died_step=?, death_reason=? WHERE id=?", (label, reason, a.id))
    ctx.ledger.event("death", a.id, label, reason=reason, estate=left / 1e6, api_spent=a.api_spent())


def deaths(ctx: Context, agents: list[Agent], t: int, prices) -> list[Agent]:
    survivors = []
    for a in agents:
        eq = a.equity(prices)
        floor = a.death_line()
        if eq < floor:
            kill(ctx, a, t, prices, f"equity ${eq:.4f} below survival floor ${floor:.4f}")
        else:
            survivors.append(a)
    return survivors


def fitness(a: Agent, prices) -> float:
    return a.equity(prices) / (a.endowment / 1e6) if a.endowment else 0.0


def select(ctx: Context, agents: list[Agent], t: int, prices) -> tuple[list[Agent], list[Agent]]:
    """Relative selection every `selection_every` bars (money only moves, never appears):
    cull the worst loser when the niche is full or the treasury is empty, then let the best
    winner design a child funded by the treasury (estates of the dead + idle-cash taxes)."""
    cfg = ctx.cfg
    if not cfg.selection_every or t % cfg.selection_every or len(agents) < 2:
        return agents, []
    ranked = sorted(agents, key=lambda a: fitness(a, prices))
    worst, best = ranked[0], ranked[-1]
    treasury = ctx.ledger.balance_usd(TREASURY)
    if fitness(worst, prices) < 1.0 and (len(agents) >= cfg.max_population
                                         or treasury < cfg.min_agent_endowment_usd):
        kill(ctx, worst, t, prices, f"culled: worst performer ({fitness(worst, prices) - 1:+.1%} since birth)")
        agents = [a for a in agents if a.id != worst.id]
        treasury = ctx.ledger.balance_usd(TREASURY)
    born: list[Agent] = []
    if (fitness(best, prices) > 1.0 and best.generation < cfg.max_depth and best.children < MAX_CHILDREN
            and len(agents) < cfg.max_population and treasury >= cfg.min_agent_endowment_usd
            and best.id in {a.id for a in agents}):
        amount = min(treasury, max(cfg.min_agent_endowment_usd, best.endowment / 1e6))
        child = best.design_child(t, prices, amount)
        how = "treasury-funded child of the best performer"
        if child is None:
            child, how = G.mutate(best.genome, cfg, ctx.rng, rate=0.3), how + " (mutated copy)"
        if cfg.manager_enabled:
            child = manager.assign_niche(ctx, child)
        amount = min(amount, ctx.ledger.balance_usd(TREASURY))
        if amount >= cfg.min_agent_endowment_usd:
            born.append(spawn(ctx, child, best.id, best.generation + 1, amount, TREASURY, t, how))
            best.children += 1
            best.save()
    return agents, born


def fitness_ranked(ctx: Context) -> list[G.Genome]:
    rows = ctx.ledger.q("SELECT genome FROM agents ORDER BY (steps_alive + 60*children) DESC LIMIT 6")
    return [G.from_dict(json.loads(r["genome"]), ctx.cfg) for r in rows]


def immigrate(ctx: Context, agents: list[Agent], t: int) -> list[Agent]:
    """Refill a collapsing population from the treasury (estates of the dead + reserve)."""
    cfg = ctx.cfg
    born = []
    if ctx.api_exhausted:
        return born
    while len(agents) + len(born) < cfg.min_population:
        pot = ctx.ledger.balance_usd(TREASURY)
        amount = min(pot, max(cfg.min_agent_endowment_usd, pot / cfg.min_population))
        if amount < cfg.min_agent_endowment_usd:
            break
        elite = fitness_ranked(ctx)
        if len(elite) >= 2:
            g = G.mutate(G.crossover(elite[0], ctx.rng.choice(elite[1:]), cfg, ctx.rng), cfg, ctx.rng, rate=0.3)
        else:
            g = G.random_genome(cfg, ctx.rng)
        if cfg.manager_enabled:
            g = manager.assign_niche(ctx, g, [b.genome.style for b in born])
        born.append(spawn(ctx, g, None, 0, amount, TREASURY, t, "immigrant (crossover of elites)"))
    return born
