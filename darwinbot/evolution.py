"""Birth, death, selection and immigration. Money is only ever moved, never created."""
from __future__ import annotations

import json
from . import genome as G, manager
from .agent import Agent, Context
from .ledger import TREASURY, agent_account, to_micros

MAX_CHILDREN = 4   # per parent: two profit splits of two children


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
    """Every `selection_every` bars (money only moves, never appears): cull the worst loser when the
    population is full, then every agent up `profit_split_at` on its start money splits the excess
    between two children, each trading a slightly enhanced version of the parent's idea."""
    cfg = ctx.cfg
    if not cfg.selection_every or t % cfg.selection_every:
        return agents, []
    label = ctx.market.dates[t]
    ranked = sorted(agents, key=lambda a: fitness(a, prices))
    if ranked and len(agents) > cfg.max_population - 2 and fitness(ranked[0], prices) < 1.0:
        worst = ranked[0]
        kill(ctx, worst, t, prices, f"culled: worst performer ({fitness(worst, prices) - 1:+.1%} since birth)")
        agents = [a for a in agents if a.id != worst.id]
    born: list[Agent] = []
    for a in sorted(agents, key=lambda x: -fitness(x, prices)):
        if len(agents) + len(born) + 2 > cfg.max_population:
            break
        start = a.endowment / 1e6
        if (not a.active or a.generation >= cfg.max_depth or a.children + 2 > MAX_CHILDREN
                or a.equity(prices) - start < max(cfg.profit_split_at * start, 2 * cfg.min_agent_endowment_usd)):
            continue
        excess = a.equity(prices) - start
        if not ctx.broker.raise_cash(a.id, excess, prices, label):
            continue
        for v, risk_step, how in zip(a.enhance(t), (0.1, -0.1), ("more aggressive", "defensive")):
            g = G.from_dict(a.genome.to_dict() | {"risk_appetite": a.genome.risk_appetite + risk_step}, cfg, a.genome)
            child = spawn(ctx, g, a.id, a.generation + 1, excess / 2, a.account, t,
                          f"half of parent's profit, {how} version of its idea")
            if not child.pick(child._parse([v], label), t, prices, label, crowding=False):
                child.think_countdown = 0          # unusable variant: the child finds its own idea tomorrow
            child.save()
            born.append(child)
        a.children += 2
        a.save()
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
