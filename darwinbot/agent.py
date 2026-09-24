"""A trading agent: proposes hypotheses with an LLM, trades the best one at once, adapts or dies."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from . import backtest, genome as G, manager, pricing, prompts, strategy as S
from .broker import PaperBroker
from .config import Config
from .ledger import InsufficientFunds, Ledger, SpendCapReached, agent_account, usd
from .llm_gateway import LLMGateway
from .market import ASSET_CLASSES, MarketData

MIN_THOUGHT_TOKENS = 2048
MIN_BACKTEST_TRADES = 2        # a rule must at least have traded in its backtest
MAX_BACKTEST_DD = -0.5         # skip rules that halved the money in their backtest
VALIDATED_MIN_SHARPE = 0.5     # ideas that also pass these statistical checks trade at full size
VALIDATED_MAX_PVALUE = 0.1     # (divided by the number of candidates: Bonferroni)


@dataclass
class Context:
    cfg: Config
    ledger: Ledger
    broker: PaperBroker
    gateway: LLMGateway
    market: MarketData
    rng: random.Random
    api_exhausted: bool = False
    cap_reason: str = ""
    alias: dict | None = None   # real ticker -> anonymous name shown to the LLM (blind replay)

    @property
    def blind(self) -> bool:
        return bool(self.alias)

    def cap_hit(self, e: SpendCapReached) -> None:
        self.api_exhausted = True
        self.cap_reason = str(e)


class Agent:
    def __init__(self, row, ctx: Context):
        self.ctx = ctx
        self.id: str = row["id"]
        self.parent_id: str | None = row["parent_id"]
        self.generation: int = row["generation"]
        self.genome: G.Genome = G.from_dict(json.loads(row["genome"]), ctx.cfg)
        self.endowment: int = row["endowment"]
        self.think_countdown: int = row["think_countdown"]
        self.children: int = row["children"]
        self.steps_alive: int = row["steps_alive"]
        self.trigger: str | None = None
        st = json.loads(row["strategy"]) if row["strategy"] else None
        self.active: dict | None = st
        self.strategy: S.StrategySpec | None = S.parse(st["spec"], self.genome.universe) if st else None

    # ----------------------------------------------------------------- state
    def save(self) -> None:
        with self.ctx.ledger.tx() as c:
            c.execute("UPDATE agents SET strategy=?, think_countdown=?, children=?, steps_alive=? WHERE id=?",
                      (json.dumps(self.active) if self.active else None, self.think_countdown,
                       self.children, self.steps_alive, self.id))

    @property
    def account(self) -> str:
        return agent_account(self.id)

    def equity(self, prices) -> float:
        return self.ctx.broker.equity(self.id, prices)

    def api_spent(self) -> float:
        r = self.ctx.ledger.q("SELECT COALESCE(SUM(actual),0) s FROM api_calls WHERE payer=? AND status!='reserved'",
                              (self.account,))
        return usd(r[0]["s"])

    def thought_cost_bound(self) -> float:
        """Worst-case price of one thought for this genome (prompt ~12 KB). Used only to size reservations."""
        return self.ctx.gateway.reservation_for(self.genome.model, "x" * 12_000, self.genome.max_tokens)

    def typical_thought_cost(self) -> float:
        """What a thought really costs this agent: mean of its last 5 billed thoughts, else a price-table estimate."""
        rows = self.ctx.ledger.q("SELECT actual FROM api_calls WHERE payer=? AND purpose='hypothesis' "
                                 "AND status!='reserved' AND actual > 0 ORDER BY id DESC LIMIT 5", (self.account,))
        if rows:
            return usd(sum(r["actual"] for r in rows)) / len(rows)
        return pricing.typical_cost(self.genome.model, 12_000, self.genome.max_tokens)

    # --------------------------------------------------------------- thinking
    def _memory(self) -> list[dict]:
        rows = self.ctx.ledger.q("SELECT step, spec, metrics, adopted, verdict FROM hypotheses WHERE agent_id=? "
                                 "ORDER BY id DESC LIMIT ?", (self.id, self.genome.memory_size))
        out = []
        for r in rows:
            spec = json.loads(r["spec"]) if r["spec"] else {}
            m = json.loads(r["metrics"]) if r["metrics"] else {}
            out.append({"date": self._when(r["step"]), "hypothesis": self._mask(spec.get("hypothesis", "")[:200]),
                        "rule": self._mask(m.pop("rule", None)), "adopted": bool(r["adopted"]),
                        "verdict": r["verdict"],
                        "backtest": {k: m[k] for k in ("sharpe_is", "sharpe_oos", "return_oos", "mc_pvalue", "n_trades")
                                     if k in m},
                        "realized_equity_change": m.get("realized_equity_change")})
        return out

    def _prompt(self, t: int, prices) -> str:
        m = self.ctx.market
        eq = self.equity(prices)
        cost = self.typical_thought_cost()
        g = self.genome
        blind = self.ctx.blind
        universe = ([{"name": self._sym(s), "asset_class": ASSET_CLASSES.get(s, "tradable asset")} for s in g.universe]
                    if blind else list(g.universe))
        market = m.summary(g.universe, t)
        for row in market:
            row["symbol"] = self._sym(row["symbol"])
            if blind:
                row.pop("close")
        positions = []
        for s, p in self.ctx.broker.positions(self.id).items():
            pos = {"symbol": self._sym(s), "qty": round(p["qty"], 6), "avg_price": round(p["avg_price"], 4),
                   "unrealized_pct": round(prices[s] / p["avg_price"] - 1, 4)}
            if blind:
                pos.pop("qty"), pos.pop("avg_price")
                pos["value_usd"] = round(p["qty"] * prices[s], 4)
            positions.append(pos)
        body = {
            "date": self._when(m.dates[t]),
            "you": {"id": self.id, "generation": self.generation, "style": g.style, "doctrine": g.doctrine,
                    "universe": universe, "risk_appetite": g.risk_appetite, "backtest_lookback_bars": g.lookback_bars},
            "wallet": {"equity_usd": round(eq, 4), "cash_usd": round(self.ctx.broker.cash(self.id), 4),
                       "starting_endowment_usd": round(usd(self.endowment), 4),
                       "api_spent_so_far_usd": round(self.api_spent(), 4),
                       "typical_cost_of_one_thought_usd": round(cost, 4),
                       "thoughts_of_runway_left": int(eq // cost) if cost else None},
            "positions": positions,
            "active_strategy": self._mask(self.strategy.describe()) if self.strategy else None,
            "market": market,
            "your_recent_hypotheses": self._memory(),
            "candidates_requested": self.ctx.cfg.candidates_per_thought,
        }
        if self.ctx.cfg.manager_enabled:
            body["portfolio_manager"] = manager.briefing(self.ctx, self, prices, self._sym)
        start = (self.active or {}).get("equity_at_adoption")
        body["survival"] = {
            "why_you_are_called": self.trigger or ("first thought" if not self.active else "scheduled review"),
            "tier": self.survival_tier(prices),
            "death_line_usd": round(self.death_line(), 4),
            "idle_cash_tax_annual": self.ctx.cfg.idle_cash_tax_annual,
            "current_idea_result_since_adoption": round(eq / start - 1, 4) if start else None,
            "current_idea_size_multiplier": (self.active or {}).get("size"),
            "days_without_position": (self.active or {}).get("idle_days"),
        }
        if blind:
            body["note"] = ("Dates and tickers are anonymized and price levels hidden; judge from the statistics. "
                            "Use the asset names exactly as given in 'universe' for the symbol field.")
        return prompts.dumps(body)

    def _sym(self, s: str) -> str:
        return self.ctx.alias.get(s, s) if self.ctx.alias else s

    def _when(self, label: str) -> str:
        if not self.ctx.blind:
            return label
        return f"day {self.ctx.market.dates.index(label) - self.ctx.cfg.warmup_bars + 1}"

    def _mask(self, text):
        if not self.ctx.blind or not text:
            return text
        for real, alias in self.ctx.alias.items():
            text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(real)}(?![A-Za-z0-9_])", alias, text)
        return text

    def death_line(self) -> float:
        """Below this the agent dies: it cannot pay for a thought, or it lost too much of its start money."""
        return max(self.typical_thought_cost(), self.ctx.cfg.death_equity_fraction * usd(self.endowment))

    def _fail(self) -> None:
        self.think_countdown = self.genome.min_review_interval

    def think(self, t: int, prices) -> None:
        if self.think_countdown > 0:
            self.think_countdown -= 1
            return
        if self.ctx.api_exhausted:
            return
        label = self.ctx.market.dates[t]
        g = self.genome
        cfg = self.ctx.cfg
        system = prompts.AGENT_SYSTEM
        model, max_tokens = self._thinking_budget(prices)
        user = self._prompt(t, prices)
        full_prompt = system + user + json.dumps(prompts.HYPOTHESIS_SCHEMA)
        need = self.ctx.gateway.reservation_for(model, full_prompt, max_tokens)
        if self.ctx.broker.cash(self.id) < need:
            self.ctx.broker.raise_cash(self.id, need, prices, label)
        cash = self.ctx.broker.cash(self.id)
        if cash < need:
            # a poor agent still thinks, just with a smaller token budget
            max_tokens = min(max_tokens, pricing.max_affordable_tokens(model, full_prompt, cash))
            if max_tokens < MIN_THOUGHT_TOKENS:
                self.ctx.ledger.event("cannot_afford_thought", self.id, label, need=need, cash=cash)
                self._fail()
                return
        try:
            out = self.ctx.gateway.call_json(payer=self.account, purpose="hypothesis", model=model,
                                             system=system, user=user,
                                             schema=prompts.HYPOTHESIS_SCHEMA, max_tokens=max_tokens,
                                             effort=g.effort)
        except InsufficientFunds:
            self.ctx.ledger.event("cannot_afford_thought", self.id, label, need=need)
            self._fail()
            return
        except SpendCapReached as e:
            self.ctx.cap_hit(e)
            self.ctx.ledger.event("api_cap_reached", self.id, label, detail=str(e))
            return
        raw = (out or {}).get("candidates") or []
        if not isinstance(raw, list) or not raw:
            self._record(label, {}, None, False, "no usable answer (refusal/truncation/invalid JSON)")
            self._fail()
            return
        specs = []
        unalias = {v: k for k, v in (self.ctx.alias or {}).items()}
        for c in raw[: self.ctx.cfg.candidates_per_thought]:
            if isinstance(c, dict) and c.get("symbol") in unalias:
                c = c | {"symbol": unalias[c["symbol"]]}
            try:
                specs.append(S.parse(c, g.universe))
            except S.InvalidStrategy as e:
                self._record(label, c if isinstance(c, dict) else {}, None, False, f"invalid: {e}")
        # Bonferroni: testing k ideas and keeping the best must not make luck easier to pass
        max_p = VALIDATED_MAX_PVALUE / max(1, len(specs))
        best = None
        for spec in specs:
            hist = self.ctx.market.history(spec.symbol, t, g.lookback_bars)
            v = backtest.evaluate(spec, hist, cost_rate=self.ctx.broker.cost_rate, min_sharpe=VALIDATED_MIN_SHARPE,
                                  max_pvalue=max_p, seed=self.ctx.rng.randrange(2**31))
            metrics = v.to_dict() | {"rule": spec.describe()}
            verdict, penalty, not_crowded = v.reason, 0.0, True
            if cfg.manager_enabled:
                corr, who = manager.max_overlap(self.ctx, self.id, spec, t, g.lookback_bars)
                metrics["max_corr_with_others"] = round(corr, 3)
                if corr > cfg.max_strategy_corr:
                    not_crowded = False
                    verdict = f"crowded: return correlation {corr:.2f} with {who}'s active strategy"
                else:
                    penalty = cfg.overlap_penalty * max(0.0, corr)
            # backtests rank ideas instead of vetoing them; only clearly broken rules are skipped
            sane = v.n_trades >= MIN_BACKTEST_TRADES and v.max_drawdown > MAX_BACKTEST_DD
            eligible = not_crowded and sane
            score = 0.5 * v.sharpe_is + v.sharpe_oos + (1.0 if v.passed else 0.0) - penalty
            size = 1.0 if v.passed else min(0.7, max(0.3, 0.3 + 0.25 * max(0.0, (v.sharpe_is + v.sharpe_oos) / 2)))
            if eligible and not v.passed:
                verdict = f"live trial at {size:.0%} size ({v.reason})"
            elif not sane and not_crowded:
                verdict = f"unusable ({v.n_trades} backtest trades, drawdown {v.max_drawdown:.0%})"
            metrics["size"] = round(size, 2)
            hyp_id = self._record(label, spec.to_dict(), metrics, False, verdict)
            if eligible and (best is None or score > best[1]):
                best = (spec, score, hyp_id, size)
        if best is None:
            self._fail()
            return
        spec, _score, hyp_id, size = best
        with self.ctx.ledger.tx() as c:
            c.execute("UPDATE hypotheses SET adopted=1 WHERE id=?", (hyp_id,))
        self._close_active_record(prices)
        eq = self.equity(prices)
        self.strategy = spec
        self.active = {"spec": spec.to_dict(), "hyp_id": hyp_id, "equity_at_adoption": eq,
                       "ref_equity": eq, "size": size, "idle_days": 0}
        self.trigger = None
        self.think_countdown = max(spec.next_review_in_steps, g.min_review_interval)

    # ---------------------------------------------------------------- survival
    def survival_tier(self, prices) -> str:
        start = usd(self.endowment)
        r = self.equity(prices) / start if start else 1.0
        return "normal" if r >= 0.85 else "low_compute" if r >= 0.7 else "critical"

    def _thinking_budget(self, prices) -> tuple[str, int]:
        """Like Automaton's survival tiers: a shrinking wallet thinks with a cheaper model and fewer tokens."""
        g = self.genome
        tier = self.survival_tier(prices)
        if tier == "normal":
            return g.model, g.max_tokens
        cheapest = min(self.ctx.cfg.allowed_models, key=lambda m: pricing.spec(m).output_per_mtok)
        tokens = max(MIN_THOUGHT_TOKENS, g.max_tokens // 2) if tier == "low_compute" else MIN_THOUGHT_TOKENS + 1024
        return cheapest, tokens

    def check_triggers(self, prices) -> str | None:
        """Wake up early when the current idea is losing money or never trades."""
        cfg = self.ctx.cfg
        if not self.active or self.think_countdown <= 0:
            return None
        eq = self.equity(prices)
        ref = self.active.get("ref_equity") or self.active.get("equity_at_adoption") or eq
        reason = None
        if ref and eq / ref - 1 <= -cfg.revise_drawdown:
            reason = f"your current idea lost {1 - eq / ref:.1%} since the last review"
        elif self.active.get("idle_days", 0) >= cfg.stale_days:
            reason = f"your current idea has not entered a position for {self.active['idle_days']} trading days"
        if reason:
            self.active["ref_equity"] = eq
            self.active["idle_days"] = 0
            self.trigger = reason
            self.think_countdown = 0
        return reason

    def _record(self, label, spec, metrics, adopted, verdict) -> int:
        with self.ctx.ledger.tx() as c:
            cur = c.execute("INSERT INTO hypotheses(agent_id, step, spec, metrics, adopted, verdict) VALUES(?,?,?,?,?,?)",
                            (self.id, label, json.dumps(spec), json.dumps(metrics) if metrics else None,
                             int(adopted), verdict))
            return cur.lastrowid

    def _close_active_record(self, prices) -> None:
        if not self.active:
            return
        start = self.active.get("equity_at_adoption") or 0
        change = self.equity(prices) / start - 1 if start else None
        row = self.ctx.ledger.q("SELECT metrics FROM hypotheses WHERE id=?", (self.active["hyp_id"],))
        if row:
            m = json.loads(row[0]["metrics"] or "{}")
            m["realized_equity_change"] = round(change, 4) if change is not None else None
            with self.ctx.ledger.tx() as c:
                c.execute("UPDATE hypotheses SET metrics=? WHERE id=?", (json.dumps(m), self.active["hyp_id"]))

    # ---------------------------------------------------------------- trading
    def act(self, t: int, prices) -> None:
        label = self.ctx.market.dates[t]
        if not self.strategy:
            return
        spec = self.strategy
        close = self.ctx.market.history(spec.symbol, t, 450)
        entry, exit_ = S.signals(spec, close)
        pos = self.ctx.broker.positions(self.id).get(spec.symbol)
        st = S.PositionState(bool(pos), pos["avg_price"] if pos else 0.0, (t - pos["entry_step"]) if pos else 0)
        target, _reason = S.decide(spec, bool(entry[-1]), bool(exit_[-1]), prices[spec.symbol], st)
        target = min(target, self.genome.risk_appetite, self.ctx.cfg.max_position_pct)
        if self.ctx.cfg.manager_enabled:
            target = manager.cap_target(self.ctx, self.id, spec.symbol, target, prices)
        target *= (self.active or {}).get("size", 1.0)
        eq = self.equity(prices)
        if eq > 0 and target > 0:
            # keep enough cash for a couple of future thoughts
            target = min(target, max(0.0, 1 - 2 * self.typical_thought_cost() / eq))
        self.ctx.broker.set_target(self.id, spec.symbol, target, prices, t, label)
        if self.active is not None:
            held = bool(self.ctx.broker.positions(self.id))
            self.active["idle_days"] = 0 if held else self.active.get("idle_days", 0) + 1

    # ----------------------------------------------------------- reproduction
    def design_child(self, t: int, prices, child_budget: float) -> G.Genome | None:
        g = self.genome
        cfg = self.ctx.cfg
        genome = g.to_dict() | {"universe": [self._sym(s) for s in g.universe]}
        universe = [self._sym(s) for s in cfg.universe]
        user = prompts.dumps({
            "your_genome": genome,
            "your_record": {"equity_usd": round(self.equity(prices), 4), "endowment_usd": round(usd(self.endowment), 4),
                            "api_spent_usd": round(self.api_spent(), 4), "days_alive": self.steps_alive,
                            "children_so_far": self.children, "recent_hypotheses": self._memory()},
            "child_budget_usd": round(child_budget, 4),
            "allowed_models": list(cfg.allowed_models),
            "universe": universe,
            "field_limits": prompts.genome_field_guide(cfg.allowed_models, universe, G.BOUNDS),
        })
        try:
            out = self.ctx.gateway.call_json(payer=self.account, purpose="design_child", model=g.model,
                                             system=prompts.CHILD_SYSTEM, user=user, schema=prompts.CHILD_SCHEMA,
                                             max_tokens=min(g.max_tokens, 6000), effort=g.effort)
        except SpendCapReached as e:
            self.ctx.cap_hit(e)
            return None
        except InsufficientFunds:
            return None
        if not out or not isinstance(out.get("child"), dict):
            return None
        unalias = {v: k for k, v in (self.ctx.alias or {}).items()}
        proposal = out["child"]
        if isinstance(proposal.get("universe"), list):
            proposal = proposal | {"universe": [unalias.get(s, s) for s in proposal["universe"]]}
        child = G.from_dict(proposal, cfg, fallback=g)
        return G.mutate(child, cfg, self.ctx.rng, rate=0.1)
