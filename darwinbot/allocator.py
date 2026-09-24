"""Allocator agent: decides how many founders the budget can support.

The feasible range is computed deterministically from prices and the
budget; the LLM (if enabled) only picks a point inside that range and
designs diverse founder genomes. Its answer can never widen the range.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import genome as G, pricing, prompts
from .config import STYLES, Config
from .ledger import TREASURY, InsufficientFunds, Ledger, SpendCapReached
from .llm_gateway import LLMGateway

PLANNING_PROMPT_BYTES = 12_000
PLANNING_MAX_TOKENS = 8000


@dataclass
class Plan:
    deployable_usd: float
    typical_thought_usd: float
    worst_thought_usd: float
    min_viable_usd: float
    n_max: int
    n_heuristic: int
    n: int
    endowment_usd: float
    founders: list[G.Genome]
    rationale: str

    def table(self) -> str:
        return "\n".join([
            f"  deployable budget         ${self.deployable_usd:,.4f}",
            f"  typical cost / thought    ${self.typical_thought_usd:,.4f}",
            f"  worst-case cost / thought ${self.worst_thought_usd:,.4f}",
            f"  min viable endowment      ${self.min_viable_usd:,.4f}",
            f"  feasible founders         1..{self.n_max} (heuristic {self.n_heuristic})",
            f"  chosen N                  {self.n}  (endowment ${self.endowment_usd:,.4f} each)",
            f"  rationale                 {self.rationale}",
        ])


def feasible(cfg: Config, pot_usd: float) -> tuple[float, float, float, float, int, int]:
    model = cfg.default_model
    typical = pricing.typical_cost(model, PLANNING_PROMPT_BYTES, PLANNING_MAX_TOKENS)
    worst = pricing.worst_case_cost(model, "x" * PLANNING_PROMPT_BYTES, PLANNING_MAX_TOKENS)
    min_viable = max(cfg.min_agent_endowment_usd,
                     cfg.runway_thinks * typical + cfg.min_trading_capital_usd,
                     3 * worst)
    deployable = pot_usd * (1 - cfg.treasury_reserve_pct)
    n_max = min(int(deployable // min_viable), cfg.max_initial_agents, cfg.max_population)
    # each founder gets ~2x the bare minimum so one bad streak isn't instantly fatal
    n_heur = max(1, min(n_max, int(deployable // (2 * min_viable)))) if n_max >= 1 else 0
    return deployable, typical, worst, min_viable, n_max, n_heur


def plan(cfg: Config, ledger: Ledger, gateway: LLMGateway | None, rng: random.Random) -> Plan:
    pot = ledger.balance_usd(TREASURY)
    deployable, typical, worst, min_viable, n_max, n_heur = feasible(cfg, pot)
    if n_max < 1:
        raise ValueError(
            f"budget too small: ${deployable:.2f} deployable but one viable agent needs ${min_viable:.2f} "
            f"(model {cfg.default_model}). Raise total_budget_usd, pick a cheaper default_model, "
            f"or lower runway_thinks / min_agent_endowment_usd.")
    n, rationale, founders = n_heur, "heuristic: ~2x minimum viable endowment per founder", []

    if gateway is not None and cfg.use_llm_allocator:
        user = prompts.dumps({
            "budget_usd": round(pot, 4), "deployable_usd": round(deployable, 4),
            "typical_cost_per_thought_usd": round(typical, 5), "worst_case_cost_per_thought_usd": round(worst, 5),
            "min_viable_endowment_usd": round(min_viable, 4), "feasible_n": [1, n_max],
            "heuristic_n": n_heur, "max_population": cfg.max_population,
            "allowed_models": list(cfg.allowed_models), "universe": list(cfg.universe),
            "field_limits": prompts.genome_field_guide(cfg.allowed_models, cfg.universe, G.BOUNDS),
        })
        try:
            out = gateway.call_json(payer=TREASURY, purpose="allocate", model=cfg.default_model,
                                    system=prompts.ALLOCATOR_SYSTEM, user=user, schema=prompts.ALLOCATOR_SCHEMA,
                                    max_tokens=PLANNING_MAX_TOKENS, effort="medium")
        except (SpendCapReached, InsufficientFunds) as e:
            out = None
            rationale = f"heuristic (allocator call not affordable: {e})"
        if out:
            try:
                n = max(1, min(int(out.get("n_agents", n_heur)), n_max))
            except (TypeError, ValueError):
                n = n_heur
            rationale = str(out.get("rationale", ""))[:500] or rationale
            founders = [G.from_dict(f, cfg) for f in (out.get("founders") or []) if isinstance(f, dict)][:n]

    styles = list(STYLES)
    rng.shuffle(styles)
    while len(founders) < n:
        founders.append(G.random_genome(cfg, rng, styles[len(founders) % len(styles)]))

    pot_after = ledger.balance_usd(TREASURY)
    endowment = math.floor(pot_after * (1 - cfg.treasury_reserve_pct) / n * 1e6) / 1e6
    return Plan(deployable, typical, worst, min_viable, n_max, n_heur, n, endowment, founders, rationale)
