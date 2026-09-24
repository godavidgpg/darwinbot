"""Configuration loading and validation.

Money-related limits are validated here, and the ledger later clamps them
again against the values frozen into the database when it was created.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from . import pricing

STYLES = ("momentum", "mean_reversion", "breakout", "volatility", "trend_following", "contrarian")
EFFORTS = ("low", "medium", "high")


@dataclass(frozen=True)
class Config:
    # --- money ---------------------------------------------------------------
    total_budget_usd: float = 100.0         # the whole pot, split across agents
    api_hard_cap_usd: float = 10.0          # absolute ceiling on real LLM API spend
    api_daily_cap_usd: float = 2.0          # ceiling per UTC day
    min_agent_endowment_usd: float = 10.0
    treasury_reserve_pct: float = 0.10      # kept back for immigrants after extinctions
    # --- models --------------------------------------------------------------
    allowed_models: tuple[str, ...] = ("claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5")
    default_model: str = "claude-sonnet-5"
    max_tokens_cap: int = 12000
    candidates_per_thought: int = 4         # hypotheses requested per call, all backtested locally
    llm_timeout_s: float = 180.0
    max_calls_per_minute: int = 20
    max_parallel_llm: int = 4
    use_llm_allocator: bool = True
    # --- population ----------------------------------------------------------
    max_population: int = 8
    max_initial_agents: int = 6
    max_depth: int = 5
    min_population: int = 3
    runway_thinks: int = 12                 # thoughts an agent must afford to be "viable"
    # --- survival (Automaton-style): trade the best idea now, adapt or die ---------------------
    idle_cash_tax_annual: float = 0.25      # uninvested cash pays this to the treasury: idling slowly kills
    death_equity_fraction: float = 0.5      # die when equity < this fraction of the starting wallet
    revise_drawdown: float = 0.08           # rethink when equity falls this much since the last review
    stale_days: int = 15                    # rethink when the current idea has not held a position this long
    selection_every: int = 21               # every N bars: profitable agents split, the worst loser may be culled
    profit_split_at: float = 0.2            # split the excess into two enhanced children once up this much
    hypothesis_source: str = "llm"          # llm = ask the model for ideas; seeds = free random seed rules
    manager_enabled: bool = True            # portfolio manager: niches, anti-crowding, concentration cap
    max_strategy_corr: float = 0.8          # reject a strategy this correlated with another agent's
    overlap_penalty: float = 1.0            # candidate score = OOS Sharpe - penalty * max(0, correlation)
    max_symbol_share: float = 0.4           # max share of total system equity held in one symbol
    min_trading_capital_usd: float = 1.0
    # --- market --------------------------------------------------------------
    mode: str = "replay"                    # replay | live-paper
    data_source: str = "synthetic"          # synthetic | yfinance
    universe: tuple[str, ...] = ("SPY", "QQQ", "IWM", "TLT", "GLD", "XLE", "XLF", "XLK")
    history_years: int = 4
    warmup_bars: int = 300
    replay_steps: int = 250
    replay_end_date: str = ""               # replay up to this date (YYYY-MM-DD); empty = latest bar
    synthetic_bars: int = 0                 # synthetic history length; 0 = warmup_bars + replay_steps + 1
    fee_bps: float = 1.0
    slippage_bps: float = 2.0
    max_position_pct: float = 1.0           # hard cap on a single position vs equity
    blind_replay: bool = True               # hide dates/tickers from the LLM in replay (it knows history)
    # --- misc ----------------------------------------------------------------
    db_path: str = "data/darwin.db"
    seed: int = 7
    log_every: int = 10

    def validate(self) -> "Config":
        errs = []
        if self.total_budget_usd <= 0:
            errs.append("total_budget_usd must be > 0")
        if not 0 < self.api_hard_cap_usd <= self.total_budget_usd:
            errs.append("api_hard_cap_usd must be > 0 and <= total_budget_usd "
                        "(API money comes out of the same pot)")
        if not 0 < self.api_daily_cap_usd <= self.api_hard_cap_usd:
            errs.append("api_daily_cap_usd must be > 0 and <= api_hard_cap_usd")
        if self.default_model not in self.allowed_models:
            errs.append("default_model must be one of allowed_models")
        for m in self.allowed_models:
            try:
                pricing.spec(m)
            except ValueError as e:
                errs.append(str(e))
        if not 1024 <= self.max_tokens_cap <= 64000:
            errs.append("max_tokens_cap must be within [1024, 64000]")
        if not 1 <= self.candidates_per_thought <= 8:
            errs.append("candidates_per_thought must be within [1, 8]")
        if not 0 < self.max_strategy_corr <= 1 or not 0 < self.max_symbol_share <= 1 or self.overlap_penalty < 0:
            errs.append("max_strategy_corr and max_symbol_share must be in (0, 1]; overlap_penalty >= 0")
        if self.hypothesis_source not in ("llm", "seeds"):
            errs.append("hypothesis_source must be llm or seeds")
        if not 0 <= self.idle_cash_tax_annual <= 1 or not 0 <= self.death_equity_fraction < 1:
            errs.append("idle_cash_tax_annual must be in [0, 1] and death_equity_fraction in [0, 1)")
        if self.mode not in ("replay", "live-paper"):
            errs.append("mode must be replay or live-paper")
        if self.data_source not in ("synthetic", "yfinance"):
            errs.append("data_source must be synthetic or yfinance")
        if self.mode == "live-paper" and self.data_source != "yfinance":
            errs.append("live-paper mode needs data_source: yfinance")
        if not 0 < self.max_position_pct <= 1.0:
            errs.append("max_position_pct must be in (0, 1] (no leverage)")
        if self.max_population < 1 or self.max_initial_agents < 1:
            errs.append("population limits must be >= 1")
        if not self.universe:
            errs.append("universe must not be empty")
        if self.min_agent_endowment_usd <= 0:
            errs.append("min_agent_endowment_usd must be > 0")
        if errs:
            raise ValueError("invalid config:\n  - " + "\n  - ".join(errs))
        return self


def load(path: str | Path | None) -> Config:
    raw: dict = {}
    if path and Path(path).exists():
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for forbidden in ("api_key", "anthropic_api_key", "ANTHROPIC_API_KEY", "gemini_api_key", "GEMINI_API_KEY"):
        if forbidden in raw:
            raise ValueError("never put API keys in the config file; use the ANTHROPIC_API_KEY env var")
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for k in ("allowed_models", "universe"):
        if k in raw:
            raw[k] = tuple(raw[k])
    return Config(**raw).validate()
