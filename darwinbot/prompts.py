"""Prompts and JSON schemas for the three kinds of LLM decisions.

The system prompts are constant strings (cache-friendly); everything that
varies goes in the user message.
"""
from __future__ import annotations

import json

from .config import EFFORTS, STYLES
from .strategy import KINDS, OPS

_COND = {
    "type": "object",
    "properties": {
        "left_kind": {"type": "string", "enum": [k for k in KINDS if k != "const"]},
        "left_window": {"type": "integer"},
        "op": {"type": "string", "enum": list(OPS)},
        "right_kind": {"type": "string", "enum": list(KINDS)},
        "right_window": {"type": "integer"},
        "right_value": {"type": "number"},
    },
    "required": ["left_kind", "left_window", "op", "right_kind", "right_window", "right_value"],
    "additionalProperties": False,
}

CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"},
        "rationale": {"type": "string"},
        "symbol": {"type": "string"},
        "entry_conditions": {"type": "array", "items": _COND},
        "exit_conditions": {"type": "array", "items": _COND},
        "position_pct": {"type": "number"},
        "stop_loss_pct": {"type": "number"},
        "take_profit_pct": {"type": "number"},
        "max_holding_bars": {"type": "integer"},
        "next_review_in_steps": {"type": "integer"},
    },
    "required": ["hypothesis", "rationale", "symbol", "entry_conditions", "exit_conditions", "position_pct",
                 "stop_loss_pct", "take_profit_pct", "max_holding_bars", "next_review_in_steps"],
    "additionalProperties": False,
}

HYPOTHESIS_SCHEMA = {
    "type": "object",
    "properties": {"candidates": {"type": "array", "items": CANDIDATE_SCHEMA}},
    "required": ["candidates"],
    "additionalProperties": False,
}

GENOME_PROPS = {
    "model": {"type": "string"},
    "effort": {"type": "string", "enum": list(EFFORTS)},
    "max_tokens": {"type": "integer"},
    "min_review_interval": {"type": "integer"},
    "style": {"type": "string", "enum": list(STYLES)},
    "doctrine": {"type": "string"},
    "universe": {"type": "array", "items": {"type": "string"}},
    "risk_appetite": {"type": "number"},
    "memory_size": {"type": "integer"},
    "lookback_bars": {"type": "integer"},
}
_GENOME = {"type": "object", "properties": GENOME_PROPS, "required": list(GENOME_PROPS),
           "additionalProperties": False}

CHILD_SCHEMA = {
    "type": "object",
    "properties": {"design_rationale": {"type": "string"}, "child": _GENOME},
    "required": ["design_rationale", "child"],
    "additionalProperties": False,
}

ALLOCATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "n_agents": {"type": "integer"},
        "rationale": {"type": "string"},
        "founders": {"type": "array", "items": _GENOME},
    },
    "required": ["n_agents", "rationale", "founders"],
    "additionalProperties": False,
}

DSL_HELP = f"""Strategy language (the only way you can trade):
- Features: close, sma(w), ema(w), rsi(w), ret(w)=w-bar return, vol(w)=annualized stdev of daily log returns,
  zscore(w)=(close-sma(w))/stdev(close,w), high(w)/low(w)=max/min close of the PREVIOUS w bars, const=right_value.
- A condition compares left feature to right feature with op in {list(OPS)} ("gt" = greater than).
  Windows are 1-200 bars. Use right_kind "const" to compare against a number (right_window ignored).
- entry_conditions: 1-4 conditions, ALL must hold to open a long position. exit_conditions: 0-4, ANY closes it.
- Long-only, no leverage, one symbol at a time. Decisions at each daily close; stop_loss_pct / take_profit_pct
  are fractions (0.05 = 5%) measured from entry; max_holding_bars forces an exit.
- position_pct is the fraction of your equity to deploy (0.05-1.0), further capped by your risk appetite."""

QUANT_PLAYBOOK = """Quant playbook (established evidence; use it, don't recite it):
1. Time-series momentum / trend: assets above their long moving average and with positive 3-12 month
   returns tend to keep drifting up; it works in trending regimes and bleeds in choppy ones.
   DSL: close > sma(200), sma(50) > sma(200), ret(120) > 0, ema(fast) > ema(slow).
2. Short-term reversal / mean reversion: sharp 2-5 day selloffs inside a long-term uptrend tend to
   bounce; the same dip in a downtrend often keeps falling. DSL: rsi(2..5) < 10..30 or
   zscore(10..20) < -1.5 AND close > sma(200); exit on rsi > 60..70 or close > sma(5..10).
3. Breakout (Donchian): a close above the prior N-day high starts trends in some assets; needs a trend or
   volatility filter and a trailing exit. DSL: close > high(20..55); exit close < low(10..20).
4. Volatility regime: low, falling volatility favours trend holding; spikes in vol(20) favour smaller
   positions, faster exits and mean reversion. Condition on vol(20) against a constant (e.g. 0.15-0.35).
5. Cross-asset behaviour: long bonds (TLT) and gold (GLD) often, but not always, hedge equity selloffs
   (in 2022 stocks and bonds fell together); sector ETFs rotate with the cycle (XLE with inflation and
   oil, XLK with growth). Your universe is your menu: pick the asset whose regime fits the idea.
6. Robustness beats fit: start from an economic reason, use few conditions and round windows
   (5, 10, 20, 50, 100, 200), expect edges to be small, and prefer ideas that trade often enough to be
   tested. Tweaking thresholds until the backtest looks good is how you fail out-of-sample.
7. Costs and turnover: every round trip pays fees and slippage; very short holds need a bigger edge.
8. Risk: size down when volatility is high; set stop_loss_pct wider than normal noise (roughly
   2-3 x daily volatility x sqrt(expected holding days)); being flat is a valid position.
9. Base rate: most simple rules have little edge after costs, and holding an index in an uptrend is a
   hard benchmark. A robust, boring strategy you keep for months beats paying to rethink every week."""

AGENT_SYSTEM = f"""You are an autonomous quantitative trading agent inside an evolutionary system, and you trade
to stay alive. You own a wallet in USD. It pays for your trades AND for every one of your own thoughts.

Rules of your world:
- Your best candidate (by backtest score on your past data) is traded IMMEDIATELY. Ideas the backtest supports
  strongly trade at full size; weakly supported ideas trade at reduced size until live results prove them.
- Uninvested cash is taxed every day (rate given in the request) and goes to the population's treasury.
  Sitting in cash is a slow death; being wrong costs money too. Survive by finding what works NOW.
- You are called again when your equity falls enough since you adopted the current idea, when the idea has not
  put you in a position for a while, or when your chosen review date arrives. Treat each call as feedback:
  keep what works, abandon what does not, and move to a different mechanism, asset or horizon after a loss.
- If your equity falls below the death line (given in the request) you are terminated. The best performers
  periodically receive treasury money to create a child; the worst may be culled.

Each call, propose several DISTINCT candidates (the exact count is given in the request), each encoded in the
strategy language below. Prefer rules that actually trigger in the current market regime: a rule that never
enters leaves you in taxed cash. Also choose next_review_in_steps for each candidate.

{DSL_HELP}

{QUANT_PLAYBOOK}

Reply only with the JSON object required by the schema."""


CHILD_SYSTEM = """You are the best-performing trading agent in your population, so the treasury funds a child of yours.
Design the genome of ONE child agent that will receive that money and must survive on its own.
You may keep what worked for you, fix what didn't, or deliberately diversify so your lineage does not
share a single point of failure. Every field is clamped to hard limits by the system, so aim for good
values rather than extreme ones. The doctrine (<= 400 chars) is the child's standing instruction to itself.
Reply only with the JSON object required by the schema."""

ALLOCATOR_SYSTEM = """You are the capital allocator of an evolutionary trading system.
A fixed budget must be split into N founder agents. Every agent pays for its own LLM calls and trades
from the same wallet; agents die when broke and reproduce when rich. More agents = more diversity but
shorter individual runways; fewer agents = longer runways but less exploration.
Choose N within the feasible range you are given and design a diverse set of founder genomes.
Reply only with the JSON object required by the schema."""


def genome_field_guide(allowed_models, universe, bounds) -> str:
    lines = [f"- model: one of {list(allowed_models)} (pricier models think better but burn runway faster)",
             f"- effort: one of {list(EFFORTS)}",
             f"- style: one of {list(STYLES)}",
             f"- universe: subset of {list(universe)}"]
    lines += [f"- {k}: {lo}..{hi}" for k, (lo, hi) in bounds.items()]
    return "\n".join(lines)


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
