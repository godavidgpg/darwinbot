"""Model price table and conservative cost math.

All prices are USD per 1M tokens (Anthropic first-party API rates).
Reservations are computed as a strict upper bound so that an API call can
never cost more than what was locked in the ledger before it was sent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    input_per_mtok: float
    output_per_mtok: float
    adaptive_thinking: bool
    supports_effort: bool
    provider: str = "anthropic"


# Gemini rows are the paid-tier list prices. On a free-tier key the real bill is $0,
# but the ledger still charges these as a shadow cost so survival pressure and the
# hard cap behave the same (and stay safe if the key's project has billing enabled).
MODELS: dict[str, ModelSpec] = {
    "claude-opus-5": ModelSpec(5.00, 25.00, adaptive_thinking=True, supports_effort=True),
    "claude-sonnet-5": ModelSpec(2.00, 10.00, adaptive_thinking=True, supports_effort=True),
    "claude-haiku-4-5": ModelSpec(1.00, 5.00, adaptive_thinking=False, supports_effort=False),
    "gemini-3.1-flash-lite": ModelSpec(0.25, 1.50, adaptive_thinking=False, supports_effort=False, provider="google"),
    "gemini-3.5-flash-lite": ModelSpec(0.30, 2.50, adaptive_thinking=False, supports_effort=False, provider="google"),
}

# Structured outputs add a hidden system prompt describing the schema; the
# system prompt of each request is also counted. This fixed allowance sits on
# top of the byte-count bound for the visible prompt.
HIDDEN_PROMPT_TOKEN_ALLOWANCE = 3000
SAFETY_MARGIN = 1.15
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10


def spec(model: str) -> ModelSpec:
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}' (no price on file, refusing to call)")
    return MODELS[model]


def worst_case_cost(model: str, prompt_text: str, max_tokens: int) -> float:
    """Upper bound on the bill for one request.

    A token is never shorter than one UTF-8 byte, so the byte length of the
    prompt bounds its input-token count. Output (thinking included) is bounded
    by max_tokens.
    """
    s = spec(model)
    input_tokens_bound = len(prompt_text.encode("utf-8")) + HIDDEN_PROMPT_TOKEN_ALLOWANCE
    cost = (input_tokens_bound * s.input_per_mtok * CACHE_WRITE_MULTIPLIER
            + max_tokens * _output_bound_factor(s) * s.output_per_mtok) / 1_000_000
    return round(cost * SAFETY_MARGIN, 6)


def _output_bound_factor(s: ModelSpec) -> int:
    # Gemini may bill thinking tokens on top of maxOutputTokens; bound them by the same cap.
    return 2 if s.provider == "google" else 1


def max_affordable_tokens(model: str, prompt_text: str, budget_usd: float) -> int:
    """Largest max_tokens whose worst_case_cost fits in budget_usd (may be <= 0)."""
    s = spec(model)
    input_tokens_bound = len(prompt_text.encode("utf-8")) + HIDDEN_PROMPT_TOKEN_ALLOWANCE
    room = budget_usd / SAFETY_MARGIN * 1_000_000 - input_tokens_bound * s.input_per_mtok * CACHE_WRITE_MULTIPLIER
    return int(room // (s.output_per_mtok * _output_bound_factor(s))) - 1


def actual_cost(model: str, input_tokens: int, output_tokens: int,
                cache_creation_tokens: int = 0, cache_read_tokens: int = 0) -> float:
    s = spec(model)
    cost = (input_tokens * s.input_per_mtok
            + cache_creation_tokens * s.input_per_mtok * CACHE_WRITE_MULTIPLIER
            + cache_read_tokens * s.input_per_mtok * CACHE_READ_MULTIPLIER
            + output_tokens * s.output_per_mtok) / 1_000_000
    return round(cost, 6)


def typical_cost(model: str, prompt_bytes: int, max_tokens: int, output_fill: float = 0.35) -> float:
    """Planning estimate (not a bound): prompt ~ bytes/3 tokens, output ~35% of cap."""
    s = spec(model)
    return (prompt_bytes / 3 * s.input_per_mtok + max_tokens * output_fill * s.output_per_mtok) / 1_000_000
