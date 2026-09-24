"""Agent genome: every heritable trait, with hard bounds enforced on every path.

Whatever an LLM proposes for a child (or the allocator for a founder) goes
through `from_dict`, which clamps numbers, rejects unknown enums and filters
the universe, so a genome can never grant more than the config allows.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .config import EFFORTS, STYLES, Config

BOUNDS = {
    "max_tokens": (2048, 16000),
    "min_review_interval": (1, 30),
    "risk_appetite": (0.1, 1.0),
    "memory_size": (2, 12),
    "lookback_bars": (120, 1000),
}
INT_GENES = ("max_tokens", "min_review_interval", "memory_size", "lookback_bars")


@dataclass(frozen=True)
class Genome:
    model: str
    effort: str
    max_tokens: int
    min_review_interval: int
    style: str
    doctrine: str
    universe: tuple[str, ...]
    risk_appetite: float
    memory_size: int
    lookback_bars: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["universe"] = list(self.universe)
        return d


def _clamp(name: str, v) -> float | int:
    lo, hi = BOUNDS[name]
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = (lo + hi) / 2
    if v != v:  # NaN
        v = (lo + hi) / 2
    v = min(max(v, lo), hi)
    return int(round(v)) if name in INT_GENES else round(v, 4)


def from_dict(d: dict, cfg: Config, fallback: Genome | None = None) -> Genome:
    fb = fallback.to_dict() if fallback else {}
    get = lambda k, default=None: d.get(k, fb.get(k, default))  # noqa: E731
    model = get("model", cfg.default_model)
    if model not in cfg.allowed_models:
        model = fb.get("model", cfg.default_model)
    effort = get("effort", "medium")
    if effort not in EFFORTS:
        effort = "medium"
    style = get("style", "momentum")
    if style not in STYLES:
        style = fb.get("style", "momentum")
    universe = tuple(dict.fromkeys(s for s in (get("universe") or []) if s in cfg.universe))
    if not universe:
        universe = tuple(fb.get("universe") or cfg.universe)
    doctrine = " ".join(str(get("doctrine", "")).split())[:400]
    nums = {k: _clamp(k, get(k, sum(BOUNDS[k]) / 2)) for k in BOUNDS}
    nums["max_tokens"] = min(nums["max_tokens"], cfg.max_tokens_cap)
    return Genome(model=model, effort=effort, style=style, doctrine=doctrine, universe=universe, **nums)


def random_genome(cfg: Config, rng: random.Random, style: str | None = None) -> Genome:
    k = rng.randint(min(3, len(cfg.universe)), len(cfg.universe))
    return from_dict({
        "model": cfg.default_model,
        "effort": rng.choice(("low", "medium")),
        "style": style or rng.choice(STYLES),
        "doctrine": "",
        "universe": rng.sample(list(cfg.universe), k),
        **{g: rng.uniform(*BOUNDS[g]) for g in BOUNDS},
        "max_tokens": rng.choice([4096, 6000, 8000]),
    }, cfg)


def mutate(g: Genome, cfg: Config, rng: random.Random, rate: float = 0.25) -> Genome:
    d = g.to_dict()
    for k, (lo, hi) in BOUNDS.items():
        if rng.random() < rate:
            d[k] = d[k] + rng.gauss(0, (hi - lo) * 0.12)
    if rng.random() < rate / 2:
        d["effort"] = rng.choice(EFFORTS)
    if rng.random() < rate / 3:
        d["model"] = rng.choice(cfg.allowed_models)
    if rng.random() < rate / 3:
        d["style"] = rng.choice(STYLES)
    if rng.random() < rate:
        u = set(d["universe"])
        u ^= {rng.choice(cfg.universe)}
        d["universe"] = sorted(u) or list(g.universe)
    return from_dict(d, cfg, g)


def crossover(a: Genome, b: Genome, cfg: Config, rng: random.Random) -> Genome:
    da, db = a.to_dict(), b.to_dict()
    child = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
    child["universe"] = sorted(set(da["universe"]) | set(db["universe"])) if rng.random() < 0.5 \
        else sorted(set(da["universe"]) & set(db["universe"])) or da["universe"]
    return from_dict(child, cfg, a)
