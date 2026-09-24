"""Hypothesis DSL: the only thing an LLM is allowed to produce for trading.

The model never writes code. It fills in a small JSON structure made of
whitelisted indicators and comparisons, which is validated and clamped here
and then evaluated deterministically. Every indicator value at bar t uses
only data up to and including bar t.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

KINDS = ("close", "sma", "ema", "rsi", "ret", "vol", "zscore", "high", "low", "const")
OPS = ("gt", "lt")
MAX_WINDOW = 200


class InvalidStrategy(ValueError):
    pass


@dataclass(frozen=True)
class Condition:
    left_kind: str
    left_window: int
    op: str
    right_kind: str
    right_window: int
    right_value: float

    def describe(self) -> str:
        def f(kind, w, v):
            if kind == "const":
                return f"{v:g}"
            return kind if kind == "close" else f"{kind}({w})"
        sym = ">" if self.op == "gt" else "<"
        return f"{f(self.left_kind, self.left_window, 0)} {sym} {f(self.right_kind, self.right_window, self.right_value)}"


@dataclass(frozen=True)
class StrategySpec:
    hypothesis: str
    rationale: str
    symbol: str
    entry_conditions: tuple[Condition, ...]
    exit_conditions: tuple[Condition, ...]
    position_pct: float
    stop_loss_pct: float
    take_profit_pct: float
    max_holding_bars: int
    next_review_in_steps: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["entry_conditions"] = [asdict(c) for c in self.entry_conditions]
        d["exit_conditions"] = [asdict(c) for c in self.exit_conditions]
        return d

    def describe(self) -> str:
        ent = " AND ".join(c.describe() for c in self.entry_conditions)
        ex = " OR ".join(c.describe() for c in self.exit_conditions) or "-"
        return (f"{self.symbol}: enter if {ent}; exit if {ex}; size {self.position_pct:.0%}, "
                f"SL {self.stop_loss_pct:.1%}, TP {self.take_profit_pct:.1%}, max {self.max_holding_bars} bars")


def _clampf(x, lo, hi, name) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        raise InvalidStrategy(f"{name} is not a number") from None
    if not np.isfinite(x):
        raise InvalidStrategy(f"{name} is not finite")
    return float(min(max(x, lo), hi))


def _clampi(x, lo, hi, name) -> int:
    return int(round(_clampf(x, lo, hi, name)))


def _text(x, n) -> str:
    return str(x or "")[:n]


def _condition(d: dict) -> Condition:
    if not isinstance(d, dict):
        raise InvalidStrategy("condition must be an object")
    lk, rk, op = d.get("left_kind"), d.get("right_kind"), d.get("op")
    if lk not in KINDS or lk == "const":
        raise InvalidStrategy(f"bad left_kind {lk!r}")
    if rk not in KINDS:
        raise InvalidStrategy(f"bad right_kind {rk!r}")
    if op not in OPS:
        raise InvalidStrategy(f"bad op {op!r}")
    return Condition(lk, _clampi(d.get("left_window", 1), 1, MAX_WINDOW, "left_window"), op, rk,
                     _clampi(d.get("right_window", 1), 1, MAX_WINDOW, "right_window"),
                     _clampf(d.get("right_value", 0.0), -1e6, 1e6, "right_value"))


def parse(d: dict, universe: list[str] | tuple[str, ...]) -> StrategySpec:
    if not isinstance(d, dict):
        raise InvalidStrategy("strategy must be an object")
    sym = d.get("symbol")
    if sym not in universe:
        raise InvalidStrategy(f"symbol {sym!r} outside agent universe {list(universe)}")
    entry = d.get("entry_conditions") or []
    exits = d.get("exit_conditions") or []
    if not 1 <= len(entry) <= 4 or len(exits) > 4:
        raise InvalidStrategy("need 1-4 entry conditions and 0-4 exit conditions")
    return StrategySpec(
        hypothesis=_text(d.get("hypothesis"), 600),
        rationale=_text(d.get("rationale"), 600),
        symbol=sym,
        entry_conditions=tuple(_condition(c) for c in entry),
        exit_conditions=tuple(_condition(c) for c in exits),
        position_pct=_clampf(d.get("position_pct", 0.5), 0.05, 1.0, "position_pct"),
        stop_loss_pct=_clampf(d.get("stop_loss_pct", 0.05), 0.005, 0.5, "stop_loss_pct"),
        take_profit_pct=_clampf(d.get("take_profit_pct", 0.1), 0.005, 2.0, "take_profit_pct"),
        max_holding_bars=_clampi(d.get("max_holding_bars", 20), 1, 250, "max_holding_bars"),
        next_review_in_steps=_clampi(d.get("next_review_in_steps", 10), 1, 60, "next_review_in_steps"),
    )


# ------------------------------------------------------------------ indicators
def _rolling(x: np.ndarray, w: int, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if w <= len(x):
        win = np.lib.stride_tricks.sliding_window_view(x, w)
        out[w - 1:] = fn(win, axis=1)
    return out


def feature(close: np.ndarray, kind: str, w: int, value: float = 0.0) -> np.ndarray:
    n = len(close)
    if kind == "const":
        return np.full(n, value)
    if kind == "close":
        return close.astype(float)
    if kind == "sma":
        return _rolling(close, w, np.mean)
    if kind == "ema":
        out = np.empty(n)
        a = 2 / (w + 1)
        out[0] = close[0]
        for i in range(1, n):
            out[i] = a * close[i] + (1 - a) * out[i - 1]
        out[: w - 1] = np.nan
        return out
    if kind == "ret":
        out = np.full(n, np.nan)
        out[w:] = close[w:] / close[:-w] - 1
        return out
    lr = np.concatenate([[np.nan], np.diff(np.log(close))])
    if kind == "vol":
        w = max(w, 2)
        out = np.full(n, np.nan)
        out[1:] = _rolling(lr[1:], w, np.std) * np.sqrt(252)
        return out
    if kind == "zscore":
        w = max(w, 2)
        mu, sd = _rolling(close, w, np.mean), _rolling(close, w, np.std)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, (close - mu) / sd, np.nan)
    if kind in ("high", "low"):
        # prior-w-bar extreme, excluding today, so "close > high(20)" is a breakout
        fn = np.max if kind == "high" else np.min
        out = np.full(n, np.nan)
        out[1:] = _rolling(close[:-1], w, fn)
        return out
    if kind == "rsi":
        w = max(w, 2)
        d = np.diff(close, prepend=close[0])
        up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
        au, ad = np.empty(n), np.empty(n)
        au[0], ad[0] = up[0], dn[0]
        for i in range(1, n):
            au[i] = (au[i - 1] * (w - 1) + up[i]) / w
            ad[i] = (ad[i - 1] * (w - 1) + dn[i]) / w
        with np.errstate(divide="ignore", invalid="ignore"):
            rsi = np.where(ad == 0, 100.0, 100 - 100 / (1 + au / ad))
        rsi[:w] = np.nan
        return rsi
    raise InvalidStrategy(f"unknown feature {kind}")


def signals(spec: StrategySpec, close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def cond_arr(c: Condition) -> np.ndarray:
        left = feature(close, c.left_kind, c.left_window)
        right = feature(close, c.right_kind, c.right_window, c.right_value)
        with np.errstate(invalid="ignore"):
            res = left > right if c.op == "gt" else left < right
        return res & ~np.isnan(left) & ~np.isnan(right)

    entry = np.ones(len(close), dtype=bool)
    for c in spec.entry_conditions:
        entry &= cond_arr(c)
    exit_ = np.zeros(len(close), dtype=bool)
    for c in spec.exit_conditions:
        exit_ |= cond_arr(c)
    return entry, exit_


@dataclass
class PositionState:
    in_position: bool = False
    entry_price: float = 0.0
    bars_held: int = 0


def decide(spec: StrategySpec, entry: bool, exit_: bool, price: float, st: PositionState) -> tuple[float, str]:
    """Target exposure (fraction of equity) after the close of this bar.

    Shared by the backtester and the live paper loop so both follow the
    exact same rules.
    """
    if st.in_position:
        r = price / st.entry_price - 1 if st.entry_price > 0 else 0.0
        if r <= -spec.stop_loss_pct:
            return 0.0, "stop_loss"
        if r >= spec.take_profit_pct:
            return 0.0, "take_profit"
        if st.bars_held >= spec.max_holding_bars:
            return 0.0, "max_holding"
        if exit_:
            return 0.0, "exit_signal"
        return spec.position_pct, "hold"
    if entry and not exit_:
        return spec.position_pct, "entry"
    return 0.0, "flat"
