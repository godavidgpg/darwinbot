"""Market data: seeded synthetic prices (offline, free) or Yahoo Finance daily closes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import Config


ASSET_CLASSES = {
    "SPY": "US large-cap equity index", "QQQ": "US large-cap growth/tech-heavy equity index",
    "IWM": "US small-cap equity index", "TLT": "long-duration US Treasury bonds", "GLD": "gold",
    "XLE": "US energy sector equities", "XLF": "US financial sector equities", "XLK": "US technology sector equities",
    "BTC-USD": "bitcoin", "ETH-USD": "ether",
    "TQQQ": "3x leveraged Nasdaq-100 ETF (daily reset; large decay in choppy markets)",
    "SOXL": "3x leveraged semiconductor ETF (daily reset; extremely volatile)",
    "SQQQ": "3x inverse Nasdaq-100 ETF (rises when tech falls; daily reset)",
}


@dataclass
class MarketData:
    dates: list[str]
    symbols: list[str]
    close: np.ndarray  # shape [T, S]

    def col(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def history(self, symbol: str, t: int, lookback: int | None = None) -> np.ndarray:
        """Closes up to and including bar t. Never returns data after t."""
        c = self.close[: t + 1, self.col(symbol)]
        return c[-lookback:] if lookback else c

    def prices_at(self, t: int) -> dict[str, float]:
        return {s: float(self.close[t, i]) for i, s in enumerate(self.symbols)}

    def summary(self, symbols, t: int) -> list[dict]:
        rows = []
        for s in symbols:
            c = self.history(s, t)
            lr = np.diff(np.log(c[-61:]))
            rows.append({
                "symbol": s,
                "close": round(float(c[-1]), 2),
                "ret_5d": _ret(c, 5), "ret_20d": _ret(c, 20), "ret_60d": _ret(c, 60), "ret_250d": _ret(c, 250),
                "vol_20d_ann": round(float(np.std(lr[-20:]) * np.sqrt(252)), 4) if len(lr) >= 20 else None,
                "dist_sma50": _dist(c, 50), "dist_sma200": _dist(c, 200),
                "drawdown_from_250d_high": round(float(c[-1] / c[-250:].max() - 1), 4),
            })
        return rows


def _ret(c, w):
    return round(float(c[-1] / c[-w - 1] - 1), 4) if len(c) > w else None


def _dist(c, w):
    return round(float(c[-1] / c[-w:].mean() - 1), 4) if len(c) >= w else None


def synthetic(cfg: Config) -> MarketData:
    """Regime-switching correlated random walks. Deterministic for a given seed."""
    rng = np.random.default_rng(cfg.seed)
    T = cfg.synthetic_bars or cfg.warmup_bars + cfg.replay_steps + 1
    S = len(cfg.universe)
    regimes = [(0.0006, 0.009), (-0.0008, 0.018), (0.0001, 0.006)]
    reg = 0
    factor = np.empty(T)
    for t in range(T):
        if rng.random() < 0.01:
            reg = int(rng.integers(len(regimes)))
        mu, sd = regimes[reg]
        factor[t] = rng.normal(mu, sd)
    beta = rng.uniform(0.3, 1.3, S)
    idio = rng.uniform(0.004, 0.015, S)
    drift = rng.normal(0.0001, 0.0002, S)
    rets = factor[:, None] * beta + rng.normal(0, 1, (T, S)) * idio + drift
    for i in range(S):  # a little autocorrelation so some edges exist to be found
        phi = rng.uniform(-0.15, 0.15)
        for t in range(1, T):
            rets[t, i] += phi * rets[t - 1, i]
    close = 100 * np.exp(np.cumsum(rets, axis=0))
    start = date(2020, 1, 1)
    dates, d = [], start
    while len(dates) < T:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d += timedelta(days=1)
    return MarketData(dates, list(cfg.universe), close)


def _last_closed_session() -> str:
    """Bars dated on/after this string are still forming. New York is taken as UTC-5 all year,
    so during daylight time the cut-off is one hour later than needed (errs on the safe side)."""
    ny = datetime.now(timezone.utc) - timedelta(hours=5)
    return ny.date().isoformat() if ny.hour < 17 else (ny.date() + timedelta(days=1)).isoformat()


def yahoo(cfg: Config, cache_dir: str = "data/cache") -> MarketData:
    import pandas as pd
    import yfinance as yf

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    cache = Path(cache_dir) / f"closes_{'_'.join(cfg.universe)}_{cfg.history_years}y_{today}.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0)
    else:
        raw = yf.download(list(cfg.universe), period=f"{cfg.history_years}y", interval="1d",
                          auto_adjust=True, progress=False)
        df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        df = df.dropna(how="any")
        df.index = [i.date().isoformat() for i in pd.to_datetime(df.index)]
        df.to_csv(cache)
    df = df[[d < _last_closed_session() for d in df.index] if len(df) else []]
    missing = [s for s in cfg.universe if s not in df.columns]
    if missing:
        raise RuntimeError(f"no data for {missing}")
    df = df[list(cfg.universe)]
    if len(df) < cfg.warmup_bars + 2:
        raise RuntimeError(f"only {len(df)} bars; need more than warmup_bars={cfg.warmup_bars}")
    return MarketData(list(df.index), list(cfg.universe), df.to_numpy(dtype=float))


def load(cfg: Config) -> MarketData:
    return synthetic(cfg) if cfg.data_source == "synthetic" else yahoo(cfg)
