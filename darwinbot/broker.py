"""Paper broker. Long-only, no leverage, fills at the bar close +/- slippage.

Cash lives in the ledger (agent:<id> account); positions live in the
positions table of the same database, so equity is always cash + holdings.
"""
from __future__ import annotations

from .config import Config
from .ledger import FEES, MARKET, Ledger, agent_account, to_micros, usd

MIN_TRADE_USD = 0.01


class PaperBroker:
    def __init__(self, ledger: Ledger, cfg: Config):
        self.ledger = ledger
        self.fee = cfg.fee_bps / 10_000
        self.slip = cfg.slippage_bps / 10_000
        self.max_position_pct = cfg.max_position_pct

    @property
    def cost_rate(self) -> float:
        return self.fee + self.slip

    def positions(self, agent_id: str) -> dict[str, dict]:
        return {r["symbol"]: dict(r) for r in
                self.ledger.q("SELECT * FROM positions WHERE agent_id=?", (agent_id,))}

    def cash(self, agent_id: str) -> float:
        return self.ledger.balance_usd(agent_account(agent_id))

    def equity(self, agent_id: str, prices: dict[str, float]) -> float:
        return self.cash(agent_id) + sum(p["qty"] * prices[s] for s, p in self.positions(agent_id).items())

    def _buy(self, agent_id: str, symbol: str, value: float, price: float, step_idx: int, step: str) -> None:
        fill = price * (1 + self.slip)
        cash = self.cash(agent_id)
        value = min(value, cash / (1 + self.fee))
        if value < MIN_TRADE_USD:
            return
        qty = value / fill
        notional = to_micros(qty * fill, ceil=True)
        fee = to_micros(qty * fill * self.fee, ceil=True)
        cash_micros = to_micros(cash)
        if notional + fee > cash_micros:
            # micro-dollar rounding: shrink the order until it fits the cash exactly
            qty = (cash_micros - 4) / 1e6 / (fill * (1 + self.fee))
            notional = to_micros(qty * fill, ceil=True)
            fee = to_micros(qty * fill * self.fee, ceil=True)
            if qty * fill < MIN_TRADE_USD or notional + fee > cash_micros:
                return
        with self.ledger.tx() as c:
            self.ledger._transfer(agent_account(agent_id), MARKET, notional, "buy", f"{symbol} {qty:.6f}@{fill:.4f}", step)
            self.ledger._transfer(agent_account(agent_id), FEES, fee, "fee", symbol, step)
            row = c.execute("SELECT qty, avg_price, entry_step FROM positions WHERE agent_id=? AND symbol=?",
                            (agent_id, symbol)).fetchone()
            if row:
                nq = row["qty"] + qty
                avg = (row["qty"] * row["avg_price"] + qty * fill) / nq
                c.execute("UPDATE positions SET qty=?, avg_price=? WHERE agent_id=? AND symbol=?",
                          (nq, avg, agent_id, symbol))
            else:
                c.execute("INSERT INTO positions VALUES(?,?,?,?,?)", (agent_id, symbol, qty, fill, step_idx))

    def _sell(self, agent_id: str, symbol: str, qty: float, price: float, step: str) -> None:
        pos = self.positions(agent_id).get(symbol)
        if not pos:
            return
        qty = min(qty, pos["qty"])
        fill = price * (1 - self.slip)
        proceeds = to_micros(qty * fill)
        fee = min(to_micros(qty * fill * self.fee, ceil=True), proceeds)
        with self.ledger.tx() as c:
            self.ledger._transfer(MARKET, agent_account(agent_id), proceeds, "sell", f"{symbol} {qty:.6f}@{fill:.4f}", step)
            self.ledger._transfer(agent_account(agent_id), FEES, fee, "fee", symbol, step)
            left = pos["qty"] - qty
            if left * price < MIN_TRADE_USD:
                c.execute("DELETE FROM positions WHERE agent_id=? AND symbol=?", (agent_id, symbol))
            else:
                c.execute("UPDATE positions SET qty=? WHERE agent_id=? AND symbol=?", (left, agent_id, symbol))

    def set_target(self, agent_id: str, symbol: str, target_pct: float, prices: dict[str, float],
                   step_idx: int, step: str) -> None:
        target_pct = max(0.0, min(target_pct, self.max_position_pct))
        with self.ledger.tx():
            for s in list(self.positions(agent_id)):
                if s != symbol:
                    self._sell(agent_id, s, float("inf"), prices[s], step)
            eq = self.equity(agent_id, prices)
            price = prices[symbol]
            pos = self.positions(agent_id).get(symbol)
            cur = pos["qty"] * price if pos else 0.0
            diff = target_pct * eq - cur
            if abs(diff) < max(MIN_TRADE_USD, 0.02 * eq):
                if target_pct == 0 and pos:
                    self._sell(agent_id, symbol, float("inf"), price, step)
                return
            if diff > 0:
                self._buy(agent_id, symbol, diff, price, step_idx, step)
            else:
                self._sell(agent_id, symbol, -diff / price if target_pct > 0 else float("inf"), price, step)

    def liquidate(self, agent_id: str, prices: dict[str, float], step: str) -> None:
        with self.ledger.tx():
            for s in list(self.positions(agent_id)):
                self._sell(agent_id, s, float("inf"), prices[s], step)

    def raise_cash(self, agent_id: str, needed: float, prices: dict[str, float], step: str) -> bool:
        """Sell holdings until `needed` USD of cash is available. Returns success."""
        with self.ledger.tx():
            short = needed - self.cash(agent_id)
            for s, p in self.positions(agent_id).items():
                if short <= 0:
                    break
                qty = min(p["qty"], short / (prices[s] * (1 - self.slip) * (1 - self.fee)) * 1.01)
                self._sell(agent_id, s, qty, prices[s], step)
                short = needed - self.cash(agent_id)
            return self.cash(agent_id) >= needed - usd(1)
