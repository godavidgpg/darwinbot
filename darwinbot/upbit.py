"""Upbit KRW-market execution: make a real Upbit account mirror the paper book.

The simulated agents stay the source of truth. `sync` turns their combined holdings into
per-coin weights and trades the Upbit account toward those weights, with these guards:
  - dry run by default: orders go to /v1/orders/test (validated by Upbit, never executed);
  - real orders need BOTH `arm-live` (a typed confirmation that stores a KRW capital cap in
    the ledger) and `--live` on the command;
  - it only sells coins it bought itself (tracked in `live_holdings`), never other holdings;
  - buys never take the bot's deployed value above the armed capital cap;
  - orders under Upbit's 5,000 KRW minimum are skipped; the kill switch is checked per order.
Auth follows docs.upbit.com/kr/reference/auth: HS512 JWT, SHA512 query_hash of the unencoded query.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from datetime import datetime, timezone

import httpx

from . import safety
from .ledger import Ledger

API = "https://api.upbit.com/v1"
MIN_ORDER_KRW = 5000
FEE = 0.0005                     # Upbit KRW market taker fee, kept free when sizing buys


class UpbitError(Exception):
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def jwt_token(access: str, secret: str, query: str = "") -> str:
    payload = {"access_key": access, "nonce": str(uuid.uuid4())}
    if query:
        payload |= {"query_hash": hashlib.sha512(query.encode()).hexdigest(), "query_hash_alg": "SHA512"}
    head = _b64(json.dumps({"alg": "HS512", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha512).digest()
    return f"{head}.{body}.{_b64(sig)}"


class Upbit:
    def __init__(self, access: str = "", secret: str = "", transport: httpx.BaseTransport | None = None):
        self.access, self.secret = access, secret
        self.http = httpx.Client(base_url=API, timeout=15, transport=transport)

    def _call(self, method: str, path: str, params: dict | None = None, auth: bool = False):
        query = "&".join(f"{k}={v}" for k, v in (params or {}).items())
        headers = {"Authorization": f"Bearer {jwt_token(self.access, self.secret, query)}"} if auth else {}
        if method == "GET":
            r = self.http.get(path, params=params, headers=headers)
        else:
            r = self.http.post(path, json=params, headers=headers)
        if r.status_code >= 400:
            raise UpbitError(f"{method} {path} -> HTTP {r.status_code}: {safety.redact(r.text)[:300]}")
        return r.json()

    def krw_markets(self) -> set[str]:
        return {m["market"] for m in self._call("GET", "/market/all") if m["market"].startswith("KRW-")}

    def prices(self, markets: list[str]) -> dict[str, float]:
        return {x["market"]: float(x["trade_price"]) for x in self._call("GET", "/ticker", {"markets": ",".join(markets)})}

    def balances(self) -> dict[str, float]:
        return {a["currency"]: float(a["balance"]) for a in self._call("GET", "/accounts", auth=True)}

    def order(self, market: str, side: str, *, krw: int | None = None, volume: float | None = None,
              test: bool = True) -> dict:
        safety.check_kill_switch()
        body = ({"market": market, "side": "bid", "price": str(krw), "ord_type": "price"} if side == "bid"
                else {"market": market, "side": "ask", "volume": f"{volume:.8f}", "ord_type": "market"})
        out = self._call("POST", "/orders/test" if test else "/orders", body, auth=True)
        if test:
            return out
        for _ in range(10):                          # market orders fill almost at once
            done = self._call("GET", "/order", {"uuid": out["uuid"]}, auth=True)
            if done.get("state") in ("done", "cancel"):
                return done
            time.sleep(0.5)
        return done


def book_weights(ledger: Ledger) -> dict[str, float]:
    """Share of total paper equity (agents + treasury) the simulated agents hold in each symbol."""
    last = ledger.progress("last_date")
    px = {r["symbol"]: r["close"] for r in ledger.q("SELECT symbol, close FROM prices WHERE step=?", (last,))}
    total = sum(r["equity"] for r in ledger.q("SELECT equity FROM snapshots WHERE step=?", (last,)))
    held: dict[str, float] = {}
    for r in ledger.q("SELECT p.symbol, p.qty FROM positions p JOIN agents a ON a.id=p.agent_id WHERE a.status='alive'"):
        held[r["symbol"]] = held.get(r["symbol"], 0.0) + r["qty"] * px[r["symbol"]]
    return {s: v / total for s, v in held.items()} if total > 0 else {}


def plan(weights: dict[str, float], bot_qty: dict[str, float], krw_free: float, prices: dict[str, float],
         capital_krw: float) -> list[tuple[str, str, float]]:
    """Orders (market, side, KRW value) moving the bot's coins toward `weights` of its capital."""
    value = {m: bot_qty.get(m, 0.0) * p for m, p in prices.items()}
    budget = min(capital_krw, sum(value.values()) + krw_free)
    orders = []
    for m, p in prices.items():
        diff = weights.get(m, 0.0) * budget - value[m]
        if diff <= -MIN_ORDER_KRW:
            orders.append((m, "ask", min(-diff, value[m])))
    deployed = sum(value.values()) - sum(v for _, _, v in orders)
    cash = krw_free + sum(v for _, _, v in orders) * (1 - FEE)
    for m, p in prices.items():
        diff = weights.get(m, 0.0) * budget - value[m]
        room = min(diff, cash / (1 + FEE), capital_krw - deployed)
        if diff >= MIN_ORDER_KRW and room >= MIN_ORDER_KRW:
            orders.append((m, "bid", float(int(room))))
            cash -= room * (1 + FEE)
            deployed += room
    return orders


def sync(ledger: Ledger, client: Upbit, universe, live: bool, log=print) -> list[dict]:
    armed = ledger.meta("live_capital_krw")
    if live and not armed:
        raise safety.Halt("real orders are not armed: run `arm-live` first")
    capital = armed or 0
    markets = {f"KRW-{s.split('-')[0]}": s for s in universe}
    listed = client.krw_markets()
    missing = [m for m in markets if m not in listed]
    if missing:
        raise UpbitError(f"not tradable on Upbit KRW market: {missing}")
    prices = client.prices(list(markets))
    weights = {m: w for s, w in book_weights(ledger).items() for m, sym in markets.items() if sym == s}
    bal = client.balances()
    mine = {r["market"]: r["qty"] for r in ledger.q("SELECT market, qty FROM live_holdings")}
    bot_qty = {m: min(mine.get(m, 0.0), bal.get(m.split("-")[1], 0.0)) for m in markets}
    if not capital:                                  # unarmed test run: preview with the whole KRW balance
        capital = bal.get("KRW", 0.0)
    orders = plan(weights, bot_qty, bal.get("KRW", 0.0), prices, capital)
    log(f"weights {json.dumps({m: round(w, 3) for m, w in weights.items()})} | capital {capital:,.0f} KRW | "
        f"{len(orders)} order(s) {'LIVE' if live else 'TEST (not executed)'}")
    results = []
    for m, side, krw in orders:                      # plan() lists sells first, freeing cash
        vol = krw / prices[m] if side == "ask" else None
        if side == "ask":
            vol = min(vol, bot_qty.get(m, 0.0))
        out = client.order(m, side, krw=int(krw) if side == "bid" else None, volume=vol, test=not live)
        executed = float(out.get("executed_volume") or 0.0) if live else 0.0
        with ledger.tx() as c:
            c.execute("INSERT INTO live_orders(ts,market,side,krw,volume,uuid,state,executed_volume,test) "
                      "VALUES(?,?,?,?,?,?,?,?,?)",
                      (datetime.now(timezone.utc).isoformat(), m, side, krw, vol, out.get("uuid"), out.get("state"),
                       executed, int(not live)))
            if live and executed:
                c.execute("INSERT INTO live_holdings(market, qty) VALUES(?, ?) ON CONFLICT(market) DO UPDATE "
                          "SET qty = qty + ?", (m, executed if side == "bid" else -executed,
                                                 executed if side == "bid" else -executed))
        log(f"  {side:<3} {m:<9} {krw:>12,.0f} KRW -> {out.get('state')} {executed or ''}")
        results.append(out)
    return results
