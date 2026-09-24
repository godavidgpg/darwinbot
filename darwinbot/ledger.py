"""Double-entry, hash-chained money ledger (SQLite).

This is the single source of truth for money. Every movement is a transfer
between two accounts, stored as integer micro-dollars, so the sum of all
balances is always exactly zero. Claude API calls must reserve their
worst-case cost here *before* the request is sent; the reservation fails if
it would push real API spend past the hard cap frozen into the database.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

FUNDING = "external:funding"
MARKET = "external:market"
TREASURY = "treasury"
API_RESERVED = "api:reserved"
API_SPENT = "api:spent"
FEES = "fees"
EXTERNAL = (FUNDING, MARKET)

GENESIS = "0" * 64


class LedgerError(Exception):
    pass


class InsufficientFunds(LedgerError):
    pass


class SpendCapReached(LedgerError):
    """Raised when a reservation would break the global or daily API cap."""


class GlobalCapReached(SpendCapReached):
    pass


class DailyCapReached(SpendCapReached):
    pass


class InvariantViolation(LedgerError):
    pass


def to_micros(usd: float, *, ceil: bool = False) -> int:
    v = usd * 1_000_000
    return int(math.ceil(v - 1e-9)) if ceil else int(round(v))


def usd(micros: int) -> float:
    return micros / 1_000_000


def agent_account(agent_id: str) -> str:
    return f"agent:{agent_id}"


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (name TEXT PRIMARY KEY, balance INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS txns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, step TEXT, src TEXT NOT NULL,
    dst TEXT NOT NULL, amount INTEGER NOT NULL CHECK (amount > 0), kind TEXT NOT NULL,
    memo TEXT, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS api_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, day TEXT NOT NULL, payer TEXT NOT NULL,
    purpose TEXT, model TEXT NOT NULL, reserved INTEGER NOT NULL, actual INTEGER,
    input_tokens INTEGER, output_tokens INTEGER, status TEXT NOT NULL, note TEXT);
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY, parent_id TEXT, generation INTEGER NOT NULL, genome TEXT NOT NULL,
    status TEXT NOT NULL, born_step TEXT, died_step TEXT, death_reason TEXT,
    endowment INTEGER NOT NULL, basis INTEGER NOT NULL, strategy TEXT,
    think_countdown INTEGER NOT NULL DEFAULT 0, last_repro_step INTEGER NOT NULL DEFAULT -1000000,
    children INTEGER NOT NULL DEFAULT 0, steps_alive INTEGER NOT NULL DEFAULT 0,
    fail_streak INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS positions (
    agent_id TEXT NOT NULL, symbol TEXT NOT NULL, qty REAL NOT NULL, avg_price REAL NOT NULL,
    entry_step INTEGER NOT NULL, PRIMARY KEY (agent_id, symbol));
CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT, agent_id TEXT NOT NULL, step TEXT NOT NULL,
    spec TEXT NOT NULL, metrics TEXT, adopted INTEGER NOT NULL, verdict TEXT);
CREATE TABLE IF NOT EXISTS snapshots (
    step TEXT NOT NULL, agent_id TEXT NOT NULL, equity REAL NOT NULL, cash REAL NOT NULL,
    PRIMARY KEY (step, agent_id));
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, step TEXT, kind TEXT NOT NULL,
    agent_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS progress (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS prices (step TEXT NOT NULL, symbol TEXT NOT NULL, close REAL NOT NULL,
    PRIMARY KEY (step, symbol));
CREATE TABLE IF NOT EXISTS live_holdings (market TEXT PRIMARY KEY, qty REAL NOT NULL);
CREATE TABLE IF NOT EXISTS live_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, market TEXT NOT NULL, side TEXT NOT NULL,
    krw REAL NOT NULL, volume REAL, uuid TEXT, state TEXT, executed_volume REAL, test INTEGER NOT NULL);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Ledger:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self._lock = threading.RLock()
        self._depth = 0
        self.conn.executescript(SCHEMA)
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(agents)")}
        if "fail_streak" not in cols:
            self.conn.execute("ALTER TABLE agents ADD COLUMN fail_streak INTEGER NOT NULL DEFAULT 0")

    # ------------------------------------------------------------------ infra
    @contextmanager
    def tx(self):
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield self.conn
                finally:
                    self._depth -= 1
                return
            self.conn.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            finally:
                self._depth = 0

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, args).fetchall()

    def meta(self, key: str, default=None):
        rows = self.q("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_meta(self, key: str, value) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, json.dumps(value)))

    def progress(self, key: str, default=None):
        rows = self.q("SELECT value FROM progress WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_progress(self, key: str, value) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO progress(key,value) VALUES(?,?)", (key, json.dumps(value)))

    def event(self, kind: str, agent_id: str | None = None, step: str | None = None, **detail) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO events(ts,step,kind,agent_id,detail) VALUES(?,?,?,?,?)",
                      (_now().isoformat(), step, kind, agent_id, json.dumps(detail, default=str)))

    # ------------------------------------------------------------ bootstrapping
    @property
    def initialized(self) -> bool:
        return self.meta("total_budget") is not None

    def initialize(self, total_budget_usd: float, api_hard_cap_usd: float, api_daily_cap_usd: float) -> None:
        if self.initialized:
            raise LedgerError("ledger already initialized")
        with self.tx() as c:
            for k, v in (("total_budget", to_micros(total_budget_usd)),
                         ("api_hard_cap", to_micros(api_hard_cap_usd)),
                         ("api_daily_cap", to_micros(api_daily_cap_usd)),
                         ("created", _now().isoformat())):
                c.execute("INSERT INTO meta(key,value) VALUES(?,?)", (k, json.dumps(v)))
            self._transfer(FUNDING, TREASURY, to_micros(total_budget_usd), "funding", "initial budget")

    def effective_caps(self, cfg_hard_cap: float, cfg_daily_cap: float) -> tuple[int, int]:
        """A config file can lower the caps frozen at init time, never raise them."""
        return (min(self.meta("api_hard_cap"), to_micros(cfg_hard_cap)),
                min(self.meta("api_daily_cap"), to_micros(cfg_daily_cap)))

    def topup(self, amount_usd: float, api_cap_increase_usd: float) -> None:
        """Explicit, operator-only budget increase (CLI demands a typed confirmation)."""
        amt = to_micros(amount_usd)
        inc = to_micros(api_cap_increase_usd)
        if amt < 0 or inc < 0 or inc > amt:
            raise LedgerError("topup: need 0 <= api cap increase <= amount")
        with self.tx() as c:
            if amt:
                self._transfer(FUNDING, TREASURY, amt, "funding", "operator top-up")
            for k, d in (("total_budget", amt), ("api_hard_cap", inc)):
                c.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(self.meta(k) + d), k))

    # ----------------------------------------------------------------- balances
    def balance(self, account: str) -> int:
        rows = self.q("SELECT balance FROM accounts WHERE name=?", (account,))
        return rows[0]["balance"] if rows else 0

    def balance_usd(self, account: str) -> float:
        return usd(self.balance(account))

    def _transfer(self, src: str, dst: str, amount: int, kind: str, memo: str = "", step: str | None = None) -> None:
        if amount <= 0:
            return
        if src == dst:
            raise LedgerError("src == dst")
        c = self.conn
        if src not in EXTERNAL:
            bal = self.balance(src)
            if bal < amount:
                raise InsufficientFunds(f"{src} has {usd(bal):.6f}, needs {usd(amount):.6f} ({kind})")
        for acct, delta in ((src, -amount), (dst, amount)):
            c.execute("INSERT INTO accounts(name,balance) VALUES(?,?) "
                      "ON CONFLICT(name) DO UPDATE SET balance=balance+?", (acct, delta, delta))
        prev = c.execute("SELECT hash FROM txns ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = prev["hash"] if prev else GENESIS
        ts = _now().isoformat()
        h = hashlib.sha256(f"{prev_hash}|{ts}|{step}|{src}|{dst}|{amount}|{kind}|{memo}".encode()).hexdigest()
        c.execute("INSERT INTO txns(ts,step,src,dst,amount,kind,memo,prev_hash,hash) VALUES(?,?,?,?,?,?,?,?,?)",
                  (ts, step, src, dst, amount, kind, memo, prev_hash, h))

    def transfer(self, src: str, dst: str, amount_usd: float, kind: str, memo: str = "",
                 step: str | None = None) -> None:
        with self.tx():
            self._transfer(src, dst, to_micros(amount_usd), kind, memo, step)

    def transfer_micros(self, src: str, dst: str, amount: int, kind: str, memo: str = "",
                        step: str | None = None) -> None:
        with self.tx():
            self._transfer(src, dst, amount, kind, memo, step)

    # ------------------------------------------------------------- API metering
    def api_committed(self) -> int:
        """Real API money already spent or locked by in-flight calls."""
        return self.balance(API_SPENT) + self.balance(API_RESERVED)

    def api_committed_on(self, day: str) -> int:
        r = self.q("SELECT COALESCE(SUM(CASE WHEN status='reserved' THEN reserved ELSE COALESCE(actual,0) END),0) s "
                   "FROM api_calls WHERE day=?", (day,))
        return r[0]["s"]

    def reserve_api(self, payer: str, model: str, amount_usd: float, purpose: str,
                    hard_cap: int, daily_cap: int, day: str | None = None) -> int:
        """`day` overrides the UTC calendar day only for simulated (fake) spend."""
        amt = to_micros(amount_usd, ceil=True)
        now = _now()
        day = day or now.date().isoformat()
        with self.tx() as c:
            if self.api_committed() + amt > hard_cap:
                raise GlobalCapReached(
                    f"global API cap: committed {usd(self.api_committed()):.4f} + {usd(amt):.4f} "
                    f"> cap {usd(hard_cap):.4f}")
            if self.api_committed_on(day) + amt > daily_cap:
                raise DailyCapReached(f"daily API cap ${usd(daily_cap):.2f} reached for {day}")
            self._transfer(payer, API_RESERVED, amt, "api_reserve", f"{purpose}:{model}")
            cur = c.execute("INSERT INTO api_calls(ts,day,payer,purpose,model,reserved,status) "
                            "VALUES(?,?,?,?,?,?, 'reserved')",
                            (now.isoformat(), day, payer, purpose, model, amt))
            return cur.lastrowid

    def settle_api(self, call_id: int, actual_usd: float | None, input_tokens: int = 0,
                   output_tokens: int = 0, status: str = "ok", note: str = "") -> int:
        """Finalize a reservation. actual_usd=None charges the full reservation
        (used when we cannot know whether the provider billed us)."""
        with self.tx() as c:
            row = c.execute("SELECT * FROM api_calls WHERE id=?", (call_id,)).fetchone()
            if row is None or row["status"] != "reserved":
                raise LedgerError(f"api call {call_id} not in reserved state")
            reserved = row["reserved"]
            actual = reserved if actual_usd is None else to_micros(actual_usd, ceil=True)
            overage = max(0, actual - reserved)
            charged = min(actual, reserved)
            self._transfer(API_RESERVED, API_SPENT, charged, "api_spend", f"call {call_id}")
            self._transfer(API_RESERVED, row["payer"], reserved - charged, "api_refund", f"call {call_id}")
            if overage:
                take = min(overage, self.balance(row["payer"]))
                self._transfer(row["payer"], API_SPENT, take, "api_overage", f"call {call_id}")
                if overage - take:
                    self._transfer(TREASURY, API_SPENT, min(overage - take, self.balance(TREASURY)),
                                   "api_overage", f"call {call_id}")
                note = (note + " OVERAGE").strip()
            c.execute("UPDATE api_calls SET actual=?, input_tokens=?, output_tokens=?, status=?, note=? WHERE id=?",
                      (actual, input_tokens, output_tokens, status, note, call_id))
            return overage

    def recover_stale_reservations(self) -> int:
        """After a crash, in-flight calls may or may not have been billed: charge them in full."""
        rows = self.q("SELECT id FROM api_calls WHERE status='reserved'")
        for r in rows:
            self.settle_api(r["id"], None, status="crash_recovered", note="charged in full after restart")
        return len(rows)

    # --------------------------------------------------------------- integrity
    def verify(self, hard_cap: int | None = None, full: bool = True) -> list[str]:
        problems = []
        total = self.q("SELECT COALESCE(SUM(balance),0) s FROM accounts")[0]["s"]
        if total != 0:
            problems.append(f"double-entry broken: balances sum to {total}")
        neg = self.q("SELECT name, balance FROM accounts WHERE balance < 0 AND name NOT IN (?,?)", EXTERNAL)
        for r in neg:
            problems.append(f"negative balance {r['name']}={usd(r['balance'])}")
        cap = hard_cap if hard_cap is not None else self.meta("api_hard_cap")
        if cap is not None and self.api_committed() > cap:
            problems.append(f"API spend {usd(self.api_committed())} exceeds cap {usd(cap)}")
        if not full:
            return problems
        prev = GENESIS
        for r in self.q("SELECT * FROM txns ORDER BY id"):
            h = hashlib.sha256(f"{prev}|{r['ts']}|{r['step']}|{r['src']}|{r['dst']}|{r['amount']}|"
                               f"{r['kind']}|{r['memo']}".encode()).hexdigest()
            if r["prev_hash"] != prev or r["hash"] != h:
                problems.append(f"hash chain broken at txn {r['id']}")
                break
            prev = r["hash"]
        replay: dict[str, int] = {}
        for r in self.q("SELECT src,dst,amount FROM txns"):
            replay[r["src"]] = replay.get(r["src"], 0) - r["amount"]
            replay[r["dst"]] = replay.get(r["dst"], 0) + r["amount"]
        for r in self.q("SELECT name,balance FROM accounts"):
            if replay.get(r["name"], 0) != r["balance"]:
                problems.append(f"account {r['name']} does not match txn history")
        return problems

    def assert_ok(self, hard_cap: int | None = None, full: bool = True) -> None:
        p = self.verify(hard_cap, full)
        if p:
            raise InvariantViolation("; ".join(p))

    def close(self) -> None:
        with self._lock:
            # fold the WAL into the main file so a plain copy of the .db is complete
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.conn.close()
