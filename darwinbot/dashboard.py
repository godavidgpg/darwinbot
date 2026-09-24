"""Local read-only web dashboard: python -m darwinbot web

Binds to 127.0.0.1 only and opens the ledger database in SQLite read-only
mode, so the page can observe the population but never move money.
"""
from __future__ import annotations

import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import report, safety, strategy as S
from .ledger import API_RESERVED, API_SPENT, FEES, TREASURY, agent_account

INDEX = Path(__file__).with_name("web") / "index.html"


def _connect(db_path: str) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _usd(micros) -> float:
    return round((micros or 0) / 1_000_000, 6)


def build_state(db_path: str, hard_cap_usd: float, daily_cap_usd: float, mode: str) -> dict:
    conn = _connect(db_path)
    try:
        q = lambda sql, a=(): conn.execute(sql, a).fetchall()  # noqa: E731
        meta = {r["key"]: json.loads(r["value"]) for r in q("SELECT key, value FROM meta")}
        bal = {r["name"]: r["balance"] for r in q("SELECT name, balance FROM accounts")}
        prog = {r["key"]: json.loads(r["value"]) for r in q("SELECT key, value FROM progress")}
        last = prog.get("last_date")
        prices = {r["symbol"]: r["close"] for r in q("SELECT symbol, close FROM prices WHERE step=?", (last,))}
        api_by_payer = {r["payer"]: r["s"] for r in
                        q("SELECT payer, COALESCE(SUM(actual),0) s FROM api_calls WHERE status!='reserved' GROUP BY payer")}
        calls_by_payer = {r["payer"]: r["n"] for r in q("SELECT payer, COUNT(*) n FROM api_calls GROUP BY payer")}

        hist: dict[str, list] = {}
        for r in q("SELECT step, agent_id, equity FROM snapshots ORDER BY step"):
            hist.setdefault(r["agent_id"], []).append([r["step"], round(r["equity"], 4)])
        totals: dict[str, float] = {}
        for aid, series in hist.items():
            for step, eq in series:
                totals[step] = totals.get(step, 0.0) + eq

        agents = []
        for r in q("SELECT * FROM agents ORDER BY id"):
            g = json.loads(r["genome"])
            acct = agent_account(r["id"])
            positions = []
            for p in q("SELECT * FROM positions WHERE agent_id=?", (r["id"],)):
                px = prices.get(p["symbol"])
                positions.append({"symbol": p["symbol"], "qty": p["qty"], "avg_price": p["avg_price"],
                                  "price": px, "value": p["qty"] * px if px else None,
                                  "pnl_pct": (px / p["avg_price"] - 1) if px else None})
            cash = _usd(bal.get(acct, 0))
            equity = cash + sum(p["value"] or 0 for p in positions)
            st = json.loads(r["strategy"]) if r["strategy"] else None
            strat = None
            if st:
                spec = st["spec"]
                try:
                    rule = S.parse(spec, g["universe"]).describe()
                except S.InvalidStrategy:
                    rule = ""
                adopted = q("SELECT step FROM hypotheses WHERE id=?", (st.get("hyp_id"),))
                strat = {"hypothesis": spec.get("hypothesis", ""), "rationale": spec.get("rationale", ""),
                         "symbol": spec.get("symbol"), "rule": rule,
                         "adopted_on": adopted[0]["step"] if adopted else None,
                         "equity_at_adoption": st.get("equity_at_adoption")}
            hyps = q("SELECT COUNT(*) n, COALESCE(SUM(adopted),0) a FROM hypotheses WHERE agent_id=?", (r["id"],))[0]
            agents.append({
                "id": r["id"], "parent": r["parent_id"], "generation": r["generation"], "status": r["status"],
                "born": r["born_step"], "died": r["died_step"], "death_reason": r["death_reason"],
                "model": g["model"], "effort": g["effort"], "style": g["style"], "doctrine": g["doctrine"],
                "universe": g["universe"], "risk_appetite": g["risk_appetite"],
                "endowment": _usd(r["endowment"]),
                "equity": round(equity, 6) if r["status"] == "alive" else 0.0, "cash": cash,
                "api_spent": _usd(api_by_payer.get(acct)), "api_calls": calls_by_payer.get(acct, 0),
                "children": r["children"], "days_alive": r["steps_alive"],
                "next_think_in": r["think_countdown"],
                "hypotheses_tried": hyps["n"], "hypotheses_adopted": hyps["a"],
                "strategy": strat, "positions": positions, "history": hist.get(r["id"], [])[-400:],
            })

        hypotheses = []
        for h in q("SELECT * FROM hypotheses ORDER BY id DESC LIMIT 40"):
            spec = json.loads(h["spec"]) if h["spec"] else {}
            m = json.loads(h["metrics"]) if h["metrics"] else {}
            hypotheses.append({"step": h["step"], "agent": h["agent_id"], "adopted": bool(h["adopted"]),
                               "hypothesis": spec.get("hypothesis", ""), "symbol": spec.get("symbol"),
                               "rule": m.get("rule"), "verdict": h["verdict"],
                               "sharpe_oos": m.get("sharpe_oos"), "pvalue": m.get("mc_pvalue")})
        events = [{"step": e["step"], "kind": e["kind"], "agent": e["agent_id"], "detail": json.loads(e["detail"] or "{}")}
                  for e in q("SELECT * FROM events WHERE kind!='allocation' ORDER BY id DESC LIMIT 60")]

        hard_cap = min(meta.get("api_hard_cap", 0), int(hard_cap_usd * 1_000_000))
        alive = [a for a in agents if a["status"] == "alive"]
        system_equity = sum(a["equity"] for a in alive) + _usd(bal.get(TREASURY))
        exposure: dict[str, float] = {}
        for a in alive:
            for p in a["positions"]:
                exposure[p["symbol"]] = exposure.get(p["symbol"], 0.0) + (p["value"] or 0.0)
        styles: dict[str, int] = {}
        for a in alive:
            styles[a["style"]] = styles.get(a["style"], 0) + 1
        crowded = sum(1 for h in q("SELECT verdict FROM hypotheses WHERE verdict LIKE 'crowded%'"))
        return {
            "mode": mode, "last_date": last, "kill_switch": safety.kill_switch_engaged(), "symbols": sorted(prices),
            "budget": _usd(meta.get("total_budget")), "api_hard_cap": _usd(hard_cap),
            "api_daily_cap": daily_cap_usd, "api_spent": _usd(bal.get(API_SPENT)),
            "api_in_flight": _usd(bal.get(API_RESERVED)), "treasury": _usd(bal.get(TREASURY)),
            "fees": _usd(bal.get(FEES)), "agents_equity": round(sum(a["equity"] for a in alive), 6),
            "alive": len(alive), "dead": len(agents) - len(alive),
            "total_history": [[s, round(v, 4)] for s, v in sorted(totals.items())][-2000:],
            "agents": agents, "hypotheses": hypotheses, "events": events,
            "portfolio": {"exposure": {s: v / system_equity for s, v in sorted(exposure.items(), key=lambda x: -x[1])}
                          if system_equity else {},
                          "cash_share": 1 - sum(exposure.values()) / system_equity if system_equity else 1,
                          "styles": styles, "crowded_rejections": crowded},
            "benchmark": report.benchmark_data(q, _usd(meta.get("total_budget")), _usd(bal.get(API_SPENT))),
        }
    finally:
        conn.close()


def write_snapshot(db_path: str, hard_cap_usd: float, daily_cap_usd: float, mode: str, out: str) -> None:
    """Self-contained HTML (state embedded) for viewing results produced on another machine."""
    from datetime import datetime, timezone
    state = build_state(db_path, hard_cap_usd, daily_cap_usd, mode)
    state["snapshot_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = json.dumps(state).replace("</", "<\\/")
    html = INDEX.read_text(encoding="utf-8").replace(
        "<script>", f"<script>window.__STATE__ = {payload};</script>\n<script>", 1)
    Path(out).write_text(html, encoding="utf-8")


def serve(db_path: str, hard_cap_usd: float, daily_cap_usd: float, mode: str,
          port: int = 8765, open_browser: bool = True) -> None:
    if not Path(db_path).exists():
        raise SystemExit(f"no database at {db_path} yet; run the bot first")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                        "script-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                try:
                    body = json.dumps(build_state(db_path, hard_cap_usd, daily_cap_usd, mode)).encode()
                    self._send(200, body, "application/json")
                except sqlite3.Error as e:
                    self._send(503, json.dumps({"error": str(e)}).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"dashboard: {url}  (read-only, local only; Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
