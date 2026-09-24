"""CLI: python -m darwinbot <command>"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from . import allocator, config as C, orchestrator, report, safety
from .ledger import Ledger, usd


def _cfg(args) -> C.Config:
    cfg = C.load(args.config)
    if getattr(args, "fake", False) and cfg.db_path == C.Config.db_path:
        cfg = replace(cfg, db_path="data/darwin_fake.db")
    if getattr(args, "db", None):
        cfg = replace(cfg, db_path=args.db)
    return cfg


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(prog="darwinbot", description="Evolutionary survival trading agents on Claude")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create config.yaml from the example")
    for name, hlp in (("plan", "show how many founders the budget supports (no API calls)"),
                      ("run", "run the survival loop"), ("status", "population and spend"),
                      ("verify", "audit ledger invariants and hash chain"),
                      ("benchmark", "compare results with buy-and-hold over the same period"),
                      ("web", "local read-only dashboard in the browser"),
                      ("snapshot", "write a self-contained dashboard HTML file")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--fake", action="store_true", help="use the offline fake LLM and data/darwin_fake.db")
        sp.add_argument("--db", help="override db_path")
        if name == "run":
            sp.add_argument("--steps", type=int, help="process at most this many bars")
        if name == "snapshot":
            sp.add_argument("--out", default="snapshot.html")
        if name == "web":
            sp.add_argument("--port", type=int, default=8765)
            sp.add_argument("--no-browser", action="store_true")
    wp = sub.add_parser("windows", help="rolling-window backtests: how often would a start at a random time lose?")
    wp.add_argument("--windows", type=int, default=8)
    wp.add_argument("--length", type=int, default=250, help="bars per window (250 = ~1 year)")
    wp.add_argument("--stride", type=int, default=125, help="bars between window ends")
    wp.add_argument("--parallel", type=int, default=2)
    wp.add_argument("--tag", default=None, help="name for the window databases (default: fake/real)")
    wp.add_argument("--fake", action="store_true")
    for name, hlp in (("upbit-check", "verify Upbit keys, permissions and IP allow-list with a test order"),
                      ("upbit-sync", "trade the Upbit account toward the paper book (test orders unless --live)"),
                      ("arm-live", "allow real Upbit orders up to a KRW capital cap (typed confirmation)"),
                      ("disarm-live", "forbid real Upbit orders again")):
        up = sub.add_parser(name, help=hlp)
        up.add_argument("--db", help="override db_path")
        if name == "upbit-sync":
            up.add_argument("--live", action="store_true", help="send real orders (requires arm-live)")
        if name == "arm-live":
            up.add_argument("--capital-krw", type=int, required=True)
            up.add_argument("--confirm", required=True)
    sub.add_parser("stop", help="engage the kill switch (creates ./STOP)")
    sub.add_parser("resume", help="remove the kill switch")
    tp = sub.add_parser("topup", help="deliberately add budget (requires typed confirmation)")
    tp.add_argument("--amount", type=float, required=True)
    tp.add_argument("--api-cap-increase", type=float, required=True)
    tp.add_argument("--confirm", required=True)
    tp.add_argument("--db")
    args = p.parse_args(argv)

    if args.cmd == "init":
        if Path("config.yaml").exists():
            print("config.yaml already exists; not overwriting")
        else:
            shutil.copy("config.example.yaml", "config.yaml")
            print("created config.yaml - review the budget section before running")
        return 0
    if args.cmd == "stop":
        safety.engage_kill_switch("operator stop")
        print("kill switch engaged; running loops halt before their next API call")
        return 0
    if args.cmd == "resume":
        safety.KILL_SWITCH.unlink(missing_ok=True)
        print("kill switch removed")
        return 0

    cfg = _cfg(args)
    if args.cmd == "topup":
        expected = f"I ACCEPT EXTRA SPEND OF {args.api_cap_increase:g} USD"
        if args.confirm != expected:
            print(f'refused. To proceed pass exactly: --confirm "{expected}"')
            return 2
        led = Ledger(args.db or cfg.db_path)
        led.topup(args.amount, args.api_cap_increase)
        print(f"budget +${args.amount:g}, API cap +${args.api_cap_increase:g}. "
              f"Remember to raise api_hard_cap_usd in config.yaml too (the lower of the two applies).")
        return 0
    if args.cmd == "plan":
        led = orchestrator.open_ledger(cfg)
        pl = allocator.plan(cfg, led, None, random.Random(cfg.seed))
        print("deterministic plan (the LLM allocator may choose any N in the feasible range):\n" + pl.table())
        return 0
    if args.cmd == "run":
        orchestrator.run(cfg, fake=args.fake, max_steps=args.steps)
        return 0
    if args.cmd == "windows":
        from . import windows
        tag = args.tag or ("fake" if args.fake else "real")
        res = windows.run_windows(cfg, tag, args.windows, args.length, args.stride, args.fake, args.parallel)
        print(windows.summarize(res, f"{tag} ({'random hypotheses' if args.fake else 'LLM'})"))
        return 0
    if args.cmd == "web":
        from . import dashboard
        dashboard.serve(cfg.db_path, cfg.api_hard_cap_usd, cfg.api_daily_cap_usd, cfg.mode,
                        port=args.port, open_browser=not args.no_browser)
        return 0

    if args.cmd in ("upbit-check", "upbit-sync", "arm-live", "disarm-live"):
        return _upbit(args, cfg)

    if args.cmd == "snapshot":
        from . import dashboard
        if not Path(cfg.db_path).exists():
            print(f"no ledger at {cfg.db_path} yet")
            return 1
        dashboard.write_snapshot(cfg.db_path, cfg.api_hard_cap_usd, cfg.api_daily_cap_usd, cfg.mode, args.out)
        print(f"wrote {args.out} (open it in any browser; no server needed)")
        return 0

    if not Path(cfg.db_path).exists():
        print(f"no ledger at {cfg.db_path} yet")
        return 1
    led = Ledger(cfg.db_path)
    try:
        if not led.initialized:
            print(f"no ledger at {cfg.db_path} yet")
            return 1
        if args.cmd == "status":
            print(report.spend(led, cfg) + "\n\n" + report.population(led))
        elif args.cmd == "benchmark":
            print(report.benchmark(led))
        elif args.cmd == "verify":
            hard, _ = led.effective_caps(cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
            problems = led.verify(hard)
            print("ledger OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
            print(f"API committed ${usd(led.api_committed()):.6f} of cap ${usd(hard):.6f}")
            return 1 if problems else 0
        return 0
    finally:
        led.close()


def _upbit(args, cfg: C.Config) -> int:
    from . import upbit
    client = upbit.Upbit(safety._read_key("UPBIT_ACCESS_KEY"), safety._read_key("UPBIT_SECRET_KEY"))
    if args.cmd == "upbit-check":
        listed = client.krw_markets()
        coins = [f"KRW-{s.split('-')[0]}" for s in cfg.universe]
        print("listed on Upbit KRW:", {m: m in listed for m in coins})
        if not client.access:
            print("no UPBIT_ACCESS_KEY / UPBIT_SECRET_KEY in .env: public checks only")
            return 0
        bal = client.balances()
        print("balances:", {k: v for k, v in bal.items() if v})
        out = client.order("KRW-BTC", "bid", krw=upbit.MIN_ORDER_KRW, test=True)
        print(f"test order OK (not executed): {out.get('side')} {out.get('market')} state={out.get('state')}")
        return 0
    led = Ledger(cfg.db_path)
    try:
        if args.cmd == "arm-live":
            expected = f"I ACCEPT REAL LOSSES UP TO {args.capital_krw} KRW"
            if args.confirm != expected:
                print(f'refused. To proceed pass exactly: --confirm "{expected}"')
                return 2
            led.set_meta("live_capital_krw", args.capital_krw)
            print(f"real Upbit orders armed; the bot will never deploy more than {args.capital_krw:,} KRW")
        elif args.cmd == "disarm-live":
            led.set_meta("live_capital_krw", 0)
            print("real Upbit orders disarmed")
        else:
            upbit.sync(led, client, cfg.universe, live=args.live)
        return 0
    finally:
        led.close()


if __name__ == "__main__":
    raise SystemExit(main())
