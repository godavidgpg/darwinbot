"""Money-safety, evolution and no-lookahead tests. Run: python -m unittest -v"""
from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

os.environ.pop("ANTHROPIC_API_KEY", None)

from darwinbot import allocator, backtest, config as C, evolution, genome as G, orchestrator, pricing, safety  # noqa: E402
from darwinbot import strategy as S  # noqa: E402
from darwinbot.agent import Context  # noqa: E402
from darwinbot.broker import PaperBroker  # noqa: E402
from darwinbot.ledger import (API_SPENT, TREASURY, InvariantViolation, Ledger, SpendCapReached,  # noqa: E402
                              agent_account, usd)
from darwinbot.llm_gateway import LLMGateway  # noqa: E402
from darwinbot import market as M  # noqa: E402

import anthropic  # noqa: E402


class StubClient:
    """Mimics anthropic.Anthropic().messages.create for the real (non-fake) gateway path."""

    def __init__(self, behaviour):
        self.calls = 0
        self.behaviour = behaviour
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        self.last = kw
        return self.behaviour(kw)


def ok_response(in_tok=1000, out_tok=500, text='{"a": 1}', stop="end_turn"):
    return SimpleNamespace(usage=SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok,
                                                 cache_creation_input_tokens=0, cache_read_input_tokens=0),
                           stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        self.cfg = replace(C.Config(), db_path=str(Path(self.tmp.name) / "t.db"), replay_steps=120,
                           warmup_bars=260, max_parallel_llm=1, min_agent_endowment_usd=1.0).validate()

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def ledger(self, cfg=None):
        return orchestrator.open_ledger(cfg or self.cfg)


class TestSpendCaps(Base):
    def gw(self, led, behaviour, cfg=None):
        return LLMGateway(cfg or self.cfg, led, client=StubClient(behaviour))

    def call(self, gw, payer=TREASURY, model="claude-haiku-4-5", max_tokens=2000):
        return gw.call_json(payer=payer, purpose="test", model=model, system="s", user="u", schema={},
                            max_tokens=max_tokens)

    def test_reservation_bounds_actual_cost(self):
        led = self.ledger()
        gw = self.gw(led, lambda kw: ok_response())
        self.assertEqual(self.call(gw), {"a": 1})
        row = led.q("SELECT * FROM api_calls")[0]
        self.assertLessEqual(row["actual"], row["reserved"])
        self.assertAlmostEqual(led.balance_usd(API_SPENT), pricing.actual_cost("claude-haiku-4-5", 1000, 500), 5)
        led.assert_ok()

    def test_global_cap_blocks_before_sending(self):
        cfg = replace(self.cfg, total_budget_usd=1.0, api_hard_cap_usd=0.05, api_daily_cap_usd=0.05).validate()
        led = self.ledger(cfg)
        client = StubClient(lambda kw: ok_response(in_tok=100, out_tok=100))
        gw = LLMGateway(cfg, led, client=client)
        sent = 0
        with self.assertRaises(SpendCapReached):
            for _ in range(100):
                self.call(gw)
                sent += 1
        self.assertEqual(client.calls, sent)          # the refused call never reached the API
        self.assertLessEqual(led.api_committed(), led.meta("api_hard_cap"))
        led.assert_ok()

    def test_config_cannot_raise_frozen_cap(self):
        led = self.ledger()
        bigger = replace(self.cfg, total_budget_usd=1000, api_hard_cap_usd=1000, api_daily_cap_usd=1000)
        hard, _ = led.effective_caps(bigger.api_hard_cap_usd, bigger.api_daily_cap_usd)
        self.assertEqual(usd(hard), self.cfg.api_hard_cap_usd)

    def test_timeout_is_charged_in_full(self):
        led = self.ledger()

        def boom(kw):
            raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://api.anthropic.com"))
        gw = self.gw(led, boom)
        self.assertIsNone(self.call(gw))
        row = led.q("SELECT * FROM api_calls")[0]
        self.assertEqual(row["actual"], row["reserved"])
        self.assertEqual(row["status"], "connection_error")

    def test_4xx_is_refunded(self):
        led = self.ledger()

        def bad(kw):
            req = httpx.Request("POST", "https://api.anthropic.com")
            raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)
        gw = self.gw(led, bad)
        before = led.balance(TREASURY)
        self.assertIsNone(self.call(gw))
        self.assertEqual(led.balance(TREASURY), before)

    def test_overage_trips_kill_switch(self):
        led = self.ledger()
        gw = self.gw(led, lambda kw: ok_response(in_tok=10_000_000, out_tok=0))
        with self.assertRaises(safety.Halt):
            self.call(gw)
        self.assertTrue(safety.kill_switch_engaged())
        with self.assertRaises(safety.Halt):
            self.call(gw)                               # nothing more goes out
        led.assert_ok(hard_cap=10**12)

    def test_crash_recovery_charges_in_flight_calls(self):
        led = self.ledger()
        cid = led.reserve_api(TREASURY, "claude-haiku-4-5", 0.2, "x", led.meta("api_hard_cap"), led.meta("api_daily_cap"))
        led.close()
        led = self.ledger()
        self.assertEqual(led.recover_stale_reservations(), 1)
        self.assertEqual(led.q("SELECT actual FROM api_calls WHERE id=?", (cid,))[0]["actual"], 200_000)

    def test_no_tools_and_no_retries(self):
        led = self.ledger()
        client = StubClient(lambda kw: ok_response())
        gw = LLMGateway(self.cfg, led, client=client)
        self.call(gw, model="claude-opus-5", max_tokens=10**6)
        self.assertNotIn("tools", client.last)
        self.assertLessEqual(client.last["max_tokens"], self.cfg.max_tokens_cap)
        self.assertEqual(client.last["thinking"], {"type": "adaptive"})

    def test_disallowed_model_rejected(self):
        led = self.ledger()
        cfg = replace(self.cfg, allowed_models=("claude-haiku-4-5",), default_model="claude-haiku-4-5").validate()
        gw = LLMGateway(cfg, led, client=StubClient(lambda kw: ok_response()))
        with self.assertRaises(ValueError):
            self.call(gw, model="claude-opus-5")

    def test_hash_chain_detects_tampering(self):
        led = self.ledger()
        led.transfer(TREASURY, agent_account("x"), 1.0, "t")
        led.conn.execute("UPDATE txns SET amount=amount+1 WHERE id=2")
        led.conn.execute("UPDATE accounts SET balance=balance+1 WHERE name=?", (agent_account("x"),))
        led.conn.execute("UPDATE accounts SET balance=balance-1 WHERE name=?", (TREASURY,))
        with self.assertRaises(InvariantViolation):
            led.assert_ok()

    def test_admin_key_and_key_in_config_refused(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-admin01-abcdefghijk"
        try:
            with self.assertRaises(safety.Halt):
                safety.load_api_key()
        finally:
            os.environ.pop("ANTHROPIC_API_KEY")
        Path("c.yaml").write_text("api_key: sk-ant-xxx\n")
        with self.assertRaises(ValueError):
            C.load("c.yaml")

    def test_invalid_budget_config(self):
        with self.assertRaises(ValueError):
            replace(C.Config(), api_hard_cap_usd=100, total_budget_usd=10).validate()


class TestGemini(Base):
    def gw(self, handler):
        from darwinbot.gemini import GeminiClient
        cfg = replace(self.cfg, allowed_models=("gemini-3.1-flash-lite",),
                      default_model="gemini-3.1-flash-lite").validate()
        led = self.ledger(cfg)
        self.seen = []

        def h(req):
            self.seen.append(json.loads(req.content))
            self.headers = req.headers
            return handler(req, len(self.seen))
        client = GeminiClient("AIza-test-key-000000000000000", 10, transport=httpx.MockTransport(h),
                              rate_limit_waits=(0.0,))
        return led, LLMGateway(cfg, led, gemini_client=client)

    def call(self, gw):
        return gw.call_json(payer=TREASURY, purpose="t", model="gemini-3.1-flash-lite", system="s", user="u",
                            schema={"type": "object", "additionalProperties": False, "properties": {}},
                            max_tokens=4000)

    @staticmethod
    def ok(text='{"a": 1}', finish="STOP"):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]},
                                                         "finishReason": finish}],
                                         "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 300,
                                                           "thoughtsTokenCount": 200}})

    def test_request_shape_and_shadow_cost(self):
        led, gw = self.gw(lambda req, n: self.ok())
        self.assertEqual(self.call(gw), {"a": 1})
        body = self.seen[0]
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("responseJsonSchema", body["generationConfig"])
        self.assertEqual(self.headers["x-goog-api-key"], "AIza-test-key-000000000000000")
        self.assertAlmostEqual(led.balance_usd(API_SPENT), pricing.actual_cost("gemini-3.1-flash-lite", 1000, 500), 6)
        led.assert_ok()

    def test_schema_fallback_and_rate_limit_retry_are_free(self):
        def h(req, n):
            if n == 1:
                return httpx.Response(400, text='Invalid JSON payload: Unknown name "responseJsonSchema"')
            if n == 2:
                return httpx.Response(429, text="quota")
            return self.ok()
        led, gw = self.gw(h)
        self.assertEqual(self.call(gw), {"a": 1})
        self.assertNotIn("additionalProperties", json.dumps(self.seen[-1]["generationConfig"]["responseSchema"]))
        self.assertEqual(len(led.q("SELECT id FROM api_calls")), 1)

    def test_truncated_or_bad_key(self):
        led, gw = self.gw(lambda req, n: self.ok(finish="MAX_TOKENS"))
        self.assertIsNone(self.call(gw))
        led2, gw2 = self.gw(lambda req, n: httpx.Response(403, text="API key not valid AIzaSyXXXXXXXXXXXXXXXXXXXXXXXX"))
        with self.assertRaises(safety.Halt):
            self.call(gw2)
        self.assertNotIn("AIzaSy", led2.q("SELECT note FROM api_calls")[0]["note"])


class TestUpbit(Base):
    """A fake Upbit: records every call so the tests can prove what would reach the real exchange."""

    def fake(self, krw=200_000.0, btc=0.5):
        from darwinbot import upbit
        self.calls = []
        prices = {"KRW-BTC": 100_000_000.0, "KRW-ETH": 4_000_000.0}

        def h(req):
            path = req.url.path.removeprefix("/v1")
            self.calls.append((req.method, path, req.headers.get("authorization", "")))
            if path == "/market/all":
                return httpx.Response(200, json=[{"market": m} for m in prices])
            if path == "/ticker":
                return httpx.Response(200, json=[{"market": m, "trade_price": p} for m, p in prices.items()])
            if path == "/accounts":
                return httpx.Response(200, json=[{"currency": "KRW", "balance": str(krw)},
                                                 {"currency": "BTC", "balance": str(btc)}])
            if path in ("/orders", "/orders/test"):
                return httpx.Response(201, json={"uuid": "u1", "state": "wait"})
            if path == "/order":
                return httpx.Response(200, json={"uuid": "u1", "state": "done", "executed_volume": "0.0004"})
            return httpx.Response(404)
        return upbit.Upbit("ak", "sk", transport=httpx.MockTransport(h))

    def book(self, weight_btc):
        led = self.ledger()
        with led.tx() as c:
            c.execute("INSERT INTO agents(id,generation,genome,status,endowment,basis) VALUES('a1',0,'{}','alive',1,1)")
            c.execute("INSERT INTO positions VALUES('a1','BTC-USD',?,1.0,0)", (weight_btc * 100,))
            c.execute("INSERT INTO snapshots VALUES('d','a1',100,0)")
            c.execute("INSERT INTO prices VALUES('d','BTC-USD',1.0)")
        led.set_progress("last_date", "d")
        return led

    def test_jwt_matches_upbit_spec(self):
        import base64
        import hashlib
        import hmac
        from darwinbot import upbit
        tok = upbit.jwt_token("ak", "sk", "market=KRW-BTC&side=bid")
        head, body, sig = tok.split(".")
        pad = lambda s: s + "=" * (-len(s) % 4)  # noqa: E731
        self.assertEqual(json.loads(base64.urlsafe_b64decode(pad(head)))["alg"], "HS512")
        payload = json.loads(base64.urlsafe_b64decode(pad(body)))
        self.assertEqual(payload["query_hash"], hashlib.sha512(b"market=KRW-BTC&side=bid").hexdigest())
        good = hmac.new(b"sk", f"{head}.{body}".encode(), hashlib.sha512).digest()
        self.assertEqual(base64.urlsafe_b64decode(pad(sig)), good)

    def test_plan_respects_minimum_capital_and_own_coins(self):
        from darwinbot import upbit
        p = {"KRW-BTC": 100_000_000.0, "KRW-ETH": 4_000_000.0}
        # nothing bought by the bot yet: a big BTC balance that is not the bot's is never sold
        orders = upbit.plan({"KRW-BTC": 0.0}, {"KRW-BTC": 0.0}, 200_000, p, 100_000)
        self.assertEqual(orders, [])
        orders = upbit.plan({"KRW-BTC": 0.9, "KRW-ETH": 0.02}, {}, 200_000, p, 100_000)
        self.assertEqual([(m, s) for m, s, _ in orders], [("KRW-BTC", "bid")])     # ETH 2,000 KRW < minimum
        self.assertLessEqual(sum(v for _, _, v in orders), 100_000)
        sells = upbit.plan({}, {"KRW-BTC": 0.0008}, 0, p, 100_000)
        self.assertEqual(sells, [("KRW-BTC", "ask", 80_000.0)])

    def test_dry_run_never_reaches_real_orders_and_live_needs_arming(self):
        from darwinbot import upbit
        client, led = self.fake(), self.book(0.5)
        upbit.sync(led, client, ["BTC-USD", "ETH-USD"], live=False, log=lambda *_: None)
        self.assertIn(("POST", "/orders/test"), [(m, p) for m, p, _ in self.calls])
        self.assertNotIn(("POST", "/orders"), [(m, p) for m, p, _ in self.calls])
        self.assertTrue(all(a.startswith("Bearer ") for m, p, a in self.calls if p in ("/accounts", "/orders/test")))
        with self.assertRaises(safety.Halt):
            upbit.sync(led, client, ["BTC-USD", "ETH-USD"], live=True, log=lambda *_: None)

    def test_armed_live_order_is_capped_and_recorded(self):
        from darwinbot import upbit
        client, led = self.fake(), self.book(1.0)
        led.set_meta("live_capital_krw", 50_000)
        upbit.sync(led, client, ["BTC-USD", "ETH-USD"], live=True, log=lambda *_: None)
        row = led.q("SELECT * FROM live_orders")[0]
        self.assertEqual((row["side"], row["test"]), ("bid", 0))
        self.assertLessEqual(row["krw"], 50_000)
        self.assertAlmostEqual(led.q("SELECT qty FROM live_holdings")[0]["qty"], 0.0004)


class TestDSL(unittest.TestCase):
    def test_rejects_symbols_outside_universe_and_unknown_features(self):
        base = {"symbol": "SPY", "entry_conditions": [{"left_kind": "close", "left_window": 1, "op": "gt",
                                                       "right_kind": "sma", "right_window": 20, "right_value": 0}]}
        S.parse(base, ["SPY"])
        with self.assertRaises(S.InvalidStrategy):
            S.parse(base | {"symbol": "TSLA"}, ["SPY"])
        bad = json.loads(json.dumps(base))
        bad["entry_conditions"][0]["left_kind"] = "__import__('os')"
        with self.assertRaises(S.InvalidStrategy):
            S.parse(bad, ["SPY"])

    def test_numbers_clamped(self):
        spec = S.parse({"symbol": "SPY", "position_pct": 50, "stop_loss_pct": -1, "max_holding_bars": 10**9,
                        "entry_conditions": [{"left_kind": "rsi", "left_window": 99999, "op": "lt",
                                              "right_kind": "const", "right_window": 1, "right_value": 30}]}, ["SPY"])
        self.assertEqual(spec.position_pct, 1.0)
        self.assertEqual(spec.stop_loss_pct, 0.005)
        self.assertEqual(spec.entry_conditions[0].left_window, S.MAX_WINDOW)

    def test_no_lookahead(self):
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
        for kind in S.KINDS[:-1]:
            spec = S.parse({"symbol": "X", "entry_conditions": [
                {"left_kind": kind, "left_window": 14, "op": "gt", "right_kind": "sma", "right_window": 30,
                 "right_value": 0}]}, ["X"])
            short, _ = S.signals(spec, close[:300])
            full, _ = S.signals(spec, close)
            np.testing.assert_array_equal(short, full[:300], err_msg=kind)

    def test_backtest_gate_rejects_noise(self):
        rng = np.random.default_rng(1)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
        spec = S.parse({"symbol": "X", "entry_conditions": [
            {"left_kind": "rsi", "left_window": 3, "op": "lt", "right_kind": "const", "right_window": 1,
             "right_value": 50}]}, ["X"])
        v = backtest.evaluate(spec, close, cost_rate=0.0003, min_sharpe=0.5, max_pvalue=0.05)
        self.assertFalse(v.passed)


class TestBroker(Base):
    def test_full_allocation_buy_fills(self):
        led = self.ledger()
        b = PaperBroker(led, self.cfg)
        led.transfer(TREASURY, agent_account("x"), 20.0, "t")
        b.set_target("x", "SPY", 1.0, {"SPY": 60.5854283615554}, 0, "d")
        self.assertIn("SPY", b.positions("x"))
        self.assertGreaterEqual(b.cash("x"), 0)
        led.assert_ok()


class TestGenome(unittest.TestCase):
    def test_llm_cannot_escape_bounds(self):
        cfg = C.Config().validate()
        g = G.from_dict({"model": "claude-some-expensive-model", "max_tokens": 10**7, "risk_appetite": 50,
                         "universe": ["SPY", "BTC-USD"], "memory_size": 500, "doctrine": "x" * 5000,
                         "style": "yolo"}, cfg)
        self.assertIn(g.model, cfg.allowed_models)
        self.assertLessEqual(g.max_tokens, cfg.max_tokens_cap)
        self.assertEqual(g.risk_appetite, 1.0)
        self.assertEqual(g.universe, ("SPY",))
        self.assertEqual(g.memory_size, G.BOUNDS["memory_size"][1])
        self.assertEqual(len(g.doctrine), 400)
        self.assertIn(g.style, C.STYLES)


class TestEvolution(Base):
    def ctx(self, cfg=None):
        cfg = cfg or self.cfg
        led = self.ledger(cfg)
        gw = LLMGateway(cfg, led, fake=True)
        return Context(cfg, led, PaperBroker(led, cfg), gw, M.synthetic(cfg), random.Random(0))

    def test_allocator_clamps_llm_choice(self):
        ctx = self.ctx()
        gw = LLMGateway(self.cfg, ctx.ledger, client=StubClient(
            lambda kw: ok_response(text=json.dumps({"n_agents": 999, "rationale": "greedy", "founders": []}))))
        p = allocator.plan(self.cfg, ctx.ledger, gw, random.Random(0))
        self.assertLessEqual(p.n, p.n_max)
        self.assertLessEqual(p.n * p.endowment_usd, ctx.ledger.balance_usd(TREASURY) + 1e-6)

    def test_death_returns_estate_to_treasury(self):
        ctx = self.ctx()
        t = self.cfg.warmup_bars
        prices = ctx.market.prices_at(t)
        g = G.random_genome(self.cfg, ctx.rng)
        poor = evolution.spawn(ctx, g, None, 0, 10.0, TREASURY, t, "test")
        rich = evolution.spawn(ctx, g, None, 0, 10.0, TREASURY, t, "test")
        ctx.ledger.transfer(poor.account, TREASURY, 6.0, "loss")         # 4 < half of 10: dies
        before = ctx.ledger.balance_usd(TREASURY)
        survivors = evolution.deaths(ctx, [poor, rich], t, prices)
        self.assertEqual([a.id for a in survivors], [rich.id])
        self.assertAlmostEqual(ctx.ledger.balance_usd(TREASURY), before + 4.0, places=6)
        ctx.ledger.assert_ok()

    def test_seed_rules_are_valid_and_free(self):
        from darwinbot import seeds
        rng = random.Random(3)
        uni = ["BTC-USD", "ETH-USD"]
        close = 100 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.0005, 0.03, 700)))
        for profile in seeds.TEMPLATES:
            for _ in range(5):
                for c in seeds.sample(rng, uni, 4, profile):
                    for v in (c, seeds.jitter(c, rng), seeds.aggressive(c, close, 0.0015),
                              seeds.defensive(c, close, 0.0015)):
                        S.parse(v, uni)
        base = seeds.sample(rng, uni, 1, "balanced")[0]
        agg, dfn = seeds.aggressive(base, close, 0.0015), seeds.defensive(base, close, 0.0015)
        self.assertGreater(agg["position_pct"], dfn["position_pct"])
        self.assertLess(dfn["stop_loss_pct"], base["stop_loss_pct"])
        self.assertIn("aggressive:", agg["hypothesis"])                    # the diagnosis is recorded
        self.assertIn("defensive:", dfn["hypothesis"])
        self.assertGreater(len(dfn["entry_conditions"]) + len(dfn["exit_conditions"]),
                           len(base["entry_conditions"]) + len(base["exit_conditions"]))
        self.assertEqual([seeds.profile_of(r) for r in seeds.RISK_LEVELS], ["aggressive", "balanced", "defensive"])


class TestThinkingEfficiency(Base):
    def ctx_with(self, answer):
        led = self.ledger()
        gw = LLMGateway(self.cfg, led, client=StubClient(lambda kw: ok_response(text=json.dumps(answer))))
        ctx = Context(self.cfg, led, PaperBroker(led, self.cfg), gw, M.synthetic(self.cfg), random.Random(0))
        g = G.from_dict(G.random_genome(self.cfg, ctx.rng).to_dict()
                        | {"model": "claude-haiku-4-5", "min_review_interval": 3, "universe": ["SPY", "QQQ"]}, self.cfg)
        return ctx, evolution.spawn(ctx, g, None, 0, 20.0, TREASURY, self.cfg.warmup_bars, "t")

    @staticmethod
    def cand(symbol="SPY", rsi=30.0):
        return {"hypothesis": "h", "rationale": "r", "symbol": symbol,
                "entry_conditions": [{"left_kind": "rsi", "left_window": 14, "op": "lt", "right_kind": "const",
                                      "right_window": 1, "right_value": rsi}],
                "exit_conditions": [], "position_pct": 0.5, "stop_loss_pct": 0.05, "take_profit_pct": 0.1,
                "max_holding_bars": 20, "next_review_in_steps": 10}

    def test_one_call_many_candidates(self):
        ctx, a = self.ctx_with({"candidates": [self.cand("SPY", 1.0), self.cand("QQQ", 0.5), self.cand("TSLA")]})
        t = self.cfg.warmup_bars
        prices = ctx.market.prices_at(t)
        for _ in range(3):
            a.think_countdown = 0
            a.think(t, prices)
            self.assertEqual(a.think_countdown, 3)                            # rules never trade: retry later
        self.assertEqual(len(ctx.ledger.q("SELECT id FROM api_calls")), 3)
        self.assertEqual(len(ctx.ledger.q("SELECT id FROM hypotheses")), 9)   # 3 per call, incl. invalid one
        self.assertIsNone(a.strategy)

    def test_poor_agent_thinks_with_fewer_tokens(self):
        ctx, a = self.ctx_with({"candidates": []})
        t = self.cfg.warmup_bars
        ctx.ledger.transfer(a.account, TREASURY, 20.0 - 0.03, "drain")
        a.think(t, ctx.market.prices_at(t))
        sent = ctx.gateway._client.last["max_tokens"]
        self.assertLess(sent, a.genome.max_tokens)
        self.assertGreaterEqual(sent, 2048)
        ctx.ledger.assert_ok()

    def test_death_line_uses_real_cost_not_worst_case(self):
        ctx, a = self.ctx_with({"candidates": []})
        self.assertLess(a.typical_thought_cost(), a.thought_cost_bound())
        self.assertEqual(a.death_line(), max(a.typical_thought_cost(), 0.5 * 20.0))


class TestSurvivalMode(TestThinkingEfficiency):
    def setUp(self):
        super().setUp()
        self.cfg = replace(self.cfg, stale_days=5).validate()

    def test_best_idea_is_traded_even_if_not_validated(self):
        ctx, a = self.ctx_with({"candidates": [self.cand("SPY", 45.0), self.cand("QQQ", 1.0)]})
        t = self.cfg.warmup_bars + 50
        a.think(t, ctx.market.prices_at(t))
        self.assertIsNotNone(a.strategy)
        self.assertEqual(a.strategy.symbol, "SPY")            # rsi<1 never trades -> unusable
        self.assertLessEqual(a.active["size"], 1.0)
        verdicts = [r["verdict"] for r in ctx.ledger.q("SELECT verdict FROM hypotheses")]
        self.assertTrue(any(v.startswith("unusable") for v in verdicts))

    def test_idle_cash_is_taxed_into_treasury(self):
        from darwinbot import orchestrator
        ctx, a = self.ctx_with({"candidates": []})
        before_t, before_a = ctx.ledger.balance(TREASURY), ctx.ledger.balance(a.account)
        orchestrator._tax_idle_cash(ctx, [a], self.cfg.warmup_bars)
        paid = before_a - ctx.ledger.balance(a.account)
        self.assertGreater(paid, 0)
        self.assertEqual(ctx.ledger.balance(TREASURY) - before_t, paid)
        self.assertAlmostEqual(paid / 1e6, 20.0 * 0.25 / 252, delta=0.002)
        ctx.ledger.assert_ok()

    def test_agent_wakes_up_on_loss_or_idleness(self):
        ctx, a = self.ctx_with({"candidates": [self.cand("SPY", 45.0)]})
        t = self.cfg.warmup_bars + 50
        prices = ctx.market.prices_at(t)
        a.think(t, prices)
        a.think_countdown = 30
        a.active["idle_days"] = 5
        self.assertIn("not entered a position", a.check_triggers(prices))
        self.assertEqual(a.think_countdown, 0)
        a.think_countdown = 30
        a.active["ref_equity"] = a.equity(prices) / 0.8
        self.assertIn("lost", a.check_triggers(prices))

    def test_death_line_and_cheaper_thinking_when_poor(self):
        ctx, a = self.ctx_with({"candidates": []})
        prices = ctx.market.prices_at(self.cfg.warmup_bars)
        self.assertAlmostEqual(a.death_line(), 10.0, places=6)
        a.genome = G.from_dict(a.genome.to_dict() | {"model": "claude-opus-5"}, self.cfg)
        ctx.ledger.transfer(a.account, TREASURY, 5.0, "loss")      # 20 -> 15 = 75%: low_compute
        self.assertEqual(a.survival_tier(prices), "low_compute")
        self.assertEqual(a._thinking_budget(prices)[0], "claude-haiku-4-5")
        ctx.ledger.transfer(a.account, TREASURY, 6.0, "loss")      # 9 < 10: dies
        self.assertEqual(evolution.deaths(ctx, [a], self.cfg.warmup_bars, prices), [])

    def test_seed_mode_thinks_without_llm(self):
        self.cfg = replace(self.cfg, hypothesis_source="seeds").validate()
        ctx, a = self.ctx_with({"candidates": []})
        t = self.cfg.warmup_bars + 50
        a.think(t, ctx.market.prices_at(t))
        self.assertEqual(ctx.gateway._client.calls, 0)
        self.assertGreater(len(ctx.ledger.q("SELECT id FROM hypotheses")), 0)

    def test_profit_splits_into_two_enhanced_children(self):
        ctx, a = self.ctx_with({"candidates": []})
        t = self.cfg.selection_every * 15
        prices = ctx.market.prices_at(t)
        a.pick(a._parse([self.cand("SPY", 45.0)], "d"), t, prices, "d", crowding=False)
        a.save()
        ctx.ledger.transfer(TREASURY, a.account, 10.0, "gain")           # 20 -> 30: +50%
        total = evolution.load(ctx, a.id).equity(prices)
        agents, kids = evolution.select(ctx, [evolution.load(ctx, a.id)], t, prices)
        self.assertEqual(len(kids), 2)
        self.assertEqual({k.parent_id for k in kids}, {a.id})
        self.assertEqual(ctx.gateway._client.calls, 0)                    # rule-based: no LLM
        self.assertEqual(sorted(round(k.genome.risk_appetite - a.genome.risk_appetite, 2) for k in kids), [-0.1, 0.1])
        spent = usd(ctx.ledger.q("SELECT COALESCE(SUM(actual),0) s FROM api_calls")[0]["s"])
        parent = evolution.load(ctx, a.id)
        self.assertAlmostEqual(parent.equity(prices), 20.0, delta=0.05)  # back to its start money
        self.assertAlmostEqual(kids[0].equity(prices), kids[1].equity(prices), places=4)
        self.assertAlmostEqual(parent.equity(prices) + sum(k.equity(prices) for k in kids) + spent, total, delta=0.01)
        ctx.ledger.assert_ok()

    def test_worst_loser_is_culled_when_population_is_full(self):
        ctx, a = self.ctx_with({"candidates": []})
        self.cfg = ctx.cfg = replace(self.cfg, max_population=3).validate()
        t = self.cfg.selection_every * 15
        prices = ctx.market.prices_at(t)
        loser = evolution.spawn(ctx, a.genome, None, 0, 20.0, TREASURY, t, "t")
        ctx.ledger.transfer(loser.account, TREASURY, 4.0, "loss")
        agents, _ = evolution.select(ctx, [evolution.load(ctx, a.id), evolution.load(ctx, loser.id)], t, prices)
        self.assertEqual([x.id for x in agents], [a.id])
        ctx.ledger.assert_ok()


class TestManager(TestThinkingEfficiency):
    def test_newborns_fill_empty_niches(self):
        from darwinbot import manager
        ctx, a = self.ctx_with({"candidates": []})
        dup = G.from_dict(a.genome.to_dict(), self.cfg)
        placed = manager.assign_niche(ctx, dup)
        self.assertNotEqual(placed.style, a.genome.style)
        batch = [manager.assign_niche(ctx, dup, [a.genome.style] * i) for i in range(3)]
        self.assertTrue(all(b.style != a.genome.style for b in batch))

    def test_duplicate_strategy_rejected_as_crowded(self):
        same = self.cand("SPY", 45.0)
        ctx, a = self.ctx_with({"candidates": [same]})
        t = self.cfg.warmup_bars + 100
        spec = S.parse(same, a.genome.universe)
        b = evolution.spawn(ctx, a.genome, None, 0, 20.0, TREASURY, t, "t")
        b.strategy, b.active = spec, {"spec": spec.to_dict(), "hyp_id": 0, "equity_at_adoption": 20.0}
        b.save()
        corr, who = __import__("darwinbot.manager", fromlist=["x"]).max_overlap(ctx, a.id, spec, t, 400)
        self.assertGreater(corr, 0.99)
        self.assertEqual(who, b.id)

    def test_population_symbol_concentration_cap(self):
        from darwinbot import manager
        cfg = replace(self.cfg, max_symbol_share=0.3).validate()
        self.cfg = cfg
        ctx, a = self.ctx_with({"candidates": []})
        t = cfg.warmup_bars
        prices = ctx.market.prices_at(t)
        b = evolution.spawn(ctx, a.genome, None, 0, 20.0, TREASURY, t, "t")
        ctx.broker.set_target(b.id, "SPY", 1.0, prices, t, "x")
        _, total = manager.exposure_by_symbol(ctx, prices)
        capped = manager.cap_target(ctx, a.id, "SPY", 1.0, prices)
        ctx.broker.set_target(a.id, "SPY", capped, prices, t, "x")
        held, total = manager.exposure_by_symbol(ctx, prices)
        self.assertLessEqual(held["SPY"] / total, 0.3 + 0.03)


class TestFullRun(Base):
    def test_fake_run_conserves_money(self):
        cfg = replace(self.cfg, total_budget_usd=12, api_hard_cap_usd=4, api_daily_cap_usd=4,
                      default_model="claude-haiku-4-5", replay_steps=150).validate()
        orchestrator.run(cfg, fake=True)
        led = Ledger(cfg.db_path)
        led.assert_ok()
        self.assertLessEqual(led.api_committed(), led.meta("api_hard_cap"))
        n_agents = led.q("SELECT COUNT(*) n FROM agents")[0]["n"]
        self.assertGreater(n_agents, 0)
        led.close()
        from darwinbot import dashboard
        st = dashboard.build_state(cfg.db_path, cfg.api_hard_cap_usd, cfg.api_daily_cap_usd, cfg.mode)
        self.assertEqual(len(st["agents"]), n_agents)
        self.assertNotIn(TREASURY, [a["id"] for a in st["agents"]])
        self.assertAlmostEqual(st["total_history"][-1][1], st["agents_equity"] + st["treasury"], places=2)
        dashboard.write_snapshot(cfg.db_path, cfg.api_hard_cap_usd, cfg.api_daily_cap_usd, cfg.mode, "snap.html")
        html = Path("snap.html").read_text(encoding="utf-8")
        self.assertIn("window.__STATE__ = {", html)
        self.assertNotIn("</script><", html.split("window.__STATE__ = ", 1)[1].split(";</script>", 1)[0])

    def test_rolling_windows_are_independent_and_summarised(self):
        from darwinbot import windows
        cfg = replace(self.cfg, default_model="claude-haiku-4-5", use_llm_allocator=False).validate()
        res = windows.run_windows(cfg, "t", n=2, length=40, stride=40, fake=True, parallel=2)
        self.assertEqual(len(res), 2)
        self.assertTrue(all(r["complete"] for r in res))
        self.assertLess(res[1]["end"], res[0]["start"])
        for i in range(2):
            Ledger(str(Path(cfg.db_path).with_name(f"win_t_{i:02d}.db"))).assert_ok()
        self.assertIn("losing windows", windows.summarize(res, "t"))

    def test_replay_pauses_at_cap_and_resumes(self):
        cfg = replace(self.cfg, total_budget_usd=12, api_hard_cap_usd=0.1, api_daily_cap_usd=0.1,
                      default_model="claude-haiku-4-5", use_llm_allocator=False, min_agent_endowment_usd=1.0,
                      runway_thinks=2).validate()
        orchestrator.run(cfg, fake=True)
        led = Ledger(cfg.db_path)
        stopped_at = led.progress("last_t")
        self.assertLess(stopped_at, cfg.warmup_bars + cfg.replay_steps)   # paused early
        self.assertLessEqual(led.api_committed(), led.meta("api_hard_cap"))
        led.close()
        orchestrator.run(cfg, fake=True, max_steps=1)                    # still capped: no new spend
        led = Ledger(cfg.db_path)
        self.assertLessEqual(led.api_committed(), led.meta("api_hard_cap"))
        led.assert_ok()
        led.close()


if __name__ == "__main__":
    unittest.main()
