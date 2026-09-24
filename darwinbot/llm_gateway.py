"""The only code path that talks to the Claude API.

Every request goes through the same sequence:
  kill-switch check -> model allow-list -> max_tokens clamp -> rate limit ->
  reserve worst-case cost in the ledger (fails closed at the caps) ->
  send (no SDK auto-retries, no tools) -> settle the actual cost from `usage`.
Agents never see the API key or the client object.
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections import deque

from . import pricing, safety
from .config import Config
from .ledger import DailyCapReached, Ledger


def _parse(text: str) -> dict | None:
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return
                wait = 60 - (now - self.calls[0]) + 0.05
            time.sleep(max(wait, 0.05))


_LIMITERS: dict[int, RateLimiter] = {}


class LLMGateway:
    def __init__(self, cfg: Config, ledger: Ledger, fake: bool = False, fake_seed: int = 0, client=None,
                 gemini_client=None):
        self.cfg = cfg
        self.ledger = ledger
        self.fake = fake
        self.sim_day: str | None = None  # simulated calendar day for fake-spend daily caps
        self.hard_cap, self.daily_cap = ledger.effective_caps(cfg.api_hard_cap_usd, cfg.api_daily_cap_usd)
        # one limiter per process and rate, so parallel backtest windows share the provider's RPM budget
        self.limiter = _LIMITERS.setdefault(cfg.max_calls_per_minute, RateLimiter(cfg.max_calls_per_minute))
        self._client = client
        self._gemini = None
        self._fake_rng = random.Random(fake_seed)
        self._fake_lock = threading.Lock()
        providers = {pricing.spec(m).provider for m in cfg.allowed_models}
        if not fake and "anthropic" in providers:
            import anthropic  # imported lazily so --fake runs need no key
            self._anthropic = anthropic
            # max_retries=0: an SDK auto-retry after a timeout could be billed twice
            # against a single reservation.
            self._client = client or anthropic.Anthropic(api_key=safety.load_api_key(), max_retries=0,
                                                         timeout=cfg.llm_timeout_s)
        if not fake and "google" in providers:
            from .gemini import GeminiClient
            self._gemini = gemini_client or GeminiClient(safety.load_gemini_key(), cfg.llm_timeout_s)

    def reservation_for(self, model: str, prompt_text: str, max_tokens: int) -> float:
        return pricing.worst_case_cost(model, prompt_text, self._clamp_tokens(max_tokens))

    def _clamp_tokens(self, max_tokens: int) -> int:
        return int(max(1024, min(max_tokens, self.cfg.max_tokens_cap)))

    def call_json(self, *, payer: str, purpose: str, model: str, system: str, user: str,
                  schema: dict, max_tokens: int, effort: str = "medium") -> dict | None:
        """Returns the parsed JSON object, or None if the model refused/truncated.

        Raises ledger.SpendCapReached / ledger.InsufficientFunds when the call
        cannot be afforded; nothing is sent in that case.
        """
        safety.check_kill_switch()
        if model not in self.cfg.allowed_models:
            raise ValueError(f"model {model} not in allowed_models")
        max_tokens = self._clamp_tokens(max_tokens)
        reserve = pricing.worst_case_cost(model, system + user + json.dumps(schema), max_tokens)
        call_id = self.ledger.reserve_api(payer, model, reserve, purpose, self.hard_cap, self.daily_cap,
                                          day=self.sim_day if self.fake else None)
        if self.fake:
            return self._fake_call(call_id, purpose, model, system + user, max_tokens)
        self.limiter.acquire()
        if pricing.spec(model).provider == "google":
            return self._call_gemini(call_id, model, system, user, schema, max_tokens)
        try:
            resp = self._client.messages.create(**self._request(model, system, user, schema, max_tokens, effort))
        except self._anthropic.AuthenticationError as e:
            self.ledger.settle_api(call_id, 0.0, status="auth_error")
            raise safety.Halt(f"authentication failed: {safety.redact(e)}") from None
        except self._anthropic.APIStatusError as e:
            # 4xx: rejected before inference, not billed. 5xx: unknown, charge the reservation.
            billed = None if e.status_code >= 500 else 0.0
            self.ledger.settle_api(call_id, billed, status=f"http_{e.status_code}",
                                   note=safety.redact(e)[:300])
            if e.status_code in (402, 403):
                raise safety.Halt(f"API account problem ({e.status_code}); stopping") from None
            if e.status_code == 429:
                raise DailyCapReached("provider rate limit (HTTP 429 from Anthropic)") from None
            return None
        except self._anthropic.APIConnectionError as e:  # includes timeouts
            self.ledger.settle_api(call_id, None, status="connection_error", note=safety.redact(e)[:300])
            return None
        except BaseException:
            self.ledger.settle_api(call_id, None, status="client_exception")
            raise

        u = resp.usage
        cost = pricing.actual_cost(model, u.input_tokens, u.output_tokens,
                                   getattr(u, "cache_creation_input_tokens", 0) or 0,
                                   getattr(u, "cache_read_input_tokens", 0) or 0)
        self._settle(call_id, cost, u.input_tokens, u.output_tokens, str(resp.stop_reason))
        if resp.stop_reason != "end_turn":
            return None
        return _parse("".join(b.text for b in resp.content if getattr(b, "type", "") == "text"))

    def _settle(self, call_id: int, cost: float, in_tok: int, out_tok: int, status: str) -> None:
        overage = self.ledger.settle_api(call_id, cost, in_tok, out_tok, status=status)
        if overage:
            safety.engage_kill_switch(f"API call {call_id} cost more than its reservation; audit pricing.py")
            raise safety.Halt("cost overage detected; kill switch engaged")

    def _call_gemini(self, call_id: int, model: str, system: str, user: str, schema: dict,
                     max_tokens: int) -> dict | None:
        import httpx

        from .gemini import GeminiHTTPError
        try:
            r = self._gemini.generate(model, system, user, schema, max_tokens)
        except GeminiHTTPError as e:
            billed = None if e.status >= 500 else 0.0
            self.ledger.settle_api(call_id, billed, status=f"http_{e.status}", note=safety.redact(e)[:300])
            if e.status in (401, 403):
                raise safety.Halt(f"Gemini key rejected ({e.status}); stopping") from None
            if e.status == 429:
                # quota exhausted even after waiting: pause rather than let agents "fail" silently
                raise DailyCapReached("daily provider quota exhausted (HTTP 429 from Gemini)") from None
            return None
        except httpx.HTTPError as e:  # timeouts / connection problems: unknown whether billed
            self.ledger.settle_api(call_id, None, status="connection_error", note=safety.redact(e)[:300])
            return None
        except BaseException:
            self.ledger.settle_api(call_id, None, status="client_exception")
            raise
        cost = pricing.actual_cost(model, r.input_tokens, r.output_tokens)
        self._settle(call_id, cost, r.input_tokens, r.output_tokens, r.finish_reason.lower())
        if r.finish_reason != "STOP":
            return None
        return _parse(r.text)

    def _request(self, model: str, system: str, user: str, schema: dict, max_tokens: int, effort: str) -> dict:
        s = pricing.spec(model)
        output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
        req: dict = {"model": model, "max_tokens": max_tokens, "system": system,
                     "messages": [{"role": "user", "content": user}]}
        if s.supports_effort:
            output_config["effort"] = effort
        if s.adaptive_thinking:
            req["thinking"] = {"type": "adaptive"}
        req["output_config"] = output_config
        return req

    def _fake_call(self, call_id: int, purpose: str, model: str, prompt: str, max_tokens: int) -> dict | None:
        from . import fake_llm
        with self._fake_lock:
            rng = random.Random(self._fake_rng.random())
        in_tok = len(prompt.encode("utf-8")) // 3 + 800
        out_tok = int(max_tokens * rng.uniform(0.15, 0.5))
        cost = pricing.actual_cost(model, in_tok, out_tok)
        self.ledger.settle_api(call_id, cost, in_tok, out_tok, status="fake")
        if rng.random() < 0.03:
            return None
        return fake_llm.generate(purpose, prompt, rng)
