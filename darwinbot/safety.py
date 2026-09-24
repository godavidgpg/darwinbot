"""Kill switch, API-key hygiene and the live-trading gate."""
from __future__ import annotations

import os
import re
from pathlib import Path

KILL_SWITCH = Path("STOP")


class Halt(Exception):
    """Stop the whole system immediately (kill switch, auth failure, invariant breach)."""


def kill_switch_engaged() -> bool:
    return KILL_SWITCH.exists()


def engage_kill_switch(reason: str) -> None:
    KILL_SWITCH.write_text(reason + "\n", encoding="utf-8")


def check_kill_switch() -> None:
    if kill_switch_engaged():
        raise Halt(f"kill switch file '{KILL_SWITCH}' present: {KILL_SWITCH.read_text(encoding='utf-8').strip()}")


def _read_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        env = Path(".env")
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(name + "="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def load_gemini_key() -> str:
    key = _read_key("GEMINI_API_KEY")
    if not key:
        raise Halt("GEMINI_API_KEY is not set (Google AI Studio key; use --fake for a free dry run)")
    return key


def load_api_key() -> str:
    key = _read_key("ANTHROPIC_API_KEY")
    if not key:
        raise Halt("ANTHROPIC_API_KEY is not set (use --fake for a free dry run)")
    if key.startswith("sk-ant-admin"):
        raise Halt("refusing to run with an Admin API key; use a regular key from a spend-limited workspace")
    return key


_KEY_RE = re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{20,}")


def redact(text: str) -> str:
    return _KEY_RE.sub("***REDACTED***", str(text))


def enable_live_trading(*_args, **_kwargs):
    """Deliberately not implemented.

    This system only trades on paper. Wiring a real broker must be a
    conscious code change reviewed by a human, not a config flag.
    """
    raise NotImplementedError("live trading is intentionally not available; see README 'Going live'")
