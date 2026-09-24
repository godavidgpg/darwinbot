"""Minimal Gemini REST client (models.generateContent), used through the LLM gateway only.

Raw HTTP instead of the google-genai SDK: the SDK does not install on this
Python version, and one small request shape is all we need.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import httpx

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiHTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


@dataclass
class GeminiResult:
    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int   # candidates + thoughts, both billed as output


def _openapi_schema(schema: dict) -> dict:
    """responseSchema (OpenAPI subset) has no additionalProperties; strip it recursively."""
    s = copy.deepcopy(schema)

    def walk(node):
        if isinstance(node, dict):
            node.pop("additionalProperties", None)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(s)
    return s


class GeminiClient:
    def __init__(self, api_key: str, timeout: float, transport: httpx.BaseTransport | None = None,
                 rate_limit_waits: tuple[float, ...] = (20.0, 60.0)):
        self._http = httpx.Client(timeout=timeout, transport=transport,
                                  headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
        self._schema_field = "responseJsonSchema"
        self._waits = rate_limit_waits

    def generate(self, model: str, system: str, user: str, schema: dict, max_tokens: int) -> GeminiResult:
        waits = list(self._waits)
        schema_retry = True
        while True:
            gen = {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"}
            gen[self._schema_field] = schema if self._schema_field == "responseJsonSchema" else _openapi_schema(schema)
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": gen}
            r = self._http.post(ENDPOINT.format(model=model), json=body)
            if r.status_code == 400 and schema_retry and self._schema_field == "responseJsonSchema" \
                    and "responseJsonSchema" in r.text:
                self._schema_field = "responseSchema"   # older API surface; 400s are not billed
                schema_retry = False
                continue
            if r.status_code in (429, 503) and waits:    # rate limit / model overloaded: retry after a pause
                time.sleep(waits.pop(0))
                continue
            if r.status_code >= 400:
                raise GeminiHTTPError(r.status_code, r.text[:300])
            data = r.json()
            cands = data.get("candidates") or [{}]
            parts = (cands[0].get("content") or {}).get("parts") or []
            u = data.get("usageMetadata") or {}
            return GeminiResult(
                text="".join(p.get("text", "") for p in parts if not p.get("thought")),
                finish_reason=str(cands[0].get("finishReason", "")),
                input_tokens=int(u.get("promptTokenCount", 0)),
                output_tokens=int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)),
            )
