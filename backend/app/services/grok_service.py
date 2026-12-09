"""Grok (xAI) client. OpenAI-compatible Chat Completions: POST {base}/chat/completions, SSE when stream=true.
The API key is read from the backend environment only and is never returned to clients."""
import json
import logging
from typing import AsyncIterator

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class GrokError(RuntimeError):
    pass


def is_configured() -> bool:
    return bool(get_settings().xai_api_key)


def _headers() -> dict:
    s = get_settings()
    if not s.xai_api_key:
        raise GrokError("XAI_API_KEY is not configured on the server. Add it to backend/.env.")
    return {"Authorization": f"Bearer {s.xai_api_key}", "Content-Type": "application/json"}


def _payload(messages: list[dict], stream: bool, temperature: float, max_tokens: int | None) -> dict:
    p = {"model": get_settings().xai_model, "messages": messages, "stream": stream, "temperature": temperature}
    if max_tokens:
        p["max_tokens"] = max_tokens
    return p


def _raise_for(resp: httpx.Response) -> None:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("error", resp.text)
        except Exception:
            detail = resp.text
        raise GrokError(f"xAI API error {resp.status_code}: {str(detail)[:400]}")


async def complete(messages: list[dict], temperature: float = 0.3, max_tokens: int | None = None) -> str:
    s = get_settings()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=15)) as client:
        try:
            r = await client.post(f"{s.xai_base_url}/chat/completions", headers=_headers(),
                                  json=_payload(messages, False, temperature, max_tokens))
        except httpx.HTTPError as exc:
            raise GrokError(f"Could not reach xAI API: {exc}") from exc
        _raise_for(r)
        return r.json()["choices"][0]["message"]["content"] or ""


async def stream(messages: list[dict], temperature: float = 0.3, max_tokens: int | None = None) -> AsyncIterator[str]:
    s = get_settings()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=15)) as client:
        try:
            async with client.stream("POST", f"{s.xai_base_url}/chat/completions", headers=_headers(),
                                     json=_payload(messages, True, temperature, max_tokens)) as r:
                if r.status_code >= 400:
                    await r.aread()
                    _raise_for(r)
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {})
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                    if delta.get("content"):
                        yield delta["content"]
        except httpx.HTTPError as exc:
            raise GrokError(f"Could not reach xAI API: {exc}") from exc
