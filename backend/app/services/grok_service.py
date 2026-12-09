"""Grok (xAI) client. OpenAI-compatible Chat Completions: POST {base}/chat/completions, SSE when stream=true.
The API key is read from the backend environment only and is never returned to clients."""
import asyncio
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
        if resp.status_code == 429:
            wait = _retry_after(resp)
            raise GrokError("The AI service is rate-limited (its usage limit was reached)"
                            + (f". Try again in about {int(wait)} seconds" if wait else ". Try again in a minute")
                            + ", or replace XAI_API_KEY in backend/.env with a key that has quota.")
        if resp.status_code in (401, 403):
            raise GrokError(f"The AI service rejected the API key (error {resp.status_code}). Replace XAI_API_KEY in backend/.env and restart.")
        raise GrokError(f"xAI API error {resp.status_code}: {str(detail)[:400]}")


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers.get("retry-after", ""))
    except ValueError:
        return None


async def _wait_if_short(resp: httpx.Response, attempt: int) -> bool:
    """429 with a short Retry-After: wait once and let the caller retry."""
    wait = _retry_after(resp)
    if resp.status_code == 429 and attempt == 0 and wait is not None and wait <= 20:
        logger.warning("AI service rate-limited; retrying in %.1fs", wait)
        await asyncio.sleep(wait + 0.5)
        return True
    return False


async def complete(messages: list[dict], temperature: float = 0.3, max_tokens: int | None = None) -> str:
    s = get_settings()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=15)) as client:
        for attempt in range(2):
            try:
                r = await client.post(f"{s.xai_base_url}/chat/completions", headers=_headers(),
                                      json=_payload(messages, False, temperature, max_tokens))
            except httpx.HTTPError as exc:
                raise GrokError(f"Could not reach xAI API: {exc}") from exc
            if await _wait_if_short(r, attempt):
                continue
            _raise_for(r)
            return r.json()["choices"][0]["message"]["content"] or ""


async def stream(messages: list[dict], temperature: float = 0.3, max_tokens: int | None = None) -> AsyncIterator[str]:
    s = get_settings()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=15)) as client:
        for attempt in range(2):
            try:
                async with client.stream("POST", f"{s.xai_base_url}/chat/completions", headers=_headers(),
                                         json=_payload(messages, True, temperature, max_tokens)) as r:
                    if r.status_code >= 400:
                        await r.aread()
                        if await _wait_if_short(r, attempt):
                            continue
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
                    return
            except httpx.HTTPError as exc:
                raise GrokError(f"Could not reach xAI API: {exc}") from exc
