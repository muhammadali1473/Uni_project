"""Security helpers: optional API-key guard, in-memory rate limiting, filename sanitising."""
import re
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.core.config import get_settings


def verify_api_key(request: Request) -> None:
    key = get_settings().app_api_key
    if key and request.headers.get("x-api-key") != key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class RateLimiter:
    """Sliding-window limiter per client IP (fine for a single-process deployment)."""

    def __init__(self) -> None:
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, client: str, limit: int, window: float = 60.0) -> bool:
        now = time.monotonic()
        q = self.hits[client]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True


rate_limiter = RateLimiter()


def safe_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    return name[:150] or "file"
