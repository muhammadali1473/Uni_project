"""Web research via Tavily. Reports honestly whether a search was actually performed."""
import httpx

from app.core.config import get_settings


def is_configured() -> bool:
    return bool(get_settings().tavily_api_key)


async def search(query: str, max_results: int = 5) -> dict:
    """Returns {"performed": bool, "results": [...], "reason": str|None}. Never fabricates results."""
    key = get_settings().tavily_api_key
    if not key:
        return {"performed": False, "results": [], "provider": "tavily",
                "reason": "No search provider configured (set TAVILY_API_KEY). No live web search was performed."}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post("https://api.tavily.com/search", json={
                "api_key": key, "query": query, "max_results": max_results, "include_answer": False})
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        return {"performed": False, "results": [], "provider": "tavily", "reason": f"Search failed: {exc}"}
    results = [{"title": x.get("title"), "url": x.get("url"), "snippet": (x.get("content") or "")[:700],
                "score": x.get("score")} for x in data.get("results", [])]
    return {"performed": True, "results": results, "provider": "tavily", "reason": None}
