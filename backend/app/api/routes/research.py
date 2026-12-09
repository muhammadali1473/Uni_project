from fastapi import APIRouter, HTTPException

from app.schemas.api import ResearchRequest
from app.services import grok_service, web_search_service

router = APIRouter(prefix="/research", tags=["research"])


@router.get("/status")
def status():
    return {"web_search_configured": web_search_service.is_configured(), "provider": "tavily",
            "grok_configured": grok_service.is_configured()}


@router.post("/search")
async def search(req: ResearchRequest):
    result = await web_search_service.search(req.query, req.max_results)
    result["synthesis"] = None
    if req.synthesize and result["performed"] and result["results"]:
        if not grok_service.is_configured():
            result["synthesis_error"] = "Grok is not configured (XAI_API_KEY)."
        else:
            ctx = "\n\n".join(f"[{i}] {r['title']} ({r['url']})\n{r['snippet']}" for i, r in enumerate(result["results"], 1))
            try:
                result["synthesis"] = await grok_service.complete([
                    {"role": "system", "content": "Answer using only the numbered web sources, cite like [1]. If they are insufficient, say so."},
                    {"role": "user", "content": f"SOURCES:\n{ctx}\n\nQUESTION: {req.query}"}])
            except grok_service.GrokError as e:
                raise HTTPException(502, str(e))
    return result
