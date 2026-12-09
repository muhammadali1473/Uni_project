import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal, get_db
from app.database.models import Conversation, Message
from app.rag import pipeline
from app.rag.citations import public
from app.rag.prompt_builder import STYLE_PRESETS
from app.schemas.api import ChatRequest
from app.services import grok_service
from app.utils.timefmt import iso

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


def _get_conversation(db: Session, req: ChatRequest) -> Conversation:
    if req.conversation_id:
        conv = db.get(Conversation, req.conversation_id)
        if not conv:
            raise HTTPException(404, "Conversation not found")
        return conv
    conv = Conversation(title=req.message[:60], mode=req.mode)
    db.add(conv)
    db.flush()
    return conv


def _history(conv: Conversation) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in conv.messages]


def _prepare_history(db: Session, conv: Conversation, req: ChatRequest) -> list[dict]:
    """On regenerate: drop the last assistant reply and reuse the preceding user message."""
    if req.regenerate and conv.messages:
        if conv.messages[-1].role == "assistant":
            db.delete(conv.messages[-1])
            db.flush()
            db.refresh(conv)
        if conv.messages and conv.messages[-1].role == "user":
            db.delete(conv.messages[-1])
            db.flush()
            db.refresh(conv)
    return _history(conv)


@router.get("/styles")
def styles():
    return {"styles": STYLE_PRESETS}


@router.get("/conversations")
def conversations(db: Session = Depends(get_db)):
    rows = db.query(Conversation).order_by(Conversation.updated_at.desc()).limit(200).all()
    return {"conversations": [{"id": c.id, "title": c.title, "mode": c.mode,
                               "updated_at": iso(c.updated_at), "message_count": len(c.messages)} for c in rows]}


@router.get("/conversations/{cid}")
def get_conversation(cid: str, db: Session = Depends(get_db)):
    c = db.get(Conversation, cid)
    if not c:
        raise HTTPException(404, "Conversation not found")
    return {"id": c.id, "title": c.title, "mode": c.mode, "messages": [
        {"id": m.id, "role": m.role, "content": m.content, "sources": m.sources, "meta": m.meta,
         "created_at": iso(m.created_at)} for m in c.messages]}


@router.delete("/conversations/{cid}")
def delete_conversation(cid: str, db: Session = Depends(get_db)):
    c = db.get(Conversation, cid)
    if not c:
        raise HTTPException(404, "Conversation not found")
    db.delete(c)
    db.commit()
    return {"deleted": cid}


async def _prep(db: Session, conv: Conversation, req: ChatRequest, history: list[dict]):
    return await pipeline.prepare(db, req.message, req.mode, history, req.instructions, req.style, req.top_k,
                                  req.threshold, req.document_ids, req.category)


def _save(db: Session, conv: Conversation, req: ChatRequest, prep: dict, answer: str) -> Message:
    db.add(Message(conversation_id=conv.id, role="user", content=req.message))
    msg = Message(conversation_id=conv.id, role="assistant", content=answer, sources=public(prep["sources"]),
                  meta={"mode": req.mode, "notes": prep["notes"], "retrieval": prep["retrieval"], "web": prep["web"]})
    db.add(msg)
    conv.mode = req.mode
    db.commit()
    return msg


@router.post("")
async def chat(req: ChatRequest, db: Session = Depends(get_db)):
    conv = _get_conversation(db, req)
    prep = await _prep(db, conv, req, _prepare_history(db, conv, req))
    try:
        answer = await pipeline.answer(prep)
    except grok_service.GrokError as e:
        db.rollback()
        raise HTTPException(502, str(e))
    msg = _save(db, conv, req, prep, answer)
    return {"conversation_id": conv.id, "message_id": msg.id, "answer": answer, "sources": public(prep["sources"]),
            "notes": prep["notes"], "retrieval": prep["retrieval"], "web": prep["web"]}


def _sse(event: str, data: dict) -> str:
    return f"data: {json.dumps({'type': event, **data})}\n\n"


@router.post("/stream")
async def chat_stream(req: ChatRequest, db: Session = Depends(get_db)):
    conv = _get_conversation(db, req)
    history = _prepare_history(db, conv, req)
    prep = await _prep(db, conv, req, history)
    conv_id = conv.id

    async def gen():
        yield _sse("meta", {"conversation_id": conv_id, "sources": public(prep["sources"]), "notes": prep["notes"],
                            "retrieval": prep["retrieval"], "web": prep["web"]})
        parts: list[str] = []
        try:
            async for tok in pipeline.answer_stream(prep):
                parts.append(tok)
                yield _sse("token", {"text": tok})
        except grok_service.GrokError as e:
            yield _sse("error", {"message": str(e)})
            return
        # persist with a fresh session: the request-scoped one may be closed once streaming begins
        s2 = SessionLocal()
        try:
            c2 = s2.get(Conversation, conv_id)
            if c2 is None:  # brand-new conversation was only flushed on the request session
                c2 = Conversation(id=conv_id, title=req.message[:60], mode=req.mode)
                s2.add(c2)
                s2.flush()
            msg = _save(s2, c2, req, prep, "".join(parts))
            yield _sse("done", {"message_id": msg.id, "conversation_id": conv_id})
        finally:
            s2.close()

    # the conversation row must be committed before streaming starts
    db.commit()
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
