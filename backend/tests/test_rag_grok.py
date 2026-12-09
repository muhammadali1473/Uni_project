"""Vector store, embeddings, retrieval, RAG prompt and Grok client tests."""
import json

import httpx
import numpy as np
import pytest

from app.rag import prompt_builder
from app.rag.citations import build_sources, public
from app.rag.reranker import rerank
from app.services import grok_service, web_search_service
from app.services.vector_store import VectorStore


# ---------- vector store (no model needed) ----------
def test_vector_store_add_search_filter_remove(tmp_dir):
    vs = VectorStore()
    vs.index = None
    rng = np.random.default_rng(0)
    V = rng.normal(size=(10, 16)).astype("float32")
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    vs.add(list(range(100, 110)), V)
    assert vs.count == 10
    top = vs.search(V[3], 3)
    assert top[0][0] == 103 and top[0][1] == pytest.approx(1.0, abs=1e-5)
    assert all(i in {100, 101} for i, _ in vs.search(V[3], 5, allowed_ids={100, 101}))  # metadata filter
    assert vs.remove([103, 104]) == 2 and vs.count == 8
    assert all(i != 103 for i, _ in vs.search(V[3], 8))
    vs.rebuild([], np.zeros((0, 16), dtype="float32"))
    assert vs.count == 0 and vs.search(V[0], 3) == []


# ---------- embeddings & retrieval (real model) ----------
def test_embeddings_are_normalised_and_semantic(embedder):
    v = embedder.encode(["A cat sits on the mat.", "A kitten rests on a rug.", "Quarterly revenue grew by ten percent."])
    assert v.shape == (3, embedder.dimension) == (3, 384)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert v[0] @ v[1] > v[0] @ v[2] + 0.2
    arch = embedder.architecture()
    assert arch["num_hidden_layers"] == 6 and arch["hidden_size"] == 384


def test_end_to_end_retrieval_and_deletion(client, embedder, tmp_path):
    """Upload 2 docs via the API → chunks+vectors created → retrieval cites the right doc → delete removes vectors."""
    from app.services.vector_store import get_vector_store

    docs = {
        "supervised.txt": "Supervised learning uses labelled training data. Classification and regression are supervised tasks. "
                          "The model learns a mapping from inputs to known outputs and is evaluated on a test set.",
        "cooking.txt": "To bake bread mix flour, water, yeast and salt. Knead the dough and let it rise before baking in a hot oven. "
                       "Sourdough uses a fermented starter instead of commercial yeast.",
    }
    ids = {}
    for name, body in docs.items():
        r = client.post("/api/documents/upload", files=[("files", (name, body.encode(), "text/plain"))])
        assert r.status_code == 200, r.text
        ids[name] = r.json()["accepted"][0]["id"]
    for name, did in ids.items():  # TestClient runs background tasks before returning
        d = client.get(f"/api/documents/{did}").json()
        assert d["status"] == "processed", d["error"]
        assert d["chunks"] and d["progress"] == 100
    before = get_vector_store().count
    assert before >= 2

    r = client.post("/api/dl/search", json={"query": "How does supervised classification work?", "top_k": 2})
    top = r.json()["results"][0]
    assert top["filename"] == "supervised.txt" and top["score"] > 0.3

    r = client.post("/api/dl/search", json={"query": "bread", "top_k": 3, "document_ids": [ids["supervised.txt"]]})
    assert all(x["document_id"] == ids["supervised.txt"] for x in r.json()["results"])  # doc-specific search

    from app.database.connection import SessionLocal
    from app.services.retrieval_service import retrieve

    db = SessionLocal()
    hits = retrieve(db, "explain supervised learning", top_k=3)["hits"]
    db.close()
    assert hits[0]["filename"] == "supervised.txt" and "rerank_score" in hits[0]

    for did in ids.values():
        assert client.delete(f"/api/documents/{did}").json()["vectors_removed"] >= 1
    assert get_vector_store().count == before - sum(1 for _ in ids) or get_vector_store().count < before
    assert client.get(f"/api/documents/{ids['cooking.txt']}").status_code == 404


def test_reranker_prefers_lexical_overlap_and_caps_per_doc():
    hits = [
        {"chunk_id": 1, "document_id": "A", "score": 0.50, "text": "supervised learning labelled data"},
        {"chunk_id": 2, "document_id": "A", "score": 0.52, "text": "unrelated sentence about weather"},
        {"chunk_id": 3, "document_id": "A", "score": 0.51, "text": "more weather talk"},
        {"chunk_id": 4, "document_id": "B", "score": 0.40, "text": "unsupervised learning clustering"},
    ]
    out = rerank("supervised learning", hits, 3, per_doc_cap=2)
    assert out[0]["chunk_id"] == 1
    assert sum(1 for h in out if h["document_id"] == "A") <= 2 and any(h["document_id"] == "B" for h in out)


def test_prompt_contains_numbered_sources_and_instructions():
    sources = build_sources([{"chunk_id": 1, "document_id": "d", "filename": "lec1.pdf", "page": 4, "score": .8,
                              "text": "Supervised learning needs labels.", "rerank_score": .8}])
    msgs = prompt_builder.build_messages("What is supervised learning?", sources, "document", [],
                                         instructions="Be brief", style="bullets")
    system, user = msgs[0]["content"], msgs[-1]["content"]
    assert "[1] (lec1.pdf, p.4)" in user and "Supervised learning needs labels." in user
    assert "Be brief" in system and "bullet points" in system and "do not invent" in system.lower()
    assert "snippet_full" not in public(sources)[0]


# ---------- Grok client (mocked transport: verifies OUR request/response handling, not xAI itself) ----------
@pytest.fixture
def grok_env(monkeypatch):
    from app.core.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "xai_api_key", "test-key")
    monkeypatch.setattr(s, "xai_model", "grok-test")
    return s


def _patch_transport(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(grok_service.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **{k: v for k, v in kw.items() if k != "transport"}))


@pytest.mark.asyncio
async def test_grok_complete_request_format(monkeypatch, grok_env):
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello [1]"}}]})

    _patch_transport(monkeypatch, handler)
    out = await grok_service.complete([{"role": "user", "content": "hi"}])
    assert out == "Hello [1]"
    assert seen["url"].endswith("/v1/chat/completions") and seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "grok-test" and seen["body"]["stream"] is False


@pytest.mark.asyncio
async def test_grok_stream_parses_sse(monkeypatch, grok_env):
    sse = ('data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
           'data: {"choices":[{"delta":{"content":"Super"}}]}\n\n'
           'data: {"choices":[{"delta":{"content":"vised"}}]}\n\ndata: [DONE]\n\n')
    _patch_transport(monkeypatch, lambda req: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    toks = [t async for t in grok_service.stream([{"role": "user", "content": "x"}])]
    assert "".join(toks) == "Supervised"


@pytest.mark.asyncio
async def test_grok_errors_are_reported(monkeypatch, grok_env):
    _patch_transport(monkeypatch, lambda req: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(grok_service.GrokError, match="401"):
        await grok_service.complete([{"role": "user", "content": "x"}])


@pytest.mark.asyncio
async def test_grok_missing_key_is_clear(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "xai_api_key", "")
    with pytest.raises(grok_service.GrokError, match="XAI_API_KEY"):
        await grok_service.complete([{"role": "user", "content": "x"}])


@pytest.mark.asyncio
async def test_web_search_honest_when_unconfigured():
    r = await web_search_service.search("anything")
    assert r["performed"] is False and r["results"] == [] and "TAVILY_API_KEY" in r["reason"]


@pytest.mark.skipif(not __import__("os").environ.get("LIVE_XAI_API_KEY"), reason="set LIVE_XAI_API_KEY to run the live Grok test")
@pytest.mark.asyncio
async def test_grok_live(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "xai_api_key", __import__("os").environ["LIVE_XAI_API_KEY"])
    assert (await grok_service.complete([{"role": "user", "content": "Reply with the word OK."}], max_tokens=20)).strip()


@pytest.mark.asyncio
async def test_grok_rate_limit_retries_once_then_succeeds(monkeypatch, grok_env):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _patch_transport(monkeypatch, handler)
    assert await grok_service.complete([{"role": "user", "content": "x"}]) == "ok"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_grok_rate_limit_gives_clear_message(monkeypatch, grok_env):
    _patch_transport(monkeypatch, lambda req: httpx.Response(429, json={"error": "limit"}, headers={"retry-after": "300"}))
    with pytest.raises(grok_service.GrokError, match="rate-limited"):
        await grok_service.complete([{"role": "user", "content": "x"}])
