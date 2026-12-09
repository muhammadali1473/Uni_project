"""API tests via FastAPI TestClient (endpoints that don't need the embedding model, plus validation/security)."""


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["grok_configured"] is False and j["web_search_configured"] is False
    assert "ocr" in j and j["vector_store"]["backend"] in ("FAISS", "NumPy (FAISS unavailable)")


def test_upload_rejects_bad_type_and_empty(client):
    r = client.post("/api/documents/upload", files=[("files", ("evil.exe", b"MZ123", "application/octet-stream")),
                                                    ("files", ("empty.txt", b"", "text/plain"))])
    j = r.json()
    assert r.status_code == 200 and not j["accepted"]
    reasons = {x["filename"]: x["reason"] for x in j["rejected"]}
    assert "Unsupported" in reasons["evil.exe"] and "Empty" in reasons["empty.txt"]


def test_upload_filename_is_sanitised(client, monkeypatch):
    from app.api.routes import documents

    monkeypatch.setattr(documents, "process_document", lambda _id: None)  # extraction not under test here
    r = client.post("/api/documents/upload", files=[("files", ("../../etc/pass wd.txt", b"some text here", "text/plain"))])
    doc = r.json()["accepted"][0]
    assert ".." not in doc["filename"] and "/" not in doc["filename"]
    client.delete(f"/api/documents/{doc['id']}")


def test_upload_size_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    r = client.post("/api/documents/upload", files=[("files", ("big.txt", b"x" * 10, "text/plain"))])
    assert "Larger than" in r.json()["rejected"][0]["reason"]


def test_document_not_found(client):
    assert client.get("/api/documents/nope").status_code == 404
    assert client.delete("/api/documents/nope").status_code == 404


def test_validation_errors_are_422(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/documents/summarize", json={"document_ids": []}).status_code == 422
    assert client.post("/api/data/numpy/vector", json={"a": [1, 2], "b": [1]}).status_code == 422


def test_numpy_endpoints(client):
    r = client.post("/api/data/numpy/vector", json={"a": [1, 0], "b": [0, 1]}).json()
    assert r["cosine_similarity"] == 0 and r["dot_product"] == 0
    m = client.post("/api/data/numpy/matrix", json={"a": [[1, 2], [3, 4]], "b": [[1, 0], [0, 1]]}).json()
    assert m["matrix_product"] == [[1, 2], [3, 4]] and round(m["determinant_a"], 6) == -2


def test_preprocess_endpoint(client):
    r = client.post("/api/data/preprocess", json={"text": "Neural networks are learning representations quickly."}).json()
    assert r["stats"]["token_count"] == 6 and r["tokens_without_stopwords"]


def test_data_endpoints_empty_and_populated(client):
    assert client.get("/api/data/dataset?table=documents").status_code == 200
    assert client.get("/api/data/dataset?table=bad").status_code == 422
    assert client.get("/api/data/export?table=documents&fmt=csv").headers["content-type"].startswith("text/csv")
    assert client.get("/api/data/overview").status_code == 200
    v = client.get("/api/data/visualizations").json()
    assert "figures" in v


def test_ml_label_and_train_flow_with_honest_errors(client):
    from tests.conftest import ML_CORPUS

    assert client.post("/api/ml/train").status_code == 422  # nothing labelled yet → refuses, no fake model
    assert client.post("/api/ml/classify", json={"text": "some words about machine learning models"}).status_code == 409
    assert client.post("/api/ml/labels", json={"label": "Bogus", "text": "a b c d e f"}).status_code == 422
    for label, texts in ML_CORPUS.items():
        for t in texts:
            assert client.post("/api/ml/labels", json={"label": label, "text": t}).status_code == 200
    tr = client.post("/api/ml/train")
    assert tr.status_code == 200 and tr.json()["n_samples"] == 18
    c = client.post("/api/ml/classify", json={"text": "Python classes inheritance and unit tests for functions"}).json()
    assert c["label"] == "Programming"
    ev = client.get("/api/ml/evaluation").json()
    lr = ev["user"]["logistic_regression"]
    assert lr["metrics"]["confusion_matrix"] and lr["confusion_matrix_png_base64"]
    st = client.get("/api/ml/status").json()
    assert st["labelled_examples"] == 18


def test_ml_csv_import(client):
    csv = b"text,label\nPython loops and functions are basic programming constructs,Programming\nbad row,Nonsense\n"
    r = client.post("/api/ml/labels/import", files={"file": ("l.csv", csv, "text/csv")}).json()
    assert r["added"] == 1 and r["skipped"] == 1


def test_cluster_requires_data(client):
    assert client.post("/api/ml/cluster", json={}).status_code == 422


def test_chat_without_grok_key_is_a_clear_error(client, monkeypatch):
    from app.api.routes import chat as chat_route

    async def fake_prepare(*a, **k):
        return {"messages": [], "sources": [], "notes": [], "retrieval": {}, "web": {"performed": False}}

    monkeypatch.setattr(chat_route.pipeline, "prepare", fake_prepare)
    r = client.post("/api/chat", json={"message": "hello", "mode": "document"})
    assert r.status_code == 502 and "XAI_API_KEY" in r.json()["detail"]


def test_chat_persists_and_streams_with_mocked_grok(client, monkeypatch):
    from app.api.routes import chat as chat_route

    async def fake_prepare(*a, **k):
        return {"messages": [], "sources": [{"index": 1, "type": "document", "snippet": "x", "snippet_full": "x",
                                             "filename": "f.pdf", "page": 2}], "notes": [], "retrieval": {},
                "web": {"performed": False}}

    async def fake_stream(prep):
        for t in ("Hel", "lo [1]"):
            yield t

    async def fake_answer(prep):
        return "Hello [1]"

    monkeypatch.setattr(chat_route.pipeline, "prepare", fake_prepare)
    monkeypatch.setattr(chat_route.pipeline, "answer_stream", fake_stream)
    monkeypatch.setattr(chat_route.pipeline, "answer", fake_answer)

    r = client.post("/api/chat", json={"message": "hello", "mode": "document"}).json()
    cid = r["conversation_id"]
    assert r["answer"] == "Hello [1]" and r["sources"][0]["filename"] == "f.pdf" and "snippet_full" not in r["sources"][0]

    with client.stream("POST", "/api/chat/stream", json={"message": "again", "conversation_id": cid}) as s:
        body = "".join(s.iter_text())
    assert '"type": "meta"' in body and '"text": "Hel"' in body and '"type": "done"' in body
    conv = client.get(f"/api/chat/conversations/{cid}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "user", "assistant"]

    client.post("/api/chat", json={"message": "again", "conversation_id": cid, "regenerate": True})
    assert len(client.get(f"/api/chat/conversations/{cid}").json()["messages"]) == 4  # replaced, not appended
    assert client.delete(f"/api/chat/conversations/{cid}").status_code == 200


def test_research_status_and_unconfigured_search(client):
    assert client.get("/api/research/status").json()["web_search_configured"] is False
    r = client.post("/api/research/search", json={"query": "transformers"}).json()
    assert r["performed"] is False and r["results"] == []


def test_rate_limit_and_api_key(client, monkeypatch):
    from app.core.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "app_api_key", "secret")
    assert client.get("/api/analytics/dashboard").status_code == 401
    assert client.get("/api/analytics/dashboard", headers={"x-api-key": "secret"}).status_code == 200
    monkeypatch.setattr(s, "app_api_key", "")


def test_dashboard_has_real_counts(client):
    j = client.get("/api/analytics/dashboard").json()
    assert j["total_documents"] == j["processed_documents"] + j["failed_documents"] + j["processing_documents"]
    assert j["integrations"]["grok"] is False and "ocr" in j["integrations"]
