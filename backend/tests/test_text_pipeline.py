"""Preprocessing, chunking, NumPy and Pandas tests."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from app.data_science import dataframe_manager as dfm
from app.data_science import numpy_operations as npo
from app.data_science import preprocessing as pp
from app.machine_learning.similarity import cosine_matrix, tfidf_similarity
from app.services.chunking_service import chunk_pages, chunk_text
from app.services.document_types import PageText


def test_preprocessing_stages():
    rep = pp.preprocess_report("The cats are running quickly. Dogs were barking at the neural networks!")
    assert "the" not in rep["tokens_without_stopwords"]
    assert len(rep["tokens"]) > len(rep["tokens_without_stopwords"]) > 0
    assert rep["stats"]["stopwords_removed"] == len(rep["tokens"]) - len(rep["tokens_without_stopwords"])
    assert rep["sentences"] and rep["keywords"]
    if "WordNet" in rep["stats"]["lemmatizer"]:
        assert "network" in rep["lemmas"]


def test_clean_text_repairs_hyphenation_and_whitespace():
    assert pp.clean_text("learn-\ning   is\n\n\n\nfun") == "learning is\n\nfun"


def test_keywords_exclude_stopwords():
    kw = [k["keyword"] for k in pp.extract_keywords("learning learning model model model the and of", 3)]
    assert kw[0] == "model" and "the" not in kw


def test_chunking_size_overlap_and_pages():
    text = " ".join(f"Sentence number {i} talks about machine learning." for i in range(60))
    chunks = chunk_text(text, 300, 60)
    assert len(chunks) > 3 and all(len(c) <= 360 for c in chunks)
    # overlap: consecutive chunks share some text
    assert any(set(chunks[i].split()[-4:]) & set(chunks[i + 1].split()[:12]) for i in range(len(chunks) - 1))
    pieces = chunk_pages([PageText(1, text), PageText(7, "Short page about transformers and attention.")], 300, 60)
    assert {p.page for p in pieces} == {1, 7}


def test_chunk_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "x" * 100)], 50, 50)


def test_numpy_vector_ops_match_numpy_truth():
    a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    r = npo.vector_ops(a, b)
    assert r["dot_product"] == 32.0
    assert r["cosine_similarity"] == pytest.approx(32 / (np.sqrt(14) * np.sqrt(77)))
    assert r["euclidean_distance"] == pytest.approx(np.sqrt(27))
    with pytest.raises(ValueError):
        npo.vector_ops([1], [1, 2])


def test_numpy_matrix_ops():
    r = npo.matrix_ops([[2, 0], [0, 3]], [[1, 2], [3, 4]])
    assert r["determinant_a"] == pytest.approx(6) and r["trace_a"] == 5
    assert r["matrix_product"] == [[2, 4], [9, 12]]
    assert sorted(r["eigenvalues_a"]) == [2.0, 3.0]
    assert npo.matrix_ops([[1, 2], [2, 4]])["inverse_a"] is None  # singular


def test_cosine_matrix_matches_sklearn():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 16))
    np.testing.assert_allclose(cosine_matrix(A), cosine_similarity(A), atol=1e-9)


def test_embedding_statistics_and_pca():
    E = np.random.default_rng(1).normal(size=(20, 8)).astype("float32")
    st = npo.embedding_statistics(E)
    assert st["shape"] == [20, 8] and st["norm_min"] > 0
    pc = npo.pca_variance(E)
    assert pc["cumulative"][-1] == pytest.approx(1.0, abs=1e-5)


def test_tfidf_similarity_orders_related_higher():
    m = tfidf_similarity([
        "neural networks learn representations from data with gradient descent",
        "deep neural networks are trained by gradient descent on data",
        "the recipe needs flour sugar eggs and butter for baking a cake",
    ])["matrix"]
    assert m[0][0] == pytest.approx(1.0) and m[0][1] > m[0][2]


def test_pandas_dataframes_from_db_and_export(client):
    from app.database.connection import SessionLocal
    from app.database.models import Chunk, Document

    db = SessionLocal()
    d = Document(filename="pd_test.txt", stored_path="x", file_type="txt", size_bytes=2048, status="processed",
                 page_count=2, word_count=300, category="Data Science")
    db.add(d)
    db.flush()
    db.add(Chunk(document_id=d.id, chunk_index=0, text="hello world", page=1, char_count=11, token_count=2))
    db.commit()
    df = dfm.documents_df(db)
    row = df[df.filename == "pd_test.txt"].iloc[0]
    assert row.words_per_page == 150.0 and row.size_kb == 2.0
    cleaned, log = dfm.clean_documents_df(df)
    assert log["rows_after"] <= log["rows_before"] and (cleaned["predicted_label"] == "Unlabelled").all()
    assert not dfm.search_filter(df, "pd_test").empty and dfm.search_filter(df, "zzzz").empty
    data, mime, ext = dfm.export_bytes(df, "xlsx")
    assert ext == "xlsx" and len(pd.read_excel(__import__("io").BytesIO(data))) == len(df)
    assert len(dfm.chunks_df(db)) >= 1
    db.query(Chunk).filter(Chunk.document_id == d.id).delete()
    db.delete(d)
    db.commit()
    db.close()


def test_split_questions_handles_numbered_and_inline_questions():
    from app.services.retrieval_service import split_questions

    numbered = "1. What is the vision?\n2. Who runs finance?\n3. What are the departments?"
    assert split_questions(numbered) == ["What is the vision?", "Who runs finance?", "What are the departments?"]
    assert len(split_questions("What is the mission? And what are the core values?")) == 2
    assert split_questions("Tell me about the company.") == []
    assert split_questions("What is the vision?") == []
