"""Vector store: FAISS (IndexFlatIP over L2-normalised vectors == exact cosine search) with an exact NumPy
fallback used when the FAISS native library cannot be loaded (e.g. blocked by an OS application-control policy).

Both backends do the same exact inner-product search, so results are identical; only speed differs.
Vector ids equal Chunk primary keys, so deleting a document removes exactly its vectors. The index is persisted
and can always be rebuilt from the embeddings stored in the database.
"""
import logging
import threading
from functools import lru_cache

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore

    HAVE_FAISS = True
except Exception as exc:  # ImportError or DLL load failure
    faiss = None
    HAVE_FAISS = False
    logger.warning("FAISS unavailable (%s); using exact NumPy index instead.", str(exc)[:120])


class _NumpyFlatIP:
    """Minimal exact inner-product index with the subset of the FAISS API we use."""

    def __init__(self, dim: int):
        self.d = dim
        self.ids = np.zeros(0, dtype="int64")
        self.vecs = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return len(self.ids)

    def add_with_ids(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        self.vecs = np.vstack([self.vecs, vectors.astype("float32")])
        self.ids = np.concatenate([self.ids, ids.astype("int64")])

    def remove_ids(self, ids: np.ndarray) -> int:
        keep = ~np.isin(self.ids, ids)
        removed = int((~keep).sum())
        self.ids, self.vecs = self.ids[keep], self.vecs[keep]
        return removed

    def search(self, q: np.ndarray, k: int):
        scores = self.vecs @ q.reshape(-1).astype("float32")
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return scores[top][None, :], self.ids[top][None, :]

    def save(self, path) -> None:
        np.savez(path, ids=self.ids, vecs=self.vecs)

    @classmethod
    def load(cls, path) -> "_NumpyFlatIP":
        z = np.load(path)
        idx = cls(z["vecs"].shape[1])
        idx.ids, idx.vecs = z["ids"], z["vecs"]
        return idx


class VectorStore:
    def __init__(self):
        self.lock = threading.RLock()
        base = get_settings().index_dir
        self.path = base / ("chunks.faiss" if HAVE_FAISS else "chunks_numpy.npz")
        self.index = None
        self.dim: int | None = None
        if self.path.exists():
            try:
                self.index = faiss.read_index(str(self.path)) if HAVE_FAISS else _NumpyFlatIP.load(self.path)
                self.dim = self.index.d
            except Exception as exc:
                logger.warning("Could not load vector index (%s); will rebuild from DB", exc)

    def _ensure(self, dim: int) -> None:
        if self.index is None or self.index.d != dim:
            self.dim = dim
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim)) if HAVE_FAISS else _NumpyFlatIP(dim)

    def _save(self) -> None:
        if self.index is None:
            return
        if HAVE_FAISS:
            faiss.write_index(self.index, str(self.path))
        else:
            self.index.save(self.path)

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        with self.lock:
            self._ensure(vectors.shape[1])
            self.index.add_with_ids(np.ascontiguousarray(vectors, dtype="float32"), np.asarray(ids, dtype="int64"))
            self._save()

    def remove(self, ids: list[int]) -> int:
        if not ids or self.index is None:
            return 0
        with self.lock:
            n = self.index.remove_ids(np.asarray(ids, dtype="int64"))
            self._save()
            return int(n)

    def search(self, query: np.ndarray, k: int, allowed_ids: set[int] | None = None) -> list[tuple[int, float]]:
        """Return [(chunk_id, cosine_similarity)] best-first. `allowed_ids` implements metadata filtering."""
        with self.lock:
            if self.index is None or self.index.ntotal == 0:
                return []
            fetch = self.index.ntotal if allowed_ids is not None else min(k, self.index.ntotal)
            scores, ids = self.index.search(np.ascontiguousarray(query.reshape(1, -1), dtype="float32"), fetch)
        out = []
        for i, s in zip(ids[0], scores[0]):
            if i == -1:
                continue
            if allowed_ids is not None and int(i) not in allowed_ids:
                continue
            out.append((int(i), float(s)))
            if len(out) >= k:
                break
        return out

    def rebuild(self, ids: list[int], vectors: np.ndarray) -> None:
        with self.lock:
            self.index = None
            if len(ids):
                self._ensure(vectors.shape[1])
                self.index.add_with_ids(np.ascontiguousarray(vectors, dtype="float32"), np.asarray(ids, dtype="int64"))
                self._save()
            elif self.path.exists():
                self.path.unlink()

    @property
    def count(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def status(self) -> dict:
        return {
            "backend": "FAISS" if HAVE_FAISS else "NumPy (FAISS unavailable)",
            "index_type": ("IndexIDMap2(IndexFlatIP) — exact cosine search" if HAVE_FAISS
                           else "NumPy flat inner-product — exact cosine search"),
            "vectors": self.count,
            "dimension": self.dim,
            "persisted": self.path.exists(),
            "path": str(self.path),
            "status": "ready",
        }


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()


def sync_index_with_db() -> dict:
    """On startup: if the index is missing/out of sync with the chunks table, rebuild it from stored embeddings."""
    from app.database.connection import SessionLocal
    from app.database.models import Chunk

    store = get_vector_store()
    db = SessionLocal()
    try:
        rows = db.query(Chunk.id, Chunk.embedding).filter(Chunk.embedding.isnot(None)).all()
        if len(rows) == store.count:
            return {"rebuilt": False, "vectors": store.count}
        if rows:
            ids = [r[0] for r in rows]
            vecs = np.vstack([np.frombuffer(r[1], dtype="float32") for r in rows])
        else:
            ids, vecs = [], np.zeros((0, 1), dtype="float32")
        store.rebuild(ids, vecs)
        return {"rebuilt": True, "vectors": store.count}
    finally:
        db.close()
