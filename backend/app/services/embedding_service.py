"""Sentence-Transformers embeddings (PyTorch). Pretrained model, used for inference only — NOT trained here."""
import logging
import time
from functools import lru_cache

import numpy as np
import torch

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        t0 = time.perf_counter()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:  # use the cached copy first: no network calls, so a flaky connection can't stall uploads
            self.model = SentenceTransformer(model_name, device=self.device, local_files_only=True)
        except Exception:  # first run: not cached yet, download it
            self.model = SentenceTransformer(model_name, device=self.device)
        self.model.eval()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.max_seq_length = int(self.model.max_seq_length)
        self.encoded_texts = 0
        self.last_batch_seconds: float | None = None

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (n, dim). Normalising makes dot product == cosine."""
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        t0 = time.perf_counter()
        with torch.no_grad():
            vecs = self.model.encode(
                texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            )
        self.last_batch_seconds = round(time.perf_counter() - t0, 3)
        self.encoded_texts += len(texts)
        return vecs.astype("float32")

    def architecture(self) -> dict:
        """Describe the real loaded model by inspecting its modules."""
        modules = [type(m).__name__ for m in self.model]
        info: dict = {"modules": modules}
        try:
            hf = self.model[0].auto_model
            cfg = hf.config
            info.update({
                "backbone": type(hf).__name__,
                "model_type": cfg.model_type,
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "intermediate_size": cfg.intermediate_size,
                "vocab_size": cfg.vocab_size,
                "parameters": int(sum(p.numel() for p in hf.parameters())),
            })
        except Exception as exc:  # pragma: no cover
            info["note"] = f"Could not introspect backbone: {exc}"
        try:
            info["pooling"] = self.model[1].get_pooling_mode_str()
        except Exception:
            pass
        return info


@lru_cache
def get_embedding_service() -> EmbeddingService:
    name = get_settings().embedding_model
    logger.info("Loading embedding model %s", name)
    return EmbeddingService(name)
