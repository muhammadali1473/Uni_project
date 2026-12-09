"""Deep-learning module: introspects the pretrained transformer and exposes embedding demos.

IMPORTANT (honesty): all-MiniLM-L6-v2 is a *pretrained* sentence-transformer. IntelliRAG runs it for
inference only (torch.no_grad, eval mode). We do NOT train or fine-tune any transformer in this project.
"""
import numpy as np
import torch

from app.services.embedding_service import get_embedding_service

EXPLANATION = {
    "pretrained_vs_scratch": (
        "A pretrained model was already trained by its authors (here: contrastive learning on ~1 billion "
        "sentence pairs on top of Microsoft's MiniLM). We download those weights and only run forward passes. "
        "Training from scratch would mean initialising random weights and optimising them with gradient "
        "descent on our own large corpus — which this project does not do."),
    "how_it_works": [
        "Tokenisation: text is split into WordPiece sub-word tokens and mapped to integer ids.",
        "Embedding layer: each token id becomes a dense vector, plus a positional embedding.",
        "Transformer encoder: stacked self-attention layers let every token attend to every other token, "
        "so the representation of a word depends on its context.",
        "Pooling: token vectors are mean-pooled (ignoring padding) into one sentence vector.",
        "Normalisation: the vector is L2-normalised, so dot product equals cosine similarity.",
        "Retrieval: question and chunk vectors that point in similar directions are semantically similar.",
    ],
}


def model_info() -> dict:
    emb = get_embedding_service()
    return {
        "model_name": emb.model_name,
        "framework": f"PyTorch {torch.__version__}",
        "device": emb.device,
        "cuda_available": torch.cuda.is_available(),
        "embedding_dimension": emb.dimension,
        "max_sequence_length": emb.max_seq_length,
        "load_seconds": emb.load_seconds,
        "texts_encoded_this_session": emb.encoded_texts,
        "last_batch_seconds": emb.last_batch_seconds,
        "architecture": emb.architecture(),
        "training_status": "Pretrained, inference only (not trained or fine-tuned in this project)",
        "explanation": EXPLANATION,
    }


def embed_demo(texts: list[str]) -> dict:
    """Encode texts and return the vectors' real properties (first dims, norm, stats)."""
    emb = get_embedding_service()
    vecs = emb.encode(texts)
    return {
        "model": emb.model_name,
        "dimension": emb.dimension,
        "seconds": emb.last_batch_seconds,
        "items": [{
            "text": t[:200],
            "norm": round(float(np.linalg.norm(v)), 6),
            "first_8_dims": np.round(v[:8], 5).tolist(),
            "min": round(float(v.min()), 5), "max": round(float(v.max()), 5), "mean": round(float(v.mean()), 6),
        } for t, v in zip(texts, vecs)],
    }


def tokenizer_demo(text: str) -> dict:
    """Show real WordPiece tokenisation produced by the model's tokenizer."""
    emb = get_embedding_service()
    tok = emb.model.tokenizer
    enc = tok(text, truncation=True, max_length=emb.max_seq_length)
    return {"tokens": tok.convert_ids_to_tokens(enc["input_ids"]), "token_ids": enc["input_ids"],
            "token_count": len(enc["input_ids"]), "max_length": emb.max_seq_length}
