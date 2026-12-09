"""NumPy laboratory: vector/matrix algebra and embedding statistics, computed on real data."""
import numpy as np


def vector_ops(a: list[float], b: list[float]) -> dict:
    A, B = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if A.shape != B.shape:
        raise ValueError("Vectors must have the same length")
    na, nb = np.linalg.norm(A), np.linalg.norm(B)
    cos = float(A @ B / (na * nb)) if na and nb else None
    return {
        "addition": (A + B).tolist(),
        "subtraction": (A - B).tolist(),
        "hadamard_product": (A * B).tolist(),
        "dot_product": float(A @ B),
        "norm_a": float(na), "norm_b": float(nb),
        "euclidean_distance": float(np.linalg.norm(A - B)),
        "cosine_similarity": cos,
        "cosine_formula": "cos(θ) = (A · B) / (‖A‖ ‖B‖)",
        "angle_degrees": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))) if cos is not None else None,
    }


def matrix_ops(a: list[list[float]], b: list[list[float]] | None = None) -> dict:
    A = np.asarray(a, dtype=float)
    if A.ndim != 2:
        raise ValueError("Matrix A must be 2-dimensional")
    out: dict = {"shape_a": list(A.shape), "transpose_a": A.T.tolist()}
    if A.shape[0] == A.shape[1]:
        out["determinant_a"] = float(np.linalg.det(A))
        out["trace_a"] = float(np.trace(A))
        out["rank_a"] = int(np.linalg.matrix_rank(A))
        if abs(out["determinant_a"]) > 1e-12:
            out["inverse_a"] = np.linalg.inv(A).tolist()
        else:
            out["inverse_a"] = None
            out["inverse_note"] = "Matrix is singular (determinant ≈ 0): no inverse."
        vals, _ = np.linalg.eig(A)
        out["eigenvalues_a"] = [float(v.real) if abs(v.imag) < 1e-12 else f"{v.real:.4f}{v.imag:+.4f}i" for v in vals]
    else:
        out["rank_a"] = int(np.linalg.matrix_rank(A))
    out["singular_values_a"] = np.linalg.svd(A, compute_uv=False).tolist()
    if b is not None:
        B = np.asarray(b, dtype=float)
        out["shape_b"] = list(B.shape)
        if A.shape == B.shape:
            out["addition"] = (A + B).tolist()
            out["elementwise_product"] = (A * B).tolist()
        if A.shape[1] == B.shape[0]:
            out["matrix_product"] = (A @ B).tolist()
        else:
            out["matrix_product_note"] = f"A{A.shape} @ B{B.shape} is undefined: inner dimensions differ."
    return out


def embedding_statistics(E: np.ndarray) -> dict:
    """Statistics of a real embedding matrix (n_chunks × dim)."""
    norms = np.linalg.norm(E, axis=1)
    # Mean pairwise cosine (off-diagonal) as a measure of how clustered the space is
    n = len(E)
    if n > 1:
        unit = E / np.where(norms[:, None] == 0, 1, norms[:, None])
        sim = unit @ unit.T
        mean_sim = float((sim.sum() - np.trace(sim)) / (n * (n - 1)))
    else:
        mean_sim = None
    return {
        "shape": list(E.shape),
        "dtype": str(E.dtype),
        "mean": float(E.mean()), "std": float(E.std()),
        "min": float(E.min()), "max": float(E.max()),
        "norm_mean": float(norms.mean()), "norm_min": float(norms.min()), "norm_max": float(norms.max()),
        "mean_pairwise_cosine": mean_sim,
        "memory_bytes": int(E.nbytes),
        "per_dimension_variance_top5": np.sort(E.var(axis=0))[::-1][:5].tolist(),
    }


def pca_variance(E: np.ndarray, components: int = 10) -> dict:
    """PCA via SVD of the centred matrix: explained-variance ratios."""
    if len(E) < 2:
        raise ValueError("Need at least 2 vectors")
    X = E - E.mean(axis=0)
    _, s, _ = np.linalg.svd(X, full_matrices=False)
    var = s ** 2 / max(len(E) - 1, 1)
    ratio = var / var.sum() if var.sum() else var
    c = min(components, len(ratio))
    return {"explained_variance_ratio": ratio[:c].tolist(), "cumulative": np.cumsum(ratio)[:c].tolist(),
            "method": "SVD of mean-centred embedding matrix (numpy.linalg.svd)"}
