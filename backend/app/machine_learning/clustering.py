"""K-Means clustering of document chunks (scikit-learn) over their transformer embeddings.

Cluster keywords are the highest-weight TF-IDF terms among each cluster's chunks (computed on real text).
A 2-D PCA projection is returned so the frontend / Matplotlib can plot clusters.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from app.data_science.preprocessing import preprocess_for_ml


def suggest_k(X: np.ndarray, k_min: int = 2, k_max: int = 10) -> list[dict]:
    """Inertia (elbow) and silhouette score for each k — real values, no assumptions."""
    out = []
    for k in range(k_min, min(k_max, len(X) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        out.append({"k": k, "inertia": round(float(km.inertia_), 4),
                    "silhouette": round(float(silhouette_score(X, km.labels_)), 4)})
    return out


def cluster_chunks(X: np.ndarray, texts: list[str], k: int | None = None, top_terms: int = 8) -> dict:
    n = len(texts)
    if n < 4:
        raise ValueError(f"Need at least 4 chunks to cluster; have {n}. Upload more documents.")
    sweep = suggest_k(X, 2, min(10, n - 1)) if k is None else []
    if k is None:
        k = max(sweep, key=lambda r: r["silhouette"])["k"]
    k = max(2, min(k, n - 1))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    labels = km.labels_

    tf = TfidfVectorizer(preprocessor=preprocess_for_ml, max_df=0.9, sublinear_tf=True)
    T = tf.fit_transform(texts)
    terms = np.array(tf.get_feature_names_out())
    clusters = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        weights = np.asarray(T[idx].mean(axis=0)).ravel()
        kw = [str(terms[i]) for i in np.argsort(weights)[::-1][:top_terms] if weights[i] > 0]
        # chunks closest to the centroid are the most representative
        dist = np.linalg.norm(X[idx] - km.cluster_centers_[c], axis=1)
        rep = idx[np.argsort(dist)[:3]].tolist()
        clusters.append({"cluster_id": c, "size": int(len(idx)), "keywords": kw, "representative_indices": rep})

    coords = PCA(n_components=2, random_state=42).fit_transform(X) if X.shape[1] >= 2 else np.zeros((n, 2))
    return {
        "k": k,
        "labels": labels.tolist(),
        "clusters": clusters,
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "inertia": round(float(km.inertia_), 4),
        "k_sweep": sweep,
        "pca_coords": np.round(coords, 4).tolist(),
        "algorithm": "K-Means (k-means++ init, n_init=10) on L2-normalised MiniLM embeddings",
    }
