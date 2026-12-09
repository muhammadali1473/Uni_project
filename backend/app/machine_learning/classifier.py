"""Document classification: TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes.

Honesty rules enforced here:
  * Models are trained ONLY on labelled examples the user supplied (training_examples table) or on the
    clearly-marked public benchmark dataset. Nothing is synthesised.
  * Metrics come from a stratified hold-out split (or cross-validation when data is scarce). With too
    little data we train nothing / report no metrics, and say why.
"""
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, train_test_split, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from app.core.config import get_settings
from app.data_science.preprocessing import preprocess_for_ml
from app.machine_learning.evaluation import evaluate_predictions

logger = logging.getLogger(__name__)

CATEGORIES = [
    "Artificial Intelligence", "Machine Learning", "Deep Learning", "Data Science", "NLP",
    "Computer Vision", "Programming", "Research Papers", "Other",
]
ALGORITHMS = {"logistic_regression": "TF-IDF + Logistic Regression", "naive_bayes": "TF-IDF + Multinomial Naive Bayes"}
MIN_TOTAL = 6


def _pipeline(algorithm: str) -> Pipeline:
    vec = TfidfVectorizer(preprocessor=preprocess_for_ml, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    clf = (LogisticRegression(max_iter=2000, C=5.0) if algorithm == "logistic_regression"
           else MultinomialNB(alpha=0.5))
    return Pipeline([("tfidf", vec), ("clf", clf)])


def _model_path(algorithm: str, scope: str = "user"):
    return get_settings().model_dir / f"classifier_{scope}_{algorithm}.joblib"


def _evaluate(algorithm: str, X: list[str], y: list[str]) -> tuple[Pipeline, dict]:
    """Fit on a stratified split for honest metrics; refit the deployed model on all data."""
    counts = {l: y.count(l) for l in set(y)}
    min_count = min(counts.values())
    if min_count >= 5 and len(y) >= 20:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
        pipe = _pipeline(algorithm).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        metrics = evaluate_predictions(list(yte), list(pred), sorted(counts))
        metrics["protocol"] = f"stratified hold-out split (75% train / 25% test, n_test={len(yte)})"
    elif min_count >= 3:
        k = min(5, min_count)
        pred = cross_val_predict(_pipeline(algorithm), X, y, cv=StratifiedKFold(k, shuffle=True, random_state=42))
        metrics = evaluate_predictions(y, list(pred), sorted(counts))
        metrics["protocol"] = f"{k}-fold stratified cross-validation (data too small for a hold-out set)"
    else:
        metrics = {"available": False,
                   "reason": f"Smallest class has {min_count} example(s); need at least 3 per class for a valid evaluation."}
    final = _pipeline(algorithm).fit(X, y)
    return final, metrics


def train(examples: list[tuple[str, str]], scope: str = "user") -> dict:
    """Train both algorithms on [(text, label)] and persist them. Returns real metrics per algorithm."""
    texts = [t for t, _ in examples if t and t.strip()]
    labels = [l for t, l in examples if t and t.strip()]
    distinct = sorted(set(labels))
    if len(texts) < MIN_TOTAL or len(distinct) < 2:
        raise ValueError(
            f"Not enough labelled data: have {len(texts)} example(s) in {len(distinct)} class(es); "
            f"need at least {MIN_TOTAL} examples across 2+ classes. Label documents or import a labelled CSV first.")
    results = {}
    for algo in ALGORITHMS:
        pipe, metrics = _evaluate(algo, texts, labels)
        joblib.dump({"pipeline": pipe, "classes": list(pipe.classes_), "trained_at": datetime.now(timezone.utc).isoformat(),
                     "n_samples": len(texts), "metrics": metrics}, _model_path(algo, scope))
        results[algo] = {"name": ALGORITHMS[algo], "metrics": metrics}
    best = _best(results)
    return {"n_samples": len(texts), "classes": distinct, "class_counts": {l: labels.count(l) for l in distinct},
            "algorithms": results, "best_algorithm": best, "scope": scope}


def _best(results: dict) -> str | None:
    scored = {a: r["metrics"].get("f1_macro") for a, r in results.items() if r["metrics"].get("f1_macro") is not None}
    return max(scored, key=scored.get) if scored else next(iter(results), None)


def load(algorithm: str, scope: str = "user") -> dict | None:
    p = _model_path(algorithm, scope)
    return joblib.load(p) if p.exists() else None


def model_status(scope: str = "user") -> dict:
    out = {}
    for algo in ALGORITHMS:
        m = load(algo, scope)
        out[algo] = None if m is None else {"trained_at": m["trained_at"], "n_samples": m["n_samples"],
                                            "classes": m["classes"], "metrics": m["metrics"]}
    return out


def predict(text: str, algorithm: str | None = None, scope: str = "user") -> dict:
    algorithm = algorithm or "logistic_regression"
    bundle = load(algorithm, scope)
    if bundle is None:
        raise LookupError("No trained classifier yet. Add labelled examples and train a model first.")
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba([text])[0]
    order = np.argsort(proba)[::-1]
    classes = list(pipe.classes_)
    return {
        "label": classes[int(order[0])],
        "confidence": round(float(proba[order[0]]), 4),
        "probabilities": {classes[i]: round(float(proba[i]), 4) for i in order},
        "algorithm": ALGORITHMS[algorithm],
        "trained_on_samples": bundle["n_samples"],
    }


def train_benchmark() -> dict:
    """Train/evaluate on the public 20 Newsgroups corpus (downloads via scikit-learn).

    This is a *benchmark* to demonstrate the evaluation pipeline on a real, standard dataset. It is not the
    user's data and its labels are not the project's category list.
    """
    from sklearn.datasets import fetch_20newsgroups

    cats = ["comp.graphics", "sci.med", "sci.space", "rec.sport.baseball", "talk.politics.misc"]
    try:
        data = fetch_20newsgroups(subset="all", categories=cats, remove=("headers", "footers", "quotes"))
    except Exception as exc:
        raise RuntimeError(f"Could not download the 20 Newsgroups benchmark (network needed): {exc}") from exc
    keep = [(t, data.target_names[l]) for t, l in zip(data.data, data.target) if len(t.split()) > 20][:1500]
    res = train(keep, scope="benchmark")
    res["dataset"] = "20 Newsgroups (public benchmark), 5 categories"
    return res
