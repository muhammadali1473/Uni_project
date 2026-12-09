"""ML tests: classifier honesty rules, evaluation maths, K-Means, visualisation."""
import base64

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from app.machine_learning import classifier, clustering
from app.machine_learning.evaluation import evaluate_predictions
from app.data_science import visualization as viz
from tests.conftest import ML_CORPUS


def _examples(n_per_class=6):
    return [(t, label) for label, texts in ML_CORPUS.items() for t in texts[:n_per_class]]


def test_train_refuses_insufficient_data():
    with pytest.raises(ValueError, match="Not enough labelled data"):
        classifier.train([("only one example here with words", "Machine Learning")], scope="t_small")
    with pytest.raises(ValueError):
        classifier.train([(t, "Programming") for t in ML_CORPUS["Programming"]], scope="t_oneclass")


def test_classifier_trains_predicts_and_reports_real_metrics():
    res = classifier.train(_examples(), scope="t_ok")
    assert set(res["algorithms"]) == {"logistic_regression", "naive_bayes"}
    m = res["algorithms"]["logistic_regression"]["metrics"]
    assert "cross-validation" in m["protocol"]  # 6 per class → CV, not a fake hold-out
    assert 0 <= m["accuracy"] <= 1 and len(m["confusion_matrix"]) == 3
    pred = classifier.predict("Convolutional networks for image recognition and pixel filters", "logistic_regression", "t_ok")
    assert pred["label"] == "Computer Vision"
    assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert 0 < pred["confidence"] <= 1


def test_predict_without_model_raises():
    with pytest.raises(LookupError):
        classifier.predict("hello there world again", "naive_bayes", "no_such_scope")


def test_metrics_with_tiny_class_report_unavailable():
    ex = _examples(6)[:12] + [("Python decorators wrap functions to extend behaviour dynamically", "Programming"),
                              ("Another programming sample about recursion and loops", "Programming")]
    res = classifier.train(ex, scope="t_tiny")
    metrics = res["algorithms"]["naive_bayes"]["metrics"]
    assert metrics.get("available") is False and "reason" in metrics  # no fabricated accuracy


def test_evaluation_matches_sklearn():
    y_true = ["a", "a", "b", "b", "c", "c", "c"]
    y_pred = ["a", "b", "b", "b", "c", "a", "c"]
    r = evaluate_predictions(y_true, y_pred)
    assert r["accuracy"] == round(accuracy_score(y_true, y_pred), 4)
    assert r["f1_macro"] == round(f1_score(y_true, y_pred, average="macro"), 4)
    assert r["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 2]]


def test_kmeans_recovers_separated_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(loc=c, scale=0.1, size=(15, 4)) for c in (0, 5, 10)]).astype("float32")
    texts = ([f"neural network training epoch {i}" for i in range(15)] +
             [f"image pixel convolution filter {i}" for i in range(15)] +
             [f"python function loop variable {i}" for i in range(15)])
    res = clustering.cluster_chunks(X, texts, k=3)
    assert res["k"] == 3 and res["silhouette"] > 0.8
    assert len(set(res["labels"][:15])) == 1 and len(set(res["labels"])) == 3
    assert all(c["keywords"] for c in res["clusters"]) and len(res["pca_coords"]) == 45
    auto = clustering.cluster_chunks(X, texts)
    assert auto["k"] == 3 and auto["k_sweep"]  # silhouette picked the right k


def test_kmeans_needs_enough_chunks():
    with pytest.raises(ValueError):
        clustering.cluster_chunks(np.zeros((2, 3)), ["a", "b"])


def _is_png(b64: str) -> bool:
    return base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"


def test_visualizations_generate_pngs():
    import pandas as pd

    assert _is_png(viz.bar_counts(pd.Series({"pdf": 3, "docx": 2}), "t", "n")["image_base64"])
    assert _is_png(viz.histogram(pd.Series([100, 250, 400, 120]), "t", "w")["image_base64"])
    assert _is_png(viz.confusion_heatmap([[3, 1], [0, 4]], ["a", "b"])["image_base64"])
    assert _is_png(viz.heatmap(np.eye(3), list("abc"), list("abc"), "t")["image_base64"])
    assert _is_png(viz.cluster_scatter(np.random.rand(10, 2), [0, 1] * 5)["image_base64"])
    assert viz.bar_counts(pd.Series(dtype=int), "t", "n").get("empty") is True
