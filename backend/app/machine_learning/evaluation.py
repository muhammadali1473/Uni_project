"""Model evaluation: accuracy, precision, recall, F1, confusion matrix, classification report.

Everything is computed with scikit-learn from real predictions on held-out (or cross-validated) data.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def evaluate_predictions(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> dict:
    labels = labels or sorted(set(y_true) | set(y_pred))
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "n_evaluated": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(float(p_w), 4),
        "recall_weighted": round(float(r_w), 4),
        "f1_weighted": round(float(f_w), 4),
        "precision_macro": round(float(p_m), 4),
        "recall_macro": round(float(r_m), 4),
        "f1_macro": round(float(f_m), 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": {
            k: ({m: round(float(v), 4) for m, v in val.items()} if isinstance(val, dict) else round(float(val), 4))
            for k, val in report.items()
        },
        "support_per_class": {l: int(np.sum(np.array(y_true) == l)) for l in labels},
    }
