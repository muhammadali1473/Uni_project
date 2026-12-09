"""Synthetic student dataset with per-term history and a hidden performance rule."""
import numpy as np
import pandas as pd

FEATURES = ["prev_marks", "attendance", "assignment", "study_hours"]
LABELS = ["Poor", "Average", "Good"]


def generate_students(n=300, seed=42):
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)
    attendance = np.clip(rng.normal(80 + 6 * ability, 10), 40, 100)
    study = np.clip(rng.normal(12 + 3 * ability, 4), 1, 35)
    assignment = np.clip(rng.normal(70 + 9 * ability + 0.2 * (attendance - 80), 8), 0, 100)

    slope = rng.normal(0, 3, n)
    base = np.clip(rng.normal(65 + 11 * ability, 8), 25, 95)
    terms = base[:, None] + slope[:, None] * np.arange(4) + rng.normal(0, 2, (n, 4))
    terms = np.clip(terms, 0, 100)

    df = pd.DataFrame(terms, columns=["term1", "term2", "term3", "term4"])
    df.insert(0, "student_id", [f"S{i:03d}" for i in range(1, n + 1)])
    df["prev_marks"] = df["term4"]
    df["attendance"] = attendance
    df["assignment"] = assignment
    df["study_hours"] = study

    score = (0.35 * df["prev_marks"] + 0.25 * df["assignment"]
             + 0.25 * df["attendance"] + 0.15 * np.minimum(df["study_hours"] * 3, 100)
             + rng.normal(0, 2.5, n))
    df["label"] = pd.cut(score, [-np.inf, 58, 68, np.inf], labels=LABELS).astype(str)
    return df.round(1)
