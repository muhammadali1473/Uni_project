"""Explanations, interventions and a 'path to next level' optimizer."""
import itertools
import numpy as np
from data_generator import FEATURES, LABELS

NICE = {"prev_marks": "Previous marks", "attendance": "Attendance %",
        "assignment": "Assignment score", "study_hours": "Weekly study hours"}
LIMITS = {"prev_marks": 100, "attendance": 100, "assignment": 100, "study_hours": 35}
STEP = {"prev_marks": 2, "attendance": 2, "assignment": 2, "study_hours": 1}


def explain(x, df):
    """Rank features by distance (in SDs) from the cohort's 'Good' average."""
    good = df[df["label"] == "Good"][FEATURES].mean()
    sd = df[FEATURES].std()
    gaps = {f: (x[i] - good[f]) / sd[f] for i, f in enumerate(FEATURES)}
    return sorted(gaps.items(), key=lambda kv: kv[1])


def interventions(x, df, label):
    notes = []
    for f, z in explain(x, df)[:2]:
        if z < -0.3:
            notes.append(f"Improve {NICE[f].lower()} (about {abs(z):.1f} SD below high performers).")
    if label == "Poor":
        notes.append("Schedule a mentoring session and weekly progress check-ins.")
    elif label == "Average":
        notes.append("Set targeted goals on the weakest area to reach the Good band.")
    else:
        notes.append("Maintain habits; consider peer-tutoring to consolidate learning.")
    return notes


def path_to_next(model, x, max_changes=2, max_steps=12):
    """Cheapest change (<= max_changes features) that lifts the predicted class.

    Returns (cost_in_steps, {feature: increase}) or None if already Good / unreachable.
    """
    x = np.asarray(x, dtype=float)
    cur = LABELS.index(model.predict(x[None, :])[0])
    if cur == 2:
        return None
    best = None
    combos = itertools.chain.from_iterable(
        itertools.combinations(range(4), r) for r in range(1, max_changes + 1))
    for combo in combos:
        for steps in itertools.product(range(1, max_steps + 1), repeat=len(combo)):
            y = x.copy()
            for i, s in zip(combo, steps):
                f = FEATURES[i]
                y[i] = min(LIMITS[f], y[i] + s * STEP[f])
            if LABELS.index(model.predict(y[None, :])[0]) > cur:
                cost = sum(steps)
                if best is None or cost < best[0]:
                    best = (cost, {FEATURES[i]: round(float(y[i] - x[i]), 1) for i in combo})
    return best
