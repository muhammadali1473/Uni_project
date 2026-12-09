"""Matplotlib charts used by the app."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_generator import LABELS

COLORS = {"Poor": "#d9534f", "Average": "#f0ad4e", "Good": "#5cb85c"}


def class_distribution(df):
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df["label"].value_counts().reindex(LABELS)
    ax.bar(counts.index, counts.values, color=[COLORS[l] for l in counts.index])
    ax.set_title("Cohort performance distribution")
    ax.set_ylabel("Students")
    return fig


def attendance_vs_marks(df):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for l in LABELS:
        s = df[df["label"] == l]
        ax.scatter(s["attendance"], s["prev_marks"], s=14, alpha=.7, color=COLORS[l], label=l)
    ax.set_xlabel("Attendance %")
    ax.set_ylabel("Previous marks")
    ax.set_title("Attendance vs marks")
    ax.legend()
    return fig


def student_trend(terms, forecast):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(1, len(terms) + 1)
    ax.plot(x, terms, marker="o", label="Actual")
    ax.plot([x[-1], x[-1] + 1], [terms[-1], forecast], "--", marker="x", color="red",
            label="Forecast")
    ax.set_xticks(list(x) + [x[-1] + 1])
    ax.set_xlabel("Term")
    ax.set_ylabel("Score")
    ax.set_title("Academic trend and next-term forecast")
    ax.legend()
    return fig


def confusion_heatmap(M, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, M[i, j], ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    return fig


def model_comparison(names, accs):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(names, [a * 100 for a in accs], color=["#888", "#4a90d9", "#2c3e50"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy %")
    ax.set_title("Model comparison")
    for i, a in enumerate(accs):
        ax.text(i, a * 100 + 1, f"{a * 100:.1f}", ha="center")
    return fig
