"""Matplotlib + Seaborn figures rendered server-side from real data and returned as base64 PNGs."""
import base64
import io

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = ["#6366f1", "#8b5cf6", "#a78bfa", "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#fb7185", "#94a3b8"]


def _pal(n: int) -> list[str]:
    """First n palette colours (cycled), so Seaborn never warns about surplus colours."""
    return (PALETTE * (n // len(PALETTE) + 1))[:max(n, 1)]


def _style(dark: bool = True) -> None:
    sns.set_theme(style="darkgrid" if dark else "whitegrid", palette=PALETTE)
    bg = "#0f1020" if dark else "#ffffff"
    fg = "#e5e7eb" if dark else "#111827"
    plt.rcParams.update({
        "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
        "axes.edgecolor": "#334155", "axes.labelcolor": fg, "text.color": fg,
        "xtick.color": fg, "ytick.color": fg, "grid.color": "#1e293b" if dark else "#e5e7eb",
        "font.size": 10, "axes.titleweight": "bold",
    })


def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _empty(title: str, msg: str, dark: bool) -> dict:
    _style(dark)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib", "empty": True}


def bar_counts(series: pd.Series, title: str, xlabel: str, dark: bool = True) -> dict:
    if series.empty:
        return _empty(title, "No data yet", dark)
    _style(dark)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=series.values, y=series.index.astype(str), hue=series.index.astype(str),
                palette=_pal(len(series)), legend=False, ax=ax, orient="h")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    for i, v in enumerate(series.values):
        ax.text(v, i, f" {v}", va="center")
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib+seaborn"}


def histogram(values: pd.Series, title: str, xlabel: str, dark: bool = True) -> dict:
    values = values.dropna()
    if values.empty:
        return _empty(title, "No data yet", dark)
    _style(dark)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(values, bins=min(20, max(len(values), 3)), kde=len(values) > 3, color=PALETTE[0], ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib+seaborn"}


def heatmap(matrix: np.ndarray, xlabels: list[str], ylabels: list[str], title: str, fmt: str = ".2f",
            cmap: str = "mako", dark: bool = True, vmin=None, vmax=None, xlabel: str = "", ylabel: str = "") -> dict:
    if matrix.size == 0:
        return _empty(title, "No data yet", dark)
    _style(dark)
    n = max(len(xlabels), len(ylabels))
    fig, ax = plt.subplots(figsize=(max(5, 0.7 * n + 3), max(4, 0.6 * n + 2)))
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap=cmap, xticklabels=xlabels, yticklabels=ylabels,
                ax=ax, vmin=vmin, vmax=vmax, cbar_kws={"shrink": 0.8})
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib+seaborn"}


def confusion_heatmap(cm: list[list[int]], labels: list[str], title: str = "Confusion matrix", dark: bool = True) -> dict:
    return heatmap(np.asarray(cm), labels, labels, title, fmt="d", cmap="rocket_r", dark=dark,
                   xlabel="Predicted", ylabel="Actual")


def metrics_bars(per_class: dict, title: str = "Per-class precision / recall / F1", dark: bool = True) -> dict:
    rows = [{"class": k, "metric": m, "score": v[m]} for k, v in per_class.items()
            if isinstance(v, dict) and "precision" in v for m in ("precision", "recall", "f1-score")]
    if not rows:
        return _empty(title, "No evaluation yet", dark)
    _style(dark)
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=df, x="class", y="score", hue="metric", palette=PALETTE[:3], ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib+seaborn"}


def cluster_scatter(coords: np.ndarray, labels: list[int], title: str = "K-Means clusters (PCA projection)",
                    dark: bool = True) -> dict:
    if len(coords) == 0:
        return _empty(title, "No clusters yet", dark)
    _style(dark)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=[f"Cluster {l}" for l in labels], palette=_pal(len(set(labels))),
                    s=55, alpha=.85, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="best", fontsize=8)
    return {"title": title, "image_base64": _to_b64(fig), "library": "matplotlib+seaborn"}
