"""Statistical analysis of the document corpus using NumPy / Pandas."""
import numpy as np
import pandas as pd


def corpus_statistics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"available": False, "reason": "No documents yet."}
    out: dict = {"available": True, "documents": int(len(df))}
    num = df.select_dtypes(include=[np.number]).drop(columns=["used_ocr"], errors="ignore")
    stats = {}
    for col in ("words", "pages", "size_kb", "words_per_page"):
        if col in num and num[col].notna().any():
            s = num[col].dropna()
            stats[col] = {"mean": round(float(s.mean()), 2), "median": round(float(s.median()), 2),
                          "std": round(float(s.std(ddof=0)), 2), "min": float(s.min()), "max": float(s.max()),
                          "q1": round(float(s.quantile(.25)), 2), "q3": round(float(s.quantile(.75)), 2)}
    out["distributions"] = stats
    out["by_file_type"] = df["file_type"].value_counts().to_dict()
    out["by_category"] = df["category"].value_counts().to_dict()
    out["by_status"] = df["status"].value_counts().to_dict()
    return out


def correlation_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("pages", "words", "size_kb", "words_per_page", "confidence") if c in df.columns]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    sub = sub.loc[:, sub.nunique() > 1]
    return sub.corr(method="pearson")
