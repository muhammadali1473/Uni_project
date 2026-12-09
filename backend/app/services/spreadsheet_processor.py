"""CSV / XLSX extraction with Pandas. Each sheet becomes one logical page and one table."""
from pathlib import Path

import pandas as pd

from app.services.document_types import ExtractedDocument, PageText

MAX_ROWS_IN_TEXT = 2000


def _df_to_text(df: pd.DataFrame, name: str) -> str:
    head = f"Sheet: {name}\nColumns: {', '.join(map(str, df.columns))}\nRows: {len(df)}\n"
    body = df.head(MAX_ROWS_IN_TEXT).astype(str).agg(
        lambda r: "; ".join(f"{c}={v}" for c, v in zip(df.columns, r) if v not in ("nan", "NaT", "None", "")),
        axis=1,
    )
    return head + "\n".join(body.tolist())


def extract_spreadsheet(path: Path) -> ExtractedDocument:
    result = ExtractedDocument()
    ext = path.suffix.lower()
    if ext == ".csv":
        try:
            frames = {"csv": pd.read_csv(path)}
        except UnicodeDecodeError:
            frames = {"csv": pd.read_csv(path, encoding="latin-1")}
    else:
        frames = pd.read_excel(path, sheet_name=None)
    result.metadata = {"sheets": list(frames.keys()), "sheet_count": len(frames)}
    for i, (name, df) in enumerate(frames.items(), start=1):
        df = df.dropna(how="all").dropna(axis=1, how="all")
        preview = [list(map(str, df.columns))] + df.head(50).astype(str).values.tolist()
        result.tables.append({"page": i, "sheet": str(name), "rows": preview})
        result.metadata[f"sheet_{i}_shape"] = list(df.shape)
        result.pages.append(PageText(number=i, text=_df_to_text(df, str(name)), heading=str(name)))
        result.headings.append({"text": str(name), "page": i, "level": 1})
    return result
