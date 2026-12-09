"""Extraction tests: real files are generated on the fly, then parsed by the real extractors."""
import fitz
import pandas as pd
import pytest
from docx import Document as DocxDocument
from pptx import Presentation
from pptx.util import Inches

from app.services import ocr_service
from app.services.document_processor import extract


def test_pdf_extraction_text_pages_headings(tmp_path):
    p = tmp_path / "a.pdf"
    doc = fitz.open()
    for n in (1, 2):
        page = doc.new_page()
        page.insert_text((72, 90), f"Chapter {n} Overview", fontsize=24)
        page.insert_text((72, 140), "Supervised learning uses labelled data to train predictive models.", fontsize=11)
        page.insert_text((72, 160), "This body paragraph is regular sized text for the page.", fontsize=11)
    doc.set_metadata({"title": "Lecture", "author": "Prof X"})
    doc.save(p)
    r = extract(p)
    assert len(r.pages) == 2 and r.pages[0].number == 1
    assert "Supervised learning" in r.full_text
    assert r.metadata["author"] == "Prof X" and r.metadata["page_count"] == 2
    assert any("Chapter 1" in h["text"] for h in r.headings)


def test_scanned_pdf_without_ocr_warns_or_ocrs(tmp_path):
    """A page with no text layer must either be OCR'd (Tesseract present) or produce an explicit warning."""
    p = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(p)
    r = extract(p)
    if ocr_service.ocr_available():
        assert r.used_ocr or r.warnings
    else:
        assert any("Tesseract" in w for w in r.warnings)


def test_pptx_extraction_slides_titles_notes_tables(tmp_path):
    p = tmp_path / "a.pptx"
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Neural Networks"
    rows = s.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    rows.cell(0, 0).text, rows.cell(0, 1).text, rows.cell(1, 0).text, rows.cell(1, 1).text = "Model", "Acc", "CNN", "0.9"
    s.notes_slide.notes_text_frame.text = "Mention backpropagation"
    prs.save(p)
    r = extract(p)
    assert r.pages[0].number == 1 and r.pages[0].heading == "Neural Networks"
    assert "backpropagation" in r.full_text
    assert r.tables and r.tables[0]["rows"][1] == ["CNN", "0.9"]


def test_docx_extraction_headings_tables_metadata(tmp_path):
    p = tmp_path / "a.docx"
    d = DocxDocument()
    d.core_properties.author = "Ali"
    d.add_heading("Introduction", 1)
    d.add_paragraph("Deep learning uses many layered neural networks.")
    d.add_heading("Methods", 1)
    d.add_paragraph("We train with gradient descent.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(1, 1).text = "a", "b"
    d.save(p)
    r = extract(p)
    assert [h["text"] for h in r.headings] == ["Introduction", "Methods"]
    assert r.metadata["author"] == "Ali"
    assert len(r.tables) == 1
    assert "gradient descent" in r.full_text


def test_csv_and_xlsx_processing(tmp_path):
    df = pd.DataFrame({"model": ["svm", "cnn"], "accuracy": [0.81, 0.93]})
    csv, xlsx = tmp_path / "a.csv", tmp_path / "a.xlsx"
    df.to_csv(csv, index=False)
    with pd.ExcelWriter(xlsx) as xw:
        df.to_excel(xw, sheet_name="S1", index=False)
        df.to_excel(xw, sheet_name="S2", index=False)
    rc, rx = extract(csv), extract(xlsx)
    assert "accuracy=0.93" in rc.full_text and rc.tables[0]["rows"][0] == ["model", "accuracy"]
    assert rx.metadata["sheet_count"] == 2 and len(rx.pages) == 2


def test_text_markdown_html(tmp_path):
    (tmp_path / "a.md").write_text("# Title\nSome text\n## Sub\nMore")
    (tmp_path / "a.html").write_text("<html><script>x=1</script><h1>Head</h1><p>Body text</p></html>")
    md, html = extract(tmp_path / "a.md"), extract(tmp_path / "a.html")
    assert [h["text"] for h in md.headings] == ["Title", "Sub"]
    assert "Body text" in html.full_text and "x=1" not in html.full_text


def test_unsupported_type_rejected(tmp_path):
    f = tmp_path / "a.exe"
    f.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        extract(f)


def test_ocr_status_and_error_when_missing():
    st = ocr_service.ocr_status()
    assert set(st) == {"available", "path", "version"}
    if not st["available"]:
        with pytest.raises(RuntimeError, match="Tesseract"):
            ocr_service.ocr_image_bytes(b"not-an-image")


@pytest.mark.skipif(not ocr_service.ocr_available(), reason="Tesseract binary not installed")
def test_ocr_reads_rendered_text():
    page = fitz.open().new_page()
    page.insert_text((50, 100), "HELLO INTELLIRAG", fontsize=40)
    png = page.get_pixmap(dpi=150).tobytes("png")
    assert "INTELLIRAG" in ocr_service.ocr_image_bytes(png).upper()
