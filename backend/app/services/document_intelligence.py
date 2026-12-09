"""Document-intelligence tasks (summaries, concepts, questions, flashcards…) driven by Grok over real extracted text.

Long documents are sampled evenly by chunk so the whole document is represented within the context budget.
"""
import numpy as np
from sqlalchemy.orm import Session

from app.database.models import Chunk, Document
from app.services import grok_service

CHAR_BUDGET = 28000

FORMAT_PROMPTS = {
    "paragraph": "Write a clear summary in 2-4 paragraphs.",
    "bullets": "Summarise as concise bullet points grouped under short headings.",
    "key_points": "Extract the 8-12 most important key points as a numbered list.",
    "concepts": "Extract the important concepts. For each give a one-line explanation.",
    "definitions": "Extract definitions of technical terms found in the text as a glossary: **Term** — definition.",
    "topics": "Identify the main topics covered, each with a one-sentence description.",
    "research_explanation": ("Explain this research paper: problem, method, data, results, contributions and "
                             "limitations, in plain language for a student."),
    "exam_notes": "Write structured exam revision notes with headings, bullets, formulas and likely exam points.",
}

QUESTION_PROMPTS = {
    "mcq": ("Write {n} multiple-choice questions ({d} difficulty). Each has 4 options (A-D), the correct answer, "
            "and a one-line explanation. Number them."),
    "short": "Write {n} short-answer questions ({d}) each followed by a model answer of 2-3 sentences.",
    "long": "Write {n} long-answer/essay questions ({d}) each followed by a marking outline of key points.",
    "flashcards": "Create {n} flashcards ({d}) in the form: **Q:** ... / **A:** ...",
    "exam_notes": "Write exam preparation notes covering the {n} most examinable topics ({d} level).",
}


def gather_text(db: Session, document_ids: list[str], budget: int = CHAR_BUDGET) -> tuple[str, list[Document]]:
    docs = db.query(Document).filter(Document.id.in_(document_ids), Document.status == "processed").all()
    if not docs:
        raise LookupError("None of the selected documents are processed yet.")
    per_doc = budget // len(docs)
    parts = []
    for d in docs:
        chunks = db.query(Chunk).filter(Chunk.document_id == d.id).order_by(Chunk.chunk_index).all()
        total = sum(len(c.text) for c in chunks)
        if total <= per_doc:
            body = "\n".join(c.text for c in chunks)
        else:  # evenly spaced chunks so the whole document is represented
            n_keep = max(1, int(per_doc / (total / len(chunks))))
            idx = sorted(set(np.linspace(0, len(chunks) - 1, n_keep).astype(int).tolist()))
            body = "\n".join(chunks[i].text for i in idx)[:per_doc]
        parts.append(f"=== DOCUMENT: {d.filename} ===\n{body}")
    return "\n\n".join(parts), docs


async def run(db: Session, document_ids: list[str], instruction: str, extra: str | None = None) -> dict:
    text, docs = gather_text(db, document_ids)
    system = ("You are IntelliRAG's document-intelligence engine. Work ONLY from the provided document text; "
              "do not add outside facts. Use Markdown.")
    user = f"{instruction}\n{extra or ''}\n\nDOCUMENTS:\n{text}"
    out = await grok_service.complete([{"role": "system", "content": system}, {"role": "user", "content": user}])
    return {"output": out, "documents": [{"id": d.id, "filename": d.filename} for d in docs]}


async def summarize(db: Session, ids: list[str], fmt: str, instructions: str | None) -> dict:
    return await run(db, ids, FORMAT_PROMPTS[fmt], instructions)


async def generate_questions(db: Session, ids: list[str], kind: str, count: int, difficulty: str) -> dict:
    return await run(db, ids, QUESTION_PROMPTS[kind].format(n=count, d=difficulty))
