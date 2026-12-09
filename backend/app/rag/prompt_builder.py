"""Builds grounded prompts for Grok from retrieved context, custom instructions and chat history."""
from app.rag.citations import label

BASE_RULES = (
    "You are IntelliRAG, an AI research assistant for university students. "
    "Ground every factual claim in the numbered SOURCES provided and cite them inline like [1] or [2][3]. "
    "If the sources do not contain the answer, say clearly that the uploaded documents do not cover it — "
    "do not invent facts or citations. Format answers in Markdown (use fenced code blocks for code)."
)

MODE_RULES = {
    "document": "Use ONLY the document sources below. If they are insufficient, say so explicitly.",
    "web": "Use ONLY the web sources below. If they are insufficient or absent, say that no live research was available.",
    "combined": "Use both document and web sources. Prefer the user's documents; clearly separate what comes from the web.",
}

STYLE_PRESETS = {
    "simple": "Explain in simple English.",
    "university": "Explain in university-level technical detail.",
    "examples": "Include practical examples.",
    "short_notes": "Produce short revision notes.",
    "detailed_notes": "Produce detailed structured notes with headings.",
    "bullets": "Answer in bullet points.",
    "words_500": "Write an explanation of about 500 words.",
    "teacher": "Explain like a patient teacher, step by step.",
    "compare": "Structure the answer as a comparison (include a Markdown table where helpful).",
    "exam": "Generate exam-preparation material: key points, likely questions and model answers.",
}


def build_messages(question: str, sources: list[dict], mode: str, history: list[dict],
                   instructions: str | None = None, style: str | None = None,
                   no_context_note: str | None = None) -> list[dict]:
    ctx = []
    for s in sources:
        body = s["snippet_full"] if "snippet_full" in s else s["snippet"]
        hint = f" - retrieved for: {s['for_question']}" if s.get("for_question") else ""
        ctx.append(f"[{s['index']}] ({label(s)}{hint})\n{body}")
    context_block = "\n\n".join(ctx) if ctx else "(no sources were retrieved)"
    system = [BASE_RULES, MODE_RULES.get(mode, MODE_RULES["document"])]
    if style in STYLE_PRESETS:
        system.append(STYLE_PRESETS[style])
    if instructions and instructions.strip():
        system.append(f"Additional user instructions: {instructions.strip()[:1000]}")
    if no_context_note:
        system.append(no_context_note)
    messages = [{"role": "system", "content": "\n".join(system)}]
    for m in history[-8:]:
        messages.append({"role": m["role"], "content": m["content"][:4000]})
    messages.append({"role": "user", "content": f"SOURCES:\n{context_block}\n\nQUESTION: {question}"})
    return messages
