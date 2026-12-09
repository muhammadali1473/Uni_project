"""Text preprocessing with NLTK (tokenisation, stop-words, lemmatisation, keywords) and spaCy (NER).

NLTK corpora are downloaded on first use. If the download is impossible (offline) we fall back to
scikit-learn's built-in stop-word list and skip lemmatisation, and we say so in the returned stats.
"""
import logging
import re
from collections import Counter
from functools import lru_cache

import nltk
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

logger = logging.getLogger(__name__)

_TOKENIZER = RegexpTokenizer(r"[A-Za-z][A-Za-z\-']+|\d+(?:\.\d+)?")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n{2,}")


@lru_cache
def _nltk_resources() -> dict:
    status = {"stopwords": False, "wordnet": False}
    for key, path, pkg in (
        ("stopwords", "corpora/stopwords", "stopwords"),
        ("wordnet", "corpora/wordnet", "wordnet"),
    ):
        try:
            nltk.data.find(path)
            status[key] = True
        except LookupError:
            try:
                status[key] = bool(nltk.download(pkg, quiet=True))
            except Exception:
                status[key] = False
    return status


@lru_cache
def _stopwords() -> frozenset:
    if _nltk_resources()["stopwords"]:
        try:
            from nltk.corpus import stopwords

            return frozenset(stopwords.words("english"))
        except Exception:
            pass
    return frozenset(ENGLISH_STOP_WORDS)


@lru_cache
def _lemmatizer():
    if _nltk_resources()["wordnet"]:
        try:
            from nltk.stem import WordNetLemmatizer

            lem = WordNetLemmatizer()
            lem.lemmatize("tests")  # forces corpus load; raises if unusable
            return lem
        except Exception:
            return None
    return None


def clean_text(text: str) -> str:
    """Normalise whitespace, strip control chars, repair hyphenated line breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[•●▪‣]", "-", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    return parts


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKENIZER.tokenize(text)]


def remove_stopwords(tokens: list[str]) -> list[str]:
    sw = _stopwords()
    return [t for t in tokens if t not in sw and len(t) > 1]


def lemmatize(tokens: list[str]) -> list[str]:
    lem = _lemmatizer()
    if lem is None:
        return tokens
    return [lem.lemmatize(t) for t in tokens]


def preprocess_for_ml(text: str) -> str:
    """Analyzer-friendly string used by TF-IDF: lower-cased, stop-words removed, lemmatised."""
    return " ".join(lemmatize(remove_stopwords(tokenize(clean_text(text)))))


def extract_keywords(text: str, top_n: int = 10) -> list[dict]:
    """Frequency-based keywords over lemmatised, stop-word-filtered tokens."""
    toks = [t for t in lemmatize(remove_stopwords(tokenize(text))) if not t.isdigit() and len(t) > 2]
    counts = Counter(toks)
    total = sum(counts.values()) or 1
    return [{"keyword": w, "count": c, "frequency": round(c / total, 4)} for w, c in counts.most_common(top_n)]


@lru_cache
def _spacy_nlp():
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    except Exception:
        return None


def named_entities(text: str, limit: int = 30) -> dict:
    nlp = _spacy_nlp()
    if nlp is None:
        return {"available": False, "reason": "spaCy model en_core_web_sm is not installed "
                "(run: python -m spacy download en_core_web_sm)", "entities": []}
    doc = nlp(text[:100_000])
    counts = Counter((e.text.strip(), e.label_) for e in doc.ents if len(e.text.strip()) > 1)
    ents = [{"text": t, "label": l, "count": c} for (t, l), c in counts.most_common(limit)]
    return {"available": True, "entities": ents}


def preprocess_report(text: str) -> dict:
    """Every stage of the pipeline, with real statistics — powers the Data Preprocessing lab."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    no_stop = remove_stopwords(tokens)
    lemmas = lemmatize(no_stop)
    res = _nltk_resources()
    return {
        "original_text": text[:5000],
        "cleaned_text": cleaned[:5000],
        "tokens": tokens[:300],
        "tokens_without_stopwords": no_stop[:300],
        "lemmas": lemmas[:300],
        "sentences": split_sentences(cleaned)[:30],
        "keywords": extract_keywords(cleaned, 15),
        "entities": named_entities(cleaned[:20000]),
        "stats": {
            "original_chars": len(text),
            "cleaned_chars": len(cleaned),
            "token_count": len(tokens),
            "unique_tokens": len(set(tokens)),
            "tokens_after_stopword_removal": len(no_stop),
            "stopwords_removed": len(tokens) - len(no_stop),
            "unique_lemmas": len(set(lemmas)),
            "sentence_count": len(split_sentences(cleaned)),
            "lemmatizer": "NLTK WordNetLemmatizer" if _lemmatizer() else "unavailable (tokens left unchanged)",
            "stopword_list": "NLTK english" if res["stopwords"] else "scikit-learn ENGLISH_STOP_WORDS (fallback)",
        },
    }
