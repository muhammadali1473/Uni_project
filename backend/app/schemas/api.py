"""Pydantic request/response schemas."""
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["document", "web", "combined"]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    mode: Mode = "document"
    document_ids: list[str] | None = None
    category: str | None = None
    instructions: str | None = Field(default=None, max_length=1500)
    style: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0, le=1)
    regenerate: bool = False


class ResearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    max_results: int = Field(default=5, ge=1, le=10)
    synthesize: bool = False


class SummarizeRequest(BaseModel):
    document_ids: list[str] = Field(min_length=1)
    format: Literal["paragraph", "bullets", "key_points", "concepts", "definitions", "topics",
                    "research_explanation", "exam_notes"] = "paragraph"
    instructions: str | None = None


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2)
    method: Literal["tfidf", "semantic", "both"] = "both"
    explain: bool = True


class QuestionRequest(BaseModel):
    document_ids: list[str] = Field(min_length=1)
    kind: Literal["mcq", "short", "long", "flashcards", "exam_notes"] = "mcq"
    count: int = Field(default=5, ge=1, le=25)
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class DocumentPatch(BaseModel):
    category: str | None = None
    user_label: str | None = None


class LabelRequest(BaseModel):
    label: str
    text: str | None = None
    document_id: str | None = None


class TrainRequest(BaseModel):
    pass


class ClassifyRequest(BaseModel):
    text: str | None = None
    document_id: str | None = None
    algorithm: Literal["logistic_regression", "naive_bayes"] = "logistic_regression"


class ClusterRequest(BaseModel):
    k: int | None = Field(default=None, ge=2, le=20)
    document_ids: list[str] | None = None


class SimilarityRequest(BaseModel):
    document_ids: list[str] | None = None
    texts: list[str] | None = None
    method: Literal["tfidf", "semantic", "both"] = "both"


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.0, ge=0, le=1)
    document_ids: list[str] | None = None
    category: str | None = None


class PreprocessRequest(BaseModel):
    text: str | None = None
    document_id: str | None = None


class VectorOpsRequest(BaseModel):
    a: list[float] = Field(min_length=1, max_length=2000)
    b: list[float] = Field(min_length=1, max_length=2000)


class MatrixOpsRequest(BaseModel):
    a: list[list[float]]
    b: list[list[float]] | None = None
