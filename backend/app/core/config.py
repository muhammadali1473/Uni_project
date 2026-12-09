"""Application settings, loaded from environment variables / .env (never from the frontend)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]  # backend/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    app_name: str = "IntelliRAG"
    environment: str = "development"

    # --- Grok / xAI ---
    xai_api_key: str = ""
    xai_model: str = "grok-4"
    xai_base_url: str = "https://api.x.ai/v1"

    # --- Web research (Tavily) ---
    tavily_api_key: str = ""

    # --- Storage ---
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'intellirag.db').as_posix()}"
    data_dir: Path = BASE_DIR / "data"

    # --- Embeddings / RAG ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120  # characters
    top_k: int = 6
    similarity_threshold: float = 0.20

    # --- Upload limits ---
    max_upload_mb: int = 25
    allowed_extensions: str = (
        "pdf,ppt,pptx,doc,docx,txt,csv,xlsx,xls,md,markdown,json,html,htm,rtf,png,jpg,jpeg,tiff,bmp"
    )

    # --- Security ---
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    rate_limit_per_minute: int = 120
    app_api_key: str = ""  # optional shared secret; if set, clients must send X-API-Key

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def extension_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_extensions.split(",") if e.strip()}

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def normalized_database_url(self) -> str:
        """Render hands out postgres:// URLs; SQLAlchemy + psycopg3 wants postgresql+psycopg://."""
        url = self.database_url.strip() or f"sqlite:///{(BASE_DIR / 'data' / 'intellirag.db').as_posix()}"
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://"):]
        return url

    def ensure_dirs(self) -> None:
        for d in (self.upload_dir, self.index_dir, self.model_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
