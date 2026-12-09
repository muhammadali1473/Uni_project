from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import get_settings

settings = get_settings()
_url = settings.normalized_database_url
_kwargs = (
    {"connect_args": {"check_same_thread": False, "timeout": 30}} if _url.startswith("sqlite") else {"pool_pre_ping": True}
)
engine = create_engine(_url, **_kwargs)

if _url.startswith("sqlite"):
    # WAL lets the UI poll progress while a document is being processed, without "database is locked".
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.close()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from app.database import models  # noqa: F401  (registers tables)

    Base.metadata.create_all(bind=engine)
