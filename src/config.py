"""All settings in one place, read from .env."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env",override=True)


@dataclass(frozen=True)
class Settings:
    db_path: Path = ROOT / os.getenv("DB_PATH", "data/sales.db")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    api_key: str = os.getenv("API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_model: str = os.getenv("LLM_MODEL", "gemma4:e4b")
    llm_api_key: str = os.getenv("LLM_API_KEY", "not-needed")
    llm_proxy_key: str = os.getenv("LLM_PROXY_KEY", "")
    api_base_url: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    embed_provider: str = os.getenv("EMBED_PROVIDER", "local")
    embed_model: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    embed_base_url: str = os.getenv("EMBED_BASE_URL", "")
    embed_api_key: str = os.getenv("EMBED_API_KEY", "")
    rag_min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.30"))

settings = Settings()
