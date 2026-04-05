from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists()),
    Path(__file__).resolve().parents[2],
)
load_dotenv(ROOT_DIR / ".env")


def _resolve_path(value: str, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    if path.is_absolute():
        return path
    return (ROOT_DIR / path).resolve()


@dataclass(slots=True)
class Settings:
    google_api_key: str
    chat_model: str
    embedding_model: str
    cross_encoder_model: str
    cross_encoder_device: str
    docs_dir: Path
    chroma_dir: Path
    collection_name: str
    top_k: int
    fetch_k: int
    bm25_fetch_k: int
    cross_encoder_top_k: int
    rrf_k: int
    min_relevance: float
    max_recent_turns: int

    @classmethod
    def from_env(cls) -> "Settings":
        docs_dir = _resolve_path(os.getenv("KB_DIR", "."), ROOT_DIR)
        chroma_dir = _resolve_path(os.getenv("CHROMA_DIR", ".rag_index/chroma"), ROOT_DIR)
        chroma_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
            chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-1.5-flash-002").strip(),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip(),
            cross_encoder_model=os.getenv(
                "CROSS_ENCODER_MODEL",
                "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            ).strip(),
            cross_encoder_device=os.getenv("CROSS_ENCODER_DEVICE", "").strip(),
            docs_dir=docs_dir,
            chroma_dir=chroma_dir,
            collection_name=os.getenv("COLLECTION_NAME", "unt_regulations").strip(),
            top_k=int(os.getenv("TOP_K", "4")),
            fetch_k=int(os.getenv("FETCH_K", "8")),
            bm25_fetch_k=int(os.getenv("BM25_FETCH_K", "12")),
            cross_encoder_top_k=int(os.getenv("CROSS_ENCODER_TOP_K", "12")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            min_relevance=float(os.getenv("MIN_RELEVANCE", "0.33")),
            max_recent_turns=int(os.getenv("MAX_RECENT_TURNS", "6")),
        )
