from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

SOURCE_DOCS_DIR = str(BASE_DIR / "source_docs")
VECTOR_STORE_DIR = str(DATA_DIR / "chroma")
BM25_STORE_DIR = str(DATA_DIR / "bm25")

DEFAULT_KB_NAME = os.environ.get("DEFAULT_KB_NAME", "default")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "main_collection")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

LLM_MODEL_INGEST_SMALL = os.environ.get("LLM_MODEL_INGEST_SMALL", "qwen3:8b")
LLM_MODEL_RERANK = os.environ.get("LLM_MODEL_RERANK", "qwen3:8b")
LLM_MODEL_RAG_SYNTHESIS = os.environ.get("LLM_MODEL_RAG_SYNTHESIS", "gpt-oss:20b")
LLM_MODEL_DECOMPOSITION = os.environ.get("LLM_MODEL_DECOMPOSITION", "qwen3:8b")
LLM_MODEL_DEEP_RESEARCH_PLANNING = os.environ.get("LLM_MODEL_DEEP_RESEARCH_PLANNING", "qwen3:8b")
LLM_MODEL_DEEP_RESEARCH_SYNTHESIS = os.environ.get("LLM_MODEL_DEEP_RESEARCH_SYNTHESIS", "gpt-oss:20b")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "embeddinggemma:300m")


def ensure_directories() -> None:
    for path in (SOURCE_DOCS_DIR, VECTOR_STORE_DIR, BM25_STORE_DIR):
        Path(path).mkdir(parents=True, exist_ok=True)
