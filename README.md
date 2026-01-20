## Overview
This is a lightweight reference project for building a local RAG + deep research workflow
with Ollama, Chroma, and BM25. The goal is to keep the system understandable and easy to
run from the terminal, with clear, minimal scripts.

## What It Does
- Ingests PDFs, Markdown files, and URLs into a Chroma vector store
- Builds a BM25 docstore for hybrid retrieval
- Runs a RAG pipeline with retrieve -> rerank -> synthesize
- Runs a deep-research workflow that decomposes a query and calls RAG per sub-question

## Quick Start
1) Add content:
   - Put PDFs/MD files in `source_docs/`
   - Add URLs to `source_docs/urls_to_ingest.txt` (one per line)
2) Ingest:
   - `python -m src.ingest_all`
3) Run RAG:
   - `python -m src.rag_pipeline_chroma`
4) Run Deep Research:
   - `python -m src.deep_research_chroma`

## Key Scripts
- `src/ingest_all.py`: Unified ingestion + inline BM25 regeneration
- `src/rag_pipeline_chroma.py`: Interactive RAG CLI
- `src/deep_research_chroma.py`: Interactive deep-research CLI
- `src/config.py`: Centralized paths and model names
## Docs
- `docs/ingest_all.md`
- `docs/rag_pipeline.md`
- `docs/deep_research.md`

## Notes
- All LLM model names are configurable in `config.py`.
- This repo is intentionally minimal for clarity and interview-friendly review.
