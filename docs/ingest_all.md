# ingest_all.py

## Purpose
`ingest_all.py` is the unified ingestion pipeline. It loads PDFs, Markdown files, and URLs
from `source_docs/`, creates embeddings with Ollama, and stores vectors in Chroma. It also
builds a BM25 docstore for hybrid retrieval.

## High-level flow
1) Discover sources in `source_docs/` and `source_docs/urls_to_ingest.txt`.
2) Hash each source to skip unchanged content via `manifest.json`.
3) Load content:
   - PDFs/URLs via Docling
   - Markdown as a single node
4) Run lightweight extraction (title, keywords, summary).
5) Embed and upsert nodes into Chroma.
6) Persist the document store and update the manifest.
7) Regenerate BM25 docstore from Chroma.

## Concepts used
- Chroma vector store for dense retrieval
- Ollama embeddings for vectorization
- BM25 docstore for lexical retrieval
- Simple metadata extraction (title/keywords/summary)
- Content hashing for incremental ingestion

## Outputs
- Chroma vectors: `data/chroma/<kb_name>/`
- BM25 docstore: `data/bm25/<kb_name>/bm25_docstore.json`
