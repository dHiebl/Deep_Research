# rag_pipeline_chroma.py

## Purpose
`rag_pipeline_chroma.py` provides an interactive CLI to run a RAG workflow over the
Chroma + BM25 knowledge base built by ingestion.

## High-level flow
1) Load Chroma vectors and the BM25 docstore.
2) Retrieve candidates from both retrievers (dense + lexical).
3) Fuse results with reciprocal rerank.
4) Rerank with an LLM.
5) Synthesize a final answer with citations.

## Concepts used
- Hybrid retrieval: vector similarity + BM25
- Query fusion with reciprocal reranking
- LLM reranking to improve relevance
- Synthesis with a system prompt and inline citations

## CLI usage
Run:
- `python -m src.rag_pipeline_chroma`

Enter a query at the prompt to get a response.
