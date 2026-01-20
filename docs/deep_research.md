# deep_research_chroma.py

## Purpose
`deep_research_chroma.py` runs a multi-step research workflow. It decomposes a user query
into sub-questions, runs RAG on each, and synthesizes a final report with citations.

## High-level flow
1) Decompose the query into 3-5 focused sub-questions.
2) Run the RAG pipeline for each sub-question (retrieval only).
3) Aggregate and deduplicate nodes across sub-questions.
4) Synthesize a final report using the gathered evidence.

## Concepts used
- Query decomposition with an LLM agent
- Parallel RAG calls per sub-question
- Evidence aggregation and deduplication
- Final synthesis with inline citations
- Conversation memory to keep context within a session

## CLI usage
Run:
- `python -m src.deep_research_chroma`

Enter a query at the prompt to get a report.
