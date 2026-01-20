import asyncio
import os
from typing import Union, List, Any, Dict, Optional

from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.postprocessor.llm_rerank import LLMRerank

from llama_index.llms.ollama import Ollama
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from llama_index.core import Settings
from llama_index.core.chat_engine.types import ChatMessage
from llama_index.core.schema import NodeWithScore

# Custom Exception for RAG Pipeline specific errors
class RagPipelineError(Exception):
    pass

import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.storage.docstore import SimpleDocumentStore

from .config import (
    VECTOR_STORE_DIR,
    BM25_STORE_DIR,
    DEFAULT_KB_NAME,
    EMBED_MODEL_NAME,
    OLLAMA_BASE_URL,
    CHROMA_COLLECTION,
    LLM_MODEL_RERANK,
    LLM_MODEL_RAG_SYNTHESIS,
)
from .prompts import SYNTHESIS_SYSTEM_PROMPT

# --- Configuration ---
DEFAULT_PERSIST_DIR = os.path.join(VECTOR_STORE_DIR, DEFAULT_KB_NAME)
# BM25_DOCSTORE_PATH is now derived dynamically inside the pipeline
SYNTHESIZE_LLM_MODEL = LLM_MODEL_RAG_SYNTHESIS
DEFAULT_TIMEOUT = 1000.0
DEFAULT_TOP_K_RETRIEVE = 20
DEFAULT_TOP_N_RERANK = 10

async def run_rag_pipeline(
    query: str,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    embed_model_instance: Optional[BaseEmbedding] = None,
    rerank_llm_instance: Optional[LLM] = None,
    synthesize_llm_instance: Optional[LLM] = None,
    rerank_model_name: str = LLM_MODEL_RERANK,
    synthesize_model_name: str = SYNTHESIZE_LLM_MODEL,
    request_timeout: float = DEFAULT_TIMEOUT,
    similarity_top_k: int = DEFAULT_TOP_K_RETRIEVE,
    rerank_top_n: int = DEFAULT_TOP_N_RERANK,
    verbose: bool = True,
    synthesize_response: bool = True,
    synthesis_thinking: bool = False,
) -> Dict[str, Any]:
    """
    Executes a Retrieve-Rerank-Synthesize RAG pipeline for a given query.
    Yields events for progress, tokens, and final results.

    Args:
        query: The query string to process.
        persist_dir: Directory where the index is stored.
        embed_model_instance: Optional pre-instantiated embedding model.
        rerank_llm_instance: Optional pre-instantiated reranking LLM.
        synthesize_llm_instance: Optional pre-instantiated synthesis LLM.
        rerank_model_name: Name of the Ollama model for reranking.
        synthesize_model_name: Name of the Ollama model for synthesis.
        request_timeout: Timeout for Ollama requests.
        similarity_top_k: Number of nodes to retrieve initially.
        rerank_top_n: Number of nodes to keep after reranking.
        verbose: Flag to enable verbose console output.
        synthesize_response: If False, skips synthesis and returns raw reranked nodes.
        synthesis_thinking: If True, enables 'thinking' mode for the synthesis LLM.
    Yields:
        A dictionary representing an event, which can be one of:
        - {'type': 'progress', 'payload': str}
        - {'type': 'final', 'payload': str}  (for early exit with a message)
        - {'type': 'token', 'payload': str}   (for streaming synthesis)
        - {'type': 'nodes', 'payload': List[NodeWithScore]} (if synthesize_response is False)
    """
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log(f"Starting RAG for query: '{query}'")

    # --- Path Derivation ---
    # Derive the database name from the persist_dir to construct the corresponding BM25 path.
    db_name = os.path.basename(os.path.normpath(persist_dir))
    bm25_docstore_path = os.path.join(BM25_STORE_DIR, db_name, "bm25_docstore.json")

    # 1. Load Index
    log(f"Loading index from ChromaDB at: {persist_dir}")
    if not os.path.exists(persist_dir):
        error_msg = f"ChromaDB persist directory not found at {persist_dir}"
        log(f"Error: {error_msg}")
        raise RagPipelineError(error_msg)
    
    if not os.path.exists(bm25_docstore_path):
        db_name = os.path.basename(os.path.normpath(persist_dir))
        error_msg = (
            f"BM25 Docstore not found at {bm25_docstore_path}. "
            f"Please run `python prepare_bm25_nodes.py {db_name}` script first."
        )
        log(f"Error: {error_msg}")
        raise RagPipelineError(error_msg)

    try:
        # Use provided embed_model instance or create a new one
        if embed_model_instance:
            final_embed_model = embed_model_instance
        else:
            final_embed_model = OllamaEmbedding(model_name=EMBED_MODEL_NAME, base_url=OLLAMA_BASE_URL)

        # Set the global LlamaIndex embedding model setting
        # This aligns with how inspect_chroma_metadata.py and ingestion_pipeline_v2.py operate,
        # ensuring consistency in how LlamaIndex components access the embedding model.
        Settings.embed_model = final_embed_model

        # Initialize ChromaDB client and get collection
        db = chromadb.PersistentClient(path=persist_dir)
        
        # Use configured collection name
        collection_name = CHROMA_COLLECTION
        try:
            chroma_collection = db.get_collection(collection_name)
        except Exception as e: # Catching a broader exception in case get_collection fails for other reasons
            # A more specific exception would be chromadb.errors.CollectionNotFoundException,
            # but that would require importing it. For now, a general Exception is fine.
            error_msg = f"Chroma collection '{collection_name}' not found in {persist_dir}. Please ensure ingestion has run. Details: {e}"
            log(f"Error: {error_msg}")
            raise RagPipelineError(error_msg)

        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=final_embed_model
        )
        log("Index loaded successfully.")
    except Exception as e:
        error_msg = f"Error loading index from ChromaDB at {persist_dir}: {e}"
        log(error_msg)
        raise RagPipelineError(error_msg)

    # 2. Retrieve (Hybrid Approach)
    log("Retrieving candidates with hybrid search...")

    # A. Vector Retriever
    vector_retriever = index.as_retriever(similarity_top_k=similarity_top_k)

    # B. BM25 Retriever
    # The docstore is needed to construct the BM25 retriever.
    # This rebuilds the index in memory, which is fast enough for this application.
    docstore = SimpleDocumentStore.from_persist_path(bm25_docstore_path)
    
    # Determine a safe top_k for BM25 to avoid requesting more docs than exist.
    num_docs_in_store = len(docstore.docs)
    bm25_similarity_top_k = min(similarity_top_k, num_docs_in_store)
    bm25_retriever = BM25Retriever.from_defaults(
        docstore=docstore,
        similarity_top_k=bm25_similarity_top_k
    )
    
    # C. Fusion Retriever
    # Although num_queries is 1, the retriever requires an LLM for its setup.
    # We provide a lightweight local model to prevent it from defaulting to OpenAI.
    fusion_llm = Ollama(model=LLM_MODEL_RERANK, request_timeout=request_timeout, thinking=False) 
    retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=similarity_top_k,
        num_queries=1,  # Use the original query for both retrierievers
        mode="reciprocal_rerank", # Fuses results by ranking them
        use_async=True,
        llm=fusion_llm
    )

    retrieved_nodes = await retriever.aretrieve(query)

    log(f"Retrieved {len(retrieved_nodes)} candidates.")
    if not retrieved_nodes:
        log("No nodes retrieved; returning empty result.")
        return {
            "type": "final",
            "payload": "No relevant documents were found in the knowledge base for your query."
        }

    # 3. Rerank
    log(f"Reranking {len(retrieved_nodes)} candidates...")
    if rerank_llm_instance:
        final_rerank_llm = rerank_llm_instance
    else:
        final_rerank_llm = Ollama(model=rerank_model_name, request_timeout=request_timeout, thinking=False) #

    reranker = LLMRerank(
        choice_batch_size=5,
        top_n=rerank_top_n,
        llm=final_rerank_llm
    )
    reranked_nodes = reranker.postprocess_nodes(retrieved_nodes, query_str=query)
    log(f"Reranked to {len(reranked_nodes)} nodes.")
    if not reranked_nodes:
        log("No nodes left after reranking; returning empty result.")
        return {
            "type": "final",
            "payload": "The retrieved documents were not relevant enough to answer your query after reranking."
        }

    # --- Conditional Synthesis and Source Appending ---
    if synthesize_response:
        # 4. Synthesize (non-streaming)
        log("Synthesizing final answer...")

        # --- Aggregate and Format Raw Chunks for Final Synthesis ---
        formatted_chunks = []
        source_map = {}  # To map citation index to source details
        citation_idx = 1
        
        # Deduplicate nodes by node_id to avoid processing the same chunk multiple times.
        # The reranked_nodes list may contain duplicates from the fusion retriever.
        all_nodes = {node_with_score.node.node_id: node_with_score for node_with_score in reranked_nodes}

        for node_with_score in all_nodes.values():
            node = node_with_score.node
            source = node.metadata.get("filename") or node.metadata.get("url")
            if not source:
                continue

            source_identifier = os.path.basename(source) if "filename" in node.metadata else source
            node_text = node.get_content(metadata_mode='none')
            
            # Find existing citation index or create a new one
            current_citation_idx = None
            # Check if source_identifier is already in the map's values
            if source_identifier in source_map.values():
                # Find the key (citation index) for that value
                current_citation_idx = [k for k, v in source_map.items() if v == source_identifier][0]
            else:
                # If not present, add it and increment the citation index
                current_citation_idx = citation_idx
                source_map[citation_idx] = source_identifier
                citation_idx += 1

            chunk_text_with_citation = f"{node_text} [{current_citation_idx}]"
            formatted_chunks.append(chunk_text_with_citation)

        combined_context = "\n\n---\n\n".join(formatted_chunks)
        sources_list_str = "\n".join([f"[{k}] {v}" for k, v in sorted(source_map.items())])
        # --- End of Chunk Formatting ---

        synthesis_instruction = f"""Synthesize a comprehensive report based on the following research.
        
Original User Query: {query}
Available Sources:
{sources_list_str}

Research Chunks:
Each chunk of text below is followed by a citation marker like [X], which maps to the sources above.
You MUST use these markers to cite your claims as instructed in your system prompt.

---
{combined_context}
---

Follow all formatting rules from your system prompt to generate the final report.
"""
        
        # --- Non-streaming synthesis ---
        if synthesize_llm_instance:
            final_synthesize_llm = synthesize_llm_instance
        else:
            final_synthesize_llm = Ollama(
                model=synthesize_model_name,
                request_timeout=request_timeout,
                thinking=synthesis_thinking
            )

        chat_messages_for_llm = [
            ChatMessage(role="system", content=SYNTHESIS_SYSTEM_PROMPT),
            ChatMessage(role="user", content=synthesis_instruction)
        ]

        chat_resp = await final_synthesize_llm.achat(chat_messages_for_llm)
        final_text = getattr(getattr(chat_resp, "message", None), "content", None) or getattr(chat_resp, "text", None) or str(chat_resp)

        if source_map:
            sources_list_for_report = "\n".join([f"- [{k}] {v}" for k, v in sorted(source_map.items())])
            final_text += f"\n\n## Sources\n{sources_list_for_report}"

        return {"type": "final", "payload": final_text}

    else:
        # If synthesis is skipped, return the reranked nodes directly
        log("Synthesis skipped. Returning raw reranked nodes.")
        return {"type": "nodes", "payload": reranked_nodes}


# --- Interactive CLI ---
async def main():
    if not os.path.exists(DEFAULT_PERSIST_DIR):
        print(f"Error: Default ChromaDB persist directory '{DEFAULT_PERSIST_DIR}' not found.")
        print("Please run ingestion first, or update DEFAULT_PERSIST_DIR.")
        return

    print("RAG pipeline ready. Enter a query, or press Enter to exit.")
    while True:
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query or query.lower() in {"exit", "quit", "q"}:
            break

        event = await run_rag_pipeline(query, verbose=True)
        event_type = event.get("type")
        payload = event.get("payload")

        if event_type == "final":
            print(f"\n{payload}\n")
        elif event_type == "nodes":
            nodes = payload or []
            print(f"\nRetrieved {len(nodes)} nodes (synthesis disabled).\n")
        else:
            print(f"\nUnexpected response: {event}\n")


if __name__ == "__main__":
    print("Ensure Ollama is running with required models pulled.")
    asyncio.run(main())
