"""
Deep-Research Workflow 
---------------------------------
Decompose a user query ▸ RAG each sub-query ▸ merge into a final report
with progress tracking and multi-agent architecture
while *remembering the conversation so far* (ChatMemoryBuffer).

Run with:  python -m asyncio 
Requires:  llama-index >= 0.10.14      (for ChatMemoryBuffer.get_all())
"""

from __future__ import annotations

import ast
import asyncio
import os
from datetime import datetime
import time
from typing import List, Optional
import re
from tqdm.asyncio import tqdm

from llama_index.core.workflow import (
    Workflow,
    Event,
    step,
    StartEvent,
    StopEvent,
    Context,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.ollama import Ollama
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine.types import ChatMessage
from llama_index.core.agent.workflow import FunctionAgent
from pydantic import Field
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.schema import NodeWithScore

# --- RAG pipeline import ----------------------------------------------------
# Import the standard RAG pipeline from the same package
from .rag_pipeline_chroma import (
    run_rag_pipeline,
    RagPipelineError,
    DEFAULT_PERSIST_DIR,
    EMBED_MODEL_NAME,
    SYNTHESIZE_LLM_MODEL as RAG_SYNTHESIZE_LLM_MODEL,
    DEFAULT_TIMEOUT as RAG_DEFAULT_TIMEOUT,
    DEFAULT_TOP_K_RETRIEVE,
    DEFAULT_TOP_N_RERANK,
)
from .config import (
    VECTOR_STORE_DIR,
    DEFAULT_KB_NAME,
    OLLAMA_BASE_URL,
    LLM_MODEL_RERANK,
    LLM_MODEL_DECOMPOSITION,
    LLM_MODEL_DEEP_RESEARCH_PLANNING,
    LLM_MODEL_DEEP_RESEARCH_SYNTHESIS,
)
from .prompts import (
    DEEP_RESEARCH_DECOMPOSITION_PROMPT,
    get_deep_research_synthesis_prompt,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Helper: suppress chain-of-thought
# ─────────────────────────────────────────────────────────────────────────────
def format_chat_history(
    memory: ChatMemoryBuffer,
    max_turns: int = 10,
) -> str:
    """
    Return the last `max_turns` user/assistant pairs as:

        User: …
        Assistant: …

    Works with every llama-index version since 0.8
    (prefers .get_all() introduced in 0.10.14).
    """
    if hasattr(memory, "get_all"):
        msgs = memory.get_all()
    elif hasattr(memory, "messages"):
        msgs = memory.messages
    else:
        msgs = getattr(memory, "buffer", [])

    trimmed = msgs[-max_turns * 2 :]

    lines: list[str] = []
    for m in trimmed:
        role = "User" if m.role == "user" else "Assistant"
        content = m.content if isinstance(m, ChatMessage) else m["content"]
        lines.append(f"{role}: {content}")

    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
#  Workflow-specific Events
# ─────────────────────────────────────────────────────────────────────────────
class SubQuery(Event):
    sub_query: str = Field(..., description="A single decomposed sub-question.")


class SubQueryResult(Event):
    sub_query: str
    result: List[NodeWithScore]


class ProgressEvent(Event):
    """Event for tracking workflow progress with timestamps."""
    msg: str
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


class TokenStreamEvent(Event):
    delta: str = Field(..., description="A chunk of the streamed LLM response.")


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-Agent System
# ─────────────────────────────────────────────────────────────────────────────
class AgentSystem:
    """Factory for creating specialized agents for different workflow steps."""
    
    @staticmethod
    def create_decomposition_agent(model: str = LLM_MODEL_DECOMPOSITION):
        """Create an agent specialized for decomposing queries into sub-queries."""
        llm = Ollama(model=model, request_timeout=1000.0, temperature=0.1, thinking=False)
        
        return FunctionAgent(
            tools=[],
            llm=llm,
            verbose=False,
            system_prompt=DEEP_RESEARCH_DECOMPOSITION_PROMPT,
        )
    
    @staticmethod
    def create_synthesis_agent(model: str = LLM_MODEL_DEEP_RESEARCH_SYNTHESIS, thinking: bool = True):
        """Create an agent specialized for synthesizing research results."""
        llm = Ollama(model=model, request_timeout=800.0, temperature=0.2, thinking=thinking)
        
        return FunctionAgent(
            tools=[],
            llm=llm,
            verbose=False,
            system_prompt=get_deep_research_synthesis_prompt(),
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Enhanced Workflow Definition
# ─────────────────────────────────────────────────────────────────────────────
class DeepResearchWorkflow(Workflow):
   

    # ----- init --------------------------------------------------------------
    def __init__(
        self,
        *,
        planning_llm_model: str = LLM_MODEL_DEEP_RESEARCH_PLANNING,
        synthesis_llm_model: str = LLM_MODEL_DEEP_RESEARCH_SYNTHESIS,
        persist_dir: str = DEFAULT_PERSIST_DIR,
        rag_embed_model_name: str = EMBED_MODEL_NAME,
        rag_rerank_llm_model_name: str = LLM_MODEL_RERANK,
        rag_synthesize_llm_model_name: str = RAG_SYNTHESIZE_LLM_MODEL,
        rag_request_timeout: float = RAG_DEFAULT_TIMEOUT,
        rag_similarity_top_k: int = DEFAULT_TOP_K_RETRIEVE,
        rag_rerank_top_n: int = DEFAULT_TOP_N_RERANK,
        workflow_timeout: Optional[int] = 800,
        workflow_verbose: bool = True,
        enable_synthesis_thinking: bool = False,
        rag_embed_model_instance: Optional[OllamaEmbedding] = None,
        **kwargs,
    ):
        super().__init__(timeout=workflow_timeout, verbose=workflow_verbose, **kwargs)
        self.show_progress = workflow_verbose

        # Store synthesis thinking preference
        self.enable_synthesis_thinking = enable_synthesis_thinking

        # Create specialized agents
        self.agents = AgentSystem()
        self.decomposition_agent = self.agents.create_decomposition_agent(planning_llm_model)
        self.synthesis_agent = self.agents.create_synthesis_agent(
            model=synthesis_llm_model,
            thinking=self.enable_synthesis_thinking
        )

        # --- Instantiate RAG models for efficiency ---
        if rag_embed_model_instance:
            # print("Using provided RAG embedding model instance.")
            self.rag_embed_model_instance = rag_embed_model_instance
        else:
            # print(f"Initializing RAG embedding model: {rag_embed_model_name}")
            self.rag_embed_model_instance = OllamaEmbedding(model_name=rag_embed_model_name, base_url=OLLAMA_BASE_URL)

        # print(f"Initializing RAG rerank LLM: {rag_rerank_llm_model_name}")
        self.rag_rerank_llm_instance = Ollama(
            model=rag_rerank_llm_model_name,
            request_timeout=rag_request_timeout,
            thinking=False
        )
        
        # The RAG synthesis LLM is no longer needed here, as the synthesis step
        # in the sub-queries is disabled (synthesize_response=False).
        # By removing its instantiation, we prevent it from being loaded into VRAM.
        # self.rag_synthesize_llm_instance = ... (Removed)

        # This LLM is only used by the memory buffer if needed and is separate from the workflow's LLMs
        self.planning_llm = Ollama(
            model=planning_llm_model,
            request_timeout=800.0,
            temperature=0.1,
            thinking=False,
        )

        self._rag_cfg = dict(
            persist_dir=persist_dir,
            embed_model_instance=self.rag_embed_model_instance,
            rerank_llm_instance=self.rag_rerank_llm_instance,
            synthesize_llm_instance=None, # Set to None, as it is not used.
            request_timeout=rag_request_timeout,
            similarity_top_k=rag_similarity_top_k,
            rerank_top_n=rag_rerank_top_n,
            verbose=False,  # Add this line to suppress RAG prints
            synthesize_response=False # Ensure RAG returns raw nodes
        )

    def _print_progress(self, msg: str) -> None:
        if not self.show_progress:
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {msg}")

    # ────────────────────────────────────────────────────────────────────────
    #  Step 1  – decomposition
    # ────────────────────────────────────────────────────────────────────────
    @step
    async def plan_sub_queries(
        self, ctx: Context, ev: StartEvent
    ) -> SubQuery | StopEvent | None:
        ctx.write_event_to_stream(ProgressEvent(msg="Starting query decomposition"))
        self._print_progress("Starting query decomposition")
        
        user_query: str | None = ev.get("query")
        if not user_query:
            ctx.write_event_to_stream(ProgressEvent(msg="Error: Missing query in StartEvent"))
            return StopEvent(result={"report": "Error: 'query' missing from StartEvent", "memory": ev.get("memory")})

        # Set synthesis thinking flag in context based on instance variable
        await ctx.store.set("synthesis_think_enabled", self.enable_synthesis_thinking)

        # apply no-think to the user_query for decomposition, regardless of the synthesis_think_enabled flag
        user_query_for_decomposition = user_query

        memory: ChatMemoryBuffer = ev.get(
            "memory", ChatMemoryBuffer.from_defaults(llm=self.planning_llm)
        )

        history_str = format_chat_history(memory)

        # Store the original user query (without /think suffix) in memory
        memory.put(ChatMessage(role="user", content=user_query))
        await ctx.store.set("memory", memory)

        ctx.write_event_to_stream(ProgressEvent(msg="Processing query through decomposition agent"))

        txt = "" # Initialize txt to handle potential early exit in try block
        try:
            # Use specialized decomposition agent with explicit request for list format
            # Use user_query_for_decomposition which has ensure_no_think applied
            prompt = f"""Decompose this query into 3-5 focused sub-questions: {user_query_for_decomposition}
            
            Return your questions in a Python list format like this:
            ['Question 1?', 'Question 2?', 'Question 3?']"""
            
            if history_str:
                prompt = f"Previous conversation for context:\n{history_str}\n\n{prompt}"
            
            raw_response = await self.decomposition_agent.run(user_msg=prompt)
            txt = str(raw_response).strip()
            
            # Try to extract a Python list if present
            list_start = txt.find('[')
            list_end = txt.rfind(']') + 1
            
            sub_queries = []
            if list_start != -1 and list_end > 0:
                # Try to parse as a Python list
                try:
                    sub_queries = ast.literal_eval(txt[list_start:list_end])
                    assert isinstance(sub_queries, list)
                    ctx.write_event_to_stream(ProgressEvent(
                        msg=f"Successfully extracted {len(sub_queries)} questions from list format"
                    ))
                except (SyntaxError, ValueError):
                    # If list parsing fails, try line-by-line extraction as fallback
                    ctx.write_event_to_stream(ProgressEvent(
                        msg="List parsing failed, trying line-by-line extraction"
                    ))
            
            # If list extraction didn't work or didn't find any questions, try line-by-line
            if not sub_queries:
                # Fallback: extract questions line by line (like in web_research.py)
                lines = txt.split('\n')
                sub_queries = [line.strip() for line in lines if '?' in line and line.strip()]
                ctx.write_event_to_stream(ProgressEvent(
                    msg=f"Extracted {len(sub_queries)} questions using line-by-line parsing"
                ))
            
            # Final check that we got some questions
            if not sub_queries:
                raise ValueError("Could not extract any questions from the agent's response")
            
            ctx.write_event_to_stream(ProgressEvent(
                msg=f"Successfully decomposed query into {len(sub_queries)} sub-questions"
            ))
            self._print_progress(f"Decomposed into {len(sub_queries)} sub-questions")
            
        except Exception as e:
            ctx.write_event_to_stream(ProgressEvent(msg=f"Decomposition failed: {str(e)}"))
            ctx.write_event_to_stream(ProgressEvent(msg=f"Agent response was: {txt}"))
            error_msg = f"Decomposition failed: {e}"
            # Return consistent structure with report and memory
            memory.put(ChatMessage(role="assistant", content=error_msg))
            return StopEvent(result={"report": error_msg, "memory": memory})

        await ctx.store.set("original_query", user_query)
        await ctx.store.set("expected", len(sub_queries))
        await ctx.store.set("rag_cfg", self._rag_cfg)

        for sq in sub_queries:
            ctx.send_event(SubQuery(sub_query=sq))
        return None

    # ────────────────────────────────────────────────────────────────────────
    #  Step 2  – RAG per sub-query
    # ────────────────────────────────────────────────────────────────────────
    @step(num_workers=8)
    async def execute_rag(
        self, ctx: Context, ev: SubQuery
    ) -> SubQueryResult | None:
        sub_query = ev.sub_query
        # always suppress reasoning in retrieval
        # sub_query = ensure_no_think(sub_query)

        ctx.write_event_to_stream(ProgressEvent(msg=f"Starting RAG pipeline for: {sub_query}"))
        self._print_progress(f"Starting RAG pipeline for: {sub_query}")

        rag_cfg = await ctx.store.get("rag_cfg")
        
        try:
            # The result will be a dict from run_rag_pipeline: {"type": "nodes"|"final", "payload": ...}
            result_nodes = []
            event = await run_rag_pipeline(
                query=sub_query,
                **rag_cfg
            )
            event_type = event.get("type")
            payload = event.get("payload")

            if event_type == "nodes":
                result_nodes = payload if payload else []
            elif event_type == "final":
                # This occurs if the RAG pipeline finishes early (e.g., no documents found).
                ctx.write_event_to_stream(ProgressEvent(msg=f"RAG for '{sub_query}' concluded early: {payload}"))
                result_nodes = []
            
            ctx.write_event_to_stream(ProgressEvent(msg=f"Completed RAG pipeline for: {sub_query}"))
            self._print_progress(f"Completed RAG pipeline for: {sub_query}")
        
        except RagPipelineError as e:
            # If the RAG pipeline fails with a specific error, log it and return an empty result.
            # This prevents one failed sub-query from halting the entire workflow.
            ctx.write_event_to_stream(ProgressEvent(msg=f"RAG failed for '{sub_query}': {e}"))
            result_nodes = []

        return SubQueryResult(sub_query=sub_query, result=result_nodes)

    # ────────────────────────────────────────────────────────────────────────
    #  Step 3  – merge + final synthesis
    # ────────────────────────────────────────────────────────────────────────
    @step
    async def merge(self, ctx: Context, ev: SubQueryResult) -> StopEvent | None:
        expected = await ctx.store.get("expected")
        
        # Store this result in the context for tracking progress
        results_so_far = await ctx.store.get("collected_results", [])
        results_so_far.append(ev)
        await ctx.store.set("collected_results", results_so_far)
        
        # Collect all results - returns None if not all questions are answered yet
        collected = ctx.collect_events(ev, [SubQueryResult] * expected)
        if collected is None:
            ctx.write_event_to_stream(ProgressEvent(
                msg=f"Waiting for results ({len(results_so_far)}/{expected} complete)"
            ))
            return None

        ctx.write_event_to_stream(ProgressEvent(msg="All sub-queries answered, starting synthesis"))
        self._print_progress("All sub-queries answered, starting synthesis")
        
        original = await ctx.store.get("original_query")

        # --- Aggregate and Format Raw Chunks for Final Synthesis ---
        all_nodes = {} # Use dict to deduplicate nodes by node_id
        for res in collected:
            for node_with_score in res.result:
                all_nodes[node_with_score.node.node_id] = node_with_score.node
        
        # Sort nodes by score (descending) before formatting
        # Note: res.result was already sorted by reranker, but we combine from multiple queries
        # This simple sort assumes higher score is better. If not available, could sort by other means.
        # sorted_nodes = sorted(all_nodes.values(), key=lambda n: n.score if hasattr(n, 'score') else 0, reverse=True)
        # The node object itself doesn't have score, NodeWithScore does. We lose it in dedupe.
        # So we just format the deduplicated nodes.
        
        formatted_chunks = []
        source_map = {} # To map citation index to source details
        citation_idx = 1
        
        for node in all_nodes.values():
            source = node.metadata.get("filename") or node.metadata.get("url")
            if not source:
                ctx.write_event_to_stream(ProgressEvent(msg=f"Warning: Node {node.node_id} has no 'filename' or 'url' in metadata. Skipping."))
                continue

            # Use basename for filenames, and the raw source for URLs
            source_identifier = os.path.basename(source) if "filename" in node.metadata else source
            node_text = node.get_content(metadata_mode='none')
            
            # Create a unique source key (filename)
            if source_identifier not in source_map.values():
                source_map[citation_idx] = source_identifier
                current_citation_idx = citation_idx
                citation_idx += 1
            else:
                # Find existing citation index for this source
                current_citation_idx = [k for k, v in source_map.items() if v == source_identifier][0]

            chunk_text_with_citation = f"{node_text} [{current_citation_idx}]"
            formatted_chunks.append(chunk_text_with_citation)

        combined_context = "\n\n---\n\n".join(formatted_chunks)
        
        # Create the sources list for the prompt
        sources_list_str = "\n".join([f"[{k}] {v}" for k, v in sorted(source_map.items())])
        # --- End of Chunk Formatting ---

        memory: ChatMemoryBuffer = await ctx.store.get("memory")
        history_str = format_chat_history(memory)

        ctx.write_event_to_stream(ProgressEvent(msg="Processing through synthesis agent"))

        # --- Prepare messages for astream_chat --- 
        # Get history messages from memory
        history_messages = memory.get()

        # Create the final synthesis instruction
        synthesis_instruction = f"""Synthesize a comprehensive report based on the following research.
        
Original User Query: {original}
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
        
        # Combine history and the new instruction into a list
        chat_messages_for_llm = history_messages + [ChatMessage(role="user", content=synthesis_instruction)]

        # Manually inject the system prompt to ensure the LLM sees the formatting rules.
        # This is required because we are bypassing the agent and calling the LLM directly.
        system_prompt = self.synthesis_agent.system_prompt
        chat_messages_for_llm.insert(0, ChatMessage(role="system", content=system_prompt))
        # --- End Prepare messages --- 

        # --- Non-streaming Implementation ---            
        ctx.write_event_to_stream(ProgressEvent(msg="Synthesizing final report..."))
        try:
            chat_resp = await self.synthesis_agent.llm.achat(chat_messages_for_llm)
            final = getattr(getattr(chat_resp, "message", None), "content", None) or getattr(chat_resp, "text", None) or str(chat_resp)
            # Append sources
            if source_map:
                sources_list_for_report = "\n".join([f"- [{k}] {v}" for k, v in sorted(source_map.items())])
                final += f"\n\n## Sources\n{sources_list_for_report}"
        except Exception as e:
            ctx.write_event_to_stream(ProgressEvent(msg=f"Synthesis error: {str(e)}"))
            final = ""

        ctx.write_event_to_stream(ProgressEvent(msg="Synthesis complete, finalizing report"))
        self._print_progress("Synthesis complete, finalizing report")
        
        memory.put(ChatMessage(role="assistant", content=final[:4000]))
        await ctx.store.set("memory", memory)

        return StopEvent(result={"report": final, "memory": memory}) 


async def main() -> None:
    if not os.path.exists(DEFAULT_PERSIST_DIR):
        print(f"Error: Default ChromaDB persist directory '{DEFAULT_PERSIST_DIR}' not found.")
        print("Please run ingestion first, or update DEFAULT_PERSIST_DIR.")
        return

    workflow = DeepResearchWorkflow()
    memory = ChatMemoryBuffer.from_defaults(llm=workflow.planning_llm)

    print("Deep research ready. Enter a query, or press Enter to exit.")
    while True:
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query or query.lower() in {"exit", "quit", "q"}:
            break

        result = await workflow.run(query=query, memory=memory)
        report = ""

        if isinstance(result, dict):
            report = result.get("report", "")
            memory = result.get("memory", memory)
        else:
            report = str(result)

        if report:
            print(f"\n{report}\n")
        else:
            print("\nNo report generated.\n")


if __name__ == "__main__":
    print("Ensure Ollama is running with required models pulled.")
    asyncio.run(main())
