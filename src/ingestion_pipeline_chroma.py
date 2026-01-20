from __future__ import annotations
import os
from pathlib import Path
from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
    Settings,
    Document,
)
from llama_index.readers.docling import DoclingReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core.storage.docstore.simple_docstore import SimpleDocumentStore
from llama_index.core.node_parser import (
    # SimpleFileNodeParser,
    # SemanticSplitterNodeParser,
    MarkdownNodeParser,
)
from llama_index.core.extractors import (
    TitleExtractor,
    KeywordExtractor,
    SummaryExtractor,
)
from llama_index.core.ingestion import IngestionPipeline


import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from .config import (
    SOURCE_DOCS_DIR,
    VECTOR_STORE_DIR,
    DEFAULT_KB_NAME,
    LLM_MODEL_INGEST_SMALL,
    OLLAMA_BASE_URL,
)

# --- Constants ---
INPUT_DOCS_DIR = Path(SOURCE_DOCS_DIR)
PERSIST_DIR = Path(VECTOR_STORE_DIR) # Main directory for persistence
URL_LIST_FILE = INPUT_DOCS_DIR / "urls_to_ingest.txt"

# --- LlamaIndex Setup ---
print("Setting up LlamaIndex components...")
# Use a smaller, faster model for metadata extraction tasks
llm = Ollama(model=LLM_MODEL_INGEST_SMALL, base_url=OLLAMA_BASE_URL, request_timeout=800.0, thinking=False)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

Settings.llm = llm
Settings.embed_model = embed_model
print("LlamaIndex Settings configured.")

# --- Persistence Handling ---
CHROMA_PERSIST_DIR = PERSIST_DIR / DEFAULT_KB_NAME # Specific path for Chroma data
DOCSTORE_PERSIST_FILE = PERSIST_DIR / "docstore.json" # Specific path for docstore

storage_context = None
index = None
docstore = None
vector_store = None # Chroma vector store instance

# Initialize Chroma client and collection first
print(f"Initializing ChromaDB client at '{CHROMA_PERSIST_DIR}'...")
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
db = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
chroma_collection = db.get_or_create_collection("main_collection")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
print("ChromaDB client and vector store initialized.")

if PERSIST_DIR.exists() and DOCSTORE_PERSIST_FILE.is_file():
    print(f"Persistence directory '{PERSIST_DIR}' and docstore file '{DOCSTORE_PERSIST_FILE}' found. Loading existing components.")
    try:
        print("Loading docstore...")
        docstore = SimpleDocumentStore.from_persist_path(str(DOCSTORE_PERSIST_FILE))
        print("Docstore loaded.")

        # Vector store is already initialized from Chroma's persistent path
        print("Initializing StorageContext with loaded docstore and Chroma vector store...")
        storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)

        print("Loading index from vector store...")
        # When using a separate vector store like Chroma, load the index from it.
        # The storage_context (with docstore) provides context for nodes if needed.
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        print("Successfully loaded index and components.")
    except Exception as e:
        print(f"Error loading from persistence directory: {e}")
        print("Initializing new docstore and assuming new/empty index state.")
        os.makedirs(PERSIST_DIR, exist_ok=True) # Ensure main persist dir exists
        docstore = SimpleDocumentStore()
        # vector_store is already initialized
        storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)
        index = None # Index will be created if new data is processed
else:
    print(f"Persistence directory '{PERSIST_DIR}' or docstore file '{DOCSTORE_PERSIST_FILE}' not found. Initializing new components.")
    os.makedirs(PERSIST_DIR, exist_ok=True) # Ensure main persist dir exists
    docstore = SimpleDocumentStore()
    # vector_store is already initialized
    storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)
    index = None # No index exists yet
    print("New docstore initialized. Chroma vector store already initialized. Persistence directory created/confirmed.")


# --- Components Initialization ---
print("Initializing document reader and ingestion pipeline...")
pdf_reader = DoclingReader()
web_reader = DoclingReader() # original script uses DoclingReader for web

# 1. Define Extractors and Parsers for the pipeline
title_extractor = TitleExtractor(nodes=5, llm=llm)
keyword_extractor = KeywordExtractor(keywords=10, llm=llm)
summary_extractor = SummaryExtractor(summaries=["self", "prev", "next"], llm=llm)

# 2. Define Node Parsers (Structure-aware + Semantic)
# SimpleFileNodeParser will automatically select the best parser for the file type
# file_parser = SimpleFileNodeParser(include_metadata=True)
# node_splitter = SemanticSplitterNodeParser(
#     buffer_size=1, breakpoint_percentile_threshold=95, embed_model=embed_model
# )
node_parser = MarkdownNodeParser(include_metadata=True, include_prev_next_rel=True)

# 3. Create the Full Ingestion Pipeline
pipeline = IngestionPipeline(
    transformations=[
        # file_parser,
        # node_splitter,
        node_parser,
        title_extractor,
        keyword_extractor,
        summary_extractor,
        embed_model, # The last step is to create the embeddings
    ]
)
# The pipeline will be run on documents within the processing loop.

print("Components and Ingestion Pipeline initialized.")
print("\nInitialization complete. Ready for document processing.")

# --- Document Discovery and Filtering ---
print("\nStarting item discovery (PDFs and URLs)...")

all_doc_paths = []
if not INPUT_DOCS_DIR.exists():
    print(f"Warning: Input directory '{INPUT_DOCS_DIR}' does not exist. Creating it.")
    os.makedirs(INPUT_DOCS_DIR)
else:
    all_doc_paths = list(INPUT_DOCS_DIR.glob("*.pdf"))
    if not all_doc_paths:
        print(f"No PDF documents found in '{INPUT_DOCS_DIR}'.")
    else:
        print(f"Found {len(all_doc_paths)} PDF documents in '{INPUT_DOCS_DIR}'.")

urls_to_ingest = []
if URL_LIST_FILE.exists():
    try:
        with open(URL_LIST_FILE, 'r') as f:
            urls_to_ingest = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        if urls_to_ingest:
            print(f"Found {len(urls_to_ingest)} URLs to ingest from '{URL_LIST_FILE}'.")
        else:
            print(f"No valid URLs found in '{URL_LIST_FILE}'.")
    except Exception as e:
        print(f"Error reading URL list file '{URL_LIST_FILE}': {e}")
else:
    print(f"URL list file '{URL_LIST_FILE}' not found. Skipping URL ingestion.")

items_to_process = all_doc_paths + urls_to_ingest
print(f"Total items to potentially process: {len(items_to_process)}")

processed_items = set()
if docstore and hasattr(docstore, 'docs') and docstore.docs:
    print("Identifying already processed items from the docstore...")
    for doc_id, doc_info in docstore.docs.items():
        doc_metadata = {}
        if hasattr(doc_info, 'metadata'):
            doc_metadata = doc_info.metadata
        elif hasattr(doc_info, '__data__') and hasattr(doc_info.__data__, 'metadata'):
             doc_metadata = doc_info.__data__.metadata

        # The metadata will contain either 'filename' or 'url' as the identifier
        if 'filename' in doc_metadata:
            processed_items.add(doc_metadata['filename'])
        elif 'url' in doc_metadata:
            processed_items.add(doc_metadata['url'])

    if processed_items:
        print(f"Identified {len(processed_items)} previously processed items (PDFs or URLs).")
    else:
        print("No previously processed items found in the docstore metadata.")
else:
    print("Docstore is empty or not loaded. Initializing processed items set as empty.")
    processed_items = set()

print("\nItem discovery and filtering complete.")

# --- Iterative Processing Loop ---
print("\nStarting iterative item processing...")

print("It is highly recommended to delete your old vector store (./chroma_vector_store) before the first run.")

processed_count = 0
skipped_count = 0
newly_processed_items = set()

if not items_to_process:
    print("No items (PDFs or URLs) found to process.")
else:
    for item in items_to_process:
        current_identifier = None
        metadata_key = None
        item_type = None
        source_description = None

        if isinstance(item, Path):
            # For PDF files from a Path object
            current_identifier = item.name
            metadata_key = 'filename'
            item_type = 'PDF'
            source_description = f"PDF: {item.name}"
        elif isinstance(item, str) and (item.startswith("http://") or item.startswith("https://")):
            # For URLs from a string
            current_identifier = item
            metadata_key = 'url'
            item_type = 'URL'
            source_description = f"URL: {item}"
        else:
            print(f"Skipping unrecognized item: {item}")
            continue

        print(f"\nChecking {source_description}")

        if current_identifier in processed_items:
            print(f"Item '{current_identifier}' was already processed in a previous run. Skipping.")
            skipped_count += 1
            continue

        if current_identifier in newly_processed_items:
            print(f"Item '{current_identifier}' was already processed during this session. Skipping duplicate.")
            skipped_count += 1
            continue

        print(f"Processing new {item_type}: {current_identifier}...")
        try:
            documents: list[Document] = []
            if item_type == 'PDF':
                # Pass the full path to the reader
                documents = pdf_reader.load_data(item)
            elif item_type == 'URL':
                documents = web_reader.load_data([item])

            if not documents:
                 print(f"Warning: No documents could be loaded from '{source_description}'. Skipping.")
                 continue
            print(f" -> Loaded {len(documents)} document part(s). Adding base metadata...")

            # Add the source identifier to the metadata of each loaded document
            for doc in documents:
                doc.metadata[metadata_key] = current_identifier
            
            print(f" -> Running documents through the ingestion pipeline (parsing, splitting, extracting)...")
            # The pipeline now handles everything from parsing to embedding
            nodes_with_metadata = pipeline.run(documents=documents, show_progress=True)

            if not nodes_with_metadata:
                print(f"Warning: No nodes could be generated from '{current_identifier}' by the pipeline. Skipping.")
                continue
            
            print(f" -> Pipeline generated {len(nodes_with_metadata)} nodes with enriched metadata.")

            # Add original documents to the docstore for context
            docstore.add_documents(documents)
            print(f" -> Added {len(documents)} original document part(s) to the docstore.")

            if index is None:
                print(f" -> Creating new VectorStoreIndex with nodes from '{current_identifier}'...")
                index = VectorStoreIndex(
                    nodes_with_metadata,
                    storage_context=storage_context, # This has the Chroma vector_store
                    show_progress=True
                )
                print(" -> New index created.")
            else:
                print(f" -> Inserting {len(nodes_with_metadata)} nodes from '{current_identifier}' into existing index...")
                # The index uses the storage_context to know where to insert (Chroma)
                index.insert_nodes(nodes_with_metadata, show_progress=True)
                print(" -> Nodes inserted into index.")

            print(f" -> Persisting updated docstore...")
            docstore.persist(persist_path=str(DOCSTORE_PERSIST_FILE))
            # ChromaDB's PersistentClient persists automatically. No action needed here.
            print(f" -> Docstore persisted to '{DOCSTORE_PERSIST_FILE}'. ChromaDB persists automatically.")

            newly_processed_items.add(current_identifier)
            processed_count += 1
            print(f"Successfully processed and indexed '{current_identifier}'.")

        except Exception as e:
            import traceback
            print(f"Error processing {item_type} '{current_identifier}': {e}")
            traceback.print_exc()


print(f"\nIterative processing finished.")
print(f" - Processed {processed_count} new items (PDFs or URLs).")
print(f" - Skipped {skipped_count} items (already processed or duplicates).")


# --- Finalization and BM25 Preparation ---
print(f"\n--- Ingestion Process Complete ---")
print(f"Vector store and document store in '{PERSIST_DIR}' are up to date.")

# If new items were processed, regenerate the BM25 store.
if processed_count > 0:
    print("\n--- Preparing BM25 Retriever Store from updated nodes ---")
    try:
        from prepare_bm25_nodes import create_bm25_store_from_chroma
        # The db_name is the final component of the CHROMA_PERSIST_DIR path
        db_name = CHROMA_PERSIST_DIR.name
        print(f"Running BM25 preparation for database: '{db_name}'...")
        create_bm25_store_from_chroma(db_name)
    except ImportError:
        print("Warning: Could not import 'create_bm25_store_from_chroma' from 'prepare_bm25_nodes.py'.")
        print("Skipping BM25 store preparation. Please ensure the file exists and is accessible.")
    except Exception as e:
        import traceback
        print(f"An error occurred during BM25 store preparation: {e}")
        traceback.print_exc()
else:
    print("\nNo new items were processed, so BM25 store preparation is not needed.")


print(f"\n--- Script Finished ---")
