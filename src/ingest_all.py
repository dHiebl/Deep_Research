from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.extractors import KeywordExtractor, SummaryExtractor, TitleExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore.simple_docstore import SimpleDocumentStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.docling import DoclingReader
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import (
    BM25_STORE_DIR,
    CHROMA_COLLECTION,
    DEFAULT_KB_NAME,
    EMBED_MODEL_NAME,
    LLM_MODEL_INGEST_SMALL,
    OLLAMA_BASE_URL,
    SOURCE_DOCS_DIR,
    VECTOR_STORE_DIR,
    ensure_directories,
)


@dataclass(frozen=True)
class SourceItem:
    doc_id: str
    source_type: str
    path: Optional[Path] = None
    url: Optional[str] = None


def init_models() -> None:
    Settings.llm = Ollama(
        model=LLM_MODEL_INGEST_SMALL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=600.0,
        thinking=False,
    )
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
    )
    Settings.embed_batch_size = 100


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_manifest(path: Path, manifest: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def discover_sources(sources_dir: Path, urls_file: Path) -> List[SourceItem]:
    items: List[SourceItem] = []

    sources_dir.mkdir(parents=True, exist_ok=True)
    for path in sources_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            doc_id = _make_doc_id(sources_dir, path)
            items.append(SourceItem(doc_id=doc_id, source_type="PDF", path=path))
        elif suffix in {".md", ".markdown"}:
            doc_id = _make_doc_id(sources_dir, path)
            items.append(SourceItem(doc_id=doc_id, source_type="MD", path=path))

    if urls_file.exists():
        urls = [
            line.strip()
            for line in urls_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for url in urls:
            items.append(SourceItem(doc_id=url, source_type="URL", url=url))

    return items


def _make_doc_id(base_dir: Path, path: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return path.name


def attach_base_metadata(documents: List[Document], metadata: Dict[str, str]) -> None:
    for doc in documents:
        doc.metadata.update(metadata)


def load_documents(
    item: SourceItem,
    pdf_reader: DoclingReader,
    url_reader: DoclingReader,
) -> List[Document]:
    if item.source_type == "PDF" and item.path:
        return pdf_reader.load_data(item.path)
    if item.source_type == "URL" and item.url:
        return url_reader.load_data([item.url])
    if item.source_type == "MD" and item.path:
        text = item.path.read_text(encoding="utf-8", errors="ignore")
        return [Document(text=text, metadata={})]
    return []


def delete_existing_nodes(chroma_collection: chromadb.api.models.Collection.Collection, doc_id: str) -> None:
    try:
        chroma_collection.delete(where={"doc_id": doc_id})
    except Exception as exc:
        print(f" -> Warning: failed to delete existing nodes for {doc_id}: {exc}")


def main() -> int:
    kb = DEFAULT_KB_NAME
    sources_dir = Path(SOURCE_DOCS_DIR)
    urls_file = sources_dir / "urls_to_ingest.txt"
    force = False
    rebuild_bm25_mode = "on_change"  # or "always"/"never"/"on_change"

    ensure_directories()
    init_models()

    kb_dir = Path(VECTOR_STORE_DIR) / kb
    kb_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = kb_dir / "manifest.json"
    docstore_path = kb_dir / "documents_docstore.json"

    bm25_dir = Path(BM25_STORE_DIR) / kb
    bm25_docstore_path = bm25_dir / "bm25_docstore.json"

    print("\n--- Unified Ingestion ---")
    print(f"KB: {kb}")
    print(f"Source docs: {sources_dir}")
    print(f"Chroma: {kb_dir}")
    print(f"BM25:   {bm25_dir}")

    manifest = load_manifest(manifest_path)
    if docstore_path.exists():
        docstore = SimpleDocumentStore.from_persist_path(str(docstore_path))
    else:
        docstore = SimpleDocumentStore()

    chroma_client = chromadb.PersistentClient(path=str(kb_dir))
    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection, batch_size=500)
    storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)

    node_parser = MarkdownNodeParser(include_metadata=True, include_prev_next_rel=True)
    title_extractor = TitleExtractor(nodes=5, llm=Settings.llm)
    keyword_extractor = KeywordExtractor(keywords=10, llm=Settings.llm)
    summary_extractor = SummaryExtractor(summaries=["self", "prev", "next"], llm=Settings.llm)

    pipeline = IngestionPipeline(
        transformations=[
            node_parser,
            title_extractor,
            keyword_extractor,
            summary_extractor,
        ]
    )
    pipeline_no_parse = IngestionPipeline(
        transformations=[title_extractor, keyword_extractor, summary_extractor]
    )

    pdf_reader = DoclingReader()
    url_reader = DoclingReader()

    items = discover_sources(sources_dir, urls_file)
    print(f"Discovered {len(items)} items.")

    processed_any = False
    start_time = time.time()

    for item in items:
        print(f"\nChecking {item.source_type}: {item.doc_id}")
        try:
            current_hash = ""
            if item.source_type in ("PDF", "MD") and item.path:
                current_hash = sha256_file(item.path)

            existing_hash = manifest.get(item.doc_id)
            if not force and existing_hash and current_hash and existing_hash == current_hash:
                print(" -> Unchanged; skipping.")
                continue

            documents = load_documents(item, pdf_reader, url_reader)
            if not documents:
                print(" -> No documents loaded; skipping.")
                continue

            if item.source_type == "URL":
                concatenated = "\n".join(
                    [doc.get_content(metadata_mode="none") for doc in documents]
                ).encode("utf-8", errors="ignore")
                current_hash = sha256_bytes(concatenated)
                if not force and existing_hash and existing_hash == current_hash:
                    print(" -> URL content unchanged; skipping.")
                    continue

            base_meta: Dict[str, str] = {
                "doc_id": item.doc_id,
                "source_type": item.source_type,
                "kb_name": kb,
                "hash": current_hash,
            }
            if item.source_type in ("PDF", "MD") and item.path:
                base_meta["filename"] = item.path.as_posix()
            if item.source_type == "URL" and item.url:
                base_meta["url"] = item.url

            attach_base_metadata(documents, base_meta)

            if existing_hash and existing_hash != current_hash:
                delete_existing_nodes(chroma_collection, item.doc_id)
            if force:
                delete_existing_nodes(chroma_collection, item.doc_id)

            if item.source_type == "MD":
                print(" -> Creating single node from Markdown and running extractors...")
                md_text = documents[0].get_content(metadata_mode="none")
                md_node = TextNode(text=md_text, metadata=documents[0].metadata)
                nodes = pipeline_no_parse.run(nodes=[md_node], show_progress=True)
            else:
                print(" -> Running document pipeline (parse, extract, embed)...")
                nodes = pipeline.run(documents=documents, show_progress=True)

            if not nodes:
                print(" -> No nodes generated; skipping.")
                continue

            print(" -> Upserting nodes into Chroma vector store...")
            VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)

            print(" -> Persisting document store...")
            docstore.add_documents(documents)
            docstore.persist(persist_path=str(docstore_path))

            manifest[item.doc_id] = current_hash
            print(" -> Saving manifest (atomic checkpoint)...")
            save_manifest(manifest_path, manifest)

            processed_any = True
            print(" -> Completed.")
        except Exception as exc:
            print(f" -> ERROR processing document: {exc}")
            print(" -> Skipping to next document. Previously processed documents are safe.")
            import traceback

            traceback.print_exc()

    save_manifest(manifest_path, manifest)

    if rebuild_bm25_mode == "always" or (rebuild_bm25_mode == "on_change" and processed_any):
        print("\nRegenerating BM25 store from Chroma...")
        try:
            collection_data = chroma_collection.get(include=["documents", "metadatas"])
            ids = collection_data.get("ids", [])
            documents = collection_data.get("documents", [])
            metadatas = collection_data.get("metadatas", [])

            if not ids:
                print("Warning: Chroma collection is empty; BM25 docstore not created.")
            else:
                nodes = []
                for cid, text, meta in zip(ids, documents, metadatas):
                    nodes.append(
                        TextNode(
                            id_=cid,
                            text=text or "",
                            metadata=meta or {},
                        )
                    )

                bm25_dir.mkdir(parents=True, exist_ok=True)
                bm25_docstore = SimpleDocumentStore()
                bm25_docstore.add_documents(nodes)
                bm25_docstore.persist(persist_path=str(bm25_docstore_path))
                print(f"BM25 docstore persisted to: {bm25_docstore_path}")
        except Exception as bm25_err:
            print(f"Warning: BM25 regeneration failed: {bm25_err}")
    else:
        print("Skipping BM25 regeneration (no changes).")

    elapsed = time.time() - start_time
    print("\n--- Ingestion complete ---")
    print(f"Processed any changes: {processed_any}")
    print(f"Elapsed: {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
