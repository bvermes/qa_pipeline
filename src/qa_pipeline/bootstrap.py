from __future__ import annotations

from qa_pipeline.ingestion.chunking import chunk_documents
from qa_pipeline.ingestion.wikipedia import fetch_wikipedia_page
from qa_pipeline.io_utils import read_jsonl, write_jsonl
from qa_pipeline.rag.models import embed_texts
from qa_pipeline.rag.vector_store import DiskVectorStore
from qa_pipeline.schemas import DocumentRecord
from qa_pipeline.settings import get_config


def ensure_raw_corpus(force_refresh: bool = False) -> None:
    config = get_config()
    raw_path = config.raw_data_dir / "wiki_pages.jsonl"
    if raw_path.exists() and not force_refresh:
        return

    documents = [
        fetch_wikipedia_page(title=page.title, group=page.group)
        for page in config.dataset.pages
    ]
    write_jsonl(raw_path, documents)


def ensure_vector_store(force_rebuild: bool = False) -> None:
    config = get_config()
    store_dir = config.artifact_dir / "vector_store"
    if DiskVectorStore.exists(store_dir) and not force_rebuild:
        return

    ensure_raw_corpus()
    documents = read_jsonl(config.raw_data_dir / "wiki_pages.jsonl", DocumentRecord)
    chunks = chunk_documents(
        documents=documents,
        chunk_size_words=config.pipeline.chunk_size_words,
        chunk_overlap_words=config.pipeline.chunk_overlap_words,
    )
    embeddings = embed_texts([chunk.text for chunk in chunks])
    DiskVectorStore.build(
        store_dir=store_dir,
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=config.pipeline.embedding_model,
    )
