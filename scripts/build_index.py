from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qa_pipeline.ingestion.chunking import chunk_documents
from qa_pipeline.io_utils import read_jsonl
from qa_pipeline.rag.models import embed_texts
from qa_pipeline.rag.vector_store import DiskVectorStore
from qa_pipeline.schemas import DocumentRecord
from qa_pipeline.settings import get_config


def main() -> None:
    config = get_config()
    raw_path = config.raw_data_dir / "wiki_pages.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw corpus at {raw_path}. Run python scripts/fetch_wikipedia.py first."
        )

    documents = read_jsonl(raw_path, DocumentRecord)
    chunks = chunk_documents(
        documents=documents,
        chunk_size_words=config.pipeline.chunk_size_words,
        chunk_overlap_words=config.pipeline.chunk_overlap_words,
    )
    embeddings = embed_texts([chunk.text for chunk in chunks])
    store = DiskVectorStore.build(
        store_dir=config.artifact_dir / "vector_store",
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=config.pipeline.embedding_model,
    )
    print(f"Indexed {len(store.chunks)} chunks into {store.store_dir}")


if __name__ == "__main__":
    main()
