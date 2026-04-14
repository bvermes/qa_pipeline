from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qa_pipeline.io_utils import read_json, read_jsonl, write_json, write_jsonl
from qa_pipeline.schemas import ChunkRecord, SearchResult


@dataclass
class DiskVectorStore:
    store_dir: Path
    embeddings: np.ndarray
    chunks: list[ChunkRecord]

    @property
    def manifest_path(self) -> Path:
        return self.store_dir / "manifest.json"

    @property
    def embeddings_path(self) -> Path:
        return self.store_dir / "embeddings.npy"

    @property
    def metadata_path(self) -> Path:
        return self.store_dir / "chunks.jsonl"

    @classmethod
    def build(
        cls,
        store_dir: Path,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray,
        embedding_model: str,
    ) -> "DiskVectorStore":
        store_dir.mkdir(parents=True, exist_ok=True)
        np.save(store_dir / "embeddings.npy", embeddings)
        write_jsonl(store_dir / "chunks.jsonl", chunks)
        write_json(
            store_dir / "manifest.json",
            {
                "num_chunks": len(chunks),
                "embedding_dimensions": int(embeddings.shape[1]) if len(embeddings.shape) > 1 else 0,
                "embedding_model": embedding_model,
            },
        )
        return cls(store_dir=store_dir, embeddings=embeddings, chunks=chunks)

    @classmethod
    def load(cls, store_dir: Path) -> "DiskVectorStore":
        embeddings = np.load(store_dir / "embeddings.npy")
        chunks = read_jsonl(store_dir / "chunks.jsonl", ChunkRecord)
        return cls(store_dir=store_dir, embeddings=embeddings, chunks=chunks)

    @classmethod
    def exists(cls, store_dir: Path) -> bool:
        return (store_dir / "embeddings.npy").exists() and (store_dir / "chunks.jsonl").exists()

    def manifest(self) -> dict:
        return read_json(self.manifest_path)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        scores = self.embeddings @ query_vector
        limit = min(top_k, len(scores))
        if limit == 0:
            return []

        top_indices = np.argpartition(scores, -limit)[-limit:]
        sorted_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[SearchResult] = []
        for index in sorted_indices:
            chunk = self.chunks[int(index)]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    title=chunk.title,
                    group=chunk.group,
                    source_url=chunk.source_url,
                    text=chunk.text,
                    retrieval_score=float(scores[index]),
                    metadata=chunk.metadata,
                )
            )
        return results
