from __future__ import annotations

import re

from qa_pipeline.schemas import ChunkRecord, DocumentRecord


def normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    paragraphs = [normalize_text(part) for part in re.split(r"\n+", text) if part.strip()]
    return paragraphs or [normalize_text(text)]


def split_long_paragraph(paragraph: str, max_words: int, overlap_words: int) -> list[str]:
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph]

    chunks: list[str] = []
    step = max(max_words - overlap_words, 1)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + max_words]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if start + max_words >= len(words):
            break
    return chunks


def chunk_document(
    document: DocumentRecord,
    chunk_size_words: int,
    chunk_overlap_words: int,
) -> list[ChunkRecord]:
    passages: list[str] = []
    for paragraph in split_paragraphs(document.text):
        passages.extend(
            split_long_paragraph(
                paragraph,
                max_words=chunk_size_words,
                overlap_words=chunk_overlap_words,
            )
        )

    chunks: list[ChunkRecord] = []
    buffer_words: list[str] = []

    def flush_buffer(chunk_index: int) -> None:
        if not buffer_words:
            return
        text = " ".join(buffer_words).strip()
        chunks.append(
            ChunkRecord(
                chunk_id=f"{document.doc_id}-chunk-{chunk_index:03d}",
                doc_id=document.doc_id,
                title=document.title,
                group=document.group,
                source_url=document.source_url,
                text=text,
                word_count=len(text.split()),
                metadata={"chunk_index": chunk_index},
            )
        )

    chunk_index = 0
    for passage in passages:
        passage_words = passage.split()
        if buffer_words and len(buffer_words) + len(passage_words) > chunk_size_words:
            flush_buffer(chunk_index)
            chunk_index += 1
            overlap = buffer_words[-chunk_overlap_words:] if chunk_overlap_words else []
            buffer_words = overlap.copy()
            if len(buffer_words) + len(passage_words) > chunk_size_words:
                allowed_overlap = max(0, chunk_size_words - len(passage_words))
                buffer_words = buffer_words[-allowed_overlap:] if allowed_overlap else []

        buffer_words.extend(passage_words)

    flush_buffer(chunk_index)
    return chunks


def chunk_documents(
    documents: list[DocumentRecord],
    chunk_size_words: int,
    chunk_overlap_words: int,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document=document,
                chunk_size_words=chunk_size_words,
                chunk_overlap_words=chunk_overlap_words,
            )
        )
    return chunks
