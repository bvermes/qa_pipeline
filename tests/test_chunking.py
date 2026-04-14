from qa_pipeline.ingestion.chunking import chunk_document
from qa_pipeline.schemas import DocumentRecord


def test_chunk_document_respects_size_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(260))
    document = DocumentRecord(
        doc_id="doc-1",
        title="Test Doc",
        group="concept",
        source="Wikipedia",
        source_url="https://example.com",
        fetched_at="2026-04-14T00:00:00Z",
        text=text,
    )

    chunks = chunk_document(document=document, chunk_size_words=100, chunk_overlap_words=20)

    assert len(chunks) == 3
    assert all(chunk.word_count <= 100 for chunk in chunks)
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]


def test_chunk_ids_are_stable() -> None:
    document = DocumentRecord(
        doc_id="doc-2",
        title="Short Doc",
        group="tool",
        source="Wikipedia",
        source_url="https://example.com",
        fetched_at="2026-04-14T00:00:00Z",
        text="one two three four five six",
    )

    chunks = chunk_document(document=document, chunk_size_words=20, chunk_overlap_words=5)

    assert [chunk.chunk_id for chunk in chunks] == ["doc-2-chunk-000"]
