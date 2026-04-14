from __future__ import annotations

from qa_pipeline.schemas import SearchResult


def build_answer_prompt(question: str, context: list[SearchResult]) -> str:
    context_blocks = []
    for index, chunk in enumerate(context, start=1):
        context_blocks.append(
            "\n".join(
                [
                    f"Context {index}",
                    f"Title: {chunk.title}",
                    f"Category: {chunk.group}",
                    f"Text: {chunk.text}",
                ]
            )
        )

    joined_context = "\n\n".join(context_blocks)
    return (
        "Answer the question using only the supplied context.\n"
        "If the context is insufficient, say that the selected dataset does not contain enough information.\n"
        "Keep the answer concise, factual, and human-readable.\n\n"
        f"{joined_context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
