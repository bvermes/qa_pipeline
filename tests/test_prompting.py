from qa_pipeline.rag.prompting import build_answer_prompt
from qa_pipeline.schemas import SearchResult


def test_prompt_contains_question_and_context_titles() -> None:
    prompt = build_answer_prompt(
        question="What is PyTorch?",
        context=[
            SearchResult(
                chunk_id="chunk-1",
                title="PyTorch",
                group="tool",
                source_url="https://example.com",
                text="PyTorch is an open-source machine learning library.",
                retrieval_score=0.8,
                rerank_score=0.9,
            )
        ],
    )

    assert "What is PyTorch?" in prompt
    assert "Title: PyTorch" in prompt
    assert "using only the supplied context" in prompt.lower()
