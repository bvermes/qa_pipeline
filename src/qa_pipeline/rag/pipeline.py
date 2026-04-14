from __future__ import annotations

from pathlib import Path

from qa_pipeline.rag.models import embed_texts, get_generator, get_reranker_model
from qa_pipeline.rag.prompting import build_answer_prompt
from qa_pipeline.rag.vector_store import DiskVectorStore
from qa_pipeline.schemas import AnswerResponse, SearchResult
from qa_pipeline.settings import get_config


class QAPipeline:
    def __init__(self, store_dir: Path):
        self.config = get_config()
        self.store = DiskVectorStore.load(store_dir)

    def retrieve(self, question: str) -> list[SearchResult]:
        query_vector = embed_texts([question])[0]
        retrieved = self.store.search(query_vector=query_vector, top_k=self.config.pipeline.retrieve_k)
        if not retrieved:
            return []

        reranker = get_reranker_model()
        scores = reranker.predict([(question, item.text) for item in retrieved])
        reranked = []
        for item, score in zip(retrieved, scores, strict=True):
            reranked.append(item.model_copy(update={"rerank_score": float(score)}))

        reranked.sort(key=lambda item: item.rerank_score or -1.0, reverse=True)
        return reranked[: self.config.pipeline.rerank_k]

    def answer(self, question: str) -> AnswerResponse:
        context = self.retrieve(question)
        if not context:
            return AnswerResponse(
                question=question,
                answer="The selected dataset does not contain enough information to answer that confidently.",
                sources=[],
                context=[],
            )

        top_score = context[0].rerank_score or 0.0
        if top_score < self.config.pipeline.low_relevance_threshold:
            return AnswerResponse(
                question=question,
                answer="The selected dataset does not contain enough information to answer that confidently.",
                sources=[],
                context=context,
            )

        prompt = build_answer_prompt(question=question, context=context)
        tokenizer, model = get_generator()
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        generated_ids = model.generate(
            **encoded,
            max_new_tokens=self.config.pipeline.max_new_tokens,
            do_sample=False,
        )
        generation = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

        sources: list[str] = []
        for item in context:
            if item.title not in sources:
                sources.append(item.title)

        return AnswerResponse(
            question=question,
            answer=generation,
            sources=sources,
            context=context,
        )
