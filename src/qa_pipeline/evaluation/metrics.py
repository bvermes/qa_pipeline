from __future__ import annotations

from collections import Counter
import re
import string

from qa_pipeline.rag.models import embed_texts


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def exact_match_score(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1_score(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def semantic_similarity(prediction: str, reference: str) -> float:
    embeddings = embed_texts([prediction, reference])
    return float(embeddings[0] @ embeddings[1])


def groundedness_score(answer: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0

    answer_embedding = embed_texts([answer])[0]
    context_embeddings = embed_texts(contexts)
    return float(max(context_embeddings @ answer_embedding))


def retrieval_hit_rate(expected_sources: list[str], retrieved_sources: list[str]) -> float:
    if not expected_sources:
        return 0.0
    expected = {source.lower() for source in expected_sources}
    retrieved = {source.lower() for source in retrieved_sources}
    return len(expected & retrieved) / len(expected)
