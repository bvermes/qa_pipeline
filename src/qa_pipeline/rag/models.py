from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from qa_pipeline.settings import get_config


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    config = get_config()
    return SentenceTransformer(config.pipeline.embedding_model)


@lru_cache(maxsize=1)
def get_reranker_model() -> CrossEncoder:
    config = get_config()
    return CrossEncoder(config.pipeline.reranker_model)


@lru_cache(maxsize=1)
def get_generator():
    config = get_config()
    tokenizer = AutoTokenizer.from_pretrained(config.pipeline.generator_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.pipeline.generator_model)
    return tokenizer, model


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)
