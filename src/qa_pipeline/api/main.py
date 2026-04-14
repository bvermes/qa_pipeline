from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from qa_pipeline.bootstrap import ensure_vector_store
from qa_pipeline.rag.pipeline import QAPipeline
from qa_pipeline.schemas import AnswerResponse, QueryRequest
from qa_pipeline.settings import get_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()
    ensure_vector_store()
    app.state.pipeline = QAPipeline(config.artifact_dir / "vector_store")
    yield


app = FastAPI(
    title="Interview Q&A Pipeline",
    description="A containerized RAG service over a curated Wikipedia dataset.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def healthcheck() -> dict:
    pipeline: QAPipeline = app.state.pipeline
    manifest = pipeline.store.manifest()
    return {"status": "ok", "index": manifest}


@app.post("/qa", response_model=AnswerResponse)
def answer_question(payload: QueryRequest) -> AnswerResponse:
    pipeline: QAPipeline = app.state.pipeline
    return pipeline.answer(payload.question)


@app.get("/sources")
def list_sources() -> dict:
    pipeline: QAPipeline = app.state.pipeline
    titles = sorted({chunk.title for chunk in pipeline.store.chunks})
    return {"sources": titles}
