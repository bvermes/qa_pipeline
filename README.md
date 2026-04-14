# Q&A Pipeline

Containerized Retrieval-Augmented Generation (RAG) Q&A pipeline for the Data Scientist / Machine Learning Engineer assignment.

For a detailed build walkthrough and interview talking points, see `INTERVIEW_PREP.md`.

The system answers natural-language questions over a curated Wikipedia snapshot covering AI/ML concepts, tools, and companies. It uses a full retrieval pipeline:

- a reproducible ingestion step
- a disk-backed vector store with metadata
- dense retrieval plus reranking
- a local pretrained LLM for final answer generation
- a FastAPI service and a minimal Streamlit UI
- an offline evaluation harness

## Plan

1. Pick a compact, public dataset that is easy to reproduce and evaluate.
2. Ingest the source data into a structured document store.
3. Chunk documents and persist embeddings plus metadata in a local vector store.
4. Retrieve broadly, rerank narrowly, then answer with a local pretrained model.
5. Expose the pipeline through an API and a lightweight demo UI.
6. Measure retrieval and answer quality with a fixed evaluation set.

## Implemented Solution

### Dataset

I selected a curated Wikipedia corpus focused on the AI/ML ecosystem:

- concepts: `Artificial intelligence`, `Machine learning`, `Data science`, `Large language model`, `Retrieval-augmented generation`
- tools: `Python (programming language)`, `NumPy`, `pandas (software)`, `Scikit-learn`, `TensorFlow`, `PyTorch`
- companies: `OpenAI`, `Nvidia`, `Microsoft`, `Google`, `Amazon (company)`

The repo includes:

- `config/dataset.yaml`: source configuration
- `scripts/fetch_wikipedia.py`: reproducible ingestion from Wikipedia
- `data/raw/wiki_pages.jsonl`: generated corpus snapshot for easier reproduction

### RAG Architecture

- Vector store: local disk-backed store using `embeddings.npy` + `chunks.jsonl`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Retriever: cosine similarity over normalized dense embeddings
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Generator: `google/flan-t5-small`

Why this design:

- It stays fully local and uses only pretrained open models.
- It is lightweight enough to run on CPU for a demo.
- The vector store is simple but reproducible for a corpus of this size.
- Two-stage retrieval improves precision without needing an external vector database.

### Current Build Stats

- documents: `16`
- chunks: `842`
- embedding size: `384`

See `artifacts/vector_store/manifest.json` after indexing.

### API And Demo

FastAPI endpoints:

- `GET /health`
- `GET /sources`
- `POST /qa`

Minimal Streamlit demo:

- `src/qa_pipeline/demo/app.py`

## Repository Structure

- `src/qa_pipeline/ingestion/`: Wikipedia ingestion and chunking
- `src/qa_pipeline/rag/`: vector store, models, prompt, pipeline
- `src/qa_pipeline/api/`: FastAPI app
- `src/qa_pipeline/demo/`: Streamlit UI
- `src/qa_pipeline/evaluation/`: evaluation metrics
- `scripts/`: ingestion, indexing, evaluation entrypoints
- `config/`: dataset and pipeline configuration

## Run Locally

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Build the corpus and index:

```bash
.venv/bin/python scripts/fetch_wikipedia.py
.venv/bin/python scripts/build_index.py
```

Start the API:

```bash
.venv/bin/uvicorn qa_pipeline.api.main:app --host 0.0.0.0 --port 8000
```

Start the demo UI:

```bash
QA_PIPELINE_API_URL=http://localhost:8000 .venv/bin/streamlit run src/qa_pipeline/demo/app.py --server.address 0.0.0.0 --server.port 8501
```

Run the evaluation:

```bash
.venv/bin/python scripts/evaluate.py
```

Run the tests:

```bash
.venv/bin/pytest
```

## Docker

Container files are included:

- `Dockerfile`
- `docker-compose.yml`
- `.dockerignore`

Expected command:

```bash
docker compose up --build
```

The API is exposed on port `8000` and the Streamlit demo on port `8501`.

## Example API Request

```bash
curl -X POST http://localhost:8000/qa \
  -H "Content-Type: application/json" \
  -d '{"question":"What is retrieval-augmented generation?"}'
```

## Evaluation

The evaluation set lives in `data/eval/questions.json`.

Metrics currently tracked:

- `retrieval_hit_rate`: whether the expected source pages are retrieved
- `token_f1`: lexical overlap with the reference answer
- `semantic_similarity`: embedding similarity to the reference answer
- `groundedness`: similarity between the generated answer and retrieved context

Latest run:

| Metric | Value |
| --- | ---: |
| exact_match | 0.000 |
| token_f1 | 0.298 |
| semantic_similarity | 0.520 |
| groundedness | 0.560 |
| retrieval_hit_rate | 0.900 |

Artifacts:

- `artifacts/evaluation/results.json`
- `artifacts/evaluation/summary.md`

Interpretation:

- Retrieval is strong for this curated corpus.
- Generation is the current bottleneck, which is expected with a very small fully local model.
- For a production system, I would keep the retrieval stack and upgrade the generator.

## Accessibility Suggestions

1. Wrap the API in an authenticated internal web app with saved conversations, citations, and source links.
2. Add a Slack or Microsoft Teams bot so users can query the knowledge base in their existing workflow.
3. Add role-aware filtering and feedback capture so end users only see approved sources and can flag bad answers.

## Limitations And Next Steps

- The generator is intentionally lightweight for portability, so answer fluency and completeness are weaker than the retrieval quality.
- The current retriever is dense-only. A hybrid retriever with BM25 plus dense embeddings would likely improve factual precision.
- The evaluation set is small and manually curated. Expanding it with harder multi-hop and unanswerable questions would make the benchmark more useful.