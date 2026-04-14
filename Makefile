PYTHON ?= python3

.PHONY: install ingest index bootstrap api ui eval test

install:
	$(PYTHON) -m pip install -e ".[dev]"

ingest:
	$(PYTHON) scripts/fetch_wikipedia.py

index:
	$(PYTHON) scripts/build_index.py

bootstrap:
	$(PYTHON) scripts/fetch_wikipedia.py
	$(PYTHON) scripts/build_index.py

api:
	uvicorn qa_pipeline.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run src/qa_pipeline/demo/app.py --server.address 0.0.0.0 --server.port 8501

eval:
	$(PYTHON) scripts/evaluate.py

test:
	pytest
