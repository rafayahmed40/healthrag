.PHONY: up down seed test lint fmt clean demo

PYTHON := python3
UV := uv

up:
	docker compose up -d
	@echo "Waiting for services to be healthy..."
	@sleep 10
	$(PYTHON) -m infra.setup_buckets
	$(PYTHON) -m infra.setup_db

down:
	docker compose down -v

seed:
	@echo "Downloading 10k PubMed abstracts..."
	$(PYTHON) -m ingest.download --count 10000
	@echo "Parsing and loading documents..."
	$(PYTHON) -m ingest.parser
	@echo "Chunking documents..."
	$(PYTHON) -m ingest.chunker --all
	@echo "Embedding and indexing..."
	$(PYTHON) -m index.qdrant_writer --all
	@echo "Seed complete."

seed-full:
	@echo "Full corpus ingestion (200k docs)..."
	$(PYTHON) -m ingest.download --count 200000
	$(PYTHON) -m ingest.parser --workers 8
	$(PYTHON) -m ingest.chunker --all --workers 8
	$(PYTHON) -m index.qdrant_writer --all --batch-size 512

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

test-unit:
	$(PYTHON) -m pytest tests/ -v --ignore=tests/integration --tb=short

test-integration:
	$(PYTHON) -m pytest tests/integration/ -v --tb=short

lint:
	$(PYTHON) -m ruff check .

fmt:
	$(PYTHON) -m ruff format .

install:
	$(UV) pip install -e ".[dev]"

demo:
	@echo "Running demo query..."
	curl -s -X POST http://localhost:8000/search \
	  -H "Content-Type: application/json" \
	  -d '{"query": "metformin renal function", "top_k": 5}' | python3 -m json.tool

benchmark:
	$(PYTHON) -m eval.benchmarks.baseline

eval:
	$(PYTHON) -m eval.runner

simulator:
	$(PYTHON) -m ingest.simulator --rate 100

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .coverage htmlcov/ .pytest_cache/
