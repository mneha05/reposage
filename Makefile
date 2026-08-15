.PHONY: install dev test lint serve ingest clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check reposage tests

serve:
	reposage serve

# Index this repo as a quick smoke test:  make ingest
ingest:
	reposage ingest .

clean:
	rm -rf .reposage .pytest_cache .ruff_cache **/__pycache__ *.egg-info
