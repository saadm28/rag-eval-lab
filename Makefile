.PHONY: setup data check stats lint test

setup:  ## install dependencies into .venv
	uv sync

data:  ## download the pinned dataset subset (~30 MB) into data/raw
	uv run rel download

check:  ## verify relevance labels line up with PDF pages
	uv run rel check-alignment

stats:  ## print a summary of the question set
	uv run rel stats

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest
