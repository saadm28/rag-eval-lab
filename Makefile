.PHONY: setup data check stats lint test reproduce grid

setup:  ## install everything, including local parsers, models and plotting
	uv sync --all-extras

data:  ## download the pinned dataset subset (~30 MB) into data/raw
	uv run rel download

check:  ## verify relevance labels line up with PDF pages
	uv run rel check-alignment

stats:  ## print a summary of the question set
	uv run rel stats

reproduce:  ## rebuild results/RESULTS.md and the charts from the committed runs (seconds, no models)
	uv run rel report > /dev/null
	uv run --extra plot rel chart
	@echo "Rebuilt results/RESULTS.md and results/charts/"

grid:  ## re-run every experiment from scratch (hours: parses PDFs and runs local models)
	uv run rel export-questions
	uv run rel run-grid --force
	$(MAKE) reproduce

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest
