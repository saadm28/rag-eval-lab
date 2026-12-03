"""Paths and pinned dataset settings."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("REL_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"

DATASET_ID = "vidore/vidore_v3_finance_en"
# Pinned so every result is reproducible against the exact same files.
DATASET_REVISION = "7f432c176d82e27546501ad8064a713ac3071809"
LANGUAGE = "english"

# Files fetched from the dataset repo (paths inside the repo).
QUERIES_FILE = "queries/test-00000-of-00001.parquet"
QRELS_FILE = "qrels/test-00000-of-00001.parquet"
DOCS_FILE = "documents_metadata/test-00000-of-00001.parquet"
CORPUS_FILES = [f"corpus/test-0000{i}-of-00003.parquet" for i in range(3)]
# Only these corpus columns are read; the page images (~1.3 GB) are skipped.
CORPUS_COLUMNS = ["corpus_id", "doc_id", "page_number_in_doc", "markdown"]

# Local file holding the page index + the dataset's own OCR markdown.
PAGES_FILE = "pages.parquet"
