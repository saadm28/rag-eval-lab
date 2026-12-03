"""Download the pinned dataset subset: questions, labels, metadata, PDFs and page text.

The corpus parquet files also hold page images (~1.3 GB). We read only the text
columns, so parquet range requests skip the image data.
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

from rag_eval_lab import config


def _fetch(filename: str, raw_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            repo_id=config.DATASET_ID,
            filename=filename,
            repo_type="dataset",
            revision=config.DATASET_REVISION,
            local_dir=raw_dir,
        )
    )


def pdf_files() -> list[str]:
    files = HfApi().list_repo_files(
        config.DATASET_ID, repo_type="dataset", revision=config.DATASET_REVISION
    )
    return sorted(f for f in files if f.startswith("pdfs/") and f.endswith(".pdf"))


def download_pages(raw_dir: Path) -> Path:
    """Write corpus_id, doc_id, page number and OCR markdown for every page."""
    out = raw_dir / config.PAGES_FILE
    fs = HfFileSystem()
    tables = []
    for name in config.CORPUS_FILES:
        path = f"datasets/{config.DATASET_ID}@{config.DATASET_REVISION}/{name}"
        with fs.open(path, "rb") as f:
            tables.append(pq.read_table(f, columns=config.CORPUS_COLUMNS))
    table = pa.concat_tables(tables).sort_by("corpus_id")
    pq.write_table(table, out)
    return out


def download_all(raw_dir: Path = config.RAW_DIR, force: bool = False) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    wanted = [config.QUERIES_FILE, config.QRELS_FILE, config.DOCS_FILE, *pdf_files()]
    paths = [
        raw_dir / f if (raw_dir / f).exists() and not force else _fetch(f, raw_dir) for f in wanted
    ]
    pages = raw_dir / config.PAGES_FILE
    if force or not pages.exists():
        download_pages(raw_dir)
    paths.append(pages)
    return paths
