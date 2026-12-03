# rag-eval-lab

> 🚧 Work in progress.

**Question:** on real bank 10-K filings, which PDF parsing, chunking and retrieval choices actually find the right page, and how much speed do you trade for it?

Runs entirely on a laptop for $0: local models only, no API keys.

## Data

[ViDoRe V3 Finance-EN](https://huggingface.co/datasets/vidore/vidore_v3_finance_en) (CC BY 4.0): FY2024 10-K filings from six US banks (2,942 pages), with 309 English questions whose answer pages were marked by human annotators. The source filings are public domain (SEC EDGAR). The dataset is pinned to a fixed revision in `src/rag_eval_lab/config.py`.

## Quick start

```bash
make setup   # install (needs uv)
make data    # download the pinned dataset subset (~30 MB)
make check   # verify the answer-page labels line up with the PDF pages
make test
```
