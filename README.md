# rag-eval-lab

[![CI](https://github.com/saadm28/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/saadm28/rag-eval-lab/actions/workflows/ci.yml)

**On 2,942 pages of real bank 10-K filings, the embedding model mattered far more than the PDF parser or chunking strategy. The slow, layout-aware parser was not detectably better than a 5× faster one, and the popular BGE-M3 embedder found 7 points fewer of the right pages than Qwen3-Embedding-0.6B.**

This is a controlled study of the choices you make when building retrieval (the "R" in RAG) over PDFs: parser, chunking, embedding model and ranking method. It changes one thing at a time and measures whether the right page lands in the top 5, with confidence intervals and multiple-comparison correction, so every claim can be checked.

It runs entirely on a laptop for $0: open local models, no API keys.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/charts/delta_recall_dark.svg">
  <img alt="Change in recall@5 versus the baseline for 11 variants, with 95% confidence intervals. 800-token chunks, BGE-M3, bge-small and BM25 are significantly worse; all other variants are within noise; hybrid plus reranker is the best at +3.8 points but not significant after correction." src="results/charts/delta_recall_light.svg">
</picture>

## Findings

The baseline (Docling parser, 400-token chunks, Qwen3-Embedding-0.6B) puts **44%** of the relevant pages in the top 5, and at least one relevant page in the top 5 for **76%** of questions.

1. **The embedding model is the biggest lever.** Swapping Qwen3-Embedding-0.6B for BGE-M3 cost **7.1 points** [95% CI 4.2–10.0], and the small bge-small-en-v1.5 cost **7.5 points** [4.9–10.3]. BGE-M3 was lower in all 6 filings. It's a widely used default, and here it was the wrong pick, so it's worth testing embedders on your own documents.
2. **The expensive parser wasn't worth it here.** Docling (layout and table models) takes 0.66 s/page; PyMuPDF4LLM (rule-based) takes 0.13 s/page. The difference in recall@5, −2.2 points [−4.9, +0.4], is not significant. The dataset's own OCR text was no better either. No question was missed because a parser lost the answer page's text.
3. **Chunk boundaries matter more than chunk size.** 800-token chunks were **6.0 points worse** [3.0–9.2], and worse in all 6 filings. Yet whole-page chunks, which are about the same size (median 830 vs 745 tokens), were fine (+0.6). The difference is that 65% of 800-token chunks straddle two pages, so a single hit drags a second, often irrelevant page into the top 5. This explanation is my reading of the data, not a separate test. 200-token and structure-aware chunks were within noise of 400.
4. **Keyword search alone (BM25) is not enough** (−5.6 points [1.8–9.7], borderline significant at Holm p = 0.0496). Adding BM25 to dense retrieval (hybrid) neither helped nor hurt (+0.9).
5. **A reranker gave the best result, but at a real cost.** Hybrid + bge-reranker-v2-m3 scored **+3.8 points** [+0.3, +7.2] and raised "a full-answer page in the top 5" from 66% to 76%. After correcting for 11 comparisons, though, it is not significant (Holm p = 0.23). It also costs about 7 s per question on a laptop, versus 28 ms without it.
6. **Most misses are a ranking problem.** For the baseline's 74 misses, the right page was usually retrieved but ranked 6th–50th (57 questions), rather than not retrieved at all (17).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/charts/quality_vs_speed_dark.svg">
  <img alt="Recall@5 against median query time on a log scale. BM25 is fastest at 0.1 ms but lower quality; most dense variants cluster around 25 ms near the baseline; hybrid plus reranker is the highest quality at about 7 seconds per query." src="results/charts/quality_vs_speed_light.svg">
</picture>

### What I'd pick for a real system

- **Start with the cheap parser.** Use PyMuPDF4LLM, and switch to Docling only if your own evaluation shows tables or layout are losing answers. That makes ingestion 5× faster at no detectable cost here.
- **Chunk at around 400 tokens, or by page, and avoid chunks that span page boundaries** when answers are cited by page.
- **Spend the effort on the embedding model,** and evaluate it on your own documents before committing. A well-known model lost 7 points here.
- **Add a reranker if the latency budget allows** (a GPU server, or async use). It was the only change that pointed upward, so I'd confirm it on more questions before relying on it.

## Results

Recall@5 = the share of a question's relevant pages that appear in the top 5. Δ is paired against the baseline. Full table, with Hit@5, nDCG@10, p95 latency and embedding time, in [results/RESULTS.md](results/RESULTS.md).

| Track | Variant | Recall@5 [95% CI] | Δ vs baseline [95% CI] | p (Holm) | Query ms (p50) | Parse s/page |
|---|---|---|---|---|---|---|
| | **Baseline** | 0.437 [0.395, 0.480] | — | — | 28 | 0.655 |
| Parser | Dataset OCR text (reference) | 0.453 [0.412, 0.495] | +0.016 [−0.013, +0.045] | 1.000 | 29 | — |
| Parser | PyMuPDF4LLM | 0.415 [0.374, 0.457] | −0.022 [−0.049, +0.004] | 0.634 | 26 | 0.131 |
| Chunking | Recursive, 200 tokens | 0.431 [0.389, 0.474] | −0.006 [−0.036, +0.025] | 1.000 | 27 | 0.655 |
| Chunking | Recursive, 800 tokens | 0.377 [0.336, 0.418] | **−0.060** [−0.092, −0.030] | **0.003** | 27 | 0.655 |
| Chunking | Structure-aware, 400 tokens | 0.454 [0.413, 0.497] | +0.017 [−0.011, +0.046] | 1.000 | 27 | 0.655 |
| Chunking | Whole page | 0.443 [0.401, 0.487] | +0.006 [−0.022, +0.035] | 1.000 | 24 | 0.655 |
| Embedder | BGE-M3 | 0.366 [0.325, 0.409] | **−0.071** [−0.100, −0.042] | **0.001** | 23 | 0.655 |
| Embedder | bge-small-en-v1.5 | 0.362 [0.319, 0.405] | **−0.075** [−0.103, −0.049] | **0.001** | 5.5 | 0.655 |
| Retrieval | BM25 | 0.380 [0.338, 0.425] | **−0.056** [−0.097, −0.018] | **0.050** | 0.1 | 0.655 |
| Retrieval | Hybrid (BM25 + dense, RRF) | 0.446 [0.404, 0.489] | +0.009 [−0.018, +0.037] | 1.000 | 25 | 0.655 |
| Retrieval | Hybrid + reranker | 0.475 [0.432, 0.517] | +0.038 [+0.003, +0.072] | 0.228 | 7,181 | 0.655 |

**Does it hold up?** The significant findings point the same way for human-written and synthetic questions, and in most of the 6 filings (for example, BGE-M3 and 800-token chunks are lower in 6 of 6). The reranker's gain comes from the human-written questions (+6.5 points, versus −2.4 on synthetic ones). That split was not planned in advance, so treat it as a lead, not a result. See the robustness table in [results/RESULTS.md](results/RESULTS.md).

## Method

**Data.** [ViDoRe V3 Finance-EN](https://huggingface.co/datasets/vidore/vidore_v3_finance_en) (CC BY 4.0), pinned to a fixed revision:
- FY2024 10-K filings from six US banks: 2,942 pages, public domain via SEC EDGAR
- 309 English questions (215 written by people, 94 synthetic)
- relevant pages marked by annotators, graded "fully answers" or "relevant"; on average 4.7 relevant pages per question, and 34 questions span more than one filing
- `make check` confirms the labelled page numbers line up with the PDF pages (they do, for every filing)

**Design.**
- One factor changes at a time from a fixed baseline, across four tracks: parser, chunking, embedding model, ranking method.
- The 11 comparisons were written down in [`grid.py`](src/rag_eval_lab/grid.py) before any results existed.
- Retrieval returns chunks, which are mapped to pages. A chunk spanning two pages counts for both, and duplicates keep their best rank.

**Statistics.** Every configuration answers the same questions, so comparisons are paired per question:
- 95% CIs come from a bootstrap over questions (10,000 resamples).
- p-values come from a paired sign-flip permutation test, Holm-corrected across the 11 planned comparisons.
- Anything chosen after seeing results is labelled exploratory.

**Failure attribution.** Every question with no relevant page in the top 5 is put in one of three groups:
- *parse*: the parser lost the page's text, judged by token overlap with the dataset's reference text
- *not retrieved*: the page is outside the top 50
- *ranked low*: the page is retrieved but ranked 6th–50th

**Models.** All open and run locally, each pinned to an exact commit in the code:
- embedders: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [BGE-M3](https://huggingface.co/BAAI/bge-m3), [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- reranker: [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- parsers: [Docling](https://github.com/docling-project/docling), [PyMuPDF4LLM](https://github.com/pymupdf/pymupdf4llm)
- keyword search: [bm25s](https://github.com/xhluca/bm25s)

BGE-M3's main branch only ships pickle weights, so the code loads Hugging Face's safetensors conversion; its weights were checked to be bit-identical to the original.

## Reproduce

```bash
git clone https://github.com/saadm28/rag-eval-lab && cd rag-eval-lab
make reproduce   # rebuild every table and chart from the committed runs: seconds, no models
```

Every run's per-question scores, rankings and timings are committed under [`results/runs/`](results/runs). CI checks that the results table rebuilds from them byte for byte.

To re-run the experiments from scratch (about 3–4 hours on an Apple M5 laptop with 24 GB, mostly Docling parsing and embedding; about 8 GB of models):

```bash
make setup   # install with uv, including parsers and models
make data    # download the pinned dataset subset (~30 MB)
make check   # verify the page labels line up with the PDFs
make grid    # parse, chunk, embed and score all 12 configurations
make test    # unit and property tests (no data or models needed)
```

## Limitations

- **One domain, six documents.** All bank 10-Ks from one year; results may not transfer to other document types. Per-filing results are shown, but six filings are too few for a formal by-document analysis.
- **Small effects are invisible.** With 309 questions, differences under about 3–4 points can't be told apart from noise. "Not significant" means "not detectably different", not "the same".
- **Page-level labels.** Relevance is judged per page, so the study measures finding the right page, not the exact passage.
- **Retrieval only.** No answers are generated or graded; that's planned as a v2 answer track.
- **Laptop latency.** Timings come from one machine and are best read relative to each other. The reranker would be much faster on a GPU server. One question at a time, after a warm-up query.
- **Models were used as published,** with default settings and no fine-tuning. Embedders read up to 1,024 tokens (512 for bge-small), so at least a third of whole-page chunks were truncated. Reranking looks at the top 50 chunks.
- **BM25's result is borderline** (Holm p = 0.0496). The permutation p-value has some Monte Carlo noise, so it could land either side of 0.05 with a different random seed.

## Repo layout

```
src/rag_eval_lab/
  data/        dataset download (pinned), loaders, page-alignment check
  parse/       Docling, PyMuPDF4LLM and the dataset's OCR text, with an on-disk cache
  chunk/       recursive, structure-aware and whole-page chunkers
  retrieve/    BM25, dense, hybrid (RRF) and cross-encoder reranking
  metrics/     recall@k, hit@k, MRR, graded nDCG
  stats.py     paired bootstrap CIs, sign-flip tests, Holm correction
  attribution.py  why each miss happened
  grid.py      the planned experiments
  report.py, chart.py  tables and charts from saved runs
results/       committed runs, RESULTS.md and charts
tests/         unit and Hypothesis property tests
```

## License

Code: MIT. Data: ViDoRe V3 Finance-EN, CC BY 4.0 (authors on the dataset card). The underlying 10-K filings are public SEC records.
