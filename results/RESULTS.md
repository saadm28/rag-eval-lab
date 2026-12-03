# Results

Primary metric: **recall@5** (share of gold pages in the top 5), 309 questions. 95% CIs by bootstrap over questions; Δ is paired against the baseline; p-values are paired sign-flip tests, Holm-corrected across the 11 planned comparisons.

| Track | Variant | Recall@5 [95% CI] | Δ vs baseline [95% CI] | p (Holm) | Hit@5 | Full-answer hit@5 | nDCG@10 | Query ms p50 / p95 | Parse s/page | Embed min |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | Baseline | 0.437 [0.395, 0.480] | — | — | 0.761 | 0.662 | 0.485 | 27.8 / 29.9 | 0.655 | 15.6 |
| A. Parser | Dataset OCR text (reference) | 0.453 [0.412, 0.495] | +0.016 [-0.013, +0.045] | 1.000 | 0.809 | 0.712 | 0.498 | 29.3 / 33.8 | 0.000 | 14.2 |
| A. Parser | PyMuPDF4LLM (rule-based) | 0.415 [0.374, 0.457] | -0.022 [-0.049, +0.004] | 0.634 | 0.770 | 0.662 | 0.469 | 26.1 / 29.8 | 0.131 | 19.7 |
| B. Chunking | Recursive, 200 tokens | 0.431 [0.389, 0.474] | -0.006 [-0.036, +0.025] | 1.000 | 0.783 | 0.694 | 0.485 | 26.5 / 28.7 | 0.655 | 15.4 |
| B. Chunking | Recursive, 800 tokens | 0.377 [0.336, 0.418] | -0.060 [-0.092, -0.030] | 0.003 | 0.686 | 0.604 | 0.420 | 26.9 / 35.6 | 0.655 | 16.6 |
| B. Chunking | Structure-aware, 400 tokens | 0.454 [0.413, 0.497] | +0.017 [-0.011, +0.046] | 1.000 | 0.803 | 0.703 | 0.493 | 26.9 / 30.4 | 0.655 | 18.5 |
| B. Chunking | Whole page | 0.443 [0.401, 0.487] | +0.006 [-0.022, +0.035] | 1.000 | 0.770 | 0.685 | 0.494 | 24.1 / 26.0 | 0.655 | 12.5 |
| C. Embedder | BGE-M3 | 0.366 [0.325, 0.409] | -0.071 [-0.100, -0.042] | 0.001 | 0.676 | 0.581 | 0.423 | 22.8 / 25.6 | 0.655 | 17.4 |
| C. Embedder | bge-small-en-v1.5 | 0.362 [0.319, 0.405] | -0.075 [-0.103, -0.049] | 0.001 | 0.699 | 0.599 | 0.400 | 5.5 / 6.6 | 0.655 | 1.6 |
| D. Retrieval | BM25 (keyword) | 0.380 [0.338, 0.425] | -0.056 [-0.097, -0.018] | 0.050 | 0.667 | 0.599 | 0.408 | 0.1 / 0.1 | 0.655 | 0.0 |
| D. Retrieval | Hybrid (BM25 + dense, RRF) | 0.446 [0.404, 0.489] | +0.009 [-0.018, +0.037] | 1.000 | 0.764 | 0.698 | 0.486 | 24.7 / 26.5 | 0.655 | 15.6 |
| D. Retrieval | Hybrid + reranker | 0.475 [0.432, 0.517] | +0.038 [+0.003, +0.072] | 0.228 | 0.806 | 0.757 | 0.527 | 7180.5 / 7956.6 | 0.655 | 15.6 |

**Does it hold up?** Δ recall@5 vs baseline by who wrote the question, and the number of filings (of 6) where the variant scores lower / higher than the baseline (275 questions whose answer pages sit in one filing):

| Variant | Δ human-written (n=215) | Δ synthetic (n=94) | Filings lower / higher |
|---|---|---|---|
| Dataset OCR text (reference) | +0.008 | +0.034 | 2 / 4 |
| PyMuPDF4LLM (rule-based) | -0.024 | -0.018 | 4 / 2 |
| Recursive, 200 tokens | +0.008 | -0.038 | 3 / 3 |
| Recursive, 800 tokens | -0.070 | -0.038 | 6 / 0 |
| Structure-aware, 400 tokens | +0.017 | +0.019 | 1 / 5 |
| Whole page | +0.012 | -0.006 | 2 / 4 |
| BGE-M3 | -0.070 | -0.072 | 6 / 0 |
| bge-small-en-v1.5 | -0.069 | -0.090 | 5 / 1 |
| BM25 (keyword) | -0.042 | -0.090 | 5 / 1 |
| Hybrid (BM25 + dense, RRF) | +0.018 | -0.010 | 3 / 3 |
| Hybrid + reranker | +0.065 | -0.024 | 1 / 5 |

**Why questions were missed** (no relevant page in the top 5):

| Variant | Missed | parse | not_retrieved | ranked_low |
|---|---|---|---|---|
| Baseline | 74 / 309 | 0 | 17 | 57 |
| Dataset OCR text (reference) | 59 / 309 | 0 | 8 | 51 |
| PyMuPDF4LLM (rule-based) | 71 / 309 | 0 | 14 | 57 |
| Recursive, 200 tokens | 67 / 309 | 0 | 16 | 51 |
| Recursive, 800 tokens | 97 / 309 | 0 | 17 | 80 |
| Structure-aware, 400 tokens | 61 / 309 | 0 | 11 | 50 |
| Whole page | 71 / 309 | 0 | 13 | 58 |
| BGE-M3 | 100 / 309 | 0 | 22 | 78 |
| bge-small-en-v1.5 | 93 / 309 | 0 | 19 | 74 |
| BM25 (keyword) | 103 / 309 | 0 | 19 | 84 |
| Hybrid (BM25 + dense, RRF) | 73 / 309 | 0 | 10 | 63 |
| Hybrid + reranker | 60 / 309 | 0 | 9 | 51 |
