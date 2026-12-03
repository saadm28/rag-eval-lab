"""Command-line entry point: `rel <command>`."""

import json
from collections import Counter, defaultdict
from functools import cache
from statistics import mean

import typer
from pypdf import PdfReader

from rag_eval_lab import config
from rag_eval_lab.data import load_docs, load_gold, load_pages, load_queries
from rag_eval_lab.data.alignment import check_doc, sample_pages
from rag_eval_lab.data.download import download_all

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def download(force: bool = typer.Option(False, help="Re-download files that already exist.")):
    """Download the pinned dataset subset into data/raw."""
    paths = download_all(force=force)
    size_mb = sum(p.stat().st_size for p in paths) / 1e6
    typer.echo(f"{len(paths)} files in {config.RAW_DIR} ({size_mb:.1f} MB)")


@app.command("check-alignment")
def check_alignment(
    pages_per_doc: int = typer.Option(60, help="Pages to compare per filing (gold pages first)."),
    seed: int = 0,
):
    """Verify that relevance-label page numbers match the PDF pages."""
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)
    meta = load_docs()

    by_doc: dict[str, dict[int, str]] = defaultdict(dict)
    for p in pages.values():
        by_doc[p.doc_id][p.page] = p.markdown
    gold_by_doc: dict[str, set[int]] = defaultdict(set)
    for g in gold.values():
        for key in g:
            gold_by_doc[key.doc_id].add(key.page)

    all_ok = True
    typer.echo(
        f"{'doc':<24}{'pdf':>6}{'labels':>8}{'meta':>6}{'checked':>9}"
        f"{'offset 0':>10}{'median sim':>12}  ok"
    )
    for doc_id in sorted(by_doc):
        reader = PdfReader(config.RAW_DIR / "pdfs" / f"{doc_id}.pdf")
        text_at = cache(lambda i, r=reader: r.pages[i].extract_text() or "")
        gold_sample = set(sorted(gold_by_doc[doc_id])[: pages_per_doc // 2])
        sample = sample_pages(list(by_doc[doc_id]), gold_sample, pages_per_doc, seed)
        res = check_doc(doc_id, by_doc[doc_id], text_at, len(reader.pages), meta[doc_id], sample)
        sims = sorted(res.similarities)
        median = sims[len(sims) // 2] if sims else 0.0
        zero = res.offsets[0] / res.checked if res.checked else 0.0
        all_ok &= res.aligned
        typer.echo(
            f"{doc_id:<24}{res.pdf_pages:>6}{res.dataset_pages:>8}{res.metadata_pages:>6}"
            f"{res.checked:>9}{zero:>10.0%}{median:>12.2f}  {'✓' if res.aligned else '✗'}"
        )
        if res.offsets[0] != res.checked:
            typer.echo(f"{'':<24}non-zero offsets: {dict(res.offsets)}")
    typer.echo("All filings aligned." if all_ok else "ALIGNMENT PROBLEM - see rows marked ✗.")
    raise typer.Exit(0 if all_ok else 1)


@app.command()
def retrieve(
    parser: str = typer.Option("vidore_md"),
    chunker: str = typer.Option("recursive_400"),
    retriever: str = typer.Option("bm25"),
):
    """Run one retrieval configuration and print its average metrics."""
    from rag_eval_lab.experiment import run

    res = run(parser, chunker, retriever)
    latencies = sorted(res.query_seconds)
    p50 = latencies[len(latencies) // 2] * 1000
    p95 = latencies[int(len(latencies) * 0.95)] * 1000
    metrics = "  ".join(f"{k} {v:.3f}" for k, v in res.summary().items())
    typer.echo(f"{parser} | {chunker} | {retriever} | {res.n_chunks} chunks")
    typer.echo(f"  {metrics}")
    typer.echo(
        f"  parse {res.parse_seconds / res.n_pages * 1000:.0f} ms/page (cached after first run) | "
        f"index {res.index_seconds:.1f} s | query p50 {p50:.2f} ms, p95 {p95:.2f} ms"
    )


@app.command("run-grid")
def run_grid(
    only: str = typer.Option("", help="Run only configs whose track or label contains this."),
    force: bool = typer.Option(False, help="Re-run configs that already have results."),
):
    """Run every planned configuration and save per-question results."""
    from rag_eval_lab.experiment import RESULTS_DIR, run, run_id
    from rag_eval_lab.grid import GRID

    for c in GRID:
        if only and only.lower() not in f"{c.track} {c.label}".lower():
            continue
        path = RESULTS_DIR / f"{run_id(c.parser, c.chunker, c.retriever)}.json"
        if path.exists() and not force:
            typer.echo(f"skip  {c.label} (already run)")
            continue
        typer.echo(f"run   {c.track} | {c.label}", nl=False)
        res = run(c.parser, c.chunker, c.retriever)
        res.save()
        typer.echo(f"  ->  recall@5 {res.summary()['recall@5']:.3f}")


QUESTIONS_FILE = config.REPO_ROOT / "results" / "questions.json"


@app.command("export-questions")
def export_questions():
    """Save each question's source and filings to results/questions.json (needs the data).

    The report uses this for its robustness table, so it can be rebuilt without the data.
    """
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)
    out = {
        q.query_id: {
            "source": "human" if q.generator == "human" else "synthetic",
            "type": q.query_type_for_generation,
            "filings": sorted({k.doc_id for k in gold[q.query_id]}),
        }
        for q in queries
    }
    QUESTIONS_FILE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    typer.echo(f"{len(out)} questions -> {QUESTIONS_FILE.relative_to(config.REPO_ROOT)}")


def _questions() -> dict[int, dict] | None:
    if not QUESTIONS_FILE.exists():
        return None
    return {int(k): v for k, v in json.loads(QUESTIONS_FILE.read_text()).items()}


@app.command()
def report():
    """Rebuild results/RESULTS.md from saved runs (no models or data needed)."""
    from rag_eval_lab.experiment import load_results
    from rag_eval_lab.report import build_report

    text = build_report(load_results(), _questions())
    out = config.REPO_ROOT / "results" / "RESULTS.md"
    out.write_text("# Results\n\n" + text + "\n")
    typer.echo(text)


@app.command()
def chart():
    """Redraw the README charts from saved runs (needs the `plot` extra)."""
    from rag_eval_lab.chart import draw_all
    from rag_eval_lab.experiment import load_results
    from rag_eval_lab.report import grid_rows

    for path in draw_all(grid_rows(load_results()), config.REPO_ROOT / "results" / "charts"):
        typer.echo(f"wrote {path.relative_to(config.REPO_ROOT)}")


@app.command()
def stats():
    """Summarise the question set and its gold pages."""
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)

    typer.echo(f"Questions ({config.LANGUAGE}): {len(queries)}")
    for label, counter in [
        ("type", Counter(q.query_type_for_generation for q in queries)),
        ("format", Counter(q.query_format for q in queries)),
        ("generator", Counter(q.generator for q in queries)),
    ]:
        typer.echo(f"  by {label}: {dict(counter.most_common())}")

    n_gold = [len(g) for g in gold.values()]
    n_full = [sum(s == 2 for s in g.values()) for g in gold.values()]
    n_docs = [len({k.doc_id for k in g}) for g in gold.values()]
    typer.echo(f"Gold pages per question: mean {mean(n_gold):.1f}, max {max(n_gold)}")
    typer.echo(f"Questions with no full-answer (score 2) page: {sum(n == 0 for n in n_full)}")
    typer.echo(f"Questions with no gold pages at all: {sum(n == 0 for n in n_gold)}")
    typer.echo(f"Questions spanning more than one filing: {sum(n > 1 for n in n_docs)}")
    typer.echo(f"Pages: {len(pages)} across {len({p.doc_id for p in pages.values()})} filings")
