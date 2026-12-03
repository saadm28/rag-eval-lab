"""Page-level retrieval metrics against graded gold labels.

Gold labels: {page: score}, where 2 = the page fully answers the question and
1 = relevant but not enough on its own. `ranked` is a list of distinct pages,
best first. Each metric scores one question; averaging happens in the stats layer.

Metrics that need a full-answer page (score 2) return None for questions that
have none, so those questions are left out of the average rather than counted
as failures.
"""

import math
from collections.abc import Sequence

from rag_eval_lab.data.models import PageKey

Gold = dict[PageKey, int]


def _relevant(gold: Gold, min_score: int) -> set[PageKey]:
    return {p for p, s in gold.items() if s >= min_score}


def recall_at_k(ranked: Sequence[PageKey], gold: Gold, k: int, min_score: int = 1) -> float | None:
    """Share of relevant pages found in the top k."""
    relevant = _relevant(gold, min_score)
    if not relevant:
        return None
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def hit_at_k(ranked: Sequence[PageKey], gold: Gold, k: int, min_score: int = 1) -> float | None:
    """1.0 if any relevant page is in the top k, else 0.0."""
    relevant = _relevant(gold, min_score)
    if not relevant:
        return None
    return float(any(p in relevant for p in ranked[:k]))


def mrr(ranked: Sequence[PageKey], gold: Gold, min_score: int = 1) -> float | None:
    """1 / rank of the first relevant page (0 if none retrieved)."""
    relevant = _relevant(gold, min_score)
    if not relevant:
        return None
    for rank, p in enumerate(ranked, start=1):
        if p in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[PageKey], gold: Gold, k: int) -> float | None:
    """Graded nDCG@k with gain 2^score - 1, so full-answer pages count 3x relevant ones."""
    if not gold:
        return None

    def dcg(scores: Sequence[int]) -> float:
        return sum((2**s - 1) / math.log2(i + 2) for i, s in enumerate(scores))

    ideal = dcg(sorted(gold.values(), reverse=True)[:k])
    return dcg([gold.get(p, 0) for p in ranked[:k]]) / ideal if ideal else None


def score_question(ranked: Sequence[PageKey], gold: Gold) -> dict[str, float | None]:
    """Every metric reported in the study, for one question."""
    return {
        "recall@5": recall_at_k(ranked, gold, 5),
        "recall@10": recall_at_k(ranked, gold, 10),
        "hit@5": hit_at_k(ranked, gold, 5),
        "full_hit@5": hit_at_k(ranked, gold, 5, min_score=2),
        "full_recall@5": recall_at_k(ranked, gold, 5, min_score=2),
        "ndcg@10": ndcg_at_k(ranked, gold, 10),
        "mrr": mrr(ranked, gold),
    }
