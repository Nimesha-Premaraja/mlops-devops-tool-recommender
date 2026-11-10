"""Offline evaluation metrics for the recommender."""

from __future__ import annotations

from .model import Recommender


def evaluate(model: Recommender, eval_set: list[dict], k: int = 3) -> dict:
    """Hit@1, Hit@k and Mean Reciprocal Rank over the labeled tasks."""
    hits_at_1 = hits_at_k = 0
    reciprocal_ranks = []
    failures = []

    for row in eval_set:
        expected = set(row["expected"])
        preds = [r.name for r in model.recommend(row["task"], k=k)]
        rank = next((i + 1 for i, p in enumerate(preds) if p in expected), None)

        if rank == 1:
            hits_at_1 += 1
        if rank is not None:
            hits_at_k += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
            failures.append({"task": row["task"], "expected": sorted(expected), "got": preds})

    n = len(eval_set)
    return {
        "n_tasks": n,
        "k": k,
        "hit@1": round(hits_at_1 / n, 3),
        f"hit@{k}": round(hits_at_k / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "failures": failures,
    }
