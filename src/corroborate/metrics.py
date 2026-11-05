"""Ranking metrics against held-out positive labels.

All functions take `scores` (n,) with higher = ranked earlier and `labels`
(n,) boolean with True = held-out positive. The caller is responsible for
passing only the candidate nodes (seeds removed): a seed scored by its own
clamp would count as a trivial hit.

Ties. Baselines such as the 2-hop count produce many equal scores. Sorting
those by input order would reward whichever order the loader happened to
use. Ties are therefore broken by a random permutation drawn from
`np.random.default_rng(seed)`, so the result is reproducible and does not
depend on input order.
"""

from __future__ import annotations

import numpy as np


def rank_order(scores, seed: int = 0) -> np.ndarray:
    """Indices sorted by descending score, ties broken by a seeded shuffle."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(scores))
    # stable sort on the permuted array, then map back
    order_in_perm = np.argsort(-scores[perm], kind="stable")
    return perm[order_in_perm]


def _check(scores, labels):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same length")
    return scores, labels


def precision_at_k(scores, labels, k: int, seed: int = 0) -> float:
    """Fraction of the top k that are positive."""
    scores, labels = _check(scores, labels)
    k = min(k, len(scores))
    if k <= 0:
        return float("nan")
    top = rank_order(scores, seed)[:k]
    return float(labels[top].sum() / k)


def recall_at_k(scores, labels, k: int, seed: int = 0) -> float:
    """Fraction of all positives found in the top k. nan if no positives."""
    scores, labels = _check(scores, labels)
    npos = int(labels.sum())
    if npos == 0:
        return float("nan")
    k = min(k, len(scores))
    top = rank_order(scores, seed)[:k]
    return float(labels[top].sum() / npos)


def average_precision(scores, labels, seed: int = 0) -> float:
    """Mean over positives of precision at the rank where that positive sits.

    AP = (1 / #pos) * sum over ranks r with a positive at r of (#pos in top r) / r.
    1.0 when every positive is ahead of every negative. nan if no positives.
    """
    scores, labels = _check(scores, labels)
    npos = int(labels.sum())
    if npos == 0:
        return float("nan")
    order = rank_order(scores, seed)
    hits = labels[order]
    ranks = np.arange(1, len(order) + 1)
    cum_hits = np.cumsum(hits)
    return float((cum_hits[hits] / ranks[hits]).sum() / npos)
