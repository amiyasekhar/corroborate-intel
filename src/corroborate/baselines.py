"""Comparison methods for ranking nodes against a seed set.

Every function returns one score per node, shape (n,), where a higher score
means the node is ranked earlier for review. Each sees exactly the same graph,
weights and seeds that LBP sees, so a difference in ranking is a difference
in method, not in information.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, shortest_path


def _adjacency(n: int, edges, data=None) -> csr_matrix:
    """Symmetric sparse adjacency matrix. data defaults to 1 per edge."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if data is None:
        data = np.ones(len(edges))
    data = np.asarray(data, dtype=np.float64)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    vals = np.concatenate([data, data])
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def neighborhood_count(n: int, edges, seeds, hops: int = 2) -> np.ndarray:
    """Number of distinct seeds within `hops` hops of each node (unweighted).

    A node reachable from the same seed by three different routes still
    counts that seed once. A seed counts itself (distance 0). Nodes with no
    seed within range score 0.
    """
    seeds = np.asarray(list(seeds), dtype=np.int64)
    if len(seeds) == 0:
        return np.zeros(n)
    A = _adjacency(n, edges)
    # hop distance from every seed to every node, (len(seeds), n)
    dist = shortest_path(A, method="D", directed=False, unweighted=True, indices=seeds)
    return (dist <= hops).sum(axis=0).astype(np.float64)


def weighted_shortest_path(n: int, edges, weights, seeds) -> np.ndarray:
    """Score = -(cheapest path cost to any seed), edge cost = -log(w).

    A chain of strong edges is cheap, a chain of weak edges is expensive.
    Edges with w = 0 have infinite cost and are dropped. Nodes with no path
    to any seed get -inf. Seeds score 0, the maximum possible.
    """
    seeds = np.asarray(list(seeds), dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    keep = weights > 0.0
    with np.errstate(divide="ignore"):
        cost = -np.log(weights[keep])
    # cost 0 (w = 1) must survive as an explicit entry: add then handle
    # zeros by using a tiny positive value; scipy treats stored 0 as "no edge"
    cost = np.maximum(cost, 1e-300)
    G = _adjacency(n, edges[keep], cost)
    if len(seeds) == 0:
        return np.full(n, -np.inf)
    dist = dijkstra(G, directed=False, indices=seeds, min_only=True)
    return -dist


def degree(n: int, edges) -> np.ndarray:
    """Unweighted degree. A sanity baseline that ignores the seeds entirely."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return np.bincount(edges.ravel(), minlength=n).astype(np.float64)


def _seed_edge_weights(n: int, edges, weights, seeds):
    """Per node, the weights of its direct edges to seed nodes (as flat arrays)."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    is_seed = np.zeros(n, dtype=bool)
    is_seed[np.asarray(list(seeds), dtype=np.int64)] = True
    a, b = edges[:, 0], edges[:, 1]
    # edge contributes to the non-seed endpoint when the other endpoint is a seed
    nodes = np.concatenate([a[is_seed[b]], b[is_seed[a]]])
    ws = np.concatenate([weights[is_seed[b]], weights[is_seed[a]]])
    return nodes, ws


def max_direct_edge(n: int, edges, weights, seeds) -> np.ndarray:
    """Largest weight of any direct edge to a seed. 0 for nodes with none.

    The single-strongest-link signal: if this ties weighted shortest path,
    the shortest path never used more than one hop.
    """
    nodes, ws = _seed_edge_weights(n, edges, weights, seeds)
    out = np.zeros(n)
    np.maximum.at(out, nodes, ws)
    return out


def sum_direct_edges(n: int, edges, weights, seeds) -> np.ndarray:
    """Sum of weights of direct edges to seeds. 0 for nodes with none.

    The first-order term of linearised belief propagation: direct seed
    exposure, before any degree effect.
    """
    nodes, ws = _seed_edge_weights(n, edges, weights, seeds)
    return np.bincount(nodes, weights=ws, minlength=n)
