"""Evidence paths: the cheapest chain of links from a seed to a ranked node.

The ranking says how strongly a node is connected; the path says through
what. An analyst reviewing node t wants the links that carry the connection,
not a number.

Objective (stated so it can be defended). For a path s = v_0, v_1, ..., v_k = t,

    cost(path) = sum over edges (v_a, v_{a+1}) of -log(w)
               + sum over intermediate nodes v_1 .. v_{k-1} of -log(b_j)

where w is the edge weight and b_j is the belief that node j is connected.
Both terms are non-negative because w and b lie in (0, 1]. A cheap path uses
strong links and goes through nodes the model already believes in. The
endpoints s and t contribute no node cost: s is the seed and t is the node
under review, so their beliefs are not evidence for the path.

Edges with w = 0 and nodes with b = 0 have infinite cost and are never used.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable

import numpy as np


def evidence_path(
    n: int,
    edges,
    weights,
    beliefs,
    s: int,
    t: int,
    heuristic: Callable[[int], float] | None = None,
) -> tuple[list[int], float, int]:
    """Cheapest path from s to t under the objective above.

    Implemented as uniform-cost search with a binary heap: pop the frontier
    node with the smallest path cost so far, expand it, push its neighbours
    with their new costs, and stop when t is popped. Because every edge and
    node cost is non-negative, the first time t is popped its cost is
    optimal.

    heuristic : optional function node -> estimated remaining cost, added to
        the priority (f = g + h). With a heuristic that is admissible (never
        over-estimates) the search is A* and still returns the optimal path.
        The default is None, which makes h = 0 everywhere: that is plain
        uniform-cost search, not A*. No informative admissible heuristic is
        known for this objective in general, which is why none is supplied.

    Returns (path, cost, expanded): the node list from s to t inclusive, its
    cost, and the number of nodes popped from the heap. If t is unreachable,
    returns ([], inf, expanded).
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    beliefs = np.asarray(beliefs, dtype=np.float64).reshape(-1)
    if beliefs.shape != (n,):
        raise ValueError("beliefs must have shape (n,)")

    with np.errstate(divide="ignore"):
        edge_cost = -np.log(weights)  # inf where w = 0
        node_cost = -np.log(beliefs)  # inf where b = 0
    node_cost = node_cost.copy()
    node_cost[s] = 0.0
    node_cost[t] = 0.0

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (i, j), c in zip(edges, edge_cost):
        if np.isfinite(c):
            adj[i].append((j, c))
            adj[j].append((i, c))

    h = heuristic if heuristic is not None else (lambda _: 0.0)

    best = np.full(n, np.inf)
    best[s] = 0.0
    parent = np.full(n, -1, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    heap: list[tuple[float, float, int]] = [(h(s), 0.0, s)]
    expanded = 0

    while heap:
        _, g, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        expanded += 1
        if u == t:
            path = []
            v = t
            while v != -1:
                path.append(int(v))
                v = parent[v]
            return path[::-1], float(g), expanded
        for v, c in adj[u]:
            if done[v]:
                continue
            g2 = g + c + node_cost[v]
            if g2 < best[v]:
                best[v] = g2
                parent[v] = u
                heapq.heappush(heap, (g2 + h(v), g2, v))

    return [], float("inf"), expanded
