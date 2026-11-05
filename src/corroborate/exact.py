"""Exact marginals for small PairwiseMRFs, used to measure LBP error.

Two methods:

- brute_force_marginals: enumerate all 2^n joint states. Only feasible for
  n <= 20 (about a million states). It is the ground truth everything else is
  checked against.
- variable_elimination_marginals: sum out variables one at a time. Exact on
  any graph, cyclic or not. The cost is exponential in the induced width of
  the elimination order, so it is feasible when the graph is sparse enough
  for a greedy min-degree order to keep that width small.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from corroborate.model import PairwiseMRF


def _log_joint_all_states(mrf: PairwiseMRF) -> tuple[np.ndarray, np.ndarray]:
    """Return (states, log_joint) for all 2^n states. states is (2^n, n)."""
    n = mrf.n
    if n > 20:
        raise ValueError("brute force only supports n <= 20")
    idx = np.arange(2**n, dtype=np.int64)
    # bit i of the state index is x_i
    states = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int64)  # (2^n, n)
    log_joint = mrf.log_phi[np.arange(n), states].sum(axis=1)
    if mrf.num_edges:
        xi = states[:, mrf.edges[:, 0]]  # (2^n, E)
        xj = states[:, mrf.edges[:, 1]]
        e = np.arange(mrf.num_edges)
        log_joint = log_joint + mrf.log_psi[e, xi, xj].sum(axis=1)
    return states, log_joint


def brute_force_marginals(mrf: PairwiseMRF) -> np.ndarray:
    """Exact marginals P(x_i) by enumerating 2^n states in log space.

    Returns (n, 2), rows sum to 1. Raises for n > 20.
    """
    states, log_joint = _log_joint_all_states(mrf)
    log_Z = logsumexp(log_joint)
    out = np.empty((mrf.n, 2))
    for i in range(mrf.n):
        mask1 = states[:, i] == 1
        out[i, 1] = np.exp(logsumexp(log_joint[mask1]) - log_Z)
        out[i, 0] = np.exp(logsumexp(log_joint[~mask1]) - log_Z)
    return out


# A factor is (scope, table): scope is a tuple of node ids in axis order and
# table is a log-space ndarray of shape (2,) * len(scope).
Factor = tuple[tuple[int, ...], np.ndarray]


def _multiply(factors: list[Factor]) -> Factor:
    """Product of log factors by broadcasting onto the union scope."""
    scope: list[int] = []
    for s, _ in factors:
        for v in s:
            if v not in scope:
                scope.append(v)
    scope_t = tuple(scope)
    pos = {v: k for k, v in enumerate(scope_t)}
    total = np.zeros((2,) * len(scope_t))
    for s, t in factors:
        # move the factor's axes to their positions in the union scope
        order = [pos[v] for v in s]
        # pad with singleton axes to the full dimensionality, then move each
        # of the factor's own axes to its position in the union scope
        padded = t.reshape(t.shape + (1,) * (len(scope_t) - len(s)))
        expanded = np.moveaxis(padded, list(range(len(s))), order)
        total = total + expanded
    return scope_t, total


def _sum_out(factor: Factor, var: int) -> Factor:
    scope, table = factor
    axis = scope.index(var)
    new_scope = tuple(v for v in scope if v != var)
    return new_scope, logsumexp(table, axis=axis)


def min_degree_order(n: int, edges: np.ndarray, keep: int | None = None) -> tuple[list[int], int]:
    """Greedy min-degree elimination order on the interaction graph.

    At each step eliminate the remaining node with the fewest remaining
    neighbours, then connect all its neighbours to each other (the fill-in
    edges that the product factor creates). If keep is given, that node is
    excluded from the order (it is queried, not eliminated).

    Returns (order, induced_width). The induced width is the largest number
    of neighbours any node had at the moment it was eliminated; the largest
    factor created has induced_width + 1 variables.
    """
    # nbrs[u] always holds only nodes not yet eliminated
    nbrs: list[set[int]] = [set() for _ in range(n)]
    for i, j in edges:
        nbrs[int(i)].add(int(j))
        nbrs[int(j)].add(int(i))
    remaining = set(range(n))
    if keep is not None:
        remaining.discard(keep)
    order: list[int] = []
    width = 0
    while remaining:
        # ties broken by lowest node id for determinism
        v = min(remaining, key=lambda u: (len(nbrs[u]), u))
        nb = sorted(nbrs[v])
        width = max(width, len(nb))
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                nbrs[nb[a]].add(nb[b])
                nbrs[nb[b]].add(nb[a])
        for u in nb:
            nbrs[u].discard(v)
        nbrs[v] = set()
        remaining.discard(v)
        order.append(v)
    return order, width


def _initial_factors(mrf: PairwiseMRF) -> list[Factor]:
    factors: list[Factor] = [((i,), mrf.log_phi[i].copy()) for i in range(mrf.n)]
    for e, (i, j) in enumerate(mrf.edges):
        factors.append(((int(i), int(j)), mrf.log_psi[e].copy()))
    return factors


def _eliminate(factors: list[Factor], order: list[int]) -> list[Factor]:
    for v in order:
        involved = [f for f in factors if v in f[0]]
        rest = [f for f in factors if v not in f[0]]
        if not involved:
            continue
        prod = _multiply(involved)
        factors = rest + [_sum_out(prod, v)]
    return factors


def variable_elimination_marginals(mrf: PairwiseMRF) -> tuple[np.ndarray, int]:
    """Exact marginals by variable elimination with a greedy min-degree order.

    Valid on cyclic graphs: eliminating a variable creates a factor over its
    neighbours, which is exactly what makes cycles cost more (induced width)
    but never makes the answer wrong.

    For each query node i the order is recomputed with i kept to the end.
    Returns (marginals (n, 2), induced_width), where induced_width is the
    width of the min-degree order on the full graph (no node kept), reported
    so the cost of exact inference can be stated.
    """
    _, width = min_degree_order(mrf.n, mrf.edges)
    base = _initial_factors(mrf)
    out = np.empty((mrf.n, 2))
    for i in range(mrf.n):
        order, _ = min_degree_order(mrf.n, mrf.edges, keep=i)
        remaining = _eliminate(list(base), order)
        scope, table = _multiply(remaining)
        assert scope == (i,), f"unexpected scope {scope} for query {i}"
        out[i] = np.exp(table - logsumexp(table))
    return out, width
