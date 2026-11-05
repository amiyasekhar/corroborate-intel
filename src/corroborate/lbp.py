"""Damped, log-space Loopy Belief Propagation (sum-product) on a PairwiseMRF.

Message equation (sum-product). The message from node i to neighbour j is a
function of x_j:

    m_{i->j}(x_j) = sum_{x_i} phi_i(x_i) * psi_ij(x_i, x_j)
                                 * prod_{k in N(i), k != j} m_{k->i}(x_i)

Belief equation. After messages settle, the belief at node i is

    b_i(x_i) = (1/Z_i) * phi_i(x_i) * prod_{k in N(i)} m_{k->i}(x_i)

Both are computed in log space with logsumexp. The product over k != j is
done with the "cavity" trick: compute the full incoming sum once per node,
then subtract the one message that must be left out:

    cav_{i->j}(x_i) = log phi_i(x_i) + S_i(x_i) - log m_{j->i}(x_i)
    S_i(x_i)        = sum_{k in N(i)} log m_{k->i}(x_i)

Damping mixes the new message with the previous one in probability space:

    m_new = (1 - d) * m_candidate + d * m_old

Known limits (state these, do not hide them):

1. On a graph with cycles there is no guarantee that the messages converge.
   The code reports a converged flag and the residual history; a run that
   did not converge is a result to report, not to silently accept.
2. Beliefs on a cyclic graph are approximations of the true marginals, not
   calibrated probabilities. They are used as ranking scores.
3. Evidence that travels around a loop re-enters the node that emitted it, so
   it is counted more than once. LBP therefore tends to be over-confident on
   cyclic graphs. On a tree the algorithm is exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from corroborate.model import PairwiseMRF


@dataclass
class LBPResult:
    beliefs: np.ndarray  # (n, 2), rows sum to 1
    converged: bool
    iterations: int
    residuals: list[float] = field(default_factory=list)  # max |delta m| per iteration

    @property
    def p1(self) -> np.ndarray:
        """Belief that each node is in state 1 (connected)."""
        return self.beliefs[:, 1]


def _directed_edges(mrf: PairwiseMRF):
    """Two directed copies per undirected edge.

    Directed edge 2e is edges[e][0] -> edges[e][1], directed edge 2e+1 is the
    reverse. The reverse of directed edge d is d ^ 1.
    """
    E = mrf.num_edges
    src = np.empty(2 * E, dtype=np.int64)
    dst = np.empty(2 * E, dtype=np.int64)
    src[0::2] = mrf.edges[:, 0]
    dst[0::2] = mrf.edges[:, 1]
    src[1::2] = mrf.edges[:, 1]
    dst[1::2] = mrf.edges[:, 0]
    # log psi oriented as [d, x_src, x_dst]
    log_psi_dir = np.empty((2 * E, 2, 2), dtype=np.float64)
    log_psi_dir[0::2] = mrf.log_psi
    log_psi_dir[1::2] = np.transpose(mrf.log_psi, (0, 2, 1))
    rev = np.arange(2 * E) ^ 1
    return src, dst, log_psi_dir, rev


def _incoming_sum(dst: np.ndarray, log_m: np.ndarray, n: int, method: str) -> np.ndarray:
    """S[i, x] = sum of log_m[d, x] over directed edges d with target i.

    'bincount' and 'add_at' compute the same sums; bincount is much faster
    on large graphs because np.add.at is not buffered.
    """
    if method == "bincount":
        return np.stack([np.bincount(dst, weights=log_m[:, x], minlength=n) for x in (0, 1)], axis=1)
    if method == "add_at":
        S = np.zeros((n, 2))
        np.add.at(S, dst, log_m)
        return S
    raise ValueError(f"unknown aggregation method {method!r}")


def run_lbp(
    mrf: PairwiseMRF,
    damping: float = 0.5,
    max_iter: int = 200,
    tol: float = 1e-6,
    aggregate: str = "bincount",
) -> LBPResult:
    """Run damped sum-product LBP with a synchronous (flooding) schedule.

    Parameters
    ----------
    mrf : the model.
    damping : d in [0, 1). 0 means no damping. Applied in probability space.
    max_iter : maximum number of synchronous sweeps over all directed edges.
    tol : stop when the largest change of any message entry (in probability
        space) over one sweep is below tol.
    aggregate : 'bincount' (default) or 'add_at'; how incoming messages are
        summed per node. Same result, different speed.

    Returns
    -------
    LBPResult with normalised beliefs (n, 2), a converged flag, the number of
    sweeps run, and the residual after each sweep.

    All messages start uniform (log 0.5), so the result is deterministic.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError("damping must lie in [0, 1)")
    n = mrf.n
    src, dst, log_psi_dir, rev = _directed_edges(mrf)
    D = len(src)

    log_m = np.full((D, 2), np.log(0.5))  # log m_d(x_dst), each row sums to 1
    residuals: list[float] = []
    converged = False
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        # S[i, x_i] = sum over directed edges d with dst == i of log_m[d, x_i]
        S = _incoming_sum(dst, log_m, n, aggregate)
        # cavity for each directed edge d = i -> j: all messages into i except j -> i
        cav = mrf.log_phi[src] + S[src] - log_m[rev]  # (D, 2) over x_src
        # new log message: logsumexp over x_src of cav + log psi[d, x_src, x_dst].
        # Binary states, so the logsumexp over x_src is one logaddexp per x_dst.
        cand = np.empty_like(cav)
        cand[:, 0] = np.logaddexp(cav[:, 0] + log_psi_dir[:, 0, 0], cav[:, 1] + log_psi_dir[:, 1, 0])
        cand[:, 1] = np.logaddexp(cav[:, 0] + log_psi_dir[:, 0, 1], cav[:, 1] + log_psi_dir[:, 1, 1])
        cand -= np.logaddexp(cand[:, 0], cand[:, 1])[:, None]  # normalise to sum 1

        old_p = np.exp(log_m)
        if damping > 0.0:
            new_p = (1.0 - damping) * np.exp(cand) + damping * old_p
            new_log_m = np.log(new_p)
        else:
            new_log_m = cand
            new_p = np.exp(cand)

        resid = float(np.max(np.abs(new_p - old_p))) if D else 0.0
        residuals.append(resid)
        log_m = new_log_m
        if resid < tol:
            converged = True
            break

    S = _incoming_sum(dst, log_m, n, aggregate)
    log_b = mrf.log_phi + S
    log_b -= logsumexp(log_b, axis=1, keepdims=True)
    beliefs = np.exp(log_b)
    return LBPResult(beliefs=beliefs, converged=converged, iterations=iterations, residuals=residuals)
