"""Pairwise binary Markov Random Field used for entity ranking.

Each node i has a binary variable x_i in {0, 1}: 1 means "connected to the
known set", 0 means not. The joint distribution is

    P(x) = (1/Z) * prod_i phi_i(x_i) * prod_(i,j) in E psi_ij(x_i, x_j)

Node potentials phi_i come from a prior probability p_i (supplied data or a
modelling choice, see build_mrf). Edge potentials psi_ij are homophily
matrices: they favour the two endpoints taking the same value, with a strength
that scales with the per-edge weight w_ij in [0, 1].

Everything is stored in log space because products of many potentials
underflow in double precision on graphs of realistic size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PairwiseMRF:
    """A pairwise binary MRF.

    Attributes
    ----------
    n : int
        Number of nodes, indexed 0..n-1.
    edges : np.ndarray, shape (E, 2), int
        Each undirected edge listed exactly once as (i, j). No self loops, no
        duplicates. Orientation (i, j) vs (j, i) is irrelevant because the
        potentials are symmetric.
    log_phi : np.ndarray, shape (n, 2)
        log phi_i(x_i) for x_i in {0, 1}.
    log_psi : np.ndarray, shape (E, 2, 2)
        log psi_e(x_i, x_j) indexed [e, x_i, x_j], where (i, j) = edges[e].
    """

    n: int
    edges: np.ndarray
    log_phi: np.ndarray
    log_psi: np.ndarray

    def __post_init__(self) -> None:
        self.edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        self.log_phi = np.asarray(self.log_phi, dtype=np.float64)
        self.log_psi = np.asarray(self.log_psi, dtype=np.float64)
        if self.log_phi.shape != (self.n, 2):
            raise ValueError(f"log_phi must have shape ({self.n}, 2)")
        if self.log_psi.shape != (len(self.edges), 2, 2):
            raise ValueError(f"log_psi must have shape ({len(self.edges)}, 2, 2)")
        if len(self.edges) and (self.edges.min() < 0 or self.edges.max() >= self.n):
            raise ValueError("edge endpoints must lie in 0..n-1")
        if len(self.edges) and np.any(self.edges[:, 0] == self.edges[:, 1]):
            raise ValueError("self loops are not allowed")

    @property
    def num_edges(self) -> int:
        return int(len(self.edges))


# Clamp values for known labels. 0.999 rather than 1.0 keeps every state
# reachable so log potentials stay finite; the seed still dominates.
SEED_POS_PROB = 0.999
SEED_NEG_PROB = 0.001


def node_potentials(prior: np.ndarray, seeds_pos=(), seeds_neg=()) -> np.ndarray:
    """Return log phi, shape (n, 2), from a prior probability per node.

    phi_i = [1 - p_i, p_i]. Known positive seeds are clamped to p = 0.999 and
    known negatives to p = 0.001. Those clamp values are modelling choices,
    not supplied data.
    """
    p = np.array(prior, dtype=np.float64).copy()
    if p.ndim != 1:
        raise ValueError("prior must be a 1-d array of probabilities")
    if np.any(p <= 0.0) or np.any(p >= 1.0):
        raise ValueError("prior probabilities must lie strictly inside (0, 1)")
    seeds_pos = np.asarray(list(seeds_pos), dtype=np.int64)
    seeds_neg = np.asarray(list(seeds_neg), dtype=np.int64)
    if np.intersect1d(seeds_pos, seeds_neg).size:
        raise ValueError("a node cannot be both a positive and a negative seed")
    p[seeds_pos] = SEED_POS_PROB
    p[seeds_neg] = SEED_NEG_PROB
    phi = np.stack([1.0 - p, p], axis=1)
    return np.log(phi)


def edge_potentials(weights: np.ndarray, h_max: float) -> np.ndarray:
    """Return log psi, shape (E, 2, 2), from per-edge weights in [0, 1].

    psi_ij = [[0.5 + h, 0.5 - h],
              [0.5 - h, 0.5 + h]]      with h = h_max * w_ij.

    This is a homophily potential: agreeing states (0,0) and (1,1) get
    0.5 + h, disagreeing states get 0.5 - h. The ratio (0.5+h)/(0.5-h) is the
    odds multiplier a confident neighbour contributes.

    w = 0 gives h = 0 and psi = [[0.5, 0.5], [0.5, 0.5]], a uniform potential.
    A uniform potential is a constant factor and carries no information: it
    leaves the two endpoints independent of each other. So an edge with
    weight 0 is equivalent to no edge at all.

    h_max must satisfy 0 <= h_max < 0.5 so that 0.5 - h > 0 and the log is
    finite. The weights are supplied by a loader; how they are derived from
    the raw data is documented per testbed, since none of the datasets ships
    a reliability field.
    """
    if not (0.0 <= h_max < 0.5):
        raise ValueError("h_max must satisfy 0 <= h_max < 0.5")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if np.any(w < 0.0) or np.any(w > 1.0):
        raise ValueError("edge weights must lie in [0, 1]")
    h = h_max * w
    agree = 0.5 + h
    disagree = 0.5 - h
    psi = np.empty((len(w), 2, 2), dtype=np.float64)
    psi[:, 0, 0] = agree
    psi[:, 1, 1] = agree
    psi[:, 0, 1] = disagree
    psi[:, 1, 0] = disagree
    return np.log(psi)


def build_mrf(
    n: int,
    edges,
    weights,
    prior,
    seeds_pos=(),
    seeds_neg=(),
    h_max: float = 0.4,
) -> PairwiseMRF:
    """Assemble a PairwiseMRF.

    Parameters
    ----------
    n : number of nodes.
    edges : (E, 2) int array-like, each undirected edge once.
    weights : (E,) array-like in [0, 1]; one per edge, same order as edges.
    prior : (n,) array-like of prior probabilities in (0, 1), or a scalar
        applied to every node.
    seeds_pos, seeds_neg : node indices with known labels (clamped).
    h_max : coupling strength ceiling, 0 <= h_max < 0.5.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(weights) != len(edges):
        raise ValueError("weights must have one entry per edge")
    if np.isscalar(prior):
        prior = np.full(n, float(prior))
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (n,):
        raise ValueError("prior must have shape (n,)")
    log_phi = node_potentials(prior, seeds_pos, seeds_neg)
    log_psi = edge_potentials(weights, h_max)
    return PairwiseMRF(n=n, edges=edges, log_phi=log_phi, log_psi=log_psi)
