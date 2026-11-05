import numpy as np
import pytest

from corroborate.model import build_mrf
from corroborate.lbp import run_lbp
from corroborate.exact import brute_force_marginals, variable_elimination_marginals


def random_tree(n, rng):
    """Random labelled tree: attach each node to a random earlier node."""
    edges = [(int(rng.integers(0, i)), i) for i in range(1, n)]
    return np.array(edges)


def cycle_with_chords(n, n_chords, rng):
    """A cycle on n nodes plus random chords. Always has cycles."""
    edges = {(i, (i + 1) % n) for i in range(n)}
    edges = {tuple(sorted(e)) for e in edges}
    while len(edges) < n + n_chords:
        i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
        edges.add((i, j))
    return np.array(sorted(edges))


def test_lbp_equals_brute_force_on_tree():
    rng = np.random.default_rng(0)
    n = 12
    edges = random_tree(n, rng)
    weights = rng.uniform(0.1, 1.0, size=len(edges))
    prior = rng.uniform(0.05, 0.3, size=n)
    mrf = build_mrf(n, edges, weights, prior, seeds_pos=[0, 5], seeds_neg=[3], h_max=0.4)
    res = run_lbp(mrf, damping=0.0, max_iter=100, tol=1e-12)
    exact = brute_force_marginals(mrf)
    assert res.converged
    assert np.max(np.abs(res.beliefs - exact)) < 1e-8


def test_variable_elimination_equals_brute_force_on_cyclic_graph():
    rng = np.random.default_rng(1)
    n = 10
    edges = cycle_with_chords(n, n_chords=6, rng=rng)
    weights = rng.uniform(0.0, 1.0, size=len(edges))
    prior = rng.uniform(0.05, 0.5, size=n)
    mrf = build_mrf(n, edges, weights, prior, seeds_pos=[2], h_max=0.45)
    ve, width = variable_elimination_marginals(mrf)
    bf = brute_force_marginals(mrf)
    assert width >= 2
    assert np.max(np.abs(ve - bf)) < 1e-10


def test_zero_weight_edges_leave_neighbours_at_prior():
    n = 3
    edges = np.array([[0, 1], [1, 2]])
    prior = np.array([0.1, 0.2, 0.3])
    mrf = build_mrf(n, edges, weights=[0.0, 0.0], prior=prior, seeds_pos=[0], h_max=0.4)
    res = run_lbp(mrf, damping=0.0, max_iter=50, tol=1e-12)
    assert np.allclose(res.p1[1:], prior[1:], atol=1e-12)
    assert np.allclose(brute_force_marginals(mrf)[1:, 1], prior[1:], atol=1e-12)


def test_higher_edge_weight_raises_neighbour_belief():
    n = 2
    edges = np.array([[0, 1]])
    beliefs = []
    for w in (0.0, 0.3, 0.6, 1.0):
        mrf = build_mrf(n, edges, weights=[w], prior=0.1, seeds_pos=[0], h_max=0.4)
        beliefs.append(run_lbp(mrf, damping=0.0).p1[1])
    assert beliefs[0] == pytest.approx(0.1)
    assert all(b2 > b1 for b1, b2 in zip(beliefs, beliefs[1:]))


def test_damped_lbp_approximates_exact_on_cyclic_graph():
    rng = np.random.default_rng(2)
    n = 12
    edges = cycle_with_chords(n, n_chords=8, rng=rng)
    weights = rng.uniform(0.2, 1.0, size=len(edges))
    prior = rng.uniform(0.05, 0.3, size=n)
    mrf = build_mrf(n, edges, weights, prior, seeds_pos=[0, 7], seeds_neg=[4], h_max=0.2)
    res = run_lbp(mrf, damping=0.5, max_iter=500, tol=1e-8)
    exact = brute_force_marginals(mrf)
    assert res.converged
    err = np.max(np.abs(res.beliefs - exact))
    assert err < 0.05
    # it is an approximation: on a loopy graph it should not be exact
    assert err > 1e-8


def test_same_inputs_give_identical_output():
    rng = np.random.default_rng(3)
    n = 15
    edges = cycle_with_chords(n, n_chords=10, rng=rng)
    weights = rng.uniform(0.0, 1.0, size=len(edges))
    prior = rng.uniform(0.05, 0.3, size=n)
    a = run_lbp(build_mrf(n, edges, weights, prior, seeds_pos=[1], h_max=0.3), damping=0.3)
    b = run_lbp(build_mrf(n, edges, weights, prior, seeds_pos=[1], h_max=0.3), damping=0.3)
    assert np.array_equal(a.beliefs, b.beliefs)
    assert a.iterations == b.iterations
    assert a.residuals == b.residuals


def test_bincount_and_add_at_aggregation_agree():
    rng = np.random.default_rng(4)
    n = 15
    edges = cycle_with_chords(n, n_chords=10, rng=rng)
    weights = rng.uniform(0.0, 1.0, size=len(edges))
    prior = rng.uniform(0.05, 0.3, size=n)
    mrf = build_mrf(n, edges, weights, prior, seeds_pos=[1], h_max=0.3)
    a = run_lbp(mrf, damping=0.3, aggregate="bincount")
    b = run_lbp(mrf, damping=0.3, aggregate="add_at")
    assert np.max(np.abs(a.beliefs - b.beliefs)) < 1e-12
    assert a.iterations == b.iterations
