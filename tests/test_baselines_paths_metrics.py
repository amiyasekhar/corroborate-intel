import numpy as np
import pytest

from corroborate.baselines import degree, neighborhood_count, weighted_shortest_path
from corroborate.metrics import average_precision, precision_at_k, rank_order, recall_at_k
from corroborate.paths import evidence_path


# ---- paths -----------------------------------------------------------------

def test_evidence_path_prefers_strong_route():
    # s=0, t=3. Route A: 0-1-3 with weights 0.9, 0.9. Route B: 0-2-3 with 0.3, 0.3.
    edges = np.array([(0, 1), (1, 3), (0, 2), (2, 3)])
    weights = np.array([0.9, 0.9, 0.3, 0.3])
    beliefs = np.full(4, 0.5)
    path, cost, expanded = evidence_path(4, edges, weights, beliefs, 0, 3)
    assert path == [0, 1, 3]
    assert cost == pytest.approx(-2 * np.log(0.9) - np.log(0.5))
    assert expanded >= 2


def test_evidence_path_prefers_believed_intermediate():
    # same weights on both routes; intermediate belief decides
    edges = np.array([(0, 1), (1, 3), (0, 2), (2, 3)])
    weights = np.array([0.5, 0.5, 0.5, 0.5])
    beliefs = np.array([0.9, 0.1, 0.8, 0.9])
    path, cost, _ = evidence_path(4, edges, weights, beliefs, 0, 3)
    assert path == [0, 2, 3]
    assert cost == pytest.approx(-2 * np.log(0.5) - np.log(0.8))


def test_evidence_path_direct_edge_can_lose_to_strong_detour():
    # direct 0-2 at w=0.05 costs -log(0.05)=3.0; detour 0-1-2 at w=0.9 with b_1=0.9 costs 0.316
    edges = np.array([(0, 2), (0, 1), (1, 2)])
    weights = np.array([0.05, 0.9, 0.9])
    beliefs = np.array([0.5, 0.9, 0.5])
    path, _, _ = evidence_path(3, edges, weights, beliefs, 0, 2)
    assert path == [0, 1, 2]


def test_evidence_path_unreachable():
    edges = np.array([(0, 1)])
    path, cost, _ = evidence_path(3, edges, [0.9], np.full(3, 0.5), 0, 2)
    assert path == [] and cost == np.inf


def test_evidence_path_zero_weight_edge_is_not_used():
    edges = np.array([(0, 1), (0, 2), (2, 1)])
    weights = np.array([0.0, 0.5, 0.5])
    path, _, _ = evidence_path(3, edges, weights, np.full(3, 0.5), 0, 1)
    assert path == [0, 2, 1]


# ---- metrics ---------------------------------------------------------------

def test_metrics_on_tiny_ranked_list():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = np.array([True, False, True, False])
    assert precision_at_k(scores, labels, 2) == pytest.approx(0.5)
    assert recall_at_k(scores, labels, 2) == pytest.approx(0.5)
    assert precision_at_k(scores, labels, 4) == pytest.approx(0.5)
    assert recall_at_k(scores, labels, 4) == pytest.approx(1.0)
    # AP = mean(1/1, 2/3)
    assert average_precision(scores, labels) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_metrics_perfect_and_worst_ranking():
    labels = np.array([True, True, False, False])
    assert average_precision(np.array([4, 3, 2, 1]), labels) == pytest.approx(1.0)
    # positives last: AP = mean(1/3, 2/4)
    assert average_precision(np.array([1, 2, 3, 4]), labels) == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_metrics_ties_do_not_depend_on_input_order():
    # all tied: the seeded shuffle, not input order, decides. Reversing the
    # input must give the same AP for the same seed only if the shuffle is
    # applied to positions, which it is; check the two orders differ from
    # the naive input-order answer at least once across seeds.
    scores = np.zeros(6)
    labels = np.array([True, True, True, False, False, False])
    naive_ap = 1.0  # input order would put all positives first
    aps = {average_precision(scores, labels, seed=s) for s in range(20)}
    assert any(ap < naive_ap for ap in aps)
    # and deterministic for a fixed seed
    assert average_precision(scores, labels, seed=3) == average_precision(scores, labels, seed=3)


def test_rank_order_descending():
    assert list(rank_order(np.array([0.1, 0.5, 0.3]))) == [1, 2, 0]


# ---- baselines -------------------------------------------------------------

def test_neighborhood_count_counts_distinct_seeds():
    # node 3 reaches seed 0 by two routes (0-1-3 and 0-2-3) and seed 4 directly
    edges = np.array([(0, 1), (1, 3), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6)])
    nc = neighborhood_count(7, edges, seeds=[0, 4], hops=2)
    assert nc[3] == 2  # seeds 0 and 4, not 3
    assert nc[1] == 2  # seed 0 at 1 hop, seed 4 at 2 hops
    assert nc[5] == 1  # only seed 4 within 2 hops
    assert nc[6] == 1  # seed 4 at 2 hops
    assert nc[0] == 1  # a seed counts itself; seed 4 is 3 hops away


def test_weighted_shortest_path_scores():
    edges = np.array([(0, 1), (1, 2), (0, 2)])
    weights = np.array([0.5, 0.5, 0.1])
    sp = weighted_shortest_path(3, edges, weights, seeds=[0])
    assert sp[0] == pytest.approx(0.0)
    assert sp[1] == pytest.approx(np.log(0.5))
    # via 1: 2*log(0.5) = -1.386 beats direct log(0.1) = -2.303
    assert sp[2] == pytest.approx(2 * np.log(0.5))


def test_weighted_shortest_path_unreachable_and_zero_weight():
    edges = np.array([(0, 1), (1, 2)])
    sp = weighted_shortest_path(4, edges, [0.0, 0.5], seeds=[0])
    assert sp[1] == -np.inf and sp[2] == -np.inf and sp[3] == -np.inf


def test_degree():
    assert list(degree(4, np.array([(0, 1), (0, 2), (0, 3)]))) == [3, 1, 1, 1]


def test_direct_edge_baselines():
    from corroborate.baselines import max_direct_edge, sum_direct_edges
    # seeds 0 and 1; node 2 linked to both (0.3, 0.5); node 3 linked to seed 0 (0.9); node 4 to node 3 only
    edges = np.array([(0, 2), (1, 2), (0, 3), (3, 4), (0, 1)])
    weights = np.array([0.3, 0.5, 0.9, 0.9, 0.9])
    mx = max_direct_edge(5, edges, weights, seeds=[0, 1])
    sm = sum_direct_edges(5, edges, weights, seeds=[0, 1])
    assert mx.tolist() == pytest.approx([0.9, 0.9, 0.5, 0.9, 0.0])
    assert sm.tolist() == pytest.approx([0.9, 0.9, 0.8, 0.9, 0.0])


def test_tie_rank_ranges_against_brute_force():
    from corroborate.metrics import tie_rank_ranges
    scores = np.array([0.9, 0.5, 0.5, 0.1, 0.5, 2.0, -np.inf, 0.9])
    cand = np.array([True, True, True, True, False, False, True, True])
    lo, hi = tie_rank_ranges(scores, cand)
    # candidates: 0.9, 0.5, 0.5, 0.1, -inf, 0.9 -> ranks 1-2, 3-4, 3-4, 5, 6, 1-2
    assert lo.tolist() == [1, 3, 3, 5, 0, 0, 6, 1]
    assert hi.tolist() == [2, 4, 4, 5, 0, 0, 6, 2]
    rng = np.random.default_rng(0)
    s = rng.integers(0, 6, size=200).astype(float)
    c = rng.random(200) < 0.7
    lo, hi = tie_rank_ranges(s, c)
    for i in np.flatnonzero(c):
        assert lo[i] == 1 + np.sum(s[c] > s[i])
        assert hi[i] == np.sum(s[c] >= s[i])
    assert not lo[~c].any() and not hi[~c].any()
    # every rank from 1 to n is covered exactly once by the tied blocks
    blocks = {(int(a), int(b)) for a, b in zip(lo[c], hi[c])}
    assert sum(b - a + 1 for a, b in blocks) == int(c.sum())


def test_tie_rank_ranges_rejects_nan():
    from corroborate.metrics import tie_rank_ranges
    with pytest.raises(ValueError):
        tie_rank_ranges(np.array([1.0, np.nan]), np.array([True, True]))
