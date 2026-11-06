import numpy as np
import pytest

from corroborate.testbeds.icij import (
    CollapsedEdges, IcijGraph, Labels, build_adjacency, collapse, entity_metrics, entity_ranking, hub_mask, make_split,
    remove_address_edges, remove_duplicate_links, weight_norm_reltype, weight_reltype, weight_uniform,
)


def toy_graph():
    # 6 nodes: 0..5. edges: 0-1 officer_of (dated), 1-2 intermediary_of, 2-3 registered_address, 0-4 same_name_as, 4-5 connected_to, 1-2 officer_of again (two records)
    rel_types = ["connected_to", "intermediary_of", "officer_of", "registered_address", "same_name_as"]
    links = ["", "director of"]
    sources = ["Panama Papers"]
    src = np.array([0, 1, 2, 0, 4, 1]); dst = np.array([1, 2, 3, 4, 5, 2])
    rt = np.array([2, 1, 3, 4, 0, 2], dtype=np.int8)
    return IcijGraph(node_ids=np.arange(100, 106), node_type=np.array([2, 1, 3, 4, 2, 1], dtype=np.int8), src=src, dst=dst, rel_type=rt,
                     rel_types=rel_types, link=np.array([1, 0, 0, 0, 0, 1], dtype=np.int16), links=links,
                     has_start_date=np.array([True, False, False, False, False, False]), source=np.zeros(6, dtype=np.int8), sources=sources)


def test_dedup_and_address_filters_and_degree():
    g = toy_graph()
    g2 = remove_duplicate_links(g)
    assert g2.n_edges == 5 and g2.meta["edge_filters"][0]["removed"] == 1
    g3 = remove_address_edges(g2)
    assert g3.n_edges == 4
    deg = g3.degree()
    assert deg.tolist() == [1, 2, 1, 0, 1, 1]   # 1-2 counted once despite two records
    hm, thr = hub_mask(g3, percentile=99.9)
    assert hm.sum() == 0 or hm.tolist() == [False, True, False, False, False, False]


def test_collapse_and_weights():
    g = remove_address_edges(remove_duplicate_links(toy_graph()))
    ce = collapse(g)
    assert ce.pairs.tolist() == [[0, 1], [1, 2], [4, 5]]
    assert ce.count.tolist() == [1, 2, 1]
    assert ce.has_reltype("officer_of").tolist() == [True, True, False]
    assert ce.has_reltype("intermediary_of").tolist() == [False, True, False]
    assert ce.has_start_date.tolist() == [True, False, False]
    w, c = weight_reltype(ce)
    assert w.tolist() == pytest.approx([0.9, 0.8, 0.5])   # officer_of + date; max(officer, intermediary); connected_to
    assert c["reltype_weight"]["officer_of"] == 0.8 and c["date_bonus"] == 0.1
    wu, _ = weight_uniform(ce)
    assert wu.tolist() == [1, 1, 1]
    wn, cn = weight_norm_reltype(ce, n=6)
    # degrees: 0->1, 1->2, 2->1, 4->1, 5->1
    assert wn.tolist() == pytest.approx([0.9 / np.sqrt(2), 0.8 / np.sqrt(2), 0.5])
    assert cn["scheme"] == "norm_reltype"
    adj = build_adjacency(g)
    assert adj.degree([1]).tolist() == [2] and adj.neighbors(1).tolist() == [0, 2]


def test_split_by_entity_no_overlap():
    lab = Labels(entity_ids=["e1", "e2", "e3", "e4"],
                 entity_nodes={"e1": np.array([100, 101]), "e2": np.array([102]), "e3": np.array([103, 104, 105]), "e4": np.array([106])},
                 node_entity={100: "e1", 101: "e1", 102: "e2", 103: "e3", 104: "e3", 105: "e3", 106: "e4"},
                 entity_name={}, entity_schema={}, meta={})
    sp = make_split(lab, 0.5, np.random.default_rng(0))
    assert len(sp.seed_entities) == 2 and len(sp.heldout_entities) == 2
    assert not np.intersect1d(sp.seed_nodes, sp.heldout_nodes).size
    assert set(sp.seed_entities) | set(sp.heldout_entities) == set(lab.entity_ids)
    # entities with no node in the graph are excluded
    sp2 = make_split(lab, 0.5, np.random.default_rng(0), in_graph=np.array([100, 101, 102, 103]))
    assert sp2.meta["entities_excluded_no_node_in_graph"] == 1
    assert "e4" not in sp2.seed_entities + sp2.heldout_entities


def test_entity_metrics():
    node_entity = {1: "a", 2: "a", 3: "b", 4: "c"}
    held = {"a", "b"}
    order = np.array([9, 1, 2, 3, 8, 4])   # 9 unlabelled, 1 and 2 are entity a (second skipped), 3 is b, 8 unlabelled, 4 is entity c (seed/other: counts as non-hit)
    hits = entity_ranking(order, node_entity, held)
    assert hits == [False, True, True, False, False]   # 9, a (node 2 skipped), b, 8, c (not held out)
    m = entity_metrics(hits, n_full=4, n_reachable=3, n_in_graph=2, ks=(2,))
    assert m["AP"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert m["P@2"] == pytest.approx(0.5) and m["R@2"] == pytest.approx(0.5) and m["R@2_full"] == pytest.approx(0.25) and m["R@2_reachable"] == pytest.approx(1 / 3)
