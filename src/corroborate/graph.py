"""Generic graph pieces shared by the testbeds: an undirected CSR with record
multiplicities and the capped breadth-first neighbourhood extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Adjacency:
    """Undirected CSR with one entry per distinct neighbour pair.

    Node ids are offset by `node_min` to index the arrays. `counts[k]` is the
    number of raw records (either direction) between the pair.
    """

    node_min: int
    indptr: np.ndarray
    indices: np.ndarray
    counts: np.ndarray
    etypes: tuple[int, ...] | None

    @property
    def n_ids(self) -> int:
        return len(self.indptr) - 1

    def degree(self, ids) -> np.ndarray:
        """Number of distinct neighbours."""
        i = np.asarray(ids) - self.node_min
        return self.indptr[i + 1] - self.indptr[i]

    def degree_all(self) -> np.ndarray:
        return np.diff(self.indptr)

    def neighbors(self, node: int) -> np.ndarray:
        i = node - self.node_min
        return self.indices[self.indptr[i] : self.indptr[i + 1]] + self.node_min

    def neighbors_of_many(self, ids, with_counts: bool = False):
        """Concatenated neighbour ids of all `ids` (with repeats across sources).

        With with_counts=True also returns the record multiplicity of each
        (source, neighbour) pair, aligned with the ids.
        """
        i = np.asarray(ids, dtype=np.int64) - self.node_min
        starts, ends = self.indptr[i], self.indptr[i + 1]
        lengths = ends - starts
        total = int(lengths.sum())
        if total == 0:
            empty = np.empty(0, dtype=np.int64)
            return (empty, empty) if with_counts else empty
        offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
        pos = np.arange(total) + offsets
        out = self.indices[pos].astype(np.int64) + self.node_min
        if with_counts:
            return out, self.counts[pos].astype(np.int64)
        return out



@dataclass
class Neighborhood:
    nodes: np.ndarray          # sorted node ids
    hop: np.ndarray            # hop distance per node (0 for seeds)
    seeds: np.ndarray
    hops: int
    max_nodes: int | None
    dropped: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.nodes))


def extract_neighborhood(
    adj: Adjacency,
    seed_ids,
    hops: int = 2,
    max_nodes: int | None = None,
    rng: np.random.Generator | None = None,
    no_expand: np.ndarray | None = None,
) -> Neighborhood:
    """Induced subgraph within `hops` of the seeds, capped at `max_nodes`.

    Breadth-first by hop. If adding a hop's new nodes would exceed
    max_nodes, the new nodes are ranked by (number of raw records linking
    them to the nodes already included, descending; number of distinct
    included neighbours, descending; global degree, ascending; random) and
    only the top ones are kept. Repeated contact with the neighbourhood
    counts for more than a single record, the same assumption the weight
    schemes make, and low-degree nodes win ties. What was dropped is
    recorded in `dropped`.

    no_expand : boolean mask over the offset id space. Nodes flagged here are
        added when reached (so their edges to included nodes stay in the
        working graph) but are never expanded: their other neighbours are
        not pulled in. Used for the category and country hubs (decision D2
        in docs/notes.md).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    seeds = np.unique(np.asarray(list(seed_ids), dtype=np.int64))
    included = np.zeros(adj.n_ids, dtype=bool)
    hop_of = np.full(adj.n_ids, -1, dtype=np.int16)
    included[seeds - adj.node_min] = True
    hop_of[seeds - adj.node_min] = 0
    frontier = seeds
    dropped = {"count": 0, "at_hop": None, "kept_at_capped_hop": None, "candidates_at_capped_hop": None}
    deg_all = adj.degree_all()
    for h in range(1, hops + 1):
        if no_expand is not None:
            frontier = frontier[~no_expand[frontier - adj.node_min]]
        if len(frontier) == 0:
            break
        nb, nb_cnt = adj.neighbors_of_many(frontier, with_counts=True)
        nb = nb - adj.node_min
        keep_m = ~included[nb]
        nb, nb_cnt = nb[keep_m], nb_cnt[keep_m]
        if len(nb) == 0:
            break
        new, inv, links_in = np.unique(nb, return_inverse=True, return_counts=True)
        records_in = np.bincount(inv, weights=nb_cnt, minlength=len(new))
        n_have = int(included.sum())
        if max_nodes is not None and n_have + len(new) > max_nodes:
            room = max(max_nodes - n_have, 0)
            order = np.lexsort((rng.random(len(new)), deg_all[new], -links_in, -records_in))
            keep = new[order[:room]]
            drop = new[order[room:]]
            dropped.update(
                count=int(len(drop)),
                at_hop=h,
                kept_at_capped_hop=int(len(keep)),
                candidates_at_capped_hop=int(len(new)),
                kept_degree_median=float(np.median(deg_all[keep])) if len(keep) else None,
                dropped_degree_median=float(np.median(deg_all[drop])) if len(drop) else None,
                kept_links_in_median=float(np.median(links_in[order[:room]])) if len(keep) else None,
                dropped_links_in_median=float(np.median(links_in[order[room:]])) if len(drop) else None,
                kept_records_in_median=float(np.median(records_in[order[:room]])) if len(keep) else None,
                dropped_records_in_median=float(np.median(records_in[order[room:]])) if len(drop) else None,
            )
            new = keep
        included[new] = True
        hop_of[new] = h
        frontier = new + adj.node_min
        if max_nodes is not None and included.sum() >= max_nodes:
            break
    idx = np.flatnonzero(included)
    return Neighborhood(
        nodes=idx + adj.node_min, hop=hop_of[idx], seeds=seeds, hops=hops, max_nodes=max_nodes, dropped=dropped
    )


