"""VAST 2020 Mini-Challenge 1 testbed (primary). Synthetic data.

Supplied data
-------------
- CGCS-GraphData.csv, converted to column files by scripts/convert_vast2020.py
  (see corroborate.testbeds.mc1zip for the archive format). About 124M
  directed interaction records with an edge type, a time and a weight.
- Edge types (from the challenge description): 0 phone, 1 email, 2 sell,
  3 buy, 4 author-of, 5 financial, 6 travel-to.
- Node types, as numbered in the reviewer guide's label tables and matched
  against the public JSON mirror: 1 person, 2 product, 3 document,
  4 financial category (the 29 spending categories), 5 country (the 6
  travel destinations). Types 4 and 5 are shared background: every person
  has financial records to the category nodes.
- Labels: node IDs of the planted groups from the official reviewer guide,
  two lists (Seed1 match, Q3 hidden match) sharing 51 nodes, treated here as
  one label family. No reliability or confidence field exists anywhere in
  the data.

Our assumptions (not supplied data)
-----------------------------------
- Edge weights. The weight schemes below turn interaction features into a
  trust value w in [0, 1]. Every constant in them is a modelling choice and
  is returned alongside the weights so it lands in the result JSON.
- Unlabelled nodes are scored as negatives for ranking metrics. The
  reviewer guide lists the planted groups; it does not claim every other
  node is uninvolved.
- Seeds are drawn from person-type positives only, because the category
  and country nodes are shared by the whole population and would seed the
  entire graph.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

INTERIM_DIR = Path("data/interim/vast2020")
LABELS_PATH = Path("data/processed/ground_truth_from_reviewer_guide.json")
TEMPLATE_DIR = Path("data/vast2020_template_mirror")

ETYPE_NAMES = {0: "phone", 1: "email", 2: "sell", 3: "buy", 4: "author_of", 5: "financial", 6: "travel_to"}
N_ETYPES = 7
NODE_TYPE_NAMES = {1: "person", 2: "product", 3: "document", 4: "financial_category", 5: "country"}
PERSON = 1


# ---------------------------------------------------------------------------
# Edge table
# ---------------------------------------------------------------------------

@dataclass
class EdgeTable:
    src: np.ndarray
    etype: np.ndarray
    dst: np.ndarray
    time: np.ndarray
    weight: np.ndarray
    src_loc: np.ndarray
    dst_loc: np.ndarray
    meta: dict
    interim_dir: Path

    def __len__(self) -> int:
        return int(len(self.src))

    def node_range(self) -> tuple[int, int]:
        """(min id, max id) over both endpoints. Cached next to the columns."""
        cache = self.interim_dir / "node_range.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            return int(d["min"]), int(d["max"])
        lo, hi = np.iinfo(np.int64).max, np.iinfo(np.int64).min
        for a in _chunks(self.src):
            lo, hi = min(lo, int(a.min())), max(hi, int(a.max()))
        for a in _chunks(self.dst):
            lo, hi = min(lo, int(a.min())), max(hi, int(a.max()))
        cache.write_text(json.dumps({"min": lo, "max": hi}))
        return lo, hi


def _chunks(a: np.ndarray, size: int = 20_000_000):
    for s in range(0, len(a), size):
        yield a[s : s + size]


def load_edges(interim_dir: str | Path = INTERIM_DIR) -> EdgeTable:
    """Memory-map the converted columns. Nothing is read until touched."""
    d = Path(interim_dir)
    meta = json.loads((d / "meta.json").read_text())
    dt = {c: np.dtype(s) for c, s in meta["dtypes"].items()}
    col = lambda c: np.memmap(d / f"{c}.bin", dtype=dt[c], mode="r")
    return EdgeTable(
        src=col("Source"), etype=col("eType"), dst=col("Target"), time=col("Time"),
        weight=col("Weight"), src_loc=col("SourceLocation"), dst_loc=col("TargetLocation"),
        meta=meta, interim_dir=d,
    )


# ---------------------------------------------------------------------------
# Undirected adjacency (CSR) over the full graph
# ---------------------------------------------------------------------------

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


def build_adjacency(edges: EdgeTable, etypes=None, cache: bool = True) -> Adjacency:
    """Build (or load from cache) the undirected CSR.

    etypes : edge types to include, or None for all. The cache file name
        records the choice so variants do not collide.
    """
    etypes_t = None if etypes is None else tuple(sorted(int(e) for e in etypes))
    tag = "all" if etypes_t is None else "e" + "".join(str(e) for e in etypes_t)
    cdir = edges.interim_dir / f"csr_{tag}"
    node_min, node_max = edges.node_range()
    n_ids = node_max - node_min + 1
    if cache and (cdir / "indices.npy").exists():
        return Adjacency(
            node_min=node_min,
            indptr=np.load(cdir / "indptr.npy"),
            indices=np.load(cdir / "indices.npy"),
            counts=np.load(cdir / "counts.npy"),
            etypes=etypes_t,
        )
    # unique undirected pair keys, both directions, with multiplicities
    keys = []
    for s in range(0, len(edges), 20_000_000):
        a = edges.src[s : s + 20_000_000].astype(np.int64) - node_min
        b = edges.dst[s : s + 20_000_000].astype(np.int64) - node_min
        if etypes_t is not None:
            m = np.isin(edges.etype[s : s + 20_000_000], etypes_t)
            a, b = a[m], b[m]
        keys.append(np.concatenate([a * n_ids + b, b * n_ids + a]))
    key = np.concatenate(keys)
    del keys
    ukey, cnt = np.unique(key, return_counts=True)
    del key
    rows = ukey // n_ids
    cols = (ukey % n_ids).astype(np.int32)
    del ukey
    indptr = np.zeros(n_ids + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_ids), out=indptr[1:])
    adj = Adjacency(node_min=node_min, indptr=indptr, indices=cols, counts=cnt.astype(np.int32), etypes=etypes_t)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "indptr.npy", indptr)
        np.save(cdir / "indices.npy", cols)
        np.save(cdir / "counts.npy", adj.counts)
    return adj


# ---------------------------------------------------------------------------
# Node types inferred from edge types
# ---------------------------------------------------------------------------

def infer_node_types(edges: EdgeTable, node_min: int, n_ids: int) -> tuple[np.ndarray, dict]:
    """Type per node id (offset array), 0 = unknown, else NODE_TYPE_NAMES key.

    Rule (our reading of the edge semantics, checked against the data):
    endpoints of phone/email and sources of author-of and travel-to are
    persons; targets of author-of are documents and of travel-to are
    countries. Sell/buy and financial records run in both directions
    between a person and a product or category, so for those the endpoint
    without a person vote gets the product/category vote. Nodes that still
    receive two different types are counted in the returned report.
    """
    votes = np.zeros((n_ids, 6), dtype=np.int64)  # columns 0..5, type ids
    for s in range(0, len(edges), 20_000_000):
        a = edges.src[s : s + 20_000_000].astype(np.int64) - node_min
        b = edges.dst[s : s + 20_000_000].astype(np.int64) - node_min
        e = edges.etype[s : s + 20_000_000]
        for et, (ts, tt) in {0: (1, 1), 1: (1, 1), 4: (1, 3), 6: (1, 5)}.items():
            m = e == et
            if m.any():
                votes[:, ts] += np.bincount(a[m], minlength=n_ids)
                votes[:, tt] += np.bincount(b[m], minlength=n_ids)
    # sell/buy -> product, financial -> category: whichever endpoint is not a person
    for s in range(0, len(edges), 20_000_000):
        a = edges.src[s : s + 20_000_000].astype(np.int64) - node_min
        b = edges.dst[s : s + 20_000_000].astype(np.int64) - node_min
        e = edges.etype[s : s + 20_000_000]
        for ets, other_type in (((2, 3), 2), ((5,), 4)):
            m = np.isin(e, ets)
            if not m.any():
                continue
            aa, bb = a[m], b[m]
            pa, pb = votes[aa, 1] > 0, votes[bb, 1] > 0
            votes[:, other_type] += np.bincount(bb[pa & ~pb], minlength=n_ids)
            votes[:, other_type] += np.bincount(aa[pb & ~pa], minlength=n_ids)
    types = votes[:, 1:].argmax(axis=1) + 1
    types[votes[:, 1:].sum(axis=1) == 0] = 0
    conflicts = int(((votes[:, 1:] > 0).sum(axis=1) > 1).sum())
    report = {
        "counts_by_type": {NODE_TYPE_NAMES[t]: int((types == t).sum()) for t in NODE_TYPE_NAMES},
        "untyped": int((types == 0).sum()),
        "nodes_with_conflicting_type_votes": conflicts,
    }
    return types.astype(np.int8), report


# ---------------------------------------------------------------------------
# Neighbourhood extraction
# ---------------------------------------------------------------------------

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


def subgraph_records(edges: EdgeTable, nodes, node_min: int, n_ids: int) -> dict[str, np.ndarray]:
    """All raw records with both endpoints in `nodes`, as plain arrays."""
    member = np.zeros(n_ids, dtype=bool)
    member[np.asarray(nodes, dtype=np.int64) - node_min] = True
    out = {k: [] for k in ("src", "etype", "dst", "time", "weight")}
    for s in range(0, len(edges), 20_000_000):
        a = edges.src[s : s + 20_000_000]
        b = edges.dst[s : s + 20_000_000]
        m = member[a.astype(np.int64) - node_min] & member[b.astype(np.int64) - node_min]
        if m.any():
            out["src"].append(np.asarray(a[m]))
            out["dst"].append(np.asarray(b[m]))
            out["etype"].append(np.asarray(edges.etype[s : s + 20_000_000][m]))
            out["time"].append(np.asarray(edges.time[s : s + 20_000_000][m]))
            out["weight"].append(np.asarray(edges.weight[s : s + 20_000_000][m]))
    return {k: (np.concatenate(v) if v else np.empty(0)) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Collapse raw records to undirected weighted edges
# ---------------------------------------------------------------------------

@dataclass
class CollapsedEdges:
    pairs: np.ndarray            # (E, 2) node ids, lo < hi
    count: np.ndarray            # (E,) raw records per pair
    count_by_etype: np.ndarray   # (E, 7)
    n_channels: np.ndarray       # (E,) distinct edge types
    t_min: np.ndarray
    t_max: np.ndarray
    weight_sum: np.ndarray
    self_loops_dropped: int = 0  # raw records with Source == Target, discarded

    @property
    def span(self) -> np.ndarray:
        return self.t_max - self.t_min

    def __len__(self) -> int:
        return int(len(self.pairs))

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame({"lo": self.pairs[:, 0], "hi": self.pairs[:, 1], "count": self.count,
                           "n_channels": self.n_channels, "t_min": self.t_min, "t_max": self.t_max,
                           "span": self.span, "weight_sum": self.weight_sum})
        for e, name in ETYPE_NAMES.items():
            df[f"n_{name}"] = self.count_by_etype[:, e]
        return df


def collapse(src, dst, etype, time, weight) -> CollapsedEdges:
    """Aggregate directed raw records into one undirected edge per node pair.

    Features per pair: raw record count, count per edge type, number of
    distinct edge types, first and last time, sum of the supplied Weight
    column. Direction is discarded: a call from i to j and one from j to i
    are the same pair.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    keep = src != dst  # the raw data has records with Source == Target; a pairwise MRF has no self loops
    n_self = int((~keep).sum())
    src, dst = src[keep], dst[keep]
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    df = pd.DataFrame({"lo": lo, "hi": hi, "etype": np.asarray(etype, dtype=np.int64)[keep],
                       "time": np.asarray(time, dtype=np.int64)[keep], "weight": np.asarray(weight, dtype=np.float64)[keep]})
    g = df.groupby(["lo", "hi"], sort=True)
    agg = g.agg(count=("etype", "size"), t_min=("time", "min"), t_max=("time", "max"), weight_sum=("weight", "sum"))
    chan = (df.groupby(["lo", "hi", "etype"]).size().unstack(fill_value=0)
              .reindex(columns=range(N_ETYPES), fill_value=0).reindex(agg.index, fill_value=0))
    by_etype = chan.to_numpy().astype(np.int64)
    pairs = np.asarray(agg.index.to_list(), dtype=np.int64).reshape(-1, 2)
    return CollapsedEdges(
        pairs=pairs,
        count=agg["count"].to_numpy().astype(np.int64),
        count_by_etype=by_etype,
        n_channels=(by_etype > 0).sum(axis=1),
        t_min=agg["t_min"].to_numpy(),
        t_max=agg["t_max"].to_numpy(),
        weight_sum=agg["weight_sum"].to_numpy(),
        self_loops_dropped=n_self,
    )


# ---------------------------------------------------------------------------
# Weight schemes. All constants are OUR assumptions; the data has no
# reliability field. Each returns (w in [0,1] per collapsed edge, constants).
# ---------------------------------------------------------------------------

CHANNEL_PRIOR = {0: 0.5, 1: 0.5, 2: 0.7, 3: 0.7, 4: 0.9, 5: 0.8, 6: 0.8}
REPEAT_K = 3.0
MULTI_CHANNEL_BONUS = 0.3


def weight_uniform(ce: CollapsedEdges) -> tuple[np.ndarray, dict]:
    """1.0 for every edge. Ablation: structure only, no trust information."""
    return np.ones(len(ce)), {"scheme": "uniform"}


def weight_channel(ce: CollapsedEdges, prior: dict | None = None, k: float = REPEAT_K) -> tuple[np.ndarray, dict]:
    """Per-channel prior times a saturating function of the repeat count.

        s_c = prior[c] * (1 - exp(-count_c / k))      for each channel c
        w   = max over channels c of s_c

    Assumptions: financial, travel and author-of links are rarer and more
    deliberate than calls and emails, so they get a higher prior; repeated
    contact raises trust with diminishing returns, saturating after a few
    repeats (k = 3 means 3 repeats reach 63% of the prior).
    """
    prior = CHANNEL_PRIOR if prior is None else prior
    p = np.array([prior[e] for e in range(N_ETYPES)])
    s = p[None, :] * (1.0 - np.exp(-ce.count_by_etype / k))
    w = s.max(axis=1)
    return w, {"scheme": "channel", "channel_prior": {ETYPE_NAMES[e]: prior[e] for e in range(N_ETYPES)}, "repeat_k": k}


def weight_channel_multi(ce: CollapsedEdges, prior: dict | None = None, k: float = REPEAT_K,
                         bonus: float = MULTI_CHANNEL_BONUS) -> tuple[np.ndarray, dict]:
    """Channel scheme plus a bonus when 2+ distinct channels link the pair.

        w = 1 - (1 - w_channel) * (1 - bonus * [n_channels >= 2])

    Assumption: a pair that both calls and travels together is better
    corroborated than one with the same number of records on one channel.
    The bonus closes a fixed fraction of the remaining gap to 1.
    """
    w0, c = weight_channel(ce, prior, k)
    multi = (ce.n_channels >= 2).astype(np.float64)
    w = 1.0 - (1.0 - w0) * (1.0 - bonus * multi)
    c.update(scheme="channel_multi", multi_channel_bonus=bonus)
    return w, c


WEIGHT_SCHEMES = {"uniform": weight_uniform, "channel": weight_channel, "channel_multi": weight_channel_multi}


# ---------------------------------------------------------------------------
# Labels and splits
# ---------------------------------------------------------------------------

@dataclass
class Labels:
    positives: np.ndarray          # sorted union of both lists
    node_type: dict[int, int]      # id -> type from the reviewer guide tables
    seed1_match: np.ndarray
    q3_hidden_match: np.ndarray
    meta: dict

    def of_type(self, types) -> np.ndarray:
        types = set(types)
        return np.array([i for i in self.positives if self.node_type[i] in types], dtype=np.int64)


def labels(path: str | Path = LABELS_PATH) -> Labels:
    d = json.loads(Path(path).read_text())
    s1 = {int(i): int(t) for i, t in d["seed1_match"]}
    q3 = {int(i): int(t) for i, t in d["q3_hidden_match"]}
    node_type = {**s1, **q3}
    pos = np.array(sorted(node_type), dtype=np.int64)
    meta = {
        "source": d.get("source"),
        "n_seed1_match": len(s1), "n_q3_hidden_match": len(q3),
        "n_shared": len(set(s1) & set(q3)), "n_union": len(pos),
        "positives_by_type": {NODE_TYPE_NAMES.get(t, str(t)): int(sum(1 for v in node_type.values() if v == t))
                              for t in sorted(set(node_type.values()))},
        "negatives": "every other node in the neighbourhood is unlabelled and is scored as a negative for ranking metrics",
    }
    return Labels(positives=pos, node_type=node_type, seed1_match=np.array(sorted(s1)), q3_hidden_match=np.array(sorted(q3)), meta=meta)


@dataclass
class Split:
    seeds: np.ndarray
    heldout: np.ndarray            # all positives not used as seeds
    candidates: np.ndarray         # non-seed nodes of the neighbourhood (None if no neighbourhood given)
    heldout_in_candidates: np.ndarray
    heldout_outside: np.ndarray
    meta: dict


def make_split(
    lab: Labels,
    seed_fraction: float,
    rng: np.random.Generator,
    seed_types=(PERSON,),
    heldout_types=None,
    neighborhood_nodes=None,
) -> Split:
    """Choose seeds from the positives; everything else positive is held out.

    seed_types : node types eligible as seeds (default: persons only).
    heldout_types : node types counted as held-out positives (default: all).
    neighborhood_nodes : if given, candidates = those nodes minus seeds, and
        the held-out set is split into reachable (in candidates) and not.
    Seeds and held-out never overlap by construction.
    """
    eligible = lab.of_type(seed_types)
    n_seeds = max(1, int(round(seed_fraction * len(eligible))))
    seeds = np.sort(rng.choice(eligible, size=n_seeds, replace=False))
    pool = lab.positives if heldout_types is None else lab.of_type(heldout_types)
    heldout = np.setdiff1d(pool, seeds)
    if neighborhood_nodes is not None:
        nodes = np.asarray(neighborhood_nodes, dtype=np.int64)
        candidates = np.setdiff1d(nodes, seeds)
        inside = np.intersect1d(heldout, candidates)
        outside = np.setdiff1d(heldout, candidates)
    else:
        candidates = None
        inside, outside = heldout, np.empty(0, dtype=np.int64)
    meta = {
        "seed_fraction": seed_fraction, "n_seeds": int(len(seeds)), "seed_types": list(seed_types),
        "n_heldout": int(len(heldout)), "n_heldout_in_candidates": int(len(inside)),
        "n_heldout_outside": int(len(outside)),
        "n_candidates": None if candidates is None else int(len(candidates)),
    }
    return Split(seeds=seeds, heldout=heldout, candidates=candidates, heldout_in_candidates=inside,
                 heldout_outside=outside, meta=meta)


# ---------------------------------------------------------------------------
# Variant weight schemes (section 4a of docs/notes.md). Designed after the
# raw-LBP failure on E1, from label-free saturation diagnostics and from
# seed-to-seed statistics on development draws only.
# ---------------------------------------------------------------------------

def local_degree(ce: CollapsedEdges) -> tuple[np.ndarray, np.ndarray]:
    """Distinct-neighbour degree of each endpoint of each collapsed edge."""
    ids, inv = np.unique(ce.pairs, return_inverse=True)
    deg = np.bincount(inv.ravel(), minlength=len(ids))
    inv = inv.reshape(-1, 2)
    return deg[inv[:, 0]], deg[inv[:, 1]]


def weight_norm_channel_multi(ce: CollapsedEdges, prior: dict | None = None, k: float = REPEAT_K,
                              bonus: float = MULTI_CHANNEL_BONUS) -> tuple[np.ndarray, dict]:
    """Degree-normalised coupling: w_ij = w_channel_multi(ij) / sqrt(d_i * d_j).

    d is the distinct-neighbour degree inside the working graph. The potential
    stays symmetric, so the model is still a valid pairwise MRF and run_lbp is
    unchanged; only the effective coupling h_ij = h_max * w_ij changes. This
    is the MRF counterpart of the symmetric normalisation in label propagation
    (Zhou et al. 2004) and of the degree scaling in FaBP (Koutra et al. 2011):
    the sum over a node's neighbours of h_ij is then bounded by about h_max
    regardless of degree, so the mean-field stability condition no longer
    depends on degree and h_max of order 0.1 to 0.4 becomes usable. In the
    linear expansion the degree term is divided out.
    """
    w0, c = weight_channel_multi(ce, prior, k, bonus)
    da, db = local_degree(ce)
    w = w0 / np.sqrt(da.astype(np.float64) * db.astype(np.float64))
    c.update(scheme="norm_channel_multi", normalisation="w / sqrt(d_i d_j), d = distinct-neighbour degree in working graph")
    return w, c


def weight_evidence_k(ce: CollapsedEdges, k_min: int = 3, prior: dict | None = None, k: float = REPEAT_K,
                      bonus: float = MULTI_CHANNEL_BONUS) -> tuple[np.ndarray, dict]:
    """Evidence threshold: w = 0 for single-channel pairs with fewer than k_min
    records; channel_multi weight otherwise. A w = 0 edge is uniform and
    carries nothing, so this sparsifies the graph to pairs with repeated or
    multi-channel contact. k_min is chosen from the seed-to-seed versus
    seed-to-random histograms on development draws (B0 in docs/notes.md)."""
    w0, c = weight_channel_multi(ce, prior, k, bonus)
    keep = (ce.count >= k_min) | (ce.n_channels >= 2)
    w = np.where(keep, w0, 0.0)
    c.update(scheme="evidence_k", k_min=k_min, edges_kept=int(keep.sum()), edges_total=int(len(ce)))
    return w, c


WEIGHT_SCHEMES.update({"norm_channel_multi": weight_norm_channel_multi, "evidence_k": weight_evidence_k})


def weight_evidence_norm(ce: CollapsedEdges, k_min: int = 3, prior: dict | None = None, k: float = REPEAT_K,
                         bonus: float = MULTI_CHANNEL_BONUS) -> tuple[np.ndarray, dict]:
    """evidence_k sparsification followed by degree normalisation, where the
    degree counts only the kept (evidence) edges: w_ij = w_ev(ij) / sqrt(d_i d_j)."""
    w0, c = weight_evidence_k(ce, k_min, prior, k, bonus)
    keep = w0 > 0
    ids, inv = np.unique(ce.pairs, return_inverse=True)
    inv = inv.reshape(-1, 2)
    deg = np.bincount(inv[keep].ravel(), minlength=len(ids))
    da, db = deg[inv[:, 0]], deg[inv[:, 1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(keep, w0 / np.sqrt(da.astype(np.float64) * db.astype(np.float64)), 0.0)
    c.update(scheme="evidence_norm", normalisation="w / sqrt(d_i d_j), d = evidence-edge degree")
    return w, c


WEIGHT_SCHEMES["evidence_norm"] = weight_evidence_norm


def build_evidence_adjacency(edges: EdgeTable, k_min: int = 3, cache: bool = True) -> Adjacency:
    """Undirected CSR over 'evidence' pairs only: pairs with at least k_min raw
    records in either direction, or records on two or more distinct channels.
    Used for sparsify-then-expand working graphs (B2 in docs/notes.md).
    counts[k] is the total record count of the pair."""
    tag = f"evidence_k{k_min}"
    cdir = edges.interim_dir / f"csr_{tag}"
    node_min, node_max = edges.node_range()
    n_ids = node_max - node_min + 1
    if cache and (cdir / "indices.npy").exists():
        return Adjacency(node_min=node_min, indptr=np.load(cdir / "indptr.npy"), indices=np.load(cdir / "indices.npy"),
                         counts=np.load(cdir / "counts.npy"), etypes=None)
    keys = []
    for s in range(0, len(edges), 20_000_000):
        a = edges.src[s : s + 20_000_000].astype(np.int64) - node_min
        b = edges.dst[s : s + 20_000_000].astype(np.int64) - node_min
        e = edges.etype[s : s + 20_000_000].astype(np.int64)
        m = a != b
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        keys.append((lo * n_ids + hi) * 8 + e[m])
    key = np.concatenate(keys)
    del keys
    ukey, cnt = np.unique(key, return_counts=True)
    del key
    pair = ukey // 8
    del ukey
    upair, first = np.unique(pair, return_index=True)
    total = np.add.reduceat(cnt, first)
    nchan = np.diff(np.append(first, len(pair)))
    keep = (total >= k_min) | (nchan >= 2)
    lo = (upair[keep] // n_ids).astype(np.int64)
    hi = (upair[keep] % n_ids).astype(np.int64)
    tot = total[keep].astype(np.int32)
    rows = np.concatenate([lo, hi]); cols = np.concatenate([hi, lo]).astype(np.int32); cts = np.concatenate([tot, tot])
    order = np.lexsort((cols, rows))
    rows, cols, cts = rows[order], cols[order], cts[order]
    indptr = np.zeros(n_ids + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_ids), out=indptr[1:])
    adj = Adjacency(node_min=node_min, indptr=indptr, indices=cols, counts=cts, etypes=None)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "indptr.npy", indptr); np.save(cdir / "indices.npy", cols); np.save(cdir / "counts.npy", cts)
        (cdir / "meta.json").write_text(json.dumps({"k_min": k_min, "pairs_total": int(len(upair)), "pairs_kept": int(keep.sum()),
                                                      "kept_by_count": int((total >= k_min).sum()), "kept_by_multichannel": int((nchan >= 2).sum())}))
    return adj
