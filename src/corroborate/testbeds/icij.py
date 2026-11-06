"""ICIJ Offshore Leaks + OpenSanctions testbed (secondary). Real data.

Supplied data
-------------
- ICIJ Offshore Leaks database CSV export (full-oldb.LATEST.zip, generated
  2026-09-09): nodes-entities, nodes-officers, nodes-intermediaries,
  nodes-addresses, nodes-others, relationships (node_id_start, node_id_end,
  rel_type, link, status, start_date, end_date, sourceID).
- OpenSanctions entities linked to ICIJ records (snapshot 2026-11-04),
  data/processed/icij_linked_entities.jsonl: id, schema, topics, icij_refs
  ("icijol-<node_id>"), datasets, name.

Labels
------
A positive is an OpenSanctions entity whose topics include exactly
"sanction" (not "sanction.linked" or any other derived topic) and whose
schema is Person, Company, Organization or LegalEntity. The label means "on a
sanctions list in the OpenSanctions snapshot", nothing more. A node not
labelled is "not on list"; it is never "innocent" or "clean". The canonical
OpenSanctions entity is the unit for splitting and for recall: an entity is
recovered when any of its ICIJ nodes is ranked.

Our assumptions (not supplied data)
-----------------------------------
- Duplicate-record links (same_name_as, similar, same_as, same_id_as,
  same_company_as, similar_company_as, probably_same_officer_as) join copies
  of one entity. They are removed before anything else; keeping them would
  leak a held-out label through its seed copy.
- registered_address edges are dropped by default: an address is shared by
  thousands of unrelated companies. A run with addresses kept is reported
  separately.
- Hubs: nodes whose degree exceeds the 99.9th percentile of the
  deduplicated graph are never expanded through (same rule as testbed 1's
  decision D2). They stay in the working graph with their edges to included
  nodes.
- Weight schemes below. Every constant is a modelling choice; none of the
  files carries a reliability field. These constants are specific to this
  testbed and are not the VAST constants.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from corroborate.graph import Adjacency

RAW_DIR = Path("data/raw/icij")
INTERIM_DIR = Path("data/interim/icij")
LABELS_PATH = Path("data/processed/icij_linked_entities.jsonl")

NODE_FILES = {"entity": "nodes-entities.csv", "officer": "nodes-officers.csv", "intermediary": "nodes-intermediaries.csv",
              "address": "nodes-addresses.csv", "other": "nodes-others.csv"}
NODE_TYPE_CODE = {"entity": 1, "officer": 2, "intermediary": 3, "address": 4, "other": 5}
NODE_TYPE_NAME = {v: k for k, v in NODE_TYPE_CODE.items()}

DUPLICATE_RELTYPES = ("same_name_as", "similar", "same_as", "same_id_as", "same_company_as", "similar_company_as", "probably_same_officer_as",
                      "same_address_as", "same_intermediary_as")  # the last two (9 edges in total) are the same kind of link and were found in the data
ADDRESS_RELTYPE = "registered_address"
LABEL_SCHEMAS = ("Person", "Company", "Organization", "LegalEntity")
REF_RE = re.compile(r"^icijol-(\d+)$")


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

@dataclass
class IcijGraph:
    node_ids: np.ndarray        # (n,) ICIJ node ids, sorted
    node_type: np.ndarray       # (n,) int8 codes, see NODE_TYPE_CODE
    src: np.ndarray             # (E,) local indices
    dst: np.ndarray
    rel_type: np.ndarray        # (E,) int8 codes into rel_types
    rel_types: list[str]
    link: np.ndarray            # (E,) int16 codes into links
    links: list[str]
    has_start_date: np.ndarray  # (E,) bool
    source: np.ndarray          # (E,) int8 codes into sources
    sources: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.node_ids))

    @property
    def n_edges(self) -> int:
        return int(len(self.src))

    def local(self, ids) -> np.ndarray:
        """Local index of ICIJ node ids; -1 for ids not in the graph."""
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.searchsorted(self.node_ids, ids)
        pos = np.clip(pos, 0, self.n - 1)
        ok = self.node_ids[pos] == ids
        return np.where(ok, pos, -1)

    def subset_edges(self, keep: np.ndarray, note: str) -> "IcijGraph":
        g = IcijGraph(node_ids=self.node_ids, node_type=self.node_type, src=self.src[keep], dst=self.dst[keep],
                      rel_type=self.rel_type[keep], rel_types=self.rel_types, link=self.link[keep], links=self.links,
                      has_start_date=self.has_start_date[keep], source=self.source[keep], sources=self.sources,
                      meta=dict(self.meta))
        g.meta.setdefault("edge_filters", []).append({"note": note, "removed": int((~keep).sum()), "kept": int(keep.sum())})
        return g

    def degree(self) -> np.ndarray:
        """Distinct-neighbour degree over the current edge set (self loops ignored)."""
        a, b = self.src, self.dst
        m = a != b
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        key = np.unique(lo.astype(np.int64) * self.n + hi)
        return np.bincount(key // self.n, minlength=self.n) + np.bincount(key % self.n, minlength=self.n)


def load_graph(raw_dir: str | Path = RAW_DIR, interim_dir: str | Path = INTERIM_DIR, cache: bool = True) -> IcijGraph:
    """Parse the node and relationship CSVs once; cache as npz plus JSON."""
    raw_dir, interim_dir = Path(raw_dir), Path(interim_dir)
    cp = interim_dir / "graph.npz"
    if cache and cp.exists():
        z = np.load(cp, allow_pickle=False)
        meta = json.loads((interim_dir / "graph_meta.json").read_text())
        return IcijGraph(node_ids=z["node_ids"], node_type=z["node_type"], src=z["src"], dst=z["dst"], rel_type=z["rel_type"],
                         rel_types=meta["rel_types"], link=z["link"], links=meta["links"], has_start_date=z["has_start_date"],
                         source=z["source"], sources=meta["sources"], meta=meta)
    frames = []
    for kind, fname in NODE_FILES.items():
        df = pd.read_csv(raw_dir / fname, usecols=["node_id"], dtype={"node_id": "int64"})
        df["type"] = NODE_TYPE_CODE[kind]
        frames.append(df)
    nodes = pd.concat(frames, ignore_index=True)
    dup_ids = int(nodes["node_id"].duplicated().sum())
    nodes = nodes.drop_duplicates("node_id").sort_values("node_id")
    node_ids = nodes["node_id"].to_numpy(); node_type = nodes["type"].to_numpy().astype(np.int8)
    rel = pd.read_csv(raw_dir / "relationships.csv", usecols=["node_id_start", "node_id_end", "rel_type", "link", "start_date", "sourceID"],
                      dtype={"node_id_start": "int64", "node_id_end": "int64", "rel_type": "string", "link": "string", "start_date": "string", "sourceID": "string"})
    n_rel_raw = len(rel)
    s = np.searchsorted(node_ids, rel["node_id_start"].to_numpy()); d = np.searchsorted(node_ids, rel["node_id_end"].to_numpy())
    s = np.clip(s, 0, len(node_ids) - 1); d = np.clip(d, 0, len(node_ids) - 1)
    ok = (node_ids[s] == rel["node_id_start"].to_numpy()) & (node_ids[d] == rel["node_id_end"].to_numpy())
    rel = rel[ok]; s, d = s[ok], d[ok]
    rel_types = sorted(rel["rel_type"].fillna("").unique().tolist())
    links = sorted(rel["link"].fillna("").unique().tolist())
    sources = sorted(rel["sourceID"].fillna("").unique().tolist())
    rt = pd.Categorical(rel["rel_type"].fillna(""), categories=rel_types).codes.astype(np.int8)
    lk = pd.Categorical(rel["link"].fillna(""), categories=links).codes.astype(np.int16)
    sc = pd.Categorical(rel["sourceID"].fillna(""), categories=sources).codes.astype(np.int8)
    hsd = rel["start_date"].notna().to_numpy()
    meta = {
        "generated_on": "2026-09-09 (GENERATED_ON file in the archive)",
        "nodes_by_type": {k: int((node_type == c).sum()) for k, c in NODE_TYPE_CODE.items()},
        "node_ids_duplicated_across_files": dup_ids,
        "relationships_raw": n_rel_raw, "relationships_with_unknown_endpoint_dropped": int((~ok).sum()),
        "relationships_by_rel_type": {t: int(c) for t, c in zip(*np.unique(rel["rel_type"].fillna(""), return_counts=True))},
        "start_date_present_fraction": float(hsd.mean()),
        "rel_types": rel_types, "links": links, "sources": sources,
    }
    g = IcijGraph(node_ids=node_ids, node_type=node_type, src=s.astype(np.int64), dst=d.astype(np.int64), rel_type=rt, rel_types=rel_types,
                  link=lk, links=links, has_start_date=hsd, source=sc, sources=sources, meta=meta)
    if cache:
        interim_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cp, node_ids=node_ids, node_type=node_type, src=g.src, dst=g.dst, rel_type=rt, link=lk, has_start_date=hsd, source=sc)
        (interim_dir / "graph_meta.json").write_text(json.dumps(meta, indent=1))
    return g


def remove_duplicate_links(g: IcijGraph) -> IcijGraph:
    codes = [g.rel_types.index(t) for t in DUPLICATE_RELTYPES if t in g.rel_types]
    keep = ~np.isin(g.rel_type, codes)
    return g.subset_edges(keep, "removed duplicate-record rel_types " + ",".join(DUPLICATE_RELTYPES))


def remove_address_edges(g: IcijGraph) -> IcijGraph:
    if ADDRESS_RELTYPE not in g.rel_types:
        return g
    keep = g.rel_type != g.rel_types.index(ADDRESS_RELTYPE)
    return g.subset_edges(keep, "removed registered_address edges")


def hub_mask(g: IcijGraph, percentile: float = 99.9) -> tuple[np.ndarray, float]:
    """Nodes above the given degree percentile (over nodes with degree > 0)."""
    deg = g.degree()
    thr = float(np.percentile(deg[deg > 0], percentile))
    return deg > thr, thr


def build_adjacency(g: IcijGraph) -> Adjacency:
    """Undirected CSR over distinct pairs with record multiplicities (local indices, node_min 0)."""
    a, b = g.src, g.dst
    m = a != b
    key = np.concatenate([a[m] * g.n + b[m], b[m] * g.n + a[m]])
    ukey, cnt = np.unique(key, return_counts=True)
    rows = ukey // g.n; cols = (ukey % g.n).astype(np.int32)
    indptr = np.zeros(g.n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=g.n), out=indptr[1:])
    return Adjacency(node_min=0, indptr=indptr, indices=cols, counts=cnt.astype(np.int32), etypes=None)


# ---------------------------------------------------------------------------
# Collapse and weights
# ---------------------------------------------------------------------------

@dataclass
class CollapsedEdges:
    pairs: np.ndarray            # (E, 2) local indices, lo < hi
    count: np.ndarray            # raw records per pair
    reltype_mask: np.ndarray     # (E,) int bitmask over rel_types
    has_start_date: np.ndarray   # any record dated
    source_mask: np.ndarray      # bitmask over sources
    rel_types: list[str]
    sources: list[str]
    self_loops_dropped: int = 0

    def __len__(self) -> int:
        return int(len(self.pairs))

    def has_reltype(self, name: str) -> np.ndarray:
        return (self.reltype_mask >> self.rel_types.index(name)) & 1 == 1 if name in self.rel_types else np.zeros(len(self), bool)


def collapse(g: IcijGraph, edge_mask: np.ndarray | None = None) -> CollapsedEdges:
    """One undirected edge per node pair with the rel_type set, dated flag, sources and record count."""
    m = np.ones(g.n_edges, bool) if edge_mask is None else edge_mask
    a, b = g.src[m], g.dst[m]
    keep = a != b
    n_self = int((~keep).sum())
    a, b = a[keep], b[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    df = pd.DataFrame({"lo": lo, "hi": hi, "rt": (1 << g.rel_type[m][keep].astype(np.int64)), "hsd": g.has_start_date[m][keep],
                       "src": (1 << g.source[m][keep].astype(np.int64))})
    agg = df.groupby(["lo", "hi"], sort=True).agg(count=("rt", "size"), rt=("rt", lambda x: int(np.bitwise_or.reduce(x.to_numpy()))),
                                                  hsd=("hsd", "any"), src=("src", lambda x: int(np.bitwise_or.reduce(x.to_numpy()))))
    pairs = np.asarray(agg.index.to_list(), dtype=np.int64).reshape(-1, 2)
    return CollapsedEdges(pairs=pairs, count=agg["count"].to_numpy().astype(np.int64), reltype_mask=agg["rt"].to_numpy().astype(np.int64),
                          has_start_date=agg["hsd"].to_numpy().astype(bool), source_mask=agg["src"].to_numpy().astype(np.int64),
                          rel_types=g.rel_types, sources=g.sources, self_loops_dropped=n_self)


# ICIJ-specific constants (our assumptions; not the VAST constants)
RELTYPE_WEIGHT = {"officer_of": 0.8, "intermediary_of": 0.8, "connected_to": 0.5, "underlying": 0.5}
RELTYPE_DEFAULT = 0.3
DATE_BONUS = 0.1


def weight_uniform(ce: CollapsedEdges) -> tuple[np.ndarray, dict]:
    """1.0 for every edge. Ablation."""
    return np.ones(len(ce)), {"scheme": "uniform"}


def weight_reltype(ce: CollapsedEdges) -> tuple[np.ndarray, dict]:
    """max over the pair's rel_types of RELTYPE_WEIGHT (0.3 for any other type),
    plus DATE_BONUS if any record has a start_date, capped at 1.0.

    Assumption: an officer or intermediary relationship is a deliberate,
    recorded role; connected_to and underlying are weaker; a dated record is
    a little more specific than an undated one."""
    w = np.full(len(ce), RELTYPE_DEFAULT)
    for name, val in RELTYPE_WEIGHT.items():
        w = np.where(ce.has_reltype(name), np.maximum(w, val), w)
    w = np.minimum(w + DATE_BONUS * ce.has_start_date, 1.0)
    return w, {"scheme": "reltype", "reltype_weight": dict(RELTYPE_WEIGHT), "default": RELTYPE_DEFAULT, "date_bonus": DATE_BONUS, "cap": 1.0}


def local_degree(ce: CollapsedEdges, n: int) -> np.ndarray:
    return np.bincount(ce.pairs.ravel(), minlength=n)


def weight_norm_reltype(ce: CollapsedEdges, n: int | None = None) -> tuple[np.ndarray, dict]:
    """reltype weight divided by sqrt(d_i d_j), d the distinct-neighbour degree
    in the working graph (the testbed-1 normalisation, pre-registered here)."""
    w0, c = weight_reltype(ce)
    n = int(ce.pairs.max()) + 1 if n is None else n
    deg = local_degree(ce, n)
    w = w0 / np.sqrt(deg[ce.pairs[:, 0]].astype(np.float64) * deg[ce.pairs[:, 1]].astype(np.float64))
    c.update(scheme="norm_reltype", normalisation="w / sqrt(d_i d_j), d = distinct-neighbour degree in working graph")
    return w, c


WEIGHT_SCHEMES = {"uniform": lambda ce, n=None: weight_uniform(ce), "reltype": lambda ce, n=None: weight_reltype(ce),
                  "norm_reltype": weight_norm_reltype}


# ---------------------------------------------------------------------------
# Labels and splits (canonical OpenSanctions entity is the unit)
# ---------------------------------------------------------------------------

@dataclass
class Labels:
    entity_ids: list[str]              # canonical OpenSanctions ids, sorted
    entity_nodes: dict[str, np.ndarray]  # entity id -> ICIJ node ids
    node_entity: dict[int, str]        # ICIJ node id -> entity id
    entity_name: dict[str, str]
    entity_schema: dict[str, str]
    meta: dict

    @property
    def positive_nodes(self) -> np.ndarray:
        return np.array(sorted(self.node_entity), dtype=np.int64)


def labels(path: str | Path = LABELS_PATH) -> Labels:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ent_nodes, name, schema, node_entity = {}, {}, {}, {}
    n_topic, n_schema, n_norefs = 0, 0, 0
    for r in rows:
        topics = r.get("topics") or []
        if "sanction" not in topics:
            continue
        n_topic += 1
        if r.get("schema") not in LABEL_SCHEMAS:
            continue
        n_schema += 1
        ids = [int(m.group(1)) for ref in r.get("icij_refs", []) for m in [REF_RE.match(ref)] if m]
        if not ids:
            n_norefs += 1
            continue
        ent_nodes[r["id"]] = np.array(sorted(set(ids)), dtype=np.int64)
        name[r["id"]] = r.get("name"); schema[r["id"]] = r["schema"]
        for i in ids:
            node_entity.setdefault(i, r["id"])
    shared = sum(1 for e, ids in ent_nodes.items() for i in ids if node_entity[i] != e)
    meta = {"source": str(path), "snapshot": "OpenSanctions 2026-11-04", "label_definition": "topics include exactly 'sanction'; schema in " + ", ".join(LABEL_SCHEMAS),
            "rows_in_file": len(rows), "rows_with_topic_sanction": n_topic, "of_which_label_schema": n_schema, "of_which_without_icij_node_ref": n_norefs,
            "entities": len(ent_nodes), "icij_nodes": len(node_entity), "nodes_claimed_by_more_than_one_entity": shared,
            "nodes_per_entity": {str(k): int(v) for k, v in zip(*np.unique([len(v) for v in ent_nodes.values()], return_counts=True))},
            "meaning": "positive = on a sanctions list in the OpenSanctions snapshot; not labelled = not on list, nothing more"}
    return Labels(entity_ids=sorted(ent_nodes), entity_nodes=ent_nodes, node_entity=node_entity, entity_name=name, entity_schema=schema, meta=meta)


@dataclass
class Split:
    seed_entities: list[str]
    heldout_entities: list[str]
    seed_nodes: np.ndarray       # ICIJ node ids
    heldout_nodes: np.ndarray
    meta: dict


def make_split(lab: Labels, seed_fraction: float, rng: np.random.Generator, in_graph: np.ndarray | None = None) -> Split:
    """Split canonical entities; all ICIJ nodes of a seed entity are seeds.
    in_graph: optional sorted array of ICIJ node ids present in the graph; entities
    with no node in the graph are excluded from both sides and counted."""
    ents = list(lab.entity_ids)
    if in_graph is not None:
        ents = [e for e in ents if np.isin(lab.entity_nodes[e], in_graph).any()]
    n_seed = max(1, int(round(seed_fraction * len(ents))))
    perm = rng.permutation(len(ents))
    seeds = sorted(ents[i] for i in perm[:n_seed]); held = sorted(ents[i] for i in perm[n_seed:])
    sn = np.unique(np.concatenate([lab.entity_nodes[e] for e in seeds])) if seeds else np.empty(0, np.int64)
    hn = np.unique(np.concatenate([lab.entity_nodes[e] for e in held])) if held else np.empty(0, np.int64)
    assert not np.intersect1d(sn, hn).size
    return Split(seed_entities=seeds, heldout_entities=held, seed_nodes=sn, heldout_nodes=hn,
                 meta={"seed_fraction": seed_fraction, "entities_in_graph": len(ents), "entities_excluded_no_node_in_graph": len(lab.entity_ids) - len(ents),
                       "n_seed_entities": len(seeds), "n_heldout_entities": len(held), "n_seed_nodes": int(len(sn)), "n_heldout_nodes": int(len(hn))})


# ---------------------------------------------------------------------------
# Entity-level ranking metrics
# ---------------------------------------------------------------------------

def entity_ranking(order_nodes: np.ndarray, node_entity: dict[int, str], heldout: set[str]) -> list[bool]:
    """Collapse a ranked list of ICIJ node ids to entities: a held-out entity
    appears once, at its first node; its later nodes are skipped; every other
    node is its own (not on list) item."""
    seen, out = set(), []
    for nid in order_nodes:
        e = node_entity.get(int(nid))
        if e is not None and e in heldout:
            if e in seen:
                continue
            seen.add(e); out.append(True)
        else:
            out.append(False)
    return out


def entity_metrics(hits: list[bool], n_full: int, n_reachable: int, n_in_graph: int, ks=(25, 50, 100)) -> dict:
    h = np.asarray(hits, dtype=bool)
    cum = np.cumsum(h); ranks = np.arange(1, len(h) + 1)
    found = int(h.sum())
    ap = float((cum[h] / ranks[h]).sum() / n_in_graph) if n_in_graph else float("nan")
    out = {"AP": ap, "n_found_in_candidates": found}
    for k in ks:
        kk = min(k, len(h))
        c = int(h[:kk].sum())
        out[f"P@{k}"] = c / k
        out[f"R@{k}"] = c / n_in_graph if n_in_graph else float("nan")
        out[f"R@{k}_reachable"] = c / n_reachable if n_reachable else float("nan")
        out[f"R@{k}_full"] = c / n_full if n_full else float("nan")
    return out
