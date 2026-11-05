import io
import json
import struct
import zlib

import numpy as np
import pytest

from corroborate.testbeds.mc1zip import ALL_COLUMNS, convert_graph_entry, iter_entries


def _local_entry(name: bytes, payload: bytes, data_descriptor: bool, zip64: bool = False) -> bytes:
    """One deflate entry as the MC1 archive writes them. No central directory."""
    comp = zlib.compressobj(6, zlib.DEFLATED, -15)
    cdata = comp.compress(payload) + comp.flush()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    flag = 0x8 if data_descriptor else 0
    if data_descriptor:
        csz = usz = 0
        extra = b""
    elif zip64:
        csz = usz = 0xFFFFFFFF
        extra = struct.pack("<HHQQ", 0x0001, 16, len(payload), len(cdata))
    else:
        csz, usz = len(cdata), len(payload)
        extra = b""
    hdr = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, flag, 8, 0, 0, crc, csz, usz, len(name), len(extra))
    out = hdr + name + extra + cdata
    if data_descriptor:
        out += b"PK\x07\x08" + struct.pack("<III", crc, len(cdata), len(payload))
    return out


def _make_zip(tmp_path, rows: list[str], trailing_junk: bytes = b""):
    csv = ",".join(ALL_COLUMNS) + "\n" + "".join(r + "\n" for r in rows)
    other = b"this is a VAST 2019 file packaged by mistake\n" * 50
    data = (
        _local_entry(b"CGCS-GraphData.csv", csv.encode(), data_descriptor=True)
        + _local_entry(b"2019/junk.txt", other, data_descriptor=False, zip64=True)
        + _local_entry(b"2019/more.csv", b"a,b\n1,2\n", data_descriptor=True)
        + trailing_junk
    )
    p = tmp_path / "mc1.zip"
    p.write_bytes(data)
    return p


GOOD = [
    "10,0,20,100,1,3,4,,,,",
    "20,1,10,-5,1,,,,,,",
    "10,5,30,200,0.25,,,,,,",
    "30,6,40,300,2,,,,,,",
]
BAD = [
    "10,0",                       # wrong field count
    "10,x,20,100,1,,,,,,",        # non-numeric eType
    ",0,20,100,1,,,,,,",          # missing Source
    "10,24429238,20,100,1,,,,,,", # eType outside 0..6 (fragment of two records)
    "10,1,28068438903764,5,1,,,,,,",  # Target above int32
]


def test_iter_entries_walks_all_entries_without_central_directory(tmp_path):
    p = _make_zip(tmp_path, GOOD)
    names = [e.name for e in iter_entries(p)]
    assert names == ["CGCS-GraphData.csv", "2019/junk.txt", "2019/more.csv"]
    # read only part of the first entry, then the walker must still find the rest
    it = iter_entries(p)
    first = next(it)
    assert first.stream.readline().decode().startswith("Source,eType")
    assert next(it).name == "2019/junk.txt"
    third = next(it)
    assert third.stream.read() == b"a,b\n1,2\n"


def test_converter_on_synthetic_zip(tmp_path):
    rows = GOOD[:2] + BAD[:1] + GOOD[2:] + BAD[1:]
    p = _make_zip(tmp_path, rows)
    out = tmp_path / "interim"
    res = convert_graph_entry(p, out, block_bytes=64)  # tiny blocks: many boundary cases
    assert res.rows == 4
    assert res.dropped == 5
    meta = json.loads((out / "meta.json").read_text())
    assert meta["rows"] == 4 and meta["dropped_malformed_rows"] == 5
    assert meta["dropped_by_reason"]["field_count_or_missing_required"] == 3
    assert meta["dropped_by_reason"]["etype_not_in_0_6"] == 1
    assert meta["dropped_by_reason"]["id_out_of_range_or_non_integer"] == 1
    assert [e["name"] for e in meta["skipped_entries"]] == ["2019/junk.txt", "2019/more.csv"]
    src = np.fromfile(out / "Source.bin", dtype=np.int32)
    et = np.fromfile(out / "eType.bin", dtype=np.int8)
    dst = np.fromfile(out / "Target.bin", dtype=np.int32)
    tm = np.fromfile(out / "Time.bin", dtype=np.int64)
    w = np.fromfile(out / "Weight.bin", dtype=np.float32)
    sl = np.fromfile(out / "SourceLocation.bin", dtype=np.int16)
    tl = np.fromfile(out / "TargetLocation.bin", dtype=np.int16)
    assert src.tolist() == [10, 20, 10, 30]
    assert et.tolist() == [0, 1, 5, 6]
    assert dst.tolist() == [20, 10, 30, 40]
    assert tm.tolist() == [100, -5, 200, 300]
    assert w.tolist() == pytest.approx([1, 1, 0.25, 2])
    assert sl.tolist() == [3, -1, -1, -1]
    assert tl.tolist() == [4, -1, -1, -1]


def test_converter_large_block_single_pass(tmp_path):
    p = _make_zip(tmp_path, GOOD * 100)
    res = convert_graph_entry(p, tmp_path / "o")
    assert res.rows == 400 and res.dropped == 0 and res.blocks == 1


# ---- collapse -------------------------------------------------------------

def test_collapse_six_records():
    from corroborate.testbeds.vast2020 import collapse, weight_channel, weight_channel_multi, weight_uniform
    # pair (1,2): phone 1->2 at t=10, phone 2->1 at t=50, email 1->2 at t=30  -> 3 records, 2 channels
    # pair (2,3): travel 2->3 twice                                            -> 2 records, 1 channel
    # pair (1,3): financial 1->3 once
    src = [1, 2, 1, 2, 2, 1]
    dst = [2, 1, 2, 3, 3, 3]
    et = [0, 0, 1, 6, 6, 5]
    tm = [10, 50, 30, 5, 7, 0]
    w = [1, 1, 1, 2, 2, 0.25]
    ce = collapse(src, dst, et, tm, w)
    assert ce.pairs.tolist() == [[1, 2], [1, 3], [2, 3]]
    assert ce.count.tolist() == [3, 1, 2]
    assert ce.count_by_etype[0].tolist() == [2, 1, 0, 0, 0, 0, 0]
    assert ce.count_by_etype[2].tolist() == [0, 0, 0, 0, 0, 0, 2]
    assert ce.n_channels.tolist() == [2, 1, 1]
    assert ce.t_min.tolist() == [10, 0, 5] and ce.t_max.tolist() == [50, 0, 7]
    assert ce.span.tolist() == [40, 0, 2]
    assert ce.weight_sum.tolist() == pytest.approx([3, 0.25, 4])

    wu, cu = weight_uniform(ce)
    assert wu.tolist() == [1, 1, 1] and cu["scheme"] == "uniform"
    wc, cc = weight_channel(ce)
    # pair (1,2): max(phone 0.5*(1-e^-2/3), email 0.5*(1-e^-1/3)) = 0.5*(1-e^-2/3)
    assert wc[0] == pytest.approx(0.5 * (1 - np.exp(-2 / 3)))
    assert wc[1] == pytest.approx(0.8 * (1 - np.exp(-1 / 3)))
    assert wc[2] == pytest.approx(0.8 * (1 - np.exp(-2 / 3)))
    assert cc["repeat_k"] == 3.0 and cc["channel_prior"]["author_of"] == 0.9
    wm, cm = weight_channel_multi(ce)
    assert wm[0] == pytest.approx(1 - (1 - wc[0]) * 0.7)   # two channels: bonus applies
    assert wm[1] == pytest.approx(wc[1]) and wm[2] == pytest.approx(wc[2])
    assert np.all((wm >= 0) & (wm <= 1)) and cm["multi_channel_bonus"] == 0.3


# ---- labels and split --------------------------------------------------------

def test_split_has_no_overlap():
    from corroborate.testbeds.vast2020 import labels, make_split
    lab = labels()
    assert len(lab.positives) == 135
    rng = np.random.default_rng(0)
    nodes = np.concatenate([lab.positives[:100], np.arange(10**6, 10**6 + 500)])
    sp = make_split(lab, seed_fraction=0.2, rng=rng, neighborhood_nodes=nodes)
    assert len(np.intersect1d(sp.seeds, sp.heldout)) == 0
    assert len(np.intersect1d(sp.seeds, sp.candidates)) == 0
    assert set(sp.seeds) <= set(lab.positives)
    assert all(lab.node_type[s] == 1 for s in sp.seeds)
    assert set(sp.heldout) | set(sp.seeds) == set(lab.positives)
    assert len(sp.heldout_in_candidates) + len(sp.heldout_outside) == len(sp.heldout)
    assert set(sp.heldout_in_candidates) <= set(sp.candidates)
    # same rng seed, same split
    sp2 = make_split(lab, seed_fraction=0.2, rng=np.random.default_rng(0), neighborhood_nodes=nodes)
    assert sp2.seeds.tolist() == sp.seeds.tolist()


def test_extract_neighborhood_and_cap():
    from corroborate.testbeds.vast2020 import Adjacency, extract_neighborhood
    # star: hub 0 linked to 1..9; plus chain 1-10-11; node ids offset by 100
    pairs = [(0, i) for i in range(1, 10)] + [(1, 10), (10, 11)]
    n = 12
    rows = np.concatenate([[a for a, b in pairs], [b for a, b in pairs]])
    cols = np.concatenate([[b for a, b in pairs], [a for a, b in pairs]])
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    indptr = np.zeros(n + 1, dtype=np.int64); np.cumsum(np.bincount(rows, minlength=n), out=indptr[1:])
    adj = Adjacency(node_min=100, indptr=indptr, indices=cols.astype(np.int32), counts=np.ones(len(cols), np.int32), etypes=None)
    assert adj.degree([100]).tolist() == [9]
    nb = extract_neighborhood(adj, [101], hops=2)
    assert set(nb.nodes.tolist()) == {101, 100, 110, 102, 103, 104, 105, 106, 107, 108, 109, 111}
    assert nb.hop[nb.nodes == 111][0] == 2 and nb.hop[nb.nodes == 100][0] == 1
    capped = extract_neighborhood(adj, [101], hops=2, max_nodes=5, rng=np.random.default_rng(0))
    assert len(capped) == 5 and capped.dropped["count"] == 7 and capped.dropped["at_hop"] == 2


def test_variant_weight_schemes():
    from corroborate.testbeds.vast2020 import collapse, weight_channel_multi, weight_evidence_k, weight_norm_channel_multi
    # node 1 has degree 2, node 2 degree 2, node 3 degree 2
    src = [1, 2, 1, 2, 2, 1]; dst = [2, 1, 2, 3, 3, 3]; et = [0, 0, 1, 6, 6, 5]; tm = [10, 50, 30, 5, 7, 0]; w = [1, 1, 1, 2, 2, 0.25]
    ce = collapse(src, dst, et, tm, w)
    w0, _ = weight_channel_multi(ce)
    wn, c = weight_norm_channel_multi(ce)
    assert wn.tolist() == pytest.approx((w0 / 2.0).tolist())  # all degrees 2 -> sqrt(4)
    assert c["scheme"] == "norm_channel_multi"
    we, c2 = weight_evidence_k(ce, k_min=3)
    # pair (1,2): 3 records, 2 channels -> kept; (1,3): 1 record 1 channel -> 0; (2,3): 2 records 1 channel -> 0
    assert we[0] == pytest.approx(w0[0]) and we[1] == 0.0 and we[2] == 0.0
    assert c2["edges_kept"] == 1 and c2["k_min"] == 3
