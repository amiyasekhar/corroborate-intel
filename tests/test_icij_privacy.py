"""Privacy rule (CLAUDE.md): committed ICIJ artifacts show a name only for nodes
on the sanctions list. Fails if any committed artifact carries a name for an
unlisted node."""

import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
E7 = ROOT / "results" / "icij" / "E7" / "results.json"
VIEWER = ROOT / "results" / "icij" / "E1" / "viewer.json"
NOTES = ROOT / "docs" / "notes.md"


@pytest.fixture(scope="module")
def listed():
    from corroborate.testbeds.icij import labels
    return set(labels().node_entity)


@pytest.mark.skipif(not E7.exists(), reason="no E7 results committed")
def test_e7_names_only_for_listed_nodes(listed):
    r = json.loads(E7.read_text())
    for p in r["paths"]:
        if p["target"] not in listed:
            assert p["target_name"] is None, p["target"]
            assert p["target_display"].split()[-1] == str(p["target"]) and p["target_display"].split()[0] in ("entity", "officer", "intermediary", "address", "other")
            assert p["target_display"] in p["sentence"]
        if p["nearest_seed"] is not None and p["nearest_seed"] not in listed:
            assert p["seed_name"] is None
        for n in p["path"]:
            if n not in listed:
                assert str(n) in p["sentence"], f"unlisted node {n} must appear as its id in the sentence"


@pytest.mark.skipif(not VIEWER.exists(), reason="no viewer committed")
def test_viewer_names_only_for_listed_nodes(listed):
    v = json.loads(VIEWER.read_text())
    for row in v["ranked"]:
        if row["node"] not in listed:
            assert row["name"] is None, row["node"]
            assert row["display"].endswith(str(row["node"]))
    for nd in v["path_subgraph"]["nodes"]:
        if nd["node"] not in listed:
            assert nd["name"] is None, nd["node"]
    # the story subgraph (seed nodes and the first 25 picks) and every row's direct links
    for nd in v["story_subgraph"]["nodes"]:
        if nd["node"] not in listed:
            assert nd["name"] is None, nd["node"]
            assert nd["display"].endswith(str(nd["node"]))
    for row in v["ranked"]:
        for link in row["direct_links"]:
            assert link["seed"] in listed, link["seed"]  # a named seed must be on the list


@pytest.mark.skipif(not (E7.exists() and NOTES.exists()), reason="artifacts missing")
def test_notes_e7_list_matches_results_verbatim():
    """The notes carry exactly the sentences in the results file, so no extra name can slip in by hand."""
    r = json.loads(E7.read_text())
    notes = NOTES.read_text()
    for p in r["paths"]:
        assert p["sentence"] in notes


RAW = ROOT / "data" / "raw" / "icij" / "nodes-officers.csv"


@pytest.mark.skipif(not (RAW.exists() and E7.exists()), reason="raw ICIJ data not available")
def test_no_unlisted_name_appears_in_committed_artifacts(listed):
    """With the raw data present: look up the real names of every unlisted node in
    the E7 paths and the viewer path subgraph, and assert none appears in the
    notes, the E7 results or the viewer."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    from run_icij import node_names
    r = json.loads(E7.read_text()); v = json.loads(VIEWER.read_text())
    ids = {n for p in r["paths"] for n in p["path"]} | {p["target"] for p in r["paths"]} | {nd["node"] for nd in v["path_subgraph"]["nodes"]} | set(v["story_subgraph"]["picks"])
    unlisted = [i for i in ids if i not in listed]
    names = {k: nm for k, nm in node_names(unlisted).items() if nm and len(nm) >= 4}
    assert names, "expected some unlisted nodes with names"
    blobs = {"notes": NOTES.read_text(), "E7": E7.read_text(), "viewer": VIEWER.read_text()}
    for nid, nm in names.items():
        for where, text in blobs.items():
            assert nm not in text, f"name of unlisted node {nid} appears in {where}"
