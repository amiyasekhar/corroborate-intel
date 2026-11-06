# corroborate-intel

Research code for a graduate AI course final project (CS 5100, Northeastern, Fall 2026). Solo author: Amiya Sekhar. Course handout permits AI coding assistance; the student must implement, understand and defend a sophisticated algorithm and analyze results. Your job is to help build and explain, not to produce a black box.

## Problem
Given a relationship graph and a small set of known entities of interest, rank the remaining entities by how strongly independent evidence connects them to the known set, and show the connecting evidence paths. A connection is a reason to investigate, never an accusation.

## Core method
Damped log-space Loopy Belief Propagation (sum-product) on a pairwise binary Markov Random Field. Edge potentials are homophily matrices scaled by a per-edge weight w in [0,1] (w = 0 means the edge carries no information). Comparisons: LBP with uniform weights (ablation), weighted shortest path from seeds, 2-hop seed count, and exact inference (brute force and variable elimination) on small subgraphs to measure LBP approximation error. Evidence paths use uniform-cost search with a stated objective. Do not call an LLM anywhere in the pipeline.

## Testbeds (kept strictly separate: separate loaders, labels, metrics, result files, figures)
1. VAST 2020 Mini-Challenge 1 (primary). Synthetic. Labels: node IDs of planted groups from the official reviewer guide. No reliability field exists; weights are derived and must be documented as modelling choices.
2. ICIJ Offshore Leaks + OpenSanctions (secondary). Labels: entities with a direct "sanction" topic only. Sanctions listing is list membership, not proof of wrongdoing; unlisted is not proof of innocence. Duplicate-record edges must be removed and splits made by canonical entity to prevent leakage.
3. VAST 2021 Mini-Challenge 2 (stretch). Qualitative demo only. About six positives; no ranking metrics.

## Rules
- Reproducible: fixed seeds everywhere, config-driven experiments, results written as JSON with the config embedded.
- Clean splits: seeds (train) and held-out positives (test) never overlap; held-out labels never influence weights, priors or graph construction.
- Honest reporting: write what the numbers say. Never tune on the test split. Negative results are results. Never invent numbers, citations or improvements.
- Distinguish supplied data from our assumptions in code comments, docstrings and result metadata.
- Language: use "connected to", "corroborated", "ranked for review". Never "guilty", "suspect", "criminal", "spy" about any real entity.
- Known limits to state, not hide: LBP has no convergence guarantee on cyclic graphs, beliefs are not calibrated probabilities, and evidence around a loop gets double counted. Variable elimination is valid on cyclic graphs; its cost grows with induced width.
- Keep it small: numpy and scipy for the core, pandas for loading, matplotlib and networkx for figures, pytest for tests. No new dependencies without a reason written in the commit message.
- Tests for every algorithm. LBP must equal exact inference on trees to 1e-8.
- Writing style for any text: plain, specific, no em dashes, no filler.
- After each implementation step, write a short EXPLAIN section in docs/notes.md: what was built, the equations, one worked example, what could go wrong. The student will be examined on this.

## Privacy rule for real-data testbeds (ICIJ, and any later real-data work)
- In every committed artifact (notes, results JSON, viewer JSON, figures, the paper, the viewer UI), a name is shown only for nodes that are on the sanctions list in the OpenSanctions snapshot; those are public list records. Every node not on the list is shown as its ICIJ node id and node type (for example "officer 80000191"), never by name.
- A test must fail if any committed ICIJ artifact contains a name for a node that is not on the list. Full-name versions, if kept at all, live only under gitignored paths.
