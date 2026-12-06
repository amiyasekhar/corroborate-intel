# Project notes

Running EXPLAIN log. One section per implementation step: what was built, the equations, a worked example, what can go wrong.

## 1. Model and inference

Code: `src/corroborate/model.py`, `src/corroborate/lbp.py`, `src/corroborate/exact.py`. Tests: `tests/test_core.py`.

### What was built

- `PairwiseMRF`: a pairwise binary Markov Random Field stored in log space. `n` nodes, `edges` (E, 2) listing each undirected edge once, `log_phi` (n, 2) node potentials, `log_psi` (E, 2, 2) edge potentials.
- `build_mrf`: turns a prior probability per node, a weight per edge and the seed sets into the potentials.
- `run_lbp`: damped, log-space, vectorised sum-product loopy belief propagation. Returns beliefs, a converged flag, the iteration count and the residual per sweep.
- `brute_force_marginals`: exact marginals by enumerating all 2^n states, n <= 20.
- `variable_elimination_marginals`: exact marginals by variable elimination with a greedy min-degree order. Works on cyclic graphs. Also returns the induced width of the order.

### Why an undirected model

Each entity i gets a binary variable x_i. x_i = 1 means "connected to the known set", x_i = 0 means not. The data is a relationship graph: shared addresses, shared officers, co-occurrence in a communication. These relations have no natural direction, and the graph has many cycles. A Bayesian network needs a directed acyclic structure, so it would force us to invent directions and break cycles. An undirected model (MRF) takes the graph as it is: one factor per node, one factor per edge.

### The joint distribution

    P(x) = (1/Z) * prod_i phi_i(x_i) * prod_{(i,j) in E} psi_ij(x_i, x_j)

Z is the normalising constant (partition function), the sum of the product over all 2^n assignments.

Node potential, from a prior probability p_i:

    phi_i = [1 - p_i, p_i]

Positive seeds are clamped to p = 0.999, negative seeds to p = 0.001. Not 1 and 0, so every state keeps a finite log potential. These clamp values are our choice, not supplied data.

Edge potential, from a weight w_ij in [0, 1] and a ceiling h_max in [0, 0.5):

    h = h_max * w_ij
    psi_ij = [[0.5 + h, 0.5 - h],
              [0.5 - h, 0.5 + h]]

Agreeing states get 0.5 + h, disagreeing states get 0.5 - h. The odds multiplier an edge can pass is (0.5 + h) / (0.5 - h). With w = 0 the matrix is all 0.5, a constant factor that cancels in Z, so the edge carries no information. With h_max = 0.4 and w = 1 the multiplier is 0.9 / 0.1 = 9.

### Sum-product message update

Belief propagation computes marginals P(x_i) by passing messages along edges. The message from i to j is a function of x_j and summarises everything on i's side of the edge:

    m_{i->j}(x_j) = sum_{x_i} phi_i(x_i) * psi_ij(x_i, x_j) * prod_{k in N(i), k != j} m_{k->i}(x_i)

Derivation on a tree. Fix edge (i, j) and cut it. The marginal of x_j is the product of two terms: everything on j's side and everything on i's side summed over all variables on i's side. Summing out i's side one layer at a time gives: the leaf nodes send phi_leaf summed against psi; an interior node i multiplies its own phi_i by the messages from its other neighbours, multiplies by psi_ij, and sums over x_i. That is the equation above. The belief is the product of phi_i with all incoming messages:

    b_i(x_i) = (1/Z_i) * phi_i(x_i) * prod_{k in N(i)} m_{k->i}(x_i)

On a tree, after as many sweeps as the diameter, b_i equals the true marginal. On a graph with cycles the same update is run anyway; that is "loopy" BP.

### Why log space

A node with degree 200 multiplies 200 messages. Each message entry is below 1, so the product underflows double precision. We store log messages and replace products by sums and sums by logsumexp:

    log m_{i->j}(x_j) = logsumexp_{x_i} [ log phi_i(x_i) + log psi_ij(x_i, x_j) + sum_{k != j} log m_{k->i}(x_i) ]

Messages are normalised to sum to 1 after each update. This does not change the beliefs (a constant per message cancels in Z_i) and keeps numbers in range.

### The cavity trick

The product over k != j, done per directed edge, costs O(degree) per edge and O(sum of degree^2) per sweep. Instead compute the full incoming sum once per node,

    S_i(x_i) = sum_{k in N(i)} log m_{k->i}(x_i)

and for each directed edge i -> j subtract the one message that must be excluded:

    cav_{i->j}(x_i) = log phi_i(x_i) + S_i(x_i) - log m_{j->i}(x_i)

"Cavity" because we remove j's contribution and look at i with a hole where j was. In the code `S` is built with `np.add.at` over directed-edge targets, and `log_m[rev]` is the reverse message. The whole sweep is a few array operations over the 2E directed edges.

### Why damping

On cyclic graphs the synchronous update can oscillate or diverge. Damping mixes the candidate message with the previous one in probability space:

    m_new = (1 - d) * m_candidate + d * m_old

A fixed point of the damped update is a fixed point of the undamped one, so damping changes nothing about what the answer means, only whether the iteration reaches it. d = 0 is plain BP; d around 0.5 is the usual choice. Convergence is declared when the largest change of any message entry over one sweep is below `tol`. The residual history is returned so a non-converging run can be seen rather than hidden.

### Worked example: a 3-node chain

Nodes 0, 1, 2 with edges 0-1 and 1-2. Node 0 is a positive seed. Nodes 1 and 2 have prior 0.1. Both edges have w = 1 and h_max = 0.2, so h = 0.2 and

    psi = [[0.7, 0.3],
           [0.3, 0.7]]

    phi_0 = [0.001, 0.999]
    phi_1 = [0.9, 0.1]
    phi_2 = [0.9, 0.1]

Leaf messages first. Node 0 to node 1, for x_1 = 0 and x_1 = 1:

    m_{0->1}(0) = 0.001*0.7 + 0.999*0.3 = 0.3004
    m_{0->1}(1) = 0.001*0.3 + 0.999*0.7 = 0.6996

Node 2 to node 1:

    m_{2->1}(0) = 0.9*0.7 + 0.1*0.3 = 0.66
    m_{2->1}(1) = 0.9*0.3 + 0.1*0.7 = 0.34

Node 1 to node 2 uses the cavity: phi_1 times the message from 0 only.

    cav(0) = 0.9 * 0.3004 = 0.27036
    cav(1) = 0.1 * 0.6996 = 0.06996
    m_{1->2}(0) = 0.27036*0.7 + 0.06996*0.3 = 0.21024
    m_{1->2}(1) = 0.27036*0.3 + 0.06996*0.7 = 0.13008
    normalised: [0.6178, 0.3822]

Beliefs:

    b_1 proportional to phi_1 * m_{0->1} * m_{2->1}
        = [0.9*0.3004*0.66, 0.1*0.6996*0.34] = [0.17844, 0.02379]
        normalised: [0.8824, 0.1176]

    b_2 proportional to phi_2 * m_{1->2}
        = [0.9*0.6178, 0.1*0.3822] = [0.5560, 0.0382]
        normalised: [0.9357, 0.0643]

So node 1 moves from prior 0.100 to 0.118: the seed pushes it up, node 2's low prior pushes it back down. Node 2 moves from 0.100 to 0.064: the only thing it hears is node 1, which is mostly negative. `run_lbp` with no damping reproduces these numbers in 3 sweeps and `brute_force_marginals` agrees to all printed digits, as it must on a tree.

Two things this example shows. First, the effect of a seed two hops away is small when the edges are weak (h = 0.2). Second, a neighbour with a strong negative prior pulls belief down, not just up: the model is symmetric in the two states.

### Exact inference, for measuring error

Brute force sums the product over all 2^n states. It is the reference for n <= 20.

Variable elimination sums out one variable at a time. To eliminate v: collect every factor mentioning v, multiply them into one factor over the union of their scopes, sum over v. The result is a new factor over v's neighbours, which is exactly why cycles cost more: eliminating a node on a cycle connects its two neighbours, and the largest factor built has (induced width + 1) variables. The answer is still exact; only the cost changes. We pick the order greedily by minimum degree and report the induced width so the cost of exact inference can be stated for each subgraph we check.

### What a belief is and is not

A belief b_i(1) is the fixed point of the message updates at node i, normalised to sum to 1 with b_i(0).

On a tree it equals the marginal probability P(x_i = 1) under the model. On a cyclic graph it is an approximation of that marginal, with no bound on the error in general. It is not a calibrated probability: a belief of 0.9 does not mean 90% of such nodes are positive. It is also not a statement about the world: the model's marginal is only as good as the priors and the edge weights, which are our modelling choices. We use beliefs as ranking scores: a higher belief means the graph, under our weights, connects that entity more strongly to the known set, and it is therefore ranked higher for review.

### What could go wrong

- No convergence on cyclic graphs. The residual can oscillate forever. Mitigation: damping, a max iteration cap, and reporting the converged flag and residual history with every result.
- Over-confidence from double counting. On a cycle, evidence that i sent out comes back to i through the other side of the loop and is treated as independent. Beliefs drift toward 0 or 1. The exact-inference comparison on small subgraphs measures how bad this is.
- Strong couplings can make it worse, but not always, and not on the test graph. The 12-node cyclic test graph (seed 2, h_max = 0.2, damping 0.5) converges in 31 sweeps with max |LBP - exact| = 0.00045; the same graph at h_max = 0.45 still converges, in 39 sweeps, with error 0.00058. An earlier draft of this note claimed it would fail the 0.05 threshold. It does not. The effect is visible on a smaller, frustrated graph: 4 nodes, edges 0-1, 1-2, 0-2, 1-3, 2-3 (two triangles sharing edge 1-2), all weights 1, prior 0.5, node 0 a positive seed and node 3 a negative seed, damping 0.5. Measured with `run_lbp` against `brute_force_marginals`:

      h_max   converged   sweeps   max |LBP - exact|
      0.2     yes         28       0.00036
      0.3     yes         29       0.0021
      0.4     yes         26       0.0145
      0.45    yes         28       0.0559

  At h_max = 0.45 the error sits on the two seeds: LBP gives node 0 a belief of 0.928 where the exact marginal is 0.872 (node 3: 0.072 vs 0.128). The two seeds disagree, every path between them runs through the shared middle, and LBP counts each seed's evidence more than once as it goes around the two triangles, so it is more sure of each seed than the model actually is. Nodes 1 and 2 are exactly 0.5 in both, by symmetry. In none of the dozen small graphs tried (complete graph on 8 nodes, 4x4 grid, dense 12-node random graphs with and without damping) did raising h_max break convergence, and on some of them the error went down as h_max went up. So at n <= 16: strong coupling plus conflicting evidence on a loop raises the error measurably; strong coupling alone does not; oscillation was not observed. Whether that holds on the real graphs is a hypothesis for experiment E5, not a fact.
- Clamping to 0.999 rather than 1. A seed can in principle be argued down by enough negative neighbours. With these potentials that takes a very large amount of counter-evidence, but it is possible and it is a choice.
- Weights are not reliabilities. None of the datasets ships a confidence per edge; w is derived. If the derivation is wrong, the ranking is wrong, and no amount of exact inference fixes that. The derivation must be documented per testbed.
- Variable elimination blows up on dense subgraphs. Cost is exponential in the induced width; the function reports the width so a run that would not finish can be refused up front.

## 2. Baselines and toy results

Code: `src/corroborate/baselines.py`, `src/corroborate/paths.py`, `src/corroborate/metrics.py`, `experiments/e0_toy.py`. Tests: `tests/test_baselines_paths_metrics.py`.

### What was built

- `baselines.neighborhood_count(n, edges, seeds, hops=2)`: number of distinct seeds within `hops` hops. Unweighted BFS distances from every seed via scipy, then count seeds with distance <= hops. A seed reached by three routes counts once.
- `baselines.weighted_shortest_path(n, edges, weights, seeds)`: score = -(cheapest path cost to any seed) with edge cost -log(w). Dijkstra from all seeds at once (`min_only=True`). w = 0 edges are dropped; unreachable nodes get -inf.
- `baselines.degree(n, edges)`: unweighted degree. Ignores the seeds. Included so the methods can be checked against "just rank the busy nodes".
- `paths.evidence_path(n, edges, weights, beliefs, s, t, heuristic=None)`: cheapest path from a seed to a node under the objective

      cost = sum over path edges of -log(w_ij) + sum over intermediate nodes of -log(b_j)

  Uniform-cost search with a binary heap: pop the cheapest frontier node, expand it, push neighbours, stop when t is popped. Every cost is non-negative, so the first pop of t is optimal. An optional heuristic turns it into A*; with none it is plain UCS. No admissible informative heuristic for this objective is known to me, so none is supplied and the docstring says so.
- `metrics.precision_at_k`, `recall_at_k`, `average_precision`: computed directly from the ranked label list. Ties are broken by a seeded random permutation before a stable sort, so a baseline that gives many nodes the same score (2-hop count) does not get credit for the loader's input order.

Every baseline sees the same graph, weights and seeds as LBP. Seeds are removed from the candidate set before scoring, because a seed scored by its own clamp is a free hit.

### The toy graph

12 nodes, 18 edges, one seed a1. Hand-built, illustrative, not evidence.

- a1..a4: a cell, pairwise edges at 0.9 (a1-a2, a1-a3, a2-a3, a2-a4, a3-a4)
- b: edges to a3 and a4 at 0.5 each (corroborated twice, by two different cell members)
- c: one edge to a1 at 0.6 (a single uncorroborated tip)
- H: a hub, edges at 0.3 to a1, a2, n1, n2, n3
- n1..n5: a ring at 0.8 (n1-n2, n2-n3, n3-n4, n4-n5, n5-n1), an ordinary group that happens to deal with H

Truth: {a2, a3, a4, b}. The question the toy asks is whether b (two moderate links) outranks c (one slightly stronger link), and whether the ring stays low.

Exact marginals come from brute force; variable elimination agrees to 1e-15 with induced width 3.

### Three runs

Columns: exact marginal, weighted LBP, uniform-weight LBP (all w = 1), shortest path score, 2-hop seed count. AP and P@4 over the 11 non-seed candidates. Numbers are copied from `python experiments/e0_toy.py <prior> <h_max>`.

**Run A: prior 0.05, h_max 0.45.** LBP converged in 40 sweeps. max |LBP - exact| = 0.0012.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.004  0.003  0.000  -0.11     1
      a3    yes    0.003  0.002  0.000  -0.11     1
      a4    yes    0.001  0.000  0.000  -0.21     1
      H            0.008  0.008  0.000  -1.20     1
      n1..n3       0.001  0.001  0.000  -2.41     1
      n4, n5       0.002  0.002  0.000  -2.63     0
      b     yes    0.008  0.008  0.000  -0.80     1
      c            0.108  0.108  0.010  -0.51     1

      exact / LBP weighted  top-4: c, H, b, a2      AP 0.483 / 0.449
      LBP uniform           top-4: c, n4, n5, b     AP 0.317
      shortest path         top-4: a2, a3, a4, c    AP 0.950
      2-hop count           top-4: a2, a3, a4, H    AP 0.413
      degree                top-4: H, a2, a3, a4    AP 0.528

**Run B: prior 0.5, h_max 0.45.** LBP converged in 159 sweeps. max |LBP - exact| = 0.1378.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.988  0.998  1.000  -0.11     1
      a3    yes    0.988  0.999  1.000  -0.11     1
      a4    yes    0.981  0.991  1.000  -0.21     1
      H            0.748  0.861  1.000  -1.20     1
      n1..n3       0.650  0.784  1.000  -2.41     1
      n4, n5       0.636  0.756  0.994  -2.63     0
      b     yes    0.862  0.870  0.997  -0.80     1
      c            0.769  0.770  0.950  -0.51     1

      exact / LBP weighted  top-4: a2, a3, a4, b    AP 1.000 / 1.000
      LBP uniform           top-4: H, a2, a3, n2    AP 0.567
      shortest path         top-4: a2, a3, a4, c    AP 0.950
      2-hop count, degree   unchanged from run A (they do not see the prior)

**Run C: prior 0.5, h_max 0.2.** LBP converged in 60 sweeps. max |LBP - exact| = 0.0231.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.755  0.776  0.889  -0.11     1
      a3    yes    0.752  0.775  0.866  -0.11     1
      a4    yes    0.668  0.683  0.793  -0.21     1
      H            0.589  0.594  0.867  -1.20     1
      n1..n3       0.516  0.516  0.72   -2.41     1
      n4, n5       0.506  0.507  0.615  -2.63     0
      b     yes    0.581  0.588  0.727  -0.80     1
      c            0.620  0.620  0.700  -0.51     1

      exact / LBP weighted  top-4: a2, a3, a4, c    AP 0.917 / 0.917
      LBP uniform           top-4: a2, H, a3, a4    AP 0.771
      shortest path         top-4: a2, a3, a4, c    AP 0.950

Evidence path a1 -> b is a1 -> a3 -> b in all three runs (cost 7.08, 0.80, 1.05; 6 nodes expanded). The route is the same because the weights are; the cost differs because -log(b_a3) differs.

### What changed and why

**A low prior makes a single link outrank corroboration, and worse.** The expectation was that c (one 0.6 link) would outrank b (two 0.5 links) at prior 0.05. It does: c 0.108, b 0.008. What was not expected is that c also outranks the cell members a2, a3, a4 (0.004, 0.003, 0.001), which have 0.9 edges to the seed. The reason is that the homophily potential carries "not connected" as strongly as "connected". At prior 0.05 every unknown node is a confident negative, and a2's four strong edges go to the seed and to three other confident negatives (a3, a4, H). Three negative pulls at 0.9 beat one positive pull at 0.9. c has only the one edge, to the seed, so nothing pulls it down. Under a low prior, degree is a penalty, which is backwards for this problem. Shortest path, which does not see the prior at all, gets AP 0.950 here and is the best method in run A.

**A neutral prior fixes the ranking, at strong coupling.** Run B puts a2, a3, a4, b at the top for both exact and weighted LBP, AP 1.000. b (0.862) is above c (0.769): two moderate links beat one slightly stronger one, which is the behaviour the method is meant to have. Shortest path cannot do this: its score for b is the single cheapest route (-log 0.9 - log 0.5 = 0.80) and it never adds the second route, so c stays above b in every run and its AP is capped at 0.950.

**At weak coupling the neutral prior is not enough.** Run C, prior 0.5 and h_max 0.2, puts c (0.620) back above b (0.581) and AP drops to 0.917. With h = 0.1 per 0.5 edge, each of b's links passes an odds multiplier of only 0.6/0.4 = 1.5, through intermediate nodes that are themselves at 0.75 and 0.67; c's one 0.6 link at h = 0.12 goes straight to the clamped seed. Corroboration wins only when the couplings are strong enough for two hops of moderate evidence to beat one hop of slightly stronger evidence. This contradicts the simple story "neutral prior fixes ranking" and has to be stated: the ranking depends on h_max, and h_max is a modelling choice with no data behind it on this toy.

**Strong coupling increases the approximation error on the loops.** Run C to run B, same prior, h_max 0.2 to 0.45: max |LBP - exact| goes 0.0231 to 0.1378, and the sweeps to converge 60 to 159. The error is on the hub and the ring (H 0.861 vs 0.748, n1 0.784 vs 0.650), where the graph has cycles H-n1-n2, H-n2-n3 and the 5-ring, not on the cell. LBP is over-confident there, the double-counting effect. The ranking is unaffected in this case because the errors push nodes that are already below the positives. Run A shows the other side: h_max 0.45 but error only 0.0012, because with everything near 0 there is nothing to double count. Coupling strength raises the error only when beliefs are in the uncertain middle.

**Uniform weights are consistently worse.** LBP-u ranks H in the top 4 in runs B and C and the ring nodes n4, n5 in run A. With every edge at weight 1 the hub's five edges and the ring's 0.8 edges carry the same force as the cell's 0.9 edges, so the ordinary group is pulled up. This is the ablation that shows the weights matter, on a toy where the weights were written to make it so; it proves nothing about real data.

**The baselines.** 2-hop count gives 1 to nine of the eleven candidates and 0 to two, so its AP (0.413) is mostly the seeded tie-break. Degree ranks H first in every run. Neither is competitive here; both are kept because on the real graphs they are the honest floor.

### What could go wrong

- The toy was built to show corroboration winning, and in two of three runs it does not. On the real graphs the priors and h_max will have to be chosen before looking at the held-out labels and reported with the result, or the ranking can be tuned into existence.
- The evidence path objective adds -log(b_j) for intermediate nodes, so a path through a node the model is unsure about looks expensive even when the links are strong. That is intended (the path should go through corroborated nodes), but it means path cost is not comparable across runs with different priors, as the 7.08 vs 0.80 for the same route shows.
- Shortest path is prior-free and did well on the toy. If it matches LBP on the real data, that is a negative result for the method and must be reported as one.
- AP over 11 candidates with 4 positives moves in steps of about 0.05 per swapped pair. Differences smaller than that on the toy mean nothing.

## 3. VAST 2020 data

Code: `src/corroborate/testbeds/mc1zip.py` (archive reader and converter), `src/corroborate/testbeds/vast2020.py` (loader, neighbourhood, collapse, weight schemes, labels, split), `scripts/convert_vast2020.py`, `scripts/check_vast2020.py`. Tests: `tests/test_vast2020.py`. Results: `results/vast2020/checks.json`.

### What was built

- Archive reader. MC1.zip (1.59 GB) has no central directory, so `zipfile` and `unzip` reject it. `iter_entries` walks local file headers from the start and inflates each entry with `zlib` in 4 MB chunks. The first entry, CGCS-GraphData.csv, carries a zip64 extra field with the real sizes (6.35 GB uncompressed) and no data descriptor; the reader also handles entries that do have one. The 12 other entries are VAST 2019 files packaged upstream by mistake; they are listed in meta.json and skipped.
- Converter. Reads the CSV in 64 MB blocks, parses each block with the pandas C engine, and writes Source (int32), eType (int8), Target (int32), Time (int64), Weight (float32), SourceLocation and TargetLocation (int16, -1 for missing) as flat binary files under `data/interim/vast2020/`. Lat/lon are dropped. 40 seconds for the whole file, memory bounded by the block size.
- Loader. `load_edges` memory-maps the columns. `build_adjacency` makes an undirected CSR over distinct neighbour pairs with record multiplicities, cached on disk; variants by edge-type subset get their own cache. `extract_neighborhood` is breadth-first by hop with a cap. `subgraph_records` pulls every raw record with both endpoints in a node set. `collapse` turns records into one undirected edge per pair with count, count per channel, number of channels, first and last time, and weight sum.
- Weight schemes (our assumptions, no reliability field exists): `uniform` (1.0), `channel` (per-channel prior times `1 - exp(-count / 3)`, max over channels; priors phone 0.5, email 0.5, sell 0.7, buy 0.7, author-of 0.9, financial 0.8, travel-to 0.8), `channel_multi` (channel scheme, then a bonus closing 30% of the gap to 1 when two or more channels link the pair). Each returns its constants so they land in the result JSON.
- Labels and split. Positives are the union of the two reviewer-guide lists: 135 nodes (98 and 88, sharing 51). Seeds are drawn from person-type positives; everything else positive is held out; candidates are the non-seed nodes of the neighbourhood. Unlabelled nodes are scored as negatives for ranking metrics, which is stated in the label metadata.

### Cleaning the raw file

The file has 124,014,118 data lines. 145,944 have the wrong number of fields or a missing required value. A further 7,960 parse as numbers but are fragments of two records run together: an eType like 24429238, a Target above 2^31, or a Time of 2.7e15. Those were only caught after the first conversion produced node ids up to 2.1e9. The bounds used to reject them were read off the data: node ids are dense up to 659,127 and then 501 distinct source ids appear in 641 scattered rows; |Time| is continuous up to about 5e9 and the next values start at 1e10. Rows are kept only if eType is an integer in 0..6, both ids are integers in [0, 660000] and |Time| < 1e10. Every reason is counted in meta.json (field count or missing 145,944; eType 4,313; id 6,353; time 4,131; a row can fail more than one). Kept: 123,860,214 rows.

Records by type: phone 48,650,338; email 70,638,456; sell 389,139; buy 389,132; author-of 259,307; financial 2,041,842; travel-to 1,492,000. 200,944 distinct node ids have at least one record.

### Node types

The reviewer guide gives a numeric type per labelled node. Matching against the public JSON mirror and the template node file: 1 person, 2 product, 3 document, 4 financial category (the 29 spending categories in template_nodes.csv), 5 country (the travel destinations). Inferred for every node from edge semantics: phone and email endpoints, author-of sources and travel-to sources are persons; author-of targets are documents; travel-to targets are countries; for sell, buy and financial, which run in both directions, the endpoint that is not a person is the product or category. Result: 164,614 persons, 2,722 products, 33,571 documents, 29 categories, 8 countries, 4 nodes with conflicting votes. All 135 labelled nodes get the type the reviewer guide gives them. The first version of the rule assumed financial records always run person to category; it produced 100,005 conflicts and only 27 categories, and was wrong.

### Checks

Config: 5 person seeds per draw, 10 draws, rng seed 0, hops 1 to 3, two adjacency variants (all edge types; all but financial).

**1. Existence.** All 135 labelled node ids are in the graph with at least one record. Positives by type: 93 persons, 2 products, 5 documents, 29 categories, 6 countries.

**2. Edge types inside the planted groups** (records with both endpoints in the set), against the template mirror:

      type        mirror   seed1 match   q3 hidden match
      phone         314       280           363
      email         249       238           306
      sell            9         4             9
      buy             9         4             9
      author-of       1         4             1
      financial     691      1095           961
      travel-to      52      1503          1363

Calls, emails, purchases and the publication line up with the mirror to within what two different planted groups would give. Financial and travel are far higher in the big graph than in the mirror: the mirror counts 52 travel records, the big graph has 1,503 records between the Seed1 group's persons and its 6 countries. The mirror is a public team submission, not the official archive, and appears to have collapsed repeated records. The big graph is what we work with.

**3. Degree.** Distinct-neighbour degree, all edge types:

      person positives (n=93):   min 399,  q25 1453,  median 2440,  q75 3726,  max 16657
      random persons (n=5000):   min 1,    q25 2,     median 1083,  q75 2005,  max 34509
      financial categories (29): median 70904, max 100000
      countries (6):             median 27222, max 33000

92.5% of person positives sit above the random-person median and 61.3% above its 75th percentile. Positives are high-degree nodes. Degree is therefore a real baseline here, not a sanity check, and any method has to beat it to claim anything. Two cautions: the random sample includes the 47,959 persons with degree 2 or less, who are mostly people seen only as authors, so the comparison flatters the positives somewhat; and the category and country nodes have degree 27,000 to 100,000, so a hop through one of them reaches the whole population.

**4 and 5. Reach and neighbourhood size from 5 person seeds** (mean over 10 draws; recall over held-out positives, excluding the seeds):

      hops   nodes (all types)      recall persons   recall all positives
      1      13,893 (9,298-22,632)   0.33 (min 0.13)  0.49
      2     103,799                  1.00             0.98
      3     113,403                  1.00             1.00

Without financial edges the sizes are within 30 nodes of these and person recall is identical; recall over all positives drops to 0.76 at 2 hops because the 29 category nodes become unreachable.

Recall at 2 hops is 1.0 on every draw, so hops = 3 is not needed. The problem is the other way round: 2 hops from 5 persons already covers 103,800 of the 200,944 nodes, half the graph, and it is the phone and email density that does it, not the hub nodes. Person positives have median degree 2,440, so one hop from 5 seeds is already 9,000 to 23,000 nodes. The working graph will have to be capped; `extract_neighborhood` does that by keeping, at the hop where the cap is hit, the nodes with the most links into the nodes already included (then lowest degree, then random) and recording what was dropped. Whether the cap loses positives is something each experiment must report.

### What could go wrong

- The cap is a modelling choice that touches recall. A positive dropped at hop 2 can never be ranked. Every result JSON must carry the neighbourhood size, the cap, the number of positives dropped, and the hop where the cap applied.
- Category and country positives. 35 of the 135 labels are the 29 spending categories and 6 countries, which every person in the graph touches. Ranking them is meaningless, and a seed among them would expand to the whole graph. Seeds are persons only. Whether to score the 35 as held-out positives at all is open; the default keeps them and the metadata says so, but the person-only numbers should be reported alongside.
- Weights have no ground truth. The channel priors and the saturation constant are guesses written to sound reasonable. The uniform scheme is the control; if it matches the channel schemes, the weights add nothing and that is the finding.
- Repeated-record inflation. 1,503 travel records between a few dozen people and 6 countries means the collapse step sees counts in the hundreds; with k = 3 those saturate immediately and the weight is just the channel prior. The repeat count only matters for pairs with 1 to 5 records.
- The random-person degree comparison counts nodes that only appear as authors. A fairer baseline comparison restricts to persons with at least one call or email.

## 4. VAST 2020 results

Code: `experiments/run_vast2020.py`, config `experiments/configs/vast2020.json`. Results under `results/vast2020/E*/results.json`, figures under `docs/figures/`.

### Decisions fixed before E1

Written down before any held-out metric was computed. Not revisited afterwards.

**D1. Primary metric over person positives.** 93 of the 135 labelled nodes are persons; the other 42 are 29 spending categories, 6 countries, 5 documents and 2 products. The categories and countries have degree 27,000 to 100,000 and every person touches them, so a ranking that puts "Groceries" at the top has found nothing. Primary metrics: candidates are the non-seed person nodes of the working graph, positives are the held-out person positives. Secondary, reported alongside and labelled as such: candidates are all non-seed nodes, positives are all held-out positives.

**D2. No expansion through category or country nodes.** `extract_neighborhood` takes a `no_expand` mask. Category and country nodes are added to the working graph when a person reaches them, so their financial and travel edges to included persons keep contributing weights, but their other 27,000 to 100,000 neighbours are never pulled in. A hop through a node everyone touches is not evidence.

**D3. Working graph size, speed and cap.** Measured on draw 0 (rng seed 0, 20% of person positives as seeds = 19 seeds), before any experiment:

- Uncapped: hop 1 alone is 31,164 nodes; hop 2 is 104,521. The hop-1 frontier already exceeds any affordable cap, so with a cap the working graph is the seeds plus the best-ranked hop-1 nodes and hop 2 is never reached.
- Cap 10,000: 3,044,360 collapsed edges (3.67M records, 187 self loops dropped). Cap 15,000: 4,351,823 edges. Cap 20,000: 6,432,704 edges. Mean degree inside the working graph is about 580.
- The edge count is far above 1 million, so the LBP sweep was rewritten. Replacing `np.add.at` with `np.bincount` changed little: at 10,000 nodes 1.82 s/sweep to 1.64 s. The cost was the `logsumexp` over a (2E, 2, 2) array; replacing it with two `np.logaddexp` calls per state (identical math for binary variables) gave 0.49 s/sweep at 10,000 nodes and 0.67 s at 15,000. Both aggregation methods are kept behind a flag and a test checks they agree to 1e-12. Before/after for one sweep at 15,000 nodes: 3.11 s (add.at, logsumexp), 2.58 s (bincount, logsumexp), 0.67 s (bincount, logaddexp).
- Cap chosen: 15,000 nodes. 200 sweeps take 2.2 minutes, under the 5-minute rule with headroom for the E3 and E6 grids (about 300 LBP runs). 20,000 nodes would take 3 minutes per run and gains 2 points of retention.
- Positives dropped by the cap, mean over the 10 draws: cap 10,000 retains 41.9% of held-out person positives (min 36.5%, max 45.9%); 15,000 retains 45.7% (41.9% to 50.0%); 20,000 retains 47.8%. The uncapped hop-1 neighbourhood retains 66.2% (55.4% to 78.4%); uncapped hop 2 retains 100% but is 104,000 nodes and tens of millions of edges. So the cap drops more than half of the held-out person positives. Every recall number below is therefore reported twice: against the positives retained in the working graph (what the ranking could have found) and against the full held-out set (what an analyst would actually get from this pipeline).
- Cap ranking rule. The first rule ranked hop-1 candidates by distinct links into the included set; its retention at cap 10,000 was 39% on draw 0 (29 of 74). It was changed, before any experiment, to rank by raw record count into the included set first, then distinct links, then lowest global degree, then random. The reason is the same assumption the weight schemes make, that repeated contact is stronger evidence than one contact. The change was made after seeing the retention number, which is label information; it was not made after seeing any held-out ranking metric. The new rule gives 41.9% at the same cap. Kept and dropped nodes have median records-in of 2 and 1, so the separation is weak: in this synthetic graph everyone calls everyone.

### Fixed inference config, with reasons

Set from the toy experiment (section 2) and from convergence behaviour on the draw-0 working graph with no labels used. Fixed before E1.

- **damping 0.5, max_iter 200, tol 1e-6.** Every toy run converged at damping 0.5; the 4-node and 12-node checks in section 1 converged within 60 sweeps. tol 1e-6 on message entries in probability space is far below any difference that changes a ranking.
- **prior 0.5.** The toy (section 2) showed prior 0.05 turns degree into a penalty, because unlabelled neighbours at a confident negative prior pull their contacts down, and prior 0.5 lets corroboration win. There is also a structural argument: a node whose cavity belief is exactly 0.5 sends a uniform message, so at prior 0.5 only the seeds inject information and everything else is propagation. The scan below confirms the toy at this scale: at prior 0.3 the belief of unlabelled persons is negatively correlated with degree (-0.95 at h_max 0.002), at prior 0.5 it is positive.
- **h_max 0.002.** The toy value 0.3 does not transfer. On the working graph the mean degree is 580 and the mean weighted degree (sum of w over a node's edges) is 97.7. A homophily MRF with that many neighbours all sharing one prior behaves like a ferromagnet: above a coupling threshold the whole graph magnetises. Measured on draw 0, prior 0.5, median belief of unlabelled persons: h_max 0.3 gives 1.000 (every unlabelled node saturated, 1 distinct value); 0.05 gives 1.000; 0.01 gives 0.872 with 20% of nodes above 0.99; 0.005 gives 0.684 with 2.6% above 0.99; 0.002 gives 0.504 with a maximum of 0.590 and no node above 0.99; 0.001 gives 0.5004. At prior 0.3 or 0.1 the same h_max values collapse everything to 0 instead. A rough stability condition, 2 h times the weighted degree below 1, gives h below 0.005 for the mean node, consistent with where saturation starts. The largest h_max with no saturation is 0.002, and that is the fixed value. Scaled by degree it matches the toy: 0.3 x 4 / 580 is about 0.002.
- **Risk to watch in E3.** At h_max 0.002 the unlabelled beliefs are all within 0.5 to 0.59 and their correlation with local degree is 0.98. In this weak-coupling regime LBP is close to a linear propagation, and on a graph where everyone talks to everyone the sum of many small positive messages is dominated by how many neighbours a node has. The hypothesis going into E1 is therefore that weighted LBP will track degree closely, and the weights (channel, multi-channel) are what might separate it. E3 sweeps h_max from 0.001 to 0.3 and the prior over 0.1, 0.3, 0.5 to show both the saturation above 0.005 and the collapse below prior 0.5. The user-specified grid of h_max 0.1 to 0.45 is all inside the saturated regime; it is kept in the sweep so that this is shown, not asserted.

### Working graphs actually used (E1, 10 draws)

15,000 nodes each (about 14,900 persons plus the categories, countries, documents and products their edges reach). Collapsed edges 4.35M to 7.20M, mean 5.9M. The cap hit at hop 1 on every draw. Held-out person positives retained in the graph: 31 to 37 of 74, mean 45.7% retained, 54.3% dropped. All 30 LBP runs converged, in 58 to 141 sweeps for channel_multi, 32 to 141 for channel, 20 to 21 for uniform.

### E1. Main comparison

Seeds: 20% of person positives (19). Mean and sample standard deviation (ddof = 1) over 10 draws. Candidate set for the primary metric: about 14,870 non-seed persons, of which about 34 are held-out positives (base rate 0.23%, so random ranking gives AP about 0.002). R@k is against positives retained in the graph; R@k_full against all 74 held-out persons.

Primary (person positives):

      method              AP            P@25          P@50          P@100         R@50          R@100         R@50_full     R@100_full
      LBP channel_multi   0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      LBP channel         0.004±0.002   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      LBP uniform         0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      shortest path       0.068±0.042   0.104±0.047   0.056±0.023   0.031±0.013   0.083±0.034   0.092±0.039   0.038±0.015   0.042±0.017
      2-hop count         0.003±0.001   0.004±0.013   0.004±0.008   0.003±0.005   0.006±0.012   0.009±0.014   0.003±0.006   0.004±0.007
      degree              0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000

Restricted to persons with at least one call or email: identical to the table above to three decimals (every candidate in the working graph has at least one call or email, since that is how the hop-1 frontier was reached), so the restriction changes nothing here.

Secondary (all positives, all non-seed nodes as candidates; about 14,980 candidates, 68 positives of which 35 are the category and country hubs):

      method              AP            P@25          P@50          P@100         R@50          R@100
      LBP channel_multi   0.359±0.025   0.788±0.046   0.600±0.000   0.318±0.004   0.441±0.021   0.468±0.023
      LBP channel         0.441±0.030   0.936±0.021   0.626±0.013   0.323±0.005   0.461±0.025   0.475±0.022
      LBP uniform         0.164±0.045   0.288±0.113   0.310±0.106   0.279±0.057   0.227±0.076   0.410±0.085
      shortest path       0.124±0.021   0.360±0.042   0.184±0.021   0.094±0.012   0.136±0.018   0.139±0.021
      2-hop count         0.004±0.001   0.004±0.013   0.002±0.006   0.002±0.004   0.001±0.005   0.003±0.006
      degree              0.464±0.018   0.960±0.000   0.646±0.010   0.325±0.007   0.475±0.022   0.478±0.019

**What E1 says.** On the metric that matters, weighted LBP does not find the held-out persons. Its AP of 0.003 is the base rate; its P@100 is zero on every draw; it is indistinguishable from degree and from uniform-weight LBP. Shortest path is the only method above chance: AP 0.068, about 30 times the base rate, P@25 of 0.10, and the precision-recall figure (`docs/figures/E1_pr.png`) shows its mean interpolated precision at 5% recall is 0.60 and at 10% recall 0.11, after which it also falls to the base rate. So shortest path recovers a handful of positives at the top of the list and nothing after; LBP recovers none.

The secondary table is not a success for LBP. The 35 hub positives (categories and countries) touch every seed, so any method that rewards connection to many seeds puts them at the top: degree does it best (P@25 0.96, AP 0.46), LBP channel next (0.44), and the per-draw rank lists confirm that the top 25 under LBP are hubs and documents, not persons. This is exactly why D1 made the person metric primary. The one real content in the secondary table is that uniform-weight LBP (0.16) is worse than the weighted variants (0.36, 0.44), so the channel weights do move hubs with financial and travel edges above hubs without; that is all they move.

**Why LBP matches degree here.** Section 4's config note predicted it. At h_max 0.002 every message carries at most a few thousandths of evidence, a node has about 580 neighbours, and belief is the sum of those small messages: on draw 0 the correlation between unlabelled belief and local degree was 0.98 before any label was looked at. The planted group's signature is a few strong, repeated, multi-channel links to a few seeds; the sum of 580 weak messages buries that. Shortest path keeps exactly the signal LBP loses, the single strongest link to any seed. It does not add evidence across links, which is why it stops after the handful of positives with a strong direct link.

**Why the stronger couplings that would let LBP amplify a strong link are not available.** Above h_max 0.005 the whole graph saturates (section 4 config note; E3 below measures it over the grid). The regime where LBP would behave like the toy, amplifying corroborated links and ignoring single weak ones, does not exist on a graph with mean degree 580 and one shared prior. The density of the synthetic background is the problem: 48.6M phone and 70.6M email records among 100,000 persons means everyone has hundreds of contacts, and the planted group's extra contacts among themselves are a small fraction of each member's total.

**Where the main method wins:** nowhere on the person metric. It ties degree, uniform LBP and 2-hop count at the base rate.
**Where it loses:** to shortest path, on every one of the 10 draws (per-draw AP for shortest path 0.009 to 0.142; for LBP 0.002 to 0.006).

### E4. Convergence

One E1 graph (draw 0, 15,000 nodes, 4.35M edges), channel_multi weights, fixed prior and h_max, tol 1e-10, up to 200 sweeps (`docs/figures/E4_convergence.png`):

      damping   sweeps to 1e-10   residual at sweep 10 / 50 / 100   increases in residual
      0.0       136               1.1e-5 / 2.8e-7 / 2.8e-9          0
      0.3       191               1.0e-5 / 8.0e-7 / 3.3e-8          0
      0.5       not within 200    8.5e-6 / 1.4e-6 / 1.5e-7          0 (final 1.6e-9)
      0.7       not within 200    1.9e-5 / 2.1e-6 / 5.4e-7          0 (final 3.7e-8)

No oscillation at any damping: the residual fell monotonically in all four runs. Undamped is fastest. Damping only slows the geometric decay, as expected when the fixed point is already stable: at h_max 0.002 the update is a contraction and damping has nothing to fix. At the production tol of 1e-6 all four reach it in under 60 sweeps. The choice of damping 0.5 was made for safety on cyclic graphs; on this graph it cost about a factor 1.5 in sweeps and bought nothing. Each curve took about two minutes.

### E5. Approximation error on small subgraphs

30 connected subgraphs of 12 to 16 nodes, sampled by random walk from a seed inside the draw-0 working graph (induced subgraphs of random nodes would be disconnected at this density). 15 to 41 edges, 3 to 32 independent cycles, variable-elimination induced width 3 to 5, so none were refused at the width-12 limit; each subgraph contains exactly one seed. Variable elimination and brute force agree to 4e-15 on every subgraph. (`docs/figures/E5_approximation.png`)

Two couplings on the same 30 subgraphs:

- **E1 potentials, h_max 0.002:** max |LBP - exact| over all subgraphs 8.9e-9, mean 7.8e-9. LBP converged in at most 17 sweeps. At this coupling the loopy approximation is exact for every purpose: double counting around a loop is a second-order effect in h, and h here is at most 0.0016.
- **Toy-scale coupling, h_max 0.3 (not the E1 config, included to show where the error lives):** max error up to 0.074, mean over subgraphs 0.0059; LBP needed up to 95 sweeps. The max error correlates with the cycle count at 0.75 and with induced width at 0.49. The subgraphs with the most cycles are where LBP is worst, the double-counting story in numbers.

Runtime: brute force 0.002 to 0.04 s at n 12 to 16 (2^n states); variable elimination 0.005 to 0.013 s and flat in n because the width stays at 3 to 5. On these subgraphs VE is the cheaper exact method.

So the approximation error of LBP is not why E1 fails; at the fixed coupling LBP is computing the model's marginals correctly. The model is what fails to separate the planted group from the background.

### E7. Evidence paths

Top 10 non-seed persons by LBP channel_multi on draw 0, with the cheapest path from the nearest seed under the section 2 objective (-log w per edge, -log belief per intermediate node; category and country nodes excluded as intermediates, decision D2). All ten are unlabelled, which E1 predicts. Saved in `results/vast2020/E7/results.json`; the first is drawn in `docs/figures/E7_path.png`.

      target   belief   path (seed -> ... -> target)        links
      554368   0.590    570847 -> 554368                    phone x2, email x2, w 0.47
      561428   0.562    584811 -> 561428                    phone x2, w 0.24
      570191   0.556    629627 -> 570191                    phone x1, email x2, w 0.47
      462691   0.552    600971 -> 462691                    phone x1, email x1, w 0.40
      564950   0.545    645199 -> 564950                    phone x2, w 0.24
      462278   0.544    629627 -> 462278                    phone x1, email x1, w 0.40
      483619   0.544    570847 -> 631478 -> 483619          buy x5 (w 0.57), buy x8 (w 0.65)
      457203   0.541    629627 -> 457203                    phone x1, email x1, w 0.40
      501829   0.539    558277 -> 501829                    email x3, w 0.32
      617770   0.537    570847 -> 631478 -> 617770          buy x5 (w 0.57), buy x6 (w 0.61)

Eight of ten are one hop from a seed by one to four calls or emails, the ordinary contact pattern of this graph; two go through a product node (631478) that a seed and the target both bought. The paths are legible and the search is cheap (a few thousand nodes expanded each), but they explain a ranking that E1 shows is not finding the planted group: what they show is that these ten people have the most, not the strongest, contact with seeds. Before the D2 exclusion was applied to the path search, three of the ten paths ran through a country node by travel edges (w 0.8), which is a path through a node that 27,000 people touch; the exclusion is the right call for paths too.

## 4a. When the model fails

Code: `experiments/analyze_vast2020.py` (A1 to A4, B0 to B2). Results under `results/vast2020/A*/` and `results/vast2020/B*/`, figures `docs/figures/A1_phase_diagram.png`, `A4_toy_transition.png`, `B0_seed_pair_evidence.png`. The raw-LBP E1 and E7 results are preserved under `results/vast2020/E1_raw/` and `E7_raw/` (figures `E1_raw_pr.png`, `E7_raw_path.png`).

Order of events, for the record. Raw weighted LBP was run first on all 10 draws (section 4, E1) and failed: AP 0.003, the base rate, on every draw. That failure motivated everything in this section. The analyses A1 to A4 use no labels or only the toy. The variant designs B1 to B3 use label-free saturation diagnostics on the draw-0 working graph, seed-to-seed statistics (training labels only) on development draws 0 to 2, and development-draw metrics. Draws 3 to 9 are test draws; no held-out metric from them was computed until every variant was written into `experiments/configs/vast2020.json` and committed.

### A1. Phase diagram

Draw-0 working graph (15,000 nodes, 4.35M edges, mean person degree 561, mean weighted degree 94.6 with channel_multi weights), seeds clamped, no other labels. Statistics over unlabelled persons (all non-seed persons):

      prior  h_max    median   frac>0.99  frac<0.01  rho(belief, degree)  sweeps  2 h <w-deg>
      0.5    0.0005   0.5002   0.000      0.000      0.84                  9       0.09
      0.5    0.001    0.5004   0.000      0.000      0.87                 10       0.19
      0.5    0.002    0.5036   0.000      0.000      0.92                 58       0.38
      0.5    0.005    0.6844   0.026      0.000      0.99                 33       0.95
      0.5    0.01     0.8721   0.196      0.000      1.00                 25       1.89
      0.5    0.02     0.9834   0.455      0.000      1.00                 22       3.78
      0.5    0.05     1.0000   1.000      0.000      1.00                 21       9.46
      0.3    0.0005   0.2887   0.000      0.000     -0.99                 12       0.09
      0.3    0.002    0.2408   0.000      0.003     -0.99                 16       0.38
      0.3    0.005    0.1454   0.000      0.073     -1.00                 21       0.95
      0.3    0.01     0.0550   0.000      0.288     -1.00                 22       1.89
      0.3    0.05     0.0000   0.000      1.000     -1.00                 19       9.46

The mean-field stability bound 2 h <weighted degree> = 1 falls at h = 0.0053 and is marked on the figure. Saturation starts just below it (2.6% of nodes above 0.99 at h = 0.005, where the ratio is 0.95) and is complete by three times it.

Mechanism, in plain words. Every unlabelled node has the same prior, so there is no external field pulling nodes apart; the only external information is a handful of positive clamps. The homophily potential makes each node want to agree with its neighbours. That is a zero-field ferromagnet with a few pinned spins. Below the critical coupling the pins decay away over a few hops and every node sits near its prior, ordered by how much of the pins' influence reaches it, which on this graph is mostly how many neighbours it has. Above the critical coupling the agreement force wins everywhere: with prior 0.5 and positive pins the whole graph goes to 1; with prior 0.3 the shared negative lean wins over the pins and the whole graph goes to 0 (belief anti-correlated with degree, -0.99, because more neighbours means more negative lean). There is no coupling at which a node with two strong links to seeds stands out from a node with 580 ordinary ones.

### A2. The linear regime is degree

Draw 0 at the E1 config (prior 0.5, h_max 0.002), Spearman correlation of unlabelled belief with:

      degree in the working graph                 0.917
      sum of weights of direct edges to seeds     0.795
      max weight of any direct edge to a seed     0.280

and sum-of-direct-seed-edges itself correlates with degree at 0.771 (max-direct-edge at 0.258). Every unlabelled node in the hop-1 working graph has at least one direct seed edge, by construction.

Linearised BP (Koutra et al. 2011, FaBP; Gatterbauer et al. 2015, LinBP) writes the belief deviation from the prior as a power series in the coupling: b_i - 1/2 = c1 * h * sum_{j in N(i)} w_ij (b_j - 1/2) + O(h^2). Iterating from the seeds, the first-order term at an unlabelled node is h times its direct seed exposure (sum of w over edges to seeds), the signal. The second-order term collects two-hop paths seed -> k -> i over all neighbours k, and because nearly every neighbour has some seed exposure it is proportional to i's degree, the noise. Their ratio is about 2 h <degree>, which at the E1 config is 2 x 0.002 x 561 = 2.24: the degree term is already larger than the signal term, and h cannot be lowered further without the signal vanishing into the convergence tolerance. (Bibliographic details for the two papers are left for the write-up; nothing here depends on a page number.)

### A3. It is the model, not the inference

Five of the E5 subgraphs (12 to 16 nodes, 21 to 27 edges, one seed each), exact marginals by brute force at the E1 config, Spearman correlation with subgraph degree over the non-seed nodes:

      n   edges   rho(exact, degree)   rho(LBP, degree)   exact belief range
      16  24      0.25                 0.38               0.5000 to 0.5003
      14  27      0.70                 0.70               0.5000 to 0.5005
      12  21      0.90                 0.91               0.5000 to 0.5003
      15  27      0.85                 0.85               0.5000 to 0.5005
      15  22      0.47                 0.46               0.5000 to 0.5003

Means 0.63 (exact) and 0.66 (LBP). The exact marginals of the model track degree as much as LBP's do, and E5 already showed LBP's error at this coupling is 1e-8. The failure is in the model specification (one shared prior, homophily potentials, coupling pinned by stability), not in the approximate inference.

### A4. Why the toy worked and the real graph did not

The 12-node toy (section 2) at prior 0.5, h_max 0.3, with m random background edges per node added at weight 0.3 (to a pool of background nodes that also link among themselves at the same rate), 20 repetitions per m:

      m     b (2 x 0.5) outranks c (1 x 0.6)   same, both beliefs < 0.99   mean b    mean c    background saturated   2 h <w-deg>
      0     1.00                               1.00                        0.724     0.680     0.00                   0.33
      2     1.00                               1.00                        0.743     0.697     0.00                   0.78
      5     0.90                               0.90                        0.911     0.873     0.00                   1.42
      10    1.00                               0.10                        0.991     0.985     0.37                   2.43
      20    1.00                               0.00                        1.000     1.000     0.99                   4.06
      50    1.00                               0.00                        1.000     1.000     1.00                   8.31
      100   0.00                               0.00                        1.000     1.000     1.00                   15.40

Corroboration genuinely wins while the stability ratio is near or below 1 (m up to 5). From m = 10 the beliefs saturate and the "win" is a difference in the sixth decimal of two numbers equal to 1.000; at m = 100 even that flips. The toy sits at a ratio of 0.33 with degree 3; the working graph sits at degree 561, where keeping the ratio below 1 forces h below 0.005 and A1 and A2 take over. This is the whole story: the method's corroboration mechanism needs an effective degree of a few units, not hundreds.

### B0. Is there pairwise evidence beyond degree? (development draws, training labels only)

Development draws 0, 1, 2; pairs inside each working graph with both endpoints seeds versus pairs with one seed endpoint and one other person. Only 6, 16 and 8 of the 171 possible seed pairs have any records at all (30 pairs in total against 93,347 seed-to-other pairs), so the seed-seed sample is tiny and the numbers below are coarse.

      records per pair      seed-seed   seed-other     cumulative enrichment (seed-seed / seed-other with >= k records)
      1                     0.500       0.894          k=2:  4.7x
      2                     0.167       0.095          k=3: 30.9x
      3                     0.100       0.008          k=4: 82.8x
      4                     0.067       0.001          k=5: 120.6x
      5+                    0.167       0.002
      two or more channels  0.200       0.029          6.9x

Repeated contact is a real signal on this testbed: a pair with three or more records is 31 times more likely to be a seed-seed pair than a seed-other pair, and multi-channel pairs 7 times. Half of seed-seed pairs are single records, so the signal covers only part of the planted group's links. B2 is therefore justified, with k_min = 3: the smallest count at which seed-seed pairs are clearly enriched (4.7x at k = 2 is weak, 31x at k = 3 is clear). Chosen and written down before any variant was run.

### B1. Degree-normalised coupling (label-free check, draw 0)

Scheme norm_channel_multi: w_ij = w_channel_multi / sqrt(d_i d_j), d the distinct-neighbour degree in the working graph. The potential stays symmetric, so the model is still a pairwise MRF and `run_lbp` is untouched. It is the MRF counterpart of the symmetric normalisation in label propagation (Zhou et al. 2004) and of the degree scaling in FaBP (Koutra et al. 2011). The weighted degree sum_j w_ij is then about <w> (mean normalised weight 0.00022, mean weighted degree 0.124, max 3.39), so the stability ratio no longer depends on degree and h_max of order 0.1 to 0.45 is usable. Measured on draw 0, prior 0.5:

      h_max   median   max      frac>0.99   rho(belief, degree)   sweeps   2 h <w-deg>
      0.1     0.5000   0.5004   0.000       0.20                  10       0.025
      0.2     0.5001   0.5008   0.000       0.24                  11       0.050
      0.3     0.5001   0.5012   0.000       0.28                  11       0.075
      0.4     0.5001   0.5016   0.000       0.32                  12       0.099
      0.45    0.5001   0.5018   0.000       0.34                  12       0.112

No saturation at any value; the belief-degree correlation falls from 0.92 (raw, A2) to 0.2 to 0.34. Fixed h_max = 0.3: the toy value, in the middle of the stable range, eleven sweeps to converge, and a belief spread (0.0012) that is a thousand times the message tolerance. Every value is still in the linear regime (ratio at most 0.11), which B5 returns to.

### B2. Evidence-threshold sparsification (label-free check, draw 0)

Scheme evidence_k with k_min = 3: w = 0 for single-channel pairs with fewer than 3 records, channel_multi weight otherwise. On the draw-0 hop-1 graph it keeps 4.85% of the edges; mean evidence degree of persons 26.5 (median 8), 1.7% of persons left with no evidence edge. Mean weighted degree 12.3, so the stability bound gives h below 0.04, and saturation measurements agree:

      h_max   median   max      frac>0.99   rho(belief, degree)   rho(belief, evidence degree)   sweeps   2 h <w-deg>
      0.005   0.5044   0.7308   0.000       0.55                  0.78                           142      0.12
      0.01    0.5311   1.0000   0.002       0.76                  0.95                           39       0.25
      0.02    0.5710   1.0000   0.023       0.79                  0.97                           28       0.49
      0.05    0.6848   1.0000   0.090       0.81                  0.98                           26       1.23
      0.2     0.9631   1.0000   0.362       0.82                  0.99                           25       4.93
      0.3     0.9936   1.0000   0.542       0.81                  0.99                           26       7.39

The effective mean degree (26.5) is below 50, where the plan said to run at h_max 0.2. At 0.2, 36% of unlabelled nodes are above 0.99 and tied; that is the raw-LBP failure again on a thinner graph. The plan is overridden by the measurement: evidence_k runs at h_max 0.005, the largest value with no saturation. Belief now correlates with evidence degree (0.78) rather than raw degree (0.55), which is the intended change but still a degree.

Combined scheme evidence_norm (evidence_k, then divide by sqrt of the evidence degrees): no saturation up to 0.45 (max belief 0.554), belief-degree correlation 0.32 to 0.38, 14 to 17 sweeps. Run at h_max 0.3 as for B1.

Sparsify-then-expand working graph: the evidence adjacency over the full graph keeps 2,032,447 of 114,566,648 pairs (1.8%; 637,557 by count, 1,662,924 by multi-channel), 99,943 of 164,614 persons have an evidence edge, mean evidence degree 38.7 among them. Working graphs are built by 2-hop breadth-first search in that graph, capped at 15,000 nodes, with the same no-expand rule for hubs; all records among the chosen nodes are then collapsed as usual and evidence_k weights applied. Retention is reported next to the hop-1 construction in B4.

### B3. Pseudo-negatives

Per draw, 19 non-seed persons (the seed count) are clamped to 0.001, chosen with the draw's rng. The base rate of positives among persons is about 0.2%, so the expected number of held-out positives clamped by accident is 0.04 per draw; the actual count is reported per draw. Run on the raw channel_multi weights at h_max 0.002 and on the B1 weights at 0.3. Third variant, not the headline: it breaks the shared-prior symmetry by brute force rather than by fixing the coupling.

### Fixed variant configs (committed before any test-draw metric)

      method                         scheme               h_max   graph      note
      lbp_channel_multi              channel_multi        0.002   hop-1      raw E1 method (A1)
      lbp_uniform                    uniform              0.002   hop-1      ablation
      lbp_norm                       norm_channel_multi   0.3     hop-1      B1
      lbp_evidence_k                 evidence_k, k=3      0.005   hop-1      B2
      lbp_evidence_norm              evidence_norm, k=3   0.3     hop-1      B2 + B1
      lbp_evidence_expand            evidence_k, k=3      0.005   evidence   B2 sparsify-then-expand, 2 hops, cap 15,000
      lbp_pseudoneg_channel_multi    channel_multi        0.002   hop-1      B3
      lbp_pseudoneg_norm             norm_channel_multi   0.3     hop-1      B3 + B1
      shortest_path, max_direct_edge, sum_direct_edges    (channel_multi weights), two_hop_count, degree

Prior 0.5, damping 0.5, max_iter 200, tol 1e-6 throughout. Seeds 20% of person positives. Candidates and metrics as in D1; recall additionally against all held-out person positives (A6).

## 4b. Results with the variants

Code: `experiments/run_vast2020.py` (method list in `experiments/configs/vast2020.json`), tables printed by `experiments/tables_vast2020.py`. Dev draws 0 to 2 were run first (committed as results/vast2020/E1 at that point); the test draws 3 to 9 were run once afterwards and are the numbers for the paper.

### B4 on the development draws (0, 1, 2), for the record

Used to confirm the variants behave before the test draws; not evidence.

      method                         AP (person positives)   P@25    R@100_full
      lbp_channel_multi (raw)        0.004±0.002             0.000   0.000
      lbp_uniform                    0.003±0.001             0.000   0.000
      lbp_norm (B1)                  0.254±0.038             0.373   0.167
      lbp_evidence_k (B2)            0.004±0.002             0.000   0.000
      lbp_evidence_norm (B2+B1)      0.217±0.079             0.293   0.171
      lbp_evidence_expand (B2)       0.003±0.000             0.000   0.000
      lbp_pseudoneg_channel_multi    0.004±0.003             0.000   0.000
      lbp_pseudoneg_norm (B3+B1)     0.240±0.028             0.347   0.149
      shortest_path                  0.056±0.042             0.107   0.036
      max_direct_edge                0.243±0.127             0.467   0.203
      sum_direct_edges               0.063±0.016             0.213   0.104
      two_hop_count                  0.003±0.000             0.000   0.005
      degree                         0.003±0.001             0.000   0.000

What the development draws showed, and what was decided from them: nothing was changed. The degree-normalised coupling (B1) lifts LBP from the base rate to AP about 0.25, in the same range as the strongest single-link baseline, max_direct_edge (0.24, with a much larger spread: 0.15 to 0.39 across the three draws against 0.21 to 0.29 for B1). Sparsification without normalisation (evidence_k, on either graph construction) stays at the base rate: with a mean evidence degree of 38 and h pinned at 0.005 by saturation it is still the degree regime, now in the evidence degree (belief-evidence-degree correlation 0.78 in B2). The expanded evidence graph retains more held-out persons (45, 37, 41 of 74 against 37, 32, 34 for the hop-1 construction) but the ranking on it does not find them. Pseudo-negatives change nothing for the raw weights and slightly hurt the normalised ones; one of the 19 pseudo-negatives on draw 1 was a held-out positive (expected 0.04 per draw). The B1 variant converges in 11 to 12 sweeps against 58 to 94 for the raw weights.

### B4. E1 on the test draws (3 to 9): the table for the paper

Seven test draws, run once after the configs were committed. Working graphs: hop-1 construction 15,000 nodes, 4.90M to 6.95M edges (mean 5.84M), held-out person positives retained 31 to 36 of 74 per draw (mean 45.4%); evidence-expanded construction 15,000 nodes, 10.97M to 11.68M edges, retained 36 to 42 of 74 (mean 54.6%). Primary metric: about 14,700 non-seed person candidates, of which 40.4 on average are held-out positives (base rate 0.27%, random AP about 0.003). R@k against positives retained in the graph; R@k_full against all 74 held-out persons (A6: the cap's losses charged to the method). Mean ± sample sd (ddof = 1) over the seven draws. Every ± in sections 4 and 4b is a sample standard deviation over draws, recomputed from the per-draw metrics by `experiments/tables_vast2020.py`; the `summary` blocks inside the older results.json files hold population sd and are not used.

      method                         AP            P@25          P@50          P@100         R@50          R@100         R@50_full     R@100_full
      lbp_channel_multi (raw)        0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      lbp_uniform                    0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      lbp_norm (B1)                  0.363±0.083   0.480±0.111   0.303±0.050   0.163±0.026   0.450±0.065   0.484±0.071   0.205±0.033   0.220±0.036
      lbp_evidence_k (B2)            0.004±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      lbp_evidence_norm (B2+B1)      0.285±0.088   0.417±0.115   0.257±0.050   0.147±0.021   0.382±0.066   0.438±0.053   0.174±0.033   0.199±0.029
      lbp_evidence_expand (B2)       0.003±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      lbp_pseudoneg_channel_multi    0.004±0.002   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000
      lbp_pseudoneg_norm (B3+B1)     0.326±0.073   0.446±0.109   0.251±0.047   0.139±0.027   0.373±0.062   0.411±0.069   0.170±0.032   0.187±0.036
      shortest_path                  0.073±0.044   0.103±0.056   0.057±0.027   0.033±0.015   0.086±0.040   0.098±0.045   0.039±0.018   0.044±0.020
      max_direct_edge                0.325±0.081   0.497±0.076   0.300±0.049   0.161±0.030   0.446±0.060   0.480±0.078   0.203±0.033   0.218±0.041
      sum_direct_edges               0.090±0.063   0.177±0.095   0.137±0.052   0.101±0.030   0.206±0.085   0.303±0.094   0.093±0.035   0.137±0.041
      two_hop_count                  0.003±0.001   0.006±0.015   0.006±0.010   0.003±0.005   0.008±0.014   0.008±0.014   0.004±0.007   0.004±0.007
      degree                         0.003±0.001   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000   0.000±0.000

Per-draw AP, person positives:

      draw   lbp_norm   max_direct_edge   lbp_evidence_norm   lbp_pseudoneg_norm   shortest_path   raw LBP
      3      0.195      0.266             0.103               0.181                0.041           0.002
      4      0.431      0.300             0.320               0.392                0.058           0.004
      5      0.383      0.356             0.307               0.350                0.142           0.004
      6      0.384      0.388             0.303               0.335                0.064           0.003
      7      0.359      0.313             0.337               0.286                0.093           0.003
      8      0.450      0.449             0.372               0.388                0.102           0.005
      9      0.342      0.205             0.252               0.350                0.009           0.003

Secondary metric (all positives, all non-seed candidates; dominated by the 35 category and country hubs): sum_direct_edges 0.537, lbp_norm 0.523, degree 0.469, raw LBP 0.360, max_direct_edge 0.248. Hub ranking is a degree exercise and this table is reported only because D1 said it would be.

Convergence and regime on the test draws (coupling ratio = 2 h_max x mean weighted degree over persons; a value well below 1 means the linear regime):

      method                         coupling ratio   sweeps (per draw)                   median unlabelled belief
      lbp_channel_multi (raw)        0.51             87, 125, 139, 94, 99, 119, 82       0.535
      lbp_uniform                    3.05             20 to 21                            0.985 (saturated)
      lbp_norm                       0.080            9 to 12                             0.5001
      lbp_evidence_k                 0.17             82 to 129                           0.511
      lbp_evidence_norm              0.12             15                                  0.5000
      lbp_evidence_expand            0.39             56 to 61                            0.541
      lbp_pseudoneg_norm             0.080            9 to 12                             0.5001

All runs converged. No pseudo-negative was a held-out positive on any test draw.

**Where the main method wins.** lbp_norm is the best LBP variant and has the highest mean AP, comparable to max_direct_edge, the strongest baseline: within one standard deviation and ahead on 5 of 7 draws (AP 0.363 against 0.325; behind on draws 3 and 6, by 0.07 and 0.004). It is 120 times the raw method and 5 times shortest path. It also has the best R@100_full, 0.220: of the 74 held-out persons, 22% are found in the top 100 of a 14,700-candidate list, with the working-graph cap already having removed 55% of them before ranking. P@25 is 0.48: half the top 25 are planted-group members.

**Where it ties.** The difference to max_direct_edge (0.038 in AP, sample sd 0.081 across draws) is within one standard deviation; P@25, P@50, R@50 and R@100 are equal to within 0.02. On this testbed the usable signal is a single strong link to a seed, and a method that reads off that one number does nearly as well as propagation. What lbp_norm adds is consistency: its worst draw is 0.195 against 0.205 for max_direct_edge, but its spread is the same (0.083 vs 0.081), so the consistency claim is weak and should not be oversold.

**Where it loses.** Nowhere on the primary metric. On the secondary (hub) metric sum_direct_edges and degree are better, which means nothing.

**What did not work.** Sparsification alone (evidence_k, either graph construction) stays at the base rate, 0.004, even though B0 showed the record-count signal is real: at the only stable coupling (0.005) belief is still the sum of many small messages, now over an evidence degree of 38 instead of 762, and that sum is still a degree. Normalisation is what breaks the degree dependence; sparsification on top of it (evidence_norm, 0.285) is worse than normalisation alone (0.363), because dropping 95% of the edges also drops half the single-record seed links that B0 showed make up 50% of seed-seed pairs. The expanded evidence graph retains more positives (54.6% vs 45.4%) but the ranking on it does not find them. Pseudo-negatives do nothing for the raw weights and cost 0.04 AP on the normalised ones; they are not needed once the coupling is normalised.

**Why normalisation works here, in two lines.** With w_ij / sqrt(d_i d_j), the sum of couplings into a node is about the mean weight (0.00018 x 762 = 0.14) regardless of its degree, so the stability ratio is 0.08 at h_max 0.3 and the whole stable range of h becomes usable without saturation. The first-order term of the linear expansion is then each node's seed exposure divided by the square root of its degree, which is the normalised label-propagation score; the second-order degree term is divided out. The ranking rewards nodes whose seed links are a large fraction of their links, not nodes with many links.

**Coupling regime (B5).** For lbp_norm, 2 x h_max x mean weighted degree = 0.080, well below 1. The variant operates in the linear regime: it is a normalised propagation score, the MRF analogue of normalised label propagation, and the multiplicative corroboration mechanism of the toy (where two moderate links beat one strong one through the product of messages) did not engage on this testbed. No variant with a nonlinear stable coupling was found; every scheme with a ratio near or above 1 saturated (A1, B2). The evidence paths in E7 should be read in that light: they show the strongest link, not a product of corroborating links.

### E3. Coupling and prior sweep for the raw method (sensitivity, not tuning)

Raw channel_multi weights, test draws 3 to 7, grid trimmed to h_max in {0.001, 0.002, 0.005, 0.01, 0.05, 0.1} x prior in {0.3, 0.5} (0.02 and 0.3 dropped: everything above 0.01 is saturated, as A1 showed; prior 0.1 dropped: it collapses to 0 even faster than 0.3). All 60 runs converged. (`docs/figures/E3_sweep.png`)

      prior   h_max    AP      median unlabelled belief   frac > 0.99   sweeps
      0.5     0.001    0.019   0.501                      0.000         10
      0.5     0.002    0.003   0.534                      0.000         109
      0.5     0.005    0.003   0.809                      0.064         30
      0.5     0.01     0.003   0.964                      0.353         23
      0.5     0.05     0.003   1.000                      1.000         21
      0.5     0.1      0.003   1.000                      1.000         21
      0.3     0.001    0.002   0.256                      0.000         14
      0.3     0.002    0.002   0.200                      0.000         19
      0.3     0.005    0.002   0.078                      0.000         22
      0.3     0.01     0.002   0.015                      0.000         21
      0.3     0.05     0.002   0.000                      0.000         20
      0.3     0.1      0.002   0.000                      0.000         20

No cell of the raw method's grid is above 0.02. The one cell that rises off the base rate, prior 0.5 and h_max 0.001, is the weakest coupling: the first-order (seed exposure) term is largest relative to the degree term there, exactly as the A2 expansion says, and even so AP is 0.019 with P@50 of 0.03. Raising h_max first adds degree (0.002 to 0.005) and then saturates (0.01 and above: 35% to 100% of unlabelled nodes at 1.0, so the top of the list is a tie). Prior 0.3 never saturates upward but collapses downward, and AP is the base rate at every h. The E1 config (0.5, 0.002) was not the best cell of this grid; the best cell is still a failure. There is no setting of the raw model's two knobs that makes it work on this graph, which is what the variants were built to fix.

### E7. Evidence paths for the best test run

Best LBP variant by test-draw AP is lbp_norm; its best test draw is 8 (AP 0.450). Top 10 non-seed persons by lbp_norm on that draw, with the cheapest path from the nearest seed (same objective as before; hubs excluded as intermediates). Saved in `results/vast2020/E7/results.json`, first path drawn in `docs/figures/E7_path.png`. The weight shown is the normalised one the ranking used (w / sqrt(d_i d_j), of order 0.001 at degree 500 to 800); the record counts are the raw evidence.

      target   label               belief    path                 links on the step
      649553   held-out positive   0.5015    636990 -> 649553     phone x12, email x9
      638752   held-out positive   0.5011    572500 -> 638752     phone x10, email x12
      581406   held-out positive   0.5009    636990 -> 581406     phone x10, email x3
      643411   held-out positive   0.5008    543247 -> 643411     phone x15, email x5
      604223   held-out positive   0.5007    519424 -> 604223     phone x4,  email x3
      546999   held-out positive   0.5006    519424 -> 546999     phone x9,  email x2
      612397   held-out positive   0.5006    543247 -> 612397     phone x3,  email x1
      594766   held-out positive   0.5006    551810 -> 594766     phone x6,  email x4
      650712   unlabelled          0.5005    598006 -> 650712     phone x1
      595866   held-out positive   0.5005    543247 -> 595866     phone x3,  email x3

Nine of the ten are held-out members of the planted group (the raw method's top ten, section 4 E7, had none). Every path is one hop, and every one of the nine positives is reached by a repeated, two-channel link: 3 to 15 calls plus 1 to 12 emails with a single seed. That is the B0 signal made visible, and it is also the ceiling of what this ranking does: the beliefs sit between 0.5005 and 0.5015, a linear-regime score, and no path combines two moderate links. The one unlabelled entry at rank 9 is reached by a single call. Compared with max_direct_edge, which would rank by the same strongest link, lbp_norm's advantage on this draw is that its score divides by the target's degree, so a person with 15 calls to a seed out of 400 contacts outranks one with 15 calls to a seed out of 3,000.

Viewer export (B6): `results/vast2020/E1/viewer.json`, 1.17 MB, one JSON object with eight top-level keys:

- `testbed`: "vast2020". `draw`: 8. `method`: "lbp_norm", the score the ranked list is ordered by.
- `config`: the full experiment config (the contents of `experiments/configs/vast2020.json` at run time).
- `graph`: the working-graph summary for that draw: draw, mode, seed_fraction, n_seeds, seeds (list of 19 node ids), n_nodes, n_edges, n_persons, n_uncapped_hop1, dropped_by_cap, heldout_person_total / _in_graph / _dropped / _retained_fraction, hop_counts, heldout_all_total / _in_graph, self_loops_dropped.
- `ranked`: a list of 2,013 rows (the top 2,000 by lbp_norm plus every seed and held-out positive not already in it: 19 seeds, 63 held-out positives, 1,931 unlabelled). Each row: rank (int), node (global id), type (person, product, document, financial_category, country), status (seed, held-out positive, unlabelled), scores (dict with one float per method, all 13).
- `path_subgraph`: the union of the ten evidence paths. nodes: 16 entries of node, belief, type, status. edges: 58 entries of source, target, weight (the normalised weight the ranking used), records, channels (dict channel name to count), covering every working-graph edge among those 16 nodes. paths: the 10 E7 path records (target, target_label, belief, nearest_seed, cost, nodes_expanded, path (node ids seed to target), path_beliefs, steps (from, to, weight, records, channels)).
- `residuals`: dict method name to list of per-sweep max message change, one list per LBP variant on that draw (lengths 12 for lbp_norm, 119 for the raw method, 127 for evidence_k, 21 for uniform, 15 for evidence_norm, 60 for the expanded graph, 90 and 12 for the two pseudo-negative variants).

Additive keys for true ranks (added after the first viewer screen; every key above is unchanged and every score is bit-identical, checked with `scripts/compare_viewer_exports.py`):

- `n_candidates`: {"person": 14948, "all": 14981}. The candidate pool is the non-seed nodes of the whole working graph, not the exported rows: 14,967 persons minus 19 seeds, and 15,000 nodes minus 19 seeds.
- `ranks` on every `ranked` row: dict method name to {"person": [lo, hi] or null, "all": [lo, hi] or null}. [lo, hi] is the range of ranks the node's tied block spans among all candidates of that scope, higher score first: lo = 1 + number of candidates scoring above it, hi = number scoring at or above it (`corroborate.metrics.tie_rank_ranges`). lo = hi when the score is unique. null where the node is not a candidate (a seed in both scopes; a non-person in the person scope).

Why this was needed. The first version of the viewer ranked the 2,013 exported rows against each other. That is exact under lbp_norm down to rank 2,000, because the export is the top 2,000 under lbp_norm, but under any other method it is the node's position within a sample chosen by lbp_norm, which is biased. Measured on the top-ranked person of this draw (649553): under the raw method lbp_channel_multi its position among the exported persons was 434 of 1,961, and its true rank is 3,061 of 14,948; under lbp_uniform 1,352 against a true 8,328. The rank must be computed where all 15,000 scores exist, in the experiment, and written out.

Why a range and not one number. `rank_order` breaks ties with a seeded permutation, which is right for a metric (no credit for input order) but is one arbitrary draw for a single node. The range states exactly what the scores determine. Worked example on this draw: every one of the 14,948 candidate persons has the same two_hop_count, so person 649553 has the range [1, 14948] and is shown as "1–14,948"; under max_direct_edge it shares its score with one other person and has [2, 3]; under lbp_norm its score is unique and it has [1, 1]. (lo + hi) / 2 is the expected rank under any uniform random tie-break. What could go wrong: a float computed two ways (say a sum in a different order) could differ in the last bit and split a block that should be tied; the ranges are computed from the same arrays the scores are written from, so the validator can and does check that two rows share a range exactly when they share a score.

Additive key for direct links to seeds (added for the viewer's Analyst view; all earlier keys, the 26,169 scores and the 52,338 rank ranges are unchanged, checked with `scripts/compare_viewer_exports.py`):

- `seed_links` on every `ranked` row: `n_seeds_direct` (distinct seeds joined to the node by a working-graph edge), `records` (records on those edges), `channels` (those records by channel), `strongest` (the single link with the largest weight under the file's method: `seed`, `records`, `weight`, `channels`; null when there is no direct link) and `n_seeds_two_hop` (the node's two_hop_count score, the number of distinct seeds within two hops).

What is supplied and what is our choice. The record counts per channel are the data. "Strongest" is a choice: largest weight under the file's method (for lbp_norm the degree-normalised weight), ties broken by more records and then by the smaller seed id. Worked example, person 649553 on this draw: 5 seeds directly linked, 91 records (40 phone, 51 email), strongest link to seed 636990 with 21 records (12 phone, 9 email), which is also its exported evidence path; all 19 seeds within two hops. Person 462290, rank 11, has no exported path: 8 seeds directly linked by 8 single phone records. What could go wrong: the summary is over the working graph, so a link to a seed through a node the cap removed is not counted; and `n_seeds_two_hop` is 19 for every person on this dense graph, so it explains nothing here (it is the tied baseline). The validator checks that the channel counts sum to `records`, that the strongest link points at a seed row, and that a node has a direct link exactly when its max_direct_edge score is positive (true on all 1,994 non-seed rows; no exported row is without a direct link).

Additive keys for the viewer's story (added for the six-section story at the top of the Analyst view; all earlier keys, the 26,169 scores and the 52,338 rank ranges are unchanged, checked with `scripts/compare_viewer_exports.py`):

- `direct_links` on every `ranked` row: one entry per seed the node is joined to by a working-graph edge, each with `seed`, `records` and `channels` (records by channel), ordered by records, then seed id. It is the full list behind the `seed_links` summary: the entries' records sum to `seed_links.records` and their number is `n_seeds_direct`. It carries no weight, so a diagram drawn from it shows supplied data only.
- `story_subgraph`: `scope` ("person"), `picks` (the first 25 candidate persons under the file's method, in the experiment's rank order, the same order P@25 is computed on), `nodes` (the 19 seeds and the 25 picks: node, type, status) and `edges` (every working-graph edge among those 44 nodes: source, target, weight, records, channels). On this draw: 44 nodes, 201 edges, at most 29 records on one edge.

EXPLAIN. What was built: the two keys above, and a story that reads them. Equations: none new; a pick is a node with rank k <= 25 under lbp_norm among non-seed persons, and "hidden members in the first 25" is 25 x P@25 for this draw. Worked example: 13 of the 25 picks are held-out positives, which is this draw's P@25 of 0.52 in `results/vast2020/E1/results.json`; the mean over the seven test draws is 0.480, or 12.0 of 25. Pick 1, person 649553, has direct links to 5 seeds with 26, 21, 17, 16 and 11 records (91 in all). Pick 9, person 650712, is the highest-placed pick that is not a positive: 9 seeds, one record each. The story contrasts these two, chosen by rule (first pick that is a held-out positive; first pick that is unlabelled), never by id. Of the 74 held-out persons, 13 are in the first 25, 18 are lower in the ranking and 43 are outside the capped working graph. What could go wrong: the picks use the seeded tie-break of `rank_order`, so a tie at position 25 would make the 25th pick one of several equal candidates (the validator checks each pick's place lies inside its exported rank range; there is no tie in the first 25 on this draw); the story shows the most favourable test draw and must say so beside the count; and the map's layout is a picture of 44 nodes, not of the 15,000-node working graph.

Correction to the story text: "most favourable" (viewer text only; no export, score or rank changed).

EXPLAIN. What was wrong: the page said "This is the most favourable of the 7 test runs" under a headline of 13 of 25, which reads as "13 is the highest count". It is not. The draw on screen (8) was chosen for E7 because lbp_norm has its highest AP there (0.450), and AP scores the whole ranking, not the first 25. Counts per test draw, 25 x P@25 for lbp_norm, primary_person, draws 3 to 9: 6, 14, 12, 14, 12, 13, 13. Draws 4 and 6 have 14; the mean is 12.0. On draw 8 max_direct_edge has 14 of 25, one more than the model, and its mean is 12.4. Equations: hits in 25 = 25 x P@25; AP = mean over held-out positives of the precision at each one's rank, so a draw can have the highest AP without the highest P@25 when its positives sit higher within and beyond the first 25. What the page says now: section 3 gives the range (6 to 14), the average (12.0), that the run shown is the one whose ranking as a whole scored highest, and that the simple rule got 14 on this run and averages 12.4. The trust panel says the same without a number, and the Research view caveat names AP and says the draw is not the one with the most held-out positives in the first 25. A two-sentence "Bottom line" follows section 6. Three numbers were added to viewer/content/analyst.json (hits25_min 6, hits25_max 14, baseline_hits25_this_run 14), each with the results.json path and keys as its source. What could go wrong: the three numbers are stored, not computed in the browser, so they go stale if E1 is rerun; scripts/validate_viewer.py recomputes them from results/vast2020/E1/results.json and fails on a mismatch, and it also fails if any viewer text calls the run shown the best while its count is below the maximum over the test draws.

Correction to the paper text: "most favourable" (docs/report/main.tex only; no score, rank or experiment changed).

EXPLAIN. What was wrong: the Experiments section said the top 10 of lbp_norm "on its best test draw, the most favourable case" contain 9 held-out members. The draw (8) was picked because lbp_norm has its highest AP there (0.450). "Most favourable" claims more than that. By count in the first 25 it is not the best draw (13 of 25, against 14 on draws 4 and 6), and E7 computed paths for draw 8 only, so nothing shows that its top 10 beats the other draws. What the paper says now: "On test draw 8, the draw with its highest AP, the top 10 of lbp_norm contain 9 held-out members, and all 10 evidence paths are one hop from a seed." The Figure 4 caption now says "the test draw with its highest AP" in place of "its best test draw". Worked check: results/vast2020/E7/results.json has 10 paths, 9 with target_label "held-out positive" and 1 "unlabelled", all of length one hop. What could go wrong: "best" without a measure invites the reader to supply one; name the measure (AP) whenever a draw is chosen. The ICIJ sentence keeps "its best test draw", because draw 5 there is best on both AP and count.

### E2. Seed budget

Seven-method set, test draws 3 to 7, seed fractions 5%, 10%, 20%, 40% of the 93 person positives (5, 9, 19, 37 seeds); the working graph is rebuilt per fraction. AP on held-out person positives, mean ± sample sd over the five draws (`docs/figures/E2_seed_budget.png`):

      method                 5% (5 seeds)    10% (9)         20% (19)        40% (37)
      lbp_channel_multi      0.005±0.003     0.009±0.005     0.003±0.001     0.002±0.001
      lbp_norm               0.108±0.163     0.257±0.221     0.350±0.091     0.409±0.124
      lbp_evidence_k         0.011±0.012     0.020±0.013     0.004±0.001     0.003±0.001
      lbp_evidence_norm      0.098±0.141     0.203±0.179     0.274±0.097     0.423±0.135
      shortest_path          0.056±0.076     0.058±0.062     0.079±0.039     0.128±0.070
      max_direct_edge        0.174±0.182     0.252±0.207     0.325±0.048     0.418±0.081
      degree                 0.003±0.000     0.003±0.001     0.003±0.001     0.002±0.001
      held-out retained      0.364           0.333           0.454           0.482

Every method that works at all improves with more seeds, and lbp_norm and max_direct_edge track each other at every budget: 0.11 vs 0.17 at five seeds, 0.26 vs 0.25 at nine, 0.35 vs 0.33 at nineteen, 0.41 vs 0.42 at thirty-seven. At five seeds the sample standard deviations (0.16, 0.18) exceed the means: on some draws the five seeds happen to have strong repeated links to several held-out members and on others to none, and with only 36% of the held-out set surviving the cap there is little to find. evidence_norm is the best single number at 40% (0.423) and the worst of the three at 20%; the differences among lbp_norm, evidence_norm and max_direct_edge are inside the draw-to-draw spread at every budget. The raw method stays at the base rate at every budget, which rules out "it only needed more seeds". Shortest path rises slowly (0.06 to 0.13) and never approaches the strongest-link methods.

### E6. Noise injection

Seven-method set. Random person-person edges added to each working graph at 0%, 25%, 50%, 100% and 200% of its edge count (1.4M to 10.5M edges added on average), each with one record on a channel drawn from the graph's empirical record distribution. Reported on the seven test draws 3 to 9, which are complete at every level; the dev draws 0 to 2 were partly run (4 of 15 checkpoints) and are not used, and E6 was stopped there. The figure caption states the draw count. AP on held-out person positives, mean ± sample sd (`docs/figures/E6_noise.png`):

      method                 0%            25%           50%           100%          200%
      lbp_channel_multi      0.003±0.001   0.003±0.001   0.003±0.001   0.003±0.001   0.003±0.001
      lbp_norm               0.363±0.083   0.334±0.089   0.303±0.082   0.271±0.094   0.205±0.072
      lbp_evidence_k         0.004±0.001   0.004±0.001   0.004±0.001   0.004±0.001   0.004±0.001
      lbp_evidence_norm      0.285±0.088   0.285±0.088   0.285±0.088   0.285±0.088   0.285±0.088
      shortest_path          0.073±0.044   0.073±0.044   0.073±0.044   0.073±0.044   0.073±0.044
      max_direct_edge        0.325±0.081   0.325±0.081   0.325±0.081   0.325±0.081   0.325±0.081
      degree                 0.003±0.001   0.003±0.001   0.003±0.001   0.003±0.001   0.003±0.001
      lbp_norm P@25          0.480         0.446         0.406         0.377         0.314
      lbp_norm R@100_full    0.220         0.203         0.195         0.166         0.151

The hypothesis was that weighted LBP would degrade more slowly than shortest path because single random links get low weight and are not corroborated. It is refuted, in both directions. Shortest path, max_direct_edge, evidence_k and evidence_norm do not move at all, to three decimals, even at 200% noise: a single-record random edge gets channel weight 0.14 to 0.17, which never beats an existing repeated link in a max or a cheapest-path cost, and the evidence schemes zero it outright (one record, one channel). The only method that degrades is the one that worked, lbp_norm, from 0.363 to 0.205 (P@25 from 0.48 to 0.31), and the reason is the normalisation itself: every added edge raises the degrees in sqrt(d_i d_j), so a person's genuine seed links are divided by a larger number while the noise edges add a little positive mass. At 200% noise lbp_norm falls below max_direct_edge (0.205 vs 0.325), which is unaffected. The raw method stays at the base rate throughout: it cannot get worse. Degree (global) is unchanged by construction.

So the robustness story is the opposite of the one hoped for: the single-strongest-link methods are immune to this kind of noise because they ignore everything but the best link, and the propagation method pays for using every link. The noise model is the fair one for the hypothesis as stated (single uncorroborated links); a noise model that injects repeated or multi-channel random links would hurt the strongest-link methods too and would be the next thing to test.

### What each figure shows

- `A1_phase_diagram.png`: median unlabelled belief and saturated fraction against h_max for priors 0.3 and 0.5 on the draw-0 working graph; the dashed line is the mean-field bound 2 h <weighted degree> = 1 at h = 0.0053, the dotted line the E1 value 0.002. Prior 0.5 goes to 1 and prior 0.3 goes to 0 just past the bound.
- `A4_toy_transition.png`: on the 12-node toy, the fraction of repetitions in which the doubly-linked node outranks the singly-linked one as background edges are added, with and without the requirement that both beliefs are unsaturated, against the stability ratio. Corroboration holds up to about 5 background edges per node and is gone by 10.
- `B0_seed_pair_evidence.png`: record-count and channel-count histograms for seed-to-seed versus seed-to-other pairs on the development draws.
- `E1_pr.png`: interpolated precision against recall of retained held-out persons, mean over the seven test draws, all thirteen methods. lbp_norm and max_direct_edge are the two top curves and nearly coincide; evidence_norm and pseudoneg_norm sit just below; shortest path and sum_direct_edges fall off by 15% recall; raw LBP, uniform LBP, evidence_k, the expanded graph, 2-hop count and degree lie on the axis.
- `E1_raw_pr.png`: the same figure for the raw method's original run, for the record.
- `E2_seed_budget.png`: AP against seed fraction, seven-method set, test draws 3 to 7.
- `E3_sweep.png`: AP and median unlabelled belief over the raw method's h_max x prior grid; one usable cell at the smallest coupling, saturation everywhere above 0.005.
- `E4_convergence.png`: residual against sweep for four damping values on the draw-0 graph; monotone decay, undamped fastest.
- `E5_approximation.png`: max |LBP - exact| against cycle count for 30 small subgraphs at the E1 coupling (all at 1e-8) and at h_max 0.3 (up to 0.074, rising with cycles), and exact-inference runtime against n.
- `E6_noise.png`: AP against the fraction of random person-person edges added, seven-method set; the caption states the draws used.
- `E7_path.png`: the top-ranked evidence path on test draw 8: seed 636990 to held-out member 649553 by 12 calls and 9 emails.

### When the method works and when it does not

Works, on the evidence of the toy, A4 and the normalised variant: a sparse evidence graph where the effective degree is a few units to a few tens, a stable coupling with 2 h <weighted degree> near or below 1, per-edge weights that carry real information about reliability, and either a mixed seed set or a coupling normalised so that the shared prior cannot magnetise the graph. In that regime beliefs multiply across independent links, two moderate links beat one strong one, and the evidence path through corroborating nodes is the explanation the analyst wants.

Fails, on the evidence of E1 raw, A1 to A3 and E3: a dense graph (mean degree in the hundreds) with one shared prior and positive-only seeds. The coupling has to sit below the stability bound, which on such a graph is below 0.005, and there the belief is a sum of hundreds of small messages, which is degree. Above the bound the whole graph saturates to the pins' value. No setting of the raw model's knobs escapes this; it is a property of the model, confirmed by exact marginals on small subgraphs, not of loopy inference.

What was recovered: dividing the coupling by sqrt(d_i d_j) removes the degree term and lets the full stable range of h be used. On the test draws that takes LBP from the base rate to AP 0.36, the best method tried, but in the linear regime: it is a normalised propagation score, equivalent in spirit to normalised label propagation, and the multiplicative corroboration mechanism did not engage. Its margin over the single-strongest-link baseline is 0.04 AP, within one standard deviation. On this testbed the usable signal is one strong, repeated, multi-channel link to a seed; the method's contribution is to read that signal relative to each person's total activity, and to do so in nine to twelve sweeps.

### Three questions a sceptical reviewer would ask

**1. You changed the method after seeing it fail. How is lbp_norm not tuned to the test set?** The order is recorded in this file and in the git history: raw E1 was run on all ten draws and failed; the phase diagram, the linear-regime analysis and the toy transition were done with no labels; k_min and the normalised coupling's h_max were fixed from label-free saturation scans and seed-to-seed statistics on draws 0 to 2; every variant config was committed (7d395db) before any test-draw metric existed; the test draws were run once. What was tuned on anything was h_max for each variant, on the belief distribution of unlabelled nodes, not on positives. The honest residual risk is design-level: the idea of normalising came from diagnosing the failure, and the diagnosis used the fact that the raw method failed on held-out labels. A second testbed is the only real answer.

**2. lbp_norm is within one standard deviation of max_direct_edge, a one-line baseline. Why use belief propagation at all?** On this testbed, no strong reason. The test-draw margin is 0.038 AP with sample sd 0.081; on two of seven draws the baseline is ahead. The one measurable difference is the denominator: lbp_norm ranks seed exposure relative to the person's degree and the baseline does not, which is why their top-25 lists differ while their AP does not. The method's advantages, combining several moderate links and routing around unreliable ones, need a graph where such structure exists at a stable coupling; A4 shows that is a degree of order 5, not 500. The claim this project can defend is narrower than the one it set out to make: on dense data the MRF reduces to a normalised propagation and does not beat the strongest-link heuristic.

**3. Your working graph drops 55% of the positives before ranking. Are the numbers meaningful?** Every recall is reported twice for that reason. R@100_full for lbp_norm is 0.22: an analyst using this pipeline would see 22% of the planted group's members in the top 100, with the other 78% lost about equally to the cap (55% never enter the graph) and to the ranking. The cap is forced by the phone and email density of the synthetic background (31,000 nodes one hop from 19 seeds) and the 15,000-node budget that keeps one LBP run under 2.2 minutes; it is applied identically to every method, so the comparison between methods is fair, but the absolute recall is a property of the whole pipeline on this data, and a different cap rule (for example keeping all hop-1 nodes with a repeated link, which B0 suggests) would be the first thing to try next.

## 5. ICIJ

Testbed 2: ICIJ Offshore Leaks with OpenSanctions labels. Code: `src/corroborate/testbeds/icij.py`, `experiments/run_icij.py`, config `experiments/configs/icij.json`, tables `experiments/tables_icij.py`. Results under `results/icij/`, figures `docs/figures/icij_*.png`. Nothing in this section shares a constant, a table or an axis with testbed 1; the testbed-1 findings are carried over only as pre-registered design (saturation scan before fixing h_max, the degree-normalised coupling as a variant from the start, max_direct_edge and sum_direct_edges as baselines, the coupling ratio stated for every LBP run).

### Labels

A positive is an OpenSanctions entity (snapshot 2026-11-04) whose topics include exactly "sanction" and whose schema is Person, Company, Organization or LegalEntity. The file has 2,341 linked entities; 292 carry the "sanction" topic, all 292 have one of the four schemas, and all map to at least one ICIJ node: 292 canonical entities, 577 ICIJ nodes (200 entities with one node, 48 with two, 18 with three, 26 with four or more, the largest with 22), no node claimed by two entities. By ICIJ node type: 494 officers, 74 entities, 7 intermediaries, 2 others. Throughout this section the label means "on a sanctions list in the OpenSanctions snapshot" and nothing more; a node without the label is "not on list". The canonical entity is the unit for splitting and for recall: an entity counts as recovered when any of its nodes is ranked, and its other nodes are skipped in the ranked list.

### Data, deduplication, addresses, hubs

Raw: 2,016,523 nodes (814,344 entities, 771,315 officers, 25,629 intermediaries, 402,246 addresses, 2,989 others; 1,139 node ids appear in two files and are kept once) and 3,339,267 relationships: officer_of 1,720,357; registered_address 832,721; intermediary_of 598,546; same_name_as 104,170; similar 46,761; same_company_as 15,523; connected_to 12,145; same_as 4,272; same_id_as 3,120; underlying 1,308; similar_company_as 203; probably_same_officer_as 132; same_address_as 5; same_intermediary_as 4. start_date is present on 28.4% of rows.

Duplicate-record links removed first: the seven listed types plus same_address_as and same_intermediary_as (the same kind of link, found in the data), 174,190 edges in all (174,181 of the seven listed types, 9 of the other two). 236 of them touch a positive node and 173 join two positive nodes; all 173 join two nodes of the same canonical entity. That is exactly the leak the rule prevents: a held-out entity's second record linked by same_name_as to its seed record would be one hop from a seed by construction.

registered_address edges dropped by default (832,721; the "addresses kept" row below is the one run with them). After both filters: 2,332,356 edges; 1,595,545 nodes with at least one edge, mean degree 2.38, median 1.

Hub rule, label-free: degree above the 99.9th percentile of the deduplicated address-free graph, which is 84. 1,592 nodes (839 intermediaries, 644 officers, 105 entities, 4 others; maximum degree 36,249). They are never expanded through but stay in the working graph with their edges to included nodes. Positive nodes themselves: median degree 1, mean 2.2, one with no edge at all.

### Working graphs and reachability

Seeds: 50% of the canonical entities (146 of 292), all their ICIJ nodes clamped (about 273 to 290 nodes); the other 146 entities held out. Working graph: every node within 2 hops of a seed node, hubs not expanded. It never approaches the 15,000-node cap: 1,502 to 1,740 nodes and 1,707 to 2,228 edges per draw (dev draws 1,517/1,665, 1,576/2,041, 1,626/2,228), mean degree 2.5, median 1. About 55% of its nodes are officers, 40% entities.

Reachability bound per draw, held-out entities with any node within 2 hops of a seed in the deduplicated graph (ignoring the hub rule / with it; the working graph retains exactly the second number):

      draw        0      1      2      3      4      5      6      7      8      9
      ignoring   47     47     48     44     50     52     48     50     48     45
      hub rule   46     46     46     43     46     49     45     49     45     40
      of 146 held-out entities; the hub rule costs 1 to 5 of them

So about a third of the held-out entities are reachable by any 2-hop method; the other two thirds have no path of length 2 to any seed. Every recall is reported against the retained set (what a method could find), the reachable set (identical here) and the full 146.

### Label-free saturation scan (draw 0, no held-out labels)

Draw-0 working graph, 1,517 nodes, 1,665 edges, prior 0.5. Statistics over unlabelled (non-seed) nodes:

      scheme         h_max   median   max      frac>0.99   rho(belief, degree)   sweeps   2 h <w-deg>
      reltype        0.01    0.5003   0.5449   0.0000      0.67                  14       0.036
      reltype        0.02    0.5010   0.5894   0.0000      0.68                  16       0.072
      reltype        0.05    0.5064   0.7137   0.0000      0.69                  44       0.181
      reltype        0.1     0.5323   0.9876   0.0000      0.73                  55       0.362
      reltype        0.2     0.6378   1.0000   0.0088      0.77                  49       0.725
      reltype        0.3     0.7395   1.0000   0.0370      0.78                  46       1.087
      reltype        0.45    0.8600   1.0000   0.1407      0.75                  38       1.631
      norm_reltype   0.01    0.5000   0.5142   0.0000      0.35                  14       0.011
      norm_reltype   0.1     0.5024   0.6387   0.0000      0.36                  17       0.112
      norm_reltype   0.2     0.5096   0.7585   0.0000      0.35                  21       0.225
      norm_reltype   0.3     0.5220   0.8493   0.0000      0.35                  24       0.337
      norm_reltype   0.45    0.5510   0.9329   0.0000      0.34                  32       0.505

Fixed before any held-out metric: lbp_reltype at h_max 0.2 (the largest scan value with fewer than 1% of unlabelled nodes above 0.99; coupling ratio 0.73 on draw 0, 0.84 averaged over the test draws), lbp_uniform at the same 0.2 (an ablation, not scanned separately; its ratio is 1.0), lbp_norm at 0.45 (no saturation anywhere; 0.45 is the model's ceiling; ratio 0.51). This is the regime testbed 1 could not reach: the raw coupling sits near the stability bound instead of two orders of magnitude below it, and the belief-degree correlation is 0.77 rather than 0.92.

### Corroboration (superadditivity) test, draw 0, no held-out labels

Unlabelled nodes with exactly two seed neighbours against the linear prediction, the sum of the mean excess belief (b - 0.5) of one-seed-neighbour nodes at the same edge weights:

      scheme         ratio   nodes compared (two-nbr / one-nbr)   observed   linear sum   observed / linear
      reltype        0.725   3 / 122 (no other neighbours)        0.290      0.319        0.91
      reltype        0.725   34 / 302 (any other neighbours)      0.371      0.435        0.85
      norm_reltype   0.505   1 / 122                               0.404      0.508        0.79
      norm_reltype   0.505   13 / 302                              0.271      0.311        0.87

The effect of a second seed neighbour is 85% to 91% of what adding the two single effects would give: sub-additive, not superadditive. The reason is visible in the one-neighbour numbers (an officer_of edge at weight 0.8 or 0.9 moves the belief by 0.16 to 0.23 on its own): the beliefs are already far from 0.5, and the logistic compresses the sum. "Two moderate links beat one strong one" could be tested on only one node (norm_reltype, excess 0.194 for two edges against 0.191 for one edge of the same total weight: equal). So the coupling here is strong enough to be nonlinear, and the nonlinearity goes the wrong way for corroboration: it saturates. The multiplicative mechanism did not engage on this testbed either, for the opposite reason to testbed 1.

### Triviality check (development draws)

      draw   base rate   two_hop_count   degree   max_direct_edge
      0      0.037       0.133           0.039    0.043
      1      0.035       0.130           0.027    0.051
      2      0.035       0.059           0.028    0.061

The task is proximity-trivial. Counting distinct seeds within two hops is the best method on the development draws (and, below, on the test draws) and nothing propagated beats it. Degree is at the base rate, so it is not a degree artefact; it is that held-out entities tend to sit near several seeds (members of the same sanctioned group share officers, intermediaries and shell companies) and a count of nearby seeds captures that directly.

### E1 main comparison

AP, precision and recall over held-out canonical entities; about 1,330 non-seed candidate nodes; base-rate AP about 0.034 (46 retained entities / 1,330 candidates). R@k against retained entities (R@k_reachable is identical, since every reachable entity is retained), R@k_full against all 146. Mean ± sample sd.

Development draws 0 to 2:

      method              AP            P@25          P@50          P@100         R@100         R@100_full
      lbp_reltype         0.067±0.031   0.133±0.061   0.107±0.064   0.063±0.023   0.138±0.051   0.043±0.016
      lbp_uniform         0.066±0.027   0.120±0.080   0.093±0.042   0.070±0.020   0.152±0.045   0.048±0.014
      lbp_norm            0.056±0.003   0.000±0.000   0.000±0.000   0.017±0.015   0.037±0.032   0.011±0.010
      shortest_path       0.046±0.001   0.053±0.023   0.040±0.020   0.033±0.012   0.072±0.025   0.023±0.008
      max_direct_edge     0.052±0.009   0.053±0.023   0.040±0.020   0.033±0.012   0.072±0.025   0.023±0.008
      sum_direct_edges    0.069±0.022   0.120±0.120   0.107±0.064   0.063±0.025   0.138±0.051   0.043±0.016
      two_hop_count       0.107±0.042   0.160±0.040   0.153±0.090   0.130±0.061   0.283±0.133   0.089±0.042
      degree              0.031±0.007   0.000±0.000   0.000±0.000   0.013±0.006   0.029±0.013   0.009±0.004

Test draws 3 to 9, run once (`docs/figures/icij_E1_ap.png`):

      method              AP            P@25          P@50          P@100         R@50          R@100         R@50_full     R@100_full
      lbp_reltype         0.057±0.017   0.097±0.039   0.080±0.016   0.060±0.026   0.088±0.016   0.131±0.050   0.027±0.006   0.041±0.018
      lbp_uniform         0.060±0.018   0.097±0.039   0.089±0.020   0.066±0.024   0.098±0.022   0.144±0.047   0.030±0.007   0.045±0.016
      lbp_norm            0.051±0.003   0.000±0.000   0.003±0.008   0.023±0.010   0.003±0.008   0.051±0.021   0.001±0.003   0.016±0.007
      shortest_path       0.038±0.005   0.040±0.033   0.029±0.020   0.031±0.020   0.032±0.022   0.071±0.049   0.010±0.007   0.022±0.014
      max_direct_edge     0.045±0.005   0.040±0.033   0.029±0.020   0.031±0.020   0.032±0.022   0.071±0.049   0.010±0.007   0.022±0.014
      sum_direct_edges    0.072±0.013   0.114±0.054   0.106±0.030   0.064±0.018   0.118±0.036   0.143±0.045   0.036±0.010   0.044±0.012
      two_hop_count       0.105±0.028   0.177±0.083   0.143±0.064   0.124±0.052   0.156±0.064   0.273±0.110   0.049±0.022   0.085±0.036
      degree              0.030±0.004   0.000±0.000   0.003±0.008   0.010±0.006   0.003±0.009   0.022±0.012   0.001±0.003   0.007±0.004
      addresses kept, lbp_reltype      0.049±0.017   (two_hop_count 0.049±0.012, sum_direct_edges 0.055±0.007, max_direct_edge 0.037±0.005; base rate 0.026)

Per-draw AP, top three methods and the raw LBP:

      draw   two_hop_count   sum_direct_edges   lbp_uniform   lbp_reltype
      3      0.120           0.067              0.047         0.047
      4      0.118           0.092              0.062         0.058
      5      0.113           0.087              0.097         0.094
      6      0.134           0.063              0.056         0.052
      7      0.114           0.066              0.058         0.055
      8      0.053           0.072              0.042         0.041
      9      0.081           0.055              0.057         0.053

LBP regime on the test draws: lbp_reltype coupling ratio 0.84, 42 to 52 sweeps, median unlabelled belief 0.65, 2.0% of unlabelled nodes above 0.99; lbp_uniform ratio 1.01, median 0.69, 3.9% above 0.99; lbp_norm ratio 0.52, 33 to 40 sweeps, median 0.55, none above 0.99. All converged.

What the table says. Everything is weak: the best AP is 0.105 against a base rate of 0.034, and no method puts more than about 18% positives in its top 25. Within that, the ordering is two_hop_count (0.105) > sum_direct_edges (0.072) > lbp_uniform (0.060) ≈ lbp_reltype (0.057) > lbp_norm (0.051) > max_direct_edge (0.045) > shortest_path (0.038) > degree (0.030). The raw LBP is above the base rate and above every single-link baseline but below the count of nearby seeds on every one of the 7 draws (draw 8, the closest, 0.053 against 0.041), and it equals its own uniform-weight ablation, so the rel_type weights add nothing measurable (the two differ by at most 0.004 on any draw). The degree-normalised variant, the method that rescued testbed 1, is worse than the raw method here (0.051 vs 0.057 AP; P@25 of 0.000 on every draw): on a graph of median degree 1, dividing by sqrt(d_i d_j) mostly penalises the nodes with several seed neighbours, which are exactly the ones to rank first. With addresses kept, every method drops (two_hop_count from 0.105 to 0.049, the raw LBP from 0.057 to 0.049): a shared address puts hundreds of unrelated companies two hops from a seed and dilutes the count.

**Where the main method wins:** against the single-link baselines (max_direct_edge, shortest_path) and degree, by 0.01 to 0.03 AP, consistently across draws. **Where it loses:** to two_hop_count on 7 of 7 draws and to sum_direct_edges on 6 of 7, both by more than the draw-to-draw sd. **Why:** at a coupling ratio of 0.84 LBP is nonlinear and close to saturation (median unlabelled belief 0.65), which compresses exactly the differences between one, two and three seed neighbours that the count baseline keeps; the corroboration test above measured the compression at 0.85 to 0.91 of additive. Reducing h would move LBP toward the linear regime where it becomes sum_direct_edges plus a degree term, which the E2 numbers below are consistent with.

### E2. Seed fraction (test draws 3 to 7, five-method set)

      method            25% seeds (73)   50% (146)       75% (219)
      lbp_reltype       0.122±0.055      0.061±0.019     0.026±0.010
      lbp_norm          0.088±0.013      0.052±0.003     0.028±0.005
      shortest_path     0.066±0.012      0.039±0.005     0.020±0.005
      max_direct_edge   0.079±0.015      0.045±0.006     0.023±0.005
      degree            0.062±0.010      0.032±0.003     0.015±0.004
      held-out / retained / candidates   219 / 48 / 728     146 / 46 / 1,321     73 / 30 / 1,764

AP falls as the seed fraction rises for every method, which is the opposite of testbed 1 and is a denominator effect: with 25% seeds there are 219 held-out entities, 48 of them reachable, in a 728-node candidate set (base rate 0.066); with 75% seeds, 30 reachable among 1,764 candidates (base rate 0.017). Relative to its base rate each method is about the same at every budget (lbp_reltype 1.8x, 1.8x, 1.5x). The ordering lbp_reltype > lbp_norm > max_direct_edge > shortest_path > degree holds at all three budgets (two_hop_count and sum_direct_edges were not in the E2 set).

### E5. Approximation error (draw 0, 30 subgraphs of 12 to 16 nodes by random walk from a seed)

Subgraphs have 0 to 18 independent cycles and VE induced width 1 to 4 (many walks produce trees: 11 of the 30 have no cycle at all); none refused. VE and brute force agree to 4e-15. (`docs/figures/icij_E5_approximation.png`)

      variant        h_max   max |LBP - exact|, mean over subgraphs   worst subgraph   corr with cycles   corr with width   sweeps (max)
      lbp_reltype    0.2     0.0065                                    0.067            0.61               0.57              65
      lbp_norm       0.45    0.0005                                    0.0026           0.76               0.67              45

At the raw coupling the loopy approximation error is real: up to 0.067 on a 12-node subgraph with 7 cycles, four orders of magnitude above what testbed 1 showed at its coupling, exactly as the stronger coupling predicts. It is still small relative to the belief differences the ranking uses (0.1 to 0.5), and zero on the tree-shaped subgraphs. The normalised variant, with smaller effective couplings, is ten times more accurate.

### E6. Noise injection (optional, test draws 3 to 9, five-method set)

Random node-node edges added to each working graph at 0%, 25%, 50%, 100% and 200% of its edge count, one record each, undated, rel_type drawn from the graph's own rel_type distribution (so a noise edge gets the same reltype weight as a real one of that type; 0.3 to 0.8, never the dated bonus). AP over held-out entities, mean ± sample sd over the seven test draws (`docs/figures/icij_E6_noise.png`):

      method            0%            25%           50%           100%          200%
      lbp_reltype       0.057±0.017   0.055±0.016   0.053±0.013   0.050±0.008   0.044±0.006
      lbp_norm          0.051±0.003   0.047±0.004   0.048±0.006   0.056±0.011   0.049±0.012
      shortest_path     0.038±0.005   0.038±0.005   0.039±0.005   0.039±0.005   0.038±0.005
      max_direct_edge   0.045±0.005   0.044±0.005   0.044±0.006   0.045±0.006   0.042±0.007
      degree            0.030±0.004   0.030±0.004   0.030±0.004   0.030±0.004   0.030±0.004
      edges             2,022         2,527         3,031         4,038         6,054
      lbp_reltype: coupling ratio   0.84   1.04   1.24   1.64   2.44;   unlabelled nodes above 0.99   2.0%   3.2%   4.6%   11.4%   43.5%

The raw LBP degrades steadily, from 0.057 to 0.044, and the mechanism is the one the saturation scan predicted: the added edges raise the mean weighted degree, the fixed h_max 0.2 that was just below the stability bound on the clean graph is above it from 25% noise on (ratio 1.04 to 2.44), and the fraction of unlabelled nodes saturated at 1.0 climbs from 2% to 44%, so the top of the list becomes a tie among noise-connected nodes. The single-link baselines do not move: a random single undated edge at weight 0.8 occasionally ties an existing strongest link but rarely beats a dated one at 0.9. Degree (global, in the full graph) is unchanged by construction. The normalised variant is flat within its spread (0.047 to 0.056, no trend) because its coupling scales with the inverse degree and stays stable as edges are added. At 200% noise lbp_reltype falls to the level of max_direct_edge. Unlike testbed 1, where noise edges were cheap single-channel links, here noise edges carry the same weight as real links of their type, so this is the harder test for the weighted methods; the result is the same shape: propagation pays for using every link, the max does not.

### E7. Evidence paths (lbp_reltype, test draw 5, the best test draw of the best non-ablation LBP variant)

Top 10 non-seed nodes by belief, with the cheapest path from the nearest seed (hubs excluded as intermediates). Privacy rule (CLAUDE.md): a name is shown only for nodes on the sanctions list, which are public list records; every other node is shown as its node type and ICIJ id. Saved in `results/icij/E7/results.json`; the first two-hop path is drawn in `docs/figures/icij_E7_path.png`.

1. intermediary 80000191 (not on list) is connected to AirBridge Bermuda 2 Limited (on sanctions list, seed) directly (officer_of, dated 2010). belief 1.000
2. officer 80091456 (not on list) is connected to AirBridge Bermuda 2 Limited (on sanctions list, seed) directly (officer_of, dated 2007). belief 1.000
3. AirBridge Bermuda 3 Limited (held-out, on sanctions list) is connected to Freighter Bermuda Limited (on sanctions list, seed) directly (officer_of, undated). belief 0.999
4. entity 82007014 (not on list) is connected to Studhalter - Alexander Walter (on sanctions list, seed) directly (officer_of, dated 2006/2009). belief 0.998
5. intermediary 11002409 (not on list) is connected to Platifino  Limited (on sanctions list, seed) through entity 10149949 (not on list; officer_of, dated 2014 / intermediary_of, undated). belief 0.998
6. intermediary 240090001 (not on list) is connected to MIKAIL GUTSERIEV (on sanctions list, seed) through entity 240080011 (not on list; officer_of, undated / intermediary_of, undated). belief 0.997
7. officer 80116007 (not on list) is connected to AirBridge Bermuda 2 Limited (on sanctions list, seed) directly (officer_of, dated 2007). belief 0.997
8. entity 82006167 (not on list) is connected to AirBridge Bermuda 2 Limited (on sanctions list, seed) directly (officer_of, undated). belief 0.997
9. entity 82007362 (not on list) is connected to Studhalter - Alexander Walter (on sanctions list, seed) directly (officer_of, dated 2006). belief 0.995
10. Altitude X3 Ltd. (held-out, on sanctions list) is connected to Studhalter - Alexander Walter (on sanctions list, seed) directly (officer_of, dated 2008). belief 0.995

Two of the ten are held-out sanctioned entities (ranks 3 and 10); the other eight are not on list. Eight paths are one hop, two are two hops through an intermediary company. Every step is an officer_of or intermediary_of link at weight 0.8 or 0.9; no top-10 path combines two moderate links (both steps below 0.8) rather than one strong one, and five of the ten targets have two seed neighbours (ranks 1, 3, 4, 9, 10), which is what pushes them above the one-neighbour nodes. The top beliefs are 0.995 to 1.000, the saturation the scan predicted at the top of the list.

The sentences describe recorded corporate roles. A corporate services firm acting as secretary of a listed company, or a director of a company whose principal is listed, is "connected to" that entity in the data; nothing here is evidence of anything beyond the recorded link, and the whole point of the ranking is to say which records are worth a human's review.

Viewer export: `results/icij/E1/viewer.json` (0.61 MB), same eight top-level keys as the VAST export (names only for listed nodes, a `display` field with type and id for every node): `testbed` ("icij"), `draw` (5), `method` ("lbp_reltype"), `config`, `graph` (the working-graph summary: node and edge counts, degrees, seed counts, hop counts, cap, node types, hubs in graph, reachability counts), `ranked` (every node of the working graph, since it has fewer than 2,000: rank, node, name (null unless on list), display, type, status seed / held-out positive / unlabelled, entity id if labelled, scores for all 8 methods), `path_subgraph` (nodes with name (null unless on list), display, belief, type, status; edges with weight, records, rel_types; the 10 path records with sentences), `residuals` (per-sweep max message change for the three LBP runs).

Additive keys, as for the VAST export (section 4b; all earlier keys unchanged, all 12,616 scores bit-identical): `n_candidates` {"all": 1296}, the 1,577 working-graph nodes minus the 281 seed nodes; `ranks` on every ranked row, method name to {"all": [lo, hi] or null}, the tied-block range among all non-seed nodes, null for a seed node; and `n_heldout_entities` (146), the held-out entity total that the viewer's retention line needs next to `graph.retained_in_working_graph` (49). There is one scope because this testbed has no person scope. These ranks are per node; the metrics in this section are per canonical entity, so a node's rank here is not the entity rank used for AP.

Additive key for direct links to seed nodes, as for the VAST export (all earlier keys, the 12,616 scores and the 12,616 rank ranges unchanged): `seed_links` on every ranked row, with `n_seeds_direct` (distinct listed seed entities joined to the node by a working-graph edge), `n_seed_nodes_direct` (distinct seed nodes), `records`, `rel_types` (number of those links that carry each relationship type), `strongest` (`seed`, `seed_name`, `seed_display`, `records`, `weight`, `rel_types`; null when there is no direct link) and `n_seeds_two_hop` (the two_hop_count score, counted in seed nodes). A seed node is on the sanctions list, so the privacy rule allows its name; `seed_name` is filled only where the run had loaded a name, which it does for nodes on an exported path, so most are null and the viewer shows the node type and id. The collapsed edge keeps no direction, so a link says which relationship types join two records, not which of them is the officer; the viewer's wording ("2 officer links") is neutral for that reason. A relationship row can carry several records, so `records` can exceed the number of links (entity 82007014: 2 listed entities linked, 7 records).

Additive keys for the viewer's story, as for the VAST export (all earlier keys, the 12,616 scores and the 12,616 rank ranges unchanged): `direct_links` on every ranked row, one entry per seed node the row is joined to, with `seed`, `seed_name` (null unless the run had loaded it), `seed_display`, `entity` (the seed's canonical entity, so the viewer can merge the nodes of one listed entity), `records` and `rel_types`; and `story_subgraph`, with `scope` ("all"), `picks` (the first 25 non-seed nodes under lbp_reltype in the experiment's rank order), `nodes` (the 281 seed nodes and the 25 picks: node, name, display, type, status, entity) and `edges` among them (source, target, weight, records, rel_types): 306 nodes and 93 edges on this draw. A name is exported only for a node on the sanctions list, exactly as in `ranked`; `tests/test_icij_privacy.py` covers both new keys.

EXPLAIN. What was built: the two keys, and the story that reads them. Worked example: the 25 picks hold 4 held-out nodes belonging to 4 distinct listed entities, which is this draw's P@25 of 0.16; the mean over the seven test draws is 0.097, or 2.4 of 25, against 4.4 for two_hop_count. Of the 146 held-out entities, 4 are in the first 25, 45 are lower in the ranking and 97 are not in the working graph. The two contrasted entries are pick 3 (a listed entity, held out) and pick 1 (intermediary 80000191, not on the list): each is linked to 2 listed entities by 2 officer links, so on the records alone they look the same. What could go wrong: picks are nodes and P@25 is over entities, so the two counts agree only while no entity has two nodes among the picks (`scripts/check_story.mjs` fails if they differ); 23 of the 25 picks have a direct link to a seed node, and only 14 of the 281 seed nodes link to a pick, so the map leaves 267 seed nodes out and says so.

Correction to the story text: "most favourable" (viewer text only; no export, score or rank changed).

EXPLAIN. What was checked: the same claim as on testbed 1. Here it was true but unqualified. Counts per test draw, 25 x P@25 for lbp_reltype, draws 3 to 9: 2, 3, 4, 2, 2, 1, 3. Draw 5, the one on screen, has the highest count (4) and the highest AP (0.094), so "the model's best" holds on both measures. On draw 5 two_hop_count has 6 of 25, and its mean is 4.4 against the model's 2.4. What the page says now: section 3 gives the range (1 to 4), the average (2.4), that the run shown is the model's best, and that the simpler rule got 6 on this run and averages 4.4, which is better. The Research view caveat says the draw has both the highest AP and the highest P@25. The "Bottom line" after section 6 says the model adds a record trail for each entry on this data, not accuracy. Numbers added to viewer/content/analyst.json: hits25_min 1, hits25_max 4, baseline_hits25_this_run 6. What could go wrong: as on testbed 1, the stored numbers can go stale; the validator recomputes them from results/icij/E1/results.json, and it would reject "the model's best" if a rerun left draw 5 below the maximum count.

Correction to the privacy claim (docs/report/main.tex and README.md only; no data file, score, rank or experiment changed).

EXPLAIN. What was wrong: the paper said "In every committed artifact, including this paper, a name is shown only for nodes on the sanctions list" and "A unit test fails if a committed artifact contains the name of an unlisted node". The README said the same in other words. Both claim more than is true, in two ways. First, `data/processed/icij_linked_entities.jsonl` is committed and is an extract of the published OpenSanctions dataset: 2,341 records, 292 with the direct "sanction" topic and 2,049 without. Of the 2,049, 785 are named entities with ICIJ references (678 Company, 92 LegalEntity, 10 Organization, 5 Person); the rest are ownership, directorship and similar link records. The loader skips every record without the direct topic (`labels()` in src/corroborate/testbeds/icij.py), so none of them affects a label or a result, but their names are in the file. Second, commits b041424 and cbd61fc predate the rule. Their versions of docs/notes.md, results/icij/E7/results.json and results/icij/E1/viewer.json name the unlisted nodes on the E7 evidence paths. Commit 63ebe1b replaced those names with node type and id, but git keeps the old versions, and the repository is public. What was checked for the current files: across the 10 ICIJ result and viewer JSON files, every string under a name key is either a method name or the name of a listed node (14 names, all listed), and scripts/validate_viewer.py reports 0 failures. The test in tests/test_icij_privacy.py covers three files only: the E7 results, the E1 viewer export and these notes. What the text says now: the paper and the README limit the claim to the paper and the current results, notes, figures and viewer, say which files the test checks, and name the two gaps. What could go wrong: the rule in CLAUDE.md is still written for every committed artifact, so a new real-data file could repeat the first gap; the test would not catch it, because it reads three named files and not the whole tree.

### What the labels mean, and the known weakness

"On a sanctions list" is list membership in one snapshot of OpenSanctions. It is not a finding about the entity, and absence from the list is not a finding either; the ranked candidates are records that share corporate roles with listed records. The testbed also has a structural limit that no method overcomes: of the 577 positive nodes only 74 (13%) have a direct edge to a positive node of a different entity, and on every draw only 40 to 49 of the 146 held-out entities are within two hops of any seed. The rest are unreachable by every method in this project, so the ceiling on full recall is about a third, and the R@100_full of the best method is 0.085.

### Where the method works and fails here, against testbed 1

Stated separately from the testbed-1 numbers. On ICIJ the stable coupling is strong (ratio 0.5 to 0.84), the graph is sparse (median degree 1), the working graph is small and uncapped, and loopy BP is a genuinely nonlinear propagation with measurable approximation error. Those were the conditions under which testbed 1's analysis predicted the corroboration mechanism could engage. It did not: the nonlinearity at this coupling is saturation of the belief, which compresses the difference between one and three seed neighbours, and the simplest count of seeds within two hops beats LBP on all 7 test draws. The degree normalisation that fixed testbed 1 hurts here, because degree is not the confound on a sparse graph and the normalisation removes the very signal (several seed neighbours) that works.

So across the two testbeds: on a dense graph the raw method reduces to degree and must be normalised, after which it ties a strongest-link heuristic; on a sparse graph with a strong stable coupling the raw method is above the single-link heuristics but below a seed count, and normalisation hurts. In neither case did the product of messages across independent links deliver a ranking that a one-line baseline did not.

### Three questions a sceptical reviewer would ask

**1. Two-hop seed count beats your method on both the development and the test draws. Why report LBP as the method?** Because that is the result. LBP was pre-registered as the method, two_hop_count as a baseline, and the baseline won: AP 0.105 against 0.057, on all 7 test draws, by more than the sd. The notes say the task is proximity-trivial in the first paragraph of the results. What LBP adds on this testbed is a ranking that also uses link type and an evidence path per candidate; what it does not add is accuracy.

**2. Your h_max for the raw method was chosen at the edge of saturation. Isn't a smaller coupling better?** The rule was fixed before the labels were used: the largest scan value with under 1% of unlabelled nodes saturated. E2 and the corroboration test both suggest that a smaller h would make LBP behave more like sum_direct_edges (AP 0.072), which is better than the 0.057 obtained, and a reader is right to suspect that the label-free rule did not pick the best coupling. Changing it now would be tuning on the test draws, so it stays as a stated limitation: the saturation rule finds a stable coupling, not a good one.

**3. Only a third of the held-out entities are reachable. Is anything here meaningful?** The absolute numbers are small for that reason, and they are reported against the full set so the ceiling is visible (R@100_full at most 0.085). The comparisons between methods are made on the same candidate set and the same reachable positives, so the ordering is meaningful; the recall an analyst would get from this pipeline is not, and the unreachable two thirds are the first thing to address, for example with the duplicate-record links used for entity resolution before the split rather than deleted.
